"""CGI maps: a composite greenery index on a grid over an area of interest.

The formula comes from a finished fusion study (its results bundle) or from a
definition written by hand: the formula's name, each channel's radius and
statistic, and its weights. The map is laid on the study's kind of CGI grid:
square cells of ``resolution_m`` anchored at the origin of a planar CRS chosen
for the area, kept only where the cell centre falls inside the area. Each
channel is reduced over a disc around every cell centre with the formula's
radius and statistic, by the same per-pixel aggregation the study's
pre-aggregation runs (:func:`geofuse.fusion_helpers.aggregate_pixel_channels`,
worker processes for the batches), so a cell of the map holds the channel
values the study would score there, and the formula combines them.

Alongside the GeoTIFF, a ``*_cgi.json`` sidecar records the formula, the
sources, the grid and the coverage of each channel over the area: the share of
cells with data at the formula's radius, the share of the area grown by the
NDVI radius that the NDVI raster covers, and the street-view samples within
reach.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from geofuse import cgi_formulas, preaggregation
from geofuse.logger import get_logger

_log = get_logger("CGI")

#: How a map's values are scaled: as the study wrote its map, raw formula
#: values, or min-max normalised to [0, 1] over the map's cells.
SCALINGS = ("study", "raw", "minmax")

#: Cells reduced per call of the aggregation (bounds the working arrays).
CHUNK_CELLS = 1_000_000

#: Coverage below this share is reported as a warning.
COVERAGE_WARN_SHARE = 0.95


class CgiMapError(ValueError):
    """A formula, area or source that cannot make a map, with the reason."""


# ────────────────────────────────────────────────────────────────────
# Formulas
# ────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Formula:
    """What a CGI value needs: the registry formula and its parameters
    (``<channel>_radius`` / ``_stat`` / ``_percentile`` and the weights)."""

    name: str
    params: dict = field(default_factory=dict)
    whole_grid_scaling: bool = False
    grid_spacing_m: float | None = None
    source: str = "manual"

    @property
    def channels(self) -> tuple[str, ...]:
        return cgi_formulas.formula_channels(self.name)

    def spec(self, channel: str) -> tuple[int, str, int]:
        """``(radius m, stat, percentile)`` of one channel."""
        p = self.params
        return (
            int(round(float(p[f"{channel}_radius"]))),
            str(p.get(f"{channel}_stat", "mean")),
            int(p.get(f"{channel}_percentile", 50)),
        )

    def column(self, channel: str) -> int:
        """Index of the channel's statistic in ``preaggregation.STAT_COLUMNS``."""
        _radius, stat, pct = self.spec(channel)
        col = preaggregation.stat_to_column(stat, pct)
        if col is None:
            raise CgiMapError(
                f"{channel}: statistic {stat!r} (percentile {pct}) is not one of "
                f"mean, median or the percentiles {preaggregation.PERCENTILES}."
            )
        return preaggregation.STAT_COLUMNS.index(col)

    def radii(self) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """``(street-view radii, NDVI radii)`` the formula reads."""
        gvi = sorted({self.spec(c)[0] for c in self.channels if c != "ndvi"})
        ndvi = sorted({self.spec(c)[0] for c in self.channels if c == "ndvi"})
        return tuple(gvi), tuple(ndvi)


def _check(formula: Formula) -> Formula:
    try:
        spec = cgi_formulas.get_formula(formula.name)
    except ValueError as exc:
        raise CgiMapError(str(exc)) from None
    missing = [
        k
        for k in (
            *spec.weight_keys,
            *(f"{c}_radius" for c in formula.channels),
        )
        if k not in formula.params
    ]
    if missing:
        raise CgiMapError(f"Formula {formula.name!r} needs {missing}.")
    for ch in formula.channels:
        radius = formula.spec(ch)[0]
        if radius <= 0:
            raise CgiMapError(f"{ch}_radius must be positive, not {radius}.")
        formula.column(ch)
    return formula


def _fitting_formula(recorded: str | None, params: Mapping) -> str:
    """The registry formula whose weights ``params`` carry: the recorded name
    when they fit it, else the formula with the most weights present."""

    def fits(name: str) -> bool:
        return all(k in params for k in cgi_formulas.get_formula(name).weight_keys)

    if recorded and recorded in cgi_formulas.available_formulas() and fits(recorded):
        names = [recorded]
    else:
        names = [n for n in cgi_formulas.available_formulas() if fits(n)]
    if not names:
        raise CgiMapError("The parameters match no CGI formula's weights.")
    return max(names, key=lambda n: len(cgi_formulas.get_formula(n).weight_keys))


def from_study(path: str | os.PathLike, outcome: str | None = None) -> Formula:
    """The formula of a finished fusion study: ``path`` is its results folder
    or its ``results_bundle.json``; ``outcome`` picks one of several."""
    p = Path(path)
    bundle_path = p / "results_bundle.json" if p.is_dir() else p
    try:
        payload = json.loads(bundle_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CgiMapError(f"Could not read the study's results ({exc}).") from None
    labels = payload.get("ordered_labels") or [payload.get("outcome_label")]
    by_target = payload.get("by_target") or {}
    if outcome is None and len(labels) > 1:
        raise CgiMapError(f"The study has several outcomes; pick one of {labels}.")
    label = outcome if outcome is not None else labels[0]
    bundle = by_target.get(label) or (payload if outcome is None else None)
    if bundle is None:
        raise CgiMapError(f"No outcome {outcome!r} (the study has {labels}).")
    params = bundle.get("averaged_params") or bundle.get("best_params") or {}
    params = {k: v for k, v in params.items() if not str(k).startswith("__")}
    if not params:
        raise CgiMapError("The study recorded no CGI parameters.")
    config: dict = {}
    report = Path(bundle.get("report_dir") or "study_results")
    name = f"run_config__{label}.json" if len(labels) > 1 else "run_config.json"
    # GUI runs record the report folder relative to where the GUI ran.
    for folder in (bundle_path.parent / report.name, report):
        if (folder / name).is_file():
            config = json.loads((folder / name).read_text("utf-8"))
            break
    spacing = config.get("cgi_grid_spacing_m")
    return _check(
        Formula(
            name=_fitting_formula(bundle.get("cgi_formula"), params),
            params=params,
            whole_grid_scaling=bool(config.get("whole_grid_scaling", False)),
            grid_spacing_m=float(spacing) if spacing else None,
            source=f"{bundle_path.parent}" + (f" [{label}]" if outcome else ""),
        )
    )


def from_definition(doc: Mapping, source: str = "manual") -> Formula:
    """A formula written by hand: ``{"formula": name, "parameters": {...}}``
    with optional ``whole_grid_scaling`` and ``grid_spacing_m``."""
    known = {"formula", "parameters", "whole_grid_scaling", "grid_spacing_m"}
    unknown = sorted(set(doc) - known)
    parameters = doc.get("parameters")
    if unknown or "formula" not in doc or not isinstance(parameters, Mapping):
        raise CgiMapError(
            "A formula definition holds 'formula' (a name), 'parameters' (a "
            "table) and optionally 'whole_grid_scaling' and 'grid_spacing_m'"
            + (f"; unknown: {unknown}." if unknown else ".")
        )
    spacing = doc.get("grid_spacing_m")
    return _check(
        Formula(
            name=str(doc["formula"]),
            params=dict(parameters),
            whole_grid_scaling=bool(doc.get("whole_grid_scaling", False)),
            grid_spacing_m=float(spacing) if spacing else None,
            source=source,
        )
    )


def load_formula(source: Any, outcome: str | None = None) -> Formula:
    """A :class:`Formula` from a study folder or bundle, a definition file
    (``.toml`` / ``.json`` with a ``formula`` key), a definition table, or a
    :class:`Formula` (``asdict`` form) a job carried."""
    if isinstance(source, Formula):
        return _check(source)
    if isinstance(source, Mapping):
        if "name" in source and "params" in source:
            return _check(Formula(**source))
        return from_definition(source)
    p = Path(source)
    if p.is_dir() or p.name == "results_bundle.json":
        return from_study(p, outcome)
    try:
        if p.suffix.lower() == ".toml":
            import tomllib

            doc = tomllib.loads(p.read_text(encoding="utf-8"))
        else:
            doc = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise CgiMapError(f"Could not read the formula file {p} ({exc}).") from None
    return from_definition(doc, source=str(p))


# ────────────────────────────────────────────────────────────────────
# The grid
# ────────────────────────────────────────────────────────────────────


@dataclass
class Grid:
    """Cells of an origin-anchored grid whose centres lie inside the area."""

    crs: Any
    spacing_m: float
    rows: np.ndarray  # global anchored rows
    cols: np.ndarray
    xy: np.ndarray  # cell centres, planar
    area: Any  # the area's union, planar

    @property
    def window(self) -> tuple[Any, int, int, int, int]:
        """``(transform, height, width, row0, col0)`` of the raster."""
        from rasterio.transform import from_origin

        row0, col0 = int(self.rows.min()), int(self.cols.min())
        height = int(self.rows.max()) - row0 + 1
        width = int(self.cols.max()) - col0 + 1
        s = self.spacing_m
        return from_origin(col0 * s, -row0 * s, s, s), height, width, row0, col0


def read_area(path: str) -> Any:
    """The area of interest in EPSG:4326; polygons only."""
    from geofuse.vector_io import read_vector_path

    area = read_vector_path(path)
    area = area[area.geometry.notna() & ~area.geometry.is_empty]
    polygonal = area.geometry.geom_type.isin(["Polygon", "MultiPolygon"])
    if area.empty or not polygonal.all():
        raise CgiMapError(
            f"{os.path.basename(path)}: the area must be polygons "
            f"(found {sorted(set(area.geometry.geom_type)) or 'nothing'})."
        )
    return area


def cgi_grid(area_4326, spacing_m: float) -> Grid:
    """The grid cells inside ``area_4326`` at ``spacing_m``.

    Only cells whose centre falls inside the area are generated: each part of
    the area is tested against the anchored cells of its own bounding box, a
    block of rows at a time (:func:`geofuse.core.anchored_cells_inside`).
    """
    import shapely

    from geofuse.core import anchored_cells_inside
    from geofuse.crs_utils import select_grid_crs_with_warning

    if spacing_m <= 0:
        raise CgiMapError(f"The resolution must be positive, not {spacing_m}.")
    crs, _dist, _name = select_grid_crs_with_warning(
        area_4326, _log, role="CGI grid CRS"
    )
    union = shapely.union_all(area_4326.to_crs(crs).geometry.values)
    rows, cols, xs, ys = [], [], [], []
    for part in shapely.get_parts(union):
        minx, miny, maxx, maxy = part.bounds
        r, c, x, y = anchored_cells_inside(
            part,
            0.0,
            0.0,
            spacing_m,
            int(np.floor(minx / spacing_m)),
            int(np.ceil(maxx / spacing_m)),
            int(np.floor(-maxy / spacing_m)),
            int(np.ceil(-miny / spacing_m)),
        )
        rows.append(r)
        cols.append(c)
        xs.append(x)
        ys.append(y)
    rows_a = np.concatenate(rows) if rows else np.empty(0, np.int64)
    if rows_a.size == 0:
        raise CgiMapError(
            f"No {spacing_m:g} m cell has its centre inside the area; use a "
            "finer resolution."
        )
    return Grid(
        crs=crs,
        spacing_m=float(spacing_m),
        rows=rows_a,
        cols=np.concatenate(cols),
        xy=np.column_stack([np.concatenate(xs), np.concatenate(ys)]).astype(np.float64),
        area=union,
    )


# ────────────────────────────────────────────────────────────────────
# Sources and channel values
# ────────────────────────────────────────────────────────────────────


def _reach_bounds_4326(grid: Grid, distance_m: float) -> tuple[float, ...]:
    """Lon/lat bounds of the area grown by ``distance_m`` (plus a margin)."""
    from rasterio.warp import transform_bounds

    reach = grid.area.buffer(distance_m * 1.05 + grid.spacing_m)
    return transform_bounds(grid.crs, "EPSG:4326", *reach.bounds, densify_pts=21)


def load_sources(ndvi_path: str, gvi_path: str, grid: Grid, formula: Formula) -> dict:
    """``{veg, terrain, ndvi}`` metric sources as the engine loads them; GVI
    points are cut to the bounds the formula's discs can reach first."""
    from geofuse.fusion_helpers import load_metric_file

    for label, path in (("NDVI", ndvi_path), ("GVI", gvi_path)):
        if not path or not os.path.isfile(path):
            raise CgiMapError(f"{label} file not found: {path}.")
    gvi_r, _ndvi_r = formula.radii()
    w, s, e, n = _reach_bounds_4326(grid, max(gvi_r or (0,)))
    sources = {"ndvi": load_metric_file(ndvi_path, "ndvi")}
    for ch in ("veg", "terrain"):
        src = load_metric_file(gvi_path, ch)
        if not isinstance(src, dict):
            src = src.cx[w:e, s:n]
            if len(src) == 0:
                raise CgiMapError(
                    f"The GVI file has no samples within reach of the area: {gvi_path}."
                )
        sources[ch] = src
    return sources


def channel_values(
    grid: Grid,
    formula: Formula,
    sources: dict,
    *,
    max_workers: int | None = None,
    cancel: Callable[[], bool] | None = None,
    progress: Callable[[int, int], None] | None = None,
    scratch_dir: str | None = None,
) -> dict[str, np.ndarray] | None:
    """``{channel: float32 values per cell}`` at the formula's radii and
    statistics, or ``None`` if cancelled."""
    from geofuse.fusion_helpers import aggregate_pixel_channels

    gvi_radii, ndvi_radii = formula.radii()
    n = len(grid.xy)
    out = {ch: np.full(n, np.nan, dtype=np.float32) for ch in formula.channels}
    stage_secs = {"vector_agg": 0.0, "raster_agg": 0.0}
    for lo in range(0, n, CHUNK_CELLS):
        hi = min(lo + CHUNK_CELLS, n)
        result = aggregate_pixel_channels(
            np.arange(lo, hi, dtype=np.int64),
            veg_src=sources["veg"],
            terrain_src=sources["terrain"],
            ndvi_src=sources["ndvi"],
            shared_gvi=True,
            gvi_radii=gvi_radii,
            ndvi_radii=ndvi_radii,
            utm_crs=grid.crs,
            all_points=True,
            point_xy_utm=grid.xy,
            entity_geoms_utm=[],
            max_workers=max_workers,
            cancel_callback=cancel,
            stage_secs=stage_secs,
            progress_callback=(
                None
                if progress is None
                else lambda done, _lo=lo: progress(_lo + done, n)
            ),
            cache_dir=scratch_dir,
        )
        if result is None:
            return None
        veg, ter, ndvi, gvi = result
        arrays = {"veg": veg, "terrain": ter, "gvi": gvi, "ndvi": ndvi}
        for ch in formula.channels:
            radius = formula.spec(ch)[0]
            ladder = ndvi_radii if ch == "ndvi" else gvi_radii
            out[ch][lo:hi] = arrays[ch][:, ladder.index(radius), formula.column(ch)]
    return out


def composite(
    formula: Formula, values: dict[str, np.ndarray], scaling: str
) -> np.ndarray:
    """The CGI of every cell, scaled as ``scaling`` says (:data:`SCALINGS`)."""
    if scaling not in SCALINGS:
        raise CgiMapError(f"scaling must be one of {list(SCALINGS)}, not {scaling!r}.")
    cgi = np.asarray(
        cgi_formulas.compute_cgi(formula.name, formula.params, values), dtype=np.float64
    )
    minmax = scaling == "minmax" or (scaling == "study" and formula.whole_grid_scaling)
    valid = ~np.isnan(cgi)
    if minmax and valid.any():
        lo, hi = float(cgi[valid].min()), float(cgi[valid].max())
        if hi > lo:
            cgi = cgi.copy()
            cgi[valid] = (cgi[valid] - lo) / (hi - lo)
    return cgi


# ────────────────────────────────────────────────────────────────────
# Coverage
# ────────────────────────────────────────────────────────────────────


def _raster_footprint(path: str, crs) -> Any:
    """The raster's bounds as a polygon in ``crs``."""
    import geopandas as gpd
    import rasterio
    from shapely.geometry import box

    with rasterio.open(path) as src:
        frame = gpd.GeoSeries([box(*src.bounds)], crs=src.crs)
    w, s, e, n = frame.total_bounds
    return frame.segmentize(max(e - w, n - s) / 100.0).to_crs(crs).iloc[0]


def coverage(
    grid: Grid,
    formula: Formula,
    values: dict,
    cgi: np.ndarray,
    sources: dict,
    ndvi_path: str,
) -> dict:
    """What the area's map rests on: per channel the share of cells with data
    at its radius; the share of the area grown by the NDVI radius inside the
    NDVI raster; the street-view samples within reach of the area."""
    n = len(grid.xy)
    report: dict[str, Any] = {
        "cells": int(n),
        "area_km2": round(float(grid.area.area) / 1e6, 4),
        "channels": {},
    }
    for ch in formula.channels:
        radius, stat, pct = formula.spec(ch)
        with_data = int(np.isfinite(values[ch]).sum())
        report["channels"][ch] = {
            "radius_m": radius,
            "stat": stat if stat != "percentile" else f"p{pct}",
            "cells_with_data": with_data,
            "share": round(with_data / n, 6) if n else None,
        }
    gvi_r, ndvi_r = formula.radii()
    if ndvi_r and isinstance(sources["ndvi"], dict):
        reach = grid.area.buffer(max(ndvi_r))
        inside = reach.intersection(_raster_footprint(ndvi_path, grid.crs)).area
        report["ndvi_extent_share"] = round(float(inside / reach.area), 6)
    veg = sources["veg"]
    if not isinstance(veg, dict) and gvi_r:
        import shapely

        pts = veg.to_crs(grid.crs).geometry.values
        reach = grid.area.buffer(max(gvi_r))
        shapely.prepare(reach)
        report["gvi_samples_in_reach"] = int(shapely.contains(reach, pts).sum())
    finite = int(np.isfinite(cgi).sum())
    report["cgi_cells"] = finite
    report["cgi_share"] = round(finite / n, 6) if n else None
    return report


def coverage_warnings(report: dict) -> list[str]:
    """Plain-language lines for every coverage figure below the threshold."""
    lines = []
    for ch, row in report["channels"].items():
        if row["share"] is not None and row["share"] < COVERAGE_WARN_SHARE:
            lines.append(
                f"{ch}: {row['share']:.1%} of cells have data within "
                f"{row['radius_m']} m."
            )
    share = report.get("ndvi_extent_share")
    if share is not None and share < 1.0:
        lines.append(
            f"The NDVI raster covers {share:.1%} of the area grown by the NDVI radius."
        )
    if report.get("gvi_samples_in_reach") == 0:
        lines.append("No street-view sample lies within reach of the area.")
    return lines


# ────────────────────────────────────────────────────────────────────
# The map
# ────────────────────────────────────────────────────────────────────


def generate(
    area_path: str,
    formula: Formula,
    output_path: str,
    *,
    ndvi_path: str,
    gvi_path: str,
    resolution_m: float | None = None,
    scaling: str = "study",
    area=None,
    grid: Grid | None = None,
    max_workers: int | None = None,
    cancel: Callable[[], bool] | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> dict | None:
    """Write the CGI map of ``area_path`` to ``output_path`` (GeoTIFF) and its
    ``*.json`` sidecar; returns the sidecar's content, or ``None`` if
    cancelled. ``resolution_m`` defaults to the study's CGI grid spacing;
    ``area`` / ``grid`` reuse ones already built (one grid serves every year).
    """
    from geofuse.crs_utils import (
        build_internal_overviews,
        write_band_statistics,
        write_cell_raster,
    )

    resolution = resolution_m or formula.grid_spacing_m
    if not resolution:
        raise CgiMapError("Give a resolution (the formula records no grid spacing).")
    if grid is None:
        if area is None:
            area = read_area(area_path)
        grid = cgi_grid(area, float(resolution))
    _log(
        "INFO",
        f"CGI map: {len(grid.xy):,} cells of {grid.spacing_m:g} m inside the area "
        f"· formula {formula.name}.",
    )
    sources = load_sources(ndvi_path, gvi_path, grid, formula)
    scratch = os.path.dirname(os.path.abspath(output_path))
    os.makedirs(scratch, exist_ok=True)
    values = channel_values(
        grid,
        formula,
        sources,
        max_workers=max_workers,
        cancel=cancel,
        progress=progress,
        scratch_dir=scratch,
    )
    if values is None:
        return None
    cgi = composite(formula, values, scaling)
    transform, height, width, row0, col0 = grid.window
    write_cell_raster(
        output_path,
        grid.rows - row0,
        grid.cols - col0,
        cgi.astype(np.float32),
        transform=transform,
        crs=grid.crs,
        height=height,
        width=width,
    )
    write_band_statistics(output_path)
    try:
        build_internal_overviews(output_path)
    except Exception as exc:
        _log("WARN", f"Overviews were not built: {exc}")
    report = coverage(grid, formula, values, cgi, sources, ndvi_path)
    for line in coverage_warnings(report):
        _log("WARN", f"Coverage: {line}")
    finite = cgi[np.isfinite(cgi)]
    summary = {
        "map": os.path.abspath(output_path),
        "formula": asdict(formula),
        "scaling": scaling,
        "minmax_scaled": scaling == "minmax"
        or (scaling == "study" and formula.whole_grid_scaling),
        "sources": {"area": area_path, "ndvi": ndvi_path, "gvi": gvi_path},
        "grid": {
            "crs_wkt": grid.crs.to_wkt(),
            "resolution_m": grid.spacing_m,
            "anchor": [0.0, 0.0],
            "height": height,
            "width": width,
        },
        "coverage": report,
        "cgi": {
            "min": float(finite.min()) if finite.size else None,
            "max": float(finite.max()) if finite.size else None,
            "mean": float(finite.mean()) if finite.size else None,
        },
    }
    with open(sidecar_path(output_path), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1, default=str)
    _log(
        "OK",
        f"CGI map written: {output_path} ({report['cgi_share']:.1%} of cells valued).",
    )
    return summary


def sidecar_path(map_path: str) -> str:
    """The ``*.json`` that describes a map."""
    return os.path.splitext(map_path)[0] + ".json"
