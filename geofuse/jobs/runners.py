"""Streamlit-free worker callables for the JobExecutor.

Each runner has the signature ``run_xxx(ctx, *args, **kwargs)``. The first
argument is always a :class:`~geofuse.jobs.subprocess_runner.SubprocJobContext`,
used for progress publication, heartbeats, and cancellation polling. Runners
never touch the ``JobStore`` directly and never import ``streamlit``.

These are direct lifts of the workers that used to live in ``ui/tabs/``:

* ``run_gvi``         ← ``_job_worker``         in ``ui/tabs/gvi.py``
* ``run_ndvi``        ← ``_ndvi_worker``        in ``ui/tabs/ndvi.py``
* ``run_ndvi_column`` ← ``_ndvi_column_worker`` in ``ui/tabs/ndvi.py``
* ``run_fusion``      ← ``_fusion_worker``      in ``ui/tabs/fusion.py``
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import threading
import time
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any

import geopandas as gpd
import numpy as np
import rasterio

from geofuse import JobCancelled
from geofuse import bayesian_index as _bayesian_index
from geofuse import cgi_formulas as _cgi_formulas
from geofuse import metric_intake, parallel
from geofuse import pdcor as _pdcor_mod
from geofuse import settings as _settings
from geofuse import spatial_scale_selection as _scale_selection
from geofuse.crs_utils import (
    default_geotiff_creation_options,
    raster_geographic_bounds,
    reproject_geodataframe_to_wgs84,
)
from geofuse.gvi import CAPTURE_STATUS_KEY, WINDOW_MISS_KEY, GVIEngine
from geofuse.jobs import (
    GVI_PROGRESS_MIN_ITEMS,
    GVI_PROGRESS_MIN_SECONDS,
    ProgressThrottle,
)
from geofuse.jobs import outer_splits as _outer
from geofuse.jobs.fusion_outputs import (
    _STANDALONE_CHANNEL_LABELS,
    _build_fusion_ledger,
    _comparator_family,
    _comparator_report,
    _compare_cgi_vs_standalone,
    _direction_sign,
    _exposure_splits,
    _fusion_stage_key,
    _fusion_stage_weight,
    _jsonsafe_results,
    _log_stage_timing,
    _negative_control_report,
    _posterior_summary,
    _specificity_report,
    _write_fusion_outputs,
    comparison_channel,
    paired_verdict,
    specificity_exposures,
    stage_timing_rows,
    write_entity_table,
)
from geofuse.jobs.stage_ledger import DONE, FAILED, RUNNING, SKIPPED
from geofuse.logger import get_logger
from geofuse.longitudinal import (
    GREENERY_CHANNELS,
)
from geofuse.longitudinal import MIXEDLM_METRICS as _LON_MIXEDLM_METRICS
from geofuse.longitudinal import (
    LongitudinalSpec,
)
from geofuse.longitudinal import (
    target_intake_columns as _longitudinal_target_intake_columns,
)
from geofuse.mixedlm_postscore import (
    compute_post_metrics as _compute_mixedlm_post_metrics,
)
from geofuse.ndvi import NDVIEngine, normalize_temporal_reducers
from geofuse.ndvi_chains import output_stems
from geofuse.jobs.subprocess_runner import SubprocJobContext as JobContext
from geofuse.raster_sampling import LAZY_RASTER_THRESHOLD_BYTES, LazyRasterArray
from geofuse.vector_io import read_vector_aliased_column, read_vector_subset
from geofuse.vision import get_best_device

_log_gvi = get_logger("GVI")
_log_ndvi = get_logger("NDVI")
_log_fusion = get_logger("FUSION")

# ────────────────────────────────────────────────────────────────────
# GVI engine cache (replaces @st.cache_resource _get_gvi_engine)
# ────────────────────────────────────────────────────────────────────

_engine_lock = threading.Lock()
_engine_cache: dict[tuple[str, str | None], GVIEngine] = {}


def _get_gvi_engine(model_path: str, api_key: str | None) -> GVIEngine:
    """Memoized GVIEngine. Expensive to build (loads model weights)."""
    key = (model_path, api_key)
    with _engine_lock:
        engine = _engine_cache.get(key)
        if engine is None:
            best_device = get_best_device()
            engine = GVIEngine(
                model_path=model_path, device=str(best_device), api_key=api_key
            )
            _engine_cache[key] = engine
        return engine


# ────────────────────────────────────────────────────────────────────
# GVI runner
# ────────────────────────────────────────────────────────────────────


def run_gvi(
    ctx: JobContext,
    *,
    fname: str,
    dataset_data: dict,
    init_args: dict,
    run_args: dict,
    output_dir: str,
    save_geotiff: bool,
    save_geojson: bool,
    gpu_lock: threading.Lock,
    save_gpkg: bool = True,
) -> dict:
    """Run a GVI analysis. Mirrors the previous ``_job_worker`` in ``ui/tabs/gvi.py``.

    Without a ``processed`` grid in ``dataset_data`` the sampling points are
    built here from ``raw``, ``run_args["step"]`` and ``run_args["buffer"]``,
    so the submitting process never holds them.
    """
    if dataset_data.get("processed") is None:
        from geofuse.core import gvi_sampling_points

        ctx.progress(status_text="Generating sampling grid...")
        dataset_data["processed"], dataset_data["meta"] = gvi_sampling_points(
            dataset_data["raw"],
            dataset_data.get("type") == "poly",
            float(run_args.get("buffer") or 0),
            float(run_args["step"]),
        )
        ctx.heartbeat()
    shard = run_args.get("shard")
    if shard:
        from geofuse.core import shard_mask

        processed = dataset_data["processed"]
        dataset_data["processed"] = processed[shard_mask(processed, *shard)]
    ctx.progress(status_text="Waiting for GPU...")
    with gpu_lock:
        if ctx.is_cancelled():
            return {"output_paths": []}

        ctx.progress(status_text="Initializing...")
        engine = _get_gvi_engine(init_args["model_path"], init_args.get("api_key"))

    current_accumulated = dataset_data["accumulated"]
    start_idx = len(current_accumulated)
    results_lock = threading.Lock()

    # Throttle progress so the JobStore lock stays cheap on big runs: emit at
    # the slower of every 500 images / every 15 s. The final point always
    # emits so the bar reaches 100 %.
    _throttle = ProgressThrottle(
        min_items=GVI_PROGRESS_MIN_ITEMS, min_seconds=GVI_PROGRESS_MIN_SECONDS
    )

    def on_progress(curr: int, total: int) -> None:
        if total <= 0:
            return
        if not _throttle.should_emit(curr, final=curr >= total):
            return
        ctx.progress(
            value=min(curr / total, 1.0),
            status_text=f"Processing ({curr}/{total})",
        )
        ctx.heartbeat()

    def on_result(res) -> None:
        with results_lock:
            dataset_data["accumulated"].append(res)

    def check_cancel() -> bool:
        return ctx.is_cancelled()

    def check_pause() -> bool:
        return bool(getattr(ctx, "is_paused", lambda: False)())

    # Publish the workload up front so the monitor can show scale / ETA.
    n_points = len(dataset_data["processed"])
    ctx.progress(
        status_text=f"Running — {n_points:,} sampling points",
        total_points=n_points,
        point_breakdown=[{"label": "all", "points": n_points}],
    )
    _log_gvi("INFO", f"Total sampling points to process: {n_points:,}")

    engine.run_analysis(
        dataset_data["processed"],
        step=run_args["step"],
        folder=output_dir,
        save_panos=run_args["save_panos"],
        save_masks=run_args["save_masks"],
        external_cache=dataset_data["cache_ref"],
        progress_callback=on_progress,
        result_callback=on_result,
        cancel_callback=check_cancel,
        start_index=start_idx,
        target_year=run_args.get("target_year"),
        max_year_diff=run_args.get("max_year_diff"),
        pause_callback=check_pause,
        month_window=_month_window(run_args),
        month_policy=run_args.get("month_policy") or "exclude",
        download_concurrency=run_args.get("download_concurrency"),
        batch_size=run_args.get("batch_size"),
        batch_wait_ms=run_args.get("batch_wait_ms"),
        precision=run_args.get("precision"),
        log_points=bool(run_args.get("log_points")),
    )

    if ctx.is_cancelled():
        return {"output_paths": []}

    out_name = gvi_output_name(fname, run_args)
    if shard:
        from geofuse.jobs.gvi_shards import write_shard

        stats = getattr(engine, "last_run_stats", None)
        paths = write_shard(
            {f"{out_name}_gvi": dataset_data["accumulated"]},
            dataset_data["processed"].crs,
            output_dir,
            f"{out_name}_gvi",
            shard,
            n_points,
            throughput=[stats],
            counts={f"{out_name}_gvi": point_counts(stats)},
        )
        ctx.progress(value=1.0, status_text="Shard written; the merge job finishes it")
        return {"output_paths": paths}

    if not dataset_data["accumulated"]:
        _log_gvi(
            "WARN",
            f"No panorama found at any of the {n_points:,} sampling points; "
            "no outputs written.",
        )
        ctx.progress(value=1.0, status_text="No panoramas found")
        return {"output_paths": []}

    ctx.progress(value=1.0, status_text="Writing outputs")

    target_year = run_args.get("target_year")
    output_paths, res_df = _write_gvi_outputs(
        accumulated=dataset_data["accumulated"],
        processed_crs=dataset_data["processed"].crs,
        meta=dataset_data.get("meta") or {},
        out_name=out_name,
        output_dir=output_dir,
        save_gpkg=save_gpkg,
        save_geotiff=save_geotiff,
        save_geojson=save_geojson,
        capture=_capture_settings(
            "recent" if target_year is None else "year", target_year, run_args
        ),
        throughput=getattr(engine, "last_run_stats", None),
        counts=point_counts(getattr(engine, "last_run_stats", None)),
    )
    dataset_data["results"] = res_df
    return {"output_paths": output_paths}


def gvi_output_name(fname: str, run_args: Mapping) -> str:
    """The name a GVI job's files start with. A specific-year run carries its
    year, so runs of one layer for different years can share a folder."""
    out_name = os.path.splitext(fname)[0]
    target_year = run_args.get("target_year")
    return out_name if target_year is None else f"{out_name}_{int(target_year)}"


def _write_gvi_outputs(
    *,
    accumulated: list,
    processed_crs,
    meta: dict,
    out_name: str,
    output_dir: str,
    save_gpkg: bool,
    save_geotiff: bool,
    save_geojson: bool,
    capture: dict | None = None,
    throughput: dict | None = None,
    counts: Mapping | None = None,
) -> tuple[list[str], gpd.GeoDataFrame]:
    """Write a GVI result set (GeoPackage / GeoJSON / per-cluster GeoTIFF).

    Shared by :func:`run_gvi` and :func:`run_gvi_column`; returns the written
    paths and the result GeoDataFrame (reprojected to the grid's planar CRS).
    ``capture`` holds the capture settings (:func:`_capture_settings`); with
    the run's point ``counts`` (:func:`point_counts`) and the counts of the
    captures sampled they go into the sidecar.
    """
    capture_summary = _capture_summary(accumulated, capture or {}, counts)
    res_df = gpd.GeoDataFrame(accumulated, crs=processed_crs)
    status = [c for c in (CAPTURE_STATUS_KEY, WINDOW_MISS_KEY) if c in res_df.columns]
    res_df = res_df.drop(columns=status)
    if "orig_index" in res_df.columns:
        res_df.set_index("orig_index", inplace=True)
        res_df.index.name = None
    if res_df.crs is None:
        res_df = res_df.set_crs("EPSG:4326")

    output_paths: list[str] = []
    grid_crs_wkt = meta.get("grid_crs_wkt")
    clusters = meta.get("clusters") or []

    # All GVI outputs land in the toolbox-selected planar CRS so cells stay
    # square in metres across the entire study area. Falls back to EPSG:4326
    # only when the runner is invoked without clustered-grid metadata
    # (direct API callers with point inputs + buffer=0).
    if grid_crs_wkt:
        res_df = res_df.to_crs(grid_crs_wkt)

    if save_gpkg:
        gpkg_path = os.path.join(output_dir, f"{out_name}_gvi.gpkg")
        res_df.to_file(gpkg_path, driver="GPKG", layer="gvi_samples")
        output_paths.append(gpkg_path)

    if save_geojson:
        gj_path = os.path.join(output_dir, f"{out_name}_gvi.geojson")
        reproject_geodataframe_to_wgs84(res_df).to_file(gj_path, driver="GeoJSON")
        output_paths.append(gj_path)
        if len(res_df) > 100_000:
            _log_gvi(
                "WARN",
                f"GeoJSON output is large ({len(res_df):,} points); "
                f"GeoPackage is preferred for re-reading.",
            )

    if save_geotiff:
        if not clusters:
            _log_gvi(
                "WARN",
                "GeoTIFF requested but no cluster metadata is available "
                "(e.g. point input with buffer=0); skipping. Use GeoPackage.",
            )
        else:
            tiles_dir = os.path.join(output_dir, f"{out_name}_gvi_tiles")
            os.makedirs(tiles_dir, exist_ok=True)
            has_cluster_col = "cluster_id" in res_df.columns
            index_entries: list[dict] = []
            for cluster in clusters:
                cid = int(cluster["cluster_id"])
                h = int(cluster["height"])
                w = int(cluster["width"])
                arr_veg = np.full((h, w), np.nan, dtype=np.float32)
                arr_ter = np.full((h, w), np.nan, dtype=np.float32)
                if has_cluster_col:
                    cdf = res_df[res_df["cluster_id"] == cid]
                    if not cdf.empty:
                        lr = (cdf["row"].to_numpy() - cluster["row_min"]).astype(int)
                        lc = (cdf["col"].to_numpy() - cluster["col_min"]).astype(int)
                        keep = (lr >= 0) & (lr < h) & (lc >= 0) & (lc < w)
                        lr = lr[keep]
                        lc = lc[keep]
                        arr_veg[lr, lc] = cdf["gvi_veg"].to_numpy()[keep]
                        arr_ter[lr, lc] = cdf["gvi_ter"].to_numpy()[keep]
                tile_path = os.path.join(tiles_dir, f"cluster_{cid:04d}.tif")
                # SPARSE_OK=TRUE drops all-NaN blocks — GVI tiles are largely
                # empty along street networks, so this is a significant
                # disk-size win on top of DEFLATE compression.
                with rasterio.open(
                    tile_path,
                    "w",
                    driver="GTiff",
                    height=h,
                    width=w,
                    count=2,
                    dtype=np.float32,
                    crs=grid_crs_wkt,
                    transform=cluster["transform"],
                    nodata=np.nan,
                    **default_geotiff_creation_options(np.float32, sparse=True),
                ) as dst:
                    dst.write(arr_veg, 1)
                    dst.set_band_description(1, "Veg")
                    dst.write(arr_ter, 2)
                    dst.set_band_description(2, "Ter")
                bounds_4326 = raster_geographic_bounds(tile_path)
                index_entries.append(
                    {
                        "cluster_id": cid,
                        "path": os.path.basename(tile_path),
                        "bbox_grid_crs": list(cluster["bbox_grid_crs"]),
                        "bounds_4326": (
                            list(bounds_4326) if bounds_4326 is not None else None
                        ),
                        "height": h,
                        "width": w,
                        "row_min": int(cluster["row_min"]),
                        "col_min": int(cluster["col_min"]),
                    }
                )
            index_path = os.path.join(tiles_dir, "tiles_index.json")
            with open(index_path, "w") as f:
                json.dump(
                    {
                        "grid_crs_wkt": grid_crs_wkt,
                        "step_m": meta.get("step_m"),
                        "anchor_x": meta.get("anchor_x"),
                        "anchor_y": meta.get("anchor_y"),
                        "tiles": index_entries,
                    },
                    f,
                    indent=2,
                )
            output_paths.append(tiles_dir)

    # Sidecar JSON next to the canonical GeoPackage for grid reconstruction.
    if save_gpkg and meta:
        sidecar_path = os.path.join(output_dir, f"{out_name}_gvi.json")
        with open(sidecar_path, "w") as f:
            json.dump(
                {
                    "grid_crs_wkt": grid_crs_wkt,
                    "step_m": meta.get("step_m"),
                    "anchor_x": meta.get("anchor_x"),
                    "anchor_y": meta.get("anchor_y"),
                    "distortion": meta.get("distortion"),
                    "choice_name": meta.get("choice_name"),
                    "n_clusters": len(clusters),
                    **capture_summary,
                    **({"throughput": throughput} if throughput else {}),
                },
                f,
                indent=2,
            )

    return output_paths, res_df


def _month_order(item: tuple[str, int]) -> tuple[bool, int]:
    key = item[0]
    return (not key.isdigit(), int(key) if key.isdigit() else 0)


def _month_window(run_args: Mapping) -> tuple[int, int] | None:
    window = run_args.get("month_window")
    return (int(window[0]), int(window[1])) if window else None


def _capture_settings(mode: str, target_year, run_args: Mapping) -> dict:
    """The capture rule a GVI result set was sampled with, for its sidecar."""
    window = _month_window(run_args)
    settings = {
        "capture_mode": mode,
        "target_year": None if target_year is None else int(target_year),
        "max_year_diff": run_args.get("max_year_diff"),
        "month_window": list(window) if window else None,
        "month_policy": (
            (run_args.get("month_policy") or "exclude") if window else None
        ),
    }
    if run_args.get("preset"):
        settings["preset"] = str(run_args["preset"])
    return settings


#: Sidecar point counts and the ``last_run_stats`` key each is read from.
_POINT_COUNTS = {
    "n_grid_points": "points",
    "n_sampled": "sampled",
    "n_no_panorama": "no_panorama",
    "n_no_capture_in_window": "no_capture_in_window",
    "n_no_capture_in_year_window": "no_capture_in_year_window",
    "n_no_capture_in_month_window": "no_capture_in_month_window",
    "n_failed": "failed",
}


def point_counts(stats: Mapping | None) -> dict | None:
    """A run's sidecar point counts from the engine's ``last_run_stats``;
    ``None`` when the stats do not count the points' outcomes."""
    if not stats or "sampled" not in stats:
        return None
    return {name: int(stats.get(key, 0)) for name, key in _POINT_COUNTS.items()}


def _capture_summary(
    accumulated: list, capture: Mapping, counts: Mapping | None = None
) -> dict:
    """Capture settings plus counts of the points and the captures sampled.

    ``counts`` are the run's :func:`point_counts`; without them only
    ``n_sampled`` is known, from the results. ``capture_years`` /
    ``capture_months`` count the sampled points by the year / month of the
    capture used (``"unknown"`` when it had no date), so each sums to
    ``n_sampled``.
    """
    from collections import Counter

    sampled = [r for r in accumulated if r.get("gvi_veg") is not None]
    years: Counter = Counter()
    months: Counter = Counter()
    for r in sampled:
        date = r.get("pano_date") or ""
        year, _, month = str(date).partition("-")
        years[year if year.isdigit() else "unknown"] += 1
        months[str(int(month)) if month.isdigit() else "unknown"] += 1
    return {
        **dict(capture),
        **(dict(counts) if counts else {"n_sampled": len(sampled)}),
        "capture_years": dict(sorted(years.items())),
        "capture_months": dict(sorted(months.items(), key=_month_order)),
    }


def column_years(raw: gpd.GeoDataFrame, date_column: str):
    """``(rows in EPSG:4326 with a _year column, the years, the grid CRS)``.

    The grid CRS is chosen once from the whole dataset, before any split by
    year, so every year's grid shares one planar CRS and aligns.
    """
    from geofuse.crs_utils import select_grid_crs_with_warning
    from geofuse.longitudinal import parse_date_column

    gdf_4326 = (
        raw
        if raw.crs is not None and raw.crs.is_geographic
        else raw.to_crs("EPSG:4326")
    ).copy()
    parsed = parse_date_column(gdf_4326[date_column])
    gdf_4326["_year"] = parsed.dt.year
    gdf_4326 = gdf_4326.dropna(subset=["_year"])
    if gdf_4326.empty:
        raise ValueError(f"No valid years could be parsed from column '{date_column}'.")
    gdf_4326["_year"] = gdf_4326["_year"].astype(int)
    grid_crs, _distortion, _choice = select_grid_crs_with_warning(
        gdf_4326, _log_gvi, role="Grid CRS"
    )
    return gdf_4326, sorted(gdf_4326["_year"].unique()), grid_crs


def year_grid(gdf_4326, year: int, buffer_m: float, step, grid_crs):
    """One year's sampling points and their grid metadata (``None`` for bare
    points)."""
    from geofuse.core import generate_clustered_grid

    year_gdf = gdf_4326[gdf_4326["_year"] == year].drop(columns=["_year"])
    is_poly = year_gdf.geometry.iloc[0].geom_type in ("Polygon", "MultiPolygon")
    if is_poly or buffer_m > 0:
        return generate_clustered_grid(
            year_gdf, buffer_m=buffer_m, step_m=float(step), grid_crs=grid_crs
        )
    return year_gdf.copy(), None


def run_gvi_column(
    ctx: JobContext,
    *,
    fname: str,
    dataset_data: dict,
    date_column: str,
    init_args: dict,
    run_args: dict,
    output_dir: str,
    save_geotiff: bool,
    save_geojson: bool,
    gpu_lock: threading.Lock,
    save_gpkg: bool = True,
) -> dict:
    """Run one GVI analysis per year present in ``date_column``.

    The input is split by year; each year is processed as a standalone GVI job
    over only that year's features, with ``target_year`` set to that year so
    every sampling point uses the Street View capture nearest it. The grid CRS
    is chosen once from the whole dataset — before the split — so all years'
    grids share one planar CRS and align. Results land in a
    ``{name}_temporal_gvi/`` folder, one set of files per year.
    """
    gdf_4326, unique_years, grid_crs = column_years(dataset_data["raw"], date_column)
    n_years = len(unique_years)
    shard = run_args.get("shard")

    base_name = os.path.splitext(fname)[0]
    job_folder = os.path.join(output_dir, f"{base_name}_temporal_gvi")
    os.makedirs(job_folder, exist_ok=True)

    ctx.progress(status_text="Waiting for GPU...")
    with gpu_lock:
        if ctx.is_cancelled():
            return {"output_paths": []}
        ctx.progress(status_text="Initializing...")
        engine = _get_gvi_engine(init_args["model_path"], init_args.get("api_key"))

    step = run_args["step"]
    buffer_m = float(run_args.get("buffer", 0) or 0)
    max_year_diff = run_args.get("max_year_diff")
    output_paths: list[str] = [job_folder]

    def check_cancel() -> bool:
        return ctx.is_cancelled()

    def check_pause() -> bool:
        return bool(getattr(ctx, "is_paused", lambda: False)())

    # Build every year's sampling grid up front so the monitor can report the
    # true total workload (and the per-year split) before any downloading
    # starts — otherwise the scale of the run is only known at the very end.
    ctx.progress(status_text=f"Generating sampling grids for {n_years} year(s)...")
    plans: list[tuple[int, object, object]] = []
    for year in unique_years:
        if ctx.is_cancelled():
            return {"output_paths": output_paths}
        pts, meta = year_grid(gdf_4326, year, buffer_m, step, grid_crs)
        if shard:
            from geofuse.core import shard_mask

            pts = pts[shard_mask(pts, *shard)]
        plans.append((year, pts, meta))
        ctx.progress(status_text=f"Generated grid for {year}: {len(pts):,} points")
        ctx.heartbeat()

    breakdown = [{"label": str(y), "points": int(len(p))} for y, p, _ in plans]
    total_points = sum(b["points"] for b in breakdown)
    ctx.progress(
        status_text=f"Running — {total_points:,} points across {n_years} year(s)",
        total_points=total_points,
        point_breakdown=breakdown,
    )
    _log_gvi(
        "INFO",
        f"Total sampling points: {total_points:,} across {n_years} year(s) — "
        + ", ".join(f"{b['label']}: {b['points']:,}" for b in breakdown),
    )

    # One throttle across all years, keyed on the overall point count, so the
    # cadence is the slower of every 500 images / every 15 s regardless of how
    # the work is split by year.
    _throttle = ProgressThrottle(
        min_items=GVI_PROGRESS_MIN_ITEMS, min_seconds=GVI_PROGRESS_MIN_SECONDS
    )

    done_points = 0
    shard_results: dict[str, list] = {}
    shard_stats: list = []
    shard_counts: dict[str, dict | None] = {}
    for idx, (year, pts, meta) in enumerate(plans):
        if ctx.is_cancelled():
            return {"output_paths": output_paths}

        # Weight the bar by real point counts, so a year with 10x the points
        # takes 10x the bar — a far better ETA than equal-weighting years.
        base_done = done_points

        def on_progress(curr: int, total: int, _b=base_done, _y=year) -> None:
            if total <= 0 or total_points <= 0:
                return
            overall = _b + curr
            if not _throttle.should_emit(overall, final=overall >= total_points):
                return
            ctx.progress(
                value=min(overall / total_points, 1.0),
                status_text=f"Year {_y} ({curr:,}/{total:,}) — "
                f"{overall:,}/{total_points:,} overall",
            )
            ctx.heartbeat()

        accumulated: list = []
        results_lock = threading.Lock()

        def on_result(res, _acc=accumulated, _lock=results_lock) -> None:
            with _lock:
                _acc.append(res)

        ctx.progress(
            status_text=f"Processing year {idx + 1}/{n_years}: {year} "
            f"({len(pts):,} points)"
        )
        engine.run_analysis(
            pts,
            step=step,
            folder=job_folder,
            save_panos=run_args["save_panos"],
            save_masks=run_args["save_masks"],
            external_cache=dataset_data["cache_ref"],
            progress_callback=on_progress,
            result_callback=on_result,
            cancel_callback=check_cancel,
            target_year=int(year),
            max_year_diff=max_year_diff,
            pause_callback=check_pause,
            month_window=_month_window(run_args),
            month_policy=run_args.get("month_policy") or "exclude",
            download_concurrency=run_args.get("download_concurrency"),
            batch_size=run_args.get("batch_size"),
            batch_wait_ms=run_args.get("batch_wait_ms"),
            precision=run_args.get("precision"),
            log_points=bool(run_args.get("log_points")),
        )
        done_points += len(pts)
        if ctx.is_cancelled():
            return {"output_paths": output_paths}
        stats = getattr(engine, "last_run_stats", None)
        if shard:
            shard_results[f"{base_name}_{year}_gvi"] = accumulated
            shard_stats.append(stats)
            shard_counts[f"{base_name}_{year}_gvi"] = point_counts(stats)
            continue
        if not accumulated:
            _log_gvi("WARN", f"Year {year}: no results produced.")
            continue

        paths, _res_df = _write_gvi_outputs(
            accumulated=accumulated,
            processed_crs=pts.crs,
            meta=meta or {},
            out_name=f"{base_name}_{year}",
            output_dir=job_folder,
            save_gpkg=save_gpkg,
            save_geotiff=save_geotiff,
            save_geojson=save_geojson,
            capture=_capture_settings("column", year, run_args),
            throughput=stats,
            counts=point_counts(stats),
        )
        output_paths.extend(paths)

    if shard:
        from geofuse.jobs.gvi_shards import write_shard

        crs = plans[0][1].crs if plans else "EPSG:4326"
        output_paths.extend(
            write_shard(
                shard_results,
                crs,
                job_folder,
                f"{base_name}_gvi",
                shard,
                total_points,
                throughput=shard_stats,
                counts=shard_counts,
            )
        )
        ctx.progress(value=1.0, status_text="Shard written; the merge job finishes it")
        return {"output_paths": output_paths}

    ctx.progress(value=1.0, status_text="Completed")
    return {"output_paths": output_paths}


# ────────────────────────────────────────────────────────────────────
# NDVI runners
# ────────────────────────────────────────────────────────────────────


def _ndvi_on_progress_factory(
    ctx: JobContext, base_offset: float = 0.0, span: float = 1.0
):
    """Build a callback that maps NDVIEngine progress dicts → ``ctx.progress``."""

    def on_ndvi_progress(d: Mapping[str, object]) -> None:
        extras: dict[str, Any] = {}
        prog_value = None
        status_text = None
        if "sub_progress" in d:
            prog_value = base_offset + span * float(d["sub_progress"])  # type: ignore[arg-type]
        if "phase" in d:
            status_text = str(d["phase"])
        if "tiles" in d:
            t = d["tiles"]
            if isinstance(t, tuple) and len(t) == 2:
                k, n = int(t[0]), int(t[1])
                if n > 0:
                    extras["ndvi_tile_bracket"] = f"[{k}/{n}]"
        if d.get("clear_bracket"):
            extras["ndvi_tile_bracket"] = None
        if prog_value is not None or status_text is not None or extras:
            ctx.progress(value=prog_value, status_text=status_text, **extras)
        ctx.heartbeat()

    return on_ndvi_progress


def _ndvi_output_paths(
    folder: str,
    output_name: str,
    temporal_reducers: Sequence[str],
    *,
    chains: Sequence[Mapping] | None = None,
    save_geotiff: bool,
    save_gpkg: bool,
    save_geojson: bool,
    save_cluster_tiles: bool,
) -> list[str]:
    """Existing files of one NDVI download, every statistic (or every
    aggregation chain) in turn."""
    paths: list[str] = []
    stems = output_stems(
        output_name, normalize_temporal_reducers(temporal_reducers), chains or ()
    )
    for base in stems.values():
        stem = os.path.join(folder, base)
        for suffix, enabled in (
            ("_ndvi.tif", save_geotiff),
            ("_ndvi.gpkg", save_gpkg),
            ("_ndvi.geojson", save_geojson),
            ("_ndvi.json", True),
        ):
            if enabled and os.path.exists(stem + suffix):
                paths.append(stem + suffix)
        if save_cluster_tiles and os.path.isdir(stem + "_ndvi_tiles"):
            paths.append(stem + "_ndvi_tiles")
    return paths


def run_ndvi(
    ctx: JobContext,
    *,
    fname: str,
    dataset_data: dict,
    start_date: str,
    end_date: str,
    cloud_pct: int,
    resolution: int,
    buffer_m: int,
    output_name: str,
    output_dir: str,
    save_geotiff: bool,
    save_geojson: bool,
    save_gpkg: bool = False,
    save_cluster_tiles: bool = False,
    satellite: str = "auto",
    coverage_rescue: bool = True,
    temporal_reducers: Sequence[str] = ("median",),
    water_mask: bool = False,
    cloud_handling: str = "scene_filter",
    reflectance: str = "surface",
    substitute_2012: bool = False,
    preset: str | None = None,
    ee_project: str | None = None,
    chains: Sequence[Mapping] | None = None,
) -> dict:
    """Run NDVI for a single date range, one set of files per statistic
    (or per aggregation chain, when ``chains`` are given).

    Both ends of the range are included: the engine is called with
    ``end_inclusive=True``, so a range ending 30 September keeps that day.
    ``ee_project`` is the Earth Engine project to initialise with (``None``:
    the one Earth Engine finds in its own configuration).
    """
    from geofuse.crs_utils import buffer_gdf_union_metres

    ctx.progress(status_text="Initializing Earth Engine...")
    engine = NDVIEngine(project_id=ee_project)
    geometry = buffer_gdf_union_metres(dataset_data["raw"], buffer_m)

    on_progress = _ndvi_on_progress_factory(ctx)

    def check_cancel() -> bool:
        # The engine polls this at safe points (between tiles, around retries),
        # so blocking here pauses the download without dropping queued tiles.
        if hasattr(ctx, "wait_while_paused"):
            ctx.wait_while_paused()
        return ctx.is_cancelled()

    result = engine.download_and_process(
        geometry=geometry,
        start_date=start_date,
        end_date=end_date,
        output_name=output_name,
        cloud_max=cloud_pct,
        resolution=resolution,
        folder=output_dir,
        cancel_callback=check_cancel,
        ndvi_progress_callback=on_progress,
        write_geotiff=save_geotiff,
        write_geojson=save_geojson,
        write_geopackage=save_gpkg,
        write_cluster_tiles=save_cluster_tiles,
        satellite=satellite,
        coverage_rescue=coverage_rescue,
        temporal_reducers=temporal_reducers,
        water_mask=water_mask,
        cloud_handling=cloud_handling,
        reflectance=reflectance,
        substitute_2012=substitute_2012,
        preset=preset,
        end_inclusive=True,
        chains=chains,
    )

    if result.get("status") == "cancelled":
        return {"output_paths": []}
    if result.get("status") != "success":
        raise RuntimeError(result.get("message", "NDVI run failed"))

    output_paths = _ndvi_output_paths(
        output_dir,
        output_name,
        temporal_reducers,
        chains=chains,
        save_geotiff=save_geotiff,
        save_gpkg=save_gpkg,
        save_geojson=save_geojson,
        save_cluster_tiles=save_cluster_tiles,
    )

    ctx.progress(value=1.0, status_text="Completed")
    return {"output_paths": output_paths}


def _column_years(
    raw: gpd.GeoDataFrame,
    date_column: str,
    season_start_month: int,
    season_end_month: int,
) -> tuple[gpd.GeoDataFrame, list[tuple[int, gpd.GeoDataFrame, str, str]]]:
    """``(features with a year, [(year, its features, first day, last day)])``
    of a per-year NDVI job; a year's window runs over its season months."""
    import calendar

    from geofuse.longitudinal import parse_date_column

    gdf = raw.copy()
    parsed = parse_date_column(gdf[date_column])
    gdf["_year"] = parsed.dt.year
    gdf = gdf.dropna(subset=["_year"])
    if gdf.empty:
        raise ValueError(f"No valid years could be parsed from column '{date_column}'.")
    gdf["_year"] = gdf["_year"].astype(int)
    years = []
    for year in sorted(gdf["_year"].unique()):
        last_day = calendar.monthrange(int(year), int(season_end_month))[1]
        years.append(
            (
                int(year),
                gdf[gdf["_year"] == year].drop(columns=["_year"]),
                f"{year:04d}-{season_start_month:02d}-01",
                f"{year:04d}-{season_end_month:02d}-{last_day:02d}",
            )
        )
    return gdf, years


def record_ndvi_cache(
    *,
    fname: str,
    dataset_data: dict,
    cloud_pct: int,
    resolution: int,
    buffer_m: int,
    start_date: str | None = None,
    end_date: str | None = None,
    output_name: str | None = None,
    date_column: str | None = None,
    season_start_month: int = 6,
    season_end_month: int = 9,
    satellite: str = "auto",
    temporal_reducers: Sequence[str] = ("median",),
    water_mask: bool = False,
    cloud_handling: str = "scene_filter",
    reflectance: str = "surface",
    substitute_2012: bool = False,
    chains: Sequence[Mapping] | None = None,
    **_other,
) -> dict[str, int]:
    """Record the tile workspaces an NDVI job cached before workspaces
    carried records, from the arguments :func:`run_ndvi` or
    :func:`run_ndvi_column` ran with, so later runs over a smaller study area
    reuse them (:meth:`~geofuse.ndvi.NDVIEngine.record_workspaces`). Returns
    how many outputs were ``recorded``, ``already recorded`` or ``not cached``.
    """
    from collections import Counter

    from geofuse.crs_utils import buffer_gdf_union_metres

    engine = NDVIEngine.without_earth_engine()
    common = {
        "cloud_max": cloud_pct,
        "resolution": resolution,
        "satellite": satellite,
        "temporal_reducers": temporal_reducers,
        "water_mask": water_mask,
        "cloud_handling": cloud_handling,
        "reflectance": reflectance,
        "substitute_2012": substitute_2012,
        "end_inclusive": True,
        "chains": chains,
    }
    counts: Counter = Counter()
    try:
        if date_column:
            gdf, years = _column_years(
                dataset_data["raw"], date_column, season_start_month, season_end_month
            )
            crs_override = NDVIEngine.compute_export_crs(gdf)
            base_name = os.path.splitext(fname)[0]
            for year, year_gdf, start_d, end_d in years:
                counts.update(
                    engine.record_workspaces(
                        buffer_gdf_union_metres(year_gdf, buffer_m),
                        start_d,
                        end_d,
                        f"{base_name}_{year}",
                        crs_override=crs_override,
                        **common,
                    ).values()
                )
        else:
            counts.update(
                engine.record_workspaces(
                    buffer_gdf_union_metres(dataset_data["raw"], buffer_m),
                    start_date,
                    end_date,
                    output_name,
                    **common,
                ).values()
            )
    finally:
        engine.tile_cache.close()
    return dict(counts)


def run_ndvi_column(
    ctx: JobContext,
    *,
    fname: str,
    dataset_data: dict,
    date_column: str,
    season_start_month: int,
    season_end_month: int,
    cloud_pct: int,
    resolution: int,
    buffer_m: int,
    output_dir: str,
    save_geotiff: bool,
    save_geojson: bool,
    save_gpkg: bool = False,
    save_cluster_tiles: bool = False,
    satellite: str = "auto",
    coverage_rescue: bool = True,
    temporal_reducers: Sequence[str] = ("median",),
    water_mask: bool = False,
    cloud_handling: str = "scene_filter",
    reflectance: str = "surface",
    substitute_2012: bool = False,
    preset: str | None = None,
    ee_project: str | None = None,
    chains: Sequence[Mapping] | None = None,
) -> dict:
    """Run one NDVI raster per year present in ``date_column``.

    The input is split by year; each year is processed as a standalone NDVI
    job over only that year's features, composited across the whole
    growing-season months ``[season_start_month, season_end_month]`` of that
    year, last day of the end month included. The export
    CRS is chosen once from the whole dataset — before the split — so every
    year's raster snaps to the same global pixel grid and the outputs align.
    Results land in a ``{name}_temporal_ndvi/`` folder, one set of files per
    year (``{name}_{year}_ndvi.tif`` plus optional GeoPackage/GeoJSON) and
    temporal statistic (``{name}_{year}_max_ndvi.tif`` for ``max``), or
    aggregation chain (``{name}_{year}_{chain}_ndvi.tif``).
    """
    from geofuse.crs_utils import buffer_gdf_union_metres

    gdf, years = _column_years(
        dataset_data["raw"], date_column, season_start_month, season_end_month
    )
    n_years = len(years)

    # CRS chosen once from the whole dataset so every per-year raster aligns.
    crs_override = NDVIEngine.compute_export_crs(gdf)

    base_name = os.path.splitext(fname)[0]
    job_folder = os.path.join(output_dir, f"{base_name}_temporal_ndvi")
    os.makedirs(job_folder, exist_ok=True)

    engine = NDVIEngine(project_id=ee_project)
    output_paths: list[str] = [job_folder]

    def check_cancel() -> bool:
        # Blocking here pauses the Earth Engine download at a tile boundary;
        # queued tiles are untouched and resume where they left off.
        if hasattr(ctx, "wait_while_paused"):
            ctx.wait_while_paused()
        return ctx.is_cancelled()

    for idx, (year, year_gdf, start_d, end_d) in enumerate(years):
        if ctx.is_cancelled():
            return {"output_paths": output_paths}
        # Safe pause point: hold between years so a resume continues with the
        # next year rather than dropping it.
        if hasattr(ctx, "wait_while_paused"):
            ctx.wait_while_paused()
        if ctx.is_cancelled():
            return {"output_paths": output_paths}

        geometry = buffer_gdf_union_metres(year_gdf, buffer_m)
        output_name = f"{base_name}_{year}"

        ctx.progress(
            status_text=f"Processing year {idx + 1}/{n_years}: {year} "
            f"({start_d} → {end_d})"
        )
        span = 1.0 / max(n_years, 1)
        base = idx / max(n_years, 1)
        on_progress = _ndvi_on_progress_factory(ctx, base_offset=base, span=span)

        result = engine.download_and_process(
            geometry=geometry,
            start_date=start_d,
            end_date=end_d,
            output_name=output_name,
            cloud_max=cloud_pct,
            resolution=resolution,
            folder=job_folder,
            cancel_callback=check_cancel,
            ndvi_progress_callback=on_progress,
            write_geotiff=save_geotiff,
            write_geojson=save_geojson,
            write_geopackage=save_gpkg,
            write_cluster_tiles=save_cluster_tiles,
            satellite=satellite,
            coverage_rescue=coverage_rescue,
            crs_override=crs_override,
            temporal_reducers=temporal_reducers,
            water_mask=water_mask,
            cloud_handling=cloud_handling,
            reflectance=reflectance,
            substitute_2012=substitute_2012,
            preset=preset,
            end_inclusive=True,
            chains=chains,
        )
        if result.get("status") == "cancelled":
            return {"output_paths": output_paths}
        if result.get("status") != "success":
            _log_ndvi("WARN", f"Year {year} failed: {result.get('message')}")
            continue

        output_paths.extend(
            _ndvi_output_paths(
                job_folder,
                output_name,
                temporal_reducers,
                chains=chains,
                save_geotiff=save_geotiff,
                save_gpkg=save_gpkg,
                save_geojson=save_geojson,
                save_cluster_tiles=save_cluster_tiles,
            )
        )

    ctx.progress(value=1.0, status_text="Completed")
    return {"output_paths": output_paths}


# ────────────────────────────────────────────────────────────────────
# Fusion runner
# ────────────────────────────────────────────────────────────────────


_STUDY_NAME_UNSAFE = re.compile(r"[^A-Za-z0-9_.-]+")


def _fmt_or_na(value: Any, spec: str) -> str:
    """``value`` formatted with ``spec`` for a log line, or ``n/a`` when it is
    missing or not a finite number."""
    try:
        fv = float(value)
    except (TypeError, ValueError):
        return "n/a"
    return format(fv, spec) if np.isfinite(fv) else "n/a"


def _paired_family_headline(family: list[dict], channel: str | None) -> dict | None:
    """Holm-correct the CGI-vs-standalone family in place and pick its headline.

    Each entry gains ``p_value_holm`` (``None`` where its own p-value is
    missing), ``family_size`` and a held-out ``verdict``
    (:func:`paired_verdict`). The headline is the entry for ``channel``, the
    channel chosen on the train+val pool (:func:`comparison_channel`), so the
    test rows never pick the channel they then judge; ``None`` when that
    channel has no entry.
    """
    from .. import statistical_testing as _stats_mod

    holm = _stats_mod.holm_bonferroni([d.get("p_value") for d in family])
    for d, hp in zip(family, holm, strict=True):
        d["p_value_holm"] = None if hp != hp else float(hp)
        d["family_size"] = len(family)
        d["verdict"] = paired_verdict(d)
    head = next((d for d in family if d.get("standalone_channel") == channel), None)
    if head is not None:
        head["selected_on"] = "train_val"
    return head


def _fixed_scale(fixed_iqr: dict | None, name: str, default: float | None):
    """The per-IQR increment of exposure ``name``: its ``fixed_iqr`` entry,
    else ``default`` (``exposure_iqr``)."""
    value = (fixed_iqr or {}).get(name)
    return default if value is None else float(value)


def _raw_exposures(
    engine: Any, standalones, standalones_bundle: dict, comparators_report: dict
) -> dict:
    """The exposures whose raw-unit slopes the first split reports next to the
    CGI's: every standalone at its reported params and every scored
    comparator (none for a panel)."""
    from geofuse.fusion import comparator_mode

    out = {}
    for ch in standalones or []:
        bundle = standalones_bundle.get(ch) or {}
        params = bundle.get("averaged_params") or bundle.get("best_params")
        if params:
            out[ch] = (ch, params)
    if not engine.is_panel:
        for name in comparators_report or {}:
            out[name] = (comparator_mode(name), {"comparator": name})
    return out


def _log_weighted(report: dict | None, label: str) -> None:
    """One line on the weighted held-out estimates: the weights' Kish
    effective size, the rows they left out and the weighted slope."""
    if not report:
        return
    if report.get("skipped"):
        reason = (
            "need one row per entity"
            if report["skipped"] == "longitudinal"
            else f"found no column '{report.get('weight_column')}' in the target"
        )
        _log_fusion("WARN", f"[{label}] Weighted estimates {reason}; skipped.")
        return
    slope = ((report.get("slopes") or {}).get("cgi") or {}).get("target") or {}
    _log_fusion(
        "OK",
        f"[{label}] Weighted by '{report.get('weight_column')}' on the held-out "
        f"rows: Kish n_eff {_fmt_or_na(report.get('n_eff'), ',.0f')} of "
        f"{report.get('n_test')}, {report.get('n_dropped')} without a usable "
        f"weight; weighted β {_fmt_or_na(slope.get('beta'), '+.4f')} "
        f"[{_fmt_or_na(slope.get('ci_low'), '+.4f')}, "
        f"{_fmt_or_na(slope.get('ci_high'), '+.4f')}].",
    )


def _log_spatial_plus(report: dict, label: str) -> None:
    """One line on the held-out Spatial+ slope of the CGI per criterion."""
    for row in report.get("slopes") or []:
        if row["exposure"] != "cgi" or row["role"] != "target":
            continue
        unit = row.get("per_sd0") or {}
        _log_fusion(
            "OK",
            f"[{label}] Spatial+ ({row['criterion']}"
            + (", check" if row["check"] else "")
            + f", {report.get('n_groups')} groups): held-out slope per SD0 "
            f"{_fmt_or_na(unit.get('estimate'), '+.4f')} "
            f"[{_fmt_or_na(unit.get('ci_low'), '+.4f')}, "
            f"{_fmt_or_na(unit.get('ci_high'), '+.4f')}], "
            f"p {_fmt_or_na(row.get('p_value'), '.3g')}, edf "
            f"{_fmt_or_na(row.get('edf'), '.1f')}.",
        )


def _run_outer_splits(
    engine: Any,
    *,
    k_splits: int,
    split_seed: int,
    split_kwargs: dict,
    fit_kwargs: dict,
    headline_params: dict,
    metric: str,
    first_split: dict,
    standalones: list[str],
    comparators: list[str],
    comparators_primary: list[str],
    outer_comparators: str,
    n_effects_boot: int,
    n_perm: int,
    n_paired: int,
    stage_key: str,
    stage: Any,
    stage_progress: Any,
    ctx: Any,
    label: str,
    specificity: bool = False,
    specificity_exposures: dict | None = None,
    ladder: "list[float | None] | None" = None,
    primary_scale: float | None = None,
    report: str = "full",
    fixed_iqr: dict | None = None,
    raw_exposures: dict | None = None,
    scale_profiles: "list[dict] | None" = None,
    bandwidths: "list[dict] | None" = None,
) -> dict | None:
    """The first split's results and ``k_splits − 1`` repeats, summarised.

    The first split's rows come from the run's own reports (its comparators
    reduced to the ones every split scores); the repeats from
    :func:`geofuse.jobs.outer_splits.repeat`, which also redo the specificity
    contrast when ``specificity`` is set. The engine is put back on the first
    split afterwards. A failure is logged and the run continues. A cancel
    during the stage ends the run as cancelled; fewer completed splits than
    ``k_splits`` mark the stage failed with a WARN, and the report says
    ``complete: False``. ``ladder`` lists the other pattern scales (and
    ``None``) whose slopes every split, the first included, also reports
    (:func:`geofuse.jobs.outer_splits.scale_rows`); the summary's Holm families
    use ``primary_scale``'s rows. ``report`` is the repeats' report
    (:data:`geofuse.jobs.outer_splits.OUTER_REPORTS`). Every split's exposure
    distributions (the scales of its raw-unit rows) are listed under
    ``distributions``. Returns ``{k, seeds, comparators, report, splits,
    summary, distributions, complete}``.
    """
    stage(stage_key, RUNNING)
    scored = set(
        _outer.scored_comparators(comparators, comparators_primary, outer_comparators)
    )
    primary = set(comparators_primary or comparators)
    distributions = [
        {"split": 0, "seed": int(split_seed), **r}
        for r in _outer.distribution_rows(first_split.get("raw"))
        if r["exposure"] == "cgi" or r["exposure"] in set(standalones) | scored
    ]
    try:
        rows = []
        info = _outer.split_info(engine)
        for r in _outer.split_rows(
            effects_test=(first_split.get("effects") or {}).get("test"),
            slope_test=engine.compute_partial_slopes(headline_params).get("test"),
            channel_paired=first_split.get("channel_paired"),
            comparator_paired=[
                r
                for r in first_split.get("comparator_paired") or []
                if r.get("comparator") in scored
            ],
            negative_controls=first_split.get("negative_controls"),
            posterior=first_split.get("posterior"),
            specificity=first_split.get("specificity"),
            raw=first_split.get("raw"),
            raw_keep=set(standalones) | scored,
            weighted=first_split.get("weighted"),
        ) + _outer.spatial_plus_rows(
            first_split.get("spatial_plus"), set(standalones) | scored
        ):
            r.update(split=0, seed=int(split_seed), **info)
            if r["quantity"] == "cgi_minus_comparator" or r.get("kind") == "comparator":
                r["primary"] = r["exposure"] in primary

            rows.append(r)
        if ladder:
            for r in _outer.scale_rows(
                engine,
                headline_params,
                ladder,
                n_boot=n_paired,
                exposures=specificity_exposures,
                label=label,
                raw_exposures=raw_exposures,
                raw_keep=set(standalones) | scored,
                fixed_iqr=fixed_iqr,
            ):
                r.update(split=0, seed=int(split_seed), **info)
                if r.get("kind") == "comparator":
                    r["primary"] = r["exposure"] in primary
                rows.append(r)

        def _progress(k: int) -> None:
            stage_progress(stage_key, k / k_splits, f"split {k + 1:,}/{k_splits:,}")
            ctx.progress(status_text=f"[{label}] Held-out split {k + 1}/{k_splits}...")

        rows += _outer.repeat(
            engine,
            k_splits=k_splits,
            split_seed=split_seed,
            split_kwargs=split_kwargs,
            fit_kwargs=fit_kwargs,
            metric=metric,
            standalones=standalones,
            comparators=comparators,
            comparators_primary=comparators_primary,
            outer_comparators=outer_comparators,
            n_effects_boot=n_effects_boot,
            n_perm=n_perm,
            n_paired=n_paired,
            log=lambda level, msg: _log_fusion(level, f"[{label}] {msg}"),
            progress=_progress,
            cancelled=ctx.is_cancelled,
            specificity=specificity,
            ladder=ladder,
            report=report,
            fixed_iqr=fixed_iqr,
            distributions=distributions,
            scale_profiles=scale_profiles,
            bandwidths=bandwidths,
        )
        if ctx.is_cancelled():
            raise JobCancelled("Repeated held-out splits cancelled by user.")
    except JobCancelled:
        raise
    except Exception as exc:
        _log_fusion(
            "WARN",
            f"[{label}] Repeated held-out splits failed: {exc}. The run continues "
            "with the first split's results.",
        )
        stage(stage_key, FAILED, str(exc))
        rows = None
    finally:
        engine._active_greenery_channel = "cgi"
        engine._fit_label = "split 0"
        engine.split_data(random_state=int(split_seed), **split_kwargs)
        engine.best_params = dict(headline_params)
    if rows is None:
        return None
    summary = _outer.summarise(rows, primary_scale=primary_scale)
    for e in summary:
        if e["quantity"] == "held_out_score":
            continue
        if e["quantity"] in _outer.POSTERIOR_QUANTITIES:
            continue
        _log_fusion(
            "OK",
            f"[{label}] Across {e['n_splits']} held-out splits, "
            f"{e['quantity']} ({e['exposure']}"
            + (f" / {e['control']}" if e.get("control") else "")
            + (f", {e['spatial_method']}" if e.get("spatial_method") else "")
            + (
                f", scale {e['spatial_scale_m']}"
                + (" m" if e["spatial_scale_m"] != "none" else "")
                if e.get("spatial_scale_m")
                else ""
            )
            + "): median "
            f"{_fmt_or_na(e['median'], '.4f')} [{_fmt_or_na(e['min'], '.4f')}, "
            f"{_fmt_or_na(e['max'], '.4f')}], holds in "
            f"{_fmt_or_na(e['share_holds'], '.0%')}, corrected "
            f"p={_fmt_or_na(e['corrected_p'], '.3g')}.",
        )
    posterior = _outer.describe_posterior(summary)
    if posterior:
        _log_fusion(
            "OK", f"[{label}] Posterior across {int(k_splits)} splits: {posterior}."
        )
    completed = len({r.get("split") for r in rows})
    if completed < int(k_splits):
        message = (
            f"only {completed} of {int(k_splits)} held-out splits produced results"
        )
        _log_fusion("WARN", f"[{label}] Repeated held-out splits: {message}.")
        stage(stage_key, FAILED, message)
    else:
        stage(stage_key, DONE)
    return {
        "k": int(k_splits),
        "seeds": [int(split_seed) + k for k in range(int(k_splits))],
        "comparators": str(outer_comparators),
        "report": str(report),
        "splits": rows,
        "summary": summary,
        "distributions": distributions,
        "complete": completed >= int(k_splits),
    }


def _run_outer_null(
    engine: Any,
    *,
    fusion_df: Any,
    n: int,
    kind: str,
    group_column: str | None,
    stop: dict,
    workers: int | None,
    rule: dict,
    split_kwargs: dict,
    fit_kwargs: dict,
    setup: dict,
    resume_dir: str,
    stage_key: str,
    stage: Any,
    stage_progress: Any,
    ctx: Any,
    label: str,
    split_seed: int,
    restore_split: dict,
    headline_params: dict,
    observed: list[dict],
) -> dict | None:
    """``n`` null outcomes through the repeated-split decision rule.

    See :func:`geofuse.jobs.outer_null.run`. Refused with a WARN (the stage
    skipped) for a panel, whose rows are not exchangeable entities, and when
    ``group_column`` is not a column of the fusion frame. A failure is logged
    and the run continues; a cancel ends it as cancelled. The engine is put
    back on the first split afterwards. Returns the null report, or ``None``.
    """
    from . import outer_null as _null

    stage(stage_key, RUNNING)
    if engine.is_panel:
        _log_fusion(
            "WARN",
            f"[{label}] Null calibration needs one row per entity; a panel's "
            "rows are not exchangeable, so it is skipped.",
        )
        stage(stage_key, SKIPPED, "panel target")
        return None
    if group_column and group_column not in fusion_df.columns:
        _log_fusion(
            "WARN",
            f"[{label}] Null calibration: the target has no column "
            f"'{group_column}' to group the spatial null; skipped.",
        )
        stage(stage_key, SKIPPED, f"no column {group_column}")
        return None

    def _progress(done: int, total: int) -> None:
        stage_progress(stage_key, done / max(total, 1), f"null {done:,}/{total:,}")
        ctx.progress(status_text=f"[{label}] Null outcome {done}/{total}...")

    report = None
    try:
        report = _null.run(
            engine,
            fusion_df=fusion_df,
            n=int(n),
            kind=str(kind),
            group_column=group_column,
            stop={k: v for k, v in stop.items() if v is not None},
            seed=int(split_seed),
            rule=rule,
            split_kwargs=split_kwargs,
            fit_kwargs=fit_kwargs,
            observed=observed,
            resume_dir=resume_dir,
            setup=setup,
            workers=workers,
            log=lambda level, msg: _log_fusion(level, f"[{label}] {msg}"),
            progress=_progress,
            cancelled=ctx.is_cancelled,
        )
        if ctx.is_cancelled():
            raise JobCancelled("Null calibration cancelled by user.")
    except JobCancelled:
        raise
    except Exception as exc:
        _log_fusion(
            "WARN",
            f"[{label}] Null calibration failed: {exc}. The run continues "
            "without it.",
        )
        stage(stage_key, FAILED, str(exc))
        return None
    finally:
        engine._active_greenery_channel = "cgi"
        engine._fit_label = "split 0"
        engine.split_data(random_state=int(split_seed), **restore_split)
        engine.best_params = dict(headline_params)
    if report["complete"]:
        stage(stage_key, DONE)
    else:
        stage(stage_key, FAILED, "not every null outcome finished")
    return report


def _build_fusion_study_name(
    target_display_name: str,
    label: str,
    objective_metric: str,
    suffix: str = "",
    *,
    config_fingerprint: str | None = None,
) -> str:
    """Filesystem-safe Optuna ``study_name`` (also the SQLite filename stem).

    ``config_fingerprint`` lets the caller bake an arbitrary short hash
    of the run config (buffer ladders, CGI formula, covariates, …) into
    the name so a config change starts a brand-new study instead of
    silently appending trials to the previous study's SQLite file.
    Without the fingerprint, e.g. a buffer-max change from 800 m to
    1500 m would mix old long-radius trials into the new pool and the
    rerun's reports / robust trials would be contaminated.
    """
    stem = os.path.splitext(target_display_name or "target")[0]
    parts = [stem, str(label), objective_metric]
    if config_fingerprint:
        parts.append(config_fingerprint)
    if suffix:
        parts.append(suffix)
    raw = "__".join(parts)
    return _STUDY_NAME_UNSAFE.sub("_", raw).strip("_") or "fusion_study"


def _spatial_df_list(
    spatial_adjust_df: "list[int] | None", spatial_adjust_max_df: "int | None"
) -> list[int]:
    """The df list a run compares: the older ``max_df`` N as ``0 … N``, else
    ``spatial_adjust_df``, else the default list."""
    from geofuse import spatial_basis

    if spatial_adjust_max_df is not None:
        if spatial_adjust_df is not None:
            raise ValueError(
                "Give spatial_adjust_df or the older spatial_adjust_max_df, not both."
            )
        return list(range(0, max(1, int(spatial_adjust_max_df)) + 1))
    if spatial_adjust_df is not None:
        return sorted({int(d) for d in spatial_adjust_df})
    return list(spatial_basis.DEFAULT_DF_CANDIDATES)


def _spatial_scale_list(value: "list[float] | float | None") -> list[float]:
    """The pattern scales of a run in the order given, duplicates dropped:
    empty without a scale (df mode)."""
    if value is None:
        return []
    values = value if isinstance(value, list | tuple) else [value]
    return list(dict.fromkeys(float(v) for v in values))


def _non_default_options(values: dict) -> dict:
    """``values`` without the smoothing settings at the engine's defaults."""
    from geofuse import exposure_response, objective_scoring, spatial_basis

    defaults = {
        "spatial_adjust_criterion": spatial_basis.CRITERIA[0],
        "spatial_adjust_neighbours": spatial_basis.DEFAULT_NEIGHBOURS,
        "spatial_adjust_knots_min": spatial_basis.DEFAULT_KNOTS_MIN,
        "spatial_adjust_knots_max": spatial_basis.DEFAULT_KNOTS_MAX,
        "residualize_spline_df": objective_scoring.SPLINE_DF,
        "residualize_spline_min_unique": objective_scoring.SPLINE_MIN_UNIQUE,
        "exposure_response_spline_df": exposure_response.SPLINE_DF,
    }
    return {k: v for k, v in values.items() if v != defaults[k]}


def _fingerprint_spelling(method: str, select: str | None, tune_method: str) -> str:
    """The adjustment as the search fingerprint spells it.

    A basis adjustment keeps the names it had before the methods were named
    by what they compute (``ks_aic`` when the outcome model picks the df,
    ``spatial_plus`` otherwise), so earlier runs keep their hash. Spatial+
    reaches only the reports, so it leaves the search's hash alone unless it
    also residualizes the search inputs.
    """
    if method == "basis":
        return "ks_aic" if select == "df_outcome_ic" else "spatial_plus"
    if method == "spatial_plus" and tune_method == "spatial_plus_inputs":
        return "spatial_plus_inputs"
    return "none"


def _fusion_config_fingerprint(
    *,
    buffer_meters: float,
    gvi_buffer_min_m: float,
    gvi_buffer_max_m: float,
    gvi_buffer_step_m: float,
    ndvi_buffer_min_m: float,
    ndvi_buffer_max_m: float,
    ndvi_buffer_step_m: float,
    cgi_formula: str,
    covariate_columns: list[str] | None,
    whole_grid_scaling: bool,
    cgi_grid_spacing_m: float | None,
    area_balanced_split: bool,
    test_size: float,
    covariate_types: dict[str, str] | None = None,
    spatial_split: bool = False,
    spatial_block_size_m: float | None = None,
    n_spatial_blocks: int | None = None,
    spatial_adjust_method: str = "none",
    spatial_adjust_max_df: int | None = None,
    spatial_adjust_eps_m: float | None = None,
    spatial_adjust_df: list[int] | None = None,
    spatial_options: dict | None = None,
    residualize_options: dict | None = None,
    gvi_ladder_spacing: str = "linear",
    gvi_ladder_rungs: int = 15,
    ndvi_ladder_spacing: str = "linear",
    ndvi_ladder_rungs: int = 15,
    exposure_kernel: str = "none",
    exposure_radius_m: float = 100.0,
    exposure_plateau_m: float = 0.0,
    exposure_sigma_m: float = 35.0,
    gvi_min_coverage: float = 0.95,
    drop_collinear_channels: bool = False,
    categorical_missing: str = "drop",
    split_seed: int = 42,
    spatial_split_mode: str = "stripe",
) -> str:
    """8-char hex hash of every setting that changes the search space / split.

    Anything that affects which params are suggested or which entities are
    sampled lives here; purely cosmetic knobs (standalone toggle, bootstrap
    counts) are excluded so they don't fragment the per-job caches.
    ``spatial_options`` / ``residualize_options`` hold the smoothing settings
    that differ from their defaults (:func:`_non_default_options`), so a run
    at the defaults keeps its hash.
    """
    import hashlib as _hl

    dfs = _spatial_df_list(spatial_adjust_df, spatial_adjust_max_df)
    # A df list 0 … N is the older ``max_df`` N, so it keeps that hash.
    df_text = (
        str(dfs[-1])
        if dfs == list(range(dfs[-1] + 1))
        else ",".join(str(d) for d in dfs)
    )

    payload = "|".join(
        [
            f"bm:{buffer_meters:.1f}",
            f"gvi:{gvi_buffer_min_m:.1f}-{gvi_buffer_max_m:.1f}@{gvi_buffer_step_m:.1f}",
            f"ndvi:{ndvi_buffer_min_m:.1f}-{ndvi_buffer_max_m:.1f}@{ndvi_buffer_step_m:.1f}",
            f"fmla:{cgi_formula}",
            f"cov:{','.join(sorted(covariate_columns or []))}",
            f"wg:{int(whole_grid_scaling)}",
            f"grid:{cgi_grid_spacing_m if cgi_grid_spacing_m is not None else 'na'}",
            f"ab:{int(area_balanced_split)}",
            f"ts:{test_size:.3f}",
            f"sp:{int(spatial_split)}",
            f"spb:{spatial_block_size_m if spatial_block_size_m is not None else 'na'}",
            f"spn:{n_spatial_blocks if n_spatial_blocks is not None else 'na'}",
            # Bump when the search space / selection scheme changes so old
            # per-job caches can't pool with a new run.
            "sel:stabsel-cpss-v3",
            f"gmc:{gvi_min_coverage:g}",
        ]
        # Dropping high-VIF channels changes the search; only appended when on.
        + (["dvc:1"] if drop_collinear_channels else [])
        # An exposure buffer changes every entity's cells, so it splits the
        # cache; only appended when on so unbuffered runs keep their hash.
        + (
            [
                f"exp:{exposure_kernel}@{exposure_radius_m:g}@"
                f"{exposure_plateau_m:g}@{exposure_sigma_m:g}"
            ]
            if exposure_kernel != "none"
            else []
        )
        # Spatial-confounding adjustment changes the objective, so it splits the
        # cache; only appended when on so legacy runs keep their hash.
        + (
            [
                f"spadj:{spatial_adjust_method}@{df_text}@"
                f"{spatial_adjust_eps_m if spatial_adjust_eps_m is not None else 'auto'}"
            ]
            + [f"{k}:{v}" for k, v in sorted((spatial_options or {}).items())]
            if spatial_adjust_method and spatial_adjust_method != "none"
            else []
        )
        + [f"{k}:{v}" for k, v in sorted((residualize_options or {}).items())]
        # Categorical covariates change the design matrix (one-hot dummies), so
        # they split the cache; only appended when any covariate is categorical
        # so legacy (all-numeric) runs keep their hash.
        + (
            [
                "covt:"
                + ",".join(
                    f"{k}={v}"
                    for k, v in sorted((covariate_types or {}).items())
                    if str(v).lower() == "categorical"
                )
            ]
            if any(
                str(v).lower() == "categorical"
                for v in (covariate_types or {}).values()
            )
            else []
        )
        # A missing level adds a dummy column; only appended when one can be
        # added, so dropping runs keep their hash.
        + (
            [f"catna:{categorical_missing}"]
            if categorical_missing != "drop"
            and any(
                str(v).lower() == "categorical"
                for v in (covariate_types or {}).values()
            )
            else []
        )
        # A log-spaced ladder has other rungs; only appended when one is used,
        # so linear-ladder runs keep their hash.
        + (
            [
                f"lad:gvi={gvi_ladder_spacing}{int(gvi_ladder_rungs)},"
                f"ndvi={ndvi_ladder_spacing}{int(ndvi_ladder_rungs)}"
            ]
            if "log" in (gvi_ladder_spacing, ndvi_ladder_spacing)
            else []
        )
        # Another split seed holds out other rows; only appended when the seed
        # is not the default, so default runs keep their hash.
        + ([f"ss:{int(split_seed)}"] if int(split_seed) != 42 else [])
        # Randomly drawn test blocks are another split; only appended when
        # used, so striped runs keep their hash.
        + (
            [f"spm:{spatial_split_mode}"]
            if spatial_split and spatial_split_mode != "stripe"
            else []
        )
    )
    return _hl.sha256(payload.encode()).hexdigest()[:8]


# ────────────────────────────────────────────────────────────────────
# Fusion pipeline / stage-ledger helpers
# ────────────────────────────────────────────────────────────────────


# The channel sets a job can pick between. Merging the street-view components
# into one green-view channel measured stronger than either alone and is far
# less redundant with NDVI, so it is the default; keeping them apart stays
# available for studies that need the components separated.
_CHANNEL_SETS: dict[str, tuple[str, ...]] = {
    "ndvi + gvi": ("ndvi", "gvi"),
    "ndvi + veg + terrain": ("ndvi", "veg", "terrain"),
}


# Ordered pipeline steps per target outcome, recorded by the stage ledger so
# the monitor can show where a run is. ``optimize`` is the discovery step and
# dominates the runtime; ``report_stats`` is the replicate-statistics tail.
# Relative wall-time weights for the main progress bar. Bootstrap searches
# dominate a run; the replicate-statistics tail is the next largest cost, while
# I/O and apply stages are comparatively instant. Weighting keeps the ledger-
# derived bar monotonic *and* roughly time-proportional instead of leaping to
# ~50 % the moment the fast setup stages finish.
# Mixed-effects fusion inserts an extra step before pre-aggregation: load
# the per-wave target frames (wide intake only) and the per-wave greenery
# files for every channel, then hand them to the engine. The cross-
# sectional pipeline skips this stage.
# After the final ``apply`` stage, mixed-effects runs also score every
# robust + top-X% trial + the averaged-composite parameters on the held-out
# test set with all four ``mixedlm_*`` metrics, and write the results to
# ``mixedlm_metrics.csv`` for downstream analysis.
def _load_longitudinal_metric_file(path: str, channel: str) -> Any:
    """Read one per-wave metric file into the layout the engine expects.

    Returns either a GeoDataFrame (vector metric) or the raster-dict layout
    ``{"data", "transform", "crs", "bounds", "width", "height"}`` that
    matches what ``MetricFusionEngine.load_metrics`` builds for the cross-
    sectional case. Multi-band GVI rasters split into ``veg`` + ``terrain``
    point GeoDataFrames per ``GVIEngine`` convention (band 1 = vegetation,
    band 2 = terrain); the caller picks which to keep based on ``channel``.
    """
    import geopandas as gpd
    import numpy as np
    import rasterio
    from rasterio.transform import xy

    if path.lower().endswith((".tif", ".tiff")):
        with rasterio.open(path) as src:
            n_bands = src.count
            if channel in ("veg", "terrain") and n_bands >= 2:
                band = 1 if channel == "veg" else 2
                arr = src.read(band)
                transform = src.transform
                crs = src.crs
                w = int(arr.shape[1])
                # Coordinates only for the pixels that survive the NaN filter —
                # materializing one geometry per grid cell first does not scale.
                vals = arr.ravel()
                keep = np.flatnonzero(~np.isnan(vals))
                rows_i = (keep // w).astype(np.int64)
                cols_i = (keep % w).astype(np.int64)
                xs, ys = xy(transform, rows_i, cols_i, offset="center")
                gdf = gpd.GeoDataFrame(
                    {channel: vals[keep]},
                    geometry=gpd.points_from_xy(np.asarray(xs), np.asarray(ys)),
                    crs=crs,
                )
                gdf.attrs["metric_column"] = channel
                return gdf
            itemsize = np.dtype(src.dtypes[0]).itemsize
            est_bytes = src.width * src.height * itemsize
            data = (
                src.read(1, masked=True)
                if est_bytes <= LAZY_RASTER_THRESHOLD_BYTES
                else None
            )
            meta = {
                "transform": src.transform,
                "crs": src.crs,
                "bounds": src.bounds,
                "width": src.width,
                "height": src.height,
            }
        if data is None:
            # A wave raster spanning widely separated study sites covers a huge
            # extent at metric resolution; the dense band would not fit in RAM.
            # Sample windows from disk instead.
            data = LazyRasterArray(path, band=1)
            _log_fusion(
                "INFO",
                f"Wave raster ~{est_bytes / (1024**3):.1f} GiB exceeds the "
                f"in-memory threshold; reading windows lazily from {path}",
            )
        return {"data": data, **meta}
    # Vector formats (GPKG / GeoJSON / shapefile / zip). Only the value column
    # and geometry are sampled; the rest of a GVI file's schema (panorama id,
    # capture date, lat/lon, grid row/col, cluster) would otherwise cost
    # several hundred MB per wave.
    gdf, col = read_vector_aliased_column(
        path,
        metric_intake.channel_columns(channel),
        description=f"{channel} metric value",
    )
    gdf = gdf.dropna(subset=[col])
    gdf.attrs["metric_column"] = col
    return gdf


def _resolve_longitudinal_spec(
    payload: dict | None,
) -> LongitudinalSpec | None:
    """Reconstruct the dataclass from the runner kwarg, returning ``None`` for
    cross-sectional jobs."""
    if not payload:
        return None
    return LongitudinalSpec.from_payload(payload)


# Human labels for the standalone channels surfaced in ledger stages and
# logs. Keys match the engine's ``greenery_channel`` values.
def run_fusion(
    ctx: JobContext,
    *,
    target_path: str,
    target_features_geojson,
    target_band,
    target_layer,
    target_cleanup_dir: str | None,
    target_cleanup_file: str | None,
    buffer_meters: float,
    gvi_buffer_min_m: float,
    gvi_buffer_max_m: float,
    gvi_buffer_step_m: float,
    ndvi_buffer_min_m: float,
    ndvi_buffer_max_m: float,
    ndvi_buffer_step_m: float,
    ndvi_resolution_m: float | None = None,
    gvi_grid_spacing_m: float | None = None,
    n_bins: int,
    veg_path: str | None = None,
    terrain_path: str | None = None,
    ndvi_path: str | None = None,
    cache_metrics: bool = False,
    test_size: float,
    objective_metric: str,
    split_seed: int = 42,
    outer_splits: int = 1,
    outer_comparators: str = "primary",
    outer_report: str = "full",
    outer_null_runs: int = 0,
    outer_null_kind: str = "spatial",
    outer_null_group: str | None = None,
    outer_null_stop_after: int | None = None,
    outer_null_stop_low: int | None = None,
    outer_null_stop_high: int | None = None,
    outer_null_workers: int | None = None,
    gvi_api_key: str | None = None,
    ndvi_start_date: str | None = None,
    ndvi_end_date: str | None = None,
    ndvi_project_id: str | None = None,
    multi_objective_requested: bool = False,
    output_dir: str,
    target_display_name: str = "target",
    resume_existing_study: bool = True,
    cgi_formula: str = "weighted_average",
    covariate_columns: list[str] | None = None,
    covariate_types: dict[str, str] | None = None,
    categorical_missing: str = "drop",
    standalone_channels: list[str] | None = None,
    longitudinal_spec_payload: dict | None = None,
    cgi_grid_spacing_m: float | None = None,
    exposure_kernel: str = "none",
    exposure_radius_m: float = 100.0,
    exposure_plateau_m: float = 0.0,
    exposure_sigma_m: float = 35.0,
    whole_grid_scaling: bool = False,
    write_composite_map: bool = False,
    area_balanced_split: bool = False,
    spatial_adjust_method: str = "none",
    spatial_adjust_max_df: int | None = None,
    spatial_adjust_eps_m: float | None = None,
    spatial_adjust_df: list[int] | None = None,
    spatial_adjust_criterion: str = "aic",
    spatial_adjust_neighbours: int = 10,
    spatial_adjust_knots_min: int = 35,
    spatial_adjust_knots_max: int = 150,
    spatial_paired_smooth: str = "own",
    spatial_adjust_scale_m: "list[float] | float | None" = None,
    spatial_adjust_min_component: int | None = None,
    spatial_tune_scale_m: float | None = None,
    spatial_adjust_select: str | None = None,
    spatial_tune_method: str = "basis",
    spatial_tune_select: str = "fixed_scale",
    spatial_plus_groups_column: str | None = None,
    spatial_plus_k: int = 300,
    spatial_plus_criterion: str = "gcv",
    spatial_plus_checks: list[str] | None = None,
    spatial_plus_step1_covariates: bool = False,
    spatial_select_scales_m: list[int] | None = None,
    spatial_select_criterion: str = "bic",
    spatial_select_controls: str = "target",
    residualize_method: str = "linear",
    residualize_spline_df: int = 4,
    residualize_spline_min_unique: int = 7,
    exposure_response_spline_df: int = 4,
    search_scoring_method: str = "mom_em3",
    channel_set: str = "",
    index_form: str = "sweep",
    sweep_splits: int = 40,
    discovery_reps: int = 5,
    discovery_shuffles: int = 12,
    gain_splits: int = 20,
    null_calibration_runs: int = 16,
    posterior_draws: int = 800,
    posterior_warmup: int = 800,
    posterior_chains: int = 4,
    outer_warm_start: bool = True,
    synergy_warm_start: bool = True,
    outer_posterior_draws: int | None = None,
    outer_posterior_warmup: int | None = None,
    outer_posterior_chains: int | None = None,
    radius_prior: str = "rungs",
    gvi_min_coverage: float = 0.95,
    gvi_ladder_spacing: str = "linear",
    gvi_ladder_rungs: int = 15,
    ndvi_ladder_spacing: str = "linear",
    ndvi_ladder_rungs: int = 15,
    spatial_split: bool = False,
    spatial_block_size_m: float | None = None,
    n_spatial_blocks: int | None = None,
    spatial_split_mode: str = "stripe",
    check_collinearity: bool = True,
    vif_threshold: float = 10.0,
    drop_collinear_channels: bool = False,
    report_ci_bootstrap: int | None = None,
    report_effects_bootstrap: int = 2000,
    report_effects_permutations: int = 1000,
    report_paired_bootstrap: int = 2000,
    exposure_iqr: float | None = None,
    fixed_iqr: dict | None = None,
    weight_column: str | None = None,
    weight_search: bool = False,
    moderator_columns: list[str] | None = None,
    negative_controls: list[str] | None = None,
    negative_control_retune: bool = False,
    specificity_contrast: bool = False,
    comparators: list[str] | None = None,
    comparators_primary: list[str] | None = None,
) -> dict:
    """Run a fusion job: data-driven CGI discovery + held-out test scoring.

    For CGI (and each enabled standalone channel) the engine sweeps every
    ``(radius, statistic)`` pair per channel and both functional forms, scoring
    each candidate on held-out rows of the train+val pool over ``sweep_splits``
    splits, then fits a posterior over the channel weights at the winning
    columns. ``discovery_reps`` x ``discovery_shuffles`` independent repeats
    report whether the pick itself reproduces, and ``gain_splits`` compare the
    composite against each standalone under the identical procedure with a
    permutation null on the gain. The winning params are then scored once on
    the held-out test split with a percentile bootstrap CI. When standalones
    are enabled, a held-out paired objective comparison against the channel
    scoring best on train+val gives the verdict, and an in-sample AIC/BIC
    comparison against that channel is reported beside it.

    The ``report_*`` knobs set the reporting replicate budgets: the test-set
    CI bootstrap (``report_ci_bootstrap``; ``None`` picks 2,000 for the O(n²)
    ``partial_distance_corr`` objective and 10,000 otherwise — percentile CIs
    are stable well below the higher figure), the effects bootstrap /
    permutation counts, and the paired CGI-vs-standalone bootstrap.

    ``negative_controls`` names target columns holding negative-control
    outcomes. They never enter tuning; each study's frozen composite is scored
    against them on the test split and on train+val, with the paired contrast
    drawn from ``report_paired_bootstrap`` resamples. ``negative_control_retune``
    also re-runs the CGI's sweep and posterior with each control as the target
    and reports how closely that tuning reproduces the target's.
    ``specificity_contrast`` tests, per control on the held-out rows, whether
    the CGI is more specific than each primary comparator and the comparison
    channel (``ΔD = D_cgi − D_e``, ``D = |β_target| − |β_control|``), on the
    first split and on every repeated one.

    ``comparators`` names target columns holding finished exposures to
    benchmark the composite against. Each is scored untuned, as a frozen
    composite, on the CGI's own rows, split and covariates, with a paired
    CGI − comparator test whose Holm correction runs over
    ``comparators_primary`` (all of them when ``None``).

    ``spatial_adjust_scale_m`` defines the spatial smooth by pattern scales;
    with more than one, the slopes are also reported at every other scale and
    unadjusted, on every held-out split (one split when ``outer_splits`` is 1).
    ``spatial_tune_scale_m`` tunes within areas: the smooth at that scale joins
    the covariates of every index search, and is the reported scale unless
    ``spatial_adjust_scale_m`` lists others.
    ``outer_splits`` > 1 repeats split → tuning → held-out scoring on seeds
    ``split_seed + 1 …`` (see :mod:`geofuse.jobs.outer_splits`), scoring the
    comparators ``outer_comparators`` names on each, and reports the spread
    and a corrected resampled t across all splits; every other report stays
    on the first split. ``outer_report="decision"`` keeps only the estimates
    those decisions read on the later splits. ``outer_null_runs`` null
    outcomes of ``outer_null_kind`` (areas from ``outer_null_group``, else the
    smooth's clusters) then go through the same search and splits in that
    report, and give the decision's false-positive rate
    (:mod:`geofuse.jobs.outer_null`), stopped early by the
    ``outer_null_stop_*`` rule when set."""
    # Bound before the body so the handlers below can close out the ledger no
    # matter how early a run fails.
    ledger = None
    # Memory of the job's process tree, read per stage at the end of the run.
    memory = parallel.MemorySampler().start()

    def _close_ledger(status: str, message: str) -> None:
        """Stop the clock on the stage the run died inside, and persist it."""
        if ledger is None:
            return
        if ledger.stop_running(status, message) is None:
            return
        try:
            ctx.update_stage_ledger(ledger.to_dict())
        except Exception:
            pass

    try:
        # Imported here (not at module load) so the runner module stays light
        # and the fusion engine is only pulled into the process that runs the
        # job — the spawn child, where fusion now executes.
        from geofuse.fusion import MetricFusionEngine

        targets = list(target_features_geojson) if target_features_geojson else [None]
        n_t = max(len(targets), 1)
        multi_outcome = len([t for t in targets if t is not None]) > 1

        if multi_objective_requested and multi_outcome:
            _log_fusion(
                "WARN",
                "Multi-objective optimization run requested — joint study not "
                "implemented yet; running separate single-objective studies per outcome.",
            )

        _log_fusion("INFO", f"Starting fusion job {ctx.job_id} ({n_t} target run(s))")

        # Validate the standalone request up front so a typo doesn't slip
        # through to the ledger and engine. ``None`` and empty list both mean
        # "CGI only" (the legacy behaviour).
        # The channel set is the job input; the functional form is swept
        # unless the user pinned one. Jobs recorded before the channel set
        # existed carry only ``cgi_formula``, so an empty value keeps it.
        if channel_set:
            cgi_formula = _cgi_formulas.formula_for(
                _CHANNEL_SETS[channel_set], "linear"
            )
        index_forms: tuple[str, ...] = (
            _bayesian_index.FORMS if index_form == "sweep" else (index_form,)
        )
        # A job recorded before the select setting existed passes no
        # ``spatial_adjust_select``: its method is mapped to what it computed.
        spatial_adjust_method, spatial_adjust_select = _settings.spatial_method_pair(
            spatial_adjust_method,
            spatial_adjust_select,
            scales=spatial_adjust_scale_m,
            tune_scale=spatial_tune_scale_m,
        )
        if weight_search and (not weight_column or "synergy" in index_forms):
            raise ValueError(
                "weight_search needs a weight_column and fits the linear form "
                "only: set index_form to 'linear'."
            )

        standalones: list[str] = list(standalone_channels or [])
        allowed = _cgi_formulas.formula_channels(cgi_formula)
        for _ch in standalones:
            if _ch not in allowed:
                raise ValueError(
                    f"standalone_channels entries must be channels of "
                    f"'{cgi_formula}' ({', '.join(allowed)}); got {_ch!r}."
                )
        if standalones:
            _log_fusion(
                "INFO",
                f"Standalone single-metric studies enabled: {', '.join(standalones)}",
            )

        comparator_cols = list(dict.fromkeys(comparators or []))
        primary_cols = (
            comparator_cols
            if comparators_primary is None
            else list(dict.fromkeys(comparators_primary))
        )
        stray = [c for c in primary_cols if c not in comparator_cols]
        if stray:
            raise ValueError(f"Primary comparators {stray} are not comparators.")
        if comparator_cols:
            _log_fusion(
                "INFO",
                f"Comparator exposures: {', '.join(comparator_cols)} "
                f"(primary: {', '.join(primary_cols) or 'none'}).",
            )

        # Test-CI replicate budget: explicit value wins; otherwise 2,000 for
        # the O(n²) partial-distance-correlation objective, 10,000 otherwise.
        report_ci_n = (
            int(report_ci_bootstrap)
            if report_ci_bootstrap is not None
            else (2_000 if objective_metric == "partial_distance_corr" else 10_000)
        )

        # Mixed-effects / longitudinal mode. Reconstructed once up front so
        # spec errors surface before any heavy compute. Cross-sectional jobs
        # pass ``longitudinal_spec_payload=None`` (the default) and follow the
        # legacy pipeline unchanged.
        longitudinal_spec = _resolve_longitudinal_spec(longitudinal_spec_payload)
        if longitudinal_spec is not None:
            _log_fusion(
                "INFO",
                f"Mixed-effects fusion enabled: intake_mode={longitudinal_spec.intake_mode!r}, "
                f"waves={list(longitudinal_spec.wave_labels)}, "
                f"scoring_metric={longitudinal_spec.scoring_metric!r}.",
            )

        by_target: dict = {}
        output_paths: list[str] = []

        # Pre-compute every outcome label so the staged-resume ledger can list
        # all (outcome, step) stages up front; the monitor then shows pending
        # stages before the runner reaches them.
        all_labels = [
            (t if t is not None else f"raster_band_{target_band}") for t in targets
        ]
        ordered_labels: list[str] = list(all_labels)
        mixedlm_postscore_enabled = (
            longitudinal_spec is not None
            and longitudinal_spec.scoring_metric in _LON_MIXEDLM_METRICS
        )
        # A panel (several rows per entity) skips it once its data are known.
        retune_enabled = bool(negative_control_retune) and bool(negative_controls)
        spatial_scales = _spatial_scale_list(spatial_adjust_scale_m)
        # A composite tuned within areas is scored within the same areas.
        if spatial_tune_scale_m and not spatial_scales:
            spatial_scales = [float(spatial_tune_scale_m)]
        # Other scales and the unadjusted slopes, reported next to the primary.
        scale_ladder: list[float | None] = (
            [*spatial_scales[1:], None] if len(spatial_scales) > 1 else []
        )
        if spatial_adjust_method != "basis":
            scale_ladder = []
        # A scale chosen per split is one of the candidates; the slopes are
        # also reported at every candidate and unadjusted.
        selected_scale = (
            spatial_adjust_method == "basis" and spatial_adjust_select == "scale_ic"
        )
        if selected_scale:
            spatial_scales = [
                float(v)
                for v in (spatial_select_scales_m or _settings.SPATIAL_SELECT_SCALES_M)
            ]
            scale_ladder = [*spatial_scales, None]
        ledger = _build_fusion_ledger(
            all_labels,
            multi=multi_outcome,
            standalone_channels=standalones,
            longitudinal=longitudinal_spec is not None,
            mixedlm_postscore=mixedlm_postscore_enabled,
            negative_control_retune=retune_enabled,
            comparators=bool(comparator_cols),
            weighted=bool(weight_column),
            spatial_plus=spatial_adjust_method == "spatial_plus",
            outer_splits=int(outer_splits) > 1 or bool(scale_ladder),
            outer_null=int(outer_splits) > 1 and int(outer_null_runs or 0) > 0,
        )
        ctx.update_stage_ledger(ledger.to_dict())

        # Smoothing settings: recorded when they act (a spatially adjusted run,
        # spline residualizing) or differ from their default, so a run without
        # them keeps its record and hash.
        spatial_dfs = _spatial_df_list(spatial_adjust_df, spatial_adjust_max_df)
        # The scale settings act only when set, so they join the record and
        # hash only then.
        scale_settings: dict[str, Any] = {}
        if spatial_scales:
            scale_settings["spatial_adjust_scale_m"] = list(spatial_scales)
        if spatial_adjust_min_component:
            scale_settings["spatial_adjust_min_component"] = int(
                spatial_adjust_min_component
            )
        if spatial_tune_scale_m:
            scale_settings["spatial_tune_scale_m"] = float(spatial_tune_scale_m)
        spatial_settings = {
            "spatial_adjust_criterion": str(spatial_adjust_criterion),
            "spatial_adjust_neighbours": int(spatial_adjust_neighbours),
            "spatial_adjust_knots_min": int(spatial_adjust_knots_min),
            "spatial_adjust_knots_max": int(spatial_adjust_knots_max),
        }
        selection_settings = {
            "spatial_select_scales_m": list(
                spatial_select_scales_m or _settings.SPATIAL_SELECT_SCALES_M
            ),
            "spatial_select_criterion": str(spatial_select_criterion),
            "spatial_select_controls": str(spatial_select_controls),
        }
        plus_settings = {
            "spatial_plus_groups_column": spatial_plus_groups_column or None,
            "spatial_plus_k": int(spatial_plus_k),
            "spatial_plus_criterion": str(spatial_plus_criterion),
            "spatial_plus_checks": list(spatial_plus_checks or []),
            "spatial_plus_step1_covariates": bool(spatial_plus_step1_covariates),
        }
        # The search-side options that act: they change the search, so they
        # join the fingerprint (only when set, so other runs keep their hash).
        tune_options: dict[str, Any] = {}
        if str(spatial_tune_method) != "basis":
            tune_options["spatial_tune_method"] = str(spatial_tune_method)
            tune_options.update(plus_settings)
        if spatial_adjust_method == "basis" and str(spatial_tune_select) == "scale_ic":
            tune_options["spatial_tune_select"] = "scale_ic"
            tune_options.update(selection_settings)
        if spatial_adjust_method == "basis" and spatial_adjust_select == "scale_ic":
            tune_options["spatial_adjust_select"] = "scale_ic"
            tune_options.update(selection_settings)
        spatial_record: dict[str, Any] = {}
        if spatial_adjust_method == "basis":
            spatial_record = {
                "spatial_adjust_method": "basis",
                "spatial_adjust_select": str(spatial_adjust_select),
                "spatial_adjust_df": list(spatial_dfs),
                "spatial_adjust_eps_m": spatial_adjust_eps_m,
                **spatial_settings,
                "spatial_paired_smooth": str(spatial_paired_smooth),
                **scale_settings,
                **(
                    selection_settings
                    if "scale_ic" in (spatial_adjust_select, spatial_tune_select)
                    else {}
                ),
                **(
                    {"spatial_tune_select": str(spatial_tune_select)}
                    if spatial_tune_select != "fixed_scale"
                    else {}
                ),
            }
        elif spatial_adjust_method == "spatial_plus":
            spatial_record = {
                "spatial_adjust_method": "spatial_plus",
                "spatial_adjust_eps_m": spatial_adjust_eps_m,
                "spatial_adjust_min_component": spatial_adjust_min_component,
                **plus_settings,
                "spatial_tune_method": str(spatial_tune_method),
            }
        spline_settings = {
            "residualize_spline_df": int(residualize_spline_df),
            "residualize_spline_min_unique": int(residualize_spline_min_unique),
        }
        spline_record: dict[str, Any] = (
            dict(spline_settings) if residualize_method == "spline" else {}
        )
        spline_record.update(
            _non_default_options(
                {"exposure_response_spline_df": int(exposure_response_spline_df)}
            )
        )

        # Settings snapshot written verbatim into each job's ``study_results``
        # so the run is reproducible from disk (the job store records the same
        # config, but the JSON travels with the artifacts). Secrets and
        # infra-only handles (API key, project id, file paths, engine class)
        # are intentionally excluded.
        run_config_record: dict[str, Any] = {
            "objective_metric": objective_metric,
            "residualize_method": str(residualize_method),
            **spline_record,
            "search_scoring_method": str(search_scoring_method),
            "cgi_formula": cgi_formula,
            "channel_set": channel_set,
            "index_form": index_form,
            "covariate_columns": list(covariate_columns or []),
            "categorical_missing": str(categorical_missing),
            "standalone_channels": list(standalones),
            "test_size": float(test_size),
            "n_bins": n_bins,
            "sweep_splits": int(sweep_splits),
            "discovery_reps": int(discovery_reps),
            "discovery_shuffles": int(discovery_shuffles),
            "gain_splits": int(gain_splits),
            "null_calibration_runs": int(null_calibration_runs),
            "posterior_draws": int(posterior_draws),
            "posterior_warmup": int(posterior_warmup),
            "posterior_chains": int(posterior_chains),
            # Only off their defaults: unchanged runs keep their record and hash.
            **({} if synergy_warm_start else {"synergy_warm_start": False}),
            **(
                {
                    "outer_warm_start": bool(outer_warm_start),
                    "outer_posterior_draws": outer_posterior_draws,
                    "outer_posterior_warmup": outer_posterior_warmup,
                    "outer_posterior_chains": outer_posterior_chains,
                }
                if int(outer_splits) > 1
                else {}
            ),
            **(
                {"outer_report": str(outer_report)}
                if int(outer_splits) > 1 and str(outer_report) != "full"
                else {}
            ),
            **(
                {
                    "outer_null_runs": int(outer_null_runs),
                    "outer_null_kind": str(outer_null_kind),
                    "outer_null_group": outer_null_group or None,
                    **(
                        {
                            "outer_null_gaps": {
                                "spatial_adjust_eps_m": spatial_adjust_eps_m,
                                "spatial_adjust_min_component": (
                                    spatial_adjust_min_component
                                ),
                            }
                        }
                        if not outer_null_group
                        and spatial_adjust_method != "basis"
                        and (spatial_adjust_eps_m or spatial_adjust_min_component)
                        else {}
                    ),
                    "outer_null_stop": (
                        {
                            "after": outer_null_stop_after,
                            "low": outer_null_stop_low,
                            "high": outer_null_stop_high,
                        }
                        if outer_null_stop_after
                        else None
                    ),
                }
                if int(outer_splits) > 1 and int(outer_null_runs or 0) > 0
                else {}
            ),
            "radius_prior": str(radius_prior),
            "gvi_min_coverage": float(gvi_min_coverage),
            "buffer_meters": buffer_meters,
            "gvi_buffer_min_m": gvi_buffer_min_m,
            "gvi_buffer_max_m": gvi_buffer_max_m,
            "gvi_buffer_step_m": gvi_buffer_step_m,
            "ndvi_buffer_min_m": ndvi_buffer_min_m,
            "ndvi_buffer_max_m": ndvi_buffer_max_m,
            "ndvi_buffer_step_m": ndvi_buffer_step_m,
            "gvi_ladder_spacing": str(gvi_ladder_spacing),
            "gvi_ladder_rungs": int(gvi_ladder_rungs),
            "ndvi_ladder_spacing": str(ndvi_ladder_spacing),
            "ndvi_ladder_rungs": int(ndvi_ladder_rungs),
            "ndvi_resolution_m": ndvi_resolution_m,
            "gvi_grid_spacing_m": gvi_grid_spacing_m,
            "cgi_grid_spacing_m": cgi_grid_spacing_m,
            "exposure_kernel": str(exposure_kernel),
            "exposure_radius_m": float(exposure_radius_m),
            "exposure_plateau_m": float(exposure_plateau_m),
            "exposure_sigma_m": float(exposure_sigma_m),
            "whole_grid_scaling": bool(whole_grid_scaling),
            "area_balanced_split": bool(area_balanced_split),
            "spatial_split": bool(spatial_split),
            "spatial_block_size_m": spatial_block_size_m,
            "n_spatial_blocks": n_spatial_blocks,
            "spatial_split_mode": str(spatial_split_mode),
            "split_seed": int(split_seed),
            "outer_splits": int(outer_splits),
            "outer_comparators": str(outer_comparators),
            "check_collinearity": bool(check_collinearity),
            "vif_threshold": float(vif_threshold),
            "drop_collinear_channels": bool(drop_collinear_channels),
            "report_ci_bootstrap": int(report_ci_n),
            "report_effects_bootstrap": int(report_effects_bootstrap),
            "report_effects_permutations": int(report_effects_permutations),
            "exposure_iqr": exposure_iqr,
            **({"fixed_iqr": dict(fixed_iqr)} if fixed_iqr else {}),
            **(
                {"weight_column": weight_column, "weight_search": bool(weight_search)}
                if weight_column
                else {}
            ),
            "moderator_columns": list(moderator_columns or []),
            "negative_controls": list(negative_controls or []),
            "negative_control_retune": bool(negative_control_retune),
            # Only when on: off, the record and its hash match a run without it.
            **({"specificity_contrast": True} if specificity_contrast else {}),
            **spatial_record,
            "comparators": list(comparator_cols),
            "comparators_primary": list(primary_cols),
            "report_paired_bootstrap": int(report_paired_bootstrap),
            "cache_metrics": bool(cache_metrics),
            "resume_existing_study": bool(resume_existing_study),
            "ndvi_start_date": ndvi_start_date,
            "ndvi_end_date": ndvi_end_date,
            "multi_objective_requested": bool(multi_objective_requested),
            "longitudinal_spec": longitudinal_spec_payload,
            "target_display_name": target_display_name,
            "selection_method": "bayesian_index",
        }
        # A short hash of the settings above, so a result can be matched against
        # the configuration that produced it — and a pre-registered analysis can
        # be shown to be the one that ran, rather than asserted to be.
        if weight_search:
            _log_fusion(
                "WARN",
                f"The search is weighted by '{weight_column}': the index, its "
                "posterior and the null calibration refer to the weighted "
                "likelihood, not to the sample's.",
            )
        run_config_record["config_hash"] = hashlib.sha256(
            json.dumps(run_config_record, sort_keys=True, default=str).encode()
        ).hexdigest()[:16]

        def stage(key: str, status: str, message: str = "") -> None:
            """Record a stage transition in the ledger and persist it."""
            ledger.set_status(
                key,
                status,
                progress=1.0 if status == DONE else 0.0,
                message=message or None,
            )
            ctx.update_stage_ledger(ledger.to_dict())

        # Per-stage monotonic-time gate for ``stage_progress``. ``update_stage_
        # ledger`` writes SQLite synchronously (unlike the memory-only
        # ``update_progress``), so per-trial fractional updates must be
        # throttled or they hammer the store.
        _stage_prog_t: dict[str, float] = {}

        def stage_progress(key: str, frac: float, message: str = "") -> None:
            """Advance a *running* stage's fractional progress, throttled to ~1/s.

            The final tick (``frac >= 1``) always writes so the ledger row lands
            on its true endpoint; intermediate ticks are gated at 1 s per stage.
            """
            now = time.monotonic()
            if frac < 1.0 and (now - _stage_prog_t.get(key, 0.0)) < 1.0:
                return
            _stage_prog_t[key] = now
            ledger.mark_progress(key, frac, message)
            ctx.update_stage_ledger(ledger.to_dict())

        cache_dir = os.path.join(output_dir, "fusion_cache")

        # Per-run artifact folder so reruns don't overwrite each other.
        from datetime import datetime as _dt

        _job_short = ctx.job_id.replace("-", "")[:8] if ctx.job_id else "anon"
        job_stamp = _dt.now().strftime("%Y%m%dT%H%M%S")
        job_artifacts_root = os.path.join(
            output_dir, "fusion", f"{job_stamp}__{_job_short}"
        )
        os.makedirs(job_artifacts_root, exist_ok=True)

        # Cross-sectional metric sources (cropped veg / terrain / NDVI frames)
        # depend only on the shared target extent + buffer, so they're loaded
        # once and adopted by every later outcome's engine — no N-fold re-read.
        # ``None`` until the first outcome loads them; longitudinal mode routes
        # per-wave files instead and leaves this unused.
        shared_metric_data: tuple | None = None

        for ti, target_feature in enumerate(targets):
            if ctx.is_cancelled():
                return {"output_paths": output_paths}

            label = all_labels[ti]
            prefix = f"[{label}] " if n_t > 1 else ""

            def skey(step: str, _label: str = label) -> str:
                return _fusion_stage_key(_label, step, multi=multi_outcome)

            def prog(local: float, _ti: int = ti) -> float:
                return (_ti + local) / n_t

            # Stage keys belonging to this outcome, for the ledger-derived main
            # progress bar. For multi-outcome runs keys carry a "<label>::"
            # prefix; single-outcome runs own the whole ledger.
            _label_prefix = f"{label}::" if multi_outcome else None
            label_stage_keys = [
                s.key
                for s in ledger.stages
                if _label_prefix is None or s.key.startswith(_label_prefix)
            ]
            _label_total_weight = sum(_fusion_stage_weight(k) for k in label_stage_keys)

            def prog_ledger(
                _keys: list[str] = label_stage_keys,
                _total: float = _label_total_weight,
            ) -> float:
                """Main-bar value derived from this outcome's ledger state.

                ``(finished + running·progress)`` weighted by
                ``_fusion_stage_weight`` over the outcome's total weight, mapped
                into the outcome's slice via ``prog``. Monotonic by construction
                — stages only advance and a running stage's fraction only grows.
                """
                if _total <= 0:
                    return prog(0.0)
                done = 0.0
                for k in _keys:
                    st_ = ledger.get(k)
                    if st_ is None:
                        continue
                    w = _fusion_stage_weight(k)
                    if st_.status in (DONE, SKIPPED):
                        done += w
                    elif st_.status == RUNNING:
                        done += w * st_.progress
                return prog(done / _total)

            ctx.progress(
                value=prog_ledger(),
                status_text=f"{prefix}Initializing fusion engine...",
            )

            # If the current outcome was also picked as a covariate (only
            # possible when several outcomes share a covariate list), drop it
            # for *this* outcome's run — a column can't predict itself.
            user_covs = list(covariate_columns or [])
            outcome_covs = [c for c in user_covs if c != target_feature]
            if outcome_covs != user_covs:
                _log_fusion(
                    "INFO",
                    f"[{label}] Dropping covariate(s) that match this outcome: "
                    f"{sorted(set(user_covs) - set(outcome_covs))}",
                )
            # A control cannot be the outcome itself, and one that is also a
            # covariate would be partialled out of its own test.
            outcome_ncs = [
                c
                for c in (negative_controls or [])
                if c != target_feature and c not in outcome_covs
            ]
            if len(outcome_ncs) != len(negative_controls or []):
                _log_fusion(
                    "WARN",
                    f"[{label}] Negative control(s) that are this outcome or a "
                    f"covariate were dropped: "
                    f"{sorted(set(negative_controls or []) - set(outcome_ncs))}",
                )
            # Likewise a comparator cannot be the outcome it is scored against,
            # a covariate it is adjusted for, or a control.
            outcome_cmps = [
                c
                for c in comparator_cols
                if c != target_feature and c not in outcome_covs + outcome_ncs
            ]
            if len(outcome_cmps) != len(comparator_cols):
                _log_fusion(
                    "WARN",
                    f"[{label}] Comparator(s) that are this outcome, a covariate or "
                    f"a control were dropped: "
                    f"{sorted(set(comparator_cols) - set(outcome_cmps))}",
                )

            engine = MetricFusionEngine(
                target_file=target_path,
                target_feature=target_feature,
                target_band=target_band,
                target_layer=target_layer,
                buffer_meters=buffer_meters,
                gvi_buffer_min_m=gvi_buffer_min_m,
                gvi_buffer_max_m=gvi_buffer_max_m,
                gvi_buffer_step_m=gvi_buffer_step_m,
                ndvi_buffer_min_m=ndvi_buffer_min_m,
                ndvi_buffer_max_m=ndvi_buffer_max_m,
                ndvi_buffer_step_m=ndvi_buffer_step_m,
                gvi_ladder_spacing=gvi_ladder_spacing,
                gvi_ladder_rungs=int(gvi_ladder_rungs),
                ndvi_ladder_spacing=ndvi_ladder_spacing,
                ndvi_ladder_rungs=int(ndvi_ladder_rungs),
                n_bins=n_bins,
                cache_dir=cache_dir,
                cgi_formula=cgi_formula,
                covariate_columns=outcome_covs,
                covariate_types=dict(covariate_types or {}),
                categorical_missing=str(categorical_missing),
                longitudinal_spec=longitudinal_spec,
                cgi_grid_spacing_m=cgi_grid_spacing_m,
                exposure_kernel=exposure_kernel,
                exposure_radius_m=float(exposure_radius_m),
                exposure_plateau_m=float(exposure_plateau_m),
                exposure_sigma_m=float(exposure_sigma_m),
                gvi_min_coverage=float(gvi_min_coverage),
                drop_collinear_channels=bool(drop_collinear_channels),
                whole_grid_scaling=whole_grid_scaling,
                area_balanced_split=area_balanced_split,
                spatial_adjust_method=spatial_adjust_method,
                spatial_adjust_df=spatial_dfs,
                spatial_adjust_eps_m=spatial_adjust_eps_m,
                spatial_adjust_criterion=str(spatial_adjust_criterion),
                spatial_adjust_neighbours=int(spatial_adjust_neighbours),
                spatial_adjust_knots_min=int(spatial_adjust_knots_min),
                spatial_adjust_knots_max=int(spatial_adjust_knots_max),
                spatial_paired_smooth=str(spatial_paired_smooth),
                spatial_adjust_scale_m=spatial_scales or None,
                spatial_adjust_min_component=spatial_adjust_min_component,
                spatial_tune_scale_m=spatial_tune_scale_m or None,
                spatial_adjust_select=spatial_adjust_select,
                spatial_tune_method=str(spatial_tune_method),
                spatial_tune_select=str(spatial_tune_select),
                spatial_plus_groups_column=spatial_plus_groups_column or None,
                spatial_plus_k=int(spatial_plus_k),
                spatial_plus_criterion=str(spatial_plus_criterion),
                spatial_plus_checks=list(spatial_plus_checks or []),
                spatial_plus_step1_covariates=bool(spatial_plus_step1_covariates),
                spatial_select_scales_m=spatial_select_scales_m,
                spatial_select_criterion=str(spatial_select_criterion),
                spatial_select_controls=str(spatial_select_controls),
                residualize_method=residualize_method,
                residualize_spline_df=int(residualize_spline_df),
                residualize_spline_min_unique=int(residualize_spline_min_unique),
                exposure_response_spline_df=int(exposure_response_spline_df),
                search_scoring_method=search_scoring_method,
                negative_control_columns=outcome_ncs,
                comparator_columns=outcome_cmps,
                weight_column=weight_column or None,
                weight_search=bool(weight_search),
                null_group_column=(
                    outer_null_group
                    if int(outer_splits) > 1 and int(outer_null_runs or 0) > 0
                    else None
                ),
            )

            # ────────────────────────────────────────────
            # Target and greenery inputs
            # ────────────────────────────────────────────
            ctx.progress(
                value=prog_ledger(), status_text=f"{prefix}Loading target data..."
            )
            stage(skey("load_target"), RUNNING)
            engine.load_target()
            stage(skey("load_target"), DONE)

            if not veg_path:
                ctx.progress(
                    value=prog_ledger(),
                    status_text=f"{prefix}Downloading GVI Vegetation data...",
                )
            elif not terrain_path:
                ctx.progress(
                    value=prog_ledger(),
                    status_text=f"{prefix}Downloading GVI Terrain data...",
                )
            elif not ndvi_path:
                ctx.progress(
                    value=prog_ledger(),
                    status_text=f"{prefix}Downloading NDVI satellite data...",
                )
            else:
                ctx.progress(
                    value=prog_ledger(),
                    status_text=f"{prefix}Loading provided metric files...",
                )

            if ctx.is_cancelled():
                return {"output_paths": output_paths}

            last_update_time = {"veg": 0.0, "terrain": 0.0}

            def gvi_progress_callback(
                component, curr, total, _last: dict = last_update_time
            ):
                current_time = time.time()
                if current_time - _last.get(component, 0) < 0.5 and curr != total:
                    return
                _last[component] = current_time
                gvi_progress = {
                    "component": component,
                    "current": curr,
                    "total": total,
                    "percent": 100 * curr / total if total > 0 else 0,
                }
                ctx.set_extra(gvi_progress=gvi_progress)
                ctx.heartbeat()

            def cancel_check():
                # Every fusion stage polls this, so blocking here holds the
                # run at a stage boundary; the Optuna study, caches, and
                # ledger are untouched and a resume continues from there.
                if hasattr(ctx, "wait_while_paused"):
                    ctx.wait_while_paused()
                return ctx.is_cancelled()

            # Give the engine the same predicate so its inner loops (coverage
            # probe, Optuna study, reporting resamples) can answer a cancel
            # without waiting for the next stage boundary.
            engine._cancel_callback = cancel_check

            stage(skey("load_metrics"), RUNNING)
            if longitudinal_spec is None:
                if shared_metric_data is None:
                    engine.load_metrics(
                        veg_file=veg_path,
                        terrain_file=terrain_path,
                        ndvi_file=ndvi_path,
                        cache_metrics=cache_metrics,
                        gvi_api_key=gvi_api_key,
                        ndvi_start_date=ndvi_start_date,
                        ndvi_end_date=ndvi_end_date,
                        ndvi_project_id=ndvi_project_id,
                        progress_callback=gvi_progress_callback,
                        cancel_callback=cancel_check,
                        ndvi_resolution_m=ndvi_resolution_m,
                        gvi_grid_spacing_m=gvi_grid_spacing_m,
                    )
                    shared_metric_data = (
                        engine.veg_data,
                        engine.terrain_data,
                        engine.ndvi_data,
                    )
                else:
                    # Every outcome shares the same target extent + metric
                    # paths, so reuse the first outcome's cropped frames instead
                    # of re-reading them from disk.
                    engine.adopt_metric_data(
                        *shared_metric_data,
                        ndvi_resolution_m=ndvi_resolution_m,
                        gvi_grid_spacing_m=gvi_grid_spacing_m,
                    )
                    _log_fusion(
                        "INFO",
                        f"[{label}] Reusing metric data loaded for the first "
                        "outcome (skipped re-reading veg / terrain / NDVI).",
                    )
            else:
                # Longitudinal mode bypasses ``load_metrics`` (whose path
                # builds one cross-sectional source per channel); the per-
                # wave files are loaded in the prepare_longitudinal stage
                # below and registered via ``set_longitudinal_metric_sources``.
                _log_fusion(
                    "INFO",
                    f"[{label}] Longitudinal mode: per-wave metric files will "
                    "load in the prepare_longitudinal stage.",
                )
            stage(skey("load_metrics"), DONE)

            # Per-wave file resolution + engine injection. Wide-mode also
            # loads N per-wave target frames here. Long-mode skips the wide
            # frames branch and uses the single ``load_target`` result.
            if longitudinal_spec is not None:
                stage(skey("prepare_longitudinal"), RUNNING)
                ctx.progress(
                    value=prog_ledger(),
                    status_text=f"{prefix}Loading per-wave files...",
                )
                # Year-aware cross-sectional: the target has no entity column of
                # its own, so each row becomes its own entity and its wave is
                # the year it was measured. A genuine longitudinal target
                # already carries the entity column and derives its own wave
                # labels during intake, so it is left untouched here.
                _needs_synthetic_entity = (
                    longitudinal_spec.derive_wave_from_date
                    and engine.target_gdf is not None
                    and longitudinal_spec.entity_id_col not in engine.target_gdf.columns
                )
                if _needs_synthetic_entity:
                    from geofuse.longitudinal import parse_date_column as _parse_date

                    tgdf = engine.target_gdf
                    date_col = longitudinal_spec.date_col
                    if date_col not in tgdf.columns:
                        raise ValueError(
                            f"derive_wave_from_date: date column {date_col!r} "
                            f"is not present in the target frame."
                        )
                    parsed_dates = _parse_date(tgdf[date_col])
                    wave_col_name = longitudinal_spec.wave_col or "_gf_year"
                    entity_col_name = longitudinal_spec.entity_id_col
                    tgdf[wave_col_name] = parsed_dates.dt.year.astype("Int64").astype(
                        str
                    )
                    tgdf[entity_col_name] = np.arange(len(tgdf)).astype(str)
                    _log_fusion(
                        "INFO",
                        f"[{label}] Synthesised wave column {wave_col_name!r} "
                        f"and entity column {entity_col_name!r} for year-aware "
                        "cross-sectional run.",
                    )
                if longitudinal_spec.intake_mode == "wide":
                    # Iterate the file map, not the wave list: under year-keyed
                    # waves a file is a container whose rows carry their own
                    # wave, so its label is only a log/provenance string.
                    wide_frames: list[tuple[str, gpd.GeoDataFrame]] = []
                    keep_cols = _longitudinal_target_intake_columns(
                        longitudinal_spec, target_feature, outcome_covs, outcome_ncs
                    )
                    for (
                        wave_label,
                        wpath,
                    ) in longitudinal_spec.target_files_per_wave.items():
                        wide_frames.append(
                            (wave_label, read_vector_subset(wpath, keep_cols))
                        )
                    engine.set_longitudinal_wave_frames(wide_frames)
                    _log_fusion(
                        "INFO",
                        f"[{label}] Loaded {len(wide_frames)} per-wave target "
                        f"files (wide intake), keeping columns {keep_cols}.",
                    )
                    # The engine owns them now and concatenates them into one
                    # long frame; holding a second reference here would keep
                    # the per-file copies alive for the whole run.
                    del wide_frames
                # Register the file paths only. The engine opens one temporal
                # key's files when it needs them and frees them before the
                # next, so a study with many keys never holds every metric
                # file at once.
                engine.set_longitudinal_metric_sources(
                    {
                        ch: dict(longitudinal_spec.greenery_files[ch])
                        for ch in GREENERY_CHANNELS
                    },
                    _load_longitudinal_metric_file,
                )
                key_noun = "year" if longitudinal_spec.derive_wave_from_date else "wave"
                for ch in GREENERY_CHANNELS:
                    files = longitudinal_spec.greenery_files[ch]
                    n_unique = len(set(files.values()))
                    _log_fusion(
                        "INFO",
                        f"[{label}] Registered {ch}: {len(files)} {key_noun}(s), "
                        f"{n_unique} distinct file(s) — opened on demand.",
                    )
                stage(skey("prepare_longitudinal"), DONE)
                if ctx.is_cancelled():
                    return {"output_paths": output_paths}

            # ────────────────────────────────────────────
            # Spatial pre-processing
            # ────────────────────────────────────────────
            # Sample materialization + the on-disk pre-aggregation cache form one
            # "spatial pre-processing" stage; prepare_fusion_data feeds the cache.
            stage(skey("preaggregate"), RUNNING)
            ctx.progress(
                value=prog_ledger(),
                status_text=(
                    f"{prefix}Preparing fusion samples "
                    "(can take a while on large polygon targets)..."
                ),
            )
            fusion_df = engine.prepare_fusion_data()
            if ctx.is_cancelled():
                return {"output_paths": output_paths}

            # Mandatory spatial pre-processing (first compute step): build or
            # reuse the on-disk per-(entity, radius) stat cache so every Optuna
            # trial is a fast column read instead of recomputing buffer
            # aggregations. Resumable across cancels/crashes.
            _last_pct = {"v": -1}

            def preaggr_progress(
                current: int,
                total: int,
                _last: dict = _last_pct,
                _prefix: str = prefix,
            ) -> None:
                pct = (current * 100) // max(1, total)
                if pct == _last["v"]:
                    return
                _last["v"] = pct
                ctx.set_extra(
                    preaggr_progress={
                        "current": current,
                        "total": total,
                        "percent": pct,
                    }
                )
                stage_progress(skey("preaggregate"), pct / 100.0)
                ctx.progress(
                    value=prog_ledger(),
                    status_text=(
                        f"{_prefix}Spatial pre-processing: "
                        f"{current:,}/{total:,} grid cells ({pct}%)"
                    ),
                )
                ctx.heartbeat()

            completed = engine.precompute_aggregations(
                progress_callback=preaggr_progress,
                cancel_callback=cancel_check,
            )
            # Clear the dedicated preaggr_progress sub-bar so it doesn't linger
            # past this stage in the monitor.
            ctx.set_extra(preaggr_progress=None)
            if not completed or ctx.is_cancelled():
                return {"output_paths": output_paths}
            stage(skey("preaggregate"), DONE)

            # Pre-flight data sanity: an outcome or covariate whose SD dwarfs
            # its inter-percentile spread is almost certainly corrupted
            # (uncleaned sentinels, a units mix-up). Warn loudly so a bad input
            # is caught before hours of fitting, but don't refuse — the user
            # cleans inputs outside the toolbox and may know better.
            try:
                dispersion = engine.check_covariate_dispersion()
                if dispersion["flagged"]:
                    by_col = {c["column"]: c for c in dispersion["columns"]}
                    detail = "; ".join(
                        f"{c} (std={by_col[c]['std']:.3g} vs "
                        f"p90−p10={by_col[c]['spread']:.3g})"
                        for c in dispersion["flagged"]
                    )
                    _log_fusion(
                        "WARN",
                        f"[{label}] Data sanity: {len(dispersion['flagged'])} "
                        f"column(s) have a standard deviation more than "
                        f"{dispersion['spread_ratio']:.0f}× their p90−p10 spread — "
                        f"likely corrupted input. Verify before trusting results: "
                        f"{detail}.",
                    )
            except Exception as exc:
                _log_fusion("WARN", f"[{label}] Dispersion sanity check failed: {exc}.")

            # Optional iterative-VIF collinearity check on the study's channels
            # at the CGI grid pixels.
            if check_collinearity:
                try:
                    # Pass ``fusion_df`` explicitly — this stage runs
                    # before ``split_data``, so ``engine.train_val_data``
                    # and ``engine.test_data`` are still ``None``.
                    collinearity_report = engine.check_channel_collinearity(
                        data=fusion_df,
                        vif_threshold=float(vif_threshold),
                    )
                    if collinearity_report and engine._high_vif_channels:
                        _log_fusion(
                            "WARN",
                            f"[{label}] Collinearity check: "
                            f"{sorted(engine._high_vif_channels)} above the VIF "
                            f"threshold (kept in the search). VIFs (initial): "
                            f"{dict(zip(collinearity_report['channels_in'], collinearity_report['initial_vifs'], strict=False))}.",
                        )
                    elif collinearity_report:
                        _log_fusion(
                            "OK",
                            f"[{label}] Collinearity check passed (max VIF ≤ "
                            f"{vif_threshold}).",
                        )
                except Exception as exc:
                    _log_fusion(
                        "WARN",
                        f"[{label}] Collinearity check failed: {exc}. "
                        "Continuing with every channel.",
                    )

            # Config fingerprint keys the per-job caches; ``suffix`` forces a
            # fresh artifact namespace when the user opts out of resume.
            suffix = (
                ""
                if resume_existing_study
                else datetime.now().strftime("%Y%m%dT%H%M%S")
            )
            config_fp = _fusion_config_fingerprint(
                buffer_meters=float(buffer_meters),
                gvi_buffer_min_m=float(gvi_buffer_min_m),
                gvi_buffer_max_m=float(gvi_buffer_max_m),
                gvi_buffer_step_m=float(gvi_buffer_step_m),
                ndvi_buffer_min_m=float(ndvi_buffer_min_m),
                ndvi_buffer_max_m=float(ndvi_buffer_max_m),
                ndvi_buffer_step_m=float(ndvi_buffer_step_m),
                cgi_formula=cgi_formula,
                covariate_columns=outcome_covs,
                covariate_types=dict(covariate_types or {}),
                whole_grid_scaling=bool(whole_grid_scaling),
                cgi_grid_spacing_m=cgi_grid_spacing_m,
                area_balanced_split=bool(area_balanced_split),
                test_size=float(test_size),
                spatial_split=bool(spatial_split),
                spatial_block_size_m=spatial_block_size_m,
                n_spatial_blocks=n_spatial_blocks,
                spatial_adjust_method=_fingerprint_spelling(
                    spatial_adjust_method, spatial_adjust_select, spatial_tune_method
                ),
                spatial_adjust_df=spatial_dfs,
                spatial_adjust_eps_m=spatial_adjust_eps_m,
                spatial_options={
                    **_non_default_options(spatial_settings),
                    **scale_settings,
                    **{
                        k: (",".join(map(str, v)) if isinstance(v, list) else v)
                        for k, v in tune_options.items()
                    },
                },
                residualize_options=(
                    _non_default_options(spline_settings)
                    if residualize_method == "spline"
                    else None
                ),
                gvi_ladder_spacing=gvi_ladder_spacing,
                gvi_ladder_rungs=int(gvi_ladder_rungs),
                ndvi_ladder_spacing=ndvi_ladder_spacing,
                ndvi_ladder_rungs=int(ndvi_ladder_rungs),
                exposure_kernel=exposure_kernel,
                exposure_radius_m=float(exposure_radius_m),
                exposure_plateau_m=float(exposure_plateau_m),
                exposure_sigma_m=float(exposure_sigma_m),
                gvi_min_coverage=float(gvi_min_coverage),
                drop_collinear_channels=bool(drop_collinear_channels),
                categorical_missing=str(categorical_missing),
                split_seed=int(split_seed),
                spatial_split_mode=str(spatial_split_mode),
            )

            def _standalone_study_name(
                ch: str,
                _suffix: str = suffix,
                _label: str = label,
                _config_fp: str = config_fp,
            ) -> str:
                ch_suffix = ch if resume_existing_study else f"{ch}_{_suffix}"
                return _build_fusion_study_name(
                    target_display_name=target_display_name,
                    label=_label,
                    objective_metric=objective_metric,
                    suffix=ch_suffix,
                    config_fingerprint=_config_fp,
                )

            # ────────────────────────────────────────────
            # Held-out split
            # ────────────────────────────────────────────
            # One held-out test split + the train+val pool that the sweep
            # selection resamples.
            stage(skey("split"), RUNNING)
            ctx.progress(
                value=prog_ledger(),
                status_text=f"{prefix}Splitting data into train / val / test...",
            )
            engine.split_data(
                fusion_df=fusion_df,
                test_size=test_size,
                random_state=int(split_seed),
                spatial_split=bool(spatial_split),
                spatial_block_size_m=spatial_block_size_m,
                n_spatial_blocks=n_spatial_blocks,
                spatial_split_mode=str(spatial_split_mode),
            )
            stage(skey("split"), DONE)

            # Partial distance correlation is O(n²) in entities even with the
            # cached-side scorer (each trial still builds the composite's
            # distance matrix), and above the cached-path budget it falls back
            # to the stock estimator entirely. Plain distance_corr uses the
            # fast O(n log n) estimator and is unaffected. Warn rather than
            # cap so the metric stays exact.
            if objective_metric == "partial_distance_corr" and outcome_covs:
                try:
                    n_entities = (
                        int(fusion_df["polygon_id"].nunique())
                        if "polygon_id" in fusion_df.columns
                        else int(len(fusion_df))
                    )
                except Exception:
                    n_entities = 0
                if n_entities > 5000:
                    _log_fusion(
                        "WARN",
                        f"[{label}] partial_distance_corr scores are O(n²) over "
                        f"{n_entities:,} entities with covariates — trials and "
                        "reporting CIs will take noticeably longer"
                        + (
                            " (and the cached fast path is disabled at this "
                            "entity count)"
                            if n_entities > _pdcor_mod.MAX_CACHE_N
                            else ""
                        )
                        + ". 'distance_corr' (fast) or 'spearman' are cheaper "
                        "covariate-aware objectives if runtime matters.",
                    )

            # The sweep is exhaustive, so a standalone's grid is simply smaller
            # (one channel's radius x statistic instead of the product) and no
            # trial-budget scaling is needed.

            def _study_progress_cb(
                study_label: str, stage_key: str | None = None, _prefix: str = prefix
            ):
                """Per-stage callback → live caption, progress bar, stage row.

                Throttled to ~0.4 s (always fires on the last step) so the
                job card shows "<study>: k / N steps" without flooding the
                store. When ``stage_key`` is given it also advances that
                running search stage's ledger fraction (via ``stage_progress``,
                which self-throttles the synchronous SQLite write) and steps the
                ledger-derived main bar.
                """
                state = {"t": 0.0}

                def _cb(done: int, total: int) -> None:
                    now = time.monotonic()
                    if done < total and (now - state["t"]) < 0.4:
                        return
                    state["t"] = now
                    pct = (100.0 * done / total) if total else 0.0
                    if stage_key is not None:
                        stage_progress(
                            stage_key,
                            (done / total) if total else 0.0,
                            f"{done:,}/{total:,} steps",
                        )
                    ctx.progress(
                        value=prog_ledger() if stage_key is not None else None,
                        status_text=f"{_prefix}{study_label}: {done:,}/{total:,} steps",
                        fusion_study_progress={
                            "study": study_label,
                            "current": int(done),
                            "total": int(total),
                            "percent": float(pct),
                        },
                    )

                return _cb

            # ────────────────────────────────────────────
            # Sweep + posterior (dominant compute)
            # ────────────────────────────────────────────
            # Headline params: the configuration the sweep picked on the
            # train+val pool, with posterior-mean weights. The sub-bar and the
            # running-stage fraction both live here, so the stage and the
            # progress counter agree.
            stage(skey("optimize"), RUNNING)
            ctx.progress(
                value=prog_ledger(),
                status_text=(
                    f"{prefix}Sweep + posterior "
                    f"({int(sweep_splits)} splits, {int(discovery_reps)} replicates)..."
                ),
            )
            headline_params = engine.fit_bayesian_index(
                metric=objective_metric,
                forms=index_forms,
                sweep_splits=int(sweep_splits),
                reps=int(discovery_reps),
                shuffles=int(discovery_shuffles),
                gain_splits=int(gain_splits),
                null_runs=int(null_calibration_runs),
                draws=int(posterior_draws),
                warmup=int(posterior_warmup),
                chains=int(posterior_chains),
                radius_prior=str(radius_prior),
                seed=42,
                cancel_callback=cancel_check,
                progress_callback=_study_progress_cb("CGI", skey("optimize")),
                synergy_warm_start=bool(synergy_warm_start),
            )
            engine.best_params = dict(headline_params)
            cgi_discovery_summary = _posterior_summary(headline_params)
            # Kept for the results bundle's schema. The sweep has no master
            # Optuna study, so there is no best/robust trial pool.
            best_params: dict = {}
            robust_trials: list = []
            if ctx.is_cancelled():
                return {"output_paths": output_paths}
            stage(skey("optimize"), DONE)

            # ────────────────────────────────────────────
            # Score the held-out test set
            # ────────────────────────────────────────────
            stage(skey("evaluate"), RUNNING)
            ctx.progress(
                value=prog_ledger(),
                status_text=f"{prefix}Scoring held-out test set...",
            )
            test_results = engine.evaluate_on_test(
                params=headline_params, metric=objective_metric
            )
            stage(skey("evaluate"), DONE)

            # ────────────────────────────────────────────
            # Replicate statistics: the long tail
            # ────────────────────────────────────────────
            # Test-set percentile bootstrap CI, relationship direction, and the
            # held-out effect sizes / permutation p-value — thousands of
            # replicates, named for what it is instead of hiding under
            # "evaluate".
            stage(
                skey("report_stats"),
                RUNNING,
                f"Test CI: {report_ci_n:,} bootstrap replicates...",
            )
            ctx.progress(
                value=prog_ledger(),
                status_text=(
                    f"{prefix}Bootstrap CIs, effects & permutation tests "
                    f"({report_ci_n:,} replicates)..."
                ),
            )
            # Independent held-out effect size + percentile bootstrap CI.
            try:
                cgi_test_ci = engine.bootstrap_test_score_ci(
                    headline_params,
                    objective_metric,
                    n_bootstrap=report_ci_n,
                    ci_level=0.95,
                    method="percentile",
                    seed=42,
                )
                test_results["test_ci"] = cgi_test_ci
            except Exception as exc:
                _log_fusion("WARN", f"[{label}] Bootstrap CI failed: {exc}")

            # Direction of the greenery↔outcome relationship (distance
            # correlation is unsigned, so the sign is reported separately).
            cgi_direction = _direction_sign(engine, headline_params, objective_metric)

            # Held-out test effect (the headline) plus a descriptive whole-data
            # figure, per-subset bootstrap CIs, and the held-out permutation
            # p-value — all in the objective metric's own units.
            cgi_effects: dict | None = None
            try:
                cgi_effects = engine.evaluate_effects(
                    headline_params,
                    objective_metric,
                    n_bootstrap=int(report_effects_bootstrap),
                    n_perm=int(report_effects_permutations),
                    seed=42,
                )
                if cgi_effects and cgi_effects.get("test"):
                    _t = cgi_effects["test"]
                    _a = cgi_effects.get("all") or {}
                    _log_fusion(
                        "OK",
                        f"[{label}] Held-out test {objective_metric}="
                        f"{_t.get('score')} "
                        f"[{_t.get('lower')}, {_t.get('upper')}], "
                        f"p={_t.get('p_value')}; whole-data (in-sample) "
                        f"{_a.get('score')}.",
                    )
            except Exception as exc:
                _log_fusion("WARN", f"[{label}] Whole-data effects failed: {exc}")

            # No master Optuna study, so there is no per-trial
            # test sidecar to build.
            cgi_per_trial_test: dict[int, dict[str, float]] = {}
            stage(skey("report_stats"), DONE)

            stage(skey("apply"), RUNNING)
            ctx.progress(
                value=prog_ledger(), status_text=f"{prefix}Applying fusion weights..."
            )
            composite_df = engine.apply_fusion()
            # One row per target entity, written now so it survives the
            # process boundary (the live frame does not).
            entity_table_path: str | None = None
            try:
                entity_table_path = write_entity_table(
                    engine,
                    composite_df,
                    os.path.join(
                        job_artifacts_root,
                        (
                            f"composite_entities__{_STUDY_NAME_UNSAFE.sub('_', label)}"
                            if multi_outcome
                            else "composite_entities"
                        ),
                    ),
                )
                output_paths.append(entity_table_path)
            except Exception as exc:
                _log_fusion("WARN", f"[{label}] Per-entity table not written: {exc}")
            stage(skey("apply"), DONE)

            # ────────────────────────────────────────────
            # Post-hoc multi-metric reporting
            # ────────────────────────────────────────────
            # Re-score the trial pool on the test set with all four mixedlm_*
            # metrics, so metric agreement is visible. Skipped when the spec is
            # only routing files per year and the scorer is OLS.
            if mixedlm_postscore_enabled:
                stage(skey("mixedlm_postscore"), RUNNING)
                ctx.progress(
                    value=prog_ledger(),
                    status_text=(
                        f"{prefix}Scoring all MixedLM metrics on robust trials..."
                    ),
                )
                postscore_dir = os.path.join(job_artifacts_root, "study_results")
                csv_basename = (
                    f"mixedlm_metrics__{label}.csv"
                    if multi_outcome
                    else "mixedlm_metrics.csv"
                )
                try:
                    _compute_mixedlm_post_metrics(
                        engine,
                        postscore_dir,
                        winning_params=headline_params,
                        csv_basename=csv_basename,
                        log=_log_fusion,
                    )
                except Exception as exc:
                    _log_fusion(
                        "WARN",
                        f"[{label}] Post-hoc MixedLM scoring failed: {exc}",
                    )
                stage(skey("mixedlm_postscore"), DONE)

            # ────────────────────────────────────────────
            # Standalone discoveries
            # ────────────────────────────────────────────
            # One search per channel, reusing the engine, its cache and split.
            # Each overwrites the engine's active channel and best params, so
            # snapshot the CGI state here and restore it after the loop.
            cgi_best_value = float(
                headline_params.get("__cell_q_worst__", float("nan"))
            )
            cgi_best_params = engine.best_params

            standalones_bundle: dict[str, dict] = {}
            for ch in standalones:
                if ctx.is_cancelled():
                    return {"output_paths": output_paths}
                ch_disp = _STANDALONE_CHANNEL_LABELS.get(ch, ch)
                stage(skey(f"standalone_{ch}"), RUNNING)
                ctx.progress(
                    value=prog_ledger(),
                    status_text=(
                        f"{prefix}Standalone {ch_disp} sweep + posterior "
                        f"({int(sweep_splits)} splits)..."
                    ),
                )
                ch_study_name = _standalone_study_name(ch)
                # Pin the active channel so the sweep scores this channel
                # alone, through the same discovery the CGI gets. The channel
                # stays pinned through the composite write below; the CGI state
                # is restored after the loop.
                engine._active_greenery_channel = ch
                ch_best = engine.fit_bayesian_index(
                    metric=objective_metric,
                    forms=index_forms,
                    sweep_splits=int(sweep_splits),
                    reps=int(discovery_reps),
                    shuffles=int(discovery_shuffles),
                    gain_splits=0,  # nothing to compare a standalone against
                    null_runs=int(null_calibration_runs),
                    draws=int(posterior_draws),
                    warmup=int(posterior_warmup),
                    chains=int(posterior_chains),
                    radius_prior=str(radius_prior),
                    seed=42,
                    cancel_callback=cancel_check,
                    progress_callback=_study_progress_cb(
                        f"Standalone: {ch_disp}", skey(f"standalone_{ch}")
                    ),
                )
                engine.best_params = dict(ch_best)
                ch_headline_params = dict(ch_best)
                ch_discovery_summary = _posterior_summary(ch_best)
                stage(skey(f"standalone_{ch}"), DONE)

                # Test scoring, CIs, subset scores, composite TIFF, and the
                # optional MixedLM post-score form this channel's report stage.
                stage(skey(f"standalone_{ch}_report"), RUNNING)
                ctx.progress(
                    value=prog_ledger(),
                    status_text=f"{prefix}Standalone {ch_disp} test scoring & reports...",
                )
                ch_test = engine.evaluate_on_test(
                    params=ch_headline_params, metric=objective_metric
                )
                try:
                    ch_test_ci = engine.bootstrap_test_score_ci(
                        ch_headline_params,
                        objective_metric,
                        n_bootstrap=report_ci_n,
                        ci_level=0.95,
                        method="percentile",
                        seed=42,
                    )
                    ch_test["test_ci"] = ch_test_ci
                except Exception as exc:
                    _log_fusion(
                        "WARN",
                        f"[{label}] Standalone {ch} bootstrap CI failed: {exc}",
                    )
                ch_direction = _direction_sign(
                    engine, ch_headline_params, objective_metric
                )

                # Per-subset scores (train / val / test / all) for this
                # standalone, computed while ``_active_greenery_channel`` is
                # still pinned to ``ch`` so the composite is the single-channel
                # value the study optimized. Gives the standalone the same
                # subset-score parity the CGI study has.
                ch_subset_scores: dict | None = None
                try:
                    ch_subset_scores = engine.compute_subset_scores(
                        params=ch_headline_params,
                        metric=objective_metric,
                    )
                except Exception as exc:
                    _log_fusion(
                        "WARN",
                        f"[{label}] Standalone {ch} subset-score "
                        f"computation failed: {exc}",
                    )

                # Composite TIFF for this standalone (no master study → no
                # per-trial plots). Written into its own subdirectory.
                ch_report_dir = os.path.join(
                    job_artifacts_root, "study_results", f"standalone_{ch}"
                )
                ch_averaged_params: dict = dict(ch_headline_params)
                # The same transfer test as the CGI's, so the report shows
                # whether the composite is more or less specific than a single
                # channel.
                ch_negative_controls = _negative_control_report(
                    engine,
                    ch_averaged_params,
                    objective_metric,
                    int(report_paired_bootstrap),
                    label=label,
                    log=_log_fusion,
                )
                ch_composite_path = os.path.join(
                    job_artifacts_root, f"composite_greenery_{ch}.tif"
                )
                try:
                    if write_composite_map:
                        engine.generate_composite_greenery_map(
                            output_path=ch_composite_path,
                        )
                        _log_fusion(
                            "OK",
                            f"[{label}] Standalone {ch}: composite TIFF written "
                            f"to {ch_report_dir}.",
                        )
                    else:
                        engine.write_composite_params(
                            ch_composite_path.replace(".tif", "_params.json")
                        )
                except Exception as exc:
                    _log_fusion(
                        "WARN",
                        f"[{label}] Standalone {ch} composite generation "
                        f"failed: {exc}",
                    )

                ch_best_value = float(ch_best.get("__cell_q_worst__", float("nan")))
                standalones_bundle[ch] = {
                    "channel": ch,
                    "best_params": ch_best,
                    "averaged_params": ch_averaged_params,
                    "best_value": ch_best_value,
                    "robust_trials": [],
                    "all_completed_trials": [],
                    "per_trial_test": {},
                    "test_results": ch_test,
                    "subset_scores": ch_subset_scores,
                    "discovery_summary": ch_discovery_summary,
                    "direction_sign": ch_direction,
                    "negative_controls": ch_negative_controls,
                    "objective_metric": objective_metric,
                    "study_name": ch_study_name,
                    "report_dir": ch_report_dir,
                }
                # Post-hoc all-4 MixedLM metrics for this standalone, written
                # to a per-channel CSV beside the CGI one. The engine's
                # ``_active_greenery_channel`` is still set to ``ch`` here
                # so ``evaluate_on_test`` builds the right composite. Skipped
                # in OLS-scoring longitudinal mode (same gate as the CGI
                # post-score block above).
                if mixedlm_postscore_enabled:
                    ps_dir = os.path.join(job_artifacts_root, "study_results")
                    ps_basename = (
                        f"mixedlm_metrics__{label}__{ch}.csv"
                        if multi_outcome
                        else f"mixedlm_metrics__{ch}.csv"
                    )
                    try:
                        _compute_mixedlm_post_metrics(
                            engine,
                            ps_dir,
                            winning_params=ch_best,
                            csv_basename=ps_basename,
                            log=_log_fusion,
                        )
                    except Exception as exc:
                        _log_fusion(
                            "WARN",
                            f"[{label}] Standalone {ch} post-hoc MixedLM "
                            f"scoring failed: {exc}",
                        )
                stage(skey(f"standalone_{ch}_report"), DONE)

            # Restore the engine to its CGI state so downstream code that reads
            # ``engine.best_params`` / ``engine._active_greenery_channel`` sees
            # the CGI run.
            if standalones:
                engine.best_params = cgi_best_params
                engine._active_greenery_channel = "cgi"

            # ────────────────────────────────────────────
            # AIC/BIC vs the best standalone
            # ────────────────────────────────────────────
            cgi_vs_standalone_aic_bic: dict | None = None
            if standalones:
                cgi_vs_standalone_aic_bic = _compare_cgi_vs_standalone(
                    engine,
                    standalones_bundle,
                    headline_params,
                    objective_metric,
                    longitudinal=longitudinal_spec is not None,
                    log=_log_fusion,
                )
                if cgi_vs_standalone_aic_bic and cgi_vs_standalone_aic_bic.get("ok"):
                    _log_fusion(
                        "OK",
                        f"[{label}] CGI vs standalone, in-sample AIC/BIC "
                        f"({cgi_vs_standalone_aic_bic['best_channel']}): "
                        f"ΔAIC={cgi_vs_standalone_aic_bic['delta_aic']:.1f}, "
                        f"ΔBIC={cgi_vs_standalone_aic_bic['delta_bic']:.1f} → "
                        f"{cgi_vs_standalone_aic_bic['verdict']}.",
                    )

            # Paired bootstrap objective difference (CGI − standalone) on the
            # held-out rows, in the metric's own units — computed for every
            # standalone channel as one family and Holm-corrected across it, so
            # comparing CGI against several channels doesn't inflate
            # significance. The headline verdict is the channel chosen on the
            # train+val pool; AIC/BIC stays a secondary, in-sample report.
            cgi_vs_standalone_paired: dict | None = None
            cgi_vs_standalone_paired_family: list[dict] = []
            if standalones and standalones_bundle:
                # The job's own standalone list, so a two-channel study's
                # ``gvi`` arm is in the family rather than dropped from it —
                # which would also change what the Holm correction is over.
                for ch in [c for c in standalones if c in standalones_bundle]:
                    ch_bundle = standalones_bundle[ch]
                    ch_params = (
                        ch_bundle.get("averaged_params")
                        or ch_bundle.get("best_params")
                        or {}
                    )
                    # Each standalone gets its own exposure–response table. The
                    # single-channel arm is what a published NDVI result is read
                    # against, so it needs the same per-IQR effect, quantile
                    # gradient and non-linearity test as the composite.
                    prev_channel = getattr(engine, "_active_greenery_channel", "cgi")
                    try:
                        engine._active_greenery_channel = ch
                        ch_bundle["exposure_response"] = (
                            engine.compute_exposure_response(
                                params=ch_params,
                                iqr=_fixed_scale(fixed_iqr, ch, exposure_iqr),
                            )
                        )
                    except Exception as exc:
                        _log_fusion(
                            "WARN",
                            f"[{label}] Exposure-response ({ch}) failed: {exc}",
                        )
                    finally:
                        engine._active_greenery_channel = prev_channel
                    try:
                        pd_res = engine.paired_objective_difference(
                            headline_params,
                            ch_params,
                            ch,
                            objective_metric,
                            n_bootstrap=int(report_paired_bootstrap),
                            seed=42,
                        )
                    except Exception as exc:
                        _log_fusion(
                            "WARN", f"[{label}] Paired difference ({ch}) failed: {exc}"
                        )
                        pd_res = None
                    if pd_res:
                        cgi_vs_standalone_paired_family.append(pd_res)

            if cgi_vs_standalone_paired_family:
                try:
                    comparison_ch, _ = comparison_channel(
                        standalones_bundle,
                        [c for c in standalones if c in standalones_bundle],
                        objective_metric,
                    )
                    head = _paired_family_headline(
                        cgi_vs_standalone_paired_family, comparison_ch
                    )
                    cgi_vs_standalone_paired = head
                    if head is None:
                        _log_fusion(
                            "WARN",
                            f"[{label}] CGI vs standalones: no paired row for "
                            f"the channel chosen on train+val ({comparison_ch}), "
                            "so there is no headline comparison.",
                        )
                    else:
                        _log_fusion(
                            "OK",
                            f"[{label}] CGI vs standalones (family of "
                            f"{len(cgi_vs_standalone_paired_family)}): headline "
                            f"`{head.get('standalone_channel')}` (chosen on "
                            "train+val), held-out "
                            f"Δ={_fmt_or_na(head.get('observed_diff'), '.4f')}, "
                            f"p={_fmt_or_na(head.get('p_value'), '.4g')}, Holm "
                            f"p={_fmt_or_na(head.get('p_value_holm'), '.4g')} → "
                            f"{head.get('verdict')}.",
                        )
                except Exception as exc:
                    _log_fusion(
                        "WARN",
                        f"[{label}] CGI vs standalones summary failed: {exc}. "
                        "The run continues.",
                    )

            # ────────────────────────────────────────────
            # Comparator exposures
            # ────────────────────────────────────────────
            # Finished exposures from the target table, scored untuned on the
            # CGI's own rows, split, covariates and objective, then compared
            # with the CGI pairwise. A separate family from the standalones.
            comparators_report: dict[str, dict] = {}
            comparator_reference: dict | None = None
            cgi_vs_comparator_paired: list[dict] = []
            if outcome_cmps:
                stage(skey("comparators"), RUNNING)
                ctx.progress(
                    value=prog_ledger(),
                    status_text=f"{prefix}Scoring comparator exposures...",
                )
                if engine.is_panel:
                    _log_fusion(
                        "WARN",
                        f"[{label}] Comparators are scored for one row per entity "
                        "only; skipped for this panel.",
                    )
                    stage(
                        skey("comparators"),
                        SKIPPED,
                        "Several rows per entity: comparators are not scored.",
                    )
                else:
                    for name in outcome_cmps:
                        if ctx.is_cancelled():
                            return {"output_paths": output_paths}
                        comparators_report[name] = _comparator_report(
                            engine,
                            name,
                            headline_params,
                            objective_metric,
                            primary=name in primary_cols,
                            n_ci=report_ci_n,
                            n_effects_boot=int(report_effects_bootstrap),
                            n_perm=int(report_effects_permutations),
                            n_paired=int(report_paired_bootstrap),
                            iqr=_fixed_scale(fixed_iqr, name, exposure_iqr),
                            label=label,
                            log=_log_fusion,
                        )
                    cgi_vs_comparator_paired = _comparator_family(comparators_report)
                    try:
                        comparator_reference = _exposure_splits(
                            test_results,
                            cgi_effects,
                            engine.compute_partial_slopes(headline_params),
                        )
                    except Exception as exc:
                        _log_fusion(
                            "WARN", f"[{label}] CGI reference slopes failed: {exc}"
                        )
                    for row in cgi_vs_comparator_paired:
                        _log_fusion(
                            "OK",
                            f"[{label}] CGI vs comparator `{row['comparator']}`: "
                            f"Δ={_fmt_or_na(row.get('observed_diff'), '.4f')}, "
                            f"p={_fmt_or_na(row.get('p_value'), '.4g')}, Holm p="
                            f"{_fmt_or_na(row.get('p_value_holm'), '.4g')}"
                            + (" (descriptive)" if row.get("descriptive") else "")
                            + ".",
                        )
                    stage(skey("comparators"), DONE)

            # ────────────────────────────────────────────
            # Composite GeoTIFF (raster write)
            # ────────────────────────────────────────────
            # Runs after the standalone stages so they can advance the ledger
            # first. Failures here don't kill the run — the composite_df is
            # already captured in ``bundle``.
            stage(skey("reports"), RUNNING)
            ctx.progress(
                value=prog_ledger(),
                status_text=(
                    f"{prefix}Generating reports + composite GeoTIFF..."
                    if write_composite_map
                    else f"{prefix}Generating reports..."
                ),
            )
            report_dir = os.path.join(job_artifacts_root, "study_results")
            cgi_composite_path = os.path.join(
                job_artifacts_root, "composite_greenery.tif"
            )
            averaged_params: dict | None = dict(headline_params)
            try:
                # The composite's params file is written on every run; the map
                # itself only when asked for (``write_composite_map``).
                if write_composite_map:
                    engine.generate_composite_greenery_map(
                        output_path=cgi_composite_path,
                    )
                    _log_fusion(
                        "OK",
                        f"[{label}] Composite TIFF written to {job_artifacts_root}.",
                    )
                else:
                    engine.write_composite_params(
                        cgi_composite_path.replace(".tif", "_params.json")
                    )
            except Exception as exc:
                _log_fusion(
                    "WARN",
                    f"[{label}] Composite generation failed: {exc}",
                )
            stage(skey("reports"), DONE)

            cgi_subset_scores: dict | None = None
            try:
                cgi_subset_scores = engine.compute_subset_scores(
                    params=averaged_params or best_params,
                    metric=objective_metric,
                )
            except Exception as exc:
                _log_fusion(
                    "WARN",
                    f"[{label}] CGI subset-score computation failed: {exc}",
                )

            covariate_impact: dict | None = None
            try:
                covariate_impact = engine.compute_covariate_impact(
                    params=averaged_params or best_params,
                    metric=objective_metric,
                )
            except Exception as exc:
                _log_fusion(
                    "WARN",
                    f"[{label}] Covariate impact computation failed: {exc}",
                )

            # Longitudinal exposure–decline terms (greenery × time) on the
            # winning composite — the overall slope plus the optional
            # between/within decomposition selected in the spec.
            decline_terms: dict | None = None
            if longitudinal_spec is not None:
                try:
                    decline_terms = engine.compute_decline_terms(
                        params=averaged_params or best_params
                    )
                except Exception as exc:
                    _log_fusion(
                        "WARN",
                        f"[{label}] Decline-terms computation failed: {exc}",
                    )

            # Exposure–response shapes on the winning composite: the effect per
            # interquartile-range increase, the quartile gradient against the
            # lowest group, and a spline test of whether the linear form the
            # search assumed is right. This is the form the greenspace
            # literature reports, so it is what a replication is read against.
            exposure_response_report: dict | None = None
            try:
                exposure_response_report = engine.compute_exposure_response(
                    params=averaged_params or best_params,
                    iqr=_fixed_scale(fixed_iqr, "cgi", exposure_iqr),
                )
            except Exception as exc:
                _log_fusion(
                    "WARN",
                    f"[{label}] Exposure-response computation failed: {exc}",
                )

            # Effect modification: does the greenery association differ across
            # levels of a moderator. Reporting-stage, like the exposure-response
            # shapes — the search still optimises the greenery association, as
            # the source papers fit one pre-specified model.
            moderation_report: list[dict] = []
            try:
                moderation_report = engine.compute_moderation(
                    params=averaged_params or best_params,
                    moderator_columns=moderator_columns,
                )
            except Exception as exc:
                _log_fusion(
                    "WARN",
                    f"[{label}] Moderation computation failed: {exc}",
                )

            # Specificity: the frozen composite scored against each negative-
            # control outcome, which never entered tuning.
            negative_control_report = _negative_control_report(
                engine,
                averaged_params,
                objective_metric,
                int(report_paired_bootstrap),
                label=label,
                log=_log_fusion,
            )
            if retune_enabled:
                if (
                    outcome_ncs
                    and negative_control_report
                    and not negative_control_report.get("skipped")
                ):
                    stage(skey("negative_control_retune"), RUNNING)
                    ctx.progress(
                        value=prog_ledger(),
                        status_text=f"{prefix}Re-tuning on negative controls...",
                    )
                    try:
                        negative_control_report["retune"] = engine.retune_concordance(
                            headline_params,
                            objective_metric,
                            forms=index_forms,
                            sweep_splits=int(sweep_splits),
                            draws=int(posterior_draws),
                            warmup=int(posterior_warmup),
                            chains=int(posterior_chains),
                            radius_prior=str(radius_prior),
                            seed=42,
                            cancel_callback=cancel_check,
                        )
                        stage(skey("negative_control_retune"), DONE)
                    except JobCancelled:
                        raise
                    except Exception as exc:
                        _log_fusion(
                            "WARN",
                            f"[{label}] Negative-control re-tune failed: {exc}. "
                            "The run continues.",
                        )
                        stage(skey("negative_control_retune"), FAILED, str(exc))
                else:
                    stage(
                        skey("negative_control_retune"),
                        SKIPPED,
                        (
                            "Several rows per entity: negative controls are not "
                            "scored."
                            if engine.is_panel
                            else "No negative control left for this outcome."
                        ),
                    )

            # ────────────────────────────────────────────
            # Specificity contrast
            # ────────────────────────────────────────────
            # Is the CGI more specific than the primary comparators and the
            # comparison channel, per negative control, on the held-out rows.
            primary_cmps = [c for c in (outcome_cmps or []) if c in primary_cols]
            specificity_report: dict | None = None
            if specificity_contrast:
                sc_channel = None
                if standalones and standalones_bundle:
                    sc_channel, _ = comparison_channel(
                        standalones_bundle,
                        [c for c in standalones if c in standalones_bundle],
                        objective_metric,
                    )
                sc_bundle = standalones_bundle.get(sc_channel) or {}
                # With repeated splits, the first split scores the comparators
                # every split scores.
                sc_mode = str(outer_comparators) if int(outer_splits) > 1 else "primary"
                sc_exposures = specificity_exposures(
                    _outer.scored_comparators(
                        [c for c in (outcome_cmps or []) if c in comparators_report],
                        primary_cmps,
                        sc_mode,
                    ),
                    primary_cmps,
                    sc_channel,
                    sc_bundle.get("averaged_params") or sc_bundle.get("best_params"),
                )
                if not outcome_ncs:
                    _log_fusion(
                        "WARN",
                        f"[{label}] Specificity contrast needs negative controls; "
                        "none for this outcome, so it is skipped.",
                    )
                elif not sc_exposures:
                    _log_fusion(
                        "WARN",
                        f"[{label}] Specificity contrast needs comparators or "
                        "standalone channels to compare the CGI with; skipped.",
                    )
                else:
                    specificity_report = _specificity_report(
                        engine,
                        headline_params,
                        sc_exposures,
                        int(report_paired_bootstrap),
                        label=label,
                        log=_log_fusion,
                    )
                if ctx.is_cancelled():
                    return {"output_paths": output_paths}

            # ────────────────────────────────────────────
            # Raw-unit effect sizes
            # ────────────────────────────────────────────
            raw_effects_report: dict | None = None
            try:
                raw_effects_report = engine.compute_raw_effects(
                    headline_params,
                    _raw_exposures(
                        engine, standalones, standalones_bundle, comparators_report
                    ),
                    fixed_iqr=fixed_iqr,
                )
            except JobCancelled:
                raise
            except Exception as exc:
                _log_fusion("WARN", f"[{label}] Raw-unit effect sizes failed: {exc}")

            # ────────────────────────────────────────────
            # Weighted estimates
            # ────────────────────────────────────────────
            weighted_report: dict | None = None
            if weight_column:
                stage(skey("weighted"), RUNNING)
                try:
                    weighted_report = engine.compute_weighted_report(
                        headline_params,
                        objective_metric,
                        _raw_exposures(
                            engine,
                            standalones,
                            standalones_bundle,
                            comparators_report,
                        ),
                        channel=(cgi_vs_standalone_paired or {}).get(
                            "standalone_channel"
                        ),
                        comparators=list(comparators_report or {}),
                        specificity=specificity_report is not None,
                        scales=_outer.raw_scales(raw_effects_report),
                        n_boot_score=int(report_effects_bootstrap),
                        n_boot=int(report_paired_bootstrap),
                    )
                except JobCancelled:
                    raise
                except Exception as exc:
                    _log_fusion("WARN", f"[{label}] Weighted estimates failed: {exc}")
                    stage(skey("weighted"), FAILED, str(exc))
                else:
                    skipped = (weighted_report or {}).get("skipped")
                    if skipped:
                        stage(skey("weighted"), SKIPPED, str(skipped))
                    else:
                        stage(skey("weighted"), DONE)
                _log_weighted(weighted_report, label)

            # ────────────────────────────────────────────
            # Spatial+ estimates
            # ────────────────────────────────────────────
            spatial_plus_report: dict | None = None
            if engine.spatial_adjust_method == "spatial_plus":
                stage(skey("spatial_plus"), RUNNING)
                try:
                    spatial_plus_report = engine.compute_spatial_plus(
                        headline_params,
                        _raw_exposures(
                            engine,
                            standalones,
                            standalones_bundle,
                            comparators_report,
                        ),
                        n_boot=int(report_paired_bootstrap),
                        seed=int(split_seed),
                        fixed_iqr=fixed_iqr,
                    )
                except JobCancelled:
                    raise
                except Exception as exc:
                    _log_fusion("WARN", f"[{label}] Spatial+ estimates failed: {exc}")
                    stage(skey("spatial_plus"), FAILED, str(exc))
                else:
                    skipped = (spatial_plus_report or {}).get("skipped")
                    if skipped:
                        stage(skey("spatial_plus"), SKIPPED, str(skipped))
                    else:
                        stage(skey("spatial_plus"), DONE)
                        _log_spatial_plus(spatial_plus_report, label)

            # ── Scale profile and effective bandwidths ───────────
            scale_profile_rows = [
                {"split": 0, "seed": int(split_seed), **r}
                for r in getattr(engine, "_scale_profile", None) or []
            ]
            bandwidth_rows = [
                {"split": 0, "seed": int(split_seed), **r}
                for r in engine.effective_bandwidths(seed=int(split_seed))
            ]
            for r in (spatial_plus_report or {}).get("effective_bandwidth") or []:
                bandwidth_rows.append({"split": 0, "seed": int(split_seed), **r})

            # ────────────────────────────────────────────
            # Repeated held-out splits
            # ────────────────────────────────────────────
            outer_bundle: dict | None = None
            if int(outer_splits) > 1 or scale_ladder:
                outer_bundle = _run_outer_splits(
                    engine,
                    k_splits=int(outer_splits),
                    split_seed=int(split_seed),
                    split_kwargs={
                        "fusion_df": fusion_df,
                        "test_size": test_size,
                        "spatial_split": bool(spatial_split),
                        "spatial_block_size_m": spatial_block_size_m,
                        "n_spatial_blocks": n_spatial_blocks,
                        "spatial_split_mode": str(spatial_split_mode),
                    },
                    fit_kwargs={
                        "forms": index_forms,
                        "sweep_splits": int(sweep_splits),
                        "draws": int(outer_posterior_draws or posterior_draws),
                        "warmup": int(
                            outer_posterior_warmup
                            or outer_posterior_draws
                            or posterior_warmup
                        ),
                        "chains": int(outer_posterior_chains or posterior_chains),
                        "warm_start": bool(outer_warm_start),
                        "synergy_warm_start": bool(synergy_warm_start),
                        "radius_prior": str(radius_prior),
                        "seed": 42,
                        "cancel_callback": cancel_check,
                    },
                    headline_params=headline_params,
                    metric=objective_metric,
                    first_split={
                        "effects": cgi_effects,
                        "channel_paired": cgi_vs_standalone_paired,
                        "comparator_paired": cgi_vs_comparator_paired,
                        "negative_controls": negative_control_report,
                        "posterior": cgi_discovery_summary,
                        "specificity": specificity_report,
                        "raw": raw_effects_report,
                        "weighted": weighted_report,
                        "spatial_plus": spatial_plus_report,
                    },
                    fixed_iqr=fixed_iqr,
                    raw_exposures=_raw_exposures(
                        engine, standalones, standalones_bundle, comparators_report
                    ),
                    specificity=specificity_report is not None,
                    specificity_exposures=(
                        sc_exposures if specificity_report is not None else None
                    ),
                    ladder=scale_ladder,
                    primary_scale=(
                        "selected"
                        if selected_scale
                        else (spatial_scales[0] if spatial_scales else None)
                    ),
                    scale_profiles=scale_profile_rows,
                    bandwidths=bandwidth_rows,
                    standalones=(
                        [c for c in standalones if c in standalones_bundle]
                        if standalones
                        else []
                    ),
                    comparators=list(outcome_cmps or []),
                    comparators_primary=[
                        c for c in (outcome_cmps or []) if c in primary_cols
                    ],
                    outer_comparators=str(outer_comparators),
                    n_effects_boot=int(report_effects_bootstrap),
                    n_perm=int(report_effects_permutations),
                    n_paired=int(report_paired_bootstrap),
                    stage_key=skey("outer_splits"),
                    stage=stage,
                    stage_progress=stage_progress,
                    ctx=ctx,
                    label=label,
                    report=str(outer_report),
                )
                if ctx.is_cancelled():
                    return {"output_paths": output_paths}

            # ────────────────────────────────────────────
            # Null calibration of the held-out decision
            # ────────────────────────────────────────────
            outer_null_report: dict | None = None
            if int(outer_splits) > 1 and int(outer_null_runs or 0) > 0:
                outer_null_report = _run_outer_null(
                    engine,
                    fusion_df=fusion_df,
                    n=int(outer_null_runs),
                    kind=str(outer_null_kind),
                    group_column=outer_null_group or None,
                    stop={
                        "after": outer_null_stop_after,
                        "low": outer_null_stop_low,
                        "high": outer_null_stop_high,
                    },
                    workers=outer_null_workers,
                    rule={
                        "k_splits": int(outer_splits),
                        "split_seed": int(split_seed),
                        "metric": objective_metric,
                        "standalones": (
                            [c for c in standalones if c in standalones_bundle]
                            if standalones
                            else []
                        ),
                        "comparators": list(outcome_cmps or []),
                        "comparators_primary": [
                            c for c in (outcome_cmps or []) if c in primary_cols
                        ],
                        "outer_comparators": str(outer_comparators),
                        "specificity": specificity_report is not None,
                        # Only a run over pattern scales names one, so the
                        # resume files of the others keep their fingerprint.
                        **(
                            {
                                "primary_scale": (
                                    "selected"
                                    if selected_scale
                                    else _outer.scale_text(spatial_scales[0])
                                )
                            }
                            if selected_scale or spatial_scales
                            else {}
                        ),
                    },
                    split_kwargs={
                        "test_size": test_size,
                        "spatial_split": bool(spatial_split),
                        "spatial_block_size_m": spatial_block_size_m,
                        "n_spatial_blocks": n_spatial_blocks,
                        "spatial_split_mode": str(spatial_split_mode),
                    },
                    fit_kwargs={
                        "forms": index_forms,
                        "sweep_splits": int(sweep_splits),
                        "draws": int(outer_posterior_draws or posterior_draws),
                        "warmup": int(
                            outer_posterior_warmup
                            or outer_posterior_draws
                            or posterior_warmup
                        ),
                        "chains": int(outer_posterior_chains or posterior_chains),
                        "warm_start": bool(outer_warm_start),
                        "synergy_warm_start": bool(synergy_warm_start),
                        "radius_prior": str(radius_prior),
                        "seed": 42,
                        "cancel_callback": cancel_check,
                    },
                    setup={
                        "config_hash": run_config_record.get("config_hash"),
                        "outcome": label,
                    },
                    resume_dir=os.path.join(cache_dir, "outer_null"),
                    stage_key=skey("outer_null"),
                    stage=stage,
                    stage_progress=stage_progress,
                    ctx=ctx,
                    label=label,
                    split_seed=int(split_seed),
                    restore_split={
                        "fusion_df": fusion_df,
                        "test_size": test_size,
                        "spatial_split": bool(spatial_split),
                        "spatial_block_size_m": spatial_block_size_m,
                        "n_spatial_blocks": n_spatial_blocks,
                        "spatial_split_mode": str(spatial_split_mode),
                    },
                    headline_params=headline_params,
                    observed=(outer_bundle or {}).get("summary") or [],
                )
                if ctx.is_cancelled():
                    return {"output_paths": output_paths}

            bundle = {
                "best_params": best_params,
                "averaged_params": averaged_params,
                "best_value": cgi_best_value,
                "robust_trials": robust_trials,
                "per_trial_test": cgi_per_trial_test,
                "composite_df": composite_df,
                "objective_metric": objective_metric,
                "test_results": test_results,
                "subset_scores": cgi_subset_scores,
                "covariate_impact": covariate_impact,
                "decline_terms": decline_terms,
                "exposure_response": exposure_response_report,
                "raw_effects": raw_effects_report,
                "weighted": weighted_report,
                "spatial_plus": spatial_plus_report,
                "scale_selection": (
                    {
                        "criterion": str(spatial_select_criterion),
                        "rows": scale_profile_rows,
                        "summary": _scale_selection.summary(
                            scale_profile_rows, str(spatial_select_criterion)
                        ),
                    }
                    if scale_profile_rows
                    else None
                ),
                "effective_bandwidth": bandwidth_rows or None,
                "moderation": moderation_report,
                "negative_controls": negative_control_report,
                # The spatial blocks the held-out split used, ``None`` without.
                "spatial_split": getattr(engine, "_spatial_split_report", None),
                # The smooth's settings and how its df selections went,
                # ``None`` without spatial adjustment.
                "spatial_smoothing": engine.spatial_selection_report(),
                # The smooth the CGI's search was tuned within, ``None``
                # without within-area tuning.
                "spatial_tuning": headline_params.get("__spatial_tuning__"),
                # Comparator exposures, the CGI's row on the same scale, and
                # the paired CGI − comparator family.
                "comparators": comparators_report,
                "comparator_reference": comparator_reference,
                "cgi_vs_comparator_paired": cgi_vs_comparator_paired,
                "target_feature": target_feature,
                # Run details persisted so the results panel survives a disk
                # reload (when the live engine is gone): user-facing covariate
                # names + their types, the formula, and the target / outcome.
                "covariate_columns": list(
                    getattr(engine, "_covariate_columns_user", None) or outcome_covs
                ),
                "covariate_types": dict(getattr(engine, "covariate_types", {}) or {}),
                "covariate_dummy_map": dict(
                    getattr(engine, "_covariate_dummy_map", {}) or {}
                ),
                # Rows missing each covariate, and how many were dropped.
                "covariate_missing": getattr(engine, "_covariate_missing_report", None),
                "cgi_formula": cgi_formula,
                "config_hash": run_config_record["config_hash"],
                # Distinct configurations scored on the held-out slice. A test
                # set is a budget; this makes a spent one visible.
                "test_reads": int(getattr(engine, "_test_reads", 0)),
                "target_display_name": target_display_name,
                "outcome_label": target_feature or target_display_name,
                "standalones": standalones_bundle,
                "artifacts_dir": job_artifacts_root,
                # ``None`` unless the map was asked for and written.
                "composite_path": (
                    cgi_composite_path if os.path.isfile(cgi_composite_path) else None
                ),
                "entity_table_path": entity_table_path,
                "report_dir": report_dir,
                # ``None`` when the collinearity check wasn't requested.
                "collinearity_report": getattr(engine, "_collinearity_report", None),
                "high_vif_channels": sorted(
                    getattr(engine, "_high_vif_channels", set()) or set()
                ),
                # Discovery diagnostics, the held-out direction sign,
                # and the AIC/BIC verdict vs the best standalone (when run).
                "discovery_summary": cgi_discovery_summary,
                "direction_sign": cgi_direction,
                "cgi_vs_standalone_aic_bic": cgi_vs_standalone_aic_bic,
                # Held-out test effect (headline) + descriptive whole-data CI +
                # held-out permutation p-value, and the paired objective
                # difference vs each standalone (headline = best channel; the
                # family carries Holm-corrected p-values).
                "cgi_effects": cgi_effects,
                "cgi_vs_standalone_paired": cgi_vs_standalone_paired,
                "cgi_vs_standalone_paired_family": cgi_vs_standalone_paired_family,
                "split_seed": int(split_seed),
                "outer_splits": outer_bundle,
                "outer_null": outer_null_report,
            }
            if specificity_contrast:
                bundle["specificity_contrast"] = specificity_report
            by_target[label] = bundle

            # Persist every test result (CGI + standalones) to disk: a
            # machine-readable manifest plus tidy CSVs. Best-effort — a write
            # failure is logged, never fatal to the run.
            try:
                result_files = _write_fusion_outputs(
                    output_dir=report_dir,
                    label=label,
                    multi_outcome=multi_outcome,
                    objective_metric=objective_metric,
                    formula_name=cgi_formula,
                    cgi_bundle=bundle,
                    standalones_bundle=standalones_bundle,
                    aic_bic=cgi_vs_standalone_aic_bic,
                    covariate_impact=covariate_impact,
                    collinearity_report=bundle.get("collinearity_report"),
                    run_config_record=run_config_record,
                    log=_log_fusion,
                )
                output_paths.extend(result_files)
            except Exception as exc:
                _log_fusion(
                    "WARN",
                    f"[{label}] Could not write fusion result files: {exc}",
                )

            ctx.progress(value=prog(1.0))

        sole_label = ordered_labels[0]
        results_payload: dict[str, Any] = {
            "mode": "multi" if multi_outcome else "single",
            "ordered_labels": ordered_labels,
            "by_target": by_target,
            "multi_objective_requested": bool(multi_objective_requested)
            and multi_outcome,
        }
        if not multi_outcome:
            results_payload.update(by_target[sole_label])
        # Where the run spent its time and memory, as the log reports it.
        results_payload["stage_timing"] = stage_timing_rows(ledger, memory)
        results_payload["peak_memory_gb"] = round(memory.peak() / 1e9, 3) or None

        # Fusion runs in a spawn child, so live engine objects (unpicklable and
        # large) never cross the process boundary. Ship only the JSON-safe
        # results — the same payload persisted below — with no live engine. The
        # results view hydrates from this exactly as it does from disk after a
        # Streamlit restart: the composite viewer reads its GeoTIFFs from disk
        # and simply omits the live-engine target overlay.
        jsonsafe_payload = _jsonsafe_results(results_payload)
        ctx.set_extra(
            engine=None,
            engines_by_target={},
            results=jsonsafe_payload,
            artifacts_dir=job_artifacts_root,
        )

        # Compact on-disk results bundle so a completed run re-opens after a
        # Streamlit restart (``rec.extra`` isn't persisted, but ``output_paths``
        # is). Best-effort — a write failure never fails the run.
        try:
            bundle_json_path = os.path.join(job_artifacts_root, "results_bundle.json")
            with open(bundle_json_path, "w", encoding="utf-8") as _bf:
                json.dump(jsonsafe_payload, _bf, default=str)
            output_paths.append(bundle_json_path)
        except Exception as exc:
            _log_fusion("WARN", f"Could not write results bundle JSON: {exc}")

        _log_stage_timing(ledger, _log_fusion, memory)

        ctx.progress(value=1.0, status_text="Completed")
        return {"output_paths": output_paths}

    except JobCancelled:
        # An engine loop answered the cancel mid-stage. Whatever earlier stages
        # wrote is already on disk and in the ledger, so this returns the way
        # the stage-boundary cancels do; the executor reads the cancel flag and
        # files the job as cancelled rather than failed.
        _log_fusion("WARN", "Fusion job cancelled by user.")
        _close_ledger(FAILED, "Cancelled by user.")
        return {"output_paths": []}

    except BaseException as exc:
        _close_ledger(FAILED, f"{type(exc).__name__}: {exc}")
        raise

    finally:
        memory.stop()
        if target_cleanup_dir:
            shutil.rmtree(target_cleanup_dir, ignore_errors=True)
        if target_cleanup_file and os.path.isfile(target_cleanup_file):
            try:
                os.remove(target_cleanup_file)
            except OSError:
                pass
