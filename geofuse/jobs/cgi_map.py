"""The CGI map job: one map per year over an area (:mod:`geofuse.cgi_generator`).

A year without an NDVI or a GVI file gets one downloaded first when the job
allows it, by the NDVI and GVI runners themselves, each holding its own
resource slot (:mod:`geofuse.jobs.locks`) while it runs. The downloads cover
the area grown by the formula's radius, so every cell's disc lies inside the
data, and land in ``<output>/cgi_map/<name>_inputs/``. The GVI comes from
the scraper, or from the Street View API with ``gvi_download_mode = "api"``.

A step that maps a fusion step of the same run file (``study =
"@fusion.STEP"``) reads the formula of that step's newest finished run when
the job starts, as the fusion run's folder is only named once it runs.
"""

from __future__ import annotations

import calendar
import os
import threading

from geofuse import cgi_generator as cg
from geofuse.logger import get_logger

_log = get_logger("CGI")


def _download_ndvi(ctx, *, name, area, year, radius, settings, folder, ee_project):
    from geofuse.jobs import runners
    from geofuse.jobs.locks import hold

    y, m1, m2 = (
        int(year),
        settings["ndvi_season_start_month"],
        settings["ndvi_season_end_month"],
    )
    resolution = settings["ndvi_resolution_m"]
    with hold(
        "ndvi",
        cancelled=ctx.is_cancelled,
        waiting=lambda t: ctx.progress(status_text=t),
        tick=ctx.heartbeat,
    ) as held:
        if not held:
            return None
        out = runners.run_ndvi(
            ctx,
            fname=f"{name}.gpkg",
            dataset_data={"raw": area},
            start_date=f"{y:04d}-{m1:02d}-01",
            end_date=f"{y:04d}-{m2:02d}-{calendar.monthrange(y, m2)[1]:02d}",
            cloud_pct=settings["ndvi_cloud_max"],
            resolution=resolution,
            buffer_m=int(radius + 2 * resolution),
            output_name=f"{name}_{y}",
            output_dir=folder,
            save_geotiff=True,
            save_geojson=False,
            ee_project=ee_project,
        )
    tifs = [p for p in out["output_paths"] if p.endswith("_ndvi.tif")]
    if not tifs and not ctx.is_cancelled():
        raise cg.CgiMapError(f"{year}: the NDVI download wrote no GeoTIFF.")
    return tifs[0] if tifs else None


def _download_gvi(
    ctx,
    *,
    name,
    area,
    year,
    radius,
    settings,
    folder,
    model_path,
    api_key,
    pano_cache_db_path,
):
    from geofuse import settings as _settings
    from geofuse.jobs import runners
    from geofuse.jobs.locks import hold
    from geofuse.persistence.caches import PanoCache

    gvi_defaults = _settings.defaults("gvi")
    dataset = {
        "raw": area,
        "type": "poly",
        "processed": None,
        "meta": None,
        "accumulated": [],
        "results": None,
        "cache_ref": PanoCache(pano_cache_db_path),
    }
    run_args = {
        "step": settings["gvi_grid_m"],
        "buffer": int(radius + settings["gvi_grid_m"]),
        "save_panos": False,
        "save_masks": False,
        "target_year": int(year),
        "max_year_diff": settings["gvi_max_year_difference"],
        "month_window": None,
        "month_policy": "exclude",
        **{k: gvi_defaults[k] for k in _settings.GVI_RUN_OPTIONS},
    }
    with hold(
        "gvi",
        cancelled=ctx.is_cancelled,
        waiting=lambda t: ctx.progress(status_text=t),
        tick=ctx.heartbeat,
    ) as held:
        if not held:
            return None
        out = runners.run_gvi(
            ctx,
            fname=f"{name}.gpkg",
            dataset_data=dataset,
            init_args={"model_path": model_path, "api_key": api_key},
            run_args=run_args,
            output_dir=folder,
            save_geotiff=False,
            save_geojson=False,
            save_gpkg=True,
            gpu_lock=threading.Lock(),
        )
    gpkgs = [p for p in out["output_paths"] if p.endswith("_gvi.gpkg")]
    if not gpkgs and not ctx.is_cancelled():
        raise cg.CgiMapError(f"{year}: the GVI download wrote no GeoPackage.")
    return gpkgs[0] if gpkgs else None


def run_cgi_map(
    ctx,
    *,
    name: str,
    area_path: str,
    formula: dict | None,
    maps: dict[str, str],
    ndvi: dict[str, str | None],
    gvi: dict[str, str | None],
    settings: dict,
    study: dict | None = None,
    model_path: str | None = None,
    api_key: str | None = None,
    pano_cache_db_path: str | None = None,
    ee_project: str | None = None,
) -> dict:
    """Write one CGI map per entry of ``maps`` (``{year: path}``, ``""`` for a
    map without a year) from that year's ``ndvi`` / ``gvi`` file, downloading
    a missing one when ``settings["download"]``. Without a ``formula``, the
    formula is the newest finished run of the fusion step ``study`` names
    (``{fusion_dir, name, outcome}``)."""
    if formula is None:
        from geofuse.jobs.fusion_outputs import latest_study

        folder = latest_study(study["fusion_dir"], study["name"])
        if folder is None:
            raise cg.CgiMapError(
                f"{study['source']}: no finished run in {study['fusion_dir']}."
            )
        _log("INFO", f"Formula of {study['source']}: {folder}")
        formula = folder
    f = cg.load_formula(formula, (study or {}).get("outcome"))
    area = cg.read_area(area_path)
    resolution = settings["map_resolution_m"] or f.grid_spacing_m
    ctx.progress(status_text="Building the CGI grid...")
    grid = cg.cgi_grid(area, float(resolution))
    gvi_r, ndvi_r = f.radii()
    inputs = os.path.join(os.path.dirname(next(iter(maps.values()))), f"{name}_inputs")
    outputs: list[str] = []
    years = list(maps)
    for k, year in enumerate(years):
        if ctx.is_cancelled():
            break
        label = f"{year}: " if year else ""
        ndvi_path, gvi_path = ndvi.get(year), gvi.get(year)
        if (ndvi_path is None or gvi_path is None) and not settings["download"]:
            raise cg.CgiMapError(f"{label}no NDVI or GVI file and downloads are off.")
        if ndvi_path is None:
            ctx.progress(status_text=f"{label}downloading NDVI...")
            ndvi_path = _download_ndvi(
                ctx,
                name=name,
                area=area,
                year=year,
                radius=max(ndvi_r),
                settings=settings,
                folder=inputs,
                ee_project=ee_project,
            )
            if ndvi_path is None:
                break
            outputs.append(ndvi_path)
        if gvi_path is None:
            ctx.progress(status_text=f"{label}downloading GVI...")
            gvi_path = _download_gvi(
                ctx,
                name=name,
                area=area,
                year=year,
                radius=max(gvi_r),
                settings=settings,
                folder=inputs,
                model_path=model_path,
                api_key=api_key,
                pano_cache_db_path=pano_cache_db_path,
            )
            if gvi_path is None:
                break
            outputs.append(gvi_path)

        def progress(done: int, total: int, _k: int = k, _label: str = label) -> None:
            ctx.progress(
                value=(_k + done / max(total, 1)) / len(years),
                status_text=f"{_label}CGI of {done:,} / {total:,} cells",
            )
            ctx.heartbeat()

        summary = cg.generate(
            area_path,
            f,
            maps[year],
            ndvi_path=ndvi_path,
            gvi_path=gvi_path,
            scaling=settings["scaling"],
            grid=grid,
            cancel=ctx.is_cancelled,
            progress=progress,
        )
        if summary is None:
            break
        outputs += [maps[year], cg.sidecar_path(maps[year])]
    ctx.progress(value=1.0, status_text="Completed")
    return {"output_paths": outputs}
