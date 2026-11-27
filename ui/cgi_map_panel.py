"""The Fusion results' "Generate CGI Map" panel.

Maps the CGI of the study on screen, or of a formula file, over an area of
interest as a background job (``cgi_map``), one map per year when years are
given, and shows the maps this study has made with their coverage. The job is
built the way the command line builds it: a one-step run document through
``plans.expand`` and ``plans.build``.
"""

from __future__ import annotations

import glob
import json
import os
import re

import folium
import streamlit as st
from file_picker import FT_RASTER, FT_VECTOR, pick_multiple_paths
from raster_overlay import add_mercator_image_overlay_from_file
from streamlit_folium import st_folium

from geofuse import cgi_generator as _cg
from geofuse.settings import CGI_MAP as _CGI_SETTINGS

_SOURCES = ("This study", "Formula file")
_SCALING_LABELS = {
    "study": "As the study's map",
    "raw": "Raw CGI values",
    "minmax": "Min-max over the map",
}
_FT_FORMULA = [("Formula definition", "*.toml *.json"), ("All files", "*.*")]
_FT_GVI = [("GVI samples", "*.gpkg *.geojson *.json"), ("All files", "*.*")]
_DOWNLOAD_LABELS = {"package": "Package (Scraper)", "api": "API (Street View)"}
#: Download settings -> the panel's widget keys.
_DOWNLOAD_KEYS = {
    "gvi_download_mode": "fusion_cgi_gvi_download_mode",
    "gvi_grid_m": "fusion_cgi_gvi_grid",
    "gvi_max_year_difference": "fusion_cgi_gvi_year_diff",
    "ndvi_resolution_m": "fusion_cgi_ndvi_resolution",
    "ndvi_cloud_max": "fusion_cgi_ndvi_cloud",
}


def _years(text: str) -> list[int]:
    return [int(y) for y in re.findall(r"\d{4}", text or "")]


def _one_or_many(paths: list[str]):
    return paths[0] if len(paths) == 1 else list(paths)


def _submit(results_view: dict, output_dir: str, outcome: str | None) -> None:
    from services import get_job_executor, get_job_store

    from geofuse import credentials, runfile
    from geofuse.jobs import plans
    from geofuse.settings import SettingError

    s = st.session_state
    area = s.get("fusion_cgi_area_paths") or []
    if not area:
        st.error("Pick an area of interest.")
        return
    stem = os.path.splitext(os.path.basename(area[0]))[0]
    name = re.sub(r"[^A-Za-z0-9_-]+", "_", stem)
    step: dict = {
        "name": name.strip("_-") or "cgi_map",
        "area": os.path.abspath(area[0]),
        "map_resolution_m": int(s["fusion_cgi_resolution"]),
        "scaling": s["fusion_cgi_scaling"],
        "download": bool(s.get("fusion_cgi_download")),
    }
    if step["download"]:
        step.update({k: s[key] for k, key in _DOWNLOAD_KEYS.items()})
        first, last = s["fusion_cgi_ndvi_season"]
        step["ndvi_season_start_month"], step["ndvi_season_end_month"] = first, last
    if s["fusion_cgi_formula_source"] == _SOURCES[0]:
        step["study"] = os.path.abspath(results_view["artifacts_dir"])
        if outcome:
            step["outcome"] = outcome
    else:
        formula = s.get("fusion_cgi_formula_paths") or []
        if not formula:
            st.error("Pick a formula file.")
            return
        step["formula"] = os.path.abspath(formula[0])
    years = _years(s.get("fusion_cgi_years", ""))
    if years:
        step["years"] = years
    for key in ("ndvi", "gvi"):
        paths = s.get(f"fusion_cgi_{key}_paths") or []
        if paths:
            step[key] = _one_or_many([os.path.abspath(p) for p in paths])
    doc = {
        "format": "geofuse-run",
        "version": 1,
        "name": step["name"],
        "output_dir": os.path.abspath(output_dir),
        "cgi_map": [step],
    }
    try:
        run = runfile.from_document(doc, base_dir=os.path.abspath(output_dir))
        (spec,) = plans.expand(run)
        key = None
        if plans.needs_streetview_key(spec):
            key = s.get("fusion_cgi_api_key") or credentials.lookup("streetview-key")
        sub = plans.build(spec, api_key=key)
    except (runfile.RunFileError, plans.PlanError, SettingError) as exc:
        st.error(str(exc))
        return
    store = get_job_store()
    record = store.submit(type=sub.record_type, name=sub.record_name, params=sub.params)
    getattr(get_job_executor(), sub.method)(record, **sub.kwargs)
    st.success(
        f"CGI map job started ({len(spec.outputs['maps'])} map(s)). Monitor "
        "progress in the sidebar."
    )


def _coverage_lines(side: dict) -> list[str]:
    cov = side["coverage"]
    parts = [f"{cov['cells']:,} cells of {side['grid']['resolution_m']:g} m"]
    for ch, row in cov["channels"].items():
        parts.append(f"{ch} data within {row['radius_m']} m: {row['share']:.1%}")
    if cov.get("ndvi_extent_share") is not None:
        parts.append(f"NDVI raster covers {cov['ndvi_extent_share']:.1%} of the reach")
    if cov.get("gvi_samples_in_reach") is not None:
        parts.append(f"{cov['gvi_samples_in_reach']:,} street-view samples in reach")
    return parts


@st.fragment
def _render_maps(results_view: dict, output_dir: str) -> None:
    """Maps this study made, with a preview and their coverage."""
    study = os.path.abspath(results_view.get("artifacts_dir") or "")
    found = []
    for path in sorted(glob.glob(os.path.join(output_dir, "cgi_map", "*_cgi.tif"))):
        try:
            with open(_cg.sidecar_path(path), encoding="utf-8") as f:
                side = json.load(f)
        except (OSError, ValueError):
            continue
        if os.path.abspath(side["formula"]["source"].split(" [")[0]) == study:
            found.append((os.path.basename(path), path, side))
    if not found:
        return
    st.markdown("**Maps from this study**")
    names = [n for n, _, _ in found]
    pick = st.selectbox("CGI Map", names, key="fusion_cgi_map_pick")
    _name, path, side = found[names.index(pick)]
    st.caption(" · ".join(_coverage_lines(side)))
    for line in _cg.coverage_warnings(side["coverage"]):
        st.warning(line)
    lo, hi = side["cgi"]["min"], side["cgi"]["max"]
    if lo is None:
        return
    m = folium.Map()
    w, s, e, n = add_mercator_image_overlay_from_file(
        m, path, cmap_name="RdYlGn", vmin=lo, vmax=hi, opacity=0.8
    )
    m.fit_bounds([[s, w], [n, e]])
    st_folium(
        m, width="100%", height=420, key="fusion_cgi_map_view", returned_objects=[]
    )


def _render_download_settings() -> None:
    """How a missing year's GVI and NDVI are downloaded."""
    s = st.session_state
    for setting, key in _DOWNLOAD_KEYS.items():
        s.setdefault(key, _CGI_SETTINGS[setting].default)
    s.setdefault(
        "fusion_cgi_ndvi_season",
        (
            _CGI_SETTINGS["ndvi_season_start_month"].default,
            _CGI_SETTINGS["ndvi_season_end_month"].default,
        ),
    )

    def bounds(setting: str) -> dict:
        spec = _CGI_SETTINGS[setting]
        return {"min_value": int(spec.lo), "max_value": int(spec.hi)}

    gvi, ndvi = st.columns(2)
    with gvi:
        st.markdown("**GVI download**")
        st.radio(
            "Download Mode",
            list(_DOWNLOAD_LABELS),
            format_func=_DOWNLOAD_LABELS.get,
            horizontal=True,
            key="fusion_cgi_gvi_download_mode",
            help="Google Street View scraper (no key) or the official API.",
        )
        if s["fusion_cgi_gvi_download_mode"] == "api":
            st.text_input(
                "Street View API Key",
                type="password",
                autocomplete="off",
                help="A Google Maps Platform key with the Map Tiles API enabled. "
                "When empty, the key stored with `geofuse credentials set "
                "streetview-key` is used.",
                key="fusion_cgi_api_key",
            )
        st.slider(
            "Grid Resolution (m)",
            step=5,
            key="fusion_cgi_gvi_grid",
            help="Spacing of the street-view sampling points (metres).",
            **bounds("gvi_grid_m"),
        )
        st.number_input(
            "Max acceptable difference (years)",
            key="fusion_cgi_gvi_year_diff",
            help="Captures this many years from the map's year are accepted.",
            **bounds("gvi_max_year_difference"),
        )
    with ndvi:
        st.markdown("**NDVI download**")
        st.number_input(
            "Resolution (m)",
            key="fusion_cgi_ndvi_resolution",
            help="Pixel size of the downloaded NDVI (metres).",
            **bounds("ndvi_resolution_m"),
        )
        st.slider(
            "Maximum Cloud Coverage (%)",
            key="fusion_cgi_ndvi_cloud",
            **bounds("ndvi_cloud_max"),
        )
        st.slider(
            "Season Months",
            min_value=1,
            max_value=12,
            key="fusion_cgi_ndvi_season",
            help="First and last month of each year's NDVI composite.",
        )


def render(results_view: dict, output_dir: str, outcome: str | None) -> None:
    """The panel, under the composite map viewer; ``outcome`` is the picked
    outcome of a multi-outcome run (``None`` for one outcome)."""
    with st.expander("Generate CGI Map", expanded=False):
        st.caption(
            "This study's CGI (or a formula file's) on a grid over an area of "
            "interest: each cell inside the area gets every channel at the "
            "formula's radius and statistic, combined with its weights. Give "
            "years to make one map per year from that year's files."
        )
        st.radio(
            "Formula Source", _SOURCES, horizontal=True, key="fusion_cgi_formula_source"
        )
        if st.session_state["fusion_cgi_formula_source"] == _SOURCES[1]:
            pick_multiple_paths(
                "Formula File",
                key="fusion_cgi_formula_paths",
                file_types=_FT_FORMULA,
                help_text="TOML or JSON: formula = name, [parameters] radii, "
                "statistics and weights.",
            )
        pick_multiple_paths(
            "Area of Interest", key="fusion_cgi_area_paths", file_types=FT_VECTOR
        )
        if "fusion_cgi_resolution" not in st.session_state:
            try:
                spacing = _cg.from_study(results_view["artifacts_dir"], outcome)
            except _cg.CgiMapError:
                spacing = None
            st.session_state["fusion_cgi_resolution"] = int(
                getattr(spacing, "grid_spacing_m", None) or 50
            )
        left, right = st.columns(2)
        spec = _CGI_SETTINGS["map_resolution_m"]
        left.number_input(
            "Map Resolution (m)",
            min_value=int(spec.lo),
            max_value=int(spec.hi),
            step=5,
            key="fusion_cgi_resolution",
            help="Cell size of the map; the study's CGI grid by default.",
        )
        right.selectbox(
            "Map Scaling",
            list(_SCALING_LABELS),
            format_func=_SCALING_LABELS.get,
            key="fusion_cgi_scaling",
        )
        st.text_input(
            "Map Years",
            key="fusion_cgi_years",
            placeholder="e.g. 2015, 2018 (empty: one map)",
        )
        pick_multiple_paths(
            "NDVI Files",
            key="fusion_cgi_ndvi_paths",
            file_types=FT_RASTER,
            help_text="One file, or one per year with the year in its name.",
        )
        pick_multiple_paths(
            "GVI Files",
            key="fusion_cgi_gvi_paths",
            file_types=_FT_GVI,
            help_text="One file, or one per year with the year in its name.",
        )
        st.checkbox(
            "Download Missing NDVI and GVI",
            key="fusion_cgi_download",
            help="A year without a file gets one downloaded for the area grown "
            "by the formula's radius (Earth Engine and Street View).",
        )
        if st.session_state.get("fusion_cgi_download"):
            _render_download_settings()
        if st.button("Generate CGI Map", key="fusion_generate_cgi_map", type="primary"):
            _submit(results_view, output_dir, outcome)
        _render_maps(results_view, output_dir)
