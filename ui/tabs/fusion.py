import base64
import html
import io
import os
from datetime import date
from pathlib import Path
from typing import Any

import folium
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import streamlit as st
from branca.element import MacroElement
from helpers import (
    RESTART_SESSION_KEY,
    file_size_mtime_fingerprint,
    sanitize_gdf_attributes_for_json,
)
from jinja2 import Template
from map_preview import add_mixed_geojson_preview, add_outcome_colored_geometry_layer
from PIL import Image as PILImage
from streamlit_folium import st_folium

try:
    from geofuse.fusion import MetricFusionEngine as _MetricFusionEngine
except ImportError:
    _MetricFusionEngine = None

from geofuse import cgi_formulas as _cgi_formulas
from geofuse import metric_sampling as _metric_sampling
from geofuse import mixed_effects_scoring as _mes
from geofuse import settings as _gf_settings
from geofuse.jobs.outer_splits import finite_or_none, spatial_label
from geofuse.persistence import caches
from geofuse.vector_io import (
    geometry_sha256,
    list_gpkg_layer_names,
    read_vector_path,
    vector_format_from_path,
)


def _file_sig(path: str) -> tuple:
    """(size, mtime_ns) fingerprint so a cache entry invalidates on file change."""
    try:
        s = os.stat(path)
        return (int(s.st_size), int(s.st_mtime_ns))
    except OSError:
        return (0, 0)


@st.cache_data(show_spinner=False, max_entries=8)
def _read_vector_cached(
    path: str, sig: tuple, layer: str | int | None = None
) -> "gpd.GeoDataFrame":
    """``read_vector_path`` memoized by (path, file fingerprint, layer).

    Streamlit reruns the whole tab on every widget edit; without this the target
    file was re-read and reprojected each keystroke — the main cause of the tab
    stalling on large targets. ``sig`` is part of the key so an edited file is
    re-read.
    """
    return (
        read_vector_path(path, layer=layer)
        if layer is not None
        else read_vector_path(path)
    )


def _read_vector_for_ui(
    path: str, layer: str | int | None = None
) -> "gpd.GeoDataFrame":
    """Cached target read for the tab (keyed by the file's current fingerprint)."""
    return _read_vector_cached(path, _file_sig(path), layer)


@st.cache_data(show_spinner=False, max_entries=16)
def _read_vector_head(path: str, sig: tuple) -> "gpd.GeoDataFrame":
    """A 64-row peek, cached so wide-mode reruns don't re-read for schema/dtypes."""
    return gpd.read_file(path, rows=64)


_FUSION_OUTCOME_ADD_PLACEHOLDER = "— Select column —"

# Canonical display labels for greenery channels. Internal keys stay
# ``veg``/``terrain``/``ndvi`` everywhere in code and JSON payloads;
# anything user-visible (UI labels, captions, log lines surfaced to
# users) goes through this mapping so the spelling is uniform.
_CHANNEL_DISPLAY = {
    "veg": "Vegetation",
    "terrain": "Terrain",
    "ndvi": "NDVI",
    "gvi": "GVI",
}


class _FusionVerticalScaleControl(MacroElement):
    """Leaflet control: vertical red→yellow→green strip with numeric bounds."""

    _template = Template(
        """
{% macro script(this, kwargs) %}
    var {{ this.get_name() }}_vsc = L.control({position: 'topright'});
    {{ this.get_name() }}_vsc.onAdd = function (map) {
        var d = L.DomUtil.create('div', 'gf-fusion-vscale leaflet-bar');
        d.style.background = 'rgba(255,255,255,0.78)';
        d.style.padding = '6px 8px';
        d.style.borderRadius = '4px';
        d.style.border = '2px solid rgba(0,0,0,0.12)';
        d.innerHTML = {{ this.inner_html|tojson }};
        L.DomEvent.disableClickPropagation(d);
        L.DomEvent.disableScrollPropagation(d);
        return d;
    };
    {{ this.get_name() }}_vsc.addTo({{ this._parent.get_name() }});
{% endmacro %}
"""
    )

    def __init__(self, inner_html: str):
        super().__init__()
        self._name = "FusionVScale"
        self.inner_html = inner_html


def _fusion_append_outcome_callback() -> None:
    """Append the chosen GeoJSON outcome column and reset the add widget."""
    pick = st.session_state.get("fusion_add_outcome_column")
    if not pick or pick == _FUSION_OUTCOME_ADD_PLACEHOLDER:
        return
    if "fusion_outcome_columns" not in st.session_state:
        st.session_state.fusion_outcome_columns = []
    if pick not in st.session_state.fusion_outcome_columns:
        st.session_state.fusion_outcome_columns.append(pick)
    st.session_state.fusion_add_outcome_column = _FUSION_OUTCOME_ADD_PLACEHOLDER


def _fusion_resolve_active_bundle():
    """Return (per-outcome bundle dict, engine) for the outcome selected in results UI."""
    fr = st.session_state.get("fusion_results")
    if not fr:
        return None, None
    engines_map = st.session_state.get("fusion_engines_by_target") or {}
    if fr.get("mode") == "multi":
        labels = fr.get("ordered_labels") or []
        pk = st.session_state.get("fusion_results_outcome_pick")
        if not pk and labels:
            pk = labels[0]
        if not pk or pk not in fr.get("by_target", {}):
            return None, None
        return fr["by_target"][pk], engines_map.get(pk)
    return fr, st.session_state.get("fusion_engine")


def _geojson_geometry_summary(gdf: gpd.GeoDataFrame) -> str:
    """Short human-readable geometry description for UI (not only points)."""
    n = len(gdf)
    if n == 0:
        return "0 features"
    vc = gdf.geometry.geom_type.value_counts()
    if len(vc) == 1:
        t = vc.index[0]
        plural_map = {
            "Point": ("point", "points"),
            "MultiPoint": ("multi-point feature", "multi-point features"),
            "LineString": ("line", "lines"),
            "MultiLineString": ("multi-line", "multi-lines"),
            "Polygon": ("polygon", "polygons"),
            "MultiPolygon": ("multi-polygon", "multi-polygons"),
            "GeometryCollection": (
                "geometry collection",
                "geometry collections",
            ),
        }
        singular, plural = plural_map.get(t, (t.lower(), t.lower() + "s"))
        return f"{n} {singular if n == 1 else plural}"
    return f"{n} features (mixed geometry types)"


def _fusion_rdygn_hex(t: float) -> str:
    """Map t in [0, 1] to hex color red → yellow → green."""
    t = float(np.clip(t, 0.0, 1.0))
    if t <= 0.5:
        u = t * 2.0
        r, g, b = 255, int(255 * u), 0
    else:
        u = (t - 0.5) * 2.0
        r, g = int(255 * (1.0 - u)), 255
        b = 0
    return f"#{r:02x}{g:02x}{b:02x}"


def _fusion_value_to_rdygn_hex(v: float, vmin: float, vmax: float) -> str:
    """Fill color for outcome preview (uniform green when vmax <= vmin)."""
    if not np.isfinite(v) or not np.isfinite(vmin) or not np.isfinite(vmax):
        return "#22aa44"
    if vmax <= vmin:
        return "#22aa44"
    return _fusion_rdygn_hex((v - vmin) / (vmax - vmin))


def _fusion_vertical_scale_inner_html(vmin: float, vmax: float) -> str:
    """HTML fragment for the in-map vertical legend body."""
    vmin_s = html.escape(f"{vmin:.4g}")
    vmax_s = html.escape(f"{vmax:.4g}")
    if vmax > vmin:
        bar_bg = "linear-gradient(to top, #ff0000 0%, #ffff00 50%, #00ff00 100%)"
    else:
        bar_bg = "#22aa44"
    return (
        '<div aria-label="Outcome value scale" '
        'style="display:flex;flex-direction:row;align-items:stretch;gap:6px;'
        'height:min(200px,36vh);max-height:240px;box-sizing:border-box;">'
        '<div style="display:flex;flex-direction:column;justify-content:space-between;'
        "text-align:right;font-size:11px;line-height:1.15;color:#222;"
        'min-width:2.2rem;flex-shrink:0;">'
        f"<span>{vmax_s}</span><span>{vmin_s}</span></div>"
        '<div title="High (top) to low (bottom)" '
        'style="width:12px;border-radius:2px;border:1px solid rgba(0,0,0,0.3);'
        f'background:{bar_bg};flex-shrink:0;"></div></div>'
    )


def _add_fusion_vertical_scale_to_map(m: folium.Map, vmin: float, vmax: float) -> None:
    _FusionVerticalScaleControl(_fusion_vertical_scale_inner_html(vmin, vmax)).add_to(m)


def _add_outcome_geometry_preview(
    m: folium.Map,
    preview_gdf: gpd.GeoDataFrame,
    preview_feature: str,
) -> bool:
    """Draw outcome-colored geometries and attach the vertical scale; return False if nothing drawn."""
    vals = preview_gdf[preview_feature].dropna()
    if len(vals) == 0:
        return False
    vmin, vmax = float(vals.min()), float(vals.max())

    def _to_hex(v: float) -> str:
        return _fusion_value_to_rdygn_hex(v, vmin, vmax)

    ok = add_outcome_colored_geometry_layer(
        m,
        preview_gdf,
        value_column=preview_feature,
        value_to_hex=_to_hex,
    )
    if ok:
        _add_fusion_vertical_scale_to_map(m, vmin, vmax)
    return ok


# ────────────────────────────────────────────────────────────────────
# Metric-file helpers
# ────────────────────────────────────────────────────────────────────


# ────────────────────────────────────────────────────────────────────
# Restart workflow
# ────────────────────────────────────────────────────────────────────


def _consume_fusion_restart(store) -> None:
    """Seed the setup form when a re-run was confirmed in the job monitor.

    The confirmation happens on the job card itself, so by the time the key
    arrives here the user has already said yes: seed and let the normal flow
    render the pre-filled form. The toast is the only acknowledgement — the
    filled form speaks for itself.
    """
    job_id = st.session_state.get(RESTART_SESSION_KEY)
    if not job_id:
        return
    rec = store.get(job_id)
    if rec is None or rec.type != "fusion":
        return

    st.session_state[RESTART_SESSION_KEY] = None
    _seed_fusion_form(rec.params or {})
    st.toast(f"Loaded settings from job {rec.name or rec.id}.", icon="🔄")


# ────────────────────────────────────────────────────────────────────
# Section panels (new layout)
# ────────────────────────────────────────────────────────────────────

# Fusion settings (``geofuse.settings``): every default and bound the form
# shows comes from there, so the command line and the form start alike.
_FS = _gf_settings.FUSION


def _fs_default(name: str):
    return _FS[name].default


@st.cache_data(show_spinner=False)
def _physical_memory_bytes() -> int:
    """This machine's RAM, read once per session."""
    from geofuse.parallel import physical_memory_bytes

    return physical_memory_bytes()


def _fs_bounds(name: str) -> dict:
    """``min_value`` / ``max_value`` of a setting, typed like the setting."""
    s = _FS[name]
    cast = int if s.kind == "int" else float
    out = {}
    if s.lo is not None:
        out["min_value"] = cast(s.lo)
    if s.hi is not None:
        out["max_value"] = cast(s.hi)
    return out


# Public set of cross-sectional objective metrics offered by the OLS scorer
# (covariate-aware distance correlation / partial rank correlation /
# incremental R² / normalized RMSE / MI).
_CROSS_METRICS: tuple[str, ...] = _gf_settings.CROSS_SECTIONAL_METRICS
# Friendly labels for the objective-metric picker.
_CROSS_METRIC_LABELS: dict[str, str] = {
    "partial_distance_corr": "Partial distance correlation (linear + nonlinear, covariate-aware)",
    "distance_corr": "Distance correlation (fast; linear covariate adjustment)",
    "spearman": "Partial rank correlation (Spearman)",
    "r2": "Incremental R²",
    "nrmse": "Normalized RMSE (lower is better)",
    "mutual_info": "Mutual information (ignores covariates)",
    "quartile_contrast": "Quartile contrast (top vs bottom quarter, magnitude)",
    "logit_tstat": "Logistic Wald |z| (binary outcome)",
    "logit_coef": "Logistic log-odds ratio (binary outcome)",
    "mixedlm_tstat": "Mixed-effects |t| (panel)",
    "mixedlm_marginal_r2": "Mixed-effects marginal R² (panel)",
    "mixedlm_lr": "Mixed-effects likelihood ratio (panel)",
    "mixedlm_coef": "Mixed-effects coefficient (panel)",
    "gee_logit_tstat": "GEE logistic Wald |z| (binary panel)",
    "gee_logit_coef": "GEE logistic log-odds ratio (binary panel)",
}
# Metrics that require a two-valued outcome. Mirror of
# ``objective_scoring.BINARY_ONLY_METRICS`` plus the GEE panel pair.
_BINARY_ONLY_METRICS: frozenset[str] = _gf_settings.BINARY_ONLY_METRICS
# Metrics that condition on covariates intrinsically, so the residualization
# picker doesn't apply. Mirror of ``objective_scoring.RESIDUALIZE_IGNORED``.
_RESIDUALIZE_IGNORED_METRICS: frozenset[str] = frozenset(
    {"partial_distance_corr", "mutual_info"}
)
# Longitudinal scoring metrics: the engine's MIXEDLM_METRICS, plus the GEE
# pair for binary outcomes on a panel (MixedLM is Gaussian-only).
_MIXEDLM_METRICS: tuple[str, ...] = _gf_settings.LONGITUDINAL_METRICS

# Every channel that can carry a standalone study or a composite artifact,
# across both channel sets. Iterating the union keeps artifact discovery
# independent of which set a given job ran with.
_ALL_STANDALONE_CHANNELS: tuple[str, ...] = ("veg", "terrain", "ndvi", "gvi")

# Channel sets a job can pick between; mirrors ``runners._CHANNEL_SETS``.
_CHANNEL_SETS: dict[str, tuple[str, ...]] = _gf_settings.CHANNEL_SETS

# Authoritative list of every ``run_fusion`` setting that isn't a file path or
# runtime object. The submit path records exactly these (under the same names)
# and the restart path replays exactly these — so a re-run can never silently
# substitute a default for a forgotten setting. Keep in sync with the
# ``run_fusion`` signature and the ``run_config`` dict built at submit time.
_FUSION_RUN_CONFIG_KEYS: tuple[str, ...] = (
    "buffer_meters",
    "gvi_buffer_min_m",
    "gvi_buffer_max_m",
    "gvi_buffer_step_m",
    "ndvi_buffer_min_m",
    "ndvi_buffer_max_m",
    "ndvi_buffer_step_m",
    "gvi_ladder_spacing",
    "gvi_ladder_rungs",
    "ndvi_ladder_spacing",
    "ndvi_ladder_rungs",
    "ndvi_resolution_m",
    "gvi_grid_spacing_m",
    "n_bins",
    "cache_metrics",
    "test_size",
    "split_seed",
    "outer_splits",
    "outer_comparators",
    "outer_report",
    "outer_null_runs",
    "outer_null_kind",
    "outer_null_group",
    "outer_null_stop_after",
    "outer_null_stop_low",
    "outer_null_stop_high",
    "outer_null_workers",
    "objective_metric",
    "residualize_method",
    "residualize_spline_df",
    "residualize_spline_min_unique",
    "search_scoring_method",
    "ndvi_start_date",
    "ndvi_end_date",
    "ndvi_project_id",
    "multi_objective_requested",
    "target_display_name",
    "resume_existing_study",
    "cgi_formula",
    "covariate_columns",
    "covariate_types",
    "categorical_missing",
    "moderator_columns",
    "negative_controls",
    "specificity_contrast",
    "comparators",
    "comparators_primary",
    "weight_column",
    "exposure_iqr",
    "exposure_response_spline_df",
    "standalone_channels",
    "longitudinal_spec_payload",
    "cgi_grid_spacing_m",
    "exposure_kernel",
    "exposure_radius_m",
    "exposure_plateau_m",
    "exposure_sigma_m",
    "whole_grid_scaling",
    "write_composite_map",
    "area_balanced_split",
    "spatial_adjust_method",
    "spatial_adjust_df",
    "spatial_adjust_criterion",
    "spatial_adjust_eps_m",
    "spatial_adjust_neighbours",
    "spatial_adjust_knots_min",
    "spatial_adjust_knots_max",
    "spatial_paired_smooth",
    "spatial_adjust_scale_m",
    "spatial_adjust_min_component",
    "spatial_tune_scale_m",
    "spatial_adjust_select",
    "spatial_tune_method",
    "spatial_tune_select",
    "spatial_plus_groups_column",
    "spatial_plus_k",
    "spatial_plus_criterion",
    "spatial_plus_checks",
    "spatial_plus_step1_covariates",
    "spatial_select_scales_m",
    "spatial_select_criterion",
    "spatial_select_controls",
    "spatial_split",
    "spatial_block_size_m",
    "spatial_split_mode",
    "n_spatial_blocks",
    "channel_set",
    "index_form",
    "sweep_splits",
    "discovery_reps",
    "discovery_shuffles",
    "gain_splits",
    "null_calibration_runs",
    "posterior_draws",
    "posterior_warmup",
    "posterior_chains",
    "synergy_warm_start",
    "outer_warm_start",
    "outer_posterior_draws",
    "outer_posterior_warmup",
    "outer_posterior_chains",
    "radius_prior",
    "gvi_min_coverage",
    "check_collinearity",
    "vif_threshold",
    "drop_collinear_channels",
)

# Buffer-ladder spacings (``metric_sampling.LADDER_SPACINGS``).
_LADDER_SPACING_LABELS: dict[str, str] = {"linear": "Linear", "log": "Log-spaced"}

# Radius-prior options of the discovery model (``bayesian_index.RADIUS_PRIORS``).
_RADIUS_PRIOR_LABELS: dict[str, str] = {
    "rungs": "Rung-based",
    "range": "Range-based (spacing-invariant)",
}

# Comparators scored on every held-out split (``settings.OUTER_COMPARATORS``).
_OUTER_COMPARATOR_LABELS: dict[str, str] = {
    "primary": "Primary comparators",
    "all": "All comparators",
}

# The weight-column picker's "no weights" entry.
_NO_WEIGHT_COLUMN = "(none)"

# What the later held-out splits report (``settings.OUTER_REPORTS``).
_OUTER_REPORT_LABELS: dict[str, str] = {
    "full": "Every interval and p-value",
    "decision": "Decision estimates only",
}

# Null outcomes of the decision calibration (``settings.NULL_KINDS``).
_NULL_KIND_LABELS: dict[str, str] = {
    "spatial": "Spatially structured",
    "free": "Freely permuted",
    "both": "Both kinds",
}

# How held-out spatial blocks are chosen (``settings.SPATIAL_SPLIT_MODES``).
_SPATIAL_SPLIT_MODE_LABELS: dict[str, str] = {
    "stripe": "Striped across the extent",
    "random": "Drawn at random",
}

# Criteria that pick the spatial df (``settings.SPATIAL_CRITERIA``).
_SPATIAL_CRITERION_LABELS: dict[str, str] = {"aic": "AIC", "bic": "BIC"}

# Smooth of each exposure in a paired test when the exposure model picks the
# df
# (``settings.SPATIAL_PAIRED_SMOOTHS``).
_SPATIAL_PAIRED_SMOOTH_LABELS: dict[str, str] = {
    "own": "Each exposure's own",
    "cgi": "The CGI's",
    "outcome": "Selected on the outcome",
    "max": "The larger df of the two",
}


# Spatial-confounding adjustments (``settings.SPATIAL_ADJUST_METHODS``).
_SPATIAL_ADJUST_LABELS: dict[str, str] = {
    "none": "Off (control listed covariates only)",
    "basis": "Thin-plate basis (Keller & Szpiro 2020)",
    "spatial_plus": "Spatial+ (Dupont et al. 2022)",
}

# How a basis adjustment sets its size (``settings.SPATIAL_ADJUST_SELECTS``).
_SPATIAL_SELECT_LABELS: dict[str, str] = {
    "df_outcome_ic": "df by AIC/BIC of the outcome model (recommended)",
    "df_exposure_ic": "df by AIC/BIC of the exposure model (df-Spatial+)",
    "fixed_scale": "Fixed pattern scale",
    "scale_ic": "Scale by AIC/BIC of the outcome model",
}

# How the tuning scale is set (``settings.SPATIAL_TUNE_SELECTS``).
_SPATIAL_TUNE_SELECT_LABELS: dict[str, str] = {
    "fixed_scale": "The scale given",
    "scale_ic": "Chosen per split by AIC/BIC",
}

# Negative controls of a scale selection (``settings.SPATIAL_SELECT_CONTROLS``).
_SPATIAL_SELECT_CONTROLS_LABELS: dict[str, str] = {
    "target": "The target's scale",
    "own": "Each control's own",
}

# Criteria that pick the Spatial+ penalties (``settings.SPATIAL_PLUS_CRITERIA``).
_SPATIAL_PLUS_CRITERION_LABELS: dict[str, str] = {"gcv": "GCV", "reml": "REML"}


def _render_scale_selection() -> tuple[list[int], str, str]:
    """The scale-selection inputs: candidate scales, criterion and the
    controls' rule; returns ``(scales, criterion, controls)``."""
    _default(
        "fusion_spatial_select_scales_m",
        _df_list_text(_fs_default("spatial_select_scales_m")),
    )
    _default(
        "fusion_spatial_select_criterion",
        _fs_default("spatial_select_criterion"),
        list(_SPATIAL_CRITERION_LABELS),
    )
    _default(
        "fusion_spatial_select_controls",
        _fs_default("spatial_select_controls"),
        list(_SPATIAL_SELECT_CONTROLS_LABELS),
    )
    text = st.text_input(
        "Candidate scales (m)",
        key="fusion_spatial_select_scales_m",
        help=(
            "Pattern scales the selection compares, besides no smooth, on one "
            "set of clusters: the criterion of the outcome model without the "
            "exposure picks one per split."
        ),
    )
    try:
        scales = _FS["spatial_select_scales_m"].check("spatial_select_scales_m", text)
    except _gf_settings.SettingError as exc:
        st.error(f"{exc} Using the default scales.")
        scales = list(_fs_default("spatial_select_scales_m"))
    cols = st.columns(2)
    with cols[0]:
        criterion = st.selectbox(
            "Scale criterion",
            options=list(_SPATIAL_CRITERION_LABELS),
            format_func=lambda k: _SPATIAL_CRITERION_LABELS[k],
            key="fusion_spatial_select_criterion",
            help="BIC picks a coarser or equal scale; both are saved.",
        )
    with cols[1]:
        controls = st.selectbox(
            "Controls' scale",
            options=list(_SPATIAL_SELECT_CONTROLS_LABELS),
            format_func=lambda k: _SPATIAL_SELECT_CONTROLS_LABELS[k],
            key="fusion_spatial_select_controls",
            help="Negative controls use the target's scale, or select their own.",
        )
    return list(scales), str(criterion), str(controls)


def _render_spatial_plus() -> tuple[dict, float | None, int | None]:
    """The Spatial+ options; returns ``(settings, eps_m, min_component)``."""
    _default("fusion_spatial_plus_groups_column", "")
    for name in ("spatial_plus_k", "spatial_plus_step1_covariates"):
        _default(f"fusion_{name}", _fs_default(name))
    _default(
        "fusion_spatial_plus_criterion",
        _fs_default("spatial_plus_criterion"),
        list(_SPATIAL_PLUS_CRITERION_LABELS),
    )
    _default("fusion_spatial_plus_checks", list(_fs_default("spatial_plus_checks")))
    _default("fusion_spatial_tune_inputs", False)
    _default("fusion_spatial_adjust_eps_m", _fs_default("spatial_adjust_eps_m") or 0)
    _default("fusion_spatial_adjust_min_component", 0)
    with st.expander("Spatial+ — advanced", expanded=False):
        groups = st.text_input(
            "Spatial+ groups column",
            key="fusion_spatial_plus_groups_column",
            help=(
                "A target column whose values are the groups (a site); each "
                "group gets its own intercept, trend and penalized smooth. "
                "Empty = clusters split at the cluster gap."
            ),
        )
        cols = st.columns(2)
        with cols[0]:
            k = st.number_input(
                "Basis size per group",
                **_fs_bounds("spatial_plus_k"),
                step=10,
                key="fusion_spatial_plus_k",
                help="Knots per group, at most its rows − 4 (mgcv's k).",
            )
            criterion = st.selectbox(
                "Penalty criterion",
                options=list(_SPATIAL_PLUS_CRITERION_LABELS),
                format_func=lambda c: _SPATIAL_PLUS_CRITERION_LABELS[c],
                key="fusion_spatial_plus_criterion",
                help="Picks every group's smoothing parameter: GCV, or REML.",
            )
        with cols[1]:
            eps_ui = st.number_input(
                "Cluster gap eps (m, 0 = 10 km)",
                min_value=0,
                step=100,
                key="fusion_spatial_adjust_eps_m",
                help="Distance above which entities fall into different groups.",
            )
            min_component = st.number_input(
                "Smallest cluster (0 = auto)",
                min_value=0,
                max_value=int(_FS["spatial_adjust_min_component"].hi),
                step=1,
                key="fusion_spatial_adjust_min_component",
                help="A smaller cluster joins its nearest larger one. 0 = 30.",
            )
        checks = st.multiselect(
            "Check criteria",
            options=list(_SPATIAL_PLUS_CRITERION_LABELS),
            format_func=lambda c: _SPATIAL_PLUS_CRITERION_LABELS[c],
            key="fusion_spatial_plus_checks",
            help="Also run these criteria; their rows are marked as checks.",
        )
        step1_cov = st.checkbox(
            "Exposure step adjusts for the covariates",
            key="fusion_spatial_plus_step1_covariates",
            help=(
                "The published method removes only the exposure's spatial part "
                "in its first step; this adds the covariates there too."
            ),
        )
        tune_inputs = st.checkbox(
            "Residualize the search inputs",
            key="fusion_spatial_tune_inputs",
            help=(
                "Tune on local greenery: every layer, radius and statistic is "
                "residualized on its own penalized smooth before the search "
                "(a geofuse extension of Spatial+; linear form only)."
            ),
        )
    settings = {
        "spatial_plus_groups_column": groups.strip() or None,
        "spatial_plus_k": int(k),
        "spatial_plus_criterion": str(criterion),
        "spatial_plus_checks": [
            c for c in _SPATIAL_PLUS_CRITERION_LABELS if c in checks
        ],
        "spatial_plus_step1_covariates": bool(step1_cov),
        "spatial_tune_method": "spatial_plus_inputs" if tune_inputs else "basis",
    }
    eps = float(eps_ui) if eps_ui and eps_ui > 0 else None
    return settings, eps, int(min_component) or None


def _df_list_text(dfs) -> str:
    """A df list as the text the tab shows: ``"0, 1, 2"``."""
    return ", ".join(str(int(d)) for d in dfs)


# Missing categorical covariate values (``settings.CATEGORICAL_MISSING``).
_CATEGORICAL_MISSING_LABELS: dict[str, str] = {
    "drop": "Drop the row",
    "indicator": "Keep as a level of its own",
}

# Recorded param -> form widget key. Re-run seeds these so the normal setup
# form comes up filled in; anything not listed keeps its own default.
_FUSION_PARAM_TO_WIDGET: dict[str, str] = {
    "objective_metric": "fusion_objective_metric",
    "residualize_method": "fusion_residualize_method",
    "residualize_spline_df": "fusion_residualize_spline_df",
    "residualize_spline_min_unique": "fusion_residualize_spline_min_unique",
    "exposure_response_spline_df": "fusion_exposure_response_spline_df",
    "categorical_missing": "fusion_categorical_missing",
    "search_scoring_method": "fusion_search_scoring_method",
    "test_size": "fusion_test_size",
    "split_seed": "fusion_split_seed",
    "outer_splits": "fusion_outer_splits",
    "outer_comparators": "fusion_outer_comparators",
    "weight_column": "fusion_weight_column",
    "outer_report": "fusion_outer_report",
    "outer_null_runs": "fusion_outer_null_runs",
    "outer_null_kind": "fusion_outer_null_kind",
    "outer_null_group": "fusion_outer_null_group",
    "outer_null_stop_after": "fusion_outer_null_stop_after",
    "outer_null_stop_low": "fusion_outer_null_stop_low",
    "outer_null_stop_high": "fusion_outer_null_stop_high",
    "outer_null_workers": "fusion_outer_null_workers",
    "synergy_warm_start": "fusion_synergy_warm_start",
    "outer_warm_start": "fusion_outer_warm_start",
    "outer_posterior_draws": "fusion_outer_posterior_draws",
    "specificity_contrast": "fusion_specificity_contrast",
    "n_bins": "fusion_stratification_bins",
    "channel_set": "fusion_channel_set",
    "index_form": "fusion_index_form",
    "sweep_splits": "fusion_sweep_splits",
    "discovery_reps": "fusion_discovery_reps",
    "discovery_shuffles": "fusion_discovery_shuffles",
    "gain_splits": "fusion_gain_splits",
    "null_calibration_runs": "fusion_null_calibration_runs",
    "posterior_draws": "fusion_posterior_draws",
    "posterior_chains": "fusion_posterior_chains",
    "radius_prior": "fusion_radius_prior",
    "gvi_min_coverage": "fusion_gvi_min_coverage",
    "check_collinearity": "fusion_check_collinearity",
    "vif_threshold": "fusion_vif_threshold",
    "drop_collinear_channels": "fusion_drop_collinear_channels",
    "cgi_grid_spacing_m": "fusion_cgi_grid_spacing_m",
    "exposure_kernel": "fusion_exposure_kernel",
    "exposure_radius_m": "fusion_exposure_radius_m",
    "exposure_plateau_m": "fusion_exposure_plateau_m",
    "exposure_sigma_m": "fusion_exposure_sigma_m",
    "whole_grid_scaling": "fusion_whole_grid_scaling",
    "write_composite_map": "fusion_write_composite_map",
    "area_balanced_split": "fusion_area_balanced_split",
    "spatial_split": "fusion_spatial_split",
    "spatial_block_size_m": "fusion_spatial_block_size_m",
    "spatial_split_mode": "fusion_spatial_split_mode",
    "spatial_adjust_method": "fusion_spatial_adjust_method",
    "spatial_adjust_criterion": "fusion_spatial_adjust_criterion",
    "spatial_adjust_eps_m": "fusion_spatial_adjust_eps_m",
    "spatial_adjust_neighbours": "fusion_spatial_adjust_neighbours",
    "spatial_adjust_knots_min": "fusion_spatial_adjust_knots_min",
    "spatial_adjust_knots_max": "fusion_spatial_adjust_knots_max",
    "spatial_paired_smooth": "fusion_spatial_paired_smooth",
    "spatial_adjust_min_component": "fusion_spatial_adjust_min_component",
    "spatial_tune_scale_m": "fusion_spatial_tune_scale_m",
    "spatial_tune_select": "fusion_spatial_tune_select",
    "spatial_plus_k": "fusion_spatial_plus_k",
    "spatial_plus_criterion": "fusion_spatial_plus_criterion",
    "spatial_plus_checks": "fusion_spatial_plus_checks",
    "spatial_plus_step1_covariates": "fusion_spatial_plus_step1_covariates",
    "spatial_plus_groups_column": "fusion_spatial_plus_groups_column",
    "spatial_select_criterion": "fusion_spatial_select_criterion",
    "spatial_select_controls": "fusion_spatial_select_controls",
    "resume_existing_study": "fusion_resume_study",
    "multi_objective_requested": "fusion_multi_objective_run",
    "gvi_buffer_min_m": "fusion_gvi_buffer_min",
    "gvi_buffer_max_m": "fusion_gvi_buffer_max",
    "gvi_buffer_step_m": "fusion_gvi_buffer_step",
    "ndvi_buffer_min_m": "fusion_ndvi_buffer_min",
    "ndvi_buffer_max_m": "fusion_ndvi_buffer_max",
    "ndvi_buffer_step_m": "fusion_ndvi_buffer_step",
    "gvi_ladder_spacing": "fusion_gvi_ladder_spacing",
    "gvi_ladder_rungs": "fusion_gvi_ladder_rungs",
    "ndvi_ladder_spacing": "fusion_ndvi_ladder_spacing",
    "ndvi_ladder_rungs": "fusion_ndvi_ladder_rungs",
}

# Widgets that are integer-typed ``st.number_input`` / slider controls; the
# recorded params hold floats, and Streamlit refuses a float value on an
# int widget.
_FUSION_SEED_INT_WIDGETS: frozenset[str] = frozenset(
    {
        "fusion_gvi_buffer_min",
        "fusion_gvi_buffer_max",
        "fusion_gvi_buffer_step",
        "fusion_ndvi_buffer_min",
        "fusion_ndvi_buffer_max",
        "fusion_ndvi_buffer_step",
        "fusion_gvi_ladder_rungs",
        "fusion_ndvi_ladder_rungs",
        "fusion_stratification_bins",
        "fusion_split_seed",
        "fusion_outer_splits",
        "fusion_outer_null_runs",
        "fusion_outer_null_stop_after",
        "fusion_outer_null_stop_low",
        "fusion_outer_null_stop_high",
        "fusion_outer_null_workers",
        "fusion_sweep_splits",
        "fusion_discovery_reps",
        "fusion_discovery_shuffles",
        "fusion_gain_splits",
        "fusion_null_calibration_runs",
        "fusion_posterior_draws",
        "fusion_posterior_chains",
        "fusion_cgi_grid_spacing_m",
        "fusion_spatial_block_size_m",
        "fusion_spatial_adjust_eps_m",
        "fusion_spatial_adjust_neighbours",
        "fusion_spatial_adjust_knots_min",
        "fusion_spatial_adjust_knots_max",
        "fusion_residualize_spline_df",
        "fusion_residualize_spline_min_unique",
        "fusion_exposure_response_spline_df",
    }
)

# Longitudinal spec field -> form widget key.
_FUSION_LON_TO_WIDGET: dict[str, str] = {
    "entity_id_col": "fusion_lon_entity_id_col",
    "wave_col": "fusion_lon_wave_col",
    "date_col": "fusion_lon_date_col",
    "association_target": "fusion_lon_assoc_target",
    "random_slope_time": "fusion_lon_random_slope",
    "include_time_fixed_effect": "fusion_lon_include_time_fixed",
    "include_wave_fixed_effects": "fusion_lon_wave_fe",
    "decline_average_exposure": "fusion_lon_decline_between",
    "decline_exposure_change": "fusion_lon_decline_within",
}


def _seed_fusion_form(p: dict) -> None:
    """Copy a finished job's settings into the form's session state.

    Re-run is a pre-filled form, not a replay: the user lands on the normal
    setup with everything from the original job already in place and submits
    with the usual button, tweaking whatever they want on the way.
    """
    for param, widget in _FUSION_PARAM_TO_WIDGET.items():
        if p.get(param) is not None:
            val = p[param]
            if widget in _FUSION_SEED_INT_WIDGETS:
                val = int(val)
            st.session_state[widget] = val
    st.session_state["fusion_run_standalones"] = bool(p.get("standalone_channels"))
    # The df list is a text field; a study recorded with the older maximum
    # comes back as the list 0 … max.
    dfs = p.get("spatial_adjust_df")
    if dfs is None and p.get("spatial_adjust_max_df") is not None:
        dfs = list(range(0, int(p["spatial_adjust_max_df"]) + 1))
    if dfs is not None:
        st.session_state["fusion_spatial_adjust_df"] = _df_list_text(dfs)
    scales = p.get("spatial_adjust_scale_m")
    st.session_state["fusion_spatial_adjust_scale_m"] = (
        _df_list_text(scales) if scales else ""
    )
    # A study recorded before the select setting existed names its method the
    # older way; it comes back as what it computed.
    if p.get("spatial_adjust_method") is not None:
        method, select = _gf_settings.spatial_method_pair(
            p["spatial_adjust_method"],
            p.get("spatial_adjust_select"),
            scales=scales,
            tune_scale=p.get("spatial_tune_scale_m"),
        )
        st.session_state["fusion_spatial_adjust_method"] = method
        if select is not None:
            st.session_state["fusion_spatial_adjust_select"] = select
    if p.get("spatial_select_scales_m"):
        st.session_state["fusion_spatial_select_scales_m"] = _df_list_text(
            p["spatial_select_scales_m"]
        )
    st.session_state["fusion_spatial_tune_inputs"] = (
        p.get("spatial_tune_method") == "spatial_plus_inputs"
    )

    types = dict(p.get("covariate_types") or {})
    cols = list(p.get("covariate_columns") or [])
    cat = [c for c in cols if str(types.get(c, "")).lower() == "categorical"]
    # Categorical membership implies covariate membership, so the numeric list
    # holds only what isn't tagged.
    st.session_state["fusion_covariate_columns"] = [c for c in cols if c not in cat]
    st.session_state["fusion_covariate_categorical"] = cat
    # Effect modifiers are their own list — a moderator need not be a covariate,
    # so it cannot be recovered from the two lists above.
    st.session_state["fusion_moderator_columns"] = list(
        p.get("moderator_columns") or []
    )
    st.session_state["fusion_negative_controls"] = list(
        p.get("negative_controls") or []
    )
    st.session_state["fusion_comparators"] = list(p.get("comparators") or [])
    st.session_state["fusion_comparators_primary"] = list(
        p.get("comparators_primary") or []
    )
    st.session_state["fusion_exposure_iqr"] = float(p.get("exposure_iqr") or 0.0)

    lon = p.get("longitudinal_spec_payload") or {}
    is_longitudinal = bool(lon) and str(lon.get("scoring_metric", "")).startswith(
        "mixedlm"
    )
    st.session_state["fusion_run_mode"] = (
        _FUSION_RUN_MODE_LON if is_longitudinal else _FUSION_RUN_MODE_CROSS
    )
    for field, widget in _FUSION_LON_TO_WIDGET.items():
        if lon.get(field) is not None:
            st.session_state[widget] = lon[field]
    st.session_state["fusion_lon_area_col"] = lon.get("area_id_col") or "(none)"

    # ── Wave / year source ──────────────────────────────────────
    # Greenery is keyed either to the calendar years found in the date column
    # or to an explicit wave column, and each intake mode reads that choice
    # from a different widget.
    by_year = bool(lon.get("derive_wave_from_date"))
    if lon:
        st.session_state["fusion_lon_assign_mode"] = (
            _FUSION_ASSIGN_BY_YEAR if by_year else _FUSION_ASSIGN_BY_WAVE
        )
    if not is_longitudinal:
        # A cross-sectional run only carries a spec when it routes greenery by
        # measurement year; without one the date control stays off.
        st.session_state["fusion_cross_date_on"] = bool(lon)
        if lon.get("date_col"):
            st.session_state["fusion_cross_date_col"] = lon["date_col"]

    # Wide intake picks the entity / date column per file, so those widgets are
    # keyed by path. Files whose own choice was not recorded fall back to the
    # canonical pair the spec carries.
    from file_picker import path_to_widget_id

    per_file_cols = lon.get("target_columns_per_wave") or {}
    for wave, path in (lon.get("target_files_per_wave") or {}).items():
        cols = per_file_cols.get(wave) or {}
        wid = path_to_widget_id(path)
        entity_col = cols.get("entity_col") or lon.get("entity_id_col")
        date_col = cols.get("date_col") or lon.get("date_col")
        if entity_col:
            st.session_state[f"fusion_lon_wide_entity__{wid}"] = entity_col
        if date_col:
            st.session_state[f"fusion_lon_wide_date__{wid}"] = date_col

    # ── Metric files + their year assignment ────────────────────
    # Longitudinal runs record the greenery sources per (channel, wave), not
    # as the single ``gvi_path`` / ``ndvi_path`` a cross-sectional run uses, so
    # the pickers are rebuilt from that map. Veg and terrain share one GVI file.
    waves = list(lon.get("wave_labels") or [])
    for short, channels in (("gvi", ("veg", "terrain")), ("ndvi", ("ndvi",))):
        by_path: dict[str, list[str]] = {}
        for ch in channels:
            for wave, path in (lon.get("greenery_files") or {}).get(ch, {}).items():
                if wave not in by_path.setdefault(path, []):
                    by_path[path].append(wave)
        if not by_path:
            continue
        order = sorted(
            by_path,
            key=lambda p_: (
                waves.index(by_path[p_][0])
                if by_path[p_] and by_path[p_][0] in waves
                else 0
            ),
        )
        st.session_state[f"fusion_{short}_paths"] = order
        st.session_state[f"fusion_{short}_year_assign"] = {
            path: [w for w in waves if w in by_path[path]] or by_path[path]
            for path in order
        }

    # Cross-sectional runs carry one file per channel instead.
    for short, key in (("gvi", "gvi_path"), ("ndvi", "ndvi_path")):
        if not st.session_state.get(f"fusion_{short}_paths") and p.get(key):
            st.session_state[f"fusion_{short}_paths"] = [p[key]]

    # ── Target files ────────────────────────────────────────────
    # Wide intake has one target file per wave, keyed by its own labels (which
    # need not be the greenery wave labels). Recorded in picker order, so the
    # first stays the baseline. ``target_path`` alone is just that baseline.
    per_wave_targets = lon.get("target_files_per_wave") or {}
    if per_wave_targets:
        st.session_state["fusion_target_paths"] = list(per_wave_targets.values())
        # The picker's per-file label inputs carry the wave labels, so custom
        # labels must round-trip too (they key ``target_files_per_wave``).
        for wave, path in per_wave_targets.items():
            st.session_state[
                f"fusion_target_paths__label__{path_to_widget_id(path)}"
            ] = str(wave)
    elif p.get("target_path"):
        st.session_state["fusion_target_paths"] = [p["target_path"]]

    # ── Outcome columns ─────────────────────────────────────────
    # The target picker clears this list whenever the first file's signature
    # differs from the one it last saw, so the signature is seeded alongside
    # it — read from the picker's own first entry, which is what that check
    # compares against, rather than from the recorded baseline path.
    outcomes = list(p.get("outcome_columns") or [])
    picked = st.session_state.get("fusion_target_paths") or []
    if outcomes:
        st.session_state["fusion_outcome_columns"] = outcomes
        if picked and os.path.isfile(picked[0]):
            st.session_state["fusion_target_upload_sig"] = (
                picked[0],
                os.path.getsize(picked[0]),
            )


def _keep_valid(key: str, options, *, multi: bool = False) -> None:
    """Drop a held selection the current options no longer offer.

    Seeded and pinned values outlive the file they came from, and a widget
    handed a value outside its options either raises or silently reports a
    column that isn't there. A single-select drops its key entirely so the
    caller's default can take over; a multiselect keeps whatever still fits.
    """
    if key not in st.session_state:
        return
    val = st.session_state[key]
    if multi:
        st.session_state[key] = [v for v in (val or []) if v in options]
    elif val not in options:
        del st.session_state[key]


def _default(key: str, value, options=None, *, multi: bool = False):
    """Set a widget's first-run value, then let session state own it.

    Passing ``value=`` / ``index=`` alongside a ``key`` whose state was written
    through the session-state API makes Streamlit render a warning box into the
    layout, and the argument is ignored anyway. Seeding the key beforehand says
    the same thing without either problem.

    Pass ``options`` for a picker whose choices come from the data: stale picks
    are pruned first so the default fills the gap they leave, never the other
    way round. An emptied multiselect is left empty — deselecting everything is
    a choice. Returns the value in force.
    """
    if options is not None:
        _keep_valid(key, options, multi=multi)
    if key not in st.session_state:
        st.session_state[key] = value
    return st.session_state[key]


# Run-mode placeholder is encoded as None in session-state so the rest of the
# form stays hidden until the user picks a mode (no default).
_FUSION_RUN_MODE_CROSS = "Cross-sectional"
_FUSION_RUN_MODE_LON = "Mixed-effects (longitudinal)"
_FUSION_RUN_MODE_OPTIONS = (_FUSION_RUN_MODE_CROSS, _FUSION_RUN_MODE_LON)


def _date_parseable_columns(gdf: gpd.GeoDataFrame) -> list[str]:
    """Return column names whose values parse as dates via the engine's parser.

    The longitudinal module's :func:`parse_date_column` accepts full ISO,
    year+month, year-only strings, integer years, and native datetime dtypes.
    A column is offered when at least 80 % of its sampled non-null values
    parse successfully — same liberal threshold used today by the outcome
    picker. Only the first 200 non-null rows are sampled per column so the
    scan stays fast on large targets.
    """
    import warnings as _warnings

    try:
        from geofuse.longitudinal import parse_date_column
    except ImportError:
        return []
    out: list[str] = []
    with _warnings.catch_warnings():
        _warnings.simplefilter("ignore", category=UserWarning)
        for col in gdf.columns:
            if col == "geometry":
                continue
            s = gdf[col]
            non_null = s.dropna().head(200)
            if not len(non_null):
                continue
            try:
                parsed = parse_date_column(non_null)
            except Exception:
                continue
            if parsed.notna().mean() >= 0.8:
                out.append(col)
    return out


def _discover_years_from_date_column(gdf: gpd.GeoDataFrame, date_col: str) -> list[str]:
    """Return unique years in the date column as sorted string labels."""
    try:
        from geofuse.longitudinal import parse_date_column
    except ImportError:
        return []
    parsed = parse_date_column(gdf[date_col])
    years = sorted({int(d.year) for d in parsed.dropna()})
    return [str(y) for y in years]


def _cached_years_for_file(path: str, date_col: str) -> list[str]:
    """Years present in ``path``'s date column, memoized per (path, mtime, col).

    The wide-mode panel re-renders on every interaction; without this the
    per-wave files would be re-read from disk each time just to list years.
    """
    if not path or not date_col or not os.path.isfile(path):
        return []
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        return []
    store = st.session_state.setdefault("_fusion_year_cache", {})
    key = (path, mtime, date_col)
    hit = store.get(key)
    if hit is not None:
        return list(hit)
    try:
        years = _discover_years_from_date_column(_read_vector_for_ui(path), date_col)
    except Exception:
        years = []
    store[key] = list(years)
    return list(years)


def _render_optimization_setup_panel(
    preview_gdf: gpd.GeoDataFrame | None,
    target_outcome_columns: list[str],
    *,
    target_file_entries: list[dict] | None = None,
) -> dict | None:
    """Render the optimization-setup section and return the collected state.

    Returns a dict with:
      - ``run_mode`` (str | None)
      - ``is_longitudinal`` (bool)
      - ``intake_mode`` (str | None — only for longitudinal)
      - ``date_col`` (str | None)
      - ``entity_id_col`` (str | None)
      - ``wave_col`` (str | None — long intake)
      - ``discovered_waves`` (list[str]) — empty when none discovered yet
      - ``wide_files`` (list[dict]) — one entry per wide-mode file:
        ``{"path": str, "wave_label": str, "entity_col": str, "date_col": str}``
      - ``cross_sectional_date_on`` (bool)
      - ``mixedlm_random_slope`` (bool)
      - ``mixedlm_time_fixed`` (bool)

    ``target_file_entries`` is the ordered list produced by Section 1's
    multi-file picker (``[{"path", "label"}]``); wide-mode longitudinal
    reads its per-wave paths and labels from there. Long vs wide intake
    is auto-selected from ``len(target_file_entries)``: 1 ⇒ long, 2+ ⇒
    wide.

    Returns ``None`` until the user picks a run mode (no default selection).
    """
    st.subheader("Optimization Setup")

    date_candidates = (
        _date_parseable_columns(preview_gdf) if preview_gdf is not None else []
    )
    all_cols = (
        [c for c in preview_gdf.columns if c != "geometry"]
        if preview_gdf is not None
        else []
    )
    id_candidates = [c for c in all_cols if c not in target_outcome_columns]

    run_mode = st.radio(
        "Run mode",
        options=_FUSION_RUN_MODE_OPTIONS,
        index=None,
        horizontal=True,
        key="fusion_run_mode",
        help="Cross-sectional uses OLS scoring; mixed-effects uses MixedLM with per-entity random effects.",
    )
    if run_mode is None:
        st.caption("_Pick a run mode to configure the rest of the form._")
        return None

    is_longitudinal = run_mode == _FUSION_RUN_MODE_LON

    state: dict = {
        "run_mode": run_mode,
        "is_longitudinal": is_longitudinal,
        "intake_mode": None,
        "date_col": None,
        "entity_id_col": None,
        "wave_col": None,
        "discovered_waves": [],
        "wide_files": [],
        "cross_sectional_date_on": False,
        "mixedlm_random_slope": True,
        "mixedlm_time_fixed": True,
        "association_target": "level",
        "include_wave_fixed_effects": True,
        "area_id_col": None,
        "decline_average_exposure": False,
        "decline_exposure_change": False,
        # True when greenery files are assigned per calendar year rather than
        # per wave file; rows then route by their own measurement date.
        "assign_by_year": False,
    }

    entries = list(target_file_entries or [])
    n_files = len(entries)

    if not is_longitudinal:
        if n_files > 1:
            st.warning(
                f"Cross-sectional mode uses only the first target file "
                f"(`{entries[0]['label']}`). The remaining "
                f"{n_files - 1} file(s) will be ignored — switch to "
                f"mixed-effects (longitudinal) to use all of them."
            )
        # ── Cross-sectional ─────────────────────────────────
        _default("fusion_cross_date_on", False)
        date_on = st.checkbox(
            "Date column available?",
            key="fusion_cross_date_on",
            help="Enables per-year greenery-file routing. The date column never enters the regression.",
        )
        state["cross_sectional_date_on"] = date_on
        if date_on:
            if not date_candidates:
                st.warning(
                    "No date-parseable columns found in the target. "
                    "Turn the toggle off, or pick a target with a date column."
                )
            else:
                _keep_valid("fusion_cross_date_col", date_candidates)
                date_col = st.selectbox(
                    "Date column",
                    options=date_candidates,
                    key="fusion_cross_date_col",
                    help="Accepts ISO dates, year+month, year-only, or numeric years.",
                )
                state["date_col"] = date_col
                if preview_gdf is not None and date_col:
                    years = _discover_years_from_date_column(preview_gdf, date_col)
                    state["discovered_waves"] = years
                    if years:
                        st.caption(
                            "Discovered years: " + ", ".join(f"`{y}`" for y in years)
                        )
                    else:
                        st.warning("No parseable dates in the selected column.")
        return state

    # ── Longitudinal ────────────────────────────────────────────
    # Intake mode is auto-selected from how many files are in Section 1:
    # one file ⇒ long format (single table with a wave column), two or
    # more ⇒ wide format (one file per wave, joined on the entity id).
    if n_files <= 1:
        intake_mode = "long"
    else:
        intake_mode = "wide"
    state["intake_mode"] = intake_mode
    st.caption(f"Intake mode: **{intake_mode}** ")

    _assign_opts = [_FUSION_ASSIGN_BY_YEAR, _FUSION_ASSIGN_BY_WAVE]
    _default("fusion_lon_assign_mode", _FUSION_ASSIGN_BY_YEAR, _assign_opts)
    assign_mode = st.radio(
        "Assign greenery files per",
        options=_assign_opts,
        horizontal=True,
        key="fusion_lon_assign_mode",
        help=(
            "**Measurement year** — greenery is assigned to the calendar years "
            "found in the date column, and every observation reads the file for "
            "the year it was actually measured (works even when one wave file "
            "spans a year boundary). **Wave file** — one greenery file per wave, "
            "the previous behaviour; use it when an entity has two measurements "
            "in the same calendar year."
        ),
    )
    assign_by_year = assign_mode == _FUSION_ASSIGN_BY_YEAR
    state["assign_by_year"] = assign_by_year

    if intake_mode == "long":
        if preview_gdf is None:
            st.info("Upload a target file first to populate the column pickers.")
            return state
        lc1, lc2 = st.columns(2)
        with lc1:
            if id_candidates:
                _keep_valid("fusion_lon_entity_id_col", id_candidates)
                state["entity_id_col"] = st.selectbox(
                    "Entity ID column",
                    options=id_candidates,
                    key="fusion_lon_entity_id_col",
                    help="Unique entity identifier column.",
                )
            else:
                st.warning("No candidate ID columns found in the target.")
        with lc2:
            if date_candidates:
                _keep_valid("fusion_lon_date_col", date_candidates)
                state["date_col"] = st.selectbox(
                    "Date column",
                    options=date_candidates,
                    key="fusion_lon_date_col",
                    help="Used to derive `years_since_baseline` per entity.",
                )
            else:
                st.warning("No date-parseable columns found in the target.")
        if assign_by_year:
            # Years drive the greenery assignment; the wave column is not
            # needed (intake derives each row's wave from its date).
            if state["date_col"]:
                years = _discover_years_from_date_column(preview_gdf, state["date_col"])
                state["discovered_waves"] = years
                if years:
                    st.caption(
                        "Discovered years: " + ", ".join(f"`{y}`" for y in years)
                    )
                else:
                    st.warning("No parseable dates in the selected column.")
            return state

        wave_candidates = [
            c
            for c in all_cols
            if c not in (state["entity_id_col"], state["date_col"])
            and c not in target_outcome_columns
        ]
        if wave_candidates:
            _keep_valid("fusion_lon_wave_col", wave_candidates)
            state["wave_col"] = st.selectbox(
                "Wave column",
                options=wave_candidates,
                key="fusion_lon_wave_col",
                help="Wave labels populate the per-channel file-assignment grid.",
            )
            if state["wave_col"]:
                waves = sorted(
                    str(v) for v in preview_gdf[state["wave_col"]].dropna().unique()
                )
                state["discovered_waves"] = waves
                if waves:
                    st.caption(
                        "Discovered waves: " + ", ".join(f"`{w}`" for w in waves)
                    )
        else:
            st.warning("No candidate wave columns found in the target.")
        return state

    # ── Wide / multi-file intake ────────────────────────────────
    if not entries:
        st.warning(
            "Pick two or more target files in Section 1 to populate the "
            "per-wave column mapping below."
        )
        state["wide_files"] = []
        state["discovered_waves"] = []
        return state

    st.caption(
        "Each file contributes its own rows; they are joined on the "
        "entity-id column at load time. Wave labels come from Section 1 "
        "(reorder there to change baseline-first ordering); pick the "
        "entity-ID and date columns for each file below."
    )

    from file_picker import path_to_widget_id

    wide_files: list[dict] = []
    for i, entry in enumerate(entries):
        path = entry["path"]
        wave_label = entry["label"]
        wid = path_to_widget_id(path)
        with st.container(border=True):
            header = f"Wave {i + 1} — **{wave_label}**"
            if i == 0:
                header += "  _(baseline)_"
            st.markdown(header, help=path)
            file_cols: list[str] = []
            file_date_cands: list[str] = []
            if not os.path.isfile(path):
                st.error(f"Path no longer exists: `{path}`")
                continue
            try:
                file_gdf = _read_vector_for_ui(path)
                file_cols = [c for c in file_gdf.columns if c != "geometry"]
                file_date_cands = _date_parseable_columns(file_gdf)
            except Exception as exc:
                st.error(f"Could not read wave {i + 1}: {exc}")
                continue
            ec1, ec2 = st.columns(2)
            with ec1:
                _keep_valid(f"fusion_lon_wide_entity__{wid}", file_cols or ["—"])
                entity_col = st.selectbox(
                    "Entity ID column",
                    options=file_cols or ["—"],
                    key=f"fusion_lon_wide_entity__{wid}",
                    disabled=not file_cols,
                )
            with ec2:
                _keep_valid(f"fusion_lon_wide_date__{wid}", file_date_cands or ["—"])
                date_col = st.selectbox(
                    "Date column",
                    options=file_date_cands or ["—"],
                    key=f"fusion_lon_wide_date__{wid}",
                    disabled=not file_date_cands,
                )
            if wave_label and file_cols and file_date_cands:
                wide_files.append(
                    {
                        "path": path,
                        "wave_label": wave_label,
                        "entity_col": entity_col,
                        "date_col": date_col,
                    }
                )

    state["wide_files"] = wide_files
    if assign_by_year:
        # Union of the calendar years across every file's own date column: a
        # file that straddles a year boundary contributes both of its years.
        year_set: set[str] = set()
        for wf in wide_files:
            year_set.update(_cached_years_for_file(wf["path"], wf["date_col"]))
        state["discovered_waves"] = sorted(year_set)
        if state["discovered_waves"]:
            st.caption(
                "Discovered years across all files: "
                + ", ".join(f"`{y}`" for y in state["discovered_waves"])
            )
        elif wide_files:
            st.warning(
                "No parseable dates found in the selected date columns — pick "
                "a date column for each file, or switch to per-wave-file "
                "assignment."
            )
    else:
        state["discovered_waves"] = [f["wave_label"] for f in wide_files]
        if state["discovered_waves"]:
            st.caption(
                "Discovered waves: "
                + ", ".join(f"`{w}`" for w in state["discovered_waves"])
            )
    return state


# Channel display config for the metric-assignment panel.
_FUSION_METRIC_CHANNELS: tuple[tuple[str, str, str], ...] = (
    ("ndvi", "🛰️ NDVI", "ndvi"),
    ("gvi", "🌿 GVI", "gvi"),
)

_UNASSIGNED_HEADER = "Unassigned"

# Greenery is keyed either to the calendar years in the date column or to
# an explicit wave column.
_FUSION_ASSIGN_BY_YEAR = "Measurement year"
_FUSION_ASSIGN_BY_WAVE = "Wave file"


def _container_headers(file_paths: list[str]) -> list[str]:
    """Display name per file — basename, disambiguated only when it repeats.

    The chip list above already carries the full path as a tooltip, so the
    header stays short; two files sharing a basename get their parent folder
    prefixed so the drop targets remain tellable apart.
    """
    bases = [os.path.basename(p) for p in file_paths]
    dupes = {b for b in bases if bases.count(b) > 1}
    out: list[str] = []
    for p, b in zip(file_paths, bases, strict=True):
        if b in dupes:
            parent = os.path.basename(os.path.dirname(p)) or os.path.dirname(p)
            out.append(f"{parent}/{b}" if parent else b)
        else:
            out.append(b)
    return out


def _render_coverage_chips(covered: dict[str, int], waves: list[str]) -> None:
    """One chip per year/wave: the label plus an assigned/unassigned emoji.

    Each chip is a single ``nowrap`` unit so a label can never end up on a
    different line from its own status marker.
    """
    chips = []
    for w in waves:
        n = int(covered.get(w, 0))
        mark = "✅" if n == 1 else ("❌" if n == 0 else "⚠️")
        chips.append(
            "<span style='display:inline-block;white-space:nowrap;"
            "padding:2px 8px;margin:2px 6px 2px 0;border-radius:10px;"
            "border:1px solid rgba(128,128,128,0.35);font-size:0.85em;'>"
            f"{w}&nbsp;{mark}</span>"
        )
    st.markdown("".join(chips), unsafe_allow_html=True)


# Drop zones are laid out as a responsive grid inside the component, so a
# decade of waves across several files stays on a couple of rows instead of one
# full-width row per file. Headers wrap rather than truncate — the whole point
# is knowing which file a year is being dropped onto.
_SORTABLE_STYLE = """
.sortable-component {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(230px, 1fr));
    gap: 0.5rem;
    align-items: start;
}
.sortable-container {
    background: rgba(128, 128, 128, 0.07);
    border: 1px solid rgba(128, 128, 128, 0.28);
    border-radius: 8px;
    padding: 0.35rem 0.45rem 0.5rem;
    min-width: 0;
}
.sortable-container:first-child {
    border-style: dashed;
    border-color: rgba(214, 122, 39, 0.75);
}
.sortable-container-header {
    font-size: 0.78rem;
    font-weight: 600;
    line-height: 1.25;
    padding: 0.15rem 0.1rem 0.35rem;
    white-space: normal;
    overflow-wrap: anywhere;
    border-bottom: 1px solid rgba(128, 128, 128, 0.25);
    margin-bottom: 0.35rem;
}
.sortable-container-body {
    display: flex;
    flex-wrap: wrap;
    gap: 0.25rem;
    min-height: 2.1rem;
}
.sortable-item {
    font-size: 0.78rem;
    padding: 0.1rem 0.45rem;
    margin: 0;
    border-radius: 5px;
}
"""


def _match_waves_to_filenames(
    file_paths: list[str], waves: list[str]
) -> dict[str, str]:
    """``{path: wave}`` for filenames that name exactly one wave, unambiguously
    (``geofuse.runfile.match_years_to_filenames``, which the command line
    uses too). Everything else is left for the user to drag."""
    from geofuse.runfile import match_years_to_filenames

    return match_years_to_filenames(file_paths, waves)


def _autofill_year_assignment(
    file_paths: list[str], waves: list[str], stored: dict[str, list[str]]
) -> dict[str, list[str]]:
    """Fill unambiguous filename matches into an assignment, in place.

    Only files with nothing assigned yet are touched, and only with a wave no
    other file already holds — a choice the user made by hand always wins.
    """
    taken = {w for ws in stored.values() for w in ws}
    for path, wave in _match_waves_to_filenames(file_paths, waves).items():
        if stored.get(path) or wave in taken:
            continue
        stored[path] = [wave]
        taken.add(wave)
    return stored


def _render_year_fallback(
    ch_short: str,
    file_paths: list[str],
    waves: list[str],
    headers: list[str],
    stored: dict[str, list[str]],
    state_key: str,
) -> dict[str, list[str]]:
    """One multiselect per file, used when the sortables component is missing.

    Each file's options hide the years another file already claimed, so the
    assign-once rule still holds.
    """
    from file_picker import path_to_widget_id

    assignment: dict[str, list[str]] = {}
    for path, head in zip(file_paths, headers, strict=True):
        taken = {w for q, ws in stored.items() if q != path for w in ws}
        options = [w for w in waves if w not in taken]
        wkey = f"fusion_{ch_short}_assign__{path_to_widget_id(path)}"
        if wkey in st.session_state:
            st.session_state[wkey] = [w for w in st.session_state[wkey] if w in options]
        picked = st.multiselect(head, options=options, key=wkey)
        assignment[path] = list(picked)
        stored[path] = list(picked)
    st.session_state[state_key] = assignment
    return assignment


def _render_year_assignment(
    ch_short: str,
    file_paths: list[str],
    waves: list[str],
) -> dict[str, list[str]]:
    """Assign years/waves to files by dragging. Returns ``{path: [wave, ...]}``.

    Years are the draggable items and files are the drop zones, so a year can
    sit in exactly one place and assign-once coverage is structural rather than
    validated afterwards.
    """
    state_key = f"fusion_{ch_short}_year_assign"
    stored: dict[str, list[str]] = dict(st.session_state.get(state_key, {}))
    # Drop files and years that have since disappeared, so a stale assignment
    # can't resurrect a removed file or an outdated year.
    stored = {
        p: [w for w in ws if w in waves] for p, ws in stored.items() if p in file_paths
    }
    # A newly added file whose name names exactly one year is assigned for the
    # user; anything ambiguous stays in the unassigned pool.
    stored = _autofill_year_assignment(file_paths, waves, stored)
    headers = _container_headers(file_paths)

    try:
        from streamlit_sortables import sort_items
    except Exception:
        return _render_year_fallback(
            ch_short, file_paths, waves, headers, stored, state_key
        )

    claimed = {w for ws in stored.values() for w in ws}
    containers = [
        {
            "header": f"{_UNASSIGNED_HEADER} — drag onto a file",
            "items": [w for w in waves if w not in claimed],
        }
    ]
    for idx, (path, head) in enumerate(zip(file_paths, headers, strict=True), start=1):
        containers.append({"header": f"{idx}. {head}", "items": stored.get(path, [])})

    # Remount when the file list or year set changes: a custom component keyed
    # on a stable key misbehaves when its item set shifts underneath.
    sig = abs(hash((tuple(file_paths), tuple(waves)))) % (10**9)
    result = sort_items(
        containers,
        multi_containers=True,
        custom_style=_SORTABLE_STYLE,
        key=f"fusion_{ch_short}_sort_{sig}",
    )
    assignment = {
        file_paths[idx - 1]: list(bucket.get("items", []))
        for idx, bucket in enumerate(result)
        if idx > 0
    }
    st.session_state[state_key] = assignment

    # The zone headers carry the file name; the full path only fits here.
    with st.expander(f"Full paths ({len(file_paths)} file(s))", expanded=False):
        for idx, path in enumerate(file_paths, start=1):
            years = assignment.get(path) or []
            span = (
                f"{years[0]}–{years[-1]}"
                if len(years) > 1
                else (years[0] if years else "—")
            )
            st.caption(f"**{idx}.** `{path}` · {len(years)} year(s): {span}")
    return assignment


def _render_metric_assignment_panel(
    discovered_waves: list[str],
    year_aware: bool,
) -> dict | None:
    """Per-channel buffer ladder + per-file year/wave assignment.

    Parameters
    ----------
    discovered_waves
        Ordered list of wave labels (longitudinal) or year strings (cross-
        sectional + date-on). When empty, the panel falls back to one file
        per channel (no per-file multi-select).
    year_aware
        True when ``discovered_waves`` should drive a per-file multi-select.
        False = simple one-file-per-channel mode.

    Returns
    -------
    dict with keys (or ``None`` if upload coverage is incomplete):
      - ``gvi_files``: list of ``(path, list[wave_or_None])``
      - ``ndvi_files``: list of ``(path, list[wave_or_None])``
      - ``gvi_buffer_min/max/step``: int
      - ``ndvi_buffer_min/max/step``: int
      - ``gvi_ladder_spacing`` / ``ndvi_ladder_spacing``: "linear" or "log"
      - ``gvi_ladder_rungs`` / ``ndvi_ladder_rungs``: int (log ladders)
      - ``coverage_complete``: bool — True iff every wave is covered
        exactly once per channel (always True in non-year-aware mode when
        each channel has exactly one file)
      - ``coverage_errors``: list[str] — human-readable error messages
    """
    st.subheader("Metric File Assignment")

    state: dict = {
        "gvi_files": [],
        "ndvi_files": [],
        "coverage_complete": True,
        "coverage_errors": [],
    }

    for ch_key, ch_label, ch_short in _FUSION_METRIC_CHANNELS:
        st.markdown(f"#### {ch_label}")
        with st.container(border=True):
            for part in ("buffer_min", "buffer_max", "buffer_step"):
                _default(
                    f"fusion_{ch_short}_{part}", _fs_default(f"{ch_short}_{part}_m")
                )
            _default(
                f"fusion_{ch_short}_ladder_spacing",
                _fs_default(f"{ch_short}_ladder_spacing"),
                list(_LADDER_SPACING_LABELS),
            )
            _default(
                f"fusion_{ch_short}_ladder_rungs",
                _fs_default(f"{ch_short}_ladder_rungs"),
            )
            spacing = st.session_state[f"fusion_{ch_short}_ladder_spacing"]
            bcol1, bcol2, bcol4, bcol3, bcol5 = st.columns(5)
            with bcol1:
                bmin = st.number_input(
                    f"{ch_short.upper()} minimum buffer",
                    **_fs_bounds(f"{ch_short}_buffer_min_m"),
                    step=50,
                    key=f"fusion_{ch_short}_buffer_min",
                    help=f"Smallest {ch_short.upper()} radius (m) searched.",
                )
            with bcol2:
                bmax = st.number_input(
                    f"{ch_short.upper()} maximum buffer",
                    **_fs_bounds(f"{ch_short}_buffer_max_m"),
                    step=50,
                    key=f"fusion_{ch_short}_buffer_max",
                    help=f"Largest {ch_short.upper()} radius (m). Extent padding uses the max.",
                )
            with bcol3:
                bstep = st.number_input(
                    f"{ch_short.upper()} buffer step",
                    **_fs_bounds(f"{ch_short}_buffer_step_m"),
                    step=10,
                    key=f"fusion_{ch_short}_buffer_step",
                    disabled=spacing != "linear",
                    help="Radius discretisation (m) of a linear ladder.",
                )
            with bcol4:
                spacing = st.selectbox(
                    f"{ch_short.upper()} ladder spacing",
                    options=list(_LADDER_SPACING_LABELS),
                    format_func=_LADDER_SPACING_LABELS.get,
                    key=f"fusion_{ch_short}_ladder_spacing",
                    help=(
                        "**Linear** steps by a fixed number of metres, so the "
                        "ladder is dense in relative terms at its top. "
                        "**Log-spaced** places the rungs geometrically, so "
                        "each covers the same relative distance."
                    ),
                )
            with bcol5:
                brungs = st.number_input(
                    f"{ch_short.upper()} buffer rungs",
                    **_fs_bounds(f"{ch_short}_ladder_rungs"),
                    step=1,
                    key=f"fusion_{ch_short}_ladder_rungs",
                    disabled=spacing != "log",
                    help="Number of radii of a log-spaced ladder, min and max included.",
                )
            ladder = _metric_sampling.ladder_radii(
                bmin, bmax, bstep, spacing=spacing, rungs=int(brungs)
            )
            st.caption(
                f"{len(ladder)} radii: "
                + ", ".join(str(r) for r in ladder[:12])
                + (f", … {ladder[-1]}" if len(ladder) > 12 else "")
                + " m"
            )
            state[f"{ch_key}_buffer_min"] = int(bmin)
            state[f"{ch_key}_buffer_max"] = int(bmax)
            state[f"{ch_key}_buffer_step"] = int(bstep)
            state[f"{ch_key}_ladder_spacing"] = str(spacing)
            state[f"{ch_key}_ladder_rungs"] = int(brungs)

            # One dialog, any number of files: each pick appends to the kept
            # list and renders as its own chip (basename shown, full path as
            # the chip's tooltip).
            from file_picker import FT_VECTOR_OR_RASTER, pick_multiple_paths

            picked_paths = [
                p
                for p in pick_multiple_paths(
                    f"{ch_label} files",
                    key=f"fusion_{ch_short}_paths",
                    file_types=FT_VECTOR_OR_RASTER,
                    help_text=(
                        "Pick one or more GeoTIFF / vector metric files from "
                        "disk — select several at once in the dialog. The path "
                        "picker bypasses Streamlit's upload limit so "
                        "national-scale rasters are supported directly."
                    ),
                )
                if os.path.isfile(p)
            ]

            # Year/wave assignment: years are the draggable items and files are
            # the drop targets, so each year lands on exactly one file.
            assignment: dict[str, list[str]] = {}
            if year_aware and discovered_waves and picked_paths:
                assignment = _render_year_assignment(
                    ch_short, picked_paths, list(discovered_waves)
                )

            channel_files: list[tuple[str, list]] = [
                (p, list(assignment.get(p, []))) for p in picked_paths
            ]
            state[f"{ch_key}_files"] = channel_files

            # Coverage check + caption.
            if year_aware and discovered_waves:
                covered: dict[str, int] = dict.fromkeys(discovered_waves, 0)
                for _, waves in channel_files:
                    for w in waves:
                        if w in covered:
                            covered[w] += 1
                missing = [w for w, n in covered.items() if n == 0]
                duplicates = [w for w, n in covered.items() if n > 1]
                _render_coverage_chips(covered, discovered_waves)
                if missing:
                    state["coverage_complete"] = False
                    state["coverage_errors"].append(
                        f"{ch_label}: no file assigned to " + ", ".join(missing)
                    )
                if duplicates:
                    state["coverage_complete"] = False
                    state["coverage_errors"].append(
                        f"{ch_label}: more than one file assigned to "
                        + ", ".join(duplicates)
                    )
            else:
                if len(channel_files) != 1:
                    state["coverage_complete"] = False
                    state["coverage_errors"].append(
                        f"{ch_label}: exactly one file is required "
                        f"(got {len(channel_files)})."
                    )

    return state


def _outer_null_settings(
    report: str,
    runs: int,
    kind: str,
    group: str,
    stop_after: int,
    stop_low: int,
    stop_high: int,
    workers: int,
) -> dict:
    """The Validation box's decision-report and null-calibration fields as
    run settings: the stopping counts only with a decision point, 0 = unset."""
    after = int(stop_after) or None
    return {
        "outer_report": str(report),
        "outer_null_runs": int(runs),
        "outer_null_kind": str(kind),
        "outer_null_group": str(group).strip() or None,
        "outer_null_stop_after": after,
        "outer_null_stop_low": int(stop_low) if after else None,
        "outer_null_stop_high": (int(stop_high) or None) if after else None,
        "outer_null_workers": int(workers) or None,
    }


def _render_study_details_panel(
    is_longitudinal: bool,
    available_covariates: list[str],
    is_polygon_target: bool = False,
    is_vector_target: bool = False,
    categorical_candidates: list[str] | None = None,
) -> dict:
    """Final form section: CGI formula, covariates, objective metric, …

    Returns the collected widget values; the caller wraps this in
    ``st.form`` and reads the submit click separately.
    """
    st.subheader("Study Details")

    # ────────────────────────────────────────────────────────────
    # Row 1: covariates
    # ────────────────────────────────────────────────────────────
    with st.container():
        categorical_candidates = list(categorical_candidates or [])
        if available_covariates:
            _keep_valid("fusion_covariate_columns", available_covariates, multi=True)
            numeric_pick = st.multiselect(
                "Covariates (control variables)",
                options=available_covariates,
                key="fusion_covariate_columns",
                help=(
                    "Attribute columns to control for. With covariates the "
                    "score becomes the greenery term's partial contribution. "
                    "`mutual_info` ignores covariates."
                ),
            )
            # Options are the full static column list, so this doesn't depend on
            # the selection above and stays form-safe.
            detected = ", ".join(categorical_candidates[:8]) or "none"
            col_cat, col_na = st.columns([3, 1])
            with col_cat:
                _keep_valid(
                    "fusion_covariate_categorical", available_covariates, multi=True
                )
                categorical_pick = st.multiselect(
                    "Categorical covariates (one-hot encoded)",
                    options=available_covariates,
                    key="fusion_covariate_categorical",
                    help=(
                        "One-hot encoded (drop-first) and entered as dummy "
                        "controls. Listing a column here is enough — it does not "
                        "also need to be in the covariate list. Tag "
                        "numeric-coded categories (e.g. an education band stored "
                        "as 1–6) here too. "
                        f"Detected as non-numeric: {detected}."
                    ),
                )
            with col_na:
                _default(
                    "fusion_categorical_missing",
                    _fs_default("categorical_missing"),
                    list(_CATEGORICAL_MISSING_LABELS),
                )
                categorical_missing = st.selectbox(
                    "Missing categorical values",
                    options=list(_CATEGORICAL_MISSING_LABELS),
                    format_func=_CATEGORICAL_MISSING_LABELS.get,
                    key="fusion_categorical_missing",
                    help=(
                        "Rows whose categorical covariate is empty. **Drop the "
                        "row** treats them like a missing numeric covariate "
                        "(complete cases). **Keep as a level of its own** adds a "
                        "`<column>=missing` dummy, so they are never counted in "
                        "the reference level. The results list how many rows "
                        "each covariate was missing."
                    ),
                )
            cat_set = set(categorical_pick) & set(available_covariates)
            covariate_columns = sorted(set(numeric_pick) | cat_set)
            covariate_types = {
                c: ("categorical" if c in cat_set else "numeric")
                for c in covariate_columns
            }

            _keep_valid("fusion_moderator_columns", available_covariates, multi=True)
            moderator_columns = st.multiselect(
                "Effect modifiers (moderators)",
                options=available_covariates,
                key="fusion_moderator_columns",
                help=(
                    "Tested for **moderation**, not adjustment: each one gets "
                    "its own `greenery x modifier` model on the winning "
                    "composite, reporting the interaction test plus the "
                    "greenery effect at every level of the modifier. Adding a "
                    "column here does not adjust for it — list it as a "
                    "covariate too if you also want it controlled elsewhere. "
                    "Tag it above as categorical to contrast its levels; "
                    "otherwise it is centred and read at mean +/- 1 SD."
                ),
            )
            if moderator_columns:
                st.caption(
                    "Moderation reported for: "
                    + ", ".join(f"`{m}`" for m in moderator_columns)
                    + " → `moderation.csv`"
                )

            exposure_iqr_ui = st.number_input(
                "Exposure IQR for reporting (0 = from data)",
                **_fs_bounds("exposure_iqr"),
                step=0.001,
                format="%.3f",
                key="fusion_exposure_iqr",
                help=(
                    "The greenery increment the per-IQR effect in "
                    "`exposure_response.csv` is expressed in. Left at 0 it is "
                    "the interquartile range of the winning composite itself, "
                    "which makes runs on different exposures incomparable. Set "
                    "it to a published study's IQR to read your effect on that "
                    "study's scale — meaningful for a single-channel standalone "
                    "in the layer's own units; a composite is in "
                    "covariate-adjusted SD units. Reporting only — the search "
                    "is unaffected."
                ),
            )
            _default(
                "fusion_exposure_response_spline_df",
                _fs_default("exposure_response_spline_df"),
            )
            exposure_response_spline_df = int(
                st.number_input(
                    "Exposure-response spline df",
                    **_fs_bounds("exposure_response_spline_df"),
                    step=1,
                    key="fusion_exposure_response_spline_df",
                    help=(
                        "Natural cubic spline size of the exposure-response "
                        "curve and of its test against a straight line. "
                        "Reporting only — the search is unaffected."
                    ),
                )
            )
            if covariate_columns:
                st.caption(
                    "Fitting: "
                    + ", ".join(
                        f"`{c}`" + (" (categorical)" if c in cat_set else "")
                        for c in covariate_columns
                    )
                )
        else:
            covariate_columns = []
            covariate_types = {}
            categorical_missing = _fs_default("categorical_missing")
            moderator_columns = []
            exposure_iqr_ui = 0.0
            exposure_response_spline_df = _fs_default("exposure_response_spline_df")
            st.caption(
                "_No attribute columns available for covariates "
                "(raster target or no spare columns)._"
            )

    # ────────────────────────────────────────────────────────────
    # Objective metric + test split + stratification bins
    # ────────────────────────────────────────────────────────────
    metric_options = list(_MIXEDLM_METRICS if is_longitudinal else _CROSS_METRICS)
    default_metric = metric_options[0]
    prior = st.session_state.get("fusion_objective_metric")
    if prior not in metric_options:
        st.session_state["fusion_objective_metric"] = default_metric

    col_o1, col_o2, col_o3 = st.columns(3)
    with col_o1:
        objective_metric = st.selectbox(
            "Objective metric",
            options=metric_options,
            format_func=lambda m: _CROSS_METRIC_LABELS.get(m, m),
            key="fusion_objective_metric",
            help=(
                "Quantity every candidate is scored on, over held-out "
                "rows (maximised; nrmse minimised). Choose it by the "
                "association you expect: **Incremental R²** (default) for a "
                "linear one, matching the linear search and the per-SD effect; "
                "**partial rank correlation** for a monotone one or a skewed "
                "outcome; **partial distance correlation** for general "
                "dependence, at small samples only (its memory grows with the "
                "square of the rows). "
                "**Quartile contrast** cuts the composite at its own "
                "quartiles and maximises the size of the top-versus-bottom "
                "difference, the way the greenspace literature reports a "
                "greenness gradient. "
                "The logistic and GEE-logistic options require a two-valued "
                "outcome and report a log-odds ratio."
            ),
        )
        if objective_metric in _BINARY_ONLY_METRICS:
            st.caption(
                ":orange[Requires a two-valued outcome column.] "
                "A continuous outcome scores zero on every trial."
            )
        if objective_metric in _gf_settings.QUADRATIC_METRICS:
            _default("fusion_allow_large_objective", False)
            st.checkbox(
                "Run even beyond the memory estimate",
                key="fusion_allow_large_objective",
                help=(
                    "A run whose estimated memory per call exceeds this "
                    "machine's RAM is refused, since it would page without "
                    "finishing. Tick to run it anyway."
                ),
            )
    with col_o2:
        _default("fusion_test_size", _fs_default("test_size"))
        test_size = st.slider(
            "Test set size",
            **_fs_bounds("test_size"),
            step=0.05,
            key="fusion_test_size",
            help=(
                "Held-out evaluation fraction; the remainder is the pool the "
                "sweep splits and refits over."
            ),
        )
        _default("fusion_split_seed", _fs_default("split_seed"))
        split_seed = st.number_input(
            "Split seed",
            **_fs_bounds("split_seed"),
            step=1,
            key="fusion_split_seed",
            help=(
                "Seed of the held-out test split. Another seed holds out other "
                "rows, so a result can be checked against the split it rests on."
            ),
        )
    with col_o3:
        _default("fusion_stratification_bins", _fs_default("n_bins"))
        n_bins = st.number_input(
            "Stratification bins",
            **_fs_bounds("n_bins"),
            key="fusion_stratification_bins",
            help="Quantile bins for the stratified train / test split.",
        )
    st.caption(
        f"_Test = {float(test_size)*100:.0f}% held out · "
        f"train+val pool = {(1.0 - float(test_size))*100:.0f}% "
        "(split repeatedly by the sweep)._"
    )

    # ────────────────────────────────────────────────────────────
    # Covariate residualization (cross-sectional metrics)
    # ────────────────────────────────────────────────────────────
    residualize_method = "linear"
    residualize_spline_df = _fs_default("residualize_spline_df")
    residualize_spline_min_unique = _fs_default("residualize_spline_min_unique")
    if not is_longitudinal:
        _res_ignored = objective_metric in _RESIDUALIZE_IGNORED_METRICS
        _res_rec = (
            "This metric conditions on covariates intrinsically, so the setting "
            "has no effect."
            if _res_ignored
            else "Spline removes nonlinear covariate effects (recommended when a "
            "covariate may relate to the outcome nonlinearly); linear is faster "
            "and assumes covariate effects are linear."
        )
        _default("fusion_residualize_method", _fs_default("residualize_method"))
        residualize_method = st.selectbox(
            "Covariate residualization",
            options=list(_FS["residualize_method"].choices),
            format_func=lambda m: {
                "linear": "Linear",
                "spline": "Spline (natural cubic)",
            }[m],
            key="fusion_residualize_method",
            disabled=_res_ignored,
            help=(
                "How continuous covariates are partialled out of the "
                f"greenery↔outcome association. {_res_rec}"
            ),
        )
        if residualize_method == "spline" and not _res_ignored:
            _default("fusion_residualize_spline_df", residualize_spline_df)
            _default(
                "fusion_residualize_spline_min_unique", residualize_spline_min_unique
            )
            _spline_cols = st.columns(2)
            with _spline_cols[0]:
                residualize_spline_df = int(
                    st.number_input(
                        "Covariate spline df",
                        **_fs_bounds("residualize_spline_df"),
                        step=1,
                        key="fusion_residualize_spline_df",
                        help="Natural cubic spline size of each continuous covariate.",
                    )
                )
            with _spline_cols[1]:
                residualize_spline_min_unique = int(
                    st.number_input(
                        "Distinct values for a spline",
                        **_fs_bounds("residualize_spline_min_unique"),
                        step=1,
                        key="fusion_residualize_spline_min_unique",
                        help=(
                            "A covariate with fewer distinct values (a code, a "
                            "dummy) enters linearly instead."
                        ),
                    )
                )

    # ────────────────────────────────────────────────────────────
    # Longitudinal-only mixed-effects toggles
    # ────────────────────────────────────────────────────────────
    mixedlm_random_slope = True
    mixedlm_time_fixed = True
    association_target = "level"
    decline_average_exposure = False
    decline_exposure_change = False
    include_wave_fixed_effects = True
    area_id_col = None
    search_scoring_method = "mom_em3"
    if is_longitudinal:
        _target_keys = list(_FS["association_target"].choices)
        _target_labels = {
            "level": "Level — overall association",
            "decline_overall": "Decline — greenspace × time",
            "decline_average": "Decline — average exposure",
            "decline_change": "Decline — exposure change",
        }
        _default(
            "fusion_lon_assoc_target", _fs_default("association_target"), _target_keys
        )
        association_target = st.selectbox(
            "Fit the greenspace formula to",
            options=_target_keys,
            format_func=lambda k: _target_labels[k],
            key="fusion_lon_assoc_target",
            help=(
                "What the search tunes the greenspace formula to detect. "
                "**Level** = association with the outcome itself. **Decline** = "
                "association with the outcome's rate of change over time — overall "
                "(greenspace × time), or the between-person (average exposure) / "
                "within-person (exposure change) part. The objective metric below "
                "is then computed on the chosen term."
            ),
        )
        _default("fusion_lon_random_slope", _fs_default("random_slope_time"))
        _default(
            "fusion_lon_include_time_fixed", _fs_default("include_time_fixed_effect")
        )
        _default("fusion_lon_wave_fe", _fs_default("include_wave_fixed_effects"))
        mc1, mc2 = st.columns(2)
        with mc1:
            mixedlm_random_slope = st.checkbox(
                "Random slope on time per entity",
                key="fusion_lon_random_slope",
                help="Switches RE structure to `(1 + years_since_baseline | entity)`.",
            )
        with mc2:
            mixedlm_time_fixed = st.checkbox(
                "Include `years_since_baseline` as fixed effect",
                key="fusion_lon_include_time_fixed",
                help="Adds `+ years_since_baseline` to the fixed-effect design.",
            )
        wc1, wc2 = st.columns(2)
        with wc1:
            include_wave_fixed_effects = st.checkbox(
                "Wave fixed effects",
                key="fusion_lon_wave_fe",
                help=(
                    "Adds one indicator per wave. Per-wave greenery layers differ "
                    "for reasons unrelated to anyone's neighbourhood — a different "
                    "satellite, a different compositing window — and that drift "
                    "tracks calendar time, so without these it lands on the "
                    "greenspace × time terms. Leave on unless you have a reason."
                ),
            )
        with wc2:
            _area_opts = ["(none)"] + list(available_covariates or [])
            _keep_valid("fusion_lon_area_col", _area_opts)
            area_id_col = st.selectbox(
                "Neighbourhood / site column",
                options=_area_opts,
                key="fusion_lon_area_col",
                help=(
                    "Groups people who share a neighbourhood (FSA, census "
                    "subdivision, site). Entered as fixed effects. Greenspace is "
                    "an area attribute, so neighbours share almost the same "
                    "exposure; without this the greenspace term's standard error "
                    "is far too small."
                ),
            )
            area_id_col = None if area_id_col == "(none)" else area_id_col
        st.caption(
            "Exposure–change over time (reported alongside the overall "
            "greenspace × time effect):"
        )
        _default("fusion_lon_decline_between", _fs_default("decline_average_exposure"))
        _default("fusion_lon_decline_within", _fs_default("decline_exposure_change"))
        dc1, dc2 = st.columns(2)
        with dc1:
            decline_average_exposure = st.checkbox(
                "Average exposure effect",
                key="fusion_lon_decline_between",
                help=(
                    "Adds a between-person term: does a higher *average* exposure "
                    "track a slower change in the outcome over time? "
                    "(person-mean greenspace × time)."
                ),
            )
        with dc2:
            decline_exposure_change = st.checkbox(
                "Exposure-change effect",
                key="fusion_lon_decline_within",
                help=(
                    "Adds a within-person term: does *increasing* exposure over "
                    "time track a slower change in the outcome? "
                    "(deviation from person-mean greenspace × time). Needs "
                    "per-wave greenery that varies over time."
                ),
            )
        _ssm_keys = list(_FS["search_scoring_method"].choices)
        _ssm_labels = {
            "mom_em3": "Method of Moments + 3 EM steps",
            "mom_em1": "Method of Moments + 1 EM step",
            "mom": "Method of Moments",
            "exact": "Exact Mixed Linear Model (per trial)",
        }
        _default(
            "fusion_search_scoring_method",
            _fs_default("search_scoring_method"),
            _ssm_keys,
        )
        search_scoring_method = st.selectbox(
            "Trial scoring method",
            options=_ssm_keys,
            format_func=lambda k: _ssm_labels[k],
            key="fusion_search_scoring_method",
            help=(
                "How each trial's mixed-model variance components are estimated "
                "while searching. Method of Moments is the fastest; adding "
                "Expectation-Maximization steps refines the estimate toward the "
                "full model at a small extra cost. More steps mean closer "
                "agreement with the exact fit and less trial-score inflation; "
                "fewer steps are faster. Exact Mixed Linear Model fits the full "
                "model on every trial — most faithful but far slower. The "
                "winning configuration is always re-fit exactly for the "
                "reported results."
            ),
        )

    # ────────────────────────────────────────────────────────────
    # Resume + standalones
    # ────────────────────────────────────────────────────────────
    _default("fusion_resume_study", _fs_default("resume_existing_study"))
    _default("fusion_clear_preaggr", _fs_default("clear_preaggregation_cache"))
    _default("fusion_run_standalones", _fs_default("run_standalones"))
    col_r1, col_r2 = st.columns(2)
    with col_r1:
        resume_existing_study = st.checkbox(
            "Resume previous study if exists",
            key="fusion_resume_study",
            help=(
                "Reuses the existing SQLite study and runs only remaining trials. "
                "A finished study has already met its budget, so re-running with "
                "this on reproduces the previous answer rather than searching "
                "again."
            ),
        )
        st.checkbox(
            "Clear this target's pre-aggregation cache first",
            key="fusion_clear_preaggr",
            help=(
                "Rebuilds the per-(entity, radius) cache from scratch. Needed "
                "only when the underlying metric files changed at the same path."
            ),
        )
    with col_r2:
        run_standalones = st.checkbox(
            "Also run each channel on its own",
            key="fusion_run_standalones",
            help=(
                "One discovery per channel of the set chosen below, each with "
                "its own radius and aggregator picked the same way. This is the "
                "comparison that decides whether the composite is worth its "
                "extra complexity, so the monitor lists one step per channel."
            ),
        )

    # ────────────────────────────────────────────────────────────
    # Channel collinearity check (iterative VIF)
    # ────────────────────────────────────────────────────────────
    # Runs after pre-aggregation, before the search, and reports the channels
    # whose pixel values are redundant with the others (high VIF); dropping
    # them from the search is a separate choice.
    _default("fusion_check_collinearity", _fs_default("check_collinearity"))
    _default("fusion_vif_threshold", _fs_default("vif_threshold"))
    _default("fusion_drop_collinear_channels", _fs_default("drop_collinear_channels"))
    col_c1, col_c2 = st.columns([2, 1])
    with col_c1:
        check_collinearity = st.checkbox(
            "Check channel collinearity (iterative VIF)",
            key="fusion_check_collinearity",
            help=(
                "Report the study's channels whose variance inflation exceeds "
                "the threshold, found by removing the highest-VIF channel until "
                "the rest are below it."
            ),
        )
        drop_collinear_channels = st.checkbox(
            "Drop high-VIF channels",
            key="fusion_drop_collinear_channels",
            disabled=not check_collinearity,
            help=(
                "Leave the reported channels out of the index search, so the "
                "composite gives them weight 0. Off keeps every channel and "
                "only reports them."
            ),
        )
    with col_c2:
        vif_threshold_ui = st.number_input(
            "VIF threshold",
            **_fs_bounds("vif_threshold"),
            step=1.0,
            key="fusion_vif_threshold",
            disabled=not check_collinearity,
            help=(
                "Rule of thumb: VIF > 5 moderate, > 10 severe, > 20 very "
                "severe multicollinearity. 10 is the textbook default."
            ),
        )

    # ────────────────────────────────────────────────────────────
    # Discovery
    # ────────────────────────────────────────────────────────────
    st.markdown("**Discovery**")
    st.caption(
        "The radius, the aggregation statistic and the functional form are all "
        "selected from held-out data; the channel weights are then fitted with "
        "credible intervals. Nothing here touches the test split."
    )
    _default("fusion_channel_set", _fs_default("channel_set"), list(_CHANNEL_SETS))
    _default(
        "fusion_index_form", _fs_default("index_form"), list(_gf_settings.INDEX_FORMS)
    )
    _default("fusion_sweep_splits", _fs_default("sweep_splits"))
    col_s0, col_s1, col_s2 = st.columns(3)
    with col_s0:
        channel_set_ui = st.selectbox(
            "Channel set",
            options=list(_CHANNEL_SETS),
            key="fusion_channel_set",
            help=(
                "**ndvi + gvi** merges the street-view components into one "
                "green-view channel, which is far less redundant with NDVI "
                "(r ≈ 0.27 vs 0.08 between veg and terrain) and measured "
                "stronger than either component alone in all three "
                "replications. **ndvi + veg + terrain** keeps them apart. "
                "The cache stores whichever a job needs and extends rather "
                "than rebuilds if you switch later."
            ),
        )
    with col_s1:
        index_form_ui = st.selectbox(
            "Index form",
            options=list(_gf_settings.INDEX_FORMS),
            key="fusion_index_form",
            help=(
                "**sweep** fits both forms and keeps whichever scores better "
                "held-out — which form wins is configuration-dependent, so "
                "fixing it is a guess. `linear` is a weighted average of the "
                "raw channels; `synergy` adds the geometric mean of every "
                "channel pair (and of the triple), with NDVI clipped at 0 "
                "inside them. The sweep picks synergy's cells from the linear "
                "grid's 50 best candidates."
            ),
        )
    with col_s2:
        sweep_splits_ui = st.number_input(
            "Sweep splits",
            **_fs_bounds("sweep_splits"),
            step=5,
            key="fusion_sweep_splits",
            help=(
                "Held-out splits each candidate is scored on. The averaged "
                "surface is the evidence — a single split's winner is noise."
            ),
        )
    col_r0, col_r1, _col_r2 = st.columns(3)
    with col_r0:
        _default(
            "fusion_radius_prior",
            _fs_default("radius_prior"),
            list(_RADIUS_PRIOR_LABELS),
        )
        radius_prior_ui = st.selectbox(
            "Radius prior",
            options=list(_RADIUS_PRIOR_LABELS),
            format_func=_RADIUS_PRIOR_LABELS.get,
            key="fusion_radius_prior",
            help=(
                "How the distance-of-influence prior relates to the buffer "
                "ladder. **Range-based** spreads it over the range the rungs "
                "span and weighs each rung by the distance it covers, so a "
                "dense and a sparse ladder over the same range carry the same "
                "prior. **Rung-based** takes it from the listed rungs, which "
                "pulls it towards the dense top of a linear ladder."
            ),
        )
    with col_r1:
        _default("fusion_gvi_min_coverage", _fs_default("gvi_min_coverage"))
        gvi_min_coverage_ui = st.number_input(
            "Minimum GVI coverage",
            **_fs_bounds("gvi_min_coverage"),
            step=0.05,
            format="%.2f",
            key="fusion_gvi_min_coverage",
            help=(
                "Share of entities that must keep a cell with street-view data "
                "at the smallest searched GVI rung. Smaller rungs that cover "
                "fewer are not searched, and cells without data at the "
                "smallest searched rung are left out of the study."
            ),
        )

    with st.expander("Validation & reporting", expanded=False):
        for name in (
            "discovery_reps",
            "discovery_shuffles",
            "gain_splits",
            "null_calibration_runs",
            "posterior_draws",
            "posterior_chains",
        ):
            _default(f"fusion_{name}", _fs_default(name))
        col_v0, col_v1 = st.columns(2)
        with col_v0:
            discovery_reps_ui = st.number_input(
                "Discovery replicates",
                **_fs_bounds("discovery_reps"),
                step=1,
                key="fusion_discovery_reps",
                help=(
                    "Independent repeats of the whole discovery, each with its "
                    "own seed stream. If the pick changes every replicate, the "
                    "discovery is not real — that is the honesty signal. 0 skips."
                ),
            )
            discovery_shuffles_ui = st.number_input(
                "Shuffles per replicate",
                **_fs_bounds("discovery_shuffles"),
                step=1,
                key="fusion_discovery_shuffles",
            )
            null_calibration_runs_ui = st.number_input(
                "Null calibration fits",
                **_fs_bounds("null_calibration_runs"),
                step=1,
                key="fusion_null_calibration_runs",
                help=(
                    "Permuted-outcome refits. The reported rate should sit near "
                    "5 %; well above means the procedure is over-confident. "
                    "16 is a quick check; a calibration claim needs at least "
                    "100, and a final, reported run should use 200. 0 skips."
                ),
            )
        with col_v1:
            gain_splits_ui = st.number_input(
                "Held-out gain splits",
                **_fs_bounds("gain_splits"),
                step=1,
                key="fusion_gain_splits",
                help=(
                    "Composite vs each standalone under the identical sweep, on "
                    "the same held-out rows; the gain is tested with a "
                    "corrected resampled t-test over the splits. 0 skips the "
                    "comparison."
                ),
            )
            posterior_draws_ui = st.number_input(
                "Posterior draws per chain",
                **_fs_bounds("posterior_draws"),
                step=100,
                key="fusion_posterior_draws",
            )
            posterior_chains_ui = st.number_input(
                "Chains",
                **_fs_bounds("posterior_chains"),
                step=1,
                key="fusion_posterior_chains",
            )
        _default("fusion_outer_splits", _fs_default("outer_splits"))
        _default(
            "fusion_outer_comparators",
            _fs_default("outer_comparators"),
            list(_OUTER_COMPARATOR_LABELS),
        )
        col_v2, col_v3 = st.columns(2)
        with col_v2:
            outer_splits_ui = st.number_input(
                "Held-out splits",
                **_fs_bounds("outer_splits"),
                step=1,
                key="fusion_outer_splits",
                help=(
                    "Repeat split, tuning and held-out scoring on this many "
                    "test splits (seeds: the split seed, then the next ones), "
                    "and report each result's spread and a corrected resampled "
                    "t-test across them. 1 = one split. Each extra split costs "
                    "about one sweep and posterior per study."
                ),
            )
        with col_v3:
            outer_comparators_ui = st.selectbox(
                "Comparators on every split",
                options=list(_OUTER_COMPARATOR_LABELS),
                format_func=_OUTER_COMPARATOR_LABELS.get,
                key="fusion_outer_comparators",
                help=(
                    "Comparator exposures scored on the repeated splits; the "
                    "first split always scores all of them."
                ),
            )
        for name in ("synergy_warm_start", "outer_warm_start"):
            _default(f"fusion_{name}", _fs_default(name))
        _default("fusion_outer_posterior_draws", 0)
        col_w1, col_w2, col_w3 = st.columns(3)
        with col_w1:
            synergy_warm_start_ui = st.checkbox(
                "Start synergy from a linear fit",
                key="fusion_synergy_warm_start",
                help=(
                    "A synergy posterior starts where a short linear fit of the "
                    "same grid ended, which shortens its warm-up. Only the "
                    "Monte Carlo draws change."
                ),
            )
        with col_w2:
            outer_warm_start_ui = st.checkbox(
                "Warm-start later splits",
                key="fusion_outer_warm_start",
                help=(
                    "Each held-out split after the first starts its posteriors "
                    "from the previous fit of the same form, tuning only its "
                    "step size over a short warm-up; a fit that does not mix as "
                    "well is redone from a cold start. Only the Monte Carlo "
                    "draws change."
                ),
            )
        with col_w3:
            outer_draws_ui = st.number_input(
                "Draws on later splits (0 = as the first)",
                min_value=0,
                max_value=int(_FS["outer_posterior_draws"].hi),
                step=100,
                key="fusion_outer_posterior_draws",
                help="Posterior draws (and warm-up) of the later held-out splits.",
            )
        _default(
            "fusion_outer_report",
            _fs_default("outer_report"),
            list(_OUTER_REPORT_LABELS),
        )
        _default("fusion_outer_null_runs", _fs_default("outer_null_runs"))
        _default(
            "fusion_outer_null_kind",
            _fs_default("outer_null_kind"),
            list(_NULL_KIND_LABELS),
        )
        _default("fusion_outer_null_group", "")
        for name in ("stop_after", "stop_low", "stop_high", "workers"):
            _default(f"fusion_outer_null_{name}", 0)
        repeated = int(outer_splits_ui) > 1
        st.markdown("**Null calibration of the held-out decision**")
        col_n1, col_n2 = st.columns(2)
        with col_n1:
            outer_report_ui = st.selectbox(
                "Later splits report",
                options=list(_OUTER_REPORT_LABELS),
                format_func=_OUTER_REPORT_LABELS.get,
                key="fusion_outer_report",
                disabled=not repeated,
                help=(
                    "Decision estimates only: the later splits skip their "
                    "bootstrap intervals and permutation p-values and keep "
                    "the estimates the corrected tests read, which are the "
                    "same either way."
                ),
            )
            outer_null_runs_ui = st.number_input(
                "Null outcomes (0 = none)",
                **_fs_bounds("outer_null_runs"),
                step=10,
                key="fusion_outer_null_runs",
                disabled=not repeated,
                help=(
                    "Outcomes unrelated to greenery, each run through the "
                    "same search and held-out splits; the share whose "
                    "corrected p falls below 0.05 is the false-positive "
                    "rate of the decision. Each costs about one repeated "
                    "study in the decision report."
                ),
            )
            outer_null_kind_ui = st.selectbox(
                "Null outcome kind",
                options=list(_NULL_KIND_LABELS),
                format_func=_NULL_KIND_LABELS.get,
                key="fusion_outer_null_kind",
                disabled=not repeated,
                help=(
                    "Spatially structured: the area means of the outcome "
                    "permuted across areas and variogram-matched surrogates "
                    "within them. Freely permuted: the outcome shuffled over "
                    "entities."
                ),
            )
            outer_null_group_ui = st.text_input(
                "Null areas column",
                key="fusion_outer_null_group",
                disabled=not repeated,
                help=(
                    "A categorical covariate whose area means the spatial "
                    "null permutes. Empty = the spatial smooth's clusters."
                ),
            )
        with col_n2:
            outer_null_stop_after_ui = st.number_input(
                "Decide after nulls (0 = run all)",
                min_value=0,
                max_value=int(_FS["outer_null_stop_after"].hi),
                step=10,
                key="fusion_outer_null_stop_after",
                disabled=not repeated,
                help=(
                    "A sequential rule set before any result is seen: after "
                    "this many nulls, stop when the rejections are at or "
                    "below the lower count or at or above the upper one."
                ),
            )
            outer_null_stop_low_ui = st.number_input(
                "Stop at or below (rejections)",
                min_value=0,
                max_value=int(_FS["outer_null_stop_low"].hi),
                step=1,
                key="fusion_outer_null_stop_low",
                disabled=not repeated,
            )
            outer_null_stop_high_ui = st.number_input(
                "Stop at or above (rejections, 0 = never)",
                min_value=0,
                max_value=int(_FS["outer_null_stop_high"].hi),
                step=1,
                key="fusion_outer_null_stop_high",
                disabled=not repeated,
            )
            outer_null_workers_ui = st.number_input(
                "Nulls at once (0 = automatic)",
                min_value=0,
                max_value=int(_FS["outer_null_workers"].hi),
                step=1,
                key="fusion_outer_null_workers",
                disabled=not repeated,
                help=(
                    "Null outcomes run in parallel, each worker holding one "
                    "copy of the study and its own sampler (about 2–3 GB); 0 "
                    "uses up to 4, fewer when cores or memory are short."
                ),
            )
    posterior_warmup_ui = int(posterior_draws_ui)

    # ────────────────────────────────────────────────────────────
    # Per-pixel CGI scoring
    # ────────────────────────────────────────────────────────────
    whole_grid_scaling = True
    area_balanced_split = True
    spatial_split = False
    spatial_block_size_m: float | None = None
    spatial_split_mode = "stripe"
    n_spatial_blocks: int | None = None
    spatial_adjust_method = "none"
    spatial_adjust_df = list(_fs_default("spatial_adjust_df"))
    spatial_adjust_criterion = _fs_default("spatial_adjust_criterion")
    spatial_adjust_eps_m: float | None = None
    spatial_adjust_neighbours = _fs_default("spatial_adjust_neighbours")
    spatial_adjust_knots_min = _fs_default("spatial_adjust_knots_min")
    spatial_adjust_knots_max = _fs_default("spatial_adjust_knots_max")
    spatial_paired_smooth = _fs_default("spatial_paired_smooth")
    spatial_adjust_scale_m: list[int] | None = None
    spatial_adjust_min_component: int | None = None
    spatial_tune_scale_m: int | None = None
    spatial_adjust_select = _fs_default("spatial_adjust_select")
    spatial_tune_select = _fs_default("spatial_tune_select")
    spatial_select_scales_m = list(_fs_default("spatial_select_scales_m"))
    spatial_select_criterion = _fs_default("spatial_select_criterion")
    spatial_select_controls = _fs_default("spatial_select_controls")
    spatial_plus_settings: dict = {}
    st.markdown("**Per-pixel CGI scoring**")
    _grid = _FS["cgi_grid_spacing_m"]
    _grid_options = list(range(int(_grid.lo), int(_grid.hi) + 1, int(_grid.step)))
    _default(
        "fusion_cgi_grid_spacing_m",
        _fs_default("cgi_grid_spacing_m"),
        _grid_options,
    )
    cgi_grid_spacing_m = st.select_slider(
        "CGI grid pixel size (m)",
        options=_grid_options,
        key="fusion_cgi_grid_spacing_m",
        help=(
            "Per-pixel CGI grid spacing. Smaller = higher fidelity and a bigger "
            "cache. A raster target's pixels are placed on this grid by their "
            "centres; the target's own pixel size is not reused."
        ),
    )
    _default("fusion_write_composite_map", _fs_default("write_composite_map"))
    write_composite_map = st.checkbox(
        "Write composite map",
        key="fusion_write_composite_map",
        help=(
            "Write the composite GeoTIFF over the cells the entities are exposed "
            "to (one per standalone channel too). Off by default: for point "
            "entities it maps their locations. The composite's params file is "
            "written either way."
        ),
    )
    if is_vector_target:
        for name in (
            "whole_grid_scaling",
            "area_balanced_split",
            "spatial_split",
        ):
            _default(f"fusion_{name}", _fs_default(name))
        _default(
            "fusion_spatial_block_size_m", _fs_default("spatial_block_size_m") or 0
        )
        whole_grid_scaling = st.checkbox(
            "Scale composite map to [0, 1]",
            key="fusion_whole_grid_scaling",
            help="Min-max normalise the optimized greenery map to [0, 1] over the whole grid.",
        )
        if is_polygon_target:
            area_balanced_split = st.checkbox(
                "Area-balanced stratified split",
                key="fusion_area_balanced_split",
                help="Balance polygon area (not count) across train / val / test within each quartile.",
            )

        spatial_split = st.checkbox(
            "Spatial block validation",
            key="fusion_spatial_split",
            help=(
                "Hold out whole spatial blocks (and resample blocks in the "
                "sweep) so geographic autocorrelation can't inflate scores. "
                "Test blocks are striped across the full extent, or drawn at "
                "random (Test blocks)."
            ),
        )
        if spatial_split:
            block_size_ui = st.number_input(
                "Spatial block size (m, 0 = auto)",
                min_value=0,
                step=100,
                key="fusion_spatial_block_size_m",
                help=(
                    "Edge length of each block. 0 sizes blocks from the data "
                    "extent and the catchment radius (a block stays wider than "
                    "the greenery autocorrelation range)."
                ),
            )
            spatial_block_size_m = (
                float(block_size_ui) if block_size_ui and block_size_ui > 0 else None
            )
            _modes = list(_FS["spatial_split_mode"].choices)
            _default(
                "fusion_spatial_split_mode", _fs_default("spatial_split_mode"), _modes
            )
            spatial_split_mode = st.selectbox(
                "Test blocks",
                options=_modes,
                format_func=lambda k: _SPATIAL_SPLIT_MODE_LABELS[k],
                key="fusion_spatial_split_mode",
                help=(
                    "Striped: test blocks evenly spaced along the block order; "
                    "the split seed only shifts the stripe, so few test sets "
                    "exist. Drawn at random: each split seed draws other blocks "
                    "until they hold the test share."
                ),
            )

        # ── Spatial-confounding adjustment ──────────────────
        _spatial_adjust_keys = list(_FS["spatial_adjust_method"].choices)
        _default(
            "fusion_spatial_adjust_method",
            _fs_default("spatial_adjust_method"),
            _spatial_adjust_keys,
        )
        spatial_adjust_method = st.selectbox(
            "Spatial-confounding adjustment",
            options=_spatial_adjust_keys,
            format_func=lambda k: _SPATIAL_ADJUST_LABELS[k],
            key="fusion_spatial_adjust_method",
            help=(
                "Remove unmeasured smooth spatial confounding from the reported "
                "results. Thin-plate basis: an unpenalized basis of the "
                "coordinates (per spatial cluster) joins the held-out scores, "
                "paired tests, slopes, negative controls and specificity "
                "contrast (Keller & Szpiro 2020). Spatial+: penalized smooths "
                "per site, the exposure's spatial part removed first (Dupont, "
                "Wood & Augustin 2022), reported beside the unadjusted results. "
                "The CGI's tuning is unchanged unless tuning within areas is set."
            ),
        )
        if spatial_adjust_method == "basis":
            _select_keys = list(_FS["spatial_adjust_select"].choices)
            _default(
                "fusion_spatial_adjust_select",
                _fs_default("spatial_adjust_select"),
                _select_keys,
            )
            spatial_adjust_select = st.selectbox(
                "Basis size",
                options=_select_keys,
                format_func=lambda k: _SPATIAL_SELECT_LABELS[k],
                key="fusion_spatial_adjust_select",
                help=(
                    "How the basis size is set: the df by AIC/BIC of the "
                    "outcome model without the exposure (Keller & Szpiro 2020); "
                    "the df by AIC/BIC of the exposure model (df-Spatial+; "
                    "unpenalized, so the same adjustment with another size); a "
                    "fixed pattern scale (set it under the advanced options); "
                    "or the scale chosen by AIC/BIC of the outcome model among "
                    "candidate scales."
                ),
            )
        if spatial_adjust_method == "basis":
            _default("fusion_spatial_adjust_df", _df_list_text(spatial_adjust_df))
            _default(
                "fusion_spatial_adjust_criterion",
                spatial_adjust_criterion,
                list(_SPATIAL_CRITERION_LABELS),
            )
            _default(
                "fusion_spatial_adjust_eps_m", _fs_default("spatial_adjust_eps_m") or 0
            )
            for name in (
                "spatial_adjust_neighbours",
                "spatial_adjust_knots_min",
                "spatial_adjust_knots_max",
            ):
                _default(f"fusion_{name}", _fs_default(name))
            _default(
                "fusion_spatial_paired_smooth",
                spatial_paired_smooth,
                list(_SPATIAL_PAIRED_SMOOTH_LABELS),
            )
            _default("fusion_spatial_adjust_scale_m", "")
            _default("fusion_spatial_adjust_min_component", 0)
            _default("fusion_spatial_tune_scale_m", 0)
            with st.expander("Spatial adjustment — advanced", expanded=False):
                spatial_tune_scale_m = (
                    int(
                        st.number_input(
                            "Tune within areas of (m)",
                            min_value=0,
                            max_value=int(_FS["spatial_tune_scale_m"].hi),
                            step=1000,
                            key="fusion_spatial_tune_scale_m",
                            help=(
                                "Choose the layer, radius, statistic and weights "
                                "on variation within areas of about this size: "
                                "the smooth at this scale joins the covariates "
                                "of the search. The scores use the same scale "
                                "unless pattern scales are set. 0 = tune on all "
                                "variation."
                            ),
                        )
                    )
                    or None
                )
                scale_text = st.text_input(
                    "Spatial pattern scales (m)",
                    key="fusion_spatial_adjust_scale_m",
                    help=(
                        "Define the smooth by a distance instead of a df: "
                        "exposure variation coarser than about this scale is "
                        "treated as confounded, the same everywhere. Choose it "
                        "from the study's confounding hypothesis. The first "
                        "scale is the primary one; the slopes are also "
                        "reported at the others and unadjusted. Empty = df "
                        "candidates."
                    ),
                )
                if scale_text.strip():
                    try:
                        spatial_adjust_scale_m = _FS["spatial_adjust_scale_m"].check(
                            "spatial_adjust_scale_m", scale_text
                        )
                    except _gf_settings.SettingError as exc:
                        st.error(f"{exc} Using the df candidates.")
                spatial_adjust_min_component = (
                    int(
                        st.number_input(
                            "Smallest cluster (0 = auto)",
                            min_value=0,
                            max_value=int(_FS["spatial_adjust_min_component"].hi),
                            step=1,
                            key="fusion_spatial_adjust_min_component",
                            help=(
                                "A smaller cluster shares its nearest larger "
                                "cluster's level instead of its own. 0 = 30 "
                                "with pattern scales, none with df candidates."
                            ),
                        )
                    )
                    or None
                )
                df_text = st.text_input(
                    "Spatial df candidates",
                    key="fusion_spatial_adjust_df",
                    help=(
                        "Radial smooth functions per spatial cluster the "
                        "criterion compares, besides no smooth (0 = cluster "
                        "intercepts and linear trends only). When the largest "
                        "wins, the run warns: add larger values."
                    ),
                )
                try:
                    spatial_adjust_df = _FS["spatial_adjust_df"].check(
                        "spatial_adjust_df", df_text
                    )
                except _gf_settings.SettingError as exc:
                    st.error(f"{exc} Using the default list.")
                    spatial_adjust_df = list(_fs_default("spatial_adjust_df"))
                spatial_adjust_criterion = st.selectbox(
                    "Spatial df criterion",
                    options=list(_SPATIAL_CRITERION_LABELS),
                    format_func=lambda k: _SPATIAL_CRITERION_LABELS[k],
                    key="fusion_spatial_adjust_criterion",
                    help=(
                        "Information criterion that picks the df: AIC, or BIC "
                        "(a heavier penalty, so a smaller or equal df)."
                    ),
                )
                eps_ui = st.number_input(
                    "Cluster gap eps (m, 0 = auto)",
                    min_value=0,
                    step=100,
                    key="fusion_spatial_adjust_eps_m",
                    help=(
                        "Distance above which entities fall into different spatial "
                        "clusters (so the smooth never spans a void). 0 derives it "
                        "from the data via nearest-neighbour connectivity."
                    ),
                )
                spatial_adjust_eps_m = float(eps_ui) if eps_ui and eps_ui > 0 else None
                _graph_cols = st.columns(3)
                with _graph_cols[0]:
                    spatial_adjust_neighbours = int(
                        st.number_input(
                            "Cluster neighbours",
                            **_fs_bounds("spatial_adjust_neighbours"),
                            step=1,
                            key="fusion_spatial_adjust_neighbours",
                            help=(
                                "With eps at 0, entities linked through this many "
                                "nearest neighbours form one cluster."
                            ),
                        )
                    )
                with _graph_cols[1]:
                    spatial_adjust_knots_min = int(
                        st.number_input(
                            "Fewest knots per cluster",
                            **_fs_bounds("spatial_adjust_knots_min"),
                            step=1,
                            key="fusion_spatial_adjust_knots_min",
                        )
                    )
                with _graph_cols[2]:
                    spatial_adjust_knots_max = int(
                        st.number_input(
                            "Most knots per cluster",
                            **_fs_bounds("spatial_adjust_knots_max"),
                            step=1,
                            key="fusion_spatial_adjust_knots_max",
                        )
                    )
                if spatial_adjust_select == "df_exposure_ic":
                    spatial_paired_smooth = st.selectbox(
                        "Paired-test smooth",
                        options=list(_SPATIAL_PAIRED_SMOOTH_LABELS),
                        format_func=lambda k: _SPATIAL_PAIRED_SMOOTH_LABELS[k],
                        key="fusion_spatial_paired_smooth",
                        help=(
                            "Which smooth each exposure of a paired CGI-vs-"
                            "exposure test is scored with. Its own makes the "
                            "paired difference the difference of the two "
                            "printed scores."
                        ),
                    )
                _default(
                    "fusion_spatial_tune_select",
                    _fs_default("spatial_tune_select"),
                    list(_SPATIAL_TUNE_SELECT_LABELS),
                )
                spatial_tune_select = st.selectbox(
                    "Tuning scale",
                    options=list(_SPATIAL_TUNE_SELECT_LABELS),
                    format_func=lambda k: _SPATIAL_TUNE_SELECT_LABELS[k],
                    key="fusion_spatial_tune_select",
                    help=(
                        "The scale tuned within: the one given above, or "
                        "chosen on each split's train+val rows by AIC/BIC of "
                        "the outcome model among the candidate scales."
                    ),
                )
                if "scale_ic" in (spatial_adjust_select, spatial_tune_select):
                    (
                        spatial_select_scales_m,
                        spatial_select_criterion,
                        spatial_select_controls,
                    ) = _render_scale_selection()
        if spatial_adjust_method == "spatial_plus":
            (
                spatial_plus_settings,
                spatial_adjust_eps_m,
                spatial_adjust_min_component,
            ) = _render_spatial_plus()

    # ────────────────────────────────────────────────────────────
    # Exposure buffer
    # ────────────────────────────────────────────────────────────
    for name in (
        "exposure_kernel",
        "exposure_radius_m",
        "exposure_plateau_m",
        "exposure_sigma_m",
    ):
        _default(f"fusion_{name}", _fs_default(name))
    _exposure_labels = {
        "none": "None (touched cells only)",
        "uniform": "Uniform",
        "linear": "Linear decay",
        "gaussian": "Gaussian decay",
    }
    exposure_kernel = st.selectbox(
        "Exposure buffer",
        options=list(_FS["exposure_kernel"].choices),
        format_func=lambda k: _exposure_labels[k],
        key="fusion_exposure_kernel",
        help=(
            "Each target is exposed to the CGI cells its geometry touches. A "
            "buffer adds the cells within its radius, weighted by distance: "
            "uniform keeps full weight, linear decay falls to 0 at the radius "
            "after a full-weight distance, Gaussian decay follows its SD."
        ),
    )
    exposure_radius_m = float(st.session_state["fusion_exposure_radius_m"])
    exposure_plateau_m = float(st.session_state["fusion_exposure_plateau_m"])
    exposure_sigma_m = float(st.session_state["fusion_exposure_sigma_m"])
    if exposure_kernel != "none":
        _buffer_cols = st.columns(2)
        with _buffer_cols[0]:
            exposure_radius_m = st.number_input(
                "Buffer radius (m)",
                **_fs_bounds("exposure_radius_m"),
                step=10.0,
                key="fusion_exposure_radius_m",
                help="Cells farther than this from the target get no weight.",
            )
        with _buffer_cols[1]:
            if exposure_kernel == "linear":
                exposure_plateau_m = st.number_input(
                    "Full-weight distance (m)",
                    **_fs_bounds("exposure_plateau_m"),
                    step=10.0,
                    key="fusion_exposure_plateau_m",
                    help="Cells within this distance keep full weight.",
                )
            elif exposure_kernel == "gaussian":
                exposure_sigma_m = st.number_input(
                    "Gaussian SD (m)",
                    **_fs_bounds("exposure_sigma_m"),
                    step=5.0,
                    key="fusion_exposure_sigma_m",
                    help="Distance at which a cell's weight falls to 0.61.",
                )

    return {
        # Derived, not chosen: the channel set names the modalities and
        # the sweep picks the form, so the registry name follows from both.
        "cgi_formula": _cgi_formulas.formula_for(
            _CHANNEL_SETS[channel_set_ui],
            "linear" if index_form_ui == "sweep" else str(index_form_ui),
        ),
        "covariate_columns": list(covariate_columns or []),
        "covariate_types": dict(covariate_types or {}),
        "categorical_missing": str(categorical_missing),
        "moderator_columns": list(moderator_columns or []),
        # ``None`` restores the default: the IQR of the composite itself.
        "exposure_iqr": (
            float(exposure_iqr_ui) if exposure_iqr_ui and exposure_iqr_ui > 0 else None
        ),
        "objective_metric": objective_metric,
        "residualize_method": str(residualize_method),
        "residualize_spline_df": int(residualize_spline_df),
        "residualize_spline_min_unique": int(residualize_spline_min_unique),
        "exposure_response_spline_df": int(exposure_response_spline_df),
        "search_scoring_method": str(search_scoring_method),
        "test_size": float(test_size),
        "split_seed": int(split_seed),
        "n_bins": int(n_bins),
        "mixedlm_random_slope": bool(mixedlm_random_slope),
        "mixedlm_time_fixed": bool(mixedlm_time_fixed),
        "association_target": str(association_target),
        "include_wave_fixed_effects": bool(include_wave_fixed_effects),
        "area_id_col": area_id_col,
        "decline_average_exposure": bool(decline_average_exposure),
        "decline_exposure_change": bool(decline_exposure_change),
        "resume_existing_study": bool(resume_existing_study),
        "run_standalones": bool(run_standalones),
        "cgi_grid_spacing_m": int(cgi_grid_spacing_m),
        "exposure_kernel": str(exposure_kernel),
        "exposure_radius_m": float(exposure_radius_m),
        "exposure_plateau_m": float(exposure_plateau_m),
        "exposure_sigma_m": float(exposure_sigma_m),
        "whole_grid_scaling": bool(whole_grid_scaling),
        "write_composite_map": bool(write_composite_map),
        "area_balanced_split": bool(area_balanced_split),
        "spatial_adjust_method": str(spatial_adjust_method),
        "spatial_adjust_df": list(spatial_adjust_df),
        "spatial_adjust_criterion": str(spatial_adjust_criterion),
        "spatial_adjust_eps_m": spatial_adjust_eps_m,
        "spatial_adjust_neighbours": int(spatial_adjust_neighbours),
        "spatial_adjust_knots_min": int(spatial_adjust_knots_min),
        "spatial_adjust_knots_max": int(spatial_adjust_knots_max),
        "spatial_paired_smooth": str(spatial_paired_smooth),
        "spatial_adjust_scale_m": spatial_adjust_scale_m,
        "spatial_adjust_min_component": spatial_adjust_min_component,
        "spatial_tune_scale_m": spatial_tune_scale_m,
        "spatial_adjust_select": str(spatial_adjust_select),
        "spatial_tune_method": spatial_plus_settings.get(
            "spatial_tune_method", _fs_default("spatial_tune_method")
        ),
        "spatial_tune_select": (
            str(spatial_tune_select)
            if spatial_adjust_method == "basis"
            else _fs_default("spatial_tune_select")
        ),
        **{
            key: spatial_plus_settings.get(key, _fs_default(key))
            for key in (
                "spatial_plus_groups_column",
                "spatial_plus_k",
                "spatial_plus_criterion",
                "spatial_plus_checks",
                "spatial_plus_step1_covariates",
            )
        },
        "spatial_select_scales_m": list(spatial_select_scales_m),
        "spatial_select_criterion": str(spatial_select_criterion),
        "spatial_select_controls": str(spatial_select_controls),
        "spatial_split": bool(spatial_split),
        "spatial_block_size_m": spatial_block_size_m,
        "spatial_split_mode": str(spatial_split_mode),
        "n_spatial_blocks": n_spatial_blocks,
        "channel_set": str(channel_set_ui),
        "index_form": str(index_form_ui),
        "sweep_splits": int(sweep_splits_ui),
        "outer_splits": int(outer_splits_ui),
        "outer_comparators": str(outer_comparators_ui),
        "synergy_warm_start": bool(synergy_warm_start_ui),
        "outer_warm_start": bool(outer_warm_start_ui),
        "outer_posterior_draws": int(outer_draws_ui) or None,
        "outer_posterior_warmup": None,
        "outer_posterior_chains": None,
        **_outer_null_settings(
            outer_report_ui,
            outer_null_runs_ui,
            outer_null_kind_ui,
            outer_null_group_ui,
            outer_null_stop_after_ui,
            outer_null_stop_low_ui,
            outer_null_stop_high_ui,
            outer_null_workers_ui,
        ),
        "discovery_reps": int(discovery_reps_ui),
        "discovery_shuffles": int(discovery_shuffles_ui),
        "gain_splits": int(gain_splits_ui),
        "null_calibration_runs": int(null_calibration_runs_ui),
        "posterior_draws": int(posterior_draws_ui),
        "posterior_warmup": int(posterior_warmup_ui),
        "posterior_chains": int(posterior_chains_ui),
        "radius_prior": str(radius_prior_ui),
        "gvi_min_coverage": float(gvi_min_coverage_ui),
        "check_collinearity": bool(check_collinearity),
        "vif_threshold": float(vif_threshold_ui),
        "drop_collinear_channels": bool(check_collinearity and drop_collinear_channels),
    }


# ────────────────────────────────────────────────────────────────────
# Tab render entry point
# ────────────────────────────────────────────────────────────────────


def _clear_fusion_results_cb() -> None:
    """Unload the loaded results (button callback — never aborts the run)."""
    st.session_state.fusion_engine = None
    st.session_state.fusion_results = None
    st.session_state.fusion_engines_by_target = {}


def _remove_fusion_outcome_cb(idx: int) -> None:
    """Drop one outcome column (button callback — never aborts the run)."""
    cols = st.session_state.get("fusion_outcome_columns") or []
    if 0 <= idx < len(cols):
        cols.pop(idx)


def _render_fusion_results_section(output_dir: str) -> None:
    """Render the optimization results overview when one is loaded.

    Renders nothing when ``st.session_state.fusion_results`` is unset, so
    callers can invoke it unconditionally. Lives independently of the
    configuration UI so the user can browse a loaded run's results even
    when no fresh study is being set up.
    """
    if "fusion_results" not in st.session_state:
        st.session_state.fusion_results = None
    if "fusion_engine" not in st.session_state:
        st.session_state.fusion_engine = None
    if "fusion_engines_by_target" not in st.session_state:
        st.session_state.fusion_engines_by_target = {}

    if not st.session_state.fusion_results:
        return

    # Darken the results-panel background + shrink metric tile fonts via CSS.
    st.markdown(
        """
<style>
div[data-testid="stVerticalBlock"]:has(> div > div > div[data-fusion-results-anchor]) {
    background-color: rgba(38, 39, 48, 0.55);
    border-radius: 8px;
    padding: 12px 16px;
    margin-top: 8px;
}
div[data-testid="stVerticalBlock"]:has(> div > div > div[data-fusion-results-anchor])
    div[data-testid="stMetric"] {
    padding: 2px 6px;
}
div[data-testid="stVerticalBlock"]:has(> div > div > div[data-fusion-results-anchor])
    div[data-testid="stMetricLabel"] {
    font-size: 11px;
    color: #c0c0c8;
}
div[data-testid="stVerticalBlock"]:has(> div > div > div[data-fusion-results-anchor])
    div[data-testid="stMetricValue"] {
    font-size: 18px;
    line-height: 1.2;
}
</style>
        """,
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        st.markdown(
            "<div data-fusion-results-anchor></div>",
            unsafe_allow_html=True,
        )
        _render_fusion_results_body(output_dir)


def _covariate_missing_caption(report: dict | None) -> str | None:
    """One line naming the covariates some rows were missing, or ``None``."""
    rows = [r for r in (report or {}).get("covariates") or [] if r.get("n_missing")]
    if not rows:
        return None
    handled = {"drop": "dropped", "indicator": "own level"}
    parts = [
        f"`{r['column']}` {int(r['n_missing']):,} "
        f"({handled.get(r.get('handling'), r.get('handling'))})"
        for r in rows
    ]
    dropped = report.get("rows_dropped")
    return (
        "**Missing covariates (rows):** "
        + ", ".join(parts)
        + (
            f"  ·  {int(dropped):,} row(s) with an outcome were dropped"
            if dropped
            else ""
        )
    )


def _spatial_cell(entry: dict) -> dict:
    """``{"Spatial smooth": label}`` for a spatially adjusted slope, else ``{}``."""
    label = spatial_label(entry.get("spatial_adjustment"))
    return {"Spatial smooth": label} if label else {}


def _paired_smooth_label(row: dict) -> str:
    """A paired row's smooths as text: the rule, then each side's df."""
    record = row.get("spatial_adjustment") or {}
    label = spatial_label(record)
    if not label:
        return "—"
    return f"{record.get('rule')}: {label}" if record.get("rule") else label


def _comparator_rows(results_view: dict) -> list[dict]:
    """One table row per exposure: the CGI, then each comparator."""
    comparators = results_view.get("comparators") or {}
    paired = {
        r.get("comparator"): r
        for r in results_view.get("cgi_vs_comparator_paired") or []
    }
    sources = [("CGI", None, results_view.get("comparator_reference") or {})]
    sources += [(name, c, c) for name, c in comparators.items()]
    spatial = any((b.get("test") or {}).get("spatial_adjustment") for *_, b in sources)
    rows = []
    for name, c, block in sources:
        test = block.get("test") or {}
        row = {
            "Exposure": name,
            "Primary": "" if c is None else ("yes" if c.get("primary") else "no"),
            "Held-out score": _fmt(test.get("score")),
            "95% CI": f"[{_fmt(test.get('lower'))}, {_fmt(test.get('upper'))}]",
            "p": _fmt(test.get("p_value"), 4),
            "n": test.get("n"),
            "β per SD": _fmt(test.get("beta")),
        }
        if spatial:
            row["Spatial smooth"] = spatial_label(test.get("spatial_adjustment")) or "—"
        p = paired.get(name) or {}
        row["CGI − comparator"] = "" if c is None else _fmt(p.get("observed_diff"))
        row["Δ 95% CI"] = (
            "" if c is None else f"[{_fmt(p.get('lower'))}, {_fmt(p.get('upper'))}]"
        )
        row["Δ p"] = "" if c is None else _fmt(p.get("p_value"), 4)
        if spatial:
            row["Δ spatial smooth"] = _paired_smooth_label(p) if c else ""
        if c is None:
            row["Holm p"] = ""
        elif p.get("descriptive"):
            row["Holm p"] = "descriptive"
        else:
            row["Holm p"] = _fmt(p.get("p_value_holm"), 4)
        rows.append(row)
    return rows


_OUTER_QUANTITY_LABELS: dict[str, str] = {
    "held_out_score": "Held-out score",
    "held_out_beta": "β per SD",
    "cgi_minus_channel": "CGI − channel",
    "cgi_minus_comparator": "CGI − comparator",
    "negative_control_beta": "Negative-control β",
    "exposure_beta": "Exposure β per SD",
    "exposure_negative_control_beta": "Exposure negative-control β",
    "specificity_difference": "Specificity ΔD (CGI − exposure)",
    "negative_control_d": "Negative-control D",
    "held_out_per_iqr": "Change per IQR",
    "held_out_per_p5_p95": "Change per p5–p95",
    "exposure_per_iqr": "Exposure change per IQR",
    "exposure_per_p5_p95": "Exposure change per p5–p95",
    "exposure_negative_control_per_iqr": "Negative-control change per IQR",
    "exposure_negative_control_per_p5_p95": "Negative-control change per p5–p95",
    "held_out_per_sd0": "Change per SD0",
    "exposure_per_sd0": "Exposure change per SD0",
    "exposure_negative_control_per_sd0": "Negative-control change per SD0",
}

# Each split's CGI posterior (``outer_splits.POSTERIOR_QUANTITIES``).
_OUTER_POSTERIOR_LABELS: dict[str, str] = {
    "posterior_beta": "β",
    "posterior_weight": "Weight",
    "posterior_r50": "R50 (m)",
    "posterior_r90": "R90 (m)",
}


def _render_outer_splits(results_view: dict) -> None:
    """Each result's spread across the repeated held-out splits."""
    outer = results_view.get("outer_splits") or {}
    every = outer.get("summary") or []
    summary = [e for e in every if e.get("quantity") not in _OUTER_POSTERIOR_LABELS]
    if not every:
        return
    st.divider()
    st.markdown("**Across held-out splits**")
    seeds = outer.get("seeds") or []
    st.caption(
        f"Split, tuning and held-out scoring repeated on {outer.get('k')} test "
        "splits"
        + (f" (seeds {seeds[0]}–{seeds[-1]})" if seeds else "")
        + ". The splits share data, so the test across them is a corrected "
        "resampled t, not a combination of the per-split p-values. The held-out "
        "score is not tested (it cannot be negative); its signed slope is. "
        "Every other table on this page reads the first split."
        + (
            " Every slope is adjusted for that split's coordinate smooth; "
            "outer_splits.csv gives its df per split."
            if any(e.get("spatial_method") for e in summary)
            else ""
        )
    )
    with_control = any("control" in e for e in summary)
    weighted = any(e.get("weighting") for e in summary)
    rows = [
        {
            **({"Weighting": e.get("weighting") or "unweighted"} if weighted else {}),
            "Result": _OUTER_QUANTITY_LABELS.get(e.get("quantity"), e.get("quantity")),
            "Exposure": _CHANNEL_DISPLAY.get(e.get("exposure"), e.get("exposure")),
            **({"Control": e.get("control") or "—"} if with_control else {}),
            "Splits": e.get("n_splits"),
            "Median": _fmt(e.get("median"), 4),
            "2.5–97.5 %": f"[{_fmt(e.get('q025'), 4)}, {_fmt(e.get('q975'), 4)}]",
            "Holds in": (
                "—"
                if _num(e.get("share_holds")) is None
                else f"{float(e['share_holds']):.0%}"
            ),
            "Corrected p": _fmt(e.get("corrected_p"), 4),
            "Holm p": _fmt(e.get("corrected_p_holm"), 4),
        }
        for e in summary
    ]
    if rows:
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    _render_outer_posterior(every)


def _render_outer_null(results_view: dict) -> None:
    """The held-out decision's false-positive rate under null outcomes."""
    null = results_view.get("outer_null") or {}
    summary = null.get("summary") or []
    if not summary:
        return
    st.markdown("**Null calibration of the held-out decision**")
    groups = (null.get("groups") or {}).get("source")
    st.caption(
        "Outcomes unrelated to greenery, each run through the same search and "
        "the same held-out splits. Rate = share with corrected p below 0.05, "
        "with its exact 95 % interval; calibrated p = the real outcome's "
        "corrected p ranked among the nulls'."
        + (f" Spatial nulls permute the area means of {groups}." if groups else "")
        + ("" if null.get("complete", True) else " Not every null finished.")
    )
    rows = [
        {
            "Null": _NULL_KIND_LABELS.get(e.get("null_kind"), e.get("null_kind")),
            "Result": _OUTER_QUANTITY_LABELS.get(e.get("quantity"), e.get("quantity")),
            "Exposure": _CHANNEL_DISPLAY.get(e.get("exposure"), e.get("exposure")),
            "Rejected": f"{e.get('hits')}/{e.get('finished')}",
            "Rate": "—" if _num(e.get("rate")) is None else f"{float(e['rate']):.1%}",
            "95 % CI": (
                "—"
                if _num(e.get("ci_low")) is None
                else f"[{float(e['ci_low']):.1%}, {float(e['ci_high']):.1%}]"
            ),
            "Calibrated p": _fmt(e.get("calibrated_p"), 3),
            "Stopping rule": e.get("decision") or "—",
        }
        for e in summary
    ]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def _render_outer_posterior(summary: list[dict]) -> None:
    """Each split's CGI posterior, summarised across the splits."""
    entries = [e for e in summary if e.get("quantity") in _OUTER_POSTERIOR_LABELS]
    if not entries:
        return
    st.markdown("**Posterior across held-out splits**")
    st.caption(
        "The composite's posterior refitted on each split's train+val rows: "
        "median and range across the splits, the share of splits in which a term "
        "carries the largest weight, and how often each form was chosen. These "
        "are in-sample fits, so they are described, not tested."
    )

    def digits(quantity: str) -> int:
        return {"posterior_beta": 4, "posterior_weight": 3}.get(quantity, 0)

    rows = [
        {
            "Result": _OUTER_POSTERIOR_LABELS[e["quantity"]],
            "Term": _CHANNEL_DISPLAY.get(e.get("exposure"), e.get("exposure")),
            "Splits": e.get("n_splits"),
            "Median": _fmt(e.get("median"), digits(e["quantity"])),
            "Range": (
                f"[{_fmt(e.get('min'), digits(e['quantity']))}, "
                f"{_fmt(e.get('max'), digits(e['quantity']))}]"
            ),
            "Largest weight in": (
                "—"
                if _num(e.get("share_largest")) is None
                else f"{float(e['share_largest']):.0%}"
            ),
            "Forms": e.get("forms") or "—",
        }
        for e in entries
    ]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def _render_comparators(results_view: dict, metric_name: str) -> None:
    """The comparator exposures next to the CGI, on the same held-out rows."""
    comparators = results_view.get("comparators") or {}
    if not comparators:
        return
    st.divider()
    st.markdown("**CGI vs comparator exposures**")
    st.caption(
        f"Each comparator is an existing exposure column, never tuned, scored in "
        f"{metric_name} on the composite's own held-out entities with the same "
        "covariates. The paired difference is positive when the composite scores "
        "higher; its Holm correction runs over the primary comparators only, and "
        "the others are descriptive. β is the covariate-adjusted slope in SD units."
    )
    st.dataframe(pd.DataFrame(_comparator_rows(results_view)), width="stretch")
    failed = [n for n, c in comparators.items() if c.get("status") != "ok"]
    if failed:
        st.caption(
            "Not scored: " + ", ".join(f"`{n}`" for n in failed) + " (see the job log)."
        )
    flagged = [
        n
        for n, c in comparators.items()
        if (c.get("negative_controls") or {}).get("nonspecific")
    ]
    if flagged:
        st.caption(
            ":orange[Non-specific on a negative control:] "
            + ", ".join(f"`{n}`" for n in flagged)
            + " — the control's association cannot be told apart from the target's."
        )


def _render_specificity_contrast(results_view: dict) -> None:
    """Is the CGI more specific than each other exposure, per control."""
    rows = (results_view.get("specificity_contrast") or {}).get("rows") or []
    if not rows:
        return
    st.divider()
    st.markdown("**Specificity contrast**")
    st.caption(
        "Per negative control, on the held-out entities where the target, the "
        "control and both exposures are observed: D = |β target| − |β control| "
        "for the composite and for each other exposure, and ΔD = D(CGI) − D(e). "
        "A positive ΔD means the composite is the more specific of the two. The "
        "interval and the one-sided p (ΔD > 0) come from a paired bootstrap that "
        "refits all four slopes; Holm runs over the primary comparators per "
        "control. β are covariate-adjusted slopes in SD units."
    )
    table = [
        {
            "Exposure": _CHANNEL_DISPLAY.get(r.get("exposure"), r.get("exposure")),
            "Kind": (
                "Comparison channel"
                if r.get("kind") == "channel"
                else ("Primary comparator" if r.get("primary") else "Comparator")
            ),
            "Control": r.get("control"),
            "β target (CGI)": _fmt(r.get("beta_target_cgi"), 4),
            "β control (CGI)": _fmt(r.get("beta_control_cgi"), 4),
            "β target (e)": _fmt(r.get("beta_target_exposure"), 4),
            "β control (e)": _fmt(r.get("beta_control_exposure"), 4),
            "D (CGI)": _fmt(r.get("d_cgi"), 4),
            "D (e)": _fmt(r.get("d_exposure"), 4),
            "ΔD": _fmt(r.get("delta_d"), 4),
            "95 % CI": f"[{_fmt(r.get('ci_low'), 4)}, {_fmt(r.get('ci_high'), 4)}]",
            "p": _fmt(r.get("p_value"), 4),
            "Holm p": _fmt(r.get("p_value_holm"), 4),
            "n": r.get("n"),
            **_spatial_cell(r),
        }
        for r in rows
    ]
    st.dataframe(pd.DataFrame(table), width="stretch", hide_index=True)
    if any(r.get("spatial_adjustment") for r in rows):
        st.caption(
            "Spatially adjusted: every slope also controls for a coordinate "
            "basis, each exposure's own when the exposure model picks the df "
            "and each outcome's own when the outcome model does; the column "
            "gives the df of the two smooths in play."
        )


def _render_raw_effects(results_view: dict) -> None:
    """Held-out slopes in the outcome's units per IQR and per p5–p95 range."""
    from geofuse.jobs.outer_splits import raw_rows

    raw = results_view.get("raw_effects") or {}
    exposures = raw.get("exposures") or {}
    if not exposures:
        return
    st.divider()
    st.markdown("**Raw-unit effect sizes**")
    st.caption(
        "On the held-out entities of the first split: the covariate-adjusted "
        "change in the outcome, in its own units, per interquartile range and "
        "per 5th–95th percentile range of each exposure, both set on the "
        "train+val entities (or the fixed increment the job gives). Same "
        "covariates and smooth as the per-SD slopes."
    )
    labels = {
        "held_out_per_iqr": "Target, per IQR",
        "held_out_per_p5_p95": "Target, per p5–p95",
        "exposure_per_iqr": "Target, per IQR",
        "exposure_per_p5_p95": "Target, per p5–p95",
        "exposure_negative_control_per_iqr": "Control, per IQR",
        "exposure_negative_control_per_p5_p95": "Control, per p5–p95",
        "held_out_per_sd0": "Target, per SD0",
        "exposure_per_sd0": "Target, per SD0",
        "exposure_negative_control_per_sd0": "Control, per SD0",
    }
    table = [
        {
            "Exposure": _CHANNEL_DISPLAY.get(r["exposure"], r["exposure"]),
            "Contrast": labels.get(r["quantity"], r["quantity"]),
            "Control": r.get("control") or "—",
            "Per": _fmt(r.get("scale"), 4),
            "Change": _fmt(r.get("estimate"), 4),
            "95 % CI": f"[{_fmt(r.get('ci_low'), 4)}, {_fmt(r.get('ci_high'), 4)}]",
            "p": _fmt(r.get("p_value"), 4),
            "n": r.get("n"),
        }
        for r in raw_rows(raw)
    ]
    st.dataframe(pd.DataFrame(table), width="stretch", hide_index=True)
    if any(r["quantity"].endswith("_per_sd0") for r in raw_rows(raw)):
        st.caption(
            "SD0 is the exposure's held-out SD after the covariates only, so a "
            "change per SD0 keeps one unit at every pattern scale and "
            "unadjusted; its p-value is the per-SD slope's."
        )
    layers = raw.get("layers") or {}
    cgi = (exposures.get("cgi") or {}).get("distribution") or {}
    if layers and _num(cgi.get("iqr")) is not None:
        st.caption(
            f"The composite's IQR is {_fmt(cgi.get('iqr'), 4)}; at the cell it "
            "reads, each layer's IQR is "
            + ", ".join(
                f"{_CHANNEL_DISPLAY.get(ch, ch)} {_fmt(d.get('iqr'), 4)}"
                for ch, d in layers.items()
            )
            + " (train+val entities)."
        )


def _render_collinearity_report(results_view: dict) -> None:
    """Show the iterative-VIF channel reduction report, if one was produced.

    Reads ``results_view["collinearity_report"]`` and renders:
    * Pairwise Pearson r between channels (3×3 matrix as a heatmap-styled table)
    * VIF before / after each reduction step
    * Channels below vs above the threshold
    """
    report = results_view.get("collinearity_report") or None
    if not report:
        return
    try:
        import pandas as _pd
    except Exception:
        return

    st.divider()
    st.markdown("**Channel collinearity check (iterative VIF)**")

    channels = report.get("channels_in") or ["veg", "terrain", "ndvi"]
    initial = report.get("initial_vifs") or []
    final = report.get("final_vifs") or []
    kept = report.get("kept") or []
    dropped = report.get("dropped") or []
    threshold = float(report.get("vif_threshold", 10.0))
    n_sample = int(report.get("sample_size", 0))

    summary_cols = st.columns(3)
    with summary_cols[0]:
        st.metric("VIF threshold", f"{threshold:.1f}")
    with summary_cols[1]:
        st.metric("Pixels sampled", f"{n_sample:,}")
    with summary_cols[2]:
        st.metric(
            "Channels below threshold",
            f"{len(kept)}/{len(channels)}",
            delta=(f"above: {', '.join(dropped)}" if dropped else "all below"),
            delta_color="off",
        )

    # Pairwise Pearson r heatmap.
    pearson = report.get("pearson_matrix") or []
    if pearson and len(pearson) == len(channels):
        st.markdown("**Pairwise Pearson r**")
        df_pearson = _pd.DataFrame(pearson, index=channels, columns=channels).round(3)
        st.dataframe(df_pearson, width="stretch")
        st.caption(
            "Pairwise correlation on the sampled CGI grid pixels. "
            "|r| > 0.85 is a common collinearity threshold; "
            "|r| > 0.95 is near-perfect redundancy."
        )

    # VIFs before / after, side by side.
    st.markdown("**VIF: before vs after reduction**")
    rows: list[dict] = []
    final_by_name = {kept[i]: final[i] for i in range(len(kept))} if final else {}
    for ch, vif_in in zip(channels, initial, strict=False):
        rows.append(
            {
                "Channel": ch,
                "Initial VIF": (
                    round(float(vif_in), 3) if vif_in is not None else float("nan")
                ),
                "Status": "above threshold" if ch in dropped else "below threshold",
                "Final VIF": (
                    round(float(final_by_name[ch]), 3) if ch in final_by_name else "—"
                ),
            }
        )
    st.dataframe(_pd.DataFrame(rows), width="stretch")

    # Per-iteration reduction history (only when a channel was above).
    iterations = report.get("iterations") or []
    if iterations:
        with st.expander(
            f"Reduction history ({len(iterations)} iteration(s))", expanded=False
        ):
            for i, it in enumerate(iterations, start=1):
                st.write(f"**Iteration {i}** — removed `{it.get('removed', '?')}`")
                before = it.get("vifs_before") or []
                after = it.get("vifs_after") or []
                st.caption(
                    f"VIFs before: {[round(float(v), 2) for v in before]} → "
                    f"after: {[round(float(v), 2) for v in after]}"
                )


_TERM_COLUMN_CONFIG = {
    "coef": st.column_config.NumberColumn("coef", format="%.4f"),
    "std_err": st.column_config.NumberColumn("SE", format="%.4f"),
    "t_stat": st.column_config.NumberColumn("t", format="%.2f"),
    "partial_r2": st.column_config.NumberColumn("partial R²", format="%.4f"),
    "mde": st.column_config.NumberColumn("MDE", format="%.4f"),
}

_HELD_OUT_NOTE = (
    "Coefficients use every row; SE, t, p and the minimum detectable effect "
    "(MDE, 2.8 held-out SEs) come from the {n} held-out rows, which took no "
    "part in choosing the composite."
)

_DECLINE_TERM_LABELS = {
    "overall": "Greenspace × time (overall)",
    "between": "Average exposure × time (between-person)",
    "within": "Exposure change × time (within-person)",
}


def _render_decline_terms(results_view: dict) -> None:
    """Longitudinal exposure–decline terms: does greenspace track the outcome's
    rate of change (overall, and the average / change decomposition)."""
    dt = results_view.get("decline_terms")
    if not dt or not dt.get("terms"):
        return

    st.divider()
    st.markdown("**Greenspace and rate of change over time**")
    st.caption(
        "Greenspace × time slopes on the winning composite. A term ≠ 0 means "
        "greenspace tracks how fast the outcome changes; the sign follows the "
        "outcome's scale. Between-person = higher *average* exposure; "
        "within-person = *increasing* exposure over time."
    )
    rows = []
    for term in dt["terms"]:
        rows.append(
            {
                "term": _DECLINE_TERM_LABELS.get(term["key"], term["key"]),
                "coef": term.get("coef"),
                "std_err": term.get("std_err"),
                "t_stat": term.get("t_stat"),
                "p": term.get("p_display"),
                "mde": term.get("mde"),
                "direction": term.get("direction"),
            }
        )
    st.dataframe(
        pd.DataFrame(rows),
        width="stretch",
        hide_index=True,
        column_config=_TERM_COLUMN_CONFIG,
    )
    st.caption(_HELD_OUT_NOTE.format(n=dt.get("inference_n") or "—"))
    if dt.get("within_estimable") is False:
        st.caption(
            "_Within-person term not estimable — the greenspace exposure does "
            "not vary over time (use per-wave greenery files to enable it)._"
        )
    _render_period_confounding(dt)


def _render_period_confounding(dt: dict) -> None:
    """Whether the greenspace × time terms are measuring exposure or vintage.

    Per-wave greenery layers change between waves for reasons that have nothing
    to do with anyone's neighbourhood — a different satellite, a different
    compositing window. That drift tracks calendar time, so it lands on a
    greenspace × time slope. The placebo replaces the exposure with its per-wave
    mean, keeping the period structure and discarding every spatial difference:
    a real effect collapses, an artefact survives.
    """
    diag = dt.get("period_diagnostic") or {}
    placebo = dt.get("placebo_terms") or []
    r = diag.get("within_time_corr")
    if r is None and not placebo:
        return

    with st.expander(
        "Is this exposure, or exposure vintage?", expanded=bool(diag.get("confounded"))
    ):
        if r is not None:
            st.metric(
                "Within-person corr(exposure change, time)",
                f"{float(r):+.3f}",
                help=(
                    "Near zero means exposure change is unrelated to when a "
                    "person was measured. Far from zero means the exposure is "
                    "largely a function of measurement timing, and the "
                    "greenspace × time terms cannot separate the two."
                ),
            )
        if diag.get("confounded"):
            st.warning(
                "The within-person exposure change is largely explained by "
                "**when** each person was measured, not by where they live. "
                "Treat the within-person term as uninterpretable unless the "
                "per-wave layers are harmonised to a common sensor and season."
            )
        if placebo:
            st.markdown("**Placebo — exposure replaced by its per-wave mean**")
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "term": _DECLINE_TERM_LABELS.get(x["key"], x["key"]),
                            "coef": x.get("coef"),
                            "t_stat": x.get("t_stat"),
                            "p": x.get("p_display"),
                        }
                        for x in placebo
                    ]
                ),
                width="stretch",
                hide_index=True,
                column_config=_TERM_COLUMN_CONFIG,
            )
            st.caption(
                "This exposure carries no spatial information at all. Any term "
                "here that matches the real one above is measuring the wave, "
                "not the neighbourhood."
            )
        per_wave = diag.get("per_wave_mean_exposure") or {}
        if per_wave:
            st.caption(
                "Mean composite by wave: "
                + " · ".join(f"{k}: {v:.3f}" for k, v in per_wave.items())
            )


# Trend line drawn over each categorical's levels. Green/red/grey carry the
# bars' direction, so the line takes a hue none of them use and stays legible
# against all three in either theme.
_TREND_COLOR = "#0b84f3"
# A cubic through four points passes exactly through them, which draws a
# confident curve that is really just the data replotted. Below this many
# levels the degree is dropped to keep the line a summary rather than a copy.
_TREND_MIN_LEVELS = 4


def _split_term(term: str) -> tuple[str, str | None]:
    """``SDC_MRTL=3.0`` -> ``("SDC_MRTL", "3.0")``; a numeric term -> ``(term, None)``."""
    name, sep, level = str(term).partition("=")
    return (name, level) if sep else (str(term), None)


def _level_sort_key(level: str):
    """Order levels by their value, numerically when they parse as numbers.

    Category codes arrive as ``2.0 … 13.0``; numeric order keeps ``2.0`` ahead
    of ``10.0`` so a trend across the codes reads left to right.
    """
    try:
        return (0, float(level), "")
    except (TypeError, ValueError):
        return (1, 0.0, str(level))


def _covariate_term_order(df) -> list[str]:
    """Numeric covariates first, then each categorical's levels in value order.

    Groups are ranked by the largest partial R² they contain, so the covariate
    that explains the most sits leftmost, but a categorical's own levels stay in
    their natural order inside the group rather than being ranked against each
    other.
    """
    numeric, groups = [], {}
    for _, row in df.iterrows():
        term = str(row["covariate"])
        name, level = _split_term(term)
        if level is None:
            numeric.append((float(row.get("partial_r2") or 0.0), term))
        else:
            groups.setdefault(name, []).append(
                (level, term, float(row.get("partial_r2") or 0.0))
            )
    numeric.sort(key=lambda t: -t[0])
    ranked = sorted(groups.items(), key=lambda kv: -max(x[2] for x in kv[1]))
    order = [t for _, t in numeric]
    for _name, members in ranked:
        order += [
            t for _lv, t, _p in sorted(members, key=lambda m: _level_sort_key(m[0]))
        ]
    return order


def _trend_points(members: list[tuple[str, float]]):
    """Cubic through one categorical's levels, or ``None`` if it cannot be fitted.

    Returns ``(labels, fitted_values, degree)``. The x used for the fit is the
    level's own value where the levels are numeric codes, so unequal spacing is
    respected; otherwise it falls back to position.
    """
    if len(members) < 3:
        return None
    ordered = sorted(members, key=lambda m: _level_sort_key(m[0]))
    labels = [lv for lv, _ in ordered]
    ys = np.asarray([c for _, c in ordered], dtype=float)
    try:
        xs = np.asarray([float(lv) for lv in labels], dtype=float)
    except (TypeError, ValueError):
        xs = np.arange(len(labels), dtype=float)
    if not np.isfinite(ys).all() or len(np.unique(xs)) < 3:
        return None
    degree = 3 if len(ordered) > _TREND_MIN_LEVELS else min(2, len(ordered) - 1)
    try:
        fitted = np.polyval(np.polyfit(xs, ys, degree), xs)
    except Exception:
        return None
    return labels, fitted, degree


def _render_covariate_impact(results_view: dict, metric_name: str) -> None:
    """Show per-covariate effect direction + importance + lift over CGI-only."""
    impact = results_view.get("covariate_impact")
    if not impact:
        return

    st.divider()
    is_mixedlm = impact.get("model") == "mixedlm"
    st.markdown("**Covariate impact (CGI study)**")
    if is_mixedlm:
        st.caption(
            "Two mixed-effects models fit on the full dataset using the "
            "discovered params: **Full** = "
            "`target ~ CGI + covariates [+ time] + (RE | entity)`, **CGI-only** = "
            "`target ~ CGI [+ time] + (RE | entity)`. Standard errors and Wald "
            "p-values come from the mixed model, so they account for the "
            "within-entity correlation of the repeated measures. R² is the "
            "Nakagawa marginal R² (fixed-effects variance share); partial R² is "
            "the drop when a covariate is removed from Full."
        )
    else:
        st.caption(
            "Two OLS models fit on the full dataset using the discovered "
            "params: **Full** = `target ~ CGI + covariates`, **CGI-only** = "
            "`target ~ CGI`. Coefficients show each covariate's effect direction "
            "and magnitude in the full model; partial R² is the variance only "
            "that covariate explains (drop in R² when it's removed from Full)."
        )
    if impact.get("spatial_adjustment") == "not applied":
        st.caption(
            "Spatial smooth not applied: this table, `exposure_response.csv` and "
            "`moderation.csv` control for the covariates only."
        )

    _r2_label = "Marginal R²" if is_mixedlm else "R²"
    summary_cols = st.columns(3)
    with summary_cols[0]:
        st.metric(f"Full model {_r2_label}", f"{impact.get('r2_full', 0):.4f}")
    with summary_cols[1]:
        st.metric(f"CGI-only {_r2_label}", f"{impact.get('r2_cgi_only', 0):.4f}")
    with summary_cols[2]:
        st.metric(
            "Lift from covariates",
            f"{impact.get('r2_lift_from_covariates', 0):.4f}",
        )
    st.caption(
        f"Sample size: n = {impact.get('n', 0)} · CGI coefficient = "
        f"{_fmt(impact.get('cgi_coef'), 4)} "
        f"(held-out SE = {_fmt(impact.get('cgi_std_err'), 4)})"
    )

    rows = impact.get("per_covariate") or []
    if not rows:
        return

    df = pd.DataFrame(rows)
    if "p_display" not in df.columns:
        df["p_display"] = df["pvalue"].map(_mes.format_pvalue)
    df = df.rename(columns={"p_display": "p"})
    if "mde" not in df.columns:
        df["mde"] = None
    shown = ["covariate", "direction", "coef", "std_err", "t_stat", "p", "mde"]
    df = df[shown + ["partial_r2"]]
    df = df.sort_values("partial_r2", ascending=False).reset_index(drop=True)
    st.dataframe(
        df, width="stretch", hide_index=True, column_config=_TERM_COLUMN_CONFIG
    )
    st.caption(_HELD_OUT_NOTE.format(n=impact.get("inference_n") or "—"))

    try:
        import plotly.express as _px

        order = _covariate_term_order(df)
        bar_df = df.copy()
        fig = _px.bar(
            bar_df,
            x="covariate",
            y="coef",
            color="direction",
            color_discrete_map={
                "positive": "#2ca02c",
                "negative": "#d62728",
                "—": "#7f7f7f",
            },
            category_orders={"covariate": order},
            title="Covariate coefficients (full model)",
        )

        # One cubic per categorical, over that variable's levels in value order.
        coef_of = dict(
            zip(df["covariate"].astype(str), df["coef"].astype(float), strict=True)
        )
        grouped: dict[str, list[tuple[str, float]]] = {}
        for term in order:
            name, level = _split_term(term)
            if level is not None:
                grouped.setdefault(name, []).append((level, coef_of[term]))
        fitted_any = []
        for name, members in grouped.items():
            trend = _trend_points(members)
            if trend is None:
                continue
            labels, values, degree = trend
            fig.add_scatter(
                x=[f"{name}={lv}" for lv in labels],
                y=list(values),
                mode="lines+markers",
                name=f"{name} trend (deg {degree})",
                line={"color": _TREND_COLOR, "width": 2.5},
                marker={"color": _TREND_COLOR, "size": 6, "symbol": "diamond"},
                hovertemplate=f"{name} fitted: %{{y:.4f}}<extra></extra>",
            )
            fitted_any.append(f"{name} (deg {degree}, {len(labels)} levels)")
        fig.update_layout(
            margin={"l": 60, "r": 20, "t": 60, "b": 120},
            xaxis={"categoryorder": "array", "categoryarray": order},
        )
        st.plotly_chart(fig, width="stretch")
        cap = (
            "Numeric covariates first (largest partial R² leftmost), then each "
            "categorical's levels in value order so a gradient across levels is "
            "visible as a shape rather than scattered across the axis."
        )
        if fitted_any:
            cap += (
                " The blue curve is a least-squares polynomial through one "
                "variable's level coefficients: " + "; ".join(fitted_any) + ". "
                "It is descriptive only — it presumes the level codes are "
                "ordered and equally meaningful, which holds for a wave or an "
                "ordinal band but not for unordered categories like cultural "
                "origin, where it should be read as a visual aid and nothing "
                "more."
            )
        cap += (
            " Each categorical is drop-first coded, so its reference level has "
            "a coefficient of exactly 0 by construction and is not drawn; every "
            "bar in a group is a contrast against that missing level."
        )
        st.caption(cap)
    except Exception:
        pass


# Longest edge of a decimated preview read. The figure is 4.5 in at 140 dpi, so
# ~630 px on screen; anything beyond this is discarded by the renderer anyway.
_MAP_PREVIEW_MAX_EDGE = 2000
# Above this cell count even a decimated read walks too many blocks to be worth
# blocking the page for.
_MAP_PREVIEW_CELL_LIMIT = 4_000_000_000


def _render_composite_map_viewer(results_view: dict, engine) -> None:
    """Render the target outcome + selected study composite TIFFs together.

    The user picks which composite GeoTIFFs to display alongside the
    target outcome (drawn from the loaded polygon / point file). All
    composite subplots share a single colorbar fixed at [0, 1]; the
    target gets its own colorbar because its units differ. The figure
    is rendered at 300 dpi and laid out so the subplot count fills a
    near-square grid with minimal wasted space.
    """
    artifacts_dir = results_view.get("artifacts_dir")
    if not artifacts_dir or not os.path.isdir(artifacts_dir):
        return

    # Discover composite TIFFs in the job folder: CGI + each standalone.
    composite_options: list[tuple[str, str]] = []
    cgi_path = os.path.join(artifacts_dir, "composite_greenery.tif")
    if os.path.isfile(cgi_path):
        composite_options.append(("CGI (combined)", cgi_path))
    for ch in _ALL_STANDALONE_CHANNELS:
        path = os.path.join(artifacts_dir, f"composite_greenery_{ch}.tif")
        if os.path.isfile(path):
            composite_options.append(
                (f"{_CHANNEL_DISPLAY.get(ch, ch)} (standalone)", path)
            )

    if not composite_options:
        return

    st.divider()
    st.markdown("**Composite map viewer**")
    st.caption(
        "Pick one or more composite GeoTIFFs to display next to the "
        "target outcome. All composite subplots share the [0, 1] colorbar."
    )

    label_to_path = dict(composite_options)
    _labels = [label for label, _ in composite_options]
    _default("fusion_map_picks", [_labels[0]], _labels, multi=True)
    picks = st.multiselect(
        "Studies to plot",
        options=_labels,
        key="fusion_map_picks",
    )

    if not picks:
        return

    try:
        import rasterio
    except Exception:
        st.warning("rasterio not available; cannot render maps.")
        return

    # Read each composite TIFF + the target geometries once, decimated. A
    # catchment grid over distant clusters can be gigapixel-sized and almost
    # entirely nodata; a full-resolution read would exhaust memory for a preview
    # that is only a few hundred pixels wide on screen.
    composites: list[tuple[str, np.ndarray, Any, Any]] = []
    common_crs = None
    for label in picks:
        path = label_to_path[label]
        try:
            with rasterio.open(path) as src:
                if src.width * src.height > _MAP_PREVIEW_CELL_LIMIT:
                    st.info(
                        f"**{label}** is {src.width:,} × {src.height:,} cells — "
                        "too large to preview here. Download it below and open "
                        "it in QGIS."
                    )
                    continue
                scale = max(
                    1.0,
                    max(src.width, src.height) / _MAP_PREVIEW_MAX_EDGE,
                )
                out_h = max(1, int(src.height / scale))
                out_w = max(1, int(src.width / scale))
                arr = src.read(
                    1,
                    masked=True,
                    out_shape=(out_h, out_w),
                    resampling=rasterio.enums.Resampling.average,
                )
                # The transform has to describe the decimated grid, not the
                # native one, or the extent is wrong.
                composites.append(
                    (
                        label,
                        arr,
                        src.transform * src.transform.scale(scale, scale),
                        src.crs,
                    )
                )
                if common_crs is None:
                    common_crs = src.crs
        except Exception as exc:
            st.warning(f"Could not read {label}: {exc}")

    if not composites:
        return

    target_gdf = None
    target_feature = results_view.get("target_feature")
    try:
        if engine is not None and engine.target_polygons_gdf is not None:
            target_gdf = engine.target_polygons_gdf.copy()
        elif engine is not None and engine.target_gdf is not None:
            target_gdf = engine.target_gdf.copy()
        if target_gdf is not None and common_crs is not None:
            target_gdf = target_gdf.to_crs(common_crs)
    except Exception as exc:
        st.warning(f"Could not reproject target: {exc}")
        target_gdf = None

    # Figure layout: target + N composites packed into a near-square grid
    # that minimises wasted slots.
    total = len(composites) + (1 if target_gdf is not None else 0)
    import math as _math

    ncols = max(1, int(_math.ceil(_math.sqrt(total))))
    nrows = max(1, int(_math.ceil(total / ncols)))

    # Screen dpi — the composite viewer is an on-screen preview, not an export,
    # so a high-dpi canvas is rebuilt on every results rerun (study switch /
    # map pick) for no visible gain and steady memory growth.
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(4.5 * ncols, 4.5 * nrows),
        dpi=140,
        constrained_layout=True,
    )
    flat_axes = np.atleast_1d(axes).ravel().tolist()

    panel_idx = 0
    # ── Target panel ────────────────────────────────────────────
    if target_gdf is not None and target_feature is not None:
        ax = flat_axes[panel_idx]
        panel_idx += 1
        try:
            if target_feature in target_gdf.columns:
                vals = (
                    target_gdf[target_feature]
                    .astype(float)
                    .replace([np.inf, -np.inf], np.nan)
                )
                target_gdf.plot(
                    column=vals,
                    ax=ax,
                    cmap="RdYlGn",
                    legend=True,
                    legend_kwds={"shrink": 0.7},
                    missing_kwds={"color": "#cccccc"},
                )
                ax.set_title(f"Target: {target_feature}", fontsize=10)
            else:
                target_gdf.boundary.plot(ax=ax, color="black", linewidth=0.5)
                ax.set_title("Target geometry", fontsize=10)
        except Exception as exc:
            ax.text(0.5, 0.5, f"Target render failed:\n{exc}", ha="center", va="center")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal")

    # ── Composite panels (shared colorbar at [0, 1]) ────────────
    last_im = None
    for label, arr, transform, _crs in composites:
        ax = flat_axes[panel_idx]
        panel_idx += 1
        try:
            data = np.ma.masked_invalid(arr)
            height, width = data.shape
            from rasterio.transform import array_bounds as _ab

            left, bottom, right, top = _ab(height, width, transform)
            last_im = ax.imshow(
                data,
                cmap="RdYlGn",
                vmin=0.0,
                vmax=1.0,
                extent=(left, right, bottom, top),
                origin="upper",
                interpolation="nearest",
            )
            if target_gdf is not None:
                try:
                    target_gdf.boundary.plot(ax=ax, color="black", linewidth=0.3)
                except Exception:
                    pass
        except Exception as exc:
            ax.text(0.5, 0.5, f"Render failed:\n{exc}", ha="center", va="center")
        ax.set_title(label, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal")

    # Hide unused axes (when total < ncols*nrows).
    for ax in flat_axes[panel_idx:]:
        ax.set_visible(False)

    # One shared colorbar for every composite panel.
    if last_im is not None:
        composite_axes = flat_axes[(1 if target_gdf is not None else 0) : panel_idx]
        if composite_axes:
            cbar = fig.colorbar(
                last_im,
                ax=composite_axes,
                shrink=0.7,
                fraction=0.04,
                pad=0.02,
            )
            cbar.set_label("Composite (0–1)")

    st.pyplot(fig, width="stretch")
    plt.close(fig)


def _direction_badge(direction: object) -> str:
    """Human label for a ``+1`` / ``-1`` greenery↔outcome direction sign."""
    if direction is None:
        return "—"
    try:
        return "↑ positive" if int(direction) > 0 else "↓ negative"
    except (TypeError, ValueError):
        return "—"


def _weight_key_label(key: str) -> str:
    """Display name of a formula weight: a channel, or a geometric-mean term."""
    if key.endswith("_weight"):
        ch = key.removesuffix("_weight")
        return _CHANNEL_DISPLAY.get(ch, ch.upper())
    tokens = [{"ter": "terrain"}.get(t, t) for t in key.removeprefix("w_").split("_")]
    return " × ".join(_CHANNEL_DISPLAY.get(t, t.upper()) for t in tokens)


def _channel_stat(params: dict, channel: str) -> tuple:
    """``(stat, percentile)`` a channel was aggregated with.

    Each channel records its own; runs recorded before that hold one shared
    street-view statistic.
    """
    shared = "ndvi" if channel == "ndvi" else "streetview"
    stat = params.get(f"{channel}_stat", params.get(f"{shared}_stat"))
    pct = params.get(f"{channel}_percentile", params.get(f"{shared}_percentile"))
    return stat, pct


def _agg_label(stat: str | None, percentile: int | float | None) -> str:
    """Pretty aggregator label (Mean / Median / Nth percentile)."""
    if stat == "mean":
        return "Mean"
    if stat == "median":
        return "Median"
    if stat == "percentile":
        try:
            p = int(round(float(percentile)))
        except (TypeError, ValueError):
            return "Percentile"
        suffix = "th"
        if p % 100 not in (11, 12, 13):
            suffix = {1: "st", 2: "nd", 3: "rd"}.get(p % 10, "th")
        return f"{p}{suffix} percentile"
    return "—"


def _render_distance_decay(summary: dict, _pd, _label) -> None:
    """R50 / R90 and the implied radial weight, the distances of influence.

    Every rung is a statistic over the whole disc, so any blend of rungs puts
    the most weight on the entity itself and less with distance. The kernel
    peak above is where the blend sits in buffer space; these are where its
    influence sits on the ground.
    """
    r50 = summary.get("r50_mean")
    if not r50:
        return
    r90 = summary.get("r90_mean") or [None] * len(r50)

    def ci(key, i):
        lo = (summary.get(f"{key}_ci_low") or [None] * len(r50))[i]
        hi = (summary.get(f"{key}_ci_high") or [None] * len(r50))[i]
        return f"[{_fmt(lo, 0)}, {_fmt(hi, 0)}]"

    st.dataframe(
        _pd.DataFrame(
            [
                {
                    "Channel": _label(i),
                    "R50 (m)": _fmt(v, 0),
                    "R50 95% CrI": ci("r50", i),
                    "R90 (m)": _fmt(r90[i], 0),
                    "R90 95% CrI": ci("r90", i),
                }
                for i, v in enumerate(r50)
            ]
        ),
        width="stretch",
        hide_index=True,
    )
    curve = summary.get("implied_weight_curve") or {}
    dist, weights = curve.get("distance_m") or [], curve.get("weight") or []
    if dist and weights:
        long = _pd.DataFrame(
            [
                {"Distance (m)": float(d), "Channel": _label(ci_), "Weight": float(w)}
                for ci_, row in enumerate(weights)
                for d, w in zip(dist, row, strict=False)
            ]
        )
        try:
            import plotly.express as _px

            fig = _px.line(long, x="Distance (m)", y="Weight", color="Channel")
            fig.update_layout(
                height=260,
                margin={"l": 50, "r": 20, "t": 30, "b": 50},
                yaxis_title="Implied weight (1 at the entity)",
            )
            st.plotly_chart(fig, width="stretch")
        except Exception:
            st.line_chart(
                long.pivot(index="Distance (m)", columns="Channel", values="Weight"),
                height=220,
            )
    basis = summary.get("distance_basis") or "mean-equivalent (approximate)"
    scale = summary.get("distance_scale") or "standardised"
    st.caption(
        "**R50 / R90** are the distances holding half and 90 % of the implied "
        "radial weight. A blend of whole-disc buffers always weights the "
        "entity most and decays outward, so these - not the kernel peak - are "
        "the distances of influence; all mass on one 600 m rung gives an R50 "
        f"of 424 m. Basis: {basis}, on the {scale} exposure scale, assuming "
        "uniform density inside each buffer."
    )


def _render_fitted_grid(summary: dict, _pd, _label) -> None:
    """The spatial scale and the aggregator, as the posterior estimated them.

    These are parameters of the same model as the weights rather than choices
    made before it ran, so each is shown against the prior it was drawn from.
    A posterior as wide as its prior is not an estimate — it is the model
    reporting that the data was silent — and without the prior beside it there
    is no way to tell the two apart from the number alone.
    """
    profile = summary.get("radius_profile")
    aggregator = summary.get("aggregator_mean")
    if not profile and not aggregator:
        return

    st.markdown("**Fitted spatial scale and aggregator**")
    st.caption(
        "Radius and aggregator are sampled with the weights, not picked before "
        "the sampler runs, so the credible interval on beta above already "
        "carries their uncertainty - there is no separate correction owed for "
        "having searched them."
    )

    peak = summary.get("peak_radius_mean")
    if peak:
        prior = summary.get("peak_radius_prior_ci") or [None, None]
        lo = summary.get("peak_radius_ci_low") or [None] * len(peak)
        hi = summary.get("peak_radius_ci_high") or [None] * len(peak)
        ratios = summary.get("peak_radius_width_ratio") or []
        st.dataframe(
            _pd.DataFrame(
                [
                    {
                        "Channel": _label(i),
                        "Kernel peak, buffer space (m)": _fmt(v, 0),
                        "95% CrI": f"[{_fmt(lo[i], 0)}, {_fmt(hi[i], 0)}]",
                        "Prior CrI": f"[{_fmt(prior[0], 0)}, {_fmt(prior[1], 0)}]",
                        "vs prior": _fmt(ratios[i], 2) if i < len(ratios) else "-",
                    }
                    for i, v in enumerate(peak)
                ]
            ),
            width="stretch",
            hide_index=True,
        )
        prior_mode = summary.get("radius_prior", "rungs")
        spacing = summary.get("ladder_spacing") or {}
        st.caption(
            f"Radius prior: {_RADIUS_PRIOR_LABELS.get(prior_mode, prior_mode)}."
            + (
                " Its interval comes from the listed rungs, so it moves with "
                "the ladder's spacing."
                if prior_mode == "rungs"
                else " Its interval covers the range the rungs span, whatever "
                "their spacing."
            )
            + (
                " Ladders: " + ", ".join(f"{ch} {d}" for ch, d in spacing.items()) + "."
                if spacing
                else ""
            )
        )
        # A channel whose scale is genuinely learned lands near 0.1; one the
        # data is silent about lands near 0.8, not at 1.0, because the kernel
        # is normalised over a finite ladder and cannot wander the whole prior.
        # The threshold sits in the gap between those, not next to 1.0.
        unlearned = [
            _label(i)
            for i, r in enumerate(ratios)
            if _num(r) is not None and float(r) > 0.5
        ]
        if unlearned:
            st.warning(
                "The scale posterior keeps most of its prior width for: "
                + ", ".join(unlearned)
                + ". The data did not identify a distance for those channels - "
                "do not report a radius for them as a finding. The weights and "
                "the effect are still valid; only the scale is unlearned."
            )

    radii = summary.get("radii") or []
    if profile and radii:
        # Bars follow ladder order, not label text. Each channel's profile sums
        # to 1 on its own, so channels sit side by side rather than stacked.
        order = [f"{int(r)} m" for r in radii]
        long = _pd.DataFrame(
            [
                {"Radius": order[ri], "Channel": _label(ci), "Weight": float(w)}
                for ci, row in enumerate(profile)
                for ri, w in enumerate(row)
                if ri < len(order)
            ]
        )
        try:
            import plotly.express as _px

            fig = _px.bar(
                long,
                x="Radius",
                y="Weight",
                color="Channel",
                barmode="group",
                category_orders={"Radius": order},
            )
            fig.update_layout(
                height=280,
                margin={"l": 50, "r": 20, "t": 30, "b": 50},
                yaxis_title="Posterior weight",
                xaxis={"categoryorder": "array", "categoryarray": order},
            )
            st.plotly_chart(fig, width="stretch")
        except Exception:
            st.bar_chart(
                long.pivot(index="Radius", columns="Channel", values="Weight").reindex(
                    order
                ),
                height=220,
                stack=False,
            )
        st.caption(
            "Posterior weight on each rung of the ladder. The kernel is placed "
            "in log-radius with a sampled location and width, so it can rise "
            "and then fall; monotone decay is the special case where the peak "
            "sits at or below the smallest rung, so nothing is lost by allowing "
            "the hump. Mass piled against either end means the effect may peak "
            "outside the searched range - widen the buffer ladder and re-run."
        )

    _render_distance_decay(summary, _pd, _label)

    if aggregator:
        stats = summary.get("stats") or []
        a_lo = summary.get("aggregator_ci_low") or []
        a_hi = summary.get("aggregator_ci_high") or []
        rows = []
        for ci, blend in enumerate(aggregator):
            row = {"Channel": _label(ci)}
            for si, v in enumerate(blend):
                name = stats[si] if si < len(stats) else f"s{si}"
                cell = round(float(v), 3)
                if ci < len(a_lo) and si < len(a_lo[ci]):
                    cell = (
                        f"{float(v):.3f} [{a_lo[ci][si]:.2f}, " f"{a_hi[ci][si]:.2f}]"
                    )
                row[name] = cell
            rows.append(row)
        st.dataframe(_pd.DataFrame(rows), width="stretch", hide_index=True)
        n_stats = len(stats) or 1
        uniform = _num(summary.get("aggregator_uniform")) or (1.0 / n_stats)
        informative = summary.get("aggregator_informative")
        if informative is None and a_lo and a_hi:
            # Older bundles lack the stored verdict; it is recomputed from the
            # intervals it is read from.
            informative = [
                [
                    stats[i]
                    for i in range(min(len(stats), len(lo_c)))
                    if lo_c[i] > uniform or hi_c[i] < uniform
                ]
                for lo_c, hi_c in zip(a_lo, a_hi, strict=False)
            ]
        informative = informative or []
        st.caption(
            f"Blend over the aggregators, not a pick. A component is a finding "
            f"when its credible interval excludes the prior mean "
            f'{uniform:.2f} - in either direction, since "certainly not '
            f'`p90`" is as much of a result as "mostly `p10`". Mass on '
            "`p10` says the least-green part of the neighbourhood is what "
            "matters; on `p90`, the best patch."
        )
        silent = [_label(ci) for ci, names in enumerate(informative) if not names]
        spoke = [
            f"{_label(ci)}: {', '.join(names)}"
            for ci, names in enumerate(informative)
            if names
        ]
        if spoke:
            st.caption("Aggregators the data separated - " + " | ".join(spoke))
        if silent:
            st.info(
                "No aggregator is distinguishable from the others for: "
                + ", ".join(silent)
                + ". Percentiles of one buffer are six summaries of a single "
                "distribution, and they only separate when its *shape* varies "
                "between people independently of its level. Where they do not, "
                "the composite falls back to the mean rather than to the "
                "largest share of a flat blend, which is a coin flip."
            )

    projected = summary.get("projected_pick")
    if projected:
        parts = " / ".join(f"{int(x[0])} m {x[1]}" for x in projected)
        st.caption(
            f"**Shipped to the composite:** {parts}. The composite/apply path "
            "carries one radius and one statistic per channel, so the blend "
            "above is projected onto its modal cell for that purpose. The "
            "effect and intervals reported here come from the blend, not from "
            "a refit at the projected cell."
        )


def _render_posterior_diagnostics(summary: dict, metric_name: str) -> None:
    """Diagnostics panel for one study's sweep + posterior.

    Reads the bundle ``fit_bayesian_index`` leaves on the winning params: what
    the sweep picked and how contested that pick was, the posterior weights
    with credible intervals, whether the discovery reproduces across reshuffled
    splits, whether the composite beats its own channels held-out, and how
    often the same procedure fires on a permuted outcome. Returns silently when
    none are present.
    """
    picked = summary.get("picked") or []
    post_channels = summary.get("channels") or []
    if not picked and not post_channels:
        return

    try:
        import pandas as _pd
    except Exception:
        st.info("pandas required for the discovery diagnostics.")
        return

    # Synergy carries a weight per channel pair as well, so the label list is
    # longer than the channel list.
    labels = summary.get("weight_labels") or post_channels

    def _label(i: int) -> str:
        return (labels[i] if i < len(labels) else f"ch{i}").upper()

    # ────────────────────────────────────────────────────────────
    # What the sweep picked
    # ────────────────────────────────────────────────────────────
    st.markdown("**Sweep**")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric(
            "Index form",
            str(summary.get("form") or "-"),
            help=(
                "The form that scored higher on held-out rows. `linear` is a "
                "weighted average of the raw channels; `synergy` adds the "
                "geometric means of the channel pairs (and of the triple)."
            ),
        )
    with c2:
        st.metric(
            "Held-out score",
            _fmt(summary.get("sweep_score"), 3),
            help=(
                "Mean |t| of the chosen form at the picked columns, on a fresh "
                "set of held-out splits rather than the ones the columns were "
                "picked on."
            ),
        )
    with c3:
        st.metric(
            "Candidates",
            f"{summary.get('n_candidates', '-')}",
            help="Radius x aggregator combinations scored, per channel.",
        )
    with c4:
        st.metric(
            "Distinct split winners",
            f"{summary.get('distinct_split_winners', '-')}",
            help=(
                "How many different candidates won at least one split. A high "
                "count means the surface is flat and the pick is one of many "
                "near-equivalent configurations, not a peak."
            ),
        )

    if picked:
        st.dataframe(
            _pd.DataFrame(
                [
                    {
                        "Channel": _label(i),
                        "Radius (m)": p[0],
                        "Aggregator": p[1],
                    }
                    for i, p in enumerate(picked)
                ]
            ),
            width="stretch",
            hide_index=True,
        )
        projected = summary.get("projected_pick")
        if projected and [list(x) for x in projected] != [list(x) for x in picked]:
            parts = " / ".join(f"{int(x[0])} m {x[1]}" for x in projected)
            st.info(
                f"This is the **sweep's** pick, and it is not what the study "
                f"was built from. The sweep ranks one cell per channel to "
                f"shortlist the functional form; the posterior then estimates "
                f"the radius and the aggregator as parameters over the whole "
                f"grid, and its projection — **{parts}** — is what the params "
                f"panel and the composite carry. The two disagreeing is "
                f"expected where the grid is flat, and is itself a sign the "
                f"cell is not well determined."
            )

    boundary = summary.get("boundary_hit") or []
    if boundary:
        st.warning(
            "Picked radius sits at the edge of the searched range for: "
            + ", ".join(str(x).upper() for x in boundary)
            + ". The optimum may lie outside the range - widen the buffer "
            "min/max and re-run before reading the radius as a finding."
        )

    one_se = summary.get("one_se_picked") or []
    if one_se and one_se != picked:
        parts = " / ".join(f"{x[0]} m {x[1]}" for x in one_se)
        st.caption(
            "Within one standard error, the most parsimonious equivalent is "
            f"{parts} - statistically indistinguishable from the pick above."
        )

    form_scores = summary.get("form_scores") or {}
    selection = _num(summary.get("sweep_selection_score"))
    if len(form_scores) > 1:
        st.caption(
            "Form scores (held-out |t|): "
            + " - ".join(f"`{k}` {float(v):.3f}" for k, v in form_scores.items())
            + ". Every form is fitted at the same picked columns and scored on "
            "the same fresh splits, so this compares the functional form alone."
            + (
                f" The grid maximum the columns were picked on was {selection:.3f}"
                " - optimistic, being the best of every candidate on those "
                "splits."
                if selection is not None
                else ""
            )
        )

    coverage = summary.get("coverage") or {}
    if coverage.get("gvi_floor_m") is not None:
        shares = coverage.get("gvi_rung_entity_share") or {}
        st.caption(
            f"GVI coverage: rungs from **{int(coverage['gvi_floor_m'])} m** were "
            f"searched, the first to give a street-view cell to at least "
            f"{float(coverage.get('min_coverage', 0)):.0%} of entities"
            + (
                " ("
                + ", ".join(f"{int(r)} m {float(v):.0%}" for r, v in shares.items())
                + ")"
                if shares
                else ""
            )
            + f". {int(coverage.get('rows_dropped', 0)):,} exposure rows and "
            f"{int(coverage.get('entities_dropped', 0)):,} entities had no data "
            "at that rung and were left out."
        )

    # ────────────────────────────────────────────────────────────
    # Posterior
    # ────────────────────────────────────────────────────────────
    weights = summary.get("weight_mean") or []
    if weights:
        st.markdown("**Posterior weights (influence shares)**")
        lo = summary.get("weight_ci_low") or [None] * len(weights)
        hi = summary.get("weight_ci_high") or [None] * len(weights)
        powers = summary.get("powers")
        ratios = summary.get("weight_width_ratio") or []
        wrows = []
        for i, w in enumerate(weights):
            row = {
                "Term": _label(i),
                "Share": round(float(w), 3),
                "95% CrI": f"[{_fmt(lo[i], 3)}, {_fmt(hi[i], 3)}]",
            }
            if i < len(ratios):
                row["vs prior"] = _fmt(ratios[i], 2)
            if powers and i < len(powers):
                row["Power"] = round(float(powers[i]), 3)
            wrows.append(row)
        st.dataframe(_pd.DataFrame(wrows), width="stretch", hide_index=True)
        prior_ci = summary.get("weight_prior_ci")
        st.caption(
            "Weights on the standardised terms, constrained to the simplex "
            "(non-negative, summing to 1), so each one reads as that term's "
            "share of the index's influence. The composite weights carry them "
            "onto raw channel units. A credible interval spanning most of "
            "[0, 1] means the data does not separate that term's contribution. "
            "**vs prior** "
            "is the credible interval's width as a share of the prior's"
            + (
                f" (prior 95% CrI [{_fmt(prior_ci[0], 3)}, " f"{_fmt(prior_ci[1], 3)}])"
                if prior_ci
                else ""
            )
            + " - near 1.00 means the data moved nothing and the weight is the "
            "prior speaking back."
        )

    _render_fitted_grid(summary, _pd, _label)

    beta = summary.get("beta_mean")
    if beta is not None:
        b1, b2, b3, b4, b5 = st.columns(5)
        with b1:
            st.metric(
                "Beta (index to outcome)",
                _fmt(beta, 4),
                help="Posterior mean effect of the composite, in z-units.",
            )
        with b2:
            st.metric(
                "95% CrI",
                f"[{_fmt(summary.get('beta_ci_low'), 3)}, "
                f"{_fmt(summary.get('beta_ci_high'), 3)}]",
                help="Excludes zero -> the direction is resolved by the data.",
            )
        with b3:
            st.metric(
                "P(direction)",
                _fmt(summary.get("p_direction"), 3),
                help=(
                    "Posterior mass on the sign of beta; 0.975 is about a "
                    "two-sided 0.05."
                ),
            )
        with b4:
            rhat = _num(summary.get("rhat_max"))
            st.metric(
                "R-hat / ESS",
                f"{_fmt(rhat, 3)} / {_fmt(summary.get('ess_min'), 0)}",
                help=(
                    "Sampler health. R-hat should be under 1.01 and ESS in the "
                    "hundreds; otherwise the intervals above are not "
                    "trustworthy - raise draws and chains."
                ),
            )
        with b5:
            st.metric(
                "Partial R²",
                _fmt(summary.get("partial_r2_mean"), 4),
                help=(
                    "Share of the covariate-adjusted outcome variance the "
                    "index explains. In greenspace and mental-health research "
                    "values near 0.001 are the published effect size, not a "
                    "defect of the fit - but they also cap how well any method "
                    "can resolve *which* channel carries the effect."
                ),
            )
        div = summary.get("divergences")
        if (rhat is not None and rhat > 1.01) or (div and int(div) > 0):
            st.warning(
                f"Sampler did not converge cleanly (R-hat {_fmt(rhat, 3)}, "
                f"{div} divergent transitions). Increase posterior draws and "
                "warmup before quoting the credible intervals."
            )

    # ────────────────────────────────────────────────────────────
    # Reproducibility
    # ────────────────────────────────────────────────────────────
    disc = summary.get("discovery") or {}
    if disc:
        st.markdown("**Does the discovery reproduce?**")
        n_res = int(disc.get("n_results") or 0)
        counts = disc.get("pick_counts") or {}
        top = next(iter(counts.items()), None)
        d1, d2, d3 = st.columns(3)
        with d1:
            st.metric(
                "Independent discoveries",
                f"{disc.get('reps', '-')} x {disc.get('shuffles', '-')}",
                help=(
                    "Replicates x reshuffled splits. Each one re-runs the whole "
                    "discovery on its own seed stream."
                ),
            )
        with d2:
            st.metric(
                "Distinct picks",
                f"{disc.get('distinct_picks', '-')}",
                help="How many different configurations were discovered.",
            )
        with d3:
            st.metric(
                "Modal pick share",
                f"{100.0 * int(top[1]) / n_res:.0f}%" if top and n_res else "-",
                help=(
                    "Share of runs landing on the single most common "
                    "configuration. Low here means the pick above is one draw "
                    "from a wide distribution, not a reproducible finding."
                ),
            )
        per_form = disc.get("per_form") or {}
        if per_form:
            st.dataframe(
                _pd.DataFrame(
                    [
                        {
                            "Form": f,
                            "Train |t|": _fmt(v.get("train_t"), 3),
                            "Held-out |t|": _fmt(v.get("test_t"), 3),
                            "Shrinkage": _fmt(v.get("shrinkage"), 3),
                        }
                        for f, v in per_form.items()
                    ]
                ),
                width="stretch",
                hide_index=True,
            )
            form_counts = disc.get("form_counts") or {}
            chosen_t = _num(disc.get("chosen_test_t"))
            st.caption(
                "Averaged over every replicate. **Shrinkage** is train minus "
                "held-out: the part of the in-sample fit that did not survive "
                "to unseen rows. A form with a higher train score and a larger "
                "shrinkage is overfitting, not winning."
                + (
                    " Each replicate chose its form on inner splits of its "
                    "training rows ("
                    + ", ".join(f"`{f}` {n}" for f, n in form_counts.items())
                    + ")"
                    + (
                        f"; the chosen form's held-out |t| averaged " f"{chosen_t:.3f}"
                        if chosen_t is not None
                        else ""
                    )
                    + "."
                    if form_counts
                    else ""
                )
            )
            if any(_num(v.get("test_t")) is None for v in per_form.values()):
                st.info(
                    "These are blank for runs recorded before entities without "
                    "greenery coverage at every searched radius were excluded. "
                    "One such entity made the average of the replicates "
                    "undefined, so the whole column reads as missing. The "
                    "weights beside it were unaffected, and re-running the "
                    "study fills these in."
                )

    # ────────────────────────────────────────────────────────────
    # Composite vs its own channels
    # ────────────────────────────────────────────────────────────
    gain = summary.get("holdout_gain") or {}
    if gain:
        st.markdown("**Composite vs standalone channels**")
        g1, g2, g3 = st.columns(3)
        with g1:
            st.metric(
                "Composite (held-out)",
                _fmt(gain.get("cgi"), 3),
                help=(
                    "Mean held-out |t| of the fitted composite, its form chosen "
                    "on each split's training rows. Blank on runs recorded "
                    "before uncovered entities were excluded from the search — "
                    "a single one made this average undefined."
                ),
            )
        with g2:
            st.metric(
                "Best standalone",
                _fmt(gain.get("best_single"), 3),
                delta=_fmt(gain.get("gain"), 3),
                help=(
                    "Not the best channel's average. In each split the stronger "
                    "channel is chosen on the training rows, and its held-out "
                    "score is taken; this is the mean of that. Choosing on "
                    "train sometimes picks the weaker channel, so this sits "
                    "below the best row in the table and above the worst - "
                    "which is the honest comparator, because the composite had "
                    "to make its choice on training rows too."
                ),
            )
        with g3:
            st.metric(
                "Gain p (permutation)",
                _fmt(gain.get("gain_p"), 3),
                help=(
                    "Permutation null on the gain itself, so the composite's "
                    "extra flexibility is priced in rather than assumed away."
                ),
            )
        singles = {
            k.removeprefix("standalone_"): v
            for k, v in gain.items()
            if k.startswith("standalone_")
        }
        if singles:
            st.dataframe(
                _pd.DataFrame(
                    [
                        {"Channel": k.upper(), "Held-out |t|": round(float(v), 3)}
                        for k, v in singles.items()
                    ]
                ),
                width="stretch",
                hide_index=True,
            )
        won, splits = gain.get("gain_won"), gain.get("splits")
        if won is not None and splits:
            st.caption(
                f"The composite beat the best standalone on {won} of {splits} "
                "held-out splits. Fusion is only justified when it wins on most "
                "of them *and* the permutation p is small - otherwise report "
                "the single channel, which is simpler and cheaper to collect."
            )
        form_counts = gain.get("form_counts") or {}
        optimistic = _num(gain.get("cgi_max_over_forms_optimistic"))
        if form_counts and optimistic is not None:
            st.caption(
                "Form chosen on training rows per split: "
                + ", ".join(f"`{f}` {n}" for f, n in form_counts.items())
                + f". Taking the better form on the held-out rows instead "
                f"would read {optimistic:.3f} - optimistic, because it selects "
                "on the rows it scores."
            )

    # ────────────────────────────────────────────────────────────
    # Null calibration
    # ────────────────────────────────────────────────────────────
    null = summary.get("null_calibration") or {}
    if null:
        rate = _num(null.get("rate"))
        r_lo, r_hi = _num(null.get("rate_ci_low")), _num(null.get("rate_ci_high"))
        st.markdown("**Null calibration**")
        n1, n2 = st.columns(2)
        with n1:
            st.metric(
                "False-positive rate on permuted outcomes",
                f"{rate:.1%}" if rate is not None else "-",
                help=(
                    "The whole procedure re-run on shuffled outcomes. The beta "
                    "interval should exclude zero about 5% of the time."
                ),
            )
        with n2:
            st.metric(
                "95% CI (exact)",
                (
                    f"[{r_lo:.1%}, {r_hi:.1%}]"
                    if r_lo is not None and r_hi is not None
                    else "-"
                ),
                help=(
                    "Clopper-Pearson interval on the rate. With few refits it "
                    "is wide: 0 of 16 is compatible with a true rate of 20.6%."
                ),
            )
        if null.get("imprecise"):
            st.info(
                f"{null.get('runs')} refits are too few to support a "
                "calibration claim; the rate is a quick check only. Run at "
                "least 100, and 200 for a final, reported run."
            )
        form_counts = null.get("form_counts") or {}
        if form_counts:
            st.caption(
                "The form was re-chosen on every permuted outcome ("
                + ", ".join(f"`{f}` {n}" for f, n in form_counts.items())
                + "), so this rate covers the form choice as well."
            )
        if rate is not None and rate > 0.15:
            st.warning(
                f"The beta interval excludes zero on {rate:.0%} of permuted "
                f"outcomes ({null.get('excluded_zero')} of {null.get('runs')} "
                "runs) - well above the 5% it should be. The intervals in this "
                "report are over-confident; treat the effect as unproven."
            )
        else:
            st.caption(
                f"{null.get('excluded_zero')} of {null.get('runs')} permuted "
                "refits produced a beta interval excluding zero."
            )

    elapsed = _num(summary.get("elapsed_s"))
    if elapsed:
        st.caption(f"_Discovery took {elapsed:.0f}s._")


# Every reporting block can carry NaN where a model didn't fit; such values
# render as "—" like any other missing one.
_num = finite_or_none


def _rounded(x, places: int = 4) -> float | None:
    """:func:`_num` rounded to *places* decimals for a table cell."""
    fx = _num(x)
    return None if fx is None else round(fx, places)


def _fmt(x, places: int = 3) -> str:
    """``x`` at *places* decimals, or an em dash when it isn't a real number."""
    fx = _num(x)
    return "—" if fx is None else f"{fx:.{places}f}"


def _usable_effect(block: dict | None) -> dict | None:
    """An effects block, or ``None`` when it carries no usable numbers.

    A block whose model didn't fit still arrives fully shaped, with ``NaN`` in
    every slot and ``status="fit_failed"``. Treating it as absent lets the
    caller fall back to whichever estimate did work.
    """
    if not block:
        return None
    if str(block.get("status") or "").lower() == "fit_failed":
        return None
    keys = ("score", "lower", "upper", "p_value")
    return block if any(_num(block.get(k)) is not None for k in keys) else None


_P_KIND_LABEL = {"permutation": "permutation p", "wald": "Wald p"}
_P_KIND_HELP = {
    "permutation": (
        "Permutation p-value (Freedman–Lane when covariates are controlled)."
    ),
    "wald": (
        "Wald p-value for the greenery fixed effect from the mixed model fit on "
        "this split. Mixed-effects objectives have no permutation analogue — a "
        "surrogate would have to be resampled and refit per entity, which the "
        "cluster bootstrap already covers."
    ),
}


def _render_results_headline(results_view: dict, metric_name: str) -> None:
    """At-a-glance CGI bottom line: the held-out test greenery effect (headline,
    with the whole-data figure in its tooltip), the held-out significance check,
    direction, and the CGI-vs-standalone verdict as two sub-answers — the
    held-out paired objective difference (the verdict) and the in-sample
    AIC/BIC penalized-model comparison."""
    effects = results_view.get("cgi_effects") or {}
    # A block whose mixed model didn't fit is all-NaN; drop it here so the
    # tiles below fall through to the held-out cluster bootstrap, which is an
    # independent fit of the same effect and often succeeds where it didn't.
    all_eff = _usable_effect(effects.get("all")) or {}
    test_eff = _usable_effect(effects.get("test")) or {}
    test_ci = (results_view.get("test_results") or {}).get("test_ci") or {}
    direction = results_view.get("direction_sign")
    aic_bic = results_view.get("cgi_vs_standalone_aic_bic") or None
    paired = results_view.get("cgi_vs_standalone_paired") or None
    has_standalones = bool(results_view.get("standalones"))
    _f = _num

    # Rows of two so the metric labels have room to breathe — narrow columns
    # clip every label with "…" in a narrow window. The CGI-vs-standalone
    # verdict is two adjacent sub-answers (objective + AIC/BIC) on their own row.
    cols = st.columns(2)
    cols2 = st.columns(2)
    cols3 = st.columns(2)

    # 1) Held-out test effect — the headline (params never saw this split).
    #    The whole-data (all) figure is folded into the tooltip as descriptive,
    #    in-sample context so it isn't read as an independent result.
    fit_failed = test_ci.get("status") == "fit_failed"
    with cols[0]:
        t_score = _f(test_eff.get("score"))
        if t_score is None:
            t_score = _f(test_ci.get("observed"))
        t_lo, t_hi = _f(test_ci.get("lower")), _f(test_ci.get("upper"))
        if t_lo is None and t_hi is None:
            t_lo, t_hi = _f(test_eff.get("lower")), _f(test_eff.get("upper"))
        t_p = _f(test_eff.get("p_value"))
        a_score = _f(all_eff.get("score"))
        a_lo, a_hi = _f(all_eff.get("lower")), _f(all_eff.get("upper"))
        if a_score is not None and a_lo is not None and a_hi is not None:
            all_str = (
                f" Whole-data (all, in-sample): {a_score:.4f} "
                f"[{a_lo:.4f}, {a_hi:.4f}] — optimistic (params were tuned on "
                "this data)."
            )
        elif a_score is not None:
            all_str = f" Whole-data (all, in-sample): {a_score:.4f} — optimistic."
        else:
            all_str = ""
        ci_str = (
            f"[{t_lo:.4f}, {t_hi:.4f}]"
            if t_lo is not None and t_hi is not None
            else "—"
        )
        # A mixed-effects interval comes from a capped, modest replicate count
        # (each one is a full refit), so the count belongs beside the bounds.
        n_boot = test_ci.get("n_boot") or test_eff.get("n_boot")
        if n_boot:
            ci_str += f" from {int(n_boot):,} replicates"
        p_str = (
            f"; {_P_KIND_LABEL.get(test_eff.get('p_kind'), 'p')}={t_p:.3g}"
            if t_p is not None
            else ""
        )
        # |t| is folded at zero, so its interval is not a significance
        # statement. The signed coefficient's interval is the one that can
        # straddle zero.
        s_score = _f(test_eff.get("signed_score"))
        s_lo, s_hi = _f(test_eff.get("signed_lower")), _f(test_eff.get("signed_upper"))
        if s_score is not None and s_lo is not None and s_hi is not None:
            all_str += (
                f" Signed greenery coefficient: {s_score:.4f} "
                f"[{s_lo:.4f}, {s_hi:.4f}] — read this interval, not the |t| one, "
                "for direction and significance."
            )
        if fit_failed:
            st.metric(
                f"Held-out test {metric_name}",
                "fit failed",
                help=(
                    "The held-out mixed model did not converge on the test split, "
                    "so there is no honest effect estimate — this is a non-fit, not "
                    f"a zero effect.{all_str}"
                ),
            )
        elif t_score is not None:
            st.metric(
                f"Held-out test {metric_name}",
                f"{t_score:.4f}",
                help=(
                    "The headline greenery effect, on the untouched test split "
                    f"the params never saw. 95% bootstrap CI: {ci_str}{p_str}.{all_str}"
                ),
            )
        else:
            st.metric(f"Held-out test {metric_name}", "—", help=all_str or None)

    # 2) Held-out significance on the untouched test split.
    with cols[1]:
        p = _f(test_eff.get("p_value"))
        p_kind = test_eff.get("p_kind")
        if p is None:
            p, p_kind = _f(test_ci.get("pvalue")), "wald"
        t_score = _f(test_eff.get("score"))
        if t_score is None:
            t_score = _f(test_ci.get("observed"))
        if fit_failed:
            st.metric(
                "Held-out significance",
                "—",
                help="No significance — the held-out mixed model did not converge.",
            )
        elif p is not None:
            st.metric(
                f"Held-out significance ({_P_KIND_LABEL.get(p_kind, 'p-value')})",
                f"p = {p:.3g}",
                help=(
                    _P_KIND_HELP.get(p_kind, "")
                    + " The honest generalizability check — the params never saw "
                    "this split."
                ),
            )
        elif t_score is not None:
            lo, hi = _f(test_ci.get("lower")), _f(test_ci.get("upper"))
            ci_str = (
                f"[{lo:.4f}, {hi:.4f}]" if lo is not None and hi is not None else "—"
            )
            st.metric(
                "Held-out significance",
                "—",
                help=f"No permutation p-value; 95% bootstrap CI: {ci_str}.",
            )
        else:
            st.metric("Held-out significance", "—")

    # 3) CGI vs standalone — sub-answer A, the verdict: held-out paired
    #    objective difference against the channel chosen on train+val.
    with cols2[0]:
        if paired:
            diff = _f(paired.get("observed_diff"))
            lo, hi = _f(paired.get("lower")), _f(paired.get("upper"))
            pp = _f(paired.get("p_value"))
            pp_holm = _f(paired.get("p_value_holm"))
            fam_n = paired.get("family_size")
            ch = paired.get("standalone_channel")
            verdict = paired.get("verdict") or "—"
            if diff is not None:
                ci_str = (
                    f"[{lo:.4f}, {hi:.4f}]"
                    if lo is not None and hi is not None
                    else "—"
                )
                p_str = f"{pp:.3g}" if pp is not None else "—"
                holm_str = (
                    f" Holm-adjusted p={pp_holm:.3g} across {fam_n} standalone "
                    "comparison(s)."
                    if pp_holm is not None and fam_n
                    else ""
                )
                all_diff = _f(paired.get("observed_diff_all"))
                all_str = (
                    f" Whole-data (all, in-sample) Δ={all_diff:.4f}."
                    if all_diff is not None
                    else ""
                )
                help_txt = (
                    f"Held-out paired bootstrap difference in {metric_name} "
                    f"(CGI − `{ch}`, the channel scoring best on train+val): "
                    f"Δ={diff:.4f} {ci_str}, one-sided p={p_str} (positive "
                    f"favours CGI).{holm_str}{all_str}"
                )
            else:
                help_txt = (
                    "The held-out rows could not be scored, so there is no verdict."
                )
            st.metric(
                "CGI vs standalone — objective (held-out)", verdict, help=help_txt
            )
        elif has_standalones:
            # Standalones ran but the paired bootstrap produced nothing — the
            # whole-data model didn't fit for one of the two composites. Say so
            # instead of implying the studies were never enabled.
            st.metric(
                "CGI vs standalone — objective (held-out)",
                "unavailable",
                help=(
                    "The paired comparison could not be computed — the model "
                    "did not fit for CGI or for the standalone composite, or "
                    "the channel chosen on train+val has no paired row. See the "
                    "job log for which channel failed."
                ),
            )
        else:
            st.metric(
                "CGI vs standalone — objective (held-out)",
                "—",
                help="Enable standalone studies to compare CGI against them.",
            )

    # 4) CGI vs standalone — sub-answer B: in-sample AIC/BIC
    #    penalized-model comparison, secondary to the held-out verdict.
    with cols2[1]:
        if aic_bic and aic_bic.get("ok"):
            d_aic = _f(aic_bic.get("delta_aic"))
            d_bic = _f(aic_bic.get("delta_bic"))
            st.metric(
                "CGI vs standalone — AIC/BIC (in-sample)",
                str(aic_bic.get("verdict", "—")),
                help=(
                    "In-sample OLS of all channels vs the single channel "
                    f"scoring best on train+val (`{aic_bic.get('best_channel')}`),"
                    " both fit on the whole dataset; a secondary statistic, not "
                    "the verdict. It does not score the tuned composite itself, "
                    "and BIC charges ln n per extra channel. "
                    + (
                        f"ΔAIC={d_aic:.1f}, ΔBIC={d_bic:.1f} (positive favours CGI)."
                        if d_aic is not None and d_bic is not None
                        else ""
                    )
                ),
            )
        elif aic_bic is not None:
            st.metric(
                "CGI vs standalone — AIC/BIC (in-sample)",
                "inconclusive",
                help=str(aic_bic.get("reason", "Comparison unavailable.")),
            )
        else:
            st.metric(
                "CGI vs standalone — AIC/BIC (in-sample)",
                "—",
                help="Enable standalone studies to compare CGI against them.",
            )

    # 5) Direction of the greenery↔outcome relationship.
    with cols3[0]:
        st.metric(
            "Direction",
            _direction_badge(direction),
            help=(
                "Sign of the greenery↔outcome relationship; reported separately "
                "because distance correlation is unsigned. Positive means the "
                "composite rises with the outcome."
            ),
        )


def _render_study_detail(
    study_view: dict,
    engine,
    formula,
    metric_name: str,
    study_key: str,
    covariates_used: list[str],
) -> None:
    """Full detail for one study (CGI or a standalone channel).

    Renders: test score + CI / direction / n tiles · the winning params
    (weights + radii + aggregators, formula-aware; standalones show their
    single active channel) · per-subset scores (bootstraps / held-out test /
    all) · the final params JSON · and the discovery diagnostics.
    """
    averaged_raw = study_view.get("averaged_params") or {}
    best_params = study_view.get("best_params") or {}
    final_params = {
        k: v for k, v in averaged_raw.items() if not str(k).startswith("__")
    } or {k: v for k, v in best_params.items() if not str(k).startswith("__")}
    summary = study_view.get("discovery_summary") or {}
    test_res = study_view.get("test_results") or {}
    test_ci = test_res.get("test_ci") or {}
    subset_scores = study_view.get("subset_scores") or {}
    has_covariates = bool(covariates_used)
    is_cgi = study_key == "cgi"

    # ── Tiles: test score + CI · direction · n ──────────────────
    tile_cols = st.columns(3)
    with tile_cols[0]:
        if test_ci.get("status") == "fit_failed":
            st.metric(
                f"Test {metric_name}",
                "fit failed",
                delta="model did not converge",
                delta_color="off",
                help="The held-out mixed model did not converge — a non-fit, "
                "not a zero effect.",
            )
        else:
            obs = _num(test_ci.get("observed"))
            if obs is None:
                obs = _num(test_res.get("test_score"))
            lo, hi = _num(test_ci.get("lower")), _num(test_ci.get("upper"))
            if obs is not None:
                ci_str = (
                    f"95% CI [{lo:.4f}, {hi:.4f}]"
                    if lo is not None and hi is not None
                    else "no CI"
                )
                st.metric(
                    f"Test {metric_name}",
                    f"{obs:.4f}",
                    delta=ci_str,
                    delta_color="off",
                )
            else:
                st.metric(f"Test {metric_name}", "—")
    with tile_cols[1]:
        st.metric("Direction", _direction_badge(study_view.get("direction_sign")))
    with tile_cols[2]:
        test_n = (subset_scores.get("test") or {}).get("n")
        st.metric("Test entities (n)", f"{int(test_n)}" if test_n else "—")

    # ── Winning params ──────────────────────────────────────────
    if is_cgi:
        if not formula.power_keys:
            st.markdown("**Composite weights (raw channel units)**")
            st.caption(
                "Shares of the mix of raw channel values the composite and the "
                "map are built from. A channel's influence on the index is its "
                "posterior weight."
            )
            weight_cols = st.columns(len(formula.weight_keys))
            total_weight = sum(
                float(final_params.get(k, 0)) for k in formula.weight_keys
            )
            for col, key in zip(weight_cols, formula.weight_keys, strict=True):
                label = _weight_key_label(key)
                pct = (
                    100.0 * float(final_params.get(key, 0)) / total_weight
                    if total_weight > 0
                    else 0.0
                )
                with col:
                    st.metric(label, f"{pct:.1f}%")
        else:
            st.markdown("**Weights and powers (posterior mean)**")
            all_keys = list(formula.weight_keys) + list(formula.power_keys)
            groups = [all_keys[i : i + 3] for i in range(0, len(all_keys), 3)]
            for group in groups:
                cols = st.columns(len(group))
                for col, key in zip(cols, group, strict=True):
                    val = float(final_params.get(key, 0))
                    if key in formula.power_keys:
                        pretty = key.removesuffix("_power").upper() + " power"
                        with col:
                            st.metric(pretty, f"{val:.2f}")
                    else:
                        pretty = key.removeprefix("w_").replace("_", "·").upper() + " %"
                        with col:
                            st.metric(pretty, f"{val:.1f}")

        # Only the channels this formula consumes.
        channels = _cgi_formulas.formula_channels(formula.name)
        st.markdown("**Radii (m)**")
        radii_cols = st.columns(max(len(channels), 1))
        for col, ch in zip(radii_cols, channels, strict=False):
            label = _CHANNEL_DISPLAY.get(ch, ch.upper())
            with col:
                try:
                    v = int(round(float(final_params[f"{ch}_radius"])))
                    st.metric(label, f"{v} m")
                except (TypeError, ValueError, KeyError):
                    st.metric(label, "—")

        st.markdown("**Aggregators**")
        agg_cols = st.columns(max(len(channels), 1))
        for col, ch in zip(agg_cols, channels, strict=False):
            with col:
                st.metric(
                    _CHANNEL_DISPLAY.get(ch, ch.upper()),
                    _agg_label(*_channel_stat(final_params, ch)),
                )
    else:
        # Standalone: a single channel at 100 % — weights are not
        # meaningful, so only the active channel's radius + aggregator are
        # surfaced.
        ch_label = _CHANNEL_DISPLAY.get(study_key, study_key.upper())
        st.caption(f"Single channel — **100 % {ch_label}**.")
        radius_key = f"{study_key}_radius"
        detail_cols = st.columns(2)
        with detail_cols[0]:
            try:
                v = int(round(float(final_params.get(radius_key, 0))))
                st.metric(f"{ch_label} radius", f"{v} m")
            except (TypeError, ValueError):
                st.metric(f"{ch_label} radius", "—")
        with detail_cols[1]:
            st.metric(
                f"{ch_label} aggregator",
                _agg_label(*_channel_stat(final_params, study_key)),
            )

    # ── Per-subset scores ───────────────────────────────────────
    if subset_scores:
        # Bootstrap CIs + held-out permutation p-value. The in-pool slice
        # carries the train+val CI only (no permutation p: the params were
        # selected on this pool, so a permutation test there is in-sample and
        # optimistic). Test + all carry both CI and the held-out p.
        effects = study_view.get("cgi_effects") or {}
        _tci = test_res.get("test_ci") or {}
        # A run without a usable effects block — none computed, or the model
        # didn't fit and left an all-NaN one — still has the held-out cluster
        # bootstrap, which carries the same interval and a Wald p.
        _test_fallback = (
            {
                "lower": _tci.get("lower"),
                "upper": _tci.get("upper"),
                "p_value": _tci.get("pvalue"),
                "p_kind": "wald",
            }
            if _tci.get("status") == "ok"
            else None
        )
        eff_for = {
            "train": _usable_effect(effects.get("train_val")),
            "test": _usable_effect(effects.get("test")) or _test_fallback,
            "all": _usable_effect(effects.get("all")),
        }
        p_col = _P_KIND_LABEL.get((eff_for["test"] or {}).get("p_kind"), "p-value")
        # Friendly labels — there is no train→fit→validate step. The displayed
        # slices are the cross-resample bootstrap signal, the untouched held-out
        # test, and the whole dataset.
        subset_label = {
            "val": "Bootstraps",
            "test": "Held-out test",
            "all": "All",
        }

        def _fmt_ci(block: dict | None) -> str | None:
            if not block:
                return None
            lo, hi = _num(block.get("lower")), _num(block.get("upper"))
            if lo is None or hi is None:
                return None
            return f"[{lo:.4f}, {hi:.4f}]"

        st.markdown("**Scores by data subset**")
        # ``val`` holds the sweep's mean held-out |t|, not a value of the
        # objective, so it goes in the caption rather than the metric column.
        sweep_t = _num((subset_scores.get("val") or {}).get("score"))
        rows: list[dict] = []
        for subset in ("test", "all"):
            block = subset_scores.get(subset) or {}
            if not block:
                continue
            score = _num(block.get("score"))
            raw = _num(block.get("score_raw"))
            row = {
                "Subset": subset_label.get(subset, subset),
                metric_name: round(score, 4) if score is not None else None,
            }
            if has_covariates:
                row[f"{metric_name} (raw)"] = round(raw, 4) if raw is not None else None
            eff = eff_for.get(subset)
            row["95% CI"] = _fmt_ci(eff)
            p_val = _num((eff or {}).get("p_value"))
            row[p_col] = f"{p_val:.3g}" if p_val is not None else None
            row["n"] = block.get("n")
            rows.append(row)
        if rows:
            st.dataframe(pd.DataFrame(rows), width="stretch")
            cap = (
                "The sweep splits the full train+val pool repeatedly, so "
                "there is no single train→fit→validate step. "
                "**Held-out test** = untouched test split the params never saw "
                "(the headline) · **All** = every entity (in-sample, descriptive). "
                f"95% CIs are percentile bootstrap; `{p_col}` is reported on the "
                "held-out test only (the params were tuned on the rest, so an "
                "all-slice p-value would double-dip)."
            )
            if has_covariates:
                cap += (
                    " The metric column is covariate-adjusted (partial); "
                    "`(raw)` is the unadjusted correlation."
                )
            if sweep_t is not None:
                cap += (
                    f" The sweep's own cross-resample score was **|t| = "
                    f"{sweep_t:.3f}**, reported separately because it is a "
                    f"t-statistic over the resampled train+val pool rather than "
                    f"a value of `{metric_name}` — the two do not share a scale "
                    f"and must not be compared."
                )
            if any(r.get(metric_name) is None for r in rows):
                cap += (
                    " A blank score is a slice where the mixed model did not "
                    "fit — a non-fit, not a zero effect."
                )
            st.caption(cap)

    # ── Final params JSON ───────────────────────────────────────
    with st.expander("Final parameters (composite is built from these)"):
        st.json(final_params)

    # ── Negative controls ───────────────────────────────────────
    _render_negative_controls(study_view.get("negative_controls"))

    # ── Discovery diagnostics ───────────────────────────────────
    _render_posterior_diagnostics(summary, metric_name)


def _render_negative_controls(report: dict | None) -> None:
    """The frozen composite scored against each negative-control outcome.

    A control shares the target's confounders but not a causal path from
    greenery, so an association as large as the target's says the tuned one
    is partly non-specific. Held-out split first; train+val for reference.
    """
    if not report:
        return
    st.markdown("**Negative controls**")
    if report.get("skipped") == "longitudinal":
        st.info(
            "Negative controls are reported for one row per entity only; this "
            "panel (several rows per entity) did not score them."
        )
        return
    splits = report.get("splits") or {}
    for split, title in (("test", "Held-out test"), ("train_val", "Train+val")):
        res = splits.get(split)
        if not res:
            continue
        tgt = res.get("target") or {}
        rows = [
            {
                "Outcome": "Target",
                "β (SD per SD)": _fmt(tgt.get("beta"), 3),
                "95% CI": f"[{_fmt(tgt.get('ci_low'), 3)}, {_fmt(tgt.get('ci_high'), 3)}]",
                "t": _fmt(tgt.get("t"), 2),
                "n": tgt.get("n"),
                "|β| target − |β| control": "-",
                "Non-specific": "-",
                **_spatial_cell(tgt),
            }
        ]
        for name, c in (res.get("controls") or {}).items():
            rows.append(
                {
                    "Outcome": name,
                    "β (SD per SD)": _fmt(c.get("beta"), 3),
                    "95% CI": f"[{_fmt(c.get('ci_low'), 3)}, {_fmt(c.get('ci_high'), 3)}]",
                    "t": _fmt(c.get("t"), 2),
                    "n": c.get("n"),
                    "|β| target − |β| control": (
                        f"{_fmt(c.get('delta'), 3)} [{_fmt(c.get('delta_ci_low'), 3)}, "
                        f"{_fmt(c.get('delta_ci_high'), 3)}]"
                    ),
                    "Non-specific": "yes" if c.get("nonspecific") else "no",
                    **_spatial_cell(c),
                }
            )
        st.caption(title)
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    retune = report.get("retune") or {}
    if retune:
        rows = [
            {
                "Control": name,
                "Channel": _CHANNEL_DISPLAY.get(ch, ch.upper()),
                "Radius profile TV": _fmt(row.get("radius_profile_tv"), 2),
                "Aggregator TV": _fmt(row.get("aggregator_tv"), 2),
                "|ΔR50| (m)": _fmt(row.get("abs_delta_r50"), 0),
                "|Δweight|": _fmt(row.get("abs_delta_weight"), 2),
                "Same cell": "yes" if row.get("same_pick") else "no",
            }
            for name, block in retune.items()
            for ch, row in (block.get("channels") or {}).items()
        ]
        if rows:
            st.caption("Re-tuned on each control (same protocol and seed)")
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
            st.caption(
                "Total-variation distances run from 0 (the control's tuning "
                "reproduces the target's) to 1 (disjoint). A control that lands "
                "on the same radius, aggregator and weights as the target says "
                "the search found what the two outcomes share - confounding - "
                "rather than a pathway specific to the target."
            )
    flagged = report.get("nonspecific") or []
    if flagged:
        st.warning(
            "On the held-out split, "
            + ", ".join(f"`{n}`" for n in flagged)
            + " carries an association whose size cannot be told apart from "
            "the target's. Part of the tuned association is shared with an "
            "outcome greenery should not cause - residual confounding or "
            "selection, not only the pathway. Read the effect with that in mind."
        )
    adjusted = any(
        (res.get("target") or {}).get("spatial_adjustment")
        for res in splits.values()
        if res
    )
    st.caption(
        "Each control is scored with the composite frozen as tuned; it never "
        "entered the search. β is the covariate-adjusted slope with both sides "
        "in residual SD units, with its exact OLS interval. The difference "
        f"column is a paired bootstrap ({report.get('n_boot')} resamples) on the "
        "entities that have both outcomes. **Non-specific** means the control's "
        "interval excludes zero while the difference's interval includes it. "
        "Compare against a standalone study's table to see whether the "
        "composite is more or less specific than a single channel."
        + (
            " Spatially adjusted: β, the difference and the objective also "
            "control for a coordinate basis, the composite's when the exposure "
            "model picks the df and each outcome's own when the outcome model "
            "does (its df in the Spatial smooth column)."
            if adjusted
            else ""
        )
    )


def _render_cross_study_comparison(results_view: dict, metric_name: str) -> None:
    """CGI vs each standalone: subset-score bars + the AIC/BIC verdict detail."""
    standalones = results_view.get("standalones") or {}
    if not standalones:
        return

    st.divider()
    st.markdown("**CGI vs standalone single-metric studies**")

    studies: list[tuple[str, str, dict]] = [("cgi", "CGI (combined)", results_view)]
    for ch in _ALL_STANDALONE_CHANNELS:
        b = standalones.get(ch)
        if b:
            studies.append((ch, f"{_CHANNEL_DISPLAY.get(ch, ch)} (standalone)", b))

    # ── Score bars (bootstraps + all) ───────────────────────────
    _subset_label = {
        "val": "Bootstraps",
        "test": "Held-out test",
        "all": "All",
    }
    _default("fusion_compare_subsets", ["test", "all"])
    subset_picks = st.multiselect(
        "Subsets to compare",
        options=["test", "all"],
        format_func=lambda s: _subset_label.get(s, s),
        key="fusion_compare_subsets",
        help=(
            f"Each study's discovered params, scored on each subset in "
            f"{metric_name}. The sweep's held-out |t| is charted separately "
            f"below, because it is a t-statistic rather than a value of the "
            f"objective and sharing an axis with it hides every real bar."
        ),
    )
    if subset_picks:
        rows: list[dict] = []
        missing: list[str] = []
        for _key, disp, b in studies:
            subs = b.get("subset_scores") or {}
            for subset in subset_picks:
                block = subs.get(subset) or {}
                fval = _num(block.get("score"))
                label = _subset_label.get(subset, subset)
                if fval is None:
                    missing.append(f"{disp} · {label}")
                rows.append({"Study": disp, "Subset": label, metric_name: fval})
        df = pd.DataFrame(rows)
        try:
            import plotly.express as _px

            fig = _px.bar(
                df,
                x="Study",
                y=metric_name,
                color="Subset",
                barmode="group",
                title=f"{metric_name} by study and subset",
            )
            fig.update_layout(margin={"l": 60, "r": 20, "t": 60, "b": 80})
            st.plotly_chart(fig, width="stretch")
        except Exception:
            st.bar_chart(
                df.pivot(index="Study", columns="Subset", values=metric_name),
                width="stretch",
            )
        if missing:
            # A study×subset with no bar is a model that didn't fit, which is
            # not the same statement as a bar sitting at zero.
            st.caption(
                "No bar for " + ", ".join(f"**{m}**" for m in missing) + " — the "
                "mixed model did not fit on that slice, so there is no score to "
                "plot (a non-fit, not a zero effect)."
            )
        with st.expander("Show exact values"):
            st.dataframe(df, width="stretch")

    # ── Sweep held-out |t|, on its own axis ─────────────────────
    t_rows = [
        {
            "Study": disp,
            "Held-out |t|": _num(
                ((b.get("subset_scores") or {}).get("val") or {}).get("score")
            ),
        }
        for _key, disp, b in studies
    ]
    t_rows = [r for r in t_rows if r["Held-out |t|"] is not None]
    if t_rows:
        st.markdown("**Sweep held-out |t| by study**")
        t_df = pd.DataFrame(t_rows)
        try:
            import plotly.express as _px

            fig_t = _px.bar(t_df, x="Study", y="Held-out |t|")
            fig_t.update_layout(height=300, margin={"l": 60, "r": 20, "t": 30, "b": 80})
            st.plotly_chart(fig_t, width="stretch")
        except Exception:
            st.bar_chart(t_df.set_index("Study"), width="stretch")
        st.caption(
            "Mean |t| of each study's winning configuration across the sweep's "
            "held-out splits — the number each pick was actually made on. It is "
            "a t-statistic, so it grows with sample size and is **not** "
            f"comparable to the `{metric_name}` bars above; use it to compare "
            "studies with each other, not against the objective."
        )

    # ── Paired objective difference (Holm-corrected) ────────────
    fam = results_view.get("cgi_vs_standalone_paired_family") or []
    if fam:
        st.markdown("**Paired objective difference (CGI − standalone)**")
        fam_rows = []
        for d in fam:
            diff = d.get("observed_diff")
            lo, hi = d.get("lower"), d.get("upper")
            pr, ph = d.get("p_value"), d.get("p_value_holm")
            fam_rows.append(
                {
                    "Standalone": _CHANNEL_DISPLAY.get(
                        d.get("standalone_channel"), str(d.get("standalone_channel"))
                    ),
                    "CGI score": _rounded(d.get("cgi_score")),
                    "Standalone score": _rounded(d.get("standalone_score")),
                    f"Δ {metric_name} (CGI − ch)": (
                        round(float(diff), 4) if diff is not None else None
                    ),
                    "95% CI": (
                        f"[{float(lo):.4f}, {float(hi):.4f}]"
                        if lo is not None and hi is not None
                        else "—"
                    ),
                    "p (one-sided)": f"{float(pr):.3g}" if pr is not None else None,
                    "p (Holm)": f"{float(ph):.3g}" if ph is not None else None,
                    "Verdict": d.get("verdict"),
                    **(
                        {"Δ spatial smooth": _paired_smooth_label(d)}
                        if d.get("spatial_adjustment")
                        else {}
                    ),
                }
            )
        st.dataframe(pd.DataFrame(fam_rows), width="stretch")
        st.caption(
            "Held-out paired bootstrap difference of CGI against each "
            "standalone channel (positive Δ favours CGI); both scores and the "
            "interval come from the same held-out rows. `p (Holm)` controls "
            "the family-wise error rate across these comparisons. When several "
            "outcomes are optimised, treat those as a further family and discount "
            "the p-values accordingly."
        )

    # ── AIC/BIC verdict detail ──────────────────────────────────
    aic_bic = results_view.get("cgi_vs_standalone_aic_bic") or None
    if aic_bic and aic_bic.get("ok"):
        st.markdown("**Penalized model comparison (AIC / BIC, in-sample)**")
        best_ch = _CHANNEL_DISPLAY.get(
            aic_bic.get("best_channel"), str(aic_bic.get("best_channel"))
        )
        st.caption(
            f"Full model = `outcome ~ veg + terrain + ndvi (+ covariates)`; "
            f"reduced model = `outcome ~ {best_ch} (+ covariates)` — the "
            f"single channel scoring best on train+val. Both models are fit on "
            f"the whole dataset (all entities), so this is an in-sample "
            f"statistic, secondary to the held-out paired difference above. "
            f"Lower AIC/BIC is better; a positive Δ favours CGI. "
            f"**{aic_bic.get('verdict')}** (n = {aic_bic.get('n')})."
        )
        comp_rows = [
            {
                "Model": "CGI (full, 3 channels)",
                "AIC": round(float(aic_bic.get("aic_full", float("nan"))), 2),
                "BIC": round(float(aic_bic.get("bic_full", float("nan"))), 2),
            },
            {
                "Model": f"{best_ch} (reduced, 1 channel)",
                "AIC": round(float(aic_bic.get("aic_reduced", float("nan"))), 2),
                "BIC": round(float(aic_bic.get("bic_reduced", float("nan"))), 2),
            },
            {
                "Model": "Δ (reduced − full)",
                "AIC": round(float(aic_bic.get("delta_aic", float("nan"))), 2),
                "BIC": round(float(aic_bic.get("delta_bic", float("nan"))), 2),
            },
        ]
        st.dataframe(pd.DataFrame(comp_rows), width="stretch")
    elif aic_bic is not None:
        st.info(
            "AIC/BIC comparison inconclusive: "
            + str(aic_bic.get("reason", "unavailable."))
        )


def _render_artifact_index(results_view: dict) -> None:
    """List every file the job wrote to disk so the user can find them."""
    artifacts_dir = results_view.get("artifacts_dir")
    if not artifacts_dir or not os.path.isdir(artifacts_dir):
        return

    entries: list[tuple[str, int]] = []
    for root, _dirs, files in os.walk(artifacts_dir):
        for fn in files:
            full = os.path.join(root, fn)
            try:
                size = os.path.getsize(full)
            except OSError:
                size = 0
            rel = os.path.relpath(full, artifacts_dir)
            entries.append((rel, size))
    if not entries:
        return

    st.divider()
    with st.expander(f"📁 Output files on disk ({len(entries)})"):
        st.caption(f"Job folder: `{artifacts_dir}`")

        def _human(n: int) -> str:
            for unit in ("B", "KB", "MB", "GB"):
                if n < 1024 or unit == "GB":
                    return (
                        f"{n:.0f} {unit}" if unit == "B" else f"{n / 1024:.1f} {unit}"
                    )
                n /= 1024
            return f"{n:.0f} B"

        rows = [{"File": rel, "Size": _human(size)} for rel, size in sorted(entries)]
        st.dataframe(
            pd.DataFrame(rows), width="stretch", height=min(420, 60 + 28 * len(rows))
        )


def _render_fusion_results_body(output_dir: str) -> None:
    """Inner body of the results panel — kept separate so the styled
    container above stays readable.

    Layout: a CGI headline (test score + CI, direction, AIC/BIC verdict),
    a study selector (CGI + each standalone), the selected study's full
    detail, then cross-study comparison, covariate impact, collinearity,
    composite maps, mixed-effects metrics, and an on-disk artifact index.
    """
    head_col, clear_col = st.columns([4, 1])
    with head_col:
        st.subheader("Optimization Results")
    with clear_col:
        st.button(
            "Clear",
            key="fusion_results_clear",
            width="stretch",
            help="Unload these results from the panel (does not delete files).",
            on_click=_clear_fusion_results_cb,
        )

    results = st.session_state.fusion_results
    if results.get("mode") == "multi":
        st.selectbox(
            "Select outcome",
            options=results["ordered_labels"],
            key="fusion_results_outcome_pick",
        )

    results_view, engine = _fusion_resolve_active_bundle()
    if results_view is None:
        st.warning("Optimization details are not available for the selected outcome.")
        return
    # ``engine`` may be ``None`` when results were rehydrated from disk after a
    # restart; every panel below reads ``results_view`` and only the composite
    # map viewer touches the engine (which it guards).

    metric_name = results_view["objective_metric"].upper()

    # Read run details from the persisted bundle first so they survive a disk
    # reload (when the live ``engine`` is gone); fall back to the engine.
    formula_name = results_view.get("cgi_formula") or getattr(
        engine, "cgi_formula", "weighted_average"
    )
    try:
        formula = _cgi_formulas.get_formula(formula_name)
    except ValueError:
        formula = _cgi_formulas.get_formula("weighted_average")
    covariates_used = list(
        results_view.get("covariate_columns")
        or getattr(engine, "_covariate_columns_user", None)
        or getattr(engine, "covariate_columns", [])
        or []
    )
    cov_types = (
        results_view.get("covariate_types")
        or getattr(engine, "covariate_types", {})
        or {}
    )
    target_name = results_view.get("target_display_name") or getattr(
        engine, "target_file", None
    )
    outcome_name = results_view.get("outcome_label") or results_view.get(
        "target_feature"
    )
    _FORMULA_DISPLAY = {"weighted_average": "Weighted Average", "synergy": "Synergy"}

    def _cov_chip(c: str) -> str:
        kind = "categorical" if str(cov_types.get(c)).lower() == "categorical" else None
        return f"`{c}`" + (f" _({kind})_" if kind else "")

    # ── Headline ────────────────────────────────────────────────
    _render_results_headline(results_view, metric_name)
    if target_name or outcome_name:
        bits = []
        if target_name:
            bits.append(f"**Target:** `{os.path.basename(str(target_name))}`")
        if outcome_name:
            bits.append(f"**Outcome:** `{outcome_name}`")
        st.caption("  ·  ".join(bits))
    st.caption(
        "**Formula:** "
        f"{_FORMULA_DISPLAY.get(formula.name, formula.name.title())}  ·  "
        "**Covariates:** "
        + (
            ", ".join(_cov_chip(c) for c in covariates_used)
            if covariates_used
            else "_none_"
        )
        + (
            "  ·  ℹ️ `mutual_info` ignores covariates"
            if results_view["objective_metric"] == "mutual_info" and covariates_used
            else ""
        )
    )
    missing_note = _covariate_missing_caption(results_view.get("covariate_missing"))
    if missing_note:
        st.caption(missing_note)
    _cfg_hash = results_view.get("config_hash")
    _test_reads = results_view.get("test_reads")
    if _cfg_hash or _test_reads is not None:
        bits = []
        if _cfg_hash:
            bits.append(f"**Config hash:** `{_cfg_hash}`")
        if _test_reads is not None:
            bits.append(f"**Test-set reads:** {int(_test_reads)}")
        st.caption("  ·  ".join(bits))
        if _test_reads is not None and int(_test_reads) > 20:
            st.caption(
                ":orange[The held-out set was scored on "
                f"{int(_test_reads)} distinct configurations.] Each one spends "
                "part of the out-of-sample guarantee; the headline p-value is "
                "optimistic by roughly that many comparisons."
            )
    artifacts_dir = results_view.get("artifacts_dir")
    if artifacts_dir:
        st.caption(f"📁 Job artifacts: `{artifacts_dir}`")
    st.divider()

    # ── Study selector + per-study detail ───────────────────────
    standalones = results_view.get("standalones") or {}
    study_options: list[tuple[str, str]] = [("cgi", "CGI (combined)")]
    for ch in _ALL_STANDALONE_CHANNELS:
        if standalones.get(ch):
            study_options.append((ch, f"{_CHANNEL_DISPLAY.get(ch, ch)} (standalone)"))

    if len(study_options) > 1:
        picked_key = st.radio(
            "Study detail",
            options=[k for k, _ in study_options],
            format_func=lambda k: dict(study_options)[k],
            horizontal=True,
            key="fusion_study_detail_pick",
        )
    else:
        picked_key = "cgi"

    study_view = results_view if picked_key == "cgi" else standalones.get(picked_key)
    if study_view is not None:
        _render_study_detail(
            study_view, engine, formula, metric_name, picked_key, covariates_used
        )

    st.divider()
    st.caption(
        "_The sections below are fixed at the **CGI study** and **cross-study** "
        "scope — they don't change with the study selector above (which only "
        "switches the per-study detail)._"
    )

    # ── Cross-study comparison (CGI vs standalones) ─────────────
    _render_cross_study_comparison(results_view, metric_name)

    # ── Comparator exposures ────────────────────────────────────
    _render_comparators(results_view, metric_name)
    _render_specificity_contrast(results_view)
    _render_raw_effects(results_view)
    _render_outer_splits(results_view)
    _render_outer_null(results_view)

    # ── Channel collinearity report ─────────────────────────────
    _render_collinearity_report(results_view)

    # ── Covariate impact panel ──────────────────────────────────
    _render_covariate_impact(results_view, metric_name)

    # ── Longitudinal exposure–decline terms ─────────────────────
    _render_decline_terms(results_view)

    # ── Composite map viewer ────────────────────────────────────
    _render_composite_map_viewer(results_view, engine)
    # TODO: enable once geofuse.cgi_generator.generate is implemented.
    with st.expander("Generate CGI Map", expanded=False):
        st.caption(
            "Planned: this study's CGI over a whole area, computed from its "
            "channels, radii, statistics, formula and weights on the same grid, "
            "so it can be mapped where no target sits. Not available yet."
        )
        st.button("Generate CGI Map", disabled=True, key="fusion_generate_cgi_map")

    # ── Mixed-effects post-hoc metrics CSV viewer ───────────────
    try:
        bundle_artifacts = results_view.get("artifacts_dir")
        if bundle_artifacts:
            _study_root = os.path.join(bundle_artifacts, "study_results")
        else:
            _study_root = os.path.join(output_dir, "fusion", "study_results")
        _active_label = (
            st.session_state.get("fusion_results_outcome_pick")
            if results.get("mode") == "multi"
            else None
        )

        # Filenames are ``mixedlm_metrics[__<outcome>][__<channel>].csv``: the
        # bare name is the CGI study, a channel suffix is that standalone's, and
        # a multi-outcome run puts the outcome label first. Splitting on "__"
        # recovers which study a file belongs to instead of pattern-replacing
        # the prefix, which labelled every standalone "CGI <channel>".
        def _study_of(fname: str) -> tuple[str, str] | None:
            parts = fname[: -len(".csv")].split("__")
            if parts[0] != "mixedlm_metrics":
                return None
            rest = parts[1:]
            channel = rest[-1] if rest and rest[-1] in _CHANNEL_DISPLAY else None
            outcome = "__".join(rest[: -1 if channel else None]) or None
            if _active_label is not None and outcome != _active_label:
                return None
            if _active_label is None and outcome is not None:
                return None
            if channel is None:
                return "cgi", "CGI (combined)"
            return channel, f"{_CHANNEL_DISPLAY[channel]} (standalone)"

        _csv_entries: list[tuple[str, str, str]] = []
        if os.path.isdir(_study_root):
            for _fn in sorted(os.listdir(_study_root)):
                if not _fn.startswith("mixedlm_metrics") or not _fn.endswith(".csv"):
                    continue
                _study = _study_of(_fn)
                if _study is None:
                    continue
                _csv_entries.append(
                    (_study[0], _study[1], os.path.join(_study_root, _fn))
                )

        # CGI first, then the channels in their canonical order.
        _order = {"cgi": 0, "gvi": 1, "veg": 2, "terrain": 3, "ndvi": 4}
        _csv_entries.sort(key=lambda e: _order.get(e[0], 99))

        if _csv_entries:
            st.divider()
            st.markdown("**Mixed-effects: all metrics across trial pools**")
            st.caption(
                "One tab per study — the combined CGI composite and each "
                "standalone single-channel study. Each pool's per-trial rows are "
                "followed by `__mean__`, `__ci_lo__`, `__ci_hi__`, and `__n__` "
                "summary rows."
            )

            _tabs = st.tabs([disp for _, disp, _ in _csv_entries])
            for _tab, (_, _, _path) in zip(_tabs, _csv_entries, strict=True):
                with _tab:
                    st.caption(f"Source: `{_path}`")
                    st.dataframe(pd.read_csv(_path), width="stretch")
    except Exception as _exc:  # pragma: no cover -- UI-only guard
        st.warning(f"Could not read mixedlm_metrics CSVs: {_exc}")

    # ── On-disk artifact index ──────────────────────────────────
    _render_artifact_index(results_view)


@st.fragment
def _render_target_preview(
    target_picked_path: str | None,
    tmp_target_path: str | None,
    is_vector_target: bool,
    is_raster_target: bool,
    preview_vector_gdf: "gpd.GeoDataFrame | None",
) -> None:
    """Target preview map, isolated in a fragment.

    Its own controls (value column / preview band) rerun only this fragment, and
    with the cached target read the whole preview stays cheap on unrelated edits.
    """
    if not (target_picked_path and tmp_target_path):
        st.info("Upload a target file to preview")
        return

    m_fusion_preview = folium.Map(location=[51.0447, -114.0719], zoom_start=10)
    try:
        if is_vector_target and preview_vector_gdf is not None:
            preview_gdf = sanitize_gdf_attributes_for_json(preview_vector_gdf)
            numeric_cols = preview_gdf.select_dtypes(
                include=[np.number]
            ).columns.tolist()
            geom_only = "— Outline only —"
            preview_pick = st.selectbox(
                "Preview value column",
                options=[geom_only] + numeric_cols,
                key="fusion_preview_value_column",
                help="Colour map features by this numeric column, or outline only.",
            )
            preview_feature = None if preview_pick == geom_only else preview_pick

            if preview_feature and preview_feature in preview_gdf.columns:
                vals = preview_gdf[preview_feature].dropna()
                if len(vals) > 0:
                    if not _add_outcome_geometry_preview(
                        m_fusion_preview, preview_gdf, preview_feature
                    ):
                        add_mixed_geojson_preview(m_fusion_preview, preview_gdf)
                else:
                    add_mixed_geojson_preview(m_fusion_preview, preview_gdf)
            else:
                add_mixed_geojson_preview(m_fusion_preview, preview_gdf)

            bounds = preview_gdf.total_bounds
            m_fusion_preview.fit_bounds(
                [[bounds[1], bounds[0]], [bounds[3], bounds[2]]]
            )

        elif is_raster_target:
            with rasterio.open(tmp_target_path) as src:
                n_bands_preview = src.count
            # Starts on the outcome band, then follows its own selection.
            # Clamped in case a later raster has fewer bands.
            _n_bands = max(1, n_bands_preview)
            _default(
                "fusion_preview_raster_band",
                min(int(st.session_state.get("fusion_target_band", 1)), _n_bands),
            )
            st.session_state["fusion_preview_raster_band"] = min(
                int(st.session_state["fusion_preview_raster_band"]), _n_bands
            )
            preview_band = st.number_input(
                "Preview band",
                min_value=1,
                max_value=_n_bands,
                help="Band shown on the map (can differ from the outcome band on the left).",
                key="fusion_preview_raster_band",
            )
            with rasterio.open(tmp_target_path) as src:
                n_bands = src.count
                pb = int(min(max(1, preview_band), n_bands))
                arr = src.read(pb)
                bounds_native = src.bounds
                src_crs = src.crs

                from rasterio.warp import transform_bounds

                bounds_4326 = transform_bounds(src_crs, "EPSG:4326", *bounds_native)

                valid_data = arr[(arr != src.nodata) & ~np.isnan(arr)]
                if len(valid_data) > 0:
                    vmin, vmax = np.percentile(valid_data, [2, 98])
                    norm_data = np.clip((arr - vmin) / (vmax - vmin), 0, 1)
                    cmap = plt.get_cmap("RdYlGn")
                    colored = cmap(norm_data)
                    mask = (arr == src.nodata) | np.isnan(arr)
                    colored[..., 3] = np.where(mask, 0, 0.7)

                    img_bytes = (colored * 255).astype(np.uint8)
                    im = PILImage.fromarray(img_bytes)
                    buff = io.BytesIO()
                    im.save(buff, format="PNG")
                    img_url = (
                        f"data:image/png;base64,"
                        f"{base64.b64encode(buff.getvalue()).decode()}"
                    )

                    folium.raster_layers.ImageOverlay(
                        image=img_url,
                        bounds=[
                            [bounds_4326[1], bounds_4326[0]],
                            [bounds_4326[3], bounds_4326[2]],
                        ],
                        opacity=0.7,
                    ).add_to(m_fusion_preview)

                    m_fusion_preview.fit_bounds(
                        [
                            [bounds_4326[1], bounds_4326[0]],
                            [bounds_4326[3], bounds_4326[2]],
                        ]
                    )
                    _add_fusion_vertical_scale_to_map(
                        m_fusion_preview, float(vmin), float(vmax)
                    )

        st_folium(
            m_fusion_preview,
            width="100%",
            height=400,
            key="fusion_preview_map",
            returned_objects=[],
        )
    except Exception as e:
        st.error(f"Preview error: {e}")


def render(output_dir: str) -> None:
    st.header("Metric Fusion & Optimization")

    MetricFusionEngine = _MetricFusionEngine

    if MetricFusionEngine is None:
        st.error("MetricFusionEngine module not found in geofuse/fusion.py")
        return

    # A re-run confirmed on a job card in the sidebar monitor lands here:
    # seed the form before any of its widgets instantiate.
    from services import get_job_store

    _consume_fusion_restart(get_job_store())

    if "fusion_engine" not in st.session_state:
        st.session_state.fusion_engine = None
    if "fusion_results" not in st.session_state:
        st.session_state.fusion_results = None
    if "fusion_outcome_columns" not in st.session_state:
        st.session_state.fusion_outcome_columns = []
    if "fusion_engines_by_target" not in st.session_state:
        st.session_state.fusion_engines_by_target = {}

    # ────────────────────────────────────────────────────────────
    # Loaded-results overview
    # ────────────────────────────────────────────────────────────
    # Rendered first so it survives the configuration early-returns below.
    _render_fusion_results_section(output_dir)

    # ────────────────────────────────────────────────────────────
    # ROW 1: Configuration (Left) | Preview (Right)
    # ────────────────────────────────────────────────────────────
    col_fusion_left, col_fusion_right = st.columns([1, 1])

    tmp_target_path = None
    target_mat = None
    is_vector_target = False
    is_raster_target = False
    target_layer_for_engine: str | int | None = None
    preview_vector_gdf: gpd.GeoDataFrame | None = None
    target_outcome_columns: list = []
    target_band = int(st.session_state.get("fusion_target_band", 1))
    multi_objective_requested = False
    target_display_name: str | None = None

    with col_fusion_left:
        st.subheader("Target Configuration")

        from file_picker import FT_VECTOR_OR_RASTER, path_to_dataset, pick_ordered_files

        target_file_entries = pick_ordered_files(
            "Pick Target File(s)",
            key="fusion_target_paths",
            file_types=FT_VECTOR_OR_RASTER,
            help_text=(
                "Pick one file for cross-sectional or long-format longitudinal "
                "runs, or multiple files (one per wave) for wide-format "
                "longitudinal. Drag-free reorder via ▲/▼ — first file is the "
                "baseline and drives the preview, outcome and covariate pickers."
            ),
        )
        target_picked_path: str | None = (
            target_file_entries[0]["path"] if target_file_entries else None
        )

        if target_picked_path and os.path.isfile(target_picked_path):
            target_mat = path_to_dataset(target_picked_path)
            tmp_target_path = target_mat.path
            is_vector_target = target_mat.is_vector
            is_raster_target = not target_mat.is_vector
            target_display_name = target_mat.display_name
            sig = (target_mat.path, os.path.getsize(target_mat.path))
            if st.session_state.get("fusion_target_upload_sig") != sig:
                st.session_state.fusion_target_upload_sig = sig
                st.session_state.fusion_outcome_columns = []

            if target_mat is not None:

                if is_vector_target:
                    try:
                        layers: list[str] = []
                        suf = Path(tmp_target_path).suffix.lower()
                        if suf in (".gpkg", ".zip"):
                            try:
                                layers = list_gpkg_layer_names(tmp_target_path)
                            except Exception:
                                layers = []
                        if len(layers) > 1:
                            _keep_valid("fusion_target_gpkg_layer", layers)
                            target_layer_for_engine = st.selectbox(
                                "Target layer",
                                options=layers,
                                key="fusion_target_gpkg_layer",
                                help="GeoPackage or archive layer containing geometries and attributes.",
                            )
                        elif len(layers) == 1:
                            target_layer_for_engine = layers[0]

                        rv_layer = None
                        if target_layer_for_engine is not None and suf in (
                            ".gpkg",
                            ".zip",
                        ):
                            rv_layer = target_layer_for_engine
                        preview_vector_gdf = _read_vector_for_ui(
                            tmp_target_path, layer=rv_layer
                        )
                        numeric_cols = preview_vector_gdf.select_dtypes(
                            include=[np.number]
                        ).columns.tolist()
                        fmt = vector_format_from_path(tmp_target_path)
                        layer_note = (
                            f" — layer **{layers[0]}**" if len(layers) == 1 else ""
                        )
                        st.info(
                            f"📍 Detected: **{fmt}** — "
                            f"{_geojson_geometry_summary(preview_vector_gdf)}"
                            f"{layer_note}"
                        )
                        if st.session_state.fusion_outcome_columns:
                            for i, col in enumerate(
                                st.session_state.fusion_outcome_columns
                            ):
                                row_l, row_r = st.columns([4, 1])
                                with row_l:
                                    st.text(f"Outcome {i + 1}: {col}")
                                with row_r:
                                    st.button(
                                        "❌",
                                        key=f"fusion_outcome_remove_{i}",
                                        help="Remove this outcome column",
                                        on_click=_remove_fusion_outcome_cb,
                                        args=(i,),
                                    )

                        remaining = [
                            c
                            for c in numeric_cols
                            if c not in st.session_state.fusion_outcome_columns
                        ]
                        if remaining:
                            st.selectbox(
                                "Add outcome column",
                                options=[_FUSION_OUTCOME_ADD_PLACEHOLDER] + remaining,
                                key="fusion_add_outcome_column",
                                on_change=_fusion_append_outcome_callback,
                                help="Each selection becomes one optimization target.",
                            )
                        elif not numeric_cols:
                            st.warning("No numeric columns found in this target.")
                        elif not st.session_state.fusion_outcome_columns:
                            st.warning("No numeric columns available to add.")

                        target_outcome_columns = list(
                            st.session_state.fusion_outcome_columns
                        )
                        nc_options = [
                            c for c in numeric_cols if c not in target_outcome_columns
                        ]
                        if target_outcome_columns and nc_options:
                            _keep_valid(
                                "fusion_negative_controls", nc_options, multi=True
                            )
                            st.multiselect(
                                "Negative-control outcomes",
                                options=nc_options,
                                key="fusion_negative_controls",
                                help=(
                                    "Outcome expected to share confounders with "
                                    "the target but not to be caused by greenery "
                                    "(e.g. grip strength for cognitive outcomes). "
                                    "Never tuned on: the finished composite is "
                                    "scored against it to show how much of the "
                                    "association is non-specific. "
                                    "Cross-sectional runs only."
                                ),
                            )
                            st.checkbox(
                                "Specificity contrast",
                                key="fusion_specificity_contrast",
                                disabled=not st.session_state.get(
                                    "fusion_negative_controls"
                                ),
                                help=(
                                    "Test, per negative control on the held-out "
                                    "entities, whether the composite is more "
                                    "specific than each primary comparator and the "
                                    "channel chosen on train+val: the difference in "
                                    "|β target| − |β control|, all four slopes "
                                    "refitted on each paired bootstrap resample. "
                                    "Repeated on every held-out split."
                                ),
                            )
                        taken = set(target_outcome_columns) | set(
                            (st.session_state.get("fusion_negative_controls") or [])
                            + (st.session_state.get("fusion_covariate_columns") or [])
                            + (
                                st.session_state.get("fusion_covariate_categorical")
                                or []
                            )
                        )
                        cmp_options = [c for c in numeric_cols if c not in taken]
                        if target_outcome_columns and cmp_options:
                            _keep_valid("fusion_comparators", cmp_options, multi=True)
                            st.multiselect(
                                "Comparator exposures",
                                options=cmp_options,
                                key="fusion_comparators",
                                help=(
                                    "Existing exposure columns to benchmark the "
                                    "composite against; never tuned. Each is "
                                    "scored on the composite's own held-out "
                                    "entities, covariates and objective, with a "
                                    "paired composite-vs-comparator test. "
                                    "Cross-sectional runs only."
                                ),
                            )
                        picked_cmps = list(
                            st.session_state.get("fusion_comparators") or []
                        )
                        if picked_cmps:
                            _keep_valid(
                                "fusion_comparators_primary", picked_cmps, multi=True
                            )
                            st.multiselect(
                                "Primary comparators",
                                options=picked_cmps,
                                key="fusion_comparators_primary",
                                help=(
                                    "The pre-specified comparators the paired "
                                    "tests' Holm correction runs over; the others "
                                    "are reported as descriptive. Empty = all."
                                ),
                            )
                        weight_options = [_NO_WEIGHT_COLUMN] + [
                            c for c in numeric_cols if c not in target_outcome_columns
                        ]
                        if target_outcome_columns and len(weight_options) > 1:
                            _keep_valid("fusion_weight_column", weight_options)
                            st.selectbox(
                                "Sampling weight column",
                                options=weight_options,
                                key="fusion_weight_column",
                                help=(
                                    "Sampling or analytic weights: every held-out "
                                    "result is also reported weighted by this "
                                    "column, next to the unweighted one. The "
                                    "search stays unweighted."
                                ),
                            )
                        if len(target_outcome_columns) > 1:
                            _default("fusion_multi_objective_run", False)
                            multi_objective_requested = st.checkbox(
                                "Multi-objective optimization run",
                                help="Joint multi-objective optimization (currently runs sequentially).",
                                key="fusion_multi_objective_run",
                            )
                    except Exception as e:
                        st.error(f"Error loading vector target: {e}")
                        tmp_target_path = None
                        target_mat = None
                        preview_vector_gdf = None
                        is_vector_target = False
                        is_raster_target = False

                elif is_raster_target:
                    try:
                        with rasterio.open(tmp_target_path) as src:
                            n_bands = src.count
                        st.info(f"🗺️ Detected: **GeoTIFF** with {n_bands} band(s)")
                        _default("fusion_target_band", 1)
                        st.session_state["fusion_target_band"] = min(
                            int(st.session_state["fusion_target_band"]), n_bands
                        )
                        target_band = st.number_input(
                            "Outcome band",
                            min_value=1,
                            max_value=n_bands,
                            help="Raster band used as the outcome surface.",
                            key="fusion_target_band",
                        )
                    except Exception as e:
                        st.error(f"Error loading GeoTIFF: {e}")
                        tmp_target_path = None
                        target_mat = None
                        is_raster_target = False

    with col_fusion_right:
        st.subheader("Target Preview")
        _render_target_preview(
            target_picked_path,
            tmp_target_path,
            bool(is_vector_target),
            bool(is_raster_target),
            preview_vector_gdf if is_vector_target else None,
        )

    # ────────────────────────────────────────────────────────────
    # SECTION 2 — Optimization setup
    # ────────────────────────────────────────────────────────────
    st.divider()
    opt_state = _render_optimization_setup_panel(
        preview_vector_gdf if is_vector_target else None,
        target_outcome_columns,
        target_file_entries=target_file_entries,
    )
    if opt_state is None:
        # No run mode picked yet — bail out so downstream sections don't
        # render with empty discovery state.
        return
    is_longitudinal = opt_state["is_longitudinal"]
    year_aware = is_longitudinal or opt_state["cross_sectional_date_on"]

    # ────────────────────────────────────────────────────────────
    # SECTION 3 — Metric file assignment
    # ────────────────────────────────────────────────────────────
    st.divider()
    metric_state = _render_metric_assignment_panel(
        opt_state["discovered_waves"],
        year_aware=year_aware,
    )
    if metric_state is None:
        return

    # Legacy variables submission still reads — derived from metric_state.
    gvi_buffer_min_m = metric_state["gvi_buffer_min"]
    gvi_buffer_max_m = metric_state["gvi_buffer_max"]
    gvi_buffer_step_m = metric_state["gvi_buffer_step"]
    ndvi_buffer_min_m = metric_state["ndvi_buffer_min"]
    ndvi_buffer_max_m = metric_state["ndvi_buffer_max"]
    ndvi_buffer_step_m = metric_state["ndvi_buffer_step"]
    gvi_ladder_spacing = metric_state.get("gvi_ladder_spacing", "linear")
    gvi_ladder_rungs = int(metric_state.get("gvi_ladder_rungs", 15))
    ndvi_ladder_spacing = metric_state.get("ndvi_ladder_spacing", "linear")
    ndvi_ladder_rungs = int(metric_state.get("ndvi_ladder_rungs", 15))
    buffer_extent_m = float(max(gvi_buffer_max_m, ndvi_buffer_max_m))

    # ── Metric-download defaults ────────────────────────────────
    ndvi_auto_start = date(2023, 6, 1)
    ndvi_auto_end = date(2023, 9, 30)
    cache_metrics = False
    ndvi_resolution_m = None
    gvi_grid_spacing_m = None

    # ────────────────────────────────────────────────────────────
    # SECTION 4 — Study details (form)
    # ────────────────────────────────────────────────────────────
    st.divider()

    # Attribute columns the user can pick as covariates — numeric columns are
    # used as-is; categorical (object / category / bool, or numeric-coded ones
    # the user tags) are one-hot encoded by the engine. ``categorical_candidates``
    # pre-marks the genuinely non-numeric columns.
    available_covariates: list[str] = []
    categorical_candidates: list[str] = []
    if is_vector_target and preview_vector_gdf is not None:
        outcome_set = set(target_outcome_columns)
        try:
            geom_name = preview_vector_gdf.geometry.name
        except Exception:
            geom_name = "geometry"

        def _num_cat(frame) -> tuple[set[str], set[str]]:
            num = set(frame.select_dtypes(include=[np.number]).columns)
            cat = set(
                frame.select_dtypes(include=["object", "category", "bool"]).columns
            )
            return num, cat

        numeric_set, categorical_set = _num_cat(preview_vector_gdf)
        wide_files = opt_state.get("wide_files") or []
        if is_longitudinal and opt_state.get("intake_mode") == "wide" and wide_files:
            common_num: set[str] | None = None
            common_cat: set[str] | None = None
            for wf in wide_files:
                try:
                    _frame = _read_vector_head(wf["path"], _file_sig(wf["path"]))
                except Exception:
                    continue
                _n, _c = _num_cat(_frame)
                common_num = _n if common_num is None else common_num & _n
                common_cat = _c if common_cat is None else common_cat & _c
            if common_num is not None:
                numeric_set = (common_num & numeric_set) or common_num
            if common_cat is not None:
                categorical_set = (common_cat & categorical_set) or common_cat

        def _ok(c: str) -> bool:
            return c not in outcome_set and c != geom_name

        numeric_cols = sorted(c for c in numeric_set if _ok(c))
        categorical_cols = sorted(c for c in categorical_set if _ok(c))
        available_covariates = sorted(set(numeric_cols) | set(categorical_cols))
        categorical_candidates = categorical_cols

    # Only render polygon-only controls when the target carries polygons.
    is_polygon_target_ui = False
    if is_vector_target and preview_vector_gdf is not None:
        try:
            gt = preview_vector_gdf.geometry.geom_type
            is_polygon_target_ui = bool(gt.isin(["Polygon", "MultiPolygon"]).any())
        except Exception:
            is_polygon_target_ui = False

    with st.container():
        study_state = _render_study_details_panel(
            is_longitudinal=is_longitudinal,
            available_covariates=available_covariates,
            is_polygon_target=is_polygon_target_ui,
            is_vector_target=bool(is_vector_target),
            categorical_candidates=categorical_candidates,
        )
        st.divider()
        _fus_run_spacer, _fus_run_col = st.columns([2.2, 1])
        with _fus_run_col:
            fusion_run_clicked = st.button(
                "🚀 Run Fusion Optimization",
                type="primary",
                width="stretch",
                key="fusion_form_run_submit",
            )

    # Pull study-state values into the legacy local names the submission
    # block below still reads.
    cgi_formula = study_state["cgi_formula"]
    covariate_columns = study_state["covariate_columns"]
    covariate_types = study_state.get("covariate_types") or {}
    categorical_missing_param = str(
        study_state.get("categorical_missing", _fs_default("categorical_missing"))
    )
    moderator_columns_param = list(study_state.get("moderator_columns") or [])
    # Picked in the target section, so read from state; a control cannot also
    # be an outcome of this job.
    negative_controls_param = (
        [
            c
            for c in (st.session_state.get("fusion_negative_controls") or [])
            if c not in target_outcome_columns
        ]
        if is_vector_target
        else []
    )
    specificity_contrast_param = bool(
        st.session_state.get("fusion_specificity_contrast") and negative_controls_param
    )
    # Comparators, also picked in the target section. One that has since become
    # an outcome, a covariate or a control is refused at submit.
    comparators_param = (
        list(st.session_state.get("fusion_comparators") or [])
        if is_vector_target
        else []
    )
    comparators_primary_param = [
        c
        for c in (st.session_state.get("fusion_comparators_primary") or [])
        if c in comparators_param
    ] or None
    # The weight column, also picked in the target section; a study re-run
    # from a run file keeps the one it recorded.
    weight_pick = st.session_state.get("fusion_weight_column")
    weight_column_param = (
        (None if weight_pick in (None, _NO_WEIGHT_COLUMN) else str(weight_pick))
        if is_vector_target
        else None
    )
    # Memory a quadratic objective needs at this target's size, refused when
    # it exceeds the machine's RAM unless the user ticked the override.
    objective_size = _gf_settings.objective_size_check(
        study_state["objective_metric"],
        len(preview_vector_gdf) if preview_vector_gdf is not None else 0,
        _physical_memory_bytes(),
    )
    if objective_size is not None and st.session_state.get(
        "fusion_allow_large_objective"
    ):
        objective_size = ("warn", objective_size[1])
    taken_cols = {
        *target_outcome_columns,
        *(covariate_columns or []),
        *negative_controls_param,
    }
    comparator_clash = sorted(c for c in comparators_param if c in taken_cols)
    exposure_iqr_param = study_state.get("exposure_iqr")
    objective_metric = study_state["objective_metric"]
    test_size = study_state["test_size"]
    split_seed = int(study_state.get("split_seed", 42))
    n_bins = study_state["n_bins"]
    resume_existing_study = study_state["resume_existing_study"]
    run_standalones = study_state["run_standalones"]
    lon_random_slope = study_state["mixedlm_random_slope"]
    lon_include_time_fixed = study_state["mixedlm_time_fixed"]
    lon_decline_between = study_state.get("decline_average_exposure", False)
    lon_decline_within = study_state.get("decline_exposure_change", False)
    lon_association_target = study_state.get("association_target", "level")
    lon_wave_fe = study_state.get("include_wave_fixed_effects", True)
    lon_area_col = study_state.get("area_id_col") or None
    cgi_grid_spacing_m_param = study_state.get("cgi_grid_spacing_m")
    exposure_params = {
        k: study_state.get(k, _fs_default(k))
        for k in (
            "exposure_kernel",
            "exposure_radius_m",
            "exposure_plateau_m",
            "exposure_sigma_m",
        )
    }
    whole_grid_scaling_param = bool(study_state.get("whole_grid_scaling", False))
    area_balanced_split_param = bool(study_state.get("area_balanced_split", False))
    residualize_method_param = str(study_state.get("residualize_method", "linear"))
    search_scoring_method_param = str(
        study_state.get("search_scoring_method", "mom_em3")
    )
    spatial_adjust_method_param = str(study_state.get("spatial_adjust_method", "none"))
    spatial_adjust_df_param = study_state.get("spatial_adjust_df")
    if spatial_adjust_df_param is None:
        spatial_adjust_df_param = _gf_settings.spatial_df_candidates(study_state)
    spatial_adjust_eps_m_param = study_state.get("spatial_adjust_eps_m")
    spatial_split_param = bool(study_state.get("spatial_split", False))
    spatial_block_size_m_param = study_state.get("spatial_block_size_m")
    spatial_split_mode_param = str(study_state.get("spatial_split_mode", "stripe"))
    n_spatial_blocks_param = study_state.get("n_spatial_blocks")
    channel_set_param = str(study_state.get("channel_set", "ndvi + gvi"))
    index_form_param = str(study_state.get("index_form", "sweep"))
    sweep_splits_param = int(study_state.get("sweep_splits", 40))
    outer_splits_param = int(study_state.get("outer_splits", 1))
    outer_comparators_param = str(study_state.get("outer_comparators", "primary"))
    discovery_reps_param = int(study_state.get("discovery_reps", 5))
    discovery_shuffles_param = int(study_state.get("discovery_shuffles", 12))
    gain_splits_param = int(study_state.get("gain_splits", 20))
    null_calibration_runs_param = int(study_state.get("null_calibration_runs", 16))
    posterior_draws_param = int(study_state.get("posterior_draws", 800))
    posterior_warmup_param = int(
        study_state.get("posterior_warmup", posterior_draws_param)
    )
    posterior_chains_param = int(study_state.get("posterior_chains", 4))
    radius_prior_param = str(study_state.get("radius_prior", "rungs"))
    gvi_min_coverage_param = float(
        study_state.get("gvi_min_coverage", _fs_default("gvi_min_coverage"))
    )
    check_collinearity_param = bool(study_state.get("check_collinearity", False))
    vif_threshold_param = float(study_state.get("vif_threshold", 10.0))
    drop_collinear_channels_param = bool(
        study_state.get("drop_collinear_channels", False)
    )

    # ────────────────────────────────────────────────────────────
    # Run controls and progress
    # ────────────────────────────────────────────────────────────
    st.divider()

    col_run2, col_run3 = st.columns([1, 1])
    with col_run2:
        if st.session_state.fusion_results:
            if st.button(
                "Export per-entity CGI",
                width="stretch",
                key="fusion_export",
                help=(
                    "The table the run wrote: one row per target entity with "
                    "the sampled channels and the composite CGI."
                ),
            ):
                bundle, _eng = _fusion_resolve_active_bundle()
                table = (bundle or {}).get("entity_table_path")
                if table and os.path.isfile(table):
                    st.success(f"Per-entity CGI table: `{table}`")
                    st.caption(
                        "Columns: `polygon_id` (polygon targets), `target`, the "
                        "sampled channels, `composite`, `n_samples`; geometries "
                        "from the target file. GeoPackage layer `cgi`."
                    )
                else:
                    st.error(
                        "This run has no per-entity table on disk. Runs write "
                        "`composite_entities.gpkg` beside the composite GeoTIFF; "
                        "re-run to produce it."
                    )
    with col_run3:
        if st.session_state.fusion_results:
            st.button(
                "🔄 Reset",
                width="stretch",
                key="fusion_reset",
                on_click=_clear_fusion_results_cb,
            )

    if fusion_run_clicked:
        # ── Basic validation ────────────────────────────────
        if not target_picked_path or not tmp_target_path:
            st.error("❌ Please upload a target file")
        elif is_vector_target and not target_outcome_columns:
            st.error(
                "❌ Add at least one outcome column from the vector target attributes."
            )
        elif (
            gvi_buffer_min_m > gvi_buffer_max_m or ndvi_buffer_min_m > ndvi_buffer_max_m
        ):
            st.error(
                "❌ Each modality's minimum buffer must be less than or equal to its maximum buffer."
            )
        elif not metric_state["coverage_complete"]:
            for _err in metric_state["coverage_errors"]:
                st.error(f"❌ {_err}")
        elif objective_size is not None and objective_size[0] == "refuse":
            st.error(f"❌ {objective_size[1]}")
        elif comparator_clash:
            st.error(
                "❌ A comparator cannot also be an outcome, a covariate or a "
                "negative control: " + ", ".join(f"`{c}`" for c in comparator_clash)
            )
        else:
            if objective_size is not None:
                st.warning(objective_size[1])
            # ── Build LongitudinalSpec (or None) ────────
            from geofuse.longitudinal import LongitudinalSpec as _LonSpec
            from geofuse.longitudinal import validate_spec as _validate_lon_spec

            def _per_wave_file_map(
                channel_files: list[tuple[str, list]],
            ) -> dict[str, str]:
                """Flatten [(path, [waves])] to {wave: path}."""
                out: dict[str, str] = {}
                for fp, assigned in channel_files:
                    for w in assigned:
                        out[str(w)] = fp
                return out

            longitudinal_spec_payload: dict | None = None
            veg_path: str | None = None
            ndvi_path: str | None = None
            spec_errs: list[str] = []

            if is_longitudinal:
                intake = opt_state["intake_mode"]
                wave_labels = tuple(opt_state["discovered_waves"])
                gvi_per_wave = _per_wave_file_map(metric_state["gvi_files"])
                ndvi_per_wave = _per_wave_file_map(metric_state["ndvi_files"])
                # GVI multi-band raster (or vector) fills both veg + terrain
                # channels for each wave; the engine's per-channel loader
                # picks the right band based on the channel name.
                greenery_files = {
                    "veg": dict(gvi_per_wave),
                    "terrain": dict(gvi_per_wave),
                    "ndvi": dict(ndvi_per_wave),
                }
                if intake == "wide":
                    wide_files = opt_state["wide_files"]
                    if len(wide_files) < 1:
                        spec_errs.append(
                            "Wide-mode longitudinal requires at least one per-wave file."
                        )
                    if wide_files:
                        # Use the first file's column choices as canonical;
                        # the runner reads each per-wave file as-is and the
                        # engine joins on these names.
                        canonical_entity = wide_files[0]["entity_col"]
                        canonical_date = wide_files[0]["date_col"]
                        mismatches = [
                            wf["wave_label"]
                            for wf in wide_files[1:]
                            if wf["entity_col"] != canonical_entity
                            or wf["date_col"] != canonical_date
                        ]
                        if mismatches:
                            st.warning(
                                "⚠️ Wide-mode files use mixed column names; "
                                "first file's columns ({}, {}) are canonical. "
                                "Mismatched waves: {}".format(
                                    canonical_entity,
                                    canonical_date,
                                    ", ".join(mismatches),
                                )
                            )
                        target_files_per_wave = {
                            wf["wave_label"]: wf["path"] for wf in wide_files
                        }
                        # Intake uses the canonical pair; keeping each file's
                        # own choice lets the setup form be restored exactly.
                        target_columns_per_wave = {
                            wf["wave_label"]: {
                                "entity_col": wf["entity_col"],
                                "date_col": wf["date_col"],
                            }
                            for wf in wide_files
                        }
                        entity_id_col = canonical_entity
                        date_col_eff = canonical_date
                    else:
                        target_files_per_wave = {}
                        target_columns_per_wave = {}
                        entity_id_col = ""
                        date_col_eff = ""
                    wave_col_eff: str | None = None
                else:
                    target_files_per_wave = {}
                    entity_id_col = opt_state["entity_id_col"] or ""
                    date_col_eff = opt_state["date_col"] or ""
                    wave_col_eff = opt_state["wave_col"]

                # Year-keyed assignment: wave labels are the calendar years and
                # each row's wave comes from its own measurement date, so no
                # wave column is consulted.
                assign_by_year = bool(opt_state.get("assign_by_year"))
                if assign_by_year:
                    wave_col_eff = None

                spec = _LonSpec(
                    intake_mode=intake,  # type: ignore[arg-type]
                    entity_id_col=entity_id_col,
                    wave_labels=wave_labels,
                    wave_col=wave_col_eff,
                    date_col=date_col_eff or "measurement_date",
                    greenery_files=greenery_files,
                    target_files_per_wave=target_files_per_wave,
                    target_columns_per_wave=target_columns_per_wave,
                    scoring_metric=objective_metric,
                    include_time_fixed_effect=lon_include_time_fixed,
                    random_slope_time=lon_random_slope,
                    association_target=str(lon_association_target),
                    include_wave_fixed_effects=bool(lon_wave_fe),
                    area_id_col=lon_area_col,
                    decline_average_exposure=bool(lon_decline_between),
                    decline_exposure_change=bool(lon_decline_within),
                    derive_wave_from_date=assign_by_year,
                )
                spec_errs += _validate_lon_spec(spec)
                if spec_errs:
                    st.error(
                        "Mixed-effects spec is invalid:\n- " + "\n- ".join(spec_errs)
                    )
                    st.stop()
                longitudinal_spec_payload = spec.to_payload()

            elif opt_state["cross_sectional_date_on"]:
                # Year-aware cross-sectional: same per-wave cache pipeline
                # as longitudinal, but with an OLS scoring metric and a
                # synthesised entity/year column derived in the runner.
                wave_labels = tuple(opt_state["discovered_waves"])
                gvi_per_wave = _per_wave_file_map(metric_state["gvi_files"])
                ndvi_per_wave = _per_wave_file_map(metric_state["ndvi_files"])
                greenery_files = {
                    "veg": dict(gvi_per_wave),
                    "terrain": dict(gvi_per_wave),
                    "ndvi": dict(ndvi_per_wave),
                }
                spec = _LonSpec(
                    intake_mode="long",  # type: ignore[arg-type]
                    entity_id_col="_gf_entity",
                    wave_labels=wave_labels,
                    wave_col="_gf_year",
                    date_col=opt_state["date_col"] or "",
                    greenery_files=greenery_files,
                    target_files_per_wave={},
                    scoring_metric=objective_metric,
                    derive_wave_from_date=True,
                )
                spec_errs = _validate_lon_spec(spec)
                if spec_errs:
                    st.error(
                        "Year-aware cross-sectional spec is invalid:\n- "
                        + "\n- ".join(spec_errs)
                    )
                    st.stop()
                longitudinal_spec_payload = spec.to_payload()

            else:
                # Plain cross-sectional: one file per channel goes directly
                # to the runner's veg_path / ndvi_path; no spec.
                if metric_state["gvi_files"]:
                    veg_path = metric_state["gvi_files"][0][0]
                if metric_state["ndvi_files"]:
                    ndvi_path = metric_state["ndvi_files"][0][0]

            # ── Configuration summary ───────────────────
            fusion_multi_objective = (
                multi_objective_requested
                if is_vector_target and len(target_outcome_columns) > 1
                else False
            )
            with st.expander("Configuration Summary", expanded=True):
                st.write(f"**Target:** {target_display_name or 'unknown'}")
                if is_vector_target:
                    st.write(
                        "**Outcomes:** "
                        + ", ".join(f"`{c}`" for c in target_outcome_columns)
                    )
                    if len(target_outcome_columns) > 1:
                        st.write(
                            "**Multi-objective optimization run:** "
                            f"{'Yes' if fusion_multi_objective else 'No'} "
                            "(joint optimization not available yet)"
                        )
                else:
                    st.write(
                        "**Outcome band:** "
                        f"{int(st.session_state.get('fusion_target_band', target_band))}"
                    )
                st.write(
                    f"**Run mode:** {opt_state['run_mode']}"
                    + (
                        f" · intake = `{opt_state['intake_mode']}`"
                        if is_longitudinal
                        else ""
                    )
                )
                if opt_state["discovered_waves"]:
                    st.write(
                        "**Discovered years / waves:** "
                        + ", ".join(f"`{w}`" for w in opt_state["discovered_waves"])
                    )
                for ch_name, lo_m, hi_m, step_m, spacing_m, rungs_m in (
                    (
                        "GVI",
                        gvi_buffer_min_m,
                        gvi_buffer_max_m,
                        gvi_buffer_step_m,
                        gvi_ladder_spacing,
                        gvi_ladder_rungs,
                    ),
                    (
                        "NDVI",
                        ndvi_buffer_min_m,
                        ndvi_buffer_max_m,
                        ndvi_buffer_step_m,
                        ndvi_ladder_spacing,
                        ndvi_ladder_rungs,
                    ),
                ):
                    detail = (
                        f"log-spaced, {rungs_m} rungs"
                        if spacing_m == "log"
                        else f"step {step_m}"
                    )
                    st.write(f"**{ch_name} buffers (m):** {lo_m} – {hi_m} ({detail})")
                if negative_controls_param:
                    st.write(
                        "**Negative controls:** "
                        + ", ".join(f"`{c}`" for c in negative_controls_param)
                    )
                if comparators_param:
                    st.write(
                        "**Comparators:** "
                        + ", ".join(
                            f"`{c}`"
                            + (
                                " (primary)"
                                if c in (comparators_primary_param or comparators_param)
                                else ""
                            )
                            for c in comparators_param
                        )
                    )
                st.write(f"**Extent padding (m):** {buffer_extent_m}")
                st.write(
                    f"**Discovery:** {channel_set_param}, form "
                    f"{index_form_param}, {sweep_splits_param} sweep splits, "
                    f"{radius_prior_param}-based radius prior, "
                    f"{test_size*100:.0f}% test set"
                )
                st.write(
                    f"**Validation:** {discovery_reps_param}×"
                    f"{discovery_shuffles_param} discovery replicates · "
                    f"{gain_splits_param} gain splits · "
                    f"{null_calibration_runs_param} null refits · "
                    f"{posterior_chains_param}×{posterior_draws_param} draws"
                )

            from services import get_job_executor, get_job_store

            store = get_job_store()
            executor = get_job_executor()

            job_target_band = int(
                st.session_state.get("fusion_target_band", target_band)
            )
            target_geom_sha = (
                geometry_sha256(preview_vector_gdf)
                if is_vector_target and preview_vector_gdf is not None
                else None
            )

            # Canonical run configuration — every ``run_fusion`` setting that
            # isn't a file path or runtime object. Recorded verbatim and seeded
            # back into the form on re-run (see ``_FUSION_RUN_CONFIG_KEYS`` /
            # ``_seed_fusion_form``) so a re-run can never silently fall back
            # to a default for a forgotten setting.
            run_config = {
                "buffer_meters": float(buffer_extent_m),
                "gvi_buffer_min_m": float(gvi_buffer_min_m),
                "gvi_buffer_max_m": float(gvi_buffer_max_m),
                "gvi_buffer_step_m": float(gvi_buffer_step_m),
                "ndvi_buffer_min_m": float(ndvi_buffer_min_m),
                "ndvi_buffer_max_m": float(ndvi_buffer_max_m),
                "ndvi_buffer_step_m": float(ndvi_buffer_step_m),
                "gvi_ladder_spacing": str(gvi_ladder_spacing),
                "gvi_ladder_rungs": int(gvi_ladder_rungs),
                "ndvi_ladder_spacing": str(ndvi_ladder_spacing),
                "ndvi_ladder_rungs": int(ndvi_ladder_rungs),
                "ndvi_resolution_m": ndvi_resolution_m,
                "gvi_grid_spacing_m": gvi_grid_spacing_m,
                "n_bins": int(n_bins),
                "cache_metrics": bool(cache_metrics),
                "test_size": float(test_size),
                "split_seed": int(split_seed),
                "objective_metric": objective_metric,
                "residualize_method": residualize_method_param,
                **{
                    k: study_state.get(k, _fs_default(k))
                    for k in (
                        "residualize_spline_df",
                        "residualize_spline_min_unique",
                        "exposure_response_spline_df",
                    )
                },
                "search_scoring_method": search_scoring_method_param,
                "ndvi_start_date": ndvi_auto_start.isoformat(),
                "ndvi_end_date": ndvi_auto_end.isoformat(),
                "ndvi_project_id": None,
                "multi_objective_requested": fusion_multi_objective,
                "target_display_name": target_display_name,
                "resume_existing_study": resume_existing_study,
                "cgi_formula": cgi_formula,
                "covariate_columns": list(covariate_columns or []),
                "covariate_types": dict(covariate_types or {}),
                "categorical_missing": categorical_missing_param,
                "moderator_columns": list(moderator_columns_param),
                "negative_controls": negative_controls_param,
                "specificity_contrast": specificity_contrast_param,
                "comparators": comparators_param,
                "comparators_primary": comparators_primary_param,
                "exposure_iqr": (
                    float(exposure_iqr_param) if exposure_iqr_param else None
                ),
                # One standalone per channel of the set the job runs, so the
                # monitor's step list matches the channels actually studied.
                "standalone_channels": (
                    list(_CHANNEL_SETS[channel_set_param]) if run_standalones else []
                ),
                "longitudinal_spec_payload": longitudinal_spec_payload,
                **exposure_params,
                "cgi_grid_spacing_m": (
                    int(cgi_grid_spacing_m_param)
                    if cgi_grid_spacing_m_param is not None
                    else None
                ),
                # Composite [0, 1] scaling: user-chosen for vector targets;
                # raster targets keep the long-standing normalized output.
                "whole_grid_scaling": (
                    bool(whole_grid_scaling_param) if is_vector_target else True
                ),
                "write_composite_map": bool(
                    study_state.get("write_composite_map", False)
                ),
                "area_balanced_split": (
                    area_balanced_split_param if is_polygon_target_ui else False
                ),
                # Spatial-confounding adjustment applies to vector targets only.
                "spatial_adjust_method": (
                    spatial_adjust_method_param if is_vector_target else "none"
                ),
                # Always a value: the runner reads a missing one as a job
                # recorded before the select setting existed.
                "spatial_adjust_select": study_state.get(
                    "spatial_adjust_select", _fs_default("spatial_adjust_select")
                ),
                "spatial_adjust_df": list(spatial_adjust_df_param),
                "spatial_adjust_eps_m": (
                    spatial_adjust_eps_m_param if is_vector_target else None
                ),
                **{
                    k: study_state.get(k, _fs_default(k))
                    for k in (
                        "spatial_adjust_criterion",
                        "spatial_adjust_neighbours",
                        "spatial_adjust_knots_min",
                        "spatial_adjust_knots_max",
                        "spatial_paired_smooth",
                        "spatial_adjust_scale_m",
                        "spatial_adjust_min_component",
                        "spatial_tune_scale_m",
                        "spatial_tune_method",
                        "spatial_tune_select",
                        "spatial_plus_groups_column",
                        "spatial_plus_k",
                        "spatial_plus_criterion",
                        "spatial_plus_checks",
                        "spatial_plus_step1_covariates",
                        "spatial_select_scales_m",
                        "spatial_select_criterion",
                        "spatial_select_controls",
                    )
                },
                # Spatial block validation applies to vector targets only;
                # raster targets keep the row-level stratified split.
                "spatial_split": (
                    bool(spatial_split_param) if is_vector_target else False
                ),
                "spatial_block_size_m": (
                    spatial_block_size_m_param if is_vector_target else None
                ),
                "spatial_split_mode": (
                    spatial_split_mode_param
                    if is_vector_target and spatial_split_param
                    else "stripe"
                ),
                "n_spatial_blocks": (
                    n_spatial_blocks_param if is_vector_target else None
                ),
                "channel_set": channel_set_param,
                "index_form": index_form_param,
                "sweep_splits": int(sweep_splits_param),
                "outer_splits": int(outer_splits_param),
                "outer_comparators": outer_comparators_param,
                "discovery_reps": int(discovery_reps_param),
                "discovery_shuffles": int(discovery_shuffles_param),
                "gain_splits": int(gain_splits_param),
                "null_calibration_runs": int(null_calibration_runs_param),
                "posterior_draws": int(posterior_draws_param),
                "posterior_warmup": int(posterior_warmup_param),
                "posterior_chains": int(posterior_chains_param),
                **{
                    k: study_state.get(k, _fs_default(k))
                    for k in (
                        "synergy_warm_start",
                        "outer_warm_start",
                        "outer_posterior_draws",
                        "outer_posterior_warmup",
                        "outer_posterior_chains",
                        "outer_report",
                        "outer_null_runs",
                        "outer_null_kind",
                        "outer_null_group",
                        "outer_null_stop_after",
                        "outer_null_stop_low",
                        "outer_null_stop_high",
                        "outer_null_workers",
                        "fixed_iqr",
                        "weight_search",
                    )
                },
                "weight_column": weight_column_param,
                "radius_prior": radius_prior_param,
                "gvi_min_coverage": gvi_min_coverage_param,
                "check_collinearity": bool(check_collinearity_param),
                "vif_threshold": float(vif_threshold_param),
                "drop_collinear_channels": drop_collinear_channels_param,
            }
            _missing = [k for k in _FUSION_RUN_CONFIG_KEYS if k not in run_config]
            if _missing:
                raise RuntimeError(
                    f"run_config is missing keys {_missing}; refusing to submit a "
                    "job whose settings wouldn't round-trip on restart."
                )

            if st.session_state.get("fusion_clear_preaggr"):
                stale = caches.greenery_cache_files(output_dir)
                if stale:
                    n, freed = caches.remove_files(stale)
                    st.info(
                        f"Cleared {n} cache file(s), freed {freed / 1024**2:.0f} MB."
                    )

            fusion_record = store.submit(
                type="fusion",
                name=os.path.splitext(target_display_name)[0],
                params={
                    # Run settings — replayed verbatim on restart.
                    **run_config,
                    # File references + UI metadata — re-resolved on restart.
                    "is_vector_target": is_vector_target,
                    "outcome_columns": list(target_outcome_columns),
                    "target_band": job_target_band,
                    "target_layer": target_layer_for_engine,
                    "geometry_sha256": target_geom_sha,
                    "target_path": tmp_target_path,
                    "target_fingerprint": file_size_mtime_fingerprint(tmp_target_path),
                    # Canonical metric paths persisted under the UI-side
                    # names (``gvi_*`` / ``ndvi_*``); the runner reads them
                    # as ``veg_path`` / ``ndvi_path`` (legacy naming).
                    "gvi_path": veg_path,
                    "gvi_fingerprint": file_size_mtime_fingerprint(veg_path),
                    "ndvi_path": ndvi_path,
                    "ndvi_fingerprint": file_size_mtime_fingerprint(ndvi_path),
                    "has_api_key": False,
                    "metric_mode": "Upload Files",
                },
            )
            # Attach per-wave file fingerprints to the spec payload so the
            # restart panel can detect drift on individual per-wave files.
            if longitudinal_spec_payload is not None:
                _fps: dict[str, dict[str, str]] = {
                    "target": {},
                    "veg": {},
                    "terrain": {},
                    "ndvi": {},
                }
                for _w, _p in (
                    longitudinal_spec_payload.get("target_files_per_wave") or {}
                ).items():
                    _fps["target"][_w] = file_size_mtime_fingerprint(_p)
                for _ch in ("veg", "terrain", "ndvi"):
                    for _w, _p in (
                        longitudinal_spec_payload.get("greenery_files", {}).get(_ch)
                        or {}
                    ).items():
                        _fps[_ch][_w] = file_size_mtime_fingerprint(_p)
                fusion_record.params.setdefault(
                    "longitudinal_spec_payload", longitudinal_spec_payload
                )
                fusion_record.params["longitudinal_spec_payload"][
                    "__file_fingerprints__"
                ] = _fps
            executor.submit_fusion_subprocess(
                fusion_record,
                dict(
                    # File / runtime args (re-resolved each run); the rest of the
                    # settings ride in verbatim via ``**run_config``.
                    target_path=tmp_target_path,
                    target_features_geojson=(
                        tuple(target_outcome_columns) if is_vector_target else ()
                    ),
                    target_band=job_target_band if is_raster_target else 1,
                    target_layer=(
                        target_layer_for_engine if is_vector_target else None
                    ),
                    target_cleanup_dir=(target_mat.cleanup_dir if target_mat else None),
                    target_cleanup_file=(
                        target_mat.cleanup_file if target_mat else None
                    ),
                    veg_path=veg_path,
                    ndvi_path=ndvi_path,
                    output_dir=output_dir,
                    **run_config,
                ),
            )

            st.success("✅ Fusion job started! Check sidebar for progress.")
    # Results load on demand, from the **Load results** button on a job card.
