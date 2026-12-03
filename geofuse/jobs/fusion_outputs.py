"""Writing a fusion run's results, and the ledger that tracks its stages.

Everything ``run_fusion`` does *after* the search: turning study bundles into
CSVs and JSON on disk, summarising the discovery, deciding the reported
direction of an association, comparing the composite against each standalone
channel, and building / timing the staged-resume ledger the job monitor renders.

Split out from ``runners`` because none of it participates in the run loop —
these are pure functions over the results, which is what makes them readable
apart from the 1,400-line orchestration that calls them.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any

import numpy as np
import pandas as pd

from ..logger import get_logger
from .outer_splits import (
    distribution_rows,
    finite_or_none,
    raw_rows,
    spatial_columns,
    spatial_label,
    spatial_plus_table,
    weighted_rows,
)
from .stage_ledger import StageLedger

_log_fusion = get_logger("FUSION")

# ────────────────────────────────────────────────────────────────────
# Names of a run's folder and of its per-outcome files
# ────────────────────────────────────────────────────────────────────

#: Characters a file or folder name built from a label may not hold.
UNSAFE_NAME = re.compile(r"[^A-Za-z0-9_.-]+")
_STUDY_FOLDER = re.compile(r"^\d{8}T\d{6}__[A-Za-z0-9]+__(?P<name>.+)$")


def outcome_suffix(label: str | None, multi: bool) -> str:
    """``__<label>`` on the files of one outcome of a multi-outcome run, else
    nothing."""
    return f"__{UNSAFE_NAME.sub('_', str(label))}" if multi else ""


def composite_path(root: str, suffix: str = "", channel: str | None = None) -> str:
    """``composite_greenery[_<channel>][__<outcome>].tif`` in ``root``: the
    CGI's map, or a standalone channel's; its parameters are the same name
    ending ``_params.json``."""
    name = "composite_greenery" + (f"_{channel}" if channel else "") + suffix
    return os.path.join(root, f"{name}.tif")


def study_folder(fusion_dir: str, stamp: str, job: str, name: str | None) -> str:
    """A run's own folder, ``<stamp>__<job>[__<name>]`` in ``fusion_dir``;
    ``name`` (the job's name) lets :func:`latest_study` find it."""
    tail = f"__{UNSAFE_NAME.sub('_', name)}" if name else ""
    return os.path.join(fusion_dir, f"{stamp}__{job}{tail}")


def latest_study(fusion_dir: str, name: str) -> str | None:
    """The newest finished run named ``name`` in ``fusion_dir`` (its folder
    holds ``results_bundle.json``), or ``None``."""
    want = UNSAFE_NAME.sub("_", name)
    try:
        entries = sorted(os.listdir(fusion_dir), reverse=True)
    except OSError:
        return None
    for entry in entries:
        m = _STUDY_FOLDER.match(entry)
        folder = os.path.join(fusion_dir, entry)
        if (
            m
            and m["name"] == want
            and os.path.isfile(os.path.join(folder, "results_bundle.json"))
        ):
            return folder
    return None


_FUSION_STAGE_STEPS: tuple[tuple[str, str], ...] = (
    ("load_target", "Load target"),
    ("load_metrics", "Load metric maps"),
    ("preaggregate", "Spatial pre-processing"),
    ("split", "Split train / test folds"),
    ("optimize", "Sweep + posterior"),
    ("evaluate", "Score held-out test set"),
    ("report_stats", "Bootstrap CIs, effects & permutation tests"),
    ("apply", "Apply fusion weights"),
    ("reports", "Generate reports and composite map"),
)

_FUSION_STAGE_WEIGHTS: dict[str, float] = {
    "load_target": 1.0,
    "load_metrics": 2.0,
    "prepare_longitudinal": 1.0,
    "preaggregate": 3.0,
    "split": 1.0,
    "optimize": 20.0,
    "evaluate": 1.0,
    "report_stats": 8.0,
    "apply": 1.0,
    "mixedlm_postscore": 2.0,
    "reports": 1.0,
    "comparators": 4.0,
    "negative_control_retune": 20.0,
    "weighted": 2.0,
    "spatial_plus": 6.0,
    "outer_splits": 40.0,
    "outer_null": 80.0,
}

_FUSION_RETUNE_STAGE: tuple[str, str] = (
    "negative_control_retune",
    "Re-tune on negative controls",
)

_FUSION_COMPARATORS_STAGE: tuple[str, str] = (
    "comparators",
    "Score comparator exposures",
)

_FUSION_WEIGHTED_STAGE: tuple[str, str] = (
    "weighted",
    "Weighted estimates",
)

_FUSION_SPATIAL_PLUS_STAGE: tuple[str, str] = (
    "spatial_plus",
    "Spatial+ estimates",
)

_FUSION_OUTER_SPLITS_STAGE: tuple[str, str] = (
    "outer_splits",
    "Repeat on other held-out splits",
)

_FUSION_OUTER_NULL_STAGE: tuple[str, str] = (
    "outer_null",
    "Null calibration of the held-out decision",
)

_FUSION_LONGITUDINAL_STAGE: tuple[str, str] = (
    "prepare_longitudinal",
    "Load longitudinal data",
)

_FUSION_MIXEDLM_POSTSCORE_STAGE: tuple[str, str] = (
    "mixedlm_postscore",
    "Score all MixedLM metrics on robust + top trials",
)

_STANDALONE_CHANNEL_LABELS: dict[str, str] = {
    "veg": "Vegetation",
    "terrain": "Terrain",
    "ndvi": "NDVI",
    "gvi": "Green View (veg+terrain)",
}

_FUSION_STANDALONE_SEARCH_WEIGHT = 20.0


_FUSION_STANDALONE_REPORT_WEIGHT = 8.0


def _fusion_stage_key(label: str, step: str, *, multi: bool) -> str:
    """Stage-ledger key for ``step`` under outcome ``label`` (label-scoped if multi)."""
    return f"{label}::{step}" if multi else step


def _fusion_stage_weight(stage_key: str) -> float:
    """Relative wall-time weight of a ledger stage key (see _FUSION_STAGE_WEIGHTS).

    Strips the ``"<label>::"`` multi-outcome prefix, then maps standalone
    search / report keys onto their dedicated weights and everything else onto
    the per-step table. Unknown steps default to unit weight.
    """
    step = stage_key.split("::", 1)[1] if "::" in stage_key else stage_key
    if step.startswith("standalone_"):
        return (
            _FUSION_STANDALONE_REPORT_WEIGHT
            if step.endswith("_report")
            else _FUSION_STANDALONE_SEARCH_WEIGHT
        )
    return _FUSION_STAGE_WEIGHTS.get(step, 1.0)


def _clean_params(params: dict | None) -> dict:
    """Drop the ``__*__`` discovery bookkeeping keys from a params dict."""
    if not params:
        return {}
    return {k: v for k, v in params.items() if not str(k).startswith("__")}


def _study_bundles(
    cgi_bundle: dict, standalones_bundle: dict
) -> list[tuple[str, str, dict]]:
    """``(study_key, display, bundle)`` for the CGI study then each standalone."""
    out: list[tuple[str, str, dict]] = [("cgi", "CGI (combined)", cgi_bundle)]
    # Whatever the job ran standalones for — a two-channel study reports ``gvi``
    # where a three-channel one reports ``veg`` and ``terrain``. Ordered by the
    # label map so the report's channel order does not depend on dict insertion.
    for ch in _STANDALONE_CHANNEL_LABELS:
        b = standalones_bundle.get(ch)
        if b:
            out.append((ch, _STANDALONE_CHANNEL_LABELS.get(ch, ch), b))
    return out


def _write_fusion_outputs(
    *,
    output_dir: str,
    label: str,
    multi_outcome: bool,
    objective_metric: str,
    formula_name: str,
    cgi_bundle: dict,
    standalones_bundle: dict,
    aic_bic: dict | None,
    covariate_impact: dict | None,
    collinearity_report: dict | None,
    run_config_record: dict | None,
    log,
) -> list[str]:
    """Persist every test result a fusion job produces to disk.

    Writes, under ``output_dir`` (``study_results/``), a machine-readable
    manifest plus tidy CSVs so each result is recorded both for replay and
    for spreadsheet analysis. ``__<label>`` is appended to every basename in
    multi-outcome runs. Returns the list of files written (best-effort: a
    failed individual write is logged and skipped, never fatal).

    Files (per outcome):

    - ``run_config.json`` — every setting the job ran with (fidelity record).
    - ``results_summary.json`` — nested manifest: each study's params, test
      score + CI, direction, subset scores, and discovery stats, plus the
      CGI-vs-standalone AIC/BIC verdict, covariate-impact summary, the
      collinearity report, and the rows missing each covariate.
    - ``test_scores.csv`` — one headline row per study (test score, CI,
      direction).
    - ``scores.csv`` — long form: study × subset (train/val/test/all) ×
      score/score_raw/n.
    - ``parameters.csv`` — long form: study × param → value.
    - ``discovery.csv`` — the picked radius / aggregator and the posterior
      weight (with its credible interval) for every channel of every study.
    - ``covariate_impact.csv`` — per-covariate effects (when covariates set).
    - ``decline_terms.csv`` — greenery × time slopes (longitudinal runs).
    - ``exposure_response.csv`` — the per-IQR effect, the quantile gradient
      against the lowest group with its test for trend, and the spline test of
      departure from linearity, in the form the greenspace literature reports.
    - ``exposure_response_curve.csv`` — the fitted spline curve, ready to plot.

    In the effect tables the estimates use every row and the standard errors,
    intervals and p-values the held-out rows; ``test_estimate``, ``test_n`` and
    ``mde`` (the minimum detectable effect) say what that inference rests on.
    """

    os.makedirs(output_dir, exist_ok=True)
    sfx = f"__{label}" if multi_outcome else ""
    written: list[str] = []
    studies = _study_bundles(cgi_bundle, standalones_bundle)

    def _path(name: str) -> str:
        return os.path.join(output_dir, name)

    _f = finite_or_none

    def _ci(bundle: dict) -> dict:
        return (bundle.get("test_results") or {}).get("test_ci") or {}

    def _emit_json(name: str, payload: Any) -> None:
        try:
            p = _path(name)
            with open(p, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2, default=str)
            written.append(p)
        except Exception as exc:  # pragma: no cover - disk-IO guard
            log("WARN", f"[{label}] Could not write {name}: {exc}")

    def _emit_csv(name: str, rows: list[dict]) -> None:
        if not rows:
            return
        try:
            p = _path(name)
            pd.DataFrame(rows).to_csv(p, index=False)
            written.append(p)
        except Exception as exc:  # pragma: no cover - disk-IO guard
            log("WARN", f"[{label}] Could not write {name}: {exc}")

    # ── run_config.json (fidelity record) ───────────────────────
    if run_config_record is not None:
        _emit_json(f"run_config{sfx}.json", run_config_record)

    # ── test_scores.csv ─────────────────────────────────────────
    test_rows: list[dict] = []
    for key, _disp, b in studies:
        tr = b.get("test_results") or {}
        ci = _ci(b)
        test_rows.append(
            {
                "study": key,
                "metric": objective_metric,
                "test_score": _f(tr.get("test_score")),
                "ci_lower": _f(ci.get("lower")),
                "ci_upper": _f(ci.get("upper")),
                "direction": (
                    int(b["direction_sign"])
                    if b.get("direction_sign") is not None
                    else None
                ),
            }
        )
    _emit_csv(f"test_scores{sfx}.csv", test_rows)

    # ── scores.csv (every subset) ───────────────────────────────
    score_rows: list[dict] = []
    for key, _disp, b in studies:
        subsets = b.get("subset_scores") or {}
        for subset in ("train", "val", "test", "all"):
            block = subsets.get(subset) or {}
            if not block:
                continue
            score_rows.append(
                {
                    "study": key,
                    "subset": subset,
                    # ``val`` carries the sweep's mean held-out |t|, not a
                    # value of the objective, so it gets its own metric name.
                    "metric": (
                        "sweep_holdout_abs_t" if subset == "val" else objective_metric
                    ),
                    "score": _f(block.get("score")),
                    "score_raw": _f(block.get("score_raw")),
                    "n": block.get("n"),
                }
            )
    _emit_csv(f"scores{sfx}.csv", score_rows)

    # ── parameters.csv (long form) ──────────────────────────────
    param_rows: list[dict] = []
    for key, _disp, b in studies:
        params = _clean_params(b.get("averaged_params") or b.get("best_params"))
        for pname, pval in params.items():
            param_rows.append({"study": key, "param": pname, "value": pval})
    _emit_csv(f"parameters{sfx}.csv", param_rows)

    # ── discovery.csv ───────────────────────────────────────────
    disc_rows: list[dict] = []
    for key, _disp, b in studies:
        summ = b.get("discovery_summary") or {}
        picked = summ.get("picked") or []
        # ``radius_m`` / ``aggregator`` are the posterior projection the
        # composite is built from; the sweep's shortlist cell is kept in the
        # ``sweep_*`` columns.
        projected = summ.get("projected_pick") or []
        radius_profile = summ.get("radius_profile") or []
        peak = summ.get("peak_radius_mean") or []
        peak_ratio = summ.get("peak_radius_width_ratio") or []
        decay = {
            k: summ.get(k) or []
            for k in (
                "r50_mean",
                "r50_ci_low",
                "r50_ci_high",
                "r90_mean",
                "r90_ci_low",
                "r90_ci_high",
            )
        }
        informative = summ.get("aggregator_informative") or []
        chans = summ.get("channels") or []
        wm = summ.get("weight_mean") or []
        wlo = summ.get("weight_ci_low") or []
        whi = summ.get("weight_ci_high") or []
        gain = summ.get("holdout_gain") or {}
        disc = summ.get("discovery") or {}
        # One row per weight. The synergy form's pair terms have a weight but
        # no radius or aggregator of their own, so those columns stay blank
        # rather than repeating a component's values.
        labels = summ.get("weight_labels") or chans
        for i, name in enumerate(labels):
            pick = picked[i] if i < len(picked) else ()
            proj = projected[i] if i < len(projected) else ()
            has_grid = i < len(radius_profile)
            dec = {
                col: (_f(vals[i]) if has_grid and i < len(vals) else None)
                for col, vals in (
                    ("r50_m", decay["r50_mean"]),
                    ("r50_ci_low", decay["r50_ci_low"]),
                    ("r50_ci_high", decay["r50_ci_high"]),
                    ("r90_m", decay["r90_mean"]),
                    ("r90_ci_low", decay["r90_ci_low"]),
                    ("r90_ci_high", decay["r90_ci_high"]),
                )
            }
            disc_rows.append(
                {
                    "study": key,
                    "channel": name,
                    "radius_m": (
                        proj[0]
                        if len(proj) > 0
                        else (pick[0] if len(pick) > 0 else None)
                    ),
                    "aggregator": (
                        proj[1]
                        if len(proj) > 1
                        else (pick[1] if len(pick) > 1 else None)
                    ),
                    "sweep_radius_m": pick[0] if len(pick) > 0 else None,
                    "sweep_aggregator": pick[1] if len(pick) > 1 else None,
                    "peak_radius_m": (
                        _f(peak[i]) if has_grid and i < len(peak) else None
                    ),
                    "peak_radius_width_vs_prior": (
                        _f(peak_ratio[i]) if has_grid and i < len(peak_ratio) else None
                    ),
                    "radius_prior": summ.get("radius_prior") if has_grid else None,
                    "ladder": (
                        (summ.get("ladder_spacing") or {}).get(name)
                        if has_grid
                        else None
                    ),
                    **dec,
                    "aggregators_separated": (
                        ";".join(informative[i])
                        if has_grid and i < len(informative) and informative[i]
                        else None
                    ),
                    "weight": _f(wm[i]) if i < len(wm) else None,
                    "weight_ci_low": _f(wlo[i]) if i < len(wlo) else None,
                    "weight_ci_high": _f(whi[i]) if i < len(whi) else None,
                    "boundary_hit": name in (summ.get("boundary_hit") or []),
                    "form": summ.get("form"),
                    "sweep_score": _f(summ.get("sweep_score")),
                    "beta_mean": _f(summ.get("beta_mean")),
                    "beta_ci_low": _f(summ.get("beta_ci_low")),
                    "beta_ci_high": _f(summ.get("beta_ci_high")),
                    "rhat_max": _f(summ.get("rhat_max")),
                    "ess_min": _f(summ.get("ess_min")),
                    "distinct_picks": disc.get("distinct_picks"),
                    "standalone_score": _f(gain.get(f"standalone_{name}")),
                    "gain": _f(gain.get("gain")),
                    "gain_p": _f(gain.get("gain_p")),
                }
            )
    _emit_csv(f"discovery{sfx}.csv", disc_rows)

    # ── covariate_impact.csv ────────────────────────────────────
    if covariate_impact and covariate_impact.get("per_covariate"):
        _emit_csv(
            f"covariate_impact{sfx}.csv",
            [dict(r) for r in covariate_impact["per_covariate"]],
        )

    # ── decline_terms.csv (longitudinal exposure × time) ────────
    decline_terms = (cgi_bundle or {}).get("decline_terms") or None
    if decline_terms and decline_terms.get("terms"):
        _emit_csv(f"decline_terms{sfx}.csv", [dict(r) for r in decline_terms["terms"]])

    # ── exposure_response.csv (IQR, quartiles, non-linearity) ───
    # One tidy table rather than three files: the rows are all statements
    # about the same fitted exposure–response, and a reader comparing them
    # against a published table wants them side by side.
    er_rows: list[dict] = []
    er_curve_rows: list[dict] = []
    for _study_key, _study_disp, _bundle in studies:
        er_report = (_bundle or {}).get("exposure_response") or None
        if not er_report:
            continue
        design = er_report.get("design")
        _row_start = len(er_rows)
        coding = er_report.get("coding") or {}
        if coding:
            # Which level the logistic models called the event. Carried in the
            # table because a 1=Yes/2=No survey column inverts every odds ratio
            # below without changing anything else about how they look.
            er_rows.append(
                {
                    "term": "modelled_event_level",
                    "design": design,
                    "detail": (
                        f"event={_f(coding.get('modelled_level'))} vs "
                        f"reference={_f(coding.get('reference_level'))}"
                        + ("  CHECK CODEBOOK" if coding.get("suspicious") else "")
                    ),
                    "estimate": None,
                    "std_error": None,
                    "ci_low": None,
                    "ci_high": None,
                    "odds_ratio": None,
                    "or_ci_low": None,
                    "or_ci_high": None,
                    "p_value": None,
                }
            )
        per_iqr = er_report.get("per_iqr") or {}
        if per_iqr.get("estimate") is not None:
            er_rows.append(
                {
                    "term": "per_iqr",
                    "design": design,
                    "detail": f"IQR={_f(per_iqr.get('iqr'))}",
                    "estimate": _f(per_iqr.get("estimate")),
                    "std_error": _f(per_iqr.get("std_error")),
                    "ci_low": _f(per_iqr.get("ci_low")),
                    "ci_high": _f(per_iqr.get("ci_high")),
                    "odds_ratio": _f(per_iqr.get("odds_ratio")),
                    "or_ci_low": _f(per_iqr.get("or_ci_low")),
                    "or_ci_high": _f(per_iqr.get("or_ci_high")),
                    "p_value": None,
                    "test_estimate": _f(per_iqr.get("test_estimate")),
                    "mde": _f(per_iqr.get("mde")),
                }
            )
        quartiles = er_report.get("quartiles") or {}
        for row in quartiles.get("contrasts") or []:
            er_rows.append(
                {
                    "term": f"quantile_{row.get('group')}",
                    "design": design,
                    "detail": (
                        f"vs group {quartiles.get('reference_group')}, "
                        f"n={row.get('n')}"
                    ),
                    "estimate": _f(row.get("coef")),
                    "std_error": _f(row.get("std_error")),
                    "ci_low": None,
                    "ci_high": None,
                    "odds_ratio": _f(row.get("odds_ratio")),
                    "or_ci_low": _f(row.get("or_ci_low")),
                    "or_ci_high": _f(row.get("or_ci_high")),
                    "p_value": _f(row.get("p_value")),
                    "test_estimate": _f(row.get("test_estimate")),
                    "mde": _f(row.get("mde")),
                }
            )
        if quartiles.get("trend_p") is not None:
            er_rows.append(
                {
                    "term": "quantile_trend",
                    "design": design,
                    "detail": f"{quartiles.get('n_groups')} groups",
                    "estimate": None,
                    "std_error": None,
                    "ci_low": None,
                    "ci_high": None,
                    "odds_ratio": None,
                    "or_ci_low": None,
                    "or_ci_high": None,
                    "p_value": _f(quartiles.get("trend_p")),
                }
            )
        nonlinear = er_report.get("nonlinearity") or {}
        if nonlinear.get("nonlinearity_p") is not None:
            er_rows.append(
                {
                    "term": "nonlinearity_wald",
                    "design": design,
                    "detail": (
                        f"spline df={nonlinear.get('df')}, "
                        f"chi2={_f(nonlinear.get('wald_chi2'))} on "
                        f"{nonlinear.get('wald_df')} df"
                    ),
                    "estimate": _f(nonlinear.get("linear_coef")),
                    "std_error": None,
                    "ci_low": None,
                    "ci_high": None,
                    "odds_ratio": None,
                    "or_ci_low": None,
                    "or_ci_high": None,
                    "p_value": _f(nonlinear.get("nonlinearity_p")),
                }
            )
        # Stamp this study onto the rows it just produced, so the composite
        # and each single channel sit in one table — which is the comparison
        # a published single-channel result is read against.
        not_applied = er_report.get("spatial_adjustment")
        for _r in er_rows[_row_start:]:
            _r["study"] = _study_key
            _r["test_n"] = er_report.get("inference_n")
            if not_applied:
                _r["spatial_adjustment"] = not_applied
        curve = (nonlinear or {}).get("curve")
        if curve:
            er_curve_rows.extend(
                {
                    "study": _study_key,
                    "exposure": x,
                    "effect": y,
                    **({"spatial_adjustment": not_applied} if not_applied else {}),
                }
                for x, y in zip(curve["exposure"], curve["effect"], strict=True)
            )
    if er_rows:
        _emit_csv(
            f"exposure_response{sfx}.csv",
            [{"study": r.pop("study"), **r} for r in er_rows],
        )
    if er_curve_rows:
        _emit_csv(f"exposure_response_curve{sfx}.csv", er_curve_rows)

    # ── moderation.csv (effect modification) ────────────────────
    # One row per simple slope plus one per interaction term, so a reader can
    # see both "does it differ" and "what is the effect in each group" without
    # opening two files.
    moderation = (cgi_bundle or {}).get("moderation") or []
    if moderation:
        mod_rows: list[dict] = []
        for block in moderation:
            name = block.get("moderator")
            _block_start = len(mod_rows)
            for row in block.get("simple_slopes") or []:
                mod_rows.append(
                    {
                        "moderator": name,
                        "row_type": "simple_slope",
                        "level": row.get("level"),
                        "moderator_value": _f(row.get("moderator_value")),
                        "n": row.get("n"),
                        "estimate": _f(row.get("slope")),
                        "std_error": _f(row.get("std_error")),
                        "ci_low": _f(row.get("ci_low")),
                        "ci_high": _f(row.get("ci_high")),
                        "odds_ratio": _f(row.get("odds_ratio")),
                        "p_value": _f(row.get("p_value")),
                        "test_estimate": _f(row.get("test_estimate")),
                        "mde": _f(row.get("mde")),
                        "test_n": block.get("inference_n"),
                    }
                )
            for row in block.get("interaction_terms") or []:
                mod_rows.append(
                    {
                        "moderator": name,
                        "row_type": "interaction",
                        "level": row.get("term"),
                        "moderator_value": None,
                        "n": block.get("n"),
                        "estimate": _f(row.get("coef")),
                        "std_error": _f(row.get("std_error")),
                        "ci_low": None,
                        "ci_high": None,
                        "odds_ratio": None,
                        "p_value": _f(row.get("p_value")),
                        "test_estimate": _f(row.get("test_estimate")),
                        "mde": _f(row.get("mde")),
                        "test_n": block.get("inference_n"),
                    }
                )
            mod_rows.append(
                {
                    "moderator": name,
                    "row_type": "interaction_joint_test",
                    "level": (
                        f"chi2={_f(block.get('interaction_wald_chi2'))} on "
                        f"{block.get('interaction_df')} df"
                    ),
                    "moderator_value": _f(block.get("centred_at")),
                    "n": block.get("n"),
                    "estimate": None,
                    "std_error": None,
                    "ci_low": None,
                    "ci_high": None,
                    "odds_ratio": None,
                    "p_value": _f(block.get("interaction_p")),
                }
            )
            if block.get("spatial_adjustment"):
                for _r in mod_rows[_block_start:]:
                    _r["spatial_adjustment"] = block["spatial_adjustment"]
        _emit_csv(f"moderation{sfx}.csv", mod_rows)

    # ── negative_controls.csv (specificity) ─────────────────────
    # One row per exposure x split x outcome: the target first, then each
    # control with its paired contrast against the target and the non-specific
    # flag. ``exposure`` says whether the frozen exposure was the CGI, a
    # standalone or a comparator. In a spatially adjusted run the
    # ``spatial_*`` columns name the smooth each row's slopes adjust for, as
    # in comparators.csv, specificity_contrast.csv and outer_splits.csv.
    comparators = (cgi_bundle or {}).get("comparators") or {}
    nc_sources = [
        (key, "cgi" if key == "cgi" else "standalone", b.get("negative_controls"))
        for key, _disp, b in studies
    ]
    nc_sources += [
        (name, "comparator", c.get("negative_controls"))
        for name, c in comparators.items()
    ]
    nc_rows: list[dict] = []
    for key, exposure, report in nc_sources:
        report = report or {}
        for split, res in (report.get("splits") or {}).items():
            entries = [("target", label, res.get("target") or {})]
            entries += [
                ("control", name, c) for name, c in (res.get("controls") or {}).items()
            ]
            for role, outcome, e in entries:
                nc_rows.append(
                    {
                        "study": key,
                        "exposure": exposure,
                        "split": split,
                        "role": role,
                        "outcome": outcome,
                        "model": report.get("model") or "ols",
                        "beta": _f(e.get("beta")),
                        "ci_low": _f(e.get("ci_low")),
                        "ci_high": _f(e.get("ci_high")),
                        "t": _f(e.get("t")),
                        "n": e.get("n"),
                        "objective": _f(e.get("objective")),
                        "delta_vs_target": _f(e.get("delta")),
                        "delta_ci_low": _f(e.get("delta_ci_low")),
                        "delta_ci_high": _f(e.get("delta_ci_high")),
                        "ratio_to_target": _f(e.get("ratio")),
                        "nonspecific": (
                            e.get("nonspecific") if role == "control" else None
                        ),
                        **spatial_columns(e.get("spatial_adjustment")),
                    }
                )
    if nc_rows:
        _emit_csv(f"negative_controls{sfx}.csv", nc_rows)

    # Re-tune concordance: one row per control x channel, CGI study only.
    retune = ((cgi_bundle or {}).get("negative_controls") or {}).get("retune") or {}
    rt_rows = [
        {
            "control": name,
            "channel": ch,
            "form_target": block.get("form_target"),
            "form_control": block.get("form_control"),
            "control_beta": _f(block.get("control_beta")),
            **{k: (v if isinstance(v, bool) else _f(v)) for k, v in row.items()},
        }
        for name, block in retune.items()
        for ch, row in (block.get("channels") or {}).items()
    ]
    if rt_rows:
        _emit_csv(f"negative_control_retune{sfx}.csv", rt_rows)

    # ── comparators.csv + cgi_vs_comparator_paired.csv ──────────
    # One row per exposure x split, the CGI first on the same scale, then each
    # comparator; and one paired row per comparator.
    if comparators:
        reference = (cgi_bundle or {}).get("comparator_reference") or {}
        sources = [("cgi", True, reference)] + [
            (name, bool(c.get("primary")), c) for name, c in comparators.items()
        ]
        cmp_rows = [
            {
                "exposure": name,
                "primary": None if name == "cgi" else primary,
                "split": split,
                "score": _f(row.get("score")),
                "ci_low": _f(row.get("lower")),
                "ci_high": _f(row.get("upper")),
                "p_value": _f(row.get("p_value")),
                "n": row.get("n"),
                "beta": _f(row.get("beta")),
                "beta_ci_low": _f(row.get("beta_ci_low")),
                "beta_ci_high": _f(row.get("beta_ci_high")),
                **spatial_columns(row.get("spatial_adjustment")),
            }
            for name, primary, block in sources
            for split in _SPLITS
            for row in [block.get(split) or {}]
        ]
        _emit_csv(f"comparators{sfx}.csv", cmp_rows)
        paired_rows = [
            {
                "comparator": r.get("comparator"),
                "primary": r.get("primary"),
                "observed_diff": _f(r.get("observed_diff")),
                "ci_low": _f(r.get("lower")),
                "ci_high": _f(r.get("upper")),
                "p_value": _f(r.get("p_value")),
                "p_value_holm": _f(r.get("p_value_holm")),
                "cgi_score": _f(r.get("cgi_score")),
                "comparator_score": _f(r.get("standalone_score")),
                "n": r.get("n"),
                "inference_n": r.get("inference_n"),
                "favors_cgi": r.get("favors_cgi"),
                "verdict": r.get("verdict"),
                "observed_diff_all": _f(r.get("observed_diff_all")),
                "cgi_score_all": _f(r.get("cgi_score_all")),
                "comparator_score_all": _f(r.get("standalone_score_all")),
                "n_all": r.get("n_all"),
                **spatial_columns(r.get("spatial_adjustment")),
            }
            for r in (cgi_bundle or {}).get("cgi_vs_comparator_paired") or []
        ]
        _emit_csv(f"cgi_vs_comparator_paired{sfx}.csv", paired_rows)

    # ── specificity_contrast.csv ────────────────────────────────
    # One row per exposure x control on the held-out rows: the four slopes,
    # each exposure's D = |β_target| − |β_control|, and ΔD = D_cgi − D_e.
    specificity = (cgi_bundle or {}).get("specificity_contrast") or {}
    spec_rows = [
        {
            "outcome": label,
            "exposure": r.get("exposure"),
            "kind": r.get("kind"),
            "primary": r.get("primary"),
            "control": r.get("control"),
            **{
                k: _f(r.get(k))
                for k in (
                    "beta_target_cgi",
                    "beta_control_cgi",
                    "beta_target_exposure",
                    "beta_control_exposure",
                    "d_cgi",
                    "d_exposure",
                    "delta_d",
                    "ci_low",
                    "ci_high",
                    "p_value",
                    "p_value_holm",
                )
            },
            "n": r.get("n"),
            **spatial_columns(r.get("spatial_adjustment")),
        }
        for r in specificity.get("rows") or []
    ]
    _emit_csv(f"specificity_contrast{sfx}.csv", spec_rows)

    # ── outer_splits.csv + outer_summary.csv ────────────────────
    outer = (cgi_bundle or {}).get("outer_splits") or {}
    if outer.get("splits"):
        _emit_csv(f"outer_splits{sfx}.csv", outer["splits"])
        _emit_csv(f"outer_summary{sfx}.csv", outer.get("summary") or [])

    # ── raw_effects.csv + exposure_scales.csv ───────────────────
    raw = (cgi_bundle or {}).get("raw_effects")
    raw_effect_rows = raw_rows(raw)
    exposure_scales = outer.get("distributions") or [
        {"split": 0, "seed": (cgi_bundle or {}).get("split_seed"), **r}
        for r in distribution_rows(raw)
    ]
    _emit_csv(f"raw_effects{sfx}.csv", raw_effect_rows)
    _emit_csv(f"exposure_scales{sfx}.csv", exposure_scales if raw_effect_rows else [])

    # ── weighted.csv ────────────────────────────────────────────
    weighted = (cgi_bundle or {}).get("weighted")
    weighted_table = weighted_rows(weighted)
    _emit_csv(f"weighted{sfx}.csv", weighted_table)

    # ── spatial_plus.csv ────────────────────────────────────────
    plus = (cgi_bundle or {}).get("spatial_plus")
    plus_table = [
        {"split": 0, "seed": (cgi_bundle or {}).get("split_seed"), **r}
        for r in spatial_plus_table(plus)
    ]
    _emit_csv(f"spatial_plus{sfx}.csv", plus_table)

    # ── scale_selection.csv + effective_bandwidth.csv ───────────
    selection = (cgi_bundle or {}).get("scale_selection") or {}
    _emit_csv(f"scale_selection{sfx}.csv", selection.get("rows") or [])
    bandwidth = (cgi_bundle or {}).get("effective_bandwidth") or []
    _emit_csv(f"effective_bandwidth{sfx}.csv", bandwidth)

    # ── null_outer.csv + null_summary.csv + null_variogram.csv ──
    null = (cgi_bundle or {}).get("outer_null") or {}
    if null.get("rows"):
        _emit_csv(f"null_outer{sfx}.csv", null["rows"])
        _emit_csv(f"null_summary{sfx}.csv", null.get("summary") or [])
        _emit_csv(f"null_variogram{sfx}.csv", null.get("variogram") or [])

    # ── results_summary.json (master manifest) ──────────────────
    studies_manifest: dict[str, dict] = {}
    for key, disp, b in studies:
        tr = b.get("test_results") or {}
        summ = b.get("discovery_summary") or {}
        studies_manifest[key] = {
            "display": disp,
            "channel": b.get("channel", "cgi"),
            "params": _clean_params(b.get("averaged_params") or b.get("best_params")),
            # A held-out mixed model that didn't converge has no honest score:
            # report ``None``, not the degenerate 0.0 the scorer returns.
            "test_score": (
                None
                if _ci(b).get("status") == "fit_failed"
                else _f(tr.get("test_score"))
            ),
            "test_ci": {
                "lower": _f(_ci(b).get("lower")),
                "upper": _f(_ci(b).get("upper")),
                "method": _ci(b).get("method", "percentile"),
                # "fit_failed" when the held-out mixed model did not converge —
                # distinguishes a genuine null from a non-fit, so a 0.0 with a
                # CI that excludes it is never reported as a real result.
                "status": _ci(b).get("status", "ok"),
            },
            "direction": (
                int(b["direction_sign"])
                if b.get("direction_sign") is not None
                else None
            ),
            "subset_scores": b.get("subset_scores") or {},
            "negative_controls": b.get("negative_controls"),
            "discovery": {
                k: summ.get(k)
                for k in (
                    "picked",
                    "form",
                    "sweep_score",
                    "boundary_hit",
                    "channels",
                    "weight_mean",
                    "weight_ci_low",
                    "weight_ci_high",
                    "beta_mean",
                    "beta_ci_low",
                    "beta_ci_high",
                    "rhat_max",
                    "ess_min",
                    "divergences",
                    "sampler",
                    "converged",
                    "holdout_gain",
                    "null_calibration",
                )
            },
        }

    cov_summary = None
    if covariate_impact:
        cov_summary = {
            k: covariate_impact.get(k)
            for k in (
                "r2_full",
                "r2_cgi_only",
                "r2_lift_from_covariates",
                "cgi_coef",
                "cgi_std_err",
                "n",
            )
        }
        cov_summary["per_covariate"] = covariate_impact.get("per_covariate") or []

    manifest = {
        "outcome": label,
        "objective_metric": objective_metric,
        "cgi_formula": formula_name,
        # Which configuration produced this, and how much of the held-out
        # guarantee it spent.
        "config_hash": (cgi_bundle or {}).get("config_hash"),
        "test_reads": (cgi_bundle or {}).get("test_reads"),
        # The smooth's settings and selections; absent without spatial
        # adjustment, so an unadjusted run's summary is unchanged.
        **(
            {"spatial_smoothing": cgi_bundle["spatial_smoothing"]}
            if (cgi_bundle or {}).get("spatial_smoothing")
            else {}
        ),
        **(
            {"spatial_tuning": cgi_bundle["spatial_tuning"]}
            if (cgi_bundle or {}).get("spatial_tuning")
            else {}
        ),
        "studies": studies_manifest,
        "cgi_vs_standalone_aic_bic": aic_bic,
        "cgi_vs_standalone_paired": (
            (cgi_bundle or {}).get("cgi_vs_standalone_paired_family") or []
        ),
        "comparison_channel": (
            (cgi_bundle or {}).get("cgi_vs_standalone_paired") or {}
        ).get("standalone_channel"),
        "covariate_impact": cov_summary,
        "decline_terms": (cgi_bundle or {}).get("decline_terms"),
        # Carried in the manifest, not only in their CSVs: the results panel
        # reads this file when the live engine is gone, so anything absent here
        # silently disappears from a reloaded job.
        "exposure_response": (cgi_bundle or {}).get("exposure_response"),
        "moderation": (cgi_bundle or {}).get("moderation") or [],
        "collinearity": collinearity_report,
        "comparators": {
            name: {k: v for k, v in c.items() if k != "test_results"}
            for name, c in comparators.items()
        },
        "comparator_reference": (cgi_bundle or {}).get("comparator_reference"),
        "cgi_vs_comparator_paired": (
            (cgi_bundle or {}).get("cgi_vs_comparator_paired") or []
        ),
        "covariate_missing": (cgi_bundle or {}).get("covariate_missing"),
        "split_seed": (cgi_bundle or {}).get("split_seed"),
        "spatial_split": (cgi_bundle or {}).get("spatial_split"),
        "outer_splits": (cgi_bundle or {}).get("outer_splits"),
    }
    if raw_effect_rows:
        manifest["raw_effects"] = {"rows": raw_effect_rows, "scales": exposure_scales}
    if weighted:
        manifest["weighted"] = {
            k: weighted.get(k)
            for k in ("weight_column", "n_test", "n_eff", "n_dropped", "skipped")
            if k in weighted
        } | {"rows": weighted_table}
    if selection:
        manifest["scale_selection"] = {
            "criterion": selection.get("criterion"),
            "summary": selection.get("summary"),
        }
    if bandwidth:
        manifest["effective_bandwidth"] = bandwidth
    if plus:
        manifest["spatial_plus"] = {
            k: plus.get(k)
            for k in (
                "skipped",
                "label",
                "criterion",
                "checks",
                "n",
                "k",
                "n_groups",
                "group_sizes",
                "knots",
                "groups_rule",
                "lambda_fixed_in_resamples",
                "n_boot",
                "slopes",
                "d",
                "delta_d",
                "paired",
                "warnings",
            )
            if k in plus
        }
    if null:
        manifest["outer_null"] = {
            k: null.get(k)
            for k in ("kinds", "runs", "workers", "groups", "stop", "decisions")
        } | {"complete": null.get("complete"), "summary": null.get("summary")}
    if (cgi_bundle or {}).get("specificity_contrast") is not None:
        manifest["specificity_contrast"] = cgi_bundle["specificity_contrast"]
    _emit_json(f"results_summary{sfx}.json", manifest)

    # ── aic_bic.json + collinearity.json (standalone copies) ────
    if aic_bic is not None:
        _emit_json(f"aic_bic{sfx}.json", aic_bic)
    if collinearity_report:
        _emit_json(f"collinearity{sfx}.json", collinearity_report)

    log(
        "OK",
        f"[{label}] Wrote {len(written)} result file(s) to {output_dir}.",
    )
    return written


def _entity_split(engine: Any, df: pd.DataFrame) -> np.ndarray:
    """``test`` / ``train_val`` / ``dropped`` for each row of an applied frame.

    Membership is the engine's own split, by the rule
    ``MetricFusionEngine._test_entity_mask`` uses, so an external check can use
    exactly the held-out entities the reported scores rest on.
    """

    def members(part) -> np.ndarray:
        if part is None or len(part) == 0:
            return np.zeros(len(df), dtype=bool)
        if "polygon_id" in df.columns and "polygon_id" in part.columns:
            return df["polygon_id"].isin(part["polygon_id"].unique()).to_numpy()
        return df.index.isin(part.index)

    test = members(getattr(engine, "test_data", None))
    train = members(getattr(engine, "train_val_data", None))
    return np.where(test, "test", np.where(train, "train_val", "dropped"))


def write_entity_table(engine: Any, composite_df: pd.DataFrame, stem: str) -> str:
    """Write one row per target entity — sampled channels and the composite.

    Polygon targets join on ``polygon_id`` to their polygons, a target with
    one row per composite row takes its columns, and anything else is written
    without geometry. Each row's ``split`` says whether the entity is in the
    held-out test set, the train+val pool, or neither. Returns the path:
    ``{stem}.gpkg`` (layer ``cgi``) or ``{stem}.csv``.
    """
    composite_df = composite_df.copy()
    composite_df["split"] = _entity_split(engine, composite_df)
    polygons = getattr(engine, "target_polygons_gdf", None)
    target = getattr(engine, "target_gdf", None)
    table = None
    if "polygon_id" in composite_df.columns and polygons is not None:
        polys = polygons.reset_index(drop=True).copy()
        polys["polygon_id"] = polys.index
        table = polys[["geometry", "polygon_id"]].merge(
            composite_df, on="polygon_id", how="inner"
        )
    elif target is not None and len(target) == len(composite_df):
        table = target.reset_index(drop=True).copy()
        for col in composite_df.columns:
            table[col] = composite_df[col].reset_index(drop=True).values
    if table is not None:
        path = f"{stem}.gpkg"
        table.to_file(path, driver="GPKG", layer="cgi")
        return path
    path = f"{stem}.csv"
    composite_df.to_csv(path, index=False)
    return path


def stage_timing_rows(ledger: StageLedger, sampler: Any = None) -> list[dict]:
    """Every timed stage, longest first: ``key``, ``label``, ``seconds``,
    ``share`` of the summed stage time, and ``peak_gb``, the largest memory
    the job's process tree held during the stage (``None`` without a
    :class:`parallel.MemorySampler`)."""
    out = []
    for key, label, secs, share in ledger.timing_report():
        stage = ledger.get(key)
        peak = None
        if sampler is not None and stage is not None:
            b = sampler.peak(stage.started_at, stage.ended_at)
            peak = round(b / 1e9, 3) if b else None
        out.append(
            {
                "key": key,
                "label": label,
                "seconds": round(float(secs), 3),
                "share": round(float(share), 4),
                "peak_gb": peak,
            }
        )
    return out


def _log_stage_timing(ledger: StageLedger, log: Any, sampler: Any = None) -> None:
    """Log where the run spent its wall clock and memory, longest stage first.

    Written at the end of a run so tuning decisions rest on this machine's own
    numbers: stage costs shift with core count, disk speed, and how much of the
    greenery cache was reusable, so a breakdown measured elsewhere does not
    transfer. With a sampler each stage also shows the peak memory of the
    job's process tree (commit charge on Windows) and the run its overall peak.
    """
    rows = stage_timing_rows(ledger, sampler)
    if not rows:
        return
    total = sum(r["seconds"] for r in rows)
    log("INFO", "====== STAGE WALL-CLOCK BREAKDOWN ======")
    log(
        "INFO",
        f"  accounted {total / 60:.1f} min across {len(rows)} timed stage(s) "
        f"on {os.cpu_count() or '?'} logical core(s).",
    )
    if sampler is not None and sampler.peak():
        peak_gb = sampler.peak() / 1e9
        log("INFO", f"  peak memory of the job's processes: {peak_gb:.2f} GB")
    for r in rows:
        if r["share"] < 0.005 and r["seconds"] < 30:
            continue
        peak = "" if r["peak_gb"] is None else f"  peak {r['peak_gb']:6.2f} GB"
        log(
            "INFO",
            f"  {r['share'] * 100:5.1f}%  {r['seconds'] / 60:8.1f} min{peak}  "
            f"{r['label']} ({r['key']})",
        )


def _build_fusion_ledger(
    labels: list[str],
    *,
    multi: bool,
    standalone_channels: list[str] | None = None,
    longitudinal: bool = False,
    mixedlm_postscore: bool = False,
    negative_control_retune: bool = False,
    comparators: bool = False,
    weighted: bool = False,
    outer_splits: bool = False,
    outer_null: bool = False,
    spatial_plus: bool = False,
) -> StageLedger:
    """Fresh ledger covering every (outcome, step) pair in run order.

    For each outcome the CGI pipeline (`_FUSION_STAGE_STEPS`) lands first, then
    two stages per enabled standalone metric — the sweep + posterior and the
    test scoring / reporting that follows it. The standalone list comes from the
    active formula's channels, so a two-channel study shows ``ndvi`` and ``gvi``
    rather than the legacy three. Standalones reuse the already-
    built split + pre-aggregation cache. When ``longitudinal`` is true an extra
    ``prepare_longitudinal`` stage is inserted between ``load_metrics`` and
    ``preaggregate`` to cover per-wave file loading. The MixedLM
    post-score stage is only added when ``mixedlm_postscore`` is true
    (a longitudinal study whose scoring metric is actually a
    ``mixedlm_*`` one — year-aware cross-sectional studies sit on a
    spec too but score with OLS so they skip the post-score step).
    ``negative_control_retune`` appends one re-tune stage per outcome, after
    its standalones, where the runner performs it; ``comparators`` one stage
    for the comparator exposures, between the two; ``weighted`` one for the
    weighted estimates; ``spatial_plus`` one for the Spatial+ estimates;
    ``outer_splits`` one stage for the repeated held-out splits, and
    ``outer_null`` one for their null calibration, last.
    """
    standalones = list(standalone_channels or [])
    steps: list[tuple[str, str]] = []
    for label in labels:
        for step_key, step_label in _FUSION_STAGE_STEPS:
            key = _fusion_stage_key(label, step_key, multi=multi)
            disp = f"[{label}] {step_label}" if multi else step_label
            steps.append((key, disp))
            # Slot the longitudinal-prep stage in right after load_metrics so
            # the monitor reads top-to-bottom in actual execution order.
            if longitudinal and step_key == "load_metrics":
                lon_key_raw, lon_label = _FUSION_LONGITUDINAL_STAGE
                lon_key = _fusion_stage_key(label, lon_key_raw, multi=multi)
                lon_disp = f"[{label}] {lon_label}" if multi else lon_label
                steps.append((lon_key, lon_disp))
            # And the post-score stage right after ``apply`` so the
            # multi-metric CSV is written before any standalone studies
            # take over the engine state.
            if mixedlm_postscore and step_key == "apply":
                ps_key_raw, ps_label = _FUSION_MIXEDLM_POSTSCORE_STAGE
                ps_key = _fusion_stage_key(label, ps_key_raw, multi=multi)
                ps_disp = f"[{label}] {ps_label}" if multi else ps_label
                steps.append((ps_key, ps_disp))
        for ch in standalones:
            ch_lbl = _STANDALONE_CHANNEL_LABELS.get(ch, ch)
            search_key = _fusion_stage_key(label, f"standalone_{ch}", multi=multi)
            report_key = _fusion_stage_key(
                label, f"standalone_{ch}_report", multi=multi
            )
            search_step = f"Standalone {ch_lbl} sweep + posterior"
            report_step = f"Standalone {ch_lbl} test scoring & reports"
            steps.append(
                (search_key, f"[{label}] {search_step}" if multi else search_step)
            )
            steps.append(
                (report_key, f"[{label}] {report_step}" if multi else report_step)
            )
        if comparators:
            cmp_key_raw, cmp_label = _FUSION_COMPARATORS_STAGE
            steps.append(
                (
                    _fusion_stage_key(label, cmp_key_raw, multi=multi),
                    f"[{label}] {cmp_label}" if multi else cmp_label,
                )
            )
        if negative_control_retune:
            rt_key_raw, rt_label = _FUSION_RETUNE_STAGE
            steps.append(
                (
                    _fusion_stage_key(label, rt_key_raw, multi=multi),
                    f"[{label}] {rt_label}" if multi else rt_label,
                )
            )
        if weighted:
            w_key_raw, w_label = _FUSION_WEIGHTED_STAGE
            steps.append(
                (
                    _fusion_stage_key(label, w_key_raw, multi=multi),
                    f"[{label}] {w_label}" if multi else w_label,
                )
            )
        if spatial_plus:
            sp_key_raw, sp_label = _FUSION_SPATIAL_PLUS_STAGE
            steps.append(
                (
                    _fusion_stage_key(label, sp_key_raw, multi=multi),
                    f"[{label}] {sp_label}" if multi else sp_label,
                )
            )
        if outer_splits:
            os_key_raw, os_label = _FUSION_OUTER_SPLITS_STAGE
            steps.append(
                (
                    _fusion_stage_key(label, os_key_raw, multi=multi),
                    f"[{label}] {os_label}" if multi else os_label,
                )
            )
        if outer_null:
            on_key_raw, on_label = _FUSION_OUTER_NULL_STAGE
            steps.append(
                (
                    _fusion_stage_key(label, on_key_raw, multi=multi),
                    f"[{label}] {on_label}" if multi else on_label,
                )
            )
    return StageLedger.from_steps(steps)


def _posterior_summary(params: dict) -> dict:
    """Lift the discovery diagnostics out of a winning-params dict.

    ``fit_bayesian_index`` stashes its bookkeeping under ``__``-prefixed keys
    (so the "Final params" panel strips them). This surfaces the ones the
    results UI shows as a plain summary dict.
    """

    def g(key: str, default: Any = None) -> Any:
        return params.get(key, default)

    sweep = g("__sweep__", {}) or {}
    post = g("__posterior__", {}) or {}
    disc = g("__discovery__", {}) or {}
    gain = g("__holdout_gain__", {}) or {}
    null = g("__null_calibration__", {}) or {}
    return {
        "selection_method": g("__selection_method__", "bayesian_index"),
        # What the sweep chose, and how confident that choice is.
        "picked": sweep.get("picked"),
        "form": sweep.get("form"),
        "form_scores": sweep.get("form_scores", {}),
        "sweep_score": sweep.get("score"),
        "sweep_selection_score": sweep.get("selection_score"),
        "one_se_picked": sweep.get("one_se_picked"),
        "boundary_hit": sweep.get("boundary_hit", []),
        "n_candidates": sweep.get("n_candidates"),
        "distinct_split_winners": sweep.get("distinct_split_winners"),
        "sweep_splits": sweep.get("splits"),
        # Weights and effect, with intervals.
        "channels": post.get("channels"),
        "weight_labels": post.get("weight_labels"),
        "weight_mean": post.get("weight_mean"),
        "weight_ci_low": post.get("weight_ci_low"),
        "weight_ci_high": post.get("weight_ci_high"),
        "powers": post.get("powers"),
        "beta_mean": post.get("beta_mean"),
        "beta_ci_low": post.get("beta_ci_low"),
        "beta_ci_high": post.get("beta_ci_high"),
        "p_direction": post.get("p_direction"),
        "partial_r2_mean": post.get("partial_r2_mean"),
        "partial_r2_ci_low": post.get("partial_r2_ci_low"),
        "partial_r2_ci_high": post.get("partial_r2_ci_high"),
        "weight_prior_ci": post.get("weight_prior_ci"),
        "weight_prior_cis": post.get("weight_prior_cis"),
        "weight_width_ratio": post.get("weight_width_ratio"),
        "priors": post.get("priors"),
        "rhat_max": post.get("rhat_max"),
        "ess_min": post.get("ess_min"),
        "warm_start": post.get("warm_start"),
        "spatial_tuning": g("__spatial_tuning__"),
        "divergences": post.get("divergences"),
        "sampler": post.get("sampler"),
        "converged": post.get("converged"),
        # The grid axes the posterior estimated rather than the sweep picked.
        "radius_kernel": post.get("radius_kernel"),
        "radius_prior": post.get("radius_prior", "rungs"),
        "ladder_spacing": post.get("ladder_spacing"),
        "radii": post.get("radii"),
        "radius_profile": post.get("radius_profile"),
        "projected_pick": post.get("projected_pick"),
        "peak_radius_mean": post.get("peak_radius_mean"),
        "peak_radius_ci_low": post.get("peak_radius_ci_low"),
        "peak_radius_ci_high": post.get("peak_radius_ci_high"),
        "peak_radius_prior_ci": post.get("peak_radius_prior_ci"),
        "peak_radius_prior_cis": post.get("peak_radius_prior_cis"),
        "peak_radius_width_ratio": post.get("peak_radius_width_ratio"),
        "r50_mean": post.get("r50_mean"),
        "r50_ci_low": post.get("r50_ci_low"),
        "r50_ci_high": post.get("r50_ci_high"),
        "r90_mean": post.get("r90_mean"),
        "r90_ci_low": post.get("r90_ci_low"),
        "r90_ci_high": post.get("r90_ci_high"),
        "implied_weight_curve": post.get("implied_weight_curve"),
        "distance_scale": post.get("distance_scale"),
        "distance_basis": post.get("distance_basis"),
        "distance_area": post.get("distance_area"),
        "stats": post.get("stats"),
        "aggregator_mean": post.get("aggregator_mean"),
        "aggregator_ci_low": post.get("aggregator_ci_low"),
        "aggregator_ci_high": post.get("aggregator_ci_high"),
        "aggregator_prior_ci": post.get("aggregator_prior_ci"),
        "aggregator_prior_cis": post.get("aggregator_prior_cis"),
        "aggregator_width_ratio": post.get("aggregator_width_ratio"),
        "aggregator_uniform": post.get("aggregator_uniform"),
        "aggregator_informative": post.get("aggregator_informative"),
        # Does the discovery reproduce, and does it beat a single channel?
        "discovery": disc,
        "holdout_gain": gain,
        "null_calibration": null,
        # Which street-view rungs were searched, and what the gate dropped.
        "coverage": g("__coverage__"),
        "elapsed_s": g("__elapsed_s__"),
    }


def _direction_sign(engine: Any, params: dict, metric: str) -> int:
    """``+1`` / ``-1`` sign of the greenery↔outcome relationship on the test set.

    Distance correlation is unsigned, so the report needs a separate direction
    indicator. It conditions on what the held-out score did: the covariates
    and, in a spatially adjusted run, the score's spatial smooth. Returns
    ``+1`` (neutral) on any failure.
    """
    from .. import mixed_effects_scoring as _me
    from .. import objective_scoring as _scoring

    try:
        res = engine.evaluate_on_test(
            params=params, metric=metric, return_predictions=True
        )
        target = np.asarray(res.get("targets"), dtype=np.float64)
        pred = np.asarray(res.get("predictions"), dtype=np.float64)
        cov = res.get("covariates")
        # A MixedLM objective's direction is the sign of its own greenery
        # coefficient; a pooled rank correlation would ignore the panel and can
        # disagree with the model being reported.
        if (
            getattr(engine, "is_longitudinal", False)
            and metric in _me.MIXEDLM_METRICS
            and res.get("entity_id") is not None
        ):
            spec = engine.longitudinal_spec
            coef = _me.score_mixedlm(
                "mixedlm_coef",
                target,
                pred,
                res.get("entity_id"),
                res.get("years_since_baseline"),
                covariates=cov,
                include_time_fixed=engine._effective_time_fixed(spec),
                random_slope=spec.random_slope_time,
                spatial_basis=res.get("spatial_basis"),
                spatial_method=engine._scoring_spatial_method,
                target=spec.association_target,
            )
            return 1 if float(coef) >= 0 else -1
        return int(
            _scoring.relationship_sign(
                target,
                pred,
                cov,
                spatial_basis=res.get("spatial_basis"),
                spatial_method=getattr(engine, "_scoring_spatial_method", "none"),
                **getattr(engine, "_residualize_options", {}),
            )
        )
    except Exception:
        return 1


def _negative_control_report(
    engine: Any, params: dict, metric: str, n_boot: int, *, label: str, log: Any
) -> dict | None:
    """One study's negative-control transfer test, or ``None`` without controls.

    The per-control results are also written onto ``params`` under
    ``__negative_control__`` as ``{control: {split: result}}``, so the params a
    study is saved with carry their own specificity check.
    """
    try:
        report = engine.compute_negative_controls(
            params, metric=metric, n_boot=int(n_boot), seed=42
        )
    except Exception as exc:
        log("WARN", f"[{label}] Negative-control transfer test failed: {exc}")
        return None
    if report and report.get("splits"):
        params["__negative_control__"] = {
            name: {
                split: res["controls"][name]
                for split, res in report["splits"].items()
                if name in res["controls"]
            }
            for name in report.get("controls", [])
        }
    return report


# ────────────────────────────────────────────────────────────────────
# Comparator exposures
# ────────────────────────────────────────────────────────────────────

_SPLITS = ("test", "train_val", "all")


def _exposure_splits(
    test_results: dict | None, effects: dict | None, slopes: dict | None
) -> dict[str, dict]:
    """One exposure's ``{split: score, lower, upper, p_value, n, beta, ...}``.

    The held-out row takes its score and interval from the test-set headline
    (``evaluate_on_test`` and its bootstrap CI) and its p-value from the
    held-out permutation test, as the CGI's headline does; ``train_val`` and
    ``all`` are the descriptive ``evaluate_effects`` slices. ``beta`` is the
    covariate-adjusted slope in SD units (``compute_partial_slopes``), with its
    ``spatial_adjustment`` record when the run is spatially adjusted.
    """
    out: dict[str, dict] = {}
    for split in _SPLITS:
        e = (effects or {}).get(split) or {}
        s = (slopes or {}).get(split) or {}
        row = {
            "score": e.get("score"),
            "lower": e.get("lower"),
            "upper": e.get("upper"),
            "p_value": e.get("p_value"),
            "n": e.get("n", s.get("n")),
            "beta": s.get("beta"),
            "beta_ci_low": s.get("ci_low"),
            "beta_ci_high": s.get("ci_high"),
        }
        if s.get("spatial_adjustment") is not None:
            row["spatial_adjustment"] = s["spatial_adjustment"]
        if split == "test" and test_results:
            ci = test_results.get("test_ci") or {}
            row["score"] = test_results.get("test_score")
            row["lower"], row["upper"] = ci.get("lower"), ci.get("upper")
            if row["p_value"] is None:
                row["p_value"] = test_results.get("test_pvalue")
        out[split] = row
    return out


def _comparator_report(
    engine: Any,
    column: str,
    cgi_params: dict,
    metric: str,
    *,
    primary: bool,
    n_ci: int,
    n_effects_boot: int,
    n_perm: int,
    n_paired: int,
    iqr: float | None,
    label: str,
    log: Any,
) -> dict:
    """Score target ``column`` as a frozen exposure, exactly as the CGI is.

    With the engine pinned to :func:`geofuse.fusion.comparator_mode`, the
    column runs through the CGI's own held-out headline, its bootstrap,
    permutation test, subset slices, exposure-response table and negative
    controls; the paired CGI − comparator difference follows on the held-out
    rows both are observed on. A step that fails is logged and left empty.
    """
    from .. import JobCancelled
    from ..fusion import comparator_mode

    mode = comparator_mode(column)
    params = {"comparator": column}
    out: dict = {"primary": bool(primary), "status": "ok"}
    previous = engine._active_greenery_channel
    engine._active_greenery_channel = mode
    try:
        test = engine.evaluate_on_test(params=params, metric=metric)
        try:
            test["test_ci"] = engine.bootstrap_test_score_ci(
                params,
                metric,
                n_bootstrap=int(n_ci),
                ci_level=0.95,
                method="percentile",
                seed=42,
            )
        except JobCancelled:
            raise
        except Exception as exc:
            log("WARN", f"[{label}] Comparator '{column}' bootstrap CI failed: {exc}")
        effects = engine.evaluate_effects(
            params,
            metric,
            n_bootstrap=int(n_effects_boot),
            n_perm=int(n_perm),
            seed=42,
        )
        out.update(
            _exposure_splits(test, effects, engine.compute_partial_slopes(params))
        )
        out["test_results"] = test
        out["direction"] = _direction_sign(engine, params, metric)
        try:
            out["effects"] = engine.compute_exposure_response(params=params, iqr=iqr)
        except JobCancelled:
            raise
        except Exception as exc:
            log("WARN", f"[{label}] Comparator '{column}' exposure-response: {exc}")
        out["negative_controls"] = _negative_control_report(
            engine, params, metric, n_paired, label=f"{label}/{column}", log=log
        )
    except JobCancelled:
        raise
    except Exception as exc:
        log("WARN", f"[{label}] Comparator '{column}' could not be scored: {exc}")
        out["status"] = f"failed: {exc}"
    finally:
        engine._active_greenery_channel = previous
    out["n"] = {split: (out.get(split) or {}).get("n") for split in _SPLITS}

    paired = None
    try:
        paired = engine.paired_objective_difference(
            cgi_params, params, mode, metric, n_bootstrap=int(n_paired), seed=42
        )
    except JobCancelled:
        raise
    except Exception as exc:
        log("WARN", f"[{label}] CGI vs comparator '{column}' failed: {exc}")
    if paired:
        paired["comparator"] = column
        paired["primary"] = bool(primary)
    out["paired"] = paired
    return out


def _comparator_family(comparators: dict[str, dict]) -> list[dict]:
    """The paired CGI − comparator rows, Holm-corrected over the primary ones.

    Only the pre-specified primary comparators form the confirmatory family;
    the others keep their unadjusted p-value and are marked ``descriptive``.
    """
    from .. import statistical_testing as _stats

    rows = [c["paired"] for c in comparators.values() if c.get("paired")]
    primary = [r for r in rows if r.get("primary")]
    holm = _stats.holm_bonferroni([r.get("p_value") for r in primary])
    for r, hp in zip(primary, holm, strict=True):
        r["p_value_holm"] = None if hp != hp else float(hp)
        r["family_size"] = len(primary)
        r["descriptive"] = False
    for r in rows:
        if not r.get("primary"):
            r["p_value_holm"] = None
            r["family_size"] = len(primary)
            r["descriptive"] = True
    for r in rows:
        r["verdict"] = paired_verdict(r)
    return rows


# ────────────────────────────────────────────────────────────────────
# Specificity contrast
# ────────────────────────────────────────────────────────────────────


def specificity_exposures(
    comparators: list[str],
    primary: list[str],
    channel: str | None,
    channel_params: dict | None,
) -> dict[str, dict]:
    """The exposures the CGI's specificity is contrasted with.

    Each of ``comparators`` (``kind`` comparator, ``primary`` when it is one of
    ``primary``, or when none is) and the comparison ``channel`` with its own
    params (``kind`` channel), as ``{name: {kind, primary, channel, params}}``,
    where ``channel`` is the engine's active-channel name for the exposure. A
    channel named like a comparator is keyed ``channel:<name>``.
    """
    from ..fusion import comparator_mode

    primary_set = set(primary or comparators)
    out: dict[str, dict] = {
        c: {
            "kind": "comparator",
            "primary": c in primary_set,
            "channel": comparator_mode(c),
            "params": {"comparator": c},
        }
        for c in comparators
    }
    if channel is not None and channel_params is not None:
        key = channel if channel not in out else f"channel:{channel}"
        out[key] = {
            "kind": "channel",
            "primary": None,
            "channel": channel,
            "params": dict(channel_params),
        }
    return out


def _specificity_report(
    engine: Any,
    cgi_params: dict,
    exposures: dict[str, dict],
    n_boot: int,
    *,
    label: str,
    log: Any,
) -> dict | None:
    """The CGI's specificity contrast with ``exposures``, Holm-corrected.

    Runs ``engine.compute_specificity_contrast`` on
    :func:`specificity_exposures`' entries. Each row gains ``kind`` and
    ``primary``; per control, the primary comparators' rows form one Holm
    family (``p_value_holm``, ``None`` on the other rows), as the paired
    CGI − comparator rows do. ``exposure_info`` records each exposure's kind
    and primary flag. ``log=None`` keeps it quiet. A failure is logged and
    gives ``None``.
    """
    from .. import JobCancelled
    from .. import statistical_testing as _stats

    try:
        report = engine.compute_specificity_contrast(
            cgi_params,
            {k: (v["channel"], v["params"]) for k, v in exposures.items()},
            n_boot=int(n_boot),
            seed=42,
        )
    except JobCancelled:
        raise
    except Exception as exc:
        if log is not None:
            log("WARN", f"[{label}] Specificity contrast failed: {exc}")
        return None
    if not report or report.get("skipped"):
        return report
    report["exposure_info"] = {
        k: {"kind": v["kind"], "primary": v["primary"]} for k, v in exposures.items()
    }
    rows = report["rows"]
    for r in rows:
        info = report["exposure_info"].get(r["exposure"]) or {}
        r["kind"], r["primary"] = info.get("kind"), info.get("primary")
        r["p_value_holm"] = None
    for control in report["controls"]:
        family = [
            r
            for r in rows
            if r["control"] == control and r["kind"] == "comparator" and r["primary"]
        ]
        holm = _stats.holm_bonferroni([r["p_value"] for r in family])
        for r, hp in zip(family, holm, strict=True):
            r["p_value_holm"] = None if hp != hp else float(hp)
    for r in rows if log is not None else []:
        ci = f"[{_fmt_num(r['ci_low'], '+.4f')}, {_fmt_num(r['ci_high'], '+.4f')}]"
        holm = r["p_value_holm"]
        spatial = spatial_label(r.get("spatial_adjustment"))
        log(
            "OK",
            f"[{label}] Specificity vs `{r['exposure']}` on '{r['control']}': "
            f"D_cgi={_fmt_num(r['d_cgi'], '+.4f')}, "
            f"D_e={_fmt_num(r['d_exposure'], '+.4f')}, "
            f"ΔD={_fmt_num(r['delta_d'], '+.4f')} {ci}, "
            f"p={_fmt_num(r['p_value'], '.3g')}"
            + (f", Holm p={_fmt_num(holm, '.3g')}" if holm is not None else "")
            + f" (n={r['n']}"
            + (f", {spatial}" if spatial else "")
            + ").",
        )
    return report


def _fmt_num(value: Any, spec: str) -> str:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "n/a"
    return format(v, spec) if np.isfinite(v) else "n/a"


# Readings of a paired CGI-vs-exposure row, in the order the checks run.
PAIRED_VERDICTS = ("CGI better", "standalone better", "no difference", "no inference")


def paired_verdict(row: dict, alpha: float = 0.05) -> str:
    """Held-out reading of one paired CGI-vs-exposure row.

    ``CGI better`` when the Holm p-value (the raw one when there is no Holm
    correction) of the one-sided test CGI > exposure is below ``alpha``;
    ``standalone better`` when the whole interval lies below zero; ``no
    difference`` otherwise, and ``no inference`` when the held-out rows gave
    no p-value.
    """
    p = row.get("p_value_holm")
    if p is None:
        p = row.get("p_value")
    if p is None or not np.isfinite(float(p)):
        return "no inference"
    diff = row.get("observed_diff")
    if float(p) < alpha and diff is not None and float(diff) > 0:
        return "CGI better"
    upper = row.get("upper")
    if upper is not None and np.isfinite(float(upper)) and float(upper) < 0:
        return "standalone better"
    return "no difference"


def comparison_channel(
    standalones_bundle: dict, channels: list[str], metric: str
) -> tuple[str | None, dict[str, float]]:
    """The single channel the CGI is compared against, and its scores.

    The channel whose standalone scores best on the train+val pool (the
    ``train`` subset score), direction-aware, so the test rows the comparison
    is then read on never choose it. Returns ``(None, {})`` when no channel in
    ``channels`` has a finite pool score.
    """
    from .. import mixed_effects_scoring as _me
    from .. import objective_scoring as _scoring

    higher_is_better = (
        metric in _scoring.HIGHER_IS_BETTER or metric in _me.HIGHER_IS_BETTER
    )
    scores: dict[str, float] = {}
    for ch in channels:
        b = standalones_bundle.get(ch)
        if not b:
            continue
        ts = ((b.get("subset_scores") or {}).get("train") or {}).get("score")
        if ts is None or not np.isfinite(float(ts)):
            continue
        scores[ch] = float(ts)
    if not scores:
        return None, {}
    sign = 1.0 if higher_is_better else -1.0
    return max(scores, key=lambda ch: sign * scores[ch]), scores


def _compare_cgi_vs_standalone(
    engine: Any,
    standalones_bundle: dict,
    cgi_params: dict,
    metric: str,
    *,
    longitudinal: bool,
    log,
) -> dict | None:
    """In-sample AIC/BIC: do the other channels earn their keep over one?

    The reduced model's channel is :func:`comparison_channel`, chosen on the
    train+val pool. The full and reduced (that channel) models are fit on the
    whole dataset's per-entity channel design built at the CGI winning
    aggregation params, so both are in-sample statistics, secondary to the
    held-out paired test. Returns ``None`` when no standalone qualifies or the
    design / fit fails.

    The channel names come from the design rather than from a fixed list: a
    two-channel study's design has two columns, and an index taken against the
    three-channel names would point at the wrong one.
    """
    from .. import mixed_effects_scoring as _me
    from .. import objective_scoring as _scoring

    try:
        design = engine.build_channel_design(cgi_params, subset="all")
    except Exception as exc:
        log("WARN", f"AIC/BIC channel design failed: {exc}")
        return None

    chans = list(design["channel_names"])
    best_ch, pool_scores = comparison_channel(standalones_bundle, chans, metric)
    if best_ch is None:
        return None
    best_idx = chans.index(best_ch)

    X = design["channels"]
    target = design["target"]
    cov = design["covariates"]
    try:
        # Route on the *metric*, not merely on a spec being present — the same
        # rule ``_score_greenery`` uses. A year-aware cross-sectional run
        # carries a longitudinal spec (to assign a greenery file per
        # measurement year) but scores with OLS, and its entity ids are
        # synthesised one-per-row. Handing that to a per-entity random
        # intercept asks it to separate between- from within-entity variance
        # from singleton groups, which is unidentified and simply fails to
        # converge — taking the CGI-vs-standalone verdict down with it.
        panel_metric = metric in _me.MIXEDLM_METRICS
        if longitudinal and panel_metric and design.get("entity_id") is not None:
            out = _me.compare_models_aic_bic_mixedlm(
                target,
                X,
                chans,
                best_idx,
                design["entity_id"],
                design["years_since_baseline"],
                covariates=cov,
            )
        else:
            out = _scoring.compare_models_aic_bic(
                target, X, chans, best_idx, covariates=cov
            )
    except Exception as exc:
        log("WARN", f"AIC/BIC comparison failed: {exc}")
        return None
    out["in_sample"] = True
    out["best_channel_selected_on"] = "train_val"
    out["train_val_scores"] = pool_scores
    return out


def _jsonsafe_results(obj, _depth: int = 0):
    """Recursively convert a fusion results payload to JSON-serializable types.

    Heavy or non-serializable values (DataFrames, ndarrays, per-trial pools)
    are dropped — they're reproducible from the on-disk artifacts — so the
    compact bundle written beside the job can rehydrate the results view after
    a Streamlit restart without pinning engines in memory.
    """
    if _depth > 12:
        return None
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return None
    if isinstance(obj, dict):
        out: dict = {}
        for k, v in obj.items():
            if k in (
                "composite_df",
                "robust_trials",
                "per_trial_test",
                "all_completed_trials",
            ):
                continue
            out[str(k)] = _jsonsafe_results(v, _depth + 1)
        return out
    if isinstance(obj, (list, tuple, set)):
        return [_jsonsafe_results(v, _depth + 1) for v in obj]
    try:
        import pandas as _pd

        if isinstance(obj, (_pd.DataFrame, _pd.Series)):
            return None
    except Exception:
        pass
    try:
        s = str(obj)
        return s if len(s) <= 2000 else None
    except Exception:
        return None
