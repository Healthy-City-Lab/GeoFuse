"""Negative-control transfer test: specificity of a tuned exposure.

A confounder U that moves with the exposure and drives both the target and the
control makes the target association partly non-specific. These tests plant
exactly that and check that the control picks up the confounded part, that the
paired contrast separates a real effect from a shared one, and that the flag
fires when there is nothing specific to find.
"""

import os
import sys
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np

from geofuse import bayesian_index as bi
from geofuse import negative_controls as nc


class TestPartialSlope(unittest.TestCase):
    def test_matches_ols_with_covariates(self):
        import statsmodels.api as sm

        rng = np.random.default_rng(1)
        n = 500
        cov = np.column_stack([rng.normal(size=n), rng.integers(0, 3, size=n)])
        x = 0.5 * cov[:, 0] + rng.normal(size=n)
        y = 0.3 * x + 0.8 * cov[:, 0] + rng.normal(size=n)
        got = nc.partial_slope(x, y, cov)
        fit = sm.OLS(y, sm.add_constant(np.column_stack([x, cov]))).fit()
        self.assertAlmostEqual(got["t"], float(fit.tvalues[1]), places=8)
        self.assertEqual(got["df"], int(fit.df_resid))
        # In SD units of the residuals the slope is the partial correlation.
        q, _ = bi.covariate_basis(cov, n)
        xr, yr = x - q @ (q.T @ x), y - q @ (q.T @ y)
        self.assertAlmostEqual(got["beta"], float(np.corrcoef(xr, yr)[0, 1]), places=10)
        self.assertLess(got["ci_low"], got["beta"])
        self.assertGreater(got["ci_high"], got["beta"])

    def test_missing_rows_are_dropped_not_propagated(self):
        rng = np.random.default_rng(2)
        x, y = rng.normal(size=200), rng.normal(size=200)
        y[:5] = np.nan
        got = nc.partial_slope(x, y)
        self.assertEqual(got["n"], 195)
        self.assertTrue(np.isfinite(got["beta"]))


class TestPairedContrast(unittest.TestCase):
    @staticmethod
    def _data(n=800, seed=3, clusters=None):
        """With ``clusters``, the target's slope varies by area.

        A shock shared by every variable moves both slopes together and cancels
        in Δ; an area-level slope is the clustering Δ is sensitive to.
        """
        rng = np.random.default_rng(seed)
        x = rng.normal(size=n)
        slope = 0.4
        if clusters is not None:
            slope = 0.4 + rng.normal(0.0, 0.4, size=clusters)[np.arange(n) % clusters]
        a = slope * x + rng.normal(size=n)
        b = 0.1 * x + rng.normal(size=n)
        cov = rng.normal(size=(n, 2))
        return x, a, b, cov

    def test_unit_weights_reproduce_the_two_partial_slopes(self):
        x, a, b, cov = self._data()
        got = nc.paired_contrast(x, a, b, cov, n_boot=0)
        ba = nc.partial_slope(x, a, cov)["beta"]
        bb = nc.partial_slope(x, b, cov)["beta"]
        self.assertAlmostEqual(got["delta"], abs(ba) - abs(bb), places=10)
        self.assertAlmostEqual(got["ratio"], bb / ba, places=10)

    def test_the_interval_covers_the_estimate_and_excludes_zero_here(self):
        x, a, b, cov = self._data()
        got = nc.paired_contrast(x, a, b, cov, n_boot=1000, seed=4)
        self.assertLess(got["ci_low"], got["delta"])
        self.assertGreater(got["ci_high"], got["delta"])
        self.assertGreater(got["ci_low"], 0.0)

    def test_resampling_whole_clusters_widens_a_clustered_interval(self):
        n, k = 800, 40
        x, a, b, cov = self._data(n=n, clusters=k)
        labels = np.arange(n) % k
        ent = nc.paired_contrast(x, a, b, cov, n_boot=600, seed=5)
        clu = nc.paired_contrast(x, a, b, cov, n_boot=600, seed=5, clusters=labels)
        self.assertEqual(clu["clusters"], k)
        self.assertGreater(
            clu["ci_high"] - clu["ci_low"], ent["ci_high"] - ent["ci_low"]
        )

    def test_the_contrast_uses_rows_where_both_outcomes_exist(self):
        x, a, b, cov = self._data()
        b = b.copy()
        b[:30] = np.nan
        got = nc.paired_contrast(x, a, b, cov, n_boot=0)
        self.assertEqual(got["n"], len(x) - 30)


def _confounded(n=3000, effect=0.25, seed=0):
    """Two-channel tensor; U rides on channel 0 at rung 0 and drives both outcomes.

    The target additionally responds to channel 1 at rung 2 when ``effect`` is
    non-zero. The control responds to U only.
    """
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 2, 3, 1))
    u = rng.normal(size=n)
    X[:, 0, 0, 0] = 0.7 * u + 0.7 * rng.normal(size=n)
    target = 0.3 * u + effect * X[:, 1, 2, 0] + rng.normal(size=n)
    control = 0.3 * u + rng.normal(size=n)
    return X, target, control


def _tune_and_transfer(X, target, control, seed=0, n_boot=400):
    """Tune on 75 % of rows exactly as the sweep does, transfer on the rest."""
    n = len(target)
    te = np.random.default_rng(seed + 100).random(n) < 0.25
    tr = ~te
    yr, Xr = bi.prep(X[tr], target[tr], None)
    res = bi.sweep(
        Xr,
        np.array([100.0, 300.0, 900.0]),
        ["mean"],
        yr,
        channels=("a", "b"),
        channel_index=(0, 1),
        splits=6,
        workers=1,
        forms=("linear",),
    )
    cols = list(res.columns)
    flat = X.reshape(n, -1)
    mu, sd = flat[tr][:, cols].mean(0), flat[tr][:, cols].std(0)
    apply_fn, _ = bi.build_index((flat[tr][:, cols] - mu) / sd, yr)
    exposure = apply_fn((flat[te][:, cols] - mu) / sd)
    return (
        nc.transfer_test(
            exposure, target[te], {"grip": control[te]}, n_boot=n_boot, seed=seed
        ),
        res,
    )


class TestTransferAcceptance(unittest.TestCase):
    """The tracker's G1 acceptance scenarios, tuned through the real sweep."""

    def test_a_real_effect_beats_the_shared_confounding(self):
        out, res = _tune_and_transfer(*_confounded(effect=0.25))
        grip = out["controls"]["grip"]
        self.assertGreater(grip["delta"], 0.0)
        self.assertGreater(grip["delta_ci_low"], 0.0)
        self.assertFalse(grip["nonspecific"])
        # The control's slope is the confounded part: positive, and well below
        # the target's.
        self.assertGreater(grip["beta"], 0.0)
        self.assertLess(grip["beta"], out["target"]["beta"])

    def test_no_true_effect_is_flagged_nonspecific_in_most_replicates(self):
        flags = []
        for s in range(6):
            out, _ = _tune_and_transfer(*_confounded(effect=0.0, seed=s), seed=s)
            flags.append(out["controls"]["grip"]["nonspecific"])
        self.assertGreaterEqual(sum(flags), 4, flags)

    def test_no_controls_means_no_entries(self):
        x = np.random.default_rng(0).normal(size=100)
        out = nc.transfer_test(x, x + 1.0, {})
        self.assertEqual(out["controls"], {})


def _engine_stub(n_ent=400, n_test=100, seed=7, controls=("grip",)):
    """Pixel frame with two rows per entity, and the per-entity applied frame.

    The engine's own reporting helpers are bound onto a bare namespace, so what
    runs is the real alignment, split and transfer code over a frame the test
    controls completely.
    """
    import types

    import pandas as pd

    from geofuse.fusion import MetricFusionEngine as E

    rng = np.random.default_rng(seed)
    u = rng.normal(size=n_ent)
    composite = 0.7 * u + rng.normal(size=n_ent)
    target = 0.3 * u + 0.3 * composite + rng.normal(size=n_ent)
    grip = 0.3 * u + rng.normal(size=n_ent)
    grip[:12] = np.nan  # missing for a few entities
    age = rng.normal(size=n_ent)
    pid = np.repeat(np.arange(n_ent), 2)
    full = pd.DataFrame(
        {
            "polygon_id": pid,
            "target": target[pid],
            "age": age[pid],
            "grip": grip[pid],
            "fsa": (pid // 10).astype(str),
        }
    )
    applied = pd.DataFrame(
        {"polygon_id": np.arange(n_ent), "target": target, "composite": composite}
    )
    eng = types.SimpleNamespace(
        negative_control_columns=list(controls),
        comparator_columns=[],
        is_panel=False,
        covariate_columns=["age"],
        _covariate_dummy_map={},
        test_data=full[full["polygon_id"] < n_test],
        spatial_adjust_method="none",
        _basis="none",
        _scoring_spatial_method="none",
    )
    eng.apply_fusion = lambda weights=None: applied
    eng._full_data_frame = lambda: full
    for name in (
        "_reporting_covariate_matrix",
        "_reporting_raw_column",
        "_reporting_clusters",
        "_test_entity_mask",
        "_whole_data_coords",
        "_slope_smooths",
        "compute_negative_controls",
    ):
        setattr(eng, name, types.MethodType(getattr(E, name), eng))
    eng._finite_rows = E._finite_rows
    return eng


class TestEngineTransfer(unittest.TestCase):
    def test_both_splits_are_scored_and_a_missing_control_costs_only_itself(self):
        out = _engine_stub().compute_negative_controls({}, metric="r2", n_boot=200)
        test = out["splits"]["test"]
        self.assertEqual(test["target"]["n"], 100)
        self.assertEqual(test["controls"]["grip"]["n"], 88)
        self.assertEqual(out["splits"]["train_val"]["target"]["n"], 300)
        self.assertIsNotNone(test["controls"]["grip"]["objective"])
        self.assertIn("nonspecific", test["controls"]["grip"])

    def test_whole_areas_are_resampled_on_request(self):
        out = _engine_stub().compute_negative_controls(
            {}, n_boot=50, cluster_column="fsa"
        )
        self.assertEqual(out["cluster_column"], "fsa")

    def test_no_controls_returns_nothing(self):
        self.assertIsNone(_engine_stub(controls=()).compute_negative_controls({}))


    def test_carrying_a_control_never_adds_a_nan_gate(self):
        import pandas as pd

        from geofuse.fusion import MetricFusionEngine as E

        eng = _engine_stub()
        frame = pd.DataFrame({"target": [1.0, 2.0, 3.0]})
        gdf = pd.DataFrame({"grip": ["4.5", None, "x"]})
        E._carry_negative_controls(eng, frame, gdf)
        self.assertEqual(len(frame), 3)
        self.assertEqual(frame["grip"].iloc[0], 4.5)
        self.assertTrue(np.isnan(frame["grip"].iloc[2]))


class TestConcordance(unittest.TestCase):
    @staticmethod
    def _summary(profile, agg, r50, w, pick, beta=0.1, form="linear"):
        return {
            "channels": ["ndvi", "gvi"],
            "radius_profile": profile,
            "aggregator_mean": agg,
            "r50_mean": r50,
            "weight_mean": w,
            "projected_pick": pick,
            "beta_mean": beta,
            "beta_ci_low": 0.0,
            "beta_ci_high": 0.2,
            "form": form,
        }

    def test_identical_tunings_have_zero_distance_and_the_same_cells(self):
        s = self._summary(
            [[0.2, 0.8], [0.5, 0.5]],
            [[1.0, 0.0], [0.5, 0.5]],
            [100.0, 300.0],
            [0.6, 0.4],
            [[500, "mean"], [250, "p10"]],
        )
        out = nc.concordance(s, s)
        for row in out["channels"].values():
            self.assertEqual(row["radius_profile_tv"], 0.0)
            self.assertEqual(row["aggregator_tv"], 0.0)
            self.assertEqual(row["abs_delta_r50"], 0.0)
            self.assertTrue(row["same_pick"])

    def test_disjoint_tunings_are_one_apart(self):
        a = self._summary(
            [[1.0, 0.0], [1.0, 0.0]],
            [[1.0, 0.0], [1.0, 0.0]],
            [70.0, 70.0],
            [0.9, 0.1],
            [[100, "mean"], [100, "mean"]],
        )
        b = self._summary(
            [[0.0, 1.0], [0.0, 1.0]],
            [[0.0, 1.0], [0.0, 1.0]],
            [700.0, 700.0],
            [0.1, 0.9],
            [[900, "p90"], [900, "p90"]],
            beta=0.3,
            form="synergy",
        )
        out = nc.concordance(a, b)
        row = out["channels"]["ndvi"]
        self.assertEqual(row["radius_profile_tv"], 1.0)
        self.assertEqual(row["aggregator_tv"], 1.0)
        self.assertAlmostEqual(row["abs_delta_r50"], 630.0)
        self.assertAlmostEqual(row["abs_delta_weight"], 0.8)
        self.assertFalse(row["same_pick"])
        self.assertEqual(
            (out["form_target"], out["form_control"]), ("linear", "synergy")
        )
        self.assertEqual(out["control_beta"], 0.3)


class TestRetuneLedgerStage(unittest.TestCase):
    def test_the_stage_appears_only_when_asked_for(self):
        from geofuse.jobs.fusion_outputs import _build_fusion_ledger

        keys = [
            s.key
            for s in _build_fusion_ledger(
                ["Y"], multi=False, negative_control_retune=True
            ).stages
        ]
        self.assertEqual(keys[-1], "negative_control_retune")
        keys = [s.key for s in _build_fusion_ledger(["Y"], multi=False).stages]
        self.assertNotIn("negative_control_retune", keys)


# ────────────────────────────────────────────────────────────────────
# Panels (mixed-effects targets)
# ────────────────────────────────────────────────────────────────────


def _panel(n_ent=240, waves=3, effect=0.3, seed=0):
    """Entities over ``waves`` waves; U rides on the exposure's level and
    drives the level of both outcomes, the target also responds to the
    exposure when ``effect`` is non-zero. Each outcome has its own entity
    intercept."""
    rng = np.random.default_rng(seed)
    eid = np.repeat(np.arange(n_ent), waves)
    t = np.tile(np.arange(waves, dtype=float) * 3.0, n_ent)
    u = rng.normal(size=n_ent)[eid]
    x = 0.7 * u + 0.7 * rng.normal(size=n_ent)[eid] + 0.3 * rng.normal(size=len(eid))
    target = (
        0.3 * u
        + effect * x
        + 0.5 * rng.normal(size=n_ent)[eid]
        + rng.normal(size=len(eid))
    )
    control = 0.3 * u + 0.5 * rng.normal(size=n_ent)[eid] + rng.normal(size=len(eid))
    return x, target, control, eid, t


def _level_fitter(t):
    from geofuse.mixed_effects_scoring import score_mixedlm

    def fit(y, x, rows, entity):
        return score_mixedlm(
            "mixedlm_coef",
            y,
            x,
            entity_id=entity,
            years_since_baseline=t[rows],
            return_term=True,
        )

    return fit


class TestTermInfluence(unittest.TestCase):
    def test_the_term_is_the_scored_coefficient_with_its_influence(self):
        from geofuse.mixed_effects_scoring import score_mixedlm

        x, y, _, eid, t = _panel(n_ent=150, seed=1)
        kw = dict(entity_id=eid, years_since_baseline=t)
        term = score_mixedlm("mixedlm_coef", y, x, return_term=True, **kw)
        coef, p = score_mixedlm("mixedlm_coef", y, x, return_pvalue=True, **kw)
        tstat = score_mixedlm("mixedlm_tstat", y, x, **kw)
        self.assertAlmostEqual(term["coef"], coef, places=12)
        self.assertAlmostEqual(abs(term["t"]), tstat, places=10)
        self.assertAlmostEqual(term["p"], p, places=12)
        self.assertEqual(term["n"], len(y))
        psi = term["influence"]
        np.testing.assert_array_equal(term["groups"], np.arange(150))
        # The contributions sum to zero, and on a correctly specified model
        # their sandwich variance is close to the model's own.
        self.assertLess(abs(psi.sum()), 1e-10)
        robust = np.sqrt(150 / 149 * np.sum(psi**2))
        self.assertLess(abs(robust / term["se"] - 1.0), 0.15)

    def test_the_influence_is_exact_for_known_variances(self):
        from types import SimpleNamespace

        from geofuse.mixed_effects_scoring import term_influence

        rng = np.random.default_rng(4)
        groups = np.repeat(np.arange(30), rng.integers(1, 5, size=30))
        n = len(groups)
        X = np.column_stack([np.ones(n), rng.normal(size=n)])
        Z = np.ones((n, 1))
        y = X @ [0.5, 0.2] + rng.normal(size=30)[groups] + rng.normal(size=n)
        D, s2 = np.array([[0.7]]), 1.3
        V = s2 * np.eye(n) + (Z @ D @ Z.T) * (groups[:, None] == groups[None, :])
        Vi = np.linalg.inv(V)
        beta = np.linalg.solve(X.T @ Vi @ X, X.T @ Vi @ y)
        fit = SimpleNamespace(fe_params=beta, cov_re=D, scale=s2)
        _, psi = term_influence(fit, y, X, groups, Z, 1)
        A = np.linalg.inv(X.T @ Vi @ X) @ X.T @ Vi
        r = y - X @ beta
        expected = np.bincount(groups, A[1] * r)
        np.testing.assert_allclose(psi, expected, atol=1e-12)


class TestPanelTransfer(unittest.TestCase):
    """G8: the G1 scenarios on a panel, each outcome a mixed-effects fit."""

    def test_a_real_effect_beats_the_shared_confounding(self):
        x, y, c, eid, t = _panel(effect=0.3)
        out = nc.panel_transfer_test(x, y, {"grip": c}, _level_fitter(t), eid)
        grip = out["controls"]["grip"]
        self.assertGreater(grip["delta_ci_low"], 0.0)
        self.assertFalse(grip["nonspecific"])
        self.assertGreater(grip["beta"], 0.0)
        self.assertLess(grip["beta"], out["target"]["beta"])
        self.assertLess(grip["delta_ci_low"], grip["delta"])

    def test_no_true_effect_is_flagged_nonspecific(self):
        x, y, c, eid, t = _panel(effect=0.0, seed=2)
        out = nc.panel_transfer_test(x, y, {"grip": c}, _level_fitter(t), eid)
        self.assertTrue(out["controls"]["grip"]["nonspecific"])

    def test_the_interval_is_the_stacked_sandwich(self):
        x, y, c, eid, t = _panel(n_ent=60)
        rng = np.random.default_rng(5)
        psi_a, psi_b = rng.normal(size=60), rng.normal(size=60)

        fits = []

        def fit(yy, xx, rows, entity):
            k = len(fits)
            fits.append(k)
            return {
                "coef": (0.4, -0.1)[k],
                "se": 0.1,
                "n": len(rows),
                "groups": np.arange(60),
                "influence": (psi_a, psi_b)[k],
            }

        out = nc.panel_paired_contrast(x, y, c, fit, eid)
        half = 1.959963984540054 * np.sqrt(60 / 59 * np.sum((psi_a + psi_b) ** 2))
        self.assertAlmostEqual(out["delta"], 0.3, places=12)
        self.assertAlmostEqual(out["ci_high"] - out["delta"], half, places=10)

    def test_areas_sum_the_influence_of_their_entities(self):
        x, y, c, eid, t = _panel(n_ent=80)
        out = nc.panel_paired_contrast(
            x, y, c, _level_fitter(t), eid, clusters=eid // 8
        )
        self.assertEqual(out["clusters"], 10)
        self.assertTrue(np.isfinite(out["ci_low"]))

    def test_no_controls_means_no_entries(self):
        x, y, _, eid, t = _panel(n_ent=40)
        out = nc.panel_transfer_test(x, y, {}, _level_fitter(t), eid)
        self.assertEqual(out["controls"], {})


def _panel_engine_stub(n_ent=200, n_test=60, seed=3, metric="mixedlm_tstat"):
    """A panel engine over an applied frame that carries its own keys."""
    import types

    import pandas as pd

    from geofuse.fusion import MetricFusionEngine as E

    x, y, c, eid, t = _panel(n_ent=n_ent, seed=seed)
    c[:9] = np.nan
    rows = np.arange(len(eid))
    applied = pd.DataFrame(
        {
            "polygon_id": rows,
            "target": y,
            "composite": x,
            "entity_id": eid,
            "years_since_baseline": t,
        }
    )
    full = applied.assign(grip=c, fsa=(eid // 10).astype(str))
    spec = types.SimpleNamespace(
        scoring_metric=metric,
        association_target="level",
        random_slope_time=True,
        include_time_fixed_effect=True,
    )
    eng = types.SimpleNamespace(
        negative_control_columns=["grip"],
        is_panel=True,
        is_longitudinal=True,
        longitudinal_spec=spec,
        covariate_columns=[],
        _covariate_dummy_map={},
        _wave_control_columns=[],
        _time_fixed_effect_dropped=False,
        _basis="none",
        test_data=full[eid < n_test],
    )
    eng.apply_fusion = lambda weights=None: applied
    eng._full_data_frame = lambda: full
    for name in (
        "_reporting_covariate_matrix",
        "_reporting_raw_column",
        "_reporting_clusters",
        "_test_entity_mask",
        "_whole_data_longitudinal_keys",
        "_wave_labels_for_scoring",
        "_whole_data_wave_labels",
        "_effective_time_fixed",
        "_panel_negative_controls",
        "compute_negative_controls",
    ):
        setattr(eng, name, types.MethodType(getattr(E, name), eng))
    eng._finite_rows = E._finite_rows
    return eng


class TestPanelEngine(unittest.TestCase):
    def test_both_splits_are_scored_on_the_panel_rows(self):
        out = _panel_engine_stub().compute_negative_controls(
            {}, metric="mixedlm_tstat", cluster_column="fsa"
        )
        self.assertEqual(out["model"], "mixedlm:level")
        self.assertEqual(out["cluster_column"], "fsa")
        test = out["splits"]["test"]
        self.assertEqual(test["target"]["n"], 180)
        self.assertEqual(test["controls"]["grip"]["n"], 171)
        self.assertEqual(test["controls"]["grip"]["clusters"], 6)
        self.assertEqual(out["splits"]["train_val"]["target"]["n"], 420)
        self.assertGreater(test["target"]["objective"], 0.0)
        train = out["splits"]["train_val"]["controls"]["grip"]
        self.assertTrue(np.isfinite(train["delta_ci_low"]))
        self.assertIn("nonspecific", out)

    def test_a_binary_panel_is_skipped_and_says_so(self):
        out = _panel_engine_stub(metric="gee_logit_tstat").compute_negative_controls(
            {}
        )
        self.assertEqual(out["skipped"], "binary panel")


if __name__ == "__main__":
    unittest.main()
