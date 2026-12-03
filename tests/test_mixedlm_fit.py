"""MixedLM fits on random-intercept-only panels.

On these panels lbfgs can step to an extreme intercept variance where the GLS
cross-product matrix is singular and the fit raises; bfgs fits the same data.
A failed fit used to become the scorer's degenerate score.
"""

import os
import sys
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np

from geofuse import mixed_effects_scoring as mes


def _panel(n_ent=120, waves=3, seed=0):
    rng = np.random.default_rng(seed)
    eid = np.repeat(np.arange(n_ent), waves)
    t = np.tile(np.arange(waves, dtype=float) * 3.0, n_ent)
    u = rng.normal(size=n_ent)[eid]
    x = 0.7 * u + 0.7 * rng.normal(size=n_ent)[eid] + 0.3 * rng.normal(size=len(eid))
    y = 0.3 * u + 0.3 * x + 0.5 * rng.normal(size=n_ent)[eid]
    return x, y + rng.normal(size=len(eid)), eid, t


class TestRandomInterceptPanels(unittest.TestCase):
    def test_a_panel_lbfgs_cannot_fit_is_fitted_by_bfgs(self):
        x, y, eid, t = _panel()
        X = np.column_stack([np.ones(len(y)), x, t])
        Z = np.ones((len(y), 1))
        self.assertIsNone(mes._fit_mixedlm_once(y, X, eid, Z, reml=True))
        fit = mes._fit_mixedlm(y, X, eid, Z)
        self.assertIsNotNone(fit)
        self.assertAlmostEqual(float(fit.fe_params[1]), 0.588, places=2)

    def test_the_scorer_no_longer_returns_its_degenerate_score(self):
        x, y, eid, t = _panel()
        got = mes.score_mixedlm(
            "mixedlm_coef",
            y,
            x,
            entity_id=eid,
            years_since_baseline=t,
            random_slope=False,
            nan_on_fail=True,
        )
        self.assertTrue(np.isfinite(got))

    def test_a_fit_lbfgs_completes_is_unchanged(self):
        x, y, eid, t = _panel(seed=1)
        X = np.column_stack([np.ones(len(y)), x, t])
        Z = np.column_stack([np.ones(len(y)), t])
        first = mes._fit_mixedlm_once(y, X, eid, Z, reml=True)
        self.assertIsNotNone(first)
        np.testing.assert_array_equal(
            np.asarray(mes._fit_mixedlm(y, X, eid, Z).fe_params),
            np.asarray(first.fe_params),
        )


if __name__ == "__main__":
    unittest.main()
