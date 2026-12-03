"""Configurable priors of the index posterior.

``fit(priors=...)`` replaces any of the model's priors; without it every draw is
the one the model has always produced. The posterior records the priors it used,
and its prior intervals and width ratios are read from them, so the check of how
far the data moved a quantity compares against the prior that was really in the
model.
"""

import math
import os
import sys
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np

from geofuse import bayesian_index as bi

RADII = np.array([100.0, 200.0, 400.0, 800.0, 1600.0])


def _data(n=200, seed=0, channels=2):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, channels, len(RADII), 2))
    y = 0.3 * X[:, 0, 2, 0] + rng.normal(size=n)
    return X, y


def _posterior(priors=None, seed=0, draws=150, **kw):
    X, y = _data(seed=seed)
    post, _, grid_kwargs = bi.grid_posterior(
        X,
        y,
        channels=("ndvi", "gvi"),
        channel_index=[0, 1],
        radii=RADII,
        stats=("mean", "p50"),
        radius_idx=[list(range(len(RADII)))] * 2,
        form="linear",
        picked=((400, "mean"), (400, "mean")),
        draws=draws,
        warmup=draws,
        chains=1,
        seed=seed,
        priors=priors,
        **kw,
    )
    return post, grid_kwargs


def _prior_draws(priors, site, n=4000, **kw):
    """Draws of ``site`` from the prior of the model ``fit`` builds."""
    import jax
    import jax.numpy as jnp
    from numpyro.infer import Predictive

    X, y = _data(n=30)
    mcmc = bi.fit(
        X,
        y,
        radii=RADII,
        stats=("mean", "p50"),
        draws=2,
        warmup=2,
        chains=1,
        likelihood="rows",
        priors=priors,
        **kw,
    )
    pred = Predictive(mcmc.sampler.model, num_samples=n, return_sites=[site])
    return np.asarray(pred(jax.random.PRNGKey(1), jnp.asarray(X), None)[site])


class TestDefaults(unittest.TestCase):
    def test_no_priors_and_an_empty_table_draw_the_same(self):
        X, y = _data()
        kw = dict(radii=RADII, stats=("mean", "p50"), draws=40, warmup=40, chains=1)
        a = bi.fit(X, y, **kw).get_samples()
        b = bi.fit(X, y, priors={}, **kw).get_samples()
        for k in a:
            np.testing.assert_array_equal(np.asarray(a[k]), np.asarray(b[k]))

    def test_the_defaults_are_the_ladders(self):
        P = bi.resolve_priors(None, n_channels=2, radii=RADII, n_stats=2)
        center, spread = bi._radius_prior(RADII, "rungs")
        np.testing.assert_array_equal(P["mu_center"], [center, center])
        np.testing.assert_array_equal(P["kw_loc"], [math.log(spread)] * 2)
        np.testing.assert_array_equal(P["weight_concentration"], [1.0, 1.0])
        self.assertEqual(
            (P["beta_scale"], P["sigma_scale"], P["sigma_u_scale"]), (1.0, 2.0, 1.0)
        )

    def test_a_nan_entry_keeps_that_channels_default(self):
        P = bi.resolve_priors(
            {"mu_center": [6.0, float("nan")], "kw_loc": -0.5},
            n_channels=2,
            radii=RADII,
            n_stats=2,
        )
        center, _ = bi._radius_prior(RADII, "rungs")
        np.testing.assert_array_equal(P["mu_center"], [6.0, center])
        np.testing.assert_array_equal(P["kw_loc"], [-0.5, -0.5])


class TestPriorsEnterTheModel(unittest.TestCase):
    def test_a_tight_location_prior_holds_the_kernel_peak(self):
        mu = math.log(1500.0)
        post, kwargs = _posterior({"mu_center": mu, "mu_scale": 0.02})
        self.assertEqual(kwargs["priors"]["mu_center"], mu)
        peak = np.asarray(post.peak_radius)
        self.assertLess(abs(np.median(peak[:, 0]) / 1500.0 - 1.0), 0.05)
        loose, _ = _posterior()
        self.assertGreater(
            np.percentile(loose.peak_radius[:, 0], 97.5)
            - np.percentile(loose.peak_radius[:, 0], 2.5),
            np.percentile(peak[:, 0], 97.5) - np.percentile(peak[:, 0], 2.5),
        )

    def test_one_channels_location_leaves_the_other_at_its_default(self):
        draws = _prior_draws({"mu_center": [math.log(1500.0), float("nan")]}, "mu")
        center, _ = bi._radius_prior(RADII, "rungs")
        self.assertAlmostEqual(draws[:, 0].mean(), math.log(1500.0), delta=0.05)
        self.assertAlmostEqual(draws[:, 1].mean(), center, delta=0.05)

    def test_weight_concentration_sets_the_weight_prior(self):
        draws = _prior_draws({"weight_concentration": [4.0, 1.0]}, "w")
        self.assertAlmostEqual(draws[:, 0].mean(), 0.8, delta=0.02)

    def test_scale_priors(self):
        draws = _prior_draws({"beta_scale": 0.1}, "beta")
        self.assertAlmostEqual(draws.std(), 0.1, delta=0.01)

    def test_aggregator_concentration_per_channel(self):
        draws = _prior_draws({"aggregator_concentration": [50.0, 1.0]}, "a")
        self.assertLess(draws[:, 0, 0].std(), 0.1)
        self.assertGreater(draws[:, 1, 0].std(), 0.2)


class TestRecordedPriors(unittest.TestCase):
    def test_intervals_and_ratios_use_the_priors_of_the_fit(self):
        from scipy.stats import beta

        priors = {"mu_center": [math.log(300.0), math.log(900.0)], "mu_scale": 0.5}
        priors["weight_concentration"] = [4.0, 1.0]
        post, _ = _posterior(priors, draws=80)
        s = post.summary()
        self.assertEqual(s["priors"]["weight_concentration"], [4.0, 1.0])
        self.assertIsNone(s["weight_prior_ci"])
        np.testing.assert_allclose(
            s["weight_prior_cis"][0], beta.ppf([0.025, 0.975], 4.0, 1.0)
        )
        lo, hi = np.percentile(post.weights[:, 0], [2.5, 97.5])
        p_lo, p_hi = s["weight_prior_cis"][0]
        self.assertAlmostEqual(
            s["weight_width_ratio"][0], (hi - lo) / (p_hi - p_lo), places=10
        )
        self.assertIsNone(s["peak_radius_prior_ci"])
        np.testing.assert_allclose(
            s["peak_radius_prior_cis"][1],
            [900.0 * math.exp(-1.96 * 0.5), 900.0 * math.exp(1.96 * 0.5)],
        )

    def test_default_intervals_are_shared(self):
        post, _ = _posterior(draws=40)
        s = post.summary()
        self.assertEqual(s["weight_prior_ci"], list(bi._dirichlet_prior_ci(2)))
        self.assertEqual(s["peak_radius_prior_cis"][0], s["peak_radius_prior_ci"])


class TestChecks(unittest.TestCase):
    def test_unknown_and_invalid_priors_are_refused(self):
        for bad in (
            {"mu": 1.0},
            {"beta_scale": [1.0, 2.0]},
            {"mu_scale": -1.0},
            {"weight_concentration": 0.0},
        ):
            with self.assertRaises(ValueError, msg=bad):
                bi.check_priors(bad)
        bi.check_priors({"mu_center": -3.0})

    def test_channel_tables_follow_the_fits_channels(self):
        named = {"mu_center": {"gvi": 5.0}, "beta_scale": 0.5}
        got = bi.priors_for_channels(named, ["ndvi", "gvi"])
        self.assertTrue(math.isnan(got["mu_center"][0]))
        self.assertEqual(got["mu_center"][1], 5.0)
        # A single-channel study ignores the other channel's entry.
        alone = bi.priors_for_channels(named, ["ndvi"])
        self.assertTrue(math.isnan(alone["mu_center"][0]))
        self.assertIsNone(bi.priors_for_channels({}, ["ndvi"]))
        with self.assertRaises(ValueError):
            bi.priors_for_channels({"beta_scale": {"ndvi": 1.0}}, ["ndvi"])


if __name__ == "__main__":
    unittest.main()
