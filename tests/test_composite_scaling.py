"""The composite path evaluates every form on the raw channel values.

Params carry raw-scale weights, so the weighted average and the
geometric-mean synergy form read the raw channel values.
"""

import os
import sys
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np

from geofuse import cgi_formulas


class TestWeightedAverage(unittest.TestCase):
    def test_weights_apply_to_raw_values(self):
        got = cgi_formulas.compute_cgi(
            "weighted_average_gvi",
            {"ndvi_weight": 50, "gvi_weight": 50},
            {"ndvi": np.array([0.2, 0.6]), "gvi": np.array([0.4, 0.0])},
        )
        np.testing.assert_allclose(got, [0.3, 0.3], atol=1e-7)

    def test_the_three_channel_form_too(self):
        comps = {
            "ndvi": np.array([0.2, 0.6]),
            "veg": np.array([0.4, 0.0]),
            "terrain": np.array([0.1, 0.3]),
        }
        p = {"ndvi_weight": 50, "veg_weight": 25, "terrain_weight": 25}
        got = cgi_formulas.compute_cgi("weighted_average", p, comps)
        want = 0.5 * comps["ndvi"] + 0.25 * comps["veg"] + 0.25 * comps["terrain"]
        np.testing.assert_allclose(got, want, atol=1e-7)

    def test_no_weight_gives_nan(self):
        got = cgi_formulas.compute_cgi(
            "weighted_average_gvi",
            {"ndvi_weight": 0, "gvi_weight": 0},
            {"ndvi": np.array([0.2]), "gvi": np.array([0.4])},
        )
        self.assertTrue(np.isnan(got).all())


class TestGeometricMeanSynergy(unittest.TestCase):
    COMPS = {
        "ndvi": np.array([-0.3, 0.2, 0.6]),
        "veg": np.array([0.4, 0.1, 0.3]),
        "terrain": np.array([0.05, 0.2, 0.0]),
    }

    def test_interactions_are_geometric_means_of_clipped_channels(self):
        n, v, t = (self.COMPS[c] for c in ("ndvi", "veg", "terrain"))
        p = dict.fromkeys(cgi_formulas.get_formula("synergy_gm").weight_keys, 0)
        p.update(w_ndvi=20, w_ter=10, w_ndvi_veg=30, w_ter_veg=10, w_ndvi_veg_ter=30)
        n0 = np.maximum(n, 0)
        want = (
            0.2 * n
            + 0.1 * t
            + 0.3 * np.sqrt(n0 * v)
            + 0.1 * np.sqrt(t * v)
            + 0.3 * np.cbrt(n0 * v * t)
        )
        got = cgi_formulas.compute_cgi("synergy_gm", p, self.COMPS)
        np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-7)

    def test_without_interactions_it_is_the_weighted_average(self):
        p = {"w_ndvi": 50, "w_gvi": 50, "w_ndvi_gvi": 0}
        comps = {"ndvi": self.COMPS["ndvi"], "gvi": self.COMPS["veg"]}
        got = cgi_formulas.compute_cgi("synergy_gm_gvi", p, comps)
        want = cgi_formulas.compute_cgi(
            "weighted_average_gvi", {"ndvi_weight": 50, "gvi_weight": 50}, comps
        )
        np.testing.assert_allclose(got, want, atol=1e-7)

    def test_a_channel_is_active_through_any_of_its_terms(self):
        active = cgi_formulas.channel_active(
            "synergy_gm", {"w_ndvi": 50, "w_ndvi_veg_ter": 50}
        )
        self.assertEqual(active, {"ndvi": True, "veg": True, "terrain": True})


if __name__ == "__main__":
    unittest.main()
