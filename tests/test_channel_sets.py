"""The composite path has to speak whichever channel set the job selected.

Two channel sets are selectable, and ``ndvi + gvi`` is the default: a
two-channel study built on the combined green-view channel, and a three-channel
one built on ``veg`` and ``terrain`` separately. The search reads the set off
the formula; scoring, apply and the map stages used to assume the three-channel
names, so a default-configuration run reached the held-out score and died there.

These tests pin the vocabulary-dependent seams — which channels a job has, where
each one's radius and statistic come from, which of them has a source layer, and
how the composite is assembled — for both sets and for every standalone mode.
"""

import os
import sys
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np

from geofuse import cgi_formulas
from geofuse.fusion import MetricFusionEngine

GVI_FORMULAS = ("weighted_average_gvi", "synergy_gm_gvi")
THREE_FORMULAS = ("weighted_average", "synergy_gm")

PARAMS = {
    "gvi_radius": 300,
    "veg_radius": 250,
    "terrain_radius": 250,
    "ndvi_radius": 800,
    **{f"{c}_stat": "percentile" for c in ("gvi", "veg", "terrain")},
    **{f"{c}_percentile": 75 for c in ("gvi", "veg", "terrain")},
    "ndvi_stat": "mean",
    "ndvi_percentile": 50,
}


def _engine(formula: str, mode: str = "cgi") -> MetricFusionEngine:
    """An engine carrying only the attributes the channel seams read.

    Built without ``__init__`` on purpose: these are pure methods over the
    formula and the params, and standing up a real engine would need a study
    area, metric layers and a populated cache.
    """
    e = object.__new__(MetricFusionEngine)
    e.cgi_formula = formula
    e._active_greenery_channel = mode
    e.gvi_buffer_max_m = 500.0
    e.ndvi_buffer_max_m = 1000.0
    e.veg_data = "VEG-LAYER"
    e.terrain_data = "TERRAIN-LAYER"
    e.ndvi_data = "NDVI-LAYER"
    return e


def _weighted(formula: str) -> dict:
    params = dict(PARAMS)
    for key in cgi_formulas.get_formula(formula).weight_keys:
        params[key] = 50
    return params


class TestAJobKnowsItsOwnChannels(unittest.TestCase):
    def test_the_two_channel_set_is_ndvi_and_gvi(self):
        for formula in GVI_FORMULAS:
            with self.subTest(formula=formula):
                self.assertEqual(
                    _engine(formula)._composite_channels(), ("ndvi", "gvi")
                )

    def test_the_three_channel_set_keeps_veg_and_terrain_apart(self):
        for formula in THREE_FORMULAS:
            with self.subTest(formula=formula):
                self.assertEqual(
                    set(_engine(formula)._composite_channels()),
                    {"ndvi", "veg", "terrain"},
                )

    def test_a_standalone_job_has_exactly_its_own_channel(self):
        for mode in ("veg", "terrain", "ndvi", "gvi"):
            with self.subTest(mode=mode):
                e = _engine("weighted_average_gvi", mode=mode)
                self.assertEqual(e._composite_channels(), (mode,))
                self.assertEqual(e._channel_active({}), {mode: True})


class TestEveryChannelResolvesItsAggregation(unittest.TestCase):
    def test_ndvi_carries_its_own_statistic(self):
        e = _engine("weighted_average_gvi")
        self.assertEqual(e._channel_spec(PARAMS, "ndvi"), (800, "mean", 50))

    def test_shared_street_view_statistics_of_stored_params_still_resolve(self):
        e = _engine("weighted_average_gvi")
        for ch, radius in (("gvi", 300), ("veg", 250), ("terrain", 250)):
            with self.subTest(channel=ch):
                self.assertEqual(
                    e._channel_spec(PARAMS, ch), (radius, "percentile", 75)
                )

    def test_each_street_view_channel_reads_its_own_statistic(self):
        e = _engine("weighted_average")
        params = dict(
            PARAMS,
            veg_stat="percentile",
            veg_percentile=90,
            terrain_stat="percentile",
            terrain_percentile=10,
        )
        self.assertEqual(e._channel_spec(params, "veg"), (250, "percentile", 90))
        self.assertEqual(e._channel_spec(params, "terrain"), (250, "percentile", 10))

    def test_the_sweep_records_a_statistic_per_channel(self):
        from types import SimpleNamespace

        e = _engine("weighted_average")
        post = SimpleNamespace(
            picked=((800, "mean"), (250, "p90"), (300, "p10")),
            weights=np.full((4, 3), 1.0 / 3.0),
        )
        params = e._params_from_sweep(None, post, ["ndvi", "veg", "terrain"])
        self.assertEqual(e._channel_spec(params, "ndvi"), (800, "mean", 50))
        self.assertEqual(e._channel_spec(params, "veg"), (250, "percentile", 90))
        self.assertEqual(e._channel_spec(params, "terrain"), (300, "percentile", 10))
        self.assertNotIn("streetview_stat", params)

    def test_interactions_land_on_their_channels_when_one_is_dropped(self):
        from types import SimpleNamespace

        e = _engine("synergy_gm")
        post = SimpleNamespace(
            picked=((800, "mean"), (300, "mean")),
            weights=np.array([[0.2, 0.3, 0.5]]),
        )
        params = e._params_from_sweep(None, post, ["ndvi", "terrain"])
        self.assertAlmostEqual(params["w_ndvi_ter"], 50.0)
        self.assertEqual(params["w_ndvi_veg"], 0.0)
        self.assertEqual(params["w_veg"], 0.0)

    def test_dropping_high_vif_channels_leaves_them_out_of_the_search(self):
        e = _engine("weighted_average")
        e._search_radii = lambda: ((300,), (300,))
        e._high_vif_channels = {"veg"}
        tensor = ["veg", "terrain", "ndvi"]
        e.drop_collinear_channels = False
        self.assertIn("veg", e._index_layout(tensor, [300])[0])
        e.drop_collinear_channels = True
        channels, positions, _ = e._index_layout(tensor, [300])
        self.assertEqual((channels, positions), (["ndvi", "terrain"], [2, 1]))

    def test_a_missing_radius_falls_back_to_the_ladder_maximum(self):
        e = _engine("weighted_average_gvi")
        self.assertEqual(e._channel_spec({}, "gvi")[0], 500)
        self.assertEqual(e._channel_spec({}, "ndvi")[0], 1000)

    def test_gvi_has_no_source_layer(self):
        # It is written during pre-aggregation and only ever read back, so
        # there is nothing to fall back to on a cache miss.
        e = _engine("weighted_average_gvi")
        self.assertIsNone(e._channel_source("gvi"))
        self.assertEqual(e._channel_source("veg"), "VEG-LAYER")
        self.assertEqual(e._channel_source("ndvi"), "NDVI-LAYER")

    def test_a_cache_only_channel_reports_a_miss_instead_of_aggregating(self):
        e = _engine("weighted_average_gvi")
        e._preaggregation_done = False
        with self.assertRaises(RuntimeError) as caught:
            e._cached_channel_values(None, None, 300, "mean", 50, channel="gvi")
        self.assertIn("gvi", str(caught.exception))

    def test_a_cell_the_cache_lacks_is_refused_for_a_source_channel_too(self):
        """Every scored cell is on the cache's ladder; one that is not is an
        error, not a slower path through the source layer."""
        e = _engine("weighted_average_gvi")
        e._preaggregation_done = False
        with self.assertRaises(RuntimeError) as caught:
            e._cached_channel_values(None, {}, 275, "mean", 50, channel="ndvi")
        self.assertIn("not in the pre-aggregation cache", str(caught.exception))


class TestTheCompositeIsBuiltFromThatSet(unittest.TestCase):
    def test_every_formula_builds_from_its_own_channels(self):
        for formula in GVI_FORMULAS + THREE_FORMULAS:
            with self.subTest(formula=formula):
                e = _engine(formula)
                params = _weighted(formula)
                blocks = {c: np.linspace(0.1, 0.9, 5) for c in e._composite_channels()}
                out = e._composite_from(params, blocks)
                self.assertEqual(len(out), 5)
                self.assertTrue(np.all(np.isfinite(out)))

    def test_a_standalone_composite_is_its_channel_untouched(self):
        for mode in ("veg", "terrain", "ndvi", "gvi"):
            with self.subTest(mode=mode):
                e = _engine("weighted_average_gvi", mode=mode)
                values = np.arange(4.0)
                self.assertTrue(
                    np.array_equal(e._composite_from({}, {mode: values}), values)
                )


if __name__ == "__main__":
    unittest.main()
