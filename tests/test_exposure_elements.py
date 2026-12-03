"""Exposure through several time-weighted elements per entity (G7).

Each element reads its own CGI cells; its cells are scaled to its time weight,
and the entity's exposure is the weighted mean over every element's cells. The
elements come from a separate locations file joined on an id, or from several
rows per id in the target itself.
"""

import os
import sys
import tempfile
import types
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import Point

from geofuse import exposure
from geofuse.fusion import MetricFusionEngine
from tests.test_exposure_engine import PARAMS


class TestElementCellWeights(unittest.TestCase):
    def test_time_weights_set_each_elements_share(self):
        geoms = gpd.GeoSeries([Point(15, -15), Point(255, -15), Point(15, -15)]).values
        own, grp, rows, cols, w = exposure.element_cell_weights(
            geoms, [0, 0, 1], [3.0, 1.0, 2.0], [0, 0, 0], 10.0
        )
        got = {(o, r, c): v for o, r, c, v in zip(own, rows, cols, w, strict=True)}
        self.assertEqual(got[(0, 1, 1)], 3.0)
        self.assertEqual(got[(0, 1, 25)], 1.0)
        self.assertEqual(got[(1, 1, 1)], 2.0)

    def test_a_point_on_an_edge_keeps_its_own_weight(self):
        geoms = gpd.GeoSeries([Point(10, -15)]).values
        own, _, _, _, w = exposure.element_cell_weights(geoms, [0], [4.0], [0], 10.0)
        self.assertEqual(len(own), 2)
        self.assertAlmostEqual(float(w.sum()), 4.0)

    def test_periods_stay_apart_and_zero_weights_drop_out(self):
        geoms = gpd.GeoSeries([Point(15, -15)] * 3).values
        own, grp, _, _, w = exposure.element_cell_weights(
            geoms, [0, 0, 0], [1.0, 2.0, 0.0], [0, 1, 1], 10.0
        )
        self.assertEqual(sorted(zip(grp.tolist(), w.tolist())), [(0, 1.0), (1, 2.0)])


class TestElementsInTheEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(4)
        cls.tmp = tmp = tempfile.mkdtemp()
        x0, y0 = -114.10, 51.00
        npath = os.path.join(tmp, "n.tif")
        with rasterio.open(
            npath,
            "w",
            driver="GTiff",
            height=160,
            width=160,
            count=1,
            dtype="float32",
            crs="EPSG:4326",
            transform=from_origin(x0 - 0.01, y0 + 0.04, 0.0004, 0.0004),
        ) as d:
            d.write(rng.random((160, 160)).astype("float32"), 1)
        gpts = [
            Point(x0 - 0.005 + rng.random() * 0.04, y0 - 0.005 + rng.random() * 0.03)
            for _ in range(800)
        ]
        gvi = gpd.GeoDataFrame(
            {"gvi_veg": rng.random(800), "gvi_ter": rng.random(800)},
            geometry=gpts,
            crs="EPSG:4326",
        )
        cls.npath, cls.gpath = npath, os.path.join(tmp, "g.gpkg")
        gvi.to_file(cls.gpath, driver="GPKG")
        n = 30
        cls.homes = [
            Point(x0 + 0.002 + rng.random() * 0.02, y0 + 0.002 + rng.random() * 0.02)
            for _ in range(n)
        ]
        cls.away = [
            Point(x0 + 0.002 + rng.random() * 0.02, y0 + 0.002 + rng.random() * 0.02)
            for _ in range(n)
        ]
        cls.outcome = rng.normal(size=n)

    def _target(self, name, geoms, **cols):
        path = os.path.join(self.tmp, name)
        gpd.GeoDataFrame(cols, geometry=list(geoms), crs="EPSG:4326").to_file(
            path, driver="GPKG"
        )
        return path

    def _composite(self, target, **kw):
        eng = MetricFusionEngine(
            target_file=target,
            target_feature="outcome",
            buffer_meters=400,
            gvi_buffer_min_m=200,
            gvi_buffer_max_m=400,
            gvi_buffer_step_m=200,
            ndvi_buffer_min_m=200,
            ndvi_buffer_max_m=400,
            ndvi_buffer_step_m=200,
            cache_dir=os.path.join(self.tmp, "cache"),
            cgi_grid_spacing_m=100,
            **kw,
        )
        eng.load_target()
        eng.load_metrics(veg_file=self.gpath, ndvi_file=self.npath, cache_metrics=False)
        df = eng.prepare_fusion_data()
        eng.precompute_aggregations()
        eng.split_data(test_size=0.3, random_state=5, fusion_df=df)
        applied = eng.apply_fusion(weights=dict(PARAMS))
        return applied.groupby("polygon_id")["composite"].first()

    def _ids(self):
        return [f"p{i:02d}" for i in range(len(self.homes))]

    def test_a_home_only_element_reproduces_the_point_entity(self):
        n = len(self.homes)
        ids = self._ids()
        homes = self._target("homes.gpkg", self.homes, outcome=self.outcome, pid=ids)
        locs = self._target(
            "locs_home.gpkg", self.homes, pid=self._ids(), minutes=np.full(n, 600.0)
        )
        plain = self._composite(homes)
        elems = self._composite(
            homes,
            exposure_id_column="pid",
            exposure_locations=locs,
            exposure_weight_column="minutes",
        )
        np.testing.assert_allclose(elems.to_numpy(), plain.to_numpy(), rtol=1e-6)

    def test_a_three_to_one_dwell_is_a_three_quarter_blend(self):
        n = len(self.homes)
        ids = self._ids()
        homes = self._target("homes.gpkg", self.homes, outcome=self.outcome, pid=ids)
        aways = self._target("aways.gpkg", self.away, outcome=self.outcome, pid=ids)
        locs = self._target(
            "locs_two.gpkg",
            [*self.homes, *self.away],
            pid=ids + ids,
            minutes=np.r_[np.full(n, 3.0), np.full(n, 1.0)],
        )
        at_home, at_away = self._composite(homes), self._composite(aways)
        blend = self._composite(
            homes,
            exposure_id_column="pid",
            exposure_locations=locs,
            exposure_weight_column="minutes",
        )
        np.testing.assert_allclose(
            blend.to_numpy(),
            0.75 * at_home.to_numpy() + 0.25 * at_away.to_numpy(),
            rtol=1e-5,
        )

    def test_rows_of_the_target_itself_equal_a_separate_file(self):
        n = len(self.homes)
        ids = self._ids()
        kinds = ["home"] * n + ["walk"] * n
        both = self._target(
            "both.gpkg",
            [*self.homes, *self.away],
            outcome=np.r_[self.outcome, self.outcome],
            pid=ids + ids,
            minutes=np.r_[np.full(n, 3.0), np.full(n, 1.0)],
            kind=kinds,
        )
        homes = self._target("homes.gpkg", self.homes, outcome=self.outcome, pid=ids)
        locs = self._target(
            "locs_cat.gpkg",
            [*self.homes, *self.away],
            pid=ids + ids,
            minutes=np.r_[np.full(n, 3.0), np.full(n, 1.0)],
            kind=kinds,
        )
        same = self._composite(
            both, exposure_id_column="pid", exposure_weight_column="minutes"
        )
        apart = self._composite(
            homes,
            exposure_id_column="pid",
            exposure_locations=locs,
            exposure_weight_column="minutes",
        )
        np.testing.assert_allclose(same.to_numpy(), apart.to_numpy(), rtol=1e-6)
        # Keeping only the home rows gives the home-only exposure.
        home_only = self._composite(
            both,
            exposure_id_column="pid",
            exposure_category_column="kind",
            exposure_categories=["home"],
        )
        np.testing.assert_allclose(
            home_only.to_numpy(), self._composite(homes).to_numpy(), rtol=1e-6
        )


class TestPeriodLabels(unittest.TestCase):
    def _stub(self, paths):
        from geofuse.fusion import MetricFusionEngine as E

        eng = types.SimpleNamespace(
            is_longitudinal=True,
            longitudinal_spec=types.SimpleNamespace(wave_labels=("2015", "2018")),
            _metric_sources=types.SimpleNamespace(
                path=lambda channel, key: paths.get(key)
            ),
            _extra_greenery_labels=[],
        )
        for name in (
            "_greenery_labels",
            "_greenery_label_column",
            "_wave_index",
            "_set_extra_greenery_labels",
        ):
            setattr(eng, name, types.MethodType(getattr(E, name), eng))
        return eng

    def test_a_rows_period_picks_its_greenery(self):
        eng = self._stub({"2015": "a", "2018": "b", "2015-07": "c"})
        eng._set_extra_greenery_labels(["2015", "2015-07"])
        frame = pd.DataFrame(
            {
                "wave": ["2015", "2015", "2018"],
                "_gf_period": ["2015-07", "2015", "2018"],
            }
        )
        self.assertEqual(eng._wave_index(frame).tolist(), [2, 0, 1])
        self.assertEqual(eng._wave_index(frame[["wave"]]).tolist(), [0, 0, 1])

    def test_a_period_without_greenery_files_is_refused(self):
        eng = self._stub({"2015": "a", "2018": "b"})
        with self.assertRaises(ValueError):
            eng._set_extra_greenery_labels(["2016-07"])


if __name__ == "__main__":
    unittest.main()
