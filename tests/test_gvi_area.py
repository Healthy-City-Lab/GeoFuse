"""GVI by area: every official panorama the coverage tiles list inside a study
area becomes a sampling point at its own position (G66)."""

import asyncio
import os
import sys
import unittest
from unittest import mock

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import geofuse  # noqa: F401  (import order: torch before GeoPandas)
import geopandas as gpd
from shapely.geometry import box

from geofuse import gvi
from geofuse import streetview as sv

AREA = box(-114.100, 51.050, -114.095, 51.053)


class TestListing(unittest.TestCase):
    def test_official_panoramas_of_every_tile_once_with_throttle_retries(self):
        calls = {}

        async def tile(session, xy):
            calls[xy] = calls.get(xy, 0) + 1
            if xy == (1, 1) and calls[xy] == 1:
                raise sv.RateLimitedError(429, "u")
            return [
                (sv._OFFICIAL, f"p{xy[0]}", 51.0, -114.0),
                (sv._THIRD_PARTY, f"t{xy[0]}", 51.0, -114.0),
                (sv._OFFICIAL, "shared", 51.1, -114.1),
            ]

        real_sleep = asyncio.sleep
        with mock.patch.object(sv, "_coverage_tile_async", tile), mock.patch.object(
            sv.asyncio, "sleep", lambda s: real_sleep(0)
        ):
            found = asyncio.run(sv.list_panoramas_async([(0, 0), (1, 1)], None))
        self.assertEqual(sorted(found), ["p0", "p1", "shared"])
        self.assertEqual(calls[(1, 1)], 2)

    def test_tiles_cover_the_box(self):
        tiles = sv.tiles_in_bounds(51.050, -114.100, 51.053, -114.095)
        self.assertTrue(tiles)
        self.assertIn(sv._tile_xy(51.0515, -114.0975), tiles)


class TestAreaPoints(unittest.TestCase):
    def _points(self, found):
        async def listing(tiles, session, **_):
            return found

        raw = gpd.GeoDataFrame(geometry=[AREA], crs="EPSG:4326")
        with mock.patch.object(sv, "list_panoramas_async", listing):
            return gvi.area_sampling_points(raw)

    def test_only_panoramas_inside_the_area_are_sampled(self):
        points, meta = self._points(
            {"in": (51.0515, -114.0975), "out": (51.060, -114.0975)}
        )
        self.assertEqual(len(points), 1)
        self.assertAlmostEqual(points.geometry.iloc[0].y, 51.0515)
        self.assertEqual(points["col"].tolist(), [0])
        self.assertIn("UTM", meta["choice_name"].upper())

    def test_a_changed_listing_stops_with_the_fix_named(self):
        async def broken(tiles, session, **_):
            raise sv.ServiceRetired("the coverage tile service changed its answer")

        raw = gpd.GeoDataFrame(geometry=[AREA], crs="EPSG:4326")
        with mock.patch.object(sv, "list_panoramas_async", broken):
            with self.assertRaisesRegex(RuntimeError, "needs a fix"):
                gvi.area_sampling_points(raw)

    def test_points_need_an_area(self):
        from shapely.geometry import Point

        raw = gpd.GeoDataFrame(geometry=[Point(-114.1, 51.05)], crs="EPSG:4326")
        with self.assertRaises(ValueError):
            gvi.area_sampling_points(raw)

    def test_each_point_finds_only_its_own_panorama(self):
        self.assertLess(gvi.search_radius_m(gvi.AREA_SEARCH_STEP_M), 0.5)


if __name__ == "__main__":
    unittest.main()
