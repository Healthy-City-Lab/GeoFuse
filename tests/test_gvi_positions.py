"""GVI samples at the panorama's own position.

Every result records where its panorama was taken. With ``sample_at_panorama``
a historical capture's own position is looked up, and the outputs hold one row
per panorama at that position instead of one per grid point.
"""

import asyncio
import os
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import geofuse  # noqa: F401  (import order: torch before GeoPandas)
import geopandas as gpd
from shapely.geometry import Point

from geofuse import streetview as sv
from geofuse.jobs import runners
from tests.test_gvi_pipeline import _Case, _engine, _Model

OFFSET = 0.0001


def _pano(pid, lat, lon, captures=()):
    return sv.StreetViewPanorama(
        id=pid,
        lat=lat,
        lon=lon,
        tile_size=sv.Size(256, 128),
        image_sizes=[sv.Size(256, 128), sv.Size(256, 128)],
        date=(2024, 6),
        captures=list(captures),
    )


class TestRecordedPositions(_Case):
    def setUp(self):
        super().setUp()

        async def find(lat, lon, session, radius=50.0, **_):
            # Two neighbouring points share each panorama, taken north of them.
            i = round((lon + 114.0) / 0.001)
            return _pano(f"pano{i // 2:04d}", lat + OFFSET, lon)

        patch = mock.patch.object(sv, "find_panorama_async", find)
        patch.start()
        self.addCleanup(patch.stop)

    def test_every_result_carries_its_panoramas_position(self):
        _, results = self.run_engine(_Model(), n=6)
        for r in results.values():
            self.assertAlmostEqual(r["pano_lat"] - OFFSET, 51.0, places=9)
            self.assertEqual(r["pano_position"], "panorama")

    def test_the_outputs_hold_one_row_per_panorama_at_its_position(self):
        _, results = self.run_engine(_Model(), n=6)
        with tempfile.TemporaryDirectory() as out:
            _, df = runners._write_gvi_outputs(
                accumulated=list(results.values()),
                processed_crs="EPSG:4326",
                meta={},
                out_name="t",
                output_dir=out,
                save_gpkg=True,
                save_geotiff=False,
                save_geojson=False,
                capture={"sample_positions": "panorama"},
            )
            self.assertEqual(len(df), 3)
            self.assertEqual(df["pano_id"].nunique(), 3)
            for geom, lat in zip(df.geometry, df["pano_lat"], strict=True):
                self.assertAlmostEqual(geom.y, lat, places=9)
            _, grid = runners._write_gvi_outputs(
                accumulated=list(results.values()),
                processed_crs="EPSG:4326",
                meta={},
                out_name="g",
                output_dir=out,
                save_gpkg=False,
                save_geotiff=False,
                save_geojson=False,
                capture={"sample_positions": "grid"},
            )
            self.assertEqual(len(grid), 6)
            self.assertAlmostEqual(grid.geometry.iloc[0].y, 51.0, places=9)


class TestHistoricalCapturePosition(unittest.TestCase):
    def _position(self, switch, lookup):
        engine = _engine(_Model())
        engine.sample_at_panorama = switch
        listed = _pano("now", 51.0, -114.0)
        capture = _pano("old", 0.0, 0.0)

        async def by_id(pid, session, locale="en"):
            lookup.append(pid)
            return _pano(pid, 51.00005, -114.00002)

        with mock.patch.object(sv, "panorama_by_id_async", by_id):
            return asyncio.run(engine._position(listed, capture, None, None))

    def test_the_switch_looks_up_the_captures_own_position(self):
        calls: list = []
        self.assertEqual(
            self._position(True, calls), (51.00005, -114.00002, "panorama")
        )
        self.assertEqual(calls, ["old"])

    def test_without_it_the_listing_position_is_kept_and_nothing_is_asked(self):
        calls: list = []
        self.assertEqual(self._position(False, calls), (51.0, -114.0, "listing"))
        self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main()
