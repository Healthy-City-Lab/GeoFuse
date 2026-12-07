"""Panorama metadata recorded per run (``pano_metadata``).

The metadata answer gives every capture's own position and orientation and
the current panorama's elevation values and country; they are parsed onto the
panorama and its captures, written as the chosen ``pano_*`` columns, and
``capture_position`` places a historical capture at its own position without
another request. Without the option outputs keep today's columns.
"""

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
from shapely.geometry import Point

from geofuse import gvi
from geofuse import streetview as sv
from geofuse.gvi import GVIEngine
from geofuse.jobs import runners

LAT, LON = 51.0408, -114.0751
OLD_LAT, OLD_LON = 51.0409, -114.0752


def _block(lat, lon, heading, elevation=(1050.5, None, 1033.8), country=None):
    block = [[None, None, lat, lon], list(elevation), [heading, 90.5, 0.1]]
    return block + [None, country] if country else block


def _message():
    """A metadata message: the current pano (2023-08) and one past capture."""
    sizes = [[[256, 512]], [[512, 1024]]]
    panos = [
        [[2, "current"], None, _block(LAT, LON, 93.2)],
        [[2, "old"], None, _block(OLD_LAT, OLD_LON, 271.0)],
    ]
    return [
        [1],
        [2, "current"],
        [None, None, None, [sizes, [512, 512]]],
        None,
        None,
        [
            [
                None,
                _block(LAT, LON, 93.2, country="CA"),
                None,
                [panos],
                None,
                None,
                None,
                None,
                [[1, [2016, 5]]],
            ]
        ],
        [None, None, None, None, None, None, None, [2023, 8]],
    ]


class ParseTests(unittest.TestCase):
    def test_the_pose_of_the_panorama_and_of_each_capture(self):
        pano = sv._parse_pano_message(_message())
        self.assertEqual(
            (pano.heading_deg, pano.tilt_deg, pano.roll_deg, pano.country),
            (93.2, 90.5, 0.1, "CA"),
        )
        self.assertEqual(pano.elevation, (1050.5, 1033.8))
        current, old = pano.captures
        self.assertEqual(
            (current.id, current.lat, current.heading_deg), ("current", LAT, 93.2)
        )
        self.assertEqual(
            (old.id, old.year, old.lat, old.lon, old.heading_deg, old.country),
            ("old", 2016, OLD_LAT, OLD_LON, 271.0, "CA"),
        )

    def test_missing_parts_are_none(self):
        pose = sv._pose([[None, None, LAT, LON], None, [182, 90, 0]])
        self.assertEqual((pose["elevation"], pose["country"]), (None, None))
        self.assertEqual(pose["heading_deg"], 182.0)
        self.assertEqual(sv._pose(None)["lat"], None)

    def test_a_clone_takes_the_captures_pose(self):
        pano = sv._parse_pano_message(_message())
        old = pano.captures[1]
        listed = pano.clone_for_capture(old)
        self.assertEqual((listed.lat, listed.heading_deg), (LAT, 271.0))
        own = pano.clone_for_capture(old, own_position=True)
        self.assertEqual((own.lat, own.lon), (OLD_LAT, OLD_LON))


class ColumnTests(unittest.TestCase):
    def test_only_the_chosen_columns(self):
        pano = sv._parse_pano_message(_message())
        self.assertEqual(gvi.metadata_columns(pano, ()), {})
        self.assertEqual(
            gvi.metadata_columns(pano, ("heading", "elevation", "capture_position")),
            {
                "pano_heading": 93.2,
                "pano_elevation_1": 1050.5,
                "pano_elevation_2": 1033.8,
            },
        )
        self.assertEqual(
            gvi.metadata_columns(pano, ("tilt", "roll", "country")),
            {"pano_tilt": 90.5, "pano_roll": 0.1, "pano_country": "CA"},
        )


class EngineTests(unittest.TestCase):
    def resolve(self, fields, sample_at_panorama=True):
        engine = GVIEngine.__new__(GVIEngine)
        engine.pano_metadata = tuple(fields)
        engine.sample_at_panorama = sample_at_panorama
        gdf = gpd.GeoDataFrame(geometry=[Point(LON, LAT)], crs="EPSG:4326")
        pt = {"orig_index": 0, "lat": LAT, "lon": LON, "geometry": gdf.geometry[0]}
        pt.update(row=0, col=0)
        pano = sv._parse_pano_message(_message())
        by_id = mock.AsyncMock(return_value=None)
        with mock.patch.object(
            sv, "find_panorama_async", mock.AsyncMock(return_value=pano)
        ), mock.patch.object(sv, "panorama_by_id_async", by_id):
            out = asyncio.run(
                engine._search_and_resolve(pt, None, gdf, set(), {}, None, 2016, 1)
            )
        pid = out[2]
        fields = engine.__dict__.get("_pano_fields", {}).get(pid)
        return pid, engine._pano_positions[pid], fields, by_id.await_count

    def test_capture_position_needs_no_request(self):
        pid, position, fields, requests = self.resolve(("heading", "capture_position"))
        self.assertEqual(pid, "old")
        self.assertEqual(position, (OLD_LAT, OLD_LON, "panorama"))
        self.assertEqual((fields, requests), ({"pano_heading": 271.0}, 0))

    def test_without_the_option_nothing_changes(self):
        pid, position, fields, _ = self.resolve((), sample_at_panorama=False)
        self.assertEqual((pid, position, fields), ("old", (LAT, LON, "listing"), None))
        _, _, _, requests = self.resolve(())
        self.assertEqual(requests, 1)


class SidecarTests(unittest.TestCase):
    def test_the_chosen_fields_are_listed(self):
        args = {"pano_metadata": ["heading", "country"]}
        settings = runners._capture_settings("recent", None, args)
        self.assertEqual(settings["pano_metadata"], ["heading", "country"])
        settings = runners._capture_settings("recent", None, {})
        self.assertNotIn("pano_metadata", settings)


if __name__ == "__main__":
    unittest.main()
