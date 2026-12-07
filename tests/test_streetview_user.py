"""User-uploaded panoramas (``streetview`` search, GVI engine, area sampling).

The coverage tiles list only Google's own panoramas, so user photospheres are
found through the Maps JavaScript API's search: its answer is parsed, checked
against the radius and resolved through the metadata request. A GVI run takes
them only with ``include_user_panoramas``: a point with no official panorama
uses one, area sampling adds those its search grid finds, each sample records
``pano_source``, and the sidecar counts both sources. Off, runs are unchanged.
"""

import asyncio
import json
import os
import sys
import unittest
from unittest import mock

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import geofuse  # noqa: F401  (import order: torch before GeoPandas)
import geopandas as gpd
from shapely.geometry import Point, box

from geofuse import gvi
from geofuse import streetview as sv
from geofuse.gvi import GVIEngine
from geofuse.jobs import runners

LAT, LON = 51.0453, -114.0631
USER = "CIHM0ogKEICAgIDZtestuser1"
OFFICIAL = "8HLX_kDUSKUWkOlqabcdef"
GUARD = ")]}'\n"


def _found(pid, lat, lon):
    """A search answer holding one panorama."""
    return json.dumps(
        [[0], [None, [2, pid], None, None, None, [[None, [[None, None, lat, lon]]]]]]
    )


NONE = json.dumps([[5, "generic", "Search returned no images."]])


def _metadata(pid):
    message = [
        [1],
        [10, pid],
        [None, None, None, [[[[180, 360]], [[2880, 5760]]], [512, 512]]],
        None,
        None,
        [[None, [[None, None, LAT, LON]]]],
        [None, None, None, None, None, None, None, [2023, 9]],
    ]
    return GUARD + json.dumps([[], [message]])


class _Response:
    def __init__(self, text, status=200):
        self.body, self.status = text, status

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def text(self):
        return self.body

    async def read(self):
        return self.body.encode()

    def raise_for_status(self):
        pass


class _Session:
    """Answers searches from ``answers`` in turn and metadata for any id."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.posts, self.gets = [], []

    def post(self, url, data=None, headers=None):
        self.posts.append(json.loads(data))
        answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        return _Response(*answer) if isinstance(answer, tuple) else _Response(answer)

    def get(self, url, headers=None):
        self.gets.append(url)
        if "/ac/v1" in url:
            return _Response(GUARD + json.dumps([None, [None, []]]))
        return _Response(_metadata(url.rsplit("2s", 1)[-1].split("!")[0]))


class SearchTests(unittest.TestCase):
    def test_answers(self):
        self.assertEqual(sv._parse_search(_found(USER, LAT, LON)), (USER, LAT, LON))
        self.assertIsNone(sv._parse_search(NONE))
        with self.assertRaises(sv.ServiceRetired):
            sv._parse_search(json.dumps([[3, "generic", "turned down"]]))
        with self.assertRaises(sv.UnexpectedAnswer):
            sv._parse_search("<!DOCTYPE html><html>sorry</html>")

    def test_the_request_asks_for_user_panoramas(self):
        body = json.loads(sv._search_body(LAT, LON, 35.0, sv._THIRD_PARTY))
        self.assertEqual(body[1], [[None, None, LAT, LON], 35.0])
        self.assertEqual(body[2][-1], [[[10, True, 2]]])

    def test_a_user_panorama_within_the_radius(self):
        session = _Session(_found(USER, LAT + 0.0001, LON))
        pano = asyncio.run(sv.find_user_panorama_async(LAT, LON, session, 35.0))
        self.assertEqual((pano.id, pano.date), (USER, (2023, 9)))
        self.assertTrue(pano.is_third_party)

    def test_an_answer_beyond_the_radius_is_none(self):
        session = _Session(_found(USER, LAT + 0.01, LON))
        self.assertIsNone(
            asyncio.run(sv.find_user_panorama_async(LAT, LON, session, 35.0))
        )
        self.assertEqual(session.gets, [])

    def test_search_third_party_uses_the_search(self):
        session = _Session(_found(USER, LAT, LON))
        pano = asyncio.run(
            sv.find_panorama_async(LAT, LON, session, search_third_party=True)
        )
        self.assertEqual(pano.id, USER)
        self.assertFalse([u for u in session.gets if "/ac/v1" in u])

    def test_a_user_image_is_as_wide_as_an_official_one(self):
        urls = []

        class Session:
            def get(self, url, headers=None):
                urls.append(url)
                return _Response("")

        pano = sv.StreetViewPanorama(
            USER, LAT, LON, sv.Size(512, 512), [sv.Size(720, 360), sv.Size(2880, 1440)]
        )
        with mock.patch.object(sv.Image, "open", lambda data: data):
            for zoom in (1, 5):
                asyncio.run(sv.get_panorama_async(pano, Session(), zoom=zoom))
        self.assertIn("/w1024-h512/", urls[0])
        self.assertIn("/w2880-h1440/", urls[1])

    def test_throttling_is_raised(self):
        session = _Session(("", 429))
        with self.assertRaises(sv.RateLimitedError):
            asyncio.run(sv.find_user_panorama_async(LAT, LON, session, 35.0))

    def test_listing_dedupes_and_retries_throttled_searches(self):
        session = _Session(
            ("", 429), _found(USER, LAT, LON), _found(USER, LAT, LON), NONE
        )
        real_sleep = asyncio.sleep
        with mock.patch.object(sv.asyncio, "sleep", lambda s: real_sleep(0)):
            found = asyncio.run(
                sv.list_user_panoramas_async(
                    [(LAT, LON)] * 3, session, 35.0, concurrency=1
                )
            )
        self.assertEqual(found, {USER: (LAT, LON)})
        self.assertEqual(len(session.posts), 4)


def _pano(pid):
    return sv.StreetViewPanorama(
        pid, LAT, LON, sv.Size(512, 512), [sv.Size(512, 256)], (2023, 9)
    )


class EngineTests(unittest.TestCase):
    def engine(self, include):
        engine = GVIEngine.__new__(GVIEngine)
        engine.include_user_panoramas = include
        engine.search_radius_m = 35.0
        return engine

    def find(self, engine, official, pano_id=None):
        user = mock.AsyncMock(return_value=_pano(USER))
        by_id = mock.AsyncMock(return_value=_pano("named"))
        with mock.patch.object(
            sv, "find_panorama_async", mock.AsyncMock(return_value=official)
        ), mock.patch.object(sv, "find_user_panorama_async", user), mock.patch.object(
            sv, "panorama_by_id_async", by_id
        ):
            pano = asyncio.run(engine._find(LAT, LON, None, pano_id))
        return pano, user.await_count

    def test_a_user_panorama_only_where_there_is_no_official_one(self):
        with_official = self.find(self.engine(True), _pano(OFFICIAL))
        self.assertEqual(with_official, (_pano(OFFICIAL), 0))
        self.assertEqual(self.find(self.engine(True), None)[0].id, USER)
        self.assertEqual(self.find(self.engine(False), None), (None, 0))

    def test_a_named_panorama_skips_the_search(self):
        self.assertEqual(self.find(self.engine(True), None, "named")[0].id, "named")

    def test_api_runs_fetch_user_panoramas_keyless(self):
        engine = self.engine(True)
        engine.download_mode, engine.api_key = "api", "k"
        keyless = mock.MagicMock(return_value="keyless")
        with mock.patch.object(sv, "get_panorama_async", keyless):
            self.assertEqual(engine._fetch(_pano(USER), None), "keyless")

    def run_points(self, include):
        engine = self.engine(include)
        engine.segmenter = mock.MagicMock()
        geoms = [Point(LON, LAT), Point(LON + 0.001, LAT)]
        gdf = gpd.GeoDataFrame(geometry=geoms, crs="EPSG:4326")
        points = [
            {"orig_index": i, "lat": LAT, "lon": g.x, "geometry": g, "row": 0, "col": i}
            for i, g in enumerate(geoms)
        ]

        async def official(lat, lon, session, **_):
            return _pano(OFFICIAL) if lon == LON else None

        cache = {pid: {"veg": 0.2, "ter": 0.1} for pid in (OFFICIAL, USER)}
        results = []
        with mock.patch.object(sv, "find_panorama_async", official), mock.patch.object(
            sv, "find_user_panorama_async", mock.AsyncMock(return_value=_pano(USER))
        ):
            asyncio.run(
                engine._run_analysis_async(
                    points,
                    2,
                    0,
                    gdf,
                    "out",
                    False,
                    False,
                    cache,
                    None,
                    results.append,
                    None,
                    None,
                    None,
                )
            )
        return sorted(results, key=lambda r: r["col"])

    def test_samples_record_their_source(self):
        on = self.run_points(True)
        self.assertEqual([r["pano_source"] for r in on], ["official", "user"])
        off = self.run_points(False)
        self.assertEqual([r["pano_id"] for r in off], [OFFICIAL])
        self.assertNotIn("pano_source", off[0])


class AreaTests(unittest.TestCase):
    AREA = box(-114.100, 51.050, -114.095, 51.053)

    def points(self, include):
        searched = []

        async def official(tiles, session, **_):
            return {OFFICIAL: (51.0515, -114.0975)}

        async def user(points, session, radius, **_):
            searched.extend(points)
            return {USER: (51.0516, -114.0970), "outside": (51.060, -114.0970)}

        raw = gpd.GeoDataFrame(geometry=[self.AREA], crs="EPSG:4326")
        with mock.patch.object(sv, "list_panoramas_async", official), mock.patch.object(
            sv, "list_user_panoramas_async", user
        ):
            points, _ = gvi.area_sampling_points(raw, include_user_panoramas=include)
        return points, searched

    def test_user_panoramas_inside_the_area_carry_their_id(self):
        points, searched = self.points(True)
        self.assertEqual(points["pano_id"].tolist(), [None, USER])
        self.assertEqual(points["col"].tolist(), [0, 1])
        # ~350 m x 330 m on a 50 m grid, reaching 35 m beyond the edge
        self.assertTrue(40 <= len(searched) <= 120, len(searched))

    def test_off_the_area_is_unchanged(self):
        points, searched = self.points(False)
        self.assertNotIn("pano_id", points.columns)
        self.assertEqual((len(points), searched), (1, []))

    def test_the_engine_reads_the_named_panoramas(self):
        import tempfile

        points, _ = self.points(True)
        engine = GVIEngine.__new__(GVIEngine)
        seen = []

        async def fake(self_, points_to_process, **_):
            seen.extend(p["pano_id"] for p in points_to_process)

        with tempfile.TemporaryDirectory() as folder, mock.patch.object(
            GVIEngine, "_run_analysis_async", fake
        ):
            engine.run_analysis(points, step=gvi.AREA_SEARCH_STEP_M, folder=folder)
        self.assertEqual(seen, [None, USER])


class SidecarTests(unittest.TestCase):
    def test_sources_are_counted_only_when_recorded(self):
        rows = [
            {"gvi_veg": 0.1, "pano_date": "2023-09", "pano_source": "user"},
            {"gvi_veg": 0.2, "pano_date": "2024-05", "pano_source": "official"},
            {"gvi_veg": 0.3, "pano_date": "2024-05", "pano_source": "official"},
        ]
        summary = runners._capture_summary(rows, {})
        self.assertEqual(summary["pano_sources"], {"official": 2, "user": 1})
        plain = [{k: v for k, v in r.items() if k != "pano_source"} for r in rows]
        self.assertNotIn("pano_sources", runners._capture_summary(plain, {}))

    def test_the_setting_is_recorded_only_when_on(self):
        on = {"include_user_panoramas": True}
        settings = runners._capture_settings("recent", None, on)
        self.assertTrue(settings["include_user_panoramas"])
        settings = runners._capture_settings("recent", None, {})
        self.assertNotIn("include_user_panoramas", settings)


if __name__ == "__main__":
    unittest.main()
