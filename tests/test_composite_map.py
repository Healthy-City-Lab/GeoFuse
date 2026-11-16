"""The composite map is opt-in; its params file is written on every run.

Pinned here:

- by default a fusion run writes ``composite_greenery_params.json`` (the
  discovered params and their provenance) and no composite GeoTIFF, and the
  results bundle names no composite path;
- with ``write_composite_map`` the GeoTIFF and the params file (with the
  raster's geometry) are both written;
- the setting defaults to off.
"""

import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
for _p in (HERE, ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import geopandas  # noqa: F401  (pyproj before torchvision, see vision.py)

from geofuse import settings

_INPUTS = """
    mode = "cross-sectional"
    ndvi = "ndvi_2015.tif"
    gvi = "gvi.gpkg"
    """


class CompositeMapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from test_fusion_run import _write_study, run_study

        cls.runs = {}
        for name, extra in (("default", {}), ("map", {"write_composite_map": True})):
            folder = tempfile.mkdtemp(prefix=f"geofuse-composite-{name}-")
            _write_study(folder)
            _ctx, bundle = run_study(folder, _INPUTS, **extra)
            cls.runs[name] = bundle

    def test_the_default_writes_the_params_and_no_map(self):
        bundle = self.runs["default"]
        root = bundle["artifacts_dir"]
        self.assertFalse(os.path.exists(os.path.join(root, "composite_greenery.tif")))
        with open(os.path.join(root, "composite_greenery_params.json")) as fh:
            params = json.load(fh)
        self.assertTrue(params["final_parameters"])
        self.assertEqual(params["selection_method"], "bayesian_index")
        self.assertNotIn("raster_width", params)
        self.assertIsNone(bundle["composite_path"])

    def test_the_setting_writes_the_map_and_its_geometry(self):
        bundle = self.runs["map"]
        root = bundle["artifacts_dir"]
        self.assertTrue(os.path.isfile(os.path.join(root, "composite_greenery.tif")))
        with open(os.path.join(root, "composite_greenery_params.json")) as fh:
            params = json.load(fh)
        self.assertGreater(params["raster_valid_cells"], 0)
        self.assertEqual(
            bundle["composite_path"], os.path.join(root, "composite_greenery.tif")
        )

    def test_off_by_default(self):
        self.assertIs(settings.defaults("fusion")["write_composite_map"], False)


if __name__ == "__main__":
    unittest.main()
