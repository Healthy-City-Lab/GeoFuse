"""Spatial adjustment methods named by what they compute.

Pinned here:

- a ``basis`` without a select gets ``fixed_scale`` with a scale and
  ``df_outcome_ic`` without; a df rule with a scale is refused;
- a run file that sets ``spatial_plus`` with a basis-only setting is
  refused, naming the spelling to use;
- records and labels say ``basis`` and how its size was set, never
  ``spatial_plus`` for a basis run.
"""

import os
import sys
import tempfile
import textwrap
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
for _p in (HERE, ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import geopandas  # noqa: F401  (pyproj before torchvision, see vision.py)
import test_spatial_reporting as reporting_fixture  # noqa: E402

from geofuse import runfile, settings
from geofuse.fusion import SPATIAL_LABELS, MetricFusionEngine
from geofuse.jobs import outer_splits


class MappingTests(unittest.TestCase):

    def test_the_new_spellings_pass_through(self):
        pair = settings.spatial_method_pair
        self.assertEqual(pair("spatial_plus", "df_outcome_ic"), ("spatial_plus", None))
        self.assertEqual(pair("basis", "scale_ic"), ("basis", "scale_ic"))
        self.assertEqual(pair("none", None), ("none", None))
        self.assertEqual(pair("basis", None), ("basis", "df_outcome_ic"))
        self.assertEqual(pair("basis", None, scales=[5000]), ("basis", "fixed_scale"))

    def test_a_df_rule_with_a_scale_is_refused(self):
        with self.assertRaises(ValueError):
            MetricFusionEngine(
                target_file="dummy.geojson",
                cache_dir=tempfile.mkdtemp(),
                spatial_adjust_method="basis",
                spatial_adjust_select="df_exposure_ic",
                spatial_adjust_scale_m=[5000.0],
            )
        with self.assertRaises(settings.SettingError):
            settings.check(
                "fusion",
                {
                    "spatial_adjust_method": "basis",
                    "spatial_adjust_select": "df_outcome_ic",
                    "spatial_adjust_scale_m": [5000],
                },
            )


class RefusalTests(unittest.TestCase):
    def _load(self, body: str):
        with tempfile.TemporaryDirectory() as d:
            for name in ("cohort.gpkg", "ndvi.tif", "gvi.gpkg"):
                open(os.path.join(d, name), "w").close()
            path = os.path.join(d, "run.toml")
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(textwrap.dedent(body))
            return runfile.load(path)

    def test_spatial_plus_with_a_scale_is_refused(self):
        with self.assertRaises(runfile.RunFileError) as caught:
            self._load(
                """
                [[fusion]]
                name = "study"
                target = "cohort.gpkg"
                outcomes = ["y"]
                ndvi = "ndvi.tif"
                gvi = "gvi.gpkg"
                spatial_adjust_method = "spatial_plus"
                spatial_adjust_scale_m = [5000]
                """
            )
        text = str(caught.exception)
        self.assertIn("spatial_adjust_method = 'basis'", text)
        self.assertIn("spatial_adjust_select = 'fixed_scale'", text)

    def test_spatial_plus_with_a_df_list_is_refused(self):
        with self.assertRaises(runfile.RunFileError) as caught:
            self._load(
                """
                [[fusion]]
                name = "study"
                target = "cohort.gpkg"
                outcomes = ["y"]
                ndvi = "ndvi.tif"
                gvi = "gvi.gpkg"
                spatial_adjust_method = "spatial_plus"
                spatial_adjust_df = [0, 2, 4]
                """
            )
        self.assertIn("spatial_adjust_select = 'df_exposure_ic'", str(caught.exception))


class LabelTests(unittest.TestCase):
    def test_records_name_the_basis_and_its_size_rule(self):
        eng = reporting_fixture._engine("exposure")
        record = eng.compute_partial_slopes({})["test"]["spatial_adjustment"]
        self.assertEqual(record["method"], "basis")
        self.assertEqual(record["select"], "df_exposure_ic")
        columns = outer_splits.spatial_columns(record)
        self.assertEqual(columns["spatial_method"], "basis")
        self.assertNotIn("spatial_plus", " ".join(map(str, columns.values())))

    def test_the_labels_say_what_was_computed(self):
        for select in settings.SPATIAL_ADJUST_SELECTS:
            label = outer_splits.method_label({"method": "basis", "select": select})
            self.assertEqual(label, SPATIAL_LABELS[select])
            ref = "Rainey" if select == "df_exposure_ic" else "Keller & Szpiro"
            self.assertIn(ref, label)
        self.assertIn("Dupont", outer_splits.method_label({"method": "spatial_plus"}))


if __name__ == "__main__":
    unittest.main()
