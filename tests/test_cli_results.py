"""``geofuse results`` and ``geofuse export``.

A fusion run is found by job id or by its results folder (paths a GUI run
recorded relative to its own folder are found again); the summary carries the
held-out score and interval, direction, each channel alone, the paired
difference, the AIC / BIC verdict, the specificity contrast, the across-split
summary with each split's posterior, and the weights; the per-entity table
exports as GeoPackage, CSV (no geometry) or GeoJSON (WGS 84).
"""

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import geopandas as gpd
import pandas as pd
from shapely.geometry import Point

from geofuse.cli import commands as cli
from geofuse.jobs.state import StateDir


def _bundle(artifacts: str) -> dict:
    rel = os.path.join("output_results", "fusion", os.path.basename(artifacts))
    return {
        "mode": "single",
        "ordered_labels": ["mood"],
        "objective_metric": "spearman",
        "cgi_formula": "weighted_average",
        "cgi_effects": {
            "test": {"score": 0.061, "p_value": 0.001, "n": 400},
            "all": {"score": 0.047, "lower": 0.035, "upper": 0.065},
        },
        "test_results": {"test_ci": {"lower": 0.046, "upper": 0.089, "n": 400}},
        "direction_sign": -1,
        "standalones": {"ndvi": {"test_results": {"test_score": 0.062}}},
        "cgi_vs_standalone_paired_family": [
            {
                "standalone_channel": "ndvi",
                "observed_diff": -0.015,
                "cgi_score": 0.047,
                "standalone_score": 0.062,
                "lower": -0.029,
                "upper": 0.001,
                "p_value_holm": 0.97,
                "verdict": "no difference",
            }
        ],
        "cgi_vs_standalone_paired": {
            "standalone_channel": "ndvi",
            "observed_diff": -0.015,
            "verdict": "no difference",
        },
        "cgi_vs_standalone_aic_bic": {
            "ok": True,
            "best_channel": "ndvi",
            "verdict": "not justified",
            "delta_aic": -2.3,
            "delta_bic": -15.6,
        },
        "outer_splits": {
            "k": 10,
            "seeds": [1, 10],
            "summary": [
                {
                    "quantity": "held_out_beta",
                    "exposure": "cgi",
                    "median": 0.031,
                    "min": 0.004,
                    "max": 0.058,
                    "share_holds": 0.7,
                    "corrected_p": 0.012,
                },
                {
                    "quantity": "cgi_minus_comparator",
                    "exposure": "g13",
                    "median": 0.0004,
                    "min": -0.0011,
                    "max": 0.0021,
                    "share_holds": 0.1,
                    "corrected_p": 0.31,
                    "corrected_p_holm": 0.31,
                },
                {
                    "quantity": "specificity_difference",
                    "exposure": "g13",
                    "control": "grip",
                    "median": 0.012,
                    "min": -0.004,
                    "max": 0.03,
                    "share_holds": 0.3,
                    "corrected_p": 0.04,
                    "corrected_p_holm": 0.04,
                },
                {
                    "quantity": "posterior_beta",
                    "exposure": "cgi",
                    "median": 0.03,
                    "min": 0.01,
                    "max": 0.05,
                    "forms": "linear 7/10, synergy 3/10",
                },
                {
                    "quantity": "posterior_weight",
                    "exposure": "ndvi",
                    "median": 0.62,
                    "min": 0.4,
                    "max": 0.8,
                    "share_largest": 0.7,
                },
                {
                    "quantity": "posterior_r50",
                    "exposure": "ndvi",
                    "median": 520.0,
                    "min": 400.0,
                    "max": 700.0,
                },
            ],
        },
        "specificity_contrast": {
            "controls": ["grip"],
            "rows": [
                {
                    "exposure": "g13",
                    "kind": "comparator",
                    "primary": True,
                    "control": "grip",
                    "d_cgi": 0.018,
                    "d_exposure": -0.048,
                    "delta_d": 0.066,
                    "ci_low": 0.012,
                    "ci_high": 0.118,
                    "p_value": 0.01,
                    "p_value_holm": 0.01,
                    "n": 400,
                },
                {
                    "exposure": "ndvi",
                    "kind": "channel",
                    "primary": None,
                    "control": "grip",
                    "d_cgi": 0.018,
                    "d_exposure": 0.011,
                    "delta_d": 0.007,
                    "ci_low": -0.02,
                    "ci_high": 0.035,
                    "p_value": 0.31,
                    "p_value_holm": None,
                    "n": 400,
                },
            ],
        },
        "averaged_params": {
            "ndvi_weight": 20,
            "gvi_weight": 80,
            "ndvi_radius": 700,
            "gvi_radius": 400,
            "__x__": 1,
        },
        "report_dir": os.path.join(rel, "study_results"),
        "entity_table_path": os.path.join(rel, "composite_entities.gpkg"),
    }


class _Case(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        self.artifacts = os.path.join(self.dir, "fusion", "20260101T000000__abcd1234")
        os.makedirs(self.artifacts)
        with open(os.path.join(self.artifacts, "results_bundle.json"), "w") as f:
            json.dump(_bundle(self.artifacts), f)
        gpd.GeoDataFrame(
            {"polygon_id": [0, 1], "cgi": [0.4, 0.7]},
            geometry=[Point(500000, 5650000), Point(501000, 5651000)],
            crs="EPSG:32612",
        ).to_file(
            os.path.join(self.artifacts, "composite_entities.gpkg"),
            driver="GPKG",
            layer="cgi",
        )
        self.state_dir = os.path.join(self.dir, "state")

    def tearDown(self):
        self.tmp.cleanup()

    def geofuse(self, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            code = cli.main(["--state-dir", self.state_dir, *argv])
        return code, out.getvalue()


class ResultsTests(_Case):
    def test_the_headline_of_a_results_folder(self):
        code, out = self.geofuse("results", self.artifacts)
        self.assertEqual(code, 0, out)
        for part in (
            "Outcome mood · objective spearman · formula weighted_average",
            "0.0610  [0.0460, 0.0890]  n=400  p=0.001",
            "negative: more greenery, lower outcome",
            "NDVI alone       0.0620",
            "Held-out paired  CGI score − channel score = difference",
            "CGI − NDVI       0.0470 − 0.0620 = -0.0150  [-0.0290, 0.0010]  "
            "Holm p=0.97",
            "CGI vs NDVI alone (chosen on train+val): no difference",
            "in-sample, all channels vs NDVI alone: not justified "
            "(ΔAIC -2.3, ΔBIC -15.6)",
            "Across 10 held-out splits (seeds 1–10)",
            "β per SD              +0.0310 [+0.0040, +0.0580]  holds 70%  p=0.012",
            "CGI − g13             +0.0004 [-0.0011, +0.0021]  holds 10%  Holm p=0.31",
            "Specificity vs g13: held-out D = |β target| − |β control|, "
            "ΔD = D_cgi − D_e",
            "grip           D_cgi +0.0180  D_e -0.0480  ΔD +0.0660  "
            "[0.0120, 0.1180]  Holm p=0.01  n=400",
            "Specificity vs NDVI (comparison channel)",
            "D_e +0.0110  ΔD +0.0070  [-0.0200, 0.0350]  p=0.31",
            "ΔD vs g13, grip       +0.0120 [-0.0040, +0.0300]  holds 30%  Holm p=0.04",
            "Posterior on each split's train+val: median [min, max]",
            "β                     +0.0300 [+0.0100, +0.0500]  forms linear 7/10, "
            "synergy 3/10",
            "Weight NDVI           0.620 [0.400, 0.800]  largest 70%",
            "R50 NDVI              520 m [400, 700]",
            "NDVI 20, GVI 80 (of 100)",
            "NDVI 700 m, GVI 400 m",
            os.path.join(self.artifacts, "study_results"),
        ):
            self.assertIn(part, out)
        self.assertNotIn("+520.0000", out)

    def test_a_job_id_finds_its_bundle_and_unfinished_runs_say_so(self):
        state = StateDir(self.state_dir)
        job = state.create_job(
            {"step": "fusion.fit", "kind": "fusion", "name": "fit"},
            run_id="r1",
            depends_on=[],
        )
        code, out = self.geofuse("results", job[:4])
        self.assertEqual(code, 2)
        self.assertIn("no results yet", out)
        bundle = os.path.join(self.artifacts, "results_bundle.json")
        state.claim(job, "client")
        state.write_status(job, {"status": "completed", "outputs": [bundle]})
        code, out = self.geofuse("results", job, "--json")
        self.assertEqual(code, 0, out)
        self.assertEqual(json.loads(out)["mood"]["cgi_formula"], "weighted_average")
        empty = os.path.join(self.dir, "fusion", "unfinished")
        os.makedirs(empty)
        code, out = self.geofuse("results", empty)
        self.assertIn("did not finish", out)


class ExportTests(_Case):
    def test_the_table_exports_in_each_format(self):
        csv = os.path.join(self.dir, "x", "cgi.csv")
        self.assertEqual(self.geofuse("export", self.artifacts, "-o", csv)[0], 0)
        self.assertEqual(list(pd.read_csv(csv).columns), ["polygon_id", "cgi"])
        geojson = os.path.join(self.dir, "cgi.geojson")
        self.assertEqual(self.geofuse("export", self.artifacts, "-o", geojson)[0], 0)
        self.assertEqual(gpd.read_file(geojson).crs.to_epsg(), 4326)
        gpkg = os.path.join(self.dir, "cgi.gpkg")
        self.assertEqual(self.geofuse("export", self.artifacts, "-o", gpkg)[0], 0)
        self.assertEqual(gpd.read_file(gpkg, layer="cgi").crs.to_epsg(), 32612)
        code, out = self.geofuse("export", self.artifacts)
        self.assertTrue(out.strip().endswith("composite_entities.gpkg"))
        code, out = self.geofuse("export", self.artifacts, "-o", "cgi.xlsx")
        self.assertEqual(code, 2)


class CgiMapTests(_Case):
    def setUp(self):
        super().setUp()
        from shapely.geometry import box

        self.area = os.path.join(self.dir, "area.gpkg")
        gpd.GeoDataFrame(
            geometry=[box(-114.1, 51.0, -114.09, 51.01)], crs="EPSG:4326"
        ).to_file(self.area)
        self.inputs = []
        for name in ("ndvi_2015.tif", "ndvi_2018.tif", "gvi.gpkg"):
            path = os.path.join(self.dir, name)
            open(path, "w").close()
            self.inputs.append(path)
        self.formula = os.path.join(self.dir, "formula.toml")
        with open(self.formula, "w", encoding="utf-8") as f:
            f.write(
                'formula = "weighted_average_gvi"\n[parameters]\n'
                "ndvi_radius = 200\ngvi_radius = 100\n"
                "ndvi_weight = 60\ngvi_weight = 40\n"
            )

    def test_a_study_without_its_grid_spacing_needs_a_resolution(self):
        code, out = self.geofuse(
            "cgi-map",
            self.area,
            "--study",
            self.artifacts,
            "--ndvi",
            self.inputs[0],
            "--gvi",
            self.inputs[2],
            "--plan",
        )
        self.assertEqual(code, 2, out)
        self.assertIn("map_resolution_m", out)

    def test_a_formula_plans_one_map_per_year(self):
        code, out = self.geofuse(
            "cgi-map",
            self.area,
            "--formula",
            self.formula,
            "--year",
            "2015",
            "--year",
            "2018",
            "--ndvi",
            *self.inputs[:2],
            "--gvi",
            self.inputs[2],
            "--map-resolution-m",
            "50",
            "--plan",
        )
        self.assertEqual(code, 0, out)
        self.assertIn("cgi_map", out)


if __name__ == "__main__":
    unittest.main()
