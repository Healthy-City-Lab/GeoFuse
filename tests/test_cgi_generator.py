"""CGI maps over an area (``geofuse.cgi_generator``).

Pinned here:

- a map made from a finished study's formula gives each cell the value the
  study's own composite map gives it (same grid, radii, statistics, weights);
- only cells whose centre lies inside the area are valued;
- a hand-written formula is checked for its weights and radii;
- the sidecar reports the coverage of every channel;
- a ``[[cgi_map]]`` step maps each year from its own files, and downloads
  the files a year lacks when it may, through the Street View API with a key
  and at the step's GVI grid spacing;
- ``study = "@fusion.STEP"`` maps the newest finished run of that step.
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

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.transform import xy
from shapely.geometry import Point, box

from geofuse import cgi_generator as cg

_INPUTS = """
    mode = "cross-sectional"
    ndvi = "ndvi_2015.tif"
    gvi = "gvi.gpkg"
    """


#: The study's CGI grid, set here so the test does not follow the default.
_SPACING_M = 50.0


def _area(folder: str, bounds) -> str:
    path = os.path.join(folder, "area.gpkg")
    gpd.GeoDataFrame(geometry=[box(*bounds)], crs="EPSG:4326").to_file(path)
    return path


def _cells(path: str) -> dict:
    """``{(x, y) cell centre: value}`` of a map's valued cells."""
    with rasterio.open(path) as src:
        band = src.read(1)
        rows, cols = np.nonzero(np.isfinite(band))
        xs, ys = xy(src.transform, rows, cols)
    return {
        (round(float(x), 3), round(float(y), 3)): float(v)
        for x, y, v in zip(xs, ys, band[rows, cols], strict=True)
    }


class StudyMapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from test_fusion_run import _write_study, run_study

        cls.folder = tempfile.mkdtemp(prefix="geofuse-cgi-map-")
        _write_study(cls.folder)
        _ctx, cls.bundle = run_study(
            cls.folder,
            _INPUTS,
            write_composite_map=True,
            whole_grid_scaling=False,
            cgi_grid_spacing_m=_SPACING_M,
        )
        cls.study = cls.bundle["artifacts_dir"]
        cohort = gpd.read_file(os.path.join(cls.folder, "cohort.gpkg"))
        minx, miny, maxx, maxy = cohort.total_bounds
        cls.area = _area(cls.folder, (minx - 0.002, miny - 0.002, maxx, maxy))
        cls.formula = cg.load_formula(cls.study)
        cls.out = os.path.join(cls.folder, "map", "area_cgi.tif")
        cls.summary = cg.generate(
            cls.area,
            cls.formula,
            cls.out,
            ndvi_path=os.path.join(cls.folder, "ndvi_2015.tif"),
            gvi_path=os.path.join(cls.folder, "gvi.gpkg"),
            scaling="raw",
        )

    def test_the_formula_is_the_studys(self):
        self.assertEqual(self.formula.name, self.bundle["cgi_formula"])
        self.assertEqual(self.formula.grid_spacing_m, _SPACING_M)
        self.assertFalse(self.formula.whole_grid_scaling)

    def test_cells_hold_the_studys_values(self):
        study = _cells(os.path.join(self.study, "composite_greenery.tif"))
        mapped = _cells(self.out)
        shared = sorted(set(study) & set(mapped))
        self.assertGreater(len(shared), 50)
        np.testing.assert_allclose(
            [mapped[c] for c in shared], [study[c] for c in shared], rtol=0, atol=1e-6
        )

    def test_only_cells_inside_the_area_are_valued(self):
        area = gpd.read_file(self.area).to_crs(self.summary["grid"]["crs_wkt"])
        inside = area.geometry.iloc[0]
        pts = [Point(x, y) for x, y in _cells(self.out)]
        self.assertTrue(all(inside.contains(p) for p in pts))
        self.assertEqual(len(pts), self.summary["coverage"]["cgi_cells"])

    def test_the_sidecar_reports_coverage(self):
        with open(cg.sidecar_path(self.out), encoding="utf-8") as f:
            side = json.load(f)
        cov = side["coverage"]
        self.assertEqual(set(cov["channels"]), set(self.formula.channels))
        for row in cov["channels"].values():
            self.assertGreater(row["share"], 0.9)
        self.assertGreater(cov["gvi_samples_in_reach"], 0)
        self.assertGreater(cov["ndvi_extent_share"], 0.9)

    # ── A [[cgi_map]] step from its run file to its maps ────────

    def _job(self, extra: str = "", api_key: str | None = None):
        from test_fusion_run import _Context

        from geofuse import runfile
        from geofuse.jobs import plans
        from geofuse.jobs.cgi_map import run_cgi_map

        doc = (
            f"output_dir = {os.path.join(self.folder, 'job')!r}\n"
            "[[cgi_map]]\n"
            'name = "area"\n'
            f"area = {self.area!r}\n"
            f"study = {self.study!r}\n"
            "years = [2015, 2018]\n"
            "map_resolution_m = 100\n"
            'scaling = "raw"\n' + extra
        )
        path = os.path.join(self.folder, "map.toml")
        with open(path, "w", encoding="utf-8") as f:
            f.write(doc)
        (spec,) = plans.expand(runfile.load(path, ()))
        sub = plans.build(spec, api_key=api_key)
        ctx = _Context()
        return spec, run_cgi_map(ctx, **sub.kwargs)

    def test_each_year_is_mapped_from_its_own_files(self):
        spec, out = self._job(
            f"ndvi = {{2015 = {os.path.join(self.folder, 'ndvi_2015.tif')!r}, "
            f"2018 = {os.path.join(self.folder, 'ndvi_2018.tif')!r}}}\n"
            f"gvi = {os.path.join(self.folder, 'gvi.gpkg')!r}\n"
        )
        maps = spec.outputs["maps"]
        self.assertEqual(sorted(maps), ["2015", "2018"])
        self.assertTrue(set(maps.values()) <= set(out["output_paths"]))
        a, b = _cells(maps["2015"]), _cells(maps["2018"])
        self.assertEqual(set(a), set(b))
        self.assertFalse(np.allclose(list(a.values()), [b[c] for c in a]))

    def test_a_missing_year_is_downloaded(self):
        import shutil
        from unittest import mock

        calls = []

        def fake_ndvi(ctx, **kw):
            calls.append(("ndvi", kw["start_date"], kw["end_date"], kw["buffer_m"]))
            out = os.path.join(kw["output_dir"], f"{kw['output_name']}_ndvi.tif")
            os.makedirs(kw["output_dir"], exist_ok=True)
            shutil.copy(os.path.join(self.folder, "ndvi_2018.tif"), out)
            return {"output_paths": [out]}

        def fake_gvi(ctx, **kw):
            year = kw["run_args"]["target_year"]
            calls.append(("gvi", year, kw["run_args"]["buffer"]))
            run = kw["run_args"]["step"], kw["init_args"]["api_key"]
            calls.append(("gvi run", *run))
            out = os.path.join(kw["output_dir"], f"area_{year}_gvi.gpkg")
            os.makedirs(kw["output_dir"], exist_ok=True)
            shutil.copy(os.path.join(self.folder, "gvi.gpkg"), out)
            return {"output_paths": [out]}

        from geofuse.jobs.plans import PlanError

        step = (
            "download = true\n"
            'gvi_download_mode = "api"\n'
            "gvi_grid_m = 100\n"
            f"ndvi = {{2015 = {os.path.join(self.folder, 'ndvi_2015.tif')!r}}}\n"
        )
        with self.assertRaises(PlanError):
            self._job(step)
        with (
            mock.patch("geofuse.jobs.runners.run_ndvi", fake_ndvi),
            mock.patch("geofuse.jobs.runners.run_gvi", fake_gvi),
        ):
            _spec, out = self._job(step, api_key="key")
        gvi_r, ndvi_r = self.formula.radii()
        self.assertIn(("ndvi", "2018-06-01", "2018-09-30", max(ndvi_r) + 20), calls)
        self.assertIn(("gvi", 2015, max(gvi_r) + 100), calls)
        self.assertIn(("gvi", 2018, max(gvi_r) + 100), calls)
        runs = {c for c in calls if c[0] == "gvi run"}
        self.assertEqual(runs, {("gvi run", 100, "key")})
        self.assertEqual(len(out["output_paths"]), 7)

    def test_a_fusion_step_of_the_run_file_is_mapped(self):
        from test_fusion_run import _SETTINGS, _Context

        from geofuse import runfile
        from geofuse.jobs import plans
        from geofuse.jobs.cgi_map import run_cgi_map

        doc = (
            f"output_dir = {os.path.join(self.folder, 'out')!r}\n"
            "[[fusion]]\n"
            'name = "t"\n'
            'target = "cohort.gpkg"\n'
            'outcomes = ["outcome"]\n'
            'negative_controls = ["grip"]\n'
            'covariates = ["age"]\n'
            'categorical = ["sex"]\n' + _INPUTS + _SETTINGS + "\n[[cgi_map]]\n"
            'name = "linked"\n'
            f"area = {self.area!r}\n"
            'study = "@fusion.t"\n'
            'scaling = "raw"\n'
            f"ndvi = {os.path.join(self.folder, 'ndvi_2015.tif')!r}\n"
            f"gvi = {os.path.join(self.folder, 'gvi.gpkg')!r}\n"
        )
        path = os.path.join(self.folder, "linked.toml")
        with open(path, "w", encoding="utf-8") as f:
            f.write(doc)
        fusion, spec = plans.expand(runfile.load(path, ()))
        self.assertEqual(spec.depends_on, [fusion.step])
        self.assertIsNone(spec.options["formula"])
        # The study's own run is the newest finished run of step "t".
        run_cgi_map(_Context(), **plans.build(spec).kwargs)
        self.assertEqual(_cells(spec.outputs["maps"][""]), _cells(self.out))
        kwargs = plans.build(spec).kwargs
        kwargs["study"] = {**kwargs["study"], "name": "another"}
        with self.assertRaises(cg.CgiMapError):
            run_cgi_map(_Context(), **kwargs)


class DefinitionTests(unittest.TestCase):
    def test_a_definition_needs_its_weights_and_radii(self):
        with self.assertRaises(cg.CgiMapError):
            cg.from_definition(
                {"formula": "weighted_average_gvi", "parameters": {"ndvi_radius": 100}}
            )
        f = cg.from_definition(
            {
                "formula": "weighted_average_gvi",
                "parameters": {
                    "ndvi_radius": 100,
                    "gvi_radius": 200,
                    "gvi_stat": "percentile",
                    "gvi_percentile": 75,
                    "ndvi_weight": 60,
                    "gvi_weight": 40,
                },
            }
        )
        self.assertEqual(f.radii(), ((200,), (100,)))
        self.assertEqual(f.column("gvi"), 4)

    def test_an_unlisted_percentile_is_refused(self):
        with self.assertRaises(cg.CgiMapError):
            cg.from_definition(
                {
                    "formula": "weighted_average_gvi",
                    "parameters": {
                        "ndvi_radius": 100,
                        "gvi_radius": 100,
                        "gvi_stat": "percentile",
                        "gvi_percentile": 33,
                        "ndvi_weight": 1,
                        "gvi_weight": 1,
                    },
                }
            )


if __name__ == "__main__":
    unittest.main()
