"""The result inspectors' raster preview (``ui/raster_overlay.py``): colours
match the colormap, a large raster is coarsened to the size cap over the same
extent, and the file's nodata, NaN and extra sentinels stay transparent."""

import base64
import io
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ui"))

import folium
import matplotlib
import numpy as np
import raster_overlay as ro
import rasterio
from PIL import Image
from rasterio.transform import array_bounds, from_origin
from rasterio.warp import calculate_default_transform


def _image(m: folium.Map) -> np.ndarray:
    (layer,) = [
        c
        for c in m._children.values()
        if isinstance(c, folium.raster_layers.ImageOverlay)
    ]
    return _decode(layer.url)


def _decode(url: str) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(url.split(",")[1]))))


class RasterOverlayTests(unittest.TestCase):
    def test_colours_match_the_colormap(self):
        values = np.linspace(-0.5, 1.5, 400).reshape(20, 20)
        valid = np.ones_like(values, dtype=bool)
        valid[0, :3] = False
        url = ro._png_url(values, valid, "RdYlGn", -0.2, 1.0)
        rgba = _decode(url)
        norm = np.clip((values + 0.2) / 1.2, 0, 1)
        expected = (matplotlib.colormaps["RdYlGn"](norm) * 255).astype(np.uint8)
        np.testing.assert_array_equal(rgba[valid][:, :3], expected[valid][:, :3])
        np.testing.assert_array_equal(rgba[..., 3], np.where(valid, 255, 0))

    def test_large_raster_is_coarsened_over_the_same_extent(self):
        side = 3 * ro.PREVIEW_MAX_PX
        transform = from_origin(700000, 5660000, 30, 30)
        full, w, h = calculate_default_transform(
            "EPSG:32611", "EPSG:3857", side, side, *array_bounds(side, side, transform)
        )
        small, ws, hs = ro._preview_grid("EPSG:32611", transform, side, side)
        self.assertEqual(max(ws, hs), ro.PREVIEW_MAX_PX)
        self.assertAlmostEqual(full.c, small.c)
        self.assertAlmostEqual(full.f, small.f)
        self.assertAlmostEqual(full.a * w, small.a * ws, delta=abs(full.a))
        self.assertAlmostEqual(full.e * h, small.e * hs, delta=abs(full.e))

    def test_file_sentinels_are_transparent(self):
        arr = np.full((40, 40), 0.5, dtype=np.float32)
        arr[:10] = -9999
        arr[10:20] = 0
        arr[20:25] = np.nan
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "a_ndvi.tif")
            with rasterio.open(
                path,
                "w",
                driver="GTiff",
                height=40,
                width=40,
                count=1,
                dtype="float32",
                crs="EPSG:4326",
                transform=from_origin(-114.1, 51.1, 0.001, 0.001),
                nodata=-9999,
            ) as dst:
                dst.write(arr, 1)
            m = folium.Map()
            ro.add_mercator_image_overlay_from_file(
                m,
                path,
                cmap_name="RdYlGn",
                vmin=-0.2,
                vmax=1.0,
                extra_nodata_values=(0,),
                opacity=0.7,
            )
            alpha = _image(m)[..., 3]
        self.assertEqual(set(np.unique(alpha)), {0, 255})
        self.assertAlmostEqual((alpha == 255).mean(), 15 / 40, delta=0.05)


if __name__ == "__main__":
    unittest.main()
