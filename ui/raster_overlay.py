"""Mercator-aware raster overlays for ``folium.raster_layers.ImageOverlay``.

Leaflet's ``ImageOverlay`` places an image between two lat/lon corner points
and stretches it **linearly in Mercator screen space**.  When the source
pixels are uniformly spaced in latitude (i.e. an EPSG:4326 raster), that
linear stretch displaces every row N-S as latitudes deviate from the
equator — visible as the input data drifting away from the basemap.

The fix is to warp the source into EPSG:3857 with ``Resampling.nearest`` so
the pixels are already Mercator-uniform; the linear stretch then lands each
row at its true geographic position.  ``Resampling.nearest`` is essential
here: bilinear/cubic would average the nodata sentinel with valid values and
produce a fringe of mid-ramp pixels that aren't equal to the sentinel
anymore, leaving a coloured halo around the polygon.

The warp writes straight into a grid of at most ``PREVIEW_MAX_PX`` pixels a
side, so a large raster costs one decimated read rather than a full-size
image the map could never show. A file's image is cached by its path, size
and modification time; the layer opacity is applied by Leaflet, so moving
the opacity slider reuses the cached image.

This module is shared by the NDVI and GVI result inspectors.
"""

from __future__ import annotations

import base64
import io
import os

import folium
import matplotlib
import numpy as np
import rasterio
import streamlit as st
from affine import Affine
from PIL import Image as PILImage
from rasterio.transform import array_bounds
from rasterio.warp import (
    Resampling,
    calculate_default_transform,
    reproject,
    transform_bounds,
)

# Internal sentinel used to round-trip the nodata mask through the
# reprojection step.  Picked far outside any sane NDVI/GVI value range so
# nothing in real data collides with it.
_REPROJECT_NODATA = -9999.0

#: Longest side, in pixels, of a preview image.
PREVIEW_MAX_PX = 2048

_DST_CRS = "EPSG:3857"


def _preview_grid(src_crs, src_transform, src_w: int, src_h: int):
    """``(transform, width, height)`` of the EPSG:3857 preview grid: the
    source's native resolution, coarsened to ``PREVIEW_MAX_PX`` a side."""
    bounds = array_bounds(src_h, src_w, src_transform)
    dst_transform, dst_w, dst_h = calculate_default_transform(
        src_crs, _DST_CRS, src_w, src_h, *bounds
    )
    dst_w, dst_h = int(dst_w), int(dst_h)  # type: ignore[arg-type]
    shrink = max(dst_w, dst_h) / PREVIEW_MAX_PX
    if shrink > 1:
        w, h = max(1, round(dst_w / shrink)), max(1, round(dst_h / shrink))
        dst_transform = dst_transform * Affine.scale(dst_w / w, dst_h / h)
        dst_w, dst_h = w, h
    return dst_transform, dst_w, dst_h


def _png_url(values: np.ndarray, valid: np.ndarray, cmap_name: str, vmin, vmax):
    """PNG data URL of ``values`` coloured by ``cmap_name`` over
    ``[vmin, vmax]`` (clipped); pixels not ``valid`` are transparent."""
    cmap = matplotlib.colormaps[cmap_name]
    lut = (cmap(np.arange(cmap.N)) * 255).astype(np.uint8)
    span = vmax - vmin if vmax > vmin else 1.0
    norm = np.clip((np.where(valid, values, vmin) - vmin) / span, 0, 1)
    rgba = lut[np.minimum((norm * cmap.N).astype(np.intp), cmap.N - 1)]
    rgba[..., 3] = np.where(valid, 255, 0)
    buff = io.BytesIO()
    PILImage.fromarray(rgba).save(buff, format="PNG")
    return f"data:image/png;base64,{base64.b64encode(buff.getvalue()).decode()}"


def _lonlat_bounds(dst_transform, dst_w: int, dst_h: int):
    """``(west, south, east, north)`` of the preview grid in EPSG:4326."""
    x_min, y_max = dst_transform.c, dst_transform.f
    x_max = x_min + dst_transform.a * dst_w
    y_min = y_max + dst_transform.e * dst_h
    w, s, e, n = transform_bounds(_DST_CRS, "EPSG:4326", x_min, y_min, x_max, y_max)
    return float(w), float(s), float(e), float(n)


def _attach(m, url: str, bounds, opacity: float, interactive: bool):
    w_lon, s_lat, e_lon, n_lat = bounds
    folium.raster_layers.ImageOverlay(
        image=url,
        bounds=[[s_lat, w_lon], [n_lat, e_lon]],
        opacity=opacity,
        interactive=interactive,
    ).add_to(m)
    return bounds


def add_mercator_image_overlay(
    m: folium.Map,
    arr: np.ndarray,
    *,
    src_transform,
    src_crs,
    cmap_name: str,
    vmin: float,
    vmax: float,
    nodata_mask: np.ndarray,
    opacity: float,
    interactive: bool = False,
) -> tuple[float, float, float, float]:
    """Warp ``arr`` to EPSG:3857, colourise, and attach an ImageOverlay.

    ``arr`` is a 2-D raster in ``src_crs`` / ``src_transform``;
    ``nodata_mask`` marks its transparent pixels. Values are clipped into
    ``[vmin, vmax]`` for the colormap ``cmap_name``. ``opacity`` applies to
    the valid pixels; ``interactive`` lets the layer be hit-tested. Returns
    the overlay's ``(west, south, east, north)`` in lat/lon.
    """
    src_arr = np.asarray(arr, dtype=np.float64).copy()
    src_arr[nodata_mask] = _REPROJECT_NODATA
    dst_transform, dst_w, dst_h = _preview_grid(
        src_crs, src_transform, src_arr.shape[1], src_arr.shape[0]
    )
    dst_arr = np.full((dst_h, dst_w), _REPROJECT_NODATA, dtype=np.float64)
    reproject(
        source=src_arr,
        destination=dst_arr,
        src_transform=src_transform,
        src_crs=src_crs,
        dst_transform=dst_transform,
        dst_crs=_DST_CRS,
        src_nodata=_REPROJECT_NODATA,
        dst_nodata=_REPROJECT_NODATA,
        resampling=Resampling.nearest,
    )
    valid = (dst_arr != _REPROJECT_NODATA) & ~np.isnan(dst_arr)
    url = _png_url(dst_arr, valid, cmap_name, vmin, vmax)
    return _attach(
        m, url, _lonlat_bounds(dst_transform, dst_w, dst_h), opacity, interactive
    )


@st.cache_data(show_spinner=False, max_entries=16)
def _file_overlay(
    tif_path: str,
    fingerprint: tuple,
    band: int,
    cmap_name: str,
    vmin: float,
    vmax: float,
    extra_nodata_values: tuple[float, ...],
):
    """``(PNG data URL, lat/lon bounds)`` of one band of ``tif_path``.
    ``fingerprint`` (size, mtime) makes a rewritten file a new cache entry."""
    with rasterio.open(tif_path) as src:
        dst_transform, dst_w, dst_h = _preview_grid(
            src.crs, src.transform, src.width, src.height
        )
        dst_arr = np.full((dst_h, dst_w), _REPROJECT_NODATA, dtype=np.float64)
        reproject(
            source=rasterio.band(src, band),
            destination=dst_arr,
            dst_transform=dst_transform,
            dst_crs=_DST_CRS,
            dst_nodata=_REPROJECT_NODATA,
            resampling=Resampling.nearest,
        )
        file_nodata = src.nodata
    valid = (dst_arr != _REPROJECT_NODATA) & ~np.isnan(dst_arr)
    if file_nodata is not None:
        valid &= dst_arr != file_nodata
    for v in extra_nodata_values:
        valid &= dst_arr != v
    url = _png_url(dst_arr, valid, cmap_name, vmin, vmax)
    return url, _lonlat_bounds(dst_transform, dst_w, dst_h)


def add_mercator_image_overlay_from_file(
    m: folium.Map,
    tif_path: str,
    *,
    band: int = 1,
    cmap_name: str,
    vmin: float,
    vmax: float,
    extra_nodata_values: tuple[float, ...] = (),
    opacity: float,
    interactive: bool = False,
) -> tuple[float, float, float, float]:
    """:func:`add_mercator_image_overlay` for one band of a GeoTIFF. Its
    declared nodata, NaN and any ``extra_nodata_values`` are transparent.

    NDVI inspector uses this with ``extra_nodata_values=(0,)`` because the
    pipeline writes ``0`` as a second, undeclared sentinel at the polygon
    edge that the file's metadata doesn't flag.
    """
    stat = os.stat(tif_path)
    url, bounds = _file_overlay(
        tif_path,
        (stat.st_size, stat.st_mtime_ns),
        band,
        cmap_name,
        float(vmin),
        float(vmax),
        tuple(extra_nodata_values),
    )
    return _attach(m, url, bounds, opacity, interactive)
