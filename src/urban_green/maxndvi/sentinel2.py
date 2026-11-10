"""
These are the openEO functions to download and process Sentinel-2 imagery from Digital Earth Sweden.
"""
from __future__ import annotations

import datetime as dt
from typing import List, Sequence, Tuple

from shapely.geometry.base import BaseGeometry

from urban_green.maxndvi.helpers import get_bbox, get_end_date, get_start_date
from urban_green.maxndvi.scenes import split_excluding

# L2A digital numbers carry a +1000 offset (processing baseline >= 04.00): DN <= 1000 is
# reflectance <= 0, i.e. no valid surface measurement (also DN 0 = nodata outside the swath).
DN_OFFSET = 1_000
DN_SCALE = 10_000
RGB_BANDS = ("b04", "b03", "b02")  # red, green, blue -- also the band order of the composite

# A [start, end) date interval as ISO strings, e.g. ["2020-06-01", "2020-08-04"].
Interval = List[str]


def summer_intervals(year: int, exclude_dates: Sequence[dt.date] = ()) -> List[Interval]:
    """The summer window of `year`, split into intervals that skip `exclude_dates` (whole days).

    DES cannot drop individual time labels inside one process graph (merge_cubes along t
    fails and filter_labels on t is evaluated incorrectly), so callers run one openEO job
    per interval and combine the per-interval composites client-side.
    """
    intervals = split_excluding(get_start_date(year), get_end_date(year), exclude_dates)
    if not intervals:
        raise ValueError(f"No acquisition days left for {year} after excluding {list(exclude_dates)}.")
    return intervals


def _load_collection(conn, geom: BaseGeometry, crs: str, interval: Interval, cloud_cover_threshold: int, bands):
    return conn.load_collection(
        "s2_msi_l2a",
        spatial_extent=get_bbox(geom, crs),
        temporal_extent=list(interval),
        bands=list(bands),
        properties={"eo:cloud_cover": lambda val: val < cloud_cover_threshold},
    )


def load_s2_cube(
    conn,
    geom: BaseGeometry,
    crs: str,
    interval: Interval,
    cloud_cover_threshold: int,
    bands: Tuple[str, ...] = ("b04", "b08"),
):
    """Surface reflectance (0.0-1.0) of `bands`. Assumes the +1000 DN offset, so `interval`
    must not contain products from older baselines (see scenes.no_offset_dates)."""
    s2_cube = _load_collection(conn, geom, crs, interval, cloud_cover_threshold, bands)
    # Harmonization and scaling: https://clearsky.vision/knowledge/sentinel2-scaling-harmonization
    # Mask (rather than clip to 0) values at or below the offset: clipping them to 0 turned
    # nodata and non-physical values into valid "black" observations and NDVI = 1.0.
    s2_cube = s2_cube.mask(s2_cube <= DN_OFFSET)
    s2_cube = s2_cube.subtract(DN_OFFSET)  # undo the +1000 DN offset
    s2_cube = s2_cube.apply(lambda band: band.clip(min=0, max=DN_SCALE))
    s2_cube = s2_cube.divide(DN_SCALE)  # scale to 0.0-1.0 reflectance
    return s2_cube


def load_ndvi_cube(conn, geom: BaseGeometry, crs: str, interval: Interval, cloud_cover_threshold: int) -> Tuple:
    s2_cube = load_s2_cube(conn, geom, crs, interval, cloud_cover_threshold)
    ndvi_cube = s2_cube.ndvi(nir="b08", red="b04")
    return ndvi_cube, s2_cube


def load_rgb_cube(conn, geom: BaseGeometry, crs: str, interval: Interval, cloud_cover_threshold: int):
    """Cloud-masked red/green/blue reflectance time series (0.0-1.0), same scenes and mask as the NDVI."""
    rgb_cube = load_s2_cube(conn, geom, crs, interval, cloud_cover_threshold, bands=RGB_BANDS)
    scl_cube = load_scl_cube(conn, geom, crs, interval, cloud_cover_threshold)
    return cloud_masking(rgb_cube, scl_cube)


def load_scl_cube(conn, geom: BaseGeometry, crs: str, interval: Interval, cloud_cover_threshold: int):
    return _load_collection(conn, geom, crs, interval, cloud_cover_threshold, ["scl"])


def cloud_masking(data_cube, scl_cube, mask_perpetual_snow: bool = False):
    scl_band = scl_cube.band("scl").resample_cube_spatial(data_cube)

    cloud_mask = (scl_band == 8) | (scl_band == 9) | (scl_band == 10)
    snow_mask = scl_band == 11

    if not mask_perpetual_snow:
        snow_mask_cloud_free = snow_mask.mask(cloud_mask)
        perpetual_snow = snow_mask_cloud_free.reduce_dimension(dimension="t", reducer="all")
        not_perpetual_snow = perpetual_snow == 0
        snow_mask = snow_mask.merge_cubes(not_perpetual_snow, overlap_resolver="and")

    mask = (cloud_mask == 1) | (snow_mask == 1)
    return data_cube.mask(mask)
