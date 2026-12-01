"""Scene-level metadata lookups against the Digital Earth Sweden STAC catalogue.

The pipeline converts Sentinel-2 L2A digital numbers to reflectance as
``(DN - 1000) / 10000``. The -1000 offset is only correct for products from
processing baseline 04.00 onwards (ESA introduced BOA_ADD_OFFSET in January
2022, and the reprocessed archive, baseline 05.00, carries it too). DES still
serves a handful of pre-2022 products from older baselines (e.g. N0208, N0213,
N0214) alongside their N0500 reprocessed duplicates. Those have no offset, so
subtracting 1000 pushes dark (e.g. vegetation red) pixels to <= 0 -- a single
such scene drives max-NDVI to 1.0 over whole tiles.

DES also holds ~5000 products with baseline N99.99 (Sen2Cor runs made in
November 2022, sensing dates 2018-03 to 2019-04, often with no N0500
duplicate). Comparing raw DN against same-orbit N0500 acquisitions five days
before and after showed they lack the offset too (about -950 DN), so they are
treated like pre-04.00 products.

openEO cannot filter on the processing baseline (it is only encoded in the
``des:converted_from`` product name), so the acquisition dates of old-baseline
products are looked up here and excluded from the openEO temporal extent.
"""
from __future__ import annotations

import datetime as dt
import json
import re
import urllib.parse
import urllib.request
from typing import Iterable, List, Optional

from pyproj import Transformer
from shapely.geometry.base import BaseGeometry

STAC_ITEMS_URL = "https://explorer.digitalearth.se/stac/collections/s2_msi_l2a/items"
FIRST_OFFSET_BASELINE = 400  # processing baseline 04.00
NO_OFFSET_BASELINES = {9999}  # N99.99: Sen2Cor-processed in DES, verified without offset
_BASELINE = re.compile(r"_N(\d{4})_")
_USER_AGENT = "satdes-urban-green-pipeline"


def processing_baseline(product_name: str) -> Optional[int]:
    """Processing baseline encoded in a SAFE product name, e.g. ..._N0214_... -> 214; None if absent."""
    match = _BASELINE.search(product_name)
    return int(match.group(1)) if match else None


def has_offset(product_name: str) -> bool:
    """Whether a product's DN carry the +1000 BOA offset; unknown baselines are assumed to (current default)."""
    baseline = processing_baseline(product_name)
    if baseline is None:
        return True
    return baseline >= FIRST_OFFSET_BASELINE and baseline not in NO_OFFSET_BASELINES


def _stac_items(bbox_wgs84, start: str, end: str, timeout: int = 120) -> Iterable[dict]:
    query = urllib.parse.urlencode(
        {"bbox": ",".join(f"{v:.6f}" for v in bbox_wgs84), "datetime": f"{start}T00:00:00Z/{end}T00:00:00Z",
         "limit": 500}
    )
    url: Optional[str] = f"{STAC_ITEMS_URL}?{query}"
    while url:
        request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
        with urllib.request.urlopen(request, timeout=timeout) as response:
            page = json.load(response)
        yield from page.get("features", [])
        url = next((link["href"] for link in page.get("links", []) if link.get("rel") == "next"), None)


def no_offset_dates(geom: BaseGeometry, crs: str, start: str, end: str) -> List[dt.date]:
    """Acquisition dates in [start, end) of products over `geom` without the +1000 DN offset
    (baseline < 04.00, or N99.99)."""
    to_wgs84 = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    bbox = to_wgs84.transform_bounds(*geom.bounds)
    dates = set()
    for item in _stac_items(bbox, start, end):
        props = item.get("properties", {})
        if not has_offset(props.get("des:converted_from", "")):
            dates.add(dt.date.fromisoformat((props.get("start_datetime") or props["datetime"])[:10]))
    return sorted(dates)


def usable_dates(geom: BaseGeometry, crs: str, start: str, end: str, cloud_cover_threshold: int) -> List[dt.date]:
    """Acquisition dates in [start, end) with at least one product over `geom` that carries the
    DN offset and passes the same cloud-cover filter as the openEO load (cloud cover < threshold)."""
    to_wgs84 = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    bbox = to_wgs84.transform_bounds(*geom.bounds)
    dates = set()
    for item in _stac_items(bbox, start, end):
        props = item.get("properties", {})
        cloud = props.get("eo:cloud_cover")
        if has_offset(props.get("des:converted_from", "")) and (cloud is None or cloud < cloud_cover_threshold):
            dates.add(dt.date.fromisoformat((props.get("start_datetime") or props["datetime"])[:10]))
    return sorted(dates)


def split_excluding(start: str, end: str, exclude: Iterable[dt.date]) -> List[List[str]]:
    """Split the half-open interval [start, end) into sub-intervals that skip the given whole days."""
    intervals, cursor = [], dt.date.fromisoformat(start)
    stop = dt.date.fromisoformat(end)
    for day in sorted(set(exclude)):
        if not cursor <= day < stop:
            continue
        if cursor < day:
            intervals.append([cursor.isoformat(), day.isoformat()])
        cursor = day + dt.timedelta(days=1)
    if cursor < stop:
        intervals.append([cursor.isoformat(), stop.isoformat()])
    return intervals
