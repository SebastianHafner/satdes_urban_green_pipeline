"""Per-tile, per-year annual max-NDVI acquisition from Digital Earth Sweden.

The max-NDVI band is written as native float16, and observation count as a
separate uint16 file. With --save-rgb, a cloud-masked median red/green/blue
composite of the same summer window is acquired per tile/year as well, in a
separate openEO job, and written as a 3-band uint16 GeoTIFF.

Sentinel-2 products from processing baselines before 04.00 lack the +1000 DN
offset the reflectance conversion assumes; their acquisition days are looked
up in the DES STAC catalogue (maxndvi.scenes) and left out. DES cannot drop
days inside one process graph, so a tile/year with such days is acquired as
one job per remaining date interval and the composites are combined here:
max-NDVI and observation counts exactly (max of maxima, sum of counts), the
RGB median approximately (observation-count-weighted mean of the interval
medians). Tile/years without such days -- every year from 2022 on -- are
still a single job.

Tiles are resolved against the Landmateriet grid and cached in a shared
tile store, so a tile already acquired by a previous run  is reused instead
of being re-downloaded.
"""
from __future__ import annotations

import datetime as dt
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence

import numpy as np
import openeo
import rasterio
from tqdm import tqdm

from urban_green.config import PipelineConfig
from urban_green.grid import Tile
from urban_green.maxndvi import composite, helpers, scenes, sentinel2
from urban_green.maxndvi.helpers import get_end_date, get_start_date
from urban_green.tile_store import TileStore

logger = logging.getLogger(__name__)

# RGB reflectance (0.0-1.0) is stored as uint16 scaled by this factor; 0 is nodata.
RGB_SCALE = 10_000
RGB_NODATA = 0


@dataclass
class Composite:
    """One interval's composite: `values` (bands, H, W) float32 with NaN nodata, plus georeferencing."""

    values: np.ndarray
    transform: object
    crs: object


def connect(config: PipelineConfig):
    connection = openeo.connect(config.des_endpoint)
    connection.authenticate_basic(username=config.des_username, password=config.des_password)
    return connection


def _write_single_band(array: np.ndarray, transform, crs, out_file: Path, dtype: str, nodata) -> None:
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        out_file,
        "w",
        driver="GTiff",
        height=array.shape[0],
        width=array.shape[1],
        count=1,
        dtype=dtype,
        crs=crs,
        transform=transform,
        nodata=nodata,
    ) as dst:
        dst.write(array, 1)


def excluded_dates(tile: Tile, year: int, config: PipelineConfig) -> List[dt.date]:
    """Days in the tile's summer window with products lacking the DN offset (left out of acquisition)."""
    start, end = get_start_date(year), get_end_date(year)
    dates = scenes.no_offset_dates(tile.geometry, config.crs, start, end)
    if not dates:
        return dates
    logger.info("Tile %s %d: excluding days with products lacking the DN offset %s", tile.name, year, [d.isoformat() for d in dates])

    # Excluding days splits the window into one openEO job per interval. DES fails a job whose
    # interval holds no scene (e.g. the single day between two excluded days, without an
    # overpass), so intervals without a usable product are excluded entirely.
    usable = scenes.usable_dates(tile.geometry, config.crs, start, end, config.cloud_threshold)
    empty_days = []
    for lo, hi in scenes.split_excluding(start, end, dates):
        lo, hi = dt.date.fromisoformat(lo), dt.date.fromisoformat(hi)
        if not any(lo <= d < hi for d in usable):
            empty_days += [lo + dt.timedelta(days=i) for i in range((hi - lo).days)]
    if empty_days:
        logger.info("Tile %s %d: also excluding intervals without usable scenes (%d days)", tile.name, year, len(empty_days))
    return sorted(set(dates) | set(empty_days))


def _run_composite(datacube, config: PipelineConfig) -> Composite:
    image = helpers.extract_image(helpers.run_job(datacube, single_image=True))
    return Composite(image.values, image.rio.transform(), image.rio.crs or config.crs)


def _check_same_grid(parts: Sequence[Composite]) -> None:
    first = parts[0]
    for part in parts[1:]:
        if part.values.shape != first.values.shape or not np.allclose(
            tuple(part.transform), tuple(first.transform), atol=1e-6
        ):
            raise ValueError(
                "DES returned different pixel grids for date intervals of the same tile/year: "
                f"{first.values.shape} {first.transform} vs {part.values.shape} {part.transform}."
            )


def combine_ndvi(parts: Sequence[Composite]) -> Composite:
    """Combine per-interval (max_ndvi, valid_obs_count) composites: max of maxima, sum of counts."""
    _check_same_grid(parts)
    stack = np.stack([p.values for p in parts])  # (intervals, 2, H, W)
    with np.errstate(invalid="ignore"):
        all_nan = np.isnan(stack[:, 0]).all(axis=0)
        max_ndvi = np.where(all_nan, np.nan, np.nanmax(np.where(np.isnan(stack[:, 0]), -np.inf, stack[:, 0]), axis=0))
    obs = np.nansum(stack[:, 1], axis=0)
    return Composite(np.stack([max_ndvi, obs]).astype(np.float32), parts[0].transform, parts[0].crs)


def combine_rgb(parts: Sequence[Composite]) -> Composite:
    """Combine per-interval (r, g, b median, valid_obs_count) composites into one (r, g, b) composite.

    The exact median over all intervals is not recoverable from interval medians; the
    observation-count-weighted mean of the interval medians is used instead.
    """
    _check_same_grid(parts)
    if len(parts) == 1:
        return Composite(parts[0].values[:3], parts[0].transform, parts[0].crs)
    stack = np.stack([p.values for p in parts])  # (intervals, 4, H, W)
    weights = np.nan_to_num(stack[:, 3], nan=0.0)[:, None]  # (intervals, 1, H, W)
    weights = np.where(np.isnan(stack[:, :3]), 0.0, weights)
    total = weights.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        rgb = np.where(total > 0, (np.nan_to_num(stack[:, :3]) * weights).sum(axis=0) / total, np.nan)
    return Composite(rgb.astype(np.float32), parts[0].transform, parts[0].crs)


def acquire_tile_year(
    connection,
    tile: Tile,
    year: int,
    config: PipelineConfig,
    ndvi_out: Path,
    obs_out: Path,
    exclude_dates: Sequence[dt.date] = (),
) -> None:
    """Compute the annual max-NDVI + observation count for one tile/year and write it to disk."""
    parts = []
    for interval in sentinel2.summer_intervals(year, exclude_dates):
        ndvi_cube, _ = sentinel2.load_ndvi_cube(connection, tile.geometry, config.crs, interval, config.cloud_threshold)
        scl_cube = sentinel2.load_scl_cube(connection, tile.geometry, config.crs, interval, config.cloud_threshold)
        ndvi_masked_cube = sentinel2.cloud_masking(ndvi_cube, scl_cube)

        valid_obs_count = ndvi_masked_cube.reduce_dimension(dimension="t", reducer="count")
        max_ndvi = composite.max_composite_server(ndvi_masked_cube)

        # Band order fixed by this merge: index 0 = max_ndvi, index 1 = valid_obs_count.
        max_ndvi = max_ndvi.add_dimension(name="bands", label="max_ndvi", type="bands")
        valid_obs_count = valid_obs_count.add_dimension(name="bands", label="valid_obs_count", type="bands")
        parts.append(_run_composite(max_ndvi.merge_cubes(valid_obs_count), config))

    result = combine_ndvi(parts)
    ndvi_arr = result.values[0].astype(np.float16)
    obs_arr = np.nan_to_num(result.values[1], nan=0).astype(np.uint16)

    _write_single_band(ndvi_arr, result.transform, result.crs, ndvi_out, "float16", np.nan)
    _write_single_band(obs_arr, result.transform, result.crs, obs_out, "uint16", 0)


def reflectance_to_uint16(values: np.ndarray) -> np.ndarray:
    """Scale (bands, H, W) reflectance to uint16; NaN -> nodata 0, valid pixels clipped to >= 1."""
    valid = ~np.isnan(values)
    scaled = np.clip(np.round(np.nan_to_num(values, nan=0.0) * RGB_SCALE), 1, RGB_SCALE)
    return np.where(valid, scaled, RGB_NODATA).astype(np.uint16)


def write_rgb(array: np.ndarray, transform, crs, out_file: Path) -> None:
    """Write a (3, H, W) uint16 array as an RGB GeoTIFF (band order red, green, blue)."""
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        out_file,
        "w",
        driver="GTiff",
        height=array.shape[1],
        width=array.shape[2],
        count=3,
        dtype="uint16",
        crs=crs,
        transform=transform,
        nodata=RGB_NODATA,
        photometric="RGB",
        compress="deflate",
    ) as dst:
        dst.write(array)
        dst.descriptions = ("red (B04)", "green (B03)", "blue (B02)")
        dst.update_tags(scale_factor=str(1 / RGB_SCALE), composite="median, Jun-Aug, SCL cloud-masked")


def acquire_tile_year_rgb(
    connection, tile: Tile, year: int, config: PipelineConfig, rgb_out: Path, exclude_dates: Sequence[dt.date] = ()
) -> None:
    """Compute the annual median RGB composite for one tile/year and write it to disk."""
    parts = []
    for interval in sentinel2.summer_intervals(year, exclude_dates):
        rgb_cube = sentinel2.load_rgb_cube(connection, tile.geometry, config.crs, interval, config.cloud_threshold)
        median = rgb_cube.reduce_dimension(dimension="t", reducer="median")  # bands b04, b03, b02
        count = rgb_cube.band("b04").reduce_dimension(dimension="t", reducer="count")
        count = count.add_dimension(name="bands", label="valid_obs_count", type="bands")
        part = _run_composite(median.merge_cubes(count), config)  # (4, H, W): r, g, b, count
        if part.values.shape[0] != 4:
            raise RuntimeError(f"Expected a 4-band (r, g, b, count) composite, got shape {part.values.shape}.")
        parts.append(part)
    result = combine_rgb(parts)
    write_rgb(reflectance_to_uint16(result.values), result.transform, result.crs, rgb_out)


def acquire_all(connection, tiles: List[Tile], years, config: PipelineConfig, tile_store: TileStore) -> None:
    for year in years:
        for tile in tqdm(tiles, desc=f"acquiring {year}"):
            # Cached tiles (from this or a previous run) are reused unless --force-reacquire.
            need_ndvi = config.force_reacquire or not tile_store.is_available(tile.row, tile.col, year)
            need_rgb = config.save_rgb and (
                config.force_reacquire or not tile_store.is_rgb_available(tile.row, tile.col, year)
            )
            if not (need_ndvi or need_rgb):
                continue
            exclude = excluded_dates(tile, year, config)

            if need_ndvi:
                ndvi_out, obs_out = tile_store.paths(tile.row, tile.col, year)
                acquire_tile_year(connection, tile, year, config, ndvi_out, obs_out, exclude)
                tile_store.register(tile.row, tile.col, year, config.crs, config.cloud_threshold, ndvi_out, obs_out)

            if need_rgb:
                rgb_out = tile_store.rgb_path(tile.row, tile.col, year)
                acquire_tile_year_rgb(connection, tile, year, config, rgb_out, exclude)
                tile_store.register_rgb(tile.row, tile.col, year, config.crs, config.cloud_threshold, rgb_out)
