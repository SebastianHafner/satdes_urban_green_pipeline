"""End-to-end pipeline: ROI -> DES max-NDVI -> thresholding -> statistics -> change -> report.

This is a single runnable pipeline that wires together ROI handling,
the DES max-NDVI acquisition, and the thresholding methodology into
one multi-year urban green statistics product.
"""
from __future__ import annotations

import logging
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio import windows
from tqdm import tqdm

from urban_green import acquisition, change, report, statistics, stitching, thresholding
from urban_green.config import PipelineConfig
from urban_green.roi import (
    check_region_overlaps,
    load_roi,
    rasterize_geometry,
    rasterize_regions,
    region_geometries,
    roi_geometry,
    tile_roi,
    tiles_to_geodataframe,
    validate_region_field,
)
from urban_green.tile_store import TileStore

logger = logging.getLogger(__name__)


def _boxes_intersect(a, b) -> bool:
    """Whether two (minx, miny, maxx, maxy) boxes overlap with positive area."""
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _iter_tiles(tile_paths: stitching.TilePaths, years, transform, roi_geom, desc: str):
    """Yield (ndvi_stack, roi_mask, window) per tile, one tile (all years) in memory at a time."""
    for year_paths in tqdm(tile_paths.values(), desc=desc, unit="tile"):
        ndvi_stack, window = stitching.read_tile_stack(year_paths, years, transform)
        mask = rasterize_geometry(roi_geom, windows.transform(window, transform), ndvi_stack.shape[1:])
        yield ndvi_stack, mask, window


def _values_by_region(ndvi_stack: np.ndarray, region_raster: np.ndarray):
    """Yield (region index, (T, n) NDVI values) for every region index > 0 in a tile."""
    flat = region_raster.ravel()
    pixels = np.flatnonzero(flat)
    if pixels.size == 0:
        return
    pixels = pixels[np.argsort(flat[pixels], kind="stable")]
    indices, starts = np.unique(flat[pixels], return_index=True)
    values = ndvi_stack.reshape(ndvi_stack.shape[0], -1)[:, pixels]
    yield from zip(indices, np.split(values, starts[1:], axis=1))


def _thresholds_table(region_thresholds, global_threshold, region_counts, n_valid) -> pd.DataFrame:
    """One row per region (or one "all" row without regions): the threshold used and its source."""
    if not region_thresholds:
        region_thresholds = {"all": thresholding.RegionThreshold(global_threshold, "global")}
        region_counts = {"all": (n_valid, None)}
    return pd.DataFrame(
        [
            {
                "region": name,
                "threshold": r.threshold,
                "threshold_source": r.source,
                "fallback_reason": r.fallback_reason,
                "n_valid_pixel_years": int(region_counts[name][0].sum()),
                "global_threshold": global_threshold,
            }
            for name, r in region_thresholds.items()
        ]
    )


def _create_raster(path: Path, out_shape, transform, crs: str, dtype: str, nodata):
    # Pixels outside every tile are never written; GDAL fills them with `nodata`.
    return rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=out_shape[0],
        width=out_shape[1],
        count=1,
        dtype=dtype,
        crs=crs,
        transform=transform,
        nodata=nodata,
    )


def run(config: PipelineConfig) -> Path:
    config.output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading ROI: %s", config.roi_path)
    roi = load_roi(config.roi_path, config.crs)

    # Regions are checked before any acquisition, so a bad region field fails fast.
    local = config.threshold_mode == "local"
    regions = {}
    if config.region_id_field:
        validate_region_field(roi, config.region_id_field, allow_missing_ids=not local)
        regions = region_geometries(roi, config.region_id_field)
        if local:
            check_region_overlaps(regions)
    region_names, region_geoms = list(regions), list(regions.values())

    # Preparing grid
    logger.info("Resolving national grid tiles (tile_size=%d m)", config.tile_size)
    tiles = tile_roi(roi, config.tile_size)
    tiles_to_geodataframe(tiles, config.crs).to_parquet(config.output_dir / "tiles.parquet")

    # Downloading maximum NDVI product from Digital Earth Sweden
    logger.info("Connecting to Digital Earth Sweden (%s)", config.des_endpoint)
    connection = acquisition.connect(config)

    logger.info("Tile store: %s", config.tile_store_dir)
    with TileStore(config.tile_store_dir) as tile_store:
        logger.info("Acquiring annual max-NDVI for %d tiles x %d years", len(tiles), len(config.years))
        acquisition.acquire_all(connection, tiles, config.years, config, tile_store)
        tile_paths = stitching.resolve_tile_paths(tile_store, tiles, config.years)
        rgb_tile_paths = stitching.resolve_rgb_tile_paths(tile_store, tiles, config.years) if config.save_rgb else None

    # Create ROI-wide products from tiles
    transform, out_shape = stitching.tile_grid([paths[config.years[0]] for paths in tile_paths.values()])

    stitched_dir = config.output_dir / "stitched"
    logger.info("Writing per-year VRT mosaics to %s", stitched_dir)
    stitching.write_year_vrts(tile_paths, config.years, transform, out_shape, config.crs, stitched_dir)
    if rgb_tile_paths is not None:
        # RGB tiles get their own working grid, so the mosaic never depends on the NDVI pixel grid.
        logger.info("Writing per-year RGB VRT mosaics to %s", stitched_dir)
        rgb_transform, rgb_shape = stitching.tile_grid([paths[config.years[0]] for paths in rgb_tile_paths.values()])
        stitching.write_year_vrts(
            rgb_tile_paths, config.years, rgb_transform, rgb_shape, config.crs, stitched_dir, prefix="rgb"
        )

    roi_geom = roi_geometry(roi)

    # Pass 1: sample NDVI inside the ROI, for the GMM threshold(s) and the distribution figure.
    # The global sampler is filled in both modes, so the global threshold is the same in both.
    logger.info("Sampling NDVI inside the ROI (%d tiles)", len(tile_paths))
    sampler = thresholding.ValueSampler(config.gmm_sample_size)
    region_sample_size = min(config.gmm_sample_size, thresholding.REGION_GMM_SAMPLE_SIZE)
    region_samplers = [thresholding.ValueSampler(region_sample_size) for _ in region_names] if local else []
    for ndvi_stack, mask, window in _iter_tiles(tile_paths, config.years, transform, roi_geom, "sampling"):
        sampler.add(ndvi_stack[:, mask])
        if local:
            region_raster = rasterize_regions(region_geoms, windows.transform(window, transform), mask.shape)
            for index, values in _values_by_region(ndvi_stack, region_raster):
                region_samplers[index - 1].add(values)

    if config.ndvi_threshold is None:
        logger.info(
            "Thresholding (%s GMM + %d-year majority vote)",
            "per-region" if local else "global",
            config.majority_vote_window,
        )
        global_threshold = thresholding.fit_sampled_threshold(sampler)
        thresholding.check_threshold_range(global_threshold)
        global_source = "global"
    else:
        logger.info(
            "Thresholding (user-defined threshold %.3f + %d-year majority vote)",
            config.ndvi_threshold,
            config.majority_vote_window,
        )
        global_threshold = config.ndvi_threshold
        global_source = "user"

    if local:
        logger.info("Fitting per-region thresholds (%d regions of %s)", len(region_names), config.region_id_field)
        region_thresholds = thresholding.fit_region_thresholds(
            dict(zip(region_names, region_samplers)), global_threshold
        )
        # Index 0 (in the ROI but, through pixel-edge effects, in no region) gets the global threshold.
        # float32, like the NDVI, so a region at the global threshold classifies exactly as in global mode.
        threshold_lut = np.array(
            [global_threshold] + [region_thresholds[name].threshold for name in region_names], dtype=np.float32
        )
    else:
        region_thresholds = {
            name: thresholding.RegionThreshold(float(global_threshold), global_source) for name in region_names
        }

    outputs_dir = config.output_dir / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)

    n_years = len(config.years)
    n_valid = np.zeros(n_years, dtype=np.int64)
    n_green = np.zeros(n_years, dtype=np.int64)
    loss_counts = np.zeros(n_years - 1, dtype=np.int64)
    gain_counts = np.zeros(n_years - 1, dtype=np.int64)
    region_counts = {name: (np.zeros(n_years, dtype=np.int64), np.zeros(n_years, dtype=np.int64)) for name in regions}

    # Pass 2: classify, smooth and derive the change product per tile; write each tile's
    # window of the output rasters and accumulate the statistics as pixel counts.
    logger.info("Classifying, writing rasters and computing statistics per tile")
    with ExitStack() as stack:
        veg_dsts = [
            stack.enter_context(
                _create_raster(outputs_dir / f"vegetation_{year}.tif", out_shape, transform, config.crs, "uint8", 255)
            )
            for year in config.years
        ]
        loss_dst, gain_dst = (
            stack.enter_context(_create_raster(outputs_dir / name, out_shape, transform, config.crs, "uint16", 0))
            for name in ("green_loss_year.tif", "green_gain_year.tif")
        )

        for ndvi_stack, mask, window in _iter_tiles(tile_paths, config.years, transform, roi_geom, "classifying"):
            window_transform = windows.transform(window, transform)
            if local:
                threshold = threshold_lut[rasterize_regions(region_geoms, window_transform, mask.shape)]
            else:
                threshold = global_threshold
            result = thresholding.run_thresholding(
                ndvi_stack, mask, window=config.majority_vote_window, threshold=threshold
            )
            smoothed = result.smoothed_stack
            for i, dst in enumerate(veg_dsts):
                dst.write(np.where(np.isnan(smoothed[i]), 255, smoothed[i]).astype(np.uint8), 1, window=window)

            change_years = change.compute_change_years(smoothed, config.years)
            loss_dst.write(change_years["loss_year"], 1, window=window)
            gain_dst.write(change_years["gain_year"], 1, window=window)

            tile_valid, tile_green = statistics.green_counts(smoothed)
            n_valid += tile_valid
            n_green += tile_green
            loss_counts += statistics.change_counts(change_years["loss_year"], config.years)
            gain_counts += statistics.change_counts(change_years["gain_year"], config.years)

            tile_bounds = windows.bounds(window, transform)
            for name, geom in regions.items():
                if not _boxes_intersect(geom.bounds, tile_bounds):
                    continue
                region_mask = rasterize_geometry(geom, window_transform, mask.shape)
                region_valid, region_green = statistics.green_counts(
                    np.where(region_mask[None, :, :], smoothed, np.nan)
                )
                region_counts[name][0][:] += region_valid
                region_counts[name][1][:] += region_green

    stats = statistics.green_area_stats_from_counts(n_valid, n_green, config.years)
    stats.to_csv(outputs_dir / "green_area_statistics.csv", index=False)

    change_stats = statistics.change_summary_from_counts(loss_counts, gain_counts, config.years)
    change_stats.to_csv(outputs_dir / "change_statistics.csv", index=False)

    thresholds = _thresholds_table(region_thresholds, global_threshold, region_counts, n_valid)
    thresholds.to_csv(outputs_dir / "thresholds.csv", index=False)

    if config.region_id_field:
        logger.info("Writing per-region statistics (region_id_field=%s)", config.region_id_field)
        region_stats = statistics.green_area_stats_by_region_from_counts(region_counts, config.years)
        region_stats = region_stats.merge(thresholds[["region", "threshold", "threshold_source"]], on="region")
        region_stats.to_csv(outputs_dir / "green_area_statistics_by_region.csv", index=False)

    logger.info("Generating report figures")
    figures_dir = config.output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    fitted = [r.threshold for r in region_thresholds.values() if r.source == "fitted"]
    used = [r.threshold for r in region_thresholds.values()]
    report.plot_ndvi_distribution(
        sampler.sample,
        global_threshold,
        figures_dir / "ndvi_distribution.png",
        region_thresholds=fitted if local else None,
        n_regions=len(region_thresholds),
    )
    report.plot_green_area_timeseries(
        stats,
        global_threshold,
        figures_dir / "green_area_timeseries.png",
        threshold_range=(min(used), max(used)) if local else None,
    )

    logger.info("Pipeline complete. Outputs in %s", outputs_dir)
    return outputs_dir
