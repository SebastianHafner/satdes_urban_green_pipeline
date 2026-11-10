"""End-to-end test of pipeline.run() with the DES acquisition step mocked out.

Exercises ROI tiling, tile-by-tile processing, the tile-grid-derived working grid,
thresholding, the change product, statistics, and report generation
together - everything except the actual network call to Digital Earth
Sweden.
"""
from __future__ import annotations

import io
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
from shapely.geometry import box

from urban_green import acquisition, thresholding
from urban_green.config import PipelineConfig
from urban_green.pipeline import run

YEARS = [2018, 2019, 2020, 2021, 2022]
GRID_SIZE = 10
SIZE = 10  # 10x10 pixel ROI -> 100m x 100m


def _write_synthetic_tile(out_file: Path, year_index: int) -> None:
    """A 10x10 NDVI tile with a fixed pattern that exercises every code path:
    rows 0-3 always vegetated, rows 4-6 always non-vegetated, row 7 gains
    vegetation at year_index 2, row 8 loses it at year_index 2, row 9 is
    outside all classes (kept non-vegetated) as a control.
    """
    high, low = 0.8, 0.1
    ndvi = np.full((SIZE, SIZE), low, dtype=np.float32)
    ndvi[0:4, :] = high
    ndvi[7, :] = high if year_index >= 2 else low  # gain at index 2
    ndvi[8, :] = low if year_index >= 2 else high  # loss at index 2

    transform = rasterio.transform.from_origin(0, SIZE * GRID_SIZE, GRID_SIZE, GRID_SIZE)
    with rasterio.open(
        out_file, "w", driver="GTiff", height=SIZE, width=SIZE, count=1,
        dtype="float16", crs="EPSG:3006", transform=transform, nodata=np.nan,
    ) as dst:
        dst.write(ndvi.astype(np.float16), 1)


def _fake_acquire_all(connection, tiles, years, config, tile_store) -> None:
    tile = tiles[0]
    for i, year in enumerate(years):
        ndvi_path, obs_path = tile_store.paths(tile.row, tile.col, year)
        obs_path.parent.mkdir(parents=True, exist_ok=True)
        _write_synthetic_tile(ndvi_path, i)
        obs_path.write_bytes(b"x")  # obs band is unused downstream; presence is all TileStore checks
        tile_store.register(tile.row, tile.col, year, config.crs, config.cloud_threshold, ndvi_path, obs_path)


def test_pipeline_run_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(acquisition, "connect", lambda config: None)
    monkeypatch.setattr(acquisition, "acquire_all", _fake_acquire_all)

    roi_path = tmp_path / "roi.gpkg"
    gdf = gpd.GeoDataFrame(
        {"geometry": [box(0, 0, SIZE * GRID_SIZE, SIZE * GRID_SIZE)]}, crs="EPSG:3006"
    )
    gdf.to_file(roi_path, driver="GPKG")

    config = PipelineConfig(
        roi_path=roi_path,
        years=YEARS,
        output_dir=tmp_path / "out",
        tile_store_dir=tmp_path / "tile_store",
        tile_size=1000,
        majority_vote_window=3,
    )

    outputs_dir = run(config)
    assert outputs_dir == config.output_dir / "outputs"

    # Per-year vegetation classification rasters
    for year in YEARS:
        veg_file = outputs_dir / f"vegetation_{year}.tif"
        assert veg_file.exists()

    # Statistics table: always-vegetated rows should keep ~constant area,
    # and the transition years should show the majority-vote-smoothed effect.
    stats = pd.read_csv(outputs_dir / "green_area_statistics.csv")
    assert list(stats["year"]) == YEARS
    assert (stats["pct_cover"] > 0).all()

    # Change product: gain/loss rasters must exist and encode the expected years.
    with rasterio.open(outputs_dir / "green_gain_year.tif") as src:
        gain = src.read(1)
    with rasterio.open(outputs_dir / "green_loss_year.tif") as src:
        loss = src.read(1)

    # Row 7 (0-indexed from top) gained vegetation at year index 2 -> 2020.
    # Row 8 lost vegetation at year index 2 -> 2020.
    # (rasterio row 0 = top = northernmost = our synthetic row 0)
    assert 2020 in np.unique(gain)
    assert 2020 in np.unique(loss)
    assert (gain[0:4, :] == 0).all()  # always-vegetated rows never "gain"
    assert (loss[4:7, :] == 0).all()  # always-non-vegetated rows never "lose"

    change_stats = pd.read_csv(outputs_dir / "change_statistics.csv")
    row_2020 = change_stats[change_stats["year"] == 2020].iloc[0]
    assert row_2020["loss_km2"] > 0
    assert row_2020["gain_km2"] > 0

    figures_dir = config.output_dir / "figures"
    assert (figures_dir / "ndvi_distribution.png").exists()
    assert (figures_dir / "green_area_timeseries.png").exists()


def test_pipeline_run_with_user_threshold(tmp_path, monkeypatch):
    monkeypatch.setattr(acquisition, "connect", lambda config: None)
    monkeypatch.setattr(acquisition, "acquire_all", _fake_acquire_all)

    def fail(*args, **kwargs):
        raise AssertionError("automatic threshold detection should not run")

    monkeypatch.setattr(thresholding, "fit_sampled_threshold", fail)

    roi_path = tmp_path / "roi.gpkg"
    gpd.GeoDataFrame({"geometry": [box(0, 0, SIZE * GRID_SIZE, SIZE * GRID_SIZE)]}, crs="EPSG:3006").to_file(
        roi_path, driver="GPKG"
    )

    # Every synthetic NDVI value (0.1 / 0.8) lies below 0.9, so nothing should be classified as vegetated.
    config = PipelineConfig(
        roi_path=roi_path,
        years=YEARS,
        output_dir=tmp_path / "out",
        tile_store_dir=tmp_path / "tile_store",
        tile_size=1000,
        ndvi_threshold=0.9,
    )

    outputs_dir = run(config)
    stats = pd.read_csv(outputs_dir / "green_area_statistics.csv")
    assert (stats["pct_cover"] == 0).all()


def test_config_rejects_out_of_bounds_ndvi_threshold(tmp_path):
    with pytest.raises(ValueError, match="ndvi_threshold"):
        PipelineConfig(roi_path=tmp_path / "roi.gpkg", years=YEARS, output_dir=tmp_path, ndvi_threshold=1.5)


def test_config_rejects_too_small_gmm_sample_size(tmp_path):
    with pytest.raises(ValueError, match="gmm_sample_size"):
        PipelineConfig(roi_path=tmp_path / "roi.gpkg", years=YEARS, output_dir=tmp_path, gmm_sample_size=1)


TILE_PX = 10  # tile_size=100 m at 10 m pixels


def _fake_acquire_random_tiles(connection, tiles, years, config, tile_store) -> None:
    """Random NDVI per tile and year, each raster exactly covering its tile's bounds."""
    for tile in tiles:
        rng = np.random.default_rng(tile.row * 100 + tile.col)
        for year in years:
            ndvi_path, obs_path = tile_store.paths(tile.row, tile.col, year)
            obs_path.parent.mkdir(parents=True, exist_ok=True)
            minx, _, _, maxy = tile.bounds
            ndvi = rng.uniform(0.0, 0.9, size=(TILE_PX, TILE_PX)).astype(np.float16)
            ndvi[0, 0] = np.nan  # some nodata
            with rasterio.open(
                ndvi_path, "w", driver="GTiff", height=TILE_PX, width=TILE_PX, count=1, dtype="float16",
                crs="EPSG:3006", transform=rasterio.transform.from_origin(minx, maxy, GRID_SIZE, GRID_SIZE),
                nodata=np.nan,
            ) as dst:
                dst.write(ndvi, 1)
            obs_path.write_bytes(b"x")
            tile_store.register(tile.row, tile.col, year, config.crs, config.cloud_threshold, ndvi_path, obs_path)


def test_tile_by_tile_run_matches_whole_array_computation(tmp_path, monkeypatch):
    """Processing tile by tile must give exactly the rasters and statistics of the
    whole-array functions applied to the full mosaic, including an empty grid cell."""
    from urban_green import change, statistics
    from urban_green.roi import load_roi, rasterize_roi_mask, region_masks

    monkeypatch.setattr(acquisition, "connect", lambda config: None)
    monkeypatch.setattr(acquisition, "acquire_all", _fake_acquire_random_tiles)

    # L-shaped ROI over tiles (row, col) = (0, 0), (0, 1), (1, 0); tile (1, 1) stays empty.
    # Region "b" spans two tiles and only partly covers them.
    roi_path = tmp_path / "roi.gpkg"
    gpd.GeoDataFrame(
        {"name": ["a", "b"], "geometry": [box(5, 5, 95, 195), box(95, 15, 185, 85)]}, crs="EPSG:3006"
    ).to_file(roi_path, driver="GPKG")

    threshold = 0.45
    config = PipelineConfig(
        roi_path=roi_path, years=YEARS, output_dir=tmp_path / "out", tile_store_dir=tmp_path / "tile_store",
        tile_size=100, ndvi_threshold=threshold, region_id_field="name",
    )
    outputs_dir = run(config)

    # Whole-array reference on the full 20x20 mosaic (VRT), as the pipeline used to compute it.
    stack = []
    for year in YEARS:
        with rasterio.open(config.output_dir / "stitched" / f"maxndvi_{year}.vrt") as src:
            stack.append(src.read(1).astype(np.float32))
            transform, shape = src.transform, src.shape
    stack = np.stack(stack)
    assert shape == (20, 20)
    assert np.isnan(stack[:, :TILE_PX, TILE_PX:]).all()  # empty tile (1, 1) is the top-right cell

    roi = load_roi(roi_path, config.crs)
    mask = rasterize_roi_mask(roi, transform, shape)
    expected = thresholding.run_thresholding(stack, mask, window=3, threshold=threshold).smoothed_stack
    expected_change = change.compute_change_years(expected, YEARS)

    for i, year in enumerate(YEARS):
        with rasterio.open(outputs_dir / f"vegetation_{year}.tif") as src:
            np.testing.assert_array_equal(src.read(1), np.where(np.isnan(expected[i]), 255, expected[i]).astype(np.uint8))
    for name, key in (("green_loss_year.tif", "loss_year"), ("green_gain_year.tif", "gain_year")):
        with rasterio.open(outputs_dir / name) as src:
            np.testing.assert_array_equal(src.read(1), expected_change[key])

    pd.testing.assert_frame_equal(
        pd.read_csv(outputs_dir / "green_area_statistics.csv"),
        pd.read_csv(io.StringIO(statistics.green_area_stats(expected, YEARS).to_csv(index=False))),
    )
    pd.testing.assert_frame_equal(
        pd.read_csv(outputs_dir / "change_statistics.csv"),
        pd.read_csv(io.StringIO(
            statistics.change_summary(expected_change["loss_year"], expected_change["gain_year"], YEARS).to_csv(index=False)
        )),
    )
    masks = region_masks(roi, transform, shape, "name")
    pd.testing.assert_frame_equal(
        pd.read_csv(outputs_dir / "green_area_statistics_by_region.csv"),
        pd.read_csv(io.StringIO(
            statistics.green_area_stats_by_region(expected, YEARS, masks).to_csv(index=False)
        )),
    )


def _fake_acquire_tile_year(connection, tile, year, config, ndvi_out, obs_out, exclude_dates=()) -> None:
    minx, _, _, maxy = tile.bounds
    rng = np.random.default_rng(tile.row * 100 + tile.col + year)
    ndvi_out.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        ndvi_out, "w", driver="GTiff", height=TILE_PX, width=TILE_PX, count=1, dtype="float16",
        crs="EPSG:3006", transform=rasterio.transform.from_origin(minx, maxy, GRID_SIZE, GRID_SIZE), nodata=np.nan,
    ) as dst:
        dst.write(rng.uniform(0.0, 0.9, size=(TILE_PX, TILE_PX)).astype(np.float16), 1)
    obs_out.write_bytes(b"x")


def _fake_rgb_value(tile, year) -> np.ndarray:
    return np.array([tile.row + 1, tile.col + 1, year % 100], dtype=np.float32) / 100


def _fake_acquire_tile_year_rgb(connection, tile, year, config, rgb_out, exclude_dates=()) -> None:
    """Constant per-tile/year reflectance per band, so the mosaic placement can be checked exactly."""
    minx, _, _, maxy = tile.bounds
    reflectance = np.broadcast_to(_fake_rgb_value(tile, year)[:, None, None], (3, TILE_PX, TILE_PX)).copy()
    reflectance[:, 0, 0] = np.nan  # some nodata
    acquisition.write_rgb(
        acquisition.reflectance_to_uint16(reflectance),
        rasterio.transform.from_origin(minx, maxy, GRID_SIZE, GRID_SIZE),
        "EPSG:3006",
        rgb_out,
    )


def _two_tile_roi(tmp_path) -> Path:
    roi_path = tmp_path / "roi.gpkg"
    gpd.GeoDataFrame({"geometry": [box(5, 5, 195, 95)]}, crs="EPSG:3006").to_file(roi_path, driver="GPKG")
    return roi_path


def test_save_rgb_writes_rgb_mosaics_and_reuses_cache(tmp_path, monkeypatch):
    from urban_green.grid import Tile

    monkeypatch.setattr(acquisition, "connect", lambda config: None)
    monkeypatch.setattr(acquisition, "acquire_tile_year", _fake_acquire_tile_year)
    rgb_calls = []

    def recording_rgb(*args):
        rgb_calls.append(args[1:3])
        _fake_acquire_tile_year_rgb(*args)

    monkeypatch.setattr(acquisition, "acquire_tile_year_rgb", recording_rgb)

    config = PipelineConfig(
        roi_path=_two_tile_roi(tmp_path), years=YEARS, output_dir=tmp_path / "out",
        tile_store_dir=tmp_path / "tile_store", tile_size=100, ndvi_threshold=0.45, save_rgb=True,
    )
    run(config)
    assert len(rgb_calls) == 2 * len(YEARS)  # tiles (0, 0) and (0, 1)

    stitched = config.output_dir / "stitched"
    for year in YEARS:
        with rasterio.open(stitched / f"rgb_{year}.vrt") as src:
            assert src.count == 3
            assert src.dtypes == ("uint16",) * 3
            assert src.nodata == acquisition.RGB_NODATA
            assert [ci.name for ci in src.colorinterp] == ["red", "green", "blue"]
            assert src.shape == (TILE_PX, 2 * TILE_PX)
            assert src.bounds == (0, 0, 200, 100)
            rgb = src.read()
        for col, tile in enumerate([Tile(0, 0, (0, 0, 100, 100)), Tile(0, 1, (100, 0, 200, 100))]):
            block = rgb[:, :, col * TILE_PX:(col + 1) * TILE_PX]
            expected = np.round(_fake_rgb_value(tile, year) * acquisition.RGB_SCALE).astype(np.uint16)
            assert (block[:, 0, 0] == acquisition.RGB_NODATA).all()
            np.testing.assert_array_equal(block[:, 1:, 1:], np.broadcast_to(expected[:, None, None], (3, 9, 9)))

    # A second run against the same tile store reuses the cached RGB tiles.
    rgb_calls.clear()
    run(config)
    assert rgb_calls == []


def test_rgb_not_acquired_without_save_rgb(tmp_path, monkeypatch):
    monkeypatch.setattr(acquisition, "connect", lambda config: None)
    monkeypatch.setattr(acquisition, "acquire_tile_year", _fake_acquire_tile_year)

    def fail(*args, **kwargs):
        raise AssertionError("RGB should not be acquired without save_rgb")

    monkeypatch.setattr(acquisition, "acquire_tile_year_rgb", fail)

    config = PipelineConfig(
        roi_path=_two_tile_roi(tmp_path), years=YEARS, output_dir=tmp_path / "out",
        tile_store_dir=tmp_path / "tile_store", tile_size=100, ndvi_threshold=0.45,
    )
    run(config)
    assert not list((config.output_dir / "stitched").glob("rgb_*.vrt"))


def test_reflectance_to_uint16_scales_clips_and_masks_nodata():
    values = np.array([[[np.nan, 0.0, 0.12345, 1.5]]], dtype=np.float32)
    np.testing.assert_array_equal(acquisition.reflectance_to_uint16(values), [[[0, 1, 1234, 10_000]]])
