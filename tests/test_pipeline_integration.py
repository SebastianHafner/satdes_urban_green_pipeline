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
    by_region = pd.read_csv(outputs_dir / "green_area_statistics_by_region.csv")
    assert (by_region["threshold"] == threshold).all()
    assert (by_region["threshold_source"] == "user").all()
    pd.testing.assert_frame_equal(
        by_region.drop(columns=["threshold", "threshold_source"]),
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


# --- Global vs local thresholds ---------------------------------------------------------

# Left half (x < 100 m) of a 20x20 px ROI is region "a", right half region "b". Each is bimodal,
# but "b" is shifted up: the GMM cut is about 0.3 in "a" and 0.5 in "b" (and about 0.4 pooled).
REGION_MODES = {"a": (0.1, 0.5), "b": (0.3, 0.7)}


def _fake_acquire_bimodal_tiles(connection, tiles, years, config, tile_store) -> None:
    for tile in tiles:
        rng = np.random.default_rng(tile.row * 100 + tile.col)
        minx, _, _, maxy = tile.bounds
        low, high = REGION_MODES["a" if minx < 100 else "b"]
        for year in years:
            ndvi_path, obs_path = tile_store.paths(tile.row, tile.col, year)
            obs_path.parent.mkdir(parents=True, exist_ok=True)
            vegetated = rng.random((TILE_PX, TILE_PX)) < 0.5
            ndvi = np.where(vegetated, high, low) + rng.normal(0, 0.03, (TILE_PX, TILE_PX))
            with rasterio.open(
                ndvi_path, "w", driver="GTiff", height=TILE_PX, width=TILE_PX, count=1, dtype="float16",
                crs="EPSG:3006", transform=rasterio.transform.from_origin(minx, maxy, GRID_SIZE, GRID_SIZE),
                nodata=np.nan,
            ) as dst:
                dst.write(ndvi.astype(np.float16), 1)
            obs_path.write_bytes(b"x")
            tile_store.register(tile.row, tile.col, year, config.crs, config.cloud_threshold, ndvi_path, obs_path)


def _two_region_roi(tmp_path, names=("a", "b"), field="name") -> Path:
    roi_path = tmp_path / "roi_regions.gpkg"
    gpd.GeoDataFrame(
        {field: list(names), "geometry": [box(0, 0, 100, 200), box(100, 0, 200, 200)]}, crs="EPSG:3006"
    ).to_file(roi_path, driver="GPKG")
    return roi_path


def _run_regions(tmp_path, monkeypatch, out_name, **kwargs) -> Path:
    monkeypatch.setattr(acquisition, "connect", lambda config: None)
    monkeypatch.setattr(acquisition, "acquire_all", _fake_acquire_bimodal_tiles)
    monkeypatch.setattr(thresholding, "MIN_REGION_PIXELS", 100)  # 200 px x 5 years per region
    if "roi_path" not in kwargs:
        kwargs["roi_path"] = _two_region_roi(tmp_path)
    config = PipelineConfig(
        years=YEARS, output_dir=tmp_path / out_name, tile_store_dir=tmp_path / "tile_store", tile_size=100, **kwargs
    )
    return run(config)


def _read_stack(output_dir: Path, prefix: str) -> np.ndarray:
    stack = []
    for year in YEARS:
        name = f"stitched/maxndvi_{year}.vrt" if prefix == "maxndvi" else f"outputs/vegetation_{year}.tif"
        with rasterio.open(output_dir / name) as src:
            stack.append(src.read(1))
    return np.stack(stack)


def test_local_thresholds_are_fitted_and_applied_per_region(tmp_path, monkeypatch):
    outputs_dir = _run_regions(tmp_path, monkeypatch, "local", region_id_field="name", threshold_mode="local")

    thresholds = pd.read_csv(outputs_dir / "thresholds.csv").set_index("region")
    assert list(thresholds["threshold_source"]) == ["fitted", "fitted"]
    assert 0.25 < thresholds.loc["a", "threshold"] < 0.35
    assert 0.45 < thresholds.loc["b", "threshold"] < 0.55
    assert (thresholds["n_valid_pixel_years"] == 200 * len(YEARS)).all()

    # Whole-array reference: each half classified with its own threshold.
    ndvi = _read_stack(outputs_dir.parent, "maxndvi").astype(np.float32)
    per_pixel = np.where(
        np.arange(20)[None, :] < 10, np.float32(thresholds.loc["a", "threshold"]), np.float32(thresholds.loc["b", "threshold"])
    ).repeat(20, axis=0)
    expected = thresholding.run_thresholding(ndvi, np.ones((20, 20), bool), window=3, threshold=per_pixel).smoothed_stack
    np.testing.assert_array_equal(_read_stack(outputs_dir.parent, "vegetation"), expected.astype(np.uint8))

    by_region = pd.read_csv(outputs_dir / "green_area_statistics_by_region.csv")
    assert set(by_region.columns) >= {"region", "year", "green_area_km2", "threshold", "threshold_source"}
    for name in ("a", "b"):
        assert (by_region.loc[by_region["region"] == name, "threshold"] == thresholds.loc[name, "threshold"]).all()


def test_global_and_local_outputs_share_schema(tmp_path, monkeypatch):
    global_dir = _run_regions(tmp_path, monkeypatch, "global", region_id_field="name")
    local_dir = _run_regions(tmp_path, monkeypatch, "local", region_id_field="name", threshold_mode="local")
    for name in ("thresholds.csv", "green_area_statistics_by_region.csv", "green_area_statistics.csv"):
        g, l = pd.read_csv(global_dir / name), pd.read_csv(local_dir / name)
        assert list(g.columns) == list(l.columns)
        assert list(g["region" if "region" in g else "year"]) == list(l["region" if "region" in l else "year"])
    g = pd.read_csv(global_dir / "thresholds.csv")
    assert (g["threshold_source"] == "global").all()
    assert (g["threshold"] == g["global_threshold"]).all()
    # The global threshold is fitted the same way in both modes.
    assert g["global_threshold"].iloc[0] == pd.read_csv(local_dir / "thresholds.csv")["global_threshold"].iloc[0]


def test_local_mode_with_one_region_equals_global_mode(tmp_path, monkeypatch):
    roi_path = _two_region_roi(tmp_path, names=("all", "all"))
    global_dir = _run_regions(tmp_path, monkeypatch, "global", roi_path=roi_path)
    local_dir = _run_regions(tmp_path, monkeypatch, "local", roi_path=roi_path, region_id_field="name", threshold_mode="local")

    local_thresholds = pd.read_csv(local_dir / "thresholds.csv")
    assert list(local_thresholds["threshold_source"]) == ["fitted"]
    assert local_thresholds["threshold"].iloc[0] == pytest.approx(local_thresholds["global_threshold"].iloc[0], abs=1e-6)
    np.testing.assert_array_equal(_read_stack(global_dir.parent, "vegetation"), _read_stack(local_dir.parent, "vegetation"))
    for name in ("green_area_statistics.csv", "change_statistics.csv"):
        pd.testing.assert_frame_equal(pd.read_csv(global_dir / name), pd.read_csv(local_dir / name))


def test_small_region_falls_back_to_global_threshold(tmp_path, monkeypatch):
    monkeypatch.setattr(thresholding, "MIN_REGION_PIXELS", 10_000)
    # _run_regions would lower it again; set up the run by hand.
    monkeypatch.setattr(acquisition, "connect", lambda config: None)
    monkeypatch.setattr(acquisition, "acquire_all", _fake_acquire_bimodal_tiles)
    outputs_dir = run(PipelineConfig(
        roi_path=_two_region_roi(tmp_path), years=YEARS, output_dir=tmp_path / "out",
        tile_store_dir=tmp_path / "tile_store", tile_size=100, region_id_field="name", threshold_mode="local",
    ))
    thresholds = pd.read_csv(outputs_dir / "thresholds.csv")
    assert (thresholds["threshold_source"] == "fallback_global").all()
    assert (thresholds["threshold"] == thresholds["global_threshold"]).all()
    assert thresholds["fallback_reason"].str.contains("valid pixel-years").all()


def test_local_mode_rejects_missing_region_ids(tmp_path, monkeypatch):
    roi_path = tmp_path / "roi_null.gpkg"
    gpd.GeoDataFrame(
        {"name": ["a", None], "geometry": [box(0, 0, 100, 200), box(100, 0, 200, 200)]}, crs="EPSG:3006"
    ).to_file(roi_path, driver="GPKG")
    monkeypatch.setattr(acquisition, "acquire_all", lambda *a, **k: pytest.fail("must fail before acquisition"))
    with pytest.raises(ValueError, match="no value in region_id_field"):
        run(PipelineConfig(roi_path=roi_path, years=YEARS, output_dir=tmp_path / "out", region_id_field="name",
                           threshold_mode="local"))


def test_local_mode_rejects_overlapping_regions(tmp_path, monkeypatch):
    roi_path = tmp_path / "roi_overlap.gpkg"
    gpd.GeoDataFrame(
        {"name": ["a", "b"], "geometry": [box(0, 0, 120, 200), box(100, 0, 200, 200)]}, crs="EPSG:3006"
    ).to_file(roi_path, driver="GPKG")
    monkeypatch.setattr(acquisition, "acquire_all", lambda *a, **k: pytest.fail("must fail before acquisition"))
    with pytest.raises(ValueError, match="overlap"):
        run(PipelineConfig(roi_path=roi_path, years=YEARS, output_dir=tmp_path / "out", region_id_field="name",
                           threshold_mode="local"))


def test_unknown_region_id_field_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(acquisition, "acquire_all", lambda *a, **k: pytest.fail("must fail before acquisition"))
    with pytest.raises(ValueError, match="not a column"):
        run(PipelineConfig(roi_path=_two_region_roi(tmp_path), years=YEARS, output_dir=tmp_path / "out",
                           region_id_field="nope"))


def test_config_local_mode_requires_region_id_field(tmp_path):
    with pytest.raises(ValueError, match="needs region_id_field"):
        PipelineConfig(roi_path=tmp_path / "roi.gpkg", years=YEARS, output_dir=tmp_path, threshold_mode="local")


def test_config_local_mode_rejects_user_threshold(tmp_path):
    with pytest.raises(ValueError, match="cannot be combined with ndvi_threshold"):
        PipelineConfig(roi_path=tmp_path / "roi.gpkg", years=YEARS, output_dir=tmp_path, threshold_mode="local",
                       region_id_field="name", ndvi_threshold=0.5)


def test_config_rejects_unknown_threshold_mode(tmp_path):
    with pytest.raises(ValueError, match="threshold_mode must be one of"):
        PipelineConfig(roi_path=tmp_path / "roi.gpkg", years=YEARS, output_dir=tmp_path, threshold_mode="regional")
