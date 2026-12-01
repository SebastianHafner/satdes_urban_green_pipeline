"""Offline tests of the DN-offset handling: scene lookup, interval splitting, per-interval combining."""
from __future__ import annotations

import datetime as dt

import numpy as np
import pytest
import shapely.geometry

from urban_green import acquisition
from urban_green.acquisition import Composite
from urban_green.config import PipelineConfig
from urban_green.grid import Tile
from urban_green.maxndvi import scenes, sentinel2

TRANSFORM = (10.0, 0.0, 0.0, 0.0, -10.0, 20.0)


def test_processing_baseline_parsed_from_product_name():
    assert scenes.processing_baseline("S2B_MSIL2A_20200804T101559_N0214_R065_T34VCL_20200804T134431.SAFE") == 214
    assert scenes.processing_baseline("S2B_MSIL2A_20200804T101559_N0500_R065_T34VCL_20230520T184851.SAFE") == 500
    assert scenes.processing_baseline("no baseline here") is None


def test_has_offset_by_baseline():
    assert scenes.has_offset("S2A_MSIL2A_20220628T101031_N0400_R022_T34VCL_x.SAFE")
    assert scenes.has_offset("S2A_MSIL2A_20200628T101031_N0500_R022_T34VCL_x.SAFE")
    assert not scenes.has_offset("S2A_MSIL2A_20200628T101031_N0214_R022_T34VCL_x.SAFE")
    assert not scenes.has_offset("S2B_MSIL2A_20180808T103019_N9999_R108_T33VWD_20221101T211637.SAFE")


def test_no_offset_dates_keeps_only_products_without_offset(monkeypatch):
    items = [
        {"properties": {"des:converted_from": "S2B_MSIL2A_20200804T101559_N0214_R065_T34VCL_x.SAFE",
                        "start_datetime": "2020-08-04T10:15:59.024000Z"}},
        {"properties": {"des:converted_from": "S2B_MSIL2A_20200804T101559_N0500_R065_T34VCL_x.SAFE",
                        "start_datetime": "2020-08-04T10:15:59.024000Z"}},
        {"properties": {"des:converted_from": "S2A_MSIL2A_20200610T101031_N0500_R022_T34VCL_x.SAFE",
                        "start_datetime": "2020-06-10T10:10:31.024000Z"}},
        {"properties": {"des:converted_from": "S2A_MSIL2A_20200628T101031_N0400_R022_T34VCL_x.SAFE",
                        "start_datetime": "2020-06-28T10:10:31.024000Z"}},
        {"properties": {"des:converted_from": "S2B_MSIL2A_20200808T103019_N9999_R108_T33VWD_x.SAFE",
                        "start_datetime": "2020-08-08T10:30:19.024000Z"}},
    ]
    seen = {}

    def fake_items(bbox, start, end):
        seen["bbox"] = bbox
        return items

    monkeypatch.undo()  # drop the conftest stub: exercise the real lookup
    monkeypatch.setattr(scenes, "_stac_items", fake_items)
    geom = shapely.geometry.box(674_000, 6_576_000, 675_000, 6_577_000)  # Stockholm, EPSG:3006
    assert scenes.no_offset_dates(geom, "EPSG:3006", "2020-06-01", "2020-09-01") == [
        dt.date(2020, 8, 4),
        dt.date(2020, 8, 8),
    ]
    minx, miny, maxx, maxy = seen["bbox"]
    assert 17.9 < minx < maxx < 18.2 and 59.2 < miny < maxy < 59.4  # queried in lon/lat


def test_split_excluding_skips_whole_days_and_empty_intervals():
    days = [dt.date(2020, 6, 1), dt.date(2020, 8, 4), dt.date(2020, 8, 5), dt.date(2021, 1, 1)]
    assert scenes.split_excluding("2020-06-01", "2020-09-01", days) == [
        ["2020-06-02", "2020-08-04"],
        ["2020-08-06", "2020-09-01"],
    ]
    assert scenes.split_excluding("2020-06-01", "2020-09-01", []) == [["2020-06-01", "2020-09-01"]]


def test_summer_intervals_rejects_fully_excluded_window():
    every_day = [dt.date(2020, 6, 1) + dt.timedelta(days=i) for i in range(92)]
    with pytest.raises(ValueError, match="No acquisition days"):
        sentinel2.summer_intervals(2020, every_day)


def _composite(*bands) -> Composite:
    return Composite(np.array(bands, dtype=np.float32), TRANSFORM, "EPSG:3006")


def test_combine_ndvi_takes_max_and_sums_counts():
    nan = np.nan
    a = _composite([[0.2, nan, nan]], [[3, 0, 0]])
    b = _composite([[0.5, 0.4, nan]], [[2, 1, 0]])
    result = acquisition.combine_ndvi([a, b])
    np.testing.assert_allclose(result.values[0], [[0.5, 0.4, nan]])
    np.testing.assert_array_equal(result.values[1], [[5, 1, 0]])


def test_combine_rgb_weights_interval_medians_by_observation_count():
    nan = np.nan
    a = _composite([[0.1, nan]], [[0.2, nan]], [[0.3, nan]], [[3, 0]])
    b = _composite([[0.5, 0.4]], [[0.6, 0.4]], [[0.7, 0.4]], [[1, 2]])
    result = acquisition.combine_rgb([a, b])
    np.testing.assert_allclose(result.values[:, 0, 0], [0.2, 0.3, 0.4])  # (3*a + 1*b) / 4
    np.testing.assert_allclose(result.values[:, 0, 1], [0.4, 0.4, 0.4])  # only b observed
    assert result.values.shape == (3, 1, 2)


def test_combine_rejects_mismatching_grids():
    a = _composite([[0.1, 0.2]], [[1, 1]])
    b = Composite(a.values, (10.0, 0.0, 10.0, 0.0, -10.0, 20.0), "EPSG:3006")
    with pytest.raises(ValueError, match="different pixel grids"):
        acquisition.combine_ndvi([a, b])


def test_acquire_all_passes_excluded_dates_to_ndvi_and_rgb(tmp_path, monkeypatch):
    from urban_green.tile_store import TileStore

    monkeypatch.setattr(scenes, "no_offset_dates", lambda geom, crs, start, end: [dt.date(2020, 8, 4)])
    calls = []

    def fake_ndvi(connection, tile, year, config, ndvi_out, obs_out, exclude_dates=()):
        calls.append(("ndvi", tuple(exclude_dates)))
        for path in (ndvi_out, obs_out):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"x")

    def fake_rgb(connection, tile, year, config, rgb_out, exclude_dates=()):
        calls.append(("rgb", tuple(exclude_dates)))
        rgb_out.write_bytes(b"x")

    monkeypatch.setattr(acquisition, "acquire_tile_year", fake_ndvi)
    monkeypatch.setattr(acquisition, "acquire_tile_year_rgb", fake_rgb)
    config = PipelineConfig(roi_path="x", years=[2020, 2021], output_dir=tmp_path, save_rgb=True)
    with TileStore(tmp_path / "store") as store:
        acquisition.acquire_all(None, [Tile(0, 0, (0, 0, 100, 100))], [2020], config, store)
        assert calls == [("ndvi", (dt.date(2020, 8, 4),)), ("rgb", (dt.date(2020, 8, 4),))]
        calls.clear()
        acquisition.acquire_all(None, [Tile(0, 0, (0, 0, 100, 100))], [2020], config, store)
        assert calls == []  # cached, and the STAC lookup is skipped too


def test_excluded_dates_drops_intervals_without_usable_scenes(monkeypatch):
    # 2018-08-07 lies between two excluded days and has no overpass: DES would fail that job.
    no_offset = [dt.date(2018, 8, d) for d in (1, 6, 8, 31)]
    monkeypatch.setattr(scenes, "no_offset_dates", lambda geom, crs, start, end: no_offset)
    usable = [dt.date(2018, 7, 1), dt.date(2018, 8, 3), dt.date(2018, 8, 9)]
    monkeypatch.setattr(scenes, "usable_dates", lambda geom, crs, start, end, cloud: usable)
    config = PipelineConfig(roi_path="x", years=[2018, 2019], output_dir="x")
    exclude = acquisition.excluded_dates(Tile(0, 0, (0, 0, 100, 100)), 2018, config)
    assert dt.date(2018, 8, 7) in exclude
    assert dt.date(2018, 9, 1) not in exclude  # outside the window
    assert sentinel2.summer_intervals(2018, exclude) == [
        ["2018-06-01", "2018-08-01"], ["2018-08-02", "2018-08-06"], ["2018-08-09", "2018-08-31"]
    ]
