"""GIF rendering on a synthetic pipeline run (acquisition mocked, as in test_pipeline_integration)."""
from __future__ import annotations

import numpy as np
from PIL import Image

from urban_green import acquisition, gifs
from urban_green.config import PipelineConfig
from urban_green.pipeline import run

from test_pipeline_integration import (  # noqa: E402  (tests dir is on sys.path under pytest's rootdir)
    YEARS,
    _fake_acquire_tile_year,
    _fake_acquire_tile_year_rgb,
    _two_tile_roi,
)


def _run(tmp_path, monkeypatch, save_rgb: bool) -> PipelineConfig:
    monkeypatch.setattr(acquisition, "connect", lambda config: None)
    monkeypatch.setattr(acquisition, "acquire_tile_year", _fake_acquire_tile_year)
    monkeypatch.setattr(acquisition, "acquire_tile_year_rgb", _fake_acquire_tile_year_rgb)
    config = PipelineConfig(
        roi_path=_two_tile_roi(tmp_path), years=YEARS, output_dir=tmp_path / "out",
        tile_store_dir=tmp_path / "tile_store", tile_size=100, ndvi_threshold=0.45, save_rgb=save_rgb,
    )
    run(config)
    return config


def test_make_gifs_writes_one_frame_per_year(tmp_path, monkeypatch):
    config = _run(tmp_path, monkeypatch, save_rgb=True)

    written = gifs.make_gifs(config.output_dir, roi_path=config.roi_path, title="Test", save_frames=True)

    assert set(written) == set(gifs.PRODUCTS)
    sizes = set()
    for product, path in written.items():
        with Image.open(path) as gif:
            assert gif.n_frames == len(YEARS)
            assert gif.info["loop"] == 0
            sizes.add(gif.size)
        assert len(list((path.parent / product).glob("*.png"))) == len(YEARS)
    assert len(sizes) == 1  # every product shares one frame layout


def test_make_gifs_skips_rgb_without_save_rgb(tmp_path, monkeypatch):
    config = _run(tmp_path, monkeypatch, save_rgb=False)
    written = gifs.make_gifs(config.output_dir)
    assert set(written) == {"ndvi", "vegetation", "change"}


def test_block_mean_ignores_nodata_and_keeps_small_changes():
    a = np.array([[1, 0, np.nan, np.nan], [0, 0, np.nan, np.nan]], dtype=np.float32)
    out = gifs._block_mean(a, 2)
    assert out[0, 0] == 0.25  # one changed pixel in a 2x2 block survives as a 25 % fraction
    assert np.isnan(out[0, 1])


def test_rgb_stretch_is_shared_across_years():
    dark = np.full((3, 4, 4), 0.05, dtype=np.float32)
    bright = np.full((3, 4, 4), 0.25, dtype=np.float32)
    lo, hi = gifs._rgb_stretch([dark, bright])
    shown = [gifs._to_display_rgb(x, lo, hi)[..., 0].mean() for x in (dark, bright)]
    assert shown[0] < shown[1]  # a darker year stays darker instead of being re-stretched per frame
