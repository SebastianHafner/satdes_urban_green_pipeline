"""Animated GIFs of a finished pipeline run, e.g. for presentations.

Reads only a pipeline output directory (no DES access) and writes one GIF per
product to <output_dir>/gifs/:

- ``rgb.gif``        annual median RGB composites (needs a --save-rgb run)
- ``ndvi.gif``       annual max-NDVI
- ``vegetation.gif`` smoothed vegetated/non-vegetated classification, with % cover
- ``change.gif``     cumulative green loss / gain up to each year, with running km² totals

All frames share one extent, one pixel grid and one colour scaling (the RGB
contrast stretch is computed over all years jointly), so the only thing that
changes between frames is the data. Large ROIs are downsampled by an integer
factor so the longest side is at most ``--max-size`` pixels: continuous
products (RGB, NDVI) are block-averaged, while the classification and change
products are shown as the fraction of each block that is vegetated / changed,
so small changes stay visible instead of being dropped by nearest-neighbour
sampling.

    python -m urban_green.gifs --out ./outputs --roi path/to/roi.parquet --title Stockholm
"""
from __future__ import annotations

import argparse
import logging
import math
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from PIL import Image
from rasterio.enums import Resampling
from rasterio.windows import Window, from_bounds

from urban_green.roi import load_roi

logger = logging.getLogger(__name__)

PRODUCTS = ("rgb", "ndvi", "vegetation", "change")
Bounds = Tuple[float, float, float, float]  # (minx, miny, maxx, maxy)

FIG_WIDTH_IN = 8.0
HEADER_IN = 0.6
FOOTER_IN = 0.55
LOSS_COLOR = (0.84, 0.15, 0.16)
GAIN_COLOR = (0.12, 0.55, 0.20)
NDVI_CMAP = LinearSegmentedColormap.from_list(
    "ndvi", ["#8c510a", "#d8b365", "#f6e8c3", "#c7e9c0", "#41ab5d", "#00441b"]
)


# --------------------------------------------------------------------------- reading


def _years(output_dir: Path) -> List[int]:
    return pd.read_csv(output_dir / "outputs" / "green_area_statistics.csv")["year"].astype(int).tolist()


def _snapped_window(src, bounds: Bounds, factor: int) -> Window:
    """Pixel window of `bounds` in `src`, clipped to the raster and trimmed to a multiple of `factor`."""
    win = from_bounds(*bounds, transform=src.transform).round_offsets().round_lengths()
    win = win.intersection(Window(0, 0, src.width, src.height))
    return Window(win.col_off, win.row_off, win.width // factor * factor, win.height // factor * factor)


def _read(path: Path, bounds: Bounds, factor: int, resampling: Resampling, indexes=None) -> Tuple[np.ndarray, Bounds]:
    """Read `bounds` from a raster, downsampled by `factor`; nodata -> NaN (float32)."""
    with rasterio.open(path) as src:
        win = _snapped_window(src, bounds, factor)
        indexes = indexes or list(range(1, src.count + 1))
        out_shape = (len(indexes), int(win.height) // factor, int(win.width) // factor)
        data = src.read(indexes, window=win, out_shape=out_shape, resampling=resampling, masked=True)
        extent = rasterio.windows.bounds(win, src.transform)
    return data.astype(np.float32).filled(np.nan), extent


def _block_mean(array: np.ndarray, factor: int) -> np.ndarray:
    """NaN-aware mean over non-overlapping factor x factor blocks of a 2-D array."""
    h, w = array.shape[0] // factor, array.shape[1] // factor
    blocks = array[: h * factor, : w * factor].reshape(h, factor, w, factor)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN blocks (outside the ROI)
        return np.nanmean(blocks, axis=(1, 3))


def _read_full(path: Path, bounds: Bounds, factor: int) -> np.ndarray:
    """Read `bounds` at full resolution (trimmed to a multiple of `factor`); nodata -> NaN."""
    with rasterio.open(path) as src:
        win = _snapped_window(src, bounds, factor)
        return src.read(1, window=win, masked=True).astype(np.float32).filled(np.nan)


def _rgb_stretch(frames: Sequence[np.ndarray], low: float = 2, high: float = 98) -> Tuple[np.ndarray, np.ndarray]:
    """Per-band percentile stretch over all years jointly, so brightness is comparable between frames."""
    stacked = np.concatenate([f.reshape(3, -1) for f in frames], axis=1)
    lo = np.nanpercentile(stacked, low, axis=1)[:, None, None]
    hi = np.nanpercentile(stacked, high, axis=1)[:, None, None]
    return lo, hi


def _to_display_rgb(rgb: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """(3, H, W) reflectance -> (H, W, 4) RGBA in 0..1; nodata transparent."""
    scaled = np.clip((rgb - lo) / np.maximum(hi - lo, 1e-6), 0, 1)
    alpha = (~np.isnan(rgb).any(axis=0)).astype(np.float32)
    return np.dstack([np.nan_to_num(scaled.transpose(1, 2, 0)), alpha])


# --------------------------------------------------------------------------- rendering


class _FrameRenderer:
    """Draws frames of one fixed layout (title bar, map, footer legend) into RGB images."""

    def __init__(self, extent: Bounds, shape: Tuple[int, int], dpi: int, roi: Optional[gpd.GeoDataFrame]):
        self.extent = extent
        self.dpi = dpi
        self.roi = roi
        height, width = shape
        self.map_h_in = FIG_WIDTH_IN * height / width
        self.fig_h_in = HEADER_IN + self.map_h_in + FOOTER_IN

    def render(self, draw, title: str, subtitle: str = "", legend=None) -> Image.Image:
        fig = Figure(figsize=(FIG_WIDTH_IN, self.fig_h_in), dpi=self.dpi, facecolor="white")
        FigureCanvasAgg(fig)
        ax = fig.add_axes((0, FOOTER_IN / self.fig_h_in, 1, self.map_h_in / self.fig_h_in))
        ax.set_axis_off()
        minx, miny, maxx, maxy = self.extent
        ax.set_xlim(minx, maxx)
        ax.set_ylim(miny, maxy)
        draw(ax, (minx, maxx, miny, maxy))
        if self.roi is not None:
            self.roi.boundary.plot(ax=ax, color="black", linewidth=0.8)
            ax.set_xlim(minx, maxx)
            ax.set_ylim(miny, maxy)
        self._scale_bar(ax)

        top = 1 - (HEADER_IN / 2) / self.fig_h_in
        fig.text(0.02, top, title, fontsize=17, fontweight="bold", va="center", ha="left")
        if subtitle:
            fig.text(0.98, top, subtitle, fontsize=12, va="center", ha="right")
        if legend is not None:
            legend(fig, (FOOTER_IN / 2) / self.fig_h_in)

        fig.canvas.draw()
        image = Image.frombuffer("RGBA", fig.canvas.get_width_height(), fig.canvas.buffer_rgba()).convert("RGB")
        return image

    def _scale_bar(self, ax) -> None:
        minx, miny, maxx, maxy = self.extent
        width_m = maxx - minx
        length_km = max((n for n in (0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50) if n * 1000 <= width_m / 5), default=0.1)
        x0, y0 = minx + 0.03 * width_m, miny + 0.04 * (maxy - miny)
        ax.plot([x0, x0 + length_km * 1000], [y0, y0], color="black", linewidth=4, solid_capstyle="butt")
        ax.plot([x0, x0 + length_km * 1000], [y0, y0], color="white", linewidth=2, solid_capstyle="butt")
        label = f"{length_km:g} km" if length_km >= 1 else f"{length_km * 1000:g} m"
        ax.text(x0 + length_km * 500, y0 + 0.015 * (maxy - miny), label, ha="center", va="bottom", fontsize=10,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.7, pad=1))


def _colorbar_legend(cmap, vmin: float, vmax: float, label: str):
    def legend(fig, y_center):
        cax = fig.add_axes((0.25, y_center - 0.12 * FOOTER_IN / fig.get_figheight(), 0.5,
                            0.25 * FOOTER_IN / fig.get_figheight()))
        gradient = np.linspace(vmin, vmax, 256)[None, :]
        cax.imshow(gradient, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax, extent=(vmin, vmax, 0, 1))
        cax.set_yticks([])
        cax.tick_params(labelsize=9, length=2, pad=1)
        fig.text(0.24, y_center, label, ha="right", va="center", fontsize=10)
    return legend


def _patch_legend(entries: Sequence[Tuple[str, tuple]]):
    def legend(fig, y_center):
        handles = [Patch(facecolor=color, edgecolor="none", label=label) for label, color in entries]
        fig.legend(handles=handles, loc="center", bbox_to_anchor=(0.5, y_center), ncol=len(handles),
                   frameon=False, fontsize=10, handlelength=1.2)
    return legend


# --------------------------------------------------------------------------- products


def _rgb_frames(stitched: Path, years, bounds, factor, renderer, title) -> List[Image.Image]:
    rgbs = [_read(stitched / f"rgb_{y}.vrt", bounds, factor, Resampling.average)[0] for y in years]
    lo, hi = _rgb_stretch(rgbs)
    frames = []
    for year, rgb in zip(years, rgbs):
        display = _to_display_rgb(rgb, lo, hi)
        frames.append(renderer.render(
            lambda ax, ext, d=display: ax.imshow(d, extent=ext, interpolation="nearest"),
            f"{title}{year}", "Sentinel-2 summer median (Jun–Aug)",
        ))
    return frames


def _ndvi_frames(stitched: Path, years, bounds, factor, renderer, title) -> List[Image.Image]:
    frames = []
    for year in years:
        ndvi = _read(stitched / f"maxndvi_{year}.vrt", bounds, factor, Resampling.average)[0][0]
        frames.append(renderer.render(
            lambda ax, ext, d=ndvi: ax.imshow(d, extent=ext, cmap=NDVI_CMAP, vmin=-0.2, vmax=1.0,
                                              interpolation="nearest"),
            f"{title}{year}", "Annual max-NDVI (Jun–Aug)",
            _colorbar_legend(NDVI_CMAP, -0.2, 1.0, "NDVI"),
        ))
    return frames


def _vegetation_frames(outputs: Path, years, bounds, factor, renderer, title) -> List[Image.Image]:
    stats = pd.read_csv(outputs / "green_area_statistics.csv").set_index("year")
    cmap = LinearSegmentedColormap.from_list("veg", ["#e6e1d6", GAIN_COLOR])
    frames = []
    for year in years:
        veg = _block_mean(_read_full(outputs / f"vegetation_{year}.tif", bounds, factor), factor)
        row = stats.loc[year]
        frames.append(renderer.render(
            lambda ax, ext, d=veg: ax.imshow(d, extent=ext, cmap=cmap, vmin=0, vmax=1, interpolation="nearest"),
            f"{title}{year}", f"Green area {row['green_area_km2']:.1f} km² ({row['pct_cover']:.1f} %)",
            _patch_legend([("vegetated", GAIN_COLOR), ("non-vegetated", "#e6e1d6")]) if factor == 1
            else _colorbar_legend(cmap, 0, 1, "vegetated fraction"),
        ))
    return frames


def _change_frames(outputs: Path, stitched: Path, years, bounds, factor, renderer, title) -> List[Image.Image]:
    """Cumulative loss/gain: frame for year y shows every first transition that happened in or before y."""
    loss_year = _read_full(outputs / "green_loss_year.tif", bounds, factor)
    gain_year = _read_full(outputs / "green_gain_year.tif", bounds, factor)
    loss_year, gain_year = np.nan_to_num(loss_year, nan=0), np.nan_to_num(gain_year, nan=0)  # nodata 0 = no change
    inside = ~np.isnan(_read_full(outputs / f"vegetation_{years[0]}.tif", bounds, factor))

    # Context background: greyscale first-year RGB if available, else a light-grey ROI footprint.
    rgb_path = stitched / f"rgb_{years[0]}.vrt"
    if rgb_path.exists():
        rgb = _read(rgb_path, bounds, factor, Resampling.average)[0]
        lo, hi = _rgb_stretch([rgb])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # nodata pixels (all bands NaN)
            grey = np.clip(np.nanmean((rgb - lo) / np.maximum(hi - lo, 1e-6), axis=0), 0, 1)
        background = np.dstack([0.35 + 0.6 * np.nan_to_num(grey, nan=1.0)] * 3)
    else:
        footprint = _block_mean(inside.astype(np.float32), factor)
        background = np.dstack([1 - 0.12 * footprint] * 3)

    cum = pd.read_csv(outputs / "change_statistics.csv").set_index("year")[["loss_km2", "gain_km2"]].cumsum()
    frames = []
    for year in years:
        loss = _block_mean(((loss_year > 0) & (loss_year <= year)).astype(np.float32), factor)
        gain = _block_mean(((gain_year > 0) & (gain_year <= year)).astype(np.float32), factor)

        def draw(ax, ext, loss=loss, gain=gain):
            ax.imshow(background, extent=ext, interpolation="nearest")
            for frac, color in ((gain, GAIN_COLOR), (loss, LOSS_COLOR)):
                # Opacity grows with the changed fraction of each (downsampled) pixel; sqrt keeps small changes visible.
                overlay = np.zeros(frac.shape + (4,), dtype=np.float32)
                overlay[..., :3] = color
                overlay[..., 3] = np.sqrt(np.clip(frac, 0, 1))
                ax.imshow(overlay, extent=ext, interpolation="nearest")

        totals = cum.loc[year] if year in cum.index else pd.Series({"loss_km2": 0.0, "gain_km2": 0.0})
        frames.append(renderer.render(
            draw, f"{title}{years[0]}–{year}",
            f"Cumulative loss {totals['loss_km2']:.2f} km² · gain {totals['gain_km2']:.2f} km²",
            _patch_legend([("green loss", LOSS_COLOR), ("green gain", GAIN_COLOR)]),
        ))
    return frames


# --------------------------------------------------------------------------- GIF writing


def save_gif(frames: Sequence[Image.Image], out_file: Path, duration_ms: int, hold_last: float = 2.5) -> Path:
    """Write frames as a looping GIF using one shared palette (avoids colour flicker between frames)."""
    width, height = frames[0].size
    sheet = Image.new("RGB", (width, height * len(frames)))
    for i, frame in enumerate(frames):
        sheet.paste(frame, (0, i * height))
    palette = sheet.quantize(colors=256, method=Image.Quantize.MEDIANCUT)
    quantized = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    durations = [duration_ms] * (len(frames) - 1) + [int(duration_ms * hold_last)]
    out_file.parent.mkdir(parents=True, exist_ok=True)
    quantized[0].save(out_file, save_all=True, append_images=quantized[1:], duration=durations, loop=0)
    return out_file


def make_gifs(
    output_dir: Path,
    roi_path: Optional[Path] = None,
    products: Sequence[str] = PRODUCTS,
    title: str = "",
    max_size: int = 1000,
    dpi: int = 120,
    duration_ms: int = 900,
    margin_m: float = 500.0,
    save_frames: bool = False,
    crs: str = "EPSG:3006",
) -> Dict[str, Path]:
    """Render the requested products of a pipeline output directory as GIFs in <output_dir>/gifs/."""
    output_dir = Path(output_dir)
    outputs, stitched = output_dir / "outputs", output_dir / "stitched"
    years = _years(output_dir)

    with rasterio.open(stitched / f"maxndvi_{years[0]}.vrt") as src:
        grid_bounds, res = src.bounds, src.res[0]
    roi = load_roi(roi_path, crs) if roi_path else None
    if roi is not None:
        minx, miny, maxx, maxy = roi.total_bounds
        bounds = (max(minx - margin_m, grid_bounds.left), max(miny - margin_m, grid_bounds.bottom),
                  min(maxx + margin_m, grid_bounds.right), min(maxy + margin_m, grid_bounds.top))
    else:
        bounds = tuple(grid_bounds)

    factor = max(1, math.ceil(max(bounds[2] - bounds[0], bounds[3] - bounds[1]) / res / max_size))
    _, extent = _read(stitched / f"maxndvi_{years[0]}.vrt", bounds, factor, Resampling.average)
    shape = (round((extent[3] - extent[1]) / (res * factor)), round((extent[2] - extent[0]) / (res * factor)))
    renderer = _FrameRenderer(extent, shape, dpi, roi)
    prefix = f"{title} " if title else ""
    logger.info("GIF extent %s, %d years, downsampling factor %d -> %s px", extent, len(years), factor, shape)

    builders = {
        "rgb": lambda: _rgb_frames(stitched, years, extent, factor, renderer, prefix),
        "ndvi": lambda: _ndvi_frames(stitched, years, extent, factor, renderer, prefix),
        "vegetation": lambda: _vegetation_frames(outputs, years, extent, factor, renderer, prefix),
        "change": lambda: _change_frames(outputs, stitched, years, extent, factor, renderer, prefix),
    }
    gif_dir = output_dir / "gifs"
    written = {}
    for product in products:
        if product == "rgb" and not (stitched / f"rgb_{years[0]}.vrt").exists():
            logger.warning("Skipping rgb.gif: no stitched/rgb_<year>.vrt (run the pipeline with --save-rgb).")
            continue
        logger.info("Rendering %s.gif", product)
        frames = builders[product]()
        written[product] = save_gif(frames, gif_dir / f"{product}.gif", duration_ms)
        if save_frames:
            for year, frame in zip(years, frames):
                (gif_dir / product).mkdir(parents=True, exist_ok=True)
                frame.save(gif_dir / product / f"{product}_{year}.png")
    return written


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Animated GIFs of a finished urban green pipeline run")
    parser.add_argument("--out", required=True, help="Pipeline output directory (the --out of the pipeline run)")
    parser.add_argument("--roi", default=None, help="ROI file: crops to it and draws its outline (recommended)")
    parser.add_argument("--products", nargs="+", choices=PRODUCTS, default=list(PRODUCTS), help="GIFs to render")
    parser.add_argument("--title", default="", help="Title prefix shown before the year, e.g. 'Stockholm'")
    parser.add_argument("--max-size", type=int, default=1000, help="Max map size in pixels (longest side)")
    parser.add_argument("--dpi", type=int, default=120, help="Frame resolution (frame width = 8 in x dpi)")
    parser.add_argument("--duration", type=int, default=900, help="Milliseconds per frame (last frame held longer)")
    parser.add_argument("--save-frames", action="store_true", help="Also save every frame as PNG (for slides)")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    written = make_gifs(Path(args.out), args.roi, args.products, args.title, args.max_size, args.dpi,
                        args.duration, save_frames=args.save_frames)
    for product, path in written.items():
        print(f"{product}: {path}")


if __name__ == "__main__":
    main()
