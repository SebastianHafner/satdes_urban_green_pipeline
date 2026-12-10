"""Figures showing the NDVI distribution (incl. threshold) and urban green statistics."""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde


def plot_ndvi_distribution(
    values: np.ndarray,
    threshold: float,
    out_file: Path,
    region_thresholds: Optional[Sequence[float]] = None,
    n_regions: Optional[int] = None,
) -> Path:
    """NDVI KDE with the global threshold; with local thresholds also a rug of the regions' own
    fitted thresholds (`region_thresholds`; regions that fell back to the global one are not drawn)."""
    fig, ax = plt.subplots(figsize=(7, 5))
    kde = gaussian_kde(values)
    x = np.linspace(-0.5, 1, 500)
    ax.plot(x, kde(x), color="forestgreen", label="KDE")
    label = "Threshold" if region_thresholds is None else "Global threshold"
    ax.axvline(threshold, color="red", linestyle="--", label=label)
    ax.fill_between(x, kde(x), where=(x >= threshold), color="forestgreen", alpha=0.3, label="Green area")
    if region_thresholds is not None:
        n_fitted = len(region_thresholds)
        n_total = n_fitted if n_regions is None else n_regions
        ax.plot(
            region_thresholds,
            np.zeros(n_fitted),
            "|",
            color="darkorange",
            markersize=12,
            markeredgewidth=1.5,
            label=f"Regional thresholds ({n_fitted} of {n_total} fitted; rest use the global one)",
        )
    ax.set_xlabel("NDVI")
    ax.set_ylabel("Density")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_file, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_file


def plot_green_area_timeseries(
    stats: pd.DataFrame, threshold: float, out_file: Path, threshold_range: Optional[Tuple[float, float]] = None
) -> Path:
    """Green area and its change per year, with the global threshold and, with local thresholds,
    the range of the thresholds the regions were classified with (`threshold_range`)."""
    years = stats["year"].tolist()
    areas_km2 = stats["green_area_km2"].tolist()
    change_values = stats["change_km2"].tolist()

    fig, (ax1, ax_bar) = plt.subplots(2, 1, figsize=(10, 8), sharex=True, gridspec_kw={"height_ratios": [2, 1]})

    ax1.plot(years, areas_km2, marker="o", color="forestgreen", linewidth=2, markersize=8)
    ax1.fill_between(years, areas_km2, color="forestgreen", alpha=0.2)
    ax1.set_ylabel("Green area (km²)", color="forestgreen")
    ax1.tick_params(axis="y", labelcolor="forestgreen")

    ax2 = ax1.twinx()
    label = "Threshold" if threshold_range is None else "Global threshold"
    ax2.axhline(threshold, color="red", linewidth=1.8, linestyle="--", label=label)
    if threshold_range is not None:
        ax2.axhspan(*threshold_range, color="red", alpha=0.1, label="Range of regional thresholds")
        ax2.legend(loc="lower right")
    ax2.set_ylabel("Threshold (NDVI)", color="red")
    ax2.set_ylim(0, 1)
    ax2.tick_params(axis="y", labelcolor="red")

    colors = ["forestgreen" if c >= 0 else "tomato" for c in change_values]
    ax_bar.bar(years, change_values, color=colors, edgecolor="white", width=0.6)
    ax_bar.axhline(0, color="black", linewidth=0.8)
    ax_bar.set_ylabel("Change in green area (km²)")
    ax_bar.set_xlabel("Year")

    plt.xticks(years)
    fig.tight_layout()
    fig.savefig(out_file, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_file
