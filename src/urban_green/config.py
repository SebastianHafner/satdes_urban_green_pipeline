from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from urban_green.thresholding import GMM_SAMPLE_SIZE_DEFAULT

THRESHOLD_MODES = ("global", "local")

DES_ENDPOINT_DEFAULT = "https://openeo.digitalearth.se"
# Placeholder test credentials from satdes_maxndvi, used only as a fallback so the
# demonstrator still runs out of the box. Set DES_USERNAME / DES_PASSWORD for real access.
DES_USERNAME_DEFAULT = "testuser"
DES_PASSWORD_DEFAULT = "secretpassword"


@dataclass
class PipelineConfig:
    """Configuration for a single multi-year urban green statistics pipeline run."""

    roi_path: Path
    years: List[int]
    output_dir: Path

    # Shared, cross-run cache of per-tile annual max-NDVI acquisitions (see
    # urban_green.tile_store). Project-local by default so it's easy to find
    # and inspect; point multiple runs/ROIs at the same directory to reuse
    # tiles between them.
    tile_store_dir: Path = Path("./tile_store")
    force_reacquire: bool = False  # bypass the tile store cache and re-download every tile
    # Also acquire an annual cloud-masked median RGB composite per tile/year (one extra DES
    # job each) and write per-year RGB mosaics (stitched/rgb_<year>.vrt).
    save_rgb: bool = False

    tile_size: int = 10_000  # meters, per-tile DES request size
    cloud_threshold: int = 70  # max eo:cloud_cover percentage per Sentinel-2 scene
    crs: str = "EPSG:3006"  # SWEREF99 TM
    majority_vote_window: int = 3  # years, for temporal smoothing of the vegetation classification
    # User-defined NDVI threshold for vegetated/non-vegetated classification. When set, the
    # automatic global-GMM threshold detection is skipped.
    ndvi_threshold: Optional[float] = None
    # Maximum number of pixels the automatic GMM threshold is fitted on; larger ROIs are
    # randomly subsampled to this size. Ignored when ndvi_threshold is set.
    gmm_sample_size: int = GMM_SAMPLE_SIZE_DEFAULT

    # Optional column in the ROI file used to name/group sub-regions (e.g. municipality name).
    # When set, statistics are also reported per region (features sharing an id form one region).
    region_id_field: Optional[str] = None
    # "global": one automatic GMM threshold for the whole ROI. "local": one GMM threshold per
    # region of region_id_field (per polygon if the field is a unique key, per group otherwise);
    # regions whose fit isn't sound fall back to the global threshold.
    threshold_mode: str = "global"

    des_endpoint: str = DES_ENDPOINT_DEFAULT

    @property
    def des_username(self) -> str:
        return os.environ.get("DES_USERNAME", DES_USERNAME_DEFAULT)

    @property
    def des_password(self) -> str:
        return os.environ.get("DES_PASSWORD", DES_PASSWORD_DEFAULT)

    def __post_init__(self) -> None:
        self.roi_path = Path(self.roi_path)
        self.output_dir = Path(self.output_dir)
        self.tile_store_dir = Path(self.tile_store_dir)
        self.years = sorted(self.years)
        if len(self.years) < 2:
            raise ValueError("At least two years are required to compute year-on-year statistics.")
        if self.ndvi_threshold is not None and not -1.0 <= self.ndvi_threshold <= 1.0:
            raise ValueError(f"ndvi_threshold must be within [-1, 1], got {self.ndvi_threshold}.")
        if self.threshold_mode not in THRESHOLD_MODES:
            raise ValueError(f"threshold_mode must be one of {THRESHOLD_MODES}, got {self.threshold_mode!r}.")
        if self.threshold_mode == "local":
            if self.region_id_field is None:
                raise ValueError("threshold_mode 'local' needs region_id_field: the regions to fit thresholds for.")
            if self.ndvi_threshold is not None:
                raise ValueError("threshold_mode 'local' fits thresholds automatically; it cannot be combined with ndvi_threshold.")
        if self.gmm_sample_size < 2:
            raise ValueError(f"gmm_sample_size must be at least 2, got {self.gmm_sample_size}.")
