"""Shared, cross-run cache of per-tile annual max-NDVI (and optional RGB) acquisitions.

Backed by SQLite (stdlib, no new dependency). A row is only written after a
tile has been successfully acquired and written to disk, so a crash or
interrupted run never leaves a tile falsely marked as available.

The cache key is (tile_row, tile_col, year) only -- NOT crs/cloud_threshold.
This maximizes reuse across runs, but means changing --crs or
--cloud-threshold against an existing store will silently reuse tiles
acquired under the old parameters. Use --force-reacquire (or point at a
fresh --tile-store) if you change either of those.

Every row records the ACQUISITION_VERSION it was produced with. Bumping the
version when the acquisition method changes makes older tiles count as
missing, so they are re-acquired automatically (and overwritten in place).
Catalogs created before versioning get the column added on open, with
their rows marked as version 1.

RGB composites (--save-rgb) are catalogued in their own table, so they are
cached independently of the NDVI tiles: enabling RGB for an ROI whose NDVI is
already cached only acquires the RGB part, and existing catalogs keep working
unchanged (the table is created on first open).
"""
from __future__ import annotations

import dataclasses
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

# History of the acquisition method behind cached tiles:
#   1 -- DN offset subtracted from every scene, values below it clipped to reflectance 0.
#   2 -- values at/below the DN offset masked as invalid, and days with products
#        lacking the DN offset (baseline < 04.00, or N99.99) excluded (see maxndvi.scenes).
ACQUISITION_VERSION = 2

_SCHEMA = """
CREATE TABLE IF NOT EXISTS tiles (
    tile_row INTEGER NOT NULL,
    tile_col INTEGER NOT NULL,
    year INTEGER NOT NULL,
    crs TEXT NOT NULL,
    cloud_threshold INTEGER NOT NULL,
    ndvi_path TEXT NOT NULL,
    obs_path TEXT NOT NULL,
    processed_at TEXT NOT NULL,
    acquisition_version INTEGER NOT NULL DEFAULT 1,
    PRIMARY KEY (tile_row, tile_col, year)
);
CREATE TABLE IF NOT EXISTS rgb_tiles (
    tile_row INTEGER NOT NULL,
    tile_col INTEGER NOT NULL,
    year INTEGER NOT NULL,
    crs TEXT NOT NULL,
    cloud_threshold INTEGER NOT NULL,
    rgb_path TEXT NOT NULL,
    processed_at TEXT NOT NULL,
    acquisition_version INTEGER NOT NULL DEFAULT 1,
    PRIMARY KEY (tile_row, tile_col, year)
);
"""


@dataclasses.dataclass
class TileRecord:
    row: int
    col: int
    year: int
    crs: str
    cloud_threshold: int
    ndvi_path: Path
    obs_path: Path
    processed_at: str


class TileStore:
    """Filesystem + SQLite catalog of acquired (row, col, year) NDVI tiles."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.root / "catalog.sqlite")
        self._conn.executescript(_SCHEMA)
        for table in ("tiles", "rgb_tiles"):  # catalogs from before versioning
            columns = {row[1] for row in self._conn.execute(f"PRAGMA table_info({table})")}
            if "acquisition_version" not in columns:
                self._conn.execute(
                    f"ALTER TABLE {table} ADD COLUMN acquisition_version INTEGER NOT NULL DEFAULT 1"
                )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "TileStore":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def tile_dir(self, row: int, col: int, year: int) -> Path:
        return self.root / f"{row}_{col}" / str(year)

    def paths(self, row: int, col: int, year: int) -> tuple:
        tile_dir = self.tile_dir(row, col, year)
        return tile_dir / "ndvi.tif", tile_dir / "obs.tif"

    def rgb_path(self, row: int, col: int, year: int) -> Path:
        return self.tile_dir(row, col, year) / "rgb.tif"

    def is_available(self, row: int, col: int, year: int) -> Optional[TileRecord]:
        """Return the cached TileRecord if this (row, col, year) has already been acquired with
        the current ACQUISITION_VERSION AND its files still exist on disk; None otherwise."""
        cur = self._conn.execute(
            "SELECT tile_row, tile_col, year, crs, cloud_threshold, ndvi_path, obs_path, processed_at "
            "FROM tiles WHERE tile_row = ? AND tile_col = ? AND year = ? AND acquisition_version = ?",
            (row, col, year, ACQUISITION_VERSION),
        )
        row_data = cur.fetchone()
        if row_data is None:
            return None
        record = TileRecord(
            row=row_data[0],
            col=row_data[1],
            year=row_data[2],
            crs=row_data[3],
            cloud_threshold=row_data[4],
            ndvi_path=Path(row_data[5]),
            obs_path=Path(row_data[6]),
            processed_at=row_data[7],
        )
        if not (record.ndvi_path.exists() and record.obs_path.exists()):
            return None  # catalog entry without files on disk (e.g. manually deleted) -- treat as missing
        return record

    def register(
        self, row: int, col: int, year: int, crs: str, cloud_threshold: int, ndvi_path: Path, obs_path: Path
    ) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO tiles "
            "(tile_row, tile_col, year, crs, cloud_threshold, ndvi_path, obs_path, processed_at, acquisition_version) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (row, col, year, crs, cloud_threshold, str(ndvi_path), str(obs_path),
             datetime.now(timezone.utc).isoformat(), ACQUISITION_VERSION),
        )
        self._conn.commit()

    def is_rgb_available(self, row: int, col: int, year: int) -> Optional[Path]:
        """Return the cached RGB composite path if this (row, col, year) has been acquired with
        the current ACQUISITION_VERSION AND the file still exists on disk; None otherwise."""
        row_data = self._conn.execute(
            "SELECT rgb_path FROM rgb_tiles WHERE tile_row = ? AND tile_col = ? AND year = ? AND acquisition_version = ?",
            (row, col, year, ACQUISITION_VERSION),
        ).fetchone()
        if row_data is None:
            return None
        rgb_path = Path(row_data[0])
        return rgb_path if rgb_path.exists() else None

    def register_rgb(self, row: int, col: int, year: int, crs: str, cloud_threshold: int, rgb_path: Path) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO rgb_tiles "
            "(tile_row, tile_col, year, crs, cloud_threshold, rgb_path, processed_at, acquisition_version) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (row, col, year, crs, cloud_threshold, str(rgb_path), datetime.now(timezone.utc).isoformat(),
             ACQUISITION_VERSION),
        )
        self._conn.commit()
