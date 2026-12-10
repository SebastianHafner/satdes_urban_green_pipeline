"""Region-of-interest ingestion: load, tile, and rasterize an arbitrary Swedish ROI.

Tiling resolves ROI features against the Landmateriet grid, so tile
identity (row, col) is independent of the requesting ROI and reusable
across runs via the tile store.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Sequence, Tuple

import geopandas as gpd
import numpy as np
from rasterio.features import rasterize
from rasterio.transform import Affine, array_bounds, from_origin
from shapely import STRtree

from urban_green.grid import GRID_CRS, TILE_SIZE_M_DEFAULT, Tile, national_grid_tiles


def load_roi(roi_path: Path, crs: str) -> gpd.GeoDataFrame:
    """Load a user-supplied ROI vector file and reproject it to the working CRS."""
    roi_path = Path(roi_path)
    gdf = gpd.read_parquet(roi_path) if roi_path.suffix == ".parquet" else gpd.read_file(roi_path)
    if gdf.crs is None:
        raise ValueError(f"ROI file {roi_path} has no CRS defined; cannot reproject safely.")
    if len(gdf) == 0:
        raise ValueError(f"ROI file {roi_path} contains no features.")
    return gdf.to_crs(crs)


def tile_roi(roi: gpd.GeoDataFrame, tile_size: float = TILE_SIZE_M_DEFAULT) -> List[Tile]:
    """Resolve the fixed Landmateriet grid tiles that positively overlap the ROI."""
    if str(roi.crs) != GRID_CRS:
        raise ValueError(
            f"the national tiling grid is fixed to {GRID_CRS}, but the ROI is in {roi.crs} -- "
            f"reproject the ROI to {GRID_CRS} first (see load_roi)."
        )

    footprint = roi_geometry(roi)
    tiles = national_grid_tiles(footprint, tile_size)
    if not tiles:
        raise ValueError("ROI tiling produced no tiles; check the ROI geometry and tile_size.")
    return tiles


def tiles_to_geodataframe(tiles: List[Tile], crs: str) -> gpd.GeoDataFrame:
    """Convenience conversion for inspection/debugging (e.g. writing tiles.parquet)."""
    records = {
        "row": [t.row for t in tiles],
        "col": [t.col for t in tiles],
        "tile_id": [t.name for t in tiles],
        "geometry": [t.geometry for t in tiles],
    }
    return gpd.GeoDataFrame(records, crs=crs)


def roi_grid_transform(roi: gpd.GeoDataFrame, grid_size: int) -> Tuple[Affine, Tuple[int, int]]:
    """Compute a grid-aligned raster transform + (height, width) covering the ROI bounds."""
    xmin, ymin, xmax, ymax = roi.total_bounds
    xmin = np.floor(xmin / grid_size) * grid_size
    ymin = np.floor(ymin / grid_size) * grid_size
    xmax = np.ceil(xmax / grid_size) * grid_size
    ymax = np.ceil(ymax / grid_size) * grid_size
    width = int(round((xmax - xmin) / grid_size))
    height = int(round((ymax - ymin) / grid_size))
    transform = from_origin(xmin, ymax, grid_size, grid_size)
    return transform, (height, width)


def roi_geometry(roi: gpd.GeoDataFrame):
    """Union of all ROI geometries."""
    return roi.union_all() if hasattr(roi, "union_all") else roi.unary_union


# Overlaps between different regions up to this area (m^2, half a 10 m pixel) are treated as
# digitising slivers and tolerated when every pixel needs exactly one region (local thresholds).
REGION_OVERLAP_TOLERANCE_M2 = 50.0


def validate_region_field(roi: gpd.GeoDataFrame, region_id_field: str, allow_missing_ids: bool = True) -> None:
    """Check that `region_id_field` is a column of the ROI and, unless allowed, has no missing ids.

    Features with a missing id belong to no region: they count towards the ROI-wide statistics
    but not the per-region ones, and with local thresholds they would have no threshold.
    """
    if region_id_field not in roi.columns:
        raise ValueError(
            f"region_id_field {region_id_field!r} is not a column of the ROI; available: {list(roi.columns)}"
        )
    n_missing = int(roi[region_id_field].isna().sum())
    if n_missing and not allow_missing_ids:
        raise ValueError(
            f"{n_missing} ROI feature(s) have no value in region_id_field {region_id_field!r}; with local "
            "thresholds every feature needs a region. Fill in the ids or remove those features."
        )


def check_region_overlaps(regions: dict, tolerance_m2: float = REGION_OVERLAP_TOLERANCE_M2) -> None:
    """Raise if two different regions overlap by more than `tolerance_m2`.

    Local thresholds need exactly one region per pixel. Pixels in a tolerated sliver go to
    the region that comes later in `regions` (see rasterize_regions).
    """
    names = list(regions)
    geoms = list(regions.values())
    left, right = STRtree(geoms).query(geoms, predicate="intersects")
    overlaps = []
    for i, j in zip(left, right):
        if i < j:
            area = geoms[i].intersection(geoms[j]).area
            if area > tolerance_m2:
                overlaps.append((names[i], names[j], area))
    if overlaps:
        shown = "; ".join(f"{a!r} and {b!r} ({area:.0f} m²)" for a, b, area in overlaps[:5])
        more = f" and {len(overlaps) - 5} more" if len(overlaps) > 5 else ""
        raise ValueError(
            f"{len(overlaps)} pair(s) of regions overlap, so their shared pixels would have two thresholds: "
            f"{shown}{more}. Local thresholds need non-overlapping regions."
        )


def region_geometries(roi: gpd.GeoDataFrame, region_id_field: str) -> dict:
    """Union of the ROI geometries per named sub-region, keyed by str(name)."""
    geoms = {}
    for name, group in roi.groupby(region_id_field):
        geoms[str(name)] = group.union_all() if hasattr(group, "union_all") else group.unary_union
    return geoms


def rasterize_geometry(geom, transform: Affine, out_shape: Tuple[int, int]) -> np.ndarray:
    """Rasterize one geometry onto a grid (or a window of one); True where covered."""
    mask = rasterize(
        [(geom, 1)],
        out_shape=out_shape,
        transform=transform,
        fill=0,
        dtype="uint8",
        all_touched=False,
    )
    return mask.astype(bool)


def rasterize_regions(geoms: Sequence, transform: Affine, out_shape: Tuple[int, int]) -> np.ndarray:
    """Rasterize regions onto a grid (or a window of one) as an index raster.

    Pixel value i + 1 means geoms[i] covers the pixel; 0 means no region does. Where regions
    overlap, the later one wins. Same pixel rule as rasterize_geometry (pixel centres).
    """
    minx, miny, maxx, maxy = array_bounds(out_shape[0], out_shape[1], transform)
    shapes = [
        (geom, i + 1)
        for i, geom in enumerate(geoms)
        if geom.bounds[0] < maxx and minx < geom.bounds[2] and geom.bounds[1] < maxy and miny < geom.bounds[3]
    ]
    if not shapes:
        return np.zeros(out_shape, dtype=np.int32)
    return rasterize(shapes, out_shape=out_shape, transform=transform, fill=0, dtype="int32", all_touched=False)


def rasterize_roi_mask(roi: gpd.GeoDataFrame, transform: Affine, out_shape: Tuple[int, int]) -> np.ndarray:
    """Rasterize the union of all ROI geometries onto a grid; True where covered by the ROI."""
    return rasterize_geometry(roi_geometry(roi), transform, out_shape)


def region_masks(
    roi: gpd.GeoDataFrame, transform: Affine, out_shape: Tuple[int, int], region_id_field: str
) -> dict:
    """Rasterize each named sub-region of the ROI separately, for per-region statistics."""
    return {
        name: rasterize_geometry(geom, transform, out_shape)
        for name, geom in region_geometries(roi, region_id_field).items()
    }
