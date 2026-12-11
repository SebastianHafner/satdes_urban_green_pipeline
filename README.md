# SATDES - Experimental Pipeline for Urban Green Statistic Production

This demonstrator consists of a command line interface (CLI) and a Jupyter notebook front end using the same Python package.It can produce multi-year urban greeen statistics for an arbitrary region of interest within Sweden.

It wires together:

- **Acquisition** — annual Sentinel-2 max-NDVI composites from [Digital Earth Sweden](https://digitalearth.se).
- **Tiling** — a fixed grid in SWEREF99 TM (EPSG:3006), matching Lantmäteriet's national index grid convention (10 km cells).
- **Tile store** — a shared, cross-run cache of acquired tiles. Before acquiring a tile/year, the pipeline checks whether it's already cached and skips the acquisition call if so.
- **Thresholding** — a vegetated/non-vegetated classification method using a Gaussian Mixture Model and temporal smoothing.
- **Statistics & change detection** — annual green area (km²) and % cover, year-on-year change, and a change-year product.

## Installation

Requires Python ≥ 3.10 and GDAL ≥ 3.11 (via `rasterio`).

```bash
# from the repo root
python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

pip install --upgrade pip
pip install -e .               # or `pip install -e ".[dev]"` to also get pytest
```

Verify the install:

```bash
python -m urban_green.cli --help
```

## Usage

### CLI

```bash
python -m urban_green.cli \
    --roi path/to/region_of_interest.gpkg \
    --years 2018:2025 \
    --out ./outputs
```

Any GDAL/OGR-readable vector format is accepted for `--roi` (Shapefile,
GeoPackage, GeoParquet, GeoJSON, ...). `--years` accepts either an
inclusive range (`2018:2025`) or an explicit comma list (`2018,2020,2022`).

`tests/data/tatorter_2023_orebro.parquet` (the Örebro tätort boundary,
EPSG:3006) is an example ROI useful for testing:

```bash
python -m urban_green.cli \
    --roi tests/data/tatorter_2023_orebro.parquet \
    --years 2022:2025 \
    --out ./outputs
```

### NDVI threshold

By default the vegetated/non-vegetated threshold is detected automatically
(global GMM over all ROI pixels and years). If the detected threshold falls
outside the expected range (0.2–0.7, `REASONABLE_THRESHOLD_RANGE` in
`thresholding.py`), a warning is logged — check `figures/ndvi_distribution.png`.
For large ROIs the GMM is fitted on a random sample of at most 1,000,000 valid
pixels (change with `--gmm-sample-size`); smaller ROIs use all pixels.
To skip automatic detection and use your own threshold, pass `--ndvi-threshold`:

```bash
python -m urban_green.cli --roi tests/data/tatorter_2023_orebro.parquet \
    --years 2022:2025 --out ./outputs --ndvi-threshold 0.5
```

### Global vs local thresholds

`--threshold-mode` decides what the automatic threshold is fitted on:

- `global` (default): one GMM threshold for the whole ROI, as described above.
- `local`: one GMM threshold per region of `--region-id-field`. Use a unique key
  column for one threshold per polygon, or a grouping column (e.g. municipality)
  for one threshold per group of polygons.

```bash
python -m urban_green.cli --roi regions.gpkg --years 2018:2025 --out ./outputs \
    --region-id-field tatort_id --threshold-mode local
```

A region uses the global threshold instead of its own (`threshold_source =
fallback_global` in `thresholds.csv`, with the reason) if it has fewer than
5,000 valid pixel-years (`MIN_REGION_PIXELS`), if its GMM does not separate two
classes, or if its threshold falls outside `REASONABLE_THRESHOLD_RANGE` (0.2–0.7). Small
or almost all-green/all-built-up regions often fall back. Each region's GMM is
fitted on at most 200,000 sampled pixels (`REGION_GMM_SAMPLE_SIZE`).

Local mode requires every feature to have a region id and regions not to overlap
(beyond slivers of 50 m²), so that every pixel has exactly one threshold;
`--ndvi-threshold` cannot be combined with it.

Both modes write the same files with the same columns, so runs can be compared
by joining their `green_area_statistics_by_region.csv` on `region, year`. In
`ndvi_distribution.png`, local runs also show the fitted regional thresholds;
`green_area_timeseries.png` shows the range of regional thresholds used.

### Tile store (acquisition cache)

`--tile-store <path>` (default `./tile_store`) points at a shared cache of
acquired NDVI tiles, reused across runs and ROIs. If you run the pipeline again
over an overlapping or adjacent ROI, any tiles that are already in the store are
reused instead of re-downloaded. To bypass the cache, use `--force-reacquire`
, or point `--tile-store` at a fresh directory.

### Sentinel-2 offset and old processing baselines

Reflectance is computed as `(DN - 1000) / 10000`. The +1000 DN offset exists
only in products from processing baseline 04.00 on (all of DES from 2022, and
ESA's reprocessed N05.00 archive). DES still serves a few older-baseline
pre-2022 products (e.g. N02.14 on 2020-08-04 over Stockholm) next to their
reprocessed duplicates, and ~5000 Sen2Cor-processed N99.99 products
(2018-03 to 2019-04), which also lack the offset. Applying the offset to those pushed dark pixels below
zero, which drove max-NDVI to 1.0 over whole tiles. The pipeline therefore:

- looks up, per tile and year, the days with offset-less products in the DES
  STAC catalogue and leaves those days out (DES cannot drop days inside one
  openEO graph, so such tile-years run one job per remaining date interval and
  are combined locally: max-NDVI and counts exactly, the RGB median as a
  count-weighted mean of interval medians);
- masks raw values at or below the offset (reflectance ≤ 0, and DN 0 nodata at
  swath edges) instead of clipping them to 0.

Each cached tile records the acquisition method version it was made with
(`ACQUISITION_VERSION` in `tile_store.py`); tiles from an older version are
re-acquired automatically on the next run.

### RGB composites

`--save-rgb` additionally acquires, per tile and year, a cloud-masked **median**
red/green/blue composite (Sentinel-2 B04/B03/B02) of the same June–August
scenes the max-NDVI is computed from — useful for visually checking the
classification against the imagery. This is one extra DES job per tile × year,
so it is off by default. RGB tiles are cached in the tile store (`rgb.tif`, next
to `ndvi.tif`) independently of the NDVI: enabling `--save-rgb` for an ROI whose
NDVI is already cached only acquires the RGB part.

```bash
python -m urban_green.cli --roi tests/data/tatorter_2023_orebro.parquet \
    --years 2022:2025 --out ./outputs --save-rgb
```

### GIFs for presentations

After a run, `urban_green.gifs` renders animated GIFs (one frame per year) from
the output directory — no DES access needed:

```bash
python -m urban_green.gifs --out ./outputs \
    --roi tests/data/tatorter_2023_orebro.parquet --title Örebro --save-frames
```

This writes `<output_dir>/gifs/{rgb,ndvi,vegetation,change}.gif` (`rgb` only
for `--save-rgb` runs; pick a subset with `--products`). `change.gif` builds
up green loss (red) and gain (green) cumulatively, with running km² totals
from `change_statistics.csv`. All frames share one extent and one colour scale
(the RGB contrast stretch is computed over all years jointly). Large ROIs are
downsampled so the map is at most `--max-size` px (default 1000); there, the
classification and change maps show the vegetated/changed *fraction* of each
pixel block rather than dropping small changes. `--save-frames` also writes
every frame as PNG, e.g. for slides. `--roi` is optional but recommended: it
crops to the ROI and draws its outline.

### Notebook

`notebooks/urban_green_demo.ipynb` is a thin GUI front end over the same
package: preview the ROI, run the pipeline, and inspect the resulting
figures and tables inline. It also provides guidance on how to interpret the
outputs of the pipeline.

### Credentials

The pipeline uses our test credentials (`testuser` / `secretpassword`) to access Digital Earth Sweden (openEO Basic Auth.).

To use your own credentials, set:

```bash
export DES_USERNAME=your_username
export DES_PASSWORD=your_password
```

## Outputs

Written under `<output_dir>/outputs/`:

| File | Description |
|---|---|
| `vegetation_<year>.tif` | Per-year smoothed binary vegetation classification (uint8, 0/1, nodata=255) |
| `green_loss_year.tif` | Year of the **first** vegetated→non-vegetated transition per pixel (uint16, fill=0 = no loss) |
| `green_gain_year.tif` | Year of the **first** non-vegetated→vegetated transition per pixel (uint16, fill=0 = no gain) |
| `green_area_statistics.csv` | Annual green area (km²), % cover, and year-on-year change |
| `change_statistics.csv` | Annual green loss/gain area (km²) |
| `green_area_statistics_by_region.csv` | Same as above, broken out per named sub-region, plus the `threshold` and `threshold_source` each region was classified with (only if `--region-id-field` was given) |
| `thresholds.csv` | Threshold per region (one `all` row without `--region-id-field`): `threshold`, `threshold_source` (`global`, `user`, `fitted` or `fallback_global`), `fallback_reason`, `n_valid_pixel_years`, `global_threshold` |



Per-tile NDVI rasters live in the shared tile store (`--tile-store`, default
`./tile_store/<row>_<col>/<year>/`). The pipeline processes them one
tile (all years) at a time, so memory use depends on the tile size, not the
ROI size. Per-year mosaics for this ROI are written as VRTs
(`<output_dir>/stitched/maxndvi_<year>.vrt`) for inspection; they reference
the tile files by absolute path, so they break if the tile store is moved.

With `--save-rgb`, `<output_dir>/stitched/rgb_<year>.vrt` holds the per-year
RGB mosaic in the same way: 3 bands (red, green, blue), uint16 reflectance
× 10000, nodata = 0. GIS tools (e.g. QGIS) display it as true colour directly;
a contrast stretch helps.

