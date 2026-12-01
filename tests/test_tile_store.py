from urban_green.tile_store import TileStore


def _write(path, content: bytes = b"x") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


def test_is_available_none_when_not_registered(tmp_path):
    store = TileStore(tmp_path / "store")
    assert store.is_available(0, 0, 2020) is None


def test_register_then_is_available_round_trip(tmp_path):
    store = TileStore(tmp_path / "store")
    ndvi_path, obs_path = store.paths(3, -2, 2021)
    _write(ndvi_path)
    _write(obs_path)

    store.register(3, -2, 2021, "EPSG:3006", 70, ndvi_path, obs_path)

    record = store.is_available(3, -2, 2021)
    assert record is not None
    assert record.row == 3
    assert record.col == -2
    assert record.year == 2021
    assert record.ndvi_path == ndvi_path
    assert record.obs_path == obs_path


def test_is_available_none_when_files_missing_on_disk(tmp_path):
    # A catalog row whose files were deleted out-of-band (e.g. manually)
    # must be treated as not available, not as a stale hit.
    store = TileStore(tmp_path / "store")
    ndvi_path, obs_path = store.paths(0, 0, 2020)
    _write(ndvi_path)
    _write(obs_path)
    store.register(0, 0, 2020, "EPSG:3006", 70, ndvi_path, obs_path)

    ndvi_path.unlink()

    assert store.is_available(0, 0, 2020) is None


def test_register_is_idempotent_overwrite(tmp_path):
    store = TileStore(tmp_path / "store")
    ndvi_path, obs_path = store.paths(0, 0, 2020)
    _write(ndvi_path)
    _write(obs_path)

    store.register(0, 0, 2020, "EPSG:3006", 70, ndvi_path, obs_path)
    store.register(0, 0, 2020, "EPSG:3006", 50, ndvi_path, obs_path)  # different cloud_threshold, same key

    record = store.is_available(0, 0, 2020)
    assert record.cloud_threshold == 50


def test_store_persists_across_reopen(tmp_path):
    store_dir = tmp_path / "store"
    store = TileStore(store_dir)
    ndvi_path, obs_path = store.paths(1, 1, 2019)
    _write(ndvi_path)
    _write(obs_path)
    store.register(1, 1, 2019, "EPSG:3006", 70, ndvi_path, obs_path)
    store.close()

    reopened = TileStore(store_dir)
    assert reopened.is_available(1, 1, 2019) is not None


def test_rgb_register_then_available_round_trip(tmp_path):
    store = TileStore(tmp_path / "store")
    rgb_path = store.rgb_path(3, -2, 2021)
    assert store.is_rgb_available(3, -2, 2021) is None
    _write(rgb_path)

    store.register_rgb(3, -2, 2021, "EPSG:3006", 70, rgb_path)

    assert store.is_rgb_available(3, -2, 2021) == rgb_path
    assert store.is_available(3, -2, 2021) is None  # RGB and NDVI are cached independently

    rgb_path.unlink()
    assert store.is_rgb_available(3, -2, 2021) is None


def test_store_opens_catalog_created_before_rgb_support(tmp_path):
    import sqlite3

    store_dir = tmp_path / "store"
    store_dir.mkdir()
    legacy = sqlite3.connect(store_dir / "catalog.sqlite")
    legacy.execute(
        "CREATE TABLE tiles (tile_row INTEGER NOT NULL, tile_col INTEGER NOT NULL, year INTEGER NOT NULL, "
        "crs TEXT NOT NULL, cloud_threshold INTEGER NOT NULL, ndvi_path TEXT NOT NULL, obs_path TEXT NOT NULL, "
        "processed_at TEXT NOT NULL, PRIMARY KEY (tile_row, tile_col, year))"
    )
    ndvi_path, obs_path = store_dir / "0_0" / "2020" / "ndvi.tif", store_dir / "0_0" / "2020" / "obs.tif"
    _write(ndvi_path)
    _write(obs_path)
    legacy.execute(
        "INSERT INTO tiles VALUES (0, 0, 2020, 'EPSG:3006', 70, ?, ?, '2025-01-01')", (str(ndvi_path), str(obs_path))
    )
    legacy.commit()
    legacy.close()

    store = TileStore(store_dir)
    assert store.is_rgb_available(0, 0, 2020) is None
    # Rows from before acquisition versioning were produced by method version 1 -> re-acquired.
    assert store.is_available(0, 0, 2020) is None
    store.register(0, 0, 2020, "EPSG:3006", 70, ndvi_path, obs_path)
    assert store.is_available(0, 0, 2020) is not None


def test_tiles_from_older_acquisition_version_count_as_missing(tmp_path):
    from urban_green import tile_store as ts

    store = TileStore(tmp_path / "store")
    ndvi_path, obs_path = store.paths(0, 0, 2020)
    rgb_path = store.rgb_path(0, 0, 2020)
    for path in (ndvi_path, obs_path, rgb_path):
        _write(path)
    store.register(0, 0, 2020, "EPSG:3006", 70, ndvi_path, obs_path)
    store.register_rgb(0, 0, 2020, "EPSG:3006", 70, rgb_path)
    assert store.is_available(0, 0, 2020) is not None
    assert store.is_rgb_available(0, 0, 2020) is not None

    store._conn.execute("UPDATE tiles SET acquisition_version = ?", (ts.ACQUISITION_VERSION - 1,))
    store._conn.execute("UPDATE rgb_tiles SET acquisition_version = ?", (ts.ACQUISITION_VERSION - 1,))
    assert store.is_available(0, 0, 2020) is None
    assert store.is_rgb_available(0, 0, 2020) is None

    store.register(0, 0, 2020, "EPSG:3006", 70, ndvi_path, obs_path)  # re-acquired -> current version again
    assert store.is_available(0, 0, 2020) is not None
