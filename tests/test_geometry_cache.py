"""Overlay geometry cache: transformed polygons are cached on disk and reused.

The cache must be invisible to the rendered product: a cache hit returns
geometries identical to a fresh shapefile read + Mercator transform, a stale
or corrupt cache rebuilds, and a disabled cache computes directly.
"""

from pathlib import Path

import shapefile

from radar_products import map_layers


def _write_shapefile(path, polygons):
    """Write a tiny polygon shapefile; polygons is [(name, [(lon, lat), ...])]."""
    writer = shapefile.Writer(str(path))
    writer.shapeType = shapefile.POLYGON
    writer.field("WADMKC", "C", size=50)
    for name, ring in polygons:
        writer.poly([ring])
        writer.record(name)
    writer.close()
    return Path(str(path) + ".shp")


def _two_polygons():
    return [
        ("Kawunganten", [(109.0, -7.6), (109.1, -7.6), (109.1, -7.5), (109.0, -7.5), (109.0, -7.6)]),
        ("Kampunglaut", [(109.2, -7.7), (109.3, -7.7), (109.3, -7.6), (109.2, -7.6), (109.2, -7.7)]),
    ]


def test_cache_miss_builds_transformed_geometries_and_writes_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(map_layers, "GEOMETRY_CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(map_layers, "GEOMETRY_CACHE_ENABLED", True)
    shp_file = _write_shapefile(tmp_path / "kec", _two_polygons())

    items = map_layers.load_transformed_geometries(shp_file, "WADMKC")

    assert [label for _, label in items] == ["Kawunganten", "Kampunglaut"]
    # Transformed to EPSG:3857 metres, not lon/lat degrees.
    for geometry, _label in items:
        assert geometry.bounds[0] > 1e6
        assert geometry.bounds[1] < 0
    assert len(list((tmp_path / "cache").glob("*.pkl"))) == 1


def test_cache_hit_returns_identical_geometries_without_rewriting(tmp_path, monkeypatch):
    monkeypatch.setattr(map_layers, "GEOMETRY_CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(map_layers, "GEOMETRY_CACHE_ENABLED", True)
    shp_file = _write_shapefile(tmp_path / "kec", _two_polygons())

    first = map_layers.load_transformed_geometries(shp_file, "WADMKC")
    cache_file = next((tmp_path / "cache").glob("*.pkl"))
    mtime_before = cache_file.stat().st_mtime_ns
    second = map_layers.load_transformed_geometries(shp_file, "WADMKC")

    assert cache_file.stat().st_mtime_ns == mtime_before
    assert len(second) == len(first)
    for (geom_a, label_a), (geom_b, label_b) in zip(first, second):
        assert label_a == label_b
        assert geom_a.bounds == geom_b.bounds
        assert geom_a.area == geom_b.area


def test_stale_cache_rebuilds_when_shapefile_changes(tmp_path, monkeypatch):
    monkeypatch.setattr(map_layers, "GEOMETRY_CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(map_layers, "GEOMETRY_CACHE_ENABLED", True)
    shp_file = _write_shapefile(tmp_path / "kec", _two_polygons())
    map_layers.load_transformed_geometries(shp_file, "WADMKC")

    _write_shapefile(tmp_path / "kec", [("Baru", [(109.5, -7.6), (109.6, -7.6), (109.6, -7.5), (109.5, -7.5), (109.5, -7.6)])])
    items = map_layers.load_transformed_geometries(shp_file, "WADMKC")

    assert [label for _, label in items] == ["Baru"]


def test_corrupt_cache_falls_back_to_direct_computation(tmp_path, monkeypatch):
    monkeypatch.setattr(map_layers, "GEOMETRY_CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(map_layers, "GEOMETRY_CACHE_ENABLED", True)
    shp_file = _write_shapefile(tmp_path / "kec", _two_polygons())
    map_layers.load_transformed_geometries(shp_file, "WADMKC")
    cache_file = next((tmp_path / "cache").glob("*.pkl"))
    cache_file.write_bytes(b"not a pickle")

    items = map_layers.load_transformed_geometries(shp_file, "WADMKC")

    assert [label for _, label in items] == ["Kawunganten", "Kampunglaut"]


def test_cache_disabled_computes_directly_and_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(map_layers, "GEOMETRY_CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(map_layers, "GEOMETRY_CACHE_ENABLED", False)
    shp_file = _write_shapefile(tmp_path / "kec", _two_polygons())

    items = map_layers.load_transformed_geometries(shp_file, "WADMKC")

    assert [label for _, label in items] == ["Kawunganten", "Kampunglaut"]
    assert not (tmp_path / "cache").exists()


def test_transform_uses_one_shared_transformer():
    assert map_layers._MERCATOR_TRANSFORMER is not None
    geom = map_layers.transform_geometry_to_mercator
    assert geom is not None
