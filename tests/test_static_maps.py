"""Unit tests for radar_products.static_maps (pure numpy, synthetic fixtures)."""

import warnings

import numpy as np

from radar_products import static_maps


def test_load_static_maps_returns_none_for_none_missing_and_empty(tmp_path):
    assert static_maps.load_static_maps(None) is None
    assert static_maps.is_active(None) is False
    assert static_maps.load_static_maps(tmp_path / "missing.npz") is None

    empty_path = tmp_path / "empty_clutter.npz"
    az = np.arange(360, dtype=float)
    rng = np.array([0.5, 1.0], dtype=float)
    zeros = np.zeros((360, 2), dtype=np.float32)
    np.savez(
        empty_path,
        clutter_freq_static=zeros,
        clutter_freq_duct=zeros,
        azimuth_centers_deg=az,
        range_centers_km=rng,
        n_scans=np.array(0),
        empty=np.array(True),
    )
    loaded = static_maps.load_static_maps(empty_path)
    assert loaded is None
    assert static_maps.is_active(loaded) is False


def test_load_static_maps_rejects_grid_mismatch(tmp_path):
    az = np.arange(36, dtype=float) * 10.0
    rng = np.arange(10, dtype=float) + 0.5
    freq = np.full((36, 10), 0.75, dtype=np.float32)

    path = tmp_path / "clutter.npz"
    np.savez(
        path,
        clutter_freq_static=freq,
        clutter_freq_duct=np.zeros_like(freq),
        azimuth_centers_deg=az,
        range_centers_km=rng,
        n_scans=np.array(5),
        empty=np.array(False),
    )

    # Matching grid succeeds
    ok = static_maps.load_static_maps(path, azimuth_centers_deg=az, range_centers_km=rng)
    assert ok is not None
    assert static_maps.is_active(ok) is True

    # Mismatched azimuth length -> warns and returns None
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        bad_len = static_maps.load_static_maps(
            path, azimuth_centers_deg=np.arange(18, dtype=float) * 20.0, range_centers_km=rng
        )
    assert bad_len is None
    assert any("mismatch" in str(w.message).lower() for w in caught)

    # Shifted azimuth centres beyond tolerance -> warns and returns None
    with warnings.catch_warnings(record=True) as caught_az:
        warnings.simplefilter("always")
        bad_az = static_maps.load_static_maps(
            path, azimuth_centers_deg=az + 2.0, range_centers_km=rng
        )
    assert bad_az is None
    assert any("misaligned" in str(w.message).lower() for w in caught_az)

    # Shifted range centres beyond tolerance -> warns and returns None
    with warnings.catch_warnings(record=True) as caught_rng:
        warnings.simplefilter("always")
        bad_rng = static_maps.load_static_maps(
            path, azimuth_centers_deg=az, range_centers_km=rng + 0.5
        )
    assert bad_rng is None
    assert any("misaligned" in str(w.message).lower() for w in caught_rng)


def test_lookup_clutter_freq_nearest_bin_exact_no_smoothing(tmp_path):
    az = np.array([0.0, 90.0, 180.0, 270.0], dtype=float)
    rng = np.array([1.0, 5.0, 10.0], dtype=float)
    static_arr = np.array(
        [
            [0.10, 0.20, 0.30],
            [0.40, 0.55, 0.60],
            [0.70, 0.80, 0.90],
            [0.15, 0.25, 0.35],
        ],
        dtype=np.float32,
    )
    duct_arr = static_arr * 0.5

    path = tmp_path / "lookup.npz"
    np.savez(
        path,
        clutter_freq_static=static_arr,
        clutter_freq_duct=duct_arr,
        azimuth_centers_deg=az,
        range_centers_km=rng,
        n_scans=np.array(8),
        empty=np.array(False),
    )

    maps = static_maps.load_static_maps(path)
    assert maps is not None

    # Exact grid point
    fs, fd = static_maps.lookup_clutter_freq(maps, 90.0, 5.0)
    assert np.isclose(fs, 0.55)
    assert np.isclose(fd, 0.275)

    # Off-centre query: must snap to nearest bin (NO interpolation/smoothing)
    # 355 deg is 5 deg from 0 deg (wraps around 360); range 1.2 km is nearest 1.0 km.
    fs_wrap, fd_wrap = static_maps.lookup_clutter_freq(maps, 355.0, 1.2)
    assert np.isclose(fs_wrap, 0.10)
    assert np.isclose(fd_wrap, 0.05)

    # Array query
    fs_arr, fd_arr = static_maps.lookup_clutter_freq(
        maps, np.array([180.0, 270.0]), np.array([10.0, 5.0])
    )
    assert np.allclose(fs_arr, [0.90, 0.25])
    assert np.allclose(fd_arr, [0.45, 0.125])


def test_blockage_npz_coverage_metadata_round_trip(tmp_path):
    elevs = np.array([0.5, 1.3], dtype=float)
    az = np.arange(4, dtype=float) * 90.0
    rng = np.array([1.0, 2.0, 3.0], dtype=float)

    blockage = np.full((2, 4, 3), 0.25, dtype=np.float32)
    blockage[0, 2, 1:] = 0.75
    covered = np.ones((4, 3), dtype=bool)
    covered[3, 1:] = False  # mark last radial bins as uncovered

    # Deliberately store a finite number in an uncovered cell on disk; the
    # loader MUST force uncovered cells to NaN (no-data).
    blockage[0, 3, 2] = 0.0

    path = tmp_path / "blockage_partial.npz"
    np.savez(
        path,
        beam_blockage=blockage,
        elevations_deg=elevs,
        azimuth_centers_deg=az,
        range_centers_km=rng,
        covered=covered,
        coverage_fraction=np.array(float(covered.mean())),
        coverage_nusa_kambangan_fraction=np.array(0.80),
        coverage_west_terrain_fraction=np.array(0.50),
        coverage_full_radials_fraction=np.array(0.75),
        radar_site_covered=np.array(True),
        partial=np.array(True),
        empty=np.array(False),
    )

    loaded = static_maps.load_static_maps(path, azimuth_centers_deg=az, range_centers_km=rng)
    assert loaded is not None
    assert static_maps.is_active(loaded) is True
    assert static_maps.has_clutter_maps(loaded) is False
    assert loaded["partial"] is True
    assert loaded["radar_site_covered"] is True
    assert np.isclose(loaded["coverage_fraction"], covered.mean())
    assert np.isclose(loaded["coverage_nusa_kambangan_fraction"], 0.80)
    assert np.isclose(loaded["coverage_west_terrain_fraction"], 0.50)
    assert np.isclose(loaded["coverage_full_radials_fraction"], 0.75)
    assert np.array_equal(loaded["covered"], covered)
    assert np.isclose(loaded["beam_blockage"][0, 2, 1], 0.75)
    # Uncovered cells MUST be NaN on every elevation
    assert np.all(np.isnan(loaded["beam_blockage"][:, ~covered]))
    assert np.all(np.isfinite(loaded["beam_blockage"][:, covered]))
