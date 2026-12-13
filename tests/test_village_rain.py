"""Tests for radar_products.village_rain (synthetic grids, no radar data)."""

import re
from types import SimpleNamespace

import numpy as np
import pytest
from shapely.geometry import Polygon

from radar_products.village_rain import (
    COARSE_FACTOR_DEFAULT,
    RAIN_DBZ_DEFAULT,
    build_observable_mask,
    coarsen_grid,
    format_whatsapp_report,
    grid_lon_lat,
    rain_category,
    score_villages,
    village_stats,
)

RADAR_LON = 109.036642
RADAR_LAT = -7.63541


def _box_polygon_from_km(x0, x1, y0, y1, radar_lon=RADAR_LON, radar_lat=RADAR_LAT):
    """Build a WGS84 polygon matching Cartesian box [x0, x1] x [y0, y1] (km)."""
    lon, lat = grid_lon_lat(
        np.array([x0, x1], dtype=float),
        np.array([y0, y1], dtype=float),
        radar_lon,
        radar_lat,
    )
    return Polygon(
        [
            (float(lon[0, 0]), float(lat[0, 0])),
            (float(lon[0, 1]), float(lat[0, 1])),
            (float(lon[1, 1]), float(lat[1, 1])),
            (float(lon[1, 0]), float(lat[1, 0])),
        ]
    )


def _cell_range_polygon(x_km, y_km, r0, r1, c0, c1):
    """Polygon strictly enclosing fine cells rows [r0..r1], cols [c0..c1]."""
    dx = float(x_km[1] - x_km[0])
    dy = float(y_km[1] - y_km[0])
    return _box_polygon_from_km(
        float(x_km[c0]) - dx / 2.0,
        float(x_km[c1]) + dx / 2.0,
        float(y_km[r0]) - dy / 2.0,
        float(y_km[r1]) + dy / 2.0,
    )


def _make_fine_axes(nx=30, ny=30, x0=10.0, y0=10.0, step=0.05):
    x_km = x0 + np.arange(nx, dtype=float) * step
    y_km = y0 + np.arange(ny, dtype=float) * step
    return x_km, y_km


def test_rain_category_boundaries():
    assert RAIN_DBZ_DEFAULT == 20.0
    assert rain_category(None) == "tidak hujan"
    assert rain_category(np.nan) == "tidak hujan"
    assert rain_category(19.9) == "tidak hujan"
    assert rain_category(20.0) == "ringan"
    assert rain_category(31.9) == "ringan"
    assert rain_category(32.0) == "sedang"
    assert rain_category(35.9) == "sedang"
    assert rain_category(36.0) == "lebat"
    assert rain_category(39.9) == "lebat"
    assert rain_category(40.0) == "sangat lebat"


def test_coarsen_grid_centres():
    assert COARSE_FACTOR_DEFAULT == 5
    x_km = np.arange(4, dtype=float)
    y_km = np.arange(4, dtype=float)
    cx, cy = coarsen_grid(x_km, y_km, 2)
    assert list(cx) == pytest.approx([0.5, 2.5])
    assert list(cy) == pytest.approx([0.5, 2.5])


def test_build_observable_mask_geometric():
    hole = np.array([[True, False], [False, False]])
    broken = np.array([[False, True], [False, False]])
    obs = build_observable_mask(hole, broken)
    assert obs.tolist() == [[False, False], [True, True]]


def test_village_stats_fine_counting_and_area_gate():
    x_km, y_km = _make_fine_axes(nx=30, ny=30)
    field = np.full((30, 30), 10.0, dtype=float)
    # 10x10 block (100 cells = 0.25 km^2) at 42.0 dBZ inside a 20x20 village
    # (400 observable cells = 1.0 km^2 -> small-village coverage gate 100/400 = 0.25).
    field[0:10, 0:10] = 42.0
    poly_small = _cell_range_polygon(x_km, y_km, 0, 19, 0, 19)
    stats = village_stats(poly_small, field, x_km, y_km, RADAR_LON, RADAR_LAT)
    assert stats is not None
    assert "n_cells" not in stats
    assert stats["n_obs"] == 400
    assert stats["n_rain"] == 100
    assert stats["n_blind"] == 0
    assert stats["coverage"] == pytest.approx(0.25)
    assert stats["max_dbz"] == pytest.approx(42.0)
    assert stats["core_dbz"] == pytest.approx(42.0)
    assert stats["category"] == "sangat lebat"
    assert stats["raining"] is True
    assert stats["centroid_fallback_used"] is False

    # Large village (20x25 = 500 > 400 obs cells) needs >= 0.25 km^2 (100 fine cells).
    field2 = np.full((30, 30), 10.0, dtype=float)
    field2[0:10, 0:10] = 36.0  # exactly 100 cells -> 0.25 km^2 -> raining
    poly_large = _cell_range_polygon(x_km, y_km, 0, 19, 0, 24)
    stats_pass = village_stats(poly_large, field2, x_km, y_km, RADAR_LON, RADAR_LAT)
    assert stats_pass["n_obs"] == 500
    assert stats_pass["n_rain"] == 100
    assert stats_pass["raining"] is True
    assert stats_pass["category"] == "lebat"

    # Drop 1 raining cell -> 99 cells = 0.2475 km^2 < 0.25 km^2 -> NOT raining.
    field2[0, 0] = 10.0
    stats_fail = village_stats(poly_large, field2, x_km, y_km, RADAR_LON, RADAR_LAT)
    assert stats_fail["n_rain"] == 99
    assert stats_fail["raining"] is False
    assert stats_fail["category"] == "tidak hujan"


def test_village_stats_no_observation():
    x_km, y_km = _make_fine_axes(nx=20, ny=20)
    field = np.full((20, 20), 30.0, dtype=float)
    # Far outside grid domain.
    poly_out = Polygon([(110.5, -7.6), (110.53, -7.6), (110.53, -7.57), (110.5, -7.57)])
    assert village_stats(poly_out, field, x_km, y_km, RADAR_LON, RADAR_LAT) is None

    # Inside grid domain, but 100% blind (cone + broken bracket) -> n_obs == 0 -> None.
    poly_in = _cell_range_polygon(x_km, y_km, 0, 9, 0, 9)
    hole = np.zeros((20, 20), dtype=bool)
    broken = np.zeros((20, 20), dtype=bool)
    hole[0:5, 0:10] = True
    broken[5:10, 0:10] = True
    assert (
        village_stats(
            poly_in,
            field,
            x_km,
            y_km,
            RADAR_LON,
            RADAR_LAT,
            hole_mask=hole,
            broken_bracket_mask=broken,
        )
        is None
    )


def test_masked_array_and_partially_nan_blocks():
    x_km, y_km = _make_fine_axes(nx=20, ny=20)
    raw = np.full((20, 20), 99.0, dtype=float)  # garbage under masked entries
    mask = np.ones((20, 20), dtype=bool)
    # Block (0, 0) [rows 0..9, cols 0..9]: 50 cells at 40 dBZ, 50 masked (clear air -> Z=0).
    raw[0:5, 0:10] = 40.0
    mask[0:5, 0:10] = False
    # Block (0, 1) [rows 0..9, cols 10..19]: 100% broken bracket (must be excluded).
    broken = np.zeros((20, 20), dtype=bool)
    broken[0:10, 10:20] = True
    field = np.ma.array(raw, mask=mask)

    poly = _cell_range_polygon(x_km, y_km, 0, 9, 0, 19)
    stats = village_stats(
        poly,
        field,
        x_km,
        y_km,
        RADAR_LON,
        RADAR_LAT,
        broken_bracket_mask=broken,
    )
    assert stats is not None
    # Masked garbage 99.0 must never leak.
    assert stats["max_dbz"] == pytest.approx(40.0)
    assert stats["n_obs"] == 100
    assert stats["n_blind"] == 100
    assert stats["n_rain"] == 50
    assert stats["coverage"] == pytest.approx(0.5)
    # 50 cells at 40 dBZ (Z=1e4) + 50 clear-air cells (Z=0) -> mean Z = 5000 -> 36.99 dBZ.
    expected_dbz = 10.0 * np.log10(5000.0)
    assert stats["core_dbz"] == pytest.approx(expected_dbz)
    assert stats["mean_dbz"] == pytest.approx(expected_dbz)
    assert stats["category"] == "lebat"
    assert stats["raining"] is True


def test_clear_air_village_kept_with_zero_coverage():
    x_km, y_km = _make_fine_axes(nx=20, ny=20)
    field = np.ma.masked_all((20, 20), dtype=float)
    cov_flag = np.full((20, 20), 255, dtype=np.uint8)  # COVERAGE_FLAG_NONE (clear air)
    poly = _cell_range_polygon(x_km, y_km, 0, 9, 0, 9)
    record = SimpleNamespace(
        geometry=poly,
        attributes={
            "NAME_4": "Purbalingga Kidul",
            "NAME_3": "Purbalingga",
            "NAME_2": "Purbalingga",
            "NAME_1": "Jawa Tengah",
        },
    )
    rows = score_villages(
        [record],
        field,
        x_km,
        y_km,
        RADAR_LON,
        RADAR_LAT,
        hole_mask=np.zeros((20, 20), dtype=bool),
        broken_bracket_mask=np.zeros((20, 20), dtype=bool),
        coverage_flag=cov_flag,
    )
    assert len(rows) == 1
    row = rows[0]
    assert row["kelurahan"] == "Purbalingga Kidul"
    assert row["n_obs"] == 100
    assert row["n_rain"] == 0
    assert row["coverage"] == 0.0
    assert row["raining"] is False
    assert row["category"] == "tidak hujan"
    assert row["max_dbz"] is None
    assert row["mean_dbz"] is None
    assert row["core_dbz"] is None


def test_single_raining_pixel_out_of_40_coverage_and_area_gate():
    x_km, y_km = _make_fine_axes(nx=20, ny=20)
    field = np.full((20, 20), np.nan, dtype=float)
    field[1, 1] = 50.0  # single fine pixel at 50 dBZ
    # 5 rows x 8 cols = 40 observable fine cells (contains 2 coarse centres).
    poly = _cell_range_polygon(x_km, y_km, 0, 4, 0, 7)
    stats = village_stats(poly, field, x_km, y_km, RADAR_LON, RADAR_LAT)
    assert stats is not None
    assert stats["n_obs"] == 40
    assert stats["n_rain"] == 1
    assert stats["coverage"] == pytest.approx(1 / 40)  # 0.025, not 1.0
    assert stats["max_dbz"] == pytest.approx(50.0)
    assert stats["raining"] is False
    assert stats["category"] == "tidak hujan"


def test_sub_250m_polygon_centroid_fallback():
    x_km, y_km = _make_fine_axes(nx=20, ny=20, x0=10.0, y0=10.0, step=0.05)
    field = np.full((20, 20), np.nan, dtype=float)
    # Coarse centres sit at indices 2 (10.10 km) and 7 (10.35 km).
    # Cell (4, 4) sits at (10.20, 10.20 km), midway between coarse centres.
    field[4, 4] = 35.0
    tiny_poly = _box_polygon_from_km(10.16, 10.24, 10.16, 10.24)  # 0.08 x 0.08 km
    stats = village_stats(tiny_poly, field, x_km, y_km, RADAR_LON, RADAR_LAT)
    assert stats is not None
    assert stats["centroid_fallback_used"] is True
    assert stats["n_obs"] == 1
    assert stats["n_rain"] == 1
    assert stats["coverage"] == pytest.approx(1.0)
    assert stats["max_dbz"] == pytest.approx(35.0)
    assert stats["core_dbz"] == pytest.approx(35.0)
    assert stats["raining"] is True
    assert stats["category"] == "sedang"


def test_linear_z_mean_over_observable_cells():
    x_km, y_km = _make_fine_axes(nx=15, ny=15)
    # 2 rows (2..3) x 5 cols (0..4) = 10 fine cells; contains coarse centre (2, 2).
    poly = _cell_range_polygon(x_km, y_km, 2, 3, 0, 4)

    # 1 cell at 50 dBZ + 9 cells at 0 dBZ -> linear-Z mean ~ 40.0 dBZ (not 5.0).
    field_zero = np.full((15, 15), 0.0, dtype=float)
    field_zero[2, 0] = 50.0
    stats_zero = village_stats(poly, field_zero, x_km, y_km, RADAR_LON, RADAR_LAT)
    assert stats_zero["n_obs"] == 10
    assert stats_zero["mean_dbz"] == pytest.approx(40.0, abs=1e-3)
    assert stats_zero["mean_dbz"] > 39.0

    # 1 cell at 50 dBZ + 9 clear-air NaN cells (Z=0) -> exact 40.0 dBZ (not 50.0).
    field_nan = np.full((15, 15), np.nan, dtype=float)
    field_nan[2, 0] = 50.0
    stats_nan = village_stats(poly, field_nan, x_km, y_km, RADAR_LON, RADAR_LAT)
    assert stats_nan["n_obs"] == 10
    assert stats_nan["mean_dbz"] == pytest.approx(40.0, abs=1e-6)


def test_provenance_propagation_and_se_sector():
    # SE sector: x = +20 km, y = -10 km -> azimuth ~116.6 deg (inside 75..175).
    x_se, y_se = _make_fine_axes(nx=15, ny=15, x0=20.0, y0=-10.0)
    field = np.full((15, 15), 30.0, dtype=float)
    hole = np.zeros((15, 15), dtype=bool)
    broken = np.zeros((15, 15), dtype=bool)
    cov_flag = np.zeros((15, 15), dtype=np.uint8)

    # Inside 10x10 polygon (rows 0..9, cols 0..9 = 100 cells):
    # - 15 cone cells (flag 2), 10 broken cells (flag 3) -> 25 blind, 75 obs
    # - 10 fallback_below (flag 1) + 5 fallback_above (flag 4) -> 15 fallback
    hole[0:3, 0:5] = True
    cov_flag[0:3, 0:5] = 2
    broken[3:5, 0:5] = True
    cov_flag[3:5, 0:5] = 3
    cov_flag[5:7, 0:5] = 1
    cov_flag[7:8, 0:5] = 4

    poly_se = _cell_range_polygon(x_se, y_se, 0, 9, 0, 9)
    stats_se = village_stats(
        poly_se,
        field,
        x_se,
        y_se,
        RADAR_LON,
        RADAR_LAT,
        hole_mask=hole,
        broken_bracket_mask=broken,
        coverage_flag=cov_flag,
    )
    assert stats_se is not None
    assert stats_se["n_obs"] == 75
    assert stats_se["n_blind"] == 25
    assert stats_se["n_fallback"] == 15
    assert stats_se["fallback_share"] == pytest.approx(15 / 75)
    assert stats_se["blind_share"] == pytest.approx(25 / 100)
    assert 75.0 <= stats_se["azimuth_deg"] <= 175.0
    assert stats_se["se_sector"] is True
    assert stats_se["range_km"] == pytest.approx(np.hypot(20.225, -9.775), rel=0.02)

    # WSW sector (like Ujunggagak/Panikel): x = -18 km, y = -5 km -> az ~254 deg.
    x_wsw, y_wsw = _make_fine_axes(nx=15, ny=15, x0=-18.0, y0=-5.0)
    poly_wsw = _cell_range_polygon(x_wsw, y_wsw, 0, 9, 0, 9)
    stats_wsw = village_stats(poly_wsw, field, x_wsw, y_wsw, RADAR_LON, RADAR_LAT)
    assert stats_wsw is not None
    assert 240.0 <= stats_wsw["azimuth_deg"] <= 265.0
    assert stats_wsw["se_sector"] is False


def test_format_whatsapp_report_groups_by_kabupaten():
    rows = [
        {
            "kelurahan": "Selandaka",
            "kecamatan": "K1",
            "kabupaten": "Banyumas",
            "provinsi": "Jawa Tengah",
            "core_dbz": 40.2,
            "max_dbz": 45.0,
            "mean_dbz": 30.0,
            "coverage": 0.64,
            "category": "lebat",
            "raining": True,
            "se_sector": True,
        },
        {
            "kelurahan": "B",
            "kecamatan": "K1",
            "kabupaten": "Banyumas",
            "provinsi": "Jawa Tengah",
            "core_dbz": 25.0,
            "max_dbz": 28.0,
            "mean_dbz": 22.0,
            "coverage": 0.30,
            "category": "ringan",
            "raining": True,
            "se_sector": False,
        },
        {
            "kelurahan": "C",
            "kecamatan": "K2",
            "kabupaten": "Cilacap",
            "provinsi": "Jawa Tengah",
            "core_dbz": 15.0,
            "max_dbz": 15.0,
            "mean_dbz": 12.0,
            "coverage": 0.0,
            "category": "tidak hujan",
            "raining": False,
            "se_sector": False,
        },
    ]
    text = format_whatsapp_report(rows, "10 Des 2026 10:00 UTC / 17:00 WIB")
    assert "2 kelurahan hujan dari 3 kelurahan teramati" in text
    assert "Rosenfeld Tropical" in text
    assert "BMKG" in text
    assert "10 menit" in text
    assert "Sektor SE RFI (az 75–175°): 1 kelurahan hujan." in text
    assert "*Banyumas (2 kelurahan)*" in text
    assert "K1 (2): Selandaka (lebat 40,2, 64%), B (ringan 25,0, 30%)" in text
    # Village C does not rain, so its kecamatan must not be listed.
    assert "K2" not in text


def test_format_whatsapp_report_observed_count():
    rows = [
        {
            "kelurahan": "A",
            "kecamatan": "K1",
            "kabupaten": "Banyumas",
            "provinsi": "Jawa Tengah",
            "core_dbz": 45.0,
            "max_dbz": 48.0,
            "mean_dbz": 30.0,
            "coverage": 0.5,
            "category": "sangat lebat",
            "raining": True,
            "se_sector": False,
        },
    ]
    text = format_whatsapp_report(rows, "label", total_in_domain=4000, observed=1850)
    assert "1 kelurahan hujan dari 1850 kelurahan teramati" in text
    assert "shapefile domain: 4000" in text
    assert "Sektor SE RFI (az 75–175°): 0 kelurahan hujan." in text


def test_format_whatsapp_report_no_category_number_contradiction():
    # Values right below old and new category boundaries must never display a
    # rounded number that contradicts their assigned category.
    samples = [
        ("V1", 29.82),
        ("V2", 33.85),
        ("V3", 33.96),
        ("V4", 38.97),
        ("V5", 39.56),
        ("V6", 43.98),
        ("V7", 44.04),
    ]
    rows = [
        {
            "kelurahan": name,
            "kecamatan": "KecTest",
            "kabupaten": "KabTest",
            "provinsi": "Jawa Tengah",
            "core_dbz": val,
            "max_dbz": val,
            "mean_dbz": val,
            "coverage": 0.5,
            "category": rain_category(val),
            "raining": True,
            "se_sector": False,
        }
        for name, val in samples
    ]
    text = format_whatsapp_report(rows, "scan")
    assert "V1 (ringan 29,8, 50%)" in text
    assert "V2 (sedang 33,9, 50%)" in text
    assert "V3 (sedang 34,0, 50%)" in text
    assert "V4 (lebat 39,0, 50%)" in text
    assert "V5 (lebat 39,6, 50%)" in text
    assert "V6 (sangat lebat 44,0, 50%)" in text
    assert "V7 (sangat lebat 44,0, 50%)" in text

    # Every displayed (category, dBZ) pair must be mutually consistent.
    matches = re.findall(r"\((sangat lebat|lebat|sedang|ringan) (\d+,\d), \d+%\)", text)
    assert len(matches) == len(samples)
    for cat, dbz_str in matches:
        displayed_val = float(dbz_str.replace(",", "."))
        assert rain_category(displayed_val) == cat


def test_core_dbz_ignores_boundary_block_sliver():
    x_km, y_km = _make_fine_axes(nx=30, ny=30)
    field = np.full((30, 30), 10.0, dtype=float)
    # Interior 10x10 block (rows 0..9, cols 0..9) at 30 dBZ.
    field[0:10, 0:10] = 30.0
    # 1-cell sliver of the neighbouring block (rows 0..9, cols 10..19) at 55 dBZ.
    field[5, 10] = 55.0
    # Polygon rows 0..9, cols 0..10: 100 cells of the 30 dBZ block + 1 sliver cell.
    poly = _cell_range_polygon(x_km, y_km, 0, 9, 0, 10)
    stats = village_stats(poly, field, x_km, y_km, RADAR_LON, RADAR_LAT)
    assert stats is not None
    assert stats["n_obs"] == 110
    assert stats["max_dbz"] == pytest.approx(55.0)
    # The 1-cell sliver block (1 raining cell < 5) must not set core_dbz,
    # even though the strip holds 10 observable cells.
    assert stats["core_dbz"] == pytest.approx(30.0)
    assert stats["category"] == "ringan"  # 30 dBZ is in the [20, 32) ringan tier


def test_strong_core_or_clause_slarang_case():
    x_km, y_km = _make_fine_axes(nx=30, ny=30)
    # Large village: rows 0..19, cols 0..24 = 500 observable cells (> 400).
    poly = _cell_range_polygon(x_km, y_km, 0, 19, 0, 24)

    # (a) Slarang case: 100 cells at 44.6 dBZ (one full 0.5 km block) + 50 cells
    # at 30 dBZ -> n_rain = 150 (0.375 km2 >= 0.25 km2), core 44.6 -> raining.
    field = np.full((30, 30), 10.0, dtype=float)
    field[0:10, 0:10] = 44.6
    field[0:5, 10:20] = 30.0
    stats = village_stats(poly, field, x_km, y_km, RADAR_LON, RADAR_LAT)
    assert stats["n_obs"] == 500
    assert stats["n_rain"] == 150
    assert stats["core_dbz"] == pytest.approx(44.6)
    assert stats["raining"] is True
    assert stats["category"] == "sangat lebat"

    # (b) Same core but only 99 raining cells (0.2475 km2 < 0.25 km2) -> NOT raining.
    field2 = np.full((30, 30), 10.0, dtype=float)
    field2[0:10, 0:10] = 44.6
    field2[9, 9] = 10.0
    stats2 = village_stats(poly, field2, x_km, y_km, RADAR_LON, RADAR_LAT)
    assert stats2["n_rain"] == 99
    assert stats2["core_dbz"] == pytest.approx(44.56, abs=0.05)
    assert stats2["raining"] is False
    assert stats2["category"] == "tidak hujan"

    # (c) 90 raining cells (0.225 km2 < 0.25) and core 38.0 (< 40.0
    # strong-core) -> NOT raining.
    field3 = np.full((30, 30), 10.0, dtype=float)
    field3[0:9, 0:10] = 38.0
    stats3 = village_stats(poly, field3, x_km, y_km, RADAR_LON, RADAR_LAT)
    assert stats3["n_rain"] == 90
    assert stats3["core_dbz"] == pytest.approx(37.54, abs=0.05)
    assert stats3["raining"] is False
    assert stats3["category"] == "tidak hujan"


def test_patchy_sub20_core_never_prints_ringan():
    x_km, y_km = _make_fine_axes(nx=30, ny=30)
    # 20x20 village = 400 observable cells. Each of its four 10x10 blocks has
    # 25 cells at 24 dBZ (25% of the block) and 75 clear-air NaN cells (Z=0),
    # so every block mean is ~17.98 dBZ and core_dbz < 20 dBZ.
    field = np.full((30, 30), np.nan, dtype=float)
    for r0, c0 in ((0, 0), (0, 10), (10, 0), (10, 10)):
        field[r0:r0 + 5, c0:c0 + 5] = 24.0
    poly = _cell_range_polygon(x_km, y_km, 0, 19, 0, 19)
    stats = village_stats(poly, field, x_km, y_km, RADAR_LON, RADAR_LAT)
    assert stats is not None
    assert stats["n_obs"] == 400
    assert stats["n_rain"] == 100
    assert stats["coverage"] == pytest.approx(0.25)
    assert stats["core_dbz"] == pytest.approx(17.98, abs=0.05)
    # Small-village coverage gate passes, but the core sits below the tier
    # scale, so the village must NOT be reported as raining (no "(ringan 18,0, ...)" line).
    assert stats["raining"] is False
    assert stats["category"] == "tidak hujan"

    record = SimpleNamespace(
        geometry=poly,
        attributes={
            "NAME_4": "Patchy",
            "NAME_3": "KecTest",
            "NAME_2": "KabTest",
            "NAME_1": "Jawa Tengah",
        },
    )
    rows = score_villages([record], field, x_km, y_km, RADAR_LON, RADAR_LAT)
    assert len(rows) == 1
    text = format_whatsapp_report(rows, "scan")
    assert "Patchy" not in text
    assert "(ringan 18,0" not in text


def test_fragmented_village_kept_with_partial_blocks():
    # Kamal regression (10 Dec 2026 10:00 UTC scan): a village that is 86%
    # blind has its rain spread over partial 10x10 blocks of 12-24 observable
    # cells each. An observable-only floor of 25 excluded every raining block
    # and dropped a village with 45 raining cells at 41% coverage. The dual
    # rule (>= 10 observable AND >= 5 raining cells per block) keeps those
    # real partial blocks while still excluding 1-5 cell slivers
    # (see test_core_dbz_ignores_boundary_block_sliver).
    x_km, y_km = _make_fine_axes(nx=30, ny=30)
    field = np.full((30, 30), 10.0, dtype=float)
    broken = np.zeros((30, 30), dtype=bool)
    # Start fully broken inside the 20x20 polygon, then open the observable cells.
    broken[0:20, 0:20] = True

    def _open(rows, cols):
        for r in rows:
            for c in cols:
                broken[r, c] = False

    # Block (0,0): 12 observable cells, 11 at 24 dBZ, 1 at 10 dBZ.
    _open(range(0, 3), range(0, 4))
    field[0:3, 0:4] = 24.0
    field[2, 3] = 10.0
    # Block (0,1): 20 observable cells, 18 at 24 dBZ, 2 at 10 dBZ.
    _open(range(0, 5), range(10, 14))
    field[0:5, 10:14] = 24.0
    field[4, 12] = 10.0
    field[4, 13] = 10.0
    # Block (1,0): 24 observable cells, 18 at 24 dBZ, 6 at 10 dBZ.
    _open(range(10, 14), range(0, 6))
    field[10:14, 0:6] = 24.0
    field[13, 0:6] = 10.0
    # Block (1,1): 36 observable cells, 1 at 24 dBZ, 35 at 10 dBZ (mostly dry).
    _open(range(10, 16), range(10, 16))
    field[10, 10] = 24.0

    poly = _cell_range_polygon(x_km, y_km, 0, 19, 0, 19)
    stats = village_stats(
        poly,
        field,
        x_km,
        y_km,
        RADAR_LON,
        RADAR_LAT,
        broken_bracket_mask=broken,
    )
    assert stats is not None
    assert stats["n_obs"] == 92
    assert stats["n_rain"] == 48
    assert stats["coverage"] == pytest.approx(48 / 92)
    # Max block mean is block (0,0): (11 x 10^2.4 + 10) / 12 -> ~23.64 dBZ.
    assert stats["core_dbz"] == pytest.approx(23.64, abs=0.05)
    assert stats["raining"] is True
    assert stats["category"] == "ringan"
