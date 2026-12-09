import numpy as np

from radar_products.config import CAPPI_HEIGHT_KM
from radar_products.products.cappi import (
    COVERAGE_FLAG_BRACKETED,
    COVERAGE_FLAG_CONE_OF_SILENCE,
    COVERAGE_FLAG_FALLBACK_ABOVE_PCAPPI,
    COVERAGE_FLAG_FALLBACK_BELOW,
    COVERAGE_FLAG_NONE,
    COVERAGE_FLAG_QC_BROKEN_BRACKET,
    build_cappi,
    build_coverage_flag,
    compute_broken_bracket_mask,
    coverage_fractions,
    geometric_hole_mask,
    vertical_interpolate_to_height,
)


def test_dbz_vertical_interpolation_is_linear_in_reflectivity():
    sampled = np.array([[[0.0]], [[10.0]]])
    heights = np.array([[[1.0]], [[3.0]]])
    value = vertical_interpolate_to_height(sampled, heights, 2.0, field_name="dBZ")
    expected = 10.0 * np.log10((1.0 + 10.0) / 2.0)
    assert np.isclose(value[0, 0], expected)


def test_phidp_interpolation_crosses_zero_seam():
    sampled = np.array([[[359.0]], [[1.0]]])
    heights = np.array([[[1.0]], [[3.0]]])
    value = vertical_interpolate_to_height(sampled, heights, 2.0, field_name="PhiDP")
    assert np.isclose(value[0, 0], 0.0) or np.isclose(value[0, 0], 360.0)


def test_pcappi_returns_nearest_fallback_provenance():
    sampled = np.array([[[5.0]], [[np.nan]]])
    heights = np.array([[[1.0]], [[3.0]]])
    value, fallback, bracketed = vertical_interpolate_to_height(sampled, heights, 2.0, field_name="dBZ", allow_nearest_fallback=True, return_provenance=True)
    assert value[0, 0] == 5.0
    assert fallback[0, 0]
    assert not bracketed[0, 0]


def test_cappi_target_height_is_1_5_km():
    assert CAPPI_HEIGHT_KM == 1.5


def test_below_only_fallback_fills_far_range():
    # Target 1.5 km sits below the lowest beam (2.0 km): far range, the
    # lowest available beam is the honest fallback.
    sampled = np.array([[[5.0]], [[10.0]]])
    heights = np.array([[[2.0]], [[3.0]]])
    value, fallback, bracketed = vertical_interpolate_to_height(
        sampled, heights, 1.5, field_name="dBZ",
        fallback_mode="below_only", return_provenance=True)
    assert value[0, 0] == 5.0
    assert fallback[0, 0]
    assert not bracketed[0, 0]


def test_below_only_fallback_never_fills_cone_of_silence():
    # Target 1.5 km sits above the highest beam (1.0 km): cone of silence,
    # must stay missing -- never filled with the top beam.
    sampled = np.array([[[5.0]], [[10.0]]])
    heights = np.array([[[0.5]], [[1.0]]])
    value, fallback, bracketed = vertical_interpolate_to_height(
        sampled, heights, 1.5, field_name="dBZ",
        fallback_mode="below_only", return_provenance=True)
    assert not np.isfinite(value[0, 0])
    assert not fallback[0, 0]
    assert not bracketed[0, 0]


def test_below_only_fallback_does_not_fill_qc_broken_bracket():
    # Lower gate QC-masked, upper finite, target between them: the bracket
    # is broken, and the target is above the lowest beam, so no fallback.
    sampled = np.array([[[np.nan]], [[10.0]]])
    heights = np.array([[[1.0]], [[3.0]]])
    value, fallback, bracketed = vertical_interpolate_to_height(
        sampled, heights, 2.0, field_name="dBZ",
        fallback_mode="below_only", return_provenance=True)
    assert not np.isfinite(value[0, 0])
    assert not fallback[0, 0]


def test_geometric_hole_mask_marks_cone_only_where_observed():
    heights = np.array([[[0.5]], [[1.0]]])
    observed = np.array([[[10.0]], [[12.0]]])
    assert geometric_hole_mask(heights, observed, 1.5)[0, 0]
    assert not geometric_hole_mask(heights, observed, 0.75)[0, 0]
    unobserved = np.array([[[np.nan]], [[np.nan]]])
    assert not geometric_hole_mask(heights, unobserved, 1.5)[0, 0]


def test_hole_fraction_uses_whole_grid_denominator():
    # Regression: hole cells are missing by definition, so measuring the
    # hole share over finite cells would always report 0%.
    field = np.array([[10.0, np.nan], [np.nan, np.nan]])
    fallback = np.zeros((2, 2), dtype=bool)
    bracketed = np.array([[True, False], [False, False]])
    hole = np.array([[False, True], [True, True]])
    fractions = coverage_fractions(field, fallback, bracketed, hole)
    assert fractions["hole_fraction"] == 0.75
    assert fractions["bracketed_fraction"] == 1.0
    assert fractions["fallback_fraction"] == 0.0


def test_cappi_hole_mask_visible_in_clear_air():
    # Cone-of-silence disc must remain visible in clear air / QC-masked columns
    # when radar range bounds are supplied ("no data must never look like no rain").
    heights = np.array([[[0.5, 0.5]], [[1.0, 1.0]]])
    clear_air = np.array([[[np.nan, np.nan]], [[np.nan, np.nan]]])
    ground_range = np.array([[2.0, 15.0]])
    hole = geometric_hole_mask(
        heights,
        clear_air,
        1.5,
        ground_range_km=ground_range,
        max_stop_range_km=10.0,
    )
    assert bool(hole[0, 0]) is True
    assert bool(hole[0, 1]) is False

    # End-to-end clear-air build_cappi derives the cone disc from 4/3-Earth
    # slant-range geometry (post-P0.1: ~3.88 km at 20.5 deg, 1.5 km, alt 50 m).
    def _empty_slice(elev, fill_value=np.nan):
        arr = np.full((36, 40), fill_value, dtype=float)
        return {
            "elevation": elev,
            "field_name": "dBZ",
            "field": np.ma.masked_invalid(arr),
            "azimuth_centers": np.arange(36, dtype=float) * 10.0,
            "range_edges_km": np.arange(41, dtype=float) * 0.25,
            "stop_range_km": 10.0,
            "metadata": {},
        }

    site = {"name": "Cilacap", "lat": -7.63541, "lon": 109.036642, "alt_km": 0.05}
    clear_slices = [_empty_slice(0.5), _empty_slice(20.5)]
    cappi = build_cappi(clear_slices, 0.5, "2026-12-07 07:40:00-07:46:00 UTC", site, 1.5, pseudo=False)
    assert cappi["hole_mask"].any()
    assert cappi["hole_fraction"] > 0.0
    xg, yg = np.meshgrid(cappi["x_km"], cappi["y_km"])
    rg = np.hypot(xg, yg)
    max_hole_r = float(np.max(rg[cappi["hole_mask"]]))
    assert 3.5 <= max_hole_r <= 4.0
    assert np.all(cappi["coverage_flag"][cappi["hole_mask"]] == COVERAGE_FLAG_CONE_OF_SILENCE)

    # PCAPPI with echo in the highest beam fills the cone as fallback_above_pcappi
    # and never marks filled pixels as hole_mask ("no data").
    echo_slices = [_empty_slice(0.5, fill_value=25.0), _empty_slice(20.5, fill_value=25.0)]
    pcappi = build_cappi(echo_slices, 0.5, "2026-12-07 07:40:00-07:46:00 UTC", site, 1.5, pseudo=True)
    assert not np.any(pcappi["hole_mask"] & ~np.ma.getmaskarray(pcappi["field"]))
    assert np.any(pcappi["coverage_flag"] == COVERAGE_FLAG_FALLBACK_ABOVE_PCAPPI)

    # QC-broken bracket (raw volume brackets target, QC'd volume does not) is flagged explicitly.
    h2 = np.array([[[1.0, 2.0, 0.5, 1.0, 0.5]], [[3.0, 3.0, 1.0, 3.0, 1.0]]])
    # Cols: 0=bracketed, 1=fallback_below, 2=cone_of_silence, 3=qc_broken_bracket, 4=fallback_above_pcappi
    bracketed_raw = np.array([[True, False, False, True, False]])
    bracketed = np.array([[True, False, False, False, False]])
    fallback = np.array([[False, True, False, False, True]])
    hole2 = np.array([[False, False, True, False, False]])
    broken = compute_broken_bracket_mask(bracketed_raw, bracketed, fallback, hole2)
    assert broken.tolist() == [[False, False, False, True, False]]
    flag = build_coverage_flag(h2, 1.5, bracketed, fallback, hole2, broken)
    assert flag.tolist() == [[
        COVERAGE_FLAG_BRACKETED,
        COVERAGE_FLAG_FALLBACK_BELOW,
        COVERAGE_FLAG_CONE_OF_SILENCE,
        COVERAGE_FLAG_QC_BROKEN_BRACKET,
        COVERAGE_FLAG_FALLBACK_ABOVE_PCAPPI,
    ]]
    empty_flag = build_coverage_flag(
        np.array([[[1.0]], [[3.0]]]),
        1.5,
        np.array([[False]]),
        np.array([[False]]),
        np.array([[False]]),
        np.array([[False]]),
    )
    assert empty_flag[0, 0] == COVERAGE_FLAG_NONE


def test_single_finite_gate_in_one_sweep_is_not_broken_bracket():
    # Regression for 07:40 false-positive shape: a single finite gate in one
    # sweep with NaN elsewhere is NOT bracketed in the raw volume and must not
    # be flagged as qc_broken_bracket (neither directly nor via build_cappi).
    heights = np.array([[[1.0]], [[3.0]]])
    single_sweep = np.array([[[12.0]], [[np.nan]]])
    _, _, bracketed_raw = vertical_interpolate_to_height(
        single_sweep, heights, 1.5, field_name="dBZ",
        fallback_mode="none", return_provenance=True,
    )
    _, fallback, bracketed_qc = vertical_interpolate_to_height(
        single_sweep, heights, 1.5, field_name="dBZ",
        fallback_mode="below_only", return_provenance=True,
    )
    hole = np.zeros_like(bracketed_qc, dtype=bool)
    broken = compute_broken_bracket_mask(bracketed_raw, bracketed_qc, fallback, hole)
    assert not bool(bracketed_raw[0, 0])
    assert not bool(broken[0, 0])

    def _slice_with_data(elev, arr):
        return {
            "elevation": elev,
            "field_name": "dBZ",
            "field": np.ma.masked_invalid(arr),
            "azimuth_centers": np.arange(36, dtype=float) * 10.0,
            "range_edges_km": np.arange(41, dtype=float) * 0.25,
            "stop_range_km": 10.0,
            "metadata": {},
        }

    low_arr = np.full((36, 40), np.nan, dtype=float)
    low_arr[0, 24] = 12.0  # Single surviving weak gate at ~6.1 km, az 0 deg.
    high_arr = np.full((36, 40), np.nan, dtype=float)
    site = {"name": "Cilacap", "lat": -7.63541, "lon": 109.036642, "alt_km": 0.05}
    cappi = build_cappi(
        [_slice_with_data(0.5, low_arr), _slice_with_data(20.5, high_arr)],
        0.5,
        "2026-12-07 07:40:00-07:46:00 UTC",
        site,
        1.5,
        pseudo=False,
    )
    assert cappi["broken_bracket_fraction"] == 0.0
    assert not np.any(cappi["broken_bracket_mask"])
    assert not np.any(cappi["coverage_flag"] == COVERAGE_FLAG_QC_BROKEN_BRACKET)


def test_wide_bracket_gap_is_not_interpolated():
    # Regression for the 9 Dec 2026 07:30 UTC sea-spike phantom: a strong
    # gate at the lowest beam (75.9 dBZ at 0.22 km) and a noise gate at the
    # top beam (-11.12 dBZ at 6.71 km), nothing in between -- 10 elevation
    # steps apart. Interpolating across that gap produced a phantom
    # 74.95 dBZ at 1.5 km. With the bracket guard the cell must stay
    # unbracketed; without the guard the old (phantom) behaviour is
    # reproduced, documenting what the guard prevents.
    heights = np.array([[[0.22]], [[0.47]], [[0.75]], [[1.09]], [[1.49]],
                        [[1.99]], [[2.6]], [[3.3]], [[4.12]], [[5.11]],
                        [[6.71]]])
    sampled = np.array([[[75.9]], [[np.nan]], [[np.nan]], [[np.nan]],
                        [[np.nan]], [[np.nan]], [[np.nan]], [[np.nan]],
                        [[np.nan]], [[np.nan]], [[-11.12]]])
    value, fallback, bracketed = vertical_interpolate_to_height(
        sampled, heights, 1.5, field_name="dBZ",
        fallback_mode="below_only", return_provenance=True,
        max_bracket_gap_steps=2)
    assert not np.isfinite(value[0, 0])
    assert not bracketed[0, 0]
    assert not fallback[0, 0]
    # No guard: the phantom returns (documents the bug being fixed).
    value_old, _, bracketed_old = vertical_interpolate_to_height(
        sampled, heights, 1.5, field_name="dBZ",
        fallback_mode="below_only", return_provenance=True)
    assert bracketed_old[0, 0]
    assert np.isclose(value_old[0, 0], 74.95, atol=0.05)


def test_bracket_gap_of_two_steps_still_interpolates():
    # One intermediate elevation missing/null is tolerated: the bracket
    # spans 2 steps (lower at step 0, upper at step 2).
    heights = np.array([[[1.0]], [[2.0]], [[3.0]]])
    sampled = np.array([[[0.0]], [[np.nan]], [[10.0]]])
    value, fallback, bracketed = vertical_interpolate_to_height(
        sampled, heights, 2.0, field_name="dBZ",
        fallback_mode="below_only", return_provenance=True,
        max_bracket_gap_steps=2)
    assert bracketed[0, 0]
    expected = 10.0 * np.log10((1.0 + 10.0) / 2.0)
    assert np.isclose(value[0, 0], expected)


def test_wide_bracket_in_well_sampled_column_still_interpolates():
    # A wide bracket (3 steps) in a column observed at 5 elevations is
    # real echo whose low sweeps are null where the echo base is high --
    # it must keep interpolating. Regression for 8 Dec 2026 07:40 UTC,
    # where the first bracket guard (steps only) hatched genuine
    # convective columns up to 47 dBZ. The phantom (2 finite elevations)
    # stays refused; the support exemption is what separates them.
    heights = np.array([[[0.5]], [[1.0]], [[1.4]], [[1.8]], [[2.6]], [[3.0]], [[3.5]]])
    sampled = np.array([[[0.0]], [[5.0]], [[np.nan]], [[np.nan]], [[10.0]], [[20.0]], [[30.0]]])
    value, fallback, bracketed = vertical_interpolate_to_height(
        sampled, heights, 2.0, field_name="dBZ",
        fallback_mode="below_only", return_provenance=True,
        max_bracket_gap_steps=2, min_bracket_support=5)
    assert bracketed[0, 0]
    expected = 10.0 * np.log10(0.375 * 10.0 ** 0.5 + 0.625 * 10.0 ** 1.0)
    assert np.isclose(value[0, 0], expected)
    # Same geometry with only 2 finite elevations in the column: refused.
    sampled_sparse = np.array([[[0.0]], [[np.nan]], [[np.nan]], [[np.nan]], [[10.0]], [[np.nan]], [[np.nan]]])
    value_sparse, _, bracketed_sparse = vertical_interpolate_to_height(
        sampled_sparse, heights, 2.0, field_name="dBZ",
        fallback_mode="below_only", return_provenance=True,
        max_bracket_gap_steps=2, min_bracket_support=5)
    assert not bracketed_sparse[0, 0]
    assert not np.isfinite(value_sparse[0, 0])


def test_bracket_gap_of_three_steps_is_refused():
    # Lower at step 0, upper at step 3: gap 3 > 2, refused.
    heights = np.array([[[1.0]], [[1.5]], [[2.5]], [[3.0]]])
    sampled = np.array([[[0.0]], [[np.nan]], [[np.nan]], [[10.0]]])
    value, fallback, bracketed = vertical_interpolate_to_height(
        sampled, heights, 2.0, field_name="dBZ",
        fallback_mode="below_only", return_provenance=True,
        max_bracket_gap_steps=2)
    assert not np.isfinite(value[0, 0])
    assert not bracketed[0, 0]
    assert not fallback[0, 0]


def test_cappi_bracket_guard_flags_phantom_cell_as_broken_bracket():
    # End-to-end version of the 9 Dec 2026 phantom: four-slice volume where
    # only the lowest (5 deg) and highest (30 deg) sweeps carry data, so the
    # bracket at the target cell spans 3 elevation steps. The raw volume
    # brackets (no guard on the raw call), the guarded QC'd volume does
    # not, so the cell must be flagged broken bracket (amber) and carry no
    # interpolated value. Geometry mirrors
    # test_qc_masked_bracketing_sweep_flags_exact_broken_bracket_cell:
    # stop_range_km=5.0, grid_resolution_km=2.0 -> 5x5 grid, target cell
    # (x=0, y=4) at r=4 km, az=0 deg; beam heights there are ~0.35 km at
    # 5 deg and ~2.0 km at 30 deg, bracketing the 1.5 km target.
    range_edges = np.arange(13, dtype=float) * 0.5  # 0.0..6.0 km
    az_centers = np.arange(36, dtype=float) * 10.0

    def _slice(elev, fill_value):
        arr = np.full((36, 12), fill_value, dtype=float)
        return {
            "elevation": elev,
            "field_name": "dBZ",
            "field": np.ma.masked_invalid(arr),
            "azimuth_centers": az_centers,
            "range_edges_km": range_edges,
            "stop_range_km": 5.0,
            "metadata": {},
        }

    slices = [
        _slice(5.0, 25.0),
        _slice(15.0, np.nan),
        _slice(25.0, np.nan),
        _slice(30.0, 25.0),
    ]
    site = {"name": "Cilacap", "lat": -7.63541, "lon": 109.036642, "alt_km": 0.05}
    cappi = build_cappi(
        slices,
        2.0,
        "2026-12-07 07:40:00-07:46:00 UTC",
        site,
        1.5,
        pseudo=False,
    )

    iy = int(np.where(np.isclose(cappi["y_km"], 4.0))[0][0])
    ix = int(np.where(np.isclose(cappi["x_km"], 0.0))[0][0])
    assert not np.isfinite(np.ma.filled(cappi["field"], np.nan)[iy, ix])
    assert bool(cappi["broken_bracket_mask"][iy, ix])
    assert int(cappi["coverage_flag"][iy, ix]) == COVERAGE_FLAG_QC_BROKEN_BRACKET
    assert cappi["broken_bracket_fraction"] > 0.0


def test_qc_masked_bracketing_sweep_flags_exact_broken_bracket_cell():
    # End-to-end true positive: two-slice volume where RAW brackets (both
    # slices finite in raw), but QC masks the lower sweep at exactly one cell.
    # Grid: stop_range_km=5.0, grid_resolution_km=2.0 -> 5x5 grid with centers
    # at [-4, -2, 0, 2, 4] km. Target cell (x=0, y=4) is at r=4 km, az=0 deg:
    # at 5 deg beam height is ~0.40 km (<1.5), at 30 deg ~2.36 km (>1.5).
    range_edges = np.arange(13, dtype=float) * 0.5  # 0.0..6.0 km (bin centers 0.25..5.75)
    az_centers = np.arange(36, dtype=float) * 10.0

    raw_low = np.full((36, 12), 25.0, dtype=float)
    qc_mask_low = np.zeros_like(raw_low, dtype=bool)
    # Slant range at (x=0, y=4), elev=5 deg is 4/cos(5 deg) ~= 4.015 km, which
    # falls between bin 7 (3.75 km) and bin 8 (4.25 km) on ray 0 (az=0 deg).
    qc_mask_low[0, 7:9] = True
    field_low = np.ma.masked_where(qc_mask_low, np.ma.masked_invalid(raw_low))

    raw_high = np.full((36, 12), 25.0, dtype=float)
    field_high = np.ma.masked_invalid(raw_high)

    slices = [
        {
            "elevation": 5.0,
            "field_name": "dBZ",
            "field": field_low,
            "azimuth_centers": az_centers,
            "range_edges_km": range_edges,
            "stop_range_km": 5.0,
            "metadata": {},
        },
        {
            "elevation": 30.0,
            "field_name": "dBZ",
            "field": field_high,
            "azimuth_centers": az_centers,
            "range_edges_km": range_edges,
            "stop_range_km": 5.0,
            "metadata": {},
        },
    ]
    site = {"name": "Cilacap", "lat": -7.63541, "lon": 109.036642, "alt_km": 0.05}
    cappi = build_cappi(
        slices,
        2.0,
        "2026-12-07 07:40:00-07:46:00 UTC",
        site,
        1.5,
        pseudo=False,
    )

    iy = int(np.where(np.isclose(cappi["y_km"], 4.0))[0][0])
    ix = int(np.where(np.isclose(cappi["x_km"], 0.0))[0][0])
    expected_mask = np.zeros(cappi["broken_bracket_mask"].shape, dtype=bool)
    expected_mask[iy, ix] = True

    assert cappi["broken_bracket_fraction"] > 0.0
    assert np.isclose(cappi["broken_bracket_fraction"], 1.0 / expected_mask.size)
    assert np.array_equal(cappi["broken_bracket_mask"], expected_mask)
    assert np.array_equal(
        cappi["coverage_flag"] == COVERAGE_FLAG_QC_BROKEN_BRACKET,
        expected_mask,
    )
