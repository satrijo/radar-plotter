import numpy as np

from radar_products.config import CAPPI_HEIGHT_KM
from radar_products.products.cappi import (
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
