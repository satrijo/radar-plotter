import numpy as np
import pytest

from radar_products.processing import (
    beam_height_km,
    circular_row_coordinates,
    sample_slice_on_cartesian_grid,
)


def test_circular_azimuth_coordinates_cross_zero_seam():
    coords, order = circular_row_coordinates(np.array([359.0, 1.0]), np.array([0.0, 180.0]))
    assert order.tolist() == [1, 0]
    assert np.isfinite(coords).all()
    assert -1.0 < coords[0] < 0.0


def test_effective_earth_beam_height_is_finite_and_increases_with_range():
    heights = beam_height_km(np.array([10.0, 100.0]), 1.0, 0.1)
    assert np.isfinite(heights).all()
    assert heights[1] > heights[0]


def test_beam_height_matches_four_thirds_earth_reference():
    # 0.5 deg at 100 km is ~1.46 km, at 200 km ~4.1 km (Doviak & Zrnic).
    heights = beam_height_km(np.array([100.0, 200.0]), 0.5, 0.0)
    assert heights[0] == pytest.approx(1.46, abs=0.05)
    assert heights[1] == pytest.approx(4.1, abs=0.05)


def test_horizontal_resampling_is_linear_in_db():
    # Audit F-12: horizontal resampling interpolates dBZ values, NOT linear
    # Z. Two bins (10 and 20 dBZ) sampled halfway must give 15 dBZ in dB
    # (17.4 dBZ if interpolated in Z). This locks the documented behaviour;
    # the vertical CAPPI step is linear-in-Z by design, see
    # test_vertical_interpolation.
    slice_data = {
        "elevation": 0.0,
        "azimuth_centers": np.array([0.0, 90.0, 180.0, 270.0]),
        "range_edges_km": np.array([0.0, 1.0, 2.0]),
        "field": np.ma.array([[10.0, 20.0]] * 4),
    }
    sampled = sample_slice_on_cartesian_grid(
        slice_data,
        np.array([[1.0]]),
        np.array([[0.0]]),
        0.0,
    )
    assert sampled[0, 0] == pytest.approx(15.0, abs=0.01)
    assert abs(sampled[0, 0] - 17.4) > 1.0
