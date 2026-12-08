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


def test_beam_height_uses_slant_range_at_high_elevation():
    from radar_products import qc

    elevation_deg = 20.5
    ground_range_km = 10.0
    slant_range_km = ground_range_km / np.cos(np.deg2rad(elevation_deg))
    expected_from_slant = beam_height_km(slant_range_km, elevation_deg, 0.0)
    wrong_from_ground = beam_height_km(ground_range_km, elevation_deg, 0.0)

    slice_data = {
        "elevation": elevation_deg,
        "azimuth_centers": np.array([0.0, 90.0, 180.0, 270.0]),
        "range_edges_km": np.array([0.0, 10.0, 20.0]),
        "field": np.ma.array([[25.0, 25.0]] * 4),
    }
    _sampled, heights = sample_slice_on_cartesian_grid(
        slice_data,
        np.array([[ground_range_km]]),
        np.array([[0.0]]),
        0.0,
        apply_height_filter=False,
        return_height=True,
    )
    assert heights[0, 0] == pytest.approx(expected_from_slant, abs=1e-6)
    assert heights[0, 0] - wrong_from_ground > 0.20

    # Polar QC _beam_height_km receives slant-range bin centres directly
    # (no cos(el) conversion). At 20 km slant and 20.5 deg, the old
    # ground-range bug underestimated height by ~447 m.
    qc_slice = {
        "elevation": elevation_deg,
        "range_edges_km": np.array([19.5, 20.5]),
    }
    qc_heights = qc._beam_height_km(qc_slice, 0.0)
    expected_20km = beam_height_km(20.0, elevation_deg, 0.0)
    wrong_20km = beam_height_km(20.0 * np.cos(np.deg2rad(elevation_deg)), elevation_deg, 0.0)
    assert qc_heights[0] == pytest.approx(expected_20km, abs=1e-6)
    assert qc_heights[0] - wrong_20km > 0.40
