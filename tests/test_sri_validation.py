import numpy as np
import pytest

from radar_products.products.sri import build_sri


def test_sri_rejects_non_reflectivity_source_field():
    with pytest.raises(ValueError, match="reflectivity field"):
        build_sri({"field_name": "V"})


def _slice(dbz_value):
    field = np.ma.array(np.full((360, 100), float(dbz_value)))
    slice_data = {
        "field_name": "dBZ",
        "elevation": 0.5,
        "stop_range_km": 10.0,
        "azimuth_centers": np.arange(0.0, 360.0, 1.0),
        "range_edges_km": np.arange(0.0, 10.1, 0.1),
        "field": field,
        "radar_site": {"alt_km": 0.05, "name": "Cilacap", "lat": -7.63541, "lon": 109.036642},
        "time_label": "2026-11-13 00:00:00-00:06:17 UTC",
        "metadata": {},
    }
    return build_sri(slice_data)


def test_sri_marshall_palmer_value_at_40_dbz():
    # 40 dBZ -> (10^4 / 200)^(1/1.6) = ~11.5 mm/h (audit F-04).
    product = _slice(40.0)
    assert product["peak_value"] == pytest.approx(11.5, rel=0.02)


def test_sri_peak_is_rain_rate_not_dbz():
    # Audit F-04: the old "peak_dbz" key name lied about the unit.
    product = _slice(40.0)
    assert "peak_dbz" not in product
    assert product["value_units"] == "mm/h"


def test_sri_caps_at_55_dbz():
    # dBZ clipped to [10, 55] -> rate caps at ~100 mm/h (audit F-04).
    product = _slice(60.0)
    assert product["peak_value"] == pytest.approx(100.0, rel=0.02)
    assert product["peak_value"] < 110.0


def test_sri_below_min_dbz_is_masked():
    product = _slice(5.0)
    assert np.isnan(product["peak_value"])
