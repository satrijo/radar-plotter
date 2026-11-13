import numpy as np

from radar_products.field_specs import apply_field_spec, field_spec, make_field_colormap


def test_velocity_uses_velocity_units_and_range():
    product = apply_field_spec({"field_name": "V", "peak_dbz": 12.0})
    assert product["value_units"] == "m/s"
    assert product["display_min"] == -40
    assert product["display_max"] == 40
    assert product["legend_labels"][0] == -40
    assert product["legend_labels"][-1] == 40


def test_quality_field_is_unitless_and_not_dbz_thresholded():
    product = apply_field_spec({"field_name": "RhoHV", "peak_dbz": 0.9})
    assert product["value_units"] == ""
    assert product["display_min"] == 0
    assert product["display_max"] == 1
    assert np.array_equal(product["legend_labels"], [0, .2, .4, .6, .8, 1])


def test_sri_preserves_rain_rate_semantics():
    product = apply_field_spec({"field_name": "mm/h", "legend_kind": "rain_rate", "value_units": "mm/h", "peak_dbz": 4.0})
    assert product["value_units"] == "mm/h"
    assert product["value_name"] == "Rain rate"
    assert product["peak_value"] == 4.0


def test_dbz_colormap_uses_distinct_over_colour():
    # Audit F-05: values above 75 dBZ must use the magenta over colour,
    # distinct from the top band, in the map as well as the legend.
    product = apply_field_spec({"field_name": "dBZ", "peak_dbz": 60.0})
    cmap, _norm = make_field_colormap(product)
    assert np.allclose(cmap.get_over()[:3], (1.0, 0.0, 0.91), atol=0.02)
    assert product["legend_over_color"] == "#ff00e8"
