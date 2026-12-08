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


def test_verified_p01_field_specs_and_cmax_aggregation():
    from radar_products.products.cmax import aggregation_for_field

    ccor = apply_field_spec({"field_name": "CCOR", "peak_dbz": 25.0})
    assert ccor["value_units"] == "dB"
    assert ccor["display_min"] == 0
    assert ccor["display_max"] == 80
    assert "Clutter" in ccor["value_name"]
    assert aggregation_for_field("CCOR") == "lowest_available_elevation"

    vv = apply_field_spec({"field_name": "Vv", "peak_dbz": 12.0})
    assert vv["value_units"] == "m/s"
    assert vv["display_min"] == -40
    assert vv["display_max"] == 40
    assert aggregation_for_field("Vv") == "maximum_absolute_velocity_over_elevations"

    dbuz = apply_field_spec({"field_name": "dBuZ", "peak_dbz": 50.0})
    dbuzv = apply_field_spec({"field_name": "dBuZv", "peak_dbz": 50.0})
    assert "Unfiltered" in dbuz["value_name"]
    assert "Unfiltered" in dbuzv["value_name"]

    uphidp = apply_field_spec({"field_name": "uPhiDP", "peak_dbz": 295.0})
    assert uphidp["value_units"] == "°"
    assert "Unfiltered" in uphidp["value_name"]

    assert aggregation_for_field("MDQI") == "minimum_over_elevations"


def test_display_filter_skips_phidp_and_non_dbz():
    from radar_products.plotting import _apply_display_filters

    # PhiDP wrap seam (2 deg next to 358 deg) must not be linearly smoothed
    # into bogus ~180 deg values, and small valid patches must not be dropped.
    phidp = np.ma.masked_all((20, 20), dtype=float)
    phidp[2:4, 2:4] = 2.0
    phidp[2:4, 4:6] = 358.0
    out_phidp = _apply_display_filters(
        phidp,
        {"field_name": "PhiDP", "display_min": 0.0, "grid_resolution_km": 0.05},
    )
    assert out_phidp.count() == 8
    assert np.all(out_phidp[2:4, 2:4] == 2.0)
    assert np.all(out_phidp[2:4, 4:6] == 358.0)

    # SRI small rain patch (< 1.5 km2, 12 mm/h < 35 dBZ guard) must survive
    # without being dropped or smoothed.
    sri = np.ma.masked_all((20, 20), dtype=float)
    sri[5:7, 5:7] = 12.0
    out_sri = _apply_display_filters(
        sri,
        {
            "field_name": "mm/h",
            "legend_kind": "rain_rate",
            "display_min": 0.1,
            "grid_resolution_km": 0.05,
        },
    )
    assert out_sri.count() == 4
    assert np.all(out_sri[5:7, 5:7] == 12.0)

    # Dual-pol / velocity small patches must survive unsmoothed (no Nyquist
    # fold blurring on V/Vv, no <35 drop on RhoHV).
    vel = np.ma.masked_all((20, 20), dtype=float)
    vel[8:10, 8:10] = 25.0
    vel[8:10, 10:12] = -25.0
    out_vel = _apply_display_filters(
        vel,
        {"field_name": "V", "display_min": -40.0, "grid_resolution_km": 0.05},
    )
    assert out_vel.count() == 8
    assert np.all(out_vel[8:10, 8:10] == 25.0)
    assert np.all(out_vel[8:10, 10:12] == -25.0)

    rho = np.ma.masked_all((20, 20), dtype=float)
    rho[12:14, 12:14] = 0.98
    out_rho = _apply_display_filters(
        rho,
        {"field_name": "RhoHV", "display_min": 0.0, "grid_resolution_km": 0.05},
    )
    assert out_rho.count() == 4
    assert np.all(out_rho[12:14, 12:14] == 0.98)

    # Control: reflectivity dBZ still runs cluster-drop on a small weak patch.
    dbz = np.ma.masked_all((20, 20), dtype=float)
    dbz[5:7, 5:7] = 18.0
    out_dbz = _apply_display_filters(
        dbz,
        {"field_name": "dBZ", "display_min": 10.0, "grid_resolution_km": 0.05},
    )
    assert out_dbz.count() == 0
