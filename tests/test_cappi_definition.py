from radar_products.annotations import format_peak_value, qc_label, wrap_text
from radar_products.config import SIDE_PANEL_VALUE_WRAP_WIDTH
from radar_products.products import finalize_product


def _cappi_product_data():
    return {
        "field_name": "dBZ",
        "product_label": "CAPPI 1.5 km",
        "bracketed_fraction": 1.0,
        "fallback_fraction": 0.0,
        "hole_fraction": 0.0028,
        "height_range_km": (1.5, 1.5),
    }


def test_cappi_definition_fits_side_panel_rows():
    # Regression (7 Dec 2026 render): a long definition wrapped to 10
    # lines and overflowed into the "Source format" row -- the panel
    # allocates ~0.008 axes fraction per wrapped line. Keep it short.
    product_data = finalize_product(_cappi_product_data(), "cappi")
    wrapped = wrap_text(
        product_data["product_definition"], SIDE_PANEL_VALUE_WRAP_WIDTH
    )
    assert wrapped.count("\n") + 1 <= 3


def test_cappi_coverage_note_explains_hatches():
    product_data = finalize_product(_cappi_product_data(), "cappi")
    assert "cone of silence" in product_data["coverage_note"]
    assert "1.5 km" in product_data["coverage_note"]


def test_cmax_definition_warns_not_surface_rain():
    product_data = finalize_product({"field_name": "dBZ"}, "cmax")
    definition = product_data["product_definition"]
    assert "NOT surface rain" in definition
    assert "0-25 km" in definition
    assert "bright band" in definition
    wrapped = wrap_text(definition, SIDE_PANEL_VALUE_WRAP_WIDTH)
    assert wrapped.count("\n") + 1 <= 3

    # Sector-QC badge reflects the actual per-scan median from the QC report.
    # (Label renamed 10 Dec 2026: the evening signal is the 132 deg RFI,
    # not sea-surface ducting.)
    duct_1050 = qc_label({
        "quality_control": {
            "mask_applied": True,
            "removed_total": 100,
            "gates_total": 200,
            "sector_ap_triggered": True,
            "sector_ap_median_sqi_05deg": 0.188,
        }
    })
    assert "SE-sector QC" in duct_1050
    assert "0.19" in duct_1050

    duct_1420 = qc_label({
        "quality_control": {
            "mask_applied": True,
            "removed_total": 100,
            "gates_total": 200,
            "sector_ap_triggered": True,
            "sector_ap_median_sqi_05deg": 0.315,
        }
    })
    assert "SE-sector QC" in duct_1420
    assert "0.32" in duct_1420

    normal = qc_label({
        "quality_control": {
            "mask_applied": True,
            "removed_total": 100,
            "gates_total": 200,
            "sector_ap_triggered": False,
            "sector_ap_median_sqi_05deg": 0.62,
        }
    })
    assert "SE-sector QC" not in normal

    # Peak label makes pre-smooth vs display-filter gap explicit.
    assert format_peak_value({"peak_raw": 58.65, "peak_display": 57.60}, "dBZ") == "58.65 dBZ (raw; map 57.60)"
    assert format_peak_value({"peak_dbz": 66.82}, "dBZ") == "66.82 dBZ (pre-smooth)"
    assert format_peak_value({"peak_raw": 55.00, "peak_display": 55.00}, "dBZ") == "55.00 dBZ"

    # PCAPPI wording uses "nearest beam" and never labels filled cone pixels "no data".
    pcappi = finalize_product(
        {
            "field_name": "dBZ",
            "product_label": "PCAPPI 2 km",
            "fallback_fraction": 0.15,
            "hole_fraction": 0.0,
            "height_range_km": (2.0, 2.0),
        },
        "pcappi",
    )
    assert "nearest beam" in pcappi["coverage_note"]
    assert "lowest beam" not in pcappi["coverage_note"]
    assert "no data" not in pcappi["coverage_note"]
