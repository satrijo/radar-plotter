from radar_products.annotations import wrap_text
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
