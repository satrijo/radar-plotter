"""Kecamatan labels and boundaries must stay readable over dark satellite basemap imagery."""

from matplotlib.colors import to_rgb

from radar_products.config import (
    KECAMATAN_BOUNDARY_ALPHA,
    KECAMATAN_BOUNDARY_COLOR,
    KECAMATAN_BOUNDARY_LINEWIDTH,
    KECAMATAN_LABEL_ALPHA,
    KECAMATAN_LABEL_COLOR,
    KECAMATAN_LABEL_FONT_SIZE,
    KECAMATAN_LABEL_OUTLINE_COLOR,
    KECAMATAN_LABEL_OUTLINE_WIDTH,
    SHOW_KECAMATAN_BOUNDARIES,
)


def _luminance(color):
    r, g, b = to_rgb(color)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def test_kecamatan_labels_readable_over_satellite():
    assert KECAMATAN_LABEL_FONT_SIZE >= 5.0
    assert KECAMATAN_LABEL_ALPHA >= 0.9
    assert KECAMATAN_LABEL_OUTLINE_WIDTH >= 2.0
    # Light text on dark imagery, dark halo so it also reads over bright echo.
    assert _luminance(KECAMATAN_LABEL_COLOR) > 0.8
    assert _luminance(KECAMATAN_LABEL_OUTLINE_COLOR) < 0.2


def test_kecamatan_boundaries_visible_over_satellite():
    assert SHOW_KECAMATAN_BOUNDARIES
    assert KECAMATAN_BOUNDARY_LINEWIDTH >= 0.5
    assert KECAMATAN_BOUNDARY_ALPHA >= 0.5
    # Light lines on dark satellite imagery.
    assert _luminance(KECAMATAN_BOUNDARY_COLOR) > 0.8
