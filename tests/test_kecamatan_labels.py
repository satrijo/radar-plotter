"""Kecamatan labels must stay readable over dark satellite basemap imagery."""

from matplotlib.colors import to_rgb

from radar_products.config import (
    KECAMATAN_LABEL_ALPHA,
    KECAMATAN_LABEL_COLOR,
    KECAMATAN_LABEL_FONT_SIZE,
    KECAMATAN_LABEL_OUTLINE_COLOR,
    KECAMATAN_LABEL_OUTLINE_WIDTH,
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
