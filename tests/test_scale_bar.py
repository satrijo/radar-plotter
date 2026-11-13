import numpy as np
import pytest

from radar_products.config import (
    DISPLAY_MIN_DBZ,
    LEGEND_STYLE,
    LEGEND_TRIM_TO_DISPLAY_MIN,
    PLOT_RANGE_X_KM,
    SCALE_BAR_KM,
    SCALE_BAR_WIDTH_AXES,
    SMOOTH_COLORSCALE,
)
from radar_products.field_specs import VENDOR_CMAX_LABELS


def test_scale_bar_width_matches_label():
    # Audit F-01: the bar must be exactly SCALE_BAR_KM long on a map that
    # spans 2 * PLOT_RANGE_X_KM. A hardcoded fraction silently went stale
    # when the plot range changed (0.22 meant 35.2 km, not 25 km).
    actual_km = SCALE_BAR_WIDTH_AXES * (2.0 * PLOT_RANGE_X_KM)
    assert actual_km == pytest.approx(SCALE_BAR_KM, rel=0.01)


def test_legend_style_matches_continuous_map():
    # Audit F-05: a continuous map needs a gradient legend, not banded
    # blocks that advertise discrete class boundaries the map no longer has.
    if SMOOTH_COLORSCALE:
        assert LEGEND_STYLE == "gradient"


def test_trimmed_legend_stays_on_bin_boundaries():
    # Audit F-05: trimming the legend to the display floor must not create
    # an irregular scale. The vendor scale uses even 5 dBZ bins, so the
    # 10 dBZ floor IS a bin boundary.
    if LEGEND_TRIM_TO_DISPLAY_MIN:
        assert DISPLAY_MIN_DBZ in list(VENDOR_CMAX_LABELS)
