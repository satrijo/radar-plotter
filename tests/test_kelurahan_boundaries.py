"""Kelurahan (desa/kelurahan) boundaries: finer and fainter than kecamatan."""

from pathlib import Path

import cartopy.io.shapereader as shpreader
from matplotlib.colors import to_rgb

from radar_products.config import (
    KECAMATAN_BOUNDARY_ALPHA,
    KECAMATAN_BOUNDARY_LINEWIDTH,
    KELURAHAN_BOUNDARY_ALPHA,
    KELURAHAN_BOUNDARY_COLOR,
    KELURAHAN_BOUNDARY_LINEWIDTH,
    KELURAHAN_SHP_FILES,
    SHOW_KELURAHAN_BOUNDARIES,
)


def _luminance(color):
    r, g, b = to_rgb(color)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def test_kelurahan_boundaries_visible_but_subordinate():
    assert SHOW_KELURAHAN_BOUNDARIES
    # Finer and fainter than the kecamatan boundaries above them.
    assert KELURAHAN_BOUNDARY_LINEWIDTH < KECAMATAN_BOUNDARY_LINEWIDTH
    assert KELURAHAN_BOUNDARY_ALPHA <= KECAMATAN_BOUNDARY_ALPHA
    assert _luminance(KELURAHAN_BOUNDARY_COLOR) > 0.8


def test_kelurahan_shapefile_covers_domain():
    files = [KELURAHAN_SHP_FILES] if isinstance(KELURAHAN_SHP_FILES, (str, Path)) else KELURAHAN_SHP_FILES
    total = 0
    for f in files:
        assert Path(f).exists(), f'missing shapefile: {f}'
        total += sum(1 for _ in shpreader.Reader(str(f)).records())
    assert total >= 3000, f'only {total} kelurahan polygons, expected >= 3000'
