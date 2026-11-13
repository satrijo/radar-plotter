"""Vendor prebuilt CMAX must not render mirrored north-south.

Regression test for the defect found 13 Nov 2026: read_rainbow_cmax
paired datamap row 0 with the southernmost y_km, but Rainbow
radarpicture rows run north-to-south (the file's <projection> declares
lat_ul as the north edge), so the vendor product rendered with the echo
on the wrong side of the radar. On the 13 Nov 2026 01:40 UTC scan the
>=20 dBZ echo mass sat north of the radar as stored (16,744 gates vs
243 south) while the plotter CMAX, Sidarma and Himawari all put it
south (202,656 vs 4,366).

Run with RADAR_VENDOR_CMAX_FILE pointing at a vendor .cmax product
file; skipped otherwise (same pattern as the RADAR_SAMPLE_FILE smoke
test in test_rendering.py).
"""
import os
from pathlib import Path

import numpy as np
import pytest


def _vendor_path():
    sample = os.getenv("RADAR_VENDOR_CMAX_FILE")
    if not sample:
        pytest.skip("set RADAR_VENDOR_CMAX_FILE to run the vendor orientation test")
    path = Path(sample)
    if not path.exists():
        pytest.fail(f"RADAR_VENDOR_CMAX_FILE does not exist: {path}")
    return path


def test_vendor_cmax_echo_mass_on_correct_side_of_radar():
    from radar_products.rainbow_reader import read_rainbow_cmax

    vendor = read_rainbow_cmax(_vendor_path())["prebuilt_cmax"]
    field = np.ma.filled(vendor["field"], np.nan)
    lat_radar = vendor["radar_site"]["lat"]
    lat_rows = lat_radar + vendor["y_km"] / 111.0
    echo = field >= 20.0
    south = np.nansum(echo & (lat_rows[:, None] < lat_radar))
    north = np.nansum(echo & (lat_rows[:, None] > lat_radar))
    # The 13 Nov 2026 01:40 UTC weather sits south of the radar; the
    # pre-fix loader put this mass north (16,744 north vs 243 south).
    assert south > north, f"echo mass on the wrong side: {south:.0f} south vs {north:.0f} north"


def test_vendor_cmax_peak_latitude_on_correct_side():
    from radar_products.rainbow_reader import read_rainbow_cmax

    vendor = read_rainbow_cmax(_vendor_path())["prebuilt_cmax"]
    field = np.ma.filled(vendor["field"], np.nan)
    row, _col = np.unravel_index(np.nanargmax(field), field.shape)
    lat_radar = vendor["radar_site"]["lat"]
    lat_peak = lat_radar + vendor["y_km"][row] / 111.0
    # Pre-fix this peak landed at -7.59 (north of the radar); the
    # weather core it marks sits south, at about -7.68.
    assert lat_peak < lat_radar, f"peak latitude {lat_peak:.3f} is north of the radar {lat_radar:.3f}"
