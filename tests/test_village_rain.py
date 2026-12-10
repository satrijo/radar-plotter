"""Tests for radar_products.village_rain (synthetic grids, no radar data)."""

import numpy as np
import pytest
from shapely.geometry import Polygon

from radar_products.village_rain import (
    coarsen_grid,
    format_whatsapp_report,
    rain_category,
    village_stats,
)


def test_rain_category_boundaries():
    assert rain_category(19.9) == "tidak hujan"
    assert rain_category(20.0) == "ringan"
    assert rain_category(30.0) == "sedang"
    assert rain_category(40.0) == "lebat"
    assert rain_category(50.0) == "sangat lebat"


def test_coarsen_grid_max_and_mean():
    field = np.arange(16, dtype=float).reshape(4, 4)
    x_km = np.arange(4, dtype=float)
    y_km = np.arange(4, dtype=float)
    cmax, cmean, cx, cy = coarsen_grid(field, x_km, y_km, 2)
    assert cmax.shape == (2, 2)
    assert cmax[0, 0] == 5.0  # max of [[0,1],[4,5]]
    assert cmax[1, 1] == 15.0
    assert cmean[0, 0] == pytest.approx(2.5)
    assert list(cx) == pytest.approx([0.5, 2.5])
    assert list(cy) == pytest.approx([0.5, 2.5])


def _fake_grids():
    lon = np.tile(np.arange(5, dtype=float) * 0.01 + 109.0, (5, 1))
    lat = np.tile((np.arange(5, dtype=float) * 0.01 - 7.6)[:, None], (1, 5))
    cmax = np.full((5, 5), 10.0)
    cmean = np.full((5, 5), 10.0)
    cmax[1:3, 1:3] = 45.0
    cmean[1:3, 1:3] = 35.0
    return lon, lat, cmax, cmean


def test_village_stats_max_and_coverage():
    lon, lat, cmax, cmean = _fake_grids()
    # Polygon edges sit between grid points, so the 3x3 block is strictly inside.
    poly = Polygon([(108.995, -7.605), (109.025, -7.605), (109.025, -7.575), (108.995, -7.575)])
    stats = village_stats(poly, lon, lat, cmax, cmean, 20.0)
    assert stats is not None
    assert stats["n_cells"] == 9
    assert stats["max_dbz"] == 45.0
    assert stats["category"] == "lebat"
    assert stats["raining"] is True
    assert stats["coverage"] == pytest.approx(4 / 9)
    assert stats["mean_dbz"] == pytest.approx((4 * 35.0 + 5 * 10.0) / 9)


def test_village_stats_no_observation():
    lon, lat, cmax, cmean = _fake_grids()
    poly = Polygon([(110.0, -7.6), (110.03, -7.6), (110.03, -7.57), (110.0, -7.57)])
    assert village_stats(poly, lon, lat, cmax, cmean, 20.0) is None


def test_format_whatsapp_report_groups_by_kabupaten():
    rows = [
        {"kelurahan": "A", "kecamatan": "K1", "kabupaten": "Banyumas",
         "provinsi": "Jawa Tengah", "n_cells": 9, "max_dbz": 45.0,
         "mean_dbz": 30.0, "coverage": 0.5, "category": "lebat", "raining": True},
        {"kelurahan": "B", "kecamatan": "K1", "kabupaten": "Banyumas",
         "provinsi": "Jawa Tengah", "n_cells": 9, "max_dbz": 25.0,
         "mean_dbz": 22.0, "coverage": 0.3, "category": "ringan", "raining": True},
        {"kelurahan": "C", "kecamatan": "K2", "kabupaten": "Cilacap",
         "provinsi": "Jawa Tengah", "n_cells": 9, "max_dbz": 15.0,
         "mean_dbz": 12.0, "coverage": 0.0, "category": "tidak hujan", "raining": False},
    ]
    text = format_whatsapp_report(rows, "10 Des 2026 10:00 UTC / 17:00 WIB")
    assert "2 kelurahan hujan" in text
    assert "*Banyumas (2 kelurahan)*" in text
    assert "K1 (2): A (lebat 45), B (ringan 25)" in text
    # Village C does not rain, so its kecamatan must not be listed.
    assert "K2" not in text


def test_format_whatsapp_report_observed_count():
    rows = [
        {"kelurahan": "A", "kecamatan": "K1", "kabupaten": "Banyumas",
         "provinsi": "Jawa Tengah", "n_cells": 9, "max_dbz": 45.0,
         "mean_dbz": 30.0, "coverage": 0.5, "category": "lebat", "raining": True},
    ]
    text = format_whatsapp_report(rows, "label", total_in_domain=4000, observed=566)
    assert "1 kelurahan hujan dari 566 kelurahan teramati" in text
    assert "shapefile domain: 4000" in text
