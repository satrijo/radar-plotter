"""Tests for scripts.plot_village_rain_map tier colours (no radar data)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from plot_village_rain_map import (
    STORY_HEADER_RECT,
    STORY_MAP_RECT,
    STORY_PANEL_RECT,
    legend_entries,
    tier_for,
)


def test_tier_thresholds():
    assert tier_for(None, True)[0] == "Tidak hujan"
    assert tier_for(22.9, True)[0] == "Tidak hujan"
    assert tier_for(23.0, True) == ("Ringan", "#2FA84F")
    assert tier_for(33.9, True)[0] == "Ringan"
    assert tier_for(34.0, True) == ("Sedang", "#FFC107")
    assert tier_for(38.9, True)[0] == "Sedang"
    assert tier_for(39.0, True) == ("Lebat", "#FF7A00")
    assert tier_for(43.9, True)[0] == "Lebat"
    assert tier_for(44.0, True) == ("Sangat lebat", "#E53935")
    assert tier_for(49.9, True)[0] == "Sangat lebat"
    assert tier_for(50.0, True) == ("Ekstrem", "#8E24AA")
    assert tier_for(57.0, True)[0] == "Ekstrem"


def test_dry_village_is_grey_even_with_high_core():
    # A village that fails the raining gate keeps the grey bucket even if its
    # core sits above the threshold (e.g. Gombolharjo 36.5 dBZ, not raining).
    assert tier_for(36.5, False) == ("Tidak hujan", "#D5DBDB")


def test_legend_entries_order_and_counts():
    counts = {"Ekstrem": 2, "Ringan": 5}
    entries = legend_entries(counts, 100)
    assert [e[0] for e in entries] == [
        "Ekstrem", "Sangat lebat", "Lebat", "Sedang", "Ringan",
        "Tidak hujan", "Di luar pantauan",
    ]
    assert entries[0] == ("Ekstrem", "#8E24AA", "≥50 dBZ • 2")
    assert entries[4] == ("Ringan", "#2FA84F", "≥23 dBZ • 5")
    assert entries[5] == ("Tidak hujan", "#D5DBDB", "100 kelurahan")
    assert entries[6][2] == "tanpa data radar"


def test_story_layout_map_dominant_and_stacked():
    # CMAX/CAPPI-style layout: slim header above the map, map dominant and
    # nearly full-bleed, bottom panel below it; the three rects must not
    # overlap and must stay inside the figure.
    for rect in (STORY_HEADER_RECT, STORY_MAP_RECT, STORY_PANEL_RECT):
        x, y, w, h = rect
        assert 0 <= x and 0 <= y and x + w <= 1 and y + h <= 1
    assert STORY_HEADER_RECT[1] >= STORY_MAP_RECT[1] + STORY_MAP_RECT[3]
    assert STORY_MAP_RECT[1] >= STORY_PANEL_RECT[1] + STORY_PANEL_RECT[3]
    assert STORY_MAP_RECT[3] > STORY_HEADER_RECT[3] + STORY_PANEL_RECT[3]
