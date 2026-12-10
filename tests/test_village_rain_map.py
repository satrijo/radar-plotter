"""Tests for scripts.plot_village_rain_map tier colours (no radar data)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from plot_village_rain_map import tier_for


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
