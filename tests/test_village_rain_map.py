"""Tests for scripts.plot_village_rain_map tier colours, side-panel rows
and CMAX/CAPPI template parity (no radar data)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from plot_village_rain_map import (
    DISPLAY_RANGE_X_M,
    DISPLAY_RANGE_Y_M,
    LEGEND_SWATCH_WIDTH,
    OUTPUT_DPI,
    legend_entries,
    panel_rows,
    tier_for,
)
from radar_products.config import (
    CMAX_IMAGE_DPI,
    PLOT_RANGE_X_KM,
    PLOT_RANGE_Y_KM,
    SIDE_PANEL_LEGEND_WIDTH,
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
    assert entries[6][2] == "tanpa data"


def test_village_polygon_edges_differ_from_kecamatan_boundaries():
    """Kelurahan edges are one medium grey, kecamatan boundaries are dark
    and thick, so the two levels can be told apart on the choropleth."""
    from plot_village_rain_map import POLYGON_EDGE_COLOR
    from radar_products.config import (
        KECAMATAN_BOUNDARY_DARK_COLOR,
        KECAMATAN_BOUNDARY_DARK_LINEWIDTH,
    )

    assert POLYGON_EDGE_COLOR != KECAMATAN_BOUNDARY_DARK_COLOR
    assert KECAMATAN_BOUNDARY_DARK_LINEWIDTH > 0.4


def test_unmonitored_villages_are_hatched_not_hollow():
    """The cone-of-silence villages (Tritih Lor, Sumingkir) read as a black
    block when drawn hollow over the dark satellite basemap, so the
    'Di luar pantauan' bucket gets a white face + grey diagonal hatch,
    in the choropleth and in the legend swatch."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from plot_village_rain_map import (
        UNMONITORED_FACE,
        UNMONITORED_HATCH,
        draw_tier_legend,
        legend_entries,
    )

    assert UNMONITORED_FACE == "white"
    assert UNMONITORED_HATCH == "///"
    fig = plt.figure()
    panel_ax = fig.add_subplot(1, 1, 1)
    draw_tier_legend(panel_ax, legend_entries({"Ekstrem": 1}, 10))
    swatch = panel_ax.patches[-1]  # last entry is "Di luar pantauan"
    assert swatch.get_hatch() == "///"
    assert swatch.get_facecolor()[:3] == (1.0, 1.0, 1.0)
    plt.close(fig)


def test_legend_swatch_narrower_than_cmax_colour_bar():
    # The swatch must leave room for the label + bound + count in the
    # side panel; at the full CMAX bar width the text ran past the edge.
    assert LEGEND_SWATCH_WIDTH < SIDE_PANEL_LEGEND_WIDTH


def test_village_map_uses_cmax_template():
    # Same ratio, extent and resolution as the CMAX/CAPPI plots: the map is
    # not a 9:16 story frame, it is the standard 13x8 in / 300 dpi figure
    # over the same 160x120 km extent.
    assert DISPLAY_RANGE_X_M == PLOT_RANGE_X_KM * 1000
    assert DISPLAY_RANGE_Y_M == PLOT_RANGE_Y_KM * 1000
    assert OUTPUT_DPI == CMAX_IMAGE_DPI


def test_panel_rows_carry_scan_and_counts():
    meta = {
        "scan": "10 Des 2026 17:50 UTC / 00:50 WIB",
        "raining_villages": 2,
        "observable_villages": 2177,
        "se_sector_raining_villages": 0,
    }
    rows = dict(panel_rows(meta))
    assert rows["Product"] == "CAPPI 1,5 km"
    assert rows["Scan"] == meta["scan"]
    assert rows["Kelurahan hujan"] == "2 dari 2177 teramati"
    assert rows["Sektor SE RFI"] == "0 kelurahan hujan (az 75-175°)"
    assert rows["Intensitas"] == "inti 0,5 km, core dBZ"
    assert "bukan curah hujan terukur" in rows["Snapshot"]
