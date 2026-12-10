"""Plot a 9:16 story choropleth of rain-by-village categories.

Reads the JSON produced by scripts/rain_by_village.py and draws every
kelurahan polygon in the monitored domain, filled by its rain intensity
(core_dbz tiers), sized 1080x1920 for posting as a WhatsApp Story.

Layout follows the CMAX/CAPPI plots (radar_products/plotting.py): a modest
two-line title above the map, the map as the dominant nearly full-bleed
element, and the side-panel content (station header, legend, stats, footer)
re-laid horizontally in a bottom panel instead of a right-hand panel.

Colours (core dBZ, Marshall-Palmer tiers aligned with BMKG hourly classes):
    ringan 23-34 dBZ      green
    sedang 34-39 dBZ      yellow
    lebat 39-44 dBZ       orange
    sangat lebat 44-50    red
    ekstrem >= 50 dBZ     purple
    tidak hujan           light grey (observable, but not raining)
    di luar pantauan      no fill (village has no observable radar cells)

Run inside the image:
    python scripts/plot_village_rain_map.py \
        --json /app/output/rain_by_village_....json --output /app/output/story.png
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

# Repo-root bootstrap (same as scripts/rain_by_village.py): allow running as
# `python scripts/plot_village_rain_map.py` from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cartopy.crs as ccrs
import cartopy.io.shapereader as shpreader
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from radar_products.config import (
    FOOTER_TEXT,
    GRIDLINE_ALPHA,
    GRIDLINE_COLOR,
    GRIDLINE_LABEL_FONT_SIZE,
    GRIDLINE_LINEWIDTH,
    GRIDLINE_STYLE,
    KELURAHAN_SHP_FILES,
    MAP_FACE_COLOR,
    SIDE_PANEL_HEADER_TITLE_TEXT,
)
from radar_products.map_layers import (
    add_basemap_tiles,
    add_kecamatan_overlay,
    add_scale_bar,
)
from radar_products.plotting import set_centered_extent

RADAR_LON = 109.036642
RADAR_LAT = -7.63541
DISPLAY_RANGE_X_M = 80_000
DISPLAY_RANGE_Y_M = 90_000  # 160x180 km: a taller slice so the map fills
# the 9:16 frame instead of floating in a landscape band (the old 160x120
# extent left wide white bands above and below the map).

STORY_FIGSIZE = (10.8, 19.2)  # inches at 100 dpi -> 1080x1920
STORY_DPI = 100

# Figure-fraction rects (left, bottom, width, height). CMAX/CAPPI use
# subplots_adjust left 0.04 / right 0.99 / top 0.94 / bottom 0.05; the story
# keeps the same near-full-bleed map, with a slim header above and the
# side-panel content in a bottom panel instead of a right-hand panel.
STORY_HEADER_RECT = (0.03, 0.905, 0.94, 0.06)
STORY_MAP_RECT = (0.03, 0.265, 0.96, 0.607)
STORY_PANEL_RECT = (0.03, 0.055, 0.94, 0.18)

HEADER_TITLE_FONT_SIZE = 20
HEADER_SUBTITLE_FONT_SIZE = 13
PANEL_HEADER_FONT_SIZE = 11
LEGEND_SWATCH_FONT_SIZE = 15
LEGEND_LABEL_FONT_SIZE = 10
STATS_FONT_SIZE = 9.5
FOOTER_FONT_SIZE = 8

# (lower bound dBZ, label, hex colour). "tidak hujan" and "di luar pantauan"
# are handled separately below.
TIERS = (
    (50.0, "Ekstrem", "#8E24AA"),
    (44.0, "Sangat lebat", "#E53935"),
    (39.0, "Lebat", "#FF7A00"),
    (34.0, "Sedang", "#FFC107"),
    (23.0, "Ringan", "#2FA84F"),
)
DRY_COLOR = "#D5DBDB"
UNMONITORED_EDGE = "#9AA3AB"


def tier_for(core_dbz, raining):
    """Return (label, colour) for a village, or the dry/unmonitored bucket."""
    if not raining or core_dbz is None:
        return ("Tidak hujan", DRY_COLOR)
    for bound, label, colour in TIERS:
        if core_dbz >= bound:
            return (label, colour)
    return ("Tidak hujan", DRY_COLOR)


def legend_entries(counts, n_dry):
    """Return [(label, colour, sub), ...] for the legend strip, in tier order
    (Ekstrem first, as in TIERS), then dry, then unmonitored."""
    entries = []
    for bound, label, colour in TIERS:
        entries.append((label, colour, f"≥{bound:.0f} dBZ • {counts.get(label, 0)}"))
    entries.append(("Tidak hujan", DRY_COLOR, f"{n_dry} kelurahan"))
    entries.append(("Di luar pantauan", UNMONITORED_EDGE, "tanpa data radar"))
    return entries


def load_categories(json_path):
    """Return (meta, {(kab, kec, kel): (label, colour)}) from a rain JSON."""
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    lookup = {}
    for row in data["villages"]:
        key = (row["kabupaten"], row["kecamatan"], row["kelurahan"])
        lookup[key] = tier_for(row["core_dbz"], row["raining"])
    return data, lookup


def plot_story_map(json_path, output_path):
    meta, lookup = load_categories(json_path)
    counts = Counter(label for label, _ in lookup.values() if label != "Tidak hujan")
    n_raining = meta["raining_villages"]
    n_obs = meta["observable_villages"]
    n_dry = n_obs - n_raining

    fig = plt.figure(figsize=STORY_FIGSIZE, dpi=STORY_DPI)
    fig.patch.set_facecolor("white")

    # ---- Header: two-line title, like the CMAX/CAPPI frame title ---------
    header_ax = fig.add_axes(STORY_HEADER_RECT)
    header_ax.axis("off")
    header_ax.text(
        0.0, 0.98, "HUJAN PER KELURAHAN  •  CAPPI 1,5 km",
        fontsize=HEADER_TITLE_FONT_SIZE, fontweight="bold", color="#111111",
        ha="left", va="top", transform=header_ax.transAxes,
    )
    header_ax.text(
        0.0, 0.45,
        f"Radar Cilacap  •  {meta['scan']}  •  "
        f"{n_raining} kelurahan hujan dari {n_obs} teramati",
        fontsize=HEADER_SUBTITLE_FONT_SIZE, color="#444444",
        ha="left", va="top", transform=header_ax.transAxes,
    )

    # ---- Map: dominant, nearly full-bleed ----------------------------------
    map_ax = fig.add_axes(STORY_MAP_RECT, projection=ccrs.Mercator.GOOGLE)
    map_ax.set_facecolor(MAP_FACE_COLOR)
    add_basemap_tiles(map_ax)
    set_centered_extent(
        map_ax, ccrs.Mercator.GOOGLE,
        RADAR_LON, RADAR_LAT, DISPLAY_RANGE_X_M, DISPLAY_RANGE_Y_M,
    )

    by_bucket = {}
    reader = shpreader.Reader(str(KELURAHAN_SHP_FILES[0]))
    for record in reader.records():
        attrs = record.attributes
        key = (attrs.get("NAME_2"), attrs.get("NAME_3"), attrs.get("NAME_4"))
        if key in lookup:
            label, colour = lookup[key]
            face = colour
            edge = "white"
            lw = 0.4
        else:
            label, face, edge, lw = "Di luar pantauan", "none", UNMONITORED_EDGE, 0.3
        by_bucket.setdefault((label, face, edge, lw), []).append(record.geometry)

    for (label, face, edge, lw), geoms in by_bucket.items():
        map_ax.add_geometries(
            geoms, ccrs.PlateCarree(),
            facecolor=face, edgecolor=edge, linewidth=lw,
        )
    add_kecamatan_overlay(map_ax)
    # Radar site marker.
    map_ax.plot(
        [RADAR_LON], [RADAR_LAT], marker="*", markersize=14,
        markerfacecolor="white", markeredgecolor="#111111",
        markeredgewidth=1.0, transform=ccrs.PlateCarree(), zorder=10,
    )
    # CMAX-style map furniture: graticule labels + scale bar.
    gridlines = map_ax.gridlines(
        crs=ccrs.PlateCarree(),
        draw_labels=True,
        linewidth=GRIDLINE_LINEWIDTH,
        color=GRIDLINE_COLOR,
        alpha=GRIDLINE_ALPHA,
        linestyle=GRIDLINE_STYLE,
    )
    gridlines.top_labels = False
    gridlines.right_labels = False
    gridlines.xlabel_style = {"size": GRIDLINE_LABEL_FONT_SIZE}
    gridlines.ylabel_style = {"size": GRIDLINE_LABEL_FONT_SIZE}
    add_scale_bar(map_ax)

    # ---- Bottom panel: station header + legend strip + stats --------------
    panel_ax = fig.add_axes(STORY_PANEL_RECT)
    panel_ax.axis("off")
    panel_ax.text(
        0.5, 0.96, SIDE_PANEL_HEADER_TITLE_TEXT,
        fontsize=PANEL_HEADER_FONT_SIZE, fontweight="bold", color="#111111",
        ha="center", va="top", transform=panel_ax.transAxes,
    )
    panel_ax.text(
        0.0, 0.76, "Intensitas hujan (inti 0,5 km, core dBZ)",
        fontsize=LEGEND_LABEL_FONT_SIZE + 0.5, fontweight="bold", color="#111111",
        ha="left", va="top", transform=panel_ax.transAxes,
    )
    entries = legend_entries(counts, n_dry)
    col_w = 0.99 / len(entries)
    for i, (label, colour, sub) in enumerate(entries):
        x = 0.005 + i * col_w
        marker = "□" if label == "Di luar pantauan" else "■"
        panel_ax.text(
            x, 0.54, marker, fontsize=LEGEND_SWATCH_FONT_SIZE, color=colour,
            ha="left", va="top", transform=panel_ax.transAxes,
        )
        panel_ax.text(
            x, 0.33, label, fontsize=LEGEND_LABEL_FONT_SIZE, color="#222222",
            ha="left", va="top", transform=panel_ax.transAxes,
        )
        panel_ax.text(
            x, 0.12, sub, fontsize=LEGEND_LABEL_FONT_SIZE - 1, color="#666666",
            ha="left", va="top", transform=panel_ax.transAxes,
        )
    panel_ax.text(
        0.0, 0.0,
        "Snapshot 10 menit • bukan curah hujan terukur (mm/jam). "
        f"Sektor SE rawan RFI (az 75–175°): {meta['se_sector_raining_villages']} kelurahan hujan.",
        fontsize=STATS_FONT_SIZE, color="#666666",
        ha="left", va="top", transform=panel_ax.transAxes,
    )

    # ---- Footer, same text as the CMAX/CAPPI plots -------------------------
    fig.text(
        0.03, 0.006, FOOTER_TEXT,
        ha="left", va="bottom",
        fontsize=FOOTER_FONT_SIZE, color="#555555",
    )

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=STORY_DPI, facecolor="white")
    plt.close(fig)
    print(f"Saved story map to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", required=True, help="rain_by_village JSON output")
    parser.add_argument("--output", required=True, help="output PNG path (1080x1920)")
    args = parser.parse_args()
    plot_story_map(args.json, args.output)


if __name__ == "__main__":
    main()
