"""Plot a 9:16 story choropleth of rain-by-village categories.

Reads the JSON produced by scripts/rain_by_village.py and draws every
kelurahan polygon in the monitored domain, filled by its rain intensity
(core_dbz tiers), sized 1080x1920 for posting as a WhatsApp Story.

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

from radar_products.config import KELURAHAN_SHP_FILES
from radar_products.map_layers import add_basemap_tiles, add_kecamatan_overlay
from radar_products.plotting import set_centered_extent

RADAR_LON = 109.036642
RADAR_LAT = -7.63541
DISPLAY_RANGE_X_M = 80_000
DISPLAY_RANGE_Y_M = 60_000

STORY_FIGSIZE = (10.8, 19.2)  # inches at 100 dpi -> 1080x1920
STORY_DPI = 100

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

    fig = plt.figure(figsize=STORY_FIGSIZE, dpi=STORY_DPI)
    fig.patch.set_facecolor("white")

    # ---- Title block -----------------------------------------------------
    title_ax = fig.add_axes([0.05, 0.76, 0.90, 0.22])
    title_ax.axis("off")
    title_ax.text(
        0.0, 0.92, "HUJAN PER KELURAHAN",
        fontsize=34, fontweight="bold", color="#111111",
        ha="left", va="top", transform=title_ax.transAxes,
    )
    title_ax.text(
        0.0, 0.62, "Radar Cilacap  •  CAPPI 1,5 km",
        fontsize=17, color="#444444",
        ha="left", va="top", transform=title_ax.transAxes,
    )
    title_ax.text(
        0.0, 0.42, meta["scan"],
        fontsize=17, color="#444444",
        ha="left", va="top", transform=title_ax.transAxes,
    )
    title_ax.text(
        0.0, 0.10,
        f"{n_raining} kelurahan hujan dari {n_obs} teramati",
        fontsize=20, fontweight="bold", color="#111111",
        ha="left", va="top", transform=title_ax.transAxes,
    )

    # ---- Map ---------------------------------------------------------------
    map_ax = fig.add_axes([0.02, 0.30, 0.96, 0.44], projection=ccrs.Mercator.GOOGLE)
    map_ax.set_facecolor("white")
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

    # ---- Legend ------------------------------------------------------------
    legend_ax = fig.add_axes([0.05, 0.01, 0.90, 0.27])
    legend_ax.axis("off")
    legend_ax.text(
        0.0, 0.98, "Intensitas hujan (inti 0,5 km, core dBZ)",
        fontsize=16, fontweight="bold", color="#111111",
        ha="left", va="top", transform=legend_ax.transAxes,
    )
    y = 0.84
    for bound, label, colour in TIERS:
        n = counts.get(label, 0)
        legend_ax.text(
            0.0, y, "■", fontsize=20, color=colour,
            ha="left", va="top", transform=legend_ax.transAxes,
        )
        legend_ax.text(
            0.07, y - 0.01,
            f"{label}  ≥{bound:.0f} dBZ  —  {n} kelurahan",
            fontsize=16, color="#222222",
            ha="left", va="top", transform=legend_ax.transAxes,
        )
        y -= 0.105
    legend_ax.text(
        0.0, y, "■", fontsize=20, color=DRY_COLOR,
        ha="left", va="top", transform=legend_ax.transAxes,
    )
    legend_ax.text(
        0.07, y - 0.01, "Tidak hujan",
        fontsize=16, color="#222222",
        ha="left", va="top", transform=legend_ax.transAxes,
    )
    y -= 0.105
    legend_ax.text(
        0.0, y, "□", fontsize=20, color=UNMONITORED_EDGE,
        ha="left", va="top", transform=legend_ax.transAxes,
    )
    legend_ax.text(
        0.07, y - 0.01, "Di luar pantauan radar",
        fontsize=16, color="#222222",
        ha="left", va="top", transform=legend_ax.transAxes,
    )
    y -= 0.09
    legend_ax.text(
        0.0, y,
        "Snapshot 10 menit • bukan curah hujan terukur (mm/jam).\n"
        f"Sektor SE rawan RFI (az 75–175°): {meta['se_sector_raining_villages']} kelurahan hujan.",
        fontsize=12.5, color="#666666",
        ha="left", va="top", transform=legend_ax.transAxes,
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
