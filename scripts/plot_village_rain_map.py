"""Plot a landscape village-rain map using the CMAX/CAPPI template.

Reads the JSON produced by scripts/rain_by_village.py and draws every
kelurahan polygon in the monitored domain, filled by its rain intensity
(core_dbz tiers), in the same 13x8 in / 300 dpi figure as the CMAX and
CAPPI plots (radar_products/plotting.py): map on the left, side panel on
the right with the station header, a tier legend and key/value rows, the
same two-line frame title and the same footer. No 9:16 story layout.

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
        --json /app/output/rain_by_village_....json --output /app/output/village_rain_map.png
"""

import argparse
import json
import sys
import textwrap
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
from matplotlib.patches import Rectangle

from radar_products.annotations import add_side_panel_header
from radar_products.config import (
    CMAX_IMAGE_DPI,
    KELURAHAN_SHP_FILES,
    LEGEND_LABEL_FONT_SIZE,
    LEGEND_LABEL_GAP,
    PLOT_RANGE_X_KM,
    PLOT_RANGE_Y_KM,
    SIDE_PANEL_KEY_X,
    SIDE_PANEL_LEGEND_HEIGHT,
    SIDE_PANEL_LEGEND_WIDTH,
    SIDE_PANEL_LEGEND_X,
    SIDE_PANEL_LEGEND_Y,
    SIDE_PANEL_LEGEND_ZORDER,
    SIDE_PANEL_ROW_BASE_STEP,
    SIDE_PANEL_ROW_FONT_SIZE,
    SIDE_PANEL_ROW_LINE_STEP,
    SIDE_PANEL_TEXT_Y,
    SIDE_PANEL_VALUE_WRAP_WIDTH,
    SIDE_PANEL_VALUE_X,
    TITLE_FONT_SIZE,
)
from radar_products.map_layers import (
    add_kecamatan_overlay,
    transform_geometry_to_mercator,
)
from radar_products.plotting import (
    add_footer,
    add_map_guides,
    add_osm_attribution,
    create_map_figure,
    draw_map_base,
    set_centered_extent,
)

RADAR_LON = 109.036642
RADAR_LAT = -7.63541
RADAR_SITE_NAME = "Cilacap"

# Same extent as the CMAX/CAPPI plots (PLOT_RANGE_X_KM x PLOT_RANGE_Y_KM).
DISPLAY_RANGE_X_M = PLOT_RANGE_X_KM * 1000
DISPLAY_RANGE_Y_M = PLOT_RANGE_Y_KM * 1000
OUTPUT_DPI = CMAX_IMAGE_DPI

# Tier swatches are narrower than the CMAX colour bar so the label +
# bound + count fits in the remaining side-panel width.
LEGEND_SWATCH_WIDTH = 0.18

# (lower bound dBZ, label, hex colour). "tidak hujan" and "di luar pantauan"
# are handled separately below.
TIERS = (
    (50.0, "Ekstrem", "#8E24AA"),
    (40.0, "Sangat lebat", "#E53935"),
    (36.0, "Lebat", "#FF7A00"),
    (32.0, "Sedang", "#FFC107"),
    (20.0, "Ringan", "#2FA84F"),
)
DRY_COLOR = "#D5DBDB"
UNMONITORED_EDGE = "#9AA3AB"
# Kelurahan edges share one medium grey, so they read against the light
# dry fill and the tier fills alike. Kecamatan boundaries (dark, thicker,
# dissolved from the kelurahan polygons so they sit exactly on village
# edges) are drawn on top: kelurahan-only lines are hard to read.
# They were removed 11 Dec 2026 when this map still had a satellite
# basemap whose coastline clashed with GADM; the map is basemap-free
# since 13 Dec 2026, so the clash is gone (Satriyo, 13 Dec 2026).
POLYGON_EDGE_COLOR = "#9AA3AB"
# Unmonitored villages are hatched, not hollow: the cone-of-silence pair
# (Tritih Lor, Sumingkir, right at the radar) read as a black block when
# drawn hollow over the dark satellite basemap. White face + grey diagonal
# hatch keeps them visibly "no data" without the dark hole.
UNMONITORED_FACE = "white"
UNMONITORED_HATCH = "///"


def tier_for(core_dbz, raining):
    """Return (label, colour) for a village, or the dry/unmonitored bucket."""
    if not raining or core_dbz is None:
        return ("Tidak hujan", DRY_COLOR)
    for bound, label, colour in TIERS:
        if core_dbz >= bound:
            return (label, colour)
    return ("Tidak hujan", DRY_COLOR)


def legend_entries(counts, n_dry):
    """Return [(label, colour, sub), ...] for the legend, in tier order
    (Ekstrem first, as in TIERS), then dry, then unmonitored."""
    entries = []
    for bound, label, colour in TIERS:
        entries.append((label, colour, f"≥{bound:.0f} dBZ • {counts.get(label, 0)}"))
    entries.append(("Tidak hujan", DRY_COLOR, f"{n_dry} kelurahan"))
    entries.append(("Di luar pantauan", UNMONITORED_EDGE, "tanpa data"))
    return entries


def panel_rows(meta):
    """Key/value rows for the side panel, in CMAX style."""
    return [
        ("Product", "CAPPI 1,5 km"),
        ("Scan", meta["scan"]),
        (
            "Kelurahan hujan",
            f"{meta['raining_villages']} dari {meta['observable_villages']} teramati",
        ),
        (
            "Sektor SE RFI",
            f"{meta['se_sector_raining_villages']} kelurahan hujan (az 75-175°)",
        ),
        ("Intensitas", "inti 0,5 km, core dBZ"),
        ("Snapshot", "10 menit, bukan curah hujan terukur (mm/jam)"),
    ]


def load_categories(json_path):
    """Return (meta, {(kab, kec, kel): (label, colour)}) from a rain JSON."""
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    lookup = {}
    for row in data["villages"]:
        key = (row["kabupaten"], row["kecamatan"], row["kelurahan"])
        lookup[key] = tier_for(row["core_dbz"], row["raining"])
    return data, lookup


def draw_tier_legend(panel_ax, entries):
    """Tier swatches stacked top-down in the CMAX legend rect, with the
    label and count to the right of each swatch.

    The swatch is narrower than the CMAX colour bar (SIDE_PANEL_LEGEND_WIDTH)
    so the label + bound + count fits in the remaining panel width; at the
    full bar width the text ran past the panel edge.
    """
    x0 = SIDE_PANEL_LEGEND_X
    y0 = SIDE_PANEL_LEGEND_Y
    width = LEGEND_SWATCH_WIDTH
    height = SIDE_PANEL_LEGEND_HEIGHT
    step = height / len(entries)
    for i, (label, colour, sub) in enumerate(entries):
        y = y0 + height - (i + 1) * step
        if label == "Di luar pantauan":
            # Hatched swatch, as the choropleth draws unmonitored villages.
            panel_ax.add_patch(
                Rectangle(
                    (x0, y), width, step,
                    transform=panel_ax.transAxes,
                    facecolor=UNMONITORED_FACE, edgecolor=colour,
                    hatch=UNMONITORED_HATCH,
                    zorder=SIDE_PANEL_LEGEND_ZORDER,
                )
            )
        else:
            panel_ax.add_patch(
                Rectangle(
                    (x0, y), width, step,
                    transform=panel_ax.transAxes,
                    facecolor=colour, edgecolor="none",
                    zorder=SIDE_PANEL_LEGEND_ZORDER,
                )
            )
        panel_ax.text(
            x0 + width + LEGEND_LABEL_GAP, y + step / 2,
            f"{label}  {sub}",
            transform=panel_ax.transAxes,
            ha="left", va="center",
            fontsize=LEGEND_LABEL_FONT_SIZE,
            zorder=SIDE_PANEL_LEGEND_ZORDER + 1,
        )


def plot_village_rain_map(json_path, output_path):
    meta, lookup = load_categories(json_path)
    counts = Counter(label for label, _ in lookup.values() if label != "Tidak hujan")
    n_raining = meta["raining_villages"]
    n_obs = meta["observable_villages"]
    n_dry = n_obs - n_raining

    fig, map_ax, panel_ax = create_map_figure(ccrs.Mercator.GOOGLE)
    set_centered_extent(
        map_ax, ccrs.Mercator.GOOGLE,
        RADAR_LON, RADAR_LAT, DISPLAY_RANGE_X_M, DISPLAY_RANGE_Y_M,
    )
    draw_map_base(map_ax)

    by_bucket = {}
    reader = shpreader.Reader(str(KELURAHAN_SHP_FILES[0]))
    for record in reader.records():
        attrs = record.attributes
        key = (attrs.get("NAME_2"), attrs.get("NAME_3"), attrs.get("NAME_4"))
        if key in lookup:
            label, colour = lookup[key]
            face = colour
            edge = POLYGON_EDGE_COLOR
            lw = 0.4
            hatch = None
        else:
            label, face, edge, lw, hatch = (
                "Di luar pantauan",
                UNMONITORED_FACE,
                UNMONITORED_EDGE,
                0.3,
                UNMONITORED_HATCH,
            )
        # Transform to Mercator here, the same path the dissolved
        # kecamatan boundaries take: drawing villages via PlateCarree
        # interpolates edges differently and the two boundary sets
        # visibly diverge between polygon vertices.
        by_bucket.setdefault((label, face, edge, lw, hatch), []).append(
            transform_geometry_to_mercator(record.geometry)
        )

    for (label, face, edge, lw, hatch), geoms in by_bucket.items():
        map_ax.add_geometries(
            geoms, ccrs.Mercator.GOOGLE,
            facecolor=face, edgecolor=edge, linewidth=lw, hatch=hatch,
        )
    # Dark labels (dark text, white halo) for the light choropleth, and no
    # range-ring labels: their white boxes sit due east of the radar and
    # occlude kecamatan labels there. CMAX/CAPPI keep the defaults.
    # Kecamatan boundaries dissolved from the kelurahan polygons, drawn
    # in the same Mercator space as the villages above so the lines sit
    # exactly on village edges.
    add_kecamatan_overlay(
        map_ax, dark_labels=True, boundaries_from_kelurahan=True
    )
    add_map_guides(map_ax, RADAR_LON, RADAR_LAT, show_range_ring_labels=False)
    add_osm_attribution(map_ax)

    # Frame title, exactly as plot_product draws it (ax.set_title() never
    # renders on a cartopy GeoAxes once gridline labels are added).
    map_ax.text(
        0.0, 1.02,
        f"HUJAN PER KELURAHAN CAPPI 1,5 km {meta['scan']}\n"
        f"{RADAR_SITE_NAME} - {n_raining} kelurahan hujan dari {n_obs} teramati",
        transform=map_ax.transAxes,
        fontsize=TITLE_FONT_SIZE,
        va="bottom",
        ha="left",
    )

    # Side panel: station header (logo + title + scan time), tier legend,
    # then key/value rows in CMAX style.
    add_side_panel_header(
        panel_ax, {"scan_time_label": meta["scan"]}, {"name": RADAR_SITE_NAME}
    )
    draw_tier_legend(panel_ax, legend_entries(counts, n_dry))
    y = SIDE_PANEL_TEXT_Y
    for key, value in panel_rows(meta):
        wrapped = "\n".join(textwrap.wrap(value, SIDE_PANEL_VALUE_WRAP_WIDTH))
        line_count = wrapped.count("\n") + 1
        panel_ax.text(
            SIDE_PANEL_KEY_X, y, f"{key}:",
            transform=panel_ax.transAxes,
            ha="left", va="top",
            fontsize=SIDE_PANEL_ROW_FONT_SIZE,
        )
        panel_ax.text(
            SIDE_PANEL_VALUE_X, y, wrapped,
            transform=panel_ax.transAxes,
            ha="left", va="top",
            fontsize=SIDE_PANEL_ROW_FONT_SIZE,
            linespacing=0.9,
        )
        y -= SIDE_PANEL_ROW_BASE_STEP + SIDE_PANEL_ROW_LINE_STEP * line_count

    add_footer(fig)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=OUTPUT_DPI)
    plt.close(fig)
    print(f"Saved village rain map to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", required=True, help="rain_by_village JSON output")
    parser.add_argument("--output", required=True, help="output PNG path (3900x2400)")
    args = parser.parse_args()
    plot_village_rain_map(args.json, args.output)


if __name__ == "__main__":
    main()
