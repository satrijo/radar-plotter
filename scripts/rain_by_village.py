#!/usr/bin/env python
"""List the kelurahan where rain is observed, per kecamatan and kabupaten.

Builds the QC'd CAPPI 1.5 km grid from a radar volume with the plotter's
own code, scores every kelurahan polygon in the domain shapefile, and
writes a JSON table plus a WhatsApp-ready grouped report.

Usage (inside the plotter image, from the repo root):
    python scripts/rain_by_village.py --input <volume.vol.nc4> --output-dir /app/output
"""

import argparse
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cartopy.io.shapereader as shpreader

from main import apply_quality_control_to_radar_data
from radar_products.config import KELURAHAN_SHP_FILES
from radar_products.products import build_product
from radar_products.source import load_radar_file
from radar_products.village_rain import (
    COARSE_FACTOR_DEFAULT,
    RAIN_DBZ_DEFAULT,
    coarsen_grid,
    format_whatsapp_report,
    grid_lon_lat,
    score_villages,
)

MONTHS_ID = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun",
             "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]


def scan_label_wib(time_label):
    """'2026-12-10 10:00:00Z-10:06:16Z UTC' -> '10 Des 2026 10:00 UTC / 17:00 WIB'."""
    date_part, time_part = time_label.split()[:2]
    year, month, day = (int(p) for p in date_part.split("-"))
    start = time_part.split("-")[0].rstrip("Z")
    utc = datetime(year, month, day, *map(int, start.split(":")),
                   tzinfo=timezone.utc)
    wib = utc + timedelta(hours=7)
    return (f"{day} {MONTHS_ID[month - 1]} {year} "
            f"{utc:%H:%M} UTC / {wib:%H:%M} WIB")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True,
                        help="Radar volume file (*.vol.nc4)")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="Directory for the JSON table and text report")
    parser.add_argument("--threshold", type=float, default=RAIN_DBZ_DEFAULT,
                        help="Rain threshold in dBZ (default 20)")
    parser.add_argument("--shapefile", type=Path, default=None,
                        help="Kelurahan shapefile (default: configured file)")
    args = parser.parse_args()

    radar_data = load_radar_file(args.input)
    apply_quality_control_to_radar_data(radar_data, args.input)
    product = build_product("cappi", radar_data)
    field, x_km, y_km = product["field"], product["x_km"], product["y_km"]
    assert field.shape == (len(y_km), len(x_km)), (
        f"field shape {field.shape} != (y {len(y_km)}, x {len(x_km)})")
    coarse_max, coarse_mean, cx, cy = coarsen_grid(
        field, x_km, y_km, COARSE_FACTOR_DEFAULT)
    lon_grid, lat_grid = grid_lon_lat(
        cx, cy, product["radar_site"]["lon"], product["radar_site"]["lat"])
    shp_path = args.shapefile or Path(KELURAHAN_SHP_FILES[0])
    reader = shpreader.Reader(str(shp_path))
    records = list(reader.records())
    rows = score_villages(records, lon_grid, lat_grid,
                          coarse_max, coarse_mean, args.threshold)
    label = scan_label_wib(radar_data["time_label"])
    report = format_whatsapp_report(rows, label, args.threshold,
                                    total_in_domain=len(records),
                                    observed=len(rows))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = args.input.name.split(".")[0]
    json_path = args.output_dir / f"rain_by_village_{stem}.json"
    txt_path = args.output_dir / f"rain_by_village_{stem}.txt"
    json_path.write_text(json.dumps({
        "scan": label,
        "source_file": args.input.name,
        "threshold_dbz": args.threshold,
        "product": "CAPPI 1.5 km",
        "villages": rows,
    }, indent=2, ensure_ascii=False))
    txt_path.write_text(report + "\n")
    print(report)
    print(f"\nJSON: {json_path}")
    print(f"TXT: {txt_path}")


if __name__ == "__main__":
    main()
