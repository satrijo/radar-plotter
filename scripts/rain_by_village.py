#!/usr/bin/env python
"""List the kelurahan where rain is observed, per kecamatan and kabupaten.

Builds the QC'd CAPPI 1.5 km grid from a radar volume with the plotter's
own code, scores every kelurahan polygon in the domain shapefile at native
0.05 km resolution (using a 0.25 km coarse grid only for candidate selection),
and writes a JSON table plus a WhatsApp-ready grouped report.

Usage (inside the plotter image, from the repo root):
    python scripts/rain_by_village.py --input <volume.vol.nc4> --output-dir /app/output

Output JSON schema (``rain_by_village_<stem>.json``):
    Top-level keys:
        - ``scan`` (str): Scan timestamp label (UTC / WIB).
        - ``source_file`` (str): Input radar volume filename.
        - ``threshold_dbz`` (float): Raining-gate reflectivity threshold (dBZ).
        - ``product`` (str): Product label (``"CAPPI 1.5 km"``).
        - ``observable_villages`` (int): Villages with ``n_obs > 0``.
        - ``total_in_domain`` (int): Total polygons in the domain shapefile.
        - ``raining_villages`` (int): Villages passing the raining gate.
        - ``se_sector_raining_villages`` (int): Raining villages in SE RFI sector.
        - ``villages`` (list[dict]): One entry per observable village (``n_obs > 0``).

    Per-village keys in ``villages``:
        - ``kelurahan`` (str): Village name (GADM ``NAME_4``).
        - ``kecamatan`` (str): District name (GADM ``NAME_3``).
        - ``kabupaten`` (str): Regency/city name (GADM ``NAME_2``).
        - ``provinsi`` (str): Province name (GADM ``NAME_1``).
        - ``n_obs`` (int): Observable fine (0.05 km) cells inside polygon.
        - ``n_rain`` (int): Observable fine cells with finite dBZ >= threshold.
        - ``n_fallback`` (int): Observable fine cells with ``coverage_flag`` in {1, 4}.
        - ``n_blind`` (int): Fine cells inside polygon in cone or broken-bracket mask.
        - ``fallback_share`` (float): ``n_fallback / n_obs``.
        - ``blind_share`` (float): ``n_blind / (n_obs + n_blind)``.
        - ``max_dbz`` (float | null): Single fine-pixel max dBZ (reference only).
        - ``mean_dbz`` (float | null): Linear-Z mean over observable cells (NaN -> Z=0).
        - ``core_dbz`` (float | null): Max over 0.5 km (10x10) blocks of block linear-Z mean.
        - ``coverage`` (float): ``n_rain / n_obs``.
        - ``category`` (str): BMKG-aligned tier on ``core_dbz`` (20/32/36/40 dBZ,
          Rosenfeld Tropical; recalibrated 13 Dec 2026),
          or ``"tidak hujan"`` when ``raining`` is False.
        - ``raining`` (bool): True when ``rain_area_km2 >= 0.25`` OR
          (``n_obs <= 400`` and ``coverage >= 0.25``) OR
          (``core_dbz >= 40.0`` and ``rain_area_km2 >= 0.25``), and always
          ``core_dbz >= threshold``.
        - ``azimuth_deg`` (float): Compass azimuth [0, 360) of village centroid from radar.
        - ``range_km`` (float): Geodesic range (km) of village centroid from radar.
        - ``se_sector`` (bool): True when ``75 <= azimuth_deg <= 175`` (SE AP/RFI sector).
        - ``centroid_fallback_used`` (bool): True when no 0.25 km coarse centre fell
          inside the polygon and the single fine cell nearest the centroid was used.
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
                        help=f"Raining-gate threshold in dBZ (default {RAIN_DBZ_DEFAULT:g})")
    parser.add_argument("--shapefile", type=Path, default=None,
                        help="Kelurahan shapefile (default: configured file)")
    args = parser.parse_args()

    radar_data = load_radar_file(args.input)
    apply_quality_control_to_radar_data(radar_data, args.input)
    product = build_product("cappi", radar_data)
    field, x_km, y_km = product["field"], product["x_km"], product["y_km"]
    hole_mask = product["hole_mask"]
    broken_bracket_mask = product["broken_bracket_mask"]
    coverage_flag = product["coverage_flag"]
    assert field.shape == (len(y_km), len(x_km)), (
        f"field shape {field.shape} != (y {len(y_km)}, x {len(x_km)})")
    assert hole_mask.shape == field.shape
    assert broken_bracket_mask.shape == field.shape
    assert coverage_flag.shape == field.shape

    # Ground-range guard is unnecessary on the 160x120 km display (max corner
    # range is 100 km while low sweeps cover 250 km; see PROBE.md), so
    # observable_mask = ~(hole_mask | broken_bracket_mask) is exact here.
    radar_lon = product["radar_site"]["lon"]
    radar_lat = product["radar_site"]["lat"]
    cx, cy = coarsen_grid(x_km, y_km, COARSE_FACTOR_DEFAULT)
    coarse_lon, coarse_lat = grid_lon_lat(cx, cy, radar_lon, radar_lat)

    shp_path = args.shapefile or Path(KELURAHAN_SHP_FILES[0])
    reader = shpreader.Reader(str(shp_path))
    records = list(reader.records())
    rows = score_villages(
        records,
        field,
        x_km,
        y_km,
        radar_lon,
        radar_lat,
        hole_mask=hole_mask,
        broken_bracket_mask=broken_bracket_mask,
        coverage_flag=coverage_flag,
        coarse_lon=coarse_lon,
        coarse_lat=coarse_lat,
        coarse_factor=COARSE_FACTOR_DEFAULT,
        rain_dbz=args.threshold,
    )
    label = scan_label_wib(radar_data["time_label"])
    report = format_whatsapp_report(
        rows,
        label,
        rain_dbz=args.threshold,
        total_in_domain=len(records),
        observed=len(rows),
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = args.input.name.split(".")[0]
    json_path = args.output_dir / f"rain_by_village_{stem}.json"
    txt_path = args.output_dir / f"rain_by_village_{stem}.txt"
    n_raining = sum(1 for r in rows if r["raining"])
    n_se_raining = sum(1 for r in rows if r["raining"] and r["se_sector"])
    json_path.write_text(json.dumps({
        "scan": label,
        "source_file": args.input.name,
        "threshold_dbz": args.threshold,
        "product": "CAPPI 1.5 km",
        "observable_villages": len(rows),
        "total_in_domain": len(records),
        "raining_villages": n_raining,
        "se_sector_raining_villages": n_se_raining,
        "villages": rows,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    txt_path.write_text(report + "\n", encoding="utf-8")
    print(report)
    print(f"\nJSON: {json_path}")
    print(f"TXT: {txt_path}")


if __name__ == "__main__":
    main()
