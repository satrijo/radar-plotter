"""Rain observed per kelurahan from a CAPPI 1.5 km grid.

Takes the plotter's own QC'd CAPPI product (the surface-rain proxy) and
scores every kelurahan polygon in the domain shapefile: max/mean dBZ and
the share of the village area at or above the rain threshold. A village
counts as raining when its max dBZ reaches the threshold.

Categories are by max dBZ inside the polygon: 20-30 ringan, 30-40 sedang,
40-50 lebat, >=50 sangat lebat. The threshold and the categories are
reported alongside the numbers, so a reader can re-judge them.
"""

import warnings
from collections import defaultdict

import numpy as np

RAIN_DBZ_DEFAULT = 20.0
COARSE_FACTOR_DEFAULT = 10  # 0.05 km grid -> 0.5 km cells

CATEGORIES = (
    (50.0, "sangat lebat"),
    (40.0, "lebat"),
    (30.0, "sedang"),
    (20.0, "ringan"),
)

KELURAHAN_FIELD = "NAME_4"
KECAMATAN_FIELD = "NAME_3"
KABUPATEN_FIELD = "NAME_2"
PROVINSI_FIELD = "NAME_1"


def rain_category(max_dbz):
    for threshold, name in CATEGORIES:
        if max_dbz >= threshold:
            return name
    return "tidak hujan"


def coarsen_grid(field, x_km, y_km, factor):
    """Block-reduce a fine Cartesian field to coarser cells.

    Returns (coarse_max, coarse_mean, coarse_x_km, coarse_y_km). Each coarse
    cell covers factor x factor fine cells; max/mean ignore missing values.
    """
    values = np.ma.filled(np.ma.masked_invalid(field), np.nan).astype(float)
    ny, nx = values.shape
    ny2, nx2 = ny // factor, nx // factor
    blocks = values[: ny2 * factor, : nx2 * factor].reshape(ny2, factor, nx2, factor)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        coarse_max = np.nanmax(blocks, axis=(1, 3))
        coarse_mean = np.nanmean(blocks, axis=(1, 3))
    coarse_x = x_km[: nx2 * factor].reshape(nx2, factor).mean(axis=1)
    coarse_y = y_km[: ny2 * factor].reshape(ny2, factor).mean(axis=1)
    return coarse_max, coarse_mean, coarse_x, coarse_y


def grid_lon_lat(x_km, y_km, radar_lon, radar_lat):
    """Lon/lat of Cartesian grid cell centres (x east, y north of radar)."""
    from pyproj import Geod

    x_grid, y_grid = np.meshgrid(x_km, y_km)
    azimuth = np.degrees(np.arctan2(x_grid, y_grid))
    distance_m = np.hypot(x_grid, y_grid) * 1000.0
    geod = Geod(ellps="WGS84")
    lon_grid, lat_grid, _ = geod.fwd(
        np.full(x_grid.shape, radar_lon),
        np.full(y_grid.shape, radar_lat),
        azimuth,
        distance_m,
    )
    return lon_grid, lat_grid


def village_stats(polygon, lon_grid, lat_grid, coarse_max, coarse_mean, rain_dbz):
    """Rain stats inside one polygon, or None when nothing is observed."""
    from shapely import contains_xy

    minx, miny, maxx, maxy = polygon.bounds
    sel = (
        (lon_grid >= minx)
        & (lon_grid <= maxx)
        & (lat_grid >= miny)
        & (lat_grid <= maxy)
    )
    if not np.any(sel):
        return None
    inside = contains_xy(polygon, lon_grid[sel], lat_grid[sel])
    if not np.any(inside):
        return None
    vals_max = coarse_max[sel][inside]
    vals_mean = coarse_mean[sel][inside]
    finite = np.isfinite(vals_max)
    if not np.any(finite):
        return None
    vals_max = vals_max[finite]
    max_dbz = float(np.max(vals_max))
    return {
        "n_cells": int(np.count_nonzero(finite)),
        "max_dbz": max_dbz,
        "mean_dbz": float(np.nanmean(vals_mean[finite])),
        "coverage": float(np.mean(vals_max >= rain_dbz)),
        "category": rain_category(max_dbz),
        "raining": bool(max_dbz >= rain_dbz),
    }


def score_villages(records, lon_grid, lat_grid, coarse_max, coarse_mean,
                   rain_dbz=RAIN_DBZ_DEFAULT):
    """Score every shapefile record; one row per village with observed cells."""
    rows = []
    for record in records:
        geometry = record.geometry
        if geometry is None:
            continue
        stats = village_stats(
            geometry, lon_grid, lat_grid, coarse_max, coarse_mean, rain_dbz
        )
        if stats is None:
            continue
        attrs = record.attributes
        rows.append(
            {
                "kelurahan": str(attrs.get(KELURAHAN_FIELD, "")).strip(),
                "kecamatan": str(attrs.get(KECAMATAN_FIELD, "")).strip(),
                "kabupaten": str(attrs.get(KABUPATEN_FIELD, "")).strip(),
                "provinsi": str(attrs.get(PROVINSI_FIELD, "")).strip(),
                **stats,
            }
        )
    return rows


def format_whatsapp_report(rows, scan_label, rain_dbz=RAIN_DBZ_DEFAULT,
                           total_in_domain=None, observed=None):
    """WhatsApp-ready report, grouped kabupaten -> kecamatan -> kelurahan."""
    raining = [r for r in rows if r["raining"]]
    by_kab = defaultdict(lambda: defaultdict(list))
    for row in raining:
        by_kab[row["kabupaten"]][row["kecamatan"]].append(row)
    header = (
        "Hujan teramati radar Cilacap (CAPPI 1,5 km)\n"
        f"Scan {scan_label}\n"
        f"Hujan = max >= {rain_dbz:g} dBZ di dalam batas kelurahan. "
        f"{len(raining)} kelurahan hujan"
    )
    if observed:
        header += f" dari {observed} kelurahan teramati"
        if total_in_domain:
            header += f" (shapefile domain: {total_in_domain})"
        header += "."
    elif total_in_domain:
        header += f" dari {total_in_domain} di domain."
    else:
        header += "."
    lines = [header, ""]
    for kab in sorted(by_kab, key=lambda k: -sum(len(v) for v in by_kab[k].values())):
        kecs = by_kab[kab]
        n_kab = sum(len(v) for v in kecs.values())
        lines.append(f"*{kab} ({n_kab} kelurahan)*")
        for kec in sorted(kecs, key=lambda k: -max(r["max_dbz"] for r in kecs[k])):
            villages = sorted(kecs[kec], key=lambda r: -r["max_dbz"])
            items = ", ".join(
                f"{v['kelurahan']} ({v['category']} {v['max_dbz']:.0f})"
                for v in villages
            )
            lines.append(f"• {kec} ({len(villages)}): {items}")
        lines.append("")
    return "\n".join(lines).strip()
