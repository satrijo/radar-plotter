#!/usr/bin/env python3
"""Compare the plotter's CMAX against the vendor prebuilt CMAX for one scan.

Audit F-10: the QC and the whole render chain have no quantitative
validation against a trusted reference. This script is that check: it
builds the plotter CMAX (with QC on and with QC off) and diffs it against
the vendor `.cmax` product for the same scan.

Usage:
    python scripts/qc_validate.py <volume.vol.nc4> [vendor.cmax]

The vendor product is the sibling file with the `.cmax` suffix when not
given. The vendor grid (0.2 km, +-100 km, aeqd, 0-10 km column) is
resampled onto the plotter grid; both row orientations are tried and the
one with the higher correlation is reported, so a flipped y axis cannot
silently pass as a bad score.

Metrics are computed on pixels where both products are valid and >= 10 dBZ:
bias, RMSE, Pearson correlation, fraction within +/-2 dB and +/-5 dB, plus
POD / FAR / CSI at the 20 dBZ echo threshold (vendor echo = truth).
"""
import sys
from pathlib import Path

# Run from anywhere (python scripts/qc_validate.py ...): the repo root is
# the script's parent, not the cwd, so put it on sys.path explicitly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy.ndimage import map_coordinates

from radar_products.config import GRID_RESOLUTION_KM
from radar_products.products.cmax import build_cmax
from radar_products.qc import apply_quality_control
from radar_products.rainbow_reader import read_rainbow_cmax
from radar_products.source import load_radar_file

ECHO_THRESHOLD_DBZ = 20.0
MIN_DBZ = 10.0


def _resample(field_src, x_src, y_src, x_dst, y_dst, flip_y=False):
    """Bilinear resample of a Cartesian field onto a new grid."""
    values = np.ma.filled(np.ma.asarray(field_src, dtype=float), np.nan)
    rows, cols = values.shape
    if flip_y:
        values = values[::-1, :]
    # Column index for each destination x, row index for each destination y.
    col = (np.asarray(x_dst) - x_src[0]) / (x_src[1] - x_src[0])
    row = (np.asarray(y_dst) - y_src[0]) / (y_src[1] - y_src[0])
    col_grid, row_grid = np.meshgrid(col, row)
    sampled = map_coordinates(
        values, [row_grid.ravel(), col_grid.ravel()],
        order=1, mode="constant", cval=np.nan,
    )
    return sampled.reshape(row_grid.shape)


def _metrics(plotter, vendor):
    valid = np.isfinite(plotter) & np.isfinite(vendor)
    valid &= (vendor >= MIN_DBZ) & (plotter >= MIN_DBZ)
    if valid.sum() < 100:
        return None
    diff = plotter[valid] - vendor[valid]
    truth = vendor[valid] >= ECHO_THRESHOLD_DBZ
    hit = (plotter[valid] >= ECHO_THRESHOLD_DBZ) & truth
    false_alarm = (plotter[valid] >= ECHO_THRESHOLD_DBZ) & ~truth
    miss = (plotter[valid] < ECHO_THRESHOLD_DBZ) & truth
    pod = hit.sum() / max(truth.sum(), 1)
    far = false_alarm.sum() / max(hit.sum() + false_alarm.sum(), 1)
    csi = hit.sum() / max(hit.sum() + false_alarm.sum() + miss.sum(), 1)
    return {
        "n": int(valid.sum()),
        "bias_db": float(np.mean(diff)),
        "rmse_db": float(np.sqrt(np.mean(diff ** 2))),
        "corr": float(np.corrcoef(plotter[valid], vendor[valid])[0, 1]),
        "within_2db": float(np.mean(np.abs(diff) <= 2.0)),
        "within_5db": float(np.mean(np.abs(diff) <= 5.0)),
        "pod_20dbz": float(pod),
        "far_20dbz": float(far),
        "csi_20dbz": float(csi),
    }


def _print_metrics(label, metrics):
    if metrics is None:
        print(f"  {label}: too few overlapping pixels to compare")
        return
    print(f"  {label}:")
    print(f"    pixels compared : {metrics['n']}")
    print(f"    bias            : {metrics['bias_db']:+.2f} dB")
    print(f"    RMSE            : {metrics['rmse_db']:.2f} dB")
    print(f"    correlation     : {metrics['corr']:.3f}")
    print(f"    within +/-2 dB  : {metrics['within_2db']:.1%}")
    print(f"    within +/-5 dB  : {metrics['within_5db']:.1%}")
    print(f"    POD @20 dBZ     : {metrics['pod_20dbz']:.3f}")
    print(f"    FAR @20 dBZ     : {metrics['far_20dbz']:.3f}")
    print(f"    CSI @20 dBZ     : {metrics['csi_20dbz']:.3f}")


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    volume_path = Path(sys.argv[1])
    if len(sys.argv) > 2:
        vendor_path = Path(sys.argv[2])
    else:
        # Sibling vendor file is <stem>.cmax where <stem> drops the
        # '.vol.nc4' / '.vol' suffixes: with_suffix('.cmax') alone would
        # wrongly give '<stem>.vol.cmax'.
        stem = volume_path.name
        for suffix in (".vol.nc4", ".vol"):
            if stem.endswith(suffix):
                stem = stem[: -len(suffix)]
                break
        vendor_path = volume_path.with_name(stem + ".cmax")
    if not volume_path.exists():
        print(f"volume not found: {volume_path}")
        return 1
    if not vendor_path.exists():
        print(f"vendor CMAX not found: {vendor_path}")
        return 1

    vendor = read_rainbow_cmax(vendor_path)["prebuilt_cmax"]
    vendor_field = vendor["field"]
    vendor_x = vendor["x_km"]
    vendor_y = vendor["y_km"]
    print(f"volume : {volume_path.name}")
    print(f"vendor : {vendor_path.name} (grid {vendor_field.shape}, {vendor['grid_resolution_km']} km)")
    print(f"vendor peak: {float(np.ma.max(vendor_field)):.2f} dBZ")

    results = {}
    for label, use_qc in (("QC on", True), ("QC off", False)):
        radar_data = load_radar_file(volume_path)
        if use_qc:
            slices, _report = apply_quality_control(
                radar_data["slice_data_list"], volume_path)
            radar_data["slice_data_list"] = slices
        product = build_cmax(
            radar_data["slice_data_list"],
            GRID_RESOLUTION_KM,
            radar_data["time_label"],
            radar_data["radar_site"],
        )
        field = np.ma.filled(np.ma.asarray(product["field"], dtype=float), np.nan)
        x_km = product["x_km"]
        y_km = product["y_km"]
        peak = float(np.nanmax(field)) if np.isfinite(field).any() else float("nan")
        print(f"\nplotter {label}: peak {peak:.2f} dBZ")
        # Try both row orientations; keep the better correlation.
        best = None
        for flip in (False, True):
            vendor_on_plotter = _resample(
                vendor_field, vendor_x, vendor_y, x_km, y_km, flip_y=flip)
            metrics = _metrics(field, vendor_on_plotter)
            corr = metrics["corr"] if metrics else -2.0
            if best is None or corr > best[0]:
                best = (corr, flip, metrics)
        print(f"  orientation: {'flipped y' if best[1] else 'as stored'} (corr {best[0]:.3f})")
        _print_metrics(f"plotter vs vendor ({label})", best[2])
        results[label] = best[2]

    qc_on = results.get("QC on") or {}
    qc_off = results.get("QC off") or {}
    if qc_on and qc_off:
        print("\nQC effect (on - off):")
        print(f"  CSI @20 dBZ: {qc_on['csi_20dbz'] - qc_off['csi_20dbz']:+.3f}")
        print(f"  FAR @20 dBZ: {qc_on['far_20dbz'] - qc_off['far_20dbz']:+.3f}")
        print(f"  bias       : {qc_on['bias_db'] - qc_off['bias_db']:+.2f} dB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
