#!/usr/bin/env python3
"""Offline builder for two-layer polar clutter-frequency maps (.npz).

Accumulates per-polar-gate echo occurrence frequencies (fraction of scans
with finite reflectivity ``dBZ >= echo_dbz_min``) on the native polar
``(elevation, azimuth, range)`` grid for two separate scan pools:

- ``clutter_freq_static``: built from clear-air scans (``--clear-air-list``)
- ``clutter_freq_duct``: built from evening surface-ducting scans (``--duct-list``)

Zero-scan safety (P0.3 blocker):
    When ZERO valid scans are supplied (or fewer than ``--min-scans``), this
    script STILL succeeds (exit 0), prints an explicit ``EMPTY`` warning, and
    writes a valid ``.npz`` flagged ``empty=True, n_scans=0`` with all-zero
    arrays so ``radar_products.static_maps.load_static_maps`` treats it as
    inactive.  Data is NEVER invented, extrapolated, or smoothed.

Usage:
    python scripts/build_clutter_maps.py \
        --clear-air-list clear_air.txt \
        --duct-list duct.txt \
        --output maps/clutter_maps.npz \
        --echo-dbz-min 10.0 \
        --min-scans 1
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np


def _read_scan_list(list_path: Path | None) -> tuple[list[Path], str]:
    """Read one scan path per line (ignoring blank lines and '#' comments)."""
    if list_path is None:
        return [], hashlib.sha256(b"").hexdigest()
    raw_lines = list_path.read_text(encoding="utf-8").splitlines()
    entries = []
    for line in raw_lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        entries.append(stripped)
    digest = hashlib.sha256("\n".join(entries).encode("utf-8")).hexdigest()
    return [Path(item) for item in entries], digest


def _extract_sorted_grid(slice_data_list):
    """Extract sorted slices and canonical polar grid vectors from one volume."""
    ordered = sorted(slice_data_list, key=lambda item: float(item["elevation"]))
    if not ordered:
        return None
    ref = ordered[0]
    az = np.asarray(ref["azimuth_centers"], dtype=float)
    edges = np.asarray(ref["range_edges_km"], dtype=float)
    rng = (edges[:-1] + edges[1:]) / 2.0
    elevs = np.array([float(sl["elevation"]) for sl in ordered], dtype=float)
    for sl in ordered:
        sl_az = np.asarray(sl["azimuth_centers"], dtype=float)
        sl_edges = np.asarray(sl["range_edges_km"], dtype=float)
        sl_rng = (sl_edges[:-1] + sl_edges[1:]) / 2.0
        if sl_az.shape != az.shape or not np.allclose(sl_az, az, atol=0.5):
            return None
        if sl_rng.shape != rng.shape or not np.allclose(sl_rng, rng, atol=0.1):
            return None
    return ordered, elevs, az, rng


def _grids_match(ref_grid, cand_grid) -> bool:
    ref_elevs, ref_az, ref_rng = ref_grid
    cand_elevs, cand_az, cand_rng = cand_grid
    if ref_elevs.shape != cand_elevs.shape or not np.allclose(ref_elevs, cand_elevs, atol=0.06):
        return False
    if ref_az.shape != cand_az.shape:
        return False
    az_diff = np.abs((cand_az - ref_az + 180.0) % 360.0 - 180.0)
    if float(np.max(az_diff)) > 0.5:
        return False
    if ref_rng.shape != cand_rng.shape or not np.allclose(ref_rng, cand_rng, atol=0.1):
        return False
    return True


def accumulate_clutter_maps(
    static_volumes: list[dict],
    duct_volumes: list[dict],
    echo_dbz_min: float = 10.0,
    min_scans: int = 1,
) -> dict:
    """Accumulate raw per-gate echo frequencies from in-memory radar volumes.

    No smoothing or interpolation is applied.  Volumes whose polar grid does
    not match the first accepted volume are skipped with a warning printed to
    stderr.
    """
    ref_grid = None
    static_hits = None
    duct_hits = None
    n_static = 0
    n_duct = 0
    skipped = 0

    for pool_name, volumes in (("static", static_volumes), ("duct", duct_volumes)):
        for idx, vol in enumerate(volumes):
            parsed = _extract_sorted_grid(vol.get("slice_data_list") or [])
            if parsed is None:
                print(
                    f"WARNING: skipping {pool_name} volume #{idx}: inconsistent or empty sweep grid.",
                    file=sys.stderr,
                )
                skipped += 1
                continue
            ordered, elevs, az, rng = parsed
            cand_grid = (elevs, az, rng)
            if ref_grid is None:
                ref_grid = cand_grid
                shape = (elevs.size, az.size, rng.size)
                static_hits = np.zeros(shape, dtype=np.int64)
                duct_hits = np.zeros(shape, dtype=np.int64)
            elif not _grids_match(ref_grid, cand_grid):
                print(
                    f"WARNING: skipping {pool_name} volume #{idx}: polar grid does not match reference scan.",
                    file=sys.stderr,
                )
                skipped += 1
                continue

            for e_idx, sl in enumerate(ordered):
                dbz = np.ma.filled(np.ma.asarray(sl["field"], dtype=float), np.nan)
                hit = np.isfinite(dbz) & (dbz >= echo_dbz_min)
                if pool_name == "static":
                    static_hits[e_idx] += hit.astype(np.int64)
                else:
                    duct_hits[e_idx] += hit.astype(np.int64)

            if pool_name == "static":
                n_static += 1
            else:
                n_duct += 1

    active_static = n_static >= min_scans and n_static > 0
    active_duct = n_duct >= min_scans and n_duct > 0
    is_empty = ref_grid is None or (not active_static and not active_duct)

    if is_empty:
        az_placeholder = np.arange(360, dtype=float)
        rng_placeholder = np.array([0.5], dtype=float)
        zeros = np.zeros((az_placeholder.size, rng_placeholder.size), dtype=np.float32)
        return {
            "empty": np.array(True),
            "n_scans": np.array(0, dtype=np.int64),
            "n_scans_static": np.array(n_static, dtype=np.int64),
            "n_scans_duct": np.array(n_duct, dtype=np.int64),
            "skipped_scans": np.array(skipped, dtype=np.int64),
            "azimuth_centers_deg": az_placeholder,
            "range_centers_km": rng_placeholder,
            "clutter_freq_static": zeros,
            "clutter_freq_duct": zeros.copy(),
            "echo_dbz_min": np.array(float(echo_dbz_min), dtype=np.float64),
            "min_scans": np.array(int(min_scans), dtype=np.int64),
        }

    elevs, az, rng = ref_grid
    freq_static = (
        (static_hits / float(n_static)).astype(np.float32)
        if active_static
        else np.zeros_like(static_hits, dtype=np.float32)
    )
    freq_duct = (
        (duct_hits / float(n_duct)).astype(np.float32)
        if active_duct
        else np.zeros_like(duct_hits, dtype=np.float32)
    )
    if elevs.size == 1:
        freq_static = freq_static[0]
        freq_duct = freq_duct[0]

    return {
        "empty": np.array(False),
        "n_scans": np.array(int((n_static if active_static else 0) + (n_duct if active_duct else 0)), dtype=np.int64),
        "n_scans_static": np.array(int(n_static if active_static else 0), dtype=np.int64),
        "n_scans_duct": np.array(int(n_duct if active_duct else 0), dtype=np.int64),
        "skipped_scans": np.array(int(skipped), dtype=np.int64),
        "elevations_deg": elevs,
        "azimuth_centers_deg": az,
        "range_centers_km": rng,
        "clutter_freq_static": freq_static,
        "clutter_freq_duct": freq_duct,
        "echo_dbz_min": np.array(float(echo_dbz_min), dtype=np.float64),
        "min_scans": np.array(int(min_scans), dtype=np.int64),
    }


def _load_volumes(paths: list[Path], pool_name: str) -> list[dict]:
    if not paths:
        return []
    # Lazy import so --dry-run and empty-list execution do not require netCDF4.
    from radar_products.source import load_radar_file

    volumes = []
    for path in paths:
        if not path.exists():
            print(f"WARNING: {pool_name} scan missing on disk: {path}", file=sys.stderr)
            continue
        try:
            volumes.append(load_radar_file(path))
        except Exception as exc:
            print(f"WARNING: failed to read {pool_name} scan {path}: {exc}", file=sys.stderr)
    return volumes


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build two-layer polar clutter-frequency maps (.npz) from clear-air and ducting scan lists.",
    )
    parser.add_argument(
        "--clear-air-list",
        type=Path,
        default=None,
        help="Text file with one clear-air volume path per line (static clutter pool).",
    )
    parser.add_argument(
        "--duct-list",
        type=Path,
        default=None,
        help="Text file with one evening ducting volume path per line (duct clutter pool).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output .npz path (required unless --dry-run is set).",
    )
    parser.add_argument(
        "--echo-dbz-min",
        type=float,
        default=10.0,
        help="Minimum reflectivity (dBZ) counted as an echo occurrence (default: 10.0).",
    )
    parser.add_argument(
        "--min-scans",
        type=int,
        default=1,
        help="Minimum number of valid scans required for a pool to be active (default: 1).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report candidate counts and provenance only; do not read volumes or write output.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.dry_run and args.output is None:
        parser.error("--output is required unless --dry-run is specified.")

    if args.clear_air_list is not None and not args.clear_air_list.exists():
        print(f"clear-air list not found: {args.clear_air_list}", file=sys.stderr)
        return 1
    if args.duct_list is not None and not args.duct_list.exists():
        print(f"duct list not found: {args.duct_list}", file=sys.stderr)
        return 1

    static_paths, static_sha = _read_scan_list(args.clear_air_list)
    duct_paths, duct_sha = _read_scan_list(args.duct_list)

    static_existing = [p for p in static_paths if p.exists()]
    duct_existing = [p for p in duct_paths if p.exists()]

    print("=== build_clutter_maps ===")
    print(f"  clear-air candidates : {len(static_paths)} listed ({len(static_existing)} on disk)")
    print(f"  duct candidates      : {len(duct_paths)} listed ({len(duct_existing)} on disk)")
    print(f"  echo_dbz_min         : {args.echo_dbz_min:g} dBZ")
    print(f"  min_scans            : {args.min_scans}")
    print(f"  clear-air list sha256: {static_sha[:16]}")
    print(f"  duct list sha256     : {duct_sha[:16]}")

    if args.dry_run:
        if len(static_existing) < args.min_scans and len(duct_existing) < args.min_scans:
            print(
                "WARNING: EMPTY clutter map candidate pools (0 usable pools meeting "
                f"min_scans={args.min_scans}); output map would be flagged empty=True/INACTIVE."
            )
        print("  mode                 : dry-run (no files written)")
        return 0

    static_vols = _load_volumes(static_paths, "clear-air")
    duct_vols = _load_volumes(duct_paths, "duct")
    payload = accumulate_clutter_maps(
        static_vols,
        duct_vols,
        echo_dbz_min=args.echo_dbz_min,
        min_scans=args.min_scans,
    )
    payload["clear_air_list_sha256"] = np.array(static_sha)
    payload["duct_list_sha256"] = np.array(duct_sha)
    payload["clear_air_scan_count"] = np.array(len(static_paths), dtype=np.int64)
    payload["duct_scan_count"] = np.array(len(duct_paths), dtype=np.int64)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, **payload)

    if bool(payload["empty"].item()):
        print(
            "WARNING: EMPTY clutter map written "
            f"(empty=True, n_scans=0, static={int(payload['n_scans_static'])}, "
            f"duct={int(payload['n_scans_duct'])}) to {args.output}. "
            "Loader will treat this file as INACTIVE; never invent or smooth clutter data."
        )
    else:
        print(
            f"  wrote active map     : {args.output} "
            f"(n_scans={int(payload['n_scans'])}, static={int(payload['n_scans_static'])}, "
            f"duct={int(payload['n_scans_duct'])})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
