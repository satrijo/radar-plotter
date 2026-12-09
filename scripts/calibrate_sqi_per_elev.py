#!/usr/bin/env python3
"""Offline per-elevation SQI noise-threshold sweep (diagnostic raw table + JSON).

Sweeps candidate SQI thresholds per elevation using ``apply_quality_control``
with ONLY the noise-rule SQI threshold varying (all other QC rules stay at
production defaults).

PROXY TRUTH DEFINITIONS (documented per P0.3)
---------------------------------------------
Because no per-gate per-elevation ground truth exists (and vendor ``.cmax``
is a 2D column-maximum composite that cannot isolate a single elevation's SQI
gate cut), this sweep evaluates the following PROXY classes:

- Confident-rain proxy: ``dBZ in [30, 70] & RhoHV >= 0.90 & SQI finite``
  - ``TP``: confident-rain gate with ``SQI >= t``
  - ``FN``: confident-rain gate with ``SQI < t``
- Weak far-range artifact proxy: ``dBZ < 20 & range > 150 km & RhoHV < 0.85 & SQI finite``
  - ``FP``: weak far-range artifact gate kept by the noise rule (``SQI >= t``)
  - ``TN``: weak far-range artifact gate removed by the noise rule (``SQI < t``)

Metrics reported per elevation per threshold ``t``:
  ``POD = TP / (TP + FN)``
  ``FAR = FP / (TP + FP)``
  ``CSI = TP / (TP + FP + FN)``
  ``confident_rain_loss_pct = 100 * FN / (TP + FN)``
  ``weak_gate_cut_pct       = 100 * TN / (FP + TN)``

WHY AUTOMATED RECOMMENDATION IS DISABLED (PROXY TRUTH INDEFENSIBLE)
-------------------------------------------------------------------
During implementation, three structural flaws were identified in the proxy
truth above that make automated SQI threshold selection indefensible:

1. **Domain mismatch with ``QC_NOISE_DBZ_MAX = 20.0``**: The actual noise rule
   in ``qc.py`` ONLY acts on gates with ``dBZ < 20.0``.  A gate with
   ``dBZ in [30, 70]`` is NEVER removed by ``BIT_NOISE`` at any ``t``
   (``fn_actual_noise_rule == 0`` identically).  Even evaluating raw ``SQI < t``
   on ``30-70 dBZ`` tests high-SNR cores rather than the ``10-20 dBZ`` band
   where ``QC_NOISE_SQI_MIN`` actually acts.
2. **Overlap with ``BIT_CLUTTER`` (``RhoHV < 0.80``)**: The artifact proxy
   ``RhoHV < 0.85`` includes gates with ``RhoHV < 0.80``, which are already
   masked by the ordinary clutter rule regardless of ``t``; crediting their
   removal to SQI double-counts ``BIT_CLUTTER``.
3. **Unmeasured loss of real light rain / gust fronts (``10-20 dBZ``)**: The
   Dec 2026 QC audit lowered ``QC_NOISE_SQI_MIN`` from ``0.50 -> 0.25``
   specifically because ``0.50`` scrubbed real ``10-20 dBZ`` gust fronts,
   outflow boundaries, and sheared flanks.  Because this proxy has NO
   light-rain truth class inside ``dBZ < 20``, CSI is monotonically biased
   toward raising ``t`` without bounding real light-rain loss.

Therefore, this script emits the full raw sweep table (including diagnostic
``light_rain_loss_%`` on ``10 <= dBZ < 20 & RhoHV >= 0.90`` and
``clutter_overlap_%``), writes the JSON report, and **STOPS automated
recommendation** (every elevation remains ``keep 0.25``; ``config.py`` is
NEVER modified and ``QC_NOISE_SQI_MIN_BY_ELEV`` stays empty ``{}``).

Usage:
    python scripts/calibrate_sqi_per_elev.py \
        --data-dir /path/to/scans \
        --scans scan1.vol.nc4,scan2.vol.nc4 \
        --output sqi_sweep.json
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from radar_products import qc

DEFAULT_THRESHOLDS_SWEEP = (0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50)

RECOMMENDATION_DISABLED_REASONS = [
    (
        "Domain mismatch with QC_NOISE_DBZ_MAX=20.0: BIT_NOISE never removes "
        "30-70 dBZ gates (fn_actual_noise_rule=0), and raw SQI<t on 30-70 dBZ "
        "measures high-SNR cores rather than the <20 dBZ noise-rule domain."
    ),
    (
        "Overlap with BIT_CLUTTER (RhoHV<0.80): weak far-range artifacts with "
        "RhoHV<0.80 are already removed by ordinary clutter QC regardless of SQI."
    ),
    (
        "Unmeasured 10-20 dBZ light-rain / gust-front loss: the proxy lacks a "
        "light-rain truth class in <20 dBZ, biasing CSI toward higher SQI cuts "
        "that re-introduce the Dec 2026 gust-front scrubbing defect."
    ),
]


def _clone_slices(slice_data_list):
    cloned = []
    for sl in slice_data_list:
        item = dict(sl)
        item["field"] = np.ma.array(sl["field"], copy=True)
        cloned.append(item)
    return cloned


def _resolve_scan_paths(scans_arg: str, data_dir: Path | None) -> list[Path]:
    candidate_file = Path(scans_arg)
    if candidate_file.is_file():
        tokens = [
            line.strip()
            for line in candidate_file.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
    else:
        tokens = [tok.strip() for tok in scans_arg.split(",") if tok.strip()]

    paths = []
    for tok in tokens:
        p = Path(tok)
        if not p.is_absolute() and data_dir is not None:
            p = data_dir / p
        paths.append(p)
    return paths


def run_sqi_sweep(
    volume_records: list[dict],
    thresholds: list[float] | tuple[float, ...] = DEFAULT_THRESHOLDS_SWEEP,
) -> dict:
    """Run the per-elevation SQI sweep across one or more radar volume records.

    Each record in ``volume_records`` is a dict with:
      - ``path``: Path (passed to ``apply_quality_control``)
      - ``slice_data_list``: list of sweep dicts
      - ``radar_alt_km``: float (optional, default 0.0)
      - ``companions``: optional pre-loaded companion dict ``{"SQI": ..., "RhoHV": ..., "ZDR": ...}``
        (when provided, avoids disk reads; used by synthetic tests and ``--synthetic-demo``).
    """
    # Collect all distinct elevations across input volumes
    elev_set = set()
    for rec in volume_records:
        for sl in rec["slice_data_list"]:
            elev_set.add(float(sl["elevation"]))
    elevations = sorted(elev_set)

    # Accumulators keyed by (elev, threshold)
    stats: dict[tuple[float, float], dict[str, int]] = {}
    for elev in elevations:
        for t in thresholds:
            stats[(elev, float(t))] = {
                "tp": 0,
                "fn": 0,
                "fn_actual_noise_rule": 0,
                "fp": 0,
                "tn": 0,
                "artifact_clutter_overlap": 0,
                "light_rain_total": 0,
                "light_rain_removed_by_noise": 0,
            }

    orig_load_comp = qc.load_companion_slices
    orig_comp_paths = qc.companion_paths

    for rec in volume_records:
        path = Path(rec["path"])
        radar_alt_km = float(rec.get("radar_alt_km", 0.0))
        preloaded_comp = rec.get("companions")

        if preloaded_comp is not None:
            companions = preloaded_comp
            qc.load_companion_slices = lambda _p, _c=preloaded_comp: _c
            qc.companion_paths = lambda _p: {}
        else:
            companions = orig_load_comp(path)

        try:
            for t in thresholds:
                t_val = float(t)
                sqi_table = {elev: t_val for elev in elevations}
                slices_copy = _clone_slices(rec["slice_data_list"])
                out_slices, _report = qc.apply_quality_control(
                    slices_copy,
                    path,
                    thresholds={"noise_sqi_min_by_elev": sqi_table},
                    radar_alt_km=radar_alt_km,
                )

                for raw_sl, qc_sl in zip(rec["slice_data_list"], out_slices):
                    elev = float(raw_sl["elevation"])
                    dbz = np.ma.filled(np.ma.asarray(raw_sl["field"], dtype=float), np.nan)
                    sqi_sl = qc._match_by_elevation(companions.get("SQI", []), elev)
                    rho_sl = qc._match_by_elevation(companions.get("RhoHV", []), elev)
                    sqi = qc._aligned_companion_field(raw_sl, sqi_sl)
                    rho = qc._aligned_companion_field(raw_sl, rho_sl)
                    if sqi is None or rho is None:
                        continue

                    centres_km = qc._range_centers_km(raw_sl)
                    flags = qc_sl["qc_flags"]
                    noise_hit = (flags & qc.BIT_NOISE) != 0
                    clutter_hit = (flags & qc.BIT_CLUTTER) != 0

                    finite_all = np.isfinite(dbz) & np.isfinite(sqi) & np.isfinite(rho)

                    # Proxy class 1: confident rain (30-70 dBZ, RhoHV >= 0.90)
                    conf_rain = finite_all & (dbz >= 30.0) & (dbz <= 70.0) & (rho >= 0.90)
                    # Proxy class 2: weak far-range artifact (<20 dBZ, >150 km, RhoHV < 0.85)
                    weak_art = finite_all & (dbz < 20.0) & (centres_km[None, :] > 150.0) & (rho < 0.85)
                    # Diagnostic class: light rain inside noise-rule domain (10-20 dBZ, RhoHV >= 0.90)
                    light_rain = finite_all & (dbz >= 10.0) & (dbz < 20.0) & (rho >= 0.90)

                    acc = stats[(elev, t_val)]
                    acc["tp"] += int((conf_rain & (sqi >= t_val)).sum())
                    acc["fn"] += int((conf_rain & (sqi < t_val)).sum())
                    acc["fn_actual_noise_rule"] += int((conf_rain & noise_hit).sum())
                    acc["fp"] += int((weak_art & ~noise_hit).sum())
                    acc["tn"] += int((weak_art & noise_hit).sum())
                    acc["artifact_clutter_overlap"] += int((weak_art & clutter_hit).sum())
                    acc["light_rain_total"] += int(light_rain.sum())
                    acc["light_rain_removed_by_noise"] += int((light_rain & noise_hit).sum())
        finally:
            qc.load_companion_slices = orig_load_comp
            qc.companion_paths = orig_comp_paths

    rows = []
    recommendations = {}
    for elev in elevations:
        for t in thresholds:
            t_val = float(t)
            acc = stats[(elev, t_val)]
            tp, fn, fp, tn = acc["tp"], acc["fn"], acc["fp"], acc["tn"]
            pod = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
            far = fp / (tp + fp) if (tp + fp) > 0 else float("nan")
            csi = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else float("nan")
            rain_loss_pct = 100.0 * fn / (tp + fn) if (tp + fn) > 0 else 0.0
            weak_cut_pct = 100.0 * tn / (fp + tn) if (fp + tn) > 0 else 0.0
            light_loss_pct = (
                100.0 * acc["light_rain_removed_by_noise"] / acc["light_rain_total"]
                if acc["light_rain_total"] > 0
                else 0.0
            )
            clutter_ovl_pct = (
                100.0 * acc["artifact_clutter_overlap"] / (fp + tn)
                if (fp + tn) > 0
                else 0.0
            )
            rows.append({
                "elevation_deg": elev,
                "threshold": t_val,
                "tp": tp,
                "fn": fn,
                "fn_actual_noise_rule": acc["fn_actual_noise_rule"],
                "fp": fp,
                "tn": tn,
                "pod": pod,
                "far": far,
                "csi": csi,
                "confident_rain_loss_pct": rain_loss_pct,
                "weak_gate_cut_pct": weak_cut_pct,
                "light_rain_loss_pct": light_loss_pct,
                "artifact_clutter_overlap_pct": clutter_ovl_pct,
            })
        recommendations[f"{elev:g}"] = "keep 0.25 (recommendation disabled: proxy truth indefensible)"

    return {
        "n_volumes": len(volume_records),
        "elevations_deg": elevations,
        "thresholds": [float(t) for t in thresholds],
        "proxy_truth_definition": {
            "confident_rain": "dBZ in [30, 70] & RhoHV >= 0.90 & SQI finite (TP: SQI >= t, FN: SQI < t)",
            "weak_far_range_artifact": "dBZ < 20 & range > 150 km & RhoHV < 0.85 & SQI finite (FP: kept by noise rule, TN: removed by noise rule)",
            "diagnostic_light_rain": "dBZ in [10, 20) & RhoHV >= 0.90 & SQI finite (measures actual BIT_NOISE loss inside noise-rule domain)",
        },
        "recommendation_status": "disabled_indefensible_proxy",
        "recommendation_disabled_reasons": list(RECOMMENDATION_DISABLED_REASONS),
        "recommended_table": {},
        "per_elevation_recommendation": recommendations,
        "rows": rows,
    }


def make_synthetic_demo_volume() -> dict:
    """Build a small synthetic 3-elevation volume (0.5, 4.6, 6.2 deg) for VM smoke tests."""
    rng_bins = 200  # 1.0 km bins -> 0..200 km (so bins 150..199 are >150 km)
    n_az = 12
    range_edges_km = np.arange(rng_bins + 1, dtype=float) * 1.0
    az_centers = np.arange(n_az, dtype=float) * 30.0
    az_edges = np.arange(n_az + 1, dtype=float) * 30.0

    slices = []
    companions = {"SQI": [], "RhoHV": [], "ZDR": []}
    for elev, art_sqi_base in ((0.5, 0.22), (4.6, 0.34), (6.2, 0.38)):
        dbz = np.full((n_az, rng_bins), np.nan)
        sqi = np.full((n_az, rng_bins), 0.95)
        rho = np.full((n_az, rng_bins), 0.98)
        zdr = np.full((n_az, rng_bins), 0.2)

        # Confident rain block: range 20..60 km, dBZ 40, RhoHV 0.97, SQI 0.85
        dbz[:, 20:60] = 40.0
        sqi[:, 20:60] = 0.85
        rho[:, 20:60] = 0.97

        # Light stratiform rain / gust-front flank: range 60..80 km, dBZ 15, RhoHV 0.95, SQI 0.28..0.42
        dbz[:, 60:80] = 15.0
        sqi[:, 60:80] = np.linspace(0.26, 0.44, 20)[None, :]
        rho[:, 60:80] = 0.95

        # Weak far-range artifacts: range 155..195 km, dBZ 14, RhoHV 0.72..0.84, SQI spread around art_sqi_base
        dbz[:, 155:195] = 14.0
        sqi[:, 155:195] = np.linspace(art_sqi_base - 0.12, art_sqi_base + 0.12, 40)[None, :]
        rho[:, 155:195] = np.linspace(0.72, 0.84, 40)[None, :]

        slices.append({
            "elevation": elev,
            "field_name": "dBZ",
            "field": np.ma.masked_invalid(dbz),
            "azimuth_centers": az_centers.copy(),
            "azimuth_edges": az_edges.copy(),
            "range_edges_km": range_edges_km.copy(),
            "stop_range_km": float(range_edges_km[-1]),
        })
        companions["SQI"].append({"elevation": elev, "field": np.ma.masked_invalid(sqi)})
        companions["RhoHV"].append({"elevation": elev, "field": np.ma.masked_invalid(rho)})
        companions["ZDR"].append({"elevation": elev, "field": np.ma.masked_invalid(zdr)})

    return {
        "path": Path("synthetic_demo.vol.nc4"),
        "slice_data_list": slices,
        "radar_alt_km": 0.03,
        "companions": companions,
    }


def _fmt_float(val: float, spec: str) -> str:
    return "   nan" if not np.isfinite(val) else format(val, spec)


def print_sweep_table(result: dict, synthetic: bool = False) -> None:
    tag = " [SYNTHETIC DEMO]" if synthetic else ""
    print(f"=== Per-Elevation SQI Calibration Sweep{tag} ===")
    print(f"  volumes evaluated : {result['n_volumes']}")
    print("  PROXY TRUTH (NOT per-gate ground truth):")
    print("    TP/FN = confident rain (dBZ 30-70, RhoHV>=0.90, SQI finite; SQI>=t vs SQI<t)")
    print("    FP/TN = weak far-range artifact (dBZ<20, range>150km, RhoHV<0.85; kept vs removed by noise rule)")
    print("    Diag  = light_loss% on 10<=dBZ<20 & RhoHV>=0.90 (actual noise-rule domain); clut_ovl% = artifact also hit by BIT_CLUTTER")
    print(
        "  NOTE: Automated recommendation is DISABLED (proxy truth indefensible -- "
        "30-70 dBZ is outside QC_NOISE_DBZ_MAX=20, RhoHV<0.80 overlaps BIT_CLUTTER, "
        "and <20 dBZ light-rain loss is absent from CSI). QC_NOISE_SQI_MIN_BY_ELEV remains EMPTY {}."
    )
    print()
    header = (
        f"{'elev':>5} {'sqi_t':>5} {'TP':>7} {'FN':>6} {'FP':>7} {'TN':>7} "
        f"{'POD':>6} {'FAR':>6} {'CSI':>6} {'rainLoss%':>9} {'weakCut%':>8} "
        f"{'lightLoss%':>10} {'clutOvl%':>8}"
    )
    print(header)
    print("-" * len(header))
    for row in result["rows"]:
        print(
            f"{row['elevation_deg']:5.1f} {row['threshold']:5.2f} "
            f"{row['tp']:7d} {row['fn']:6d} {row['fp']:7d} {row['tn']:7d} "
            f"{_fmt_float(row['pod'], '6.3f')} {_fmt_float(row['far'], '6.3f')} {_fmt_float(row['csi'], '6.3f')} "
            f"{row['confident_rain_loss_pct']:9.3f} {row['weak_gate_cut_pct']:8.2f} "
            f"{row['light_rain_loss_pct']:10.2f} {row['artifact_clutter_overlap_pct']:8.2f}"
        )
    print("\nRecommendations (never auto-applied to config.py):")
    for elev_key, rec in result["per_elevation_recommendation"].items():
        print(f"  elev {elev_key:>4} deg : {rec}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Sweep candidate per-elevation SQI noise thresholds and print raw diagnostic table + JSON.",
    )
    parser.add_argument("--data-dir", type=Path, default=None, help="Base directory for --scans entries.")
    parser.add_argument(
        "--scans",
        type=str,
        default=None,
        help="Comma-separated list of scan files or path to a newline-delimited scan list file.",
    )
    parser.add_argument(
        "--thresholds",
        type=str,
        default=",".join(f"{t:.2f}" for t in DEFAULT_THRESHOLDS_SWEEP),
        help="Comma-separated candidate SQI thresholds (default: 0.15..0.50 step 0.05).",
    )
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path.")
    parser.add_argument(
        "--synthetic-demo",
        action="store_true",
        help="Run the sweep on a built-in synthetic 3-elevation volume (for VM smoke verification).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    thresholds = [float(tok.strip()) for tok in args.thresholds.split(",") if tok.strip()]

    if args.synthetic_demo:
        records = [make_synthetic_demo_volume()]
    else:
        if not args.scans:
            parser.error("--scans is required unless --synthetic-demo is passed.")
        scan_paths = _resolve_scan_paths(args.scans, args.data_dir)
        if not scan_paths:
            print("No scan paths resolved.", file=sys.stderr)
            return 1
        # Lazy import so --synthetic-demo and unit tests do not require netCDF4.
        from radar_products.source import load_radar_file

        records = []
        for path in scan_paths:
            if not path.exists():
                print(f"scan not found: {path}", file=sys.stderr)
                return 1
            vol = load_radar_file(path)
            records.append({
                "path": path,
                "slice_data_list": vol["slice_data_list"],
                "radar_alt_km": float((vol.get("radar_site") or {}).get("alt_km", 0.0)),
            })

    result = run_sqi_sweep(records, thresholds=thresholds)
    print_sweep_table(result, synthetic=bool(args.synthetic_demo))

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        # Convert NaN to None for strict JSON compliance
        def _sanitize(obj):
            if isinstance(obj, float) and not np.isfinite(obj):
                return None
            if isinstance(obj, dict):
                return {k: _sanitize(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [_sanitize(v) for v in obj]
            return obj

        args.output.write_text(json.dumps(_sanitize(result), indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote JSON sweep report to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
