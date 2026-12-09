#!/usr/bin/env python3
"""Offline daily calibration & consistency monitor for dual-pol radar volumes.

P0.4 standalone diagnostic script.  It NEVER alters QC rules or render paths.

Per-scan metrics computed on raw (pre-QC) sweeps:
1. Header calibration constants (``rspradconst_h``, ``rspradconst_v``,
   ``noise_h``, ``noise_v``) via ``radar_products.metadata.extract_calibration_metadata``.
   Note on double-open: ``radar_products.source.load_netcdf_volume`` opens the
   ``.vol.nc4`` file inside a ``with Dataset(path)`` block and closes it before
   returning, so this script opens the ``.vol.nc4`` file directly with
   ``netCDF4.Dataset`` once for header extraction and lets ``load_radar_file``
   open it separately to read slices.
2. Light-rain ZDR median (``zdr_median_light_rain``) over gates satisfying
   ``20 <= dBZ <= 25``, ``RhoHV > 0.98``, and ``beam_height_km < 3.0``
   (heights via ``qc._beam_height_km``), requiring ``n_gates >= 1000``
   (``MIN_GATES_LIGHT_RAIN_ZDR``).
3. Light-rain H/V/ZDR internal consistency residual (``zdr_residual_dbz_dbzv``):
   ``median(dBZ - dBZv - ZDR)`` over the same light-rain gate selection
   (requires ``dBZv`` and ``ZDR`` companions; ``n_gates >= 100``,
   ``MIN_GATES_RES_HV``).
   Sign convention: ideally ``ZDR = dBZ - dBZv``, so an additive bias ``+delta``
   in ``ZDR`` shifts ``dBZ - dBZv - ZDR`` by ``-delta``.
4. Moderate-rain polarimetric self-consistency (``35 <= dBZ <= 45``,
   ``RhoHV > 0.98``, ``beam_height_km < 3.0``, ``n_gates >= 500``,
   ``MIN_GATES_SC``):
   - Empirical S-band Z-ZDR relation (derived by equating Marshall & Palmer
     1948 ``Z = 200 * R^1.6``, also used in ``radar_products/config.py``, with
     the Ryzhkov, Giangrande & Schuur 2005 JPOLE S-band polarimetric estimator
     ``R(Z_h, Z_dr) = 0.0142 * Z_h^0.770 * 10^(-0.167 * Z_dr)``):
         ``ZDR_exp(Z_dBZ) = (log10(0.0142 * 200^(1/1.6)) + (0.770 - 1/1.6) * 0.1 * Z_dBZ) / 0.167``
     Reported residual: ``median(ZDR_obs - ZDR_exp(dBZ_obs))`` (shifting ZDR by
     ``+delta`` moves the residual by ``+delta``).
   - S-band Z-ZDR-KDP self-consistency relation (Ryzhkov, Giangrande, Melnikov
     & Schuur 2005, J. Atmos. Oceanic Technol. 22(8), 1138-1155, Table 1;
     NSSL measured-DSD with Brandes drop-shape model, following Gorgucci,
     Scarchilli & Chandrasekar 1999, IEEE TGRS 37(1), 269-276):
         ``Z_model(KDP, ZDR) = 46.6 + 10.6 * log10(KDP) + 1.91 * ZDR``
         ``KDP_exp(Z_dBZ, ZDR) = 10^((Z_dBZ - 46.6 - 1.91 * ZDR) / 10.6)``
     Reported residuals (for gates with ``KDP > 0``):
     ``self_consistency_z_residual_db = median(dBZ_obs - Z_model)`` and
     ``self_consistency_kdp_residual = median(KDP_obs - KDP_exp)``.
   IMPORTANT: Without an external absolute reference (verified ``rspradconst``,
   vertical-pointing / birdbath scan, or dry-snow reference), these metrics are
   CONSISTENCY residuals, NOT absolute calibration measurements.
5. Sector-AP ducting indicator (``sector_ap_median_sqi_05deg``,
   ``sector_ap_triggered``): directly reuses ``qc._sector_ap_trigger`` with
   ``qc.DEFAULT_THRESHOLDS`` (azimuth 75-175 deg at 0.5 deg, threshold 0.45).
6. Optional QC counters (``--with-qc``, default OFF): runs
   ``qc.apply_quality_control`` and records ``removed_total`` and per-rule
   ``removed_*`` totals.

Usage:
    python3 scripts/cal_monitor.py --data-dir /path/to/nc4 --output out.json [--output-csv out.csv] [--with-qc]
    python3 scripts/cal_monitor.py --scans scan_list.txt --output out.json [--output-csv out.csv] [--with-qc]
    python3 scripts/cal_monitor.py --synthetic-demo [--output demo.json] [--output-csv demo.csv]
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import subprocess
import sys
from pathlib import Path

# Run from anywhere (python3 scripts/cal_monitor.py ...): put repo root on sys.path.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from radar_products import qc
from radar_products.metadata import extract_calibration_metadata

CAL_COMPANION_FIELDS = ("SQI", "RhoHV", "ZDR", "dBZv", "KDP")

MIN_GATES_RES_HV = 100
MIN_GATES_LIGHT_RAIN_ZDR = 1000
MIN_GATES_SC = 500
LIGHT_RAIN_DBZ_MIN = 20.0
LIGHT_RAIN_DBZ_MAX = 25.0
MODERATE_RAIN_DBZ_MIN = 35.0
MODERATE_RAIN_DBZ_MAX = 45.0
RAIN_RHOHV_MIN = 0.98
RAIN_MAX_HEIGHT_KM = 3.0

# Published empirical S-band Z-ZDR relation coefficients:
# Equating Marshall & Palmer (1948) Z_h = 200 * R^1.6 with
# Ryzhkov, Giangrande & Schuur (2005, J. Appl. Meteor. 44, 502-515, JPOLE S-band)
# R(Z_h, Z_dr) = 0.0142 * Z_h^0.770 * 10^(-0.167 * Z_dr).
_MP_ZR_A = 200.0
_MP_ZR_B = 1.6
_JPOLE_R_COEFF = 0.0142
_JPOLE_R_ZH_EXP = 0.770
_JPOLE_R_ZDR_EXP = 0.167
_Z_ZDR_INTERCEPT = math.log10(_JPOLE_R_COEFF * (_MP_ZR_A ** (1.0 / _MP_ZR_B))) / _JPOLE_R_ZDR_EXP
_Z_ZDR_SLOPE = ((_JPOLE_R_ZH_EXP - (1.0 / _MP_ZR_B)) * 0.1) / _JPOLE_R_ZDR_EXP

# Published S-band Z-ZDR-KDP self-consistency coefficients:
# Ryzhkov, Giangrande, Melnikov & Schuur (2005, J. Atmos. Oceanic Technol. 22(8),
# 1138-1155, Table 1; NSSL measured-DSD, Brandes drop-shape model, following
# Gorgucci, Scarchilli & Chandrasekar 1999, IEEE TGRS 37(1), 269-276):
#   Z_model(dBZ) = 46.6 + 10.6 * log10(KDP) + 1.91 * ZDR
_SC_ZH_INTERCEPT = 46.6
_SC_ZH_KDP_COEFF = 10.6
_SC_ZH_ZDR_COEFF = 1.91

SELF_CONSISTENCY_RELATIONS = {
    "z_zdr_relation": {
        "name": "Marshall-Palmer (1948) + Ryzhkov et al. (2005) JPOLE S-band Z-ZDR",
        "formula": "ZDR_exp(dB) = (log10(0.0142 * 200^(1/1.6)) + (0.770 - 1/1.6) * 0.1 * dBZ) / 0.167",
        "citation": (
            "Marshall & Palmer (1948), J. Meteor. 5, 165-166 (Z=200*R^1.6); "
            "Ryzhkov, Giangrande & Schuur (2005), J. Appl. Meteor. 44, 502-515 "
            "(JPOLE S-band R(Z_h, Z_dr) = 0.0142 * Z_h^0.770 * Z_dr_lin^-1.67)"
        ),
        "scope": "consistency residual only (DSD- and model-dependent; not absolute calibration)",
    },
    "z_zdr_kdp_relation": {
        "name": "Ryzhkov et al. (2005) / Gorgucci et al. (1999) S-band Brandes-DSD self-consistency",
        "formula": "Z_model(dBZ) = 46.6 + 10.6 * log10(KDP) + 1.91 * ZDR; KDP_exp = 10^((dBZ - 46.6 - 1.91 * ZDR) / 10.6)",
        "citation": (
            "Ryzhkov, Giangrande, Melnikov & Schuur (2005), J. Atmos. Oceanic Technol. "
            "22(8), 1138-1155, Table 1 (NSSL measured DSD, Brandes drop-shape); "
            "Gorgucci, Scarchilli & Chandrasekar (1999), IEEE TGRS 37(1), 269-276"
        ),
        "scope": "model-dependent consistency residual only (not absolute Z calibration without rspradconst/external reference)",
    },
}

ZDR_CONSISTENCY_THRESHOLD_DB = 0.2
Z_CONSISTENCY_THRESHOLD_DB = 1.0
MIN_REGIME_SCANS = 6
REMOVAL_SPIKE_MULTIPLIER = 2.0
REMOVAL_HARD_CEILING = 1_800_000

FLAG_DEFINITIONS = {
    "flag_zdr_consistency": (
        f"CONSISTENCY CHECK (not absolute ZDR bias): "
        f"|daily median(dBZ - dBZv - ZDR)| > {ZDR_CONSISTENCY_THRESHOLD_DB:.1f} dB "
        f"in light rain [20, 25] dBZ, RhoHV > 0.98, beam_height < 3 km"
    ),
    "flag_z_consistency": (
        f"MODEL-DEPENDENT CONSISTENCY RESIDUAL (not absolute Z calibration): "
        f"|daily median(dBZ_obs - Z_model(KDP, ZDR))| > {Z_CONSISTENCY_THRESHOLD_DB:.1f} dB "
        f"in moderate rain [35, 45] dBZ, RhoHV > 0.98, beam_height < 3 km, KDP > 0 "
        f"(Ryzhkov et al. 2005 / Gorgucci et al. 1999 S-band relation)"
    ),
    "flag_removal_spike": (
        f"QC REMOVAL ANOMALY (--with-qc only): regime-stratified test over ok scans — "
        f"non-ducting (sector_ap_triggered==False) scan with removed_total > "
        f"{REMOVAL_SPIKE_MULTIPLIER:.1f}x non-ducting median (when n_non_duct >= {MIN_REGIME_SCANS}), "
        f"OR ducting (sector_ap_triggered==True) scan with removed_total > "
        f"{REMOVAL_SPIKE_MULTIPLIER:.1f}x ducting median (when n_duct >= {MIN_REGIME_SCANS}), "
        f"OR any scan with removed_total > {REMOVAL_HARD_CEILING:,} hard ceiling"
    ),
}

_FILENAME_TS_RE = re.compile(r"(\d{4})(\d{2})(\d{2})(\d{2})(\d{2})(\d{2})?")
_TIME_LABEL_RE = re.compile(r"(\d{4}-\d{2}-\d{2})\s+(\d{2}):(\d{2})(?::(\d{2}))?")


def expected_zdr_from_zh(dbz):
    """Expected S-band rain ZDR (dB) from horizontal reflectivity (dBZ)."""
    arr = np.asarray(dbz, dtype=float)
    return _Z_ZDR_INTERCEPT + _Z_ZDR_SLOPE * arr


def expected_zh_from_kdp_zdr(kdp, zdr):
    """Expected S-band rain reflectivity (dBZ) from KDP (deg/km, >0) and ZDR (dB)."""
    kdp_arr = np.asarray(kdp, dtype=float)
    zdr_arr = np.asarray(zdr, dtype=float)
    return _SC_ZH_INTERCEPT + _SC_ZH_KDP_COEFF * np.log10(kdp_arr) + _SC_ZH_ZDR_COEFF * zdr_arr


def expected_kdp_from_zh_zdr(dbz, zdr):
    """Expected S-band rain KDP (deg/km) from dBZ and ZDR (dB)."""
    dbz_arr = np.asarray(dbz, dtype=float)
    zdr_arr = np.asarray(zdr, dtype=float)
    return 10.0 ** ((dbz_arr - _SC_ZH_INTERCEPT - _SC_ZH_ZDR_COEFF * zdr_arr) / _SC_ZH_KDP_COEFF)


def parse_scan_time(time_label: str | None, file_name: str | None = None) -> tuple[str, str | None, int | None]:
    """Return ``(display_time, date_str, utc_hour)`` from time_label or filename."""
    if time_label:
        m = _TIME_LABEL_RE.search(str(time_label))
        if m:
            date_str = m.group(1)
            hh = int(m.group(2))
            mm = int(m.group(3))
            ss = int(m.group(4)) if m.group(4) is not None else 0
            return f"{date_str} {hh:02d}:{mm:02d}:{ss:02d} UTC", date_str, hh
    if file_name:
        m = _FILENAME_TS_RE.search(str(file_name))
        if m:
            yyyy, mo, dd, hh, mm = m.group(1), m.group(2), m.group(3), int(m.group(4)), int(m.group(5))
            ss = int(m.group(6)) if m.group(6) is not None else 0
            date_str = f"{yyyy}-{mo}-{dd}"
            return f"{date_str} {hh:02d}:{mm:02d}:{ss:02d} UTC", date_str, hh
    return str(time_label or file_name or "unknown"), None, None


def compute_light_rain_metrics(
    slice_data_list,
    companions,
    radar_alt_km: float = 0.0,
    min_gates_zdr: int = MIN_GATES_LIGHT_RAIN_ZDR,
    min_gates_res_hv: int = MIN_GATES_RES_HV,
) -> dict:
    """Compute light-rain ZDR median and ``dBZ - dBZv - ZDR`` residual.

    Gate selector:
        ``20 <= dBZ <= 25``, ``RhoHV > 0.98``, and ``beam_height_km < 3.0``
        (heights via ``qc._beam_height_km``).
    """
    missing = []
    rho_slices = companions.get("RhoHV") or []
    zdr_slices = companions.get("ZDR") or []
    dbzv_slices = companions.get("dBZv") or []

    if not rho_slices:
        missing.append("RhoHV companion unavailable for light-rain gate selection")
    if not zdr_slices:
        missing.append("ZDR companion unavailable for light-rain ZDR median/residual")
    if not dbzv_slices:
        missing.append("dBZv companion unavailable for dBZ-dBZv-ZDR residual")

    zdr_samples = []
    res_samples = []

    if rho_slices and zdr_slices:
        for sl in slice_data_list:
            dbz = qc._as_float(sl["field"])
            elev = float(sl["elevation"])
            rho = qc._aligned_companion_field(
                sl, qc._match_by_elevation(rho_slices, elev)
            )
            zdr = qc._aligned_companion_field(
                sl, qc._match_by_elevation(zdr_slices, elev)
            )
            if rho is None or zdr is None:
                continue

            heights = qc._beam_height_km(sl, radar_alt_km)
            sel = (
                np.isfinite(dbz)
                & (dbz >= LIGHT_RAIN_DBZ_MIN)
                & (dbz <= LIGHT_RAIN_DBZ_MAX)
                & np.isfinite(rho)
                & (rho > RAIN_RHOHV_MIN)
                & (heights[None, :] < RAIN_MAX_HEIGHT_KM)
            )
            sel_zdr = sel & np.isfinite(zdr)
            if np.any(sel_zdr):
                zdr_samples.append(zdr[sel_zdr])

            if dbzv_slices:
                dbzv = qc._aligned_companion_field(
                    sl, qc._match_by_elevation(dbzv_slices, elev)
                )
                if dbzv is not None:
                    sel_res = sel_zdr & np.isfinite(dbzv)
                    if np.any(sel_res):
                        res_samples.append(dbz[sel_res] - dbzv[sel_res] - zdr[sel_res])

    zdr_all = np.concatenate(zdr_samples) if zdr_samples else np.array([], dtype=float)
    res_all = np.concatenate(res_samples) if res_samples else np.array([], dtype=float)

    n_zdr = int(zdr_all.size)
    n_res = int(res_all.size)

    if n_zdr >= min_gates_zdr:
        zdr_median = float(np.median(zdr_all))
    else:
        zdr_median = None
        if rho_slices and zdr_slices:
            missing.append(
                f"light-rain ZDR n_gates={n_zdr} < {min_gates_zdr} (20-25 dBZ, RhoHV>0.98, h<3 km)"
            )

    if n_res >= min_gates_res_hv:
        zdr_residual = float(np.median(res_all))
    else:
        zdr_residual = None
        if rho_slices and zdr_slices and dbzv_slices:
            missing.append(
                f"light-rain dBZ-dBZv-ZDR n_gates={n_res} < {min_gates_res_hv}"
            )

    return {
        "zdr_light_rain_n_gates": n_zdr,
        "zdr_median_light_rain": zdr_median,
        "zdr_residual_dbz_dbzv_n_gates": n_res,
        "zdr_residual_dbz_dbzv": zdr_residual,
        "missing": missing,
    }


def compute_self_consistency_metrics(
    slice_data_list,
    companions,
    radar_alt_km: float = 0.0,
    min_gates_sc: int = MIN_GATES_SC,
) -> dict:
    """Compute moderate-rain Z-ZDR and Z-ZDR-KDP self-consistency residuals.

    Gate selector:
        ``35 <= dBZ <= 45``, ``RhoHV > 0.98``, and ``beam_height_km < 3.0``.
    These are model-dependent consistency residuals, NOT absolute calibration.
    """
    missing = []
    rho_slices = companions.get("RhoHV") or []
    zdr_slices = companions.get("ZDR") or []
    kdp_slices = companions.get("KDP") or []

    if not rho_slices:
        missing.append("RhoHV companion unavailable for moderate-rain self-consistency")
    if not zdr_slices:
        missing.append("ZDR companion unavailable for moderate-rain self-consistency")
    if not kdp_slices:
        missing.append("KDP companion unavailable for Z-ZDR-KDP self-consistency")

    zdr_obs_list = []
    zdr_exp_list = []
    zdr_res_list = []

    kdp_obs_list = []
    kdp_exp_list = []
    kdp_res_list = []
    z_res_list = []

    if rho_slices and zdr_slices:
        for sl in slice_data_list:
            dbz = qc._as_float(sl["field"])
            elev = float(sl["elevation"])
            rho = qc._aligned_companion_field(
                sl, qc._match_by_elevation(rho_slices, elev)
            )
            zdr = qc._aligned_companion_field(
                sl, qc._match_by_elevation(zdr_slices, elev)
            )
            if rho is None or zdr is None:
                continue

            heights = qc._beam_height_km(sl, radar_alt_km)
            sel = (
                np.isfinite(dbz)
                & (dbz >= MODERATE_RAIN_DBZ_MIN)
                & (dbz <= MODERATE_RAIN_DBZ_MAX)
                & np.isfinite(rho)
                & (rho > RAIN_RHOHV_MIN)
                & (heights[None, :] < RAIN_MAX_HEIGHT_KM)
                & np.isfinite(zdr)
            )
            if np.any(sel):
                dbz_s = dbz[sel]
                zdr_s = zdr[sel]
                zdr_e = expected_zdr_from_zh(dbz_s)
                zdr_obs_list.append(zdr_s)
                zdr_exp_list.append(zdr_e)
                zdr_res_list.append(zdr_s - zdr_e)

            if kdp_slices:
                kdp = qc._aligned_companion_field(
                    sl, qc._match_by_elevation(kdp_slices, elev)
                )
                if kdp is not None:
                    sel_kdp = sel & np.isfinite(kdp) & (kdp > 0.0)
                    if np.any(sel_kdp):
                        dbz_k = dbz[sel_kdp]
                        zdr_k = zdr[sel_kdp]
                        kdp_k = kdp[sel_kdp]
                        kdp_e = expected_kdp_from_zh_zdr(dbz_k, zdr_k)
                        zh_m = expected_zh_from_kdp_zdr(kdp_k, zdr_k)
                        kdp_obs_list.append(kdp_k)
                        kdp_exp_list.append(kdp_e)
                        kdp_res_list.append(kdp_k - kdp_e)
                        z_res_list.append(dbz_k - zh_m)

    zdr_obs_all = np.concatenate(zdr_obs_list) if zdr_obs_list else np.array([], dtype=float)
    zdr_exp_all = np.concatenate(zdr_exp_list) if zdr_exp_list else np.array([], dtype=float)
    zdr_res_all = np.concatenate(zdr_res_list) if zdr_res_list else np.array([], dtype=float)

    kdp_obs_all = np.concatenate(kdp_obs_list) if kdp_obs_list else np.array([], dtype=float)
    kdp_exp_all = np.concatenate(kdp_exp_list) if kdp_exp_list else np.array([], dtype=float)
    kdp_res_all = np.concatenate(kdp_res_list) if kdp_res_list else np.array([], dtype=float)
    z_res_all = np.concatenate(z_res_list) if z_res_list else np.array([], dtype=float)

    n_zdr = int(zdr_obs_all.size)
    n_kdp = int(kdp_obs_all.size)

    if n_zdr >= min_gates_sc:
        zdr_obs_med = float(np.median(zdr_obs_all))
        zdr_exp_med = float(np.median(zdr_exp_all))
        zdr_res_med = float(np.median(zdr_res_all))
    else:
        zdr_obs_med = None
        zdr_exp_med = None
        zdr_res_med = None
        if rho_slices and zdr_slices:
            missing.append(
                f"moderate-rain Z-ZDR n_gates={n_zdr} < {min_gates_sc} (35-45 dBZ, RhoHV>0.98, h<3 km)"
            )

    if n_kdp >= min_gates_sc:
        kdp_obs_med = float(np.median(kdp_obs_all))
        kdp_exp_med = float(np.median(kdp_exp_all))
        kdp_res_med = float(np.median(kdp_res_all))
        z_res_med = float(np.median(z_res_all))
    else:
        kdp_obs_med = None
        kdp_exp_med = None
        kdp_res_med = None
        z_res_med = None
        if rho_slices and zdr_slices and kdp_slices:
            missing.append(
                f"moderate-rain Z-ZDR-KDP n_gates={n_kdp} < {min_gates_sc} (KDP > 0)"
            )

    return {
        "self_consistency_n_gates": n_zdr,
        "self_consistency_zdr_obs_median": zdr_obs_med,
        "self_consistency_zdr_exp_median": zdr_exp_med,
        "self_consistency_zdr_residual_db": zdr_res_med,
        "self_consistency_kdp_n_gates": n_kdp,
        "self_consistency_kdp_obs_median": kdp_obs_med,
        "self_consistency_kdp_exp_median": kdp_exp_med,
        "self_consistency_kdp_residual": kdp_res_med,
        "self_consistency_z_residual_db": z_res_med,
        "missing": missing,
    }


def compute_sector_ap_metrics(slice_data_list, companions) -> dict:
    """Compute sector-AP ducting trigger reusing ``qc._sector_ap_trigger``."""
    triggered, median_sqi = qc._sector_ap_trigger(
        slice_data_list, companions, qc.DEFAULT_THRESHOLDS
    )
    missing = []
    if median_sqi is None:
        missing.append("0.5 deg sweep or SQI companion unavailable for sector_ap_trigger")
    return {
        "sector_ap_median_sqi_05deg": median_sqi,
        "sector_ap_triggered": bool(triggered),
        "missing": missing,
    }


def _aggregate_qc_report(qc_report: dict | None) -> tuple[int | None, dict[str, int] | None]:
    if not qc_report:
        return None, None
    removed_total = int(qc_report.get("removed_total", 0))
    by_rule: dict[str, int] = {}
    for sw in qc_report.get("sweeps", []):
        for key, val in sw.items():
            if key.startswith("removed_") and key != "removed_total":
                by_rule[key] = by_rule.get(key, 0) + int(val)
    return removed_total, by_rule


def analyze_volume_slices(
    slice_data_list,
    companions,
    *,
    file_name: str,
    time_label: str | None = None,
    radar_alt_km: float = 0.0,
    cal_meta: dict | None = None,
    cal_missing: list[str] | None = None,
    qc_report: dict | None = None,
    min_gates_zdr: int = MIN_GATES_LIGHT_RAIN_ZDR,
    min_gates_res_hv: int = MIN_GATES_RES_HV,
    min_gates_sc: int = MIN_GATES_SC,
) -> dict:
    """Compute all per-scan calibration and consistency metrics on in-memory slices."""
    display_time, date_str, utc_hour = parse_scan_time(time_label, file_name)
    meta = dict(
        cal_meta
        or {
            "rspradconst_h": None,
            "rspradconst_v": None,
            "noise_h": None,
            "noise_v": None,
        }
    )

    missing: list[str] = list(cal_missing or [])
    if all(meta.get(k) is None for k in ("rspradconst_h", "rspradconst_v", "noise_h", "noise_v")):
        note = "calibration header constants absent (rspradconst_h/v, noise_h/v)"
        if note not in missing:
            missing.append(note)

    light = compute_light_rain_metrics(
        slice_data_list,
        companions,
        radar_alt_km=radar_alt_km,
        min_gates_zdr=min_gates_zdr,
        min_gates_res_hv=min_gates_res_hv,
    )
    sc = compute_self_consistency_metrics(
        slice_data_list,
        companions,
        radar_alt_km=radar_alt_km,
        min_gates_sc=min_gates_sc,
    )
    sector = compute_sector_ap_metrics(slice_data_list, companions)

    for reason in light["missing"] + sc["missing"] + sector["missing"]:
        if reason not in missing:
            missing.append(reason)

    removed_total, removed_by_rule = _aggregate_qc_report(qc_report)

    record = {
        "file": file_name,
        "time": display_time,
        "date": date_str,
        "utc_hour": utc_hour,
        "ok": True,
        "rspradconst_h": meta.get("rspradconst_h"),
        "rspradconst_v": meta.get("rspradconst_v"),
        "noise_h": meta.get("noise_h"),
        "noise_v": meta.get("noise_v"),
        "zdr_light_rain_n_gates": light["zdr_light_rain_n_gates"],
        "zdr_median_light_rain": light["zdr_median_light_rain"],
        "zdr_residual_dbz_dbzv_n_gates": light["zdr_residual_dbz_dbzv_n_gates"],
        "zdr_residual_dbz_dbzv": light["zdr_residual_dbz_dbzv"],
        "self_consistency_n_gates": sc["self_consistency_n_gates"],
        "self_consistency_zdr_obs_median": sc["self_consistency_zdr_obs_median"],
        "self_consistency_zdr_exp_median": sc["self_consistency_zdr_exp_median"],
        "self_consistency_zdr_residual_db": sc["self_consistency_zdr_residual_db"],
        "self_consistency_kdp_n_gates": sc["self_consistency_kdp_n_gates"],
        "self_consistency_kdp_obs_median": sc["self_consistency_kdp_obs_median"],
        "self_consistency_kdp_exp_median": sc["self_consistency_kdp_exp_median"],
        "self_consistency_kdp_residual": sc["self_consistency_kdp_residual"],
        "self_consistency_z_residual_db": sc["self_consistency_z_residual_db"],
        "sector_ap_median_sqi_05deg": sector["sector_ap_median_sqi_05deg"],
        "sector_ap_triggered": sector["sector_ap_triggered"],
        "removed_total": removed_total,
        "removed_by_rule": removed_by_rule,
        "missing": missing,
    }
    return record


def _read_calibration_metadata(scan_path: Path) -> tuple[dict, list[str]]:
    """Open ``scan_path`` directly with netCDF4.Dataset to read calibration headers.

    Double-open note: ``radar_products.source.load_netcdf_volume`` closes its
    ``Dataset`` before returning, so ``cal_monitor`` opens the ``.nc4`` file
    separately here.
    """
    empty = {
        "rspradconst_h": None,
        "rspradconst_v": None,
        "noise_h": None,
        "noise_v": None,
    }
    try:
        from netCDF4 import Dataset
    except ImportError:
        return empty, ["netCDF4 unavailable; calibration header metadata skipped"]

    try:
        with Dataset(scan_path, "r") as nc:
            return extract_calibration_metadata(nc), []
    except Exception as exc:
        return empty, [f"could not read netCDF4 header metadata ({exc})"]


def analyze_scan_file(
    scan_path: Path,
    *,
    with_qc: bool = False,
    min_gates_zdr: int = MIN_GATES_LIGHT_RAIN_ZDR,
    min_gates_res_hv: int = MIN_GATES_RES_HV,
    min_gates_sc: int = MIN_GATES_SC,
) -> dict:
    """Load one radar scan file and compute all per-scan metrics."""
    from radar_products.source import load_radar_file

    cal_meta, cal_missing = _read_calibration_metadata(scan_path)
    try:
        vol = load_radar_file(scan_path)
    except Exception as exc:
        display_time, date_str, utc_hour = parse_scan_time(None, scan_path.name)
        return {
            "file": scan_path.name,
            "time": display_time,
            "date": date_str,
            "utc_hour": utc_hour,
            "ok": False,
            "error": str(exc),
            "rspradconst_h": cal_meta["rspradconst_h"],
            "rspradconst_v": cal_meta["rspradconst_v"],
            "noise_h": cal_meta["noise_h"],
            "noise_v": cal_meta["noise_v"],
            "zdr_light_rain_n_gates": 0,
            "zdr_median_light_rain": None,
            "zdr_residual_dbz_dbzv_n_gates": 0,
            "zdr_residual_dbz_dbzv": None,
            "self_consistency_n_gates": 0,
            "self_consistency_zdr_obs_median": None,
            "self_consistency_zdr_exp_median": None,
            "self_consistency_zdr_residual_db": None,
            "self_consistency_kdp_n_gates": 0,
            "self_consistency_kdp_obs_median": None,
            "self_consistency_kdp_exp_median": None,
            "self_consistency_kdp_residual": None,
            "self_consistency_z_residual_db": None,
            "sector_ap_median_sqi_05deg": None,
            "sector_ap_triggered": False,
            "removed_total": None,
            "removed_by_rule": None,
            "missing": cal_missing + [f"volume load failed: {exc}"],
        }

    slices = vol.get("slice_data_list") or []
    radar_alt_km = float((vol.get("radar_site") or {}).get("alt_km", 0.0))
    companions = qc.load_companion_slices(scan_path, fields=CAL_COMPANION_FIELDS)

    # Compute raw pre-QC metrics first, then optionally run default QC path.
    qc_report = None
    if with_qc:
        slices_for_qc = [dict(s) for s in slices]
        _, qc_report = qc.apply_quality_control(
            slices_for_qc, scan_path, radar_alt_km=radar_alt_km
        )

    return analyze_volume_slices(
        slices,
        companions,
        file_name=scan_path.name,
        time_label=vol.get("time_label"),
        radar_alt_km=radar_alt_km,
        cal_meta=cal_meta,
        cal_missing=cal_missing,
        qc_report=qc_report,
        min_gates_zdr=min_gates_zdr,
        min_gates_res_hv=min_gates_res_hv,
        min_gates_sc=min_gates_sc,
    )


def _finite_median(values) -> float | None:
    arr = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not arr:
        return None
    return float(np.median(arr))


def _finite_min_max(values) -> tuple[float | None, float | None]:
    arr = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not arr:
        return None, None
    return float(min(arr)), float(max(arr))


def summarize_day(per_scan: list[dict], *, with_qc: bool = False) -> dict:
    """Aggregate per-scan records into daily medians, flags, and ducting window."""
    ok_scans = [s for s in per_scan if s.get("ok", True)]
    non_duct_scans = [s for s in ok_scans if s.get("sector_ap_triggered") is False]
    duct_scans = [s for s in ok_scans if s.get("sector_ap_triggered") is True]

    med_zdr_light = _finite_median(s.get("zdr_median_light_rain") for s in ok_scans)
    med_zdr_res = _finite_median(s.get("zdr_residual_dbz_dbzv") for s in ok_scans)
    med_sc_zdr_res = _finite_median(
        s.get("self_consistency_zdr_residual_db") for s in ok_scans
    )
    med_sc_z_res = _finite_median(
        s.get("self_consistency_z_residual_db") for s in ok_scans
    )
    med_sc_kdp_res = _finite_median(
        s.get("self_consistency_kdp_residual") for s in ok_scans
    )
    med_sector_sqi = _finite_median(
        s.get("sector_ap_median_sqi_05deg") for s in ok_scans
    )
    med_noise_h = _finite_median(s.get("noise_h") for s in ok_scans)
    med_noise_v = _finite_median(s.get("noise_v") for s in ok_scans)
    rc_h_min, rc_h_max = _finite_min_max(s.get("rspradconst_h") for s in ok_scans)
    rc_v_min, rc_v_max = _finite_min_max(s.get("rspradconst_v") for s in ok_scans)

    if with_qc:
        non_duct_qc = [
            s
            for s in non_duct_scans
            if s.get("removed_total") is not None
            and math.isfinite(float(s["removed_total"]))
        ]
        duct_qc = [
            s
            for s in duct_scans
            if s.get("removed_total") is not None
            and math.isfinite(float(s["removed_total"]))
        ]
        med_removed_total = _finite_median(s.get("removed_total") for s in ok_scans)
        med_removed_non_duct = _finite_median(s["removed_total"] for s in non_duct_qc)
        med_removed_duct = _finite_median(s["removed_total"] for s in duct_qc)
    else:
        non_duct_qc = []
        duct_qc = []
        med_removed_total = None
        med_removed_non_duct = None
        med_removed_duct = None

    constants_available = any(
        s.get(k) is not None
        for s in ok_scans
        for k in ("rspradconst_h", "rspradconst_v", "noise_h", "noise_v")
    )
    if constants_available:
        cal_note = (
            "Header calibration constants detected on at least one scan; "
            "Z/ZDR self-consistency metrics remain consistency checks unless anchored to an absolute reference."
        )
    else:
        cal_note = (
            "Header calibration constants (rspradconst_h/v, noise_h/v) ABSENT from all scans; "
            "Z-bias check degrades to model-dependent polarimetric consistency residuals only (NOT absolute calibration)."
        )

    flag_zdr_consistency = (
        abs(med_zdr_res) > ZDR_CONSISTENCY_THRESHOLD_DB
        if med_zdr_res is not None
        else None
    )
    flag_z_consistency = (
        abs(med_sc_z_res) > Z_CONSISTENCY_THRESHOLD_DB
        if med_sc_z_res is not None
        else None
    )

    removal_spike_scans: list[dict] = []
    if with_qc and med_removed_total is not None:
        has_non_duct_baseline = (
            len(non_duct_qc) >= MIN_REGIME_SCANS
            and med_removed_non_duct is not None
            and med_removed_non_duct > 0.0
        )
        has_duct_baseline = (
            len(duct_qc) >= MIN_REGIME_SCANS
            and med_removed_duct is not None
            and med_removed_duct > 0.0
        )
        non_duct_thresh = (
            REMOVAL_SPIKE_MULTIPLIER * med_removed_non_duct
            if has_non_duct_baseline
            else None
        )
        duct_thresh = (
            REMOVAL_SPIKE_MULTIPLIER * med_removed_duct
            if has_duct_baseline
            else None
        )
        for s in ok_scans:
            rt = s.get("removed_total")
            if rt is None or not math.isfinite(float(rt)):
                continue
            rt_val = float(rt)
            is_non_duct = s.get("sector_ap_triggered") is False
            is_duct = s.get("sector_ap_triggered") is True

            regime: str | None = None
            regime_median: float | None = None
            ratio: float | None = None

            if is_non_duct and non_duct_thresh is not None and rt_val > non_duct_thresh:
                regime = "non_ducting"
                regime_median = med_removed_non_duct
                ratio = round(rt_val / med_removed_non_duct, 3)
            elif is_duct and duct_thresh is not None and rt_val > duct_thresh:
                regime = "ducting"
                regime_median = med_removed_duct
                ratio = round(rt_val / med_removed_duct, 3)
            elif rt_val > REMOVAL_HARD_CEILING:
                regime = "hard_ceiling"
                if is_non_duct and has_non_duct_baseline:
                    regime_median = med_removed_non_duct
                    ratio = round(rt_val / med_removed_non_duct, 3)
                elif is_duct and has_duct_baseline:
                    regime_median = med_removed_duct
                    ratio = round(rt_val / med_removed_duct, 3)

            if regime is not None:
                removal_spike_scans.append(
                    {
                        "file": s.get("file"),
                        "time": s.get("time"),
                        "removed_total": int(rt),
                        "regime": regime,
                        "regime_median": regime_median,
                        "ratio_to_regime_median": ratio,
                    }
                )
        flag_removal_spike: bool | None = len(removal_spike_scans) > 0
    else:
        flag_removal_spike = None

    active_flags: list[dict] = []
    if flag_zdr_consistency is True:
        active_flags.append(
            {
                "name": "flag_zdr_consistency",
                "classification": "consistency_only",
                "value": med_zdr_res,
                "threshold": ZDR_CONSISTENCY_THRESHOLD_DB,
                "definition": FLAG_DEFINITIONS["flag_zdr_consistency"],
            }
        )
    if flag_z_consistency is True:
        active_flags.append(
            {
                "name": "flag_z_consistency",
                "classification": "model_dependent_consistency_only",
                "value": med_sc_z_res,
                "threshold": Z_CONSISTENCY_THRESHOLD_DB,
                "definition": FLAG_DEFINITIONS["flag_z_consistency"],
            }
        )
    if flag_removal_spike is True:
        active_flags.append(
            {
                "name": "flag_removal_spike",
                "classification": "qc_removal_anomaly",
                "value": len(removal_spike_scans),
                "threshold": REMOVAL_SPIKE_MULTIPLIER,
                "hard_ceiling": REMOVAL_HARD_CEILING,
                "min_regime_scans": MIN_REGIME_SCANS,
                "scans": removal_spike_scans,
                "definition": FLAG_DEFINITIONS["flag_removal_spike"],
            }
        )

    triggered_scans = duct_scans
    ducting_hours = sorted(
        {int(s["utc_hour"]) for s in triggered_scans if s.get("utc_hour") is not None}
    )
    first_triggered = triggered_scans[0]["time"] if triggered_scans else None
    last_triggered = triggered_scans[-1]["time"] if triggered_scans else None

    return {
        "medians": {
            "zdr_median_light_rain": med_zdr_light,
            "zdr_residual_dbz_dbzv": med_zdr_res,
            "self_consistency_zdr_residual_db": med_sc_zdr_res,
            "self_consistency_z_residual_db": med_sc_z_res,
            "self_consistency_kdp_residual": med_sc_kdp_res,
            "sector_ap_median_sqi_05deg": med_sector_sqi,
            "removed_total": med_removed_total,
            "removed_total_non_duct": med_removed_non_duct,
            "removed_total_duct": med_removed_duct,
            "noise_h": med_noise_h,
            "noise_v": med_noise_v,
        },
        "header_constants": {
            "rspradconst_h_min": rc_h_min,
            "rspradconst_h_max": rc_h_max,
            "rspradconst_v_min": rc_v_min,
            "rspradconst_v_max": rc_v_max,
        },
        "calibration_constants_available": constants_available,
        "calibration_status_note": cal_note,
        "flag_zdr_consistency": flag_zdr_consistency,
        "flag_z_consistency": flag_z_consistency,
        "flag_removal_spike": flag_removal_spike,
        "removal_spike_scans": removal_spike_scans,
        "flag_definitions": dict(FLAG_DEFINITIONS),
        "flags": active_flags,
        "ducting_hours": ducting_hours,
        "first_triggered": first_triggered,
        "last_triggered": last_triggered,
        "n_triggered_scans": len(triggered_scans),
    }


def _repo_head_note() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if out:
            return f"git HEAD {out}"
    except Exception:
        pass
    return "git HEAD unavailable"


def build_report(
    per_scan: list[dict],
    *,
    with_qc: bool = False,
    date_override: str | None = None,
    repo_head_note: str | None = None,
) -> dict:
    """Build the full JSON-serializable daily calibration monitor report."""
    dates = sorted({s["date"] for s in per_scan if s.get("date")})
    if date_override:
        date_val = date_override
    elif len(dates) == 1:
        date_val = dates[0]
    elif len(dates) > 1:
        date_val = f"{dates[0]}..{dates[-1]}"
    else:
        date_val = "unknown"

    n_ok = sum(1 for s in per_scan if s.get("ok", True))
    daily = summarize_day(per_scan, with_qc=with_qc)

    return {
        "date": date_val,
        "n_scans": len(per_scan),
        "n_ok": n_ok,
        "with_qc": bool(with_qc),
        "per_scan": per_scan,
        "daily": daily,
        "provenance": {
            "script": "scripts/cal_monitor.py",
            "repo_head_note": repo_head_note or _repo_head_note(),
            "double_open_note": (
                "Each .vol.nc4 file is opened once directly with netCDF4.Dataset for "
                "extract_calibration_metadata(nc) and separately by "
                "radar_products.source.load_radar_file (which closes its Dataset on return)."
            ),
            "self_consistency_relations": SELF_CONSISTENCY_RELATIONS,
        },
    }


def _fmt_num(val, fmt: str = "+.2f") -> str:
    if val is None:
        return "n/a"
    return format(float(val), fmt)


def format_summary_table(report: dict) -> str:
    """Format a compact human-readable stdout report table."""
    lines = []
    lines.append(
        f"=== Calibration & Consistency Monitor | date={report['date']} "
        f"| scans={report['n_ok']}/{report['n_scans']} ok | with_qc={report['with_qc']} ==="
    )
    header = (
        f"{'Time (UTC)':<23} {'RC_H':>6} {'ZDR_lr':>7} {'ResHV':>7} "
        f"{'SC_ZDR':>7} {'SC_Z':>7} {'SC_KDP':>7} {'SQI05':>6} {'Duct':>5}"
    )
    if report["with_qc"]:
        header += f" {'RemTot':>9}"
    lines.append(header)
    lines.append("-" * len(header))

    for s in report["per_scan"]:
        row = (
            f"{str(s.get('time', 'unknown')):<23} "
            f"{_fmt_num(s.get('rspradconst_h'), '.1f'):>6} "
            f"{_fmt_num(s.get('zdr_median_light_rain'), '+.2f'):>7} "
            f"{_fmt_num(s.get('zdr_residual_dbz_dbzv'), '+.2f'):>7} "
            f"{_fmt_num(s.get('self_consistency_zdr_residual_db'), '+.2f'):>7} "
            f"{_fmt_num(s.get('self_consistency_z_residual_db'), '+.2f'):>7} "
            f"{_fmt_num(s.get('self_consistency_kdp_residual'), '+.3f'):>7} "
            f"{_fmt_num(s.get('sector_ap_median_sqi_05deg'), '.2f'):>6} "
            f"{'YES' if s.get('sector_ap_triggered') else 'no':>5}"
        )
        if report["with_qc"]:
            rt = s.get("removed_total")
            row += f" {str(rt) if rt is not None else 'n/a':>9}"
        lines.append(row)

    daily = report["daily"]
    med = daily["medians"]
    lines.append("-" * len(header))
    lines.append("Daily medians (consistency indicators, NOT absolute calibration):")
    lines.append(
        f"  light-rain ZDR median     : {_fmt_num(med['zdr_median_light_rain'], '+.3f')} dB"
    )
    lines.append(
        f"  light-rain dBZ-dBZv-ZDR   : {_fmt_num(med['zdr_residual_dbz_dbzv'], '+.3f')} dB"
    )
    lines.append(
        f"  mod-rain SC ZDR residual  : {_fmt_num(med['self_consistency_zdr_residual_db'], '+.3f')} dB"
    )
    lines.append(
        f"  mod-rain SC Z residual    : {_fmt_num(med['self_consistency_z_residual_db'], '+.3f')} dB"
    )
    lines.append(
        f"  mod-rain SC KDP residual  : {_fmt_num(med['self_consistency_kdp_residual'], '+.4f')} deg/km"
    )
    lines.append(
        f"  0.5 deg sector SQI median : {_fmt_num(med['sector_ap_median_sqi_05deg'], '.3f')}"
    )
    if report["with_qc"]:
        lines.append(
            f"  QC removed_total median   : {_fmt_num(med['removed_total'], '.0f')} "
            f"(non-duct={_fmt_num(med['removed_total_non_duct'], '.0f')}, "
            f"duct={_fmt_num(med['removed_total_duct'], '.0f')})"
        )

    lines.append(f"Header constants note: {daily['calibration_status_note']}")
    lines.append(
        f"Ducting window (sector_ap_triggered): "
        f"n={daily['n_triggered_scans']}, hours_utc={daily['ducting_hours']}, "
        f"first={daily['first_triggered']}, last={daily['last_triggered']}"
    )
    lines.append("Flags:")
    for key in ("flag_zdr_consistency", "flag_z_consistency", "flag_removal_spike"):
        state = daily[key]
        state_txt = "TRIGGERED" if state is True else ("OK" if state is False else "N/A")
        lines.append(f"  {key:<22} [{state_txt:<9}] {daily['flag_definitions'][key]}")
    if daily["removal_spike_scans"]:
        spike_parts = []
        for x in daily["removal_spike_scans"]:
            if x["ratio_to_regime_median"] is not None:
                spike_parts.append(
                    f"{x['time']} ({x['removed_total']}, {x['regime']}, "
                    f"{x['ratio_to_regime_median']}x)"
                )
            else:
                spike_parts.append(
                    f"{x['time']} ({x['removed_total']}, {x['regime']}, "
                    f">{REMOVAL_HARD_CEILING:,})"
                )
        lines.append(f"  removal_spike_scans    : {', '.join(spike_parts)}")
    return "\n".join(lines)


def write_csv(csv_path: Path, report: dict) -> None:
    """Write one CSV row per scan with numeric calibration/consistency metrics."""
    base_cols = [
        "file",
        "time",
        "utc_hour",
        "ok",
        "rspradconst_h",
        "rspradconst_v",
        "noise_h",
        "noise_v",
        "zdr_light_rain_n_gates",
        "zdr_median_light_rain",
        "zdr_residual_dbz_dbzv_n_gates",
        "zdr_residual_dbz_dbzv",
        "self_consistency_n_gates",
        "self_consistency_zdr_obs_median",
        "self_consistency_zdr_exp_median",
        "self_consistency_zdr_residual_db",
        "self_consistency_kdp_n_gates",
        "self_consistency_kdp_obs_median",
        "self_consistency_kdp_exp_median",
        "self_consistency_kdp_residual",
        "self_consistency_z_residual_db",
        "sector_ap_median_sqi_05deg",
        "sector_ap_triggered",
    ]
    rule_cols: list[str] = []
    if report.get("with_qc"):
        base_cols.append("removed_total")
        rule_keys = sorted(
            {
                k
                for s in report["per_scan"]
                for k in (s.get("removed_by_rule") or {}).keys()
            }
        )
        rule_cols = rule_keys

    fieldnames = base_cols + rule_cols
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for s in report["per_scan"]:
            row = {col: s.get(col) for col in base_cols}
            by_rule = s.get("removed_by_rule") or {}
            for rc in rule_cols:
                row[rc] = by_rule.get(rc)
            writer.writerow(row)


def _make_synthetic_sweep(
    *,
    elevation: float = 0.5,
    n_az: int = 180,
    n_rng: int = 80,
    range_step_km: float = 0.5,
    in_sector_sqi: float = 0.62,
    zdr_bias_db: float = 0.0,
    zh_bias_db: float = 0.0,
) -> tuple[dict, dict]:
    """Build one synthetic polar sweep + aligned companions (SQI/RhoHV/ZDR/dBZv/KDP).

    Layout (azimuth 0..179 deg, slant range 0..40 km, beam height < 0.6 km at 0.5 deg):
    - Azimuth 5..34, range bins 10..49 (1200 gates >= MIN_GATES_LIGHT_RAIN_ZDR): light rain (22.5 dBZ, RhoHV 0.99)
    - Azimuth 40..64, range bins 10..34 (625 gates >= MIN_GATES_SC): moderate rain (40.0 dBZ, RhoHV 0.99)
    - Azimuth 75..175: sea-AP sector with configurable SQI (normal ~0.62, ducting ~0.19)
    """
    shape = (n_az, n_rng)
    az_centers = np.arange(n_az, dtype=float)
    az_edges = np.arange(n_az + 1, dtype=float)
    rng_edges = np.arange(n_rng + 1, dtype=float) * range_step_km

    dbz = np.full(shape, 12.0, dtype=float)
    rho = np.full(shape, 0.90, dtype=float)
    sqi = np.full(shape, 0.70, dtype=float)
    zdr = np.full(shape, 0.10, dtype=float)
    dbzv = dbz - zdr
    kdp = np.full(shape, 0.0, dtype=float)

    # Light rain patch (30 x 40 = 1200 gates): true dBZ = 22.5, true ZDR = 0.25 dB
    dbz_lr_true = 22.5
    zdr_lr_true = 0.25
    dbz[5:35, 10:50] = dbz_lr_true + zh_bias_db
    rho[5:35, 10:50] = 0.99
    sqi[5:35, 10:50] = 0.92
    dbzv[5:35, 10:50] = dbz[5:35, 10:50] - zdr_lr_true
    zdr[5:35, 10:50] = zdr_lr_true + zdr_bias_db

    # Moderate rain patch (25 x 25 = 625 gates): true dBZ = 40.0, ZDR on empirical curve, KDP on self-consistency curve
    dbz_mr_true = 40.0
    zdr_mr_true = float(expected_zdr_from_zh(dbz_mr_true))
    kdp_mr_true = float(expected_kdp_from_zh_zdr(dbz_mr_true, zdr_mr_true))
    dbz[40:65, 10:35] = dbz_mr_true + zh_bias_db
    rho[40:65, 10:35] = 0.99
    sqi[40:65, 10:35] = 0.95
    dbzv[40:65, 10:35] = dbz[40:65, 10:35] - zdr_mr_true
    zdr[40:65, 10:35] = zdr_mr_true + zdr_bias_db
    kdp[40:65, 10:35] = kdp_mr_true

    # Sea-AP sector (azimuth 75..175 deg)
    sqi[75:176, :] = in_sector_sqi

    def _wrap(field_name, arr):
        return {
            "name": "slice_0",
            "elevation": elevation,
            "field_name": field_name,
            "field": np.ma.masked_invalid(arr),
            "azimuth_centers": az_centers,
            "azimuth_edges": az_edges,
            "range_edges_km": rng_edges,
            "stop_range_km": float(rng_edges[-1]),
        }

    sl = _wrap("dBZ", dbz)
    comps = {
        "SQI": [_wrap("SQI", sqi)],
        "RhoHV": [_wrap("RhoHV", rho)],
        "ZDR": [_wrap("ZDR", zdr)],
        "dBZv": [_wrap("dBZv", dbzv)],
        "KDP": [_wrap("KDP", kdp)],
    }
    return sl, comps


def build_synthetic_demo_day(with_qc: bool = False) -> dict:
    """Run the real per-scan + daily pipeline on a built-in synthetic 6-scan day.

    Demonstrates:
    - Normal daytime scans (07:40, 07:50 UTC; SQI ~0.62)
    - Evening surface-ducting window (10:50, 11:00, 14:20 UTC; SQI 0.19-0.31)
    - Post-ducting recovery scan (15:00 UTC; SQI 0.60)
    - Injected +0.25 dB ZDR offset (producing -0.25 dB dBZ-dBZv-ZDR residual ->
      triggers flag_zdr_consistency) and +0.4 dB Z offset (below 1.0 dB Z flag).
    """
    demo_specs = [
        ("2026120807400000dBZ.vol.nc4", "2026-12-08 07:40:00-07:45:00 UTC", 0.62, 0.25, 0.40, 265000),
        ("2026120807500000dBZ.vol.nc4", "2026-12-08 07:50:00-07:55:00 UTC", 0.64, 0.25, 0.40, 273000),
        ("2026120810500000dBZ.vol.nc4", "2026-12-08 10:50:00-10:55:00 UTC", 0.19, 0.25, 0.40, 1105000),
        ("2026120811000000dBZ.vol.nc4", "2026-12-08 11:00:00-11:05:00 UTC", 0.21, 0.25, 0.40, 1059000),
        ("2026120814200000dBZ.vol.nc4", "2026-12-08 14:20:00-14:25:00 UTC", 0.31, 0.25, 0.40, 568000),
        ("2026120815000000dBZ.vol.nc4", "2026-12-08 15:00:00-15:05:00 UTC", 0.60, 0.25, 0.40, 270000),
    ]
    per_scan = []
    for fname, tlabel, sqi_sec, zdr_bias, zh_bias, fake_removed in demo_specs:
        sl, comps = _make_synthetic_sweep(
            elevation=0.5,
            in_sector_sqi=sqi_sec,
            zdr_bias_db=zdr_bias,
            zh_bias_db=zh_bias,
        )
        qc_rep = (
            {"removed_total": fake_removed, "sweeps": [{"removed_noise": fake_removed}]}
            if with_qc
            else None
        )
        rec = analyze_volume_slices(
            [sl],
            comps,
            file_name=fname,
            time_label=tlabel,
            radar_alt_km=0.02,
            cal_meta={
                "rspradconst_h": 70.5,
                "rspradconst_v": 70.7,
                "noise_h": -108.2,
                "noise_v": -108.0,
            },
            qc_report=qc_rep,
        )
        per_scan.append(rec)

    return build_report(
        per_scan,
        with_qc=with_qc,
        date_override="2026-12-08 (SYNTHETIC DEMO)",
    )


def _discover_scans(data_dir: Path | None, scans_file: Path | None) -> list[Path]:
    if data_dir is not None:
        if not data_dir.is_dir():
            raise FileNotFoundError(f"--data-dir is not a directory: {data_dir}")
        return sorted(data_dir.glob("*dBZ.vol.nc4"))
    assert scans_file is not None
    if not scans_file.is_file():
        raise FileNotFoundError(f"--scans file not found: {scans_file}")
    paths = []
    for line in scans_file.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        paths.append(Path(text))
    return paths


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Offline calibration & polarimetric consistency monitor for dual-pol radar volumes."
        )
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--data-dir",
        type=Path,
        help="Directory containing *dBZ.vol.nc4 scan files.",
    )
    src.add_argument(
        "--scans",
        type=Path,
        help="Text file listing one scan path per line.",
    )
    src.add_argument(
        "--synthetic-demo",
        action="store_true",
        help="Run on a built-in synthetic day and print the summary table.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Path to write JSON output report.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=None,
        help="Optional path to write per-scan CSV metrics.",
    )
    parser.add_argument(
        "--with-qc",
        action="store_true",
        default=False,
        help="Also run apply_quality_control per scan and record removal counters (default OFF).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.synthetic_demo:
        report = build_synthetic_demo_day(with_qc=args.with_qc)
    else:
        scan_paths = _discover_scans(args.data_dir, args.scans)
        if not scan_paths:
            print("No matching scan files found.", file=sys.stderr)
            return 1
        per_scan = [
            analyze_scan_file(path, with_qc=args.with_qc) for path in scan_paths
        ]
        report = build_report(per_scan, with_qc=args.with_qc)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if args.output_csv is not None:
        write_csv(args.output_csv, report)

    print(format_summary_table(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
