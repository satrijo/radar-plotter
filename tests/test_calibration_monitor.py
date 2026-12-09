"""Unit tests for P0.4 calibration metadata extraction, companion loading, and cal_monitor.

All tests are zero-argument functions using synthetic fixtures only (no pytest
fixtures, no netCDF4 import required) so they run identically via direct Python
invocation on the VM and via pytest on the host.
"""

from __future__ import annotations

import math
import sys
import tempfile
import types
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from radar_products import metadata, qc
from scripts import cal_monitor


class _FakeNCGroup:
    """Minimal netCDF4 Group/Dataset stub exposing .groups, .ncattrs(), .getncattr()."""

    def __init__(self, attrs=None, groups=None):
        self._attrs = dict(attrs or {})
        self.groups = dict(groups or {})

    def ncattrs(self):
        return list(self._attrs.keys())

    def getncattr(self, name):
        if name not in self._attrs:
            raise AttributeError(f"NetCDF: Attribute not found: {name}")
        return self._attrs[name]


def _make_slice(field, *, elevation=0.5, az_start=0.0, range_step_km=0.5, field_name="dBZ"):
    n_az, n_rng = field.shape
    return {
        "name": "slice_0",
        "elevation": float(elevation),
        "field_name": field_name,
        "field": np.ma.masked_invalid(np.asarray(field, dtype=float)),
        "azimuth_centers": az_start + np.arange(n_az, dtype=float),
        "azimuth_edges": az_start + np.arange(n_az + 1, dtype=float),
        "range_edges_km": np.arange(n_rng + 1, dtype=float) * range_step_km,
        "stop_range_km": n_rng * range_step_km,
    }


def test_extract_calibration_metadata_stubbed_constants():
    """Returns stubbed H/V radar constants and noise power from candidate groups."""
    slice0 = _FakeNCGroup(
        attrs={
            "rspradconsth": "70.45",
            "rspradconstv": "70.82",
            "noisepowerdbzh": "-108.5",
        }
    )
    pargroup = _FakeNCGroup(
        attrs={
            "noisepowerdbzv": "-107.9",
            "rspradconsth": "99.99",  # slice_0 must take precedence over pargroup
        }
    )
    nc = _FakeNCGroup(
        groups={
            "scan": _FakeNCGroup(
                groups={"slice_0": slice0, "pargroup": pargroup}
            ),
            "sensorinfo": _FakeNCGroup(),
        }
    )

    out = metadata.extract_calibration_metadata(nc)
    assert math.isclose(out["rspradconst_h"], 70.45, abs_tol=1e-9)
    assert math.isclose(out["rspradconst_v"], 70.82, abs_tol=1e-9)
    assert math.isclose(out["noise_h"], -108.5, abs_tol=1e-9)
    assert math.isclose(out["noise_v"], -107.9, abs_tol=1e-9)


def test_extract_calibration_metadata_rainbow_real_attr_names():
    """Real Rainbow header names (verified on host 7-8 Dec 2026, slice_0).

    scan/slice_0 carries rspdphradconst (H) / rspdpvradconst (V) and
    noise_power_dbz (H) / noise_power_dbz_dpv (V). Values below are the
    measured 8 Dec 07:40 UTC slice_0 constants.
    """
    slice0 = _FakeNCGroup(
        attrs={
            "rspradconst": "70.901",
            "rspdphradconst": "70.901",
            "rspdpvradconst": "70.859",
            "noise_power_dbz": "-44.8717",
            "noise_power_dbz_dpv": "-44.5359",
        }
    )
    nc = _FakeNCGroup(
        groups={"scan": _FakeNCGroup(groups={"slice_0": slice0})}
    )

    out = metadata.extract_calibration_metadata(nc)
    assert math.isclose(out["rspradconst_h"], 70.901, abs_tol=1e-9)
    assert math.isclose(out["rspradconst_v"], 70.859, abs_tol=1e-9)
    assert math.isclose(out["noise_h"], -44.8717, abs_tol=1e-9)
    assert math.isclose(out["noise_v"], -44.5359, abs_tol=1e-9)


def test_extract_calibration_metadata_missing_attrs_and_groups():
    """Returns None per-field when absent, never invents V from H, never raises."""
    # Un-suffixed rspradconst populates H only (never invents V).
    nc_h_only = _FakeNCGroup(
        groups={"scan": _FakeNCGroup(groups={"slice_0": _FakeNCGroup(attrs={"rspradconst": "71.2"})})}
    )
    out_h = metadata.extract_calibration_metadata(nc_h_only)
    assert math.isclose(out_h["rspradconst_h"], 71.2, abs_tol=1e-9)
    assert out_h["rspradconst_v"] is None
    assert out_h["noise_h"] is None
    assert out_h["noise_v"] is None

    # Explicit *_common populates both H and V.
    nc_common = _FakeNCGroup(
        groups={"sensorinfo": _FakeNCGroup(attrs={"rspradconst_common": "69.5", "noise_common": "-109.0"})}
    )
    out_c = metadata.extract_calibration_metadata(nc_common)
    assert math.isclose(out_c["rspradconst_h"], 69.5, abs_tol=1e-9)
    assert math.isclose(out_c["rspradconst_v"], 69.5, abs_tol=1e-9)
    assert math.isclose(out_c["noise_h"], -109.0, abs_tol=1e-9)
    assert math.isclose(out_c["noise_v"], -109.0, abs_tol=1e-9)

    # Completely missing groups / None / invalid numeric string never raise.
    for broken in (_FakeNCGroup(), _FakeNCGroup(attrs={"rspradconsth": "not_a_float"}), None):
        out_empty = metadata.extract_calibration_metadata(broken)
        assert out_empty == {
            "rspradconst_h": None,
            "rspradconst_v": None,
            "noise_h": None,
            "noise_v": None,
        }


def test_light_rain_zdr_median_selector_strict():
    """Only gates with 20<=dBZ<=25, RhoHV>0.98, and beam_height<3 km enter the median."""
    # 20 azimuths x 200 range bins at 1.0 km/bin, elevation 1.5 deg:
    # At 1.5 deg, beam_height crosses 3.0 km around slant range ~91 km (bin ~91).
    shape = (20, 200)
    dbz = np.full(shape, 10.0, dtype=float)
    rho = np.full(shape, 0.99, dtype=float)
    zdr = np.full(shape, 9.99, dtype=float)  # extreme decoy everywhere outside valid subset

    # Known valid subset: rows 0..11, cols 10..19 -> 120 gates (>= 100), height < 1 km
    rng = np.random.default_rng(42)
    valid_zdr = np.linspace(0.10, 0.50, 120).reshape(12, 10)
    dbz[0:12, 10:20] = 22.5
    rho[0:12, 10:20] = 0.992
    zdr[0:12, 10:20] = valid_zdr

    # Decoy 1: fails dBZ < 20 (19.9 dBZ) -> extreme ZDR must NOT shift median
    dbz[12:18, 10:20] = 19.9
    rho[12:18, 10:20] = 0.995
    zdr[12:18, 10:20] = -5.0

    # Decoy 2: fails dBZ > 25 (25.1 dBZ) -> extreme ZDR must NOT shift median
    dbz[0:12, 25:35] = 25.1
    rho[0:12, 25:35] = 0.995
    zdr[0:12, 25:35] = 8.0

    # Decoy 3: fails RhoHV > 0.98 (exact 0.98) -> extreme ZDR must NOT shift median
    dbz[0:12, 40:50] = 22.0
    rho[0:12, 40:50] = 0.98
    zdr[0:12, 40:50] = -8.0

    # Decoy 4: fails beam_height < 3 km (cols 140..160 at 1.5 deg -> height > 5 km)
    dbz[0:12, 140:160] = 23.0
    rho[0:12, 140:160] = 0.995
    zdr[0:12, 140:160] = 7.5

    sl = _make_slice(dbz, elevation=1.5, range_step_km=1.0)
    comps = {
        "RhoHV": [_make_slice(rho, elevation=1.5, range_step_km=1.0, field_name="RhoHV")],
        "ZDR": [_make_slice(zdr, elevation=1.5, range_step_km=1.0, field_name="ZDR")],
    }
    res = cal_monitor.compute_light_rain_metrics(
        [sl], comps, radar_alt_km=0.0, min_gates_zdr=100
    )
    assert res["zdr_light_rain_n_gates"] == 120
    assert math.isclose(res["zdr_median_light_rain"], float(np.median(valid_zdr)), abs_tol=1e-12)

    # Fewer than min_gates_zdr gates must return None while preserving n_gates.
    res_small = cal_monitor.compute_light_rain_metrics(
        [sl], comps, radar_alt_km=0.0, min_gates_zdr=150
    )
    assert res_small["zdr_median_light_rain"] is None
    assert res_small["zdr_light_rain_n_gates"] == 120


def test_light_rain_zdr_residual_zero_and_shift_sign():
    """dBZ - dBZv - ZDR == 0 returns ~0; shifting ZDR by +0.5 shifts residual by -0.5."""
    shape = (20, 30)
    dbz = np.full(shape, 23.0, dtype=float)
    rho = np.full(shape, 0.99, dtype=float)
    zdr_true = np.full(shape, 0.30, dtype=float)
    dbzv = dbz - zdr_true

    sl = _make_slice(dbz, elevation=0.5, range_step_km=0.5)
    comps_zero = {
        "RhoHV": [_make_slice(rho, elevation=0.5, range_step_km=0.5, field_name="RhoHV")],
        "ZDR": [_make_slice(zdr_true, elevation=0.5, range_step_km=0.5, field_name="ZDR")],
        "dBZv": [_make_slice(dbzv, elevation=0.5, range_step_km=0.5, field_name="dBZv")],
    }
    out0 = cal_monitor.compute_light_rain_metrics([sl], comps_zero)
    assert out0["zdr_residual_dbz_dbzv_n_gates"] == 600
    assert math.isclose(out0["zdr_residual_dbz_dbzv"], 0.0, abs_tol=1e-12)

    # Shift ZDR by +0.5 dB -> residual = dBZ - dBZv - (ZDR + 0.5) = -0.5 dB.
    comps_shift = {
        "RhoHV": comps_zero["RhoHV"],
        "ZDR": [_make_slice(zdr_true + 0.5, elevation=0.5, range_step_km=0.5, field_name="ZDR")],
        "dBZv": comps_zero["dBZv"],
    }
    out_shift = cal_monitor.compute_light_rain_metrics([sl], comps_shift)
    assert math.isclose(out_shift["zdr_residual_dbz_dbzv"], -0.5, abs_tol=1e-12)


def test_self_consistency_residual_on_curve_and_shift():
    """Moderate-rain gates on the published relation give ~0 residual; +0.3 ZDR shifts it +0.3."""
    shape = (25, 25)  # 625 gates (>= MIN_GATES_SC=500), all < 12.5 km slant -> height < 0.2 km at 0.5 deg
    dbz = np.linspace(36.0, 44.0, shape[0] * shape[1]).reshape(shape)
    rho = np.full(shape, 0.99, dtype=float)
    zdr_curve = cal_monitor.expected_zdr_from_zh(dbz)
    kdp_curve = cal_monitor.expected_kdp_from_zh_zdr(dbz, zdr_curve)

    sl = _make_slice(dbz, elevation=0.5, range_step_km=0.5)
    comps_on = {
        "RhoHV": [_make_slice(rho, elevation=0.5, range_step_km=0.5, field_name="RhoHV")],
        "ZDR": [_make_slice(zdr_curve, elevation=0.5, range_step_km=0.5, field_name="ZDR")],
        "KDP": [_make_slice(kdp_curve, elevation=0.5, range_step_km=0.5, field_name="KDP")],
    }
    out_on = cal_monitor.compute_self_consistency_metrics([sl], comps_on)
    assert out_on["self_consistency_n_gates"] == 625
    assert out_on["self_consistency_kdp_n_gates"] == 625
    assert math.isclose(out_on["self_consistency_zdr_residual_db"], 0.0, abs_tol=1e-10)
    assert math.isclose(out_on["self_consistency_z_residual_db"], 0.0, abs_tol=1e-10)
    assert math.isclose(out_on["self_consistency_kdp_residual"], 0.0, abs_tol=1e-10)

    # Shift ZDR by +0.3 dB -> self_consistency_zdr_residual_db moves by +0.3 dB.
    comps_zdr_shift = {
        "RhoHV": comps_on["RhoHV"],
        "ZDR": [_make_slice(zdr_curve + 0.3, elevation=0.5, range_step_km=0.5, field_name="ZDR")],
        "KDP": comps_on["KDP"],
    }
    out_zdr_shift = cal_monitor.compute_self_consistency_metrics([sl], comps_zdr_shift)
    assert math.isclose(out_zdr_shift["self_consistency_zdr_residual_db"], 0.3, abs_tol=1e-10)

    # Shift dBZ by +1.5 dB (staying in 35..45 dBZ) with KDP/ZDR fixed -> Z residual +1.5 dB.
    dbz_mid = np.full(shape, 40.0, dtype=float)
    zdr_mid = cal_monitor.expected_zdr_from_zh(dbz_mid)
    kdp_mid = cal_monitor.expected_kdp_from_zh_zdr(dbz_mid, zdr_mid)
    sl_z_shift = _make_slice(dbz_mid + 1.5, elevation=0.5, range_step_km=0.5)
    comps_mid = {
        "RhoHV": comps_on["RhoHV"],
        "ZDR": [_make_slice(zdr_mid, elevation=0.5, range_step_km=0.5, field_name="ZDR")],
        "KDP": [_make_slice(kdp_mid, elevation=0.5, range_step_km=0.5, field_name="KDP")],
    }
    out_z_shift = cal_monitor.compute_self_consistency_metrics([sl_z_shift], comps_mid)
    assert math.isclose(out_z_shift["self_consistency_z_residual_db"], 1.5, abs_tol=1e-10)


def test_sector_ap_curve_ducting_vs_normal():
    """0.5 deg in-sector SQI 0.19 triggers True; 0.60 triggers False."""
    shape = (180, 40)
    dbz = np.full(shape, 18.0, dtype=float)
    sl = _make_slice(dbz, elevation=0.5, az_start=0.0, range_step_km=0.5)

    sqi_duct = np.full(shape, 0.85, dtype=float)
    sqi_duct[75:176, :] = 0.19
    res_duct = cal_monitor.compute_sector_ap_metrics(
        [sl], {"SQI": [_make_slice(sqi_duct, elevation=0.5, az_start=0.0, field_name="SQI")]}
    )
    assert res_duct["sector_ap_triggered"] is True
    assert math.isclose(res_duct["sector_ap_median_sqi_05deg"], 0.19, abs_tol=1e-12)

    sqi_norm = np.full(shape, 0.85, dtype=float)
    sqi_norm[75:176, :] = 0.60
    res_norm = cal_monitor.compute_sector_ap_metrics(
        [sl], {"SQI": [_make_slice(sqi_norm, elevation=0.5, az_start=0.0, field_name="SQI")]}
    )
    assert res_norm["sector_ap_triggered"] is False
    assert math.isclose(res_norm["sector_ap_median_sqi_05deg"], 0.60, abs_tol=1e-12)


def _make_daily_rec(
    minute,
    hour,
    res_hv,
    sc_z,
    triggered,
    removed,
    *,
    rc_h=None,
    rc_v=None,
    noise_h=None,
    noise_v=None,
):
    return {
        "file": f"20261208{hour:02d}{minute:02d}0000dBZ.vol.nc4",
        "time": f"2026-12-08 {hour:02d}:{minute:02d}:00 UTC",
        "date": "2026-12-08",
        "utc_hour": hour,
        "ok": True,
        "rspradconst_h": rc_h,
        "rspradconst_v": rc_v,
        "noise_h": noise_h,
        "noise_v": noise_v,
        "zdr_median_light_rain": 0.30,
        "zdr_residual_dbz_dbzv": res_hv,
        "self_consistency_zdr_residual_db": 0.05,
        "self_consistency_z_residual_db": sc_z,
        "self_consistency_kdp_residual": 0.0,
        "sector_ap_median_sqi_05deg": 0.20 if triggered else 0.62,
        "sector_ap_triggered": triggered,
        "removed_total": removed,
    }


def test_daily_flags_zdr_consistency_and_removal_spike():
    """Flags fire at 0.25 dB (not 0.10 dB) and at 2.5x regime removal spike (not 1.5x)."""
    # Case A: ZDR residual 0.25 (>0.2) fires; non-ducting regime (n=6 >= MIN_REGIME_SCANS)
    # has median 1000 and one 2500 scan (2.5x > 2.0x) -> fires with regime="non_ducting".
    day_fire = [
        _make_daily_rec(0, 7, 0.25, 0.4, False, 1000),
        _make_daily_rec(10, 7, 0.25, 0.4, False, 1000),
        _make_daily_rec(20, 7, 0.25, 0.4, False, 1000),
        _make_daily_rec(30, 7, 0.25, 0.4, False, 1000),
        _make_daily_rec(40, 7, 0.25, 0.4, False, 1000),
        _make_daily_rec(50, 7, 0.25, 0.4, False, 2500),  # 2.5x non-ducting median (1000) -> spike!
        _make_daily_rec(10, 10, 0.25, 0.4, True, 3000),  # ducting regime has n=2 < 6, < 1.8M
        _make_daily_rec(20, 11, 0.25, 0.4, True, 3100),
    ]
    summary_fire = cal_monitor.summarize_day(day_fire, with_qc=True)
    assert summary_fire["flag_zdr_consistency"] is True
    assert summary_fire["flag_z_consistency"] is False
    assert summary_fire["flag_removal_spike"] is True
    assert len(summary_fire["removal_spike_scans"]) == 1
    spike = summary_fire["removal_spike_scans"][0]
    assert set(spike.keys()) == {
        "file",
        "time",
        "removed_total",
        "regime",
        "regime_median",
        "ratio_to_regime_median",
    }
    assert spike["removed_total"] == 2500
    assert spike["regime"] == "non_ducting"
    assert math.isclose(spike["regime_median"], 1000.0, abs_tol=1e-9)
    assert math.isclose(spike["ratio_to_regime_median"], 2.5, abs_tol=1e-9)
    assert summary_fire["ducting_hours"] == [10, 11]
    assert summary_fire["first_triggered"] == "2026-12-08 10:10:00 UTC"
    assert summary_fire["last_triggered"] == "2026-12-08 11:20:00 UTC"
    assert summary_fire["calibration_constants_available"] is False

    # Case B: ZDR residual 0.10 (<=0.2) does NOT fire; 1.5x scan in n=6 regime does NOT fire.
    day_ok = [
        _make_daily_rec(0, 7, 0.10, 1.3, False, 1000),
        _make_daily_rec(10, 7, 0.10, 1.3, False, 1000),
        _make_daily_rec(20, 7, 0.10, 1.3, False, 1000),
        _make_daily_rec(30, 8, 0.10, 1.3, False, 1000),
        _make_daily_rec(40, 8, 0.10, 1.3, False, 1000),
        _make_daily_rec(20, 9, 0.10, 1.3, False, 1500),  # 1.5x median (1000) -> NOT a spike
    ]
    summary_ok = cal_monitor.summarize_day(day_ok, with_qc=True)
    assert summary_ok["flag_zdr_consistency"] is False
    assert summary_ok["flag_z_consistency"] is True  # 1.3 > 1.0 dB
    assert summary_ok["flag_removal_spike"] is False
    assert summary_ok["removal_spike_scans"] == []
    assert summary_ok["ducting_hours"] == []
    assert summary_ok["first_triggered"] is None
    assert summary_ok["last_triggered"] is None

    # Case C: with_qc=False -> flag_removal_spike is None and spike list is empty.
    summary_no_qc = cal_monitor.summarize_day(day_fire, with_qc=False)
    assert summary_no_qc["flag_removal_spike"] is None
    assert summary_no_qc["removal_spike_scans"] == []
    assert summary_no_qc["medians"]["removed_total"] is None
    assert summary_no_qc["medians"]["removed_total_non_duct"] is None
    assert summary_no_qc["medians"]["removed_total_duct"] is None


def test_companion_loader_generalised_fields_and_default_unchanged():
    """load_companion_slices(path, fields=('SQI','dBZv','KDP')) finds present & returns [] for absent; default returns only SQI/RhoHV/ZDR."""
    fake_source = types.ModuleType("radar_products.source")
    fake_source.load_radar_file = lambda p: {
        "slice_data_list": [{"elevation": 0.5, "loaded_from": Path(p).name}]
    }
    orig_source = sys.modules.get("radar_products.source")
    sys.modules["radar_products.source"] = fake_source
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            stem = "2026120810500000"
            src = root / f"{stem}dBZ.vol.nc4"
            src.write_bytes(b"")
            # Create SQI, RhoHV, ZDR, and dBZv; deliberately omit KDP.
            for field, suffix in (
                ("SQI", ".vol"),
                ("RhoHV", ".vol"),
                ("ZDR", ".vol"),
                ("dBZv", ".vol.nc4"),
            ):
                (root / f"{stem}{field}{suffix}").write_bytes(b"")

            # Explicit fields including dBZv (present) and KDP (absent).
            custom_paths = qc.companion_paths(src, fields=("SQI", "dBZv", "KDP"))
            assert set(custom_paths.keys()) == {"SQI", "dBZv"}
            assert custom_paths["dBZv"].name == f"{stem}dBZv.vol.nc4"

            custom_slices = qc.load_companion_slices(src, fields=("SQI", "dBZv", "KDP"))
            assert set(custom_slices.keys()) == {"SQI", "dBZv", "KDP"}
            assert len(custom_slices["SQI"]) == 1
            assert custom_slices["dBZv"][0]["loaded_from"] == f"{stem}dBZv.vol.nc4"
            assert custom_slices["KDP"] == []

            # Add KDP sibling and verify it is now found and loaded.
            (root / f"{stem}KDP.vol").write_bytes(b"")
            custom_slices_with_kdp = qc.load_companion_slices(src, fields=("SQI", "dBZv", "KDP"))
            assert custom_slices_with_kdp["KDP"][0]["loaded_from"] == f"{stem}KDP.vol"

            # DEFAULT call MUST still return ONLY SQI / RhoHV / ZDR (never dBZv or KDP).
            default_paths = qc.companion_paths(src)
            assert set(default_paths.keys()) == {"SQI", "RhoHV", "ZDR"}
            default_slices = qc.load_companion_slices(src)
            assert set(default_slices.keys()) == {"SQI", "RhoHV", "ZDR"}

            # When no siblings exist at all, DEFAULT call still returns {} (empty dict, falsy).
            isolated = root / "2026120899990000dBZ.vol.nc4"
            isolated.write_bytes(b"")
            assert qc.companion_paths(isolated) == {}
            assert qc.load_companion_slices(isolated) == {}
    finally:
        if orig_source is None:
            sys.modules.pop("radar_products.source", None)
        else:
            sys.modules["radar_products.source"] = orig_source


def test_removal_spike_mixed_normal_and_ducting_day_no_false_positives():
    """Mixed normal+ducting day flags 0 scans when ducting max < 2x ducting median.

    Also verifies daily.medians (removed_total, removed_total_non_duct,
    removed_total_duct, noise_h, noise_v) and daily.header_constants min/max.
    """
    non_duct_vals = [270_000, 280_000, 285_000, 290_000, 290_000, 295_000, 300_000, 310_000, 320_000, 415_000]
    duct_vals = [620_000, 680_000, 720_000, 744_000, 744_000, 810_000, 950_000, 1_105_000]
    scans = []
    for i, val in enumerate(non_duct_vals):
        scans.append(
            _make_daily_rec(
                i * 5,
                7,
                -0.10,
                0.2,
                False,
                val,
                rc_h=70.901,
                rc_v=70.859,
                noise_h=-44.90 + 0.01 * i,
                noise_v=-44.55 + 0.01 * i,
            )
        )
    for i, val in enumerate(duct_vals):
        scans.append(
            _make_daily_rec(
                i * 5,
                11,
                -0.10,
                0.2,
                True,
                val,
                rc_h=70.905 if i == 0 else 70.901,
                rc_v=70.855 if i == 0 else 70.859,
                noise_h=-44.40,
                noise_v=-44.20,
            )
        )

    summary = cal_monitor.summarize_day(scans, with_qc=True)
    assert summary["flag_removal_spike"] is False
    assert summary["removal_spike_scans"] == []
    med = summary["medians"]
    assert math.isclose(med["removed_total_non_duct"], float(np.median(non_duct_vals)), abs_tol=1e-9)
    assert math.isclose(med["removed_total_duct"], float(np.median(duct_vals)), abs_tol=1e-9)
    assert math.isclose(med["removed_total"], float(np.median(non_duct_vals + duct_vals)), abs_tol=1e-9)
    assert med["noise_h"] is not None
    assert med["noise_v"] is not None
    hc = summary["header_constants"]
    assert math.isclose(hc["rspradconst_h_min"], 70.901, abs_tol=1e-9)
    assert math.isclose(hc["rspradconst_h_max"], 70.905, abs_tol=1e-9)
    assert math.isclose(hc["rspradconst_v_min"], 70.855, abs_tol=1e-9)
    assert math.isclose(hc["rspradconst_v_max"], 70.859, abs_tol=1e-9)


def test_removal_spike_injected_non_ducting_spike():
    """Injected non-ducting scan > 2x non-ducting median flags with regime='non_ducting'."""
    non_duct_vals = [285_000, 290_000, 290_000, 290_000, 290_000, 295_000, 620_000]  # med=290k, 2x=580k
    duct_vals = [700_000, 720_000, 744_000, 744_000, 760_000, 800_000, 1_100_000]  # med=744k, max<2x
    scans = [
        _make_daily_rec(i * 5, 7, -0.10, 0.2, False, v) for i, v in enumerate(non_duct_vals)
    ] + [
        _make_daily_rec(i * 5, 11, -0.10, 0.2, True, v) for i, v in enumerate(duct_vals)
    ]

    summary = cal_monitor.summarize_day(scans, with_qc=True)
    assert summary["flag_removal_spike"] is True
    assert len(summary["removal_spike_scans"]) == 1
    entry = summary["removal_spike_scans"][0]
    assert set(entry.keys()) == {
        "file",
        "time",
        "removed_total",
        "regime",
        "regime_median",
        "ratio_to_regime_median",
    }
    assert entry["removed_total"] == 620_000
    assert entry["regime"] == "non_ducting"
    assert math.isclose(entry["regime_median"], 290_000.0, abs_tol=1e-9)
    assert math.isclose(entry["ratio_to_regime_median"], round(620_000 / 290_000, 3), abs_tol=1e-9)


def test_removal_spike_injected_ducting_spike():
    """Injected ducting scan > 2x ducting median flags with regime='ducting'."""
    non_duct_vals = [280_000, 285_000, 290_000, 290_000, 295_000, 300_000, 410_000]  # med=290k, max<2x
    duct_vals = [720_000, 740_000, 744_000, 744_000, 744_000, 760_000, 1_550_000]  # med=744k, 2x=1.488M
    scans = [
        _make_daily_rec(i * 5, 7, -0.10, 0.2, False, v) for i, v in enumerate(non_duct_vals)
    ] + [
        _make_daily_rec(i * 5, 11, -0.10, 0.2, True, v) for i, v in enumerate(duct_vals)
    ]

    summary = cal_monitor.summarize_day(scans, with_qc=True)
    assert summary["flag_removal_spike"] is True
    assert len(summary["removal_spike_scans"]) == 1
    entry = summary["removal_spike_scans"][0]
    assert set(entry.keys()) == {
        "file",
        "time",
        "removed_total",
        "regime",
        "regime_median",
        "ratio_to_regime_median",
    }
    assert entry["removed_total"] == 1_550_000
    assert entry["regime"] == "ducting"
    assert math.isclose(entry["regime_median"], 744_000.0, abs_tol=1e-9)
    assert math.isclose(entry["ratio_to_regime_median"], round(1_550_000 / 744_000, 3), abs_tol=1e-9)


def test_removal_spike_hard_ceiling_below_min_regime_scans():
    """Hard ceiling (>1.8M) flags with regime='hard_ceiling' even when both regimes have <6 scans."""
    # Exact 1,800,000 is NOT > hard ceiling; 1,850,000 IS > hard ceiling.
    scans_at_boundary = [
        _make_daily_rec(0, 7, -0.10, 0.2, False, 280_000),
        _make_daily_rec(10, 7, -0.10, 0.2, False, 290_000),
        _make_daily_rec(20, 11, -0.10, 0.2, True, 1_800_000),
    ]
    summary_bound = cal_monitor.summarize_day(scans_at_boundary, with_qc=True)
    assert summary_bound["flag_removal_spike"] is False
    assert summary_bound["removal_spike_scans"] == []

    scans_over = [
        _make_daily_rec(0, 7, -0.10, 0.2, False, 280_000),
        _make_daily_rec(10, 7, -0.10, 0.2, False, 290_000),
        _make_daily_rec(20, 11, -0.10, 0.2, True, 1_850_000),
    ]
    report_over = cal_monitor.build_report(scans_over, with_qc=True)
    summary_over = report_over["daily"]
    assert summary_over["flag_removal_spike"] is True
    assert len(summary_over["removal_spike_scans"]) == 1
    entry = summary_over["removal_spike_scans"][0]
    assert set(entry.keys()) == {
        "file",
        "time",
        "removed_total",
        "regime",
        "regime_median",
        "ratio_to_regime_median",
    }
    assert entry["removed_total"] == 1_850_000
    assert entry["regime"] == "hard_ceiling"
    assert entry["regime_median"] is None
    assert entry["ratio_to_regime_median"] is None
    # Summary table formatting must succeed cleanly without ratio_to_day_median.
    table = cal_monitor.format_summary_table(report_over)
    assert "hard_ceiling" in table


def test_metric_specific_min_gates_thresholds():
    """Default min_gates filters thin ZDR_lr (n=500) and SC_ZDR (n=250) while keeping ResHV (n=150)."""
    assert cal_monitor.MIN_GATES_RES_HV == 100
    assert cal_monitor.MIN_GATES_LIGHT_RAIN_ZDR == 1000
    assert cal_monitor.MIN_GATES_SC == 500

    # Light-rain n=500 (< 1000): ZDR_lr -> None, ResHV -> value (since 500 >= 100).
    shape_lr500 = (25, 20)  # 500 gates
    dbz_lr = np.full(shape_lr500, 22.5, dtype=float)
    rho_lr = np.full(shape_lr500, 0.99, dtype=float)
    zdr_lr = np.full(shape_lr500, 0.30, dtype=float)
    dbzv_lr = dbz_lr - 0.10  # dBZ - dBZv - ZDR = 0.10 - 0.30 = -0.20
    sl_lr500 = _make_slice(dbz_lr, elevation=0.5, range_step_km=0.5)
    comps_lr500 = {
        "RhoHV": [_make_slice(rho_lr, elevation=0.5, range_step_km=0.5, field_name="RhoHV")],
        "ZDR": [_make_slice(zdr_lr, elevation=0.5, range_step_km=0.5, field_name="ZDR")],
        "dBZv": [_make_slice(dbzv_lr, elevation=0.5, range_step_km=0.5, field_name="dBZv")],
    }
    out_lr500 = cal_monitor.compute_light_rain_metrics([sl_lr500], comps_lr500)
    assert out_lr500["zdr_light_rain_n_gates"] == 500
    assert out_lr500["zdr_median_light_rain"] is None
    assert out_lr500["zdr_residual_dbz_dbzv_n_gates"] == 500
    assert math.isclose(out_lr500["zdr_residual_dbz_dbzv"], -0.20, abs_tol=1e-12)

    # Light-rain n=150 (>= 100, < 1000): ResHV still computed, ZDR_lr -> None.
    shape_lr150 = (15, 10)
    dbz_150 = np.full(shape_lr150, 22.5, dtype=float)
    rho_150 = np.full(shape_lr150, 0.99, dtype=float)
    zdr_150 = np.full(shape_lr150, 0.25, dtype=float)
    dbzv_150 = dbz_150 - 0.25
    sl_lr150 = _make_slice(dbz_150, elevation=0.5, range_step_km=0.5)
    comps_lr150 = {
        "RhoHV": [_make_slice(rho_150, elevation=0.5, range_step_km=0.5, field_name="RhoHV")],
        "ZDR": [_make_slice(zdr_150, elevation=0.5, range_step_km=0.5, field_name="ZDR")],
        "dBZv": [_make_slice(dbzv_150, elevation=0.5, range_step_km=0.5, field_name="dBZv")],
    }
    out_lr150 = cal_monitor.compute_light_rain_metrics([sl_lr150], comps_lr150)
    assert out_lr150["zdr_light_rain_n_gates"] == 150
    assert out_lr150["zdr_median_light_rain"] is None
    assert out_lr150["zdr_residual_dbz_dbzv_n_gates"] == 150
    assert math.isclose(out_lr150["zdr_residual_dbz_dbzv"], 0.0, abs_tol=1e-12)

    # Light-rain n=1000 (exact threshold): both ZDR_lr and ResHV computed.
    shape_lr1000 = (40, 25)
    dbz_1000 = np.full(shape_lr1000, 22.5, dtype=float)
    rho_1000 = np.full(shape_lr1000, 0.99, dtype=float)
    zdr_1000 = np.full(shape_lr1000, 0.45, dtype=float)
    dbzv_1000 = dbz_1000 - 0.45
    sl_lr1000 = _make_slice(dbz_1000, elevation=0.5, range_step_km=0.5)
    comps_lr1000 = {
        "RhoHV": [_make_slice(rho_1000, elevation=0.5, range_step_km=0.5, field_name="RhoHV")],
        "ZDR": [_make_slice(zdr_1000, elevation=0.5, range_step_km=0.5, field_name="ZDR")],
        "dBZv": [_make_slice(dbzv_1000, elevation=0.5, range_step_km=0.5, field_name="dBZv")],
    }
    out_lr1000 = cal_monitor.compute_light_rain_metrics([sl_lr1000], comps_lr1000)
    assert out_lr1000["zdr_light_rain_n_gates"] == 1000
    assert math.isclose(out_lr1000["zdr_median_light_rain"], 0.45, abs_tol=1e-12)
    assert math.isclose(out_lr1000["zdr_residual_dbz_dbzv"], 0.0, abs_tol=1e-12)

    # Moderate-rain n=250 (< 500): SC_ZDR, SC_Z, SC_KDP all -> None while n_gates preserved.
    shape_sc250 = (25, 10)
    dbz_sc = np.full(shape_sc250, 40.0, dtype=float)
    rho_sc = np.full(shape_sc250, 0.99, dtype=float)
    zdr_sc = cal_monitor.expected_zdr_from_zh(dbz_sc)
    kdp_sc = cal_monitor.expected_kdp_from_zh_zdr(dbz_sc, zdr_sc)
    sl_sc250 = _make_slice(dbz_sc, elevation=0.5, range_step_km=0.5)
    comps_sc250 = {
        "RhoHV": [_make_slice(rho_sc, elevation=0.5, range_step_km=0.5, field_name="RhoHV")],
        "ZDR": [_make_slice(zdr_sc, elevation=0.5, range_step_km=0.5, field_name="ZDR")],
        "KDP": [_make_slice(kdp_sc, elevation=0.5, range_step_km=0.5, field_name="KDP")],
    }
    out_sc250 = cal_monitor.compute_self_consistency_metrics([sl_sc250], comps_sc250)
    assert out_sc250["self_consistency_n_gates"] == 250
    assert out_sc250["self_consistency_kdp_n_gates"] == 250
    assert out_sc250["self_consistency_zdr_residual_db"] is None
    assert out_sc250["self_consistency_z_residual_db"] is None
    assert out_sc250["self_consistency_kdp_residual"] is None


ALL_TESTS = (
    test_extract_calibration_metadata_stubbed_constants,
    test_extract_calibration_metadata_rainbow_real_attr_names,
    test_extract_calibration_metadata_missing_attrs_and_groups,
    test_light_rain_zdr_median_selector_strict,
    test_light_rain_zdr_residual_zero_and_shift_sign,
    test_self_consistency_residual_on_curve_and_shift,
    test_sector_ap_curve_ducting_vs_normal,
    test_daily_flags_zdr_consistency_and_removal_spike,
    test_companion_loader_generalised_fields_and_default_unchanged,
    test_removal_spike_mixed_normal_and_ducting_day_no_false_positives,
    test_removal_spike_injected_non_ducting_spike,
    test_removal_spike_injected_ducting_spike,
    test_removal_spike_hard_ceiling_below_min_regime_scans,
    test_metric_specific_min_gates_thresholds,
)


def main() -> int:
    for fn in ALL_TESTS:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"ALL {len(ALL_TESTS)} TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
