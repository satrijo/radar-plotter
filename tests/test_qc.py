import numpy as np
import pytest

from radar_products import qc


def _slice(field, elevation=0.5):
    return {
        "elevation": elevation,
        "field_name": "dBZ",
        "field": np.ma.masked_invalid(field),
        "azimuth_centers": np.arange(field.shape[0], dtype=float),
        "azimuth_edges": np.arange(field.shape[0] + 1, dtype=float),
        "range_edges_km": np.arange(field.shape[1] + 1, dtype=float) * 0.1,
        "stop_range_km": field.shape[1] * 0.1,
    }


def test_is_reflectivity_field():
    assert qc.is_reflectivity_field("dBZ")
    assert qc.is_reflectivity_field("dbz")
    assert qc.is_reflectivity_field("dBuZ")
    assert not qc.is_reflectivity_field("V")
    assert not qc.is_reflectivity_field("RhoHV")


def test_field_stem_strips_longest_token():
    assert qc._field_stem("2026103014000000dBZ.vol.nc4") == "2026103014000000"
    assert qc._field_stem("2026103014000000RhoHV.vol") == "2026103014000000"
    assert qc._field_stem("2026103014000000dBuZ.vol") == "2026103014000000"
    assert qc._field_stem("2026103014000000ZDR.vol") == "2026103014000000"
    assert qc._field_stem("2026103014000000SQI.vol") == "2026103014000000"
    # Audit F-03: the vertical-polarisation variants must strip too, or
    # companion lookup builds nonexistent paths and QC silently never runs.
    assert qc._field_stem("2026111300061200dBZv.vol") == "2026111300061200"
    assert qc._field_stem("2026111300061200dBuZv.vol") == "2026111300061200"


def test_field_stem_strips_v_vv_w():
    assert qc._field_stem("2026120707400000V.vol") == "2026120707400000"
    assert qc._field_stem("2026120707400000Vv.vol") == "2026120707400000"
    assert qc._field_stem("2026120707400000W.vol") == "2026120707400000"
    assert qc._field_stem("2026120707400000CCOR.vol") == "2026120707400000"
    assert qc._field_stem("2026120707400000uPhiDP.vol") == "2026120707400000"
    assert qc._field_stem("2026120707400000PhiDP.vol") == "2026120707400000"
    assert qc._field_stem("2026120707400000MDQI.vol") == "2026120707400000"
    assert qc._field_stem("2026120707400000ET.vol") == "2026120707400000"
    # Adding "Vv"/"V" must not shadow longer tokens ending in "v"/"V".
    assert qc._field_stem("2026120707400000RhoHV.vol") == "2026120707400000"
    assert qc._field_stem("2026120707400000dBZv.vol") == "2026120707400000"


def test_neighbour_count_excludes_centre():
    valid = np.zeros((5, 5), dtype=bool)
    valid[2, 2] = True
    count = qc._neighbour_count(valid)
    assert count[2, 2] == 0
    assert count[2, 3] == 1
    assert count[1, 1] == 1


def test_apply_quality_control_masks_without_companion(monkeypatch, tmp_path):
    monkeypatch.setattr(qc, "load_companion_slices", lambda path: {})
    monkeypatch.setattr(qc, "companion_paths", lambda path: {})

    field = np.full((6, 10), 20.0)
    field[0, 0] = np.nan
    slices = [_slice(field)]

    out, report = qc.apply_quality_control(slices, tmp_path / "x.vol.nc4")

    assert report["status"] == "unavailable"
    assert report["removed_total"] == 0
    assert out[0]["field"].count() == field.size - 1


def test_apply_quality_control_removes_speckle(monkeypatch, tmp_path):
    """An isolated gate in an otherwise empty field is speckle."""
    monkeypatch.setattr(qc, "load_companion_slices", lambda path: {})
    monkeypatch.setattr(qc, "companion_paths", lambda path: {})

    field = np.full((6, 10), np.nan)
    field[2, 5] = 18.0  # single gate, no valid neighbour -> removed
    field[4, 0] = 19.0  # another isolated gate -> removed
    field[0, 0] = 40.0  # strong isolated gate: despeckle must not touch it
    slices = [_slice(field)]

    out, report = qc.apply_quality_control(slices, tmp_path / "x.vol.nc4")

    assert report["sweeps"][0]["removed_speckle"] == 2
    assert np.ma.is_masked(out[0]["field"][2, 5])
    assert np.ma.is_masked(out[0]["field"][4, 0])
    assert not np.ma.is_masked(out[0]["field"][0, 0])


def test_apply_quality_control_masks_noise_and_clutter(monkeypatch, tmp_path):
    """Companion moments drive the noise and clutter rules."""
    shape = (6, 10)
    dbz = np.full(shape, 15.0)
    sqi = np.ones(shape)
    rho = np.ones(shape)
    zdr = np.zeros(shape)

    sqi[0, 0] = 0.05      # low SNR -> noise
    rho[1, 1] = 0.50      # low correlation -> clutter
    zdr[2, 2] = 6.0       # high differential reflectivity -> biological
    rho[2, 2] = 0.60

    def fake_companions(path):
        return {
            "SQI": [{"elevation": 0.5, "field": np.ma.masked_invalid(sqi)}],
            "RhoHV": [{"elevation": 0.5, "field": np.ma.masked_invalid(rho)}],
            "ZDR": [{"elevation": 0.5, "field": np.ma.masked_invalid(zdr)}],
        }

    monkeypatch.setattr(qc, "load_companion_slices", fake_companions)
    monkeypatch.setattr(qc, "companion_paths", lambda path: {})

    slices = [_slice(dbz)]
    out, report = qc.apply_quality_control(slices, tmp_path / "x.vol.nc4")

    counts = report["sweeps"][0]
    assert report["status"] == "applied"
    assert counts["removed_noise"] == 1
    assert counts["removed_clutter"] >= 1
    assert counts["removed_biological"] >= 1
    assert out[0]["field"][0, 0].mask
    assert out[0]["field"][1, 1].mask


def test_strong_convective_core_survives_low_correlation(monkeypatch, tmp_path):
    """A >30 dBZ core must not be removed by the clutter rule."""
    shape = (6, 10)
    dbz = np.full(shape, 15.0)
    dbz[3, 3] = 52.0
    rho = np.ones(shape)
    rho[3, 3] = 0.60

    def fake_companions(path):
        return {
            "SQI": [{"elevation": 0.5, "field": np.ma.masked_invalid(np.ones(shape))}],
            "RhoHV": [{"elevation": 0.5, "field": np.ma.masked_invalid(rho)}],
            "ZDR": [{"elevation": 0.5, "field": np.ma.masked_invalid(np.zeros(shape))}],
        }

    monkeypatch.setattr(qc, "load_companion_slices", fake_companions)
    monkeypatch.setattr(qc, "companion_paths", lambda path: {})

    slices = [_slice(dbz)]
    out, _ = qc.apply_quality_control(slices, tmp_path / "x.vol.nc4")

    assert not np.ma.is_masked(out[0]["field"][3, 3])
    assert out[0]["field"][3, 3] == 52.0


def test_removed_fraction_reported():
    assert qc.DEFAULT_THRESHOLDS["despeckle"] is True
    for key in ("noise_sqi_min", "clutter_rhohv_max", "bio_zdr_min"):
        assert key in qc.DEFAULT_THRESHOLDS


def _slice_with_geometry(field, elevation=0.5, azimuth_start=0.0, range_bin_km=0.1):
    """Like _slice, but with explicit azimuth centres and range bins."""
    n_az, n_rng = field.shape
    return {
        "elevation": elevation,
        "field_name": "dBZ",
        "field": np.ma.masked_invalid(field),
        "azimuth_centers": azimuth_start + np.arange(n_az, dtype=float),
        "azimuth_edges": azimuth_start + np.arange(n_az + 1, dtype=float),
        "range_edges_km": np.arange(n_rng + 1, dtype=float) * range_bin_km,
        "stop_range_km": n_rng * range_bin_km,
    }


def _fake_companions_for(sweeps):
    """Build a fake load_companion_slices from {elevation: (sqi, rho, zdr)}."""
    def fake(path):
        out = {"SQI": [], "RhoHV": [], "ZDR": []}
        for elev, (sqi, rho, zdr) in sweeps.items():
            out["SQI"].append({"elevation": elev, "field": np.ma.masked_invalid(sqi)})
            out["RhoHV"].append({"elevation": elev, "field": np.ma.masked_invalid(rho)})
            out["ZDR"].append({"elevation": elev, "field": np.ma.masked_invalid(zdr)})
        return out
    return fake


def test_near_radar_ring_extends_severe_tier(monkeypatch, tmp_path):
    """RhoHV < 0.60 gates inside the 0-10 km / <2 km cylinder are removed
    even above 2.5 deg; outside the cylinder they survive."""
    shape = (360, 150)  # 0.1 km bins -> 0-15 km slant range
    dbz = np.full(shape, 15.0)
    rho = np.ones(shape)
    sqi = np.ones(shape)
    zdr = np.zeros(shape)
    # In-ring gates at 6.2 deg: range 5 km (col 50) and 9.5 km (col 95).
    rho[100, 50] = 0.50
    dbz[100, 50] = 40.0
    rho[200, 95] = 0.50
    dbz[200, 95] = 40.0
    # Outside the ring: range 12 km (col 120) at 6.2 deg.
    rho[100, 120] = 0.50
    dbz[100, 120] = 40.0

    monkeypatch.setattr(qc, "load_companion_slices",
                        _fake_companions_for({6.2: (sqi, rho, zdr),
                                              20.5: (sqi, rho, zdr)}))
    monkeypatch.setattr(qc, "companion_paths", lambda path: {})

    slices = [
        _slice_with_geometry(dbz, elevation=6.2),
        _slice_with_geometry(dbz, elevation=20.5),
    ]
    out, report = qc.apply_quality_control(slices, tmp_path / "x.vol.nc4")

    counts_62 = report["sweeps"][0]
    assert counts_62["removed_near_radar_severe"] == 2
    assert np.ma.is_masked(out[0]["field"][100, 50])
    assert np.ma.is_masked(out[0]["field"][200, 95])
    assert not np.ma.is_masked(out[0]["field"][100, 120])
    # At 20.5 deg the 2 km height cap only reaches ~5.7 km slant range,
    # so the 5 km gate is in the ring but the 9-9.5 km gates are not.
    counts_205 = report["sweeps"][1]
    assert counts_205["removed_near_radar_severe"] == 1
    assert np.ma.is_masked(out[1]["field"][100, 50])
    assert not np.ma.is_masked(out[1]["field"][200, 95])
    assert not np.ma.is_masked(out[1]["field"][100, 120])


def test_aircraft_like_gate_survives_fallback(monkeypatch, tmp_path):
    """Regression: the 8 Dec 2026 07:50 UTC 77 dBZ aircraft gate (6.2 deg,
    2.45 km, RhoHV 0.94) must survive -- high RhoHV, outside the sector."""
    shape = (360, 150)
    dbz = np.full(shape, 15.0)
    rho = np.ones(shape)
    sqi = np.ones(shape)
    zdr = np.zeros(shape)
    # Aircraft gate: slant range 2.45 km (col 24 at 0.1 km/bin), az 212 deg.
    dbz[212, 24] = 78.0
    rho[212, 24] = 0.94
    zdr[212, 24] = 4.78
    sqi[212, 24] = 0.972

    monkeypatch.setattr(qc, "load_companion_slices",
                        _fake_companions_for({6.2: (sqi, rho, zdr)}))
    monkeypatch.setattr(qc, "companion_paths", lambda path: {})

    slices = [_slice_with_geometry(dbz, elevation=6.2)]
    out, report = qc.apply_quality_control(slices, tmp_path / "x.vol.nc4")

    assert not np.ma.is_masked(out[0]["field"][212, 24])
    assert out[0]["field"][212, 24] == 78.0
    assert report["sweeps"][0]["removed_near_radar_severe"] == 0
    assert report["sweeps"][0]["removed_sector_ap"] == 0


def _sector_ap_volume(monkeypatch, trigger_on):
    """Volume with 0.5/1.3/3.3 deg sweeps for the sector-AP tests.

    Azimuth 60..180 deg (121 rows); range 0-10 km (0.1 km bins).
    With trigger_on the 0.5 deg in-sector median SQI is 0.20, else 0.60.
    """
    n_az, n_rng = 121, 100
    zdr = np.zeros((n_az, n_rng))
    sqi_05 = np.full((n_az, n_rng), 0.90)
    sqi_05[15:101, :] = 0.20 if trigger_on else 0.60
    rho_05 = np.full((n_az, n_rng), 0.98)
    dbz_05 = np.full((n_az, n_rng), 15.0)
    # 1.3 deg: AP-like gates (SQI 0.35, RhoHV 0.85) across the sector...
    sqi_13 = np.full((n_az, n_rng), 0.90)
    rho_13 = np.full((n_az, n_rng), 0.98)
    sqi_13[15:101, :] = 0.35
    rho_13[15:101, :] = 0.85
    dbz_13 = np.full((n_az, n_rng), 15.0)
    # ...except a rain-like block inside the sector (high SQI/RhoHV).
    sqi_13[40:45, 40:45] = 0.90
    rho_13[40:45, 40:45] = 0.98
    # ...and the same AP-like values outside the sector (az 60-70 deg).
    sqi_13[0:10, :] = 0.35
    rho_13[0:10, :] = 0.85
    # 3.3 deg aloft: clean (high SQI/RhoHV), dBZ 5 so the veto never fires.
    sqi_33 = np.full((n_az, n_rng), 0.90)
    rho_33 = np.full((n_az, n_rng), 0.98)
    dbz_33 = np.full((n_az, n_rng), 5.0)

    monkeypatch.setattr(qc, "load_companion_slices", _fake_companions_for({
        0.5: (sqi_05, rho_05, zdr),
        1.3: (sqi_13, rho_13, zdr),
        3.3: (sqi_33, rho_33, zdr),
    }))
    monkeypatch.setattr(qc, "companion_paths", lambda path: {})

    return [
        _slice_with_geometry(dbz_05, elevation=0.5, azimuth_start=60.0),
        _slice_with_geometry(dbz_13, elevation=1.3, azimuth_start=60.0),
        _slice_with_geometry(dbz_33, elevation=3.3, azimuth_start=60.0),
    ]


def test_sector_ap_rule_fires_when_triggered(monkeypatch, tmp_path):
    """With the ducting trigger on, AP-like gates in the sector are
    removed, but rain-like gates and out-of-sector gates survive."""
    slices = _sector_ap_volume(monkeypatch, trigger_on=True)
    out, report = qc.apply_quality_control(slices, tmp_path / "x.vol.nc4")

    assert report["sector_ap_triggered"] is True
    assert report["sector_ap_median_sqi_05deg"] == pytest.approx(0.20)
    counts_13 = report["sweeps"][1]
    # Sector rows 15..100 minus the 5x5 rain-like block = 86*100 - 25.
    assert counts_13["removed_sector_ap"] == 86 * 100 - 25
    assert np.ma.is_masked(out[1]["field"][20, 50])
    assert not np.ma.is_masked(out[1]["field"][42, 42])  # rain-like block
    assert not np.ma.is_masked(out[1]["field"][5, 50])   # outside sector


def test_sector_ap_rule_dormant_without_trigger(monkeypatch, tmp_path):
    """With the trigger off, the same AP-like gates must survive."""
    slices = _sector_ap_volume(monkeypatch, trigger_on=False)
    out, report = qc.apply_quality_control(slices, tmp_path / "x.vol.nc4")

    assert report["sector_ap_triggered"] is False
    assert report["sector_ap_median_sqi_05deg"] == pytest.approx(0.60)
    assert report["sweeps"][1]["removed_sector_ap"] == 0
    assert not np.ma.is_masked(out[1]["field"][20, 50])


def test_sector_ap_aloft_veto_protects_rain(monkeypatch, tmp_path):
    """A verified rain column aloft vetoes the sector-AP removal."""
    slices = _sector_ap_volume(monkeypatch, trigger_on=True)
    # Make the 3.3 deg sweep rain-like (dBZ 20, high RhoHV/SQI) over the
    # same sector rows, so the 3x3 aloft window vetoes the removal.
    field33 = np.full(slices[2]["field"].shape, 5.0)
    field33[15:, :] = 20.0
    slices[2]["field"] = np.ma.masked_invalid(field33)

    out, report = qc.apply_quality_control(slices, tmp_path / "x.vol.nc4")

    assert report["sector_ap_triggered"] is True
    assert report["sweeps"][1]["removed_sector_ap"] == 0
    assert not np.ma.is_masked(out[1]["field"][20, 50])


def test_sector_ap_height_cap_covers_rfi_range(monkeypatch, tmp_path):
    """Regression (10 Dec 2026): the 132 deg evening RFI leaked into CMAX
    as tangential blue dashes at r = 70-79 km on the 2.2 deg sweep
    (8 Dec 11:40 UTC), because the old 3.0 km height cap cut off at
    r = 70.11 km. With the cap at 4.0 km the 2.2 deg beam stays covered
    to r ~= 92 km, so AP-like gates at r = 74-76 km (beam ~3.2 km) must
    be removed, while gates at r = 99-101 km (beam ~4.4 km) stay above
    the cap and survive."""
    n_az, n_rng = 121, 1100  # az 60-180 deg, range 0-110 km
    zdr = np.zeros((n_az, n_rng))
    # 0.5 deg: trigger on (in-sector median SQI 0.20).
    sqi_05 = np.full((n_az, n_rng), 0.90)
    sqi_05[15:101, :] = 0.20
    rho_05 = np.full((n_az, n_rng), 0.98)
    dbz_05 = np.full((n_az, n_rng), 15.0)
    # 2.2 deg: clean background, AP-like blocks at 74-76 km and 99-101 km.
    sqi_22 = np.full((n_az, n_rng), 0.90)
    rho_22 = np.full((n_az, n_rng), 0.98)
    dbz_22 = np.full((n_az, n_rng), 15.0)
    sqi_22[15:101, 740:761] = 0.35
    rho_22[15:101, 740:761] = 0.85
    sqi_22[15:101, 990:1011] = 0.35
    rho_22[15:101, 990:1011] = 0.85
    # 3.3 deg aloft: clean (dBZ 5), so the rain veto never fires.
    sqi_33 = np.full((n_az, n_rng), 0.90)
    rho_33 = np.full((n_az, n_rng), 0.98)
    dbz_33 = np.full((n_az, n_rng), 5.0)

    monkeypatch.setattr(qc, "load_companion_slices", _fake_companions_for({
        0.5: (sqi_05, rho_05, zdr),
        2.2: (sqi_22, rho_22, zdr),
        3.3: (sqi_33, rho_33, zdr),
    }))
    monkeypatch.setattr(qc, "companion_paths", lambda path: {})

    slices = [
        _slice_with_geometry(dbz_05, elevation=0.5, azimuth_start=60.0),
        _slice_with_geometry(dbz_22, elevation=2.2, azimuth_start=60.0),
        _slice_with_geometry(dbz_33, elevation=3.3, azimuth_start=60.0),
    ]
    out, report = qc.apply_quality_control(slices, tmp_path / "x.vol.nc4")

    assert report["sector_ap_triggered"] is True
    counts_22 = report["sweeps"][1]
    # Only the 74-76 km block (86 rows x 21 cols) is inside the cap.
    assert counts_22["removed_sector_ap"] == 86 * 21
    assert np.ma.is_masked(out[1]["field"][50, 750])   # r = 75 km, ~3.2 km
    assert not np.ma.is_masked(out[1]["field"][50, 1000])  # r = 100 km, ~4.4 km


def test_qc_flags_bitmask_and_unique_counts(monkeypatch, tmp_path):
    """Per-gate uint16 qc_flags and unique_removed_* counters stay exact and
    backward-compatible with the raw removed_* match counts."""
    shape = (8, 12)
    dbz_05 = np.full(shape, np.nan)
    dbz_05[:5, :8] = 35.0
    sqi_05 = np.full(shape, 0.95)
    rho_05 = np.full(shape, 0.98)
    zdr_05 = np.full(shape, 0.2)

    # Gate (1, 1): matches noise + clutter + severe; uniquely removed by noise.
    dbz_05[1, 1] = 15.0
    sqi_05[1, 1] = 0.10
    rho_05[1, 1] = 0.50
    # Gate (1, 3): matches clutter + bio; uniquely removed by clutter.
    dbz_05[1, 3] = 18.0
    rho_05[1, 3] = 0.70
    zdr_05[1, 3] = 5.5
    # Gate (1, 5): matches severe only (>30 dBZ, low RhoHV at 0.5 deg).
    dbz_05[1, 5] = 45.0
    rho_05[1, 5] = 0.45
    # Gate (3, 1): matches bio only (0.80 <= RhoHV < 0.90, high ZDR, <25 dBZ).
    dbz_05[3, 1] = 18.0
    rho_05[3, 1] = 0.85
    zdr_05[3, 1] = 5.5
    # Gate (7, 10): isolated weak gate in empty area -> despeckle only.
    dbz_05[7, 10] = 18.0

    # Sweep at 6.2 deg with one near-radar severe gate inside 0-10 km / <=2 km.
    dbz_62 = np.full(shape, np.nan)
    dbz_62[:5, :8] = 35.0
    sqi_62 = np.full(shape, 0.95)
    rho_62 = np.full(shape, 0.98)
    zdr_62 = np.full(shape, 0.2)
    dbz_62[2, 6] = 45.0
    rho_62[2, 6] = 0.45

    monkeypatch.setattr(qc, "load_companion_slices", _fake_companions_for({
        0.5: (sqi_05, rho_05, zdr_05),
        6.2: (sqi_62, rho_62, zdr_62),
    }))
    monkeypatch.setattr(qc, "companion_paths", lambda path: {})

    slices = [
        _slice_with_geometry(dbz_05, elevation=0.5, azimuth_start=0.0, range_bin_km=0.5),
        _slice_with_geometry(dbz_62, elevation=6.2, azimuth_start=0.0, range_bin_km=0.5),
    ]
    out, report = qc.apply_quality_control(slices, tmp_path / "x.vol.nc4")

    f0 = out[0]["qc_flags"]
    assert f0.dtype == np.uint16
    assert f0.shape == shape
    assert f0[1, 1] == (qc.BIT_NOISE | qc.BIT_CLUTTER | qc.BIT_SEVERE)
    assert f0[1, 3] == (qc.BIT_CLUTTER | qc.BIT_BIO)
    assert f0[1, 5] == qc.BIT_SEVERE
    assert f0[3, 1] == qc.BIT_BIO
    assert f0[7, 10] == qc.BIT_SPECKLE
    assert f0[3, 3] == 0  # kept gate
    assert f0[7, 11] == 0  # originally NaN gate

    c0 = report["sweeps"][0]
    assert c0["removed_noise"] == 1 and c0["unique_removed_noise"] == 1
    assert c0["removed_clutter"] == 2 and c0["unique_removed_clutter"] == 1
    assert c0["removed_severe_clutter"] == 2 and c0["unique_removed_severe_clutter"] == 1
    assert c0["removed_biological"] == 2 and c0["unique_removed_biological"] == 1
    assert c0["removed_speckle"] == 1 and c0["unique_removed_speckle"] == 1
    assert c0["removed_total"] == 5
    assert sum(v for k, v in c0.items() if k.startswith("unique_removed_")) == c0["removed_total"]

    f1 = out[1]["qc_flags"]
    c1 = report["sweeps"][1]
    assert f1[2, 6] == qc.BIT_NEAR_RING
    assert c1["removed_near_radar_severe"] == 1
    assert c1["unique_removed_near_radar_severe"] == 1
    assert sum(v for k, v in c1.items() if k.startswith("unique_removed_")) == c1["removed_total"]

    # Also verify BIT_SECTOR_AP and unique_removed_sector_ap on a ducting scan.
    sec_slices = _sector_ap_volume(monkeypatch, trigger_on=True)
    sec_out, sec_report = qc.apply_quality_control(sec_slices, tmp_path / "x.vol.nc4")
    assert sec_out[1]["qc_flags"][20, 50] & qc.BIT_SECTOR_AP
    assert sec_out[1]["qc_flags"][42, 42] == 0
    assert sec_out[1]["qc_flags"][5, 50] == 0
    for sw in sec_report["sweeps"]:
        assert sum(v for k, v in sw.items() if k.startswith("unique_removed_")) == sw["removed_total"]


def test_bio_height_and_elevation_cap(monkeypatch, tmp_path):
    """Bio rule fires ONLY where beam_height <= 3.0 km AND elevation <= 4.6 deg.

    High-elevation bio/melting-layer signatures and hail-like cores aloft must
    be kept; low-elevation, low-height bio signatures must be removed; a bio
    signature at elev 6.2 deg with height <= 3.0 km must be kept by the
    elevation guard.
    """
    n_az, n_rng = 8, 200  # 1.0 km bins -> 0..200 km slant range

    def _base_arrays():
        dbz = np.full((n_az, n_rng), 35.0)
        sqi = np.full((n_az, n_rng), 0.95)
        rho = np.full((n_az, n_rng), 0.98)
        zdr = np.full((n_az, n_rng), 0.2)
        return dbz, sqi, rho, zdr

    # 0.5 deg: bin 10 (~10.5 km slant, height ~0.10 km <= 3.0) -> REMOVED;
    #          bin 180 (~180.5 km slant, height ~3.49 km > 3.0) -> KEPT.
    dbz_05, sqi_05, rho_05, zdr_05 = _base_arrays()
    for col in (10, 180):
        dbz_05[3, col] = 18.0
        rho_05[3, col] = 0.85
        zdr_05[3, col] = 5.5

    # 6.2 deg: bin 5 (~5.5 km slant, height ~0.60 km <= 3.0) -> KEPT by elev guard!
    dbz_62, sqi_62, rho_62, zdr_62 = _base_arrays()
    dbz_62[3, 5] = 18.0
    rho_62[3, 5] = 0.85
    zdr_62[3, 5] = 5.5

    # 13.2 deg: bin 40 (~40.5 km slant, height ~9.35 km > 3.0) bio signature
    #           + bin 35 hail-like gate (55 dBZ, ZDR 5.0, RhoHV 0.85) -> BOTH KEPT.
    dbz_132, sqi_132, rho_132, zdr_132 = _base_arrays()
    dbz_132[3, 40] = 18.0
    rho_132[3, 40] = 0.85
    zdr_132[3, 40] = 5.5
    dbz_132[3, 35] = 55.0
    rho_132[3, 35] = 0.85
    zdr_132[3, 35] = 5.0

    monkeypatch.setattr(qc, "load_companion_slices", _fake_companions_for({
        0.5: (sqi_05, rho_05, zdr_05),
        6.2: (sqi_62, rho_62, zdr_62),
        13.2: (sqi_132, rho_132, zdr_132),
    }))
    monkeypatch.setattr(qc, "companion_paths", lambda path: {})

    slices = [
        _slice_with_geometry(dbz_05, elevation=0.5, range_bin_km=1.0),
        _slice_with_geometry(dbz_62, elevation=6.2, range_bin_km=1.0),
        _slice_with_geometry(dbz_132, elevation=13.2, range_bin_km=1.0),
    ]
    out, report = qc.apply_quality_control(slices, tmp_path / "x.vol.nc4")

    # 0.5 deg: low-height bio removed, high-height bio kept.
    assert report["sweeps"][0]["removed_biological"] == 1
    assert report["sweeps"][0]["unique_removed_biological"] == 1
    assert np.ma.is_masked(out[0]["field"][3, 10])
    assert out[0]["qc_flags"][3, 10] & qc.BIT_BIO
    assert not np.ma.is_masked(out[0]["field"][3, 180])
    assert (out[0]["qc_flags"][3, 180] & qc.BIT_BIO) == 0

    # 6.2 deg: height <= 3.0 km but elev > 4.6 deg -> KEPT by elevation guard.
    assert report["sweeps"][1]["removed_biological"] == 0
    assert not np.ma.is_masked(out[1]["field"][3, 5])
    assert (out[1]["qc_flags"][3, 5] & qc.BIT_BIO) == 0

    # 13.2 deg: high-height bio signature and hail-like gate both KEPT.
    assert report["sweeps"][2]["removed_biological"] == 0
    assert not np.ma.is_masked(out[2]["field"][3, 40])
    assert not np.ma.is_masked(out[2]["field"][3, 35])
    assert out[2]["field"][3, 35] == 55.0


def test_per_elevation_sqi_thresholds_and_fallback(monkeypatch, tmp_path):
    """Per-elevation SQI table applies exact float keys and falls back to 0.25."""
    shape = (6, 10)

    def _make_sweeps():
        sweeps_comp = {}
        slices = []
        for elev in (0.5, 3.3, 20.5):
            dbz = np.full(shape, 35.0)
            sqi = np.full(shape, 0.95)
            rho = np.full(shape, 0.98)
            zdr = np.full(shape, 0.2)
            # Two weak gates (<20 dBZ): SQI 0.20 at (2, 2) and SQI 0.30 at (2, 5).
            dbz[2, 2] = 15.0
            sqi[2, 2] = 0.20
            dbz[2, 5] = 15.0
            sqi[2, 5] = 0.30
            sweeps_comp[elev] = (sqi, rho, zdr)
            slices.append(_slice_with_geometry(dbz, elevation=elev, range_bin_km=0.5))
        return slices, sweeps_comp

    # 1. Explicit per-elevation dict {0.5: 0.40, 20.5: 0.15}; 3.3 falls back to 0.25.
    slices, comp = _make_sweeps()
    monkeypatch.setattr(qc, "load_companion_slices", _fake_companions_for(comp))
    monkeypatch.setattr(qc, "companion_paths", lambda path: {})

    out, report = qc.apply_quality_control(
        slices,
        tmp_path / "x.vol.nc4",
        thresholds={"noise_sqi_min_by_elev": {0.5: 0.40, 20.5: 0.15}},
    )
    # 0.5 deg (cut 0.40): both 0.20 and 0.30 removed
    assert report["sweeps"][0]["removed_noise"] == 2
    assert np.ma.is_masked(out[0]["field"][2, 2])
    assert np.ma.is_masked(out[0]["field"][2, 5])
    # 3.3 deg (fallback 0.25): 0.20 removed, 0.30 kept
    assert report["sweeps"][1]["removed_noise"] == 1
    assert np.ma.is_masked(out[1]["field"][2, 2])
    assert not np.ma.is_masked(out[1]["field"][2, 5])
    # 20.5 deg (cut 0.15): both 0.20 and 0.30 kept
    assert report["sweeps"][2]["removed_noise"] == 0
    assert not np.ma.is_masked(out[2]["field"][2, 2])
    assert not np.ma.is_masked(out[2]["field"][2, 5])

    # 2. Empty dict {} falls back to global 0.25 on all elevations.
    slices_empty, comp_empty = _make_sweeps()
    monkeypatch.setattr(qc, "load_companion_slices", _fake_companions_for(comp_empty))
    out_empty, report_empty = qc.apply_quality_control(
        slices_empty,
        tmp_path / "x.vol.nc4",
        thresholds={"noise_sqi_min_by_elev": {}},
    )
    for idx in range(3):
        assert report_empty["sweeps"][idx]["removed_noise"] == 1
        assert np.ma.is_masked(out_empty[idx]["field"][2, 2])
        assert not np.ma.is_masked(out_empty[idx]["field"][2, 5])


def test_clutter_map_rule_guards_and_inactive_default(monkeypatch, tmp_path):
    """Clutter-map rule removes high-freq gates ONLY with defect and without
    aloft rain support; inactive when clutter_map_path is None."""
    n_az, n_rng = 12, 20
    range_bin_km = 0.5
    az_centers = np.arange(n_az, dtype=float)
    rng_centers = (np.arange(n_rng, dtype=float) + 0.5) * range_bin_km

    freq_static = np.zeros((n_az, n_rng), dtype=np.float32)
    freq_duct = np.zeros((n_az, n_rng), dtype=np.float32)
    # Mark two gates as high static clutter frequency (>= 0.50):
    #   (4, 8): will have polarimetric defect (RhoHV 0.85, SQI 0.40) -> candidate
    #   (8, 8): clean rain (RhoHV 0.97, SQI 0.92) -> MUST NOT fire on freq alone
    freq_static[4, 8] = 0.80
    freq_static[8, 8] = 0.90

    map_path = tmp_path / "synthetic_clutter.npz"
    np.savez(
        map_path,
        clutter_freq_static=freq_static,
        clutter_freq_duct=freq_duct,
        azimuth_centers_deg=az_centers,
        range_centers_km=rng_centers,
        n_scans=np.array(12),
        empty=np.array(False),
    )

    def _build_volume(aloft_rain: bool):
        dbz_05 = np.full((n_az, n_rng), 35.0)
        sqi_05 = np.full((n_az, n_rng), 0.92)
        rho_05 = np.full((n_az, n_rng), 0.97)
        zdr_05 = np.full((n_az, n_rng), 0.2)
        # Target clutter-map gate (4, 8): dBZ 35 (>30 so ordinary clutter/noise
        # don't touch it), RhoHV 0.85 (<0.88 defect, >=0.60 so severe doesn't hit),
        # SQI 0.40 (<0.45 defect).
        rho_05[4, 8] = 0.85
        sqi_05[4, 8] = 0.40

        dbz_33 = np.full((n_az, n_rng), 25.0 if aloft_rain else 5.0)
        sqi_33 = np.full((n_az, n_rng), 0.92)
        rho_33 = np.full((n_az, n_rng), 0.97)
        zdr_33 = np.full((n_az, n_rng), 0.2)

        monkeypatch.setattr(qc, "load_companion_slices", _fake_companions_for({
            0.5: (sqi_05, rho_05, zdr_05),
            3.3: (sqi_33, rho_33, zdr_33),
        }))
        monkeypatch.setattr(qc, "companion_paths", lambda path: {})
        return [
            _slice_with_geometry(dbz_05, elevation=0.5, range_bin_km=range_bin_km),
            _slice_with_geometry(dbz_33, elevation=3.3, range_bin_km=range_bin_km),
        ]

    # Case 1: Map active, defect present, NO aloft support -> removed with BIT_CLUTTER_MAP
    slices1 = _build_volume(aloft_rain=False)
    out1, rep1 = qc.apply_quality_control(
        slices1, tmp_path / "x.vol.nc4", thresholds={"clutter_map_path": str(map_path)}
    )
    assert rep1["clutter_map_active"] is True
    assert rep1["sweeps"][0]["removed_clutter_map"] == 1
    assert rep1["sweeps"][0]["unique_removed_clutter_map"] == 1
    assert np.ma.is_masked(out1[0]["field"][4, 8])
    assert out1[0]["qc_flags"][4, 8] & qc.BIT_CLUTTER_MAP
    # High-freq gate WITHOUT polarimetric defect MUST survive
    assert not np.ma.is_masked(out1[0]["field"][8, 8])
    assert (out1[0]["qc_flags"][8, 8] & qc.BIT_CLUTTER_MAP) == 0
    assert sum(v for k, v in rep1["sweeps"][0].items() if k.startswith("unique_removed_")) == rep1["sweeps"][0]["removed_total"]

    # Case 2: Same gate WITH aloft rain support -> vetoed and KEPT
    slices2 = _build_volume(aloft_rain=True)
    out2, rep2 = qc.apply_quality_control(
        slices2, tmp_path / "x.vol.nc4", thresholds={"clutter_map_path": str(map_path)}
    )
    assert rep2["sweeps"][0]["removed_clutter_map"] == 0
    assert rep2["sweeps"][0]["unique_removed_clutter_map"] == 0
    assert not np.ma.is_masked(out2[0]["field"][4, 8])
    assert (out2[0]["qc_flags"][4, 8] & qc.BIT_CLUTTER_MAP) == 0

    # Case 3: clutter_map_path=None -> inactive, counters 0, nothing changes
    slices3 = _build_volume(aloft_rain=False)
    out3, rep3 = qc.apply_quality_control(
        slices3, tmp_path / "x.vol.nc4", thresholds={"clutter_map_path": None}
    )
    assert rep3["clutter_map_active"] is False
    assert rep3["sweeps"][0]["removed_clutter_map"] == 0
    assert rep3["sweeps"][0]["unique_removed_clutter_map"] == 0
    assert not np.ma.is_masked(out3[0]["field"][4, 8])

