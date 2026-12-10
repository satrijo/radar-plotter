"""Polar-space quality control for radar reflectivity volumes.

Historically the plotter produced CMAX straight from raw dBZ with no quality
mask at all (``quality_control.mask_applied = false`` in the output manifest).
This module provides an optional, auditable QC stage that runs per sweep in
polar space -- before the Cartesian regrid -- so a masked gate can never leak
into the composite.

The vendor (Leonardo Rainbow) writes the dual-pol moments of the same scan
next to the reflectivity volume: ``<stem>RhoHV.vol``, ``<stem>ZDR.vol`` and
``<stem>SQI.vol``.  This module uses those companion moments, so the filter
is based on measured polarimetric fingerprints rather than on a guessed
reflectivity floor.

Rules applied, in order:

noise / low-SNR gate
    SQI is the vendor signal-to-noise quality index.  Gates with a low SQI
    combined with weak reflectivity are receiver noise, not hydrometeors.

ground clutter and vegetation
    Vegetation and structures decorrelate the transmitted/returned pair, so
    they show up as low RhoHV while precipitation stays above ~0.95.  The
    dBZ ceiling keeps convective cores untouched even when correlation is
    temporarily depressed inside a heavy cell.

severe ground clutter (low elevations only)
    The ordinary clutter rule is capped at 30 dBZ, so strong terrain /
    ship / AP echo (35-65 dBZ, RhoHV 0.2-0.65) survives untouched.  Below
    RhoHV 0.60 at low elevation the signature is unambiguous -- heavy
    tropical cores rarely drop below ~0.65-0.75 -- so this tier runs
    without the 30 dBZ ceiling (capped at 70 dBZ instead).

biological scatterers (insects, birds)
    Insects and birds produce high differential reflectivity together with
    low RhoHV.  Precipitation keeps ZDR near 0 dB.  Capped to low altitude
    (beam height <= 3.0 km) and low tilts (elevation <= 4.6 deg) so melting-
    layer and ice-crystal microphysics aloft are never misclassified as bio.

clutter-frequency map (config-gated, P0.3)
    When a non-empty, grid-aligned polar clutter-frequency map is configured
    (``QC_CLUTTER_MAP_PATH``), gates with high static clutter frequency
    (``freq_static >= 0.50``) or ducting clutter frequency during a triggered
    duct scan (``sector_triggered and freq_duct >= 0.40``) are removed ONLY
    when a polarimetric defect is also present (``RhoHV < 0.88`` or
    ``SQI < 0.45``) AND no rain column is verified aloft.  Never fires on
    geometry or frequency alone.  Currently inactive (zero clear-air
    candidates in 28,658 volumes scanned).

speckle
    Gates that have no valid neighbour in the 3x3 polar neighbourhood are
    removed.  Only weak echo is eroded, so a lone convective core is never
    removed -- a small but real cell must survive the filter.

near-radar ring (severe-tier extension, Dec 2026 fallback)
    The severe tier stops at 2.5 deg, but the audit showed thousands of
    kept suspects with RhoHV < 0.60 at higher elevations inside 0-10 km.
    Inside the low cylinder (slant range <= 10 km, beam height <= 2 km)
    the severe signature is just as unambiguous, so the tier is extended
    there.

sea-AP sector (ducting-triggered, Dec 2026 fallback)
    An evening surface duct over the sea floods azimuth 75-175 deg with
    weak low-SQI echo that the ordinary rules let through (median RhoHV
    of the noise ROSE to 0.80-0.86, above the clutter cut).  This rule
    fires ONLY when the scan itself shows ducting (median in-sector SQI
    at 0.5 deg below 0.45), only at elevations <= 2.5 deg and beam height
    <= 3.0 km, only on gates with a polarimetric defect (SQI < 0.45 or
    RhoHV < 0.88) and dBZ < 30, and never when a rain column is verified
    aloft (3x3 window at the first sweep above 2.5 deg).  It is an interim
    bridge until the two-layer static clutter-frequency map exists.

Every threshold is configurable and the applied values plus per-rule gate
counts are returned in a report so a render can be reproduced and audited.

Known limitations (audit F-10): the thresholds are fixed per-rule values,
not a fuzzy-logic / multi-feature classifier; the SQI noise cut is now
per-elevation-capable via ``QC_NOISE_SQI_MIN_BY_ELEV`` (currently empty,
falling back to 0.25 until calibrated by a defensible CSI sweep); velocity
(V ~= 0 for ground clutter) and KDP/PhiDP are not used -- the severe tier
is the mitigation for strong clutter, and a |V| < 2 m/s gate was left out
on purpose because the loader does not read the V companion volume. The
report therefore also breaks removals down by ground-range band, and
``scripts/qc_validate.py`` compares the result against the vendor CMAX.
The two-layer static clutter-frequency map rule (freq_static + freq_duct)
is implemented and config-gated, but remains inactive pending clear-air
scan candidates (zero candidates across 28,658 volumes scanned), so the
sea-AP sector fallback remains active as the interim bridge.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import convolve

from radar_products.processing import beam_height_km
from radar_products.static_maps import (
    has_clutter_maps,
    load_static_maps,
    lookup_clutter_freq,
    verify_grid_alignment,
)
from radar_products.config import (
    QC_BEAM_BLOCKAGE_PATH,
    QC_BIO_DBZ_MAX,
    QC_BIO_MAX_ELEVATION_DEG,
    QC_BIO_MAX_HEIGHT_KM,
    QC_BIO_RHOHV_MAX,
    QC_BIO_ZDR_MIN,
    QC_CLUTTER_DBZ_MAX,
    QC_CLUTTER_FREQ_DUCT_MIN,
    QC_CLUTTER_FREQ_STATIC_MIN,
    QC_CLUTTER_MAP_PATH,
    QC_CLUTTER_RHOHV_MAX,
    QC_DESPECKLE,
    QC_DESPECKLE_DBZ_MAX,
    QC_DESPECKLE_MIN_NEIGHBOURS,
    QC_NEAR_RADAR_RING_MAX_HEIGHT_KM,
    QC_NEAR_RADAR_RING_RANGE_KM,
    QC_NOISE_DBZ_MAX,
    QC_NOISE_SQI_MIN,
    QC_NOISE_SQI_MIN_BY_ELEV,
    QC_SECTOR_AP_ALOFT_DBZ_MIN,
    QC_SECTOR_AP_ALOFT_MIN_GATES,
    QC_SECTOR_AP_ALOFT_RHOHV_MIN,
    QC_SECTOR_AP_ALOFT_SQI_MIN,
    QC_SECTOR_AP_AZIMUTH_MAX_DEG,
    QC_SECTOR_AP_AZIMUTH_MIN_DEG,
    QC_SECTOR_AP_DBZ_MAX,
    QC_SECTOR_AP_MAX_ELEVATION_DEG,
    QC_SECTOR_AP_MAX_HEIGHT_KM,
    QC_SECTOR_AP_RHOHV_MAX,
    QC_SECTOR_AP_SQI_MAX,
    QC_SECTOR_AP_TRIGGER_SQI_MEDIAN,
    QC_SEVERE_CLUTTER_DBZ_MAX,
    QC_SEVERE_CLUTTER_MAX_ELEVATION_DEG,
    QC_SEVERE_CLUTTER_RHOHV_MAX,
)

DEFAULT_THRESHOLDS = {
    "noise_sqi_min": QC_NOISE_SQI_MIN,
    "noise_sqi_min_by_elev": dict(QC_NOISE_SQI_MIN_BY_ELEV),
    "noise_dbz_max": QC_NOISE_DBZ_MAX,
    "clutter_rhohv_max": QC_CLUTTER_RHOHV_MAX,
    "clutter_dbz_max": QC_CLUTTER_DBZ_MAX,
    "severe_clutter_rhohv_max": QC_SEVERE_CLUTTER_RHOHV_MAX,
    "severe_clutter_max_elevation_deg": QC_SEVERE_CLUTTER_MAX_ELEVATION_DEG,
    "severe_clutter_dbz_max": QC_SEVERE_CLUTTER_DBZ_MAX,
    "bio_zdr_min": QC_BIO_ZDR_MIN,
    "bio_rhohv_max": QC_BIO_RHOHV_MAX,
    "bio_dbz_max": QC_BIO_DBZ_MAX,
    "bio_max_height_km": QC_BIO_MAX_HEIGHT_KM,
    "bio_max_elevation_deg": QC_BIO_MAX_ELEVATION_DEG,
    "clutter_map_path": QC_CLUTTER_MAP_PATH,
    "beam_blockage_path": QC_BEAM_BLOCKAGE_PATH,
    "clutter_freq_static_min": QC_CLUTTER_FREQ_STATIC_MIN,
    "clutter_freq_duct_min": QC_CLUTTER_FREQ_DUCT_MIN,
    "despeckle": QC_DESPECKLE,
    "despeckle_min_neighbours": QC_DESPECKLE_MIN_NEIGHBOURS,
    "despeckle_dbz_max": QC_DESPECKLE_DBZ_MAX,
    "near_radar_ring_enabled": True,
    "near_radar_ring_range_km": QC_NEAR_RADAR_RING_RANGE_KM,
    "near_radar_ring_max_height_km": QC_NEAR_RADAR_RING_MAX_HEIGHT_KM,
    "sector_ap_enabled": True,
    "sector_ap_azimuth_min_deg": QC_SECTOR_AP_AZIMUTH_MIN_DEG,
    "sector_ap_azimuth_max_deg": QC_SECTOR_AP_AZIMUTH_MAX_DEG,
    "sector_ap_max_elevation_deg": QC_SECTOR_AP_MAX_ELEVATION_DEG,
    "sector_ap_max_height_km": QC_SECTOR_AP_MAX_HEIGHT_KM,
    "sector_ap_trigger_sqi_median": QC_SECTOR_AP_TRIGGER_SQI_MEDIAN,
    "sector_ap_sqi_max": QC_SECTOR_AP_SQI_MAX,
    "sector_ap_rhohv_max": QC_SECTOR_AP_RHOHV_MAX,
    "sector_ap_dbz_max": QC_SECTOR_AP_DBZ_MAX,
    "sector_ap_aloft_dbz_min": QC_SECTOR_AP_ALOFT_DBZ_MIN,
    "sector_ap_aloft_rhohv_min": QC_SECTOR_AP_ALOFT_RHOHV_MIN,
    "sector_ap_aloft_sqi_min": QC_SECTOR_AP_ALOFT_SQI_MIN,
    "sector_ap_aloft_min_gates": QC_SECTOR_AP_ALOFT_MIN_GATES,
}

COMPANION_FIELDS = ("SQI", "RhoHV", "ZDR")

# Longest tokens first: "RhoHV" must win over any shorter suffix.
# Longest tokens first: "dBuZv" must win over "dBuZ", "dBZv" over "dBZ".
# Missing the "v" (vertical-polarisation) variants used to make companion
# lookup silently fail, so QC never ran on dBZv/dBuZv inputs (audit F-03).
_FIELD_TOKENS = (
    "uPhiDP", "PhiDP", "RhoHV", "dBuZv", "dBuZ", "MDQI", "CCOR", "ZDR", "KDP", "SQI", "dBZv", "dBZ", "ET", "Vv", "V", "W",
)
_SOURCE_SUFFIXES = (".vol.nc4", ".vol.nc", ".nc4", ".nc", ".vol", ".cmax", ".cappi", ".ppi")

REFLECTIVITY_FIELDS = {"dbz", "dbzv", "dbuz", "dbuzv"}

# Per-gate polar QC bitmask (uint16) attached as slice_data["qc_flags"].
# Each bit records whether that rule matched the gate; a kept gate has 0.
BIT_NOISE = np.uint16(1)
BIT_CLUTTER = np.uint16(2)
BIT_SEVERE = np.uint16(4)
BIT_BIO = np.uint16(8)
BIT_NEAR_RING = np.uint16(16)
BIT_SECTOR_AP = np.uint16(32)
BIT_SPECKLE = np.uint16(64)
BIT_CLUTTER_MAP = np.uint16(128)
QC_FLAG_MASKS = (
    BIT_NOISE,
    BIT_CLUTTER,
    BIT_SEVERE,
    BIT_BIO,
    BIT_NEAR_RING,
    BIT_SECTOR_AP,
    BIT_SPECKLE,
    BIT_CLUTTER_MAP,
)
QC_FLAG_MEANINGS = (
    "noise",
    "clutter",
    "severe_clutter",
    "biological",
    "near_radar_severe",
    "sector_ap",
    "speckle",
    "clutter_map",
)


def _field_stem(name: str) -> str | None:
    """Return the shared timestamp stem of a vendor field file, or None."""
    for suffix in _SOURCE_SUFFIXES:
        if name.lower().endswith(suffix):
            base = name[: -len(suffix)]
            for token in _FIELD_TOKENS:
                if base.lower().endswith(token.lower()):
                    return base[: -len(token)]
            return base
    return None


def companion_paths(source_path, fields=None) -> dict:
    """Locate sibling vendor moment files that belong to the same scan."""
    parent = source_path.parent
    stem = _field_stem(source_path.name)
    found = {}
    if stem is None:
        return found
    target_fields = COMPANION_FIELDS if fields is None else fields
    for field in target_fields:
        for suffix in (".vol", ".vol.nc4", ".nc4"):
            candidate = parent / f"{stem}{field}{suffix}"
            if candidate.exists():
                found[field] = candidate
                break
    return found


def load_companion_slices(source_path, fields=None) -> dict:
    """Read companion moment volumes of the same scan.

    When ``fields`` is omitted (default ``None``), loads ``COMPANION_FIELDS``
    (SQI / RhoHV / ZDR) and returns only keys for existing sibling files,
    preserving legacy ``bool(companions)`` semantics in
    ``apply_quality_control``.  When ``fields`` is explicitly provided, every
    requested field is present in the returned dict, mapping to ``[]`` when its
    sibling file is absent or unreadable.
    """
    from radar_products.source import load_radar_file

    if fields is None:
        slices = {}
        paths = companion_paths(source_path)
    else:
        slices = {field: [] for field in fields}
        paths = companion_paths(source_path, fields=fields)
    for field, path in paths.items():
        try:
            data = load_radar_file(path)
            slices[field] = data.get("slice_data_list") or []
        except Exception:
            slices[field] = []
    return slices


def _match_by_elevation(slices, elevation, tolerance=0.06):
    if not slices:
        return None
    for item in slices:
        if abs(float(item["elevation"]) - float(elevation)) <= tolerance:
            return item
    return None


def _as_float(field):
    return np.ma.filled(np.ma.asarray(field, dtype=float), np.nan)


def _neighbour_count(valid):
    """Count valid neighbours in the 3x3 polar neighbourhood.

    Azimuth (axis 0) wraps across the 0/360 deg seam; range (axis 1) does
    not -- a gate at the first/last range bin has no neighbour beyond the
    edge.  The old mode="constant" version undercounted neighbours next to
    the seam (QC audit, Dec 2026).
    """
    kernel = np.ones((3, 3), dtype=float)
    kernel[1, 1] = 0.0
    padded = np.pad(valid.astype(float), ((1, 1), (1, 1)),
                    mode="constant", constant_values=0.0)
    padded[0, 1:-1] = valid[-1, :].astype(float)
    padded[-1, 1:-1] = valid[0, :].astype(float)
    return convolve(padded, kernel, mode="constant", cval=0.0)[1:-1, 1:-1]


def _aligned_companion_field(slice_data, comp_slice):
    """Return a companion slice's field as a float array, or None.

    Guards the element-wise QC masks against a companion slice whose shape
    or azimuth ordering does not match the dBZ slice (QC audit, Dec 2026):
    a misaligned companion must never silently mask the wrong gates.
    """
    if comp_slice is None:
        return None
    field = _as_float(comp_slice["field"])
    if field.shape != np.shape(_as_float(slice_data["field"])):
        return None
    az = slice_data.get("azimuth_centers")
    caz = comp_slice.get("azimuth_centers")
    if az is not None and caz is not None:
        try:
            if not np.allclose(np.asarray(az, dtype=float),
                               np.asarray(caz, dtype=float)):
                return None
        except Exception:
            return None
    return field


RANGE_BANDS_KM = ((0.0, 50.0), (50.0, 100.0), (100.0, 150.0), (150.0, 250.0))


def _removed_by_range_band(valid, keep, range_edges_km):
    """Removed-gate counts per ground-range band (audit F-10).

    The key is named ``range_bands_km``, not ``removed_*``, so
    ``scripts/radar_stats.py`` keeps aggregating the per-rule
    ``removed_*`` counters without tripping over a dict value.
    """
    try:
        edges = np.asarray(range_edges_km, dtype=float)
        centres = (edges[:-1] + edges[1:]) / 2.0
    except Exception:
        return {}
    removed = valid & ~keep
    out = {}
    for low, high in RANGE_BANDS_KM:
        band = (centres[None, :] >= low) & (centres[None, :] < high)
        out[f"{low:g}-{high:g}"] = int((removed & band).sum())
    return out


def is_reflectivity_field(field_name) -> bool:
    key = str(field_name or "").strip().lower().replace(" ", "")
    return key in REFLECTIVITY_FIELDS


def _range_centers_km(slice_data):
    edges = np.asarray(slice_data["range_edges_km"], dtype=float)
    return (edges[:-1] + edges[1:]) / 2.0


def _beam_height_km(slice_data, radar_alt_km):
    """Beam height (km, 4/3 Earth radius) per range bin of one sweep."""
    centres = _range_centers_km(slice_data)
    return beam_height_km(centres, float(slice_data["elevation"]), radar_alt_km)


def _sqi_threshold_for_elevation(elev_deg, th):
    """Return the SQI noise threshold for ``elev_deg``.

    Matches exact float elevation keys in ``th["noise_sqi_min_by_elev"]``
    (e.g., keyed on the 11 known radar elevations); otherwise falls back
    to the global ``th["noise_sqi_min"]``.
    """
    table = th.get("noise_sqi_min_by_elev")
    if isinstance(table, dict) and table:
        key = float(elev_deg)
        if key in table:
            return float(table[key])
    return float(th["noise_sqi_min"])


def _sector_ap_trigger(slice_data_list, companions, th):
    """Per-scan ducting trigger from the 0.5 deg sweep.

    Returns ``(triggered, median_sqi)``; the median is over valid gates
    with finite SQI inside the sector azimuth band.  A missing 0.5 deg
    sweep or SQI companion returns ``(False, None)``: the sector rule
    stays dormant rather than firing blind.
    """
    target = None
    for item in slice_data_list:
        if abs(float(item["elevation"]) - 0.5) <= 0.06:
            target = item
            break
    if target is None:
        return False, None
    sqi = _aligned_companion_field(
        target, _match_by_elevation(companions.get("SQI", []), target["elevation"]))
    if sqi is None:
        return False, None
    dbz = _as_float(target["field"])
    az = np.asarray(target.get("azimuth_centers"), dtype=float)
    if az.size != sqi.shape[0]:
        return False, None
    sector = (az >= th["sector_ap_azimuth_min_deg"]) & (az <= th["sector_ap_azimuth_max_deg"])
    valid = np.isfinite(dbz) & np.isfinite(sqi) & sector[:, None]
    if not valid.any():
        return False, None
    median = float(np.median(sqi[valid]))
    return median < th["sector_ap_trigger_sqi_median"], median


def _aloft_rain_support_grid(slice_data_list, companions, th):
    """Rain-like support in the first sweep above 2.5 deg.

    Returns ``(support, aloft_slice)`` where ``support`` is a boolean
    array on the aloft sweep's own polar grid, True where a 3x3 window
    (azimuth wraps) holds >= ``sector_ap_aloft_min_gates`` rain-like gates
    (dBZ >= 15, RhoHV >= 0.92, SQI >= 0.50, raw pre-QC moments).  Returns
    ``(None, None)`` when the aloft sweep or its companions are missing or
    misaligned: the veto then simply does not fire (the sector rule's own
    polarimetric defect test still has to pass).
    """
    aloft = None
    for item in slice_data_list:
        if float(item["elevation"]) > th["sector_ap_max_elevation_deg"]:
            if aloft is None or float(item["elevation"]) < float(aloft["elevation"]):
                aloft = item
    if aloft is None:
        return None, None
    dbz = _as_float(aloft["field"])
    rho = _aligned_companion_field(
        aloft, _match_by_elevation(companions.get("RhoHV", []), aloft["elevation"]))
    sqi = _aligned_companion_field(
        aloft, _match_by_elevation(companions.get("SQI", []), aloft["elevation"]))
    if rho is None or sqi is None:
        return None, None
    rain_like = (
        np.isfinite(dbz) & (dbz >= th["sector_ap_aloft_dbz_min"])
        & np.isfinite(rho) & (rho >= th["sector_ap_aloft_rhohv_min"])
        & np.isfinite(sqi) & (sqi >= th["sector_ap_aloft_sqi_min"])
    )
    window = _neighbour_count(rain_like) + rain_like.astype(int)
    return window >= th["sector_ap_aloft_min_gates"], aloft


def _sample_support_on_target(support, aloft_slice, target_slice):
    """Nearest-neighbour resample of an aloft support grid onto a target sweep.

    Azimuth is matched circularly, range by nearest bin centre.  The
    common case (identical grids) short-circuits to the array itself.
    """
    target_shape = np.shape(_as_float(target_slice["field"]))
    target_az = target_slice.get("azimuth_centers")
    aloft_az = aloft_slice.get("azimuth_centers")
    if support.shape == target_shape and (
        target_az is None or aloft_az is None or np.allclose(
            np.asarray(target_az, dtype=float), np.asarray(aloft_az, dtype=float))
    ):
        return support
    if target_az is None or aloft_az is None:
        return np.zeros(target_shape, dtype=bool)
    target_az = np.asarray(target_az, dtype=float)
    aloft_az = np.asarray(aloft_az, dtype=float)
    diff = np.abs((target_az[:, None] - aloft_az[None, :] + 180.0) % 360.0 - 180.0)
    az_map = diff.argmin(axis=1)
    aloft_rc = _range_centers_km(aloft_slice)
    target_rc = _range_centers_km(target_slice)
    pos = np.searchsorted(aloft_rc, target_rc)
    pos = np.clip(pos, 1, aloft_rc.size - 1)
    left = aloft_rc[pos - 1]
    right = aloft_rc[pos]
    rng_map = np.where(target_rc - left <= right - target_rc, pos - 1, pos)
    return support[az_map[:, None], rng_map[None, :]]


def apply_quality_control(slice_data_list, source_path, thresholds=None, radar_alt_km=0.0):
    """Mask non-meteorological gates in polar space.

    Returns ``(slice_data_list, report)``.  The slices are modified in place:
    each ``field`` becomes a masked array with the rejected gates masked out.
    """
    th = dict(DEFAULT_THRESHOLDS)
    if thresholds:
        th.update(thresholds)

    companions = load_companion_slices(source_path)
    report = {
        "status": "applied" if companions else "unavailable",
        "thresholds": th,
        "companion_files": {k: v.name for k, v in companion_paths(source_path).items()},
        "companion_skipped": [],
        "sweeps": [],
        "removed_total": 0,
        "gates_total": 0,
    }

    # Load static clutter-frequency maps once per scan (config-gated).
    # None, missing, or empty-flagged .npz files leave the rule cleanly
    # inactive with zero counters and no error.
    # Note: the DEM beam-blockage map (th["beam_blockage_path"]) is loaded
    # by radar_products.static_maps for plotting overlays ONLY and is NOT
    # used as a QC gate here (never hard-mask a sector on geometry alone).
    clutter_maps = load_static_maps(th["clutter_map_path"])
    clutter_maps_active = has_clutter_maps(clutter_maps)

    # Fallback pre-computation (Dec 2026): the sea-AP trigger is a
    # per-scan property from the 0.5 deg sweep, and the vertical-rain veto
    # reads the raw first sweep above 2.5 deg -- both must be computed
    # before any sweep is masked in place.  The clutter-map rule also reuses
    # both signals when active.
    sector_triggered, sector_median_sqi = (False, None)
    aloft_support, aloft_slice = (None, None)
    if th["sector_ap_enabled"] or clutter_maps_active:
        sector_triggered, sector_median_sqi = _sector_ap_trigger(
            slice_data_list, companions, th)
        aloft_support, aloft_slice = _aloft_rain_support_grid(
            slice_data_list, companions, th)
    report["sector_ap_triggered"] = bool(sector_triggered)
    report["sector_ap_median_sqi_05deg"] = sector_median_sqi
    report["sector_ap_aloft_unavailable"] = bool(
        th["sector_ap_enabled"] and aloft_slice is None)
    report["clutter_map_active"] = bool(clutter_maps_active)

    for slice_data in slice_data_list:
        dbz = _as_float(slice_data["field"])
        qc_flags = np.zeros(dbz.shape, dtype=np.uint16)
        valid = np.isfinite(dbz)
        if not valid.any():
            slice_data["qc_flags"] = qc_flags
            continue

        keep = valid.copy()
        counts = {"total_gates": int(valid.sum())}
        skipped = []
        elev = float(slice_data["elevation"])

        sqi_slice = _match_by_elevation(companions.get("SQI", []), elev)
        sqi = _aligned_companion_field(slice_data, sqi_slice)
        if sqi_slice is not None and sqi is None:
            skipped.append("SQI")
        if sqi is not None:
            sqi_min = _sqi_threshold_for_elevation(elev, th)
            bad = valid & np.isfinite(sqi) & (sqi < sqi_min) \
                & (dbz < th["noise_dbz_max"])
            qc_flags[bad] |= BIT_NOISE
            counts["removed_noise"] = int(bad.sum())
            counts["unique_removed_noise"] = int((keep & bad).sum())
            keep &= ~bad

        rho_slice = _match_by_elevation(companions.get("RhoHV", []), elev)
        rho = _aligned_companion_field(slice_data, rho_slice)
        if rho_slice is not None and rho is None:
            skipped.append("RhoHV")
        if rho is not None:
            bad = valid & np.isfinite(rho) & (rho < th["clutter_rhohv_max"]) \
                & (dbz < th["clutter_dbz_max"])
            qc_flags[bad] |= BIT_CLUTTER
            counts["removed_clutter"] = int(bad.sum())
            counts["unique_removed_clutter"] = int((keep & bad).sum())
            keep &= ~bad

            # Severe-clutter tier: strong low-elevation echo with very low
            # correlation.  No 30 dBZ ceiling here (capped at 70 dBZ); the
            # ordinary clutter rule above leaves that whole band untouched.
            if elev <= th["severe_clutter_max_elevation_deg"]:
                bad = valid & np.isfinite(rho) \
                    & (rho < th["severe_clutter_rhohv_max"]) \
                    & (dbz < th["severe_clutter_dbz_max"])
                qc_flags[bad] |= BIT_SEVERE
                counts["removed_severe_clutter"] = int(bad.sum())
                counts["unique_removed_severe_clutter"] = int((keep & bad).sum())
                keep &= ~bad
            else:
                counts["removed_severe_clutter"] = 0
                counts["unique_removed_severe_clutter"] = 0

        # Compute beam heights and range centres ONCE per sweep and reuse
        # across bio cap, near-radar ring, sector-AP, and clutter-map rules.
        heights = _beam_height_km(slice_data, radar_alt_km)
        centres = _range_centers_km(slice_data)

        zdr_slice = _match_by_elevation(companions.get("ZDR", []), elev)
        zdr = _aligned_companion_field(slice_data, zdr_slice)
        if zdr_slice is not None and zdr is None:
            skipped.append("ZDR")
        if zdr is not None and rho is not None:
            bio_allowed = (heights[None, :] <= th["bio_max_height_km"]) \
                & (elev <= th["bio_max_elevation_deg"])
            bad = valid & bio_allowed & np.isfinite(zdr) & np.isfinite(rho) \
                & (zdr > th["bio_zdr_min"]) & (rho < th["bio_rhohv_max"]) \
                & (dbz < th["bio_dbz_max"])
            qc_flags[bad] |= BIT_BIO
            counts["removed_biological"] = int(bad.sum())
            counts["unique_removed_biological"] = int((keep & bad).sum())
            keep &= ~bad

        for field_name in skipped:
            report["companion_skipped"].append({
                "elevation": elev,
                "field": field_name,
            })

        # Fallback rules (Dec 2026) -- interim bridge until the static
        # clutter-frequency map exists.  Both run in polar space after the
        # companion-moment checks and before despeckle.  The ``removed_*``
        # counts follow the existing convention (matches on raw valid gates)
        # for backward compatibility with scripts/radar_stats.py; the paired
        # ``unique_removed_*`` counters count newly-masked gates in rule
        # order and sum to ``removed_total``.

        if th["near_radar_ring_enabled"] and rho is not None:
            # Near-radar ring: the severe tier stops at 2.5 deg, but the
            # audit showed 6,318 kept suspects with RhoHV < 0.60 above
            # 2.5 deg inside 0-10 km.  Extend the tier inside the low
            # cylinder (slant <= 10 km, beam height <= 2 km); below
            # 2.5 deg the ordinary severe tier already covers these gates.
            if elev > th["severe_clutter_max_elevation_deg"]:
                ring = (centres[None, :] <= th["near_radar_ring_range_km"]) \
                    & (heights[None, :] <= th["near_radar_ring_max_height_km"])
                bad = valid & ring & np.isfinite(rho) \
                    & (rho < th["severe_clutter_rhohv_max"]) \
                    & (dbz < th["severe_clutter_dbz_max"])
                qc_flags[bad] |= BIT_NEAR_RING
                counts["removed_near_radar_severe"] = int(bad.sum())
                counts["unique_removed_near_radar_severe"] = int((keep & bad).sum())
                keep &= ~bad
            else:
                counts["removed_near_radar_severe"] = 0
                counts["unique_removed_near_radar_severe"] = 0
        else:
            counts["removed_near_radar_severe"] = 0
            counts["unique_removed_near_radar_severe"] = 0

        if th["sector_ap_enabled"] and sector_triggered \
                and elev <= th["sector_ap_max_elevation_deg"]:
            # SE-sector rule: fires only on a low-SQI scan, only inside
            # the sector and below 4 km beam height, only on gates with
            # a polarimetric defect, and never where rain is verified
            # aloft.  Real marine rain (high RhoHV/SQI, vertical extent)
            # passes all three guards.
            az = np.asarray(slice_data.get("azimuth_centers"), dtype=float)
            if az.size == dbz.shape[0]:
                sector = (az >= th["sector_ap_azimuth_min_deg"]) \
                    & (az <= th["sector_ap_azimuth_max_deg"])
                geometry = sector[:, None] \
                    & (heights[None, :] <= th["sector_ap_max_height_km"])
                defect = np.zeros_like(valid)
                if sqi is not None:
                    defect |= np.isfinite(sqi) & (sqi < th["sector_ap_sqi_max"])
                if rho is not None:
                    defect |= np.isfinite(rho) & (rho < th["sector_ap_rhohv_max"])
                if sqi is None and rho is None:
                    counts["removed_sector_ap"] = 0
                    counts["unique_removed_sector_ap"] = 0
                else:
                    support = np.zeros_like(valid)
                    if aloft_support is not None:
                        support = _sample_support_on_target(
                            aloft_support, aloft_slice, slice_data)
                    bad = valid & geometry & defect \
                        & (dbz < th["sector_ap_dbz_max"]) & ~support
                    qc_flags[bad] |= BIT_SECTOR_AP
                    counts["removed_sector_ap"] = int(bad.sum())
                    counts["unique_removed_sector_ap"] = int((keep & bad).sum())
                    keep &= ~bad
            else:
                counts["removed_sector_ap"] = 0
                counts["unique_removed_sector_ap"] = 0
        else:
            counts["removed_sector_ap"] = 0
            counts["unique_removed_sector_ap"] = 0

        # Static clutter-frequency map rule (config-gated, P0.3).  Requires a
        # loaded, grid-aligned map AND a polarimetric defect (RhoHV < 0.88 or
        # SQI < 0.45) AND no verified aloft rain support.  Never fires on
        # geometry or clutter frequency alone.
        if clutter_maps_active and (sqi is not None or rho is not None):
            az = np.asarray(slice_data.get("azimuth_centers"), dtype=float)
            if az.size == dbz.shape[0] and verify_grid_alignment(clutter_maps, az, centres):
                freq_static, freq_duct = lookup_clutter_freq(
                    clutter_maps,
                    az[:, None],
                    centres[None, :],
                    elevation_deg=elev,
                )
                freq_hit = np.isfinite(freq_static) & (
                    freq_static >= th["clutter_freq_static_min"]
                )
                if sector_triggered:
                    freq_hit = freq_hit | (
                        np.isfinite(freq_duct) & (freq_duct >= th["clutter_freq_duct_min"])
                    )
                defect = np.zeros_like(valid)
                if sqi is not None:
                    defect |= np.isfinite(sqi) & (sqi < th["sector_ap_sqi_max"])
                if rho is not None:
                    defect |= np.isfinite(rho) & (rho < th["sector_ap_rhohv_max"])
                support = np.zeros_like(valid)
                if aloft_support is not None:
                    support = _sample_support_on_target(
                        aloft_support, aloft_slice, slice_data)
                bad = valid & freq_hit & defect & ~support
                qc_flags[bad] |= BIT_CLUTTER_MAP
                counts["removed_clutter_map"] = int(bad.sum())
                counts["unique_removed_clutter_map"] = int((keep & bad).sum())
                keep &= ~bad
            else:
                counts["removed_clutter_map"] = 0
                counts["unique_removed_clutter_map"] = 0
        else:
            counts["removed_clutter_map"] = 0
            counts["unique_removed_clutter_map"] = 0

        if th["despeckle"]:
            # Only erode weak echo.  A lone strong gate may still be a real
            # small cell, so despeckle must never remove a convective core.
            weak = keep & (dbz < th["despeckle_dbz_max"])
            neighbours = _neighbour_count(keep)
            isolated = weak & (neighbours < th["despeckle_min_neighbours"])
            qc_flags[isolated] |= BIT_SPECKLE
            counts["removed_speckle"] = int(isolated.sum())
            counts["unique_removed_speckle"] = int(isolated.sum())
            keep &= ~isolated

        removed = int((valid & ~keep).sum())
        counts["range_bands_km"] = _removed_by_range_band(
            valid, keep, slice_data["range_edges_km"])
        counts["kept_gates"] = int(keep.sum())
        counts["removed_total"] = removed
        report["removed_total"] += removed
        report["gates_total"] += int(valid.sum())
        report["sweeps"].append({
            "elevation": float(slice_data["elevation"]),
            **counts,
        })

        slice_data["field"] = np.ma.masked_where(~keep, np.ma.masked_invalid(dbz))
        slice_data["qc_flags"] = qc_flags

    report["removed_fraction"] = (
        report["removed_total"] / report["gates_total"] if report["gates_total"] else 0.0
    )
    return slice_data_list, report


def resample_qc_flags_to_grid(qc_slices, x_km, y_km):
    """Bitwise-OR nearest-neighbour resample of polar ``qc_flags`` onto (y, x).

    Used on demand by NetCDF export so Cartesian products can expose a
    CF-compatible ``qc_flags`` layer without slowing down image-only renders.
    """
    x_arr = np.asarray(x_km, dtype=float)
    y_arr = np.asarray(y_km, dtype=float)
    x_grid, y_grid = np.meshgrid(x_arr, y_arr)
    ground_range_km = np.hypot(x_grid, y_grid)
    azimuth_deg = (np.degrees(np.arctan2(x_grid, y_grid)) + 360.0) % 360.0
    out = np.zeros(ground_range_km.shape, dtype=np.uint16)
    for item in qc_slices or ():
        flags = item.get("qc_flags")
        if flags is None:
            continue
        flags_arr = np.asarray(flags, dtype=np.uint16)
        if flags_arr.ndim != 2 or not np.any(flags_arr):
            continue
        az = np.mod(np.asarray(item["azimuth_centers"], dtype=float), 360.0)
        edges = np.asarray(item["range_edges_km"], dtype=float)
        if az.size != flags_arr.shape[0] or edges.size != flags_arr.shape[1] + 1:
            continue
        order = np.argsort(az, kind="stable")
        sorted_az = az[order]
        ext_az = np.concatenate(([sorted_az[-1] - 360.0], sorted_az, [sorted_az[0] + 360.0]))
        ext_idx = np.concatenate(([order[-1]], order, [order[0]]))
        pos = np.searchsorted(ext_az, azimuth_deg)
        pos = np.clip(pos, 1, ext_az.size - 1)
        left_d = azimuth_deg - ext_az[pos - 1]
        right_d = ext_az[pos] - azimuth_deg
        row = np.where(left_d <= right_d, ext_idx[pos - 1], ext_idx[pos])
        cos_el = np.cos(np.deg2rad(float(item["elevation"])))
        if cos_el <= 0.0:
            continue
        slant_range_km = ground_range_km / cos_el
        col = np.searchsorted(edges, slant_range_km, side="right") - 1
        in_bounds = (col >= 0) & (col < flags_arr.shape[1])
        if np.any(in_bounds):
            out[in_bounds] |= flags_arr[row[in_bounds], col[in_bounds]]
    return out
