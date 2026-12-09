from datetime import datetime, timedelta, timezone
import math

from radar_products.config import DATA_FILE
from radar_products.netcdf_reader import get_attr

# Candidate netCDF4 group paths probed by extract_calibration_metadata(), in
# priority order (most slice-specific first, falling back to scan/sensor/root).
CALIBRATION_GROUP_PATHS = (
    ("scan", "slice_0"),
    ("scan", "pargroup"),
    ("scan",),
    ("sensorinfo",),
    (),
)

# Candidate header attribute names probed for radar calibration constants and
# receiver noise power in Leonardo Rainbow .vol.nc4 conversions.
# Un-suffixed attributes (rspradconst / radconst / noisepowerdbz / noisepower)
# map ONLY to the H channel; V is populated ONLY from an explicit V attribute
# or an attribute explicitly documented as common (*_common).
# VERIFIED ON REAL HEADERS (host, 7-8 Dec 2026, scan/slice_0): the Rainbow
# conversion actually stores rspdphradconst (H) / rspdpvradconst (V) and
# noise_power_dbz (H) / noise_power_dbz_dpv (V) — these are probed FIRST.
# Measured slice_0 (0.5 deg): rspradconst 70.901 / 70.859 (H/V), noise
# -44.87 / -44.54 dBZ (H/V) on 8 Dec 07:40; rspradconst is stable across
# 7-8 Dec but VARIES BY SLICE (slice_5/4.6 deg: 71.855/71.813), while noise
# drifts slightly scan to scan — the helper reads slice_0 (0.5 deg) as the
# daily-trend reference and the caller must not compare values across slices.
CALIBRATION_ATTR_CANDIDATES = {
    "rspradconst_h": (
        "rspdphradconst",
        "rspradconsth",
        "rspradconst_h",
        "radconsth",
        "radconst_h",
        "gdrxradconsth",
        "rspradconst",
        "radconst",
    ),
    "rspradconst_v": (
        "rspdpvradconst",
        "rspradconstv",
        "rspradconst_v",
        "radconstv",
        "radconst_v",
        "gdrxradconstv",
    ),
    "rspradconst_common": (
        "rspradconst_common",
        "radconst_common",
    ),
    "noise_h": (
        "noise_power_dbz",
        "noisepowerdbzh",
        "noisepowerh",
        "gdrxnoisepowerh",
        "rspnoiseh",
        "noisedbzh",
        "noise_power_h",
        "noise_h",
        "noisepowerdbz",
        "noisepower",
    ),
    "noise_v": (
        "noise_power_dbz_dpv",
        "noisepowerdbzv",
        "noisepowerv",
        "gdrxnoisepowerv",
        "rspnoisev",
        "noisedbzv",
        "noise_power_v",
        "noise_v",
    ),
    "noise_common": (
        "noisepower_common",
        "noise_common",
    ),
}


def _resolve_nc_group(nc, group_path):
    node = nc
    for part in group_path:
        groups = getattr(node, "groups", None)
        if groups is None or part not in groups:
            return None
        node = groups[part]
    return node


def _parse_optional_float(raw):
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _probe_calibration_attr(groups, attr_names):
    for group in groups:
        for attr_name in attr_names:
            try:
                raw = get_attr(group, attr_name, None)
            except Exception:
                continue
            value = _parse_optional_float(raw)
            if value is not None:
                return value
    return None


def extract_calibration_metadata(nc):
    """Extract radar calibration constants and noise power from an open Dataset.

    Probes candidate header locations in priority order (``CALIBRATION_GROUP_PATHS``):
    ``scan/slice_0``, ``scan/pargroup``, ``scan``, ``sensorinfo``, and root ``nc``.

    Attribute names probed (``CALIBRATION_ATTR_CANDIDATES``) via
    ``netcdf_reader.get_attr``:
    - ``rspradconst_h``: ``rspdphradconst``, ``rspradconsth``, ``rspradconst_h``,
      ``radconsth``, ``radconst_h``, ``gdrxradconsth``, ``rspradconst``,
      ``radconst``.
    - ``rspradconst_v``: ``rspdpvradconst``, ``rspradconstv``, ``rspradconst_v``,
      ``radconstv``, ``radconst_v``, ``gdrxradconstv``.
    - ``rspradconst_common``: ``rspradconst_common``, ``radconst_common``.
    - ``noise_h``: ``noise_power_dbz``, ``noisepowerdbzh``, ``noisepowerh``,
      ``gdrxnoisepowerh``, ``rspnoiseh``, ``noisedbzh``, ``noise_power_h``,
      ``noise_h``, ``noisepowerdbz``, ``noisepower``.
    - ``noise_v``: ``noise_power_dbz_dpv``, ``noisepowerdbzv``, ``noisepowerv``,
      ``gdrxnoisepowerv``, ``rspnoisev``, ``noisedbzv``, ``noise_power_v``,
      ``noise_v``.
    - ``noise_common``: ``noisepower_common``, ``noise_common``.

    Values come from ``scan/slice_0`` (0.5 deg) first: on real headers the
    radar constant varies by slice (70.901 at 0.5 deg vs 71.855 at 4.6 deg)
    while noise drifts slightly scan to scan, so slice_0 is the daily-trend
    reference — never compare these values across slices.

    Returns ``{"rspradconst_h", "rspradconst_v", "noise_h", "noise_v"}`` where
    each value is a finite ``float`` or ``None``. Never raises on missing groups
    or attributes. Never invents a V-channel value from H: an un-suffixed
    attribute populates H only, and both channels share a single value ONLY when
    an explicit ``*_common`` header attribute is present.
    """
    groups = []
    if nc is not None:
        for group_path in CALIBRATION_GROUP_PATHS:
            try:
                group = _resolve_nc_group(nc, group_path)
            except Exception:
                group = None
            if group is not None:
                groups.append(group)

    rspradconst_h = _probe_calibration_attr(
        groups, CALIBRATION_ATTR_CANDIDATES["rspradconst_h"]
    )
    rspradconst_v = _probe_calibration_attr(
        groups, CALIBRATION_ATTR_CANDIDATES["rspradconst_v"]
    )
    common_radconst = _probe_calibration_attr(
        groups, CALIBRATION_ATTR_CANDIDATES["rspradconst_common"]
    )
    if common_radconst is not None:
        if rspradconst_h is None:
            rspradconst_h = common_radconst
        if rspradconst_v is None:
            rspradconst_v = common_radconst

    noise_h = _probe_calibration_attr(groups, CALIBRATION_ATTR_CANDIDATES["noise_h"])
    noise_v = _probe_calibration_attr(groups, CALIBRATION_ATTR_CANDIDATES["noise_v"])
    common_noise = _probe_calibration_attr(
        groups, CALIBRATION_ATTR_CANDIDATES["noise_common"]
    )
    if common_noise is not None:
        if noise_h is None:
            noise_h = common_noise
        if noise_v is None:
            noise_v = common_noise

    return {
        "rspradconst_h": rspradconst_h,
        "rspradconst_v": rspradconst_v,
        "noise_h": noise_h,
        "noise_v": noise_v,
    }


def _propagation_metadata_nc(nc):
    """Nyquist velocity, pulse width and transmit frequency (audit F-20).

    Same values as ``rainbow_reader._propagation_metadata`` but read
    from the .vol.nc4 groups (scan/slice_0/dynv, dynpw,
    gdrxtransmitfreq). The .vol -> .vol.nc4 conversion preserves these
    header values (verified 13 Nov 2026 on the 00:00 UTC scan).
    """
    nyquist = "n/a"
    pulse_freq = "n/a"
    try:
        slice0 = nc.groups["scan"].groups["slice_0"]
        dynv = slice0.groups.get("dynv")
        if dynv is not None:
            vmax = get_attr(dynv, "max", "")
            if vmax:
                nyquist = f"±{float(vmax):g} m/s"
        parts = []
        pulse = get_attr(slice0, "dynpw", "")
        freq = get_attr(slice0, "gdrxtransmitfreq", "")
        if pulse:
            parts.append(f"{float(pulse):g} µs")
        if freq:
            parts.append(f"{float(freq):g} MHz")
        if parts:
            pulse_freq = " · ".join(parts)
    except Exception:
        pass
    return nyquist, pulse_freq


def get_product_metadata(nc, source_file=None):
    scan = nc.groups["scan"]
    pargroup = scan.groups["pargroup"]
    high_prf = get_attr(pargroup, "highprf", "")
    low_prf = get_attr(pargroup, "lowprf", "")
    prf = format_prf(high_prf, low_prf)
    posangles = parse_float_list(get_attr(pargroup, "posanglelist", ""))
    data_types = get_attr(
        pargroup, "datatypes", get_attr(pargroup, "masterdatatypes", "")
    )

    return {
        "source_file": source_file or DATA_FILE.name,
        "scan_name": get_attr(scan, "name", get_attr(nc, "type", "unknown")),
        "scan_strategy": get_attr(pargroup, "scanstrategy", "n/a"),
        "clutter_filter": get_clutter_filter_label(pargroup),
        "time_sampling": get_attr(pargroup, "timesamp", "n/a"),
        "prf": prf,
        "source_range": f"{to_float_text(get_attr(pargroup, 'stoprange', 'n/a'))} km",
        "range_step": f"{to_float_text(get_attr(pargroup, 'rangestep', 'n/a'))} km/bin",
        "data_types": data_types,
        "elevation_range": format_elevation_range(posangles),
        "nyquist": _propagation_metadata_nc(nc)[0],
        "pulse_freq": _propagation_metadata_nc(nc)[1],
    }


def get_clutter_filter_label(pargroup):
    candidates = [
        ("GIP", "cf_gip"),
        ("GIP mode", "cf_gip_mode_const"),
        ("Clutter flag", "gdrx_clutter_flag_filter"),
        ("Clutter map", "gdrx_cluttermap"),
        ("FFT filter", "fftfilter"),
    ]
    enabled = []
    fallback = []
    for label, attr_name in candidates:
        value = get_attr(pargroup, attr_name, "")
        if not value:
            continue
        fallback.append(f"{label} {value}")
        if value.lower() not in {"off", "none", "false", "0"}:
            enabled.append(f"{label} {value}")

    if enabled:
        return ", ".join(enabled)
    if fallback:
        return ", ".join(fallback)
    return "n/a"


def format_prf(high_prf, low_prf):
    high = to_float_text(high_prf)
    low = to_float_text(low_prf)
    if high != "n/a" and low != "n/a":
        return f"{high} Hz / {low} Hz"
    if high != "n/a":
        return f"{high} Hz"
    if low != "n/a":
        return f"{low} Hz"
    return "n/a"


def parse_float_list(value):
    values = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        try:
            values.append(float(item))
        except ValueError:
            pass
    return values


def format_elevation_range(values):
    if not values:
        return "n/a"
    return f"{min(values):g}-{max(values):g} deg ({len(values)})"


def to_float_text(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "n/a" if value in {"", None} else str(value)
    return f"{number:g}"


def format_scan_time_for_panel(time_label):
    parts = time_label.replace(" UTC", "").split()
    if len(parts) < 2:
        return time_label

    date = parts[0]
    start_time = parts[1].split("-", 1)[0]
    year, month, day = date.split("-")
    utc_start = datetime.strptime(f"{date} {start_time.rstrip(chr(90))}", "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
    local_start = utc_start.astimezone(timezone(timedelta(hours=7)))
    return f'{utc_start.strftime("%H:%M")} UTC / {local_start.strftime("%H:%M")} WIB\n{day}-{month}-{year}'
