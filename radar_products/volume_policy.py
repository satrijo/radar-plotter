import os
from pathlib import Path
from radar_products.source import load_radar_file
PARTIAL_VOLUME_POLICY = os.getenv("PARTIAL_VOLUME_POLICY", "skip").strip().lower()
MIN_VOLUME_SWEEPS = max(1, int(os.getenv("MIN_VOLUME_SWEEPS", "3")))
VOLUME_SUFFIXES = (".vol", ".nc", ".nc4")
def is_volume_input(path):
    return str(path).lower().endswith(VOLUME_SUFFIXES)
def is_partial_sweep_count(sweep_count):
    return sweep_count < MIN_VOLUME_SWEEPS
def inspect_volume_light(path):
    """Count sweeps without loading the arrays (NetCDF-4 only, audit F-19).

    The old full-load preflight read the whole volume just to count
    sweeps, then ``main.py`` loaded it again. Reading only the group
    attributes is enough for the partial-volume decision.
    """
    from netCDF4 import Dataset
    with Dataset(str(path)) as nc:
        scan = nc.groups["scan"]
        elevations = []
        for name, group in scan.groups.items():
            if name.startswith("slice_"):
                try:
                    elevations.append(float(group.getncattr("posangle")))
                except Exception:
                    continue
    return {"sweep_count": len(elevations), "elevations": elevations, "partial": is_partial_sweep_count(len(elevations))}
def inspect_volume(path):
    data = load_radar_file(Path(path))
    elevations = [float(item["elevation"]) for item in data.get("slices", [])]
    return {"sweep_count": len(elevations), "elevations": elevations, "partial": is_partial_sweep_count(len(elevations))}
def should_skip_partial(path):
    if PARTIAL_VOLUME_POLICY != "skip" or not is_volume_input(path):
        return None
    # Light preflight for NetCDF volumes; fall back to the full load for
    # .vol files and anything the light path cannot read (audit F-19).
    if str(path).endswith((".nc4", ".nc")):
        try:
            return inspect_volume_light(path)
        except Exception:
            pass
    return inspect_volume(path)
