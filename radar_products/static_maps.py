"""Pure-numpy loader and lookup helpers for static polar radar maps.

Supports two offline-built ``.npz`` map artifacts on the polar sweep grid:

1. Two-layer clutter-frequency maps (``clutter_freq_static`` from clear-air
   scans, ``clutter_freq_duct`` from evening ducting scans), used by the
   config-gated clutter-map rule in ``radar_products.qc``.
2. DEM-derived beam-blockage maps (``beam_blockage`` in ``[0, 1]`` plus
   ``covered`` / ``partial`` / ``coverage_fraction`` metadata), used for
   plotting overlays ONLY (never as a geometry-only QC gate).

Design constraints:
- Pure numpy + stdlib only (no plotting imports, no I/O beyond ``np.load``).
- Missing files, ``None`` paths, or files flagged ``empty=True`` return
  ``None`` so callers stay cleanly inactive without crashing.
- Grid alignment is explicitly verified against sweep ``azimuth_centers_deg``
  and ``range_centers_km``; mismatched grids emit a warning and are rejected
  (never silently interpolated).
- Uncovered DEM blockage cells (``~covered``) are always forced to ``NaN``
  (no-data) so a partial map can never masquerade as zero blockage.
"""

from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np


_ELEVATION_MATCH_TOL_DEG = 0.06


def _scalar_bool(npz, key: str, default: bool = False) -> bool:
    if key not in npz:
        return default
    return bool(np.asarray(npz[key]).item())


def _scalar_int(npz, key: str, default: int = 0) -> int:
    if key not in npz:
        return default
    return int(np.asarray(npz[key]).item())


def _scalar_float(npz, key: str, default: float | None = None) -> float | None:
    if key not in npz:
        return default
    val = float(np.asarray(npz[key]).item())
    return val


def is_active(maps) -> bool:
    """Return True iff ``maps`` is a loaded, non-empty static map bundle."""
    if not isinstance(maps, dict):
        return False
    if maps.get("empty", True):
        return False
    has_clutter = (
        maps.get("clutter_freq_static") is not None
        or maps.get("clutter_freq_duct") is not None
    )
    has_blockage = maps.get("beam_blockage") is not None
    if has_blockage:
        arr = np.asarray(maps["beam_blockage"], dtype=float)
        if arr.size > 0 and np.isfinite(arr).any():
            return True
    if has_clutter and int(maps.get("n_scans", 0)) > 0:
        return True
    return False


def has_clutter_maps(maps) -> bool:
    """Return True iff ``maps`` contains active clutter-frequency arrays."""
    if not is_active(maps):
        return False
    if int(maps.get("n_scans", 0)) <= 0:
        return False
    return (
        maps.get("clutter_freq_static") is not None
        or maps.get("clutter_freq_duct") is not None
    )


def verify_grid_alignment(
    maps,
    azimuth_centers_deg,
    range_centers_km,
    az_tol_deg: float = 0.5,
    range_tol_km: float = 0.1,
) -> bool:
    """Verify that a static map's polar grid matches sweep geometry.

    Returns ``True`` if both azimuth and range centre vectors have identical
    lengths and agree within ``az_tol_deg`` (circular) and ``range_tol_km``.
    On any mismatch, emits a ``UserWarning`` and returns ``False`` -- never
    silently interpolates a mismatched grid.
    """
    if not isinstance(maps, dict) or maps.get("empty", True):
        return False

    map_az = np.asarray(maps.get("azimuth_centers_deg", []), dtype=float)
    map_rng = np.asarray(maps.get("range_centers_km", []), dtype=float)
    sweep_az = np.asarray(azimuth_centers_deg, dtype=float)
    sweep_rng = np.asarray(range_centers_km, dtype=float)

    if map_az.ndim != 1 or sweep_az.ndim != 1 or map_az.shape != sweep_az.shape:
        warnings.warn(
            f"Static map azimuth grid shape mismatch: map={map_az.shape} vs sweep={sweep_az.shape}; "
            "ignoring static map.",
            UserWarning,
            stacklevel=2,
        )
        return False

    if map_rng.ndim != 1 or sweep_rng.ndim != 1 or map_rng.shape != sweep_rng.shape:
        warnings.warn(
            f"Static map range grid shape mismatch: map={map_rng.shape} vs sweep={sweep_rng.shape}; "
            "ignoring static map.",
            UserWarning,
            stacklevel=2,
        )
        return False

    az_diff = np.abs((sweep_az - map_az + 180.0) % 360.0 - 180.0)
    if not np.all(np.isfinite(az_diff)) or float(np.max(az_diff)) > az_tol_deg:
        max_err = float(np.nanmax(az_diff)) if az_diff.size else float("nan")
        warnings.warn(
            f"Static map azimuth centres misaligned (max diff {max_err:.3f} deg > {az_tol_deg} deg); "
            "ignoring static map.",
            UserWarning,
            stacklevel=2,
        )
        return False

    rng_diff = np.abs(sweep_rng - map_rng)
    if not np.all(np.isfinite(rng_diff)) or float(np.max(rng_diff)) > range_tol_km:
        max_err = float(np.nanmax(rng_diff)) if rng_diff.size else float("nan")
        warnings.warn(
            f"Static map range centres misaligned (max diff {max_err:.3f} km > {range_tol_km} km); "
            "ignoring static map.",
            UserWarning,
            stacklevel=2,
        )
        return False

    return True


def _validate_array_shape(name: str, arr: np.ndarray, n_az: int, n_rng: int, elevations_deg) -> bool:
    if arr.ndim == 2:
        if arr.shape != (n_az, n_rng):
            warnings.warn(
                f"Static map array {name!r} shape {arr.shape} does not match "
                f"(azimuth={n_az}, range={n_rng}); ignoring static map.",
                UserWarning,
                stacklevel=3,
            )
            return False
        return True
    if arr.ndim == 3:
        if elevations_deg is None or elevations_deg.ndim != 1:
            warnings.warn(
                f"Static map 3D array {name!r} is missing 1D elevations_deg; ignoring static map.",
                UserWarning,
                stacklevel=3,
            )
            return False
        expected = (elevations_deg.size, n_az, n_rng)
        if arr.shape != expected:
            warnings.warn(
                f"Static map array {name!r} shape {arr.shape} does not match "
                f"(elev={expected[0]}, azimuth={n_az}, range={n_rng}); ignoring static map.",
                UserWarning,
                stacklevel=3,
            )
            return False
        return True
    warnings.warn(
        f"Static map array {name!r} has unsupported ndim={arr.ndim}; ignoring static map.",
        UserWarning,
        stacklevel=3,
    )
    return False


def load_static_maps(
    path,
    azimuth_centers_deg=None,
    range_centers_km=None,
    az_tol_deg: float = 0.5,
    range_tol_km: float = 0.1,
) -> dict | None:
    """Load static clutter-frequency and/or beam-blockage maps from an ``.npz``.

    Returns ``None`` if ``path`` is ``None`` / missing / flagged ``empty=True``
    / contains no active data, or if grid verification fails.

    If ``azimuth_centers_deg`` and ``range_centers_km`` are supplied, grid
    alignment is verified immediately and a mismatch warns and returns ``None``.
    """
    if path is None or str(path).strip() == "":
        return None
    file_path = Path(path)
    if not file_path.exists():
        return None

    try:
        with np.load(file_path, allow_pickle=False) as npz:
            empty = _scalar_bool(npz, "empty", default=False)
            if empty:
                return None

            if "azimuth_centers_deg" not in npz or "range_centers_km" not in npz:
                warnings.warn(
                    f"Static map {file_path} missing azimuth_centers_deg or range_centers_km; ignoring.",
                    UserWarning,
                    stacklevel=2,
                )
                return None

            az = np.asarray(npz["azimuth_centers_deg"], dtype=float)
            rng = np.asarray(npz["range_centers_km"], dtype=float)
            if az.ndim != 1 or rng.ndim != 1 or az.size == 0 or rng.size == 0:
                warnings.warn(
                    f"Static map {file_path} has invalid grid vectors; ignoring.",
                    UserWarning,
                    stacklevel=2,
                )
                return None

            elevs = (
                np.asarray(npz["elevations_deg"], dtype=float)
                if "elevations_deg" in npz
                else None
            )
            n_scans = _scalar_int(npz, "n_scans", default=0)
            n_scans_static = _scalar_int(npz, "n_scans_static", default=n_scans)
            n_scans_duct = _scalar_int(npz, "n_scans_duct", default=0)

            clutter_static = (
                np.asarray(npz["clutter_freq_static"], dtype=float)
                if "clutter_freq_static" in npz
                else None
            )
            clutter_duct = (
                np.asarray(npz["clutter_freq_duct"], dtype=float)
                if "clutter_freq_duct" in npz
                else None
            )
            beam_blockage = (
                np.asarray(npz["beam_blockage"], dtype=float)
                if "beam_blockage" in npz
                else None
            )
            covered = (
                np.asarray(npz["covered"], dtype=bool)
                if "covered" in npz
                else None
            )
            partial = _scalar_bool(npz, "partial", default=False)
            coverage_fraction = _scalar_float(npz, "coverage_fraction", default=None)
            radar_site_covered = (
                _scalar_bool(npz, "radar_site_covered", default=False)
                if "radar_site_covered" in npz
                else None
            )
            cov_nk = _scalar_float(npz, "coverage_nusa_kambangan_fraction", default=None)
            cov_west = _scalar_float(npz, "coverage_west_terrain_fraction", default=None)
            cov_radials = _scalar_float(npz, "coverage_full_radials_fraction", default=None)
    except Exception as exc:
        warnings.warn(
            f"Failed to load static map {file_path}: {exc}; ignoring.",
            UserWarning,
            stacklevel=2,
        )
        return None

    for name, arr in (
        ("clutter_freq_static", clutter_static),
        ("clutter_freq_duct", clutter_duct),
        ("beam_blockage", beam_blockage),
    ):
        if arr is not None and not _validate_array_shape(name, arr, az.size, rng.size, elevs):
            return None

    if covered is not None:
        if covered.shape != (az.size, rng.size):
            warnings.warn(
                f"Static map 'covered' shape {covered.shape} does not match "
                f"({az.size}, {rng.size}); ignoring static map.",
                UserWarning,
                stacklevel=2,
            )
            return None
        if beam_blockage is not None:
            beam_blockage = beam_blockage.copy()
            if beam_blockage.ndim == 2:
                beam_blockage[~covered] = np.nan
            else:
                beam_blockage[:, ~covered] = np.nan

    maps = {
        "path": str(file_path),
        "clutter_freq_static": clutter_static,
        "clutter_freq_duct": clutter_duct,
        "beam_blockage": beam_blockage,
        "azimuth_centers_deg": az,
        "range_centers_km": rng,
        "elevations_deg": elevs,
        "n_scans": n_scans,
        "n_scans_static": n_scans_static,
        "n_scans_duct": n_scans_duct,
        "empty": False,
        "partial": partial,
        "coverage_fraction": coverage_fraction,
        "covered": covered,
        "radar_site_covered": radar_site_covered,
        "coverage_nusa_kambangan_fraction": cov_nk,
        "coverage_west_terrain_fraction": cov_west,
        "coverage_full_radials_fraction": cov_radials,
    }

    if not is_active(maps):
        return None

    if azimuth_centers_deg is not None or range_centers_km is not None:
        if azimuth_centers_deg is None or range_centers_km is None:
            warnings.warn(
                "Both azimuth_centers_deg and range_centers_km must be provided for grid verification.",
                UserWarning,
                stacklevel=2,
            )
            return None
        if not verify_grid_alignment(
            maps,
            azimuth_centers_deg,
            range_centers_km,
            az_tol_deg=az_tol_deg,
            range_tol_km=range_tol_km,
        ):
            return None

    return maps


def _nearest_azimuth_indices(map_az: np.ndarray, target_az: np.ndarray) -> np.ndarray:
    """Circular nearest-bin index lookup along azimuth (no smoothing)."""
    az_mod = np.mod(map_az, 360.0)
    order = np.argsort(az_mod, kind="stable")
    sorted_az = az_mod[order]
    ext_az = np.concatenate(([sorted_az[-1] - 360.0], sorted_az, [sorted_az[0] + 360.0]))
    ext_idx = np.concatenate(([order[-1]], order, [order[0]]))
    q = np.mod(target_az, 360.0)
    pos = np.searchsorted(ext_az, q)
    pos = np.clip(pos, 1, ext_az.size - 1)
    left_d = q - ext_az[pos - 1]
    right_d = ext_az[pos] - q
    return np.where(left_d <= right_d, ext_idx[pos - 1], ext_idx[pos])


def _nearest_range_indices(map_rng: np.ndarray, target_rng: np.ndarray) -> np.ndarray:
    """Linear nearest-bin index lookup along range (no smoothing)."""
    order = np.argsort(map_rng, kind="stable")
    sorted_rng = map_rng[order]
    if sorted_rng.size == 1:
        return np.full(target_rng.shape, order[0], dtype=int)
    pos = np.searchsorted(sorted_rng, target_rng)
    pos = np.clip(pos, 1, sorted_rng.size - 1)
    left_d = np.abs(target_rng - sorted_rng[pos - 1])
    right_d = np.abs(sorted_rng[pos] - target_rng)
    return np.where(left_d <= right_d, order[pos - 1], order[pos])


def _select_elevation_slice(arr: np.ndarray | None, elevs: np.ndarray | None, elevation_deg):
    if arr is None:
        return None
    if arr.ndim == 2:
        if elevs is not None and elevs.size == 1 and elevation_deg is not None:
            if abs(float(elevs[0]) - float(elevation_deg)) > _ELEVATION_MATCH_TOL_DEG:
                return None
        return arr
    # 3D: (n_elev, n_az, n_rng)
    if elevs is None or elevs.size != arr.shape[0]:
        return None
    if elevation_deg is None:
        return arr[0]
    diffs = np.abs(elevs - float(elevation_deg))
    best = int(np.argmin(diffs))
    if float(diffs[best]) > _ELEVATION_MATCH_TOL_DEG:
        return None
    return arr[best]


def lookup_clutter_freq(maps, azimuth_deg, range_km, elevation_deg=None):
    """Nearest-bin lookup of ``(freq_static, freq_duct)`` with NO smoothing.

    Parameters
    ----------
    maps : dict or None
        Loaded map dict returned by :func:`load_static_maps`.
    azimuth_deg, range_km : float or ndarray
        Query coordinates (broadcast together if arrays).
    elevation_deg : float or None, optional
        Sweep elevation angle (deg) used when the stored maps are 3D
        ``(n_elev, n_az, n_rng)`` or single-elevation tagged.

    Returns
    -------
    tuple
        ``(freq_static, freq_duct)`` as Python ``float`` when both inputs are
        scalars, or ``np.ndarray`` of the broadcast shape otherwise.
    """
    scalar_query = np.ndim(azimuth_deg) == 0 and np.ndim(range_km) == 0
    az_arr, rng_arr = np.broadcast_arrays(
        np.asarray(azimuth_deg, dtype=float),
        np.asarray(range_km, dtype=float),
    )

    if not has_clutter_maps(maps):
        if scalar_query:
            return 0.0, 0.0
        zeros = np.zeros(az_arr.shape, dtype=float)
        return zeros, zeros.copy()

    map_az = maps["azimuth_centers_deg"]
    map_rng = maps["range_centers_km"]
    elevs = maps.get("elevations_deg")

    az_idx = _nearest_azimuth_indices(map_az, az_arr)
    rng_idx = _nearest_range_indices(map_rng, rng_arr)

    static_2d = _select_elevation_slice(maps.get("clutter_freq_static"), elevs, elevation_deg)
    duct_2d = _select_elevation_slice(maps.get("clutter_freq_duct"), elevs, elevation_deg)

    freq_static = (
        static_2d[az_idx, rng_idx]
        if static_2d is not None
        else np.zeros(az_arr.shape, dtype=float)
    )
    freq_duct = (
        duct_2d[az_idx, rng_idx]
        if duct_2d is not None
        else np.zeros(az_arr.shape, dtype=float)
    )

    if scalar_query:
        return float(freq_static.item()), float(freq_duct.item())
    return np.asarray(freq_static, dtype=float), np.asarray(freq_duct, dtype=float)
