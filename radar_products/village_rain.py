"""Rain observed per kelurahan from a CAPPI 1.5 km grid.

Takes the plotter's own QC'd CAPPI product (the surface-rain proxy) together
with its geometric observability masks (``hole_mask``, ``broken_bracket_mask``,
``coverage_flag``) and scores every kelurahan polygon in the domain shapefile.

Method summary (v2):
- Observability is geometric per PROBE.md:
  ``observable_mask = ~(hole_mask | broken_bracket_mask)``.
  Clear-air cells carry flag 255 (NONE) and NaN field, so clear-air villages
  remain in the observable denominator with ``coverage = 0.0``. A village
  returns ``None`` only when ``n_obs == 0``.
- Candidate selection uses a coarse 0.25 km grid (``COARSE_FACTOR_DEFAULT = 5``);
  counts and reflectivity averages are evaluated at the native 0.05 km fine
  grid (``0.0025 km^2`` per cell) only for candidate blocks overlapping the
  polygon. Tiny sub-0.25 km polygons with no coarse centre inside fall back to
  the single fine cell nearest the polygon centroid.
- Raining gate at ``>= 20 dBZ`` (detection threshold recalibrated
  13 Dec 2026: ROC-optimal rain thresholds in the Bima validation,
  Primadi et al. 2026, are 0.05-0.72 mm/h, far below the old 23 dBZ
  = 1 mm/h Marshall-Palmer gate that missed light rain, e.g.
  Bancarkembar 13 Dec 2026 16:20 WIB core 22.8 dBZ):
  ``rain_area_km2 >= 0.25`` OR (``n_obs <= 400`` and
  ``coverage >= 0.25``) OR (``core_dbz >= 40`` and ``rain_area_km2 >= 0.25``),
  and always ``core_dbz >= rain_dbz`` so a displayed category can never
  contradict the 20/32/36/40 tier scale.
- Category metric ``core_dbz`` is the maximum over 0.5 km (10x10 fine-cell)
  blocks inside the village of the block linear-Z mean (NaN observable cells
  treated as Z = 0; blocks with zero observable cells excluded). Categories on
  ``core_dbz`` follow Rosenfeld Tropical Z = 250 R^1.2 BMKG hourly-equivalent
  tiers (recalibrated 13 Dec 2026; Marshall-Palmer underestimates tropical
  convective rain, Fadhillah et al. 2026 Jakarta mean error -9.8 mm/h):
  20 / 32 / 36 / 40 dBZ -> ringan / sedang / lebat / sangat lebat.
"""

from collections import defaultdict
import math

import numpy as np

# Detection gate 20 dBZ (~0.5 mm/h Rosenfeld Tropical). The old 23 dBZ
# (1 mm/h Marshall-Palmer) gate missed observed light rain; Bima ROC
# optima are 0.05-0.72 mm/h (Primadi et al. 2026). Area gate unchanged.
RAIN_DBZ_DEFAULT = 20.0
# Candidate-selection coarse grid: 5 * 0.05 km = 0.25 km (fine counts stay exact).
COARSE_FACTOR_DEFAULT = 5
# 0.5 km block size for core_dbz: 10 * 0.05 km = 0.5 km (per v2 spec).
CORE_BLOCK_FACTOR = 10
# A 0.5 km block counts toward core_dbz only when it holds a real raining
# cluster: at least 10 observable cells AND at least 5 raining cells
# (>= rain_dbz). A single hot pixel in a thin polygon-edge strip (1 raining
# cell among 10 observable) must not set the core, and neither must a 1-5
# cell sliver. But a fragmented village (Kamal, 10 Dec 2026 10:00 UTC scan)
# has 86% blind cells, so its real raining blocks hold only 12-24 observable
# cells with 8-18 raining each -- an observable-only floor of 25 excluded
# all of them and dropped a village with 45 raining cells at 41% coverage.
# If no block qualifies (tiny villages), fall back to all blocks.
CORE_BLOCK_MIN_OBS_CELLS = 10
CORE_BLOCK_MIN_RAIN_CELLS = 5
# Strong-core OR-clause: a >= 40 dBZ (BMKG sangat lebat, Rosenfeld) core
# over >= 0.25 km2
# (100 fine cells = one full 0.5 km block) also counts as raining, so a real
# convective core straddling a desa boundary does not vanish from the report.
STRONG_CORE_DBZ = 40.0
STRONG_CORE_MIN_AREA_KM2 = 0.25
# Native CAPPI pixel area: 0.05 km x 0.05 km = 0.0025 km^2 (per PROBE.md).
FINE_CELL_AREA_KM2 = 0.0025
# Raining area/coverage gate: >= 0.25 km^2 (100 fine cells = one 0.5 km
# core block), or >= 25% coverage for small villages <= 400 observable
# fine cells (<= 1.0 km^2). Loosened from 0.5 km^2 on 13 Dec 2026:
# villages are small (Bancarkembar observable area 1.33 km^2), so the old
# gate demanded ~40% of the village under rain before counting it.
RAIN_MIN_AREA_KM2 = 0.25
SMALL_VILLAGE_MAX_OBS_CELLS = 400
SMALL_VILLAGE_MIN_COVERAGE = 0.25

# SE AP/RFI sector azimuth bounds in degrees [0, 360) (per METHOD.md).
SE_SECTOR_AZ_MIN = 75.0
SE_SECTOR_AZ_MAX = 175.0

# CAPPI coverage_flag values denoting beam fallback (per cappi.py):
# 1 = COVERAGE_FLAG_FALLBACK_BELOW, 4 = COVERAGE_FLAG_FALLBACK_ABOVE_PCAPPI.
FALLBACK_COVERAGE_FLAGS = (1, 4)

# Reflectivity tiers calibrated to BMKG hourly equivalents (5 / 10 / 20 mm/h)
# under Rosenfeld Tropical Z = 250 R^1.2 (32.4 / 36.0 / 39.6 dBZ -> spec
# tiers 32 / 36 / 40); ringan starts at the 20 dBZ detection gate.
# Recalibrated 13 Dec 2026 from Marshall-Palmer 23/34/39/44.
CATEGORIES = (
    (40.0, "sangat lebat"),
    (36.0, "lebat"),
    (32.0, "sedang"),
    (20.0, "ringan"),
)

KELURAHAN_FIELD = "NAME_4"
KECAMATAN_FIELD = "NAME_3"
KABUPATEN_FIELD = "NAME_2"
PROVINSI_FIELD = "NAME_1"


def rain_category(dbz):
    """Map a reflectivity value (core_dbz) to its BMKG-aligned tier."""
    if dbz is None or not np.isfinite(dbz):
        return "tidak hujan"
    for threshold, name in CATEGORIES:
        if dbz >= threshold:
            return name
    return "tidak hujan"


def build_observable_mask(
    hole_mask,
    broken_bracket_mask,
    x_km=None,
    y_km=None,
    max_range_km=None,
):
    """Geometric observable mask: ``~(hole_mask | broken_bracket_mask)``.

    Per PROBE.md, clear-air cells carry flag 255 (NONE) and NaN field, so
    observability must be geometric rather than finite-field based. When
    ``max_range_km``, ``x_km``, and ``y_km`` are all provided, an additional
    ground-range guard (``hypot(x, y) <= max_range_km``) is applied.
    """
    blind = np.asarray(hole_mask, dtype=bool) | np.asarray(broken_bracket_mask, dtype=bool)
    observable = ~blind
    if max_range_km is not None and x_km is not None and y_km is not None:
        x_grid, y_grid = np.meshgrid(x_km, y_km)
        observable = observable & (np.hypot(x_grid, y_grid) <= float(max_range_km))
    return observable


def coarsen_grid(x_km, y_km, factor=COARSE_FACTOR_DEFAULT):
    """Return coarse block-centre coordinates ``(coarse_x_km, coarse_y_km)``.

    The coarse grid is used only for polygon candidate selection (bbox +
    ``contains_xy``); all counts and reflectivity statistics are computed at
    the native fine-grid resolution.
    """
    x_arr = np.asarray(x_km, dtype=float)
    y_arr = np.asarray(y_km, dtype=float)
    nx2 = len(x_arr) // factor
    ny2 = len(y_arr) // factor
    coarse_x = x_arr[: nx2 * factor].reshape(nx2, factor).mean(axis=1)
    coarse_y = y_arr[: ny2 * factor].reshape(ny2, factor).mean(axis=1)
    return coarse_x, coarse_y


def _points_lon_lat(x_pts, y_pts, radar_lon, radar_lat, geod):
    """Convert 1D/ND radar Cartesian (x east, y north, km) to WGS84 lon/lat."""
    azimuth = np.degrees(np.arctan2(x_pts, y_pts))
    distance_m = np.hypot(x_pts, y_pts) * 1000.0
    lon_pts, lat_pts, _ = geod.fwd(
        np.full(x_pts.shape, radar_lon, dtype=float),
        np.full(y_pts.shape, radar_lat, dtype=float),
        azimuth,
        distance_m,
    )
    return lon_pts, lat_pts


def grid_lon_lat(x_km, y_km, radar_lon, radar_lat, geod=None):
    """Lon/lat of Cartesian grid cell centres (x east, y north of radar)."""
    if geod is None:
        from pyproj import Geod

        geod = Geod(ellps="WGS84")
    x_grid, y_grid = np.meshgrid(x_km, y_km)
    return _points_lon_lat(x_grid, y_grid, radar_lon, radar_lat, geod)


def _centroid_azimuth_range(centroid_lon, centroid_lat, radar_lon, radar_lat, geod):
    """Compass azimuth [0, 360) deg and geodesic range (km) from radar site."""
    if centroid_lon == radar_lon and centroid_lat == radar_lat:
        return 0.0, 0.0
    az12, _, dist_m = geod.inv(radar_lon, radar_lat, centroid_lon, centroid_lat)
    if not np.isfinite(dist_m) or dist_m <= 0.0:
        return 0.0, 0.0
    az_deg = float(az12 % 360.0) if np.isfinite(az12) else 0.0
    return az_deg, float(dist_m / 1000.0)


def _prepare_grid(
    field,
    x_km,
    y_km,
    radar_lon,
    radar_lat,
    hole_mask=None,
    broken_bracket_mask=None,
    coverage_flag=None,
    coarse_lon=None,
    coarse_lat=None,
    coarse_factor=COARSE_FACTOR_DEFAULT,
    max_range_km=None,
    geod=None,
):
    """Precompute per-scan arrays and coarse bounds once for all villages."""
    if geod is None:
        from pyproj import Geod

        geod = Geod(ellps="WGS84")
    x_arr = np.asarray(x_km, dtype=float)
    y_arr = np.asarray(y_km, dtype=float)
    field_vals = np.ma.filled(np.ma.masked_invalid(field), np.nan).astype(float, copy=False)
    ny, nx = field_vals.shape
    if field_vals.shape != (len(y_arr), len(x_arr)):
        raise ValueError(
            f"field shape {field_vals.shape} != (len(y_km)={len(y_arr)}, len(x_km)={len(x_arr)})"
        )
    if hole_mask is None:
        hole = np.zeros((ny, nx), dtype=bool)
    else:
        hole = np.asarray(hole_mask, dtype=bool)
        if hole.shape != (ny, nx):
            raise ValueError(f"hole_mask shape {hole.shape} != {field_vals.shape}")
    if broken_bracket_mask is None:
        broken = np.zeros((ny, nx), dtype=bool)
    else:
        broken = np.asarray(broken_bracket_mask, dtype=bool)
        if broken.shape != (ny, nx):
            raise ValueError(
                f"broken_bracket_mask shape {broken.shape} != {field_vals.shape}"
            )
    if coverage_flag is not None:
        cov_flag = np.asarray(coverage_flag)
        if cov_flag.shape != (ny, nx):
            raise ValueError(
                f"coverage_flag shape {cov_flag.shape} != {field_vals.shape}"
            )
    else:
        cov_flag = None

    blind_mask = hole | broken
    observable_mask = build_observable_mask(
        hole, broken, x_km=x_arr, y_km=y_arr, max_range_km=max_range_km
    )

    if coarse_lon is None or coarse_lat is None:
        cx, cy = coarsen_grid(x_arr, y_arr, coarse_factor)
        if cx.size > 0 and cy.size > 0:
            coarse_lon, coarse_lat = grid_lon_lat(cx, cy, radar_lon, radar_lat, geod=geod)
        else:
            coarse_lon = np.empty((0, 0), dtype=float)
            coarse_lat = np.empty((0, 0), dtype=float)
    else:
        coarse_lon = np.asarray(coarse_lon, dtype=float)
        coarse_lat = np.asarray(coarse_lat, dtype=float)

    dx = abs(float(x_arr[1] - x_arr[0])) if len(x_arr) > 1 else 0.05
    dy = abs(float(y_arr[1] - y_arr[0])) if len(y_arr) > 1 else 0.05
    x_min_edge = min(float(x_arr[0]), float(x_arr[-1])) - dx / 2.0
    x_max_edge = max(float(x_arr[0]), float(x_arr[-1])) + dx / 2.0
    y_min_edge = min(float(y_arr[0]), float(y_arr[-1])) - dy / 2.0
    y_max_edge = max(float(y_arr[0]), float(y_arr[-1])) + dy / 2.0

    # Domain lon/lat bounds from the 4 fine-grid corners + edge midpoints so
    # out-of-domain polygons are rejected in O(1) without losing edge villages.
    edge_x = np.array([x_min_edge, 0.5 * (x_min_edge + x_max_edge), x_max_edge])
    edge_y = np.array([y_min_edge, 0.5 * (y_min_edge + y_max_edge), y_max_edge])
    edge_lon, edge_lat = grid_lon_lat(edge_x, edge_y, radar_lon, radar_lat, geod=geod)
    pad_deg = (coarse_factor * max(dx, dy)) / 80.0
    domain_bounds = (
        float(np.min(edge_lon)) - pad_deg,
        float(np.min(edge_lat)) - pad_deg,
        float(np.max(edge_lon)) + pad_deg,
        float(np.max(edge_lat)) + pad_deg,
    )

    if coarse_lon.size > 0:
        row_min_lat = np.min(coarse_lat, axis=1)
        row_max_lat = np.max(coarse_lat, axis=1)
        col_min_lon = np.min(coarse_lon, axis=0)
        col_max_lon = np.max(coarse_lon, axis=0)
    else:
        row_min_lat = row_max_lat = col_min_lon = col_max_lon = np.empty(0, dtype=float)

    return {
        "field_vals": field_vals,
        "x_km": x_arr,
        "y_km": y_arr,
        "observable_mask": observable_mask,
        "blind_mask": blind_mask,
        "coverage_flag": cov_flag,
        "coarse_lon": coarse_lon,
        "coarse_lat": coarse_lat,
        "coarse_factor": int(coarse_factor),
        "row_min_lat": row_min_lat,
        "row_max_lat": row_max_lat,
        "col_min_lon": col_min_lon,
        "col_max_lon": col_max_lon,
        "x_bounds": (x_min_edge, x_max_edge),
        "y_bounds": (y_min_edge, y_max_edge),
        "domain_bounds": domain_bounds,
        "geod": geod,
    }


def _select_fine_cells(polygon, prepared, radar_lon, radar_lat, centroid_az, centroid_range_km):
    """Select fine-cell indices (fy, fx) inside ``polygon`` using coarse blocks.

    Returns ``(fy, fx, centroid_fallback_used)``. Coarse centres filter
    candidate blocks; only the fine cells in those candidate blocks (plus a
    1-block halo so polygon edges between coarse centres are not clipped) are
    projected to lon/lat and tested with ``shapely.contains_xy``. If no coarse
    centre falls inside the polygon (e.g. a sub-0.25 km village), falls back to
    the single fine cell nearest the polygon centroid when inside the grid.
    """
    from shapely import contains_xy

    minx, miny, maxx, maxy = polygon.bounds
    dom_minx, dom_miny, dom_maxx, dom_maxy = prepared["domain_bounds"]
    if maxx < dom_minx or minx > dom_maxx or maxy < dom_miny or miny > dom_maxy:
        return np.empty(0, dtype=int), np.empty(0, dtype=int), False

    coarse_lon = prepared["coarse_lon"]
    coarse_lat = prepared["coarse_lat"]
    x_arr = prepared["x_km"]
    y_arr = prepared["y_km"]
    ny, nx = prepared["field_vals"].shape
    factor = prepared["coarse_factor"]
    geod = prepared["geod"]

    fy = np.empty(0, dtype=int)
    fx = np.empty(0, dtype=int)

    if coarse_lon.size > 0:
        row_idx = np.flatnonzero(
            (prepared["row_max_lat"] >= miny) & (prepared["row_min_lat"] <= maxy)
        )
        col_idx = np.flatnonzero(
            (prepared["col_max_lon"] >= minx) & (prepared["col_min_lon"] <= maxx)
        )
        if row_idx.size > 0 and col_idx.size > 0:
            r0, r1 = int(row_idx[0]), int(row_idx[-1]) + 1
            c0, c1 = int(col_idx[0]), int(col_idx[-1]) + 1
            sub_lon = coarse_lon[r0:r1, c0:c1]
            sub_lat = coarse_lat[r0:r1, c0:c1]
            sel = (
                (sub_lon >= minx)
                & (sub_lon <= maxx)
                & (sub_lat >= miny)
                & (sub_lat <= maxy)
            )
            if np.any(sel) and np.any(contains_xy(polygon, sub_lon[sel], sub_lat[sel])):
                ny_c, nx_c = coarse_lon.shape
                pr0 = max(0, r0 - 1)
                pr1 = min(ny_c, r1 + 1)
                pc0 = max(0, c0 - 1)
                pc1 = min(nx_c, c1 + 1)
                fy0 = pr0 * factor
                fy1 = ny if pr1 == ny_c else min(ny, pr1 * factor)
                fx0 = pc0 * factor
                fx1 = nx if pc1 == nx_c else min(nx, pc1 * factor)
                fine_lon, fine_lat = grid_lon_lat(
                    x_arr[fx0:fx1], y_arr[fy0:fy1], radar_lon, radar_lat, geod=geod
                )
                inside_fine = contains_xy(polygon, fine_lon, fine_lat)
                if np.any(inside_fine):
                    rel_y, rel_x = np.nonzero(inside_fine)
                    fy = rel_y + fy0
                    fx = rel_x + fx0
                    return fy, fx, False

    # Centroid fallback for tiny polygons where no coarse centre fell inside.
    cx_km = centroid_range_km * math.sin(math.radians(centroid_az))
    cy_km = centroid_range_km * math.cos(math.radians(centroid_az))
    x_min_edge, x_max_edge = prepared["x_bounds"]
    y_min_edge, y_max_edge = prepared["y_bounds"]
    if not (x_min_edge <= cx_km <= x_max_edge and y_min_edge <= cy_km <= y_max_edge):
        return fy, fx, False

    ix = int(np.argmin(np.abs(x_arr - cx_km)))
    iy = int(np.argmin(np.abs(y_arr - cy_km)))
    return np.array([iy], dtype=int), np.array([ix], dtype=int), True


def village_stats(
    polygon,
    field,
    x_km,
    y_km,
    radar_lon,
    radar_lat,
    *,
    hole_mask=None,
    broken_bracket_mask=None,
    coverage_flag=None,
    coarse_lon=None,
    coarse_lat=None,
    coarse_factor=COARSE_FACTOR_DEFAULT,
    rain_dbz=RAIN_DBZ_DEFAULT,
    core_block_factor=CORE_BLOCK_FACTOR,
    cell_area_km2=FINE_CELL_AREA_KM2,
    max_range_km=None,
    geod=None,
    _prepared=None,
):
    """Fine-pixel rain and provenance stats inside one polygon, or ``None``.

    Returns ``None`` only when ``n_obs == 0`` (polygon outside the grid domain
    or completely covered by cone-of-silence / broken-bracket cells). Clear-air
    villages stay in the result with ``raining=False`` and ``coverage=0.0``.
    """
    prepared = _prepared
    if prepared is None:
        prepared = _prepare_grid(
            field,
            x_km,
            y_km,
            radar_lon,
            radar_lat,
            hole_mask=hole_mask,
            broken_bracket_mask=broken_bracket_mask,
            coverage_flag=coverage_flag,
            coarse_lon=coarse_lon,
            coarse_lat=coarse_lat,
            coarse_factor=coarse_factor,
            max_range_km=max_range_km,
            geod=geod,
        )

    # Quick reject before computing centroid geodesics for out-of-domain polygons.
    minx, miny, maxx, maxy = polygon.bounds
    dom_minx, dom_miny, dom_maxx, dom_maxy = prepared["domain_bounds"]
    if maxx < dom_minx or minx > dom_maxx or maxy < dom_miny or miny > dom_maxy:
        return None

    centroid = polygon.centroid
    azimuth_deg, range_km = _centroid_azimuth_range(
        centroid.x, centroid.y, radar_lon, radar_lat, prepared["geod"]
    )
    fy, fx, centroid_fallback_used = _select_fine_cells(
        polygon, prepared, radar_lon, radar_lat, azimuth_deg, range_km
    )
    if fy.size == 0:
        return None

    obs = prepared["observable_mask"][fy, fx]
    blind = prepared["blind_mask"][fy, fx]
    n_obs = int(np.count_nonzero(obs))
    n_blind = int(np.count_nonzero(blind))
    if n_obs == 0:
        return None

    obs_fy = fy[obs]
    obs_fx = fx[obs]
    obs_vals = prepared["field_vals"][obs_fy, obs_fx]
    obs_finite = np.isfinite(obs_vals)

    n_rain = int(np.count_nonzero(obs_finite & (obs_vals >= rain_dbz)))
    coverage = float(n_rain / n_obs)

    cov_flag = prepared["coverage_flag"]
    if cov_flag is not None:
        obs_flags = cov_flag[obs_fy, obs_fx]
        n_fallback = int(np.count_nonzero(np.isin(obs_flags, FALLBACK_COVERAGE_FLAGS)))
    else:
        n_fallback = 0

    fallback_share = float(n_fallback / n_obs)
    blind_share = float(n_blind / (n_obs + n_blind))

    # Linear-Z mean over observable cells: NaN inside an observable cell = no echo -> Z = 0.
    obs_z = np.zeros(n_obs, dtype=float)
    if np.any(obs_finite):
        finite_vals = obs_vals[obs_finite]
        max_dbz = float(np.max(finite_vals))
        obs_z[obs_finite] = 10.0 ** (finite_vals / 10.0)
        mean_z = float(np.mean(obs_z))
        mean_dbz = float(10.0 * np.log10(mean_z)) if mean_z > 0.0 else None

        # core_dbz: max over 0.5 km (factor-10) blocks of block linear-Z mean.
        # Blocks with zero observable cells are excluded because obs_fy/obs_fx
        # contain only observable cells. A block counts only when it holds a
        # real raining cluster (>= CORE_BLOCK_MIN_OBS_CELLS observable cells
        # AND >= CORE_BLOCK_MIN_RAIN_CELLS raining cells): a lone hot pixel in
        # a thin edge strip must not set the core. Tiny villages where no
        # single block qualifies fall back to all blocks.
        by = obs_fy // core_block_factor
        bx = obs_fx // core_block_factor
        stride = int(bx.max()) + 1
        block_keys = by * stride + bx
        _, inv, counts = np.unique(block_keys, return_inverse=True, return_counts=True)
        block_z_means = np.bincount(inv, weights=obs_z) / counts
        obs_rain = obs_finite & (obs_vals >= rain_dbz)
        block_rain_counts = np.bincount(inv, weights=obs_rain.astype(float))
        qualifying = (counts >= CORE_BLOCK_MIN_OBS_CELLS) & (
            block_rain_counts >= CORE_BLOCK_MIN_RAIN_CELLS
        )
        if np.any(qualifying):
            max_block_z = float(np.max(block_z_means[qualifying]))
        else:
            max_block_z = float(np.max(block_z_means))
        core_dbz = float(10.0 * np.log10(max_block_z)) if max_block_z > 0.0 else None
    else:
        max_dbz = None
        mean_dbz = None
        core_dbz = None

    rain_area_km2 = n_rain * float(cell_area_km2)
    passes_gate = (
        (rain_area_km2 >= RAIN_MIN_AREA_KM2)
        or (n_obs <= SMALL_VILLAGE_MAX_OBS_CELLS and coverage >= SMALL_VILLAGE_MIN_COVERAGE)
        or (
            core_dbz is not None
            and core_dbz >= STRONG_CORE_DBZ
            and rain_area_km2 >= STRONG_CORE_MIN_AREA_KM2
        )
    )
    # A village only counts as raining when its core also clears the threshold:
    # patchy light rain that passes the area gate while diluting every 0.5 km
    # block mean below the tier scale must not print a contradicting category.
    raining = bool(passes_gate and core_dbz is not None and core_dbz >= rain_dbz)
    if raining:
        category = rain_category(core_dbz)
        if category == "tidak hujan" and rain_dbz < CATEGORIES[-1][0]:
            # Only when the caller explicitly lowers the threshold below the
            # BMKG ringan tier: keep "ringan" for a gate-passing village whose
            # core sits below the tier scale. Default runs (20.0 dBZ) can never
            # print a category contradicting the 20/32/36/40 scale.
            category = "ringan"
    else:
        category = "tidak hujan"

    se_sector = bool(SE_SECTOR_AZ_MIN <= azimuth_deg <= SE_SECTOR_AZ_MAX)

    return {
        "n_obs": n_obs,
        "n_rain": n_rain,
        "n_fallback": n_fallback,
        "n_blind": n_blind,
        "fallback_share": fallback_share,
        "blind_share": blind_share,
        "max_dbz": max_dbz,
        "mean_dbz": mean_dbz,
        "core_dbz": core_dbz,
        "coverage": coverage,
        "category": category,
        "raining": raining,
        "azimuth_deg": azimuth_deg,
        "range_km": range_km,
        "se_sector": se_sector,
        "centroid_fallback_used": centroid_fallback_used,
    }


def score_villages(
    records,
    field,
    x_km,
    y_km,
    radar_lon,
    radar_lat,
    *,
    hole_mask=None,
    broken_bracket_mask=None,
    coverage_flag=None,
    coarse_lon=None,
    coarse_lat=None,
    coarse_factor=COARSE_FACTOR_DEFAULT,
    rain_dbz=RAIN_DBZ_DEFAULT,
    core_block_factor=CORE_BLOCK_FACTOR,
    cell_area_km2=FINE_CELL_AREA_KM2,
    max_range_km=None,
):
    """Score every shapefile record; one row per village with ``n_obs > 0``."""
    prepared = _prepare_grid(
        field,
        x_km,
        y_km,
        radar_lon,
        radar_lat,
        hole_mask=hole_mask,
        broken_bracket_mask=broken_bracket_mask,
        coverage_flag=coverage_flag,
        coarse_lon=coarse_lon,
        coarse_lat=coarse_lat,
        coarse_factor=coarse_factor,
        max_range_km=max_range_km,
    )
    rows = []
    for record in records:
        geometry = record.geometry
        if geometry is None:
            continue
        stats = village_stats(
            geometry,
            field,
            x_km,
            y_km,
            radar_lon,
            radar_lat,
            rain_dbz=rain_dbz,
            core_block_factor=core_block_factor,
            cell_area_km2=cell_area_km2,
            _prepared=prepared,
        )
        if stats is None:
            continue
        attrs = record.attributes
        rows.append(
            {
                "kelurahan": str(attrs.get(KELURAHAN_FIELD, "")).strip(),
                "kecamatan": str(attrs.get(KECAMATAN_FIELD, "")).strip(),
                "kabupaten": str(attrs.get(KABUPATEN_FIELD, "")).strip(),
                "provinsi": str(attrs.get(PROVINSI_FIELD, "")).strip(),
                **stats,
            }
        )
    return rows


def _format_dbz_1dec(value):
    """Format a dBZ value to 1 decimal (Indonesian comma), never crossing a tier.

    Standard 1-decimal rounding can turn e.g. 33.96 into 34.0 while its
    category is still ``ringan`` (< 34.0). Whenever rounding crosses a category
    threshold upward, floor to 1 decimal instead so the displayed number can
    never contradict its category.
    """
    val = float(value)
    rounded = round(val, 1)
    if rain_category(rounded) != rain_category(val):
        rounded = math.floor(val * 10.0) / 10.0
    if rounded == 0.0:
        rounded = 0.0  # normalize -0.0 so it never prints as "-0,0"
    return f"{rounded:.1f}".replace(".", ",")


def format_whatsapp_report(
    rows,
    scan_label,
    rain_dbz=RAIN_DBZ_DEFAULT,
    total_in_domain=None,
    observed=None,
):
    """WhatsApp-ready report, grouped kabupaten -> kecamatan -> kelurahan."""
    raining = [r for r in rows if r["raining"]]
    n_se_raining = sum(1 for r in raining if r.get("se_sector"))
    observed_count = len(rows) if observed is None else observed

    by_kab = defaultdict(lambda: defaultdict(list))
    for row in raining:
        by_kab[row["kabupaten"]][row["kecamatan"]].append(row)

    thresh_str = f"{rain_dbz:g}".replace(".", ",")
    count_line = f"{len(raining)} kelurahan hujan dari {observed_count} kelurahan teramati"
    if total_in_domain is not None:
        count_line += f" (shapefile domain: {total_in_domain})"
    count_line += f". Sektor SE RFI (az 75–175°): {n_se_raining} kelurahan hujan."

    header = (
        "Hujan teramati radar Cilacap (CAPPI 1,5 km)\n"
        f"Scan {scan_label}\n"
        f"Metode: ambang >= {thresh_str} dBZ; gerbang luas >= 0,25 km² "
        "(atau cakupan >= 25% untuk kelurahan <= 1 km², "
        "atau inti >= 40 dBZ seluas >= 0,25 km²). "
        "Kategori dari inti 0,5 km (core dBZ: 20/32/36/40 = ringan/sedang/lebat/sangat lebat), "
        "tingkat reflektivitas Rosenfeld Tropical (Z=250R^1,2) yang disetarakan dengan kelas "
        "curah hujan per jam BMKG untuk sapuan 10 menit — bukan curah hujan terukur (mm/jam).\n"
        f"{count_line}"
    )

    lines = [header, ""]
    for kab in sorted(
        by_kab, key=lambda k: (-sum(len(v) for v in by_kab[k].values()), k)
    ):
        kecs = by_kab[kab]
        n_kab = sum(len(v) for v in kecs.values())
        lines.append(f"*{kab} ({n_kab} kelurahan)*")
        for kec in sorted(
            kecs, key=lambda k: (-max(r["core_dbz"] for r in kecs[k]), k)
        ):
            villages = sorted(
                kecs[kec], key=lambda r: (-r["core_dbz"], r["kelurahan"])
            )
            items = ", ".join(
                f"{v['kelurahan']} ({v['category']} {_format_dbz_1dec(v['core_dbz'])}, "
                f"{v['coverage'] * 100:.0f}%)"
                for v in villages
            )
            lines.append(f"• {kec} ({len(villages)}): {items}")
        lines.append("")
    return "\n".join(lines).strip()
