import numpy as np

from radar_products.config import CAPPI_MAX_BRACKET_GAP_STEPS, CAPPI_MIN_BRACKET_SUPPORT, MISSING_VALUE_THRESHOLD
from radar_products.metadata import format_scan_time_for_panel
from radar_products.processing import grid_azimuth_degrees, make_cartesian_grid, sample_slice_on_cartesian_grid

COVERAGE_FLAG_BRACKETED = 0
COVERAGE_FLAG_FALLBACK_BELOW = 1
COVERAGE_FLAG_CONE_OF_SILENCE = 2
COVERAGE_FLAG_QC_BROKEN_BRACKET = 3
COVERAGE_FLAG_FALLBACK_ABOVE_PCAPPI = 4
COVERAGE_FLAG_NONE = 255
COVERAGE_FLAG_VALUES = (
    COVERAGE_FLAG_BRACKETED,
    COVERAGE_FLAG_FALLBACK_BELOW,
    COVERAGE_FLAG_CONE_OF_SILENCE,
    COVERAGE_FLAG_QC_BROKEN_BRACKET,
    COVERAGE_FLAG_FALLBACK_ABOVE_PCAPPI,
)
COVERAGE_FLAG_MEANINGS = (
    "bracketed",
    "fallback_below",
    "cone_of_silence",
    "qc_broken_bracket",
    "fallback_above_pcappi",
)


def build_cappi(slice_data_list, grid_resolution_km, time_label, radar_site, target_height_km, pseudo=False, fallback_mode=None):
    """CAPPI at a fixed height above ground level.

    Construction (per the field-aware plotting rules): for every grid cell
    find the two elevations whose beam heights bracket the target and
    interpolate between them in linear reflectivity for dBZ (circularly for
    PhiDP, linearly otherwise). The polar QC mask is applied before the
    Cartesian regrid, so a masked gate can never leak into the product.

    Coverage zones:
    - far range (target below the lowest beam): fall back to the lowest
      available beam and mark the cell in ``fallback_mask`` -- the plotted
      value is NOT at the promised height there.
    - cone of silence (target above the highest beam): leave the cell
      missing and mark it in ``hole_mask`` -- never fill it, so "no data"
      can never look like "no rain".
    - bracket guard (``CAPPI_MAX_BRACKET_GAP_STEPS`` /
      ``CAPPI_MIN_BRACKET_SUPPORT``): the two elevations bracketing the
      target must be at most that many steps apart in the sorted elevation
      list, unless the column is observed at at least
      ``CAPPI_MIN_BRACKET_SUPPORT`` elevations. A wide bracket in a poorly
      sampled column is refused interpolation and flagged as broken bracket
      (amber hatch), so a point target at the lowest beam can never be
      interpolated against a noise gate at the top beam. A wide bracket in
      a well-sampled column (real echo whose low sweeps are null where the
      echo base is high) keeps interpolating. PCAPPI (``pseudo=True``)
      keeps nearest-beam behaviour and is not guarded.
    ``pseudo=True`` builds a PCAPPI instead: nearest-beam fallback
    everywhere (including the cone), as before.
    """
    if fallback_mode is None:
        fallback_mode = "nearest" if pseudo else "below_only"
    source_range = max(float(item["stop_range_km"]) for item in slice_data_list)
    grid = make_cartesian_grid(source_range, grid_resolution_km)
    ground_range_km = np.hypot(grid["x_grid"], grid["y_grid"])
    azimuth_degrees = grid_azimuth_degrees(grid)
    sampled_slices, height_slices = sample_volume_on_cartesian_grid(slice_data_list, ground_range_km, azimuth_degrees, radar_site["alt_km"])
    # Bracket guard applies to CAPPI only; PCAPPI is nearest-beam by
    # definition, so its interpolation is left unguarded.
    max_bracket_gap_steps = CAPPI_MAX_BRACKET_GAP_STEPS if not pseudo else None
    min_bracket_support = CAPPI_MIN_BRACKET_SUPPORT if not pseudo else None
    field, fallback_mask, bracketed_mask = vertical_interpolate_to_height(
        sampled_slices, height_slices, target_height_km,
        field_name=slice_data_list[0]["field_name"],
        fallback_mode=fallback_mode, return_provenance=True,
        max_bracket_gap_steps=max_bracket_gap_steps,
        min_bracket_support=min_bracket_support,
    )
    raw_slice_data_list = [
        {
            **item,
            "field": np.ma.masked_less(
                np.ma.masked_invalid(np.ma.getdata(item["field"])),
                MISSING_VALUE_THRESHOLD,
            ),
        }
        for item in slice_data_list
    ]
    raw_sampled_slices, _ = sample_volume_on_cartesian_grid(
        raw_slice_data_list, ground_range_km, azimuth_degrees, radar_site["alt_km"]
    )
    _, _, bracketed_raw_mask = vertical_interpolate_to_height(
        raw_sampled_slices, height_slices, target_height_km,
        field_name=slice_data_list[0]["field_name"],
        fallback_mode="none", return_provenance=True,
    )
    geom_cone = geometric_hole_mask(
        height_slices,
        sampled_slices,
        target_height_km,
        ground_range_km=ground_range_km,
        max_stop_range_km=source_range,
    )
    finite = np.isfinite(field)
    # Never mark filled PCAPPI pixels as "no data": for CAPPI (below_only),
    # finite is already False everywhere in geom_cone; for PCAPPI (nearest),
    # filled cone cells are fallback_above_pcappi instead of a hole.
    hole_mask = geom_cone & ~finite
    broken_bracket_mask = compute_broken_bracket_mask(
        bracketed_raw_mask,
        bracketed_mask,
        fallback_mask,
        hole_mask,
    )
    coverage_flag = build_coverage_flag(
        height_slices,
        target_height_km,
        bracketed_mask,
        fallback_mask,
        hole_mask,
        broken_bracket_mask,
    )
    fractions = coverage_fractions(
        field,
        fallback_mask,
        bracketed_mask,
        hole_mask,
        broken_bracket_mask=broken_bracket_mask,
    )
    product_name = "PCAPPI" if pseudo else "CAPPI"
    return {
        "field_name": slice_data_list[0]["field_name"],
        "product_label": f"{product_name} {target_height_km:g} km",
        "field": np.ma.masked_where(~finite, field),
        "x_km": grid["x_km"], "y_km": grid["y_km"], "extent": grid["extent"],
        "grid_resolution_km": grid_resolution_km,
        "elevations": [item["elevation"] for item in slice_data_list],
        "time_label": time_label, "scan_time_label": format_scan_time_for_panel(time_label),
        "radar_site": radar_site, "height_range_km": (target_height_km, target_height_km),
        "vertical_interpolation": "beam-center field-aware interpolation",
        "fallback_fraction": fractions["fallback_fraction"],
        "bracketed_fraction": fractions["bracketed_fraction"],
        "hole_fraction": fractions["hole_fraction"],
        "broken_bracket_fraction": fractions["broken_bracket_fraction"],
        "fallback_mask": fallback_mask,
        "hole_mask": hole_mask,
        "broken_bracket_mask": broken_bracket_mask,
        "coverage_flag": coverage_flag,
        "is_pseudo_cappi": bool(pseudo),
        "peak_dbz": float(np.nanmax(field[finite])) if np.any(finite) else np.nan,
        "metadata": slice_data_list[0]["metadata"],
    }


def coverage_fractions(field, fallback_mask, bracketed_mask, hole_mask, broken_bracket_mask=None):
    """Shares for the product definition and manifest.

    Bracketed/fallback are shares of valid (finite) pixels -- those cells
    carry a value. The hole and broken-bracket shares are measured over the
    WHOLE grid: those cells are missing by definition, so a finite-cell
    denominator would always report 0%.
    """
    finite = np.isfinite(field)
    return {
        "fallback_fraction": float(np.mean(fallback_mask[finite])) if np.any(finite) else 0.0,
        "bracketed_fraction": float(np.mean(bracketed_mask[finite])) if np.any(finite) else 0.0,
        "hole_fraction": float(np.mean(hole_mask)),
        "broken_bracket_fraction": (
            float(np.mean(broken_bracket_mask)) if broken_bracket_mask is not None else 0.0
        ),
    }


def geometric_hole_mask(
    height_slices,
    sampled_slices,
    target_height_km,
    *,
    ground_range_km=None,
    max_stop_range_km=None,
):
    """Cells the volume cannot observe at the target height: the target is
    above the highest beam (cone of silence near the radar).

    When ``ground_range_km`` and ``max_stop_range_km`` are provided (always
    true in ``build_cappi``), coverage is defined geometrically by
    ``ground_range_km <= max_stop_range_km`` so the cone-of-silence disc
    remains visible even in clear air or QC-masked columns ("no data must
    never look like no rain"). Without range bounds, legacy callers fall
    back to columns where at least one sweep returned a finite value.
    Beam-centre heights use the 4/3 Earth radius model; the true cone is
    marginally smaller because a real beam has width.
    """
    finite_h = np.isfinite(height_slices)
    has_h = np.any(finite_h, axis=0)
    max_height = np.max(np.where(finite_h, height_slices, -np.inf), axis=0)
    above_highest = has_h & (target_height_km > max_height)
    if ground_range_km is not None and max_stop_range_km is not None:
        in_radar_range = np.asarray(ground_range_km, dtype=float) <= float(max_stop_range_km)
        return above_highest & in_radar_range
    observed = np.any(np.isfinite(sampled_slices), axis=0)
    return above_highest & observed


def compute_broken_bracket_mask(
    bracketed_raw_mask,
    bracketed_mask,
    fallback_mask,
    hole_mask,
):
    """Identify cells left unbracketed although the raw (pre-QC) volume
    brackets the target height.

    A cell is a broken bracket iff the raw volume brackets the target
    (``bracketed_raw_mask`` is True), the QC'd volume does not
    (``~bracketed_mask``), and the cell is neither filled by fallback
    (``~fallback_mask``) nor in the cone of silence (``~hole_mask``).
    Two causes: QC masked a bracketing sweep, or the bracket guard
    refused interpolation because the bracketing elevations are too far
    apart in a poorly sampled column (``CAPPI_MAX_BRACKET_GAP_STEPS`` /
    ``CAPPI_MIN_BRACKET_SUPPORT``).
    """
    return (
        np.asarray(bracketed_raw_mask, dtype=bool)
        & ~np.asarray(bracketed_mask, dtype=bool)
        & ~np.asarray(fallback_mask, dtype=bool)
        & ~np.asarray(hole_mask, dtype=bool)
    )


def build_coverage_flag(
    height_slices,
    target_height_km,
    bracketed_mask,
    fallback_mask,
    hole_mask,
    broken_bracket_mask,
):
    """Encode CAPPI/PCAPPI cell provenance as a CF-compatible uint8 flag.

    0 = bracketed
    1 = fallback_below
    2 = cone_of_silence
    3 = broken_bracket (QC-masked bracketing sweep, or bracket guard
        refused interpolation because the bracketing elevations are too
        far apart)
    4 = fallback_above_pcappi
    255 = clear air or outside radar range (fill value)
    """
    finite_h = np.isfinite(height_slices)
    has_h = np.any(finite_h, axis=0)
    max_height = np.max(np.where(finite_h, height_slices, -np.inf), axis=0)
    above_highest = has_h & (target_height_km > max_height)
    flag = np.full(bracketed_mask.shape, COVERAGE_FLAG_NONE, dtype=np.uint8)
    flag[bracketed_mask] = COVERAGE_FLAG_BRACKETED
    flag[fallback_mask & ~above_highest] = COVERAGE_FLAG_FALLBACK_BELOW
    flag[hole_mask] = COVERAGE_FLAG_CONE_OF_SILENCE
    flag[broken_bracket_mask] = COVERAGE_FLAG_QC_BROKEN_BRACKET
    flag[fallback_mask & above_highest] = COVERAGE_FLAG_FALLBACK_ABOVE_PCAPPI
    return flag


def sample_volume_on_cartesian_grid(slice_data_list, ground_range_km, azimuth_degrees, radar_alt_km):
    sampled_slices, height_slices = [], []
    for slice_data in sorted(slice_data_list, key=lambda item: item["elevation"]):
        sampled, beam_height = sample_slice_on_cartesian_grid(
            slice_data, ground_range_km, azimuth_degrees, radar_alt_km,
            apply_height_filter=False, return_height=True,
        )
        sampled_slices.append(sampled); height_slices.append(beam_height)
    return np.stack(sampled_slices), np.stack(height_slices)


def _interpolate_field_values(lower, upper, weight, field_name):
    key = str(field_name or "").strip().lower().replace(" ", "")
    if key in {"dbz", "dbzv", "dbuz", "dbuzv"}:
        # Interpolate reflectivity in linear Z, then back to dBZ: a plain
        # dBZ average would understate the strong end of the interval.
        return 10.0 * np.log10(10.0 ** (lower / 10.0) * (1.0 - weight) + 10.0 ** (upper / 10.0) * weight)
    if key == "phidp":
        delta = (upper - lower + 180.0) % 360.0 - 180.0
        return (lower + weight * delta) % 360.0
    return lower * (1.0 - weight) + upper * weight


def vertical_interpolate_to_height(sampled_slices, height_slices, target_height_km, field_name=None, allow_nearest_fallback=False, fallback_mode=None, return_provenance=False, max_bracket_gap_steps=None, min_bracket_support=None):
    """Interpolate a sampled volume to one constant height.

    fallback_mode:
    - "none": only bracketed cells get a value (strict CAPPI).
    - "nearest": fill every unbracketed cell with the nearest beam
      (PCAPPI, legacy behaviour).
    - "below_only": fill only where the target is BELOW the lowest beam
      (far range -- the lowest available beam is the honest fallback);
      cells where the target is ABOVE the highest beam (cone of silence)
      stay missing.
    ``allow_nearest_fallback=True`` is the legacy spelling of "nearest".
    ``max_bracket_gap_steps`` (None = no limit): the two elevations
    bracketing the target must be at most this many steps apart in the
    sorted elevation list -- unless ``min_bracket_support`` is set and
    the column is observed at at least that many elevations. A wide
    bracket is refused interpolation only when the column is poorly
    sampled: the upper beam is then not measuring the same column (e.g.
    a sea-surface point target at 0.5 deg interpolated against a noise
    gate at 20.5 deg). A wide bracket in a well-sampled column (real
    echo whose low sweeps are null where the echo base is high) keeps
    interpolating. Refused cells are left unbracketed, so ``build_cappi``
    flags them as broken bracket when the raw volume brackets.
    """
    if fallback_mode is None:
        fallback_mode = "nearest" if allow_nearest_fallback else "none"
    shape = sampled_slices.shape[1:]
    lower_values = np.full(shape, np.nan); upper_values = np.full(shape, np.nan)
    lower_heights = np.full(shape, np.nan); upper_heights = np.full(shape, np.nan)
    lower_idx = np.full(shape, -1, dtype=int); upper_idx = np.full(shape, -1, dtype=int)
    n_finite = np.zeros(shape, dtype=int)
    nearest_values = np.full(shape, np.nan); nearest_distance = np.full(shape, np.inf)
    min_height = np.full(shape, np.inf); max_height = np.full(shape, -np.inf)
    for step, (sampled, heights) in enumerate(zip(sampled_slices, height_slices)):
        valid = np.isfinite(sampled) & np.isfinite(heights)
        n_finite += valid
        below = valid & (heights <= target_height_km); above = valid & (heights >= target_height_km)
        update_lower = below & (~np.isfinite(lower_heights) | (heights > lower_heights))
        update_upper = above & (~np.isfinite(upper_heights) | (heights < upper_heights))
        distance = np.abs(heights - target_height_km); update_nearest = valid & (distance < nearest_distance)
        lower_values[update_lower] = sampled[update_lower]; lower_heights[update_lower] = heights[update_lower]
        lower_idx[update_lower] = step
        upper_values[update_upper] = sampled[update_upper]; upper_heights[update_upper] = heights[update_upper]
        upper_idx[update_upper] = step
        nearest_values[update_nearest] = sampled[update_nearest]; nearest_distance[update_nearest] = distance[update_nearest]
        finite_heights = np.isfinite(heights)
        min_height = np.minimum(min_height, np.where(finite_heights, heights, np.inf))
        max_height = np.maximum(max_height, np.where(finite_heights, heights, -np.inf))
    interpolated = np.full(shape, np.nan)
    bracketed = np.isfinite(lower_values) & np.isfinite(upper_values)
    if max_bracket_gap_steps is not None:
        gap_ok = (upper_idx - lower_idx) <= int(max_bracket_gap_steps)
        if min_bracket_support is not None:
            # Well-sampled columns stay bracketed across a wide gap: the
            # column is observed at many elevations, so the missing sweeps
            # are holes in an otherwise sampled column.
            gap_ok = gap_ok | (n_finite >= int(min_bracket_support))
        bracketed = bracketed & gap_ok
    same_height = bracketed & np.isclose(lower_heights, upper_heights)
    between = bracketed & ~same_height
    interpolated[same_height] = lower_values[same_height]
    weight = (target_height_km - lower_heights[between]) / (upper_heights[between] - lower_heights[between])
    interpolated[between] = _interpolate_field_values(lower_values[between], upper_values[between], weight, field_name)
    fallback_mask = np.zeros(shape, dtype=bool)
    if fallback_mode in ("nearest", "below_only"):
        missing = ~np.isfinite(interpolated) & np.isfinite(nearest_values)
        if fallback_mode == "below_only":
            # Far range only: the target sits below the lowest beam, so the
            # nearest value genuinely is the lowest available beam. Never
            # fill the cone of silence (target above the highest beam).
            missing = missing & (target_height_km < min_height)
        interpolated[missing] = nearest_values[missing]; fallback_mask[missing] = True
    if return_provenance:
        return interpolated, fallback_mask, bracketed
    return interpolated
