import os
import textwrap
from io import BytesIO
from urllib.request import HTTPError, Request, URLError, urlopen

from radar_products.config import MPLCONFIG_DIR

os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIG_DIR.resolve()))

import matplotlib

matplotlib.use("Agg")
import cartopy  # noqa: E402
import cartopy.crs as ccrs  # noqa: E402
import cartopy.io.img_tiles as cimgt  # noqa: E402
import cartopy.io.shapereader as shpreader  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.patheffects as path_effects  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from netCDF4 import Dataset  # noqa: E402
from PIL import Image  # noqa: E402
from pyproj import Transformer  # noqa: E402

from radar_products.display_filters import drop_small_echo_clusters
from radar_products.config import (
    DISPLAY_KEEP_CLUSTER_PEAK_DBZ,
    DISPLAY_MIN_ECHO_AREA_KM2,
    FOOTER_COLOR,
    FOOTER_FONT_SIZE,
    FOOTER_TEXT,
    FOOTER_X,
    FOOTER_Y,
    CMAX_IMAGE_DPI,
    CMAX_MAX_HEIGHT_KM,
    CMAX_MIN_HEIGHT_KM,
    CMAX_RANGE_X_KM,
    CMAX_RANGE_Y_KM,
    DATA_FILE,
    DISPLAY_MIN_DBZ,
    DISPLAY_SMOOTH_SIGMA,
    ELEVATION_GIF_DPI,
    ELEVATION_GIF_FRAME_MS,
    FIGURE_GRID_WIDTH_RATIOS,
    FIGURE_GRID_WSPACE,
    FIGURE_SIZE,
    FIGURE_SUBPLOTS_ADJUST,
    GRIDLINE_ALPHA,
    GRIDLINE_COLOR,
    GRIDLINE_LABEL_FONT_SIZE,
    GRIDLINE_LINEWIDTH,
    GRIDLINE_STYLE,
    KECAMATAN_BOUNDARY_ALPHA,
    KECAMATAN_BOUNDARY_COLOR,
    KECAMATAN_BOUNDARY_LINEWIDTH,
    KECAMATAN_BOUNDARY_ZORDER,
    KECAMATAN_LABEL_ALPHA,
    KECAMATAN_LABEL_COLOR,
    KECAMATAN_LABEL_COLLISION_PADDING_PX,
    KECAMATAN_LABEL_FONT_SIZE,
    KECAMATAN_LABEL_GRID_CELL_PX,
    KECAMATAN_LABEL_MAX_COUNT,
    KECAMATAN_LABEL_MAX_PER_GRID_CELL,
    KECAMATAN_LABEL_MIN_DISTANCE_PX,
    KECAMATAN_LABEL_OUTLINE_COLOR,
    KECAMATAN_LABEL_OUTLINE_WIDTH,
    KECAMATAN_LABEL_ZORDER,
    KECAMATAN_NAME_FIELD,
    KECAMATAN_SHP_FILES,
    LEGEND_BORDER_LINEWIDTH,
    LEGEND_LABEL_FONT_SIZE,
    LEGEND_LABEL_GAP,
    LEGEND_TICK_LENGTH,
    MAP_FACE_COLOR,
    MPLCONFIG_DIR,
    BASEMAP_ATTRIBUTION_BOX_ALPHA,
    BASEMAP_ATTRIBUTION_BOX_PAD,
    BASEMAP_ATTRIBUTION_FONT_SIZE,
    BASEMAP_ATTRIBUTION_TEXT,
    BASEMAP_ATTRIBUTION_X,
    BASEMAP_ATTRIBUTION_Y,
    BASEMAP_ATTRIBUTION_ZORDER,
    COVERAGE_NOTE_FONT_SIZE,
    BASEMAP_TILE_CACHE_DIR,
    BASEMAP_TILE_INTERPOLATION,
    BASEMAP_TILE_PROVIDER,
    BASEMAP_TILE_URL,
    BASEMAP_TILE_USER_AGENT,
    BASEMAP_TILE_ZOOM,
    BASEMAP_TILE_ZORDER,
    PLOT_RANGE_X_KM,
    PLOT_RANGE_Y_KM,
    RADAR_OVERLAY_ALPHA,
    RADAR_IMAGE_ZORDER,
    RADAR_OVERLAY_INTERPOLATION,
    RADAR_MARKER_EDGE_COLOR,
    RADAR_MARKER_EDGE_WIDTH,
    RADAR_MARKER_FACE_COLOR,
    RADAR_MARKER_SIZE,
    RADAR_MARKER_ZORDER,
    RAIN_RATE_BOUNDS,
    RAIN_RATE_COLORS,
    RAIN_RATE_LABELS,
    RAIN_RATE_OVER_COLOR,
    RANGE_UNIT_TO_METER,
    SIDE_PANEL_LEGEND_HEIGHT,
    SIDE_PANEL_LEGEND_WIDTH,
    SIDE_PANEL_LEGEND_X,
    SIDE_PANEL_LEGEND_Y,
    SIDE_PANEL_HEADER_SUBTITLE_TEXT,
    SIDE_PANEL_HEADER_SUBTITLE_GAP,
    SIDE_PANEL_HEADER_SUBTITLE_WRAP_WIDTH,
    SIDE_PANEL_HEADER_TITLE_TEXT,
    SIDE_PANEL_HEADER_TITLE_WRAP_WIDTH,
    SIDE_PANEL_HEADER_LINE_STEP,
    SIDE_PANEL_KEY_X,
    SIDE_PANEL_LOGO_HEIGHT,
    SIDE_PANEL_LOGO_INTERPOLATION,
    SIDE_PANEL_LOGO_PATH,
    SIDE_PANEL_LOGO_RESAMPLE,
    SIDE_PANEL_LOGO_WIDTH,
    SIDE_PANEL_LOGO_X,
    SIDE_PANEL_LOGO_Y,
    SIDE_PANEL_LOGO_ZORDER,
    SIDE_PANEL_ROW_BASE_STEP,
    SIDE_PANEL_ROW_FONT_SIZE,
    SIDE_PANEL_ROW_LINE_STEP,
    SIDE_PANEL_TEXT_Y,
    SIDE_PANEL_TIME_FONT_SIZE,
    SIDE_PANEL_TIME_X,
    SIDE_PANEL_TIME_Y,
    SIDE_PANEL_TITLE_FONT_SIZE,
    SIDE_PANEL_TITLE_X,
    SIDE_PANEL_TITLE_Y,
    SIDE_PANEL_VALUE_X,
    SIDE_PANEL_VALUE_WRAP_WIDTH,
    SHOW_KECAMATAN_BOUNDARIES,
    SHOW_KECAMATAN_LABELS,
    TITLE_FONT_SIZE,
    TRANSPARENT_COLOR,
    USE_BASEMAP_TILES,
)
from radar_products.processing import smooth_masked_field
from radar_products.products.cappi import (
    COVERAGE_FLAG_MEANINGS,
    COVERAGE_FLAG_NONE,
    COVERAGE_FLAG_VALUES,
)
from radar_products.qc import (
    QC_FLAG_MASKS,
    QC_FLAG_MEANINGS,
    is_reflectivity_field,
    resample_qc_flags_to_grid,
)
from radar_products.field_specs import apply_field_spec, make_field_colormap
from radar_products.map_layers import add_basemap_tiles, add_kecamatan_overlay, add_kelurahan_overlay, add_map_guides, add_osm_attribution
from radar_products.annotations import (
    add_side_panel,
    draw_product_legend,
)
from radar_products.products.ppi import build_ppi
from radar_products.version import get_version


def save_elevation_gif(slice_data_list, output_file):
    output_file.parent.mkdir(parents=True, exist_ok=True)
    frames = [render_elevation_frame(slice_data) for slice_data in slice_data_list]
    if not frames:
        return

    frames[0].save(
        output_file,
        save_all=True,
        append_images=frames[1:],
        duration=ELEVATION_GIF_FRAME_MS,
        loop=0,
        optimize=True,
    )


def _apply_display_filters(field, product_data):
    """Apply display-only floor, cluster drop, and Gaussian smoothing.

    The dBZ-calibrated cluster-area / keep-peak filter and linear Gaussian
    smoothing run ONLY on reflectivity fields (dBZ/dBZv/dBuZ/dBuZv): on
    rain rate (SRI) the 35 dBZ peak guard compares against mm/h, on
    RhoHV/ZDR/KDP/W valid small patches never reach 35, on PhiDP/uPhiDP
    linear smoothing blurs across the 0/360 deg wrap seam, and on V/Vv it
    blurs Nyquist folding discontinuities.
    """
    display_min = product_data.get("display_min")
    display_field = np.ma.asarray(field)
    if display_min is not None:
        display_field = np.ma.masked_less(display_field, display_min)
    if not is_reflectivity_field(product_data.get("field_name")) or product_data.get("legend_kind") == "rain_rate":
        return display_field
    # Drop small clusters BEFORE smoothing (QC audit, Dec 2026): smoothing
    # first inflated tiny specks past the area threshold and smoothed real
    # tight cells down before the keep-peak check.
    display_field = drop_small_echo_clusters(
        display_field,
        product_data.get("grid_resolution_km"),
        DISPLAY_MIN_ECHO_AREA_KM2,
        DISPLAY_KEEP_CLUSTER_PEAK_DBZ,
    )
    display_field = smooth_masked_field(display_field, DISPLAY_SMOOTH_SIGMA, display_min)
    if display_min is not None:
        display_field = np.ma.masked_less(display_field, display_min)
    return display_field


def _attach_display_peaks(product_data, display_field):
    """Record both pre-display-filter (raw) and post-display-filter peaks."""
    raw = product_data.get(
        "peak_raw",
        product_data.get("peak_value", product_data.get("peak_dbz")),
    )
    arr = np.ma.filled(np.ma.asarray(display_field, dtype=float), np.nan)
    finite = np.isfinite(arr)
    product_data["peak_raw"] = float(raw) if raw is not None and np.isfinite(raw) else np.nan
    product_data["peak_display"] = float(np.nanmax(arr[finite])) if np.any(finite) else np.nan


def render_elevation_frame(slice_data):
    elevation_data = build_ppi(slice_data)
    elevation_data = apply_field_spec(elevation_data)
    display_field = _apply_display_filters(elevation_data["field"], elevation_data)
    _attach_display_peaks(elevation_data, display_field)
    cmap, norm = make_field_colormap(elevation_data)
    cmap.set_bad(TRANSPARENT_COLOR)

    radar_site = elevation_data["radar_site"]
    radar_lon = radar_site["lon"]
    radar_lat = radar_site["lat"]
    map_crs = ccrs.Mercator.GOOGLE

    fig, ax, panel_ax = create_map_figure(map_crs)
    set_centered_extent(
        ax,
        map_crs,
        radar_lon,
        radar_lat,
        PLOT_RANGE_X_KM * RANGE_UNIT_TO_METER,
        PLOT_RANGE_Y_KM * RANGE_UNIT_TO_METER,
    )

    draw_map_base(ax)
    add_kecamatan_overlay(ax)
    add_kelurahan_overlay(ax)
    ax.imshow(
        display_field,
        origin="lower",
        extent=radar_km_to_mercator_extent(
            radar_lon, radar_lat, elevation_data["extent"]
        ),
        transform=map_crs,
        cmap=cmap,
        norm=norm,
        alpha=RADAR_OVERLAY_ALPHA,
        zorder=RADAR_IMAGE_ZORDER,
        interpolation=RADAR_OVERLAY_INTERPOLATION,
    )

    # Same as plot_product: ax.set_title() is swallowed by the gridline
    # labels on a cartopy GeoAxes; draw the frame title as axes text.
    ax.text(
        0.0,
        1.02,
        f"{slice_data['field_name']} {slice_data['name']} {elevation_data['time_label']}\n"
        f"{radar_site['name']} - elevation {slice_data['elevation']:g} deg",
        transform=ax.transAxes,
        fontsize=TITLE_FONT_SIZE,
        va="bottom",
        ha="left",
    )
    add_map_guides(ax, radar_lon, radar_lat)
    add_osm_attribution(ax)
    add_side_panel(panel_ax, elevation_data)
    add_footer(fig)

    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=ELEVATION_GIF_DPI)
    plt.close(fig)
    buffer.seek(0)
    return Image.open(buffer).convert("P", palette=Image.Palette.ADAPTIVE)


def plot_product(product_data, output_file, beam_blockage=None):
    output_file.parent.mkdir(parents=True, exist_ok=True)
    product_data = apply_field_spec(product_data)
    display_field = _apply_display_filters(product_data["field"], product_data)
    _attach_display_peaks(product_data, display_field)
    cmap, norm = make_product_colormap(product_data)
    cmap.set_bad(TRANSPARENT_COLOR)

    radar_site = product_data["radar_site"]
    radar_lon = radar_site["lon"]
    radar_lat = radar_site["lat"]
    map_crs = ccrs.Mercator.GOOGLE

    fig, ax, panel_ax = create_map_figure(map_crs)
    set_centered_extent(
        ax,
        map_crs,
        radar_lon,
        radar_lat,
        PLOT_RANGE_X_KM * RANGE_UNIT_TO_METER,
        PLOT_RANGE_Y_KM * RANGE_UNIT_TO_METER,
    )

    draw_map_base(ax)
    add_kecamatan_overlay(ax)
    add_kelurahan_overlay(ax)
    ax.imshow(
        display_field,
        origin="lower",
        extent=radar_km_to_mercator_extent(radar_lon, radar_lat, product_data["extent"]),
        transform=map_crs,
        cmap=cmap,
        norm=norm,
        alpha=RADAR_OVERLAY_ALPHA,
        zorder=RADAR_IMAGE_ZORDER,
        interpolation=RADAR_OVERLAY_INTERPOLATION,
    )
    # CAPPI/PCAPPI coverage zones, drawn above the radar image: a missing
    # data zone must never look like clear air. Grey hatch = no-data hole
    # (cone of silence); blue hatch = fallback (lowest/nearest beam, not
    # at the promised height). See radar_products/products/cappi.py.
    add_cappi_coverage_overlay(ax, product_data, radar_lon, radar_lat, map_crs)
    add_cappi_coverage_note(ax, product_data)
    if beam_blockage is not None:
        _draw_beam_blockage_overlay(
            ax, product_data, beam_blockage, radar_lon, radar_lat, map_crs
        )

    elevations = product_data["elevations"]
    min_height, max_height = product_data.get("height_range_km", (np.nan, np.nan))
    if np.isfinite(min_height) and np.isfinite(max_height) and np.isclose(min_height, max_height):
        elevation_text = f"height {min_height:g} km"
    elif len(elevations) == 1:
        elevation_text = f"elevation {elevations[0]:g} deg"
    elif elevations:
        elevation_text = (
            f"{len(elevations)} elevations, "
            f"beam-height filter {CMAX_MIN_HEIGHT_KM:g}-{CMAX_MAX_HEIGHT_KM:g} km, "
            f"up to {max(elevations):g} deg"
        )
    else:
        elevation_text = product_data.get("product_label", "CMAX")
    # NB: ax.set_title() never renders on this cartopy GeoAxes once gridline
    # labels are added (the title's window extent collapses to NaN -- verified
    # by pixel test on the 13 Nov 2026 render), so draw the title as plain
    # axes text instead.
    ax.text(
        0.0,
        1.02,
        f"{product_data.get('product_label', 'PRODUCT')} {product_data['field_name']} {product_data['time_label']}\n"
        f"{radar_site['name']} - {elevation_text}",
        transform=ax.transAxes,
        fontsize=TITLE_FONT_SIZE,
        va="bottom",
        ha="left",
    )
    add_map_guides(ax, radar_lon, radar_lat)
    add_osm_attribution(ax)
    add_side_panel(panel_ax, product_data)
    add_footer(fig)
    fig.savefig(output_file, dpi=CMAX_IMAGE_DPI)
    plt.close(fig)


def create_map_figure(map_crs):
    fig = plt.figure(figsize=FIGURE_SIZE, constrained_layout=False)
    grid = GridSpec(
        1,
        2,
        figure=fig,
        width_ratios=FIGURE_GRID_WIDTH_RATIOS,
        wspace=FIGURE_GRID_WSPACE,
    )
    ax = fig.add_subplot(grid[0, 0], projection=map_crs)
    panel_ax = fig.add_subplot(grid[0, 1])
    ax.set_anchor("C")
    panel_ax.set_anchor("C")
    panel_ax.axis("off")
    fig.subplots_adjust(**FIGURE_SUBPLOTS_ADJUST)
    return fig, ax, panel_ax


def draw_map_base(ax):
    ax.set_facecolor(MAP_FACE_COLOR)
    if USE_BASEMAP_TILES:
        add_basemap_tiles(ax)


def set_centered_extent(ax, map_crs, radar_lon, radar_lat, range_x_m, range_y_m):
    center_x, center_y = map_crs.transform_point(
        radar_lon, radar_lat, ccrs.PlateCarree()
    )
    set_map_extent(ax, map_crs, center_x, center_y, range_x_m, range_y_m)


def set_map_extent(ax, map_crs, center_x, center_y, range_x_m, range_y_m):
    set_extent = getattr(ax, "set_extent")
    set_extent(
        [
            center_x - range_x_m,
            center_x + range_x_m,
            center_y - range_y_m,
            center_y + range_y_m,
        ],
        crs=map_crs,
    )


def radar_km_to_mercator_extent(radar_lon, radar_lat, extent_km):
    ae_proj = (
        f"+proj=aeqd +lat_0={radar_lat} +lon_0={radar_lon} +R=6371000 +units=m +no_defs"
    )
    ae_to_merc = Transformer.from_proj(ae_proj, "epsg:3857", always_xy=True)
    x_min_km, x_max_km, y_min_km, y_max_km = extent_km
    corners = [
        (x_min_km, y_min_km),
        (x_max_km, y_min_km),
        (x_max_km, y_max_km),
        (x_min_km, y_max_km),
    ]
    xs = []
    ys = []
    for x_km, y_km in corners:
        x, y = ae_to_merc.transform(x_km * RANGE_UNIT_TO_METER, y_km * RANGE_UNIT_TO_METER)
        xs.append(x)
        ys.append(y)
    return (min(xs), max(xs), min(ys), max(ys))


def _is_pseudo_cappi(product_data):
    return (
        str(product_data.get("product_type", "")).lower() == "pcappi"
        or bool(product_data.get("is_pseudo_cappi"))
        or str(product_data.get("product_label", "")).upper().startswith("PCAPPI")
    )


def _coverage_hatch_texture(hole_mask, fallback_mask, broken_bracket_mask=None):
    """RGBA texture for CAPPI/PCAPPI coverage zones, in grid coordinates.

    Grey diagonal stripes on no-data hole cells (cone of silence), blue
    opposite-diagonal stripes on fallback cells, amber horizontal stripes
    on QC-broken bracket cells; transparent elsewhere. Stripe period 7
    cells (~0.35 km at 0.05 km resolution) stays visible at the 3900 px
    output width without hiding the basemap underneath.
    """
    rows = np.arange(hole_mask.shape[0])[:, None]
    cols = np.arange(hole_mask.shape[1])[None, :]
    rgba = np.zeros((*hole_mask.shape, 4), dtype=float)
    hole_stripe = ((rows + cols) % 7) < 2
    fallback_stripe = ((rows - cols) % 7) < 2
    broken_stripe = (rows % 7) < 2
    hole = hole_mask & hole_stripe
    rgba[hole] = (0.25, 0.25, 0.25, 0.85)
    fallback = fallback_mask & fallback_stripe & ~hole_mask
    rgba[fallback] = (0.10, 0.35, 0.75, 0.75)
    if broken_bracket_mask is not None:
        broken = broken_bracket_mask & broken_stripe & ~hole_mask & ~fallback_mask
        rgba[broken] = (0.85, 0.45, 0.05, 0.80)
    return rgba


def _resolved_coverage_masks(product_data):
    hole_mask = product_data.get("hole_mask")
    fallback_mask = product_data.get("fallback_mask")
    broken_mask = product_data.get("broken_bracket_mask")
    if hole_mask is None and fallback_mask is None and broken_mask is None:
        return None, None, None
    field = np.ma.asarray(product_data["field"])
    shape = np.shape(field)
    hole = np.zeros(shape, dtype=bool) if hole_mask is None else np.asarray(hole_mask, dtype=bool)
    fallback = np.zeros(shape, dtype=bool) if fallback_mask is None else np.asarray(fallback_mask, dtype=bool)
    broken = np.zeros(shape, dtype=bool) if broken_mask is None else np.asarray(broken_mask, dtype=bool)
    if _is_pseudo_cappi(product_data):
        # Never hatch or label filled PCAPPI pixels as "no data".
        filled = ~np.ma.getmaskarray(field) & np.isfinite(np.ma.filled(field, np.nan))
        hole = hole & ~filled
    return hole, fallback, broken


def add_cappi_coverage_overlay(ax, product_data, radar_lon, radar_lat, map_crs):
    """Draw CAPPI/PCAPPI coverage zones over the radar image.

    No-op for products without coverage masks (e.g. CMAX, PPI). The masks
    are in the same grid orientation and extent as the radar field, so the
    overlay reuses its extent/transform with origin="lower".
    """
    hole, fallback, broken = _resolved_coverage_masks(product_data)
    if hole is None or (not hole.any() and not fallback.any() and not broken.any()):
        return
    ax.imshow(
        _coverage_hatch_texture(hole, fallback, broken),
        origin="lower",
        extent=radar_km_to_mercator_extent(radar_lon, radar_lat, product_data["extent"]),
        transform=map_crs,
        zorder=RADAR_IMAGE_ZORDER + 1,
        interpolation="nearest",
    )


def add_cappi_coverage_note(ax, product_data):
    """One-line hatch legend on the map itself, so the coverage marks are
    explained where they appear. The side panel only carries the numbers
    (its row spacing cannot hold a long definition -- verified 7 Dec 2026).
    Bottom-right, over the sea, with a white box so it reads over the
    basemap. Only the zones that actually occur are listed."""
    hole, fallback, broken = _resolved_coverage_masks(product_data)
    if hole is None or (not hole.any() and not fallback.any() and not broken.any()):
        return
    height_range = product_data.get("height_range_km", (float("nan"), float("nan")))
    height = height_range[0]
    is_pcappi = _is_pseudo_cappi(product_data)
    parts = []
    if hole.any():
        parts.append("grey hatch = no data (cone of silence)")
    if fallback.any():
        beam_word = "nearest beam" if is_pcappi else "lowest beam"
        parts.append(f"blue hatch = fallback ({beam_word}, not at {height:g} km)")
    if broken.any():
        parts.append("amber hatch = broken bracket (no interpolation)")
    ax.text(
        0.99,
        0.02,
        "  •  ".join(parts),
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=COVERAGE_NOTE_FONT_SIZE,
        color="black",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8, "pad": 2.0},
        zorder=RADAR_IMAGE_ZORDER + 2,
    )


def _resample_blockage_to_cartesian(
    blockage_2d,
    azimuth_centers_deg,
    range_centers_km,
    extent_km,
    grid_step_km=0.25,
):
    """Nearest-bin polar-to-Cartesian resample of a 2D blockage grid.

    Uncovered / NaN cells stay NaN (never smoothed or invented).
    """
    x_min, x_max, y_min, y_max = extent_km
    x_km = np.arange(x_min + 0.5 * grid_step_km, x_max, grid_step_km, dtype=float)
    y_km = np.arange(y_min + 0.5 * grid_step_km, y_max, grid_step_km, dtype=float)
    x_grid, y_grid = np.meshgrid(x_km, y_km)
    ground_range_km = np.hypot(x_grid, y_grid)
    azimuth_deg = (np.degrees(np.arctan2(x_grid, y_grid)) + 360.0) % 360.0

    az = np.mod(np.asarray(azimuth_centers_deg, dtype=float), 360.0)
    rng = np.asarray(range_centers_km, dtype=float)
    order_az = np.argsort(az, kind="stable")
    sorted_az = az[order_az]
    ext_az = np.concatenate(([sorted_az[-1] - 360.0], sorted_az, [sorted_az[0] + 360.0]))
    ext_idx = np.concatenate(([order_az[-1]], order_az, [order_az[0]]))
    pos_az = np.clip(np.searchsorted(ext_az, azimuth_deg), 1, ext_az.size - 1)
    row = np.where(
        azimuth_deg - ext_az[pos_az - 1] <= ext_az[pos_az] - azimuth_deg,
        ext_idx[pos_az - 1],
        ext_idx[pos_az],
    )

    order_rng = np.argsort(rng, kind="stable")
    sorted_rng = rng[order_rng]
    if sorted_rng.size == 1:
        col = np.full(ground_range_km.shape, order_rng[0], dtype=int)
        max_r = float(sorted_rng[0])
    else:
        pos_r = np.clip(np.searchsorted(sorted_rng, ground_range_km), 1, sorted_rng.size - 1)
        col = np.where(
            np.abs(ground_range_km - sorted_rng[pos_r - 1])
            <= np.abs(sorted_rng[pos_r] - ground_range_km),
            order_rng[pos_r - 1],
            order_rng[pos_r],
        )
        half_step = 0.5 * float(sorted_rng[-1] - sorted_rng[-2])
        max_r = float(sorted_rng[-1]) + half_step

    out = np.full(ground_range_km.shape, np.nan, dtype=float)
    in_range = ground_range_km <= max_r
    out[in_range] = blockage_2d[row[in_range], col[in_range]]
    return out


def add_blockage_hatch(
    ax,
    blockage_grid,
    azimuth_centers_deg,
    range_centers_km,
    radar_lon,
    radar_lat,
    map_crs,
    threshold=0.5,
):
    """Draw a subtle diagonal hatch ONLY where DEM beam blockage > ``threshold``.

    Follows the :func:`add_cappi_coverage_overlay` RGBA-texture pattern.
    Uncovered (NaN) cells and cells with blockage <= ``threshold`` (default 50%)
    stay completely transparent.
    """
    if blockage_grid is None:
        return
    arr = np.asarray(blockage_grid, dtype=float)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2 or arr.size == 0:
        return
    if not np.any(np.isfinite(arr) & (arr > threshold)):
        return

    extent_km = (-PLOT_RANGE_X_KM, PLOT_RANGE_X_KM, -PLOT_RANGE_Y_KM, PLOT_RANGE_Y_KM)
    cart = _resample_blockage_to_cartesian(
        arr, azimuth_centers_deg, range_centers_km, extent_km
    )
    blocked = np.isfinite(cart) & (cart > threshold)
    if not blocked.any():
        return

    rows = np.arange(blocked.shape[0])[:, None]
    cols = np.arange(blocked.shape[1])[None, :]
    stripe = ((rows + cols) % 9) < 2
    rgba = np.zeros((*blocked.shape, 4), dtype=float)
    rgba[blocked & stripe] = (0.55, 0.15, 0.15, 0.45)

    ax.imshow(
        rgba,
        origin="lower",
        extent=radar_km_to_mercator_extent(radar_lon, radar_lat, extent_km),
        transform=map_crs,
        zorder=RADAR_IMAGE_ZORDER + 1,
        interpolation="nearest",
    )


def _draw_beam_blockage_overlay(ax, product_data, beam_blockage, radar_lon, radar_lat, map_crs):
    """Unpack a static-map blockage dict and call :func:`add_blockage_hatch`."""
    if not isinstance(beam_blockage, dict):
        return
    grid = beam_blockage.get("beam_blockage")
    az = beam_blockage.get("azimuth_centers_deg")
    rng = beam_blockage.get("range_centers_km")
    if grid is None or az is None or rng is None:
        return
    arr = np.asarray(grid, dtype=float)
    if arr.ndim == 3:
        elevs = beam_blockage.get("elevations_deg")
        prod_elevs = product_data.get("elevations") or []
        if elevs is not None and len(prod_elevs) == 1:
            idx = int(np.argmin(np.abs(np.asarray(elevs, dtype=float) - float(prod_elevs[0]))))
            arr = arr[idx]
        else:
            arr = arr[0]
    add_blockage_hatch(ax, arr, az, rng, radar_lon, radar_lat, map_crs)


def make_product_colormap(product_data):
    return make_field_colormap(product_data)

def add_footer(fig):
    fig.text(
        FOOTER_X,
        FOOTER_Y,
        FOOTER_TEXT,
        ha="left",
        va="bottom",
        fontsize=FOOTER_FONT_SIZE,
        color=FOOTER_COLOR,
    )


def _lonlat_grids(x_km, y_km, radar_lon, radar_lat):
    """Longitude/latitude of every grid cell (azimuthal equidistant)."""
    ae_proj = (
        f"+proj=aeqd +lat_0={radar_lat} +lon_0={radar_lon} +R=6371000 +units=m +no_defs"
    )
    ae_to_lonlat = Transformer.from_proj(ae_proj, "epsg:4326", always_xy=True)
    x_grid, y_grid = np.meshgrid(
        np.asarray(x_km) * RANGE_UNIT_TO_METER,
        np.asarray(y_km) * RANGE_UNIT_TO_METER,
    )
    lon_grid, lat_grid = ae_to_lonlat.transform(x_grid, y_grid)
    return lon_grid, lat_grid


def _iso_start(time_label):
    """'2026-11-13 00:00:00Z-00:06:17Z UTC' -> '2026-11-13T00:00:00Z'."""
    try:
        date, clock = str(time_label).replace(" UTC", "").split()[:2]
        # The start clock may already carry a 'Z' (e.g. '00:00:00Z');
        # strip it before appending exactly one.
        start = clock.split('-', 1)[0].rstrip('Z')
        return f"{date}T{start}Z"
    except Exception:
        return str(time_label)


def save_product_netcdf(product_data, output_file):
    output_file.parent.mkdir(parents=True, exist_ok=True)
    variable_name = product_data.get("product_label", "PRODUCT").upper().replace(" ", "_")

    with Dataset(output_file, "w") as nc:
        nc.createDimension("y", product_data["field"].shape[0])
        nc.createDimension("x", product_data["field"].shape[1])

        x_var = nc.createVariable("x", "f4", ("x",))
        y_var = nc.createVariable("y", "f4", ("y",))
        product_var = nc.createVariable(
            variable_name,
            "f4",
            ("y", "x"),
            fill_value=-9999.0,
            zlib=True,
        )

        x_var[:] = product_data["x_km"]
        y_var[:] = product_data["y_km"]
        product_var[:] = product_data["field"].filled(-9999.0)

        x_var.units = "km"
        y_var.units = "km"
        x_var.long_name = "eastward distance from radar"
        y_var.long_name = "northward distance from radar"
        product_var.units = product_data.get("value_units", "native")
        product_var.long_name = product_data.get("product_label", variable_name)

        # Georeferencing (audit F-09): 2-D lon/lat on the azimuthal
        # equidistant grid centred on the radar, plus a CF grid_mapping,
        # so the file is placeable on a map without outside knowledge.
        radar_site = product_data["radar_site"]
        lon_grid, lat_grid = _lonlat_grids(
            product_data["x_km"], product_data["y_km"],
            radar_site["lon"], radar_site["lat"],
        )
        lon_var = nc.createVariable("lon", "f4", ("y", "x"))
        lat_var = nc.createVariable("lat", "f4", ("y", "x"))
        lon_var[:] = lon_grid
        lat_var[:] = lat_grid
        lon_var.units = "degrees_east"
        lat_var.units = "degrees_north"
        lon_var.long_name = "longitude"
        lat_var.long_name = "latitude"
        crs_var = nc.createVariable("crs", "i4", ())
        crs_var.grid_mapping_name = "azimuthal_equidistant"
        crs_var.longitude_of_projection_origin = float(radar_site["lon"])
        crs_var.latitude_of_projection_origin = float(radar_site["lat"])
        crs_var.semi_major_axis = 6371000.0
        crs_var.inverse_flattening = 0.0
        product_var.coordinates = "lat lon"
        product_var.grid_mapping = "crs"

        field_shape = product_data["field"].shape
        coverage_flag = product_data.get("coverage_flag")
        if coverage_flag is not None and np.shape(coverage_flag) == field_shape:
            cov_var = nc.createVariable(
                "coverage_flag",
                "u1",
                ("y", "x"),
                fill_value=np.uint8(COVERAGE_FLAG_NONE),
                zlib=True,
            )
            cov_var[:] = np.asarray(coverage_flag, dtype=np.uint8)
            cov_var.long_name = "CAPPI/PCAPPI vertical coverage provenance flag"
            cov_var.flag_values = np.array(COVERAGE_FLAG_VALUES, dtype=np.uint8)
            cov_var.flag_meanings = " ".join(COVERAGE_FLAG_MEANINGS)
            cov_var.coordinates = "lat lon"
            cov_var.grid_mapping = "crs"

        qc_flags = product_data.get("qc_flags")
        if qc_flags is None and product_data.get("_qc_flag_slices"):
            qc_flags = resample_qc_flags_to_grid(
                product_data["_qc_flag_slices"],
                product_data["x_km"],
                product_data["y_km"],
            )
        if qc_flags is not None and np.shape(qc_flags) == field_shape:
            # Omit fill_value so 0 (no QC flags / kept gate) is never masked.
            qcf_var = nc.createVariable("qc_flags", "u2", ("y", "x"), zlib=True)
            qcf_var[:] = np.asarray(qc_flags, dtype=np.uint16)
            qcf_var.long_name = "Polar QC rejection bitmask resampled to product grid"
            qcf_var.flag_masks = np.array(QC_FLAG_MASKS, dtype=np.uint16)
            qcf_var.flag_meanings = " ".join(QC_FLAG_MEANINGS)
            qcf_var.coordinates = "lat lon"
            qcf_var.grid_mapping = "crs"

        nc.Conventions = "CF-1.8"
        nc.software_version = get_version()
        nc.source_file = product_data.get("source_file", str(DATA_FILE))
        nc.product_type = product_data.get("product_label", variable_name)
        nc.grid_resolution_km = product_data["grid_resolution_km"]
        nc.elevations_degrees = ",".join(
            f"{value:g}" for value in product_data["elevations"]
        )
        nc.time = product_data["time_label"]
        nc.time_coverage_start = _iso_start(product_data["time_label"])
        nc.method = product_data.get(
            "method",
            product_data.get("product_definition",
                             "bilinear polar-to-Cartesian resampling"),
        )
        nc.range_x_km = CMAX_RANGE_X_KM
        nc.range_y_km = CMAX_RANGE_Y_KM
        nc.min_height_km = product_data["height_range_km"][0]
        nc.max_height_km = product_data["height_range_km"][1]
        nc.radar_name = product_data["radar_site"]["name"]
        nc.radar_latitude = product_data["radar_site"]["lat"]
        nc.radar_longitude = product_data["radar_site"]["lon"]
        qc = product_data.get("quality_control") or {}
        nc.qc_status = str(qc.get("status", "unknown"))
        if qc.get("gates_total"):
            nc.qc_removed_fraction = float(qc.get("removed_total", 0)) / float(qc["gates_total"])
        if "sector_ap_triggered" in qc:
            nc.qc_sector_ap_triggered = int(bool(qc["sector_ap_triggered"]))
        med_sqi = qc.get("sector_ap_median_sqi_05deg")
        if med_sqi is not None and np.isfinite(med_sqi):
            nc.qc_sector_ap_median_sqi_05deg = float(med_sqi)
        raw_peak = product_data.get(
            "peak_raw",
            product_data.get("peak_value", product_data.get("peak_dbz")),
        )
        if raw_peak is not None and np.isfinite(raw_peak):
            nc.peak_raw = float(raw_peak)
        display_peak = product_data.get("peak_display")
        if display_peak is not None and np.isfinite(display_peak):
            nc.peak_display = float(display_peak)


