import hashlib
import os
import pickle
from io import BytesIO
from pathlib import Path
from urllib.request import HTTPError, Request, URLError, urlopen

import cartopy
import cartopy.crs as ccrs
import cartopy.io.img_tiles as cimgt
import cartopy.io.shapereader as shpreader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as path_effects
from PIL import Image
import numpy as np
from pyproj import Geod, Transformer
from shapely.ops import unary_union

from radar_products.config import *  # noqa: F403

class ConfigurableTiles(cimgt.GoogleWTS):
    def _image_url(self, tile):
        x, y, z = tile
        return BASEMAP_TILE_URL.format(x=x, y=y, z=z)

    def get_image(self, tile):
        cached_file = None
        if self.cache_path is not None:
            filename = "_".join([str(i) for i in tile]) + ".npy"
            cached_file = self._cache_dir / filename

        if cached_file in self.cache:
            img = np.load(cached_file, allow_pickle=False)
            if is_cartopy_error_tile(img):
                cached_file.unlink(missing_ok=True)
                self.cache.discard(cached_file)
            else:
                return img, self.tileextent(tile), "lower"

        url = self._image_url(tile)
        try:
            request = Request(url, headers={"User-Agent": self.user_agent})
            with urlopen(request, timeout=20) as response:
                img = Image.open(BytesIO(response.read()))
            img = img.convert(self.desired_tile_form)
        except (HTTPError, URLError, TimeoutError) as err:
            print(f"{BASEMAP_TILE_PROVIDER} tile unavailable: {err}")
            img = Image.fromarray(
                np.full((256, 256, 3), (250, 250, 250), dtype=np.uint8)
            ).convert(self.desired_tile_form)
            return img, self.tileextent(tile), "lower"

        if cached_file is not None:
            np.save(cached_file, img, allow_pickle=False)
            self.cache.add(cached_file)

        return img, self.tileextent(tile), "lower"


def is_cartopy_error_tile(img):
    return (
        isinstance(img, np.ndarray)
        and img.shape == (256, 256, 3)
        and img.dtype == np.uint8
        and np.array_equal(img[0, 0], [250, 250, 250])
        and np.all(img == img[0, 0])
    )


def add_basemap_tiles(ax):
    BASEMAP_TILE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cartopy.config["cache_dir"] = str(BASEMAP_TILE_CACHE_DIR)
    tiler = ConfigurableTiles(
        user_agent=BASEMAP_TILE_USER_AGENT,
        cache=True,
    )
    ax.add_image(
        tiler,
        BASEMAP_TILE_ZOOM,
        interpolation=BASEMAP_TILE_INTERPOLATION,
        zorder=BASEMAP_TILE_ZORDER,
    )


def add_osm_attribution(ax):
    if not USE_BASEMAP_TILES:
        return

    ax.text(
        BASEMAP_ATTRIBUTION_X,
        BASEMAP_ATTRIBUTION_Y,
        BASEMAP_ATTRIBUTION_TEXT,
        transform=ax.transAxes,
        fontsize=BASEMAP_ATTRIBUTION_FONT_SIZE,
        ha="left",
        va="bottom",
        color="black",
        bbox={
            "facecolor": "white",
            "edgecolor": "none",
            "alpha": BASEMAP_ATTRIBUTION_BOX_ALPHA,
            "pad": BASEMAP_ATTRIBUTION_BOX_PAD,
        },
        zorder=BASEMAP_ATTRIBUTION_ZORDER,
    )


def add_kecamatan_overlay(
    ax, dark_labels=False, boundaries_from_kelurahan=False, show_boundaries=True
):
    """Draw kecamatan boundaries + labels. ``dark_labels`` inverts the label
    colours (dark text, white halo) for light backgrounds such as the
    village-rain choropleth; the default white text + dark halo is for the
    dark satellite basemap of CMAX/CAPPI. ``boundaries_from_kelurahan``
    dissolves the GADM kelurahan polygons into kecamatan boundaries instead
    of using the WADMPR file, so the lines follow the village edges and the
    basemap coastline instead of cutting through them. show_boundaries
    turns the boundary lines off for a single call (labels stay); the
    village-rain map uses it because the GADM coastline sits up to ~1.3 km
    inland of the Esri shoreline on the west coast, so the lines read as
    wrong against the basemap."""
    if not SHOW_KECAMATAN_LABELS and not (SHOW_KECAMATAN_BOUNDARIES and show_boundaries):
        return

    extent = ax.get_extent(ccrs.Mercator.GOOGLE)
    label_candidates = []
    bcolor, blw, balpha = _kecamatan_boundary_style(dark_labels)
    sources = []
    if boundaries_from_kelurahan:
        for shp_file in kelurahan_shp_files():
            if not shp_file.exists():
                continue
            sources.extend(load_dissolved_kecamatan_geometries(shp_file))
    else:
        for shp_file in kecamatan_shp_files():
            if not shp_file.exists():
                continue
            sources.extend(
                load_transformed_geometries(shp_file, KECAMATAN_NAME_FIELD)
            )

    for transformed, label in sources:
        if not intersects_extent(transformed.bounds, extent):
            continue

        if SHOW_KECAMATAN_BOUNDARIES and show_boundaries:
            ax.add_geometries(
                [transformed],
                crs=ccrs.Mercator.GOOGLE,
                facecolor="none",
                edgecolor=bcolor,
                linewidth=blw,
                alpha=balpha,
                zorder=KECAMATAN_BOUNDARY_ZORDER,
            )

        if SHOW_KECAMATAN_LABELS and label:
            point = transformed.representative_point()
            label_candidates.append((transformed.area, point.x, point.y, label))

    if SHOW_KECAMATAN_LABELS:
        ordered = order_kecamatan_label_candidates(label_candidates)
        pinned = [c for c in label_candidates if c[3] in KECAMATAN_LABEL_PINNED]
        # Keep the true representative point as the dot anchor: the label
        # position is the pinned offset, the anchor is where the name
        # actually points.
        shifted = []
        for area, x, y, label in ordered:
            lx, ly = _apply_pinned_offset(ax, x, y, label)
            shifted.append((area, lx, ly, label, (x, y)))
        placed_labels, state = add_non_overlapping_kecamatan_labels(
            ax, shifted, dark_labels=dark_labels
        )
        fallback = pinned_label_fallback(pinned, placed_labels)
        if fallback is not None:
            label, fx, fy = fallback
            add_non_overlapping_kecamatan_labels(
                ax, [(0.0, fx, fy, label)], state, dark_labels=dark_labels
            )


def _kecamatan_boundary_style(dark_labels=False):
    """Boundary style for the background: dark, thick lines on light
    backgrounds (village choropleth) so they read against the light-grey
    dry fill and stand apart from the thin grey kelurahan lines; light,
    thin lines on the dark satellite basemap of CMAX/CAPPI."""
    if dark_labels:
        return (
            KECAMATAN_BOUNDARY_DARK_COLOR,
            KECAMATAN_BOUNDARY_DARK_LINEWIDTH,
            KECAMATAN_BOUNDARY_DARK_ALPHA,
        )
    return (
        KECAMATAN_BOUNDARY_COLOR,
        KECAMATAN_BOUNDARY_LINEWIDTH,
        KECAMATAN_BOUNDARY_ALPHA,
    )


def _apply_pinned_offset(ax, x, y, label):
    """Shift a pinned label's anchor by KECAMATAN_LABEL_PINNED_OFFSETS_PX
    (display pixels, converted back to data coordinates). Returns (x, y)
    unchanged for labels without an offset."""
    dx, dy = KECAMATAN_LABEL_PINNED_OFFSETS_PX.get(label, (0, 0))
    if dx == 0 and dy == 0:
        return x, y
    cx, cy = ax.transData.transform((x, y))
    ix, iy = ax.transData.inverted().transform((cx + dx, cy + dy))
    return float(ix), float(iy)


def order_kecamatan_label_candidates(candidates):
    """Pinned labels first (in KECAMATAN_LABEL_PINNED order), then the rest
    largest-area first. Small urban kecamatan lose the area race and would
    otherwise never be labelled."""
    pinned = [c for c in candidates if c[3] in KECAMATAN_LABEL_PINNED]
    pinned.sort(key=lambda c: KECAMATAN_LABEL_PINNED.index(c[3]))
    rest = [c for c in candidates if c[3] not in KECAMATAN_LABEL_PINNED]
    rest.sort(reverse=True)
    return pinned + rest


def pinned_label_fallback(pinned_candidates, placed_labels):
    """If none of the pinned names got placed (they cluster within a few km
    and collide with each other), return (label, x, y) for one city label
    at their centroid, else None."""
    if not pinned_candidates:
        return None
    if any(label in placed_labels for _, _, _, label in pinned_candidates):
        return None
    xs = [c[1] for c in pinned_candidates]
    ys = [c[2] for c in pinned_candidates]
    return (
        KECAMATAN_LABEL_PINNED_FALLBACK,
        sum(xs) / len(xs),
        sum(ys) / len(ys),
    )


def add_kelurahan_overlay(ax):
    if not SHOW_KELURAHAN_BOUNDARIES:
        return

    extent = ax.get_extent(ccrs.Mercator.GOOGLE)
    for shp_file in kelurahan_shp_files():
        if not shp_file.exists():
            continue

        for transformed, _label in load_transformed_geometries(shp_file):
            if not intersects_extent(transformed.bounds, extent):
                continue

            ax.add_geometries(
                [transformed],
                crs=ccrs.Mercator.GOOGLE,
                facecolor="none",
                edgecolor=KELURAHAN_BOUNDARY_COLOR,
                linewidth=KELURAHAN_BOUNDARY_LINEWIDTH,
                alpha=KELURAHAN_BOUNDARY_ALPHA,
                zorder=KELURAHAN_BOUNDARY_ZORDER,
            )


def kelurahan_shp_files():
    if isinstance(KELURAHAN_SHP_FILES, (str, os.PathLike)):
        return [KELURAHAN_SHP_FILES]
    return KELURAHAN_SHP_FILES


def kecamatan_shp_files():
    if isinstance(KECAMATAN_SHP_FILES, (str, os.PathLike)):
        return [KECAMATAN_SHP_FILES]
    return KECAMATAN_SHP_FILES


def add_non_overlapping_kecamatan_labels(ax, candidates, state=None, dark_labels=False):
    """Place labels from pre-ordered candidates, skipping any that would
    collide with an already placed label or exceed KECAMATAN_LABEL_MAX_COUNT.

    Candidates are (area, x, y, label) tuples, or (area, x, y, label,
    anchor) where anchor is the true representative point and (x, y) is
    the (possibly offset) label position. Each placed label gets a dot at
    its anchor, with the text sitting above the dot so the dot stays
    visible; a leader line ties the dot to the text when the label was
    pushed further than KECAMATAN_LABEL_LEADER_MIN_PX from its anchor.

    Returns (placed_labels, state); pass ``state`` back in to place a
    fallback label afterwards under the same collision rules.
    """
    axes_bbox = ax.get_window_extent()
    if state is None:
        placed_bboxes, placed_points, grid_counts = [], [], {}
    else:
        placed_bboxes, placed_points, grid_counts = state
    placed_labels = []
    for cand in candidates:
        if len(cand) > 4:
            _, x, y, label, anchor = cand
        else:
            _, x, y, label = cand
            anchor = (x, y)
        if len(placed_bboxes) >= KECAMATAN_LABEL_MAX_COUNT:
            break

        center = ax.transData.transform((x, y))
        text_center = (
            center[0],
            center[1] + KECAMATAN_LABEL_DOT_OFFSET_PX,
        )
        grid_key = label_grid_key(text_center, axes_bbox)
        if grid_counts.get(grid_key, 0) >= KECAMATAN_LABEL_MAX_PER_GRID_CELL:
            continue

        if any(point_distance_px(text_center, point) < KECAMATAN_LABEL_MIN_DISTANCE_PX for point in placed_points):
            continue

        bbox = estimate_text_bbox_px(text_center, label, ax.figure.dpi)
        if not bbox_inside_axes(bbox, axes_bbox):
            continue
        if any(bboxes_overlap(bbox, placed) for placed in placed_bboxes):
            continue

        placed_bboxes.append(bbox)
        placed_points.append(text_center)
        grid_counts[grid_key] = grid_counts.get(grid_key, 0) + 1
        placed_labels.append(label)
        tx, ty = ax.transData.inverted().transform(text_center)
        # Leader first, so the text halo covers its end; the dot last, so
        # it sits crisp on top.
        anchor_center = ax.transData.transform(anchor)
        if point_distance_px(anchor_center, text_center) > KECAMATAN_LABEL_LEADER_MIN_PX:
            _draw_kecamatan_label_leader(
                ax, anchor[0], anchor[1], tx, ty, dark_labels=dark_labels
            )
        _draw_kecamatan_label(ax, tx, ty, label, dark_labels=dark_labels)
        _draw_kecamatan_label_dot(ax, anchor[0], anchor[1], dark_labels=dark_labels)
    return placed_labels, (placed_bboxes, placed_points, grid_counts)


def _draw_kecamatan_label_dot(ax, x, y, dark_labels=False):
    """A dot at the kecamatan's representative point, so the name can be
    tied to its place instead of floating. Colours mirror the label: dark
    dot + white edge on light backgrounds, white dot + dark edge on the
    dark satellite basemap."""
    face = KECAMATAN_LABEL_OUTLINE_COLOR if dark_labels else KECAMATAN_LABEL_COLOR
    edge = "white" if dark_labels else KECAMATAN_LABEL_OUTLINE_COLOR
    ax.plot(
        [x],
        [y],
        marker="o",
        markersize=KECAMATAN_LABEL_DOT_SIZE,
        markerfacecolor=face,
        markeredgecolor=edge,
        markeredgewidth=0.8,
        linestyle="None",
        transform=ccrs.Mercator.GOOGLE,
        zorder=KECAMATAN_LABEL_ZORDER,
    )


def _draw_kecamatan_label_leader(ax, x1, y1, x2, y2, dark_labels=False):
    """Thin line from the anchor dot to the label, only when the label was
    pushed away from its place (pinned offsets)."""
    color = KECAMATAN_LABEL_OUTLINE_COLOR if dark_labels else KECAMATAN_LABEL_COLOR
    ax.plot(
        [x1, x2],
        [y1, y2],
        color=color,
        linewidth=KECAMATAN_LABEL_LEADER_LINEWIDTH,
        alpha=0.8,
        linestyle="-",
        transform=ccrs.Mercator.GOOGLE,
        zorder=KECAMATAN_LABEL_ZORDER,
    )


def _draw_kecamatan_label(ax, x, y, label, dark_labels=False):
    # Dark labels invert the colours: dark text with a white halo, so the
    # names stay readable on the light choropleth instead of reading black.
    text_color = KECAMATAN_LABEL_OUTLINE_COLOR if dark_labels else KECAMATAN_LABEL_COLOR
    halo_color = "white" if dark_labels else KECAMATAN_LABEL_OUTLINE_COLOR
    text = ax.text(
        x,
        y,
        label,
        transform=ccrs.Mercator.GOOGLE,
        ha="center",
        va="center",
        fontsize=KECAMATAN_LABEL_FONT_SIZE,
        color=text_color,
        alpha=KECAMATAN_LABEL_ALPHA,
        zorder=KECAMATAN_LABEL_ZORDER,
    )
    text.set_path_effects(
        [
            path_effects.Stroke(
                linewidth=KECAMATAN_LABEL_OUTLINE_WIDTH,
                foreground=halo_color,
            ),
            path_effects.Normal(),
        ]
    )


def estimate_text_bbox_px(center, label, figure_dpi):
    center_x, center_y = center
    font_px = KECAMATAN_LABEL_FONT_SIZE * figure_dpi / 72
    width = max(1, len(label)) * font_px * 0.6
    height = font_px * 1.4
    padding = KECAMATAN_LABEL_COLLISION_PADDING_PX
    return (
        center_x - width / 2 - padding,
        center_y - height / 2 - padding,
        center_x + width / 2 + padding,
        center_y + height / 2 + padding,
    )


def bboxes_overlap(a, b):
    return not (a[2] < b[0] or a[0] > b[2] or a[3] < b[1] or a[1] > b[3])


def bbox_inside_axes(bbox, axes_bbox):
    return (
        bbox[0] >= axes_bbox.x0
        and bbox[1] >= axes_bbox.y0
        and bbox[2] <= axes_bbox.x1
        and bbox[3] <= axes_bbox.y1
    )


def label_grid_key(center, axes_bbox):
    rel_x = max(0, center[0] - axes_bbox.x0)
    rel_y = max(0, center[1] - axes_bbox.y0)
    return (
        int(rel_x // KECAMATAN_LABEL_GRID_CELL_PX),
        int(rel_y // KECAMATAN_LABEL_GRID_CELL_PX),
    )


def point_distance_px(a, b):
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


# One shared EPSG:4326 -> EPSG:3857 transformer: constructing one per geometry
# (as the old transform_geometry_to_mercator did) wasted most of the overlay
# time on repeated pyproj setup.
_MERCATOR_TRANSFORMER = Transformer.from_proj("epsg:4326", "epsg:3857", always_xy=True)


def transform_geometry_to_mercator(geometry):
    from shapely.ops import transform as shapely_transform

    return shapely_transform(_MERCATOR_TRANSFORMER.transform, geometry)


def _geometry_cache_path(shp_file):
    digest = hashlib.sha256(str(shp_file).encode("utf-8")).hexdigest()[:16]
    return GEOMETRY_CACHE_DIR / f"{shp_file.stem}-{digest}.pkl"


def _geometry_cache_key(shp_file):
    stat = shp_file.stat()
    return {
        "version": GEOMETRY_CACHE_VERSION,
        "path": str(shp_file),
        "mtime_ns": stat.st_mtime_ns,
        "size": stat.st_size,
    }


def _load_geometry_cache(cache_file, key):
    try:
        with open(cache_file, "rb") as fh:
            payload = pickle.load(fh)
    except (OSError, pickle.PickleError, EOFError, ValueError):
        return None
    if not isinstance(payload, dict) or payload.get("key") != key:
        return None
    items = payload.get("items")
    if not isinstance(items, list):
        return None
    return items


def _save_geometry_cache(cache_file, key, items):
    try:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        tmp_file = cache_file.with_suffix(".tmp.pkl")
        with open(tmp_file, "wb") as fh:
            pickle.dump({"key": key, "items": items}, fh, protocol=5)
        os.replace(tmp_file, cache_file)
    except OSError:
        pass


def load_transformed_geometries(shp_file, name_field=None):
    """Return [(transformed_geometry, label_or_None), ...] for a shapefile.

    Transformed (EPSG:3857) geometries are cached on disk keyed on the
    shapefile's path + mtime + size, so repeat renders skip the shapefile
    parse + per-polygon Mercator transform. Any cache failure (missing,
    stale, corrupt, unwritable) falls back to direct computation.
    """
    items = None
    cache_file = None
    key = None
    if GEOMETRY_CACHE_ENABLED:
        try:
            key = _geometry_cache_key(shp_file)
            cache_file = _geometry_cache_path(shp_file)
            items = _load_geometry_cache(cache_file, key)
        except OSError:
            items = None
            cache_file = None
            key = None
    if items is None:
        items = []
        reader = shpreader.Reader(str(shp_file))
        for record in reader.records():
            geometry = record.geometry
            if geometry is None:
                continue
            label = None
            if name_field is not None:
                label = str(record.attributes.get(name_field, "")).strip() or None
            items.append((transform_geometry_to_mercator(geometry), label))
        if cache_file is not None and key is not None:
            _save_geometry_cache(cache_file, key, items)
    return items


# GADM level-4 fields that carry the kecamatan a village belongs to.
GADM_KABUPATEN_FIELD = "NAME_2"
GADM_KECAMATAN_FIELD = "NAME_3"

# GADM spellings that differ from the administrative name used elsewhere.
DISSOLVED_KECAMATAN_LABEL_FIXES = {"Kampunglaut": "Kampung Laut"}


def _dissolved_kecamatan_cache_path(shp_file):
    digest = hashlib.sha256(str(shp_file).encode("utf-8")).hexdigest()[:16]
    return GEOMETRY_CACHE_DIR / f"{shp_file.stem}-{digest}-dissolved-kecamatan.pkl"


def load_dissolved_kecamatan_geometries(shp_file):
    """Return [(dissolved_geometry, kecamatan_label), ...] for a GADM
    level-4 (kelurahan) shapefile, dissolving the villages of each
    kecamatan into one polygon.

    The WADMPR kecamatan file and the GADM kelurahan file are different
    datasets: their shared borders disagree by up to ~3 km (Cilacap
    Selatan, Kawunganten), so a WADMPR boundary cuts through villages and
    misses the basemap coastline. Dissolving the villages makes the
    kecamatan line follow the kelurahan edges exactly, and the coastline
    follow the same shoreline the village fills already match. Cached on
    disk like load_transformed_geometries; any cache failure falls back
    to direct computation.
    """
    items = None
    cache_file = None
    key = None
    if GEOMETRY_CACHE_ENABLED:
        try:
            key = _geometry_cache_key(shp_file)
            cache_file = _dissolved_kecamatan_cache_path(shp_file)
            items = _load_geometry_cache(cache_file, key)
        except OSError:
            items = None
            cache_file = None
            key = None
    if items is None:
        groups = {}
        reader = shpreader.Reader(str(shp_file))
        for record in reader.records():
            geometry = record.geometry
            if geometry is None:
                continue
            attrs = record.attributes
            kab = str(attrs.get(GADM_KABUPATEN_FIELD, "")).strip()
            kec = str(attrs.get(GADM_KECAMATAN_FIELD, "")).strip()
            if not kec:
                continue
            label = DISSOLVED_KECAMATAN_LABEL_FIXES.get(kec, kec)
            groups.setdefault((kab, label), []).append(
                transform_geometry_to_mercator(geometry)
            )
        items = [
            (unary_union(geoms), label)
            for (kab, label), geoms in sorted(groups.items())
        ]
        if cache_file is not None and key is not None:
            _save_geometry_cache(cache_file, key, items)
    return items


def intersects_extent(bounds, extent):
    min_x, min_y, max_x, max_y = bounds
    extent_min_x, extent_max_x, extent_min_y, extent_max_y = extent
    return not (
        max_x < extent_min_x
        or min_x > extent_max_x
        or max_y < extent_min_y
        or min_y > extent_max_y
    )


def add_map_guides(ax, radar_lon, radar_lat, show_range_ring_labels=True):
    plate_carree = ccrs.PlateCarree()
    gridlines = ax.gridlines(
        crs=plate_carree,
        draw_labels=True,
        linewidth=GRIDLINE_LINEWIDTH,
        color=GRIDLINE_COLOR,
        alpha=GRIDLINE_ALPHA,
        linestyle=GRIDLINE_STYLE,
    )
    gridlines.top_labels = False
    gridlines.right_labels = False
    gridlines.xlabel_style = {"size": GRIDLINE_LABEL_FONT_SIZE}
    gridlines.ylabel_style = {"size": GRIDLINE_LABEL_FONT_SIZE}

    wgs84_to_3857 = Transformer.from_proj("epsg:4326", "epsg:3857", always_xy=True)
    radar_x, radar_y = wgs84_to_3857.transform(radar_lon, radar_lat)
    ax.plot(
        radar_x,
        radar_y,
        marker="o",
        markersize=RADAR_MARKER_SIZE,
        markerfacecolor=RADAR_MARKER_FACE_COLOR,
        markeredgecolor=RADAR_MARKER_EDGE_COLOR,
        markeredgewidth=RADAR_MARKER_EDGE_WIDTH,
        transform=ccrs.Mercator.GOOGLE,
        zorder=RADAR_MARKER_ZORDER,
    )
    if SHOW_RANGE_RINGS:
        add_range_rings(ax, radar_lon, radar_lat, show_labels=show_range_ring_labels)
    add_scale_bar(ax)


def add_range_rings(ax, radar_lon, radar_lat, show_labels=True):
    geod = Geod(ellps="WGS84")
    bearings = np.linspace(0, 360, 145)
    for radius_km in RANGE_RING_RADII_KM:
        lons, lats, _ = geod.fwd(
            np.full_like(bearings, radar_lon),
            np.full_like(bearings, radar_lat),
            bearings,
            np.full_like(bearings, radius_km * 1000.0),
        )
        ax.plot(
            lons, lats,
            transform=ccrs.PlateCarree(),
            color=RANGE_RING_COLOR,
            linewidth=RANGE_RING_LINEWIDTH,
            alpha=RANGE_RING_ALPHA,
            linestyle=":",
            zorder=RADAR_MARKER_ZORDER - 1,
        )
        # Ring labels sit due east of the radar, where they occlude kecamatan
        # labels on the village map; callers there pass show_labels=False
        # (the scale bar still gives the distance reference).
        if not show_labels:
            continue
        label_lon, label_lat, _ = geod.fwd(radar_lon, radar_lat, 90, radius_km * 1000.0)
        ax.text(
            label_lon, label_lat, f"{radius_km:g} km",
            transform=ccrs.PlateCarree(),
            fontsize=RANGE_RING_LABEL_FONT_SIZE,
            color=RANGE_RING_COLOR,
            ha="left", va="bottom",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.55, "pad": 0.5},
            zorder=RADAR_MARKER_ZORDER + 1,
        )


def add_scale_bar(ax):
    x0 = SCALE_BAR_X
    x1 = x0 + SCALE_BAR_WIDTH_AXES
    y = SCALE_BAR_Y
    ax.plot([x0, x1], [y, y], transform=ax.transAxes, color=SCALE_BAR_COLOR, linewidth=SCALE_BAR_LINEWIDTH, zorder=RADAR_MARKER_ZORDER + 1)
    ax.plot([x0, x0], [y - 0.012, y + 0.012], transform=ax.transAxes, color=SCALE_BAR_COLOR, linewidth=SCALE_BAR_LINEWIDTH, zorder=RADAR_MARKER_ZORDER + 1)
    ax.plot([x1, x1], [y - 0.012, y + 0.012], transform=ax.transAxes, color=SCALE_BAR_COLOR, linewidth=SCALE_BAR_LINEWIDTH, zorder=RADAR_MARKER_ZORDER + 1)
    ax.text((x0 + x1) / 2, y + 0.018, f"{SCALE_BAR_KM:g} km", transform=ax.transAxes, ha="center", va="bottom", fontsize=SCALE_BAR_FONT_SIZE, color=SCALE_BAR_COLOR, bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.65, "pad": 0.8}, zorder=RADAR_MARKER_ZORDER + 1)
