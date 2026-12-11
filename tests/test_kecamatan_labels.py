"""Kecamatan labels and boundaries must stay readable over dark satellite basemap imagery."""

from matplotlib.colors import to_rgb

from radar_products.config import (
    KECAMATAN_BOUNDARY_ALPHA,
    KECAMATAN_BOUNDARY_COLOR,
    KECAMATAN_BOUNDARY_LINEWIDTH,
    KECAMATAN_LABEL_ALPHA,
    KECAMATAN_LABEL_COLOR,
    KECAMATAN_LABEL_FONT_SIZE,
    KECAMATAN_LABEL_OUTLINE_COLOR,
    KECAMATAN_LABEL_OUTLINE_WIDTH,
    KECAMATAN_LABEL_PINNED,
    KECAMATAN_LABEL_PINNED_FALLBACK,
    KELURAHAN_BOUNDARY_COLOR,
    KELURAHAN_BOUNDARY_LINEWIDTH,
    SHOW_KECAMATAN_BOUNDARIES,
)
from radar_products.map_layers import (
    add_non_overlapping_kecamatan_labels,
    order_kecamatan_label_candidates,
    pinned_label_fallback,
)


def _luminance(color):
    r, g, b = to_rgb(color)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def test_kecamatan_labels_readable_over_satellite():
    assert KECAMATAN_LABEL_FONT_SIZE >= 5.0
    assert KECAMATAN_LABEL_ALPHA >= 0.9
    assert KECAMATAN_LABEL_OUTLINE_WIDTH >= 2.0
    # Light text on dark imagery, dark halo so it also reads over bright echo.
    assert _luminance(KECAMATAN_LABEL_COLOR) > 0.8
    assert _luminance(KECAMATAN_LABEL_OUTLINE_COLOR) < 0.2


def test_kecamatan_boundaries_visible_over_satellite():
    assert SHOW_KECAMATAN_BOUNDARIES
    assert KECAMATAN_BOUNDARY_LINEWIDTH >= 0.5
    assert KECAMATAN_BOUNDARY_ALPHA >= 0.5
    # Light lines on dark satellite imagery.
    assert _luminance(KECAMATAN_BOUNDARY_COLOR) > 0.8


def test_pinned_labels_are_the_purwokerto_kecamatan():
    assert KECAMATAN_LABEL_PINNED == (
        "Purwokerto Barat",
        "Purwokerto Timur",
        "Purwokerto Selatan",
        "Purwokerto Utara",
    )
    assert KECAMATAN_LABEL_PINNED_FALLBACK == "Purwokerto"


def test_order_kecamatan_label_candidates_pinned_first():
    candidates = [
        (10.0, 0.0, 0.0, "Cilongok"),
        (0.001, 1.0, 1.0, "Purwokerto Utara"),
        (5.0, 2.0, 2.0, "Sumbang"),
    ]
    ordered = order_kecamatan_label_candidates(candidates)
    assert [c[3] for c in ordered] == ["Purwokerto Utara", "Cilongok", "Sumbang"]


def test_pinned_label_fallback_centroid():
    pinned = [
        (0.001, 0.0, 0.0, "Purwokerto Barat"),
        (0.001, 2.0, 2.0, "Purwokerto Timur"),
    ]
    assert pinned_label_fallback(pinned, []) == ("Purwokerto", 1.0, 1.0)
    # One pinned name placed is enough: no fallback.
    assert pinned_label_fallback(pinned, ["Purwokerto Barat"]) is None
    assert pinned_label_fallback([], []) is None


def test_dissolved_kecamatan_boundaries(monkeypatch, tmp_path):
    """Dissolving the GADM villages of each kecamatan must give the same
    kecamatan the WADMPR file has (same names, similar area), so the
    village map can draw its kecamatan lines from the villages instead of
    from the disagreeing WADMPR dataset."""
    import cartopy.crs as ccrs
    import matplotlib

    matplotlib.use("Agg")

    from radar_products import map_layers
    from radar_products.config import KECAMATAN_NAME_FIELD

    monkeypatch.setattr(map_layers, "GEOMETRY_CACHE_DIR", tmp_path)
    kelurahan_file = map_layers.kelurahan_shp_files()[0]
    dissolved = map_layers.load_dissolved_kecamatan_geometries(kelurahan_file)
    labels = [label for _, label in dissolved]
    assert "Kampung Laut" in labels  # GADM spells it "Kampunglaut"
    assert "Purwokerto Barat" in labels
    assert "Cilacap Selatan" in labels
    assert len(dissolved) > 100

    # The dissolve must give the same kecamatan, not garbage: the dissolved
    # polygon must contain ~all of the WADMPR polygon (same place), even
    # though the areas differ by ~10% — that difference IS the bug being
    # fixed: WADMPR draws the coastline inland, missing coastal land that
    # the villages and the basemap show as land.
    dissolved_geom = next(
        geom for geom, label in dissolved if label == "Cilacap Selatan"
    )
    # WADMPR spells it "Cilacap selatan", lowercase second word.
    wadmpr = dict(
        (label, geom)
        for geom, label in map_layers.load_transformed_geometries(
            map_layers.kecamatan_shp_files()[0], KECAMATAN_NAME_FIELD
        )
    )
    wadmpr_geom = wadmpr["Cilacap selatan"]
    wadmpr_area = wadmpr_geom.area
    dissolved_area = dissolved_geom.area
    assert abs(dissolved_area - wadmpr_area) / wadmpr_area < 0.15
    assert dissolved_geom.intersection(wadmpr_geom).area / wadmpr_area > 0.95


def test_village_map_overlay_uses_dissolved_boundaries(monkeypatch):
    """boundaries_from_kelurahan=True must draw the dissolved geometries,
    not the WADMPR file."""
    import cartopy.crs as ccrs
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from shapely.geometry import box

    from radar_products import map_layers

    mercator = ccrs.Mercator.GOOGLE
    cx, cy = mercator.transform_point(109.036642, -7.63541, ccrs.PlateCarree())
    monkeypatch.setattr(
        map_layers,
        "load_dissolved_kecamatan_geometries",
        lambda shp_file: [(box(cx - 1000, cy - 1000, cx + 1000, cy + 1000), "Testkecamatan")],
    )
    fig = plt.figure(figsize=(10.8, 19.2), dpi=100)
    ax = fig.add_subplot(1, 1, 1, projection=mercator)
    ax.set_xlim(cx - 80_000, cx + 80_000)
    ax.set_ylim(cy - 90_000, cy + 90_000)
    fig.canvas.draw()
    map_layers.add_kecamatan_overlay(ax, dark_labels=True, boundaries_from_kelurahan=True)
    assert "Testkecamatan" in [t.get_text() for t in ax.texts]
    plt.close(fig)


def test_kecamatan_label_dot_marks_the_anchor():
    """Every placed label gets a dot at its kecamatan's representative
    point, with the text sitting above the dot so the dot stays visible
    and the name can be tied to its place."""
    import cartopy.crs as ccrs
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mercator = ccrs.Mercator.GOOGLE
    cx, cy = mercator.transform_point(109.036642, -7.63541, ccrs.PlateCarree())
    fig = plt.figure(figsize=(10.8, 19.2), dpi=100)
    ax = fig.add_subplot(1, 1, 1, projection=mercator)
    ax.set_xlim(cx - 80_000, cx + 80_000)
    ax.set_ylim(cy - 90_000, cy + 90_000)
    fig.canvas.draw()
    labels, _ = add_non_overlapping_kecamatan_labels(
        ax, [(10.0, cx, cy, "Cilongok")]
    )
    assert labels == ["Cilongok"]
    dots = [ln for ln in ax.lines if ln.get_marker() == "o"]
    assert len(dots) == 1
    assert float(dots[0].get_xdata()[0]) == cx
    assert float(dots[0].get_ydata()[0]) == cy
    # Text sits above the dot, not on top of it.
    assert ax.texts[0].get_position()[1] > cy
    # No leader: the label is at its anchor, the dot is just below it.
    leaders = [
        ln
        for ln in ax.lines
        if ln.get_linestyle() == "-" and ln.get_marker() in ("", "None")
    ]
    assert leaders == []
    plt.close(fig)


def test_pinned_label_gets_a_leader_line():
    """A label pushed away from its anchor (pinned offset) gets a leader
    line from the dot to the text; a label at its anchor does not."""
    import cartopy.crs as ccrs
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mercator = ccrs.Mercator.GOOGLE
    cx, cy = mercator.transform_point(109.036642, -7.63541, ccrs.PlateCarree())
    fig = plt.figure(figsize=(10.8, 19.2), dpi=100)
    ax = fig.add_subplot(1, 1, 1, projection=mercator)
    ax.set_xlim(cx - 80_000, cx + 80_000)
    ax.set_ylim(cy - 90_000, cy + 90_000)
    fig.canvas.draw()
    # Label position 45 px east of its anchor (the Purwokerto Timur push).
    width_px = ax.get_window_extent().width
    dx_data = 45.0 * 160_000 / width_px
    labels, _ = add_non_overlapping_kecamatan_labels(
        ax, [(10.0, cx + dx_data, cy, "Purwokerto Timur", (cx, cy))]
    )
    assert labels == ["Purwokerto Timur"]
    leaders = [
        ln
        for ln in ax.lines
        if ln.get_linestyle() == "-" and ln.get_marker() in ("", "None")
    ]
    assert len(leaders) == 1
    assert float(leaders[0].get_xdata()[0]) == cx
    assert float(leaders[0].get_ydata()[0]) == cy
    dots = [ln for ln in ax.lines if ln.get_marker() == "o"]
    assert len(dots) == 1
    assert float(dots[0].get_xdata()[0]) == cx
    plt.close(fig)


def test_kecamatan_boundary_style_differs_by_background():
    """On the light village choropleth the kecamatan boundary is a dark,
    thick line, so it reads against the dry fill and stands apart from the
    thin grey kelurahan lines; on the dark basemap it stays light and thin."""
    from radar_products.map_layers import _kecamatan_boundary_style

    light = _kecamatan_boundary_style(dark_labels=True)
    dark = _kecamatan_boundary_style(dark_labels=False)
    assert light != dark
    assert _luminance(light[0]) < 0.2
    assert light[1] > dark[1]
    assert _luminance(dark[0]) > 0.8
    assert light[0] != KELURAHAN_BOUNDARY_COLOR
    assert light[1] > KELURAHAN_BOUNDARY_LINEWIDTH


def test_dark_kecamatan_labels_invert_colours():
    """On a light background (village choropleth) the labels must be dark
    text with a white halo; the default is white text with a dark halo for
    the dark satellite basemap of CMAX/CAPPI."""
    import cartopy.crs as ccrs
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from radar_products import map_layers

    fig = plt.figure()
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.Mercator.GOOGLE)
    map_layers._draw_kecamatan_label(ax, 0, 0, "Gelap", dark_labels=True)
    dark_text = ax.texts[-1]
    assert dark_text.get_color() == map_layers.KECAMATAN_LABEL_OUTLINE_COLOR
    assert dark_text.get_path_effects()[0]._gc.get("foreground") == "white"
    map_layers._draw_kecamatan_label(ax, 0, 0, "Terang")
    light_text = ax.texts[-1]
    assert light_text.get_color() == map_layers.KECAMATAN_LABEL_COLOR
    assert (
        light_text.get_path_effects()[0]._gc.get("foreground")
        == map_layers.KECAMATAN_LABEL_OUTLINE_COLOR
    )
    plt.close(fig)


def test_range_ring_labels_can_be_hidden():
    """The village map hides the ring labels (their white boxes sit due east
    of the radar and occlude kecamatan labels); CMAX/CAPPI keep all three."""
    import cartopy.crs as ccrs
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from radar_products.map_layers import add_range_rings

    fig = plt.figure()
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.Mercator.GOOGLE)
    add_range_rings(ax, 109.036642, -7.63541, show_labels=False)
    assert len(ax.texts) == 0
    add_range_rings(ax, 109.036642, -7.63541)
    assert [t.get_text() for t in ax.texts] == ["25 km", "50 km", "75 km"]
    plt.close(fig)


def test_pinned_offsets_place_all_four_clustered_labels(monkeypatch):
    """The four Purwokerto representative points sit ~23 px apart while each
    name is ~80 px wide, so without the pinned offsets all but one collide
    and drop. With offsets, all four must be placed."""
    import cartopy.crs as ccrs
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from radar_products import map_layers

    mercator = ccrs.Mercator.GOOGLE
    cx, cy = mercator.transform_point(109.036642, -7.63541, ccrs.PlateCarree())
    fig = plt.figure(figsize=(10.8, 19.2), dpi=100)
    ax = fig.add_subplot(1, 1, 1, projection=mercator)
    ax.set_xlim(cx - 80_000, cx + 80_000)
    ax.set_ylim(cy - 90_000, cy + 90_000)
    fig.canvas.draw()
    bbox = ax.get_window_extent()
    cx0, cy0 = bbox.x0 + bbox.width / 2, bbox.y0 + bbox.height / 2
    # Cluster centres as measured on the story render (px from cluster centre).
    centers = {
        "Purwokerto Barat": (cx0, cy0),
        "Purwokerto Timur": (cx0 + 23, cy0 + 1),
        "Purwokerto Selatan": (cx0 + 20, cy0 - 22),
        "Purwokerto Utara": (cx0 + 17, cy0 + 17),
    }
    candidates = []
    for label, (px, py) in centers.items():
        x, y = ax.transData.inverted().transform((px, py))
        candidates.append((0.001, float(x), float(y), label))
    ordered = order_kecamatan_label_candidates(candidates)
    shifted = [
        (area, *map_layers._apply_pinned_offset(ax, x, y, label), label)
        for area, x, y, label in ordered
    ]
    placed, _ = add_non_overlapping_kecamatan_labels(ax, shifted)
    assert set(placed) == set(centers)
    plt.close(fig)

    # Negative control: without offsets, the cluster collides and at least
    # one name drops.
    fig = plt.figure(figsize=(10.8, 19.2), dpi=100)
    ax = fig.add_subplot(1, 1, 1, projection=mercator)
    ax.set_xlim(cx - 80_000, cx + 80_000)
    ax.set_ylim(cy - 90_000, cy + 90_000)
    fig.canvas.draw()
    placed_raw, _ = add_non_overlapping_kecamatan_labels(
        ax, order_kecamatan_label_candidates(candidates)
    )
    assert len(placed_raw) < len(centers)
    plt.close(fig)


def test_pinned_small_label_survives_label_cap(monkeypatch):
    """A tiny pinned label must be placed even when the label cap would
    otherwise drop it: without pinning it sorts last (smallest area) and
    the cap cuts it off."""
    import cartopy.crs as ccrs
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from radar_products import map_layers

    monkeypatch.setattr(map_layers, "KECAMATAN_LABEL_MAX_COUNT", 5)
    mercator = ccrs.Mercator.GOOGLE
    cx, cy = mercator.transform_point(109.036642, -7.63541, ccrs.PlateCarree())

    big = []
    for i in range(10):
        big.append((10.0 - 0.1 * i, cx - 70_000 + i * 7_368, cy - 50_000, f"Big{i}"))
    pinned = (0.001, cx + 60_000, cy + 45_000, "Purwokerto Utara")
    candidates = big + [pinned]

    fig = plt.figure(figsize=(10.8, 19.2), dpi=100)
    ax = fig.add_subplot(1, 1, 1, projection=mercator)
    ax.set_xlim(cx - 80_000, cx + 80_000)
    ax.set_ylim(cy - 60_000, cy + 60_000)
    fig.canvas.draw()
    ordered = order_kecamatan_label_candidates(candidates)
    placed, _ = add_non_overlapping_kecamatan_labels(ax, ordered)
    assert "Purwokerto Utara" in placed
    plt.close(fig)

    # Negative control: raw largest-area-first order drops the pinned label.
    fig = plt.figure(figsize=(10.8, 19.2), dpi=100)
    ax = fig.add_subplot(1, 1, 1, projection=mercator)
    ax.set_xlim(cx - 80_000, cx + 80_000)
    ax.set_ylim(cy - 60_000, cy + 60_000)
    fig.canvas.draw()
    placed_raw, _ = add_non_overlapping_kecamatan_labels(ax, sorted(candidates, reverse=True))
    assert "Purwokerto Utara" not in placed_raw
    plt.close(fig)


def test_kecamatan_overlay_without_boundaries_keeps_labels(monkeypatch):
    """show_boundaries=False (village-rain map) drops the boundary lines
    but keeps the labels with their anchor dots; the default keeps them."""
    import cartopy.crs as ccrs
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from shapely.geometry import box

    from radar_products import map_layers

    mercator = ccrs.Mercator.GOOGLE
    cx, cy = mercator.transform_point(109.036642, -7.63541, ccrs.PlateCarree())
    monkeypatch.setattr(
        map_layers,
        "load_dissolved_kecamatan_geometries",
        lambda shp_file: [(box(cx - 1000, cy - 1000, cx + 1000, cy + 1000), "Testkecamatan")],
    )

    def _axes():
        fig = plt.figure(figsize=(10.8, 19.2), dpi=100)
        ax = fig.add_subplot(1, 1, 1, projection=mercator)
        ax.set_xlim(cx - 80_000, cx + 80_000)
        ax.set_ylim(cy - 90_000, cy + 90_000)
        fig.canvas.draw()
        return fig, ax

    fig, ax = _axes()
    map_layers.add_kecamatan_overlay(
        ax, dark_labels=True, boundaries_from_kelurahan=True, show_boundaries=False
    )
    assert "Testkecamatan" in [t.get_text() for t in ax.texts]
    # No boundary geometry was added; the dot is a line marker, not a collection.
    assert len(ax.collections) == 0
    dots = [ln for ln in ax.lines if ln.get_marker() == "o"]
    assert len(dots) == 1
    plt.close(fig)

    fig, ax = _axes()
    map_layers.add_kecamatan_overlay(ax, dark_labels=True, boundaries_from_kelurahan=True)
    assert "Testkecamatan" in [t.get_text() for t in ax.texts]
    assert len(ax.collections) == 1
    plt.close(fig)
