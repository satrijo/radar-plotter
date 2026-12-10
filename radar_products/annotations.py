import os
import textwrap
from io import BytesIO
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image

from radar_products.config import *  # noqa: F403
from radar_products.version import get_version

from matplotlib.colors import LinearSegmentedColormap  # noqa: E402


def add_side_panel(panel_ax, product_data):
    radar_site = product_data["radar_site"]
    metadata = product_data["metadata"]
    draw_product_legend(panel_ax, product_data)
    add_side_panel_header(panel_ax, product_data, radar_site)
    value_units = product_data.get("value_units", "native")

    product_label = product_data.get("product_label", "CMAX")
    product_definition = product_data.get("product_definition", "derived radar product")
    panel_rows = [
        ("Product", f"{product_label} / {product_data.get('field_name', '')}"),
        ("Definition", product_definition),
        ("Source format", source_format_label(metadata["source_file"])),
        ("Source", metadata["source_file"]),
        ("Scan", metadata["scan_name"]),
        ("Strategy", metadata["scan_strategy"]),
        ("Clutter", metadata["clutter_filter"]),
        ("Time samp.", metadata["time_sampling"]),
        ("PRF", metadata["prf"]),
        ("Range", metadata["source_range"]),
        ("Range step", metadata["range_step"]),
        ("Display", f"{2 * CMAX_RANGE_X_KM:g} x {2 * CMAX_RANGE_Y_KM:g} km"),
        ("QC", qc_label(product_data)),
        ("Elev.", metadata["elevation_range"]),
        ("Peak", format_peak_value(product_data, value_units)),
        ("Radar", f"{radar_site['lon']:.3f}, {radar_site['lat']:.3f}"),
        ("Nyquist", metadata.get("nyquist", "n/a")),
        ("Pulse / Freq.", metadata.get("pulse_freq", "n/a")),
        ("Version", get_version()),
    ]

    y = SIDE_PANEL_TEXT_Y
    for key, value in panel_rows:
        wrapped_value = wrap_text(value, SIDE_PANEL_VALUE_WRAP_WIDTH)
        line_count = wrapped_value.count("\n") + 1
        panel_ax.text(
            SIDE_PANEL_KEY_X,
            y,
            f"{key}:",
            transform=panel_ax.transAxes,
            ha="left",
            va="top",
            fontsize=SIDE_PANEL_ROW_FONT_SIZE,
        )
        panel_ax.text(
            SIDE_PANEL_VALUE_X,
            y,
            wrapped_value,
            transform=panel_ax.transAxes,
            ha="left",
            va="top",
            fontsize=SIDE_PANEL_ROW_FONT_SIZE,
            linespacing=0.9,
        )
        y -= SIDE_PANEL_ROW_BASE_STEP + SIDE_PANEL_ROW_LINE_STEP * line_count


def qc_label(product_data):
    report = product_data.get("quality_control") or {}
    if not report:
        return "metadata only; no quality mask"
    if not report.get("mask_applied"):
        return f"metadata only ({report.get('status', 'unknown')})"
    removed = report.get("removed_total", 0)
    total = report.get("gates_total", 0)
    share = (removed / total * 100.0) if total else 0.0
    label = f"mask applied (SQI/RhoHV/ZDR); {removed} gates removed ({share:.1f}%)"
    if report.get("sector_ap_triggered"):
        # Label corrected 10 Dec 2026: the evening SE-sector signal is
        # the 132 deg RFI, not sea-surface ducting (diagnosis reversed
        # 9 Dec 2026, see emitter-hunt-summary.md). The label is
        # cause-neutral on purpose: the trigger fires on low sector SQI
        # whatever the cause on that scan.
        med = report.get("sector_ap_median_sqi_05deg")
        if med is not None and np.isfinite(med):
            label += f"; SE-sector QC (med SQI {med:.2f})"
        else:
            label += "; SE-sector QC"
    return label


def format_peak_value(product_data, value_units):
    raw = product_data.get("peak_raw", product_data.get("peak_value", product_data.get("peak_dbz")))
    if raw is None or not np.isfinite(raw):
        return f"n/a {value_units}".strip()
    if "peak_display" not in product_data:
        return f"{raw:.2f} {value_units} (pre-smooth)".strip()
    display = product_data.get("peak_display")
    if display is None or not np.isfinite(display):
        return f"{raw:.2f} {value_units} (raw; map n/a)".strip()
    if np.isclose(raw, display, atol=0.005):
        return f"{raw:.2f} {value_units}".strip()
    return f"{raw:.2f} {value_units} (raw; map {display:.2f})".strip()


def source_format_label(value):
    name = Path(str(value)).name.lower()
    if name.endswith('.vol.nc4'):
        return 'NetCDF-4 volume'
    if name.endswith('.vol'):
        return 'Rainbow volume'
    if name.endswith('.cmax'):
        return 'CMAX product'
    return 'Radar input'


def add_side_panel_header(panel_ax, cmax_data, radar_site):
    add_side_panel_logo(panel_ax)
    title = SIDE_PANEL_HEADER_TITLE_TEXT or (
        f"{cmax_data.get('product_label', 'CMAX')} ({cmax_data['field_name']})"
    )
    subtitle = SIDE_PANEL_HEADER_SUBTITLE_TEXT or (
        f"{cmax_data['scan_time_label']}\n{radar_site['name']}"
    )
    title = wrap_text(title, SIDE_PANEL_HEADER_TITLE_WRAP_WIDTH)
    subtitle = wrap_text(subtitle, SIDE_PANEL_HEADER_SUBTITLE_WRAP_WIDTH)
    title_lines = title.count("\n") + 1
    subtitle_y = (
        SIDE_PANEL_TITLE_Y
        - SIDE_PANEL_HEADER_LINE_STEP * title_lines
        - SIDE_PANEL_HEADER_SUBTITLE_GAP
    )

    panel_ax.text(
        SIDE_PANEL_TITLE_X,
        SIDE_PANEL_TITLE_Y,
        title,
        transform=panel_ax.transAxes,
        ha="center",
        va="top",
        fontsize=SIDE_PANEL_TITLE_FONT_SIZE,
        fontweight="bold",
    )
    panel_ax.text(
        SIDE_PANEL_TIME_X,
        subtitle_y,
        subtitle,
        transform=panel_ax.transAxes,
        ha="center",
        va="top",
        fontsize=SIDE_PANEL_TIME_FONT_SIZE,
        fontweight="bold",
    )


def add_side_panel_logo(panel_ax):
    if not SIDE_PANEL_LOGO_PATH:
        return

    logo_path = os.fspath(SIDE_PANEL_LOGO_PATH)
    if not os.path.exists(logo_path):
        return

    image = Image.open(logo_path).convert("RGBA")
    width, height = side_panel_logo_size(panel_ax, image)
    image = resize_logo_for_output(panel_ax, image, width, height)
    x0 = SIDE_PANEL_LOGO_X - width / 2
    x1 = SIDE_PANEL_LOGO_X + width / 2
    y0 = SIDE_PANEL_LOGO_Y - height
    y1 = SIDE_PANEL_LOGO_Y
    panel_ax.imshow(
        image,
        extent=(x0, x1, y0, y1),
        transform=panel_ax.transAxes,
        zorder=SIDE_PANEL_LOGO_ZORDER,
        interpolation=SIDE_PANEL_LOGO_INTERPOLATION,
    )


def side_panel_logo_size(panel_ax, image):
    axes_bbox = panel_ax.get_window_extent()
    image_width, image_height = image.size
    image_ratio = image_height / image_width
    axes_ratio = axes_bbox.width / axes_bbox.height
    height = SIDE_PANEL_LOGO_WIDTH * image_ratio * axes_ratio
    width = SIDE_PANEL_LOGO_WIDTH

    if height > SIDE_PANEL_LOGO_HEIGHT:
        width *= SIDE_PANEL_LOGO_HEIGHT / height
        height = SIDE_PANEL_LOGO_HEIGHT

    return width, height


def resize_logo_for_output(panel_ax, image, width, height):
    axes_bbox = panel_ax.get_window_extent()
    target_size = (
        max(1, int(round(width * axes_bbox.width))),
        max(1, int(round(height * axes_bbox.height))),
    )
    if image.size == target_size:
        return image

    return image.resize(target_size, logo_resample_filter())


def logo_resample_filter():
    filters = {
        "nearest": Image.Resampling.NEAREST,
        "box": Image.Resampling.BOX,
        "bilinear": Image.Resampling.BILINEAR,
        "hamming": Image.Resampling.HAMMING,
        "bicubic": Image.Resampling.BICUBIC,
        "lanczos": Image.Resampling.LANCZOS,
    }
    return filters.get(SIDE_PANEL_LOGO_RESAMPLE, Image.Resampling.LANCZOS)


def draw_product_legend(panel_ax, product_data):
    """Draw the colour legend.

    When the field is rendered with a continuous colour ramp, the legend must
    show the same ramp -- a stack of solid rectangles would advertise discrete
    class boundaries that the map no longer has.
    """
    labels = product_data.get("legend_labels", REFLECTIVITY_LABELS)
    colors = product_data.get("legend_colors", REFLECTIVITY_COLORS)
    unit_label = product_data.get("value_units", "native")

    over_color = product_data.get("legend_over_color")
    if LEGEND_STYLE == "gradient" and SMOOTH_COLORSCALE and len(labels) > 1 and len(colors) > 1:
        draw_continuous_legend(panel_ax, colors, labels, unit_label, over_color)
        return

    draw_equal_interval_legend(panel_ax, colors, labels, unit_label, over_color)


def draw_continuous_legend(panel_ax, colors, labels, unit_label, over_color=None):
    """Draw the legend as a smooth gradient with the bin labels as ticks."""
    x0 = SIDE_PANEL_LEGEND_X
    y0 = SIDE_PANEL_LEGEND_Y
    width = SIDE_PANEL_LEGEND_WIDTH
    height = SIDE_PANEL_LEGEND_HEIGHT

    labels = [float(value) for value in labels]
    interval_count = max(len(labels) - 1, 1)
    interval_colors = list(colors[:interval_count])
    while len(interval_colors) < interval_count:
        interval_colors.append(interval_colors[-1])

    span = labels[-1] - labels[0]
    if span <= 0:
        draw_equal_interval_legend(panel_ax, colors, labels, unit_label)
        return

    positions = []
    ramp_colors = []
    for index, color in enumerate(interval_colors):
        low = labels[index]
        high = labels[index + 1] if index + 1 < len(labels) else labels[-1]
        positions.append((low + high) / 2.0)
        ramp_colors.append(color)
    positions.insert(0, labels[0])
    ramp_colors.insert(0, interval_colors[0])
    positions.append(labels[-1])
    ramp_colors.append(interval_colors[-1])

    normalized = [(position - labels[0]) / span for position in positions]
    for index in range(1, len(normalized)):
        if normalized[index] <= normalized[index - 1]:
            normalized[index] = min(1.0, normalized[index - 1] + 1e-6)

    # Values above the top label get their own over-colour band (audit
    # F-05): one extra band-height on top of the gradient, so >75 dBZ is
    # visibly distinct from the 70-75 band instead of sharing its colour.
    over_step = height / max(len(labels) - 1, 1) if over_color else 0.0
    grad_height = height - over_step

    # The ramp must run from the lowest value at the bottom to the highest
    # value at the top, matching the tick placement.  imshow's default
    # origin is "upper", which flips the gradient, so set origin="lower".
    gradient = np.linspace(0.0, 1.0, 256).reshape(-1, 1)
    rgba = LinearSegmentedColormap.from_list(
        "legend_ramp", list(zip(normalized, ramp_colors)), N=256)(gradient)
    panel_ax.imshow(
        rgba,
        extent=(x0, x0 + width, y0, y0 + grad_height),
        transform=panel_ax.transAxes,
        aspect="auto",
        interpolation="bilinear",
        origin="lower",
        zorder=SIDE_PANEL_LEGEND_ZORDER,
    )
    if over_color:
        panel_ax.add_patch(
            Rectangle(
                (x0, y0 + grad_height),
                width,
                over_step,
                transform=panel_ax.transAxes,
                facecolor=over_color,
                edgecolor="none",
                zorder=SIDE_PANEL_LEGEND_ZORDER,
            )
        )

    panel_ax.add_patch(
        Rectangle(
            (x0, y0),
            width,
            height,
            transform=panel_ax.transAxes,
            facecolor="none",
            edgecolor="black",
            linewidth=LEGEND_BORDER_LINEWIDTH,
            zorder=SIDE_PANEL_LEGEND_ZORDER + 1,
        )
    )

    tick_values = labels
    if len(tick_values) > 10:
        step = max(1, len(tick_values) // 8)
        tick_values = tick_values[::step]
    for value in tick_values:
        fraction = (value - labels[0]) / span
        y = y0 + fraction * grad_height
        panel_ax.plot(
            [x0 + width, x0 + width + LEGEND_TICK_LENGTH],
            [y, y],
            transform=panel_ax.transAxes,
            color="black",
            linewidth=0.6,
            zorder=SIDE_PANEL_LEGEND_ZORDER + 1,
        )
        panel_ax.text(
            x0 + width + LEGEND_TICK_LENGTH + LEGEND_LABEL_GAP,
            y,
            f"{value:g}",
            transform=panel_ax.transAxes,
            ha="left",
            va="center",
            fontsize=LEGEND_LABEL_FONT_SIZE,
            zorder=SIDE_PANEL_LEGEND_ZORDER + 1,
        )
    if over_color:
        panel_ax.plot(
            [x0 + width, x0 + width + LEGEND_TICK_LENGTH],
            [y0 + height, y0 + height],
            transform=panel_ax.transAxes,
            color="black",
            linewidth=0.6,
            zorder=SIDE_PANEL_LEGEND_ZORDER + 1,
        )
        panel_ax.text(
            x0 + width + LEGEND_TICK_LENGTH + LEGEND_LABEL_GAP,
            y0 + height,
            f">{labels[-1]:g}",
            transform=panel_ax.transAxes,
            ha="left",
            va="center",
            fontsize=LEGEND_LABEL_FONT_SIZE,
            zorder=SIDE_PANEL_LEGEND_ZORDER + 1,
        )

    panel_ax.text(
        x0,
        y0 + height + LEGEND_LABEL_GAP,
        unit_label,
        transform=panel_ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=LEGEND_LABEL_FONT_SIZE,
        zorder=SIDE_PANEL_LEGEND_ZORDER + 1,
    )


def draw_equal_interval_legend(panel_ax, colors, labels, unit_label, over_color=None):
    x0 = SIDE_PANEL_LEGEND_X
    y0 = SIDE_PANEL_LEGEND_Y
    width = SIDE_PANEL_LEGEND_WIDTH
    height = SIDE_PANEL_LEGEND_HEIGHT
    step = height / (len(colors) + (1 if over_color else 0))

    for index, color in enumerate(colors):
        y = y0 + index * step
        panel_ax.add_patch(
            Rectangle(
                (x0, y),
                width,
                step,
                transform=panel_ax.transAxes,
                facecolor=color,
                edgecolor="none",
            )
        )
    if over_color:
        panel_ax.add_patch(
            Rectangle(
                (x0, y0 + len(colors) * step),
                width,
                step,
                transform=panel_ax.transAxes,
                facecolor=over_color,
                edgecolor="none",
            )
        )

    panel_ax.add_patch(
        Rectangle(
            (x0, y0),
            width,
            height,
            transform=panel_ax.transAxes,
            facecolor="none",
            edgecolor="black",
            linewidth=LEGEND_BORDER_LINEWIDTH,
        )
    )

    label_x = x0 + width + LEGEND_LABEL_GAP
    for index, value in enumerate(labels):
        y = y0 + index * step
        panel_ax.plot(
            [x0 + width, x0 + width + LEGEND_TICK_LENGTH],
            [y, y],
            transform=panel_ax.transAxes,
            color="black",
            linewidth=LEGEND_BORDER_LINEWIDTH,
        )
        panel_ax.text(
            label_x,
            y,
            format_legend_label(value, unit_label),
            transform=panel_ax.transAxes,
            ha="left",
            va="center",
            fontsize=LEGEND_LABEL_FONT_SIZE,
        )
    if over_color:
        y = y0 + len(colors) * step
        panel_ax.plot(
            [x0 + width, x0 + width + LEGEND_TICK_LENGTH],
            [y, y],
            transform=panel_ax.transAxes,
            color="black",
            linewidth=LEGEND_BORDER_LINEWIDTH,
        )
        panel_ax.text(
            label_x,
            y,
            f">{labels[-1]:g}",
            transform=panel_ax.transAxes,
            ha="left",
            va="center",
            fontsize=LEGEND_LABEL_FONT_SIZE,
        )


def format_legend_label(value, unit_label):
    if float(value).is_integer():
        value_text = str(int(value))
    else:
        value_text = f"{value:g}"
    return f"{value_text} {unit_label}" if unit_label else value_text

def wrap_text(value, width):
    text = str(value).replace(",", ", ")
    wrapped = textwrap.wrap(
        text,
        width=width,
        break_long_words=True,
        break_on_hyphens=False,
    )
    return "\n".join(wrapped)
