import os
from pathlib import Path

import numpy as np

DATA_FILE = Path("data/2026052521500100dBZ.vol.nc4")
OUTPUT_DIR = Path("output")
MPLCONFIG_DIR = OUTPUT_DIR / ".matplotlib-cache"
PRODUCT_TYPE = "cmax"
PPI_ELEVATION_DEG = 0.5
# CAPPI 1.5 km AGL: the standard surface-rain level (ECCC/BMKG practice).
# At 1.5 km the 0.5 deg beam is still below the target out to ~103 km ground
# range, so the far-range fallback zone is (nearly) empty on the +/-80x+/-60
# km display grid; the only geometric gap is the cone-of-silence disc near
# the radar. PCAPPI keeps its own height (2.0 km).
CAPPI_HEIGHT_KM = 1.5
PCAPPI_HEIGHT_KM = 2.0
# CAPPI bracket guard: the two elevations bracketing the target height must
# be at most this many steps apart in the sorted elevation list (2 = at most
# one intermediate elevation missing/null at that pixel) -- UNLESS the column
# is observed at at least CAPPI_MIN_BRACKET_SUPPORT elevations. A wide
# bracket in a poorly sampled column means the "upper" beam is not measuring
# the same column -- e.g. a sea-surface point target at 0.5 deg interpolated
# against a noise gate at 20.5 deg produced a phantom 74.95 dBZ at 1.5 km on
# 9 Dec 2026 07:30 UTC (10 steps, 6.5 km vertical gap, only 2 finite
# elevations). A wide bracket in a well-sampled column is different: real
# convective columns on 8 Dec 2026 07:40 UTC bracket across 3 steps with
# 6-9 finite elevations (low sweeps null where the echo base is high), and
# must keep interpolating. Wide-bracket cells in poorly sampled columns are
# refused interpolation and flagged as broken bracket (amber hatch).
CAPPI_MAX_BRACKET_GAP_STEPS = 2
CAPPI_MIN_BRACKET_SUPPORT = 5
SRI_ELEVATION_DEG = 0.5
SRI_ZR_A = 200.0
SRI_ZR_B = 1.6
SRI_MIN_DBZ = 10.0
SRI_MAX_DBZ = 55.0
KECAMATAN_SHP_FILES = [
    Path("shp/WADMPR_Jawa_Tengah.shp"),
    Path("shp/WADMPR_Jawa_Barat.shp"),
    Path("shp/WADMPR_Daerah_Istimewa_Yogyakarta.shp"),
    Path("shp/WADMPR_Nusa_Tenggara_Timur.shp"),
]
KECAMATAN_NAME_FIELD = "WADMKC"
SHOW_KECAMATAN_LABELS = True
SHOW_KECAMATAN_BOUNDARIES = True
KECAMATAN_LABEL_FONT_SIZE = 6.0
KECAMATAN_LABEL_COLOR = "white"
KECAMATAN_LABEL_ALPHA = 1.0
KECAMATAN_LABEL_OUTLINE_COLOR = "#202020"
KECAMATAN_LABEL_OUTLINE_WIDTH = 2.0
KECAMATAN_LABEL_COLLISION_PADDING_PX = 3
KECAMATAN_LABEL_MIN_DISTANCE_PX = 24
KECAMATAN_LABEL_MAX_COUNT = 150
KECAMATAN_LABEL_GRID_CELL_PX = 20
KECAMATAN_LABEL_MAX_PER_GRID_CELL = 1
# Small urban kecamatan that must always be labelled first. They lose the
# largest-area-first race (Purwokerto's four are ~10x smaller than their
# neighbours) and would otherwise never appear on the map.
KECAMATAN_LABEL_PINNED = (
    "Purwokerto Barat",
    "Purwokerto Timur",
    "Purwokerto Selatan",
    "Purwokerto Utara",
)
# If none of the pinned names can be placed (they cluster within a few km
# and collide with each other), fall back to one city label at their
# centroid.
KECAMATAN_LABEL_PINNED_FALLBACK = "Purwokerto"
# Pixel offsets applied to pinned labels so all four can be placed: their
# representative points sit ~23 px apart on the story map while each name
# is ~80 px wide, so without spreading they collide and all but one drop.
# (dx, dy) in display pixels, away from the cluster centre.
KECAMATAN_LABEL_PINNED_OFFSETS_PX = {
    "Purwokerto Barat": (-45, 0),
    "Purwokerto Timur": (45, 0),
    "Purwokerto Utara": (0, 12),
    "Purwokerto Selatan": (0, -12),
}

# Anchor dot: every placed label gets a dot at its kecamatan's
# representative point, so the name can be tied to its place instead of
# floating. The text sits KECAMATAN_LABEL_DOT_OFFSET_PX above the dot so
# the dot stays visible; a leader line is drawn only when the label was
# pushed further than KECAMATAN_LABEL_LEADER_MIN_PX from its dot.
KECAMATAN_LABEL_DOT_SIZE = 2.5
KECAMATAN_LABEL_DOT_OFFSET_PX = 20
KECAMATAN_LABEL_LEADER_LINEWIDTH = 0.6
KECAMATAN_LABEL_LEADER_MIN_PX = 24

KECAMATAN_BOUNDARY_COLOR = "white"
KECAMATAN_BOUNDARY_LINEWIDTH = 0.6
KECAMATAN_BOUNDARY_ALPHA = 0.55

# On light backgrounds (village choropleth) the kecamatan boundary is a
# dark, thick line, so it reads against the light-grey dry fill and stands
# apart from the thin grey kelurahan lines. The default above stays for
# the dark satellite basemap of CMAX/CAPPI.
KECAMATAN_BOUNDARY_DARK_COLOR = "#202020"
KECAMATAN_BOUNDARY_DARK_LINEWIDTH = 1.0
KECAMATAN_BOUNDARY_DARK_ALPHA = 0.9
SHOW_KELURAHAN_BOUNDARIES = True
KELURAHAN_SHP_FILES = [
    Path("shp/kelurahan_jateng_jabar_diy.shp"),
]
# GADM 4.1 level 4 (desa/kelurahan), clipped to the radar domain + margin
# (lon 108.2-109.9, lat -8.3--6.9); 4000 polygons, Jateng + Jabar + DIY.
KELURAHAN_BOUNDARY_COLOR = "white"
KELURAHAN_BOUNDARY_LINEWIDTH = 0.3
KELURAHAN_BOUNDARY_ALPHA = 0.35
WRITE_CMAX_IMAGE = True
WRITE_CMAX_NETCDF = False
WRITE_ELEVATION_GIF = False
OUTPUT_CMAX_IMAGE_NAME = "cmax.png"
OUTPUT_CMAX_NETCDF_NAME = "cmax.nc"
OUTPUT_ELEVATION_GIF_NAME = "elevations.gif"

GRID_RESOLUTION_KM = 0.05
DISPLAY_MIN_DBZ = 10.0
DISPLAY_SMOOTH_SIGMA = 4.0
# Continuous colour ramp instead of discrete colour classes.  The colours
# at every bin centre stay identical; only the transitions are smoothed.
SMOOTH_COLORSCALE = True
# Trim the legend to the display floor (10 dBZ). The vendor scale uses even
# 5 dBZ bins, so 10 dBZ IS a bin boundary and the trimmed scale stays even
# (10, 15, 20, ... 75) -- the old irregular-scale warning applied to the
# retired 16-level scale, not to this one. Audit F-05.
LEGEND_TRIM_TO_DISPLAY_MIN = True
# Legend rendering style. The map overlay is a continuous ramp
# (SMOOTH_COLORSCALE), so the legend must show the same ramp: solid
# "banded" blocks would advertise discrete class boundaries that the map
# no longer has. Audit F-05.
LEGEND_STYLE = "gradient"
# Echo clusters smaller than this are dropped from the displayed field.
# Polar QC still lets through tiny groups of good gates (insects, AP,
# residual clutter); at 50 m grid resolution each one becomes a visible
# speck once the display smoothing widens it.  0 disables the filter.
DISPLAY_MIN_ECHO_AREA_KM2 = 1.5
# A small cluster that still contains a core this strong is real
# convection, not clutter, and is kept regardless of its area.  Lowered
# 45 -> 35 (QC audit, Dec 2026): a nascent tropical cell is often
# 0.5-2.0 km2 at 32-42 dBZ for a whole scan and must not be erased.
DISPLAY_KEEP_CLUSTER_PEAK_DBZ = 35.0
# Resampling of the radar overlay.  "nearest" keeps every source pixel as
# a hard block; "bilinear" blends them, matching modern radar viewers.
RADAR_OVERLAY_INTERPOLATION = "bilinear"

# --- quality control -------------------------------------------------
# QC runs in polar space, per sweep, before the Cartesian regrid, so a
# masked gate can never leak into the composite.  The thresholds were
# calibrated against the vendor RhoHV / ZDR / SQI moments of the same scan.
QC_ENABLED = True
# Lowered 0.50 -> 0.25 (QC audit, Dec 2026): SQI tracks Doppler spectrum
# width (turbulence/shear), not just SNR, so 0.50 scrubbed gust fronts,
# outflow boundaries and sheared flanks at 10-20 dBZ.  Operational optima
# are 0.15-0.30; ground clutter has high SQI anyway, so nothing is lost.
QC_NOISE_SQI_MIN = 0.25
QC_NOISE_DBZ_MAX = 20.0
# Lowered 0.85 -> 0.80 (QC audit, Dec 2026): a uniform 0.85 cut bit into
# the tropical melting-layer bright band (RhoHV often 0.80-0.88) and noisy
# far-range stratiform echo.
QC_CLUTTER_RHOHV_MAX = 0.80
QC_CLUTTER_DBZ_MAX = 30.0
# Severe-clutter tier (QC audit, Dec 2026): the 30 dBZ ceiling on the
# ordinary clutter rule lets strong terrain / ship / AP echo (35-65 dBZ,
# RhoHV 0.2-0.65) survive untouched.  Below RhoHV 0.60 at low elevation the
# signature is unambiguous -- heavy tropical cores rarely drop below
# ~0.65-0.75 -- so this tier has a much higher ceiling.  Velocity is NOT
# used as a gate: the QC loader does not read the V companion volume.
QC_SEVERE_CLUTTER_RHOHV_MAX = 0.60
QC_SEVERE_CLUTTER_MAX_ELEVATION_DEG = 2.5
QC_SEVERE_CLUTTER_DBZ_MAX = 70.0
QC_BIO_ZDR_MIN = 4.0
# Raised 0.85 -> 0.90 (QC audit, Dec 2026): with 0.85 the bio rule was a
# strict subset of the clutter rule (0.85 <= 0.85, 25 <= 30) and removed 0
# additional gates.  At 0.90 it actually filters 0.80-0.90 high-ZDR
# biological echo.  QC_BIO_DBZ_MAX below MUST stay: it is the ceiling that
# protects hail / mixed-phase cores, which share the bio signature.
QC_BIO_RHOHV_MAX = 0.90
# Biological scatterers (insects, birds) are weak.  Without a ceiling this
# rule also removed strong echo, because hail and mixed-phase cores show
# high ZDR with depressed RhoHV -- the same signature as insects.
QC_BIO_DBZ_MAX = 25.0
QC_DESPECKLE = True
# Raised 1 -> 2 (QC audit, Dec 2026): requiring only 1 of 8 neighbours
# removed strictly 1-gate specks; every 2-gate noise/clutter pair survived.
QC_DESPECKLE_MIN_NEIGHBOURS = 2
QC_DESPECKLE_DBZ_MAX = 30.0

# --- fallback rules (Dec 2026): sea-AP sector + near-radar ring ---------
# Interim bridge until the two-layer static clutter-frequency map
# (freq_static + freq_duct, built from clear-air scans) exists.  Evidence:
# the 8 Dec 2026 evening surface duct over the Indian Ocean flooded
# azimuth 80-170 deg with weak low-SQI echo (noise rule 21,699 -> 651,217
# gates) while the median RhoHV of that noise ROSE to 0.80-0.86, so the
# ordinary clutter rule (RhoHV < 0.80, dBZ < 30) let more than half of it
# through.  The sector rule below is therefore gated by a per-scan
# ducting trigger and a vertical-rain veto, and the ring rule only extends
# the existing severe tier -- neither touches the global thresholds
# (QC_NOISE_SQI_MIN / QC_CLUTTER_RHOHV_MAX stay put).
# Near-radar ring: the severe tier stops at 2.5 deg, but the audit showed
# 6,318 kept suspects with RhoHV < 0.60 at elevations ABOVE 2.5 deg inside
# 0-10 km (4,705 of them RhoHV < 0.40).  Inside this low cylinder the
# severe signature is just as unambiguous, so the tier is extended there.
QC_NEAR_RADAR_RING_RANGE_KM = 10.0
QC_NEAR_RADAR_RING_MAX_HEIGHT_KM = 2.0
# Sea-AP sector rule: geometry + per-scan trigger + gate test.
QC_SECTOR_AP_AZIMUTH_MIN_DEG = 75.0
QC_SECTOR_AP_AZIMUTH_MAX_DEG = 175.0
QC_SECTOR_AP_MAX_ELEVATION_DEG = 2.5
# 3.0 -> 4.0 km on 10 Dec 2026: on the 2.2 deg sweep the 3.0 km cap cut
# off at r = 70.11 km, and the 132 deg evening RFI leaked past it into
# CMAX as tangential blue dashes (r = 70-79 km, 8 Dec 11:40 UTC; r =
# 64-90 km, 9 Dec 15:30/16:30 UTC). 4.0 km covers the 2.2 deg sweep to
# r ~= 92 km while staying below the tropical melting layer (~4.5 km),
# so the bright band is not newly exposed to this rule. Guards
# unchanged: per-scan trigger, polarimetric defect, dBZ < 30, aloft
# rain veto.
QC_SECTOR_AP_MAX_HEIGHT_KM = 4.0
# Sector trigger: median SQI of valid gates in the sector at 0.5 deg.
# Verified 8 Dec 2026: 0.59-0.66 on normal scans, 0.19 on RFI scans
# (10:40/10:50/11:00 UTC), so 0.45 separates them with wide margin.
# (Wording corrected 10 Dec 2026: the evening signal is the 132 deg
# RFI, not sea-surface ducting -- see emitter-hunt-summary.md.)
QC_SECTOR_AP_TRIGGER_SQI_MEDIAN = 0.45
QC_SECTOR_AP_SQI_MAX = 0.45
QC_SECTOR_AP_RHOHV_MAX = 0.88
QC_SECTOR_AP_DBZ_MAX = 30.0
# Vertical-rain veto: a 3x3 window in the first sweep above 2.5 deg with
# this many rain-like gates vetoes the sector-AP removal for the gate
# below.  Verified 8 Dec 2026: the veto blocks only ~5% of sector
# candidates at 10:50 UTC, so it protects real rain without neutering
# the rule.
QC_SECTOR_AP_ALOFT_DBZ_MIN = 15.0
QC_SECTOR_AP_ALOFT_RHOHV_MIN = 0.92
QC_SECTOR_AP_ALOFT_SQI_MIN = 0.50
QC_SECTOR_AP_ALOFT_MIN_GATES = 3

# --- P0.3: bio height cap, per-elevation SQI, static clutter & blockage maps ---
# Biological scatterers (insects, birds) stay in the planetary boundary layer;
# capping the bio rule by beam height and elevation prevents false removals in
# the melting layer / ice-crystal region aloft.
QC_BIO_MAX_HEIGHT_KM = 3.0
QC_BIO_MAX_ELEVATION_DEG = 4.6
# Per-elevation SQI noise floor keyed by float elevation (deg).  MUST remain
# empty ({}) until populated from a validated CSI sweep (scripts/calibrate_sqi_per_elev.py);
# never guess values here.  When empty (or for any elevation not present in the
# table), qc.py falls back to QC_NOISE_SQI_MIN (0.25).
QC_NOISE_SQI_MIN_BY_ELEV: dict[float, float] = {}
# Two-layer static clutter-frequency map (freq_static + freq_duct) and DEM
# beam-blockage map paths.
# STATUS:
# - Clutter maps are currently EMPTY/INACTIVE: the clear-air indexer scanned
#   28,658 volumes and found ZERO candidates in both static and duct pools.
#   Keep QC_CLUTTER_MAP_PATH = None until valid clear-air candidates exist.
# - Beam-blockage map is pending host DEM coverage verification
#   (scripts/build_beam_blockage.py).  Even once built, blockage is for
#   plotting overlays ONLY and is never used as a geometry-only QC mask.
QC_CLUTTER_MAP_PATH = None
QC_BEAM_BLOCKAGE_PATH = None
QC_CLUTTER_FREQ_STATIC_MIN = 0.50
QC_CLUTTER_FREQ_DUCT_MIN = 0.40

PLOT_RANGE_X_KM = 80.0
PLOT_RANGE_Y_KM = 60.0
CMAX_RANGE_X_KM = 80.0
CMAX_RANGE_Y_KM = 60.0
CMAX_MIN_HEIGHT_KM = 0.0
CMAX_MAX_HEIGHT_KM = 25.0

# Overlay opacity. Near 1 keeps map colours equal to the legend colours
# (the legend is the quantitative reference); lower values wash the echo
# out over the basemap. See audit F-06.
RADAR_OVERLAY_ALPHA = 0.9
ELEVATION_GIF_FRAME_MS = 650
CMAX_IMAGE_DPI = 300
ELEVATION_GIF_DPI = 120
FIGURE_SIZE = (13, 8.0)
FIGURE_GRID_WIDTH_RATIOS = (6.9, 1.6)
FIGURE_GRID_WSPACE = 0.02
FIGURE_SUBPLOTS_ADJUST = {
    "left": 0.04,
    "right": 0.99,
    "top": 0.94,
    "bottom": 0.05,
}
MAP_FACE_COLOR = "#d8edf3"
RADAR_IMAGE_ZORDER = 3
BASEMAP_TILE_ZORDER = 0
KECAMATAN_BOUNDARY_ZORDER = 6
KELURAHAN_BOUNDARY_ZORDER = 5
KECAMATAN_LABEL_ZORDER = 7

TITLE_FONT_SIZE = 10

SIDE_PANEL_LEGEND_X = 0.05
SIDE_PANEL_LEGEND_Y = 0.45
SIDE_PANEL_LEGEND_WIDTH = 0.32
SIDE_PANEL_LEGEND_HEIGHT = 0.28
SIDE_PANEL_TEXT_Y = 0.435
SIDE_PANEL_VALUE_WRAP_WIDTH = 27
SIDE_PANEL_LOGO_PATH = Path("assets/logo-bmkg.png")
SIDE_PANEL_LOGO_X = 0.55
SIDE_PANEL_LOGO_Y = 0.998
SIDE_PANEL_LOGO_WIDTH = 0.18
SIDE_PANEL_LOGO_HEIGHT = 0.082
SIDE_PANEL_LOGO_RESAMPLE = "lanczos"
SIDE_PANEL_LOGO_INTERPOLATION = "none"
SIDE_PANEL_LOGO_ZORDER = 3
SIDE_PANEL_HEADER_TITLE_TEXT = "Stasiun Meteorologi Kelas II Tunggul Wulung Cilacap"
SIDE_PANEL_HEADER_SUBTITLE_TEXT = None
SIDE_PANEL_HEADER_TITLE_WRAP_WIDTH = 20
SIDE_PANEL_HEADER_SUBTITLE_WRAP_WIDTH = 24
SIDE_PANEL_HEADER_LINE_STEP = 0.027
SIDE_PANEL_HEADER_SUBTITLE_GAP = 0.012
SIDE_PANEL_TITLE_X = 0.55
SIDE_PANEL_TITLE_Y = 0.892
SIDE_PANEL_TITLE_FONT_SIZE = 9
SIDE_PANEL_TIME_X = 0.55
SIDE_PANEL_TIME_Y = 0.842
SIDE_PANEL_TIME_FONT_SIZE = 8
SIDE_PANEL_KEY_X = 0.02
SIDE_PANEL_VALUE_X = 0.43
SIDE_PANEL_ROW_FONT_SIZE = 5.6
SIDE_PANEL_ROW_BASE_STEP = 0.012
SIDE_PANEL_ROW_LINE_STEP = 0.008
LEGEND_BORDER_LINEWIDTH = 0.8
SIDE_PANEL_LEGEND_ZORDER = 5
LEGEND_TICK_LENGTH = 0.025
LEGEND_LABEL_GAP = 0.05
LEGEND_LABEL_FONT_SIZE = 8

USE_BASEMAP_TILES = os.getenv("USE_BASEMAP_TILES", "false").lower() == "true"
BASEMAP_TILE_PROVIDER = "MapTiler Satellite"
BASEMAP_TILE_URL = os.getenv("MAPTILER_TILE_URL", "")
BASEMAP_TILE_ZOOM = 10
BASEMAP_TILE_CACHE_DIR = Path(os.getenv("BASEMAP_TILE_CACHE_DIR", "cache/basemap"))
# Overlay geometry cache: transformed (EPSG:3857) kecamatan/kelurahan polygons.
# Re-reading + re-transforming the shapefiles costs ~40 s per render; the cache
# stores the transformed geometries once and reloads them. Keyed on shapefile
# path + mtime + size + version, so an edited shapefile rebuilds automatically.
GEOMETRY_CACHE_DIR = Path(os.getenv("GEOMETRY_CACHE_DIR", "cache/geometry"))
GEOMETRY_CACHE_VERSION = 1
GEOMETRY_CACHE_ENABLED = os.getenv("GEOMETRY_CACHE_ENABLED", "true").lower() in ("1", "true", "yes")
BASEMAP_TILE_USER_AGENT = "BMKG-Cilacap-Radar-CMAX/1.0"
BASEMAP_TILE_INTERPOLATION = "bilinear"
# Attribution required by the tile provider (audit F-08).
BASEMAP_ATTRIBUTION_TEXT = "© MapTiler © OpenStreetMap contributors"
BASEMAP_ATTRIBUTION_X = 0.01
BASEMAP_ATTRIBUTION_Y = 0.01
BASEMAP_ATTRIBUTION_FONT_SIZE = 7
BASEMAP_ATTRIBUTION_ZORDER = 10
BASEMAP_ATTRIBUTION_BOX_ALPHA = 0.65
BASEMAP_ATTRIBUTION_BOX_PAD = 1.5
# One-line hatch legend for CAPPI/PCAPPI coverage zones, drawn on the map
# itself (bottom-right). Same size as the attribution so it stays subtle.
COVERAGE_NOTE_FONT_SIZE = 7

GRIDLINE_LINEWIDTH = 0.4
GRIDLINE_COLOR = "black"
GRIDLINE_ALPHA = 0.35
GRIDLINE_STYLE = "--"
GRIDLINE_LABEL_FONT_SIZE = 8

RADAR_MARKER_SIZE = 5
RADAR_MARKER_FACE_COLOR = "red"
RADAR_MARKER_EDGE_COLOR = "white"
RADAR_MARKER_EDGE_WIDTH = 1.5
RADAR_MARKER_ZORDER = 10
SHOW_RANGE_RINGS = True
RANGE_RING_RADII_KM = (25, 50, 75)
RANGE_RING_COLOR = "#333333"
RANGE_RING_LINEWIDTH = 0.65
RANGE_RING_ALPHA = 0.7
RANGE_RING_LABEL_FONT_SIZE = 6
SCALE_BAR_KM = 25
SCALE_BAR_X = 0.06
SCALE_BAR_Y = 0.045
# Width as a fraction of the map axes. MUST equal SCALE_BAR_KM divided by
# the full map width (2 * PLOT_RANGE_X_KM): a hardcoded fraction silently
# goes stale when the plot range changes (audit F-01: 0.22 meant 35.2 km).
SCALE_BAR_WIDTH_AXES = SCALE_BAR_KM / (2.0 * PLOT_RANGE_X_KM)
SCALE_BAR_COLOR = "black"
SCALE_BAR_LINEWIDTH = 2.0
SCALE_BAR_FONT_SIZE = 7

FOOTER_TEXT = "Copyright © 2026 satrio.dev. All rights reserved."
FOOTER_X = 0.006
FOOTER_Y = 0.006
FOOTER_FONT_SIZE = 7
FOOTER_COLOR = "#555555"

TRANSPARENT_COLOR = (1.0, 1.0, 1.0, 0.0)
REFLECTIVITY_OVER_COLOR = "#ff00e8"

RANGE_UNIT_TO_METER = 1000.0
AZIMUTH_FULL_CIRCLE_DEG = 360.0
RAINBOW_ANGLE_SCALE = 65536.0
RAINBOW_DEFAULT_MIN_VALUE = "-31.5"
RAINBOW_DEFAULT_MAX_VALUE = "95.5"
MISSING_VALUE_THRESHOLD = -1000.0
MIN_SAMPLE_WEIGHT = 0.05
# Weight cutoff for display smoothing ONLY (QC audit, Dec 2026).  The 0.05
# cutoff dilates every echo edge outward by ~330 m at 50 m grid resolution;
# 0.5 keeps the smoothing local.  Kept separate from MIN_SAMPLE_WEIGHT on
# purpose: the Cartesian resampling in processing.py must keep 0.05.
SMOOTH_MIN_SAMPLE_WEIGHT = 0.5

# Legacy fallback scale (16 levels, -10..64). The ACTIVE reflectivity scale
# is the vendor scale in field_specs.py (VENDOR_CMAX_LABELS/COLORS); these
# values are only a fallback when a product has no legend spec. Do not edit
# them expecting the dBZ legend to change (audit F-17).
REFLECTIVITY_BOUNDS = np.array(
    [-10, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64],
    dtype=float,
)
REFLECTIVITY_LABELS = np.array(
    [-10, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64],
    dtype=float,
)
REFLECTIVITY_COLORS = [
    "#d9d9d9",
    "#9ff7f1",
    "#63cfea",
    "#2f9df4",
    "#2362f1",
    "#a8ff00",
    "#7ed800",
    "#55a600",
    "#2f7600",
    "#004800",
    "#ffff00",
    "#ffbf2e",
    "#ff8a16",
    "#ff4b00",
    "#b80000",
    "#ff00e8",
]

RAIN_RATE_BOUNDS = np.array(
    [0.1, 0.5, 1, 2, 5, 10, 20, 30, 50, 75, 100],
    dtype=float,
)
RAIN_RATE_LABELS = np.array(
    [0.1, 0.5, 1, 2, 5, 10, 20, 30, 50, 75, 100],
    dtype=float,
)
RAIN_RATE_COLORS = [
    "#d9d9d9",
    "#9ff7f1",
    "#63cfea",
    "#2f9df4",
    "#2362f1",
    "#a8ff00",
    "#55a600",
    "#ffff00",
    "#ffbf2e",
    "#ff4b00",
    "#b80000",
]
RAIN_RATE_OVER_COLOR = "#ff00e8"
