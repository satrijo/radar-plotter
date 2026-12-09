#!/usr/bin/env python3
"""Offline DEM beam-blockage map builder (.npz) using stdlib + numpy ONLY.

Reads an uncompressed (or zlib-deflated) tiled/striped 16-bit GeoTIFF DEM
directly with Python's ``struct`` / ``zlib`` + ``numpy`` (no rasterio, no
tifffile, no GDAL).  Georeferencing is ALWAYS read from the file's own
``ModelPixelScaleTag`` (33550) + ``ModelTiepointTag`` (33922) (or
``ModelTransformationTag`` 34264), and nodata is read from ``GDAL_NODATA``
(42113) when present (falling back to the documented SRTM int16 sentinel
``-32768`` when tag 42113 is absent).

Ray & beam-blockage model
-------------------------
- Ray height uses ``radar_products.processing.beam_height_km`` (4/3-Earth
  Doviak-Zrnic slant-range geometry; imported, never re-derived).
- Geographic coordinates along each radial use spherical-Earth forward
  geodesy (``R = 6371.0 km``) from ``(--radar-lat, --radar-lon)``.
- At each elevation ``el``, azimuth ``az`` (1-deg steps, 0..359 deg), and
  slant range ``r`` (``range_centers_km``):
    - ``h_center = beam_height_km(r, el, radar_alt_km)``
    - ``h_top    = beam_height_km(r, el + beamwidth_deg / 2, radar_alt_km)``
    - ``h_bot    = beam_height_km(r, el - beamwidth_deg / 2, radar_alt_km)``
    - vertical beam half-radius ``a = 0.5 * (h_top - h_bot)``
    - normalized terrain intrusion ``y = (z_terrain_km - h_center) / a``
    - local circular-beam blocked area fraction (Bech et al. 2003,
      *J. Atmos. Oceanic Technol.* 20, 845-860):
      ``0`` for ``y <= -1``, ``1`` for ``y >= +1``, and
      ``(y * sqrt(1 - y^2) + arcsin(y) + pi/2) / pi`` for ``-1 < y < +1``.
    - cumulative blockage along each radial: ``maximum.accumulate`` over range
      so blocked energy behind a ridge never reappears.
- Coverage honesty:
    Before computing blockage, DEM extent and valid pixels are checked against:
    (1) the radar site, (2) Nusa Kambangan sector (180-270 deg), (3) western
    terrain sector (264-275 deg), and (4) the full 0-359 deg domain out to
    ``--max-range-km``.  If coverage is incomplete, the ``.npz`` is still
    written with ``partial=True``, ``coverage_fraction``, and a boolean
    ``covered`` mask, and an explicit ``PARTIAL`` warning is printed.
    Uncovered cells (and any range bins beyond an unmapped gap on a radial,
    since intervening terrain is unknown) are stored as ``NaN`` -- terrain is
    NEVER invented.

Output ``.npz`` layout
----------------------
- ``beam_blockage`` : float32 ``(n_elev, n_az, n_rng)`` in ``[0, 1]``, ``NaN`` where uncovered
- ``elevations_deg`` : float64 ``(n_elev,)``
- ``azimuth_centers_deg`` : float64 ``(n_az,)`` (0, 1, ..., 359 deg)
- ``range_centers_km`` : float64 ``(n_rng,)``
- ``covered`` : bool ``(n_az, n_rng)`` (True iff all DEM samples along radial up to bin are valid)
- ``coverage_fraction`` : float64 scalar
- ``partial`` : bool scalar
- ``empty`` : bool scalar
- Coverage diagnostics + radar site + DEM bounds + nodata provenance.

Usage:
    python scripts/build_beam_blockage.py \
        --dem ~/data/dem-jateng/dem_srtm_30m_jateng.tif \
        --radar-lat -7.645 --radar-lon 109.035 --radar-alt-km 0.03 \
        --output maps/beam_blockage.npz
"""

from __future__ import annotations

import argparse
import struct
import sys
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from radar_products.processing import beam_height_km

# Default 11 Cilacap elevations (0.5 to 20.5 deg); override via --elevations
# with exact posangle values from a host volume header if upper tilts differ.
DEFAULT_CILACAP_ELEVATIONS = (
    0.5, 1.3, 2.2, 3.3, 4.6, 6.2, 8.1, 10.4, 13.2, 16.5, 20.5,
)
DEFAULT_SRTM_INT16_NODATA = -32768
EARTH_RADIUS_KM = 6371.0

# TIFF field types: (struct_char, byte_size)
_TIFF_TYPES = {
    1: ("B", 1),   # BYTE
    2: ("c", 1),   # ASCII
    3: ("H", 2),   # SHORT
    4: ("I", 4),   # LONG
    5: ("II", 8),  # RATIONAL
    6: ("b", 1),   # SBYTE
    7: ("B", 1),   # UNDEFINED
    8: ("h", 2),   # SSHORT
    9: ("i", 4),   # SLONG
    10: ("ii", 8), # SRATIONAL
    11: ("f", 4),  # FLOAT
    12: ("d", 8),  # DOUBLE
    16: ("Q", 8),  # LONG8 (BigTIFF)
    17: ("q", 8),  # SLONG8 (BigTIFF)
    18: ("Q", 8),  # IFD8 (BigTIFF)
}


class GeoTiffReader:
    """Minimal stdlib+numpy GeoTIFF reader for single-band tiled/striped DEMs."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._fp = self.path.open("rb")
        self._tile_cache: dict[int, np.ndarray] = {}
        self._parse_header_and_ifd()

    def close(self) -> None:
        if self._fp is not None:
            self._fp.close()
            self._fp = None

    def __enter__(self) -> "GeoTiffReader":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _read_tag_values(self, endian: str, ttype: int, count: int, raw_val: bytes, bigtiff: bool):
        if ttype not in _TIFF_TYPES:
            return None
        fmt_char, unit_size = _TIFF_TYPES[ttype]
        total_bytes = count * unit_size
        inline_limit = 8 if bigtiff else 4
        if total_bytes <= inline_limit:
            data = raw_val[:total_bytes]
        else:
            offset_fmt = f"{endian}Q" if bigtiff else f"{endian}I"
            offset = struct.unpack(offset_fmt, raw_val)[0]
            pos = self._fp.tell()
            self._fp.seek(offset)
            data = self._fp.read(total_bytes)
            self._fp.seek(pos)

        if ttype == 2:  # ASCII
            return data.rstrip(b"\x00").decode("ascii", errors="replace")
        if ttype in (5, 10):  # RATIONAL / SRATIONAL
            pairs = struct.unpack(f"{endian}{count * 2}{fmt_char[0]}", data)
            return [
                pairs[2 * i] / pairs[2 * i + 1] if pairs[2 * i + 1] != 0 else float("nan")
                for i in range(count)
            ]
        values = struct.unpack(f"{endian}{count}{fmt_char}", data)
        return values[0] if count == 1 else list(values)

    def _parse_header_and_ifd(self) -> None:
        header = self._fp.read(8)
        if len(header) < 8:
            raise ValueError(f"File too small to be a TIFF: {self.path}")
        bom = header[:2]
        if bom == b"II":
            endian = "<"
        elif bom == b"MM":
            endian = ">"
        else:
            raise ValueError(f"Unsupported TIFF byte order {bom!r} in {self.path}")
        self.endian = endian
        magic = struct.unpack(f"{endian}H", header[2:4])[0]
        if magic == 42:
            bigtiff = False
            ifd_offset = struct.unpack(f"{endian}I", header[4:8])[0]
        elif magic == 43:
            bigtiff = True
            rest = self._fp.read(8)
            ifd_offset = struct.unpack(f"{endian}Q", rest)[0]
        else:
            raise ValueError(f"Unsupported TIFF magic {magic} in {self.path}")

        self._fp.seek(ifd_offset)
        if bigtiff:
            num_entries = struct.unpack(f"{endian}Q", self._fp.read(8))[0]
            entry_fmt = f"{endian}HHQ8s"
            entry_size = 20
        else:
            num_entries = struct.unpack(f"{endian}H", self._fp.read(2))[0]
            entry_fmt = f"{endian}HHI4s"
            entry_size = 12

        tags: dict[int, object] = {}
        for _ in range(num_entries):
            raw_entry = self._fp.read(entry_size)
            tag, ttype, count, raw_val = struct.unpack(entry_fmt, raw_entry)
            tags[tag] = self._read_tag_values(endian, ttype, count, raw_val, bigtiff)

        self.tags = tags
        self.width = int(tags[256])
        self.height = int(tags[257])
        bps = tags.get(258, 16)
        self.bits_per_sample = int(bps[0] if isinstance(bps, list) else bps)
        self.compression = int(tags.get(259, 1))
        self.samples_per_pixel = int(tags.get(277, 1))
        self.sample_format = int(tags.get(339, 2))  # 2 = signed int (SRTM int16 default)

        if self.samples_per_pixel != 1:
            raise ValueError(f"Expected single-band DEM, got SamplesPerPixel={self.samples_per_pixel}")
        if self.compression not in (1, 8, 32946):
            raise ValueError(
                f"Unsupported TIFF compression={self.compression} (expected 1=NONE or 8/32946=Deflate)"
            )

        self.dtype = self._resolve_numpy_dtype()

        # Tiled vs striped layout
        if 324 in tags:
            self.is_tiled = True
            self.tile_width = int(tags[322])
            self.tile_length = int(tags[323])
            offsets = tags[324]
            counts = tags[325]
            self.block_offsets = [int(offsets)] if not isinstance(offsets, list) else [int(x) for x in offsets]
            self.block_byte_counts = [int(counts)] if not isinstance(counts, list) else [int(x) for x in counts]
            self.tiles_across = (self.width + self.tile_width - 1) // self.tile_width
            self.tiles_down = (self.height + self.tile_length - 1) // self.tile_length
        elif 273 in tags:
            self.is_tiled = False
            self.rows_per_strip = int(tags.get(278, self.height))
            offsets = tags[273]
            counts = tags[279]
            self.block_offsets = [int(offsets)] if not isinstance(offsets, list) else [int(x) for x in offsets]
            self.block_byte_counts = [int(counts)] if not isinstance(counts, list) else [int(x) for x in counts]
        else:
            raise ValueError("GeoTIFF missing both TileOffsets (324) and StripOffsets (273).")

        # Georeferencing from Scale + Tiepoint (or ModelTransformation fallback)
        if 33550 in tags and 33922 in tags:
            scale = tags[33550]
            tie = tags[33922]
            self.scale_x = float(scale[0])
            self.scale_y = float(scale[1])
            self.tie_i = float(tie[0])
            self.tie_j = float(tie[1])
            self.tie_x = float(tie[3])
            self.tie_y = float(tie[4])
            # Affine: lon = origin_lon + col * dx, lat = origin_lat + row * dy
            self.origin_lon = self.tie_x - self.tie_i * self.scale_x
            self.origin_lat = self.tie_y + self.tie_j * self.scale_y
            self.dx = self.scale_x
            self.dy = -self.scale_y
        elif 34264 in tags:
            m = [float(v) for v in tags[34264]]
            if abs(m[1]) > 1e-12 or abs(m[4]) > 1e-12:
                raise ValueError("Rotated GeoTIFF ModelTransformationTag is not supported.")
            self.dx = m[0]
            self.origin_lon = m[3]
            self.dy = m[5]
            self.origin_lat = m[7]
        else:
            raise ValueError(
                "GeoTIFF missing georeferencing tags (ModelPixelScaleTag 33550 + "
                "ModelTiepointTag 33922, or ModelTransformationTag 34264)."
            )

        # GeoKeys summary (tag 34735)
        self.geokeys = self._parse_geokeys(tags.get(34735))

        # Nodata from GDAL_NODATA tag (42113), else documented SRTM int16 assumption
        if 42113 in tags and str(tags[42113]).strip() != "":
            self.nodata_value = float(str(tags[42113]).strip())
            self.nodata_source = "GDAL_NODATA tag 42113"
        else:
            self.nodata_value = float(DEFAULT_SRTM_INT16_NODATA)
            self.nodata_source = (
                f"assumed SRTM int16 sentinel ({DEFAULT_SRTM_INT16_NODATA}; tag 42113 absent)"
            )

        lon_a = self.origin_lon
        lon_b = self.origin_lon + self.width * self.dx
        lat_a = self.origin_lat
        lat_b = self.origin_lat + self.height * self.dy
        self.lon_min = min(lon_a, lon_b)
        self.lon_max = max(lon_a, lon_b)
        self.lat_min = min(lat_a, lat_b)
        self.lat_max = max(lat_a, lat_b)

    def _resolve_numpy_dtype(self) -> np.dtype:
        prefix = self.endian
        if self.bits_per_sample == 16 and self.sample_format == 2:
            return np.dtype(f"{prefix}i2")
        if self.bits_per_sample == 16 and self.sample_format == 1:
            return np.dtype(f"{prefix}u2")
        if self.bits_per_sample == 32 and self.sample_format == 3:
            return np.dtype(f"{prefix}f4")
        if self.bits_per_sample == 32 and self.sample_format == 2:
            return np.dtype(f"{prefix}i4")
        raise ValueError(
            f"Unsupported DEM sample type: BitsPerSample={self.bits_per_sample}, "
            f"SampleFormat={self.sample_format}"
        )

    @staticmethod
    def _parse_geokeys(raw_keys) -> dict[int, int]:
        if not isinstance(raw_keys, list) or len(raw_keys) < 4:
            return {}
        n_keys = int(raw_keys[3])
        parsed: dict[int, int] = {}
        for i in range(n_keys):
            base = 4 + 4 * i
            if base + 3 >= len(raw_keys):
                break
            key_id, tiff_tag_loc, count, val_offset = raw_keys[base : base + 4]
            if int(tiff_tag_loc) == 0 and int(count) == 1:
                parsed[int(key_id)] = int(val_offset)
        return parsed

    def _decode_block(self, block_idx: int, rows: int, cols: int) -> np.ndarray:
        cached = self._tile_cache.get(block_idx)
        if cached is not None:
            return cached
        offset = self.block_offsets[block_idx]
        nbytes = self.block_byte_counts[block_idx]
        self._fp.seek(offset)
        raw = self._fp.read(nbytes)
        if self.compression in (8, 32946):
            raw = zlib.decompress(raw)
        arr = np.frombuffer(raw, dtype=self.dtype, count=rows * cols).reshape((rows, cols))
        # Keep bounded cache so large DEMs stay well within VM/host RAM.
        if len(self._tile_cache) >= 4096:
            self._tile_cache.clear()
        self._tile_cache[block_idx] = arr
        return arr

    def sample_latlon(self, lat_deg: np.ndarray, lon_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Sample DEM elevation (metres) at arbitrary ``(lat_deg, lon_deg)`` arrays.

        Returns ``(elev_m, valid_mask)`` where out-of-extent or nodata pixels
        have ``valid_mask == False`` and ``elev_m == np.nan``.  Never invents
        terrain for uncovered coordinates.
        """
        lat_arr = np.asarray(lat_deg, dtype=float)
        lon_arr = np.asarray(lon_deg, dtype=float)
        shape = np.broadcast_shapes(lat_arr.shape, lon_arr.shape)
        lat_flat = np.broadcast_to(lat_arr, shape).ravel()
        lon_flat = np.broadcast_to(lon_arr, shape).ravel()

        col_f = (lon_flat - self.origin_lon) / self.dx
        row_f = (lat_flat - self.origin_lat) / self.dy
        cols = np.floor(col_f).astype(np.int64)
        rows = np.floor(row_f).astype(np.int64)

        in_bounds = (
            np.isfinite(col_f)
            & np.isfinite(row_f)
            & (cols >= 0)
            & (cols < self.width)
            & (rows >= 0)
            & (rows < self.height)
        )

        elev = np.full(lat_flat.size, np.nan, dtype=np.float64)
        valid = np.zeros(lat_flat.size, dtype=bool)
        idx = np.flatnonzero(in_bounds)
        if idx.size == 0:
            return elev.reshape(shape), valid.reshape(shape)

        r_in = rows[idx]
        c_in = cols[idx]

        if self.is_tiled:
            tr = r_in // self.tile_length
            tc = c_in // self.tile_width
            block_ids = tr * self.tiles_across + tc
            lr = r_in % self.tile_length
            lc = c_in % self.tile_width
            order = np.argsort(block_ids, kind="mergesort")
            s_blocks = block_ids[order]
            s_idx = idx[order]
            s_lr = lr[order]
            s_lc = lc[order]
            splits = np.flatnonzero(np.diff(s_blocks)) + 1
            starts = np.concatenate(([0], splits))
            ends = np.concatenate((splits, [s_blocks.size]))
            for st, en in zip(starts, ends):
                bid = int(s_blocks[st])
                tile = self._decode_block(bid, self.tile_length, self.tile_width)
                elev[s_idx[st:en]] = tile[s_lr[st:en], s_lc[st:en]].astype(np.float64)
        else:
            strip_ids = r_in // self.rows_per_strip
            lr = r_in % self.rows_per_strip
            order = np.argsort(strip_ids, kind="mergesort")
            s_strips = strip_ids[order]
            s_idx = idx[order]
            s_lr = lr[order]
            s_c = c_in[order]
            splits = np.flatnonzero(np.diff(s_strips)) + 1
            starts = np.concatenate(([0], splits))
            ends = np.concatenate((splits, [s_strips.size]))
            for st, en in zip(starts, ends):
                sid = int(s_strips[st])
                rows_in_strip = min(self.rows_per_strip, self.height - sid * self.rows_per_strip)
                strip = self._decode_block(sid, rows_in_strip, self.width)
                elev[s_idx[st:en]] = strip[s_lr[st:en], s_c[st:en]].astype(np.float64)

        is_nodata = ~np.isfinite(elev) | np.isclose(elev, self.nodata_value, atol=1e-6)
        elev[is_nodata] = np.nan
        valid[idx] = ~is_nodata[idx]
        return elev.reshape(shape), valid.reshape(shape)


def polar_to_latlon(
    radar_lat: float,
    radar_lon: float,
    azimuth_deg: np.ndarray,
    ground_range_km: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Spherical-Earth forward geodesy from radar site to ``(az, ground_range)``."""
    lat1 = np.deg2rad(radar_lat)
    lon1 = np.deg2rad(radar_lon)
    az = np.deg2rad(azimuth_deg)[:, None]
    delta = np.asarray(ground_range_km, dtype=float)[None, :] / EARTH_RADIUS_KM

    sin_lat2 = np.sin(lat1) * np.cos(delta) + np.cos(lat1) * np.sin(delta) * np.cos(az)
    lat2 = np.arcsin(np.clip(sin_lat2, -1.0, 1.0))
    lon2 = lon1 + np.arctan2(
        np.sin(az) * np.sin(delta) * np.cos(lat1),
        np.cos(delta) - np.sin(lat1) * np.sin(lat2),
    )
    return np.rad2deg(lat2), np.rad2deg(lon2)


def circular_beam_blockage_fraction(terrain_km: np.ndarray, h_center_km: np.ndarray, half_radius_km: np.ndarray) -> np.ndarray:
    """Bech et al. (2003) circular-beam partial blockage fraction in ``[0, 1]``."""
    safe_a = np.maximum(half_radius_km, 1e-6)
    y = (terrain_km - h_center_km) / safe_a
    pbb = np.zeros_like(y, dtype=np.float64)
    full = y >= 1.0
    partial = (y > -1.0) & (y < 1.0)
    pbb[full] = 1.0
    yp = y[partial]
    pbb[partial] = (yp * np.sqrt(np.maximum(0.0, 1.0 - yp * yp)) + np.arcsin(yp) + 0.5 * np.pi) / np.pi
    return np.clip(pbb, 0.0, 1.0)


def compute_beam_blockage(
    reader: GeoTiffReader,
    radar_lat: float,
    radar_lon: float,
    radar_alt_km: float,
    elevations_deg: list[float] | tuple[float, ...],
    max_range_km: float = 250.0,
    range_step_km: float = 0.5,
    beamwidth_deg: float = 1.0,
) -> dict:
    """Evaluate DEM coverage and compute cumulative polar beam blockage."""
    azimuth_centers_deg = np.arange(360, dtype=np.float64)
    n_bins = max(1, int(round(max_range_km / range_step_km)))
    range_centers_km = (np.arange(n_bins, dtype=np.float64) + 0.5) * range_step_km
    elevs = np.asarray(elevations_deg, dtype=np.float64)

    # 1. Coverage check FIRST (radar site + sectors + full radial domain)
    site_elev_m, site_valid = reader.sample_latlon(np.array([radar_lat]), np.array([radar_lon]))
    radar_site_covered = bool(site_valid[0])
    radar_site_dem_m = float(site_elev_m[0]) if radar_site_covered else float("nan")

    lat_grid, lon_grid = polar_to_latlon(radar_lat, radar_lon, azimuth_centers_deg, range_centers_km)
    terrain_m, valid_sample = reader.sample_latlon(lat_grid, lon_grid)

    # Along any radial, once a bin falls outside valid DEM coverage, intervening
    # terrain to further range bins is unknown -- never pretend blockage is 0%.
    covered_radial = np.cumprod(valid_sample, axis=1).astype(bool)

    nk_az = (azimuth_centers_deg >= 180.0) & (azimuth_centers_deg <= 270.0)
    west_az = (azimuth_centers_deg >= 264.0) & (azimuth_centers_deg <= 275.0)
    nk_near_rng = range_centers_km <= 50.0

    coverage_fraction = float(covered_radial.mean())
    coverage_full_radials_fraction = float(covered_radial.all(axis=1).mean())
    coverage_nk = float(covered_radial[nk_az, :].mean())
    coverage_nk_near = float(covered_radial[nk_az][:, nk_near_rng].mean()) if nk_near_rng.any() else 0.0
    coverage_west = float(covered_radial[west_az, :].mean())

    partial = bool((not radar_site_covered) or (coverage_fraction < 1.0))
    empty = bool(not covered_radial.any())

    # 2. Cumulative beam blockage along each radial for each elevation
    terrain_km = terrain_m / 1000.0
    half_bw = beamwidth_deg / 2.0
    blockage = np.full((elevs.size, azimuth_centers_deg.size, range_centers_km.size), np.nan, dtype=np.float32)

    for e_idx, el_deg in enumerate(elevs):
        cos_el = max(float(np.cos(np.deg2rad(el_deg))), 1e-6)
        slant_km = range_centers_km / cos_el
        h_center = beam_height_km(slant_km, el_deg, radar_alt_km)
        h_top = beam_height_km(slant_km, el_deg + half_bw, radar_alt_km)
        h_bot = beam_height_km(slant_km, el_deg - half_bw, radar_alt_km)
        half_radius = 0.5 * (h_top - h_bot)

        # Compute local blockage on valid cells (temporarily use -inf on invalid
        # cells for accumulate, then strictly mask all ~covered_radial to NaN).
        safe_terrain = np.where(covered_radial, terrain_km, -1e9)
        local_pbb = circular_beam_blockage_fraction(
            safe_terrain, h_center[None, :], half_radius[None, :]
        )
        cum_pbb = np.maximum.accumulate(local_pbb, axis=1)
        cum_pbb = np.where(covered_radial, cum_pbb, np.nan)
        blockage[e_idx] = cum_pbb.astype(np.float32)

    return {
        "beam_blockage": blockage,
        "elevations_deg": elevs,
        "azimuth_centers_deg": azimuth_centers_deg,
        "range_centers_km": range_centers_km,
        "covered": covered_radial,
        "coverage_fraction": np.array(coverage_fraction, dtype=np.float64),
        "coverage_full_radials_fraction": np.array(coverage_full_radials_fraction, dtype=np.float64),
        "coverage_nusa_kambangan_fraction": np.array(coverage_nk, dtype=np.float64),
        "coverage_nusa_kambangan_near50km_fraction": np.array(coverage_nk_near, dtype=np.float64),
        "coverage_west_terrain_fraction": np.array(coverage_west, dtype=np.float64),
        "radar_site_covered": np.array(radar_site_covered),
        "radar_site_dem_m": np.array(radar_site_dem_m, dtype=np.float64),
        "partial": np.array(partial),
        "empty": np.array(empty),
        "radar_lat": np.array(float(radar_lat), dtype=np.float64),
        "radar_lon": np.array(float(radar_lon), dtype=np.float64),
        "radar_alt_km": np.array(float(radar_alt_km), dtype=np.float64),
        "beamwidth_deg": np.array(float(beamwidth_deg), dtype=np.float64),
        "max_range_km": np.array(float(max_range_km), dtype=np.float64),
        "dem_bounds_lonlat": np.array(
            [reader.lon_min, reader.lon_max, reader.lat_min, reader.lat_max], dtype=np.float64
        ),
        "nodata_value": np.array(float(reader.nodata_value), dtype=np.float64),
        "nodata_source": np.array(str(reader.nodata_source)),
    }


def _parse_elevations(raw: str) -> list[float]:
    return [float(tok.strip()) for tok in raw.split(",") if tok.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build DEM beam-blockage .npz map using stdlib + numpy GeoTIFF reader only.",
    )
    parser.add_argument("--dem", type=Path, required=True, help="Path to uncompressed/deflate GeoTIFF DEM.")
    parser.add_argument("--radar-lat", type=float, required=True, help="Radar latitude (degrees north).")
    parser.add_argument("--radar-lon", type=float, required=True, help="Radar longitude (degrees east).")
    parser.add_argument("--radar-alt-km", type=float, required=True, help="Radar antenna altitude (km MSL).")
    parser.add_argument("--output", type=Path, required=True, help="Output .npz path.")
    parser.add_argument(
        "--max-range-km",
        type=float,
        default=250.0,
        help="Maximum ground range to evaluate (km, default: 250.0).",
    )
    parser.add_argument(
        "--range-step-km",
        type=float,
        default=0.5,
        help="Radial range bin step (km, default: 0.5).",
    )
    parser.add_argument(
        "--beamwidth-deg",
        type=float,
        default=1.0,
        help="3-dB full radar beamwidth (deg, default: 1.0).",
    )
    parser.add_argument(
        "--elevations",
        type=str,
        default=",".join(f"{e:g}" for e in DEFAULT_CILACAP_ELEVATIONS),
        help="Comma-separated elevation angles in deg (default: 11 Cilacap tilts 0.5..20.5).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.dem.exists():
        print(f"DEM file not found: {args.dem}", file=sys.stderr)
        return 1

    elevations = _parse_elevations(args.elevations)
    with GeoTiffReader(args.dem) as reader:
        print("=== build_beam_blockage: DEM & Coverage Report ===")
        print(f"  DEM file               : {args.dem}")
        print(f"  dimensions             : {reader.width} x {reader.height} px ({reader.dtype})")
        print(f"  compression            : {reader.compression} ({'tiled ' + str(reader.tile_width) + 'x' + str(reader.tile_length) if reader.is_tiled else 'striped'})")
        print(f"  lon extent             : [{reader.lon_min:.6f}, {reader.lon_max:.6f}] (dx={reader.dx:.8f})")
        print(f"  lat extent             : [{reader.lat_min:.6f}, {reader.lat_max:.6f}] (dy={reader.dy:.8f})")
        print(f"  nodata                 : {reader.nodata_value:g} ({reader.nodata_source})")
        print(f"  GeoKeys (inline)       : {reader.geokeys}")
        print(f"  radar site             : lat={args.radar_lat:.5f}, lon={args.radar_lon:.5f}, alt={args.radar_alt_km:.3f} km")
        print(f"  domain                 : 0-359 deg x 0-{args.max_range_km:g} km (step {args.range_step_km:g} km), {len(elevations)} elevs")

        payload = compute_beam_blockage(
            reader=reader,
            radar_lat=args.radar_lat,
            radar_lon=args.radar_lon,
            radar_alt_km=args.radar_alt_km,
            elevations_deg=elevations,
            max_range_km=args.max_range_km,
            range_step_km=args.range_step_km,
            beamwidth_deg=args.beamwidth_deg,
        )

    cov_all = float(payload["coverage_fraction"])
    cov_rad = float(payload["coverage_full_radials_fraction"])
    cov_nk = float(payload["coverage_nusa_kambangan_fraction"])
    cov_nk50 = float(payload["coverage_nusa_kambangan_near50km_fraction"])
    cov_west = float(payload["coverage_west_terrain_fraction"])
    site_ok = bool(payload["radar_site_covered"])
    is_partial = bool(payload["partial"])

    print(f"  radar site covered     : {site_ok} (DEM elev {float(payload['radar_site_dem_m']):.1f} m)")
    print(f"  full domain cells      : {cov_all:.2%}")
    print(f"  full radials (100%)    : {cov_rad:.2%}")
    print(f"  Nusa Kambangan 180-270 : {cov_nk:.2%} (0-50 km: {cov_nk50:.2%})")
    print(f"  western terrain 264-275: {cov_west:.2%}")
    print(f"  status                 : {'PARTIAL' if is_partial else 'COMPLETE'}")

    if is_partial:
        print(
            "WARNING: PARTIAL DEM COVERAGE -- uncovered cells (and bins beyond any "
            "radial DEM gap) are stored as NaN (no-data) and flagged partial=True. "
            "Never treat uncovered cells as zero blockage."
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, **payload)
    print(f"  wrote blockage map     : {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
