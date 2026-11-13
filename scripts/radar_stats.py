import sys
from pathlib import Path

import numpy as np

from radar_products.qc import apply_quality_control
from radar_products.source import load_radar_file

SRC = Path(sys.argv[1])
vol = load_radar_file(SRC)
slices = vol["slice_data_list"]
site = vol["radar_site"]
THRESH = [10, 20, 30, 40, 50]

print("=== FILE ===")
print("  nama      :", SRC.name)
print("  waktu     :", vol["time_label"])
print("  site      :", site["name"], "(%.4f, %.4f)" % (site["lat"], site["lon"]))
print("  slice     :", len(slices))


def latlon(az_deg, rng_km):
    from math import cos, sin, radians
    lat = site["lat"] + (rng_km * cos(radians(az_deg))) / 111.32
    lon = site["lon"] + (rng_km * sin(radians(az_deg))) / (111.32 * cos(radians(lat)))
    return lat, lon


# ---------- sebelum QC ----------
valid_raw = 0
mentah = (None, None, None, None)
for sl in slices:
    f = np.ma.filled(np.ma.asarray(sl["field"], dtype=float), np.nan)
    ok = np.isfinite(f)
    valid_raw += int(ok.sum())
    if ok.any():
        i = int(np.nanargmax(np.where(ok, f, -999)))
        a, r = np.unravel_index(i, f.shape)
        nilai = float(f[a, r])
        if mentah[0] is None or nilai > mentah[0]:
            mentah = (nilai, float(sl["elevation"]),
                      float(sl["azimuth_centers"][a]),
                      float(sl["range_edges_km"][r]))

# ---------- QC ----------
slices, report = apply_quality_control(slices, SRC)

tot_kept = 0
hitung = {t: 0 for t in THRESH}
kuadran = {"TL (barat laut)": 0, "TR (timur laut)": 0, "BL (barat daya)": 0, "BR (tenggara)": 0}
puncak = (None, None, None, None)

for sl in slices:
    f = np.ma.filled(np.ma.asarray(sl["field"], dtype=float), np.nan)
    ok = np.isfinite(f)
    tot_kept += int(ok.sum())
    if ok.any():
        i = int(np.nanargmax(np.where(ok, f, -999)))
        a, r = np.unravel_index(i, f.shape)
        nilai = float(f[a, r])
        if puncak[0] is None or nilai > puncak[0]:
            puncak = (nilai, float(sl["elevation"]),
                      float(sl["azimuth_centers"][a]), float(sl["range_edges_km"][r]))
    for t in THRESH:
        hitung[t] += int((ok & (f >= t)).sum())
    if float(sl["elevation"]) <= 1.0:
        f2 = np.where(ok, f, -999)
        for a_idx in range(f2.shape[0]):
            kuat = (f2[a_idx] >= 30).sum()
            if not kuat:
                continue
            az = float(sl["azimuth_centers"][a_idx]) % 360
            if az < 90:
                kuadran["TR (timur laut)"] += int(kuat)
            elif az < 180:
                kuadran["BR (tenggara)"] += int(kuat)
            elif az < 270:
                kuadran["BL (barat daya)"] += int(kuat)
            else:
                kuadran["TL (barat laut)"] += int(kuat)

print("\n=== QC ===")
dibuang = valid_raw - tot_kept
print("  gate valid sebelum QC : %d" % valid_raw)
print("  gate tersisa          : %d" % tot_kept)
print("  dibuang               : %d (%.1f%%)" % (dibuang, 100.0 * dibuang / max(valid_raw, 1)))
try:
    per = {}
    bands = {}
    for s in report.get("sweeps", []):
        for k, v in s.items():
            if k.startswith("removed_"):
                per[k] = per.get(k, 0) + int(v)
        for band, count in (s.get("range_bands_km") or {}).items():
            bands[band] = bands.get(band, 0) + int(count)
    if per:
        print("  rincian per aturan:")
        for k, v in sorted(per.items(), key=lambda x: -x[1]):
            print("    %-22s %8d  (%.1f%%)" % (k, v, 100.0 * v / max(valid_raw, 1)))
    if bands:
        print("  rincian per jarak:")
        for band in sorted(bands, key=lambda b: float(b.split("-")[0])):
            v = bands[band]
            print("    %-22s %8d  (%.1f%%)" % (band + " km", v, 100.0 * v / max(valid_raw, 1)))
except Exception as exc:  # struktur report bisa berubah
    print("  (rincian per aturan tidak terbaca:", exc, ")")

print("\n=== DISTRIBUSI dBZ (sesudah QC) ===")
for t in THRESH:
    print("  >=%-3d : %8d gate  (%.2f%% dari gate valid)"
          % (t, hitung[t], 100.0 * hitung[t] / max(valid_raw, 1)))

print("\n=== PUNCAK ===")
print("  mentah volume : %.2f dBZ (elev %.1f, azimut %.0f, jarak %.1f km)"
      % (mentah[0], mentah[1], mentah[2], mentah[3]))
la, lo = latlon(mentah[2], mentah[3])
print("                  posisi %.3f, %.3f" % (la, lo))
print("  sesudah QC    : %.2f dBZ (elev %.1f, azimut %.0f, jarak %.1f km)"
      % (puncak[0], puncak[1], puncak[2], puncak[3]))
la, lo = latlon(puncak[2], puncak[3])
print("                  posisi %.3f, %.3f" % (la, lo))

print("\n=== KUADRAN >=30 dBZ (elevasi <=1 derajat) ===")
total = sum(kuadran.values()) or 1
for k, v in sorted(kuadran.items(), key=lambda x: -x[1]):
    print("  %-16s %7d gate (%.1f%%)" % (k, v, 100.0 * v / total))