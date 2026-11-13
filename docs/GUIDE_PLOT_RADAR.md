# Panduan Plot Radar Cilacap — `radar-plotter`

Dokumen ini untuk dua hal: **menghasilkan citra radar** dan **mengubah perilaku plotter-nya**.
Semua perintah di sini sudah dijalankan dan terbukti di server ini (11–13 Nov 2026).

- Host: `DESKTOP-HTACSDA` / `100.105.226.59`, user `twl`
- Repo: `/home/twl/apps/radar-plotter`
- Data radar: `/mnt/qnap_radar/Radar/YYYY/MM/DD/HH/*.vol.nc4`
- Image: `radar-plotter:local`
- Citra terakhir yang terbukti jalan: `3900 × 2400 px`, legend pita 5–75 dBZ langkah 5

---

## 0. Ringkasan 30 detik

```bash
cd /home/twl/apps/radar-plotter

# 1) cari file terbaru
FILE=$(find /mnt/qnap_radar/Radar/2026/11 -name '*dBZ.vol.nc4' | sort | tail -1)

# 2) render ke folder sementara
mkdir -p /tmp/radar-out
docker run --rm --user $(id -u):$(id -g) \
  -e PYTHONPATH=/app \
  -v /mnt/qnap_radar:/mnt/qnap_radar:ro \
  -v /home/twl/apps/radar-plotter:/app \
  -v /tmp/radar-out:/out \
  -w /app radar-plotter:local \
  python main.py --input "$FILE" --output-dir /out --product cmax

# 3) hasilnya
find /tmp/radar-out -name '*.png'
```

Itu saja. Bagian 2 menjelaskan tiap bagian perintahnya, bagian 4 untuk mengubah tampilan.

---

## 1. Peta file — mana untuk apa

Jangan cari-cari lagi. Perubahan tampilan hampir selalu jatuh di `radar_products/`.

| Kebutuhan | File |
|---|---|
| Daftar knob tampilan & QC | `radar_products/config.py` |
| Warna, palet, batas legend | `radar_products/field_specs.py` (skala vendor aktif); `REFLECTIVITY_*` di `config.py` hanya fallback lama |
| QC (noise, clutter, biologis) | `radar_products/qc.py` + knob `QC_*` |
| Buang bintik kecil (despeckle tampilan) | `radar_products/display_filters.py` |
| Gambar peta, overlay, alpha | `radar_products/plotting.py` |
| Panel samping, legend, judul, footer | `radar_products/annotations.py` |
| Basemap satelit & batas kecamatan | `radar_products/map_layers.py` |
| Baca file NetCDF / Rainbow | `radar_products/netcdf_reader.py`, `rainbow_reader.py` |
| Rumus produk (CMAX/PPI/CAPPI/PCAPPI/SRI) | `radar_products/products/` |
| Pemilihan elevasi dari volume parsial | `radar_products/volume_policy.py` |
| CLI sekali jalan | `main.py` |
| Konsumen otomatis (Redis) | `worker.py` |
| Test | `tests/` |
| Statistik angka (skrip bantu) | `scripts/radar_stats.py` |

Referensi tambahan yang sudah ada: `docs/RUNBOOK_OPERATIONS.md`,
`docs/RADAR_FIELD_SEMANTICS.md`, `docs/FORECASTER_PRODUCT_READINESS.md`.

---

## 2. Plot manual

### 2.1 Pilih file input

Data tersusun per jam UTC:

```
/mnt/qnap_radar/Radar/2026/11/12/18/2026111218000000dBZ.vol.nc4
                       └──┬──┘ └┬┘ └┬┘ └────────┬─────────┘
                        2026  11  12        18:00 UTC
```

Satu jam berisi 6 scan (tiap 10 menit): `1800`, `1810`, `1820`, `1830`, `1840`, `1850`.

```bash
find /mnt/qnap_radar/Radar/2026/11/12/18 -name '*dBZ.vol.nc4' | sort
find /mnt/qnap_radar/Radar -name '*dBZ.vol.nc4' -printf '%TY-%Tm-%Td %TH:%TM %p\n' | sort -r | head -5
```

Jam di nama file adalah **UTC**. 18:00 UTC = 01:00 WIB keesokan harinya.

### 2.2 Jalankan render

```bash
cd /home/twl/apps/radar-plotter
mkdir -p /tmp/radar-out

docker run --rm --user $(id -u):$(id -g) \
  -e PYTHONPATH=/app \
  -v /mnt/qnap_radar:/mnt/qnap_radar:ro \
  -v /home/twl/apps/radar-plotter:/app \
  -v /tmp/radar-out:/out \
  -w /app radar-plotter:local \
  python main.py \
    --input /mnt/qnap_radar/Radar/2026/11/12/18/2026111218000000dBZ.vol.nc4 \
    --output-dir /out \
    --product cmax
```

Arti tiap bagian:

- `--user $(id -u):$(id -g)` — **wajib** kalau folder output milik `twl`. Image berjalan sebagai uid `65532`; tanpa flag ini muncul `PermissionError: '/out/2026'`. Alternatif: `chmod 777` folder output.
- `-v .../radar-plotter:/app` — kode dari working tree, **bukan** dari image. Jadi edit kode langsung kepakai tanpa rebuild.
- `-v /tmp/radar-out:/out` — folder output di host, harus ada dan bisa ditulis.
- `-e PYTHONPATH=/app` — supaya `radar_products` bisa diimpor.
- `--input` harus **path absolut** yang terlihat dari dalam container.

### 2.3 Di mana hasilnya

```
/tmp/radar-out/2026/11/12/1800/cmax/cmax_2026111218000000dBZ_vol_nc4.png
```

Polanya: `<output-dir>/YYYY/MM/DD/HHMM/<produk>/<produk>_<nama-file-input>.png`

> Catatan: `README.md` bagian *Manual run* masih menulis `output/YYYYMMDD/HHMM/...`.
> Itu **tidak sesuai** kode saat ini. Yang benar pola di atas.

Selain PNG, `main.py` juga menulis manifest (`output_manifest.json`) di root output.

### 2.4 Produk yang tersedia

```bash
--product cmax     # reflektivitas maksimum sepanjang kolom  (default)
--product ppi      # satu elevasi, lihat PPI_ELEVATION_DEG
--product cappi    # irisan ketinggian konstan, CAPPI_HEIGHT_KM
--product pcappi   # pseudo-CAPPI, PCAPPI_HEIGHT_KM
--product sri      # rain rate dari Z-R, SRI_ZR_A / SRI_ZR_B
```

Contoh PPI di elevasi 0,5° (sudah diuji):

```bash
docker run --rm --user $(id -u):$(id -g) -e PYTHONPATH=/app \
  -v /mnt/qnap_radar:/mnt/qnap_radar:ro \
  -v /home/twl/apps/radar-plotter:/app -v /tmp/radar-out:/out -w /app \
  radar-plotter:local python main.py \
  --input /mnt/qnap_radar/Radar/2026/11/12/18/2026111218000000dBZ.vol.nc4 \
  --output-dir /out --product ppi
```

Hasil: `.../1800/ppi/ppi_2026111218000000dBZ_vol_nc4.png`

### 2.5 Kalau mau lebih cepat

Simpan sebagai fungsi di `~/.bashrc`:

```bash
radar() {  # radar <file-nc4> [produk]
  local f="$1" p="${2:-cmax}"
  docker run --rm --user $(id -u):$(id -g) -e PYTHONPATH=/app \
    -v /mnt/qnap_radar:/mnt/qnap_radar:ro \
    -v /home/twl/apps/radar-plotter:/app -v /tmp/radar-out:/out -w /app \
    radar-plotter:local python main.py --input "$f" --output-dir /out --product "$p"
}
```

---

## 3. Rebuild: kapan perlu, kapan tidak

Ini yang paling sering bikin bingung.

**Render manual (cara di atas): tidak perlu rebuild.**
Repo di-mount ke `/app`, jadi kode yang dipakai adalah isi working tree apa adanya.

**Worker otomatis: wajib rebuild + recreate.**
`docker-compose.yml` hanya me-mount data, `output`, dan `cache` — kode worker **ter-bake** di dalam image.

```bash
cd /home/twl/apps/radar-plotter
docker build --build-arg GIT_COMMIT=$(git rev-parse --short HEAD) -t radar-plotter:local .
docker compose up -d --force-recreate radar-plotter
docker ps --filter name=radar-plotter
```

`GIT_COMMIT` membakar versi perangkat lunak ke dalam image
(`PLOTTER_VERSION`, tampil di panel PNG dan di `latest.json`). Tanpa
argumen ini versinya `unknown`. `.env` dikecualikan dari build
(`.dockerignore`), jadi kunci MapTiler tidak pernah masuk image.

Kalau lupa recreate, gejalanya: citra produksi masih memakai tampilan lama
(misal colorbar masih gradien padahal kode sudah pita).

---

## 4. Cara edit plotter

Aturan umumnya: **ubah `radar_products/config.py` dulu**, baru sentuh kode kalau
knob-nya belum ada. Semua nilai di bawah sudah ada dan dipakai.

### 4.1 Kehalusan gambar

```python
# radar_products/config.py
DISPLAY_SMOOTH_SIGMA = 4.0     # L49 — makin besar makin halus, makin "gepeng"
GRID_RESOLUTION_KM = 0.05      # L47 — 50 m per sel tampilan
RADAR_OVERLAY_INTERPOLATION = "bilinear"   # L72
RADAR_OVERLAY_ALPHA = 0.9      # L100 — dekat 1 supaya warna peta sama dengan legenda
```

`sigma 4.0` di grid 50 m melebarkan gate tunggal sekitar ±400 m. Kalau bintik
halus terasa terlalu banyak, turunkan sigma dulu sebelum menaikkan filter area.

### 4.2 Ambang dan bintik kecil

```python
DISPLAY_MIN_DBZ = 10.0                 # L48 — di bawah ini tidak digambar
DISPLAY_MIN_ECHO_AREA_KM2 = 2.0        # L66 — klaster lebih kecil dibuang
DISPLAY_KEEP_CLUSTER_PEAK_DBZ = 45.0   # L69 — kecuali klaster punya inti >= ini
```

Filter ini **hanya tampilan**: `plot_product()` tidak mengubah data, dan ekspor
NetCDF menyimpan medan sebelum filter. Jadi angka laporan tidak terpengaruh.

### 4.3 Legend

```python
LEGEND_STYLE = "gradient"              # peta kontinu -> legend harus ramp yang sama
LEGEND_TRIM_TO_DISPLAY_MIN = True      # legend mulai dari 10 dBZ (batas display)
```

Palet dan labelnya hidup di `radar_products/field_specs.py`
(`VENDOR_CMAX_LABELS`, `VENDOR_CMAX_COLORS` — skala vendor, 5–75 dBZ
per 5 dBZ). `REFLECTIVITY_*` di `config.py` adalah skala lama yang
hanya dipakai sebagai fallback — mengubahnya tidak mengubah legend dBZ.
Nilai di atas 75 dBZ memakai warna over magenta (`#ff00e8`) yang
tampil sebagai pita sendiri di atas legend dengan label `>75`.

Kalau mengubah jumlah pita, **ubah `LABELS` dan `COLORS` bersamaan** —
jumlahnya harus konsisten atau legend akan meleset.

### 4.4 QC (hati-hati)

```python
QC_ENABLED = True                # L78
QC_NOISE_SQI_MIN = 0.50          # L79
QC_NOISE_DBZ_MAX = 20.0          # L80
QC_CLUTTER_RHOHV_MAX = 0.85      # L81
QC_CLUTTER_DBZ_MAX = 30.0        # L82
QC_BIO_ZDR_MIN = 4.0             # L83
QC_BIO_RHOHV_MAX = 0.85          # L84
QC_BIO_DBZ_MAX = 25.0            # L88 — PLAFON. jangan dihapus.
QC_DESPECKLE = True              # L89
QC_DESPECKLE_MIN_NEIGHBOURS = 1  # L90
QC_DESPECKLE_DBZ_MAX = 30.0      # L91
```

`QC_BIO_DBZ_MAX` ada karena aturan biologis (`ZDR > 4` dan `RhoHV < 0.85`) punya
tanda tangan yang **sama** dengan hujan es / inti fase campuran. Tanpa plafon,
aturan itu ikut membuang inti konveksi — pernah terukur membuang 8.132 gate
≥30 dBZ dan 692 gate ≥40 dBZ dalam satu scan. Kalau mengubah `QC_BIO_*`,
**selalu** cek ulang jumlah gate ≥40 dBZ sebelum vs sesudah.

### 4.5 Area tampilan

```python
PLOT_RANGE_X_KM = 80.0    # L93
PLOT_RANGE_Y_KM = 60.0    # L94
CMAX_RANGE_X_KM = 80.0    # L95
CMAX_RANGE_Y_KM = 60.0    # L96
```

Jadi tampilan 160 × 120 km. Menaikkan angka ini memperluas area tetapi
mengecilkan detail — gate 50 m akan terlihat makin halus/gepeng.

### 4.6 Tulisan di panel

```python
SIDE_PANEL_HEADER_TITLE_TEXT = "Stasiun Meteorologi Kelas II Tunggul Wulung Cilacap"  # L135
FOOTER_TEXT = "Copyright © 2026 satrio.dev. All rights reserved."                      # L198
SIDE_PANEL_TITLE_FONT_SIZE = 9     # L143
SIDE_PANEL_TIME_FONT_SIZE = 8      # L146
SIDE_PANEL_ROW_FONT_SIZE = 5.6     # L149
LEGEND_LABEL_FONT_SIZE = 8         # L156
```

Posisi elemen di panel dikendalikan `SIDE_PANEL_*_X/Y` (L121–151). Ubah satu
nilai, render satu sampel, lihat. Jangan mengubah beberapa posisi sekaligus.

### 4.7 Basemap satelit

```python
USE_BASEMAP_TILES = os.getenv("USE_BASEMAP_TILES", "false").lower() == "true"  # L158
BASEMAP_TILE_PROVIDER = "MapTiler Satellite"
BASEMAP_TILE_URL = os.getenv("MAPTILER_TILE_URL", "")     # L160 — isi lewat env
```

Aktifkan dengan environment, bukan dengan mengedit kode:

```bash
docker run --rm --user $(id -u):$(id -g) -e PYTHONPATH=/app \
  -e USE_BASEMAP_TILES=true -e MAPTILER_TILE_URL='https://...' \
  ... radar-plotter:local python main.py --input ... --output-dir /out
```

Cache tile disimpan di `cache/basemap`.

### 4.8 Volume parsial (data bolong)

```python
# radar_products/volume_policy.py L4-5, dari environment
PARTIAL_VOLUME_POLICY = "skip"   # "skip" atau "process"
MIN_VOLUME_SWEEPS = 3
```

`skip` menandai volume dengan sweep kurang dari batas sebagai `skipped_partial`
dan tidak memplotnya. Kalau ada scan yang "hilang" padahal file ada, cek ini dulu.

### 4.9 Menambah produk baru

1. Buat `radar_products/products/namaanda.py` dengan fungsi yang mengembalikan
   grid + metadata (lihat `cmax.py` sebagai contoh terdekat).
2. Daftarkan di `radar_products/products/__init__.py` (`build_product`).
3. Tambahkan pilihan di `main.py` L142 (`choices=(...)`).
4. Tambahkan knob default di `config.py`.
5. Tambahkan test di `tests/`.

---

## 5. API internal yang sering dipakai

Hasil pembacaan kode + uji langsung. Ini yang bikin skrip bantu jalan.

```python
from pathlib import Path
from radar_products.source import load_radar_file
from radar_products.qc import apply_quality_control
from radar_products.products import build_product
from radar_products.field_specs import apply_field_spec

vol = load_radar_file(Path("/mnt/qnap_radar/Radar/2026/11/12/18/2026111218000000dBZ.vol.nc4"))
# vol adalah dict berisi:
#   file_type, time_label, radar_site, metadata, slices, slice_data_list, prebuilt_cmax
# vol["slice_data_list"] -> list 11 slice; tiap slice dict dengan:
#   name, elevation, field (MaskedArray 360x2500), azimuth_centers,
#   azimuth_edges, range_edges_km, stop_range_km, time_label, radar_site, metadata

slices, report = apply_quality_control(vol["slice_data_list"], src_path)
# PERHATIAN: butuh argumen kedua (Path). Field dimutasi di tempat (masked).
# report berisi rincian removed_noise / removed_clutter / removed_biological /
# removed_speckle / removed_total per sweep. Aturan bisa saling tumpang tindih,
# jadi jumlah rincian TIDAK sama dengan removed_total.

prod = build_product("cmax", vol)     # argumen 1 = nama produk (str), 2 = dict volume
spec = apply_field_spec(prod)         # dict: peak_dbz, peak_value, display_min,
                                      #       display_max, value_units
```

Aturan penamaan yang gampang salah:

- `load_radar_file()` butuh `Path`, bukan `str` — kalau `str` muncul
  `AttributeError: 'str' object has no attribute 'name'`.
- `build_product(nama_produk, vol)` — kalau argumennya terbalik muncul
  `TypeError: list indices must be integers` atau
  `AttributeError: 'dict' object has no attribute 'lower'`.
- `apply_quality_control(slices, source_path)` — lupa argumen kedua:
  `TypeError: missing 1 required positional argument: 'source_path'`.

---

## 6. Loop kerja yang aman

Jangan edit lalu langsung percaya. Urutan ini yang dipakai sampai hasilnya terbukti:

```bash
cd /home/twl/apps/radar-plotter

# 1) edit file (patch, bukan tulis ulang seluruh file)

# 2) cek sintaks
python3 -m py_compile radar_products/config.py radar_products/qc.py

# 3) jalankan test suite di dalam image (butuh pyart)
docker run --rm --user $(id -u):$(id -g) \
  -v /home/twl/apps/radar-plotter:/app -w /app \
  radar-plotter:local python -m pytest -q
# acuan terakhir: 28 passed, 1 skipped
```

Perkiraan: `28 passed, 1 skipped in ~18s`.

```bash
# 4) render satu sampel yang sudah diketahui isinya
mkdir -p /tmp/radar-uji
docker run --rm --user $(id -u):$(id -g) -e PYTHONPATH=/app \
  -v /mnt/qnap_radar:/mnt/qnap_radar:ro \
  -v /home/twl/apps/radar-plotter:/app -v /tmp/radar-uji:/out -w /app \
  radar-plotter:local python main.py \
  --input /mnt/qnap_radar/Radar/2026/11/12/18/2026111218000000dBZ.vol.nc4 \
  --output-dir /out --product cmax

# 5) bandingkan angka sebelum vs sesudah
docker run --rm -e PYTHONPATH=/app \
  -v /mnt/qnap_radar:/mnt/qnap_radar:ro \
  -v /home/twl/apps/radar-plotter:/app -w /app radar-plotter:local \
  python scripts/radar_stats.py \
  /mnt/qnap_radar/Radar/2026/11/12/18/2026111218000000dBZ.vol.nc4
```

Acuan angka scan 12 Nov 2026 18:00 UTC (untuk mendeteksi regresi):

- gate valid 1.052.123 → tersisa 554.974 → QC buang 47,3%
- ≥30 dBZ 116.571 gate (11,08%) | ≥40 dBZ 47.326 (4,50%) | ≥50 dBZ 4.430
- peak mentah 59,00 dBZ @ elev 8,2°, azimut 136°, 27,9 km
- peak panel 58,86 dBZ

Kalau setelah edit angka ≥40 dBZ tiba-tiba turun jauh, hampir pasti QC ikut
memakan echo nyata — bukan tampilan jadi lebih bersih.

---

## 7. Verifikasi cepat tanpa buka gambar

### 7.1 Legend benar-benar gradien?

Peta dan legend sekarang memakai ramp kontinu (`LEGEND_STYLE = "gradient"`).

```bash
python3 - <<'PY'
from PIL import Image
import numpy as np
a = np.asarray(Image.open('/tmp/radar-uji/2026/11/12/1800/cmax/cmax_2026111218000000dBZ_vol_nc4.png').convert('RGB'))
x = int(a.shape[1] * 0.851)
kol = a[int(a.shape[0]*0.44):int(a.shape[0]*0.80), x]
beda = np.abs(np.diff(kol.astype(int), axis=0)).sum(axis=1)
print('transisi tajam:', int((beda > 25).sum()))
PY
```

Sedikit transisi tajam = gradien (benar). Banyak transisi tajam = legend
masih berpita.

### 7.2 Legend masih meleset dari acuan?

Bandingkan warna hasil render dengan palet di `field_specs.py`; deviasi maksimum
yang wajar adalah sekitar 9/255. Lebih dari itu berarti sampling kena border
atau alpha panel, bukan berarti paletnya salah.

Sampel juga warna **peta**, bukan hanya legend: dengan
`RADAR_OVERLAY_ALPHA = 0.9` warna peta menyimpang paling banyak ~13/255
dari warna legend di atas basemap gelap. Kalau menyimpang jauh lebih
besar, periksa alpha overlay dan basemap yang aktif.

### 7.4 Scale bar benar 25 km?

Batang skala dihitung dari angka, bukan hardcode — periksa aritmetikanya:

```bash
python3 -c "from radar_products.config import *; print(SCALE_BAR_WIDTH_AXES * 2 * PLOT_RANGE_X_KM)"
# harus mencetak 25.0
```

Periksa juga di piksel pada satu render 3900x2400: bingkai peta 160 km
selebar 2851 px, batang skala harus ~448 px (= 25 km). Terverifikasi
13 Nov 2026 pada render CMAX scan 00:00 UTC: batang 453 px = 25,4 km
(selisih 0,4 km adalah lebar garis tepi batang). Sebelum perbaikan
Nov 2026 batang ini 634 px = 35,6 km (salah 42%).

Judul peta (produk, waktu, "beam-height filter 0-25 km") juga harus
terlihat di atas bingkai peta. Judul ini sempat tidak pernah tampil
sama sekali -- `ax.set_title()` tidak ter-render pada GeoAxes cartopy
begitu label gridline ditambahkan (window extent judul menjadi NaN) --
sejak 13 Nov 2026 judul digambar sebagai teks axes (`ax.text`),
bukan `set_title`.

### 7.3 Ukuran dan waktu

```bash
python3 -c "from PIL import Image; im=Image.open('/tmp/radar-uji/...png'); print(im.size, im.mode)"
# acuan: (3900, 2400) RGBA
```

---

## 8. Otomasi: status sekarang

**Otomasi sedang MATI** atas permintaan pemilik. Kondisi yang benar:

- `radar-plotter` → `Exited`
- `radar-watchdog` → `Exited`
- `radar-plotter-scaler.timer` → `disabled/inactive`

Yang **tetap hidup** dan memang harus hidup:

- `radar-redis` (stream `radar:jobs`)
- `radar-file-mover` (memindahkan file masuk)
- `radar-plotter-retention.timer` (bersih-bersih 03:30)

### Menyalakan lagi

```bash
cd /home/twl/apps/radar-plotter
docker compose up -d radar-plotter
docker start radar-watchdog
systemctl --user enable --now radar-plotter-scaler.timer
```

### Mematikan lagi

```bash
docker compose stop radar-plotter
docker stop radar-watchdog
systemctl --user disable --now radar-plotter-scaler.timer
```

### Cek tidak ada tumpukan kerja

```bash
docker exec radar-redis redis-cli XINFO STREAM radar:jobs | head -20
docker exec radar-redis redis-cli XINFO GROUPS radar:jobs
docker exec radar-redis redis-cli XPENDING radar:jobs radar-plotter
```

Yang penting: `lag 0` dan `pending 0`. Jumlah entry stream besar itu normal —
itu riwayat, bukan antrean.

---

## 9. Troubleshooting

| Gejala | Sebab | Solusi |
|---|---|---|
| `PermissionError: '/out/2026'` | container uid 65532, folder milik `twl` | tambahkan `--user $(id -u):$(id -g)` |
| `AttributeError: 'str' object has no attribute 'name'` | `load_radar_file()` diberi `str` | bungkus `Path(...)` |
| `TypeError: list indices must be integers` | `build_product()` argumen terbalik | `build_product("cmax", vol)` |
| `AttributeError: 'dict' object has no attribute 'lower'` | sama, argumen terbalik | idem |
| `TypeError: missing 1 required positional argument: 'source_path'` | `apply_quality_control` kurang argumen | `apply_quality_control(slices, path)` |
| PNG produksi masih gradien | worker masih pakai image lama | `docker build` + `compose up -d --force-recreate` |
| Scan tidak pernah diproses | otomasi mati / scaler timer mati | lihat bagian 8 |
| Scan "hilang" padahal file ada | `PARTIAL_VOLUME_POLICY=skip` | set `process`, atau periksa jumlah sweep |
| Inti konveksi hilang | QC biologis tanpa plafon | pastikan `QC_BIO_DBZ_MAX = 25.0` |
| Bintik kecil terlalu banyak | sigma besar, atau filter area terlalu kecil | turunkan `DISPLAY_SMOOTH_SIGMA`, naikkan `DISPLAY_MIN_ECHO_AREA_KM2` |

---

## 10. Aturan yang jangan dilanggar

1. **Filter tampilan tidak boleh mengubah data arsip.** `plot_product()` harus
   tetap read-only; ekspor NetCDF menyimpan medan sebelum filter.
2. **Jangan hapus `QC_BIO_DBZ_MAX`.** Lihat alasan di 4.4.
3. **Jangan simpan kredensial** di repo, skrip, atau log — termasuk token
   basemap dan password perangkat.
4. **Push ke remote hanya kalau diminta.** Commit lokal cukup.
5. **Setelah mengubah knob, selalu render satu scan yang sama** untuk
   membandingkan. Mengganti scan sekaligus mengganti knob membuat hasilnya
   tidak bisa dibaca.

---

Terakhir diperbarui: 13 November 2026.