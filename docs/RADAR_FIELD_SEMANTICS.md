# Radar Field Semantics

The plotter treats the radar field independently from the geometric product.
`CMAX` is reserved for maximum reflectivity; for non-reflectivity fields the
same elevation aggregation is labeled `MAX <field>`.

| Field family | Unit | Plot semantics |
|---|---|---|
| dBZ, dBZv, dBuZ, dBuZv | dBZ | Reflectivity-family scale (dBuZ/dBuZv are unfiltered pre-GIP reflectivity) |
| V, Vv | m/s | Radial velocity, diverging scale around zero |
| W | m/s | Spectrum width, non-negative scale |
| ZDR | dB | Differential reflectivity, diverging scale around zero |
| CCOR | dB | Clutter correction applied (0–80 dB, dBuZ − dBZ) |
| RhoHV, SQI, MDQI | unitless | Quality/correlation index, 0–1 scale |
| PhiDP, uPhiDP | degrees | Differential phase, 0–360 degrees (uPhiDP is unfiltered raw phase) |
| KDP | degrees/km | Specific differential phase |
| ET | km | Echo-top height |
| SRI | mm/h | Z-R derived rain-rate estimate |

Display thresholds, legend labels, colors, peak-value units, and manifest
metadata are selected from this field contract. Unknown fields are rendered
with `native` units and are not filtered using a dBZ threshold.

These automatic products remain supplementary displays. A quality mask IS
implemented and applied (polar space, per sweep, before the Cartesian
regrid): noise (SQI < 0.25 and dBZ < 20), clutter (RhoHV < 0.80 and
dBZ < 30), severe low-elevation clutter (RhoHV < 0.60 and dBZ < 70 at
<= 2.5 deg and inside the near-radar ring <= 10 km / <= 2 km beam height),
biological (ZDR > 4 dB and RhoHV < 0.90 and dBZ < 25), ducting-triggered
sea-AP sector (75–175 deg, <= 2.5 deg, <= 3 km beam height), plus a 3x3
despeckle (< 2 neighbours below 30 dBZ). The dBZ ceilings protect convective
cores.
The panel and the manifest report the status honestly (`mask applied`
with gates removed, or `metadata only (unavailable)` when no companion
SQI/RhoHV/ZDR files are found). The report also breaks removals down
per ground-range band (`range_bands_km`).

### Validation against the vendor CMAX (audit F-10, 13 Nov 2026)

`scripts/qc_validate.py` builds the plotter CMAX (QC on and off) and
diffs it against the vendor prebuilt `.cmax` for the same scan
(00:00 UTC 13 Nov 2026, 612,575 pixels >= 10 dBZ). Plotter vs vendor,
QC on: bias +0.19 dB, RMSE 2.68 dB, correlation 0.960, 76.0% within
+/-2 dB, 95.5% within +/-5 dB, POD 0.922 / FAR 0.094 / CSI 0.841 at
the 20 dBZ echo threshold. QC off is marginally closer to the vendor
(CSI 0.853, RMSE 2.24 dB) -- expected, because the vendor product
itself is unfiltered: gates the QC removes count as misses against a
vendor-as-truth. The vendor file validates the render chain
(resampling, max, georeferencing), not the QC; the QC is judged by
what it must preserve, and it does: the convective peak is identical
with QC on and off (58.00 dBZ, elev 0.5, az 128, range 8.3 km).

`scripts/radar_stats.py` on the same scan: 198,970 gates removed
(40.7%) -- clutter 159,950 (32.8%), noise 57,248 (11.7%),
biological 24,900 (5.1%), speckle 4,755 (1.0%); per range:
0-50 km 163,118 (33.4%), 50-100 km 24,488 (5.0%),
100-150 km 6,434 (1.3%), 150-250 km 4,930 (1.0%). Removals
concentrate near the radar, as expected for ground clutter and
near-range noise.

### SRI (rain rate)

SRI is a Z-R estimate, not a measurement: Marshall-Palmer Z=200R^1.6
from the 0.5 deg PPI, dBZ clipped to [10, 55], so the rate silently caps
at ~100 mm/h. The same Z can mean ~2x different rain rates between
rain regimes (Rosenfeld & Ulbrich 2003). The product definition states
the relation, the input layer, the cap and the uncertainty.

### Interpolation units (audit F-12)

Horizontal polar-to-Cartesian resampling interpolates in dB (bilinear
on dBZ values); vertical CAPPI interpolation interpolates in linear Z.
The literature is split on which is better (Lakshmanan 2012: dBZ;
Warren & Protat 2019: Z, especially in convective cores), so the rule
here is: state the unit and test both. The current dB behaviour of
the horizontal step is locked by a unit test
(`test_horizontal_resampling_is_linear_in_db`).

### Conversion .vol -> .vol.nc4 (audit F-20, verified 13 Nov 2026)

Checked on the 13 Nov 2026 00:00 UTC scan (`.vol` via wradlib vs
`.vol.nc4` via netCDF4): the conversion preserves the full Rainbow
header -- scan/pargroup, per-slice attributes, dynamic ranges,
calibration constants (`rspradconst`, noise power) and the propagation
values the panel now shows: Nyquist ±31.5 m/s (0.5 deg slice),
pulse width 1.83 us, transmit frequency 2860.1 MHz, wavelength
10.49 cm, beamwidth 0.99 deg.
