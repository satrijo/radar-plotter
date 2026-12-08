import numpy as np
import pytest

pytest.importorskip("netCDF4")
from netCDF4 import Dataset

from radar_products.plotting import save_product_netcdf
from radar_products.products.cappi import (
    COVERAGE_FLAG_BRACKETED,
    COVERAGE_FLAG_CONE_OF_SILENCE,
    COVERAGE_FLAG_FALLBACK_ABOVE_PCAPPI,
    COVERAGE_FLAG_FALLBACK_BELOW,
    COVERAGE_FLAG_NONE,
    COVERAGE_FLAG_QC_BROKEN_BRACKET,
)
from radar_products.qc import BIT_CLUTTER, BIT_NOISE, QC_FLAG_MASKS


def _product():
    x = np.linspace(-80, 80, 9)
    y = np.linspace(-60, 60, 7)
    field = np.ma.array(np.full((7, 9), 20.0))
    return {
        "product_label": "CMAX",
        "field": field,
        "x_km": x,
        "y_km": y,
        "elevations": [0.5, 1.3],
        "height_range_km": (0.0, 25.0),
        "radar_site": {"name": "Cilacap", "lat": -7.63541, "lon": 109.036642},
        "grid_resolution_km": 0.05,
        "time_label": "2026-11-13 00:00:00-00:06:17 UTC",
        "value_units": "dBZ",
        "source_file": "test.vol.nc4",
        "quality_control": {"status": "applied", "gates_total": 100, "removed_total": 40},
    }


def test_netcdf_is_georeferenced(tmp_path):
    # Audit F-09: the export must carry CRS, lon/lat, time, QC and version.
    out = tmp_path / "cmax.nc"
    save_product_netcdf(_product(), out)
    with Dataset(out) as nc:
        assert nc.getncattr("Conventions") == "CF-1.8"
        assert nc.getncattr("software_version")
        assert nc.getncattr("qc_status") == "applied"
        assert nc.getncattr("qc_removed_fraction") == pytest.approx(0.4)
        assert nc.variables["lon"].shape == (7, 9)
        assert nc.variables["lat"].shape == (7, 9)
        assert nc.variables["crs"].getncattr("grid_mapping_name") == "azimuthal_equidistant"
        assert nc.variables["CMAX"].getncattr("grid_mapping") == "crs"
        assert nc.variables["CMAX"].getncattr("coordinates") == "lat lon"
        # Centre of the grid must be the radar position.
        assert abs(float(nc.variables["lon"][3, 4]) - 109.036642) < 0.01
        assert abs(float(nc.variables["lat"][3, 4]) - (-7.63541)) < 0.01


def test_netcdf_exports_coverage_and_qc_flags(tmp_path):
    product = _product()
    coverage = np.full((7, 9), COVERAGE_FLAG_NONE, dtype=np.uint8)
    coverage[0, 0] = COVERAGE_FLAG_BRACKETED
    coverage[0, 1] = COVERAGE_FLAG_FALLBACK_BELOW
    coverage[0, 2] = COVERAGE_FLAG_CONE_OF_SILENCE
    coverage[0, 3] = COVERAGE_FLAG_QC_BROKEN_BRACKET
    coverage[0, 4] = COVERAGE_FLAG_FALLBACK_ABOVE_PCAPPI
    product["coverage_flag"] = coverage

    # Polar qc_flags slice: azimuth 0 deg, range [30, 50) km hits grid cell (y=40, x=0) -> [5, 4].
    polar_flags = np.zeros((4, 3), dtype=np.uint16)
    polar_flags[0, 1] = BIT_NOISE | BIT_CLUTTER
    product["_qc_flag_slices"] = [{
        "elevation": 0.0,
        "azimuth_centers": np.array([0.0, 90.0, 180.0, 270.0]),
        "range_edges_km": np.array([0.0, 30.0, 50.0, 100.0]),
        "qc_flags": polar_flags,
    }]
    product["quality_control"]["sector_ap_triggered"] = True
    product["quality_control"]["sector_ap_median_sqi_05deg"] = 0.188
    product["peak_raw"] = 58.65
    product["peak_display"] = 57.60

    out = tmp_path / "cappi_qc.nc"
    save_product_netcdf(product, out)
    with Dataset(out) as nc:
        assert "coverage_flag" in nc.variables
        cov = nc.variables["coverage_flag"]
        assert cov.shape == (7, 9)
        assert cov.dtype == np.uint8
        assert list(cov.getncattr("flag_values")) == [0, 1, 2, 3, 4]
        assert "cone_of_silence" in cov.getncattr("flag_meanings")
        assert "qc_broken_bracket" in cov.getncattr("flag_meanings")
        assert cov.getncattr("coordinates") == "lat lon"
        assert cov.getncattr("grid_mapping") == "crs"
        cov_data = cov[:]
        assert int(cov_data[0, 0]) == COVERAGE_FLAG_BRACKETED
        assert int(cov_data[0, 2]) == COVERAGE_FLAG_CONE_OF_SILENCE
        assert int(cov_data[0, 3]) == COVERAGE_FLAG_QC_BROKEN_BRACKET
        assert int(cov_data[0, 4]) == COVERAGE_FLAG_FALLBACK_ABOVE_PCAPPI
        assert np.ma.is_masked(cov_data[6, 8])

        assert "qc_flags" in nc.variables
        qcf = nc.variables["qc_flags"]
        assert qcf.shape == (7, 9)
        assert qcf.dtype == np.uint16
        assert list(qcf.getncattr("flag_masks")) == [int(m) for m in QC_FLAG_MASKS]
        assert "sector_ap" in qcf.getncattr("flag_meanings")
        assert qcf.getncattr("coordinates") == "lat lon"
        assert qcf.getncattr("grid_mapping") == "crs"
        qcf_data = qcf[:]
        assert not np.ma.is_masked(qcf_data[3, 4])
        assert int(qcf_data[3, 4]) == 0
        assert int(qcf_data[5, 4]) == int(BIT_NOISE | BIT_CLUTTER)

        assert int(nc.getncattr("qc_sector_ap_triggered")) == 1
        assert float(nc.getncattr("qc_sector_ap_median_sqi_05deg")) == pytest.approx(0.188)
        assert float(nc.getncattr("peak_raw")) == pytest.approx(58.65)
        assert float(nc.getncattr("peak_display")) == pytest.approx(57.60)
