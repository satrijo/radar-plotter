import numpy as np
import pytest

pytest.importorskip("netCDF4")
from netCDF4 import Dataset

from radar_products.plotting import save_product_netcdf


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
