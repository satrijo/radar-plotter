import argparse
from pathlib import Path

from radar_products.config import (
    CMAX_RANGE_X_KM,
    CMAX_RANGE_Y_KM,
    DATA_FILE,
    OUTPUT_CMAX_IMAGE_NAME,
    OUTPUT_CMAX_NETCDF_NAME,
    OUTPUT_DIR,
    OUTPUT_ELEVATION_GIF_NAME,
    PRODUCT_TYPE,
    WRITE_CMAX_IMAGE,
    WRITE_CMAX_NETCDF,
    WRITE_ELEVATION_GIF,
)
from radar_products.config import QC_ENABLED
from radar_products.output_manifest import write_output_manifest
from radar_products.version import get_version
from radar_products.qc import apply_quality_control, is_reflectivity_field
from radar_products.plotting import plot_product, save_elevation_gif, save_product_netcdf
from radar_products.products import build_product
from radar_products.source import load_radar_file


def output_dir_for_time(time_label, output_root, data_file, product_type):
    parts = time_label.replace(" UTC", "").split()
    if len(parts) < 2:
        return output_root / data_file.stem / product_type.lower()
    date_parts = parts[0].split("-")
    start_clock = parts[1].split("-", 1)[0].replace(":", "")
    if len(date_parts) != 3:
        return output_root / parts[0].replace("-", "") / start_clock[:4] / product_type.lower()
    year, month, day = date_parts
    return output_root / year / month / day / start_clock[:4] / product_type.lower()


def print_scan_summary(data_file, time_label, radar_site, output_dir, slices):
    print(f"File: {data_file}")
    print(f"Time: {time_label}")
    print(f"Radar: {radar_site['name']} ({radar_site['lat']}, {radar_site['lon']})")
    print(f"Output dir: {output_dir}")
    print("Available elevations:")
    for item in slices:
        print(f"  {item['name']}: {item['elevation']:g} deg, {item['field']}, rays={item['rays']}, bins={item['bins']}")


def output_name_for_product(output_name, product_type):
    if product_type.lower() == "cmax":
        return output_name
    return output_name.replace("cmax", product_type.lower()).replace("CMAX", product_type.upper())


def apply_quality_control_to_radar_data(radar_data, data_file):
    """Apply the polar-space QC mask to a loaded radar volume."""
    clutter_metadata = radar_data["metadata"].get("clutter_filter", "n/a")
    if not QC_ENABLED:
        return {"status": "disabled", "mask_applied": False,
                "clutter_metadata": clutter_metadata}
    slices = radar_data.get("slice_data_list") or []
    if not slices or not is_reflectivity_field(slices[0].get("field_name")):
        return {"status": "not_applicable", "mask_applied": False,
                "clutter_metadata": clutter_metadata}
    radar_data["slice_data_list"], report = apply_quality_control(
        slices, data_file,
        radar_alt_km=radar_data["radar_site"].get("alt_km", 0.0))
    report["mask_applied"] = report["status"] == "applied"
    report["clutter_metadata"] = clutter_metadata
    if report["status"] == "unavailable":
        print("WARNING: QC unavailable -- no companion SQI/RhoHV/ZDR files found; "
              "plotting without a quality mask")
    print(f"QC: {report['status']}, removed {report['removed_total']} gates "
          f"({report['removed_fraction']:.1%} of {report['gates_total']})")
    return report


def run_once(data_file, output_root, product_type):
    data_file = Path(data_file)
    output_root = Path(output_root)
    radar_data = load_radar_file(data_file)
    time_label = radar_data["time_label"]
    qc_report = apply_quality_control_to_radar_data(radar_data, data_file)
    run_output_dir = output_dir_for_time(time_label, output_root, data_file, product_type)
    print_scan_summary(data_file, time_label, radar_data["radar_site"], run_output_dir, radar_data["slices"])
    product_data = build_product(product_type, radar_data)
    product_data["source_file"] = str(data_file)
    product_data["quality_control"] = qc_report
    output_stem = data_file.name
    source_suffixes = (
        (".vol.nc4", "_vol_nc4"),
        (".vol.nc", "_vol_nc"),
        (".nc4", "_nc4"),
        (".nc", "_nc"),
        (".vol", "_vol"),
        (".cmax", "_cmax"),
        (".cappi", "_cappi"),
        (".ppi", "_ppi"),
    )
    for suffix, source_label in source_suffixes:
        if output_stem.lower().endswith(suffix):
            output_stem = output_stem[:-len(suffix)] + source_label
            break
    image_name = output_name_for_product(OUTPUT_CMAX_IMAGE_NAME, product_type)
    image_file = run_output_dir / f"{Path(image_name).stem}_{output_stem}{Path(image_name).suffix}"
    netcdf_name = output_name_for_product(OUTPUT_CMAX_NETCDF_NAME, product_type)
    netcdf_file = run_output_dir / f"{Path(netcdf_name).stem}_{output_stem}{Path(netcdf_name).suffix}"
    gif_file = run_output_dir / f"elevations_{output_stem}.gif"
    generated = []
    if WRITE_CMAX_IMAGE:
        plot_product(product_data, image_file)
        generated.append({"type": "image", "path": str(image_file.relative_to(output_root))})
        print(f"Saved {product_type.upper()} image to {image_file}")
    if WRITE_CMAX_NETCDF:
        save_product_netcdf(product_data, netcdf_file)
        generated.append({"type": "netcdf", "path": str(netcdf_file.relative_to(output_root))})
        print(f"Saved {product_type.upper()} data to {netcdf_file}")
    if WRITE_ELEVATION_GIF and radar_data["slice_data_list"]:
        save_elevation_gif(radar_data["slice_data_list"], gif_file)
        generated.append({"type": "gif", "path": str(gif_file.relative_to(output_root))})
        print(f"Saved elevation GIF to {gif_file}")
    source_name = data_file.name.lower()
    source_format = ("NetCDF-4 volume" if source_name.endswith(".vol.nc4") else
                     "Rainbow volume" if source_name.endswith(".vol") else
                     "CMAX product" if source_name.endswith(".cmax") else "Radar input")
    write_output_manifest(output_root, {
        "status": "completed", "product": product_type.lower(),
        "software_version": get_version(),
        "source": {"path": str(data_file), "name": data_file.name, "format": source_format},
        "scan_time": time_label, "sweep_count": len(radar_data["slices"]),
        "elevations": [item["elevation"] for item in radar_data["slices"]],
        "field": {"name": product_data.get("field_name", "unknown"), "units": product_data.get("value_units", "native"), "value_name": product_data.get("value_name", "Field")},
        "product_definition": product_data.get("product_definition", "derived radar product"),
        "coverage_note": product_data.get("coverage_note"),
        "aggregation_method": product_data.get("aggregation_method"),
        "beam_height_model": product_data.get("beam_height_model", "effective Earth radius (4/3 Earth radius)"),
        "vertical_interpolation": product_data.get("vertical_interpolation"),
        "fallback_fraction": product_data.get("fallback_fraction"),
        "bracketed_fraction": product_data.get("bracketed_fraction"),
        "hole_fraction": product_data.get("hole_fraction"),
        "display_extent_km": {"x": 2 * CMAX_RANGE_X_KM, "y": 2 * CMAX_RANGE_Y_KM},
        "quality_control": qc_report,
        "outputs": generated,
    })
    return image_file


def parse_args():
    parser = argparse.ArgumentParser(description="Generate radar products from a radar volume/product file")
    parser.add_argument("--input", type=Path, default=DATA_FILE, help="Radar input file")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="Root output directory")
    parser.add_argument("--product", default=PRODUCT_TYPE, choices=("cmax", "ppi", "cappi", "pcappi", "sri"))
    return parser.parse_args()


def main():
    args = parse_args()
    run_once(args.input, args.output_dir, args.product)


if __name__ == "__main__":
    main()
