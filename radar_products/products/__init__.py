from radar_products.config import (
    CAPPI_HEIGHT_KM,
    GRID_RESOLUTION_KM,
    PCAPPI_HEIGHT_KM,
    PPI_ELEVATION_DEG,
    SRI_ELEVATION_DEG,
    SRI_MAX_DBZ,
    SRI_ZR_A,
    SRI_ZR_B,
)
from radar_products.field_specs import apply_field_spec
from radar_products.products.cappi import build_cappi
from radar_products.products.cmax import build_cmax
from radar_products.products.pcappi import build_pcappi
from radar_products.products.ppi import build_ppi, select_nearest_elevation
from radar_products.products.sri import build_sri

SUPPORTED_PRODUCTS = ("cmax", "ppi", "cappi", "pcappi", "sri")


def finalize_product(product_data, product_type):
    product_data["product_type"] = product_type
    product_data["beam_height_model"] = "effective Earth radius (4/3 Earth radius)"
    field_name = str(product_data.get("field_name", "Field"))
    field_key = field_name.lower().replace(" ", "")
    if product_type == "cmax":
        reflectivity = field_key in {"dbz", "dbzv", "dbuz", "dbuzv"}
        aggregation = product_data.get("aggregation_method", "maximum_over_elevations")
        labels = {
            "vendor_prebuilt": ("CMAX (vendor prebuilt)", "vendor prebuilt CMAX product -- aggregation and filtering by vendor"),
            "maximum_over_elevations": ("CMAX" if reflectivity else f"MAX {field_name}", "maximum reflectivity across elevations" if reflectivity else f"maximum {field_name} across elevations"),
            "minimum_over_elevations": (f"MIN {field_name}", f"minimum {field_name} across elevations"),
            "maximum_absolute_velocity_over_elevations": (f"MAXABS {field_name}", f"maximum absolute {field_name} across elevations"),
            "lowest_available_elevation": (f"LOWEST {field_name}", f"lowest available elevation {field_name}"),
        }
        product_data["product_label"], product_data["product_definition"] = labels.get(aggregation, labels["maximum_over_elevations"])
        product_data["aggregation_method"] = aggregation
    elif product_type == "ppi":
        product_data["product_definition"] = "plan position indicator at nearest configured elevation"
    elif product_type == "cappi":
        bracketed = product_data.get("bracketed_fraction", 0.0)
        fallback = product_data.get("fallback_fraction", 0.0)
        hole = product_data.get("hole_fraction", 0.0)
        height_range = product_data.get("height_range_km", (float("nan"), float("nan")))
        height = height_range[0]
        # Short on purpose: the side panel allocates ~0.008 axes fraction
        # per wrapped line, so a long definition overflows into the next
        # row (verified on the 7 Dec 2026 render). The full hatch legend
        # lives on the map itself (add_cappi_coverage_note) and in the
        # manifest (coverage_note).
        product_data["product_definition"] = (
            "CAPPI, vertical interp. (linear-Z); "
            f"bracketed {bracketed:.0%}, fallback {fallback:.0%}, "
            f"hole {hole:.1%}"
        )
        product_data["coverage_note"] = (
            "Hatched grey = no data (cone of silence); hatched blue = "
            f"fallback (lowest beam, not at {height:g} km)"
        )
    elif product_type == "pcappi":
        fallback = product_data.get("fallback_fraction", 0.0)
        product_data["product_definition"] = f"pseudo-CAPPI using nearest available beam; fallback {fallback:.1%} of valid pixels"
    elif product_type == "sri":
        # Audit F-04: state the relation, the input layer, the cap and
        # the uncertainty on the product itself, not only in the docs.
        product_data["product_definition"] = (
            f"Z-R rain-rate estimate (Marshall-Palmer Z={SRI_ZR_A:g}R^{SRI_ZR_B:g}, "
            f"from {SRI_ELEVATION_DEG:g} deg PPI; capped at ~100 mm/h; "
            "estimate only -- may differ ~2x between rain regimes)"
        )
    return apply_field_spec(product_data)


def build_product(product_type, radar_data):
    product_type = product_type.lower()
    slice_data_list = radar_data["slice_data_list"]
    if product_type == "cmax":
        if radar_data["prebuilt_cmax"] is not None:
            product_data = radar_data["prebuilt_cmax"]
        else:
            product_data = build_cmax(
                slice_data_list,
                GRID_RESOLUTION_KM,
                radar_data["time_label"],
                radar_data["radar_site"],
            )
        product_data["metadata"] = radar_data["metadata"]
        return finalize_product(product_data, product_type)

    if product_type == "ppi":
        slice_data = select_nearest_elevation(slice_data_list, PPI_ELEVATION_DEG)
        return finalize_product(build_ppi(slice_data), product_type)

    if product_type == "cappi":
        return finalize_product(build_cappi(
            slice_data_list, GRID_RESOLUTION_KM, radar_data["time_label"],
            radar_data["radar_site"], CAPPI_HEIGHT_KM, pseudo=False,
        ), product_type)

    if product_type == "pcappi":
        return finalize_product(build_pcappi(
            slice_data_list, GRID_RESOLUTION_KM, radar_data["time_label"],
            radar_data["radar_site"], PCAPPI_HEIGHT_KM,
        ), product_type)

    if product_type == "sri":
        slice_data = select_nearest_elevation(slice_data_list, SRI_ELEVATION_DEG)
        return finalize_product(build_sri(slice_data), product_type)

    supported = ", ".join(SUPPORTED_PRODUCTS)
    raise ValueError(f"Unsupported PRODUCT_TYPE {product_type!r}. Supported: {supported}")
