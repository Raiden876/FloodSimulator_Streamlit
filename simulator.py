"""Regional flood simulator for Metro Manila and selected Philippine provinces.

The source hazard layers are the UP NOAH shapefiles stored in this directory as
ZIP archives. This module keeps data preparation and the hydrologic model in
plain functions so they can be reused from ``main.ipynb`` as well as the
Streamlit application. The bundled population raster is used for density and
flood-exposure layers.
"""

from pathlib import Path
import os
import shutil
import tempfile
import time
import uuid
import hashlib
import json
from dataclasses import asdict, replace
from html import escape

from geo_runtime import with_rasterio_runtime

from flood_model import (
    DISPLAY_DEPTH_THRESHOLD_M, EXPOSURE_DEPTH_THRESHOLD_M,
    EXPOSURE_SENSITIVITY_THRESHOLDS_M, UNMODELED_EXPOSURE_LABEL,
    LAND_COVER_LABELS, RainfallEvent, adjust_cn_amc, get_effective_cn,
    effective_cn_values, empirical_depth_m, make_rainfall_event, route_runoff,
    validation_metrics, normalize_hsg, rainfall_runoff_analysis,
)
from terrain_model import (
    PhysicalInputs, enrich_runoff_inputs, load_dem_grid, load_runoff_grid,
    build_flow_network, simulate_terrain, terrain_to_polygons, terrain_depth_on_grid,
    read_aligned_raster, depth_geotiff_bytes, depression_depth_geotiff_bytes,
    land_cover_roughness_grid, RasterGrid,
)
from zipfile import ZipFile

import altair as alt
import folium
import geopandas as gpd
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
import requests
import rasterio
import streamlit as st
from branca.element import MacroElement, Template
from rasterio.enums import Resampling
from rasterio.features import geometry_mask, geometry_window, rasterize
from rasterio.mask import mask as raster_mask
from rasterio.transform import array_bounds
from rasterio.windows import Window, from_bounds
from rasterio.warp import transform_bounds, transform as transform_coordinates, reproject, calculate_default_transform
from shapely.geometry import mapping
from shapely.ops import unary_union
from streamlit_folium import st_folium
from site_config import SITE_MAPPING, site_key


DATA_CRS = "EPSG:4326"
AREA_CRS = "EPSG:32651"  # UTM zone 51N covers all configured sites.
DEFAULT_SIMPLIFY_TOLERANCE_M = 150.0
DEFAULT_BOUNDARY_SIMPLIFY_TOLERANCE_M = 100.0
DEFAULT_POPULATION_DOT_COUNT = 2_500
POPULATION_MAP_CELL_BUDGET = 1_200_000
ALL_SITES_LABEL = "All covered sites"
REFERENCE_HAZARD_LAYER = "Reference hazard map"
LOCAL_DATA_DIR = Path("data/local")
POPULATION_RASTER_RELATIVE_PATH = Path(
    "Philippine_population/philippines_population_2026.tif"
)
BOUNDARY_SHP_RELATIVE_PATH = Path(
    "ph_boundaries/extracted/PH_Adm3_MuniCities.shp.shp"
)
BOUNDARY_LOOKUP_RELATIVE_PATH = Path("ph_boundaries/PH_Adm2_ProvDists.csv")

# The population raster stores estimated people per source cell. These
# thresholds convert that count to people/km2 so the map remains meaningful
# when the raster is displayed at a coarser resolution.
POPULATION_DENSITY_THRESHOLDS_PER_SQKM = (1_000.0, 5_000.0)
POPULATION_DENSITY_LABELS = {
    0: "No risk / no population",
    1: "Low population density",
    2: "Moderate population density",
    3: "High population density",
}
POPULATION_DENSITY_COLORS = {
    0: "#D9D9D9",
    1: "#FFF7BC",
    2: "#FEC44F",
    3: "#D95F0E",
}
POPULATION_HEATMAP_COLORMAP = mcolors.LinearSegmentedColormap.from_list(
    "population_yellow_red",
    ["#FFFFE5", "#FFF7BC", "#FEC44F", "#FD8D3C", "#E31A1C", "#800026"],
    N=256,
)

# Blue overlay colors retain contrast over the neutral basemap.
FLOOD_DEPTH_COLORS = ("#91CCE9", "#68B4E0", "#4792CC", "#3268AB", "#26448D", "#081D58")
FLOOD_DEPTH_COLORMAP = mcolors.LinearSegmentedColormap.from_list(
    "flood_depth_blue", FLOOD_DEPTH_COLORS, N=256,
)

# Population risk is assigned from the spatial overlap with UP NOAH hazard
# polygons. Population density is not used as a substitute for hazard risk.
POPULATION_RISK_ORDER = ["No risk", "Low risk", "Moderate risk", "High risk"]
POPULATION_RISK_LABELS = {
    0: "No risk",
    1: "Low risk",
    2: "Moderate risk",
    3: "High risk",
}

# These are the population-impact bins requested for the simulated flood.
# Shallow modeled depths below the exposure threshold remain visible on the
# flood map. Unknown cells outside terrain coverage are reported separately.
FLOOD_EXPOSURE_ORDER = ["Below exposure threshold", "0.1–1 m", "1–2 m", ">2 m", UNMODELED_EXPOSURE_LABEL]

MODEL_MODES = [
    "Corrected empirical baseline",
    "Soil and routed runoff (empirical depth)",
    "Terrain inundation (2D screening)",
    "Terrain inundation (D8 comparison)",
]
TERRAIN_MODEL_MODES = tuple(MODEL_MODES[2:])
STANDARD_DEPTH_SCALE_M = 2.5

# Single source of truth for the archives shown in the app. Centers are used
# for SoilGrids queries and map navigation.
HAZARD_LABELS = {
    1: "Low Hazard (0–0.5 m)",
    2: "Medium Hazard (>0.5–1.5 m)",
    3: "High Hazard (>1.5 m)",
}

BASE_DEPTH_BY_VAR = {1: 0.25, 2: 1.00, 3: 2.00}
LEGACY_CN_BY_VAR = {1: 78, 2: 88, 3: 98}
CN_BY_VAR = LEGACY_CN_BY_VAR  # Compatibility for existing notebooks; baseline only.


def _find_shapefile_member(archive_path: Path) -> str:
    """Return the shapefile member inside a ZIP, including nested archives."""

    with ZipFile(archive_path) as archive:
        shapefiles = [
            name for name in archive.namelist() if name.lower().endswith(".shp")
        ]

    if not shapefiles:
        raise FileNotFoundError(f"No .shp file found inside {archive_path.name}")

    # A source archive should contain one layer. Sorting keeps selection
    # deterministic if a future archive includes auxiliary shapefiles.
    return sorted(shapefiles)[0]


def _read_zip_layer(archive_path: Path) -> gpd.GeoDataFrame:
    """Read the first shapefile from a ZIP using GDAL's virtual file system."""

    member = _find_shapefile_member(archive_path)
    archive_uri = archive_path.resolve().as_posix()
    return gpd.read_file(f"zip://{archive_uri}!/{member}")


def _polygonal_geometry(geometry):
    """Keep polygon parts when validation returns a GeometryCollection."""

    if geometry is None or geometry.is_empty:
        return geometry
    if geometry.geom_type != "GeometryCollection":
        return geometry

    polygon_parts = [
        part
        for part in geometry.geoms
        if part.geom_type in {"Polygon", "MultiPolygon"} and not part.is_empty
    ]
    return unary_union(polygon_parts) if polygon_parts else None


def _prepare_layer(
    layer: gpd.GeoDataFrame,
    site_name: str,
    site_config: dict,
    simplify_tolerance_m: float,
) -> gpd.GeoDataFrame:
    """Repair, standardize, enrich, and simplify one source hazard layer."""

    if layer.crs is None:
        layer = layer.set_crs(DATA_CRS)
    else:
        layer = layer.to_crs(DATA_CRS)

    required_columns = {"Var", "geometry"}
    missing_columns = required_columns.difference(layer.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"{site_name} is missing required field(s): {missing}")

    layer = layer[["Var", "geometry"]].copy()
    layer["Var"] = pd.to_numeric(layer["Var"], errors="coerce")
    layer = layer.dropna(subset=["Var", "geometry"])
    layer["Var"] = layer["Var"].astype(int)
    layer = layer[layer["Var"].isin(HAZARD_LABELS)]
    layer = layer[~layer.geometry.is_empty].copy()

    # The source multipolygons are very detailed and invalid. A fast first-pass
    # simplification keeps preprocessing practical; validation after that pass
    # is both much faster and sufficient for browser rendering.
    layer = layer.to_crs(AREA_CRS)
    source_area_sqkm = layer.geometry.area / 1_000_000.0
    layer["geometry"] = layer.geometry.simplify(
        tolerance=float(simplify_tolerance_m), preserve_topology=False
    )
    layer["geometry"] = layer.geometry.make_valid()
    layer["geometry"] = layer.geometry.apply(_polygonal_geometry)
    layer["area_sqkm"] = source_area_sqkm
    layer = layer[layer.geometry.geom_type.isin(["Polygon", "MultiPolygon"])]
    layer = layer[~layer.geometry.is_empty].copy()
    if layer.empty:
        raise ValueError(f"{site_name} has no usable polygon geometries")
    layer = layer.to_crs(DATA_CRS)
    # A final repair after reprojection avoids rare self-intersections created
    # by coordinate transformation near multipart polygon boundaries.
    layer["geometry"] = layer.geometry.make_valid()
    layer["geometry"] = layer.geometry.apply(_polygonal_geometry)
    layer = layer[layer.geometry.notna() & ~layer.geometry.is_empty].copy()

    layer["site_name"] = site_name
    layer["hazard_level"] = layer["Var"].map(HAZARD_LABELS)
    layer["base_depth_m"] = layer["Var"].map(BASE_DEPTH_BY_VAR)
    layer["CN_base"] = layer["Var"].map(LEGACY_CN_BY_VAR)
    layer["CN_source"] = "Legacy hazard-based baseline"
    layer["source_return_period_yr"] = int(site_config["return_period_yr"])
    layer["source_file"] = site_config["archive"]

    return layer[
        [
            "site_name",
            "Var",
            "hazard_level",
            "base_depth_m",
            "CN_base",
            "CN_source",
            "area_sqkm",
            "source_return_period_yr",
            "source_file",
            "geometry",
        ]
    ]


def preprocess_hazard_data(
    data_dir: str | Path = ".",
    simplify_tolerance_m: float = DEFAULT_SIMPLIFY_TOLERANCE_M,
    *,
    site_name: str | None = None,
) -> gpd.GeoDataFrame:
    """Load the selected hazard archive, or all archives for a regional view.

    The returned layer is in WGS 84 for Folium, with area retained in square
    kilometres from the source UTM geometries. Missing archives are skipped so
    the app can still start with a partial dataset; their names are available
    in ``result.attrs["missing_sites"]``. Read errors are exposed through
    ``result.attrs["source_errors"]``.
    """

    base_dir = Path(data_dir)
    prepared_layers = []
    missing_sites = []
    source_errors = []

    sites = SITE_MAPPING.items() if site_name is None else [(site_name, SITE_MAPPING[site_name])]
    for name, site_config in sites:
        archive_path = base_dir / site_config["archive"]
        if not archive_path.exists():
            missing_sites.append(name)
            continue

        try:
            source_layer = _read_zip_layer(archive_path)
            prepared_layers.append(
                _prepare_layer(
                    source_layer,
                    site_name=name,
                    site_config=site_config,
                    simplify_tolerance_m=simplify_tolerance_m,
                )
            )
        except Exception as exc:
            source_errors.append(f"{name}: {exc}")

    # Retain compatibility with the original QC-only project if no regional
    # archive is available in a deployment environment.
    if not prepared_layers and site_name is None:
        legacy_path = base_dir / "qc_noah_100yr_clipped.geojson"
        if legacy_path.exists():
            legacy_config = {"archive": legacy_path.name, "return_period_yr": 100}
            try:
                legacy_layer = gpd.read_file(legacy_path)
                prepared_layers.append(
                    _prepare_layer(
                        legacy_layer,
                        site_name="Quezon City (legacy layer)",
                        site_config=legacy_config,
                        simplify_tolerance_m=simplify_tolerance_m,
                    )
                )
            except Exception as exc:
                source_errors.append(f"Quezon City legacy layer: {exc}")

    if not prepared_layers:
        details = "; ".join(source_errors) or "no configured archives were found"
        raise FileNotFoundError(f"Unable to load a usable flood layer: {details}")

    combined = gpd.GeoDataFrame(
        pd.concat(prepared_layers, ignore_index=True),
        crs=DATA_CRS,
    )
    combined.attrs["missing_sites"] = missing_sites
    combined.attrs["source_errors"] = source_errors
    return combined


def _is_git_lfs_pointer(path: str | Path) -> bool:
    """Identify an unhydrated Git LFS pointer before a GIS reader opens it."""

    try:
        with Path(path).open("rb") as source:
            return source.readline(128).strip() == b"version https://git-lfs.github.com/spec/v1"
    except OSError:
        return False


def _usable_local_file(path: str | Path) -> bool:
    candidate = Path(path).expanduser()
    return candidate.is_file() and not _is_git_lfs_pointer(candidate)


def _preferred_model_mode(dem_path: str | Path = "") -> str:
    """Prefer terrain-derived depths when a real DEM is available locally."""
    return MODEL_MODES[2] if _usable_local_file(dem_path) else MODEL_MODES[1]


def find_population_raster(data_dir: str | Path = ".") -> Path:
    """Find the population raster in the checkout or the local data directory."""

    base_dir = Path(data_dir)
    bundled = base_dir / POPULATION_RASTER_RELATIVE_PATH
    local = base_dir / LOCAL_DATA_DIR / POPULATION_RASTER_RELATIVE_PATH
    for path in (bundled, local):
        if _usable_local_file(path):
            return path
    if _is_git_lfs_pointer(bundled):
        raise FileNotFoundError(
            "Population raster is only a Git LFS pointer. Restore the 2026 GeoTIFF to enable population estimates."
        )
    raise FileNotFoundError(
        f"Population raster was not found. Expected {POPULATION_RASTER_RELATIVE_PATH}."
    )


def find_boundary_shapefile(data_dir: str | Path = ".") -> Path:
    """Return the municipal boundary shapefile bundled with the project."""

    base_dir = Path(data_dir)
    candidates = [
        base_dir / BOUNDARY_SHP_RELATIVE_PATH,
        base_dir / LOCAL_DATA_DIR / BOUNDARY_SHP_RELATIVE_PATH,
        base_dir / "ph_boundaries/extracted/Municities.shp.shp",
    ]
    for boundary_path in candidates:
        if _usable_local_file(boundary_path):
            return boundary_path
    pointer_paths = [path for path in candidates if path.exists() and _is_git_lfs_pointer(path)]
    if pointer_paths:
        raise FileNotFoundError(
            "Municipal boundaries are only available as a Git LFS pointer. "
            "Restore the shapefile to enable population layers and boundary outlines."
        )
    raise FileNotFoundError(
        "Philippine boundary shapefile was not found. Expected it under "
        f"{base_dir / BOUNDARY_SHP_RELATIVE_PATH}."
    )


def preprocess_boundary_data(
    data_dir: str | Path = ".",
) -> gpd.GeoDataFrame:
    """Dissolve municipal boundaries into the sites covered by hazard maps.

    The boundary source is municipal-level, so the province/district lookup
    table is used to select the configured provinces. Metro Manila is selected
    by its NCR administrative code. Only boundaries corresponding to sites in
    SITE_MAPPING are returned; unrelated Philippine municipalities are omitted.
    """

    base_dir = Path(data_dir)
    boundary_path = find_boundary_shapefile(base_dir)
    lookup_path = base_dir / BOUNDARY_LOOKUP_RELATIVE_PATH
    if not lookup_path.exists():
        raise FileNotFoundError(f"Boundary lookup table not found: {lookup_path}")

    lookup = pd.read_csv(lookup_path)
    lookup["adm2_psgc"] = pd.to_numeric(lookup["adm2_psgc"], errors="coerce")
    province_lookup = lookup[lookup["geo_level"].eq("Prov")].dropna(
        subset=["adm2_en", "adm2_psgc"]
    )
    site_to_code = {
        str(row["adm2_en"]): int(row["adm2_psgc"])
        for _, row in province_lookup.iterrows()
    }

    if boundary_path.name == "PH_Adm3_MuniCities.shp.shp":
        boundary_source = gpd.read_file(
            boundary_path,
            columns=["adm1_psgc", "adm2_psgc", "geometry"],
        )
        boundary_source["adm1_code"] = pd.to_numeric(
            boundary_source["adm1_psgc"], errors="coerce"
        )
        boundary_source["adm2_code"] = pd.to_numeric(
            boundary_source["adm2_psgc"], errors="coerce"
        )
    else:
        # Fallback for the alternate extracted WGS84 copy in the same folder.
        boundary_source = gpd.read_file(
            boundary_path,
            columns=["adm1_pcode", "adm2_pcode", "geometry"],
        )
        boundary_source["adm1_code"] = boundary_source["adm1_pcode"].map(
            lambda value: int(str(value).replace("PH", "")) * 100_000_000
            if pd.notna(value)
            else np.nan
        )
        boundary_source["adm2_code"] = boundary_source["adm2_pcode"].map(
            lambda value: int(str(value).replace("PH", "")) * 100_000
            if pd.notna(value)
            else np.nan
        )

    boundary_source = boundary_source[
        boundary_source.geometry.notna() & ~boundary_source.geometry.is_empty
    ].copy()
    if boundary_source.crs is None:
        raise ValueError(f"Boundary shapefile has no CRS: {boundary_path}")

    prepared_boundaries = []
    missing_sites = []
    ncr_code = 1_300_000_000
    for site_name in SITE_MAPPING:
        if site_name == "Metro Manila":
            site_boundary = boundary_source[
                boundary_source["adm1_code"] == ncr_code
            ]
        else:
            province_code = site_to_code.get(site_name)
            site_boundary = boundary_source[
                boundary_source["adm2_code"] == province_code
            ]

        if site_boundary.empty:
            missing_sites.append(site_name)
            continue

        geometry = unary_union(site_boundary.geometry.tolist())
        if geometry is None or geometry.is_empty:
            missing_sites.append(site_name)
            continue
        prepared_boundaries.append(
            {
                "site_name": site_name,
                "boundary_name": site_name,
                "geometry": geometry,
            }
        )

    if not prepared_boundaries:
        raise ValueError("No configured site boundaries could be matched")

    result = gpd.GeoDataFrame(prepared_boundaries, crs=boundary_source.crs)
    result = result.to_crs(AREA_CRS)
    result["geometry"] = result.geometry.simplify(
        tolerance=DEFAULT_BOUNDARY_SIMPLIFY_TOLERANCE_M,
        preserve_topology=True,
    )
    result["geometry"] = result.geometry.make_valid()
    result = result.to_crs(DATA_CRS)
    result.attrs["missing_sites"] = missing_sites
    result.attrs["source_file"] = str(boundary_path)
    return result


@st.cache_data(show_spinner="Loading site boundaries...")
def load_boundary_data(data_dir: str | Path = ".") -> gpd.GeoDataFrame:
    """Cached Streamlit wrapper around :func:`preprocess_boundary_data`."""

    return preprocess_boundary_data(data_dir)


def _population_density_class_code(
    population_density_per_sqkm: np.ndarray,
) -> np.ndarray:
    """Map density values to 0/1/2/3 population-density classes."""

    density = np.asarray(population_density_per_sqkm, dtype=float)
    codes = np.zeros(density.shape, dtype=np.uint8)
    valid = np.isfinite(density) & (density > 0.0)
    low_limit, high_limit = POPULATION_DENSITY_THRESHOLDS_PER_SQKM
    codes[valid & (density < low_limit)] = 1
    codes[valid & (density >= low_limit) & (density < high_limit)] = 2
    codes[valid & (density >= high_limit)] = 3
    return codes


def classify_population_density(population_density_per_sqkm: float) -> str:
    """Return the display class for a people/km2 value."""

    code = int(
        _population_density_class_code(
            np.asarray([population_density_per_sqkm], dtype=float)
        )[0]
    )
    return POPULATION_DENSITY_LABELS[code]


def depth_to_flood_class(depth: float, threshold_m: float = EXPOSURE_DEPTH_THRESHOLD_M) -> str:
    """Classify simulated flood depth using the population-impact bands."""

    depth = float(depth)
    population_threshold = max(EXPOSURE_DEPTH_THRESHOLD_M, float(threshold_m))
    if not np.isfinite(depth) or depth < population_threshold:
        return FLOOD_EXPOSURE_ORDER[0]
    if depth < 1.0:
        return FLOOD_EXPOSURE_ORDER[1]
    if depth <= 2.0:
        return FLOOD_EXPOSURE_ORDER[2]
    return FLOOD_EXPOSURE_ORDER[3]


DEPTH_SEVERITY_BANDS = (
    ("Minimal (<0.10 m)", 0.0, 0.10),
    ("Shallow (0.10–0.30 m)", 0.10, 0.30),
    ("Moderate (0.30–0.50 m)", 0.30, 0.50),
    ("High (0.50–1.00 m)", 0.50, 1.00),
    ("Very high (1.00–2.00 m)", 1.00, 2.00),
    ("Extreme (>2.00 m)", 2.00, np.inf),
)


def depth_severity_class(depth_m: float) -> str:
    """Return an illustrative severity band, separate from NOAH hazard tiers."""
    depth = float(depth_m)
    if not np.isfinite(depth) or depth < 0.0:
        return "Unmodeled"
    for label, lower, upper in DEPTH_SEVERITY_BANDS:
        if lower <= depth < upper:
            return label
    return DEPTH_SEVERITY_BANDS[-1][0]


def _depth_summary_values(depths_m, areas_sqkm):
    """Summarize flooded area and robust depth percentiles from any grid/polygons."""
    depths = np.asarray(depths_m, dtype=float).ravel()
    areas = np.broadcast_to(np.asarray(areas_sqkm, dtype=float), depths.shape)
    valid = np.isfinite(depths) & np.isfinite(areas) & (areas >= 0.0)
    depths, areas = depths[valid], areas[valid]
    if not len(depths):
        return {"flooded_area_sqkm": 0.0, "maximum_depth_m": 0.0,
                "p90_depth_m": np.nan, "p95_depth_m": np.nan}
    displayed = depths >= DISPLAY_DEPTH_THRESHOLD_M
    exposure = depths >= EXPOSURE_DEPTH_THRESHOLD_M
    flooded_depths = depths[exposure]
    return {
        "flooded_area_sqkm": float(areas[displayed].sum()),
        "maximum_depth_m": float(depths.max()),
        "p90_depth_m": float(np.percentile(flooded_depths, 90)) if len(flooded_depths) else np.nan,
        "p95_depth_m": float(np.percentile(flooded_depths, 95)) if len(flooded_depths) else np.nan,
    }


def _severity_area_summary(depths_m, areas_sqkm) -> pd.DataFrame:
    """Area by illustrative continuous-depth band; excludes nodata."""
    depths = np.asarray(depths_m, dtype=float).ravel()
    areas = np.broadcast_to(np.asarray(areas_sqkm, dtype=float), depths.shape)
    valid = np.isfinite(depths) & np.isfinite(areas) & (areas >= 0.0)
    total_area = float(areas[valid].sum())
    rows = []
    for label, lower, upper in DEPTH_SEVERITY_BANDS:
        in_band = valid & (depths >= lower) & (depths < upper)
        area = float(areas[in_band].sum())
        rows.append({"illustrative_severity": label, "area_sqkm": area,
                     "share_of_modeled_area_pct": 100.0 * area / total_area if total_area else 0.0})
    return pd.DataFrame(rows)


def _comparison_rainfall_event(total_mm, event, timing_pattern):
    """Create comparable storms while preserving a CSV event's timing shape."""
    if timing_pattern != "CSV time series":
        return make_rainfall_event(total_mm, event.duration_h, timing_pattern)
    if event.total_mm <= 0.0:
        return make_rainfall_event(total_mm, event.duration_h)
    scaled_rain = np.asarray(event.rain_mm, dtype=float) * (float(total_mm) / event.total_mm)
    return RainfallEvent(tuple(scaled_rain), tuple(event.interval_h))


def _population_sum_for_geometry(source, geometry) -> float:
    """Sum raster population values inside one polygon."""

    if geometry is None or geometry.is_empty:
        return 0.0

    try:
        values, _ = raster_mask(
            source,
            [mapping(geometry)],
            crop=True,
            all_touched=True,
            filled=False,
        )
    except (ValueError, rasterio.errors.RasterioIOError):
        # A polygon outside the raster extent has no population value in the
        # bundled source and is valid for the regional app.
        return 0.0

    population = np.asarray(values[0].compressed(), dtype=float)
    population = population[np.isfinite(population) & (population > 0.0)]
    return float(population.sum()) if population.size else 0.0


def add_population_exposure(
    hazard_data: gpd.GeoDataFrame,
    population_raster_path: str | Path,
) -> gpd.GeoDataFrame:
    """Attach population estimates and density classes to hazard polygons.

    The raster values are summed for each polygon. The resulting population
    estimate is intentionally kept as a float because the source contains
    fractional estimates for sparsely populated cells.
    """

    raster_path = Path(population_raster_path)
    if not raster_path.exists():
        raise FileNotFoundError(f"Population raster not found: {raster_path}")
    if hazard_data.empty:
        enriched = hazard_data.copy()
        enriched["population_estimate"] = pd.Series(dtype=float)
        enriched["population_density_per_sqkm"] = pd.Series(dtype=float)
        enriched["population_density_class"] = pd.Series(dtype=str)
        return enriched

    enriched = hazard_data.copy()
    with rasterio.open(raster_path) as source:
        if source.crs is None:
            raise ValueError(f"Population raster has no CRS: {raster_path}")
        geometries = enriched.to_crs(source.crs).geometry
        population_values = [
            _population_sum_for_geometry(source, geometry) for geometry in geometries
        ]

    enriched["population_estimate"] = np.round(population_values, 2)

    if "area_sqkm" in enriched.columns:
        area_sqkm = pd.to_numeric(enriched["area_sqkm"], errors="coerce")
    else:
        area_sqkm = enriched.to_crs(AREA_CRS).geometry.area / 1_000_000.0
    area_sqkm = area_sqkm.replace(0.0, np.nan)
    density = np.divide(
        enriched["population_estimate"].to_numpy(dtype=float),
        area_sqkm.to_numpy(dtype=float),
        out=np.zeros(len(enriched), dtype=float),
        where=area_sqkm.notna().to_numpy() & (area_sqkm.to_numpy() > 0.0),
    )
    enriched["population_density_per_sqkm"] = np.round(density, 2)
    enriched["population_density_class"] = [
        classify_population_density(value) for value in density
    ]
    enriched.attrs = dict(hazard_data.attrs)
    enriched.attrs["population_raster"] = str(raster_path)
    return enriched


def _population_values_for_boundary(source, geometry):
    """Read positive population cells whose centers fall inside a boundary."""

    if geometry is None or geometry.is_empty:
        return None, None
    try:
        values, transform = raster_mask(
            source,
            [mapping(geometry)],
            crop=True,
            all_touched=False,
            filled=False,
        )
    except (ValueError, rasterio.errors.RasterioIOError):
        return None, None
    return values[0].astype(float).filled(np.nan), transform


def _rasterize_hazard_risk(
    hazard_data: gpd.GeoDataFrame,
    source_crs,
    out_shape: tuple[int, int],
    transform,
) -> np.ndarray:
    """Rasterize UP NOAH risk codes, with high risk taking precedence."""

    if hazard_data.empty:
        return np.zeros(out_shape, dtype=np.uint8)

    source_hazards = hazard_data.to_crs(source_crs)
    shapes = []
    for code in (1, 2, 3):
        for geometry in source_hazards.loc[
            source_hazards["Var"].eq(code), "geometry"
        ]:
            if geometry is not None and not geometry.is_empty:
                shapes.append((mapping(geometry), code))
    if not shapes:
        return np.zeros(out_shape, dtype=np.uint8)
    return rasterize(
        shapes,
        out_shape=out_shape,
        transform=transform,
        fill=0,
        all_touched=False,
        dtype="uint8",
    )


def _terrain_depth_surface(simulated_data):
    terrain = simulated_data.attrs["terrain_result"]
    frame_index = simulated_data.attrs.get("terrain_frame_index")
    return terrain.max_depth_m if frame_index is None else terrain.depth_frames_m[frame_index]


def _rasterize_simulated_depth(
    simulated_data: gpd.GeoDataFrame,
    source_crs,
    out_shape: tuple[int, int],
    transform,
) -> np.ndarray:
    """Rasterize the displayed simulated depth for each population cell."""

    if simulated_data.empty or "sim_depth_m" not in simulated_data.columns:
        return np.zeros(out_shape, dtype=np.float32)

    terrain = simulated_data.attrs.get("terrain_result")
    if terrain is not None:
        return terrain_depth_on_grid(terrain, out_shape, transform, source_crs,
                                     depth_m=_terrain_depth_surface(simulated_data))

    source_simulation = simulated_data.to_crs(source_crs).copy()
    source_simulation["sim_depth_m"] = pd.to_numeric(
        source_simulation["sim_depth_m"], errors="coerce"
    ).fillna(0.0)
    source_simulation = source_simulation.sort_values("sim_depth_m")
    shapes = [
        (mapping(row.geometry), float(row.sim_depth_m))
        for row in source_simulation.itertuples()
        if row.geometry is not None
        and not row.geometry.is_empty
        and float(row.sim_depth_m) > 0.0
    ]
    if not shapes:
        return np.zeros(out_shape, dtype=np.float32)
    # Rasterize replaces previous values, so ascending depth order leaves the
    # maximum simulated depth when polygons overlap.
    return rasterize(
        shapes,
        out_shape=out_shape,
        transform=transform,
        fill=0.0,
        all_touched=False,
        dtype="float32",
    )


def _empty_population_risk_summary() -> pd.DataFrame:
    return pd.DataFrame(columns=["site_name", "risk_class", "people", "share_pct"])


def _population_risk_summary_uncached(
    hazard_data: gpd.GeoDataFrame,
    population_raster_path: str | Path,
    boundary_data: gpd.GeoDataFrame | None,
) -> pd.DataFrame:
    """Count population by UP NOAH risk, including people in no-risk areas.

    Each population raster cell is counted once per site. Its risk class is
    determined by the UP NOAH polygon containing the cell center; cells outside
    all UP NOAH polygons but inside the administrative site boundary are ``No
    risk``. This avoids assigning every population cell a hazard merely
    because it lies somewhere in the same province.
    """

    if hazard_data.empty or boundary_data is None or boundary_data.empty:
        return _empty_population_risk_summary()

    selected_boundaries = _selected_boundary_data(hazard_data, boundary_data)
    if selected_boundaries.empty:
        return _empty_population_risk_summary()

    rows = []
    with rasterio.open(population_raster_path) as source:
        source_boundaries = selected_boundaries.to_crs(source.crs)
        for boundary in source_boundaries.itertuples():
            population, transform = _population_values_for_boundary(
                source, boundary.geometry
            )
            if population is None:
                continue
            site_hazards = hazard_data[
                hazard_data["site_name"].eq(boundary.site_name)
            ]
            risk_codes = _rasterize_hazard_risk(
                site_hazards,
                source.crs,
                population.shape,
                transform,
            )
            valid = np.isfinite(population) & (population > 0.0)
            people_by_code = np.bincount(
                risk_codes[valid],
                weights=population[valid],
                minlength=len(POPULATION_RISK_ORDER),
            )
            site_total = float(people_by_code.sum())
            for code, label in POPULATION_RISK_LABELS.items():
                people = float(people_by_code[code])
                rows.append(
                    {
                        "site_name": str(boundary.site_name),
                        "risk_class": label,
                        "people": people,
                        "share_pct": 100.0 * people / site_total
                        if site_total > 0.0
                        else 0.0,
                    }
                )

    return pd.DataFrame(rows, columns=["site_name", "risk_class", "people", "share_pct"])


@st.cache_data(show_spinner="Estimating population by reference hazard…")
def _population_risk_summary_cached(
    population_raster_path: str,
    hazard_cache_key: str,
    boundary_cache_key: tuple,
    _hazard_data: gpd.GeoDataFrame,
    _boundary_data: gpd.GeoDataFrame,
) -> pd.DataFrame:
    """Cached wrapper for the population/UP NOAH spatial classification."""

    return _population_risk_summary_uncached(
        _hazard_data,
        population_raster_path,
        _boundary_data,
    )


def population_risk_summary(
    hazard_data: gpd.GeoDataFrame,
    population_raster_path: str | Path,
    boundary_data: gpd.GeoDataFrame | None,
) -> pd.DataFrame:
    """Return cached population counts by UP NOAH risk class."""

    if boundary_data is None:
        return _empty_population_risk_summary()
    return _population_risk_summary_cached(
        str(population_raster_path),
        _population_data_cache_key(hazard_data),
        _boundary_geometry_cache_key(boundary_data),
        hazard_data,
        boundary_data,
    )


def _population_flood_summary_uncached(
    simulated_data: gpd.GeoDataFrame,
    population_raster_path: str | Path,
    boundary_data: gpd.GeoDataFrame | None,
) -> pd.DataFrame:
    """Count people by simulated flood-depth band without double counting."""

    columns = ["site_name", "flood_depth_band", "people_in_band", "people_affected"]
    if simulated_data.empty or boundary_data is None or boundary_data.empty:
        return pd.DataFrame(columns=columns)

    selected_boundaries = _selected_boundary_data(simulated_data, boundary_data)
    if selected_boundaries.empty:
        return pd.DataFrame(columns=columns)

    rows = []
    with rasterio.open(population_raster_path) as source:
        source_boundaries = selected_boundaries.to_crs(source.crs)
        for boundary in source_boundaries.itertuples():
            population, transform = _population_values_for_boundary(
                source, boundary.geometry
            )
            if population is None:
                continue
            site_simulation = simulated_data[
                simulated_data["site_name"].eq(boundary.site_name)
            ]
            depths = _rasterize_simulated_depth(
                site_simulation,
                source.crs,
                population.shape,
                transform,
            )
            valid = np.isfinite(population) & (population > 0.0)
            depth_codes = np.zeros(population.shape, dtype=np.uint8)
            depth_codes[(depths >= EXPOSURE_DEPTH_THRESHOLD_M) & (depths < 1.0)] = 1
            depth_codes[(depths >= 1.0) & (depths <= 2.0)] = 2
            depth_codes[depths > 2.0] = 3
            depth_codes[~np.isfinite(depths)] = 4
            people_by_band = np.bincount(
                depth_codes[valid],
                weights=population[valid],
                minlength=len(FLOOD_EXPOSURE_ORDER),
            )
            for code, label in enumerate(FLOOD_EXPOSURE_ORDER):
                people = float(people_by_band[code])
                rows.append(
                    {
                        "site_name": str(boundary.site_name),
                        "flood_depth_band": label,
                        "people_in_band": people,
                        "people_affected": people if 0 < code < 4 else 0.0,
                    }
                )

    return pd.DataFrame(rows, columns=columns)


def _simulation_population_cache_key(
    simulated_data: gpd.GeoDataFrame,
) -> str:
    """Build a cache key that changes when simulated depths change."""

    digest = hashlib.sha256()
    digest.update(pd.to_numeric(simulated_data.get("sim_depth_m", pd.Series(dtype=float)),
                                errors="coerce").to_numpy(dtype=float).tobytes())
    digest.update(repr(tuple(simulated_data.get("site_name", []))).encode())
    digest.update(repr(simulated_data.crs).encode())
    for geometry in simulated_data.geometry:
        digest.update(geometry.wkb if geometry is not None else b"missing")
    terrain = simulated_data.attrs.get("terrain_result")
    if terrain is not None:
        digest.update(repr((terrain.grid.shape, terrain.grid.transform, terrain.grid.crs)).encode())
        digest.update(_terrain_depth_surface(simulated_data).tobytes())
        if terrain.report_mask is not None:
            digest.update(terrain.report_mask.tobytes())
    return digest.hexdigest()


@st.cache_data(max_entries=128, show_spinner="Calculating population flood exposure...")
def _population_flood_summary_cached(
    population_raster_path: str,
    simulation_cache_key: str,
    boundary_cache_key: tuple,
    _simulated_data: gpd.GeoDataFrame,
    _boundary_data: gpd.GeoDataFrame,
) -> pd.DataFrame:
    """Cached wrapper for rasterized flood/population exposure."""

    return _population_flood_summary_uncached(
        _simulated_data,
        population_raster_path,
        _boundary_data,
    )


def population_flood_summary(
    simulated_data: gpd.GeoDataFrame,
    population_raster_path: str | Path,
    boundary_data: gpd.GeoDataFrame | None,
) -> pd.DataFrame:
    """Return cached population counts by simulated flood-depth band."""

    columns = ["site_name", "flood_depth_band", "people_in_band", "people_affected"]
    if boundary_data is None:
        return pd.DataFrame(columns=columns)
    return _population_flood_summary_cached(
        str(population_raster_path),
        _simulation_population_cache_key(simulated_data),
        _boundary_geometry_cache_key(boundary_data),
        simulated_data,
        boundary_data,
    )


def _population_data_cache_key(hazard_data: gpd.GeoDataFrame) -> str:
    """Build a small cache key without asking Streamlit to hash geometries."""

    digest = hashlib.sha256()
    digest.update(repr(hazard_data.crs).encode())
    for name in ("site_name", "source_file", "Var", "area_sqkm"):
        digest.update(repr(tuple(hazard_data.get(name, []))).encode())
    for geometry in hazard_data.geometry:
        digest.update(geometry.wkb if geometry is not None else b"missing")
    return digest.hexdigest()


@st.cache_data(show_spinner="Estimating population exposure...")
def _load_population_exposure_cached(
    population_raster_path: str,
    hazard_cache_key: str,
    _hazard_data: gpd.GeoDataFrame,
) -> gpd.GeoDataFrame:
    """Cached implementation; the underscore avoids hashing geometries."""

    return add_population_exposure(_hazard_data, population_raster_path)


def load_population_exposure(
    hazard_data: gpd.GeoDataFrame,
    population_raster_path: str | Path,
) -> gpd.GeoDataFrame:
    """Return cached population enrichment for a prepared hazard layer."""

    return _load_population_exposure_cached(
        str(population_raster_path),
        _population_data_cache_key(hazard_data),
        hazard_data,
    )


@st.cache_data(max_entries=20, show_spinner="Loading hazard reference data…")
def load_data(data_dir: str | Path = ".", site_name=None, file_key=()) -> gpd.GeoDataFrame:
    """Cached Streamlit wrapper around :func:`preprocess_hazard_data`."""

    return preprocess_hazard_data(data_dir, site_name=site_name)


@st.cache_data(show_spinner=False)
def fetch_soil_properties(lat: float, lon: float) -> tuple[float, float, str]:
    """Legacy optional texture lookup; texture is insufficient to assign HSG."""

    try:
        response = requests.get(
            "https://rest.isric.org/soilgrids/v2.0/properties/query",
            params={"lon": lon, "lat": lat, "property": ["clay", "sand"],
                    "depth": "0-5cm", "value": "mean"}, timeout=5)
        response.raise_for_status()
        values = {layer["name"]: layer["depths"][0]["values"]["mean"] / 10.
                  for layer in response.json()["properties"]["layers"]
                  if layer.get("name") in {"clay", "sand"}}
        return float(values.get("clay", np.nan)), float(values.get("sand", np.nan)), "Texture only; HSG requires conductivity and subsurface diagnostics"
    except (requests.RequestException, KeyError, TypeError, ValueError):
        return np.nan, np.nan, "SoilGrids unavailable; no measured soil profile"


def compute_polygon_depth(
    row: pd.Series, rain_mm: float, duration_h: float,
    prior_rain_mm: float = 20.0, benchmark_rain_mm: float = 180.0,
) -> float:
    """Corrected scalar baseline, using the same CN/depth logic as simulate_flood."""
    cn = get_effective_cn(row, prior_rain_mm)
    return float(empirical_depth_m(cn, row["base_depth_m"], rain_mm, duration_h, benchmark_rain_mm))


def simulate_flood(
    hazard_data: gpd.GeoDataFrame, rain_mm: float, duration_h: float,
    prior_rain_mm: float, threshold_m: float = DISPLAY_DEPTH_THRESHOLD_M,
    benchmark_rain_mm: float = 180.0,
    population_raster_path: str | Path | None = None,
    rainfall_event: RainfallEvent | None = None,
    routing_time_h: float = 1.0, use_routed_depth: bool = False,
) -> gpd.GeoDataFrame:
    """Corrected baseline or routed empirical scenario with shared event runoff.

    A supplied rainfall series is authoritative for total and duration. Routed
    depth remains an empirical NOAH-depth scaling; terrain inundation uses a
    separate model that does not use NOAH hazard as a physical predictor.
    """
    if not np.isfinite(prior_rain_mm) or prior_rain_mm < 0:
        raise ValueError("prior_rain_mm must be finite and non-negative")
    if not np.isfinite(threshold_m) or threshold_m < 0:
        raise ValueError("threshold_m must be finite and non-negative")
    event = rainfall_event or make_rainfall_event(rain_mm, duration_h)
    rain_mm, duration_h = event.total_mm, event.duration_h
    simulated = hazard_data.copy()
    if population_raster_path is not None and "population_estimate" not in simulated:
        simulated = add_population_exposure(simulated, population_raster_path)
    cn = effective_cn_values(simulated, prior_rain_mm)
    simulated["CN_amc"] = cn
    depths = empirical_depth_m(cn, simulated["base_depth_m"].to_numpy(dtype=float),
                               rain_mm, duration_h, benchmark_rain_mm)
    paved_fraction = simulated["paved_fraction"].to_numpy(dtype=float) if use_routed_depth and "paved_fraction" in simulated else 0.
    routed = route_runoff(event, cn, routing_time_h, paved_fraction=paved_fraction)
    if use_routed_depth:
        reference = route_runoff(make_rainfall_event(benchmark_rain_mm, duration_h), cn,
                                 routing_time_h, recession_h=0., paved_fraction=paved_fraction)
        ratio = np.divide(routed["peak_storage_mm"], reference["peak_storage_mm"],
                          out=np.zeros_like(cn), where=reference["peak_storage_mm"] > 0)
        depths = simulated["base_depth_m"].to_numpy(dtype=float) * ratio * (1. - np.exp(-.75 * duration_h))
    simulated["sim_depth_m"] = depths
    simulated["flood_status"] = np.where(depths >= threshold_m, "Flooded", "Below threshold")
    simulated["flood_exposure_class"] = [depth_to_flood_class(depth) for depth in depths]
    population = pd.to_numeric(simulated.get("population_estimate", pd.Series(0., index=simulated.index)),
                               errors="coerce").fillna(0.)
    simulated["affected_population"] = np.where(depths >= EXPOSURE_DEPTH_THRESHOLD_M, population, 0.)
    area_m2 = (simulated["area_sqkm"].to_numpy(dtype=float) * 1e6 if "area_sqkm" in simulated
               else simulated.to_crs(AREA_CRS).geometry.area.to_numpy())
    simulated["runoff_mm"] = routed["runoff_mm"]
    simulated["runoff_volume_m3"] = routed["runoff_mm"] * area_m2 / 1000.
    simulated["peak_runoff_m3_s"] = routed["peak_mm_h"] * area_m2 / 3.6e6
    simulated["peak_runoff_time_h"] = routed["peak_time_h"]
    simulated["model_method"] = "Routed empirical depth" if use_routed_depth else "Corrected empirical baseline"
    volumes = area_m2 / 1000.
    simulated.attrs["runoff_hydrograph"] = pd.DataFrame({
        "time_h": routed["time_h"], "rain_mm": routed["rain_mm"],
        "runoff_generated_m3": routed["incremental_runoff_mm"] @ volumes,
        "outflow_m3_s": routed["outlet_mm_h"] @ volumes / 3600.,
        "outflow_interval_mean_m3_s": (routed["outflow_mm"] @ volumes) / (routed["interval_h"] * 3600.),
        "stored_water_m3": routed["storage_mm"] @ volumes,
    })
    simulated.attrs["runoff_balance_error_m3"] = float(routed["balance_error_mm"] @ volumes)
    simulated.attrs["rainfall_volume_m3"] = float(rain_mm * volumes.sum())
    return simulated


def flooded_area_sqkm(simulated_data: gpd.GeoDataFrame, threshold_m: float = DISPLAY_DEPTH_THRESHOLD_M) -> float:
    """Return flooded area using the pre-simplification area field."""

    active = simulated_data[simulated_data["sim_depth_m"] >= float(threshold_m)]
    if active.empty:
        return 0.0
    if "area_sqkm" in active.columns:
        return float(active["area_sqkm"].sum())
    return float(active.to_crs(AREA_CRS).geometry.area.sum() / 1_000_000.0)


def depth_to_spectrum_hex(depth: float, max_depth_m: float = STANDARD_DEPTH_SCALE_M) -> str:
    """Convert a simulated depth to a Folium-compatible color."""

    maximum = max(float(max_depth_m), np.finfo(float).eps)
    norm = min(max(float(depth) / maximum, 0.0), 1.0)
    return mcolors.to_hex(FLOOD_DEPTH_COLORMAP(norm))


def risk_to_hex(var_code: int) -> str:
    """Convert UP NOAH's 1/2/3 hazard code to its display color."""

    return {1: "#FFFF00", 2: "#FFA500", 3: "#FF0000"}.get(
        int(var_code), "#CCCCCC"
    )


def _population_cell_area_sqkm(crs, transform, latitudes):
    area = abs(transform.a * transform.e - transform.b * transform.d)
    if crs.is_projected:
        return area * crs.linear_units_factor[1] ** 2 / 1e6
    return area * 111.32 ** 2 * np.cos(np.deg2rad(latitudes))


@st.cache_data(show_spinner=False)
@with_rasterio_runtime
def _population_dot_data(
    bounds: tuple[float, float, float, float],
    population_raster_path: str,
    max_dots: int = DEFAULT_POPULATION_DOT_COUNT,
) -> pd.DataFrame:
    """Aggregate population cells into a manageable set of dot locations."""

    with rasterio.open(population_raster_path) as source:
        if source.crs is None:
            raise ValueError("Population raster has no CRS")
        source_bounds = transform_bounds(DATA_CRS, source.crs, *bounds)
        requested_window = from_bounds(*source_bounds, transform=source.transform)
        try:
            window = requested_window.intersection(
                Window(0, 0, source.width, source.height)
            )
        except (ValueError, rasterio.errors.WindowError) as exc:
            raise ValueError("Selected map extent does not overlap the population raster") from exc

        source_pixel_count = max(window.width * window.height, 1.0)
        scale = min(1.0, np.sqrt(float(max_dots) / source_pixel_count))
        output_width = max(1, int(round(window.width * scale)))
        output_height = max(1, int(round(window.height * scale)))

        population_average = source.read(
            1,
            window=window,
            out_shape=(output_height, output_width),
            resampling=Resampling.average,
            masked=True,
        )
        valid_fraction = source.read_masks(
            1,
            window=window,
            out_shape=(output_height, output_width),
            resampling=Resampling.average,
        ).astype(float) / 255.0
        population_average = np.asarray(
            population_average.filled(np.nan), dtype=float
        )
        output_transform = source.window_transform(window)
        output_transform = output_transform @ output_transform.scale(
            window.width / output_width,
            window.height / output_height,
        )

        # Each dot represents a small aggregated block of source cells.
        source_cells_per_dot = (window.width / output_width) * (
            window.height / output_height
        )
        population = population_average * source_cells_per_dot * valid_fraction
        rows, cols = np.indices((output_height, output_width), dtype=float)
        xs = output_transform.c + (cols + .5) * output_transform.a
        ys = output_transform.f + (rows + .5) * output_transform.e
        longitudes, latitudes = transform_coordinates(source.crs, DATA_CRS, xs.ravel(), ys.ravel())
        longitudes = np.asarray(longitudes).reshape(xs.shape)
        latitudes = np.asarray(latitudes).reshape(ys.shape)
        cell_area = _population_cell_area_sqkm(source.crs, source.transform, latitudes)
        density = np.divide(population_average, cell_area,
                            out=np.full(population_average.shape, np.nan), where=np.asarray(cell_area) > 0.)
        valid = np.isfinite(population) & (population > 0.0)
        if not valid.any():
            return pd.DataFrame(
                columns=[
                    "longitude",
                    "latitude",
                    "population_estimate",
                    "population_density_per_sqkm",
                    "population_density_class",
                    "population_class_code",
                    "dot_radius",
                ]
            )

        values = population[valid]
        log_values = np.log1p(values)
        log_span = float(log_values.max() - log_values.min())
        relative_size = (
            np.zeros(log_values.shape)
            if log_span == 0.0
            else (log_values - log_values.min()) / log_span
        )
        density_values = density[valid]
        class_codes = _population_density_class_code(density_values)
        return pd.DataFrame(
            {
                "longitude": longitudes[valid],
                "latitude": latitudes[valid],
                "population_estimate": np.round(values, 2),
                "population_density_per_sqkm": np.round(density_values, 2),
                "population_density_class": [
                    POPULATION_DENSITY_LABELS[int(code)] for code in class_codes
                ],
                "population_class_code": class_codes,
                "dot_radius": np.round(2.5 + 4.5 * np.sqrt(relative_size), 2),
            }
        )


def _population_dots_in_boundaries(
    population_dots: pd.DataFrame,
    selected_boundaries: gpd.GeoDataFrame,
) -> pd.DataFrame:
    """Remove dots outside the selected administrative site boundaries."""

    if population_dots.empty or selected_boundaries.empty:
        return population_dots.copy()

    points = gpd.GeoDataFrame(
        population_dots.copy(),
        geometry=gpd.points_from_xy(
            population_dots["longitude"], population_dots["latitude"]
        ),
        crs=DATA_CRS,
    )
    joined = gpd.sjoin(
        points,
        selected_boundaries[["site_name", "geometry"]],
        how="inner",
        predicate="within",
    )
    if joined.empty:
        return population_dots.iloc[0:0].copy()
    return population_dots.loc[joined.index.unique()].copy()


def _population_dots_for_map(
    selected_data: gpd.GeoDataFrame,
    selected_boundaries: gpd.GeoDataFrame,
    population_raster_path: str,
) -> pd.DataFrame:
    """Build bounded dot data without reading the gaps between distant sites."""

    if selected_data.empty:
        return pd.DataFrame()
    if selected_boundaries.empty:
        bounds = tuple(float(value) for value in selected_data.total_bounds)
        return _population_dot_data(
            bounds, population_raster_path, DEFAULT_POPULATION_DOT_COUNT
        )

    metric_boundaries = selected_boundaries.to_crs(AREA_CRS)
    areas = metric_boundaries.geometry.area.to_numpy(dtype=float)
    area_total = float(areas.sum())
    if area_total <= 0.0:
        targets = np.full(len(selected_boundaries), 100, dtype=int)
    else:
        targets = np.maximum(
            50,
            np.round(
                DEFAULT_POPULATION_DOT_COUNT * areas / area_total
            ).astype(int),
        )

    dot_frames = []
    for boundary, target in zip(selected_boundaries.itertuples(), targets):
        bounds = tuple(float(value) for value in boundary.geometry.bounds)
        dot_frames.append(
            _population_dot_data(bounds, population_raster_path, int(target))
        )
    dots = pd.concat(dot_frames, ignore_index=True) if dot_frames else pd.DataFrame()
    if not dots.empty:
        log_values = np.log1p(dots["population_estimate"].to_numpy(dtype=float))
        log_span = float(log_values.max() - log_values.min())
        relative_size = (
            np.zeros(log_values.shape)
            if log_span == 0.0
            else (log_values - log_values.min()) / log_span
        )
        dots["dot_radius"] = np.round(
            2.5 + 4.5 * np.sqrt(relative_size), 2
        )
    return _population_dots_in_boundaries(dots, selected_boundaries)


def _selected_boundary_data(
    selected_data: gpd.GeoDataFrame,
    boundary_data: gpd.GeoDataFrame | None,
) -> gpd.GeoDataFrame:
    """Return only administrative boundaries represented in selected hazards."""

    empty = gpd.GeoDataFrame(columns=["site_name", "geometry"], crs=DATA_CRS)
    if boundary_data is None or boundary_data.empty or selected_data.empty:
        return empty
    selected_sites = set(selected_data["site_name"].dropna().unique())
    selected_boundaries = boundary_data[
        boundary_data["site_name"].isin(selected_sites)
    ].copy()
    if selected_boundaries.crs != DATA_CRS:
        selected_boundaries = selected_boundaries.to_crs(DATA_CRS)
    return selected_boundaries


def _map_extent(
    selected_data: gpd.GeoDataFrame,
    selected_boundaries: gpd.GeoDataFrame,
) -> tuple[list[float], list[list[float]], int]:
    """Return map center, bounds, and selected site count."""

    if selected_data.empty:
        return [14.6091, 121.0223], None, 0

    extent_bounds = [selected_data.total_bounds]
    if not selected_boundaries.empty:
        extent_bounds.append(selected_boundaries.total_bounds)
    extent_bounds = np.asarray(extent_bounds)
    min_lon = extent_bounds[:, 0].min()
    min_lat = extent_bounds[:, 1].min()
    max_lon = extent_bounds[:, 2].max()
    max_lat = extent_bounds[:, 3].max()
    center = [(min_lat + max_lat) / 2.0, (min_lon + max_lon) / 2.0]
    bounds = [[min_lat, min_lon], [max_lat, max_lon]]
    return center, bounds, selected_data["site_name"].nunique()


class _MapTheme(MacroElement):
    """Follow the dashboard theme inside the Folium iframe."""

    _template = Template("""
        {% macro script(this, kwargs) %}
        (() => {
            const root = document.documentElement;
            function updateTheme() {
                const background = getComputedStyle(root).getPropertyValue("--background-color").trim();
                const rgb = background.match(/^#([a-f0-9]{2})([a-f0-9]{2})([a-f0-9]{2})$/i);
                const dark = rgb
                    ? .2126 * parseInt(rgb[1], 16) + .7152 * parseInt(rgb[2], 16) + .0722 * parseInt(rgb[3], 16) < 128
                    : window.matchMedia("(prefers-color-scheme: dark)").matches;
                root.classList.toggle("flood-map-dark", dark);
            }
            // Streamlit injects its current theme colors into the map iframe.
            updateTheme();
            new MutationObserver(updateTheme).observe(document.head, {childList: true});
        })();
        {% endmacro %}
    """)

    def __init__(self):
        super().__init__()
        self._name = "MapTheme"


def _context_map(center, zoom_start):
    """Style the street tiles while keeping data overlays and their colors intact."""
    map_object = folium.Map(location=center, zoom_start=zoom_start, tiles=None,
                            control_scale=True, prefer_canvas=True)
    folium.TileLayer("OpenStreetMap", name="Street basemap",
                     class_name="flood-basemap", control=False).add_to(map_object)
    _MapTheme().add_to(map_object)
    # Standard street tiles use the same pale blue for rivers, lakes, and sea.
    # Mask those blue pixels to gray and warm the remaining land colors.
    map_object.get_root().html.add_child(folium.Element("""
        <style>
            :root {
                --map-panel: var(--secondary-background-color, #fff);
                --map-text: var(--text-color, #172b32);
                --map-water: #b3b3b3;
                --map-land: #f2ebdc;
            }
            .flood-map-dark {
                --map-panel: var(--secondary-background-color, #1b2934);
                --map-text: var(--text-color, #e5edf3);
                --map-water: #4c4c4c;
                --map-land: #222628;
            }
            .flood-basemap .leaflet-tile {filter: url(#flood-basemap-palette);}
            .flood-map-dark .flood-basemap .leaflet-tile {
                filter: url(#flood-basemap-palette) invert(.92) hue-rotate(180deg) saturate(.65);
            }
            .flood-map-dark .leaflet-container {background: var(--map-land);}
            .flood-map-dark .leaflet-control-layers-toggle {filter: invert(.88);}
            .leaflet-container .leaflet-bar a,
            .leaflet-container .leaflet-control-layers,
            .leaflet-container .leaflet-popup-content-wrapper,
            .leaflet-container .leaflet-popup-tip,
            .leaflet-container .leaflet-tooltip,
            .leaflet-container .leaflet-control-attribution,
            .leaflet-container .leaflet-control-scale-line {
                color: var(--map-text);
                background: var(--map-panel);
            }
            .leaflet-container .leaflet-control-scale-line {text-shadow: none;}
            .leaflet-container .leaflet-control-attribution a {
                color: var(--map-text);
                text-decoration: underline;
            }
        </style>
        <svg width="0" height="0" aria-hidden="true" focusable="false" style="position:absolute">
          <defs>
            <filter id="flood-basemap-palette" x="0%" y="0%" width="100%" height="100%"
                    color-interpolation-filters="sRGB">
              <feColorMatrix in="SourceGraphic" result="land" values="
                .63 .25 .04 0 .08
                .20 .64 .06 0 .075
                .16 .39 .28 0 .085
                0 0 0 1 0"/>
              <feColorMatrix in="SourceGraphic" result="water" values="
                0 0 0 0 .70
                0 0 0 0 .70
                0 0 0 0 .70
                -8 0 8 0 -.35"/>
              <feComposite in="water" in2="land" operator="over"/>
            </filter>
          </defs>
        </svg>
    """))
    return map_object


def _add_boundary_layer(
    map_object: folium.Map,
    selected_boundaries: gpd.GeoDataFrame,
    boundary_color: str = "#647582",
) -> None:
    """Add selected site boundaries as outlines without filling them."""

    if selected_boundaries.empty:
        return
    folium.GeoJson(
        selected_boundaries,
        name="Administrative boundaries for hazard sites",
        show=True,
        style_function=lambda feature: {
            "fillColor": "#FFFFFF",
            "color": boundary_color,
            "weight": 1.2,
            "dashArray": "5, 4",
            "fillOpacity": 0.0,
        },
        tooltip=folium.GeoJsonTooltip(
            fields=["boundary_name"],
            aliases=["Hazard site boundary:"],
            localize=True,
        ),
    ).add_to(map_object)


def _boundary_geometry_cache_key(
    selected_boundaries: gpd.GeoDataFrame,
) -> tuple[tuple[str, tuple[float, float, float, float], float], ...]:
    """Build a stable cache key for the selected boundary geometries."""

    if selected_boundaries is None:
        return ()
    return tuple((str(row.site_name), str(selected_boundaries.crs),
                  hashlib.sha256(row.geometry.wkb).hexdigest())
                 for row in selected_boundaries.itertuples())


@st.cache_data(show_spinner=False)
@with_rasterio_runtime
def _population_heatmap_data(
    population_raster_path: str,
    boundary_cache_key: tuple[tuple[str, tuple[float, float, float, float], float], ...],
    _selected_boundaries: gpd.GeoDataFrame,
) -> tuple[list[dict], float]:
    """Prepare population density overlays with a bounded display grid."""

    del boundary_cache_key  # The key controls caching; geometry is passed by underscore.
    cells_per_site = POPULATION_MAP_CELL_BUDGET // max(1, len(_selected_boundaries))
    prepared_tiles = []
    maximum_density = 0.
    map_crs = rasterio.crs.CRS.from_string(DATA_CRS)

    with rasterio.open(population_raster_path) as source:
        source_boundaries = _selected_boundaries.to_crs(source.crs)
        for boundary in source_boundaries.itertuples():
            if boundary.geometry is None or boundary.geometry.is_empty:
                continue
            shapes = [mapping(boundary.geometry)]
            try:
                window = geometry_window(source, shapes)
            except rasterio.errors.WindowError:
                continue
            scale = min(1., np.sqrt(cells_per_site / (window.width * window.height)))
            height = max(1, int(window.height * scale))
            width = max(1, int(window.width * scale))
            transform = source.window_transform(window)
            transform = transform @ transform.scale(window.width / width, window.height / height)
            values = source.read(1, window=window, out_shape=(height, width),
                                 masked=True, resampling=Resampling.average, out_dtype="float32").filled(np.nan)
            values[~geometry_mask(shapes, out_shape=(height, width), transform=transform, invert=True)] = np.nan
            latitudes = transform.f + (np.arange(height)[:, None] + .5) * transform.e
            values /= _population_cell_area_sqkm(source.crs, source.transform, latitudes)
            if source.crs != map_crs:
                source_bounds = array_bounds(*values.shape, transform)
                geographic_transform, width, height = calculate_default_transform(
                    source.crs, map_crs, values.shape[1], values.shape[0], *source_bounds)
                geographic_values = np.full((height, width), np.nan, dtype=np.float32)
                reproject(values, geographic_values, src_transform=transform, src_crs=source.crs,
                          src_nodata=np.nan, dst_transform=geographic_transform, dst_crs=map_crs,
                          dst_nodata=np.nan, resampling=Resampling.nearest)
                values, transform = geographic_values, geographic_transform
            valid = np.isfinite(values) & (values > 0.0)
            if not valid.any():
                continue
            maximum_density = max(maximum_density, float(values[valid].max()))
            prepared_tiles.append(
                {
                    "site_name": str(boundary.site_name),
                    "values": values,
                    "valid": valid,
                    "transform": transform,
                }
            )

    if not prepared_tiles:
        return [], 0.0

    normalizer = mcolors.LogNorm(vmin=1.0, vmax=max(10.0, maximum_density))
    rendered_tiles = []
    for tile in prepared_tiles:
        safe_values = np.where(tile["valid"], np.maximum(tile["values"], 1.0), 1.0)
        rgba = POPULATION_HEATMAP_COLORMAP(normalizer(safe_values), bytes=True)
        rgba[..., 3] = np.where(tile["valid"], 230, 0)
        height, width = tile["values"].shape
        west, south, east, north = array_bounds(
            height, width, tile["transform"]
        )
        rendered_tiles.append(
            {
                "site_name": tile["site_name"],
                "image": rgba,
                "bounds": [[south, west], [north, east]],
            }
        )
    return rendered_tiles, maximum_density


def _map_legend(content: str) -> str:
    return f"""
    <div style="position:fixed; bottom:24px; left:12px; width:min(248px,calc(100% - 45px)); z-index:999;
                background:var(--map-panel,#fff); color:var(--map-text,#172b32); padding:10px 12px; border-radius:6px;
                border:1px solid color-mix(in srgb,currentColor 16%,transparent);
                box-shadow:0 2px 8px #0002; font:12px/1.4 sans-serif;">
        {content}
    </div>
    """


def _population_heatmap_legend_html(maximum_density: float) -> str:
    """Build a logarithmic legend in people per square kilometer."""
    vmax = max(10.0, float(maximum_density))
    label_html = "".join(f"<span>{value:,.0f}</span>" for value in (1., np.sqrt(vmax), vmax))
    return _map_legend(f"""
        <b>Population density (people/km²)</b>
        <div style="background:linear-gradient(to right,#FFFFE5,#FFF7BC,#FEC44F,#FD8D3C,#E31A1C,#800026);
                    height:12px; width:100%; border-radius:2px; margin:5px 0;"></div>
        <div style="display:flex; justify-content:space-between; gap:4px;">
            {label_html}
        </div>
        <div style="margin-top:5px;">2026 estimate · Logarithmic scale</div>
    """)


def _population_dot_legend_html(population_mode: str) -> str:
    """Build the legend for one of the separate population dot maps."""

    if population_mode == "Affected population by flood":
        depth_gradient = ", ".join(FLOOD_DEPTH_COLORS)
        legend_body = f"""
            <b>Affected population by flood depth</b><br>
            <div style="background:linear-gradient(to right,{depth_gradient});
                        height:16px; width:100%; border-radius:3px; margin:6px 0;"></div>
            <div style="display:flex; justify-content:space-between;">
                <span>0 m</span><span>{STANDARD_DEPTH_SCALE_M / 2:.2f} m</span><span>{STANDARD_DEPTH_SCALE_M:.2f} m+</span>
            </div>
            <div style="margin-top:6px;">Only dots at simulated depths of {EXPOSURE_DEPTH_THRESHOLD_M:.2f} m or more are shown.</div>
        """
    else:
        legend_body = """
            <b>Population density dots</b><br>
            <div style="line-height:1.6; margin-top:5px;">
                <i style="background:#FFF7BC; width:12px; height:12px; display:inline-block;"></i> Low (&lt;1,000 people/km²)<br>
                <i style="background:#FEC44F; width:12px; height:12px; display:inline-block;"></i> Moderate (1,000–5,000)<br>
                <i style="background:#D95F0E; width:12px; height:12px; display:inline-block;"></i> High (≥5,000)
            </div>
            <div style="margin-top:6px;">Dot size represents the estimated population in its aggregated cell. Areas with no dot have no positive raster population estimate.</div>
        """

    return _map_legend(legend_body)


def _population_dots_in_flood(
    population_dots: pd.DataFrame,
    simulated_data: gpd.GeoDataFrame,
    threshold_m: float = EXPOSURE_DEPTH_THRESHOLD_M,
) -> pd.DataFrame:
    """Keep population dots whose centers fall inside simulated flood areas."""

    if population_dots.empty or simulated_data.empty:
        return population_dots.iloc[0:0].copy()

    points = gpd.GeoDataFrame(
        population_dots.copy(),
        geometry=gpd.points_from_xy(
            population_dots["longitude"], population_dots["latitude"]
        ),
        crs=DATA_CRS,
    )
    terrain = simulated_data.attrs.get("terrain_result")
    if terrain is not None:
        projected = points.to_crs(terrain.grid.crs)
        columns, rows = ~terrain.grid.transform @ (projected.geometry.x.to_numpy(), projected.geometry.y.to_numpy())
        columns, rows = np.floor(columns).astype(int), np.floor(rows).astype(int)
        inside = (rows >= 0) & (columns >= 0) & (rows < terrain.grid.shape[0]) & (columns < terrain.grid.shape[1])
        depths = np.full(len(points), np.nan)
        depths[inside] = _terrain_depth_surface(simulated_data)[rows[inside], columns[inside]]
        if terrain.report_mask is not None:
            modeled = np.zeros(len(points), bool)
            modeled[inside] = terrain.report_mask[rows[inside], columns[inside]]
            depths[~modeled] = np.nan
        points["sim_depth_m"] = depths
    else:
        flood_polygons = simulated_data[simulated_data["sim_depth_m"] >= float(threshold_m)][["sim_depth_m", "geometry"]].copy()
        if flood_polygons.empty:
            return population_dots.iloc[0:0].copy()
        if flood_polygons.crs != points.crs:
            flood_polygons = flood_polygons.to_crs(points.crs)
        joined = gpd.sjoin(points, flood_polygons, how="left", predicate="within")
        max_depth_by_point = joined.groupby(level=0)["sim_depth_m"].max()
        points["sim_depth_m"] = points.index.to_series().map(max_depth_by_point).fillna(0.).to_numpy()
    points = points[points["sim_depth_m"] >= float(threshold_m)].copy()
    if points.empty:
        return population_dots.iloc[0:0].copy()
    points["flood_exposure_class"] = points["sim_depth_m"].apply(
        depth_to_flood_class, threshold_m=threshold_m
    )
    points["affected_population"] = points["population_estimate"]
    return pd.DataFrame(points.drop(columns="geometry"))


def build_population_density_map(
    selected_data: gpd.GeoDataFrame,
    population_raster_path: str | Path,
    boundary_data: gpd.GeoDataFrame | None = None,
) -> folium.Map:
    """Build the reference-style logarithmic population-density heatmap."""

    selected_boundaries = _selected_boundary_data(selected_data, boundary_data)
    center, bounds, site_count = _map_extent(selected_data, selected_boundaries)
    map_object = _context_map(center, 7 if site_count > 1 else 11)
    if bounds:
        map_object.fit_bounds(bounds, padding=(10, 10))
    _add_boundary_layer(
        map_object,
        selected_boundaries,
        boundary_color="#FFFFFF",
    )

    heatmap_tiles, maximum_density = _population_heatmap_data(
        str(population_raster_path),
        _boundary_geometry_cache_key(selected_boundaries),
        selected_boundaries,
    )
    for tile in heatmap_tiles:
        folium.raster_layers.ImageOverlay(
            image=tile["image"],
            bounds=tile["bounds"],
            origin="upper",
            mercator_project=False,
            pixelated=False,
            opacity=1.0,
            name=f"Population density heatmap — {tile['site_name']}",
        ).add_to(map_object)

    map_object.get_root().html.add_child(
        folium.Element(_population_heatmap_legend_html(maximum_density))
    )
    folium.LayerControl().add_to(map_object)
    return map_object


def build_population_map(
    selected_data: gpd.GeoDataFrame,
    population_raster_path: str | Path,
    population_mode: str = "Population density",
    boundary_data: gpd.GeoDataFrame | None = None,
    simulated_data: gpd.GeoDataFrame | None = None,
    threshold_m: float = EXPOSURE_DEPTH_THRESHOLD_M,
) -> folium.Map:
    """Build the affected-population dot map or the density heatmap facade."""

    if population_mode == "Population density":
        return build_population_density_map(
            selected_data,
            population_raster_path,
            boundary_data=boundary_data,
        )

    selected_boundaries = _selected_boundary_data(selected_data, boundary_data)
    center, bounds, site_count = _map_extent(selected_data, selected_boundaries)
    map_object = _context_map(center, 7 if site_count > 1 else 11)
    if bounds:
        map_object.fit_bounds(bounds, padding=(10, 10))
    _add_boundary_layer(map_object, selected_boundaries)

    population_dots = _population_dots_for_map(
        selected_data,
        selected_boundaries,
        str(population_raster_path),
    )
    if population_mode == "Affected population by flood":
        if simulated_data is None:
            raise ValueError(
                "simulated_data is required for the affected population map"
            )
        population_dots = _population_dots_in_flood(
            population_dots, simulated_data, threshold_m=threshold_m
        )

    dot_layer_name = (
        "Affected population dots"
        if population_mode == "Affected population by flood"
        else "Population density dots"
    )
    dot_layer = folium.FeatureGroup(name=dot_layer_name, show=True)
    for row in population_dots.itertuples(index=False):
        if population_mode == "Affected population by flood":
            color = depth_to_spectrum_hex(row.sim_depth_m)
            tooltip = (
                f"{row.flood_exposure_class} | Flood depth: {row.sim_depth_m:.2f} m "
                f"| People affected: {row.affected_population:,.0f}"
            )
            popup = (
                f"Flood exposure: {row.flood_exposure_class}<br>"
                f"Flood depth: {row.sim_depth_m:.2f} m<br>"
                f"People affected: {row.affected_population:,.0f}"
            )
        else:
            color = POPULATION_DENSITY_COLORS[int(row.population_class_code)]
            tooltip = (
                f"{row.population_density_class} | Population: "
                f"{row.population_estimate:,.0f} | Density: "
                f"{row.population_density_per_sqkm:,.0f} people/km²"
            )
            popup = (
                f"Population density: {row.population_density_class}<br>"
                f"Estimated population: {row.population_estimate:,.0f}<br>"
                f"Density: {row.population_density_per_sqkm:,.0f} people/km²"
            )
        folium.CircleMarker(
            location=[row.latitude, row.longitude],
            radius=float(row.dot_radius),
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.75,
            weight=0.35,
            tooltip=tooltip,
            popup=folium.Popup(popup, max_width=280),
        ).add_to(dot_layer)
    dot_layer.add_to(map_object)

    map_object.get_root().html.add_child(
        folium.Element(_population_dot_legend_html(population_mode))
    )
    folium.LayerControl().add_to(map_object)
    return map_object


def _legend_html(
    map_mode: str,
    max_depth_m: float = STANDARD_DEPTH_SCALE_M,
    display_unit: str = "m",
    display_threshold: float = DISPLAY_DEPTH_THRESHOLD_M,
    legend_title: str = "Calculated water depth",
) -> str:
    """Build a value legend for a continuous depth or duration map."""

    if map_mode == "Continuous depth spectrum":
        scale_max = max(float(max_depth_m), float(display_threshold))
        depth_gradient = ", ".join(FLOOD_DEPTH_COLORS)
        legend_body = f"""
            <b>{legend_title}</b><br>
            <div style="background:linear-gradient(to right,{depth_gradient});
                        height:16px; width:100%; border-radius:3px; margin:6px 0;"></div>
            <div style="display:flex; justify-content:space-between;">
                <span>0 {display_unit}</span><span>{scale_max / 2:.2f} {display_unit}</span><span>{scale_max:.2f}+ {display_unit}</span>
            </div>
            <div style="margin-top:6px;">Values from {display_threshold:.2f} {display_unit} are shown.</div>
            <div style="display:flex; gap:12px; margin-top:6px;">
                <span><i style="background:var(--map-water); width:10px; height:10px; display:inline-block;"></i> Mapped water</span>
                <span><i style="background:var(--map-land); width:10px; height:10px; display:inline-block;"></i> Land</span>
            </div>
        """
    else:
        legend_body = """
            <b>Reference hazard</b><br>
            <div style="margin-top:5px; line-height:1.6;">
                <i style="background:#FFFF00; width:12px; height:12px; display:inline-block;"></i> Low<br>
                <i style="background:#FFA500; width:12px; height:12px; display:inline-block;"></i> Moderate<br>
                <i style="background:#FF0000; width:12px; height:12px; display:inline-block;"></i> High
            </div>
        """

    return _map_legend(legend_body)


def build_flood_map(
    selected_data: gpd.GeoDataFrame,
    active_data: gpd.GeoDataFrame,
    map_mode: str,
    boundary_data: gpd.GeoDataFrame | None = None,
    max_depth_m: float = STANDARD_DEPTH_SCALE_M,
) -> folium.Map:
    """Build a Folium map focused on selected hazards and their boundaries."""

    selected_boundaries = _selected_boundary_data(selected_data, boundary_data)
    center, bounds, site_count = _map_extent(selected_data, selected_boundaries)

    map_object = _context_map(center, 7 if site_count > 1 else 11)
    if bounds:
        map_object.fit_bounds(bounds, padding=(10, 10))

    _add_boundary_layer(map_object, selected_boundaries)

    if not active_data.empty:
        active_data = active_data.copy()
        if map_mode == "Continuous depth spectrum":
            active_data["fill_color"] = active_data["sim_depth_m"].apply(
                lambda depth: depth_to_spectrum_hex(depth, max_depth_m)
            )
        else:
            active_data["fill_color"] = active_data["Var"].apply(risk_to_hex)

        flood_fields = [
            "site_name",
            "hazard_level",
            "sim_depth_m",
            "CN_amc",
            "source_return_period_yr",
            "fill_color",
            "geometry",
        ]
        active_data = active_data[
            [field for field in flood_fields if field in active_data.columns]
        ].copy()

        folium.GeoJson(
            active_data,
            name="Simulated flood polygons",
            style_function=lambda feature: {
                "fillColor": feature["properties"].get("fill_color", "#CCCCCC"),
                "color": feature["properties"].get("fill_color", "#CCCCCC"),
                "weight": 0.3,
                "fillOpacity": 0.70,
            },
            tooltip=folium.GeoJsonTooltip(
                fields=[
                    field
                    for field in [
                        "site_name",
                        "hazard_level",
                        "sim_depth_m",
                        "CN_amc",
                        "source_return_period_yr",
                    ]
                    if field in active_data.columns
                ],
                aliases=[
                    alias
                    for field, alias in [
                        ("site_name", "Site:"),
                        ("hazard_level", "Reference hazard class:"),
                        ("sim_depth_m", "Modelled water depth (m):"),
                        ("CN_amc", "Adjusted CN:"),
                        ("source_return_period_yr", "Source return period (yr):"),
                    ]
                    if field in active_data.columns
                ],
                localize=True,
            ),
            popup=folium.GeoJsonPopup(
                fields=[field for field in ["site_name", "hazard_level", "sim_depth_m"]
                        if field in active_data.columns],
                aliases=[alias for field, alias in [
                    ("site_name", "Site:"),
                    ("hazard_level", "Reference hazard class:"),
                    ("sim_depth_m", "Modelled water depth (m):"),
                ] if field in active_data.columns],
                localize=True,
            ),
        ).add_to(map_object)

    map_object.get_root().html.add_child(
        folium.Element(_legend_html(map_mode, max_depth_m))
    )
    folium.LayerControl().add_to(map_object)
    return map_object


def _site_summary(
    simulated_data: gpd.GeoDataFrame,
    risk_summary: pd.DataFrame | None = None,
    flood_summary: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Summarize mapped/flooded area and non-overlapping population by site."""

    summary = (
        simulated_data.groupby("site_name", sort=False)
        .agg(
            polygons=("Var", "size"),
            mapped_area_sqkm=("area_sqkm", "sum"),
            max_depth_m=("sim_depth_m", "max"),
        )
        .reset_index()
    )
    active_area = (
        simulated_data[simulated_data["sim_depth_m"] >= DISPLAY_DEPTH_THRESHOLD_M]
        .groupby("site_name")["area_sqkm"]
        .sum()
    )
    summary["flooded_area_sqkm"] = summary["site_name"].map(active_area).fillna(0.0)
    if risk_summary is not None and not risk_summary.empty:
        population_by_site = risk_summary.groupby("site_name")["people"].sum()
    elif "population_estimate" in simulated_data.columns:
        population_by_site = simulated_data.groupby("site_name")[
            "population_estimate"
        ].sum(min_count=1)
    else:
        population_by_site = pd.Series(dtype=float)
    if flood_summary is not None and not flood_summary.empty:
        affected_by_site = flood_summary.groupby("site_name")[
            "people_affected"
        ].sum()
    elif "affected_population" in simulated_data.columns:
        affected_by_site = simulated_data.groupby("site_name")[
            "affected_population"
        ].sum(min_count=1)
    else:
        affected_by_site = pd.Series(dtype=float)
    if not population_by_site.empty or not affected_by_site.empty:
        summary["mapped_population"] = (
            summary["site_name"].map(population_by_site).fillna(0.0)
        )
        summary["affected_population"] = (
            summary["site_name"].map(affected_by_site).fillna(0.0)
        )
    return summary


def population_impact_summary(
    simulated_data: gpd.GeoDataFrame,
    population_raster_path: str | Path | None = None,
    boundary_data: gpd.GeoDataFrame | None = None,
) -> pd.DataFrame:
    """Summarize people in the requested simulated flood-depth bands."""

    if population_raster_path is not None and boundary_data is not None:
        return population_flood_summary(
            simulated_data,
            population_raster_path,
            boundary_data,
        )

    if "flood_exposure_class" not in simulated_data.columns:
        return pd.DataFrame(
            {
                "flood_depth_band": FLOOD_EXPOSURE_ORDER,
                "people_in_band": [0.0] * len(FLOOD_EXPOSURE_ORDER),
                "people_affected": [0.0] * len(FLOOD_EXPOSURE_ORDER),
            }
        )

    exposure_data = simulated_data[["flood_exposure_class"]].copy()
    exposure_data["people_in_band"] = pd.to_numeric(
        simulated_data.get(
            "population_estimate", pd.Series(0.0, index=simulated_data.index)
        ),
        errors="coerce",
    ).fillna(0.0)
    exposure_data["affected_population"] = pd.to_numeric(
        simulated_data.get(
            "affected_population", pd.Series(0.0, index=simulated_data.index)
        ),
        errors="coerce",
    ).fillna(0.0)
    summary = (
        exposure_data.groupby("flood_exposure_class", sort=False)
        .agg(
            people_in_band=("people_in_band", "sum"),
            people_affected=("affected_population", "sum"),
        )
        .reindex(FLOOD_EXPOSURE_ORDER, fill_value=0.0)
        .rename_axis("flood_depth_band")
        .reset_index()
    )
    return summary


def _population_exposure_sensitivity_uncached(
    simulated_data, population_raster_path, boundary_data,
    thresholds_m=EXPOSURE_SENSITIVITY_THRESHOLDS_M,
):
    """Threshold sensitivity on disjoint population cells within site boundaries."""
    thresholds = np.asarray(thresholds_m, dtype=float)
    if np.any(~np.isfinite(thresholds)) or np.any(thresholds < 0):
        raise ValueError("Exposure thresholds must be finite and non-negative")
    rows = []
    boundaries = _selected_boundary_data(simulated_data, boundary_data)
    if boundaries is None or boundaries.empty:
        return pd.DataFrame(columns=["site_name", "threshold_m", "people_affected", "people_modeled", "people_unmodeled"])
    with rasterio.open(population_raster_path) as source:
        for boundary in boundaries.to_crs(source.crs).itertuples():
            population, transform = _population_values_for_boundary(source, boundary.geometry)
            if population is None:
                continue
            site = simulated_data[simulated_data["site_name"].eq(boundary.site_name)]
            depths = _rasterize_simulated_depth(site, source.crs, population.shape, transform)
            populated = np.isfinite(population) & (population > 0.)
            modeled = populated & np.isfinite(depths)
            for threshold in thresholds:
                rows.append({"site_name": boundary.site_name, "threshold_m": float(threshold),
                             "people_affected": float(population[modeled & (depths >= threshold)].sum()),
                             "people_modeled": float(population[modeled].sum()),
                             "people_unmodeled": float(population[populated & ~np.isfinite(depths)].sum())})
    return pd.DataFrame(rows)


@st.cache_data(ttl=3600, max_entries=16, show_spinner=False)
def _exposure_sensitivity_cached(population_path, simulation_key, boundary_key, thresholds_m,
                                 _simulated_data, _boundary_data):
    return _population_exposure_sensitivity_uncached(_simulated_data, population_path, _boundary_data, thresholds_m)


def population_exposure_sensitivity(simulated_data, population_raster_path, boundary_data,
                                    thresholds_m=EXPOSURE_SENSITIVITY_THRESHOLDS_M):
    if boundary_data is None or boundary_data.empty:
        return pd.DataFrame(columns=["site_name", "threshold_m", "people_affected", "people_modeled", "people_unmodeled"])
    return _exposure_sensitivity_cached(str(population_raster_path),
                                       _simulation_population_cache_key(simulated_data),
                                       _boundary_geometry_cache_key(boundary_data), tuple(thresholds_m),
                                       simulated_data, boundary_data)


def _input_file_key(inputs, dem_path=""):
    paths = [dem_path] + [
        str(getattr(inputs, name))
        for name in inputs.__dataclass_fields__
        if name.endswith("_path")
    ]
    keys = []
    for raw_path in paths:
        if not raw_path:
            continue
        path = Path(raw_path).expanduser()
        try:
            stat = path.stat()
        except OSError:
            keys.append((str(path), "missing"))
        else:
            keys.append((str(path.resolve()), stat.st_mtime_ns, stat.st_size))
    return tuple(keys)


@st.cache_data(ttl=3600, max_entries=8, show_spinner="Preparing spatial runoff inputs...")
def _runoff_inputs_cached(polygon_key, inputs, file_key, resolution_m, _polygons):
    return enrich_runoff_inputs(_polygons, inputs, resolution_m, split_pavement=True)


@st.cache_data(ttl=3600, max_entries=4, show_spinner="Preparing terrain connectivity...")
def _terrain_inputs_cached(dem_path, resolution_m, inputs, file_key, use_spatial_roughness=True):
    grid, dem = load_dem_grid(dem_path, resolution_m)
    cn, paved, drainage, metadata = load_runoff_grid(grid, inputs, np.isfinite(dem))
    if use_spatial_roughness:
        roughness, roughness_metadata = land_cover_roughness_grid(
            grid, inputs, valid_mask=np.isfinite(dem))
    else:
        roughness = None
        roughness_metadata = {"source": "uniform scenario Manning value", "calibrated": False}
    roughness_metadata["applied"] = bool(use_spatial_roughness)
    metadata["manning_roughness"] = roughness_metadata
    network = build_flow_network(dem, grid)
    return grid, dem, cn, paved, drainage, metadata, network, roughness


@st.cache_data(ttl=3600, max_entries=2, show_spinner="Routing water over terrain...")
def _terrain_event_cached(dem_path, resolution_m, inputs, file_key, event, prior_rain_mm,
                          manning_n, recession_h, routing_method="diffusion_wave",
                          snapshot_interval_h=.25, use_spatial_roughness=True):
    grid, dem, cn, paved, drainage, metadata, network, roughness = _terrain_inputs_cached(
        dem_path, resolution_m, inputs, file_key, use_spatial_roughness)
    result = simulate_terrain(dem, grid, cn, event, prior_rain_mm, drainage,
                              manning_n, recession_h, network=network,
                              routing_method=routing_method,
                              roughness_n=roughness if use_spatial_roughness else None,
                              snapshot_interval_h=snapshot_interval_h, paved_fraction=paved,
                              max_step_s=60. if routing_method == "diffusion_wave" else 30.)
    result.diagnostics["runoff_inputs"] = metadata
    result.diagnostics["manning_roughness_source"] = metadata["manning_roughness"]["source"]
    result.diagnostics["spatial_manning_roughness"] = bool(use_spatial_roughness)
    return result


def _physical_inputs_defaults(data_dir, site_name):
    config_path = data_dir / "data/hydrology/inputs.json"
    config = json.loads(config_path.read_text()) if config_path.exists() else {}
    global_settings = dict(config.get("physical_inputs", {}))
    all_site_settings = config.get("physical_inputs_by_site", {})
    if not isinstance(all_site_settings, dict):
        raise ValueError("physical_inputs_by_site must be an object in data/hydrology/inputs.json")
    site_settings = dict(all_site_settings.get(site_name, {}))
    settings = {**global_settings, **site_settings}
    if set(settings).difference(PhysicalInputs.__dataclass_fields__):
        raise ValueError("Unknown physical_inputs field(s) in data/hydrology/inputs.json")
    defaults = {"land_cover_path": "worldcover.tif", "hsg_path": "hsg.tif",
                "ksat_0_50_path": "ksat_0_50_um_s.tif", "ksat_0_100_path": "ksat_0_100_um_s.tif",
                "restrictive_depth_path": "restrictive_depth_cm.tif", "water_table_depth_path": "water_table_depth_cm.tif",
                "impervious_fraction_path": "impervious_fraction.tif", "drainage_capacity_path": "drainage_mm_h.tif"}
    hydrology_dir = data_dir / "data/hydrology"
    site_dir = hydrology_dir / "sites" / site_key(site_name)
    for key, name in defaults.items():
        site_default = site_dir / name
        shared_default = hydrology_dir / name
        if key in site_settings:
            value = site_settings[key]
        elif key in global_settings:
            value = global_settings[key]
        elif _usable_local_file(site_default):
            value = str(site_default)
        else:
            value = str(shared_default) if _usable_local_file(shared_default) else ""
        if value and not Path(value).is_absolute():
            value = str(data_dir / value)
        settings[key] = value
    initial = PhysicalInputs(**settings)
    site_dem = data_dir / LOCAL_DATA_DIR / "dem" / site_key(site_name) / "dem.tif"
    dem_default = config.get("dem_path", str(site_dem) if _usable_local_file(site_dem)
                             else "qc_dem_srtm.tif" if site_name == "Metro Manila" else "")
    if dem_default and not Path(dem_default).is_absolute():
        dem_default = str(data_dir / dem_default)
    if (not config.get("dem_path") and site_name == "Metro Manila"
            and not _usable_local_file(dem_default)):
        local_dem = data_dir / LOCAL_DATA_DIR / "qc_dem_srtm.tif"
        if _usable_local_file(local_dem):
            dem_default = str(local_dem)
    if not config.get("dem_path") and not _usable_local_file(dem_default):
        dem_default = ""
    return initial, dem_default


@with_rasterio_runtime
def _default_dem_resolution(dem_path):
    """Use the prepared grid's resolution for regional terrain runs."""
    if not _usable_local_file(dem_path):
        return 120.
    with rasterio.open(dem_path) as source:
        transform, _, _ = calculate_default_transform(
            source.crs, "EPSG:32651", source.width, source.height, *source.bounds)
    return max(120., float(np.ceil(abs(transform.a) / 10.) * 10.))


def _session_upload_directory():
    """Return an isolated temporary upload directory for this Streamlit session."""

    root = Path(tempfile.gettempdir()) / "flood-simulator-uploads"
    root.mkdir(parents=True, exist_ok=True)
    session_key = "floodsim_upload_session_id"
    if session_key not in st.session_state:
        st.session_state[session_key] = uuid.uuid4().hex
    directory = root / st.session_state[session_key]
    directory.mkdir(parents=True, exist_ok=True)
    # Refresh the current session before looking for expired sessions. This
    # lets the periodic heartbeat protect an idle but still connected browser.
    os.utime(directory, None)
    now = time.time()
    for old_directory in root.iterdir():
        if old_directory == directory or not old_directory.is_dir():
            continue
        try:
            expired = now - old_directory.stat().st_mtime > 24 * 60 * 60
        except OSError:
            expired = False
        if expired:
            shutil.rmtree(old_directory, ignore_errors=True)
    return directory


@st.fragment(run_every="30m")
def _keep_session_upload_cache_alive():
    """Refresh the upload cache while this Streamlit browser session is active."""

    _session_upload_directory()


@with_rasterio_runtime
def _validate_spatial_inputs(
    inputs,
    dem_path,
    observed_path,
    model_mode,
    selected_data,
):
    """Check raster metadata and site overlap without reading full rasters."""

    path_specs = []
    if model_mode != MODEL_MODES[0]:
        path_specs.extend(
            (name.replace("_path", "").replace("_", " ").title(), getattr(inputs, name))
            for name in inputs.__dataclass_fields__
            if name.endswith("_path")
        )
    if model_mode in TERRAIN_MODEL_MODES and not dem_path:
        raise ValueError("Terrain inundation needs a DEM GeoTIFF in metres.")
    if model_mode in TERRAIN_MODEL_MODES:
        path_specs.extend([("DEM", dem_path), ("Observed flood depth", observed_path)])

    study_bounds = tuple(float(v) for v in selected_data.total_bounds) if not selected_data.empty else None
    for label, raw_path in path_specs:
        if not raw_path:
            continue
        path = Path(raw_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"{label} file does not exist: {path}")
        if _is_git_lfs_pointer(path):
            raise ValueError(
                f"{label} is still a Git LFS pointer, not a raster. Restore the LFS object "
                "or upload the actual GeoTIFF."
            )
        try:
            with rasterio.open(path) as source:
                if source.count != 1:
                    raise ValueError(f"{label} must contain exactly one raster band.")
                if source.crs is None:
                    raise ValueError(f"{label} must declare a coordinate reference system.")
                source_bounds = transform_bounds(source.crs, DATA_CRS, *source.bounds)
        except rasterio.errors.RasterioError as exc:
            raise ValueError(f"{label} is not a readable raster: {exc}") from exc
        if study_bounds is not None:
            left, bottom, right, top = study_bounds
            src_left, src_bottom, src_right, src_top = source_bounds
            if src_right <= left or src_left >= right or src_top <= bottom or src_bottom >= top:
                raise ValueError(f"{label} does not overlap the selected site.")


def _physical_inputs_controls(
    site_name,
    initial,
    dem_default,
    observed_default="",
    upload_nonce=0,
):
    """Advanced controls; caller batches their changes in a Streamlit form."""

    settings = asdict(initial)
    prefix = f"advanced::{site_key(site_name)}::"
    st.caption(
        f"Inputs are matched to {site_name}. Missing cells use the stated assumptions; "
        "only raster metadata is checked before Apply, so large rasters are not scanned."
    )
    hsg = st.selectbox(
        "Assumed HSG for missing soil data", ["A", "B", "C", "D"],
        index="ABCD".index(normalize_hsg(initial.assumed_hsg)),
        key=prefix + "assumed_hsg",
    )
    cover_codes = list(LAND_COVER_LABELS)
    cover = st.selectbox(
        "Assumed land cover for missing data", cover_codes,
        index=cover_codes.index(initial.assumed_land_cover),
        format_func=LAND_COVER_LABELS.get,
        key=prefix + "assumed_land_cover",
    )
    fraction = st.slider(
        "Impervious fraction of built-up cells", 0., 1.,
        float(initial.built_up_fraction), .05, key=prefix + "built_up_fraction",
    )
    labels = {
        "land_cover_path": "Land-cover raster path (ESA WorldCover codes)",
        "hsg_path": "HSG raster path (1=A .. 4=D)",
        "ksat_0_50_path": "Minimum Ksat, 0–50 cm (µm/s)",
        "ksat_0_100_path": "Minimum Ksat, 0–100 cm (µm/s)",
        "restrictive_depth_path": "Restrictive-layer depth (cm)",
        "water_table_depth_path": "Seasonal water-table depth (cm)",
        "impervious_fraction_path": "Impervious fraction raster (0–1)",
        "drainage_capacity_path": "Drainage capacity raster (mm/h)",
    }
    for key, label in labels.items():
        settings[key] = st.text_input(
            label, value=str(getattr(initial, key)), key=prefix + key
        ).strip()
    dual_hsg_drained = st.checkbox(
        "Adequate drainage documented for dual HSG cells",
        value=initial.dual_hsg_drained,
        key=prefix + "dual_hsg_drained",
    )
    assumed_drainage = st.number_input(
        "Assumed drainage where no data (mm/h)", min_value=0., max_value=100.,
        value=float(initial.assumed_drainage_mm_h), key=prefix + "assumed_drainage_mm_h",
    )
    dem_path = st.text_input(
        "DEM raster path (elevation in metres)", value=dem_default,
        key=prefix + "dem_path",
    ).strip()
    observed_path = st.text_input(
        "Observed flood-depth raster path (optional, metres)", value=observed_default,
        key=prefix + "observed_path",
    ).strip()

    upload_targets = {
        "Land cover": "land_cover_path",
        "HSG": "hsg_path",
        "Ksat 0–50 cm": "ksat_0_50_path",
        "Ksat 0–100 cm": "ksat_0_100_path",
        "Restrictive-layer depth": "restrictive_depth_path",
        "Water-table depth": "water_table_depth_path",
        "Impervious fraction": "impervious_fraction_path",
        "Drainage capacity": "drainage_capacity_path",
        "DEM": "dem_path",
        "Observed flood depth": "observed_path",
    }
    target_label = st.selectbox(
        "GeoTIFF to upload", list(upload_targets),
        index=list(upload_targets).index("DEM")
        if not _usable_local_file(dem_path) else 0,
        key=prefix + "upload_target",
    )
    if not _usable_local_file(dem_path):
        st.caption(
            "No usable bundled DEM is available. Choose DEM above and upload a "
            "single-band elevation GeoTIFF in metres to enable terrain inundation."
        )
    uploaded_raster = st.file_uploader(
        "Upload one GeoTIFF (up to 100 MB)",
        type=["tif", "tiff"],
        max_upload_size=100,
        key=f"{prefix}upload::{upload_nonce}",
        help="The uploaded file is stored temporarily for this session and replaces the selected input path after validation.",
    )
    settings.update(
        assumed_hsg=hsg,
        assumed_land_cover=cover,
        built_up_fraction=fraction,
        dual_hsg_drained=dual_hsg_drained,
        assumed_drainage_mm_h=assumed_drainage,
    )
    inputs = PhysicalInputs(**settings)
    return inputs, dem_path, observed_path, upload_targets[target_label], uploaded_raster


class _RasterDepthPopup(MacroElement):
    _template = Template("""
        {% macro script(this, kwargs) %}
        (() => {
            const overlay = {{ this._parent.get_name() }};
            const map = {{ this._parent._parent._parent.get_name() }};
            const depths = {{ this.depths }};
            const bounds = overlay.getBounds();
            const northwest = map.options.crs.project(bounds.getNorthWest());
            const southeast = map.options.crs.project(bounds.getSouthEast());
            const inspection = map.floodDepthInspection ||= {};
            const tooltip = L.tooltip({direction: "top", offset: [0, -8]});

            function readDepth(latlng) {
                if (!bounds.contains(latlng)) return "Outside modeled coverage.";
                const point = map.options.crs.project(latlng);
                const row = Math.min(depths.length - 1, Math.max(0, Math.floor(
                    (northwest.y - point.y) / (northwest.y - southeast.y) * depths.length)));
                const col = Math.min(depths[0].length - 1, Math.max(0, Math.floor(
                    (point.x - northwest.x) / (southeast.x - northwest.x) * depths[0].length)));
                const depth = depths[row][col];
                return depth < -1000 ? "Outside modeled coverage." :
                    {{ this.label | tojson }} + ": " + depth.toFixed(2) + " " + {{ this.unit | tojson }};
            }

            function showHover(event) {
                if (!bounds.contains(event.latlng)) {
                    tooltip.remove();
                    return;
                }
                tooltip.setLatLng(event.latlng).setContent(readDepth(event.latlng)).addTo(map);
            }

            function pinLocation(event) {
                if (!inspection.popup) {
                    inspection.popup = L.popup({closeOnClick: false, autoPan: false});
                }
                tooltip.remove();
                inspection.popup.setLatLng(event.latlng).setContent(readDepth(event.latlng)).openOn(map);
            }

            function showFrame() {
                map.on("mousemove", showHover);
                map.on("mouseout", hideHover);
                map.on("click", pinLocation);
                if (inspection.popup?.isOpen()) {
                    inspection.popup.setContent(readDepth(inspection.popup.getLatLng()));
                }
            }

            function hideHover() { tooltip.remove(); }

            overlay.on("add", showFrame);
            overlay.once("remove", () => {
                hideHover();
                map.off("mousemove", showHover);
                map.off("mouseout", hideHover);
                map.off("click", pinLocation);
                overlay.off("add", showFrame);
            });
        })();
        {% endmacro %}
    """)

    def __init__(self, depths, label, unit):
        super().__init__()
        self.depths = json.dumps(np.where(np.isfinite(depths), np.round(depths, 3), -9999.).tolist(),
                                 separators=(",", ":"))
        self.label = label
        self.unit = unit


@with_rasterio_runtime
def build_terrain_flood_map(
    simulated_data,
    reference_data,
    map_mode,
    boundary_data=None,
    max_depth_m=STANDARD_DEPTH_SCALE_M,
    depth_m=None,
    depth_label="Maximum depth",
    display_unit="m",
    display_threshold_m=DISPLAY_DEPTH_THRESHOLD_M,
    legend_title="Calculated water depth",
    dynamic_overlay=False,
):
    """Render a raster water-depth surface with an independent NOAH reference."""
    terrain = simulated_data.attrs["terrain_result"]
    boundaries = _selected_boundary_data(simulated_data, boundary_data)
    center, bounds, site_count = _map_extent(simulated_data, boundaries)
    map_object = _context_map(center, 11)
    if bounds:
        map_object.fit_bounds(bounds)
    _add_boundary_layer(map_object, boundaries)
    source_bounds = array_bounds(*terrain.grid.shape, terrain.grid.transform)
    map_crs = "EPSG:3857"
    transform, width, height = rasterio.warp.calculate_default_transform(
        terrain.grid.crs, map_crs, terrain.grid.shape[1], terrain.grid.shape[0], *source_bounds)
    depths = terrain_depth_on_grid(terrain, (height, width), transform, map_crs, depth_m=depth_m)
    scale_max = max(float(max_depth_m), float(display_threshold_m))
    rgba = FLOOD_DEPTH_COLORMAP(np.clip(np.nan_to_num(depths) / scale_max, 0., 1.), bytes=True)
    rgba[:, :, 3] = np.where(np.isfinite(depths) & (depths >= display_threshold_m), 191, 0)
    west, south, east, north = transform_bounds(map_crs, DATA_CRS, *array_bounds(height, width, transform))
    folium.map.CustomPane("terrain-depth", z_index=390).add_to(map_object)
    layer = folium.FeatureGroup(name=f"Terrain {depth_label.lower()}", control=not dynamic_overlay)
    overlay = folium.raster_layers.ImageOverlay(
        rgba, bounds=[[south, west], [north, east]], origin="upper",
        opacity=1., pane="terrain-depth",
    ).add_to(layer)
    _RasterDepthPopup(depths, depth_label, display_unit).add_to(overlay)
    if not dynamic_overlay:
        layer.add_to(map_object)
    # A visible outline distinguishes coverage from dry areas.
    from rasterio.features import shapes
    coverage = terrain.report_mask if terrain.report_mask is not None else terrain.valid
    polygons = [geometry for geometry, value in shapes(coverage.astype("uint8"), mask=coverage,
                                                        transform=terrain.grid.transform) if value == 1]
    from shapely.geometry import shape
    domain = gpd.GeoDataFrame(geometry=[shape(g) for g in polygons], crs=terrain.grid.crs).to_crs(DATA_CRS)
    folium.GeoJson(domain, name="DEM model coverage", style_function=lambda f: {
        "fillOpacity": 0., "color": "#51525B", "weight": 2., "dashArray": "5 4"}).add_to(map_object)
    if reference_data is not None and not reference_data.empty:
        reference = reference_data[["Var", "hazard_level", "geometry"]].copy()
        folium.GeoJson(reference, name=REFERENCE_HAZARD_LAYER, show=map_mode != "Continuous depth spectrum",
                       style_function=lambda f: {"fillColor": risk_to_hex(f["properties"]["Var"]),
                                                 "fillOpacity": .3, "weight": .4, "color": "#666"},
                       tooltip=folium.GeoJsonTooltip(fields=["hazard_level"], aliases=["Reference hazard:"])).add_to(map_object)
    map_object.get_root().html.add_child(
        folium.Element(_legend_html("Continuous depth spectrum", scale_max,
                                    display_unit, display_threshold_m, legend_title))
    )
    folium.LayerControl().add_to(map_object)
    if dynamic_overlay:
        return map_object, layer
    return map_object


def _render_rainfall_runoff_analysis(simulated_data, event):
    hydrograph = (simulated_data.attrs["terrain_result"].hydrograph if "terrain_result" in simulated_data.attrs
                  else simulated_data.attrs["runoff_hydrograph"])
    rainfall, runoff, timing = rainfall_runoff_analysis(event, hydrograph)
    domain = [0., timing["axis_end_h"]]
    storm_end = alt.Chart(pd.DataFrame({"time_h": [event.duration_h]})).mark_rule(
        color="#647987", strokeDash=[4, 4]).encode(x="time_h:Q")
    rain_panel, runoff_panel = st.columns(2, gap="medium")
    rain_panel.subheader("Rainfall timing", anchor=False)
    rain_chart = alt.Chart(rainfall).mark_rect(color="#4B8ABB").encode(
        x=alt.X("start_h:Q", title="Hours from storm start", scale=alt.Scale(domain=domain, nice=False)),
        x2="time_h:Q", y=alt.Y("intensity_mm_h:Q", title="Rainfall intensity (mm/h)"), y2=alt.datum(0),
        tooltip=[alt.Tooltip("start_h:Q", title="Interval start (h)"),
                 alt.Tooltip("time_h:Q", title="Interval end (h)"),
                 alt.Tooltip("intensity_mm_h:Q", title="Intensity (mm/h)", format=".2f")])
    rain_panel.altair_chart((rain_chart + storm_end).properties(height=210).configure_view(stroke=None),
                            width="stretch")
    runoff_panel.subheader("Runoff response", anchor=False)
    runoff_chart = alt.Chart(runoff).mark_line(color="#258C82", strokeWidth=2.3).encode(
        x=alt.X("time_h:Q", title="Hours from storm start", scale=alt.Scale(domain=domain, nice=False)),
        y=alt.Y("outflow_m3_s:Q", title=("DEM boundary discharge (m³/s)" if "terrain_result" in simulated_data.attrs
                                        else "Aggregate modeled discharge (m³/s)")),
        tooltip=[alt.Tooltip("time_h:Q", title="Time (h)", format=".2f"),
                 alt.Tooltip("outflow_m3_s:Q", title="Outlet flow (m³/s)", format=".2f")])
    peak = alt.Chart(pd.DataFrame({"time_h": [timing["peak_runoff_time_h"]],
                                   "outflow_m3_s": [timing["peak_runoff_m3_s"]]})).mark_point(
        filled=True, color="#258C82", stroke="#FFFFFF", strokeWidth=1.5, size=80).encode(x="time_h:Q", y="outflow_m3_s:Q")
    runoff_panel.altair_chart((runoff_chart + storm_end + peak).properties(height=210).configure_view(stroke=None),
                              width="stretch")
    if timing["apparent_lag_h"] is not None:
        st.caption(f"Peak rainfall interval: {timing['peak_rain_start_h']:.2f}–{timing['peak_rain_end_h']:.2f} h. "
                   f"Runoff peak: {timing['peak_runoff_time_h']:.2f} h. "
                   f"Apparent peak lag: {timing['apparent_lag_h']:.2f} h "
                   f"(interval-based range {timing['lag_min_h']:.2f}–{timing['lag_max_h']:.2f} h).")
    elif timing["peak_runoff_m3_s"] > 0.:
        st.caption(f"Runoff peak: {timing['peak_runoff_time_h']:.2f} h. Rainfall has flat or tied intensity peaks, so a unique peak lag is undefined.")
    else:
        st.caption("No modeled outlet runoff; peak lag is undefined.")
    st.caption("The dashed line marks the end of rainfall. Rainfall bars show interval averages.")
    if "terrain_result" not in simulated_data.attrs:
        st.caption("Polygon flows are summed across mapped hazard shapes. Overlaps can inflate the total.")
    with st.container(horizontal=True, gap="xsmall"):
        st.download_button("Rainfall CSV", rainfall.to_csv(index=False), "rainfall_intervals.csv", "text/csv")
        st.download_button("Runoff CSV", hydrograph.to_csv(index=False), "runoff_hydrograph.csv", "text/csv")


def _render_model_evaluation(simulated_data, baseline_data, population_path, boundary_data, observed_path=""):
    st.subheader("Exposure sensitivity")
    population_available = (
        population_path is not None
        and boundary_data is not None
        and not boundary_data.empty
    )
    if population_available:
        sensitivity = population_exposure_sensitivity(simulated_data, population_path, boundary_data)
        if not sensitivity.empty:
            totals = sensitivity.groupby("threshold_m", as_index=False)[["people_affected", "people_modeled", "people_unmodeled"]].sum()
            st.dataframe(totals.round(2), hide_index=True, width="stretch")
            st.caption("0.05, 0.10, 0.30 and 0.50 m are illustrative exposure thresholds, not universal damage cutoffs. People outside model coverage are excluded from affected counts.")
            st.download_button("Download exposure sensitivity", sensitivity.to_csv(index=False), "exposure_sensitivity.csv", "text/csv")
    else:
        st.info("Exposure sensitivity needs a readable population GeoTIFF and municipal boundaries.")
    st.subheader("Comparison with the preserved baseline")
    comparison_baseline = baseline_data
    if "terrain_result" in simulated_data.attrs:
        terrain = simulated_data.attrs["terrain_result"]
        baseline_grid = _rasterize_simulated_depth(baseline_data, terrain.grid.crs, terrain.grid.shape, terrain.grid.transform)
        comparison_baseline = simulated_data.copy()
        comparison_baseline["sim_depth_m"] = baseline_grid[terrain.report_mask]
        comparison_baseline.attrs = {"terrain_result": replace(terrain, max_depth_m=baseline_grid)}
        st.caption("Both comparison rows use the same DEM-covered cells. The preserved baseline uses original hazard CN values and the original vectorized depth relationship.")
    rows = []
    for name, data in [("Corrected baseline", comparison_baseline), ("Selected model", simulated_data)]:
        exposure = (
            population_impact_summary(data, population_path, boundary_data)
            if population_available else None
        )
        rows.append({"model": name, "flooded_area_sqkm": flooded_area_sqkm(data),
                     "maximum_depth_m": float(data["sim_depth_m"].max()) if len(data) else 0.,
                     "affected_population": (float(exposure["people_affected"].sum())
                                             if exposure is not None else np.nan)})
    st.dataframe(pd.DataFrame(rows).round(3), hide_index=True, width="stretch")
    if "terrain_result" in simulated_data.attrs:
        terrain = simulated_data.attrs["terrain_result"]
        st.download_button("Download maximum flood depth GeoTIFF", depth_geotiff_bytes(terrain), "terrain_max_depth_m.tif", "image/tiff")
        st.download_button("Download DEM conditioning diagnostic", depression_depth_geotiff_bytes(terrain),
                           "terrain_depression_conditioning_m.tif", "image/tiff",
                           help="Shows how much priority-flood conditioning raised each DEM cell; it is not flood depth.")
        with st.expander("Water balance and input coverage"):
            st.json(terrain.diagnostics)
        if observed_path:
            try:
                observed = read_aligned_raster(observed_path, terrain.grid, Resampling.nearest)
                rows = []
                for name, predictions in [("Corrected baseline", baseline_grid), ("Terrain model", terrain.max_depth_m)]:
                    metrics = validation_metrics(predictions, observed, valid_mask=terrain.report_mask)
                    rows.append({"model": name, **metrics})
                st.subheader("Independent observed-depth validation")
                st.dataframe(pd.DataFrame(rows).round(4), hide_index=True, width="stretch")
                st.caption("Validation uses only common valid observation/model cells. IoU and CSI are the same binary inundation score; undefined scores remain blank. Use observations from the same event.")
            except (ValueError, OSError, rasterio.errors.RasterioError) as exc:
                st.error(f"Unable to validate the observed depth raster: {exc}")
        else:
            st.caption("Independent flood observations have not been supplied; model accuracy has not been established.")
    else:
        metadata = simulated_data.attrs.get("runoff_inputs", {})
        if metadata:
            with st.expander("Runoff input coverage"):
                st.json(metadata)


def _downloaded_input_sources(inputs, data_dir, site_name):
    """Only report provenance when the selected file matches the download."""
    try:
        manifest = json.loads((data_dir / "data/hydrology/sources.json").read_text())
    except (OSError, ValueError):
        return {}
    selected = {}
    site_sources = manifest.get("sites", {}).get(site_name, {})
    for name, field in (("land_cover", "land_cover_path"), ("soil", "hsg_path")):
        source = site_sources.get(name, {})
        if not source and site_name == "Metro Manila":
            source = manifest.get("sources", {}).get(name, {})
        if source.get("local_path") and getattr(inputs, field):
            if Path(getattr(inputs, field)).resolve() == (data_dir / source["local_path"]).resolve():
                selected[name] = source
    return selected


def build_hazard_reference_map(selected_data, boundary_data=None):
    boundaries = _selected_boundary_data(selected_data, boundary_data)
    center, bounds, site_count = _map_extent(selected_data, boundaries)
    map_object = _context_map(center, 7 if site_count > 1 else 11)
    if bounds:
        map_object.fit_bounds(bounds)
    _add_boundary_layer(map_object, boundaries)
    fields = [name for name in ("site_name", "hazard_level", "source_return_period_yr", "Var", "geometry") if name in selected_data]
    reference = selected_data[fields].copy()
    folium.GeoJson(reference, name=REFERENCE_HAZARD_LAYER,
                   style_function=lambda f: {"fillColor": risk_to_hex(f["properties"]["Var"]),
                                             "color": "#666", "fillOpacity": .55, "weight": .3},
                   tooltip=folium.GeoJsonTooltip(fields=["site_name", "hazard_level"], aliases=["Site:", "Reference hazard:"])).add_to(map_object)
    map_object.get_root().html.add_child(folium.Element(_legend_html(REFERENCE_HAZARD_LAYER)))
    folium.LayerControl().add_to(map_object)
    return map_object


def _storm_controls():
    """Apply a complete rainfall scenario together and retain the last valid one."""
    event, prior, pattern = st.session_state.setdefault(
        "applied_storm", (make_rainfall_event(150., 3.), 20, "Uniform")
    )
    chosen_pattern = st.selectbox(
        "Rainfall timing", ["Uniform", "Early peak", "Middle peak", "Late peak", "CSV time series"]
    )
    with st.form("storm", border=False):
        if chosen_pattern == "CSV time series":
            uploaded_rain = st.file_uploader(
                "Rainfall intervals CSV", type="csv", max_upload_size=5,
                help="Use rain_mm (depth per interval) and interval_h (hours).",
            )
            if uploaded_rain is None:
                st.info("Upload a rainfall CSV with rain_mm and interval_h columns.")
        else:
            rainfall_input, duration_input = st.columns(2, gap="xsmall")
            rain = rainfall_input.number_input("Rainfall (mm)", 0, 500, 150, 10)
            duration = duration_input.number_input("Duration (h)", .5, 48., 3., .5, format="%.1f")
        chosen_prior = st.number_input("Prior 5-day rainfall (mm)", 0, 200, 20, 5,
                                       help="Used to estimate soil wetness at the start of the storm.")
        if st.form_submit_button("Run scenario", type="primary", width="stretch"):
            try:
                if chosen_pattern == "CSV time series":
                    if uploaded_rain is None:
                        raise ValueError("Choose a rainfall CSV before running.")
                    candidate = RainfallEvent.from_frame(pd.read_csv(uploaded_rain, nrows=2001))
                else:
                    candidate = make_rainfall_event(rain, duration, chosen_pattern)
                event, prior, pattern = candidate, chosen_prior, chosen_pattern
                st.session_state["applied_storm"] = event, prior, pattern
            except ValueError as exc:
                st.error(f"Storm inputs could not be applied. {exc}")
    return event, prior, pattern


@with_rasterio_runtime
def run_app() -> None:
    """Render the applied storm, map layers, and optional model diagnostics."""
    st.set_page_config(page_title="Philippines Flood Simulator", layout="wide")
    _keep_session_upload_cache_alive()
    data_dir = Path(__file__).resolve().parent
    st.html(data_dir / ".streamlit/dashboard.css")
    archive_inventory = {
        name: data_dir / config["archive"] for name, config in SITE_MAPPING.items()
        if _usable_local_file(data_dir / config["archive"])
    }
    site_options = [ALL_SITES_LABEL, *archive_inventory] if archive_inventory else ["Quezon City (legacy layer)"]
    preferred_site = "Metro Manila" if "Metro Manila" in archive_inventory else next(iter(archive_inventory), site_options[0])
    st.sidebar.html("""
        <header class="flood-brand">
            <h2>Flood Simulator</h2>
            <p>Philippines</p>
        </header>
    """)
    with st.sidebar.container(key="scenario_inputs", gap="small"):
        st.subheader("Scenario", anchor=False)
        selected_site = st.selectbox("Site / province", site_options, index=site_options.index(preferred_site))
        event, prior_rain_mm, pattern = _storm_controls()
        view_choice = st.radio(
            "Flood visualization",
            ["Reference-based polygons", "Terrain simulation"],
            horizontal=False,
            help="Polygon depths scale the reference hazard classes. Terrain simulation uses elevation and supports playback.",
        )
    rain_mm, duration_h = event.total_mm, event.duration_h
    st.html(f"""
        <header class="flood-page-heading">
            <h1>{escape(selected_site)}</h1>
            <p>{rain_mm:g} mm over {duration_h:g} h · {escape(pattern)} ·
               {prior_rain_mm:g} mm prior 5-day rainfall</p>
        </header>
    """)
    archive_site = selected_site if selected_site in archive_inventory else None
    active_archives = [archive_inventory[archive_site]] if archive_site else list(archive_inventory.values())
    try:
        archive_key = tuple((path.name, path.stat().st_mtime_ns) for path in active_archives)
        hazard_data = load_data(str(data_dir), archive_site, archive_key)
    except (ValueError, OSError, rasterio.errors.RasterioError) as exc:
        st.error(f"Unable to load flood data: {exc}")
        st.stop()
    data_notices = []
    try:
        population_raster_path = find_population_raster(data_dir)
    except (ValueError, OSError, rasterio.errors.RasterioError) as exc:
        population_raster_path = None
        data_notices.append(str(exc))
    try:
        boundary_data = load_boundary_data(str(data_dir))
    except Exception as exc:
        # Administrative outlines are optional for polygon simulation. A
        # missing LFS object or unsupported shapefile must not block the app.
        boundary_data = None
        data_notices.append(str(exc))
    missing_sites = [name for name in SITE_MAPPING if name not in archive_inventory]
    if missing_sites:
        data_notices.append("Missing hazard archives for " + ", ".join(missing_sites))
    data_notices.extend(hazard_data.attrs.get("source_errors", []))
    selected_data = (hazard_data if selected_site == ALL_SITES_LABEL
                     else hazard_data[hazard_data["site_name"].eq(selected_site)].copy())
    if selected_site == ALL_SITES_LABEL:
        default_inputs, dem_default = PhysicalInputs(), ""
    else:
        try:
            default_inputs, dem_default = _physical_inputs_defaults(data_dir, selected_site)
        except (ValueError, OSError, KeyError, TypeError) as exc:
            default_inputs, dem_default = PhysicalInputs(), ""
            st.sidebar.warning(f"Using assumed runoff inputs because settings could not be read: {exc}")

    settings_by_site = st.session_state.setdefault("floodsim_advanced_settings_by_site", {})
    saved_settings = settings_by_site.get(selected_site) if selected_site != ALL_SITES_LABEL else None
    if saved_settings:
        seed_inputs = PhysicalInputs(**saved_settings["inputs"])
        seed_model_mode = saved_settings.get("model_mode", MODEL_MODES[1])
        if seed_model_mode == "Terrain inundation (screening)":
            seed_model_mode = "Terrain inundation (D8 comparison)"
            saved_settings["model_mode"] = seed_model_mode
        elif seed_model_mode not in MODEL_MODES:
            seed_model_mode = MODEL_MODES[1]
            saved_settings["model_mode"] = seed_model_mode
        seed_dem_path = saved_settings.get("dem_path", dem_default)
        seed_observed_path = saved_settings.get("observed_path", "")
        seed_routing = float(saved_settings.get("routing_time_h", 1.))
        seed_resolution = float(saved_settings.get("resolution_m", 120.))
        seed_manning = float(saved_settings.get("manning_n", .06))
        seed_spatial_roughness = bool(saved_settings.get("spatial_manning_roughness", True))
        seed_recession = float(saved_settings.get("recession_h", 6.))
        seed_snapshot_interval_h = float(saved_settings.get("snapshot_interval_h", .25))
    else:
        seed_inputs = default_inputs
        seed_model_mode = _preferred_model_mode(dem_default)
        seed_dem_path, seed_observed_path = dem_default, ""
        seed_routing, seed_manning, seed_recession = 1., .06, 6.
        seed_resolution = _default_dem_resolution(dem_default)
        seed_spatial_roughness = True
        seed_snapshot_interval_h = .25

    settings_prefix = f"advanced::{site_key(selected_site)}::"
    mode_widget_key = settings_prefix + "model_mode"
    if mode_widget_key in st.session_state and st.session_state[mode_widget_key] not in MODEL_MODES:
        st.session_state[mode_widget_key] = seed_model_mode
    upload_nonce_key = f"{settings_prefix}upload_nonce"
    upload_nonce = int(st.session_state.get(upload_nonce_key, 0))
    submitted_settings = False
    form_upload_target = ""
    uploaded_raster = None
    settings_applied_this_run = False
    previous_settings_for_apply = None
    committed_upload_path = None
    form_inputs = seed_inputs
    form_dem_path, form_observed_path = seed_dem_path, seed_observed_path
    form_routing, form_resolution = seed_routing, seed_resolution
    form_manning, form_recession = seed_manning, seed_recession
    form_spatial_roughness = seed_spatial_roughness
    form_snapshot_interval_h = seed_snapshot_interval_h
    with st.sidebar.expander("Advanced model settings"):
        requested_mode = st.selectbox(
            "Simulation method", MODEL_MODES,
            index=MODEL_MODES.index(seed_model_mode),
            key=settings_prefix + "model_mode",
        )
        if requested_mode != seed_model_mode:
            st.caption("Method change is pending. Click Apply settings to validate and run it.")
        with st.form(f"advanced_model_settings::{site_key(selected_site)}"):
            st.caption("Changes are checked and applied together when you click Apply settings. Upload one GeoTIFF at a time.")
            if requested_mode != MODEL_MODES[0] and selected_site == ALL_SITES_LABEL:
                st.info("Choose one site to use matching soil and land-cover inputs.")
            elif requested_mode != MODEL_MODES[0]:
                (form_inputs, form_dem_path, form_observed_path,
                 form_upload_target, uploaded_raster) = _physical_inputs_controls(
                    selected_site, seed_inputs, seed_dem_path, seed_observed_path,
                    upload_nonce,
                )
            if requested_mode in MODEL_MODES[:2]:
                form_routing = st.slider(
                    "Runoff routing time (hours)", .1, 6., seed_routing, .1,
                    key=settings_prefix + "routing_time_h",
                )
            else:
                resolution_options = sorted(set([60., 90., 120., 180., 240., seed_resolution,
                                                 round(seed_resolution * 1.5 / 10) * 10.,
                                                 round(seed_resolution * 2 / 10) * 10.]))
                form_resolution = st.select_slider(
                    "Terrain cell size (m)", resolution_options,
                    value=seed_resolution, key=settings_prefix + "resolution_m",
                )
                if requested_mode == MODEL_MODES[2]:
                    form_spatial_roughness = st.checkbox(
                        "Use land-cover-based Manning roughness (uncalibrated)",
                        value=seed_spatial_roughness,
                        key=settings_prefix + "spatial_manning_roughness",
                    )
                    if form_spatial_roughness:
                        st.caption("ESA WorldCover classes set spatial roughness using the documented screening crosswalk.")
                    form_manning = st.number_input(
                        "Uniform Manning roughness (used when spatial option is off)", min_value=.01,
                        max_value=.3, value=seed_manning, step=.01,
                        key=settings_prefix + "manning_n",
                    )
                else:
                    form_spatial_roughness = False
                    form_manning = st.number_input(
                        "Manning roughness (D8 comparison)", min_value=.01,
                        max_value=.3, value=seed_manning, step=.01,
                        key=settings_prefix + "manning_n",
                    )
                form_recession = st.slider(
                    "Post-rainfall recession (hours)", 0., 24., seed_recession, .5,
                    key=settings_prefix + "recession_h",
                )
                interval_options = ["5 minutes", "10 minutes", "15 minutes", "30 minutes", "60 minutes"]
                selected_interval = st.select_slider(
                    "Depth snapshot interval", interval_options,
                    value=min(interval_options, key=lambda label: abs(
                        int(label.split()[0]) / 60. - seed_snapshot_interval_h)),
                    key=settings_prefix + "snapshot_interval",
                    help="At most 48 frames are kept; long simulations automatically use wider intervals.",
                )
                form_snapshot_interval_h = int(selected_interval.split()[0]) / 60.
            submitted_settings = st.form_submit_button("Apply settings")

    if submitted_settings:
        staged_upload = None
        try:
            if selected_site == ALL_SITES_LABEL and requested_mode != MODEL_MODES[0]:
                raise ValueError("Choose one site before applying soil or terrain settings.")
            previous_settings_for_apply = settings_by_site.get(selected_site)
            if uploaded_raster is not None:
                upload_directory = _session_upload_directory()
                suffix = Path(uploaded_raster.name).suffix.lower()
                if suffix not in {".tif", ".tiff"}:
                    raise ValueError("Spatial uploads must be GeoTIFF files (.tif or .tiff).")
                with tempfile.NamedTemporaryFile(
                    mode="wb", prefix="incoming-", suffix=suffix,
                    dir=upload_directory, delete=False,
                ) as temporary:
                    temporary.write(uploaded_raster.getbuffer())
                    staged_upload = Path(temporary.name)
                if form_upload_target == "dem_path":
                    form_dem_path = str(staged_upload)
                elif form_upload_target == "observed_path":
                    form_observed_path = str(staged_upload)
                else:
                    form_inputs = replace(
                        form_inputs, **{form_upload_target: str(staged_upload)}
                    )

            def resolve_path(value):
                if not value:
                    return ""
                path = Path(value).expanduser()
                return str(path if path.is_absolute() else data_dir / path)

            form_inputs = replace(
                form_inputs,
                **{
                    name: resolve_path(getattr(form_inputs, name))
                    for name in form_inputs.__dataclass_fields__
                    if name.endswith("_path")
                },
            )
            form_dem_path = resolve_path(form_dem_path)
            form_observed_path = resolve_path(form_observed_path)
            _validate_spatial_inputs(
                form_inputs, form_dem_path, form_observed_path,
                requested_mode, selected_data,
            )

            if staged_upload is not None:
                upload_directory = staged_upload.parent
                final_path = upload_directory / (
                    f"{site_key(selected_site)}-{form_upload_target}-"
                    f"{uuid.uuid4().hex}{staged_upload.suffix}"
                )
                staged_upload.replace(final_path)
                committed_upload_path = final_path
                if form_upload_target == "dem_path":
                    form_dem_path = str(final_path)
                elif form_upload_target == "observed_path":
                    form_observed_path = str(final_path)
                else:
                    form_inputs = replace(
                        form_inputs, **{form_upload_target: str(final_path)}
                    )

            settings_by_site[selected_site] = {
                "model_mode": requested_mode,
                "inputs": asdict(form_inputs),
                "dem_path": form_dem_path,
                "observed_path": form_observed_path,
                "routing_time_h": float(form_routing),
                "resolution_m": float(form_resolution),
                "manning_n": float(form_manning),
                "spatial_manning_roughness": bool(form_spatial_roughness),
                "recession_h": float(form_recession),
                "snapshot_interval_h": float(form_snapshot_interval_h),
            }
            st.session_state["floodsim_advanced_settings_by_site"] = settings_by_site
            settings_applied_this_run = True
            st.session_state[upload_nonce_key] = upload_nonce + 1
            if staged_upload is not None:
                upload_directory = staged_upload.parent
                referenced = set()
                for config in settings_by_site.values():
                    referenced.update(
                        str(Path(value).resolve())
                        for value in [
                            *config["inputs"].values(),
                            config.get("dem_path", ""),
                            config.get("observed_path", ""),
                        ]
                        if isinstance(value, str) and value
                    )
                for old_upload in upload_directory.glob("*.*"):
                    if str(old_upload.resolve()) not in referenced:
                        try:
                            old_upload.unlink(missing_ok=True)
                        except OSError:
                            pass
        except (ValueError, OSError, TypeError, rasterio.errors.RasterioError) as exc:
            if staged_upload is not None:
                staged_upload.unlink(missing_ok=True)
            if settings_applied_this_run:
                if previous_settings_for_apply is None:
                    settings_by_site.pop(selected_site, None)
                else:
                    settings_by_site[selected_site] = previous_settings_for_apply
                st.session_state["floodsim_advanced_settings_by_site"] = settings_by_site
                settings_applied_this_run = False
            if committed_upload_path is not None:
                committed_upload_path.unlink(missing_ok=True)
            st.sidebar.error(f"Settings were not applied: {exc}")

    saved_settings = settings_by_site.get(selected_site) if selected_site != ALL_SITES_LABEL else None
    if saved_settings:
        model_mode = saved_settings["model_mode"]
        inputs = PhysicalInputs(**saved_settings["inputs"])
        dem_path = saved_settings.get("dem_path", "")
        observed_path = saved_settings.get("observed_path", "")
        routing_time_h = float(saved_settings.get("routing_time_h", 1.))
        resolution_m = float(saved_settings.get("resolution_m", 120.))
        manning_n = float(saved_settings.get("manning_n", .06))
        spatial_manning_roughness = bool(saved_settings.get("spatial_manning_roughness", True))
        recession_h = float(saved_settings.get("recession_h", 6.))
        snapshot_interval_h = float(saved_settings.get("snapshot_interval_h", .25))
    else:
        model_mode = seed_model_mode
        inputs = seed_inputs
        dem_path, observed_path = seed_dem_path, seed_observed_path
        routing_time_h, resolution_m = seed_routing, seed_resolution
        manning_n, recession_h = seed_manning, seed_recession
        spatial_manning_roughness = seed_spatial_roughness
        snapshot_interval_h = seed_snapshot_interval_h
    if view_choice == "Reference-based polygons" and model_mode in TERRAIN_MODEL_MODES:
        model_mode = MODEL_MODES[1]
    elif view_choice == "Terrain simulation" and model_mode not in TERRAIN_MODEL_MODES:
        if selected_site == ALL_SITES_LABEL:
            st.info("Choose a single site to run the terrain simulation.")
            st.stop()
        if not _usable_local_file(dem_path):
            st.info("Add a DEM in Advanced model settings to run the terrain simulation.")
            st.stop()
        model_mode = MODEL_MODES[2]
    try:
        if model_mode in TERRAIN_MODEL_MODES:
            if selected_site == ALL_SITES_LABEL:
                st.info("Choose one coverage area for terrain inundation and a DEM covering its catchment.")
                st.stop()
            boundaries = _selected_boundary_data(selected_data, boundary_data)
            if boundaries.empty:
                # Keep terrain work clipped to the selected hazard footprint
                # when the optional administrative shapefile is unavailable.
                boundaries = gpd.GeoDataFrame(
                    {"site_name": [selected_site], "boundary_name": [selected_site]},
                    geometry=[unary_union(selected_data.geometry.tolist())],
                    crs=selected_data.crs,
                )
                st.warning(
                    "Municipal boundaries are unavailable; terrain output is clipped to the mapped hazard polygons."
                )
            terrain = _terrain_event_cached(dem_path, resolution_m, inputs, _input_file_key(inputs, dem_path),
                                            event, prior_rain_mm, manning_n, recession_h,
                                            routing_method=("diffusion_wave" if model_mode == MODEL_MODES[2] else "d8"),
                                            snapshot_interval_h=snapshot_interval_h,
                                            use_spatial_roughness=spatial_manning_roughness)
            selected_simulated = terrain_to_polygons(terrain, boundaries, selected_data, selected_site)
            selected_simulated["flood_exposure_class"] = selected_simulated["sim_depth_m"].apply(depth_to_flood_class)
            selected_simulated["affected_population"] = 0.  # Raster exposure is authoritative.
        elif model_mode == "Soil and routed runoff (empirical depth)":
            runoff_data = _runoff_inputs_cached(_population_data_cache_key(selected_data), inputs,
                                                _input_file_key(inputs), resolution_m, selected_data)
            selected_simulated = simulate_flood(runoff_data, rain_mm, duration_h, prior_rain_mm,
                                                rainfall_event=event, routing_time_h=routing_time_h, use_routed_depth=True)
        else:
            selected_simulated = simulate_flood(selected_data, rain_mm, duration_h, prior_rain_mm,
                                                rainfall_event=event, routing_time_h=routing_time_h)
    except (ValueError, OSError, rasterio.errors.RasterioError) as exc:
        if settings_applied_this_run:
            if previous_settings_for_apply is None:
                settings_by_site.pop(selected_site, None)
            else:
                settings_by_site[selected_site] = previous_settings_for_apply
            st.session_state["floodsim_advanced_settings_by_site"] = settings_by_site
            if committed_upload_path is not None:
                committed_upload_path.unlink(missing_ok=True)
            st.sidebar.error("The selected model rejected these inputs. The previous applied settings were restored.")
        st.error(f"Unable to run the selected model: {exc}")
        st.stop()
    if settings_applied_this_run:
        st.sidebar.success("Settings applied; the selected model completed with the validated inputs.")
    if model_mode == MODEL_MODES[1]:
        method_caption = "Screening model · Depths scaled from the reference hazard map"
        if selected_site == "Metro Manila" and _is_git_lfs_pointer(data_dir / "qc_dem_srtm.tif"):
            data_notices.append("Restore the Metro Manila elevation raster or upload a DEM in Advanced model settings to enable terrain inundation.")
    elif model_mode == MODEL_MODES[0]:
        method_caption = "Baseline model · Runoff and depth estimated from hazard tiers"
    else:
        method_caption = f"{model_mode} · Inundation from direct rainfall"
        if Path(dem_path).name == "qc_dem_srtm.tif":
            data_notices.append("The supplied elevation raster covers only part of Metro Manila, including Quezon City.")
        elif Path(dem_path).name == "dem.tif":
            data_notices.append(f"Elevation uses Mapzen Terrain Tiles, resampled to {resolution_m:.0f} m and clipped to the site boundary. External upstream inflows are excluded.")

    terrain_result = selected_simulated.attrs.get("terrain_result")
    population_boundaries = _selected_boundary_data(selected_data, boundary_data)
    playback_interval_s = 5.
    playback_duration_s = 15. * 60.
    timeline_key = None
    if terrain_result is not None and terrain_result.depth_frames_m is not None:
        timeline_key = hashlib.sha1(repr((
            selected_site, event, prior_rain_mm, model_mode, resolution_m,
            _input_file_key(inputs, dem_path), manning_n, spatial_manning_roughness,
            snapshot_interval_h, recession_h,
        )).encode("utf-8")).hexdigest()[:12]

    def stop_playback():
        st.session_state.pop("terrain_playback", None)

    playing = timeline_key is not None and st.session_state.get("terrain_playback") == timeline_key
    if not playing:
        stop_playback()

    @st.fragment(run_every=playback_interval_s if playing else None)
    @with_rasterio_runtime
    def render_results():
        if playing and st.session_state.get("terrain_playback") != timeline_key:
            st.rerun()
        notices = data_notices.copy()
        with st.container(key="map_workspace", gap="small"):
            map_column, results_column = st.columns((3.2, 1.15), gap="medium")
            map_panel = map_column.container(border=True, key="map_panel", gap="small")
            results_panel = results_column.container(border=True, key="result_summary", gap="small")
        map_panel.subheader("Flood map", anchor=False)
        map_toolbar = map_panel.container(key="map_toolbar", gap="xsmall")

        model_result = selected_simulated
        display_simulated = selected_simulated
        terrain_display_depth = None
        depth_display_label = "Maximum depth"
        selected_time_h = None
        if terrain_result is not None and terrain_result.depth_frames_m is not None:
            depth_product = map_panel.radio(
                "Terrain depth product",
                ["Maximum during event", "At a selected time"],
                horizontal=True,
                key="terrain_depth_product",
                help="Maximum depth can occur at different times in different cells.",
                on_change=stop_playback,
            )
            if depth_product == "At a selected time":
                frame_labels = [
                    f"{int(round(value * 3600)) // 3600:02d}:"
                    f"{(int(round(value * 3600)) % 3600) // 60:02d}:"
                    f"{int(round(value * 3600)) % 60:02d}"
                    for value in terrain_result.frame_times_h
                ]
                if len(set(frame_labels)) < len(frame_labels):
                    frame_labels = [f"{label} (frame {index})" for index, label in enumerate(frame_labels, start=1)]
                time_key = f"terrain_time::{timeline_key}"
                now = time.monotonic()
                if playing:
                    start_time = st.session_state["terrain_playback_started_at"]
                    start_model_h = st.session_state["terrain_playback_start_h"]
                    total_model_h = terrain_result.frame_times_h[-1] - terrain_result.frame_times_h[0]
                    elapsed_model_h = start_model_h + max(0., now - start_time) * total_model_h / playback_duration_s
                    next_index = min(
                        int(np.searchsorted(terrain_result.frame_times_h, elapsed_model_h, side="right") - 1),
                        len(frame_labels) - 1,
                    )
                    st.session_state[time_key] = frame_labels[max(0, next_index)]
                    if next_index == len(frame_labels) - 1:
                        stop_playback()
                        st.rerun()
                with map_panel:
                    play_column, timeline_column = st.columns((1, 5), gap="small", vertical_alignment="bottom")
                    if play_column.button("Pause" if playing else "Play", key="terrain_play",
                                          icon=":material/pause:" if playing else ":material/play_arrow:"):
                        if playing:
                            stop_playback()
                        else:
                            st.session_state["terrain_playback"] = timeline_key
                            if st.session_state[time_key] == frame_labels[-1]:
                                st.session_state[time_key] = frame_labels[0]
                            st.session_state["terrain_playback_started_at"] = now
                            st.session_state["terrain_playback_start_h"] = terrain_result.frame_times_h[
                                frame_labels.index(st.session_state[time_key])
                            ]
                            layer_key = f"map_layer_{int(population_raster_path is not None and not population_boundaries.empty)}_1"
                            if st.session_state.get(layer_key) not in ("Flood depth", "Affected population"):
                                st.session_state[layer_key] = "Flood depth"
                        st.rerun()
                    st.session_state.setdefault(time_key, frame_labels[-1])
                    selected_time_label = timeline_column.select_slider(
                        "Simulation time (elapsed)", frame_labels, key=time_key, on_change=stop_playback,
                    )
                    st.caption("Playback covers the full simulation, including runoff recession, in approximately 15 minutes.")
                frame_index = frame_labels.index(selected_time_label)
                selected_time_h = terrain_result.frame_times_h[frame_index]
                terrain_display_depth = terrain_result.depth_frames_m[frame_index]
                depth_display_label = "Depth at selected time"
            else:
                terrain_display_depth = terrain_result.max_depth_m
            if selected_time_h is not None:
                display_simulated = gpd.GeoDataFrame(selected_simulated, crs=selected_simulated.crs)
                display_simulated.attrs = {"terrain_result": terrain_result, "terrain_frame_index": frame_index}
                report = terrain_result.report_mask
                if report is None:
                    report = terrain_result.valid
                display_simulated["sim_depth_m"] = np.asarray(terrain_display_depth)[report]
                display_simulated["flood_exposure_class"] = display_simulated["sim_depth_m"].apply(depth_to_flood_class)
        population_available = population_raster_path is not None and not population_boundaries.empty
        population_help = f"Estimated residents at modeled depths of {EXPOSURE_DEPTH_THRESHOLD_M:.2f} m or more."
        flood_summary = None
        if population_available:
            try:
                flood_summary = population_impact_summary(
                    display_simulated, population_raster_path, population_boundaries
                )
            except (OSError, ValueError, rasterio.errors.RasterioError) as exc:
                population_available = False
                notices.append(f"The population GeoTIFF could not be read. {exc}")

        affected_population = None
        if flood_summary is not None and not flood_summary.empty:
            affected_population = float(flood_summary["people_affected"].sum())
            covered_sites = set(flood_summary["site_name"])
            uncovered_sites = sorted(set(selected_data["site_name"]) - covered_sites)
            if uncovered_sites:
                notices.append("Population coverage is missing for " + ", ".join(uncovered_sites) + ".")
                population_help += " The total covers the sites with population data."
        elif population_available:
            population_help = "The population raster does not overlap the selected site."
            population_available = False
        else:
            population_help = "Population estimates require a readable population raster and site boundary. See Data sources and coverage."
        outside_population = (
            float(flood_summary.loc[
                flood_summary["flood_depth_band"].eq(UNMODELED_EXPOSURE_LABEL), "people_in_band"
            ].sum())
            if flood_summary is not None else 0.
        )
        area_sqkm = flooded_area_sqkm(display_simulated)
        maximum_depth = float(display_simulated["sim_depth_m"].max())
        if terrain_result is not None:
            generated_volume = terrain_result.diagnostics["generated_runoff_m3"]
            rainfall_volume = terrain_result.diagnostics["rainfall_volume_m3"]
        else:
            generated_volume = float(model_result["runoff_volume_m3"].sum())
            rainfall_volume = model_result.attrs["rainfall_volume_m3"]
        runoff_share = generated_volume / rainfall_volume if rainfall_volume > 0 else 0.
        with results_panel:
            st.subheader("Scenario results", anchor=False)
            with st.container(key="result_metrics", gap="xxsmall"):
                st.metric("Flooded area", f"{area_sqkm:,.2f} km²",
                          help=f"Area at modeled depths of {DISPLAY_DEPTH_THRESHOLD_M:.2f} m or more.")
                st.metric(depth_display_label, f"{maximum_depth:.2f} m")
                st.metric("People exposed", f"{affected_population:,.0f}" if affected_population is not None else "—",
                          help=population_help)
                st.metric("Rainfall to runoff", f"{runoff_share:.1%}",
                          help=f"{generated_volume:,.0f} m³ of generated runoff before routing and drainage.")
            if affected_population is None:
                st.caption(population_help)
            elif outside_population > 0.:
                st.caption(f"Exposure is unknown for {outside_population:,.0f} people outside elevation coverage.")
            if terrain_result is not None:
                st.caption(f"Terrain grid {resolution_m:.0f} m. The model covers the elevation raster domain.")
                st.caption("Uncalibrated screening results. Flood depths require validation against observed events.")
            with st.container(key="model_note", gap="xxsmall"):
                st.markdown("**Depth method**")
                st.caption(method_caption)

        with map_toolbar:
            map_layer_options = ["Flood depth", REFERENCE_HAZARD_LAYER]
            if terrain_result is not None and terrain_result.duration_above_threshold_h is not None:
                map_layer_options.insert(1, "Flood duration ≥0.10 m")
            if population_available:
                map_layer_options[1:1] = ["Affected population", "Population density"]
            map_options, scale_options = st.columns((1.35, 1), gap="xsmall")
            map_layer = map_options.selectbox(
                "Map layer", map_layer_options,
                key=f"map_layer_{int(population_available)}_{int(terrain_result is not None)}",
                on_change=stop_playback,
            )
            color_scale_max = STANDARD_DEPTH_SCALE_M
            if map_layer == "Flood depth":
                scale_mode = scale_options.selectbox(
                    "Depth scale", ["Standard (0–2.5 m)", "Fit to scenario"],
                    key="depth_color_scale",
                    help="Fit to scenario uses the event maximum at every time step so colors stay comparable.",
                )
                if scale_mode == "Fit to scenario":
                    event_peak_depth = maximum_depth
                    if selected_time_h is not None:
                        report = terrain_result.report_mask
                        peak_depth = terrain_result.max_depth_m[report if report is not None else terrain_result.valid]
                        event_peak_depth = float(np.nanmax(peak_depth))
                    color_scale_max = max(event_peak_depth, DISPLAY_DEPTH_THRESHOLD_M)

        with map_panel:
            layer_caption = ""
            depth_layer = None
            if map_layer == "Population density":
                map_object = build_population_density_map(selected_data, population_raster_path, population_boundaries)
                layer_caption = "Estimated population density within the site boundary."
            elif map_layer == "Affected population":
                map_object = build_population_map(selected_data, population_raster_path,
                                                  population_mode="Affected population by flood",
                                                  boundary_data=population_boundaries, simulated_data=display_simulated)
                layer_caption = f"Estimated residents at modeled depths ≥{EXPOSURE_DEPTH_THRESHOLD_M:.2f} m."
            elif map_layer == REFERENCE_HAZARD_LAYER:
                map_object = build_hazard_reference_map(selected_data, boundary_data)
                layer_caption = "Published hazard classes for the selected area."
            elif map_layer == "Flood duration ≥0.10 m" and terrain_result is not None:
                duration_depth = terrain_result.duration_above_threshold_h[0.1]
                valid_duration = duration_depth[np.isfinite(duration_depth)]
                duration_max = float(valid_duration.max()) if valid_duration.size else 1. / 60.
                map_object = build_terrain_flood_map(
                    display_simulated, selected_data, "Continuous depth spectrum",
                    boundary_data, max(duration_max, 1. / 60.), depth_m=duration_depth,
                    depth_label="Duration at depth ≥0.10 m", display_unit="h",
                    display_threshold_m=1. / 60.,
                    legend_title="Flood duration at depth ≥0.10 m",
                )
                layer_caption = "Time above 0.10 m over the event and recession."
            elif terrain_result is not None:
                map_object = build_terrain_flood_map(
                    display_simulated, selected_data, "Continuous depth spectrum",
                    boundary_data, color_scale_max, depth_m=terrain_display_depth,
                    depth_label=depth_display_label, dynamic_overlay=selected_time_h is not None,
                )
                if selected_time_h is not None:
                    map_object, depth_layer = map_object
                    phase = "Rainfall" if selected_time_h < duration_h - 1e-6 else "After rainfall"
                    layer_caption = f"{phase} · {selected_time_label} elapsed. Point to a cell for its depth or click to pin it."
                else:
                    layer_caption = "Event maximum for each cell. Point to a cell for its depth or click to pin it."
            else:
                active = display_simulated[display_simulated["sim_depth_m"] >= DISPLAY_DEPTH_THRESHOLD_M]
                map_object = build_flood_map(
                    selected_simulated, active, "Continuous depth spectrum",
                    boundary_data, color_scale_max,
                )
            st_folium(map_object, width="100%", height=490, returned_objects=[],
                      feature_group_to_add=depth_layer, key=f"scenario_map::{selected_site}")
            if maximum_depth < DISPLAY_DEPTH_THRESHOLD_M and map_layer == "Flood depth":
                layer_caption += f" No modeled flooding reaches {DISPLAY_DEPTH_THRESHOLD_M:.2f} m."
            if layer_caption:
                st.caption(layer_caption)
        st.subheader("Scenario analysis", anchor=False)
        analysis = st.expander("Rainfall and runoff analysis", key="storm_analysis", on_change="rerun")
        if analysis.open:
            with analysis:
                _render_rainfall_runoff_analysis(model_result, event)
        population_details = st.expander("Population and site details", key="population_details", on_change="rerun")
        if population_details.open:
            with population_details:
                if population_available:
                    risk_summary = population_risk_summary(selected_data, population_raster_path, population_boundaries)
                    site_summary = _site_summary(display_simulated, risk_summary, flood_summary).rename(columns={
                        "site_name": "Site", "polygons": "Model features", "max_depth_m": "Maximum depth (m)",
                        "mapped_area_sqkm": "Mapped area (km²)", "flooded_area_sqkm": "Flooded area (km²)",
                        "mapped_population": "Estimated population", "affected_population": "People exposed",
                    })
                    st.dataframe(site_summary.round(2), hide_index=True, width="stretch")
                    bands = flood_summary.groupby("flood_depth_band", sort=False)[["people_in_band", "people_affected"]].sum().reindex(FLOOD_EXPOSURE_ORDER, fill_value=0.)
                    bands = bands.rename_axis("Modeled depth").rename(columns={
                        "people_in_band": "Estimated population", "people_affected": "People exposed",
                    })
                    st.dataframe(bands.round(), width="stretch")
                    st.caption("Exposure is unknown outside model coverage.")
                    risk = risk_summary.groupby("risk_class", sort=False)["people"].sum().reindex(POPULATION_RISK_ORDER, fill_value=0.)
                    risk = risk.rename(index={"No risk": "Outside mapped hazard areas"})
                    risk = risk.rename_axis("Reference hazard class").rename("Estimated population")
                    st.dataframe(risk.reset_index().round(), hide_index=True, width="stretch")
                else:
                    st.info("Population details require a readable population GeoTIFF and municipal boundaries.")
                    summary = _site_summary(display_simulated).drop(
                        columns=["mapped_population", "affected_population"], errors="ignore"
                    )
                    st.dataframe(summary.round(2), hide_index=True, width="stretch")
        with st.expander("Compare rainfall scenarios", expanded=False):
            st.caption(
                "Optional extra runs compare the same site, soil, duration, and rainfall timing at several totals. "
                "They run only after you submit this form."
            )
            with st.form(f"rainfall_scenario_comparison::{site_key(selected_site)}"):
                comparison_totals = st.multiselect(
                    "Rainfall totals (mm)", [0, 50, 100, 150, 200, 300, 400, 500],
                    default=[50, 100, 150, 200],
                    key=f"rainfall_scenario_totals::{site_key(selected_site)}",
                )
                run_comparison = st.form_submit_button("Run scenario comparison")
            if run_comparison:
                rows = []
                for total_mm in comparison_totals:
                    comparison_event = _comparison_rainfall_event(total_mm, event, pattern)
                    if model_mode in TERRAIN_MODEL_MODES:
                        scenario_terrain = _terrain_event_cached(
                            dem_path, resolution_m, inputs,
                            _input_file_key(inputs, dem_path), comparison_event,
                            prior_rain_mm, manning_n, recession_h,
                            routing_method=("diffusion_wave" if model_mode == MODEL_MODES[2] else "d8"),
                            snapshot_interval_h=snapshot_interval_h,
                            use_spatial_roughness=spatial_manning_roughness,
                        )
                        projected_boundaries = boundaries.to_crs(scenario_terrain.grid.crs)
                        report_mask = scenario_terrain.valid & geometry_mask(
                            [mapping(geometry) for geometry in projected_boundaries.geometry],
                            out_shape=scenario_terrain.grid.shape,
                            transform=scenario_terrain.grid.transform,
                            invert=True,
                            all_touched=False,
                        )
                        scenario_terrain.report_mask = report_mask
                        scenario_depths = scenario_terrain.max_depth_m[report_mask]
                        scenario_areas = np.full(
                            scenario_depths.shape, scenario_terrain.grid.cell_area_m2 / 1e6
                        )
                        scenario_stats = _depth_summary_values(scenario_depths, scenario_areas)
                        duration_grid = (scenario_terrain.duration_above_threshold_h or {}).get(0.1)
                        duration_values = (duration_grid[report_mask]
                                           if duration_grid is not None else np.asarray([], dtype=float))
                        wet_durations = np.asarray(duration_values, dtype=float)
                        wet_durations = wet_durations[np.isfinite(wet_durations) & (wet_durations > 0.)]
                        scenario_data = selected_data.iloc[:1][["site_name", "geometry"]].copy()
                        scenario_data["sim_depth_m"] = 0.
                        scenario_data.attrs["terrain_result"] = scenario_terrain
                    else:
                        scenario_data = simulate_flood(
                            runoff_data if model_mode == MODEL_MODES[1] else selected_data,
                            total_mm, comparison_event.duration_h,
                            prior_rain_mm, rainfall_event=comparison_event,
                            routing_time_h=routing_time_h,
                            use_routed_depth=(model_mode == MODEL_MODES[1]),
                        )
                        scenario_stats = _depth_summary_values(
                            scenario_data["sim_depth_m"].to_numpy(),
                            scenario_data["area_sqkm"].to_numpy(),
                        )
                        wet_durations = np.asarray([], dtype=float)
                    people_affected = np.nan
                    if population_available:
                        scenario_exposure = population_impact_summary(
                            scenario_data, population_raster_path, boundary_data
                        )
                        people_affected = float(scenario_exposure["people_affected"].sum())
                    rows.append({
                        "rainfall_mm": float(total_mm),
                        "flooded_area_sqkm": scenario_stats["flooded_area_sqkm"],
                        "maximum_depth_m": scenario_stats["maximum_depth_m"],
                        "p90_depth_m": scenario_stats["p90_depth_m"],
                        "p95_depth_m": scenario_stats["p95_depth_m"],
                        "median_duration_above_0_1m_h": (
                            float(np.median(wet_durations)) if wet_durations.size else np.nan
                        ),
                        "affected_population": people_affected,
                    })
                if rows:
                    comparison = pd.DataFrame(rows).rename(columns={
                        "rainfall_mm": "Rainfall (mm)",
                        "flooded_area_sqkm": "Area ≥0.05 m (km²)",
                        "maximum_depth_m": "Maximum depth (m)",
                        "p90_depth_m": "90th percentile ≥0.10 m",
                        "p95_depth_m": "95th percentile ≥0.10 m",
                        "median_duration_above_0_1m_h": "Median duration ≥0.10 m (h)",
                        "affected_population": "Affected population",
                    })
                    if not population_available:
                        comparison = comparison.drop(columns="Affected population")
                    st.dataframe(comparison.round(2), hide_index=True, width="stretch")
                    st.caption("Comparison totals are illustrative rainfall scenarios, not return-period forecasts. Depth percentiles use cells at or above 0.10 m.")
                else:
                    st.info("Select at least one rainfall total to compare.")
        if terrain_result is not None:
            severity = st.expander("Flood severity and persistence", key="severity_details", on_change="rerun")
            if severity.open:
                with severity:
                    depth_stats = _depth_summary_values(
                        display_simulated["sim_depth_m"].to_numpy(),
                        display_simulated["area_sqkm"].to_numpy(),
                    )
                    duration_grid = (terrain_result.duration_above_threshold_h or {}).get(0.1)
                    arrival_grid = terrain_result.time_to_0_1m_h
                    duration_values = (duration_grid[terrain_result.report_mask]
                                       if duration_grid is not None and terrain_result.report_mask is not None
                                       else np.asarray([], dtype=float))
                    arrival_values = (arrival_grid[terrain_result.report_mask]
                                      if arrival_grid is not None and terrain_result.report_mask is not None
                                      else np.asarray([], dtype=float))
                    duration_values = np.asarray(duration_values, dtype=float)
                    arrival_values = np.asarray(arrival_values, dtype=float)
                    wet_durations = duration_values[np.isfinite(duration_values) & (duration_values > 0.)]
                    wet_arrivals = arrival_values[np.isfinite(arrival_values)]
                    severity_columns = st.columns(4)
                    severity_columns[0].metric(
                        "90th percentile depth", f"{depth_stats['p90_depth_m']:.2f} m"
                        if np.isfinite(depth_stats["p90_depth_m"]) else "—",
                        help="Calculated across cells at or above 0.10 m in the displayed depth product.",
                    )
                    severity_columns[1].metric(
                        "95th percentile depth", f"{depth_stats['p95_depth_m']:.2f} m"
                        if np.isfinite(depth_stats["p95_depth_m"]) else "—",
                        help="A robust regional summary that is less sensitive to one anomalously deep cell.",
                    )
                    severity_columns[2].metric(
                        "Median duration ≥0.10 m", f"{np.median(wet_durations):.2f} h"
                        if wet_durations.size else "—",
                        help="Computed at solver time steps over the full event and recession.",
                    )
                    severity_columns[3].metric(
                        "Median time to 0.10 m", f"{np.median(wet_arrivals):.2f} h"
                        if wet_arrivals.size else "—",
                        help="Elapsed time until a cell first reaches 0.10 m.",
                    )
                    severity_table = _severity_area_summary(
                        display_simulated["sim_depth_m"].to_numpy(),
                        display_simulated["area_sqkm"].to_numpy(),
                    )
                    st.dataframe(severity_table.round(3), hide_index=True, width="stretch")
                    st.caption("Severity bands are illustrative screening categories, not official damage or safety thresholds. Duration and arrival use the full simulation, including recession.")
        st.subheader("Model and data", anchor=False)
        metadata = (model_result.attrs["terrain_result"].diagnostics["runoff_inputs"] if "terrain_result" in model_result.attrs
                    else model_result.attrs.get("runoff_inputs", {}))
        if metadata.get("runoff_grid_resolution_m", 0.) > metadata.get("requested_runoff_grid_resolution_m", 0.) * 1.001:
            notices.append(f"Runoff inputs summarized at {metadata['runoff_grid_resolution_m']:.0f} m for this site.")
        if metadata and (metadata.get("soil_assumed_pct", 0.) or metadata.get("land_cover_assumed_pct", 0.)):
            notices.append(
                f"Soil data are missing in {metadata.get('soil_assumed_pct', 0.):.0f}% of model cells "
                f"and land cover in {metadata.get('land_cover_assumed_pct', 0.):.0f}%. "
                f"Missing cells use soil group {inputs.assumed_hsg} and "
                f"{LAND_COVER_LABELS[inputs.assumed_land_cover].lower()} where needed."
            )
        source_metadata = _downloaded_input_sources(inputs, data_dir, selected_site) if model_mode != "Corrected empirical baseline" else {}
        with st.expander("Data sources and coverage"):
            if population_available:
                st.write("Population uses the 2026 gridded estimate and the selected municipal boundaries.")
            for source in source_metadata.values():
                st.markdown(f"[{source['title']}]({source['documentation']}) · {source['native_resolution']}")
            for notice in notices:
                st.write(notice)
        diagnostics = st.expander("Model comparison and validation", key="model_diagnostics", on_change="rerun")
        if diagnostics.open:
            with diagnostics:
                baseline = (model_result if model_mode == "Corrected empirical baseline" else
                            simulate_flood(selected_data, rain_mm, duration_h, prior_rain_mm,
                                           rainfall_event=event, routing_time_h=routing_time_h))
                _render_model_evaluation(model_result, baseline, population_raster_path if population_available else None,
                                         population_boundaries, observed_path)
        with st.expander("Model assumptions"):
            st.write(f"Selected method · {model_mode}")
            if model_mode in TERRAIN_MODEL_MODES:
                if model_mode == MODEL_MODES[2]:
                    st.write("The 2D method routes water between DEM cells using Manning’s equation and water-surface gradients. Enclosed gaps in the DEM act as closed boundaries. Water can drain across the outer edge of the modeled terrain. Results depend on assumed roughness and omit river stages, tides, backwater, sewer networks, and inflow beyond the DEM.")
                else:
                    st.write("D8 routes water downslope to one neighboring cell at a time after filling local depression storage. It omits river stages, tides, backwater, sewer networks, and inflow from outside the DEM.")
                st.write("Both terrain options are rainfall-driven screening estimates. Use the DEM conditioning diagnostic to inspect unusually deep priority-flood pits, and validate against independent event observations before interpreting the depths as forecasts.")
            elif model_mode == "Soil and routed runoff (empirical depth)":
                st.write("The routed soil model averages the unpaved CN and paved share within each mapped polygon. A linear reservoir routes the resulting runoff. Estimated depths scale the reference hazard tiers.")
            else:
                st.write("The preserved baseline uses the original hazard-based CN values and depth relationship. Its depth depends on total rainfall and duration; timing changes only its runoff hydrograph.")
            if model_mode != MODEL_MODES[0]:
                st.write("Pavement uses a fixed CN of 98. The five-day moisture adjustment applies to the unpaved fraction. The two runoff depths are weighted by area. Drainage connectivity and local soil wetness are unmeasured.")
            st.write("Missing input cells use the assumptions configured in the sidebar. Independent observations from the same storm are needed to measure accuracy.")

    render_results()


if __name__ == "__main__":
    run_app()
