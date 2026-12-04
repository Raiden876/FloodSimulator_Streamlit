"""Terrain-informed runoff screening with explicit storage and a water balance.

The module offers conservative D8 and simplified 2D diffusion-wave-style
routing. Neither is a calibrated hydraulic solver. Both use open boundaries
and omit river stage, tides, backwater, and engineered sewer networks.
"""

from collections import deque
from dataclasses import dataclass
import heapq
from itertools import chain, repeat
import math
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from affine import Affine
from rasterio.enums import Resampling
from rasterio.features import geometry_mask, rasterize
from rasterio.io import MemoryFile
from rasterio.transform import from_origin
from rasterio.warp import calculate_default_transform, reproject
from shapely import box
from shapely.geometry import mapping

from geo_runtime import with_rasterio_runtime

from flood_model import (CN_BY_LAND_COVER, PAVED_CURVE_NUMBER, RainfallEvent, adjust_cn_amc,
                         hsg_from_properties, iter_incremental_runoff_mm, normalize_hsg,
                         runoff_surface_parameters)

MODEL_CRS = "EPSG:32651"
LAND_COVER_MANNING_N = {
    # Screening crosswalk values only; local roughness measurements are absent.
    10: .10, 20: .08, 30: .035, 40: .04, 50: .08,
    60: .025, 70: .02, 80: .03, 90: .10, 95: .10, 100: .05,
}
MAX_SAVED_DEPTH_FRAMES = 48
DEPTH_DURATION_THRESHOLDS_M = (0.10,)
GIT_LFS_POINTER_HEADER = b"version https://git-lfs.github.com/spec/v1"


@dataclass(frozen=True)
class RasterGrid:
    shape: tuple
    transform: object
    crs: object = MODEL_CRS

    @property
    def cell_area_m2(self):
        return abs(self.transform.a * self.transform.e - self.transform.b * self.transform.d)


@dataclass(frozen=True)
class PhysicalInputs:
    land_cover_path: str = ""
    hsg_path: str = ""
    ksat_0_50_path: str = ""
    ksat_0_100_path: str = ""
    restrictive_depth_path: str = ""
    water_table_depth_path: str = ""
    impervious_fraction_path: str = ""
    drainage_capacity_path: str = ""
    assumed_hsg: str = "D"
    assumed_land_cover: int = 50
    built_up_fraction: float = 0.65
    assumed_drainage_mm_h: float = 0.0
    dual_hsg_drained: bool = False


def is_git_lfs_pointer(path):
    """Identify an unresolved Git LFS pointer without reading the raster body."""
    try:
        with Path(path).open("rb") as source:
            return source.read(128).startswith(GIT_LFS_POINTER_HEADER)
    except OSError:
        return False


def grid_for_geometries(geometries, resolution_m=120.0, max_cells=150_000):
    if not np.isfinite(resolution_m) or resolution_m <= 0:
        raise ValueError("resolution_m must be finite and greater than zero")
    bounds = geometries.to_crs(MODEL_CRS).total_bounds
    if not np.all(np.isfinite(bounds)):
        raise ValueError("Study area has no usable bounds")
    left, bottom, right, top = bounds
    width = max(1, int(np.ceil((right - left) / resolution_m)))
    height = max(1, int(np.ceil((top - bottom) / resolution_m)))
    if width * height > max_cells:
        raise ValueError("Study grid exceeds 150,000 cells; choose a smaller site or coarser resolution")
    return RasterGrid((height, width), from_origin(left, top, resolution_m, resolution_m))


def runoff_grid_for_geometries(geometries, resolution_m=120.0, max_cells=150_000):
    """Build a bounded grid for polygon-level CN summaries.

    Large provincial areas need a coarser composite grid than local terrain
    routing. Increase the requested resolution only as much as needed to keep
    the raster analysis within its memory budget, and return that resolution.
    """
    if not np.isfinite(resolution_m) or resolution_m <= 0:
        raise ValueError("resolution_m must be finite and greater than zero")
    if int(max_cells) < 1:
        raise ValueError("max_cells must be a positive integer")
    projected = geometries.to_crs(MODEL_CRS)
    bounds = projected.total_bounds
    if not np.all(np.isfinite(bounds)):
        raise ValueError("Study area has no usable bounds")
    left, bottom, right, top = bounds
    if right <= left or top <= bottom:
        raise ValueError("Study area bounds must have positive width and height")
    effective_resolution = float(resolution_m)
    while True:
        width = max(1, int(np.ceil((right - left) / effective_resolution)))
        height = max(1, int(np.ceil((top - bottom) / effective_resolution)))
        if width * height <= int(max_cells):
            break
        effective_resolution *= max(1.01, math.sqrt((width * height) / int(max_cells)) * 1.001)
    grid = RasterGrid((height, width), from_origin(left, top, effective_resolution, effective_resolution))
    return grid, effective_resolution


@with_rasterio_runtime
def read_aligned_raster(raster_path, grid, resampling=Resampling.nearest):
    """Respect CRS and nodata; cells outside the source remain NaN."""
    if is_git_lfs_pointer(raster_path):
        raise ValueError(f"Raster is a Git LFS pointer, not a GeoTIFF: {raster_path}")
    with rasterio.open(raster_path) as source:
        if source.crs is None:
            raise ValueError(f"Raster has no CRS: {raster_path}")
        if source.count != 1:
            raise ValueError(f"Expected a single-band raster: {raster_path}")
        aligned = np.full(grid.shape, np.nan, dtype=np.float64)
        reproject(rasterio.band(source, 1), aligned, src_transform=source.transform, src_crs=source.crs,
                  src_nodata=source.nodata, dst_transform=grid.transform, dst_crs=grid.crs,
                  dst_nodata=np.nan, resampling=resampling)
    return aligned


@with_rasterio_runtime
def load_dem_grid(dem_path, resolution_m=120.0, max_cells=150_000):
    if not np.isfinite(resolution_m) or resolution_m <= 0:
        raise ValueError("resolution_m must be finite and greater than zero")
    if is_git_lfs_pointer(dem_path):
        raise ValueError(f"DEM is a Git LFS pointer, not a GeoTIFF: {dem_path}")
    with rasterio.open(dem_path) as source:
        if source.crs is None or source.count != 1:
            raise ValueError("DEM must have a CRS and one elevation band in metres")
        transform, width, height = calculate_default_transform(
            source.crs, MODEL_CRS, source.width, source.height, *source.bounds,
            resolution=float(resolution_m))
    if width * height > max_cells:
        raise ValueError("DEM exceeds 150,000 model cells; clip it or choose a coarser resolution")
    grid = RasterGrid((height, width), transform)
    dem = read_aligned_raster(dem_path, grid, Resampling.average)
    if not np.isfinite(dem).any():
        raise ValueError("DEM has no valid elevations")
    return grid, dem


def _read_optional(raster_path, grid, method):
    if not raster_path:
        return np.full(grid.shape, np.nan)
    if not Path(raster_path).is_file():
        raise FileNotFoundError(f"Configured raster does not exist: {raster_path}")
    if is_git_lfs_pointer(raster_path):
        raise ValueError(f"Configured raster is a Git LFS pointer, not a GeoTIFF: {raster_path}")
    return read_aligned_raster(raster_path, grid, method)


def load_physical_grid(grid, inputs, valid_mask=None):
    """Return composite curve numbers for the legacy single-loss calculation."""
    cn, paved, drainage, metadata = load_runoff_grid(grid, inputs, valid_mask)
    return cn * (1. - paved) + PAVED_CURVE_NUMBER * paved, drainage, metadata


def load_runoff_grid(grid, inputs, valid_mask=None):
    """Combine real aligned rasters with explicit, counted scenario assumptions."""
    valid = np.ones(grid.shape, bool) if valid_mask is None else np.asarray(valid_mask, bool)
    if valid.shape != grid.shape or not valid.any():
        raise ValueError("Physical input mask is empty or has the wrong shape")
    cover = _read_optional(inputs.land_cover_path, grid, Resampling.mode)
    known_cover = np.isfinite(cover)
    if np.any(known_cover & ~np.isin(cover, list(CN_BY_LAND_COVER))):
        raise ValueError("Land-cover raster must use ESA WorldCover class codes; encode missing values as nodata")
    cover[~known_cover] = int(inputs.assumed_land_cover)
    group = _read_optional(inputs.hsg_path, grid, Resampling.mode)
    known_group = np.isfinite(group)
    if np.any(known_group & ~np.isin(group, [1, 2, 3, 4, 5, 6, 7])):
        raise ValueError("HSG codes must be 1..4 (A..D), or 5..7 (A/D, B/D, C/D)")
    dual = known_group & (group >= 5)
    group[dual] = group[dual] - 4 if inputs.dual_hsg_drained else 4
    # Direct HSG observations take precedence. Both Ksat profile minima are
    # supported, but only the appropriate profile is required per cell.
    properties = (inputs.ksat_0_50_path, inputs.ksat_0_100_path,
                  inputs.restrictive_depth_path, inputs.water_table_depth_path)
    known_soil = known_group.copy()
    if any(properties):
        inferred = hsg_from_properties(*(_read_optional(path, grid, Resampling.min) for path in properties))
        from_properties = ~known_group & np.isfinite(inferred)
        group[from_properties] = inferred[from_properties]
        known_soil |= from_properties
    assumed_group = "ABCD".index(normalize_hsg(inputs.assumed_hsg)) + 1
    group[~known_soil] = assumed_group
    impervious = _read_optional(inputs.impervious_fraction_path, grid, Resampling.average)
    known_impervious = np.isfinite(impervious)
    default_fraction = np.where(cover == 50, inputs.built_up_fraction, 0.)
    impervious[~known_impervious] = default_fraction[~known_impervious]
    cn, paved = runoff_surface_parameters(cover, group, impervious, inputs.built_up_fraction)
    drainage = _read_optional(inputs.drainage_capacity_path, grid, Resampling.average)
    known_drainage = np.isfinite(drainage)
    drainage[~known_drainage] = inputs.assumed_drainage_mm_h
    if np.any(~np.isfinite(drainage)) or np.any(drainage < 0):
        raise ValueError("Drainage capacity must be finite and non-negative in mm/h")
    count = int(valid.sum())
    metadata = {
        "model_cells": count,
        "land_cover_supplied_cells": int((known_cover & valid).sum()),
        "soil_supplied_cells": int((known_soil & valid).sum()),
        "impervious_supplied_cells": int((known_impervious & valid).sum()),
        "drainage_supplied_cells": int((known_drainage & valid).sum()),
        "land_cover_assumed_pct": float((~known_cover & valid).sum() * 100. / count),
        "soil_assumed_pct": float((~known_soil & valid).sum() * 100. / count),
        "impervious_assumed_pct": float((~known_impervious & valid).sum() * 100. / count),
        "assumed_hsg": inputs.assumed_hsg,
        "assumed_land_cover": inputs.assumed_land_cover,
        "built_up_impervious_fraction": inputs.built_up_fraction,
        "modeled_paved_pct": float(100. * paved[valid].mean()),
        "assumed_drainage_mm_h": inputs.assumed_drainage_mm_h,
        "source_paths": {name: str(getattr(inputs, name)) for name in inputs.__dataclass_fields__ if name.endswith("_path")},
    }
    return cn, paved, drainage, metadata


def enrich_runoff_inputs(polygons, inputs, resolution_m=120.0, *, split_pavement=False):
    """Summarize the modeled soil, land cover and paved area of each polygon."""
    enriched = polygons.copy()
    enriched["CN_legacy"] = enriched.get("CN_legacy", enriched["CN_base"])
    enriched = enriched.drop(columns=["CN_amc"], errors="ignore")
    has_rasters = any(getattr(inputs, name) for name in inputs.__dataclass_fields__ if name.endswith("_path"))
    if not has_rasters:
        group = "ABCD".index(normalize_hsg(inputs.assumed_hsg)) + 1
        cn, paved = runoff_surface_parameters(
            inputs.assumed_land_cover, group, built_up_fraction=inputs.built_up_fraction)
        enriched["CN_base"] = float(cn if split_pavement else cn * (1. - paved) + PAVED_CURVE_NUMBER * paved)
        if split_pavement:
            enriched["paved_fraction"] = float(paved)
        enriched["CN_source"] = "Explicit assumed soil / land-cover profile"
        enriched.attrs["runoff_inputs"] = {"soil_assumed_pct": 100., "land_cover_assumed_pct": 100.,
                                           "assumed_hsg": inputs.assumed_hsg,
                                           "assumed_land_cover": inputs.assumed_land_cover,
                                           "modeled_paved_pct": float(paved * 100.)}
        return enriched
    grid, effective_resolution = runoff_grid_for_geometries(polygons.geometry, resolution_m)
    geometries = polygons.to_crs(grid.crs).geometry
    valid_geometries = [mapping(g) for g in geometries if g is not None and not g.is_empty]
    if not valid_geometries:
        raise ValueError("Study area has no usable polygon geometries")
    if len(valid_geometries) != len(geometries):
        raise ValueError("Study area contains an empty polygon geometry")
    union = rasterize([(geometry, 1) for geometry in valid_geometries], out_shape=grid.shape, transform=grid.transform,
                      fill=0, all_touched=False, dtype="uint8").astype(bool)
    if not union.any():
        raise ValueError("Study polygons do not cover any cells at the runoff input resolution")
    cn, paved, _, metadata = load_runoff_grid(grid, inputs, union)
    if not split_pavement:
        cn = cn * (1. - paved) + PAVED_CURVE_NUMBER * paved
    means, paved_means = [], []
    for geom in geometries:
        minx, miny, maxx, maxy = geom.bounds
        cell_x, cell_y = abs(grid.transform.a), abs(grid.transform.e)
        col0 = max(0, int(np.floor((minx - grid.transform.c) / cell_x)))
        col1 = min(grid.shape[1], int(np.ceil((maxx - grid.transform.c) / cell_x)))
        row0 = max(0, int(np.floor((grid.transform.f - maxy) / cell_y)))
        row1 = min(grid.shape[0], int(np.ceil((grid.transform.f - miny) / cell_y)))
        if col1 <= col0 or row1 <= row0:
            mask = np.zeros((0, 0), dtype=bool)
        else:
            local_transform = grid.transform @ Affine.translation(col0, row0)
            mask = geometry_mask([mapping(geom)], out_shape=(row1 - row0, col1 - col0),
                                 transform=local_transform, invert=True, all_touched=False)
        if not mask.any():
            # A sub-cell polygon gets its representative point; this prevents
            # disappearing polygons but does not imply sub-grid data precision.
            point = geom.representative_point()
            col, row = ~grid.transform @ (point.x, point.y)
            row = min(max(int(row), 0), grid.shape[0] - 1)
            col = min(max(int(col), 0), grid.shape[1] - 1)
            cell_cn = cn[row:row + 1, col:col + 1].ravel()
            cell_paved = paved[row:row + 1, col:col + 1].ravel()
        else:
            cell_cn = cn[row0:row1, col0:col1][mask]
            cell_paved = paved[row0:row1, col0:col1][mask]
        paved_means.append(float(cell_paved.mean()))
        unpaved = 1. - cell_paved
        means.append(float(np.average(cell_cn, weights=unpaved))
                     if split_pavement and unpaved.any() else float(cell_cn.mean()))
    enriched["CN_base"] = means
    if split_pavement:
        enriched["paved_fraction"] = paved_means
    enriched["CN_source"] = ("Unpaved soil and land-cover CN" if split_pavement
                             else "Soil / land-cover composite")
    metadata["runoff_grid_resolution_m"] = float(effective_resolution)
    metadata["requested_runoff_grid_resolution_m"] = float(resolution_m)
    metadata["runoff_grid_shape"] = list(grid.shape)
    metadata["runoff_grid_total_cells"] = int(grid.shape[0] * grid.shape[1])
    enriched.attrs["runoff_inputs"] = metadata
    return enriched


@dataclass
class FlowNetwork:
    valid: np.ndarray
    filled_dem_m: np.ndarray
    receiver: np.ndarray
    link_length_m: np.ndarray
    slope: np.ndarray
    accumulation_cells: np.ndarray
    depression_capacity_m: np.ndarray


def build_flow_network(dem_m, grid):
    """Priority-flood conditioning and deterministic acyclic D8 connectivity.

    Filled elevations only establish spill connectivity and local depression
    capacity. Original elevations remain the depth datum. Raster/nodata edges
    are open outlets; flat ties use priority-flood order to prevent cycles.
    """
    dem = np.asarray(dem_m, float)
    if dem.shape != grid.shape:
        raise ValueError("DEM must match the model grid")
    valid = np.isfinite(dem)
    if not valid.any():
        raise ValueError("DEM has no valid elevations")
    h, w = dem.shape
    neighbors = [(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if dr or dc]
    padded = np.pad(valid, 1)
    interior = valid.copy()
    for dr, dc in neighbors:
        interior &= padded[1 + dr:1 + dr + h, 1 + dc:1 + dc + w]
    edge = valid & ~interior
    filled = dem.copy()
    visited = ~valid.copy()
    parent = np.full(dem.shape, -1, dtype=np.int64)
    rank = np.full(dem.shape, -1, dtype=np.int64)
    heap = []
    for row, col in np.argwhere(edge):
        index = int(row * w + col)
        heapq.heappush(heap, (dem[row, col], index))
        visited[row, col] = True
    order = []
    while heap:
        elevation, index = heapq.heappop(heap)
        row, col = divmod(index, w)
        rank[row, col] = len(order)
        order.append(index)
        for dr, dc in neighbors:
            rr, cc = row + dr, col + dc
            if 0 <= rr < h and 0 <= cc < w and not visited[rr, cc]:
                visited[rr, cc] = True
                filled[rr, cc] = max(elevation, dem[rr, cc])
                parent[rr, cc] = index
                heapq.heappush(heap, (filled[rr, cc], int(rr * w + cc)))
    receiver = np.full(dem.shape, -1, dtype=np.int64)
    length = np.full(dem.shape, abs(grid.transform.a))
    slope = np.zeros(dem.shape)
    best_score = np.full(dem.shape, -np.inf)
    cell_x, cell_y = abs(grid.transform.a), abs(grid.transform.e)
    indices = np.arange(h * w).reshape(dem.shape)
    for dr, dc in neighbors:
        rows = slice(max(0, -dr), min(h, h - dr))
        cols = slice(max(0, -dc), min(w, w - dc))
        dst_rows = slice(max(0, dr), min(h, h + dr))
        dst_cols = slice(max(0, dc), min(w, w + dc))
        distance = np.hypot(dr * cell_y, dc * cell_x)
        drop = filled[rows, cols] - filled[dst_rows, dst_cols]
        allowed = (interior[rows, cols] & valid[dst_rows, dst_cols]
                   & (rank[dst_rows, dst_cols] < rank[rows, cols]))
        score = drop / distance
        better = allowed & (score >= 0) & (score > best_score[rows, cols])
        receiver[rows, cols][better] = indices[dst_rows, dst_cols][better]
        length[rows, cols][better] = distance
        slope[rows, cols][better] = score[better]
        best_score[rows, cols][better] = score[better]
    # Every interior cell has an earlier parent even on completely flat DEMs.
    unresolved = interior & (receiver < 0)
    receiver[unresolved] = parent[unresolved]
    accumulation = valid.astype(float).ravel()
    for index in reversed(order):
        dest = receiver.ravel()[index]
        if dest >= 0:
            accumulation[dest] += accumulation[index]
    capacity = np.where(valid, np.maximum(filled - dem, 0.), 0.)
    return FlowNetwork(valid, filled, receiver, length, slope,
                       accumulation.reshape(dem.shape), capacity)


@dataclass
class TerrainResult:
    grid: RasterGrid
    valid: np.ndarray
    max_depth_m: np.ndarray
    end_depth_m: np.ndarray
    effective_cn: np.ndarray
    network: FlowNetwork
    hydrograph: pd.DataFrame
    diagnostics: dict
    report_mask: np.ndarray | None = None
    depth_frames_m: np.ndarray | None = None
    frame_times_h: tuple = ()
    duration_above_threshold_h: dict | None = None
    time_to_0_1m_h: np.ndarray | None = None


def land_cover_roughness_grid(grid, inputs, fallback_n=.06, valid_mask=None):
    """Return an explicitly uncalibrated WorldCover-to-Manning screening map."""
    if not np.isfinite(fallback_n) or fallback_n <= 0:
        raise ValueError("fallback_n must be finite and greater than zero")
    cover = _read_optional(inputs.land_cover_path, grid, Resampling.mode)
    known = np.isfinite(cover)
    if np.any(known & ~np.isin(cover, list(LAND_COVER_MANNING_N))):
        raise ValueError("Land-cover roughness requires ESA WorldCover class codes")
    valid = np.ones(grid.shape, dtype=bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool)
    if valid.shape != grid.shape or not valid.any():
        raise ValueError("Roughness mask is empty or does not match the grid")
    supplied_pct = float((known & valid).sum() * 100. / valid.sum())
    cover[~known] = int(inputs.assumed_land_cover)
    roughness = np.full(grid.shape, float(fallback_n), dtype=np.float64)
    for code, value in LAND_COVER_MANNING_N.items():
        roughness[cover == code] = value
    return roughness, {
        "source": "ESA WorldCover screening crosswalk" if known.any()
        else f"assumed WorldCover class {int(inputs.assumed_land_cover)} screening crosswalk",
        "calibrated": False,
        "supplied_cells": int((known & valid).sum()),
        "assumed_cells": int((~known & valid).sum()),
        "assumed_pct": 100. - supplied_pct,
        "class_values": dict(LAND_COVER_MANNING_N),
    }


def _exterior_nodata(valid):
    """Find nodata reachable from the outside along the solver's cell faces."""
    blocked = np.pad(valid, 1, constant_values=False)
    height, width = blocked.shape
    exterior = np.zeros_like(blocked)
    queue = deque([(0, 0)])
    exterior[0, 0] = True
    while queue:
        row, col = queue.popleft()
        for r, c in ((row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1)):
            if 0 <= r < height and 0 <= c < width and not blocked[r, c] and not exterior[r, c]:
                exterior[r, c] = True
                queue.append((r, c))
    return exterior[1:-1, 1:-1]


def _diffusion_faces(valid, grid, inverse, exterior):
    """Build orthogonal faces, with outlets at the modeled area's exterior."""
    valid = np.asarray(valid, dtype=bool)
    height, width = valid.shape
    dx, dy = abs(grid.transform.a), abs(grid.transform.e)
    face_i, face_j, face_length, face_width = [], [], [], []

    def add_faces(mask, left_flat, right_flat, length, face_width_value):
        positions = np.flatnonzero(mask.ravel())
        if not len(positions):
            return
        left_cells = left_flat.ravel()[positions]
        right_cells = right_flat.ravel()[positions]
        left = inverse[left_cells]
        right = inverse[right_cells]
        left_valid, right_valid = left >= 0, right >= 0
        internal = left_valid & right_valid
        if internal.any():
            face_i.append(left[internal])
            face_j.append(right[internal])
            face_length.append(np.full(int(internal.sum()), length))
            face_width.append(np.full(int(internal.sum()), face_width_value))
        boundary = ((left_valid & exterior.ravel()[right_cells])
                    | (right_valid & exterior.ravel()[left_cells]))
        if boundary.any():
            face_i.append(np.where(left_valid[boundary], left[boundary], right[boundary]))
            face_j.append(np.full(int(boundary.sum()), -1, dtype=np.int64))
            face_length.append(np.full(int(boundary.sum()), length))
            face_width.append(np.full(int(boundary.sum()), face_width_value))

    flat = np.arange(valid.size, dtype=np.int64).reshape(valid.shape)
    if width > 1:
        add_faces(valid[:, :-1] | valid[:, 1:], flat[:, :-1], flat[:, 1:], dx, dy)
        for col in (0, width - 1):
            cells = np.flatnonzero(valid[:, col])
            if len(cells):
                face_i.append(inverse[flat[cells, col]])
                face_j.append(np.full(len(cells), -1, dtype=np.int64))
                face_length.append(np.full(len(cells), dx))
                face_width.append(np.full(len(cells), dy))
    else:
        cells = np.flatnonzero(valid[:, 0])
        if len(cells):
            face_i.append(inverse[flat[cells, 0]])
            face_j.append(np.full(len(cells), -1, dtype=np.int64))
            face_length.append(np.full(len(cells), dx))
            face_width.append(np.full(len(cells), dy))
            face_i.append(inverse[flat[cells, 0]])
            face_j.append(np.full(len(cells), -1, dtype=np.int64))
            face_length.append(np.full(len(cells), dx))
            face_width.append(np.full(len(cells), dy))
    if height > 1:
        add_faces(valid[:-1, :] | valid[1:, :], flat[:-1, :], flat[1:, :], dy, dx)
        for row in (0, height - 1):
            cells = np.flatnonzero(valid[row, :])
            if len(cells):
                face_i.append(inverse[flat[row, cells]])
                face_j.append(np.full(len(cells), -1, dtype=np.int64))
                face_length.append(np.full(len(cells), dy))
                face_width.append(np.full(len(cells), dx))
    else:
        cells = np.flatnonzero(valid[0, :])
        if len(cells):
            for _ in range(2):
                face_i.append(inverse[flat[0, cells]])
                face_j.append(np.full(len(cells), -1, dtype=np.int64))
                face_length.append(np.full(len(cells), dy))
                face_width.append(np.full(len(cells), dx))
    if not face_i:
        empty = np.array([], dtype=np.float64)
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64), empty, empty
    return (np.concatenate(face_i), np.concatenate(face_j),
            np.concatenate(face_length), np.concatenate(face_width))


def _diffusion_wave_step(storage, dem, area, faces, roughness, dt):
    """Transfer water down water-surface gradients without losing volume."""
    face_i, face_j, face_length, face_width = faces
    if not len(face_i):
        return 0.
    internal = face_j >= 0
    water_surface = dem + storage / area
    eta_i = water_surface[face_i]
    eta_j = np.where(internal, water_surface[np.maximum(face_j, 0)], dem[face_i])
    delta = eta_i - eta_j
    source = np.where(internal & (delta < 0.), face_j, face_i)
    destination = np.where(internal, np.where(delta < 0., face_i, face_j), -1)
    head = np.maximum(water_surface[source] - np.maximum(dem[source],
                    np.where(destination >= 0, dem[np.maximum(destination, 0)], dem[source])), 0.)
    gradient = np.abs(delta) / face_length
    face_n = np.where(internal, .5 * (roughness[face_i] + roughness[np.maximum(face_j, 0)]), roughness[face_i])
    discharge = (face_width / face_n) * np.power(head, 5. / 3.) * np.sqrt(gradient)
    proposed = discharge * dt
    active = proposed > 0.
    if not active.any():
        return 0.
    source, destination, proposed = source[active], destination[active], proposed[active]
    total_by_source = np.bincount(source, weights=proposed, minlength=len(storage))
    # Flux limiting prevents a dry cell and negative depth within one explicit step.
    scale_by_source = np.minimum(1., .5 * storage / np.maximum(total_by_source, 1e-30))
    transferred = proposed * scale_by_source[source]
    storage -= np.bincount(source, weights=transferred, minlength=len(storage))
    internal_transfer = destination >= 0
    storage += np.bincount(destination[internal_transfer], weights=transferred[internal_transfer],
                           minlength=len(storage))
    return float(transferred[~internal_transfer].sum())


def _diffusion_step_size(storage, dem, area, faces, roughness, runoff_volume,
                         interval_seconds, remaining_seconds, max_step_s):
    """Choose an explicit step from a conservative Manning-velocity CFL bound."""
    face_i, face_j, face_length, _ = faces
    proposed_dt = min(float(max_step_s), float(remaining_seconds))
    if not len(face_i):
        return proposed_dt
    anticipated_storage = storage + runoff_volume * (proposed_dt / interval_seconds)
    water_surface = dem + anticipated_storage / area
    internal = face_j >= 0
    delta = water_surface[face_i] - np.where(
        internal, water_surface[np.maximum(face_j, 0)], dem[face_i]
    )
    source = np.where(internal & (delta < 0.), face_j, face_i)
    destination = np.where(internal, np.where(delta < 0., face_i, face_j), -1)
    bed = np.maximum(
        dem[source],
        np.where(destination >= 0, dem[np.maximum(destination, 0)], dem[source]),
    )
    head = np.maximum(water_surface[source] - bed, 0.)
    face_n = np.where(
        internal,
        .5 * (roughness[face_i] + roughness[np.maximum(face_j, 0)]),
        roughness[face_i],
    )
    velocity = np.power(head, 2. / 3.) / face_n * np.sqrt(np.abs(delta) / face_length)
    maximum_velocity = float(velocity.max()) if velocity.size else 0.
    if maximum_velocity <= 1e-9:
        return proposed_dt
    stable_dt = .5 * float(face_length.min()) / maximum_velocity
    if stable_dt < .25:
        raise ValueError("2D screening needs a sub-quarter-second step; coarsen the grid or reduce the event")
    return min(proposed_dt, stable_dt)


def simulate_terrain(dem_m, grid, cn_base, event, prior_rain_mm=20.,
                     drainage_mm_h=0., manning_n=.06, recession_h=6.,
                     max_step_s=30., network=None, routing_method="d8",
                     roughness_n=None, snapshot_interval_h=.25,
                     max_saved_frames=MAX_SAVED_DEPTH_FRAMES, *, paved_fraction=0.):
    """Run D8 or simplified 2D event routing with bounded frame storage.

    The 2D option uses face-based Manning fluxes driven by water-surface slope.
    A conservative flux limiter and open boundaries keep the explicit update
    nonnegative and mass-balanced; this is a screening approximation, not HEC-RAS.
    """
    if not isinstance(event, RainfallEvent):
        raise ValueError("event must be a RainfallEvent")
    if not np.isfinite(manning_n) or manning_n <= 0:
        raise ValueError("manning_n must be finite and greater than zero")
    if routing_method not in {"d8", "diffusion_wave"}:
        raise ValueError("routing_method must be 'd8' or 'diffusion_wave'")
    if not np.isfinite(recession_h) or not 0 <= recession_h <= 168:
        raise ValueError("recession_h must be in [0, 168]")
    if not np.isfinite(max_step_s) or max_step_s <= 0:
        raise ValueError("max_step_s must be finite and greater than zero")
    if not np.isfinite(snapshot_interval_h) or snapshot_interval_h < 5. / 60.:
        raise ValueError("snapshot_interval_h must be at least five minutes")
    if not isinstance(max_saved_frames, int) or not 2 <= max_saved_frames <= 256:
        raise ValueError("max_saved_frames must be an integer in [2, 256]")
    network = build_flow_network(dem_m, grid) if network is None else network
    valid = network.valid
    if valid.shape != grid.shape:
        raise ValueError("Network must match the model grid")
    selected = np.flatnonzero(valid.ravel())
    # Compact indices keep nodata outside all volume computations.
    inverse = np.full(valid.size, -1, dtype=np.int64)
    inverse[selected] = np.arange(len(selected))
    raw_receiver = network.receiver.ravel()[selected]
    receiver = np.full(len(selected), -1, dtype=np.int64)
    connected = raw_receiver >= 0
    receiver[connected] = inverse[raw_receiver[connected]]
    cn = adjust_cn_amc(np.broadcast_to(np.asarray(cn_base, float), grid.shape).ravel()[selected], prior_rain_mm)
    paved = np.broadcast_to(np.asarray(paved_fraction, float), grid.shape).ravel()[selected]
    drainage = np.broadcast_to(np.asarray(drainage_mm_h, float), grid.shape).ravel()[selected]
    if np.any(~np.isfinite(drainage)) or np.any(drainage < 0):
        raise ValueError("Drainage must be finite and non-negative")
    area = grid.cell_area_m2
    capacity = network.depression_capacity_m.ravel()[selected] * area
    lengths = network.link_length_m.ravel()[selected]
    slopes = np.maximum(network.slope.ravel()[selected], 1e-4)
    roughness_grid = (np.full(grid.shape, float(manning_n)) if roughness_n is None
                      else np.broadcast_to(np.asarray(roughness_n, float), grid.shape))
    roughness = roughness_grid.ravel()[selected]
    if np.any(~np.isfinite(roughness)) or np.any(roughness <= 0):
        raise ValueError("Manning roughness must be finite and greater than zero")
    dem = np.asarray(dem_m, float).ravel()[selected]
    exterior = _exterior_nodata(valid) if routing_method == "diffusion_wave" else None
    faces = _diffusion_faces(valid, grid, inverse, exterior) if exterior is not None else None
    increments = (runoff * (area / 1000.) for runoff in iter_incremental_runoff_mm(event, cn, paved))
    times = list(event.interval_h)
    rain = list(event.rain_mm)
    tail_count = int(np.ceil(recession_h / .5))
    times.extend(min(.5, recession_h - i * .5) for i in range(tail_count))
    rain.extend([0.] * tail_count)
    increments = chain(increments, repeat(np.zeros(len(selected)), tail_count))
    # D8 uses a capped velocity to keep each parcel below half a link per step;
    # the 2D route instead adapts its CFL step from current Manning velocities.
    step_limit = (min(max_step_s, float(lengths.min()) / 6.) if routing_method == "d8"
                  else max_step_s)
    total_substeps = sum(int(np.ceil(dt * 3600. / step_limit)) for dt in times)
    if total_substeps > 60_000:
        raise ValueError("Simulation exceeds 60,000 substeps; shorten the event or coarsen the grid")
    if routing_method == "diffusion_wave" and len(selected) * total_substeps > 300_000_000:
        raise ValueError("2D screening exceeds its cell-update budget; shorten the event or coarsen the grid")
    storage = np.zeros(len(selected))
    maximum = np.zeros(len(selected))
    duration_above_threshold_s = np.zeros(
        (len(DEPTH_DURATION_THRESHOLDS_M), len(selected)), dtype=np.float32
    )
    time_to_0_1m_h = np.full(len(selected), np.nan, dtype=np.float32)
    generated_total = outflow_total = drained_total = 0.
    elapsed = 0.
    requested_snapshot_h = float(snapshot_interval_h)
    effective_snapshot_h = max(requested_snapshot_h,
                               sum(times) / max(1, max_saved_frames - 1))
    frame_times = [0.]
    frame_values = [np.where(valid, 0., np.nan).astype(np.float32)]
    next_snapshot_h = effective_snapshot_h
    records = [{"time_h": 0., "rain_mm": 0., "runoff_generated_m3": 0.,
                "outflow_m3_s": 0., "outflow_interval_mean_m3_s": 0.,
                "stored_water_m3": 0., "drained_water_m3": 0., "balance_error_m3": 0.,
                "peak_outflow_m3_s": 0., "peak_outflow_time_h": 0.}]
    peak_flow = peak_time = 0.
    actual_substeps = 0
    min_actual_step_s, max_actual_step_s = np.inf, 0.
    drainage_rate_m3_s = drainage * area / 3.6e6
    drainage_active = drainage_rate_m3_s.any()
    for duration, runoff_volume, rainfall in zip(times, increments, rain):
        substeps = max(1, int(np.ceil(duration * 3600. / step_limit)))
        interval_seconds = duration * 3600.
        dt = interval_seconds / substeps
        increment = runoff_volume / substeps
        interval_out = interval_drain = 0.
        interval_peak_flow, interval_peak_time = 0., elapsed
        last_rate = 0.
        if routing_method == "d8":
            step_iterator = ((dt, increment) for _ in range(substeps))
        else:
            def adaptive_steps():
                remaining = interval_seconds
                while remaining > 1e-9:
                    step = _diffusion_step_size(
                        storage, dem, area, faces, roughness, runoff_volume,
                        interval_seconds, remaining, max_step_s,
                    )
                    step = min(step, remaining)
                    yield step, runoff_volume * (step / interval_seconds)
                    remaining -= step
            step_iterator = adaptive_steps()
        for dt, increment in step_iterator:
            actual_substeps += 1
            min_actual_step_s = min(min_actual_step_s, dt)
            max_actual_step_s = max(max_actual_step_s, dt)
            if actual_substeps > 60_000:
                raise ValueError("Simulation exceeds 60,000 substeps; shorten the event or coarsen the grid")
            if routing_method == "diffusion_wave" and len(selected) * actual_substeps > 300_000_000:
                raise ValueError("2D screening exceeds its cell-update budget; shorten the event or coarsen the grid")
            storage += increment
            if drainage_active:
                drained = np.minimum(storage, drainage_rate_m3_s * dt)
                storage -= drained
                interval_drain += float(drained.sum())
            if routing_method == "d8":
                movable = np.maximum(storage - capacity, 0.)
                moving_depth = movable / area
                velocity = np.clip(moving_depth ** (2. / 3.) * np.sqrt(slopes) / roughness, .02, 3.)
                outgoing = movable * (-np.expm1(-velocity * dt / lengths))
                storage -= outgoing
                incoming = np.bincount(receiver[connected], weights=outgoing[connected], minlength=len(storage))
                storage += incoming
                outlet = float(outgoing[~connected].sum())
            else:
                outlet = _diffusion_wave_step(storage, dem, area, faces, roughness, dt)
            current_depth = storage / area
            np.maximum(maximum, current_depth, out=maximum)
            interval_out += outlet
            last_rate = outlet / dt
            elapsed += dt / 3600.
            for threshold_index, threshold_m in enumerate(DEPTH_DURATION_THRESHOLDS_M):
                duration_above_threshold_s[threshold_index] += (
                    current_depth >= threshold_m
                ) * dt
            newly_inundated = np.isnan(time_to_0_1m_h) & (current_depth >= 0.10)
            time_to_0_1m_h[newly_inundated] = elapsed
            if last_rate > interval_peak_flow:
                interval_peak_flow, interval_peak_time = last_rate, elapsed
            if last_rate > peak_flow:
                peak_flow, peak_time = last_rate, elapsed
            if (elapsed + 1e-9 >= next_snapshot_h
                    and len(frame_values) < max_saved_frames - 1):
                frame_times.append(elapsed)
                frame = np.full(grid.shape, np.nan, dtype=np.float32)
                frame.ravel()[selected] = current_depth
                frame_values.append(frame)
                next_snapshot_h += effective_snapshot_h
        generated_total += float(runoff_volume.sum())
        outflow_total += interval_out
        drained_total += interval_drain
        error = generated_total - outflow_total - drained_total - float(storage.sum())
        records.append({"time_h": elapsed, "rain_mm": rainfall,
                        "runoff_generated_m3": float(runoff_volume.sum()),
                        "outflow_m3_s": last_rate,
                        "outflow_interval_mean_m3_s": interval_out / (duration * 3600.),
                        "stored_water_m3": float(storage.sum()),
                        "drained_water_m3": interval_drain, "balance_error_m3": error,
                        "peak_outflow_m3_s": interval_peak_flow, "peak_outflow_time_h": interval_peak_time})
    def expand(values, dtype=np.float64):
        full = np.full(grid.shape, np.nan, dtype=dtype)
        full.ravel()[selected] = values
        return full
    duration_above_threshold_h = {
        float(threshold_m): expand(
            duration_above_threshold_s[index] / 3600., dtype=np.float32
        )
        for index, threshold_m in enumerate(DEPTH_DURATION_THRESHOLDS_M)
    }
    if frame_times[-1] < elapsed - 1e-9:
        frame_times.append(elapsed)
        frame = np.full(grid.shape, np.nan, dtype=np.float32)
        frame.ravel()[selected] = (storage / area).astype(np.float32)
        frame_values.append(frame)
    elif frame_times[-1] == 0. and elapsed == 0.:
        frame_values[0].ravel()[selected] = (storage / area).astype(np.float32)
    depression_depth = network.depression_capacity_m[valid]
    rainfall_volume = event.total_mm * len(selected) * area / 1000.
    diagnostics = {"rainfall_volume_m3": rainfall_volume,
                   "rainfall_abstraction_m3": rainfall_volume - generated_total,
                   "generated_runoff_m3": generated_total,
                   "runoff_coefficient": generated_total / rainfall_volume if rainfall_volume else 0.,
                   "boundary_outflow_m3": outflow_total, "drained_volume_m3": drained_total,
                   "end_storage_m3": float(storage.sum()),
                   "balance_error_m3": generated_total - outflow_total - drained_total - float(storage.sum()),
                   "peak_boundary_outflow_m3_s": peak_flow, "peak_outflow_time_h": peak_time,
                   "model_area_sqkm": len(selected) * area / 1e6,
                   "cell_resolution_m": abs(grid.transform.a), "recession_h": recession_h,
                   "routing_method": routing_method,
                   "manning_n_min": float(roughness.min()), "manning_n_max": float(roughness.max()),
                   "numerical_step_min_s": float(min_actual_step_s),
                   "numerical_step_max_s": float(max_actual_step_s),
                   "open_outlet_cells": (int(np.unique(faces[0][faces[1] < 0]).size)
                                         if faces is not None else int((~connected).sum())),
                   "max_depression_conditioning_m": float(depression_depth.max()),
                   "cells_conditioned_over_1m": int(np.count_nonzero(depression_depth > 1.)),
                   "requested_snapshot_interval_h": requested_snapshot_h,
                   "effective_snapshot_interval_h": effective_snapshot_h,
                   "saved_depth_frames": len(frame_values),
                   "depth_duration_thresholds_m": list(DEPTH_DURATION_THRESHOLDS_M),
                   "depth_frame_storage_mb": float(len(frame_values) * grid.shape[0] * grid.shape[1] * 4 / 1e6)}
    if exterior is not None:
        diagnostics["enclosed_nodata_cells"] = int(np.count_nonzero(~valid & ~exterior))
    return TerrainResult(grid, valid.copy(), expand(maximum), expand(storage / area),
                         expand(cn), network, pd.DataFrame(records), diagnostics,
                         depth_frames_m=np.stack(frame_values), frame_times_h=tuple(frame_times),
                         duration_above_threshold_h=duration_above_threshold_h,
                         time_to_0_1m_h=expand(time_to_0_1m_h, dtype=np.float32))


def terrain_to_polygons(result, boundary_data, hazard_data, site_name):
    """Reporting cells are independent of NOAH; hazard values are reference only."""
    grid = result.grid
    report = result.valid.copy()
    if boundary_data is not None and not boundary_data.empty:
        boundaries = boundary_data.to_crs(grid.crs)
        report &= geometry_mask([mapping(g) for g in boundaries.geometry], out_shape=grid.shape,
                                transform=grid.transform, invert=True, all_touched=False)
    if not report.any():
        raise ValueError("Selected site does not overlap the DEM at this resolution")
    result.report_mask = report
    hazard_codes = np.zeros(grid.shape, dtype=np.uint8)
    if hazard_data is not None and not hazard_data.empty:
        hazards = hazard_data.to_crs(grid.crs).sort_values("Var")
        shapes = [(mapping(r.geometry), int(r.Var)) for r in hazards.itertuples()]
        hazard_codes = rasterize(shapes, out_shape=grid.shape, transform=grid.transform,
                                 fill=0, all_touched=False, dtype="uint8")
    rows, cols = np.where(report)
    x0 = grid.transform.c + cols * grid.transform.a
    y0 = grid.transform.f + rows * grid.transform.e
    geometries = box(x0, y0 + grid.transform.e, x0 + grid.transform.a, y0)
    cells = gpd.GeoDataFrame({"site_name": site_name, "Var": hazard_codes[report],
                              "sim_depth_m": result.max_depth_m[report],
                              "duration_above_0_1m_h": (
                                  result.duration_above_threshold_h[0.10][report]
                                  if result.duration_above_threshold_h is not None else np.nan
                              ),
                              "time_to_0_1m_h": (
                                  result.time_to_0_1m_h[report]
                                  if result.time_to_0_1m_h is not None else np.nan
                              ),
                              "CN_amc": result.effective_cn[report],
                              "area_sqkm": grid.cell_area_m2 / 1e6,
                              "model_method": ("2D diffusion-wave-style runoff screening" if
                                               result.diagnostics.get("routing_method") == "diffusion_wave"
                                               else "D8 runoff and depression storage")},
                             geometry=geometries, crs=grid.crs).to_crs("EPSG:4326")
    if result.duration_above_threshold_h is not None:
        for threshold_m, duration_grid in result.duration_above_threshold_h.items():
            threshold_key = f"{threshold_m:.1f}".replace(".", "_")
            cells[f"duration_above_{threshold_key}m_h"] = duration_grid[report]
    cells["hazard_level"] = cells["Var"].map({0: "Outside reference hazard area", 1: "Low reference hazard",
                                              2: "Moderate reference hazard", 3: "High reference hazard"})
    cells.attrs["terrain_result"] = result
    return cells


@with_rasterio_runtime
def terrain_depth_on_grid(result, target_shape, target_transform, target_crs, depth_m=None):
    depth = np.asarray(result.max_depth_m if depth_m is None else depth_m, dtype=float).copy()
    if result.report_mask is not None:
        depth[~result.report_mask] = np.nan
    target = np.full(target_shape, np.nan, dtype=np.float32)
    reproject(depth, target, src_transform=result.grid.transform, src_crs=result.grid.crs,
              src_nodata=np.nan, dst_transform=target_transform, dst_crs=target_crs,
              dst_nodata=np.nan, resampling=Resampling.nearest)
    return target


@with_rasterio_runtime
def depth_geotiff_bytes(result):
    """Peak depth with -9999 outside reporting coverage; units are metres."""
    values = result.max_depth_m.copy()
    if result.report_mask is not None:
        values[~result.report_mask] = np.nan
    with MemoryFile() as memory:
        with memory.open(driver="GTiff", width=values.shape[1], height=values.shape[0], count=1,
                         dtype="float32", crs=result.grid.crs, transform=result.grid.transform,
                         nodata=-9999., compress="deflate") as dest:
            dest.write(np.where(np.isfinite(values), values, -9999.).astype("float32"), 1)
            dest.update_tags(units="m", statistic="maximum over event and recession",
                             model=f"{result.diagnostics.get('routing_method', 'd8')} rainfall-runoff screening")
        return memory.read()


@with_rasterio_runtime
def depression_depth_geotiff_bytes(result):
    """Export priority-flood conditioning lift for DEM quality inspection."""
    values = result.network.depression_capacity_m.copy()
    if result.report_mask is not None:
        values[~result.report_mask] = np.nan
    with MemoryFile() as memory:
        with memory.open(driver="GTiff", width=values.shape[1], height=values.shape[0], count=1,
                         dtype="float32", crs=result.grid.crs, transform=result.grid.transform,
                         nodata=-9999., compress="deflate") as dest:
            dest.write(np.where(np.isfinite(values), values, -9999.).astype("float32"), 1)
            dest.update_tags(units="m", description="Priority-flood conditioning lift above original DEM",
                             warning="Diagnostic only; not flood depth")
        return memory.read()
