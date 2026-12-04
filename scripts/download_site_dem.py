"""Download site elevation grids from the public Mapzen Terrain Tiles dataset."""
from concurrent.futures import ThreadPoolExecutor
from math import asinh, floor, pi, radians, tan
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import rasterio
import requests
from rasterio.features import geometry_mask
from rasterio.merge import merge
from rasterio.enums import Resampling
from rasterio.warp import transform_bounds
from shapely.geometry import mapping
from simulator import preprocess_boundary_data
from site_config import site_key

ZOOM = 9
TILE_URL = "https://s3.amazonaws.com/elevation-tiles-prod/geotiff/{z}/{x}/{y}.tif"
OUTPUT = ROOT / "data/local/dem"


def tile_xy(lon, lat):
    n = 2 ** ZOOM
    return floor((lon + 180) / 360 * n), floor((1 - asinh(tan(radians(lat))) / pi) / 2 * n)


def main():
    boundaries = preprocess_boundary_data(ROOT).to_crs("EPSG:4326")
    plans = []
    tiles = set()
    for site in boundaries.itertuples():
        left, bottom, right, top = site.geometry.bounds
        x0, y0 = tile_xy(left, top)
        x1, y1 = tile_xy(right, bottom)
        names = [(x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)]
        plans.append((site.site_name, site.geometry, names))
        tiles.update(names)
    with tempfile.TemporaryDirectory(prefix="flood-dem-") as folder:
        folder = Path(folder)
        def download(tile):
            x, y = tile
            path = folder / f"{x}-{y}.tif"
            response = requests.get(TILE_URL.format(z=ZOOM, x=x, y=y), timeout=90)
            response.raise_for_status()
            path.write_bytes(response.content)
            with rasterio.open(path) as src:
                if src.count != 1 or src.crs is None:
                    raise ValueError(f"Invalid elevation tile {tile}")
            return tile, path
        with ThreadPoolExecutor(max_workers=6) as pool:
            paths = dict(pool.map(download, sorted(tiles)))
        for name, geometry, names in plans:
            sources = [rasterio.open(paths[tile]) for tile in names]
            try:
                # Bound the analysis grid for Streamlit's 2D solver.
                left, bottom, right, top = transform_bounds("EPSG:4326", "EPSG:3857", *geometry.bounds)
                resolution = max(300., ((right - left) * (top - bottom) / 26000.) ** .5)
                data, transform = merge(sources, bounds=(left, bottom, right, top),
                                        res=resolution, nodata=-32768, dtype="float32",
                                        resampling=Resampling.average)
                projected = boundaries.loc[boundaries["site_name"].eq(name)].to_crs("EPSG:3857")
                in_site = geometry_mask([mapping(projected.geometry.iloc[0])],
                                        out_shape=data.shape[1:], transform=transform, invert=True)
                data[0, ~in_site] = -32768
                output = OUTPUT / site_key(name) / "dem.tif"
                output.parent.mkdir(parents=True, exist_ok=True)
                with rasterio.open(output, "w", driver="GTiff", width=data.shape[2], height=data.shape[1],
                                   count=1, dtype="float32", crs="EPSG:3857", transform=transform,
                                   nodata=-32768, compress="deflate") as dest:
                    dest.write(data)
                    dest.update_tags(source="Mapzen Terrain Tiles, zoom 9",
                                     source_url="https://registry.opendata.aws/terrain-tiles/",
                                     note="Elevation in metres; resampled and clipped to site boundary for screening")
                print(f"{name}: {output}, {resolution:.0f} m grid", flush=True)
            finally:
                for source in sources:
                    source.close()


if __name__ == "__main__":
    main()
