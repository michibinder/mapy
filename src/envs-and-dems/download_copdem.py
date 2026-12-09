import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.merge import merge as rio_merge

ON_JUPITER = Path("/e/project1/gwturb").is_dir()
BASE = Path("/e/project1/gwturb/binder5") if ON_JUPITER else Path("/work/bd0620/b309199")
TILE_DIR = f"{BASE}/mapy/data/dems/cop90m_tiles"
OUT_DIR = f"{BASE}/mapy/data/dems"
BASE_URL = "https://copernicus-dem-90m.s3.eu-central-1.amazonaws.com"

REGIONS = {
    "darwin_nest800": {"north": -45.0, "south": -58.0, "west": -80.0, "east": -60.0,
                       "out_res_arcsec": 3.0, "tile_dir": TILE_DIR,
                       "out_tif": f"{OUT_DIR}/cop90m_nest800_3s.tif"},
    "sam": {"north": -33.0, "south": -71.0, "west": -115.0, "east": -20.5,
            "out_res_arcsec": 9.0, "tile_dir": TILE_DIR,
            "out_tif": f"{OUT_DIR}/cop90m_sam_33-71S_115-20W_9s.tif"},
    "janmayen": {"north": 74.0, "south": 67.0, "west": -20.5, "east": -0.5,
                 "out_res_arcsec": 3.0, "tile_dir": TILE_DIR,
                 "out_tif": f"{OUT_DIR}/cop90m_janmayen_3s.tif"},
    "janmayen_bb": {"north": 78.2, "south": 62.9, "west": -38.4, "east": 21.4,
                    "out_res_arcsec": 9.0, "tile_dir": TILE_DIR,
                    "out_tif": f"{OUT_DIR}/cop90m_janmayen_bb_9s.tif"},
    "iceland_bb": {"north": 73.0, "south": 51.0, "west": -45.0, "east": 20.0,
                   "out_res_arcsec": 9.0, "tile_dir": TILE_DIR,
                   "out_tif": f"{OUT_DIR}/cop90m_iceland_bb_9s.tif"},
    "iceland_bb_3s": {"north": 70.0, "south": 53.0, "west": -33.0, "east": 9.0,
                      "out_res_arcsec": 3.0, "tile_dir": TILE_DIR,
                      "out_tif": f"{OUT_DIR}/cop90m_iceland_bb_3s.tif"},
    "icenatl_3s": {"north": 70.0, "south": 56.5, "west": -36.5, "east": 18.0, "out_res_arcsec": 3.0,
                   "tile_dir": TILE_DIR, "out_tif": f"{OUT_DIR}/cop90m_icenatl_3s.tif"},
    "norway_3s": {"north": 67.0, "south": 55.5, "west": -4.5, "east": 20.5, "out_res_arcsec": 3.0,
                  "tile_dir": TILE_DIR, "out_tif": f"{OUT_DIR}/cop90m_norway_3s.tif"},
    "svalbard_6s": {"north": 84.5, "south": 63.0, "west": -30.0, "east": 50.0, "out_res_arcsec": 6.0,
                    "tile_dir": TILE_DIR, "out_tif": f"{OUT_DIR}/cop90m_svalbard_6s.tif"},
    "kiruna_6s": {"north": 75.5, "south": 60.5, "west": -11.0, "east": 36.5, "out_res_arcsec": 6.0,
                  "tile_dir": TILE_DIR, "out_tif": f"{OUT_DIR}/cop90m_kiruna_6s.tif"},
    "wg10_6s": {"north": 78.0, "south": 56.0, "west": -32.0, "east": 37.0, "out_res_arcsec": 6.0,
                "tile_dir": TILE_DIR, "out_tif": f"{OUT_DIR}/cop90m_wg10_6s.tif"},
    "alps_3s": {"north": 58.0, "south": 38.0, "west": -5.0, "east": 31.0, "out_res_arcsec": 3.0,
                "tile_dir": TILE_DIR, "out_tif": f"{OUT_DIR}/cop90m_alps_3s.tif"},
    "italy_3s": {"north": 52.0, "south": 34.0, "west": 0.0, "east": 26.0, "out_res_arcsec": 3.0,
                 "tile_dir": TILE_DIR, "out_tif": f"{OUT_DIR}/cop90m_italy_3s.tif"},
    "greenland_6s": {"north": 80.0, "south": 61.0, "west": -62.0, "east": 26.0, "out_res_arcsec": 6.0,
                     "tile_dir": TILE_DIR, "out_tif": f"{OUT_DIR}/cop90m_greenland_6s.tif"},
    "wg14_6s": {"north": 82.5, "south": 60.0, "west": -63.0, "east": 44.0, "out_res_arcsec": 6.0,
                "tile_dir": TILE_DIR, "out_tif": f"{OUT_DIR}/cop90m_wg14_6s.tif"},
}


def tile_name(lat_sw, lon_sw):
    """Bucket tile name from the SW-corner integer lat/lon of a 1x1 degree tile."""
    ns = f"N{lat_sw:02d}" if lat_sw >= 0 else f"S{-lat_sw:02d}"
    ew = f"E{lon_sw:03d}" if lon_sw >= 0 else f"W{-lon_sw:03d}"
    return f"Copernicus_DSM_COG_30_{ns}_00_{ew}_00_DEM"


def load_tile_list(cfg):
    """Return the set of existing tile names (cached download of tileList.txt)."""
    cache = os.path.join(cfg["tile_dir"], "tileList.txt")
    if not os.path.exists(cache):
        urllib.request.urlretrieve(f"{BASE_URL}/tileList.txt", cache)
    with open(cache) as f:
        return {line.strip() for line in f if line.strip()}


def fetch_tiles(cfg):
    """Download all existing tiles intersecting the region box; return local tif paths."""
    os.makedirs(cfg["tile_dir"], exist_ok=True)
    existing = load_tile_list(cfg)
    tifs = []
    n_ocean = n_cached = n_new = 0
    for lat in range(int(np.floor(cfg["south"])), int(np.ceil(cfg["north"]))):
        for lon in range(int(np.floor(cfg["west"])), int(np.ceil(cfg["east"]))):
            name = tile_name(lat, lon)
            if name not in existing:
                n_ocean += 1
                continue
            local = os.path.join(cfg["tile_dir"], f"{name}.tif")
            if os.path.exists(local):
                tifs.append(local)
                n_cached += 1
                continue
            url = f"{BASE_URL}/{name}/{name}.tif"
            try:
                urllib.request.urlretrieve(url, local + ".part")
                os.replace(local + ".part", local)
                tifs.append(local)
                n_new += 1
                print(f"[get ] {name}", flush=True)
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    n_ocean += 1
                else:
                    raise
    print(f"[info] tiles: {n_new} downloaded, {n_cached} cached, {n_ocean} ocean/absent")
    return tifs


def build_mosaic(tifs, cfg):
    """Merge the tiles onto a uniform out_res_arcsec grid over the region bounds."""
    res = cfg["out_res_arcsec"] / 3600.0
    srcs = [rasterio.open(t) for t in tifs]
    bounds = (cfg["west"], cfg["south"], cfg["east"], cfg["north"])
    arr, transform = rio_merge(
        srcs, bounds=bounds, res=(res, res), resampling=Resampling.bilinear
    )
    profile = {
        "driver": "GTiff",
        "dtype": "float32",
        "count": 1,
        "height": arr.shape[1],
        "width": arr.shape[2],
        "crs": srcs[0].crs,
        "transform": transform,
        "compress": "lzw",
        "tiled": True,
        "bigtiff": "if_safer",
    }
    for s in srcs:
        s.close()
    with rasterio.open(cfg["out_tif"], "w", **profile) as dst:
        dst.write(arr[0].astype("float32"), 1)
    print(f"[out ] {cfg['out_tif']}  shape {arr.shape[1:]},  bounds {bounds},  res {cfg['out_res_arcsec']}\"")


def main():
    """Download the tiles of the region named on the command line and merge them into one GeoTIFF."""
    if len(sys.argv) != 2 or sys.argv[1] not in REGIONS:
        raise SystemExit(f"usage: download_copdem.py REGION\nregions: {', '.join(REGIONS)}")
    cfg = REGIONS[sys.argv[1]]
    tifs = fetch_tiles(cfg)
    if not tifs:
        raise SystemExit("no land tiles in the requested box")
    build_mosaic(tifs, cfg)


if __name__ == "__main__":
    main()
