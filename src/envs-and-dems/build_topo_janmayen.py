import sys
from pathlib import Path

from build_topo_nest import BASE, bin_from_mosaic, smooth_gaussian, write_orog_and_z0

PROJ4 = "+proj=lcc +lat_0=71 +lon_0=-8.5 +lat_1=69 +lat_2=73 +x_0=0 +y_0=0 +datum=WGS84 +units=m"
DEM_DIR = BASE / "mapy/data/dems"
TOPO_DIR = BASE / "mapy/data/pmap-topos"
COMMON = {
    "proj4": PROJ4,
    "smooth_cutoff_dx": 2.0,
    "chunk_rows": 1000,
    "z0_comment": "effective roughness for rugged terrain / unresolved orographic drag",
}

GRIDS = {
    "bb400m": {
        **COMMON,
        "mosaic": str(DEM_DIR / "cop90m_janmayen_3s.tif"),
        "center_xy_m": (-63400.0, -40600.0),
        "dx": 400.0,
        "nx": 1500,
        "ny": 1500,
        "coarsen": "mean",
        "out": str(TOPO_DIR / "janmayen_0400m_1500x1500_meanorog.nc"),
        "out_z0": str(TOPO_DIR / "janmayen_z0_0400m_1500x1500_meanorog_z05.nc"),
    },
    "iceland800m": {
        **COMMON,
        "proj4": "+proj=lcc +lat_0=62 +lon_0=-11.5 +lat_1=60 +lat_2=64 +x_0=0 +y_0=0 +datum=WGS84 +units=m",
        "mosaic": str(DEM_DIR / "cop90m_iceland_bb_3s.tif"),
        "center_xy_m": (-6000.0, -22800.0),
        "dx": 800.0,
        "nx": 2020,
        "ny": 1924,
        "coarsen": "mean",
        "out": str(TOPO_DIR / "iceland_0800m_2020x1924_meanorog.nc"),
        "out_z0": str(TOPO_DIR / "iceland_z0_0800m_2020x1924_meanorog_z05.nc"),
    },
    "iceland500m": {
        **COMMON,
        "proj4": "+proj=lcc +lat_0=60 +lon_0=-19 +lat_1=54 +lat_2=66 +x_0=0 +y_0=0 +datum=WGS84 +units=m",
        "mosaic": str(DEM_DIR / "cop90m_iceland_r3_3s.tif"),
        "center_xy_m": (1250.0, 277750.0),
        "dx": 500.0,
        "nx": 1796,
        "ny": 2464,
        "coarsen": "mean",
        "out": str(TOPO_DIR / "iceland_0500m_1796x2464_meanorog.nc"),
        "out_z0": str(TOPO_DIR / "iceland_z0_0500m_1796x2464_meanorog_z05.nc"),
    },
}


def main():
    """Build the orography, coarsened as the grid entry says, and z0 file for the grid named on the command line."""
    if len(sys.argv) != 2 or sys.argv[1] not in GRIDS:
        raise SystemExit(f"usage: build_topo_janmayen.py GRID\ngrids: {', '.join(GRIDS)}")
    cfg = GRIDS[sys.argv[1]]
    if not Path(cfg["mosaic"]).exists():
        raise SystemExit(f"missing DEM mosaic {cfg['mosaic']}")
    z = smooth_gaussian(bin_from_mosaic(cfg, cfg["coarsen"]), cfg["smooth_cutoff_dx"])
    write_orog_and_z0(cfg, z, cfg["out"], cfg["out_z0"], cfg["coarsen"])


if __name__ == "__main__":
    main()
