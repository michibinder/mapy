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
    "z0_comment": "the PMAP default roughness length",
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
    "icenatl800m": {
        **COMMON,
        "proj4": "+proj=lcc +lat_0=64.24 +lon_0=-9.05 +lat_1=59.25 +lat_2=67.75 +x_0=0 +y_0=0 +datum=WGS84 +units=m",
        "mosaic": str(DEM_DIR / "cop90m_icenatl_3s.tif"),
        "center_xy_m": (0.0, 0.0),
        "dx": 800.0,
        "nx": 2760,
        "ny": 1456,
        "coarsen": "mean",
        "out": str(TOPO_DIR / "icenatl_0800m_2760x1456_meanorog.nc"),
        "out_z0": str(TOPO_DIR / "icenatl_z0_0800m_2760x1456_meanorog_z01.nc"),
    },
    "norway600m": {
        **COMMON,
        "proj4": "+proj=lcc +lat_0=61.25 +lon_0=8.3 +lat_1=59.25 +lat_2=63.25 +x_0=0 +y_0=0 +datum=WGS84 +units=m",
        "mosaic": str(DEM_DIR / "cop90m_norway_3s.tif"),
        "center_xy_m": (0.0, 0.0),
        "dx": 600.0,
        "nx": 1568,
        "ny": 1808,
        "coarsen": "mean",
        "out": str(TOPO_DIR / "norway_0600m_1568x1808_meanorog.nc"),
        "out_z0": str(TOPO_DIR / "norway_z0_0600m_1568x1808_meanorog_z01.nc"),
    },
    "svalbard900m": {
        **COMMON,
        "proj4": "+proj=lcc +lat_0=78 +lon_0=9 +lat_1=76 +lat_2=80 +x_0=5800 +y_0=113600 +datum=WGS84 +units=m",
        "mosaic": str(DEM_DIR / "cop90m_svalbard_6s.tif"),
        "center_xy_m": (0.0, 0.0),
        "dx": 900.0,
        "nx": 1136,
        "ny": 1312,
        "coarsen": "mean",
        "out": str(TOPO_DIR / "svalbard_0900m_1136x1312_meanorog.nc"),
        "out_z0": str(TOPO_DIR / "svalbard_z0_0900m_1136x1312_meanorog_z01.nc"),
    },
    "kiruna800m": {
        **COMMON,
        "proj4": "+proj=lcc +lat_0=68 +lon_0=6.41 +lat_1=66 +lat_2=70 +x_0=-65900 +y_0=-108500 +datum=WGS84 +units=m",
        "mosaic": str(DEM_DIR / "cop90m_kiruna_6s.tif"),
        "center_xy_m": (0.0, 0.0),
        "dx": 800.0,
        "nx": 2268,
        "ny": 1332,
        "coarsen": "mean",
        "out": str(TOPO_DIR / "kiruna_0800m_2268x1332_meanorog.nc"),
        "out_z0": str(TOPO_DIR / "kiruna_z0_0800m_2268x1332_meanorog_z01.nc"),
    },
    "wg10800m": {
        **COMMON,
        "proj4": "+proj=lcc +lat_0=70 +lon_0=4 +lat_1=65.75 +lat_2=74.25 +x_0=111700 +y_0=2200 +datum=WGS84 +units=m",
        "mosaic": str(DEM_DIR / "cop90m_wg10_6s.tif"),
        "center_xy_m": (0.0, 0.0),
        "dx": 800.0,
        "nx": 2040,
        "ny": 1856,
        "coarsen": "mean",
        "out": str(TOPO_DIR / "wg10_0800m_2040x1856_meanorog.nc"),
        "out_z0": str(TOPO_DIR / "wg10_z0_0800m_2040x1856_meanorog_z01.nc"),
    },
    "wg04500m": {
        **COMMON,
        "proj4": "+proj=lcc +lat_0=48 +lon_0=11.5 +lat_1=45 +lat_2=51 +x_0=400 +y_0=-6900 +datum=WGS84 +units=m",
        "mosaic": str(DEM_DIR / "cop90m_alps_3s.tif"),
        "center_xy_m": (0.0, 0.0),
        "dx": 500.0,
        "nx": 2360,
        "ny": 1608,
        "coarsen": "mean",
        "out": str(TOPO_DIR / "wg04_0500m_2360x1608_meanorog.nc"),
        "out_z0": str(TOPO_DIR / "wg04_z0_0500m_2360x1608_meanorog_z01.nc"),
    },
    "wg04800m": {
        **COMMON,
        "proj4": "+proj=lcc +lat_0=48 +lon_0=11.5 +lat_1=45 +lat_2=51 +x_0=1100 +y_0=61400 +datum=WGS84 +units=m",
        "mosaic": str(DEM_DIR / "cop90m_alps_3s.tif"),
        "center_xy_m": (0.0, 0.0),
        "dx": 800.0,
        "nx": 1896,
        "ny": 1200,
        "coarsen": "mean",
        "out": str(TOPO_DIR / "wg04_0800m_1896x1200_meanorog.nc"),
        "out_z0": str(TOPO_DIR / "wg04_z0_0800m_1896x1200_meanorog_z01.nc"),
    },
    "wg05800m": {
        **COMMON,
        "proj4": "+proj=lcc +lat_0=43.5 +lon_0=12 +lat_1=40.5 +lat_2=46.5 +x_0=12300 +y_0=-29300 +datum=WGS84 +units=m",
        "mosaic": str(DEM_DIR / "cop90m_italy_3s.tif"),
        "center_xy_m": (0.0, 0.0),
        "dx": 800.0,
        "nx": 1560,
        "ny": 1452,
        "coarsen": "mean",
        "out": str(TOPO_DIR / "wg05_0800m_1560x1452_meanorog.nc"),
        "out_z0": str(TOPO_DIR / "wg05_z0_0800m_1560x1452_meanorog_z01.nc"),
    },
    "wg12800m": {
        **COMMON,
        "proj4": "+proj=lcc +lat_0=71 +lon_0=14.5 +lat_1=68 +lat_2=74 +x_0=153600 +y_0=-2200 +datum=WGS84 +units=m",
        "mosaic": str(DEM_DIR / "cop90m_svalbard_6s.tif"),
        "center_xy_m": (0.0, 0.0),
        "dx": 800.0,
        "nx": 2420,
        "ny": 1516,
        "coarsen": "mean",
        "out": str(TOPO_DIR / "wg12_0800m_2420x1516_meanorog.nc"),
        "out_z0": str(TOPO_DIR / "wg12_z0_0800m_2420x1516_meanorog_z01.nc"),
    },
    "greenland800m": {
        **COMMON,
        "proj4": "+proj=lcc +lat_0=71 +lon_0=-16.5 +lat_1=68 +lat_2=74 +x_0=30300 +y_0=-62600 +datum=WGS84 +units=m",
        "mosaic": str(DEM_DIR / "cop90m_greenland_6s.tif"),
        "center_xy_m": (0.0, 0.0),
        "dx": 800.0,
        "nx": 2448,
        "ny": 1380,
        "coarsen": "mean",
        "out": str(TOPO_DIR / "greenland_0800m_2448x1380_meanorog.nc"),
        "out_z0": str(TOPO_DIR / "greenland_z0_0800m_2448x1380_meanorog_z01.nc"),
    },
    "wg13800m": {
        **COMMON,
        "proj4": "+proj=lcc +lat_0=65 +lon_0=16 +lat_1=62 +lat_2=68 +x_0=63700 +y_0=38900 +datum=WGS84 +units=m",
        "mosaic": str(DEM_DIR / "cop90m_wg10_6s.tif"),
        "center_xy_m": (0.0, 0.0),
        "dx": 800.0,
        "nx": 2048,
        "ny": 1432,
        "coarsen": "mean",
        "out": str(TOPO_DIR / "wg13_0800m_2048x1432_meanorog.nc"),
        "out_z0": str(TOPO_DIR / "wg13_z0_0800m_2048x1432_meanorog_z01.nc"),
    },
    "wg14800m": {
        **COMMON,
        "proj4": "+proj=lcc +lat_0=71 +lon_0=-16.5 +lat_1=68 +lat_2=74 +x_0=30300 +y_0=-62600 +datum=WGS84 +units=m",
        "mosaic": str(DEM_DIR / "cop90m_wg14_6s.tif"),
        "center_xy_m": (297600.0, 100400.0),
        "dx": 800.0,
        "nx": 3192,
        "ny": 1715,
        "coarsen": "mean",
        "out": str(TOPO_DIR / "wg14_0800m_3192x1715_meanorog.nc"),
        "out_z0": str(TOPO_DIR / "wg14_z0_0800m_3192x1715_meanorog_z01.nc"),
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
