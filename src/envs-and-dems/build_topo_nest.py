import sys
from pathlib import Path

import numpy as np
from pmaputils.preprocessing import topography
from pmaputils.preprocessing.topography import (OROGRAPHY, ROUGHNESS, HorizontalGrid, RoughnessClasses,
                                                roughness_length, smooth_gaussian, write_field)

# site-aware: the two trees are mirrored
ON_JUPITER = Path("/e/project1/gwturb").is_dir()
BASE = Path("/e/project1/gwturb/binder5") if ON_JUPITER else Path("/work/bd0620/b309199")

CONFIG = {
    "mosaic": str(BASE / "mapy/data/dems/cop90m_sam_33-71S_115-20W_9s.tif"),
    "proj4": "+proj=lcc +lat_0=-51 +lon_0=-71 +lat_1=-49 +lat_2=-53 +x_0=0 +y_0=0 "
             "+ellps=aust_SA +units=m +no_defs +type=crs",
    "center_xy_m": (214000.0, -315000.0),
    "dx": 4000.0,
    "nx": 1100,
    "ny": 900,
    "taper_inset_km": None,
    "taper_width_km": 50.0,
    "smooth_cutoff_dx": 2.0,
    "chunk_rows": 1000,
    "out": str(BASE / "mapy/data/pmap-topos/sam_4000m_1100x900_fullorog.nc"),
    "out_mean": str(BASE / "mapy/data/pmap-topos/sam_4000m_1100x900_meanorog.nc"),
    "out_z0": str(BASE / "mapy/data/pmap-topos/sam_z0_1100x900_z01.nc"),
    "out_z0_mean": str(BASE / "mapy/data/pmap-topos/sam_z0_1100x900_meanorog_z01.nc"),
    "z0_comment": "the PMAP default roughness length",
}

Z0_LAND = topography.Z0_LAND_M
Z0_SEA = topography.Z0_SEA_M
Z0_OROG_THRESHOLD_M = topography.LAND_THRESHOLD_M
Z0_FILE_TAG = f"_z{Z0_LAND:.1f}".replace(".", "")
Z0_CLASSES = RoughnessClasses(land_threshold_m=Z0_OROG_THRESHOLD_M, z0_land_m=Z0_LAND, z0_sea_m=Z0_SEA)


def tf(zeta):
    """5th-order polynomial transition (0 -> 1), as in dem_patagonia.ipynb."""
    return zeta * zeta * zeta * (10.0 - 15.0 * zeta + 6.0 * zeta * zeta)


def grid_of(cfg):
    """The pmaputils horizontal grid of a cfg dict."""
    return HorizontalGrid(cfg["proj4"], cfg["center_xy_m"][0], cfg["center_xy_m"][1], cfg["dx"], cfg["nx"], cfg["ny"])


def bin_from_mosaic(cfg, how="max"):
    """Per-cell maximum or mean of the DEM mosaic of cfg on its grid (pmaputils.preprocessing.topography)."""
    return topography.bin_from_mosaic(grid_of(cfg), cfg["mosaic"], how, cfg["chunk_rows"])


def block_max_from_mosaic(cfg):
    """Per-cell maximum (kept as a name: build_topo_darwin800.py imports it)."""
    return bin_from_mosaic(cfg, "max")


def block_mean_from_mosaic(cfg):
    """Per-cell arithmetic mean = grid-cell mean elevation."""
    return bin_from_mosaic(cfg, "mean")


def taper_window(coord_km, cut_km, width_km):
    """1 inside cut_km, 5th-order transition to 0 across +/- width_km of each of its edges."""
    lo, hi = cut_km
    w = width_km
    prof = np.ones(coord_km.size)
    prof[coord_km <= lo - w] = 0.0
    prof[coord_km >= hi + w] = 0.0
    rising = (coord_km > lo - w) & (coord_km < lo + w)
    falling = (coord_km > hi - w) & (coord_km < hi + w)
    prof[rising] = tf((coord_km[rising] - (lo - w)) / (2 * w))
    prof[falling] = 1.0 - tf((coord_km[falling] - (hi - w)) / (2 * w))
    return prof


def taper_profile(n, dx_km, inset_km, width_km):
    """1 in the interior, 5th-order transition to 0 within `inset` of each edge."""
    coord = np.arange(n) * dx_km
    return taper_window(coord, (inset_km, coord[-1] - inset_km), width_km)


def write_orog_and_z0(cfg, z, orog_path, z0_path, coarsen):
    """Write the orography file and the derived roughness-length file for the grid in cfg."""
    if not str(z0_path).endswith(f"{Z0_FILE_TAG}.nc"):
        raise SystemExit(f"{z0_path} does not end in {Z0_FILE_TAG}.nc, the tag of the land roughness {Z0_LAND} m "
                         "this builder writes; rename the output")
    grid = grid_of(cfg)
    write_field(orog_path, grid, OROGRAPHY, z, {
        "source": cfg["mosaic"],
        "coarsen": f"block-{coarsen}",
        "taper_inset_km": str(cfg.get("taper_inset_km")),
        "smoothing": f"gaussian, cutoff {cfg['smooth_cutoff_dx']}*dx",
    })
    write_field(z0_path, grid, ROUGHNESS, roughness_length(grid, z, Z0_CLASSES), {
        "note": (f"roughness length: land (orog>{Z0_OROG_THRESHOLD_M:g}m) {Z0_LAND} m "
                 f"({cfg['z0_comment']}), sea {Z0_SEA}; from {Path(orog_path).name}"),
    })


def main():
    """Build the sam orography and z0 file; optional CLI argument 'mean' switches to block-mean."""
    cfg = CONFIG
    how = "mean" if "mean" in [a.lower() for a in sys.argv[1:]] else "max"
    out_path = cfg["out_mean"] if how == "mean" else cfg["out"]
    z0_path = cfg["out_z0_mean"] if how == "mean" else cfg["out_z0"]
    print(f"[cfg ] coarsening = block-{how}  ->  {out_path}")
    if not Path(cfg["mosaic"]).exists():
        raise SystemExit(f"missing DEM mosaic {cfg['mosaic']}")
    z = bin_from_mosaic(cfg, how)

    if cfg["taper_inset_km"] is not None:
        dx_km = cfg["dx"] / 1000.0
        mod_x = taper_profile(cfg["nx"], dx_km, cfg["taper_inset_km"], cfg["taper_width_km"])
        mod_y = taper_profile(cfg["ny"], dx_km, cfg["taper_inset_km"], cfg["taper_width_km"])
        z = z * mod_x[:, None] * mod_y[None, :]

    write_orog_and_z0(cfg, smooth_gaussian(z, cfg["smooth_cutoff_dx"]), out_path, z0_path, how)


if __name__ == "__main__":
    main()
