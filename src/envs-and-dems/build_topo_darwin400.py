"""Build the 400 m full-orography topo (+ matching z0) for the darwin 400 m nest.

Exact 400 m twin of build_topo_darwin800.py: same GLO-90 mosaic, same projection,
same block-max + gaussian pipeline, same SAM-frame output coordinates -- only dx and
nx/ny change.  Written 2026-08-07 because the pre-existing
`darwin_0400m_2048_ifs9km.nc` is derived from the IFS 9 km orography, i.e. SMOOTHER
than the 4 km big brother's own cop90m terrain: nesting a 400 m child on it would
resolve LESS terrain than its parent, defeating the purpose of the refinement.

Grid: nx=2040, ny=1528, dx=400 m, centred on CENTER_SAM_XY_M = (-114, -32) km, the
same centre as the 800 m nest (and as the ifs9km 400 m domain -- verified from its
coordinate metadata: its x/y are PROJECTION km whose centre (100.2, -346.6) km equals
the 800 m file's center_x_m/center_y_m attrs).  Footprint in SAM-frame km:
    x in [-521.8, 293.8], y in [-337.4, 273.4]
which the child config MUST reproduce in metres -- PMAP's orography.from_file reads
the `orog` array BY INDEX and ignores the file's own x/y, so domain placement lives
entirely in the yml.

nx/ny are NOT the round 2048/1536: the domain must sit STRICTLY INSIDE the big
brother's cube_0 (cell centres x -522..294 km, y -338..274 km) or the nest generator
would extrapolate at the edges -- 2040/1528 leave a 200 m margin on every side and
stay divisible by 8 for the MPI decomposition.

Also writes the roughness-length file with the established recipe (land orog > 1 m ->
0.1 m, the PMAP default, sea 2e-4 m), the 400 m twin of
darwin_0800m_z0_1020x764_z01.nc.

    module load Stages/2026 GCC/14.3.0 Python/3.13.5 netCDF
    .../venvs/post-venv/bin/python build_topo_darwin400.py
"""

import os as _os

import numpy as np
from pmaputils.preprocessing.topography import OROGRAPHY, ROUGHNESS, roughness_length, smooth_gaussian

from build_topo_darwin800 import CENTER_SAM_XY_M, CORAL_PROJ_XY_M, sam_frame_dataset
from build_topo_nest import Z0_CLASSES, Z0_LAND, Z0_OROG_THRESHOLD_M, Z0_SEA, block_max_from_mosaic, grid_of

if _os.path.isdir("/e/project1/gwturb"):  # JUPITER (JSC)
    _DATA = "/e/project1/gwturb/binder5/mapy/data"
    _MOSAIC = f"{_DATA}/dems/cop90m_nest800_3s.tif"  # built by download_copdem.py
else:  # Levante (DKRZ)
    _DATA = "/work/bd0620/b309199/mapy/data"
    _MOSAIC = f"{_DATA}/dems/cop90m_ssa.tif"

CONFIG = {
    "mosaic": _MOSAIC,
    "proj4": "+proj=lcc +lat_0=-51 +lon_0=-71 +lat_1=-49 +lat_2=-53 +x_0=0 +y_0=0 "
             "+ellps=aust_SA +units=m +no_defs +type=crs",
    "center_xy_m": (
        CORAL_PROJ_XY_M[0] + CENTER_SAM_XY_M[0],
        CORAL_PROJ_XY_M[1] + CENTER_SAM_XY_M[1],
    ),
    "dx": 400.0,
    "nx": 2040,
    "ny": 1528,
    "smooth_cutoff_dx": 2.0,
    "chunk_rows": 1000,
    "out": f"{_DATA}/pmap-topos/darwin_0400m_2040x1528_fullorog.nc",
    "out_z0": f"{_DATA}/pmap-topos/darwin_0400m_z0_2040x1528_z01.nc",
}


def main():
    """Build the 400 m block-max orography and its z0 file in the SAM frame."""
    cfg = CONFIG
    z = smooth_gaussian(block_max_from_mosaic(cfg), cfg["smooth_cutoff_dx"])

    common = {"source": cfg["mosaic"]}
    ds = sam_frame_dataset(cfg, OROGRAPHY, z, {
        **common,
        "coarsen": "block-max",
        "taper_inset_km": "None (full orography for cube-driven nesting)",
        "smoothing": f"gaussian, cutoff {cfg['smooth_cutoff_dx']}*dx",
    })
    ds.to_netcdf(cfg["out"])
    x_sam, y_sam = ds.x.values, ds.y.values
    ix, iy = np.unravel_index(np.argmax(z), z.shape)
    print(f"[out ] {cfg['out']}  orog {z.shape}, max {z.max():.0f} m "
          f"at x={x_sam[ix]:.1f} km, y={y_sam[iy]:.1f} km")
    print(f"       x {x_sam[0]:.1f} .. {x_sam[-1]:.1f} km, y {y_sam[0]:.1f} .. {y_sam[-1]:.1f} km "
          f"-> yml xmin {x_sam[0]*1e3:.0f} xmax {x_sam[-1]*1e3:.0f} "
          f"ymin {y_sam[0]*1e3:.0f} ymax {y_sam[-1]*1e3:.0f}")

    z0 = roughness_length(grid_of(cfg), z, Z0_CLASSES)
    sam_frame_dataset(cfg, ROUGHNESS, z0, {
        **common,
        "note": (f"roughness length: land (orog>{Z0_OROG_THRESHOLD_M:g}m) {Z0_LAND} m "
                 f"(the PMAP default), sea {Z0_SEA}"),
    }).to_netcdf(cfg["out_z0"])
    land = 100.0 * (z0 > Z0_SEA).mean()
    print(f"[out ] {cfg['out_z0']}  z0 land {Z0_LAND} m / sea {Z0_SEA} m ({land:.1f}% land)")


if __name__ == "__main__":
    main()
