"""Build the 800 m orography for the darwin nest inside the sam domain.

Companion of build_topo_nest.py (imports its block-max binning): same GLO-90
projection pipeline, but on the 800 m little-brother grid of the ERA5-driven
nesting chain (sam 4 km -> darwin 800 m). Full orography: no IFS fill, no
northern cutoff, no edge taper (the lateral absorbers relax toward the
big-brother cube fields, which themselves contain terrain-forced flow).

Grid: nx=1020, ny=764, dx=800 m, centred on the cube_0 centre (the darwin
400 m domain centre). Output coordinates are SAM-FRAME km (origin = CORAL,
like the big-brother run), matching the cube's xcr/ycr, i.e.
x in [-521.6, 293.6] km, y in [-337.2, 273.2] km.

Coarsening is a CLI argument and the two write to DIFFERENT files, mirroring
build_topo_nest.py:
    (default)  block-max  -> darwin_0800m_1020x764_fullorog.nc
    "mean"     block-mean -> darwin_0800m_1020x764_meanorog.nc

A child must be built with the SAME coarsening as its big brother, otherwise the
nest re-introduces the envelope orography the 4 km run was rebuilt to remove, and
the terrain the child resolves disagrees with the terrain its BC cube was made on.

    /home/b/b309199/venvs/post-venv/bin/python build_topo_darwin800.py [mean]
"""

import os as _os

import numpy as np
from pmaputils.preprocessing.topography import OROGRAPHY, ROUGHNESS, field_dataset, roughness_length, smooth_gaussian

from build_topo_nest import (Z0_CLASSES, Z0_LAND, Z0_OROG_THRESHOLD_M, Z0_SEA,
                             block_max_from_mosaic, block_mean_from_mosaic, grid_of)

CORAL_PROJ_XY_M = (214000.0, -315000.0)
CENTER_SAM_XY_M = (-114000.0, -32000.0)
SAM_FRAME = "sam-local km (origin = CORAL proj (214000, -315000) m)"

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
    "dx": 800.0,
    "nx": 1020,
    "ny": 764,
    "smooth_cutoff_dx": 2.0,
    "chunk_rows": 1000,
    "out": f"{_DATA}/pmap-topos/darwin_0800m_1020x764_fullorog.nc",
    "out_mean": f"{_DATA}/pmap-topos/darwin_0800m_1020x764_meanorog.nc",
    # the land mask is orog > 1 m, so a new orography needs its own z0 file; the VALUE
    # stays 0.5 m so that orography is the single variable under test
    "out_z0_mean": f"{_DATA}/pmap-topos/darwin_0800m_z0_1020x764_meanorog_z01.nc",
}


def sam_frame_dataset(cfg, name, values, attrs):
    """Field of the cfg grid as pmaputils writes it, on SAM-frame km axes (origin CORAL), with the frame named."""
    grid = grid_of(cfg)
    return field_dataset(grid, name, values, {"coordinate_frame": SAM_FRAME, **attrs}).assign_coords(
        x=CENTER_SAM_XY_M[0] / 1000.0 + grid.x_km, y=CENTER_SAM_XY_M[1] / 1000.0 + grid.y_km)


def main(argv=()):
    """Build the 800 m orography (block-max, or block-mean with its z0 file when argv holds 'mean') in the SAM frame."""
    how = "mean" if "mean" in argv else "max"
    cfg = CONFIG
    z = block_mean_from_mosaic(cfg) if how == "mean" else block_max_from_mosaic(cfg)
    out_path = cfg["out_mean"] if how == "mean" else cfg["out"]

    z = smooth_gaussian(z, cfg["smooth_cutoff_dx"])

    ds = sam_frame_dataset(cfg, OROGRAPHY, z, {
        "source": cfg["mosaic"],
        "coarsen": f"block-{how}",
        "taper_inset_km": "None (full orography for cube-driven nesting)",
        "smoothing": f"gaussian, cutoff {cfg['smooth_cutoff_dx']}*dx",
    })
    ds.to_netcdf(out_path)
    ix, iy = np.unravel_index(np.argmax(z), z.shape)
    print(
        f"[out ] {out_path}  orog {z.shape}, max {z.max():.0f} m "
        f"at x={ds.x.values[ix]:.1f} km, y={ds.y.values[iy]:.1f} km"
    )

    if how == "mean":
        z0 = roughness_length(grid_of(cfg), z, Z0_CLASSES)
        sam_frame_dataset(cfg, ROUGHNESS, z0, {
            "note": (f"roughness length: land (orog>{Z0_OROG_THRESHOLD_M:g}m) "
                     f"{Z0_LAND} m, sea {Z0_SEA}; from "
                     f"{out_path.rsplit('/', 1)[-1]}"),
        }).to_netcdf(cfg["out_z0_mean"])
        print(f"[out ] {cfg['out_z0_mean']}  z0 land {Z0_LAND} m / sea {Z0_SEA} m "
              f"({100.0 * (z0 > Z0_SEA).mean():.2f}% land)")


if __name__ == "__main__":
    import sys
    main(sys.argv[1:])
