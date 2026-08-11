"""Build a PMAP GRID_FILE (topo + zcr template) for a NEW vertical grid.

build_background_3d.py interpolates the ERA5+JAWARA background onto the run's terrain-
following levels read from a GRID_FILE, and PMAP interpolates NOTHING when it reads the
resulting input_<N>.nc.  So every change of the run's vertical grid needs a matching
GRID_FILE -- otherwise the BC files silently live on the wrong levels.

This script makes one by combining
  * the HORIZONTAL fields and projection metadata of an existing topo file
    (x/y, x_m/y_m, xcr/ycr, orog, and the proj4 / center_x_m / center_y_m attrs), with
  * the VERTICAL coordinate (z, zcr) taken from a PMAP dummy run's data_0.nc, i.e. from
    the model itself -- so the levels are exactly the ones the run will build.

Usage:
    python build_gridfile_zcr.py TOPO_NC DUMMY_DATA_NC OUT_NC

e.g. (sam 4 km, new 120 km / nz 591 grid)
    python build_gridfile_zcr.py \
        .../pmap-topos/sam_4000m_1100x900_fullorog.nc \
        /e/scratch/gwturb/binder5/sam_180616_4km_dummy_z120/data_0.nc \
        .../pmap-topos/sam_4000m_1100x900_fullorog_z120.nc
"""

import sys

import numpy as np
import xarray as xr

# GridTemplate (build_background_3d.py) needs exactly these:
NEEDED_VARS = ("x_m", "y_m", "xcr", "ycr", "zcr", "z")
NEEDED_ATTRS = ("proj4", "center_x_m", "center_y_m")


def main(topo_path: str, dummy_path: str, out_path: str) -> None:
    topo = xr.open_dataset(topo_path)
    dummy = xr.open_dataset(dummy_path, decode_times=False)

    for a in NEEDED_ATTRS:
        if a not in topo.attrs:
            sys.exit(f"ERROR: topo file lacks the '{a}' attribute -- cannot serve as GRID_FILE.")
    if "orog" not in topo.variables:
        sys.exit("ERROR: topo file lacks 'orog'.")
    if "zcr" not in dummy.variables:
        sys.exit("ERROR: dummy data file has no 'zcr'.")

    # A freshly built topo (build_topo_nest.py) carries only `orog` on x/y in km; the older
    # pmap-topos files are previously merged GRID_FILEs and already have these.  Both missing
    # pieces are orography-INDEPENDENT, so they can be recovered rather than demanded:
    #   x_m/y_m  = the x/y coordinate in metres (build_topo_nest writes x/y in km)
    #   xcr/ycr  = the model's own horizontal curvilinear coords, i.e. the dummy's
    # (verified equal to the old sam template to 1e-6 for the 4 km grid).
    horiz = {}
    for v, c in (("x_m", "x"), ("y_m", "y")):
        if v in topo.variables:
            horiz[v] = topo[v]
        else:
            horiz[v] = xr.DataArray(np.asarray(topo[c].values, dtype="float64") * 1000.0,
                                    dims=(c,))
            print(f"[i] topo has no '{v}' -- derived from the '{c}' coordinate (km -> m)")
    for v in ("xcr", "ycr"):
        if v in topo.variables:
            horiz[v] = topo[v]
        elif v in dummy.variables:
            horiz[v] = xr.DataArray(np.asarray(dummy[v].values, dtype="float64"), dims=("x", "y"))
            print(f"[i] topo has no '{v}' -- taken from the dummy run")
        else:
            sys.exit(f"ERROR: neither topo nor dummy provides '{v}'.")

    # the two must describe the same horizontal grid
    if (topo.sizes["x"], topo.sizes["y"]) != (dummy.sizes["x"], dummy.sizes["y"]):
        sys.exit(f"ERROR: horizontal size mismatch topo {topo.sizes['x']}x{topo.sizes['y']} "
                 f"vs dummy {dummy.sizes['x']}x{dummy.sizes['y']}.")
    for v in ("xcr", "ycr"):
        a = np.asarray(horiz[v].values).ravel()
        b = np.asarray(dummy[v].values).ravel()
        if a.shape == b.shape and not np.allclose(a, b, atol=1e-6):
            sys.exit(f"ERROR: '{v}' differs between topo and dummy -- different horizontal grids.")

    zcr = dummy["zcr"]
    if "time" in zcr.dims:
        zcr = zcr.isel(time=0)
    zcr = zcr.transpose("x", "y", "z")
    nz = zcr.sizes["z"]

    out = xr.Dataset(
        {
            "orog": topo["orog"],
            "x_m": horiz["x_m"],
            "y_m": horiz["y_m"],
            "xcr": horiz["xcr"],
            "ycr": horiz["ycr"],
            "zcr": (("x", "y", "z"), np.asarray(zcr.values, dtype="float64")),
        },
        coords={
            "x": topo["x"],
            "y": topo["y"],
            "z": np.asarray(dummy["z"].values, dtype="float64"),
        },
    )
    out.attrs.update(topo.attrs)
    out.attrs["grid_source"] = f"zcr from {dummy_path}; horizontal fields/attrs from {topo_path}"
    out.attrs["nz"] = nz
    out.to_netcdf(out_path)

    z1d = np.asarray(zcr.isel(x=zcr.sizes["x"] // 2, y=zcr.sizes["y"] // 2).values)
    dz = np.diff(z1d)
    print(f"wrote {out_path}")
    print(f"  dims  : x={out.sizes['x']} y={out.sizes['y']} z={nz}")
    print(f"  zcr   : {z1d.min():.0f} .. {z1d.max():.0f} m (column centre)")
    print(f"  dz    : {dz[0]:.0f} m at the surface, {dz[-1]:.0f} m at the top, "
          f"peak ratio {np.max(dz[1:] / dz[:-1]):.3f}")
    print(f"  attrs : {', '.join(NEEDED_ATTRS)} present")
    topo.close()
    dummy.close()


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2], sys.argv[3])
