"""Locate the virtual-lidar column with the strongest temperature signal in a cube.

For every horizontal point of cube_<N>.nc at a target altitude, computes the peak-to-trough
temperature amplitude over time, T = theta_total * exner_total, and reports the maximum. The
search is restricted to points at least `margin` from the cube edge so cube_lid.py's 20 km
animation window fits around the result without being clamped.

    python find_lidar_hotspot.py SIMULATION [--cube N] [--zkm 57] [--tstride 4]
"""

import argparse

import numpy as np
import netCDF4 as nc

SCRATCH = "/e/scratch/gwturb/binder5"
HALF_WINDOW = 10000.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("simulation")
    ap.add_argument("--cube", type=int, default=0)
    ap.add_argument("--zkm", type=float, default=57.0)
    ap.add_argument("--tstride", type=int, default=4)
    ap.add_argument("--margin", type=float, default=HALF_WINDOW)
    a = ap.parse_args()

    path = f"{SCRATCH}/{a.simulation}/cube_{a.cube}.nc"
    d = nc.Dataset(path)
    x = np.asarray(d["x"][:], dtype=float)
    y = np.asarray(d["y"][:], dtype=float)
    t = np.asarray(d["time"][:], dtype=float)
    zcr = np.asarray(d["zcr"][x.size // 2, y.size // 2, :], dtype=float)   # interior column
    k = int(np.abs(zcr - a.zkm * 1000.0).argmin())
    valid = np.flatnonzero(np.isfinite(t))
    sel = valid[:: a.tstride]
    print(f"{path}\n  {x.size} x {y.size} x {zcr.size}, {t.size} records ({valid.size} valid)")
    print(f"  z index {k} = {zcr[k]:.0f} m for target {a.zkm} km | using {sel.size} time steps "
          f"(stride {a.tstride}) from t={t[sel[0]]:.0f} to {t[sel[-1]]:.0f} s", flush=True)

    tmin = np.full((x.size, y.size), np.inf, dtype=np.float32)
    tmax = np.full((x.size, y.size), -np.inf, dtype=np.float32)
    for n, it in enumerate(sel):
        temp = (np.asarray(d["theta_total"][it, :, :, k], dtype=np.float32)
                * np.asarray(d["exner_total"][it, :, :, k], dtype=np.float32))
        np.minimum(tmin, temp, out=tmin)
        np.maximum(tmax, temp, out=tmax)
        if n % 10 == 0:
            print(f"    {n + 1}/{sel.size}", flush=True)
    amp = tmax - tmin

    inside = ((x[:, None] >= x.min() + a.margin) & (x[:, None] <= x.max() - a.margin)
              & (y[None, :] >= y.min() + a.margin) & (y[None, :] <= y.max() - a.margin))
    amp_in = np.where(inside, amp, -np.inf)
    ix, iy = np.unravel_index(np.nanargmax(amp_in), amp.shape)
    print(f"\n  peak-to-trough T amplitude at {zcr[k]/1000:.1f} km:")
    print(f"    max over the whole plane   : {np.nanmax(amp):6.1f} K")
    print(f"    max with a {a.margin/1000:.0f} km margin  : {amp[ix, iy]:6.1f} K "
          f"at x={x[ix]:.0f} m, y={y[iy]:.0f} m")
    print(f"    -> WINDOW_CENTER_OVERRIDES entry: {a.cube}: ({x[ix]:.1f}, {y[iy]:.1f})")


if __name__ == "__main__":
    main()
