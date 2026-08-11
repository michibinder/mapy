"""Build the IFS-fill darwin topo (`darwin_<dx>m_<nx>_ifs9km.nc`) at any resolution.

Script version of the `region = "darwin"` path of dem_patagonia.ipynb, which produced
`darwin_0400m_2048_ifs9km.nc` (the topo of the 400 m CORAL-T production run). Same four
steps, in the same order:

  1. block-max of every COP-90 pixel onto the model grid (shared with build_topo_nest.py)
  2. IFS fill: z = max(z, gaussian_lowpass(z, lambda=9 km)) -- valleys filled to the ~9 km
     IFS level while the real peaks survive
  3. edge taper: terrain kept only inside xcut/ycut, 5th-order transition to 0 over 2*wtrans
  4. smoothing to a differentiable field, Gaussian with a 2*dx half-power cutoff

Unlike the notebook the grid is NOT re-derived from the mosaic extent (that made the frame
depend on which mosaic was on disk). It is taken from the existing 400 m topo, so every
resolution lands on the same domain centre and the model-frame positions of CORAL
(114.0, 35.2 km) and Mt Darwin (-8.8, -62.4 km) are unchanged.

    module load Stages/2026 GCC/14.3.0 Python/3.13.5
    .../venvs/post-venv/bin/python build_topo_darwin_ifs.py 200      # -> 4096 x 3072
    .../venvs/post-venv/bin/python build_topo_darwin_ifs.py 400 --check   # rebuild + verify
"""

import sys

import numpy as np
import scipy.ndimage
import xarray as xr

from build_topo_nest import block_max_from_mosaic, tf

DATA = "/e/project1/gwturb/binder5/mapy/data"
MOSAIC = f"{DATA}/dems/cop90m_nest800_3s.tif"          # COP-90 (3"), lon -80..-60, lat -58..-45
PROJ4 = ("+proj=lcc +lat_0=-51 +lon_0=-71 +lat_1=-49 +lat_2=-53 +x_0=0 +y_0=0 "
         "+ellps=aust_SA +units=m +no_defs +type=crs")
REFERENCE = f"{DATA}/pmap-topos/darwin_0400m_2048_ifs9km.nc"   # defines the frame

LAMBDA_IFS = 9000.0        # m, IFS effective resolution
SIGMA_FACTOR = 5.336       # Gaussian half-power at LAMBDA_IFS
SMOOTH_CUTOFF_DX = 2.0     # final smoothing cutoff, in units of dx
XCUT_KM = (-172.0, 360.0)  # terrain window (projection km), as in the notebook
YCUT_KM = (-520.0, -176.0)
WTRANS_KM = 20.0           # half-width of the taper transition


def frame_centre_km():
    """Domain centre of the reference 400 m topo, in projection km."""
    with xr.open_dataset(REFERENCE) as ds:
        x, y = np.asarray(ds["x"].values), np.asarray(ds["y"].values)
    return 0.5 * (x[0] + x[-1]), 0.5 * (y[0] + y[-1])


def taper_1d(coord_km, cut_km, wtrans_km):
    """1 inside `cut`, 5th-order transition to 0 across +/- wtrans of each edge."""
    lo, hi = cut_km
    prof = np.ones(coord_km.size)
    prof[coord_km <= lo - wtrans_km] = 0.0
    prof[coord_km >= hi + wtrans_km] = 0.0
    rising = (coord_km > lo - wtrans_km) & (coord_km < lo + wtrans_km)
    falling = (coord_km > hi - wtrans_km) & (coord_km < hi + wtrans_km)
    prof[rising] = tf((coord_km[rising] - (lo - wtrans_km)) / (2 * wtrans_km))
    prof[falling] = 1.0 - tf((coord_km[falling] - (hi - wtrans_km)) / (2 * wtrans_km))
    return prof


def build(dx, nx, ny, out):
    cx_km, cy_km = frame_centre_km()
    cfg = {
        "mosaic": MOSAIC,
        "proj4": PROJ4,
        "center_xy_m": (cx_km * 1000.0, cy_km * 1000.0),
        "dx": float(dx),
        "nx": int(nx),
        "ny": int(ny),
        "chunk_rows": 1000,
    }
    x_km = cx_km + (np.arange(nx) - (nx - 1) / 2.0) * dx / 1000.0
    y_km = cy_km + (np.arange(ny) - (ny - 1) / 2.0) * dx / 1000.0
    print(f"[grid] dx {dx} m, {nx} x {ny}, x {x_km[0]:.1f}..{x_km[-1]:.1f} km, "
          f"y {y_km[0]:.1f}..{y_km[-1]:.1f} km (centre {cx_km:.2f}, {cy_km:.2f})")

    z = block_max_from_mosaic(cfg).astype(np.float64)      # (nx, ny), x-major

    sigma_ifs = (LAMBDA_IFS / SIGMA_FACTOR) / dx
    z_lp = scipy.ndimage.gaussian_filter(z, sigma_ifs)
    z = np.maximum(z_lp, z)
    print(f"[ifs ] lambda={LAMBDA_IFS:.0f} m -> sigma={sigma_ifs:.2f} px "
          f"({sigma_ifs * dx:.0f} m); peaks via max(lowpass, real)")

    z *= taper_1d(x_km, XCUT_KM, WTRANS_KM)[:, None]
    z *= taper_1d(y_km, YCUT_KM, WTRANS_KM)[None, :]

    sigma = SMOOTH_CUTOFF_DX / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    z = scipy.ndimage.gaussian_filter(z, sigma)
    print(f"[smth] cutoff {SMOOTH_CUTOFF_DX:g}*dx -> sigma {sigma:.4f} px")

    ds = xr.Dataset(
        {"orog": (("x", "y"), z)},
        coords={"x": x_km, "y": y_km},
        attrs={
            "proj4": PROJ4,
            "dx_m": float(dx),
            "source": MOSAIC,
            "coarsen": "block-max",
            "ifs_fill": f"max(z, gaussian_lowpass(z, lambda={LAMBDA_IFS:.0f} m))",
            "taper": f"xcut {XCUT_KM} km, ycut {YCUT_KM} km, wtrans {WTRANS_KM} km",
            "smoothing": f"gaussian, cutoff {SMOOTH_CUTOFF_DX:g}*dx",
            "frame": f"projection km, centre from {REFERENCE}",
            "recipe": "script port of dem_patagonia.ipynb (region=darwin)",
        },
    )
    ds.to_netcdf(out)
    ix, iy = np.unravel_index(np.argmax(z), z.shape)
    print(f"[out ] {out}  orog {z.shape}, max {z.max():.0f} m at "
          f"x={x_km[ix]:.1f} km, y={y_km[iy]:.1f} km")
    return ds


def main():
    dx = float(sys.argv[1]) if len(sys.argv) > 1 else 200.0
    nx = int(round(2048 * 400.0 / dx))            # 400 m -> 2048, 200 m -> 4096
    ny = int(3 * nx / 4)
    check = "--check" in sys.argv
    tag = f"{int(dx):04d}m_{nx}"
    out = f"{DATA}/pmap-topos/darwin_{tag}_ifs9km{'_check' if check else ''}.nc"
    ds = build(dx, nx, ny, out)

    if check:
        with xr.open_dataset(REFERENCE) as ref:
            a = np.asarray(ref["orog"].values)
        b = np.asarray(ds["orog"].values)
        d = b - a
        print(f"[chk ] vs {REFERENCE}\n"
              f"       max {a.max():.1f} (ref) vs {b.max():.1f} (new) m\n"
              f"       mean {a.mean():.3f} vs {b.mean():.3f} m | "
              f"rms diff {np.sqrt((d ** 2).mean()):.3f} m | max|diff| {np.abs(d).max():.1f} m\n"
              f"       corr {np.corrcoef(a.ravel(), b.ravel())[0, 1]:.6f}")


if __name__ == "__main__":
    main()
