"""Build a PMAP orography file for the large nested (sam) domain.

Script counterpart of dem_patagonia.ipynb for the ERA5-driven nest: reads the GLO-90
mosaic (download_copdem.py), projects every DEM pixel into the model's Lambert grid
(same projection as all darwin/patagonia topos), coarsens per cell, tapers the terrain to
zero inside the lateral absorber band (5th-order polynomial, as in the notebook), and
applies the 2*dx Gaussian differentiability filter. Output: `orog` with dims (x, y) and
PMAP-local km coords, ready for pmap.geometry.orography.from_file.

The coarsening is a CLI argument, and the two write to DIFFERENT files:
    (default)  block-max  -> sam_4000m_1100x900_fullorog.nc   (as every existing topo)
    "mean"     block-mean -> sam_4000m_1100x900_meanorog.nc

Block-max is an ENVELOPE orography -- the coarse-GCM trick for standing in for missing
sub-grid drag. At 4 km, with drag_law + z0 already active, it double-counts and over-forces
the mountain wave: measured on the Patagonian Andes, after the same 2*dx Gaussian, it makes
ridge cells +33% taller (1296 -> 1718 m) and raises the terrain amplitude by 1/0.76..1/0.86
across the wave-forcing lambda_x bands. In the 2018-06-16/17 CORAL comparison that pushes
every run to saturation at 36-44 km where the measurement sits at 0.58-0.80, so the wave
breaks ~12 km too low, collapses its own duct by ~50 m/s at 44-52 km, and arrives at the
observed 56 km peak with half the amplitude. Scaling the amplitudes by the measured terrain
ratio (~0.80) lands the modelled saturation profile almost exactly on CORAL's.

Site-aware (BASE switches between Levante and JUPITER), so the same file runs on both:
    .../venvs/post-venv/bin/python build_topo_nest.py [mean]
On JUPITER the mosaic must be pulled first with transfer_era5_jawara_levante_to_jupiter.sh.
"""

import sys
from pathlib import Path

import numpy as np
import pyproj
import rasterio
import scipy.ndimage
import xarray as xr

# site-aware, same convention as build_background_3d.py: the two trees are mirrored
ON_JUPITER = Path("/e/project1/gwturb").is_dir()
BASE = Path("/e/project1/gwturb/binder5") if ON_JUPITER else Path("/work/bd0620/b309199")

NODATA_BELOW_M = -1000.0   # GLO-90 nodata sentinel; real bathymetry is clipped to 0 anyway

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
    # separate output per coarsening, so the provenance of earlier runs stays intact
    "out": str(BASE / "mapy/data/pmap-topos/sam_4000m_1100x900_fullorog.nc"),
    "out_mean": str(BASE / "mapy/data/pmap-topos/sam_4000m_1100x900_meanorog.nc"),
    # the roughness-length file is DERIVED from the orography (the land mask is orog > 1 m),
    # so a new orography needs its own; same recipe and same 0.5 m as sam_z0_1100x900_z05.nc,
    # which keeps z0 fixed and the orography the single variable under test
    "out_z0": str(BASE / "mapy/data/pmap-topos/sam_z0_1100x900_z05.nc"),
    "out_z0_mean": str(BASE / "mapy/data/pmap-topos/sam_z0_1100x900_meanorog_z05.nc"),
}

Z0_LAND = 0.5             # as sam_z0_1100x900_z05.nc / darwin_0800m_z0_1020x764_z05.nc
Z0_SEA = 2.0e-4
Z0_OROG_THRESHOLD_M = 1.0


def tf(zeta):
    """5th-order polynomial transition (0 -> 1), as in dem_patagonia.ipynb."""
    return zeta * zeta * zeta * (10.0 - 15.0 * zeta + 6.0 * zeta * zeta)


def bin_from_mosaic(cfg, how="max"):
    """Project all DEM pixels to the model grid and reduce them per cell.

    how="max": the per-cell maximum -- an ENVELOPE orography.  It is what every topo in
    mapy/data/pmap-topos was built with, and it inflates the Patagonian ridge by ~33% even
    after the 2*dx Gaussian (terrain amplitude ratio mean/max 0.76-0.86 across the
    wave-forcing lambda_x bands), which over-forces the mountain wave.

    how="mean": the per-cell arithmetic mean -- the grid-cell mean elevation, i.e. what the
    RESOLVED orography should be, with sub-grid variance left to the roughness length.

    NB the two need different pixel masks.  Block-max can drop every z <= 0 pixel (the max of
    a coastal cell is a land pixel anyway), but a mean computed over land pixels ONLY would
    turn a cell that is 90% ocean and 10% land at 500 m into a 500 m cell -- spurious coastal
    cliffs.  So the mean counts sea as the 0 m it is, and only genuine nodata is dropped.
    """
    if how not in ("max", "mean"):
        raise ValueError(f"how must be 'max' or 'mean', got {how!r}")
    proj = pyproj.Proj(cfg["proj4"])
    cx, cy = cfg["center_xy_m"]
    dx, nx, ny = cfg["dx"], cfg["nx"], cfg["ny"]
    x0 = cx - (nx - 1) / 2.0 * dx - dx / 2.0
    y0 = cy - (ny - 1) / 2.0 * dx - dx / 2.0

    out = np.zeros((nx, ny), dtype=np.float32 if how == "max" else np.float64)
    count = np.zeros((nx, ny), dtype=np.int64)
    with rasterio.open(cfg["mosaic"]) as src:
        t = src.transform
        lon = t.c + t.a * (np.arange(src.width) + 0.5)
        for r0 in range(0, src.height, cfg["chunk_rows"]):
            r1 = min(r0 + cfg["chunk_rows"], src.height)
            z = src.read(1, window=((r0, r1), (0, src.width)))
            lat = t.f + t.e * (np.arange(r0, r1) + 0.5)
            lon2, lat2 = np.meshgrid(lon, lat)
            px, py = proj(lon2, lat2)
            ix = np.floor((px - x0) / dx).astype(np.int64)
            iy = np.floor((py - y0) / dx).astype(np.int64)
            inside = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
            if how == "max":
                m = inside & (z > 0)
                np.maximum.at(out, (ix[m], iy[m]), z[m])
            else:
                m = inside & (z > NODATA_BELOW_M) & np.isfinite(z)
                # bincount on the flattened index, not np.add.at: same reduction, but the
                # unbuffered ufunc.at is ~100x slower and this mosaic is 574 M pixels
                flat = (ix[m] * ny + iy[m]).ravel()
                w = np.maximum(z[m], 0.0).astype(np.float64).ravel()
                out += np.bincount(flat, weights=w, minlength=nx * ny).reshape(nx, ny)
                count += np.bincount(flat, minlength=nx * ny).reshape(nx, ny)
            print(f"[bin ] rows {r0}:{r1} done", flush=True)
    if how == "mean":
        out = np.where(count > 0, out / np.maximum(count, 1), 0.0).astype(np.float32)
        empty = int((count == 0).sum())
        print(f"[bin ] mean over {count[count > 0].mean():.0f} pixels/cell; "
              f"{empty} cells ({100.0 * empty / count.size:.2f}%) had no DEM coverage -> 0 m")
        if empty > 0.01 * count.size:
            print("[WARN] >1% of the domain has no DEM coverage — is the mosaic large enough?")
    return out


def block_max_from_mosaic(cfg):
    """Per-cell maximum (kept as a name: build_topo_darwin800.py imports it)."""
    return bin_from_mosaic(cfg, "max")


def block_mean_from_mosaic(cfg):
    """Per-cell arithmetic mean = grid-cell mean elevation."""
    return bin_from_mosaic(cfg, "mean")


def taper_profile(n, dx_km, inset_km, width_km):
    """1 in the interior, 5th-order transition to 0 within `inset` of each edge."""
    coord = np.arange(n) * dx_km
    lo, hi = inset_km, coord[-1] - inset_km
    w = width_km
    prof = np.ones(n)
    prof[coord <= lo - w] = 0.0
    prof[coord >= hi + w] = 0.0
    rising = (coord > lo - w) & (coord < lo + w)
    falling = (coord > hi - w) & (coord < hi + w)
    prof[rising] = tf((coord[rising] - (lo - w)) / (2 * w))
    prof[falling] = 1.0 - tf((coord[falling] - (hi - w)) / (2 * w))
    return prof


def main():
    cfg = CONFIG
    how = "mean" if "mean" in [a.lower() for a in sys.argv[1:]] else "max"
    out_path = cfg["out_mean"] if how == "mean" else cfg["out"]
    print(f"[cfg ] coarsening = block-{how}  ->  {out_path}")
    if not Path(cfg["mosaic"]).exists():
        raise SystemExit(f"missing DEM mosaic {cfg['mosaic']}\n"
                         "  on JUPITER: run transfer_era5_jawara_levante_to_jupiter.sh first")
    dx_km = cfg["dx"] / 1000.0
    z = bin_from_mosaic(cfg, how)

    if cfg["taper_inset_km"] is not None:
        mod_x = taper_profile(cfg["nx"], dx_km, cfg["taper_inset_km"], cfg["taper_width_km"])
        mod_y = taper_profile(cfg["ny"], dx_km, cfg["taper_inset_km"], cfg["taper_width_km"])
        z = z * mod_x[:, None] * mod_y[None, :]

    sigma = cfg["smooth_cutoff_dx"] / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    z = scipy.ndimage.gaussian_filter(z, sigma)

    x_local = (np.arange(cfg["nx"]) - (cfg["nx"] - 1) / 2.0) * dx_km
    y_local = (np.arange(cfg["ny"]) - (cfg["ny"] - 1) / 2.0) * dx_km
    ds = xr.Dataset(
        {"orog": (("x", "y"), z.astype(np.float64))},
        coords={"x": x_local, "y": y_local},
        attrs={
            "proj4": cfg["proj4"],
            "center_x_m": cfg["center_xy_m"][0],
            "center_y_m": cfg["center_xy_m"][1],
            "dx_m": cfg["dx"],
            "source": cfg["mosaic"],
            "coarsen": f"block-{how}",
            "taper_inset_km": str(cfg["taper_inset_km"]),
            "smoothing": f"gaussian, cutoff {cfg['smooth_cutoff_dx']}*dx",
        },
    )
    ds.to_netcdf(out_path)
    ridge = z > 1000.0
    print(f"[out ] {out_path}  orog {z.shape}, max {z.max():.0f} m, "
          f"mean over cells >1000 m {z[ridge].mean():.0f} m ({ridge.sum()} cells)")

    z0_path = cfg["out_z0_mean"] if how == "mean" else cfg["out_z0"]
    z0 = np.where(z > Z0_OROG_THRESHOLD_M, Z0_LAND, Z0_SEA)
    xr.Dataset(
        {"z0": (("x", "y"), z0.astype(np.float64))},
        coords={"x": x_local, "y": y_local},
        attrs={"proj4": cfg["proj4"],
               "center_x_m": cfg["center_xy_m"][0],
               "center_y_m": cfg["center_xy_m"][1],
               "dx_m": cfg["dx"],
               "note": (f"roughness length: land (orog>{Z0_OROG_THRESHOLD_M:g}m) {Z0_LAND} m "
                        f"(effective roughness for rugged Andean terrain / unresolved "
                        f"orographic drag), sea {Z0_SEA}; from {Path(out_path).name}")},
    ).to_netcdf(z0_path)
    print(f"[out ] {z0_path}  z0 land {Z0_LAND} m / sea {Z0_SEA} m "
          f"({100.0 * (z0 > Z0_SEA).mean():.2f}% land)")


if __name__ == "__main__":
    main()
