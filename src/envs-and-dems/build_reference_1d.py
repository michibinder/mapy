import sys

import netCDF4
import numpy as np
import xarray as xr

import build_background_3d as bg

SEA_OROG_M = 1.0
CHUNK_X = 100
PROFILE_DZ_M = 100.0


def sea_mean_columns(path):
    """Mean temperature per model level and mean log surface pressure over the sea columns of an input file."""
    with netCDF4.Dataset(path) as ds:
        sea = np.asarray(ds["zcr"][:, :, 0]) < SEA_OROG_M
        if not sea.any():
            raise RuntimeError("the file has no sea column; no column's heights can serve as flat levels")
        first = np.argwhere(sea)[0]
        heights = np.asarray(ds["zcr"][first[0], first[1], :], dtype=np.float64)
        nx = ds.dimensions["x"].size
        total, log_surface, count = np.zeros(heights.size), 0.0, 0
        for start in range(0, nx, CHUNK_X):
            mask = sea[start : start + CHUNK_X]
            exner = np.asarray(ds["exner_total"][0, start : start + CHUNK_X], dtype=np.float64)[mask]
            theta = np.asarray(ds["theta_total"][0, start : start + CHUNK_X], dtype=np.float64)[mask]
            total += (theta * exner).sum(axis=0)
            log_surface += np.log(bg.P0 * exner[:, 0] ** (1.0 / bg.KAPPA)).sum()
            count += int(mask.sum())
    return heights, total / count, float(np.exp(log_surface / count))


def main():
    """Writes a resting, height-only hydrostatic reference profile derived from the sea-mean state of an input file."""
    source, target = sys.argv[1], sys.argv[2]
    heights, temperature, surface_pressure = sea_mean_columns(source)
    levels = np.arange(0.0, heights[-1] + PROFILE_DZ_M, PROFILE_DZ_M)
    profile_t = np.interp(levels, heights, temperature)
    pressure, theta, exner = bg.hydrostatic_ref(profile_t, surface_pressure, PROFILE_DZ_M)
    density = pressure / (bg.RD * profile_t)
    xr.Dataset(
        {"th": ("level", theta), "rho": ("level", density), "exner": ("level", exner),
         "T": ("level", profile_t), "p": ("level", pressure)},
        coords={"level": levels},
        attrs={"source": source, "gravity": bg.G, "description": "resting height-only hydrostatic reference, sea-mean temperature"},
    ).to_netcdf(target)
    print(f"wrote {target}: {levels.size} levels to {levels[-1] / 1e3:.1f} km, surface pressure {surface_pressure / 100:.2f} hPa, "
          f"T {profile_t[0]:.1f} K at 0 km, {profile_t.min():.1f} K minimum, theta top {theta[-1]:.0f} K")


if __name__ == "__main__":
    main()
