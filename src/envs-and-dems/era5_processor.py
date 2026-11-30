"""ERA5 model-level processing for PMAP input preparation.

Adapted copy of ma-lidar-visualizations/src/era5_processor.py (DLR, LGPL-3+).
Reconstructs pressure and geopotential on the 137 ERA5 model levels following the
ECMWF recipe (compute_z_level), converts to geometric height, and interpolates the
fields to a uniform geometric-height grid (prepare_ml_int).

Changes vs the original:
- no T21 / tprime branch (the 3D ambient fields keep the resolved waves)
- q (specific humidity) kept in the interpolated output
- vertical interpolation defaults to geometric height (original: geopotential height)
- target grid configurable via z_top/dz arguments
- old and new CDS dim/coord names handled ('level'/'model_level', 'time'/'valid_time')
- era5-ml-coeff.csv resolved relative to this file
"""

import os

import dask
import numpy as np
import pandas as pd
import xarray as xr

g = 9.80665
Rd = 287.06
Re = 6371229
Q_VIRTUAL = 0.609133
LAPSE_RATE = 0.0065
FIELD_DIMS = ["time", "level", "latitude", "longitude"]
P_ATTRS = {"long_name": "Pressure", "units": "Pa", "standard_name": "air_pressure"}
FILE_ML_COEFF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "era5-ml-coeff.csv")


def _normalize(ds):
    """Rename new-style CDS dims/coords to 'time'/'level' and order the dims."""
    ren = {}
    if "model_level" in ds.dims:
        ren["model_level"] = "level"
    if "valid_time" in ds.dims or "valid_time" in ds.coords:
        ren["valid_time"] = "time"
    ds = ds.rename(ren)
    ds = ds.drop_vars([v for v in ("expver", "number") if v in ds.variables])
    return ds.transpose("time", "level", "latitude", "longitude")


def virtual_temperature(ds):
    """Virtual temperature from t and q, the dry t when q is absent."""
    return ds["t"] * (1.0 + Q_VIRTUAL * ds["q"]) if "q" in ds else ds["t"].copy()


def compute_z_level(ds, p_half):
    """Compute geopotential at all full levels from t/q/lnsp (ECMWF recipe).

    Without q the dry temperature is used (skips the virtual-temperature correction;
    ~10 m cumulative height error, negligible for the uniform target grids here).

    https://confluence.ecmwf.int/display/CKB/ERA5%3A+compute+pressure+and+geopotential+on+model+levels%2C+geopotential+height+and+geometric+height
    """
    z_h = ds["z"][:, 0, :, :].copy()
    ds["t_moist"] = virtual_temperature(ds)

    for i in range(136, 0, -1):
        ph_levplusone = p_half[:, i + 1, :, :].values
        ph_lev = p_half[:, i, :, :].values

        dlog_p = np.log(ph_levplusone / ph_lev)
        alpha = 1.0 - ((ph_lev / (ph_levplusone - ph_lev)) * dlog_p)

        t_level = ds["t_moist"][:, i, :, :] * Rd
        ds["z"][:, i, :, :] = z_h + (t_level * alpha)
        z_h = z_h + (t_level * dlog_p)

    i = 0
    alpha = np.log(2)
    t_level = ds["t_moist"][:, i, :, :] * Rd
    ds["z"][:, i, :, :] = z_h + (t_level * alpha)

    ds["geop_height"] = ds["z"] / g
    return ds


def upward_columns(da, it):
    """Time index it of a model-level field as float64 (level, lat, lon), lowest model level first."""
    return da.values[it, ::-1].astype(np.float64)


def interp_columns(z_new, zp, fps):
    """np.interp of every column of each fp(zp) onto z_new along axis 0 (zp ascending), vectorised;
    bit-identical to np.interp, held end values included."""
    z = z_new.reshape((-1,) + (1,) * (zp.ndim - 1))
    j = np.zeros(z.shape[:1] + zp.shape[1:], dtype=np.intp)
    for zk in zp:
        j += zk <= z
    j = np.clip(j - 1, 0, len(zp) - 2)
    z0 = np.take_along_axis(zp, j, axis=0)
    dz = np.take_along_axis(zp, j + 1, axis=0) - z0
    offset = z - z0
    below, above = z < zp[0], z >= zp[-1]
    out = []
    for fp in fps:
        f0 = np.take_along_axis(fp, j, axis=0)
        inner = (np.take_along_axis(fp, j + 1, axis=0) - f0) / dz * offset + f0
        out.append(np.where(below, fp[0], np.where(above, fp[-1], inner)))
    return out


def extrapolated_t_p(z, zp, t, tv, p):
    """t and p below the lowest full level (LAPSE_RATE) and p above the top one (isothermal), both
    hydrostatic with the end level's virtual temperature tv and q held."""
    t_below = t[0] + LAPSE_RATE * np.maximum(zp[0] - z, 0.0)
    p_below = p[0] * (t_below / t[0]) ** (g * t[0] / (Rd * LAPSE_RATE * tv[0]))
    p_above = p[-1] * np.exp(-g * np.maximum(z - zp[-1], 0.0) / (Rd * tv[-1]))
    return t_below, p_below, p_above


def interp_ds_vertically(ds, z_new, alt_var, vars):
    """Interpolate model-level fields column-wise to the height grid z_new; outside the source column
    t and p are extrapolated by extrapolated_t_p, the other fields keep their end values."""
    tv = virtual_temperature(ds)
    nt = ds.sizes["time"]
    data = {var: np.empty((nt, len(z_new), ds.sizes["latitude"], ds.sizes["longitude"])) for var in vars}
    z = z_new[:, None, None]
    for it in range(nt):
        zp = upward_columns(ds[alt_var], it)
        fields = dict(zip(vars, interp_columns(z_new, zp, [upward_columns(ds[var], it) for var in vars])))
        t_below, p_below, p_above = extrapolated_t_p(
            z, zp, upward_columns(ds["t"], it), upward_columns(tv, it), upward_columns(ds["p"], it))
        below, above = z < zp[0], z > zp[-1]
        if "t" in fields:
            fields["t"] = np.where(below, t_below, fields["t"])
        if "p" in fields:
            fields["p"] = np.where(below, p_below, np.where(above, p_above, fields["p"]))
        for var in vars:
            data[var][it] = fields[var]
    coords = {"time": ds["time"], "level": z_new, "latitude": ds["latitude"], "longitude": ds["longitude"]}
    return xr.Dataset({var: (FIELD_DIMS, data[var], ds[var].attrs) for var in vars}, coords=coords,
                      attrs=ds.attrs)


def _prepare_one(ds, ml_coeff, z_new, vars, alt_var):
    """Reconstruct p/geometric height and interpolate one in-memory time block."""
    lnsp = ds["lnsp"][:, 0, :, :].drop_vars("level").expand_dims(dim={"level": 138}, axis=1)
    dims = np.shape(lnsp)

    a = xr.DataArray(ml_coeff["a [Pa]"]).rename({"dim_0": "level"})
    a = a.expand_dims(dim={"time": dims[0], "latitude": dims[2], "longitude": dims[3]}, axis=[0, 2, 3])
    b = xr.DataArray(ml_coeff["b"]).rename({"dim_0": "level"})
    b = b.expand_dims(dim={"time": dims[0], "latitude": dims[2], "longitude": dims[3]}, axis=[0, 2, 3])

    p_half = a + b * np.exp(lnsp.values)

    ds = compute_z_level(ds, p_half)
    ds["geom_height"] = Re * ds["geop_height"] / (Re - ds["geop_height"])

    i = np.arange(0, 137)
    ds["p"] = ds["t"].copy()
    ds["p"].attrs = dict(P_ATTRS)
    ds["p"][:, i, :, :] = (p_half[:, i + 1, :, :].values + p_half[:, i, :, :].values) / 2

    vars = [v for v in vars if v in ds]
    ds = interp_ds_vertically(ds, z_new, alt_var, vars)

    for var_name in vars:
        ds[var_name] = ds[var_name].astype("float32")
    return ds


def prepare_ml_int(
    file_ml,
    file_ml_p,
    file_ml_int,
    z_top=80000.0,
    dz=400.0,
    vars=("t", "p", "u", "v", "q"),
    alt_var="geom_height",
    time_chunk=None,
):
    """Build the height-interpolated dataset from the raw model-level downloads.

    file_ml    : netcdf with t/u/v/q on model levels 1-137
    file_ml_p  : netcdf with z/lnsp on level 1
    time_chunk : process this many timestamps per block, writing one temporary part each
                 and concatenating at the end (None = all at once, the original behaviour).
                 Both the ECMWF pressure/geopotential reconstruction and the vertical
                 interpolation are per column and per timestamp, so blocking over time is
                 exact -- it only bounds peak memory. That matters: the float64
                 (time, 138, lat, lon) half-level intermediates and the float64
                 (time, nz, lat, lon) interpolation buffers scale with the request length,
                 so a multi-day window at dz=100 m needs >100 GB in one go.
    """
    ml_coeff = pd.read_csv(FILE_ML_COEFF)
    nz = int(round(z_top / dz)) + 1
    z_new = np.linspace(0.0, z_top, nz)

    parts = []
    with xr.open_dataset(file_ml) as ds_raw, xr.open_dataset(file_ml_p) as dsp_raw:
        xr.align(ds_raw, dsp_raw, join="exact", exclude=["level"])
        ds_all = _normalize(ds_raw.merge(dsp_raw, join="outer"))
        nt = ds_all.sizes["time"]
        step = nt if time_chunk is None else int(time_chunk)

        if step >= nt:
            _prepare_one(ds_all.load(), ml_coeff, z_new, vars, alt_var).to_netcdf(file_ml_int)
            return file_ml_int

        for i0 in range(0, nt, step):
            part = f"{file_ml_int}.t{i0:04d}.tmp.nc"
            print(f"[proc] times {i0}..{min(i0 + step, nt) - 1} of {nt - 1}", flush=True)
            block = ds_all.isel(time=slice(i0, i0 + step)).load()
            _prepare_one(block, ml_coeff, z_new, vars, alt_var).to_netcdf(part)
            del block
            parts.append(part)

    with dask.config.set(scheduler="synchronous"), xr.open_mfdataset(parts, combine="by_coords") as ds_int:
        ds_int.to_netcdf(file_ml_int)
    for part in parts:
        os.remove(part)
    return file_ml_int
