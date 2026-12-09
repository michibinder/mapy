import argparse
import datetime as dt
import glob
import re
from multiprocessing import Pool
from pathlib import Path

import netCDF4
import numpy as np
import xarray as xr
from scipy.ndimage import correlate1d

from mw_propagation import EARTH_RADIUS

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/jawara/raw"
OUT = ROOT / "mapy/data/jawara/jawara_coral_hourly.nc"
VARS = ("u", "v", "t", "z")
SITE_LAT = -53.786
SITE_LON = 292.248
LAT_IDX = (50, 51)
LON_IDX = (103, 104)
N_LEVELS = 123
HEIGHT_GRID = np.arange(0.0, 120000.0 + 1.0, 500.0)
TIDE_WINDOW_H = 96
TIDE_PERIODS_H = (24.0, 12.0, 8.0)
TIME_UNITS = "hours since 1900-01-01 00:00:00"
N_WORKERS = 8
TIDE_VARS = ("u", "v", "t")
SEMIDIURNAL_H = (12.0,)
SEMIDIURNAL_VARS = ("u", "v")
ATTRS = {
    "u": ("m s-1", "zonal wind"),
    "v": ("m s-1", "meridional wind"),
    "t": ("K", "temperature"),
    "p": ("Pa", "pressure"),
    "u_tide": ("m s-1", "tidal part of zonal wind (24, 12, 8 h harmonics, 97 h sliding fit)"),
    "v_tide": ("m s-1", "tidal part of meridional wind (24, 12, 8 h harmonics, 97 h sliding fit)"),
    "t_tide": ("K", "tidal part of temperature (24, 12, 8 h harmonics, 97 h sliding fit)"),
    "u_sdt": ("m s-1", "semidiurnal (12 h) part of zonal wind, 97 h sliding fit"),
    "v_sdt": ("m s-1", "semidiurnal (12 h) part of meridional wind, 97 h sliding fit"),
}


def complete_months(raw=RAW):
    """Sorted YYMM strings for which U, V, T and Z files all exist."""
    sets = [{re.search(r"(\d{4})\.nc$", f).group(1) for f in glob.glob(f"{raw}/{v.upper()}????.nc")} for v in VARS]
    return sorted(set.intersection(*sets))


def site_weights(lat, lon):
    """Bilinear weights (south-north, west-east) of the site inside the four bracketing grid points."""
    la0, la1 = lat[LAT_IDX[0]], lat[LAT_IDX[1]]
    lo0, lo1 = lon[LON_IDX[0]], lon[LON_IDX[1]]
    wlat = (SITE_LAT - la0) / (la1 - la0)
    wlon = (SITE_LON - lo0) / (lo1 - lo0)
    assert 0.0 <= wlat <= 1.0 and 0.0 <= wlon <= 1.0
    assert LAT_IDX[1] == LAT_IDX[0] + 1 and LON_IDX[1] == LON_IDX[0] + 1
    return wlat, wlon


def read_month(yymm, raw=RAW):
    """Hourly u, v, t, zgeo at the site on native levels (time, 123), NaN if any corner is masked; also hours, hPa."""
    fields = {}
    for var in VARS:
        with netCDF4.Dataset(f"{raw}/{var.upper()}{yymm}.nc") as ds:
            sub = np.ma.filled(
                ds.variables[var][:, :N_LEVELS, LAT_IDX[0]:LAT_IDX[1] + 1, LON_IDX[0]:LON_IDX[1] + 1].astype(np.float64), np.nan)
            hours = np.asarray(ds.variables["time"][:], dtype=np.int64)
            level = np.asarray(ds.variables["level"][:N_LEVELS], dtype=np.float64)
            wlat, wlon = site_weights(np.asarray(ds.variables["latitude"][:], dtype=float),
                                      np.asarray(ds.variables["longitude"][:], dtype=float))
        lon_i = (1 - wlon) * sub[..., 0] + wlon * sub[..., 1]
        fields[var] = (1 - wlat) * lon_i[..., 0] + wlat * lon_i[..., 1]
        if var == "u":
            ref_hours = hours
        assert np.array_equal(hours, ref_hours)
    fields["z"] = EARTH_RADIUS * fields["z"] / (EARTH_RADIUS - fields["z"])
    bad = np.any([~np.isfinite(fields[v]) for v in VARS], axis=0)
    for v in VARS:
        fields[v][bad] = np.nan
    return fields, ref_hours, level


def to_height(zgeo, field, zgrid=HEIGHT_GRID):
    """Linear-in-z interpolation of each time step onto zgrid, NaN outside the valid native range."""
    out = np.full((field.shape[0], zgrid.size), np.nan)
    for i in range(field.shape[0]):
        ok = np.isfinite(zgeo[i]) & np.isfinite(field[i])
        if ok.sum() > 1:
            out[i] = np.interp(zgrid, zgeo[i][ok], field[i][ok], left=np.nan, right=np.nan)
    return out


def pressure_to_height(zgeo, level_hpa, zgrid=HEIGHT_GRID):
    """Pressure in Pa on zgrid from ln(p) interpolated linearly in z."""
    lnp = np.broadcast_to(np.log(level_hpa * 100.0), zgeo.shape)
    return np.exp(to_height(zgeo, np.where(np.isfinite(zgeo), lnp, np.nan), zgrid))


def month_on_grid(yymm):
    """One month on the height grid: dict of (time, z) arrays for u, v, t, p plus the hour axis."""
    fields, hours, level = read_month(yymm)
    out = {v: to_height(fields["z"], fields[v]) for v in TIDE_VARS}
    out["p"] = pressure_to_height(fields["z"], level)
    out["hours"] = hours
    return out


def design_matrix(tau):
    """Columns mean, trend, cos/sin of the 24, 12, 8 h harmonics for offsets tau in hours."""
    cols = [np.ones_like(tau), tau]
    for p in TIDE_PERIODS_H:
        cols += [np.cos(2 * np.pi * tau / p), np.sin(2 * np.pi * tau / p)]
    return np.stack(cols, axis=1)


def tide_kernel(window_h=TIDE_WINDOW_H, periods=TIDE_PERIODS_H):
    """FIR kernel giving the part of the chosen harmonics (sum of their cosine coefficients) at the window centre."""
    tau = np.arange(-window_h // 2, window_h // 2 + 1, dtype=float)
    pinv = np.linalg.pinv(design_matrix(tau))
    return sum(pinv[2 + 2 * TIDE_PERIODS_H.index(p)] for p in periods)


def tidal_part(y, axis=0, periods=TIDE_PERIODS_H):
    """Part of the chosen harmonics of a gap-free hourly array along axis; NaN where the window is not fully finite."""
    kernel = tide_kernel(periods=periods)
    finite = np.isfinite(y)
    tide = correlate1d(np.where(finite, y, 0.0), kernel, axis=axis, mode="constant", cval=0.0)
    count = correlate1d(finite.astype(float), np.ones(kernel.size), axis=axis, mode="constant", cval=0.0)
    return np.where(np.rint(count) == kernel.size, tide, np.nan)


def stretch_slices(hours):
    """Slices of the hour axis that are free of jumps (1 h steps)."""
    cuts = np.flatnonzero(np.diff(hours) != 1) + 1
    edges = np.concatenate([[0], cuts, [hours.size]])
    return [slice(a, b) for a, b in zip(edges[:-1], edges[1:])]


def tide_by_stretch(hours, y, periods=TIDE_PERIODS_H):
    """tidal_part applied separately to every gap-free stretch of the time axis (axis 0)."""
    out = np.full(y.shape, np.nan)
    for s in stretch_slices(hours):
        out[s] = tidal_part(y[s], axis=0, periods=periods)
    return out


def semidiurnal_fields(hours, data):
    """The 12 h parts u_sdt and v_sdt (time, z) of the winds in data."""
    return {f"{v}_sdt": tide_by_stretch(hours, np.asarray(data[v], dtype=np.float64), SEMIDIURNAL_H).astype(np.float32)
            for v in SEMIDIURNAL_VARS}


def write_field(ds, name, values):
    """Create (or overwrite) one compressed (time, z) variable of the column file with its units and long name."""
    var = ds.variables[name] if name in ds.variables else ds.createVariable(
        name, "f4", ("time", "z"), zlib=True, complevel=4,
        chunksizes=(min(1024, values.shape[0]), values.shape[1]), fill_value=np.float32(np.nan))
    var[:] = values
    var.units, var.long_name = ATTRS[name]


def add_semidiurnal(path=OUT):
    """Add the semidiurnal wind parts to an existing column file, computed from its own winds."""
    with netCDF4.Dataset(str(path), "a") as ds:
        hours = np.asarray(ds.variables["time"][:], dtype=np.int64)
        data = {v: np.ma.filled(ds.variables[v][:], np.nan) for v in SEMIDIURNAL_VARS}
        for name, values in semidiurnal_fields(hours, data).items():
            write_field(ds, name, values)


def harmonics(hours, y, centre_hour, window_h=TIDE_WINDOW_H):
    """Amplitude and UT hour of maximum of the 24, 12, 8 h harmonics in the window around centre_hour (hours since 1900)."""
    tau = hours.astype(float) - centre_hour
    sel = np.abs(tau) <= window_h / 2
    tau, yy = tau[sel], y[sel]
    if tau.size < window_h + 1 or not np.all(np.isfinite(yy)):
        return np.full(len(TIDE_PERIODS_H), np.nan), np.full(len(TIDE_PERIODS_H), np.nan)
    coef = np.linalg.lstsq(design_matrix(tau), yy, rcond=None)[0]
    amp, phase = [], []
    for k, p in enumerate(TIDE_PERIODS_H):
        a, b = coef[2 + 2 * k], coef[3 + 2 * k]
        amp.append(np.hypot(a, b))
        phase.append((centre_hour % 24 + np.arctan2(b, a) * p / (2 * np.pi)) % p)
    return np.array(amp), np.array(phase)


def build(out=OUT, workers=N_WORKERS):
    """Build the continuous hourly CORAL file from all complete raw months."""
    months = complete_months()
    with Pool(workers) as pool:
        parts = pool.map(month_on_grid, months, chunksize=1)
    hours = np.concatenate([p["hours"] for p in parts])
    data = {v: np.concatenate([p[v] for p in parts]).astype(np.float32) for v in (*TIDE_VARS, "p")}
    for v in TIDE_VARS:
        data[f"{v}_tide"] = tide_by_stretch(hours, data[v].astype(np.float64)).astype(np.float32)
    data.update(semidiurnal_fields(hours, data))
    with netCDF4.Dataset(str(out), "w", format="NETCDF4") as ds:
        ds.createDimension("time", hours.size)
        ds.createDimension("z", HEIGHT_GRID.size)
        tv = ds.createVariable("time", "i8", ("time",))
        tv[:] = hours
        tv.units, tv.calendar, tv.long_name = TIME_UNITS, "standard", "time"
        zv = ds.createVariable("z", "f4", ("z",))
        zv[:] = HEIGHT_GRID
        zv.units, zv.long_name = "m", "geometric height above sea level"
        for name in ATTRS:
            write_field(ds, name, data[name])
        with netCDF4.Dataset(f"{RAW}/U{months[0]}.nc") as raw:
            lat = np.asarray(raw.variables["latitude"][:], dtype=float)
            lon = np.asarray(raw.variables["longitude"][:], dtype=float)
        wlat, wlon = site_weights(lat, lon)
        ds.site_latitude = SITE_LAT
        ds.site_longitude = SITE_LON
        ds.grid_latitudes = lat[list(LAT_IDX)]
        ds.grid_longitudes = lon[list(LON_IDX)]
        ds.bilinear_weight_latitude = wlat
        ds.bilinear_weight_longitude = wlon
        ds.raw_store = str(RAW)
        ds.months = ",".join(months)
        ds.tide_window_hours = TIDE_WINDOW_H
        ds.tide_harmonic_periods_hours = np.array(TIDE_PERIODS_H)
        ds.tide_method = "sliding least-squares fit of mean, linear trend and harmonics; tidal part = sum of cosine terms at window centre"
        ds.created = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_window(path, t0, t1):
    """Dataset slice between two numpy.datetime64 times (inclusive), decoded and loaded."""
    with xr.open_dataset(path) as ds:
        return ds.sel(time=slice(t0, t1)).load()


def main():
    """Command-line entry point: build the file."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=OUT)
    parser.add_argument("--workers", type=int, default=N_WORKERS)
    args = parser.parse_args()
    build(args.out, args.workers)


if __name__ == "__main__":
    main()
