import glob
import os
from types import SimpleNamespace

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import numpy as np
import scipy.ndimage
import xarray as xr
import yaml

import matplotlib
matplotlib.use("Agg")
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap
from cmcrameri import cm as cmc

import plt_helper
from dyn_overview import (DEFAULT_T0_UTC, FIGBASE, PRESSURE_SMOOTH_CELLS, RUNDIR, draw_surface_marks, map_pressure,
                          sim_reftime, sponge_params, static_field, surface_k, utc_of)

FILL_LIMIT = 1.0e29
KELVIN = 273.15
IR_RANGE_C = (-50.0, 10.0)
CLOUD_CMAP = LinearSegmentedColormap.from_list("cloud_top", ["0.98", "0.62"])
SEA_COLOR = "#c3d6e6"
LAND_COLOR = "#dcd3ba"
BASE_CMAP = ListedColormap([SEA_COLOR, LAND_COLOR])
PRECIP_LEVELS = np.array([0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0])
CAPE_CONTOUR_LEVELS = (25.0, 50.0, 100.0, 200.0)
CAPE_CONTOUR_COLORS = ("#e31a1c", "#c2185b", "#8e24aa", "#4a148c")
CAPE_CONTOUR_LW = 1.8
WEATHER_ISOBAR_STEP_HPA = 1.0
WEATHER_ISOBAR_MAJOR_EVERY = 5
WEATHER_ISOBAR_COLOR = "0.25"
WEATHER_ISOBAR_LW = (0.3, 0.7)
OROG_MASK_M = 500.0
WEATHER_LAND_M = 1.0
CAPE_SMOOTH_CELLS = 12.0
CAPE_LABEL_FONTSIZE = 7.5
CAPE_FIELD = "sbcape"
WEATHER_LABEL = "clouds, precipitation, CAPE (hourly, interpolated)"
WEATHER_LABEL_NO_CAPE = "clouds, precipitation"
PRECIP_LABEL = r"precipitation rate / mm$\,$h$^{-1}$"
WEATHER_VARS = ("cloud_top_temperature", "surface_precipitation")
SLICES_FILE = "slices_z.nc"
CUBE_FILE = "cube_0.nc"


def clean(a):
    """Float array with the cube's fill values (1e30) and non-finite values set to NaN."""
    a = np.asarray(a, dtype=float)
    return np.where(np.isfinite(a) & (np.abs(a) < FILL_LIMIT), a, np.nan)


def field_source(sim):
    """slices_z.nc of the run when it holds the weather map's fields as (time, x, y) variables, else its cube_0.nc."""
    path = f"{RUNDIR}/{sim}/{SLICES_FILE}"
    if os.path.exists(path):
        with xr.open_dataset(path, decode_times=False) as ds:
            if all(v in ds and ds[v].dims == ("time", "x", "y") for v in WEATHER_VARS):
                return path
    return f"{RUNDIR}/{sim}/{CUBE_FILE}"


def read_fields(S, it, names=WEATHER_VARS):
    """Dict of the 2D fields `names` that record `it` of S.source holds (cleaned)."""
    with xr.open_dataset(S.source, decode_times=False) as ds:
        return {v: clean(ds[v].isel(time=it).values) for v in names if v in ds}


def cape_index(sim):
    """Sorted (model time [s], path) of the run's hourly CAPE files in FIGBASE."""
    out = []
    for path in glob.glob(f"{FIGBASE}/cape_cin_{sim}/cape_cin_t*utc_{sim}.nc"):
        with xr.open_dataset(path) as ds:
            out.append((float(ds.attrs["model_time_s"]), path))
    return sorted(out)


def weather_settings(sim):
    """Run-derived settings: source of the 2D fields (field_source), grid [km], frames, UTC origin, absorber widths,
    domain edges and the CAPE files."""
    path = field_source(sim)
    with xr.open_dataset(path, decode_times=False) as ds:
        times = ds.time.values
        x, y = ds.x.values / 1e3, ds.y.values / 1e3
    frames = plt_helper.complete_records(path, times)
    cfg = yaml.safe_load(open(f"{RUNDIR}/{sim}/config.yml"))
    S = SimpleNamespace(sim=sim, source=path, times=times, frames=frames, x=x, y=y,
                        t0=sim_reftime(sim) or DEFAULT_T0_UTC, sponge=sponge_params(sim),
                        domain_x=np.array([cfg["xmin"], cfg["xmax"]]) / 1e3,
                        domain_y=np.array([cfg["ymin"], cfg["ymax"]]) / 1e3, cape=cape_index(sim))
    days = {str(utc_of(S, times[it]))[:10] for it in (frames[0], frames[-1])}
    S.multi_day = len(days) > 1
    if not S.cape:
        print(f"[i] no CAPE files in {FIGBASE}/cape_cin_{sim}: no CAPE contours", flush=True)
    return S


def log_norm(levels, cmap):
    """Colour step per interval for the levels, white below the first one."""
    return BoundaryNorm(levels, cmap.N, extend="max")


def draw_base(ax, x, y, land):
    """Sea and land in two quiet pale tones from the land mask (1 over land)."""
    ax.pcolormesh(x, y, land.T, cmap=BASE_CMAP, vmin=0.0, vmax=1.0, rasterized=True)


def draw_cloud_top(ax, S, r):
    """Cloud-top temperature [deg C] in light greys (cold tops lighter), only where a column has cloud."""
    return ax.pcolormesh(S.x, S.y, (r["cloud_top_temperature"] - KELVIN).T, cmap=CLOUD_CMAP, vmin=IR_RANGE_C[0],
                         vmax=IR_RANGE_C[1], rasterized=True)


def draw_precip(ax, S, r, under="white"):
    """Precipitation rate [mm h-1] on logarithmic levels (colour `under` below the lowest); returns the mesh."""
    cmap = cmc.navia_r.with_extremes(under=under)
    return ax.pcolormesh(S.x, S.y, (r["surface_precipitation"] * 3600.0).T, cmap=cmap,
                         norm=log_norm(PRECIP_LEVELS, cmap), rasterized=True)


def cape_at(S, tval):
    """Surface-based CAPE [J kg-1] at model time tval: the two hourly files that bracket it blended linearly (the nearest
    one outside their range), lightly smoothed; (x [km], y [km], field) or None without CAPE files."""
    if not S.cape:
        return None
    times = np.array([t for t, _ in S.cape])
    k = int(np.clip(np.searchsorted(times, tval) - 1, 0, max(times.size - 2, 0)))
    pair = S.cape[k:k + 2]
    weight = 0.0 if len(pair) == 1 else float(np.clip((tval - pair[0][0]) / (pair[1][0] - pair[0][0]), 0.0, 1.0))
    fields = []
    for _, path in pair:
        with xr.open_dataset(path) as ds:
            fields.append(ds[CAPE_FIELD].values.astype(float))
            x, y = ds.x.values / 1e3, ds.y.values / 1e3
    field = fields[0] if len(fields) == 1 else (1.0 - weight) * fields[0] + weight * fields[1]
    return x, y, scipy.ndimage.gaussian_filter(np.nan_to_num(field), CAPE_SMOOTH_CELLS)


def surface_pressure_terrain(dsz, it):
    """Sea-level pressure [hPa] of slices_z record `it` (lowest level reduced from its physical height to z = 0) and the
    height [m] of that level."""
    kz = surface_k(dsz)
    return map_pressure(dsz, it, kz, True), static_field(dsz.zcr.isel(z=kz)).values


def draw_dense_isobars(ax, dsz, it):
    """Sea-level pressure of the whole domain every WEATHER_ISOBAR_STEP_HPA, thin, every WEATHER_ISOBAR_MAJOR_EVERY-th line
    thicker and labelled; masked where the terrain is above OROG_MASK_M."""
    slp, terr = surface_pressure_terrain(dsz, it)
    slp = np.where(terr > OROG_MASK_M, np.nan, scipy.ndimage.gaussian_filter(slp, PRESSURE_SMOOTH_CELLS))
    if not np.isfinite(slp).any():
        return
    step = WEATHER_ISOBAR_STEP_HPA
    levels = np.arange(np.ceil(np.nanmin(slp) / step), np.floor(np.nanmax(slp) / step) + 1) * step
    ratio = levels / (step * WEATHER_ISOBAR_MAJOR_EVERY)
    major = np.isclose(ratio, np.round(ratio))
    x, y = dsz.x.values / 1e3, dsz.y.values / 1e3
    for sel, lw in ((~major, WEATHER_ISOBAR_LW[0]), (major, WEATHER_ISOBAR_LW[1])):
        if sel.any():
            cs = ax.contour(x, y, slp.T, levels=levels[sel], colors=WEATHER_ISOBAR_COLOR, linewidths=lw)
            if sel is major:
                ax.clabel(cs, fontsize=6, fmt="%.0f", colors=WEATHER_ISOBAR_COLOR)


def draw_weather(ax, S, tval, dsz, it, coast=None):
    """Weather map at model time tval on slices_z (`dsz`, record `it`): land tones, clouds and precipitation of the nearest
    record of S.source, CAPE, dense isobars, coast, absorbers; returns the precipitation mesh and whether CAPE is drawn."""
    r = read_fields(S, plt_helper.nearest_record(S.times, S.frames, tval))
    terr = static_field(dsz.zcr.isel(z=surface_k(dsz))).values
    base = (dsz.x.values / 1e3, dsz.y.values / 1e3, (terr > WEATHER_LAND_M).astype(float))
    draw_base(ax, *base)
    draw_cloud_top(ax, S, r)
    pc = draw_precip(ax, S, r, under=(0.0, 0.0, 0.0, 0.0))
    cape = cape_at(S, tval)
    if cape is not None and cape[2].max() > CAPE_CONTOUR_LEVELS[0]:
        cs = ax.contour(*cape[:2], cape[2].T, levels=CAPE_CONTOUR_LEVELS, colors=CAPE_CONTOUR_COLORS,
                        linewidths=CAPE_CONTOUR_LW)
        ax.clabel(cs, fontsize=CAPE_LABEL_FONTSIZE, fmt="%.0f")
    draw_dense_isobars(ax, dsz, it)
    draw_surface_marks(ax, S.x, S.y, None, base, (S.domain_x, S.domain_y, S.sponge), None, None, coast)
    ax.set_xlim(base[0][0], base[0][-1])
    ax.set_ylim(base[1][0], base[1][-1])
    return pc, cape is not None


def model_time_of(S, hhmm):
    """Model time [s] of HH:MM UTC on the day of model time 0."""
    return plt_helper.seconds_on_day(hhmm, 0.0, S.t0)
