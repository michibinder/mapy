import os
from types import SimpleNamespace

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import numpy as np
import scipy.ndimage
import xarray as xr
import yaml

import matplotlib
matplotlib.use("Agg")
from matplotlib.colors import BoundaryNorm, ListedColormap
from cmcrameri import cm as cmc

import plt_helper
from dyn_overview import (DEFAULT_T0_UTC, PRESSURE_SMOOTH_CELLS, RUNDIR, draw_surface_marks, map_pressure, sim_reftime,
                          sponge_params, static_field, surface_k, utc_of)

FILL_LIMIT = 1.0e29
CLOUD_CMAP = cmc.nuuk
CLOUD_LEVELS_KM = np.arange(0.0, 10.5, 0.5)
CLOUD_TICKS_KM = np.arange(0.0, 10.1, 2.0)
CLOUD_LABEL = "opaque cloud-top height / km"
SEA_COLOR = "#c3d6e6"
LAND_COLOR = "#dcd3ba"
BASE_CMAP = ListedColormap([SEA_COLOR, LAND_COLOR])
PRECIP_CMAP = cmc.tokyo
PRECIP_TICKS = np.array([0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 4.0, 8.0])
PRECIP_LEVELS = plt_helper.halved_bins(PRECIP_TICKS)
PRECIP_LABEL = r"precipitation rate / mm$\,$h$^{-1}$"
WEATHER_ISOBAR_STEP_HPA = 1.0
WEATHER_ISOBAR_MAJOR_EVERY = 5
WEATHER_ISOBAR_COLOR = "0.25"
WEATHER_ISOBAR_LW = (0.3, 0.7)
OROG_MASK_M = 500.0
WEATHER_LAND_M = 1.0
WEATHER_LABEL = "clouds, precipitation"
WEATHER_VARS = ("opaque_cloud_top_height", "surface_precipitation")
SLICES_FILE = "slices_z.nc"
FIELD_DIMS = ("time", "x", "y")


def clean(a):
    """Float array with the cube's fill values (1e30) and non-finite values set to NaN."""
    a = np.asarray(a, dtype=float)
    return np.where(np.isfinite(a) & (np.abs(a) < FILL_LIMIT), a, np.nan)


def missing_fields(path, names):
    """The names that the slice file at path does not hold as (time, x, y) variables."""
    with xr.open_dataset(path, decode_times=False) as ds:
        return [v for v in names if v not in ds or ds[v].dims != FIELD_DIMS]


def read_fields(S, it, names=WEATHER_VARS):
    """Dict of the 2D fields `names` of record `it` of S.source (cleaned)."""
    with xr.open_dataset(S.source, decode_times=False) as ds:
        return {v: clean(ds[v].isel(time=it).values) for v in names}


def weather_settings(sim):
    """Run-derived settings: slices_z.nc with the WEATHER_VARS, grid [km], frames, UTC origin, absorber widths and domain
    edges; stops with one line when the run lacks a field."""
    path = f"{RUNDIR}/{sim}/{SLICES_FILE}"
    missing = missing_fields(path, WEATHER_VARS)
    if missing:
        raise SystemExit(f"[x] {sim}: {SLICES_FILE} lacks the 2D fields {', '.join(missing)} of the weather map")
    with xr.open_dataset(path, decode_times=False) as ds:
        times = ds.time.values
        x, y = ds.x.values / 1e3, ds.y.values / 1e3
    frames = plt_helper.complete_records(path, times)
    cfg = yaml.safe_load(open(f"{RUNDIR}/{sim}/config.yml"))
    S = SimpleNamespace(sim=sim, source=path, times=times, frames=frames, x=x, y=y,
                        t0=sim_reftime(sim) or DEFAULT_T0_UTC, sponge=sponge_params(sim),
                        domain_x=np.array([cfg["xmin"], cfg["xmax"]]) / 1e3,
                        domain_y=np.array([cfg["ymin"], cfg["ymax"]]) / 1e3)
    days = {str(utc_of(S, times[it]))[:10] for it in (frames[0], frames[-1])}
    S.multi_day = len(days) > 1
    return S


def log_norm(levels, cmap):
    """Colour step per interval for the levels, the colour of the last bin beyond the highest one."""
    return BoundaryNorm(levels, cmap.N, extend="max")


def draw_base(ax, x, y, land):
    """Sea and land in two quiet pale tones from the land mask (1 over land)."""
    ax.pcolormesh(x, y, land.T, cmap=BASE_CMAP, vmin=0.0, vmax=1.0, rasterized=True)


def draw_cloud_top(ax, S, r):
    """Opaque cloud-top height [km] on CLOUD_CMAP (dark = low), only where a column has an opaque cloud; returns the mesh."""
    return ax.pcolormesh(S.x, S.y, (r["opaque_cloud_top_height"] / 1e3).T, cmap=CLOUD_CMAP,
                         norm=log_norm(CLOUD_LEVELS_KM, CLOUD_CMAP), rasterized=True)


def draw_precip(ax, S, r):
    """Precipitation rate [mm h-1] on logarithmic levels, transparent below the lowest; returns the mesh."""
    cmap = PRECIP_CMAP.with_extremes(under=(0.0, 0.0, 0.0, 0.0))
    return ax.pcolormesh(S.x, S.y, (r["surface_precipitation"] * 3600.0).T, cmap=cmap,
                         norm=log_norm(PRECIP_LEVELS, cmap), rasterized=True)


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


def draw_weather(ax, S, tval, dsz, it, coast=None, marks=True):
    """Weather map at model time tval on slices_z (`dsz`, record `it`): land tones, clouds and precipitation of the nearest
    record of S.source, dense isobars and, with marks, coast and absorbers; returns the cloud and precipitation meshes."""
    r = read_fields(S, plt_helper.nearest_record(S.times, S.frames, tval))
    terr = static_field(dsz.zcr.isel(z=surface_k(dsz))).values
    base = (dsz.x.values / 1e3, dsz.y.values / 1e3, (terr > WEATHER_LAND_M).astype(float))
    draw_base(ax, *base)
    cloud = draw_cloud_top(ax, S, r)
    precip = draw_precip(ax, S, r)
    draw_dense_isobars(ax, dsz, it)
    if marks:
        draw_surface_marks(ax, S.x, S.y, None, base, (S.domain_x, S.domain_y, S.sponge), None, None, coast)
    ax.set_xlim(base[0][0], base[0][-1])
    ax.set_ylim(base[1][0], base[1][-1])
    return cloud, precip


def model_time_of(S, hhmm):
    """Model time [s] of HH:MM UTC on the day of model time 0."""
    return plt_helper.seconds_on_day(hhmm, 0.0, S.t0)
