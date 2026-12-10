import os
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import numpy as np
import pandas as pd
import xarray as xr
import yaml
from pyproj import Geod, Proj
from scipy.ndimage import map_coordinates

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.patches import Polygon
from matplotlib.ticker import AutoMinorLocator, FixedLocator, FuncFormatter, MultipleLocator
from matplotlib.transforms import offset_copy
from cmcrameri import cm as cmc

import airglow_cameras as ac
import cmaps
import plt_helper
from plt_helper import heading_deg, track_index
from oh_cameras import (AIRCRAFT_FONTSIZE_MAP, CAMERA_NX, CAMERA_NY, CAMERA_STYLE, ICON_HALO_LW, OH_COAST_STYLE,
                        OH_TRACK_STYLE, body_axes, pixel_directions, pixel_grid)
from dyn_overview import (BARB_COLOR, FIG_DPI, OUTBASE, WIND_CMAP, WIND_LABEL, map_pressure,
                          tprime_plane, RUNDIR, km_label, nearest_index, open_slices, plain_level_index,
                          plot_speed_map, plot_tprime_map, render_records, run_settings, shade_sponges_map,
                          surface_height, tprime_scale, utc_of, utc_stamp, with_retries)
from weather_map import PRECIP_LABEL, PRECIP_LEVELS, WEATHER_LABEL, WEATHER_LABEL_NO_CAPE, draw_weather, field_source, model_time_of, weather_settings
from lidar_obs_sims_curtains import TEMP_CLIM

plt.style.use(Path(__file__).with_name("latex_default.mplstyle"))

USAGE = ("virtual_airglow_alima.py SIM [notest] [--time=HH:MM] [--layer=KM] [--region=KEY] [--oh-cmap=NAME] "
         "[--wind-cmap=NAME of cmaps.AVALANCHE_REPORT_SCALES] [--figure=NAME of FIGURES] [--flight=WGnn] "
         "[--weighting=side|vertical|los] [--weather[=e|d]]: test frame, or all frames the flight track covers "
         "(virtual_airglow_cameras: the frames of the measured animation) and the mp4, written to "
         "OUTBASE/<figure>[_<weighting>][_weather]_<SIM>/ (weighting vertical or los); --weather: the weather map "
         "(clouds, precipitation, CAPE) replaces map e or d of the overview; the flight of virtual_airglow_cameras is "
         "the first token of SIM (WG07_pmap_800m); its layer weight lies along the line of sight for the cameras "
         "LOS_CAMERAS[weighting] when the plain slices resolve the layer (slices_resolve_layer)")
DEFAULT_LAYER_KM = 85.5
TVAR = "temperature"
OH_TLIM_K = 4.0
LIDAR_PRODUCT = plt_helper.ALIMA_PRODUCT
LIDAR_VERT_CUTOFF_KM = plt_helper.ALIMA_VERT_CUTOFF_KM
TPRIME_LEVEL_M = 85000.0
UPPER_WIND_LEVEL_M = 10000.0
WIND_VMAX = 60.0
WIND_LEVELS = np.arange(0.0, WIND_VMAX + 0.5, 2.5)
WIND_TICKS = np.arange(0.0, WIND_VMAX + 1.0, 10.0)
LIDAR_ZMIN_KM = 0.0
CURTAIN_ZMIN_KM = plt_helper.ALIMA_ZMIN_KM
EARTH_RADIUS_KM = 6371.0
CRUISE_PITCH_DEG = 2.5
GRAVITY_M_S2 = 9.80665
TRACK_NAV_LABEL = "attitude from the track"
MAP_LABEL_MIN_ASPECT = 1.4
CAMERA_EDGE_POINTS = 40
LAYER_CUTOFF_FWHM = 1.5
CAMERA_CBAR_LABEL = r"OH layer $T'$ / K"
CURSOR_LW = 1.8
PROFILE_LW = 1.5
MODEL_PROFILE_LW = 0.8
PROFILE_COLOR = "red"
MODEL_PROFILE_COLOR = "0.45"
PROFILE_STEP_K = 10.0
PROFILE_TICKS_K = np.arange(200.0, 281.0, 20.0)
WVAR = "uvelz"
W_PROFILE_COLOR = "royalblue"
W_PROFILE_LW = 1.0
W_PROFILE_LIM_MS = 8.0
W_PROFILE_TICKS_MS = (-4.0, 0.0, 4.0)
W_PROFILE_MINOR_STEP_MS = 2.0
W_PROFILE_ZORDER = 1.8
W_PROFILE_UNIT = r" m$\,$s$^{-1}$"
INSIDE_TICK_PAD_PT = -14.0
INSIDE_TICK_FONTSIZE = 9
INSIDE_TICK_BOX = {"boxstyle": "square,pad=0.1", "facecolor": "white", "edgecolor": "none", "alpha": 0.8}
ADIABAT_LAPSE_K_PER_KM = 9.8
ADIABAT_BASES_KM = (60.0, 50.0)
ADIABAT_LINE_KW = {"color": "0.45", "lw": 0.8, "ls": "--", "zorder": 1}
ADIABAT_TEXT = f"\N{MINUS SIGN}{ADIABAT_LAPSE_K_PER_KM:g} K$\\,$km$^{{-1}}$"
ADIABAT_ANGLE_DEG = np.degrees(np.arctan(-1.0 / ADIABAT_LAPSE_K_PER_KM))
ADIABAT_LABEL_KW = {"color": "0.35", "fontsize": 7, "zorder": 1.5, "clip_on": True, "rotation": ADIABAT_ANGLE_DEG,
                    "rotation_mode": "anchor", "transform_rotates_text": True, "ha": "left", "va": "top"}
ADIABAT_LABEL_OFFSET_PT = (6.0, -4.5)
ADIABAT_HALO_LW = 2.0
TRACK_STYLE = {"color": "black", "halo": "white", "lw": 1.2, "halo_lw": 3.2}
COAST_STYLE = {"color": "black", "halo": "white", "lw": 1.1, "halo_lw": 2.3}
AIRCRAFT_FONTSIZE_CURTAIN = 24
AIRCRAFT_CURTAIN_Y = 0.12
TRACK_ZORDER = 4.0
AIRCRAFT_ZORDER = 4.5
CAMERA_GRATICULE_ZORDER = 2.5
CAMERA_SPONGE_STYLE = {"ls": (0, (6, 4)), "lw": 1.0, "halo": "white", "halo_lw": 2.4}
LAYER_LINE_KW = {"color": "black", "lw": 0.8, "ls": (0, (5, 3)), "zorder": 3.0}
LAYER_BAND_KW = {"color": "black", "alpha": 0.2, "lw": 0.0, "zorder": 2.5}
FIG_SIZE_IN = (17.0, 17.2)
OH_FIG_SIZE_IN = (12.6, 12.6)
OH_CBAR_KW = {"shrink": 0.85, "aspect": 25, "pad": 0.01}
HEIGHT_RATIOS = (7.4, 4.4, 4.75, 0.45)
CURTAIN_WIDTH_RATIOS = (4.2, 1.0)
LAYOUT_PADS = {"w_pad": 0.02, "h_pad": 0.05, "wspace": 0.01, "hspace": 0.01}
BOTTOM_CBAR_BOX = (0.0, 0.3, 1.0, 0.55)
CBAR_WIDTH_FRAC = 0.8
OH_CBAR_HEIGHT_FRAC = 0.5
OH_CBAR_WIDTH_IN = 0.17
OH_CBAR_PAD_IN = 0.12
MAP_GAP_IN = 0.3
ISOBAR_DENSITY = 1.25
ISOBAR_RECORDS = 12
FIGURES = ("virtual_airglow_alima_overview", "airglow_slice_comparison", "virtual_airglow_cameras")
LOS_CAMERAS = {"side": ("left", "right"), "vertical": (), "los": ac.CAMERA_ORDER}
WEIGHTINGS = tuple(LOS_CAMERAS)
WEIGHTING_LABELS = {"vertical": "vertical layer weight", "los": "layer weight along the line of sight"}
LOS_MIN_SPAN_FWHM = 1.0
LOS_MAX_STEP_FWHM = 0.6
OPTIONS = ("time", "layer", "region", "oh-cmap", "wind-cmap", "figure", "flight", "weighting", "weather")
WEATHER_PANELS = ("d", "e")
WEATHER_TAG = "weather"
WEATHER_CLOUD_VAR = "cloud_top_temperature"
WEATHER_CBAR_ROWS = 2.5
WEATHER_CBAR_BOXES = ((0.0, 0.2, 1.0, 0.12), (0.0, 0.83, 1.0, 0.12), (0.0, 0.83, 1.0, 0.12))
NPROC = int(os.environ.get("AIRGLOW_NPROC", "32"))
FPS = 12


def coast_style(style):
    """ContourSet properties of a pronounced coastline in the given line style."""
    return {"edgecolor": style["color"], "linewidth": style["lw"],
            "path_effects": plt_helper.halo(style["halo_lw"], style["halo"])}


def colormap(name):
    """Crameri colormap of that name, else the matplotlib one."""
    return getattr(cmc, name) if hasattr(cmc, name) else plt.get_cmap(name)


def layer_index(dsz, layer_km):
    """Index of the Gaussian-layer entry of slices_z (layer_fwhm > 0) whose centre is nearest layer_km."""
    layers = np.flatnonzero(dsz.layer_fwhm.values > 0) if "layer_fwhm" in dsz else np.empty(0, dtype=int)
    if layers.size == 0:
        raise ValueError("slices_z.nc holds no layer entry (layer_fwhm > 0)")
    return int(layers[nearest_index(dsz.z.values[layers], layer_km * 1e3)])


def flight_window(S, track_file):
    """Model times [s] of the first and last fix of the whole flight: the track file named in track.nc, else track.nc."""
    if not os.path.exists(track_file):
        return float(S.trk_t[0]), float(S.trk_t[-1])
    t = pd.to_datetime(pd.read_csv(track_file).time_utc, utc=True).dt.tz_localize(None).values
    s = (t[[0, -1]] - np.datetime64(S.t0)) / np.timedelta64(1, "s")
    return float(s[0]), float(s[1])


def flight_settings(sim, layer_km, region=None):
    """run_settings of the overview plus the extra map levels, the OH-layer entry, the flight track and its virtual-lidar
    temperature and T' curtains."""
    S = with_retries(run_settings, sim, "t", region, (TPRIME_LEVEL_M, UPPER_WIND_LEVEL_M))
    track = plt_helper.read_track(f"{RUNDIR}/{sim}/track.nc", TVAR)
    S.trk_t, S.trk_x, S.trk_y, S.trk_alt, S.trk_zcr, S.trk_wind, S.trk_temp = (
        track.trk_t, track.trk_x, track.trk_y, track.trk_alt, track.trk_zcr, track.trk_wind, track.trk_profile)
    S.trk_w = plt_helper.read_track(f"{RUNDIR}/{sim}/track.nc", WVAR).trk_profile[:S.trk_t.size]
    track_file = track.track_file
    datasets = open_slices(sim)
    dsz = datasets[0]
    S.kz_tprime_map, S.kz_wind_up = (plain_level_index(dsz, lev) for lev in (TPRIME_LEVEL_M, UPPER_WIND_LEVEL_M))
    S.kz_layer = layer_index(dsz, layer_km)
    S.layer_m = (float(dsz.z.values[S.kz_layer]), float(dsz.layer_fwhm.values[S.kz_layer]))
    S.plevs[S.kz_layer], S.reduce[S.kz_layer] = np.empty(0), False
    xs, ys = dsz.x.values / 1e3, dsz.y.values / 1e3
    S.grid_km = (float(xs[0]), float(xs[1] - xs[0]), float(ys[0]), float(ys[1] - ys[0]))
    S.layer_levels, S.layer_heights_km, S.layer_weights = layer_profile(sim, S.layer_m)
    S.los_kzs, S.los_z_m, S.los_levels, S.los_column = plain_slices(S, dsz)
    for kz in (S.kz_wind[0], S.kz_wind_up):
        S.plevs[kz] = flight_isobar_levels(S, dsz, kz)
    for ds in datasets:
        ds.close()
    S.ztop_m = float(S.trk_zcr[:, -1].max())
    S.window_t = flight_window(S, track_file)
    S.lid_temp, S.lid_t, S.lid_z = plt_helper.alima_curtain(S, S.trk_temp, LIDAR_ZMIN_KM, None)
    S.lid_tp = plt_helper.alima_curtain(S, S.trk_temp, CURTAIN_ZMIN_KM, LIDAR_VERT_CUTOFF_KM)[0]
    S.temp_lim = profile_limits(S)
    return S


def plain_slices(S, dsz):
    """Plain slices_z entries (layer_fwhm == 0) across the layer by height: indices, heights [m], the fractional position
    of each layer level among them (ends held) and each entry's weight in the layer mean of a column interpolated so."""
    zc, fwhm = S.layer_m
    z = dsz.z.values
    plain = np.flatnonzero((dsz.layer_fwhm.values == 0.0) & (np.abs(z - zc) <= LAYER_CUTOFF_FWHM * fwhm))
    kzs = plain[np.argsort(z[plain])]
    index = np.arange(kzs.size, dtype=float)
    if kzs.size < 2:
        return [int(k) for k in kzs], z[kzs], np.zeros(S.layer_heights_km.size), np.ones(kzs.size)
    levels = np.interp(S.layer_heights_km * 1e3, z[kzs], index)
    hats = np.array([np.interp(levels, index, row) for row in np.eye(kzs.size)])
    return [int(k) for k in kzs], z[kzs], levels, hats @ (S.layer_weights / S.layer_weights.sum())


def slices_resolve_layer(S):
    """True when the plain slices span LOS_MIN_SPAN_FWHM of the layer and lie at most LOS_MAX_STEP_FWHM apart."""
    z, fwhm = S.los_z_m, S.layer_m[1]
    return z.size > 1 and z[-1] - z[0] >= LOS_MIN_SPAN_FWHM * fwhm and np.diff(z).max() <= LOS_MAX_STEP_FWHM * fwhm


def pinned_slices(S, stack):
    """T' of the plain slices (stack[..., 1:]) shifted per column so that their layer mean equals the layer output
    (stack[..., 0])."""
    slices = stack[..., 1:]
    return slices + (stack[..., 0] - slices @ S.los_column.astype(slices.dtype))[..., None]


def animation_records(S):
    """slices_z records from the start of the run up to the end of the flight track."""
    return [it for it in S.frames if S.times[it] <= S.trk_t[-1]]


def layer_profile(sim, layer_m):
    """Indices, heights [km] and weights of the model levels inside the OH layer as PMAP's layer output takes them:
    Gaussian x level thickness within LAYER_CUTOFF_FWHM of the centre (heights of the first column of data_0.nc)."""
    with xr.open_dataset(f"{RUNDIR}/{sim}/data_0.nc", decode_times=False) as ds:
        heights = ds.zcr.isel(x=0, y=0).values.astype(float)
    zc, fwhm = layer_m
    offset = heights - zc
    levels = np.flatnonzero(np.abs(offset) <= LAYER_CUTOFF_FWHM * fwhm)
    weights = np.exp(-4.0 * np.log(2.0) * (offset[levels] / fwhm) ** 2) * np.gradient(heights)[levels]
    return levels, heights[levels] / 1e3, weights


def flight_isobar_levels(S, dsz, kz):
    """Isobars of a wind map ISOBAR_DENSITY times as dense as the overview's, spanning the smallest to the largest map
    pressure of ISOBAR_RECORDS records spread over the animation."""
    if len(S.plevs[kz]) < 2:
        return S.plevs[kz]
    step = float(S.plevs[kz][1] - S.plevs[kz][0]) / ISOBAR_DENSITY
    records = animation_records(S)
    sample = [records[i] for i in np.linspace(0, len(records) - 1, ISOBAR_RECORDS).round().astype(int)]
    p = [map_pressure(dsz, it, kz, S.reduce[kz]) for it in sample]
    lo, hi = min(np.nanmin(v) for v in p), max(np.nanmax(v) for v in p)
    return np.arange(np.floor(lo / step) * step, hi + step, step)


def profile_limits(S):
    """Fixed temperature axis of the profile panel: product and model temperatures of the whole flight between
    CURTAIN_ZMIN_KM and the curtain top, rounded outward to PROFILE_STEP_K."""
    zmax = curtain_top_km(S)
    product = S.lid_temp[:, (S.lid_z >= CURTAIN_ZMIN_KM) & (S.lid_z <= zmax)]
    zcr = S.trk_zcr / 1e3
    model = S.trk_temp[(zcr >= CURTAIN_ZMIN_KM) & (zcr <= zmax)]
    values = np.concatenate([product.ravel(), model.ravel()])
    lo, hi = np.nanmin(values), np.nanmax(values)
    return np.floor(lo / PROFILE_STEP_K) * PROFILE_STEP_K, np.ceil(hi / PROFILE_STEP_K) * PROFILE_STEP_K


def frame_record(S, hhmm=None):
    """slices_z record of the frame: the one nearest HH:MM UTC on the day of model time 0, else the last the track covers."""
    if hhmm is not None:
        return plt_helper.nearest_record(S.times, S.frames, model_time_of(S, hhmm))
    covered = np.flatnonzero(np.asarray(S.times, dtype=float)[S.frames] <= S.trk_t[-1])
    return S.frames[covered[-1] if covered.size else -1]


def date_numbers(S, t_s):
    """Matplotlib date numbers of the model times t_s [s]."""
    return mdates.date2num(np.array([utc_of(S, t) for t in np.atleast_1d(t_s)]))


def camera_rays(S, k, cam, x, y):
    """Local (x, y, up) unit lines of sight of the image coordinates x, y of camera `cam` (oh_cameras) from the
    aircraft at track sample k: heading from the track, pitch CRUISE_PITCH_DEG, no roll."""
    return pixel_directions(cam, x, y) @ body_axes(np.radians(heading_deg(S, k)), np.radians(CRUISE_PITCH_DEG))


def border_pixels():
    """Image coordinates (x, y) along the outer edge of the image, CAMERA_EDGE_POINTS per side."""
    e = np.linspace(0.0, 1.0, CAMERA_EDGE_POINTS, endpoint=False)
    x0, x1, y0, y1 = -0.5, CAMERA_NX - 0.5, -0.5, CAMERA_NY - 0.5
    x = np.concatenate([x0 + e * (x1 - x0), np.full_like(e, x1), x1 - e * (x1 - x0), np.full_like(e, x0)])
    y = np.concatenate([np.full_like(e, y0), y0 + e * (y1 - y0), np.full_like(e, y1), y1 - e * (y1 - y0)])
    return x, y


def shell_distance_km(rays, altitude_km, layer_km):
    """Great-circle distance along the Earth's surface [km] to where unit rays from altitude_km meet the spherical shell
    at layer_km; NaN for rays that do not rise or do not reach it."""
    ra, rl = EARTH_RADIUS_KM + altitude_km, EARTH_RADIUS_KM + layer_km
    cos_z, sin_z = rays[:, 2], np.hypot(rays[:, 0], rays[:, 1])
    disc = (ra * cos_z) ** 2 + rl ** 2 - ra ** 2
    s = -ra * cos_z + np.sqrt(np.where(disc >= 0.0, disc, np.nan))
    s = np.where((cos_z > 0.0) & (s > 0.0), s, np.nan)
    return EARTH_RADIUS_KM * np.arctan2(s * sin_z, ra + s * cos_z)


def camera_crossings(S, proj4, nav, cam):
    """Fractional grid indices (x, y) where each pixel's line of sight of camera `cam` at navigation nav crosses each
    OH-layer level, and the weights (layer weight x slant path, normalised per ray); each (CAMERA_NY, CAMERA_NX, n)."""
    origin = ac.ecef_from_geodetic(nav["latitude"], nav["longitude"], nav["altitude"])
    matrix = ac.body_from_ecef(nav)
    heights_m = S.layer_heights_km * 1e3
    points = np.stack([ac.pixel_view(cam, *pixel_grid(), origin, matrix, h) for h in heights_m], axis=2)
    lat, lon, _ = ac.geodetic_from_ecef(points)
    mx, my = Proj(proj4)(lon, lat)
    weights = S.layer_weights * np.gradient(np.linalg.norm(points - origin, axis=-1), heights_m, axis=-1)
    weights = weights / weights.sum(axis=-1, keepdims=True)
    x0, dx, y0, dy = S.grid_km
    return (mx / 1e3 - x0) / dx, (my / 1e3 - y0) / dy, weights


def camera_images(crossings, field, levels=None):
    """Image per camera of crossings (camera_crossings): the weighted mean of `field` over each pixel's crossings; field
    (x, y) sampled at every crossing, or (x, y, n) with the third coordinate per level from levels (default 0..n-1)."""
    images = {}
    for cam, (ix, iy, weights) in crossings.items():
        ok = np.isfinite(ix) & np.isfinite(iy)
        coords = [np.where(ok, ix, -1.0).ravel(), np.where(ok, iy, -1.0).ravel()]
        if field.ndim == 3:
            third = np.arange(field.shape[2], dtype=float) if levels is None else levels
            coords.append(np.broadcast_to(third, ix.shape).ravel())
        values = map_coordinates(field, coords, order=1, cval=np.nan).reshape(ix.shape)
        images[cam] = (values * weights).sum(axis=-1)
    return images


def camera_footprints(S, k):
    """Map outlines [km] of the cameras seen from the aircraft at track sample k on the spherical OH-layer shell, placed
    by great-circle distance and azimuth around the aircraft (azimuthal equidistant)."""
    p = np.array([S.trk_x[k], S.trk_y[k]]) / 1e3
    outlines = []
    for cam in ac.CAMERA_ORDER:
        r = camera_rays(S, k, cam, *border_pixels())
        dist = shell_distance_km(r, S.trk_alt[k] / 1e3, S.layer_m[0] / 1e3)
        ok = np.isfinite(dist)
        horizontal = r[ok, :2] / np.maximum(np.hypot(r[ok, 0], r[ok, 1]), np.finfo(float).tiny)[:, None]
        outlines.append(p + dist[ok, None] * horizontal)
    return outlines


def draw_cameras(ax, S, k):
    """Outlines of the airglow-camera footprints around the aircraft at track sample k."""
    if k < 0:
        return
    for corners in camera_footprints(S, k):
        ax.add_patch(Polygon(corners, closed=True, fill=False, edgecolor=CAMERA_STYLE["color"], lw=CAMERA_STYLE["lw"],
                             path_effects=plt_helper.halo(CAMERA_STYLE["halo_lw"], CAMERA_STYLE["halo"]),
                             zorder=TRACK_ZORDER))


def draw_flight(ax, S, k, fontsize, style=TRACK_STYLE):
    """Flown track up to sample k and the aircraft at its tip, turned to the heading there."""
    plt_helper.draw_flight(ax, S, k, fontsize, style, (TRACK_ZORDER, AIRCRAFT_ZORDER), ICON_HALO_LW)


def set_map_limits(ax, x, y):
    """Equal-aspect map over the whole domain, absorbers included (their inner edges are dotted)."""
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(y[0], y[-1])
    ax.set_aspect("equal")


def mark_layer(ax, S):
    """Dashed lines at the OH-layer centre +- FWHM/2."""
    zc, fwhm = S.layer_m
    for z in (zc - fwhm / 2.0, zc + fwhm / 2.0):
        ax.axhline(z / 1e3, **LAYER_LINE_KW)


def curtain_top_km(S):
    """Upper end of the curtain [km]: the base of the top absorber."""
    return (S.ztop_m - S.sponge["wtop"]) / 1e3


def inside_tick_labels(ax):
    """x tick labels inside the axes above the bottom spine, on a small white box; no axis label."""
    ax.tick_params(axis="x", which="both", direction="in", pad=INSIDE_TICK_PAD_PT, labelsize=INSIDE_TICK_FONTSIZE)
    for label in ax.get_xticklabels():
        label.set_bbox(INSIDE_TICK_BOX)


def plot_curtain(ax, S, tval, k, scale):
    """Virtual-lidar T' curtain along the track up to tval on the fixed flight time axis from CURTAIN_ZMIN_KM up,
    OH-layer band, cursor and the aircraft at the bottom of the panel."""
    shown = S.lid_t <= tval
    if shown.sum() > 1:
        ax.pcolormesh(date_numbers(S, S.lid_t[shown]), S.lid_z, S.lid_tp[shown].T, cmap=cmaps.get_wave_cmap(),
                      shading="nearest", rasterized=True, **scale)
    zc, fwhm = S.layer_m
    ax.axhspan((zc - fwhm / 2.0) / 1e3, (zc + fwhm / 2.0) / 1e3, **LAYER_BAND_KW)
    if S.window_t[0] <= tval <= S.window_t[1]:
        xc = date_numbers(S, tval)[0]
        ax.axvline(xc, color="black", lw=CURSOR_LW, ls="--", zorder=TRACK_ZORDER)
        if k >= 0:
            plt_helper.draw_aircraft(ax, xc, AIRCRAFT_CURTAIN_Y, AIRCRAFT_FONTSIZE_CURTAIN, zorder=AIRCRAFT_ZORDER,
                                     transform=ax.get_xaxis_transform(), in_layout=False,
                                     path_effects=plt_helper.halo(ICON_HALO_LW, TRACK_STYLE["halo"]))
    ax.set_xlim(*date_numbers(S, S.window_t))
    ax.set_ylim(CURTAIN_ZMIN_KM, curtain_top_km(S))
    ax.xaxis.set_major_locator(mdates.HourLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.set_ylabel("altitude z / km")
    inside_tick_labels(ax)


def wind_axis(ax, S):
    """Top axis of the profile panel for the vertical wind (+-W_PROFILE_LIM_MS across the panel) with blue tick labels
    inside; returns the function that maps a vertical wind to the temperature axis."""
    lo, hi = S.temp_lim
    span = 2.0 * W_PROFILE_LIM_MS

    def to_temperature(w):
        """Temperature-axis position of a vertical wind."""
        return lo + (np.asarray(w) + W_PROFILE_LIM_MS) / span * (hi - lo)

    def to_wind(t):
        """Vertical wind at a temperature-axis position."""
        return (np.asarray(t) - lo) / (hi - lo) * span - W_PROFILE_LIM_MS

    ax.tick_params(axis="x", which="both", top=False)
    top = ax.secondary_xaxis("top", functions=(to_wind, to_temperature))
    top.xaxis.set_major_locator(FixedLocator(W_PROFILE_TICKS_MS))
    top.xaxis.set_minor_locator(MultipleLocator(W_PROFILE_MINOR_STEP_MS))
    top.xaxis.set_major_formatter(FuncFormatter(lambda v, _pos: f"{v:g}".replace("-", "\N{MINUS SIGN}") + W_PROFILE_UNIT))
    top.tick_params(axis="x", which="both", direction="in", pad=INSIDE_TICK_PAD_PT, labelsize=INSIDE_TICK_FONTSIZE,
                    labelcolor=W_PROFILE_COLOR)
    for label in top.get_xticklabels():
        label.set_bbox(INSIDE_TICK_BOX)
    return to_temperature


def plot_profile(ax, S, tval, k):
    """Product temperature profile at the cursor (red) over the model column at the aircraft (grey) on the flight's fixed
    temperature axis, and the model's vertical wind there (blue, top axis); altitude labels on the right."""
    shown = np.flatnonzero(S.lid_t <= tval)
    if k >= 0:
        ax.plot(S.trk_temp[k], S.trk_zcr[k] / 1e3, color=MODEL_PROFILE_COLOR, lw=MODEL_PROFILE_LW)
    if shown.size:
        ax.plot(S.lid_temp[shown[-1]], S.lid_z, color=PROFILE_COLOR, lw=PROFILE_LW)
    mark_layer(ax, S)
    ax.set_xlim(*S.temp_lim)
    draw_adiabats(ax)
    ax.xaxis.set_major_locator(FixedLocator(PROFILE_TICKS_K))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _pos: f"{v:g} K"))
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    right_y_labels(ax, "altitude z / km")
    inside_tick_labels(ax)
    ax.tick_params(axis="x", labelcolor=PROFILE_COLOR)
    to_temperature = wind_axis(ax, S)
    if k >= 0:
        ax.plot(to_temperature(S.trk_w[k]), S.trk_zcr[k] / 1e3, color=W_PROFILE_COLOR, lw=W_PROFILE_LW,
                zorder=W_PROFILE_ZORDER)


def right_y_labels(ax, label):
    """y tick labels and axis label on the right side only."""
    ax.tick_params(axis="y", labelleft=False, labelright=True)
    ax.yaxis.set_label_position("right")
    ax.set_ylabel(label)


def draw_adiabats(ax):
    """Dry adiabats through the upper end of the temperature scale at ADIABAT_BASES_KM, labelled below the left end of
    the upper one (allive's lines)."""
    for base in ADIABAT_BASES_KM:
        ax.axline((TEMP_CLIM[1], base), slope=-1.0 / ADIABAT_LAPSE_K_PER_KM, **ADIABAT_LINE_KW)
    x = ax.get_xlim()[0]
    ax.text(x, ADIABAT_BASES_KM[0] + (TEMP_CLIM[1] - x) / ADIABAT_LAPSE_K_PER_KM, ADIABAT_TEXT,
            transform=offset_copy(ax.transData, fig=ax.figure, x=ADIABAT_LABEL_OFFSET_PT[0],
                                  y=ADIABAT_LABEL_OFFSET_PT[1], units="points"),
            path_effects=plt_helper.halo(ADIABAT_HALO_LW, "white"), **ADIABAT_LABEL_KW)


def set_map_gap(fig, maps):
    """Hide the x tick labels that reach into the gap between two side-by-side maps of a frozen layout, set the gap to
    MAP_GAP_IN about its centre, and return the two axes boxes."""
    for ax, side in zip(maps, ("right", "left")):
        plt_helper.hide_overhanging_xtick_labels(ax, side)
    left, right = (ax.get_position() for ax in maps)
    mid, half = (left.x1 + right.x0) / 2.0, MAP_GAP_IN / fig.get_figwidth() / 2.0
    maps[0].set_position([mid - half - left.width, left.y0, left.width, left.height])
    maps[1].set_position([mid + half, right.y0, right.width, right.height])
    return [ax.get_position() for ax in maps]


def pin_layout(fig, oh_map, curtain, profile, maps_bottom, cbars_bottom, cbar_columns=(0, 1)):
    """Freeze the layout: gap of the lower maps, curtain row across both, colorbars centred under the map of their
    column in cbar_columns (0 left, 1 right); returns the OH-map colorbar axes right of its labels."""
    fig.draw_without_rendering()
    fig.set_layout_engine("none")
    low, up = set_map_gap(fig, maps_bottom)
    c, p = curtain.get_position(), profile.get_position()
    gap = p.x0 - c.x1
    profile.set_position([up.x1 - p.width, p.y0, p.width, p.height])
    curtain.set_position([low.x0, c.y0, up.x1 - p.width - gap - low.x0, c.height])
    for cax, column in zip(cbars_bottom, cbar_columns):
        box = (low, up)[column]
        center_colorbar(cax, box.width, (box.x0, box.x1))
    box = oh_map.get_position()
    x0 = oh_map.get_tightbbox().transformed(fig.transFigure.inverted()).x1 + OH_CBAR_PAD_IN / fig.get_figwidth()
    height = OH_CBAR_HEIGHT_FRAC * box.height
    return fig.add_axes([x0, box.y0 + (box.height - height) / 2.0, OH_CBAR_WIDTH_IN / fig.get_figwidth(), height])


def center_colorbar(cax, ref_width, span):
    """Colorbar axes CBAR_WIDTH_FRAC * ref_width wide, centred on the figure-fraction x span, at its height."""
    box = cax.get_position()
    width = CBAR_WIDTH_FRAC * ref_width
    cax.set_axes_locator(None)
    cax.set_position([(span[0] + span[1] - width) / 2.0, box.y0, width, box.height])


def require_weather(sim):
    """weather_settings of the run, or a SystemExit when neither its slices_z.nc nor its cube holds the cloud fields."""
    source = field_source(sim)
    if not os.path.exists(source):
        raise SystemExit(f"--weather needs {source} with the 2D cloud fields; {sim} has neither that nor slices_z.nc with them")
    with xr.open_dataset(source, decode_times=False) as ds:
        if WEATHER_CLOUD_VAR not in ds:
            raise SystemExit(f"--weather needs {WEATHER_CLOUD_VAR} in {source}; the run wrote no cloud output")
    return weather_settings(sim)


def hp_label(S):
    """Label part naming the horizontal high-pass of the T' maps."""
    return rf"$T'$: $\lambda_h<{S.cutoff/1e3:.0f}$ km"


def draw_tprime_slice(ax, S, dsz, it, terr, k, prefix=""):
    """T' at the TPRIME_LEVEL_M slice with track, aircraft and camera footprints; returns the colour mesh."""
    pc = plot_tprime_map(ax, dsz, it, S.kz_tprime_map, cmaps.get_wave_cmap(), terr, S, sections=False,
                         coast=coast_style(COAST_STYLE))
    plt_helper.add_inset_label(ax, f"{prefix}z: {km_label(dsz.z.values[S.kz_tprime_map])} km  |  {hp_label(S)}")
    draw_cameras(ax, S, k)
    draw_flight(ax, S, k, AIRCRAFT_FONTSIZE_MAP)
    return pc


def draw_oh_layer(ax, S, dsz, it, terr, k):
    """T' of the OH-layer entry in S.oh_cmap with track, aircraft and camera footprints; returns the colour mesh."""
    S_oh = SimpleNamespace(**{**vars(S), "t_clim": OH_TLIM_K, "t_doubling_from": None})
    pc = plot_tprime_map(ax, dsz, it, S.kz_layer, colormap(S.oh_cmap), terr, S_oh, sections=False, tvar=TVAR,
                         coast=coast_style(OH_COAST_STYLE))
    zc, fwhm = S.layer_m
    plt_helper.add_inset_label(ax, f"OH layer {km_label(zc)} km, FWHM {km_label(fwhm)} km  |  {hp_label(S)}")
    draw_cameras(ax, S, k)
    draw_flight(ax, S, k, AIRCRAFT_FONTSIZE_MAP, OH_TRACK_STYLE)
    return pc


def tprime_mappable(scale):
    """Colour mapping of the T' scale (colour arguments of tprime_scale) for a colorbar without a mesh."""
    norm = scale.get("norm") or Normalize(scale["vmin"], scale["vmax"])
    return ScalarMappable(norm=norm, cmap=cmaps.get_wave_cmap())


def frame_start(S, it, size_in):
    """Model time, track sample, open slices (z, y, x), terrain, map coordinates x, y [km] and a constrained figure of
    size_in for slices_z record it."""
    tval = float(S.times[it])
    datasets = open_slices(S.sim)
    dsz = datasets[0]
    fig = plt.figure(figsize=plt_helper.macro_block_figsize(*size_in, FIG_DPI), layout="constrained")
    fig.get_layout_engine().set(**LAYOUT_PADS)
    return tval, track_index(S, tval), datasets, surface_height(dsz), dsz.x.values / 1e3, dsz.y.values / 1e3, fig


def frame_end(fig, datasets, path):
    """Save the figure of frame_start to path, close it and its slices."""
    fig.savefig(path, dpi=FIG_DPI)
    plt.close(fig)
    for ds in datasets:
        ds.close()


def render_frame(S, it, path):
    """Render and save one overview frame at slices_z record `it`: OH map, T' curtain and profile, two wind maps."""
    tval, k, datasets, terr, x, y, fig = frame_start(S, it, FIG_SIZE_IN)
    dsz = datasets[0]
    z = dsz.z.values
    xname, yname = S.axis_names
    tp_scale, tp_ticks, tp_format = tprime_scale(S)
    coast = coast_style(COAST_STYLE)
    weather = S.weather_panel
    ratios = HEIGHT_RATIOS if not weather else HEIGHT_RATIOS[:-1] + (WEATHER_CBAR_ROWS * HEIGHT_RATIOS[-1],)
    gs = fig.add_gridspec(4, 2, height_ratios=ratios)
    ax_oh = fig.add_subplot(gs[0, :])
    row_c = gs[1, :].subgridspec(1, 2, width_ratios=CURTAIN_WIDTH_RATIOS)
    ax_lid = fig.add_subplot(row_c[0])
    ax_prof = fig.add_subplot(row_c[1], sharey=ax_lid)
    ax_low, ax_up = fig.add_subplot(gs[2, 0]), fig.add_subplot(gs[2, 1])
    if weather:
        cax_tp, cax_wind, cax_precip = plt_helper.cell_colorbar_axes(fig, gs[3, :], WEATHER_CBAR_BOXES)
    else:
        cax_tp, cax_wind = plt_helper.cell_colorbar_axes(fig, gs[3, :], (BOTTOM_CBAR_BOX,) * 2)

    pc_oh = draw_oh_layer(ax_oh, S, dsz, it, terr, k)
    ax_oh.xaxis.tick_top()
    right_y_labels(ax_oh, f"{yname} / km")

    plot_curtain(ax_lid, S, tval, k, tp_scale)
    plt_helper.add_inset_label(ax_lid, rf"virtual ALIMA  |  {LIDAR_PRODUCT}  |  $\lambda_z<{LIDAR_VERT_CUTOFF_KM:g}$ km")
    plot_profile(ax_prof, S, tval, k)
    plt_helper.add_inset_label(ax_prof, f"{utc_stamp(S, tval)} UTC")

    kz_low = S.kz_wind[0]
    wind_colors = cmaps.get_avalanche_report_cmap(S.wind_cmap, len(WIND_LEVELS) - 1)
    cf_low = None if weather == "d" else plot_speed_map(ax_low, dsz, it, kz_low, WIND_LEVELS, wind_colors, terr,
                                                        BARB_COLOR, S, barb_kz=S.kz_sfc, sections=False, coast=coast,
                                                        isobar_labels=False)
    cf_up = None if weather == "e" else plot_speed_map(ax_up, dsz, it, S.kz_wind_up, WIND_LEVELS, wind_colors, terr,
                                                       BARB_COLOR, S, sections=False, coast=coast, barbs=False,
                                                       isobar_labels=False)
    cf = cf_low if cf_low is not None else cf_up
    if weather:
        pc_weather, has_cape = draw_weather(dict(d=ax_low, e=ax_up)[weather], S.weather, tval, dsz, it, coast=coast)
    for ax, kz, name in ((ax_low, kz_low, "d"), (ax_up, S.kz_wind_up, "e")):
        plt_helper.add_inset_label(ax, f"z: {km_label(z[kz])} km" if name != weather else
                                   WEATHER_LABEL if has_cape else WEATHER_LABEL_NO_CAPE)
        ax.set_xlabel(f"{xname} / km")
        draw_flight(ax, S, k, AIRCRAFT_FONTSIZE_MAP)
    ax_low.set_ylabel(f"{yname} / km")
    right_y_labels(ax_up, f"{yname} / km")
    ax_low.set_anchor("E")
    ax_up.set_anchor("W")
    for ax in (ax_oh, ax_low, ax_up):
        set_map_limits(ax, x, y)
    for ax, letter in zip((ax_oh, ax_lid, ax_prof, ax_low, ax_up), "abcde"):
        ax.grid(True)
        plt_helper.add_panel_label(ax, letter)

    fig.colorbar(tprime_mappable(tp_scale), cax=cax_tp, orientation="horizontal", extend="both", ticks=tp_ticks,
                 format=tp_format,
                 label=r"$T'$ / K")
    fig.colorbar(cf, cax=cax_wind, orientation="horizontal", ticks=WIND_TICKS, label=WIND_LABEL)
    if weather:
        fig.colorbar(pc_weather, cax=cax_precip, orientation="horizontal", ticks=PRECIP_LEVELS, label=PRECIP_LABEL)
        weather_column = WEATHER_PANELS.index(weather)
        cax_oh = pin_layout(fig, ax_oh, ax_lid, ax_prof, (ax_low, ax_up), (cax_tp, cax_wind, cax_precip),
                            (0, weather_column ^ 1, weather_column))
    else:
        cax_oh = pin_layout(fig, ax_oh, ax_lid, ax_prof, (ax_low, ax_up), (cax_tp, cax_wind))
    fig.colorbar(pc_oh, cax=cax_oh, extend="both", label=r"$T'$ / K")
    frame_end(fig, datasets, path)


def render_comparison_frame(S, it, path):
    """Render and save one comparison frame at slices_z record `it`: T' at the TPRIME_LEVEL_M slice above the OH
    layer, both with track and camera footprints."""
    tval, k, datasets, terr, x, y, fig = frame_start(S, it, OH_FIG_SIZE_IN)
    dsz = datasets[0]
    xname, yname = S.axis_names
    tp_scale, tp_ticks, tp_format = tprime_scale(S)
    ax_tp, ax_oh = fig.subplots(2, 1, sharex=True)
    pc_tp = draw_tprime_slice(ax_tp, S, dsz, it, terr, k, prefix=f"{utc_stamp(S, tval)} UTC  |  ")
    pc_oh = draw_oh_layer(ax_oh, S, dsz, it, terr, k)
    for ax, letter in zip((ax_tp, ax_oh), "ab"):
        set_map_limits(ax, x, y)
        ax.set_ylabel(f"{yname} / km")
        ax.grid(True)
        plt_helper.add_panel_label(ax, letter)
    ax_oh.set_xlabel(f"{xname} / km")
    fig.colorbar(pc_tp, ax=ax_tp, extend="both", ticks=tp_ticks, format=tp_format, label=r"$T'$ / K", **OH_CBAR_KW)
    fig.colorbar(pc_oh, ax=ax_oh, extend="both", label=r"$T'$ / K", **OH_CBAR_KW)
    frame_end(fig, datasets, path)


def model_time(S, t_unix):
    """Model time [s] of a UNIX time [s]."""
    return float(t_unix) - (np.datetime64(S.t0, "s") - np.datetime64(0, "s")) / np.timedelta64(1, "s")


def output_interval_s(S):
    """Interval [s] between the slices_z records of the run."""
    return float(np.median(np.diff(np.asarray(S.times, dtype=float)[S.frames])))


def tprime_at(S, dsz, tval, planes, kzs):
    """T' of the slices_z entries kzs at model time tval (last axis), linear in time between the records around it, None
    outside the run; planes caches the T' plane per (record, entry) and drops those before the earlier record."""
    times = np.asarray(S.times, dtype=float)[S.frames]
    if not times[0] <= tval <= times[-1]:
        return None
    i = int(np.clip(np.searchsorted(times, tval, side="right") - 1, 0, times.size - 2))
    pair = (S.frames[i], S.frames[i + 1])
    for key in [key for key in planes if key[0] < pair[0]]:
        del planes[key]
    for key in [(it, kz) for it in pair for kz in kzs]:
        if key not in planes:
            planes[key] = tprime_plane(dsz, *key, S.cutoff, TVAR)
    w = (tval - times[i]) / (times[i + 1] - times[i])
    return np.stack([(1.0 - w) * planes[(pair[0], kz)] + w * planes[(pair[1], kz)] for kz in kzs], axis=-1)


def frame_navigation(C, n):
    """Position and attitude of frame n of the measured animation C: its block's, else interpolated from the flight
    track (None without position or attitude)."""
    b = C.frame_block[n]
    return ac.block_nav(C, b) if b >= 0 else ac.navigation_at(C.track, C.frame_time[n])


def track_navigation(S, proj4):
    """Flight track as a reduced file's track (a sample per ac.TRACK_STEP_S): true heading = course corrected for the
    model wind drift, roll of the coordinated turn (zero below ac.ROLL_LIMIT_DEG), pitch CRUISE_PITCH_DEG."""
    t = np.arange(S.trk_t[0], S.trk_t[-1], ac.TRACK_STEP_S)
    x, y, alt, u, v = (np.interp(t, S.trk_t, a) for a in (S.trk_x, S.trk_y, S.trk_alt, *S.trk_wind))
    lon, lat = Proj(proj4)(x, y, inverse=True)
    n = int(plt_helper.TRACK_HEADING_WINDOW_S / ac.TRACK_STEP_S)
    i0, i1 = np.clip(np.arange(t.size) - n, 0, t.size - 1), np.clip(np.arange(t.size) + n, 0, t.size - 1)
    course = Geod(ellps="WGS84").inv(lon[i0], lat[i0], lon[i1], lat[i1])[0]
    ug, vg = (x[i1] - x[i0]) / (t[i1] - t[i0]), (y[i1] - y[i0]) / (t[i1] - t[i0])
    drift = np.degrees(np.arctan2(vg - v, ug - u) - np.arctan2(vg, ug))
    heading = np.mod(course - (drift + 180.0) % 360.0 + 180.0, 360.0)
    rate = np.gradient(np.unwrap(np.radians(heading)), t)
    roll = np.degrees(np.arctan(np.hypot(ug - u, vg - v) * rate / GRAVITY_M_S2))
    unix = t - model_time(S, 0.0)
    return {"time": unix, "sun": ac.sun_elevation(unix, lat, lon), "exposure_time": np.full(t.size, ac.EXPOSURE_S),
            "latitude": lat, "longitude": lon, "altitude": alt,
            "roll": np.where(np.abs(roll) < ac.ROLL_LIMIT_DEG, 0.0, roll), "pitch": np.full(t.size, CRUISE_PITCH_DEG),
            "trueheading": heading, "valid": np.ones(t.size, dtype=bool)}


def model_frame(S):
    """proj4 and extent [km] of the run's own domain, from the topography file its config snapshot names."""
    with open(f"{RUNDIR}/{S.sim}/config.yml") as f:
        return ac.topo_frame(yaml.safe_load(f)["define_orography"]["args"]["filename"])


def camera_settings(S, flight):
    """Settings of the camera animation of `flight` on the map of the model domain: from its reduced file, else from
    the navigation of the flight track (ac.track_settings)."""
    frame = model_frame(S)
    path = ac.reduced_path(flight, ac.LAYER_HEIGHT_M)
    if os.path.exists(path):
        return ac.animation_settings(path, frame)
    return ac.track_settings(flight, track_navigation(S, frame[0]), frame)


def render_camera_frame(S, C, n, dsz, planes, path):
    """Render and save frame n of the measured animation C in its layout: virtual images of the three cameras at that
    frame's navigation (camera_images, slices for S.los_cameras) above the model OH-layer T' with the map overlays."""
    nav = frame_navigation(C, n)
    kzs = [S.kz_layer] + (S.los_kzs if S.los_cameras else [])
    stack = tprime_at(S, dsz, model_time(S, C.frame_time[n]), planes, kzs)
    plane = None if stack is None else stack[..., 0]
    end = utc_stamp(S, float(np.asarray(S.times, dtype=float)[S.frames[-1]]))
    note = ("no model image\nno position or attitude" if nav is None
            else f"no model image\nthe run ends at {end} UTC" if plane is None else None)
    crossings = {} if note else {cam: camera_crossings(S, C.proj4, nav, cam) for cam in ac.CAMERA_ORDER}
    los = {cam: c for cam, c in crossings.items() if cam in S.los_cameras}
    images = camera_images({cam: c for cam, c in crossings.items() if cam not in los}, plane)
    if los:
        images.update(camera_images(los, pinned_slices(S, stack), S.los_levels))
    cmap = ac.image_cmap(colormap(S.oh_cmap))
    model_label = f"PMAP, {output_interval_s(S) / 60:g} min output" + ("" if C.measured else f"\n{TRACK_NAV_LABEL}")
    corner = (ac.block_label(C, C.frame_block[n]).replace(ac.mean_label(C), model_label, 1)
              + (f"\n{S.weighting_label}" if S.weighting_label else ""))
    fig, cax, axes, ax_map = ac.camera_figure()
    for c, (ax, cam) in enumerate(zip(axes, ac.CAMERA_ORDER)):
        ac.camera_panel(ax, images.get(cam, np.full((CAMERA_NY, CAMERA_NX), np.nan)), cam, cmap, OH_TLIM_K, note,
                        corner if c == 0 else None)
    x0, dx, y0, dy = S.grid_km
    nx, ny = dsz.x.size, dsz.y.size
    field = plane if plane is not None else np.full((nx, ny), np.nan)
    im = ax_map.imshow(field.T, cmap=cmap, vmin=-OH_TLIM_K, vmax=OH_TLIM_K, origin="lower",
                       extent=(x0 - dx / 2, x0 + (nx - 0.5) * dx, y0 - dy / 2, y0 + (ny - 0.5) * dy))
    style = CAMERA_SPONGE_STYLE
    shade_sponges_map(ax_map, (x0, x0 + (nx - 1) * dx), (y0, y0 + (ny - 1) * dy), S.sponge, ls=style["ls"],
                      lw=style["lw"], path_effects=plt_helper.halo(style["halo_lw"], style["halo"]))
    zc, fwhm = S.layer_m
    wide = (C.extent[1] - C.extent[0]) >= MAP_LABEL_MIN_ASPECT * (C.extent[3] - C.extent[2])
    ac.map_overlays(ax_map, C, n, f"PMAP  |  OH layer {km_label(zc)} km, FWHM {km_label(fwhm)} km"
                    + ("  |  " if wide else "\n") + hp_label(S), graticule_zorder=CAMERA_GRATICULE_ZORDER)
    ac.finish_camera_figure(fig, cax, axes, im, [None if note else nav] * 3, corner, CAMERA_CBAR_LABEL, path)


def render_camera_frames(S, C, frames, paths):
    """Render the given frames of the measured animation C in increasing order, reusing the open slices and the T'
    planes of the records."""
    datasets = open_slices(S.sim)
    planes = {}
    for n, path in zip(frames, paths):
        with_retries(render_camera_frame, S, C, n, datasets[0], planes, path)
        print(f"[ok] frame {n}", flush=True)
    for ds in datasets:
        ds.close()


def animate_cameras(S, flight, full, hhmm, outdir):
    """virtual_airglow_cameras in the frames of the measured animation of `flight` (or of its track) on the model
    domain: a test frame (ac.frame_nearest) or every frame and the mp4 at the measured frame rate, in step with it."""
    C = camera_settings(S, flight)
    print(f"[i] {flight}: {C.frame_time.size} frames of {C.block_s:g} s, {utc_stamp(S, model_time(S, C.frame_time[0]))}"
          f" to {utc_stamp(S, model_time(S, C.frame_time[-1]))} UTC, {ac.FPS} fps", flush=True)
    if not full:
        n = ac.frame_nearest(C.frame_time, hhmm)
        path = f"{outdir}/test_{utc_stamp(S, model_time(S, C.frame_time[n])).replace(':', '')}_{S.oh_cmap}.png"
        render_camera_frames(S, C, [n], [path])
        print(f"[ok] {path}", flush=True)
        return
    plt_helper.clear_pngs(outdir)
    ac.render_parallel(partial(render_camera_frames, S, C), outdir, C.frame_time.size, NPROC, contiguous=True)
    plt_helper.create_animation(outdir, fps=ac.FPS)


def render_task(task):
    """Pool worker: render (function, settings, record, path); returns the record index."""
    render, S, it, path = task
    render(S, it, path)
    return it


def main():
    """Render the figure of the command line (USAGE): a test frame, or all frames and the mp4."""
    sim = sys.argv[1]
    args = ["--weather=" + WEATHER_PANELS[0] if a == "--weather" else a for a in sys.argv[2:]]
    full = "notest" in args
    opts, unknown = ac.command_options(args, ("notest",), OPTIONS)
    if unknown:
        raise SystemExit(f"unknown arguments {unknown}; usage: {USAGE}")
    weather = opts.get("weather")
    if weather is not None and weather not in WEATHER_PANELS:
        raise SystemExit(f"unknown --weather {weather}; known: {', '.join(WEATHER_PANELS)}")
    if weather and opts.get("figure", FIGURES[0]) != FIGURES[0]:
        raise SystemExit(f"--weather is for --figure={FIGURES[0]} only")
    S = flight_settings(sim, float(opts.get("layer", DEFAULT_LAYER_KM)), opts.get("region"))
    S.weather_panel = weather
    S.weather = require_weather(sim) if weather else None
    S.oh_cmap = opts.get("oh-cmap", ac.IMAGE_CMAP)
    S.wind_cmap = opts.get("wind-cmap", WIND_CMAP)
    figure = opts.get("figure", FIGURES[0])
    if S.wind_cmap not in cmaps.AVALANCHE_REPORT_SCALES:
        raise SystemExit(f"unknown --wind-cmap {S.wind_cmap}; known: {', '.join(cmaps.AVALANCHE_REPORT_SCALES)}")
    if figure not in FIGURES:
        raise SystemExit(f"unknown --figure {figure}; known: {', '.join(FIGURES)}")
    weighting = opts.get("weighting", WEIGHTINGS[0])
    if weighting not in WEIGHTINGS:
        raise SystemExit(f"unknown --weighting {weighting}; known: {', '.join(WEIGHTINGS)}")
    if "weighting" in opts and figure != FIGURES[2]:
        raise SystemExit(f"--weighting is for --figure={FIGURES[2]} only")
    enough = slices_resolve_layer(S)
    if weighting == WEIGHTINGS[2] and not enough:
        raise SystemExit(f"--weighting={weighting} needs plain slices over {LOS_MIN_SPAN_FWHM:g} FWHM of the layer, at "
                         f"most {LOS_MAX_STEP_FWHM:g} FWHM apart, in slices_z.nc of {sim}; found {len(S.los_kzs)}")
    S.los_cameras = LOS_CAMERAS[weighting] if enough else ()
    S.weighting_label = WEIGHTING_LABELS.get(weighting)
    outdir = f"{OUTBASE}/{figure}{'' if weighting == WEIGHTINGS[0] else '_' + weighting}{'_' + WEATHER_TAG if weather else ''}_{sim}"
    os.makedirs(outdir, exist_ok=True)
    print(f"[i] layer entry {S.kz_layer} = {S.layer_m[0]/1e3:g} km, FWHM {S.layer_m[1]/1e3:g} km; curtain "
          f"{S.lid_temp.shape[0]} x {S.lid_temp.shape[1]} bins; track {S.trk_t.size} samples", flush=True)
    if figure == FIGURES[2]:
        print(f"[i] layer weight along the line of sight for the cameras: {', '.join(S.los_cameras) or 'none'}; "
              f"{len(S.los_kzs)} plain slices across the layer"
              + (f" at {', '.join(f'{z / 1e3:.3f}' for z in S.los_z_m)} km" if S.los_kzs else ""), flush=True)
        flight = opts.get("flight", sim.split("_")[0])
        if "flight" not in opts and flight not in ac.flights():
            raise SystemExit(f"--figure={figure} needs --flight= (default: first token of the run name, {flight}); "
                             f"flights with camera data: {', '.join(ac.flights())}")
        animate_cameras(S, flight, full, opts.get("time"), outdir)
        return
    render = dict(zip(FIGURES, (render_frame, render_comparison_frame)))[figure]
    if not full:
        it = frame_record(S, opts.get("time"))
        tval = float(S.times[it])
        k = track_index(S, tval)
        if k >= 0:
            print(f"[i] {utc_of(S, tval)} UTC: aircraft at x {S.trk_x[k]/1e3:.1f} km, y {S.trk_y[k]/1e3:.1f} km, "
                  f"altitude {S.trk_alt[k]:.0f} m, heading {heading_deg(S, k):.1f} deg (ccw from +x)", flush=True)
        tag = f"{S.oh_cmap}_{S.wind_cmap}" if figure == FIGURES[0] else S.oh_cmap
        path = f"{outdir}/test_{str(utc_of(S, tval))[11:16].replace(':', '')}_{tag}.png"
        with_retries(render, S, it, path)
        print(f"[ok] {path}", flush=True)
        return
    records = animation_records(S)
    plt_helper.clear_pngs(outdir)
    print(f"[i] rendering {len(records)} frames ({utc_of(S, S.times[records[0]])} to "
          f"{utc_of(S, S.times[records[-1]])} UTC) with {NPROC} workers", flush=True)
    render_records(render_task, [(render, S, it, f"{outdir}/frame_{it:04d}.png") for it in records], NPROC)
    plt_helper.create_animation(outdir, fps=FPS)


if __name__ == "__main__":
    main()
