import glob
import os
import sys
import time
from functools import partial
from pathlib import Path
from multiprocessing import Pool
from types import SimpleNamespace

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import numpy as np
import xarray as xr

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
from matplotlib.ticker import AutoMinorLocator, FuncFormatter
from cmcrameri import cm as cmc
import scipy.ndimage

import yaml

import cmaps
import filter
import plt_helper

plt.style.use(Path(__file__).with_name("latex_default.mplstyle"))

DEFAULT_T0_UTC = "2020-01-01T00:00"
CORAL_FRAME = {
    "site": "CORAL",
    "lidar_zmin_m": 0.0,
    "section_xy_m": (0.0, 0.0),
    "axis_names": ("streamwise x", "spanwise y"),
    "tprime_levels_m": (20000.0, 40000.0, 60000.0),
    "tprime_factors": (1.0, 1.0, 1.0),
    "wind_levels_m": (5000.0, 40000.0, 60000.0),
    "speed_lev_low": np.arange(0, 41, 2.5),
    "speed_lev_up": np.arange(0, 171, 10),
    "gw_hp_cutoff_m": 500e3,
    "t_clim": 20.0,
    "t_doubling_from": None,
    "w_clim": 16.0,
    "u_contour_step": 15.0,
    "barb_stride": 100,
    "speed_ticks_up": None,
    "isobars": True,
}
ICELAND_FRAME = {
    "site": "Bárðarbunga",
    "lidar_zmin_m": 0.0,
    "section_xy_m": None,
    "axis_names": ("x", "y"),
    "tprime_levels_m": (10000.0, 30000.0, 50000.0),
    "tprime_factors": (1.0, 1.0, 1.0),
    "wind_levels_m": (3000.0, 30000.0, 50000.0),
    "speed_lev_low": np.arange(0, 46, 2.5),
    "speed_lev_up": np.concatenate([np.arange(0, 20, 10), np.arange(20, 40, 2), np.arange(40, 111, 5)]),
    "gw_hp_cutoff_m": 400e3,
    "t_clim": 16.0,
    "t_doubling_from": 0.5,
    "w_clim": 20.0,
    "u_contour_step": 10.0,
    "barb_stride": 160,
    "speed_ticks_up": (0, 20, 30, 40, 60, 80, 100),
    "isobars": True,
}
REGIONS = {
    "default": {
        "site": "lidar",
        "lidar_zmin_m": 15000.0,
        "section_xy_m": None,
        "axis_names": ("x", "y"),
        "tprime_levels_m": (20000.0, 40000.0, 60000.0),
        "tprime_factors": (1.0, 1.0, 1.0),
        "wind_levels_m": (5000.0, 40000.0, 60000.0),
        "speed_lev_low": np.arange(0, 41, 2.5),
        "speed_lev_up": np.arange(0, 121, 10),
        "gw_hp_cutoff_m": None,
        "t_clim": 16.0,
        "t_doubling_from": 0.5,
        "w_clim": 8.0,
        "u_contour_step": 10.0,
        "barb_stride": 100,
        "speed_ticks_up": None,
        "isobars": True,
    },
    "darwin": CORAL_FRAME,
    "sam": CORAL_FRAME,
    "janmayen": {
        "site": "Beerenberg",
        "lidar_zmin_m": 12000.0,
        "section_xy_m": None,
        "axis_names": ("x", "y"),
        "tprime_levels_m": (1500.0, 12000.0, 50000.0),
        "tprime_factors": (5.0, 10.0, 1.0),
        "wind_levels_m": (1500.0, 12000.0, 50000.0),
        "speed_lev_low": np.arange(0, 41, 2.5),
        "speed_lev_up": np.concatenate([np.arange(0, 20, 2), np.arange(20, 61, 5)]),
        "gw_hp_cutoff_m": 200e3,
        "t_clim": 12.0,
        "t_doubling_from": None,
        "w_clim": 6.0,
        "u_contour_step": 5.0,
        "barb_stride": 100,
        "speed_ticks_up": None,
        "isobars": True,
    },
    "iceland": ICELAND_FRAME,
    "iceland_se": {**ICELAND_FRAME, "site": r"61.2$^{\circ}$N 9.4$^{\circ}$W", "section_xy_m": (112e3, -92e3),
                   "w_clim": 3.0},
    "iceagnesi": {**ICELAND_FRAME, "site": "summit", "tprime_levels_m": (13000.0, 30000.0, 50000.0),
                  "wind_levels_m": (2000.0, 30000.0, 50000.0), "gw_hp_cutoff_m": 250e3, "w_clim": 10.0,
                  "isobars": False},
}
GW_HP_CUTOFF_MAX_M = 500e3
GW_HP_CUTOFF_DOMAIN_FRACTION = 1.0 / 3.0
HOUR_TICK_STEPS_H = (1.0, 2.0, 3.0, 6.0, 12.0, 24.0)
HOUR_TICK_MAX_INTERVALS = 12
DATE_FORMAT = "%a %d %b"
READ_RETRIES = 4
READ_RETRY_WAIT_S = 5.0
N_PRESSURE_LEVELS = 26
PRESSURE_LW = 0.35
PRESSURE_SMOOTH_CELLS = 6.0
U_SMOOTH_CELLS = (6.0, 10.0)
ISENTROPES = np.array([275, 285, 295, 305, 315, 330, 350, 375, 400, 430, 470, 520,
                       580, 650, 730, 830, 950, 1100, 1300, 1550, 1900, 2400, 3100,
                       4100, 5500, 7300, 9500, 12000, 15500, 20000, 26000, 33000,
                       42000, 54000, 69000])
ISENTROPE_LABEL_X = 0.09     # axes fraction: label column, inset from the left spine
ISENTROPE_LABEL_ZMAX = 0.88  # axes fraction: label ceiling, below the panel title box
# The list is quasi-geometric (ratio ~1.28), which keeps the isentrope spacing in
# panel (a) roughly uniform in z; theta grows to ~7e4 K at the 120 km model top, so
# the list must run that far or the contours stop dead around 90 km (the old 9500 K
# ceiling). Extend it if a run's lid goes higher.
SPONGE_COLOR = "black"
SPONGE_LW = 1.0
SPONGE_LS = (0, (1, 1.4))
LIDAR_CUTOFF_M = 20000.0
LIDAR_DZ_M = 200.0
LIDAR_BLIND_COLOR = "0.85"
NPROC = int(os.environ.get("DYN_NPROC", "32"))
FPS = 12
FIG_DPI = 110
FIG_SIZE_IN = (12.6, 11.0)  # rounded up to whole macro blocks at render time -> 1392x1216

ON_JUPITER = Path("/e/project1/gwturb").is_dir()
RUNDIR = "/e/scratch/gwturb/binder5" if ON_JUPITER else "/scratch/b/b309199"
OUTBASE = ("/e/project1/gwturb/binder5" if ON_JUPITER else "/work/bd0620/b309199") + "/mapy/data/pmap-animations"

G, RD, CP, P0 = 9.80616, 287.05, 1004.0, 1.0e5

XLBL, YPP = 0.04, 0.93
XPP = 1 - XLBL
YPP_TOP = 0.965
BOX_RND = {"boxstyle": "round", "lw": 0.67, "facecolor": "white", "edgecolor": "black"}
BOX_CIR = {"boxstyle": "circle", "lw": 0.67, "facecolor": "white", "edgecolor": "black"}
LABEL_ZORDER = 5


def panel_letter(ax, letter):
    """Bold panel letter in a circle, top right, above contour labels."""
    ax.text(XPP, YPP, letter, transform=ax.transAxes, weight="bold", ha="right", bbox=BOX_CIR,
            zorder=LABEL_ZORDER)


def panel_label(ax, text, y=YPP, va="baseline"):
    """Descriptive label in a round box, top left, above contour labels."""
    ax.text(XLBL, y, text, transform=ax.transAxes, ha="left", va=va, bbox=BOX_RND, zorder=LABEL_ZORDER)


def km_label(z_m):
    """Altitude [m] as a km label rounded to 0.5 km ("1.5", "40")."""
    return f"{np.round(z_m / 500.0) / 2.0:g}"


def level_norm(lev, cmap):
    """One colour step per interval (BoundaryNorm) for non-uniform levels; None keeps the linear map."""
    steps = np.diff(lev)
    return None if np.allclose(steps, steps[0]) else BoundaryNorm(lev, cmap.N, extend="max")


def tprime_scale(S):
    """Colour arguments, colorbar ticks and tick formatter of the T' panels: linear within ±t_clim, or plt_helper's
    halved doubling bins from ±t_doubling_from to ±t_clim, the white middle bin labelled once."""
    if S.t_doubling_from is None:
        return {"vmin": -S.t_clim, "vmax": S.t_clim}, None, None
    lev, ticks = plt_helper.doubling_scale(S.t_doubling_from, S.t_clim)
    ticks = np.sort(np.append(ticks[np.abs(ticks) > S.t_doubling_from], 0.0))
    fmt = FuncFormatter(lambda x, _pos: rf"$\pm{S.t_doubling_from:g}$" if x == 0 else rf"${x:g}$")
    return {"norm": BoundaryNorm(lev, cmaps.get_wave_cmap().N, clip=True)}, ticks, fmt


def nearest_index(values, target):
    """Index of the entry of `values` closest to `target`."""
    return int(np.argmin(np.abs(np.asarray(values) - target)))


def region_key(sim, region=None):
    """REGIONS key: the given region, else the sim-name prefix, else the generic default."""
    if region is not None:
        return region
    prefix = sim.split("_")[0]
    return prefix if prefix in REGIONS else "default"


def region_settings(sim, region=None):
    """REGIONS entry for the given region or the sim-name prefix; the generic default for unknown regions."""
    return REGIONS[region_key(sim, region)]


def with_retries(fn, *args):
    """fn(*args), repeated on the transient HDF5 read errors of files PMAP is still writing."""
    for attempt in range(READ_RETRIES):
        try:
            return fn(*args)
        except (OSError, RuntimeError) as err:
            if attempt == READ_RETRIES - 1:
                raise
            print(f"[warn] {err!r}; retry {attempt + 1}", flush=True)
            time.sleep(READ_RETRY_WAIT_S)


def open_slices(sim):
    d = f"{RUNDIR}/{sim}"
    dsz = xr.open_dataset(f"{d}/slices_z.nc", decode_times=False)
    dsy = xr.open_dataset(f"{d}/slices_y.nc", decode_times=False)
    dsx = xr.open_dataset(f"{d}/slices_x.nc", decode_times=False)
    return dsz, dsy, dsx


def static_field(da):
    """Field without its time axis (record 1, since record 0 can be a NaN dummy)."""
    return da.isel(time=1) if "time" in da.dims else da


def highest_slice(ds, dim):
    """Position [m] along `dim` of the slice in `ds` over the highest ground (the first on a tie)."""
    ground = static_field(ds.zcr).isel(z=0)
    peak = ground.max(dim=[d for d in ground.dims if d != dim])
    return float(ds[dim].values[int(np.argmax(peak.values))])


def section_positions(dsx, dsy, reg):
    """x of the yz and y of the xz section [m]: the region's fixed point, else the output
    slices over the highest ground."""
    if reg["section_xy_m"] is not None:
        return reg["section_xy_m"]
    return highest_slice(dsx, "x"), highest_slice(dsy, "y")


def gw_hp_cutoff(reg, dsz):
    """Horizontal T' high-pass cutoff [m]: the region's value, else a third of the shorter
    domain side, at most GW_HP_CUTOFF_MAX_M."""
    if reg["gw_hp_cutoff_m"] is not None:
        return reg["gw_hp_cutoff_m"]
    extent = min(float(np.ptp(dsz.x.values)), float(np.ptp(dsz.y.values)))
    return min(GW_HP_CUTOFF_MAX_M, GW_HP_CUTOFF_DOMAIN_FRACTION * extent)


def pressure_hpa(exner):
    return P0 / 100.0 * exner ** (CP / RD)


def terrain_following(dsz, kz):
    """True if the z slice departs from its nominal height somewhere (inside the terrain-following layer)."""
    return plt_helper.is_terrain_following(static_field(dsz.zcr.isel(z=kz)).values, dsz.z.values[kz])


def map_pressure(dsz, it, kz, reduce):
    """Pressure [hPa] on a z slice; with `reduce`, taken from the level's physical height (zcr) to its
    nominal height (z) with the local temperature."""
    ex = dsz.exner_total.isel(time=it, z=kz).values
    p = pressure_hpa(ex)
    if not reduce:
        return p
    t = dsz.theta_total.isel(time=it, z=kz).values * ex
    zcr = static_field(dsz.zcr.isel(z=kz)).values
    return plt_helper.pressure_at_height(p, t, zcr, dsz.z.values[kz]).astype(p.dtype)


def smoothed_pressure(dsz, it, kz, reduce):
    """Map pressure [hPa] (see map_pressure), Gaussian-smoothed over PRESSURE_SMOOTH_CELLS."""
    return scipy.ndimage.gaussian_filter(map_pressure(dsz, it, kz, reduce), PRESSURE_SMOOTH_CELLS)


def fixed_pressure_levels(dsz, kz, last, reduce, n=N_PRESSURE_LEVELS):
    """n isobar levels over the 0.5-99.5 percentile map pressure of record 1, or of record `last`
    where record 1 is uniform at the field's precision; empty if both are."""
    for it in (1, last):
        p = map_pressure(dsz, it, kz, reduce)
        lev = np.linspace(np.nanpercentile(p, 0.5), np.nanpercentile(p, 99.5), n)
        if np.unique(lev.astype(p.dtype)).size == n:
            return lev
    return lev[:0]


def draw_isobars(ax, x, y, dsz, it, kz, levels, color, lw, reduce):
    """Smoothed isobars with every 5th level labelled; nothing for fewer than 2 levels."""
    if len(levels) < 2:
        return
    cs = ax.contour(x, y, smoothed_pressure(dsz, it, kz, reduce).T, levels=levels, colors=color,
                    linewidths=lw)
    ax.clabel(cs, cs.levels[::5], fontsize=6, fmt="%.3g", colors=color)


def surface_k(dsz):
    return 0 if float(dsz.z.values[0]) < 100.0 else None


def surface_height(dsz):
    k = surface_k(dsz)
    if k is None:
        return None
    return static_field(dsz.zcr.isel(z=k)).values


def draw_map_marks(ax, x, y, terr, S):
    """Coastline, dashed section lines and dashed cube footprints on a map."""
    if terr is not None:
        ax.contour(x, y, terr.T, levels=[20.0], colors="dimgray", linewidths=0.5)
    ax.axvline(S.x_yz / 1e3, color="black", ls="--", lw=0.8)
    ax.axhline(S.y_xz / 1e3, color="black", ls="--", lw=0.8)
    for x0, x1, y0, y1 in S.rects:
        ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], color="black", ls="--", lw=1.0)


def plot_tprime_map(ax, dsz, it, kz, cmap, terr, S, factor=1.0):
    """Same cross-section as the wind map (isobars, terrain, lines, cube boxes) but color =
    T' from the separable zonal+meridional Butterworth high-pass; no barbs."""
    x = dsz.x.values / 1e3
    y = dsz.y.values / 1e3
    th = dsz.theta_total.isel(time=it, z=kz).values
    ex = dsz.exner_total.isel(time=it, z=kz).values
    t = th * ex
    spacing = (float(dsz.x.values[1] - dsz.x.values[0]), float(dsz.y.values[1] - dsz.y.values[0]))
    tp = t - filter.butterworth_lowpass_axes(t, spacing, S.cutoff)
    pc = ax.pcolormesh(x, y, factor * tp.T, cmap=cmap, rasterized=True, **tprime_scale(S)[0])
    draw_isobars(ax, x, y, dsz, it, kz, S.plevs[kz][::2], "grey", 0.28, S.reduce[kz])
    draw_map_marks(ax, x, y, terr, S)
    shade_sponges_map(ax, x, y, S.sponge)
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    return pc


def gw_field(ds, it, sel_dim, sel_idx, variant, dh_m, cutoff_m):
    """GW colour field on a vertical slice: w, or T minus its Butterworth low-pass along the
    slice (horizontal only: jet-region mountain waves reach lambda_z ~ 30-45 km)."""
    if variant == "w":
        return ds.uvelz.isel(time=it, **{sel_dim: sel_idx}).values
    th = ds.theta_total.isel(time=it, **{sel_dim: sel_idx}).values
    ex = ds.exner_total.isel(time=it, **{sel_dim: sel_idx}).values
    t = th * ex
    return t - filter.butterworth_lowpass_axes(t, dh_m, cutoff_m, axes=(0,))


def isentrope_label_points(th_xz, x, zk, every=4):
    """Manual clabel anchors for panel (a): put every `every`-th isentrope's label on a
    vertical line inset from the left spine, at the altitude where the local theta
    profile there crosses that level. Returns (levels, points) for ax.clabel(manual=...),
    which labels the contour nearest each point among the levels passed.

    Automatic placement dropped labels on the left spine, where they were clipped, and
    -- once ISENTROPES was extended to the 120 km lid -- on top of the panel title box.
    The anchor column sits upwind of the wave field, so the crossing altitude is a clean
    match for the intended contour. Levels that stay inside the title band, or that the
    column never crosses, are simply left unlabelled; the contours are still drawn."""
    ix = int(np.argmin(np.abs(x - (x[0] + ISENTROPE_LABEL_X * (x[-1] - x[0])))))
    prof = np.maximum.accumulate(np.nan_to_num(th_xz[ix, :], nan=0.0))  # interp needs increasing xp
    xl = float(x[ix])
    zmax = zk[0] + ISENTROPE_LABEL_ZMAX * (zk[-1] - zk[0])
    levels, pts = [], []
    for lev in ISENTROPES[::every]:
        if not prof[0] <= lev <= prof[-1]:
            continue
        zl = float(np.interp(lev, prof, zk))
        if zl > zmax:
            continue
        levels.append(lev)
        pts.append((xl, zl))
    return levels, pts


def lidar_curtain(sim, x_m, y_m, z0_m, records):
    """Virtual-lidar T'(t, z) over the slices_x `records` in the column nearest (x_m, y_m): profiles on
    a uniform z grid from z0_m to the top minus their Butterworth vertical low-pass (LIDAR_CUTOFF_M)."""
    _, _, dsx = open_slices(sim)
    ix = nearest_index(dsx.x.values, x_m)
    jy = nearest_index(dsx.y.values, y_m)
    col = dsx.isel(x=ix, y=jy, time=records)
    t_full = col.theta_total.values * col.exner_total.values
    zcr = static_field(dsx.zcr.isel(x=ix, y=jy)).values
    times = col.time.values
    dsx.close()

    zu = np.arange(z0_m, float(dsx.z.values[-1]) + LIDAR_DZ_M / 2, LIDAR_DZ_M)
    tp = np.full((len(times), len(zu)), np.nan)
    for i in range(len(times)):
        prof = np.interp(zu, zcr, t_full[i])
        tp[i] = prof - filter.butterworth_lowpass_axes(prof, LIDAR_DZ_M, LIDAR_CUTOFF_M, axes=(0,))
    return times, zu, tp


def sim_reftime(sim):
    """UTC of model_time 0 from the run's config snapshot (`reftime`, the same value
    PMAP stamps into the output time units). None if the yml predates the entry."""
    for f in sorted(glob.glob(f"{RUNDIR}/{sim}/*.yml")):
        try:
            c = yaml.safe_load(open(f))
        except Exception:
            continue
        if isinstance(c, dict) and "reftime" in c:
            # np.datetime64 wants naive ISO8601 with "T"; reftime is UTC by convention
            return str(c["reftime"]).strip().replace("Z", "").replace("+00:00", "").replace(" ", "T")
    return None


def sponge_params(sim):
    """Absorber widths [m] from the run's config snapshot (any yml in the run dir)."""
    for f in sorted(glob.glob(f"{RUNDIR}/{sim}/*.yml")):
        try:
            c = yaml.safe_load(open(f))
        except Exception:
            continue
        if isinstance(c, dict) and "absorber" in c:
            a = c["absorber"]
            if "xbnd_nwidth" in a or "top_depth" in a:  # real_cases schema: width in cells
                dx = (float(c["xmax"]) - float(c["xmin"])) / (int(c["nx"]) - 1)
                dy = (float(c["ymax"]) - float(c["ymin"])) / (int(c["ny"]) - 1)
                return {"wx": float(a.get("xbnd_nwidth", 0)) * dx,
                        "wy": float(a.get("ybnd_nwidth", 0)) * dy,
                        "wtop": float(a.get("top_depth", 0.0))}
            return {"wx": float(a.get("widthx", 0.0)), "wy": float(a.get("widthy", 0.0)),
                    "wtop": float(a.get("depth", 0.0))}
    return {"wx": 0.0, "wy": 0.0, "wtop": 0.0}


def shade_sponges_map(ax, x, y, sp):
    """Thin dotted line along the absorber inner edge (a rectangle when both wx,wy>0)."""
    kw = dict(color=SPONGE_COLOR, lw=SPONGE_LW, ls=SPONGE_LS, zorder=3.0,
              solid_capstyle="butt")
    wx, wy = sp["wx"] / 1e3, sp["wy"] / 1e3
    x0, x1, y0, y1 = x[0], x[-1], y[0], y[-1]
    xin0, xin1, yin0, yin1 = x0 + wx, x1 - wx, y0 + wy, y1 - wy
    ya, yb = (yin0, yin1) if sp["wy"] > 0 else (y0, y1)
    xa, xb = (xin0, xin1) if sp["wx"] > 0 else (x0, x1)
    if sp["wx"] > 0:
        ax.plot([xin0, xin0], [ya, yb], **kw)
        ax.plot([xin1, xin1], [ya, yb], **kw)
    if sp["wy"] > 0:
        ax.plot([xa, xb], [yin0, yin0], **kw)
        ax.plot([xa, xb], [yin1, yin1], **kw)


def shade_sponges_section(ax, h, ztop_km, sp, lateral_key):
    """Dotted line along the absorber inner edge: lateral edges + top edge (inverted-U)."""
    kw = dict(color=SPONGE_COLOR, lw=SPONGE_LW, ls=SPONGE_LS, zorder=3.0,
              solid_capstyle="butt")
    w = sp[lateral_key] / 1e3
    hin0, hin1 = h[0] + w, h[-1] - w
    ztop_in = ztop_km - sp["wtop"] / 1e3
    za, zb = (0.0, ztop_in) if sp["wtop"] > 0 else (0.0, ztop_km)
    xa, xb = (hin0, hin1) if sp[lateral_key] > 0 else (h[0], h[-1])
    if sp[lateral_key] > 0:
        ax.plot([hin0, hin0], [za, zb], **kw)
        ax.plot([hin1, hin1], [za, zb], **kw)
    if sp["wtop"] > 0:
        ax.plot([xa, xb], [ztop_in, ztop_in], **kw)


def cube_footprints(sim):
    """Footprints of the run's cube outputs; tolerates partial/corrupt files (e.g. a
    cube_N.tmp.nc left behind by an aborted run)."""
    rects = []
    for f in sorted(glob.glob(f"{RUNDIR}/{sim}/cube_[0-9]*.nc")):
        if ".tmp" in os.path.basename(f):
            continue
        try:
            with xr.open_dataset(f, decode_times=False) as c:
                rects.append((float(c.x.min()) / 1e3, float(c.x.max()) / 1e3,
                              float(c.y.min()) / 1e3, float(c.y.max()) / 1e3))
        except Exception as e:
            print(f"[warn] skipping unreadable cube file {f}: {e}", flush=True)
    return rects


def plot_speed_map(ax, dsz, it, kz, lev, cmap, terr, barbcolor, S, barb_kz=None):
    """Wind-speed map with isobars, barbs, absorber edges, coastline, section lines and cube boxes."""
    x = dsz.x.values / 1e3
    y = dsz.y.values / 1e3
    u = dsz.uvelx.isel(time=it, z=kz).values
    v = dsz.uvely.isel(time=it, z=kz).values
    spd = np.sqrt(u**2 + v**2)
    cf = ax.contourf(x, y, spd.T, levels=lev, cmap=cmap, norm=level_norm(lev, cmap), extend="max")
    draw_isobars(ax, x, y, dsz, it, kz, S.plevs[kz], "black", PRESSURE_LW, S.reduce[kz])
    s = S.barb_stride
    kb = kz if barb_kz is None else barb_kz
    ub = dsz.uvelx.isel(time=it, z=kb).values
    vb = dsz.uvely.isel(time=it, z=kb).values
    ax.barbs(x[::s], y[::s], ub[::s, ::s].T, vb[::s, ::s].T, length=4.5,
             linewidth=0.6, color=barbcolor)
    shade_sponges_map(ax, x, y, S.sponge)
    draw_map_marks(ax, x, y, terr, S)
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    return cf


def common_records(sim, datasets):
    """Complete records of each slice file (z, y, x order) up to the last model time all three hold."""
    recs = [plt_helper.complete_records(f"{RUNDIR}/{sim}/slices_{k}.nc", ds.time.values)
            for k, ds in zip("zyx", datasets)]
    if min(r.size for r in recs) < 2:
        raise ValueError(f"{sim}: a slice file holds fewer than 2 complete records; try again later")
    t_last = min(float(ds.time.values[r[-1]]) for r, ds in zip(recs, datasets))
    return [[int(i) for i in r if ds.time.values[i] <= t_last] for r, ds in zip(recs, datasets)]


def utc_of(S, t_s):
    """UTC of model time t_s [s] as numpy datetime64."""
    return np.datetime64(S.t0) + np.timedelta64(int(t_s), "s")


def run_settings(sim, variant, region=None):
    """Region table entry plus everything derived from the run itself."""
    reg = region_settings(sim, region)
    dsz, dsy, dsx = open_slices(sim)
    frames, _, rec_x = common_records(sim, (dsz, dsy, dsx))
    x_yz, y_xz = section_positions(dsx, dsy, reg)
    z = dsz.z.values
    kz_tprime = tuple(nearest_index(z, lev) for lev in reg["tprime_levels_m"])
    kz_wind = tuple(nearest_index(z, lev) for lev in reg["wind_levels_m"])
    kz_maps = sorted(set(kz_tprime + kz_wind))
    reduce = {kz: terrain_following(dsz, kz) for kz in kz_maps}
    S = SimpleNamespace(
        **reg, sim=sim, variant=variant, region=region_key(sim, region),
        t0=os.environ.get("DYN_T0_UTC") or sim_reftime(sim) or DEFAULT_T0_UTC,
        x_yz=x_yz, y_xz=y_xz, jy=nearest_index(dsy.y.values, y_xz),
        ix=nearest_index(dsx.x.values, x_yz), cutoff=gw_hp_cutoff(reg, dsz),
        kz_tprime=kz_tprime, kz_wind=kz_wind, kz_sfc=surface_k(dsz), reduce=reduce,
        plevs={kz: fixed_pressure_levels(dsz, kz, frames[-1], reduce[kz]) if reg["isobars"] else np.empty(0)
                for kz in kz_maps},
        times=dsz.time.values, frames=frames,
        rects=cube_footprints(sim), sponge=sponge_params(sim))
    dsz.close(); dsy.close(); dsx.close()
    S.cur_t, S.cur_z, S.cur_tp = lidar_curtain(sim, x_yz, y_xz, S.lidar_zmin_m, rec_x)
    days = {str(utc_of(S, S.times[it]))[:10] for it in (frames[0], frames[-1])}
    S.multi_day = len(days) > 1
    return S


def hour_ticks(hmin, hmax):
    """Hour ticks strictly inside (hmin, hmax), at the HOUR_TICK_STEPS_H step that plt_helper.tick_step picks."""
    step = plt_helper.tick_step(hmax - hmin, HOUR_TICK_STEPS_H, HOUR_TICK_MAX_INTERVALS)
    return np.arange((np.floor(hmin / step) + 1.0) * step, hmax, step)


def utc_stamp(S, t_s):
    """HH:MM of model time t_s, with weekday and date in front when the frames span several UTC days."""
    utc = utc_of(S, t_s)
    if not S.multi_day:
        return str(utc)[11:16]
    return utc.astype("datetime64[s]").item().strftime(f"{DATE_FORMAT} %H:%M")


def render_frame(args):
    """Render and save one 9-panel frame; args = (time index, output dir, run settings)."""
    it, outdir, S = args
    tval = float(S.times[it])
    dsz, dsy, dsx = open_slices(S.sim)
    it_y = plt_helper.record_at(dsy.time.values, tval)
    it_x = plt_helper.record_at(dsx.time.values, tval)
    terr = surface_height(dsz)
    xname, yname = S.axis_names

    tp_cmap = cmaps.get_wave_cmap()
    gw_cmap = cmaps.get_vik_white_cmap() if S.variant == "w" else tp_cmap
    tp_scale, tp_ticks, tp_format = tprime_scale(S)
    gw_scale = {"vmin": -S.w_clim, "vmax": S.w_clim} if S.variant == "w" else tp_scale

    fig = plt.figure(figsize=plt_helper.macro_block_figsize(*FIG_SIZE_IN, FIG_DPI),
                     constrained_layout=True)
    fig.get_layout_engine().set(w_pad=0.01, h_pad=0.01, wspace=0.01, hspace=0.01)
    gs = fig.add_gridspec(5, 3, height_ratios=[1.15, 1.0, 0.012, 1.0, 0.06])
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])
    ax_d = fig.add_subplot(gs[1, 0])
    ax_e = fig.add_subplot(gs[1, 1])
    ax_f = fig.add_subplot(gs[1, 2])
    ax_g = fig.add_subplot(gs[3, 0])
    ax_h = fig.add_subplot(gs[3, 1])
    ax_i = fig.add_subplot(gs[3, 2])
    cax_low = fig.add_subplot(gs[4, 0]).inset_axes([0.06, 0.3, 0.88, 0.55])
    cax_up = fig.add_subplot(gs[4, 1]).inset_axes([0.06, 0.3, 0.88, 0.55])
    cax_tp = fig.add_subplot(gs[4, 2]).inset_axes([0.06, 0.3, 0.88, 0.55])
    map_axes = (ax_d, ax_e, ax_f, ax_g, ax_h, ax_i)
    for h in fig.axes:
        if h not in (ax_a, ax_b, ax_c) + map_axes + (cax_low, cax_up, cax_tp):
            h.axis("off")

    x = dsy.x.values / 1e3
    zk = dsy.z.values / 1e3
    dx_m = float(dsy.x.values[1] - dsy.x.values[0])
    gw_xz = gw_field(dsy, it_y, "y", S.jy, S.variant, dx_m, S.cutoff)
    ax_a.pcolormesh(x, zk, gw_xz.T, cmap=gw_cmap, rasterized=True, **gw_scale)
    th_xz = dsy.theta_total.isel(time=it_y, y=S.jy).values
    lab_lev, lab_pts = isentrope_label_points(th_xz, x, zk)
    plain_lev = [lev for lev in ISENTROPES if lev not in lab_lev]
    if plain_lev:
        ax_a.contour(x, zk, th_xz.T, levels=plain_lev, colors="dimgray", linewidths=0.35)
    if lab_pts:
        cs_lab = ax_a.contour(x, zk, th_xz.T, levels=lab_lev, colors="dimgray", linewidths=0.35)
        ax_a.clabel(cs_lab, manual=lab_pts, fontsize=6, fmt="%g K")
    zda = static_field(dsy.zcr.isel(y=S.jy))
    ax_a.plot(x, zda.values[:, 0] / 1e3, lw=1.5, color="black")
    ax_a.axvline(S.x_yz / 1e3, color="black", ls="--", lw=0.8)
    shade_sponges_section(ax_a, x, float(zk[-1]), S.sponge, "wx")
    panel_letter(ax_a, "a")
    d_extra = "" if S.variant == "w" else rf", $T'$: $\lambda_h<{S.cutoff/1e3:.0f}$ km"
    panel_label(ax_a, f"y: {dsy.y.values[S.jy]/1e3:.0f} km" + d_extra)
    ax_a.set_ylabel("altitude z / km")
    ax_a.xaxis.tick_top()
    ax_a.xaxis.set_label_position("top")
    ax_a.set_xlabel(f"{xname} / km")

    yy = dsx.y.values / 1e3
    dy_m = float(dsx.y.values[1] - dsx.y.values[0])
    gw_yz = gw_field(dsx, it_x, "x", S.ix, S.variant, dy_m, S.cutoff)
    ax_b.pcolormesh(yy, zk, gw_yz.T, cmap=gw_cmap, rasterized=True, **gw_scale)
    uu = dsx.uvelx.isel(time=it_x, x=S.ix).values
    uu = scipy.ndimage.gaussian_filter(uu, U_SMOOTH_CELLS)
    ulev = np.arange(-165.0, 165.1, S.u_contour_step)
    ulev = ulev[np.abs(ulev) > 0.1]
    ax_b.contour(yy, zk, uu.T, levels=ulev, colors="black", linewidths=0.35,
                 negative_linestyles="dashed")
    ax_b.contour(yy, zk, uu.T, levels=[0.0], colors="black", linewidths=1.7)
    zdx = static_field(dsx.zcr.isel(x=S.ix))
    ax_b.plot(yy, zdx.values[:, 0] / 1e3, lw=1.5, color="black")
    ax_b.axvline(S.y_xz / 1e3, color="black", ls="--", lw=0.8)
    shade_sponges_section(ax_b, yy, float(zk[-1]), S.sponge, "wy")
    panel_letter(ax_b, "b")
    panel_label(ax_b, f"x: {dsx.x.values[S.ix]/1e3:.0f} km")
    ax_b.xaxis.tick_top()
    ax_b.xaxis.set_label_position("top")
    ax_b.set_xlabel(f"{yname} / km")
    ax_b.tick_params(labelleft=False)

    th_h = np.array(S.cur_t) / 3600.0
    pc_c = ax_c.pcolormesh(th_h, np.array(S.cur_z) / 1e3, np.array(S.cur_tp).T, cmap=tp_cmap,
                           rasterized=True, **tp_scale)
    if S.lidar_zmin_m > 0.0:
        ax_c.axhspan(float(zk[0]), S.lidar_zmin_m / 1e3, color=LIDAR_BLIND_COLOR, lw=0, zorder=0)
    ax_c.axvline(tval / 3600.0, color="black", lw=1.2)
    ax_c.set_ylim(float(zk[0]), float(zk[-1]))   # same altitude range as panels a and b
    site_label = rf"{S.site} $T'_{{\mathrm{{BWF\,{LIDAR_CUTOFF_M/1e3:.0f}\,km}}}}$"
    if S.multi_day:
        panel_label(ax_c, f"{site_label}\n{utc_stamp(S, tval)} UTC", y=YPP_TOP, va="top")
    else:
        panel_label(ax_c, f"{site_label}  |  {utc_stamp(S, tval)} UTC")
    if S.sponge["wtop"] > 0:
        ax_c.axhline(float(np.array(S.cur_z)[-1]) / 1e3 - S.sponge["wtop"] / 1e3,
                     color=SPONGE_COLOR, lw=SPONGE_LW, ls=SPONGE_LS, zorder=3.0)
    panel_letter(ax_c, "c")
    ax_c.set_ylabel("altitude z / km")
    ax_c.yaxis.tick_right()
    ax_c.yaxis.set_label_position("right")
    hh = hour_ticks(np.nanmin(S.cur_t) / 3600.0, np.nanmax(S.cur_t) / 3600.0)
    ax_c.set_xticks(hh)
    ax_c.set_xticklabels([f"{h:.0f} h" for h in hh], fontsize=7)
    ax_c.tick_params(axis="x", direction="in", pad=-14)
    ax_c.yaxis.set_minor_locator(AutoMinorLocator())
    secx = ax_c.secondary_xaxis("top")
    secx.set_xticks(hh)
    secx.set_xticklabels([str(utc_of(S, h * 3600))[11:16] for h in hh], fontsize=7)
    secx.set_xlabel("UTC")

    for ax, kz, factor, let in zip((ax_d, ax_e, ax_f), S.kz_tprime, S.tprime_factors, "def"):
        plot_tprime_map(ax, dsz, it, kz, tp_cmap, terr, S, factor)
        panel_letter(ax, let)
        tag = "" if factor == 1.0 else rf", $T'\times{factor:g}$"
        panel_label(ax, f"z: {km_label(dsz.z.values[kz])} km" + tag)

    kz_low, kz_mid, kz_top = S.kz_wind
    cf_low = plot_speed_map(ax_g, dsz, it, kz_low, S.speed_lev_low, cmc.tokyo,
                            terr, "white", S, barb_kz=S.kz_sfc)
    panel_letter(ax_g, "g")
    panel_label(ax_g, f"z: {km_label(dsz.z.values[kz_low])} km")
    cf_up = plot_speed_map(ax_h, dsz, it, kz_mid, S.speed_lev_up, cmc.batlow, terr, "white", S)
    panel_letter(ax_h, "h")
    panel_label(ax_h, f"z: {km_label(dsz.z.values[kz_mid])} km")
    plot_speed_map(ax_i, dsz, it, kz_top, S.speed_lev_up, cmc.batlow, terr, "white", S)
    panel_letter(ax_i, "i")
    panel_label(ax_i, f"z: {km_label(dsz.z.values[kz_top])} km")

    for ax in (ax_d, ax_e, ax_f):
        ax.tick_params(labelbottom=False)
    for ax in (ax_e, ax_f, ax_h, ax_i):
        ax.tick_params(labelleft=False)
    ax_d.set_ylabel(f"{yname} / km")
    ax_g.set_ylabel(f"{yname} / km")
    for ax in (ax_g, ax_h, ax_i):
        ax.set_xlabel(f"{xname} / km")

    fig.colorbar(cf_low, cax=cax_low, orientation="horizontal",
                 label=rf"$|\mathbf{{v}}_h|$ ({km_label(dsz.z.values[kz_low])} km) / m$\,$s$^{{-1}}$")
    fig.colorbar(cf_up, cax=cax_up, orientation="horizontal", ticks=S.speed_ticks_up,
                 label=rf"$|\mathbf{{v}}_h|$ ({km_label(dsz.z.values[kz_mid])}, "
                       rf"{km_label(dsz.z.values[kz_top])} km) / m$\,$s$^{{-1}}$")
    fig.colorbar(pc_c, cax=cax_tp, orientation="horizontal", label=r"$T'$ / K", extend="both",
                 ticks=tp_ticks, format=tp_format)

    fig.savefig(f"{outdir}/frame_{it:04d}.png", dpi=FIG_DPI)
    plt.close(fig)
    dsz.close(); dsy.close(); dsx.close()
    return it


def main():
    """dyn_overview.py SIM [notest] [w|t] [wind|tprime] [--region=KEY]: test frame, or all frames + mp4."""
    sim = sys.argv[1]
    full = "notest" in sys.argv[2:]
    variant = "w" if "w" in [a for a in sys.argv[2:] if a in ("w", "t")] else "t"
    mode = "tprime" if "tprime" in sys.argv[2:] else "wind"
    region = next((a.split("=", 1)[1] for a in sys.argv[2:] if a.startswith("--region=")), None)
    tag = "" if region is None else f"_{region}"
    outdir = f"{OUTBASE}/{sim}_dyn_{variant}_{mode}{tag}"
    os.makedirs(outdir, exist_ok=True)

    S = with_retries(run_settings, sim, variant, region)
    print(f"[i] T0 (UTC of model_time 0): {S.t0}", flush=True)
    origin = "--region" if region is not None else "sim-name prefix"
    print(f"[i] region {S.region!r} ({origin}) -> site {S.site}; sections x={S.x_yz/1e3:.1f} km, "
          f"y={S.y_xz/1e3:.1f} km; T' high-pass {S.cutoff/1e3:.0f} km", flush=True)
    print(f"[i] isobars reduced to the nominal height on z-slice indices "
          f"{[k for k, r in S.reduce.items() if r]}; last complete record {S.frames[-1]} at "
          f"{S.times[S.frames[-1]] / 3600:.2f} h", flush=True)
    frames = S.frames if full else [S.frames[-1]]
    if full:
        for f in glob.glob(f"{outdir}/*.png"):
            os.remove(f)
    print(f"[i] {sim} variant={variant} mode={mode}: rendering {len(frames)} frame(s)", flush=True)
    sp = S.sponge
    print(f"[i] sponges: wx={sp['wx']/1e3:.0f} km, wy={sp['wy']/1e3:.0f} km, wtop={sp['wtop']/1e3:.0f} km")
    args = [(it, outdir, S) for it in frames]
    if len(args) == 1:
        with_retries(render_frame, args[0])
    else:
        with Pool(NPROC) as pool:
            for it in pool.imap_unordered(partial(with_retries, render_frame), args):
                print(f"[ok] frame {it}", flush=True)

    if full:
        plt_helper.create_animation(outdir, f"dyn_{variant}_{mode}_{sim}{tag}.mp4", fps=FPS)


if __name__ == "__main__":
    main()
