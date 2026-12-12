import glob
import os
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import h5py
import numpy as np
import scipy.ndimage
from cmcrameri import cm as cmc
from matplotlib.colors import BoundaryNorm
from pyproj import Geod

import satellite_maps as sm
import satellite_tb as st
from satellite_clouds import stop
from weather_map import clean

EARTHCARE_ROOT = f"{st.DATA_ROOT}/earthcare"
PRODUCTS = {"radar": "ECA_*_CPR_NOM_1B_*.h5", "imager": "ECA_*_MSI_RGR_1C_*.h5", "lidar": "ECA_*_ATL_CTH_2A_*.h5"}
PRODUCT_NAMES = {"radar": "CPR level 1B", "imager": "MSI level 1C (RGR)", "lidar": "ATLID cloud top (ATL_CTH 2A)"}
EPOCH = np.datetime64("2000-01-01T00:00:00")
FILL_LIMIT = 1.0e29
RADAR_GEO = "ScienceData/Geo"
RADAR_DATA = "ScienceData/Data"
IMAGER_BAND = "TIR2"
SWATH_ROW_MARGIN = 5
LIDAR_WINDOW_S = 1.0
LIDAR_GOOD_FLAGS = (0, 1)
NOISE_BAND_M = (9000.0, 14000.0)
CLUTTER_SNR_DB = 3.0
CLUTTER_PERCENTILE = 100
CLUTTER_STEP_M = 100.0
CLUTTER_FALLBACK_M = 1000.0
ECHO_FREE_ABOVE_M = 1000.0
ECHO_SMOOTH = (3.0, 1.0)
ECHO_LEVEL = 0.5
TANGENT_RAYS = 5
Z_CMAP = "tokyo"
Z_RANGE_DBZ = (-20.0, 10.0)
Z_BIN_DBZ = 2.0
Z_TICK_DBZ = 5
Z_LABEL = "Z / dBZ"
OBS_LINE_COLOR = "black"
MODEL_LINE_COLOR = sm.MODEL_LINE_COLOR
OUTLINE_LW = sm.OUTLINE_LW
LIDAR_STYLE = {"marker": "o", "ms": 3.0, "color": "white", "mec": "k", "mew": 0.5, "ls": "none", "zorder": 5}
TRACK_STYLE = {"color": "k", "lw": 0.7}
SWATH_STYLE = {"color": "k", "lw": 0.7, "ls": "--"}
SECTION_COLOR = "tab:green"
SECTION_LW = 2.5
FIG_DPI = 150


def frame_folder(frame):
    """Data folder of an EarthCARE frame (EARTHCARE_ROOT/<frame>); stops when it does not exist."""
    folder = f"{EARTHCARE_ROOT}/{frame}"
    if not os.path.isdir(folder):
        stop(f"{frame}: no EarthCARE folder {folder}")
    return folder


def product_path(frame, kind):
    """Path of the frame's product of the given kind (PRODUCTS); stops when there is none or more than one."""
    found = sorted(glob.glob(f"{frame_folder(frame)}/{PRODUCTS[kind]}"))
    if len(found) != 1:
        stop(f"{frame}: {len(found)} files {PRODUCTS[kind]} ({PRODUCT_NAMES[kind]}) in {frame_folder(frame)}, need one")
    return found[0]


def utc(seconds):
    """UTC datetime64 [ms] of seconds since 2000-01-01."""
    return EPOCH + (np.asarray(seconds) * 1e3).astype("timedelta64[ms]")


def utc_minute(seconds):
    """HH:MM UTC of seconds since 2000-01-01, rounded to the minute."""
    return str(EPOCH + np.timedelta64(int(round(float(seconds) / 60.0)) * 60, "s"))[11:16]


def span_text(seconds):
    """UTC span HH:MM-HH:MM of the times [s since 2000-01-01], each end rounded to the minute."""
    return f"{utc_minute(np.min(seconds))}-{utc_minute(np.max(seconds))}"


def longest_run(mask):
    """Slice of the longest run of True values in a boolean array; an empty slice when there is none."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], np.asarray(mask, dtype=int), [0]])))
    if edges.size == 0:
        return slice(0, 0)
    starts, ends = edges[::2], edges[1::2]
    k = int(np.argmax(ends - starts))
    return slice(int(starts[k]), int(ends[k]))


def along_track_km(lon, lat, origin=0):
    """Geodesic distance [km] along consecutive points, accumulated from the point `origin` (negative before it)."""
    steps = Geod(ellps="WGS84").inv(lon[:-1], lat[:-1], lon[1:], lat[1:])[2]
    return np.concatenate([-np.cumsum(steps[:origin][::-1])[::-1], [0.0], np.cumsum(steps[origin:])]) / 1e3


def unit_tangent(x, y):
    """Unit tangent (tx, ty) of a polyline from the gradient of its TANGENT_RAYS running mean; the ends take the
    tangent TANGENT_RAYS points inside."""
    k = TANGENT_RAYS
    tx = np.gradient(np.convolve(x, np.ones(k) / k, "same"))
    ty = np.gradient(np.convolve(y, np.ones(k) / k, "same"))
    tx[:k], ty[:k], tx[-k:], ty[-k:] = tx[k], ty[k], tx[-k - 1], ty[-k - 1]
    norm = np.hypot(tx, ty)
    return tx / norm, ty / norm


def read_radar(frame, F):
    """CPR rays of a frame on the run frame F: position, time [s since 2000] and domain flag of all rays; heights [m],
    reflectivity, signal-to-noise ratio and surface bin of the longest run inside the interior (slice `interior`)."""
    with h5py.File(product_path(frame, "radar"), "r") as f:
        geo, dat = f[RADAR_GEO], f[RADAR_DATA]
        lat, lon, t = geo["latitude"][:], geo["longitude"][:], geo["profileTime"][:]
        x, y = sm.to_km(F, lon, lat)
        interior = longest_run(st.inside(x, y, F.interior))
        if interior.stop - interior.start < 2:
            stop(f"{frame}: the CPR track does not cross the interior of {F.sim}")
        height = geo["binHeight"][interior].astype(float)
        z = dat["radarReflectivityFactor"][interior].astype(float)
        power = dat["receivedEchoPower"][interior].astype(float)
        noise = dat["noiseFloorPower"][interior].astype(float)
        surface = geo["surfaceElevation"][interior]
        surface_bin = dat["surfaceBinNumber"][interior]
    h = height - surface[:, None]
    h[height > FILL_LIMIT] = np.nan
    z[z > FILL_LIMIT] = np.nan
    power[power > FILL_LIMIT] = np.nan
    return SimpleNamespace(frame=frame, lat=lat, lon=lon, t=t, x=x, y=y,
                           in_domain=st.inside(x, y, (F.model_xlim, F.model_ylim)), interior=interior, h=h,
                           z_lin=np.where(z > 0, z, 0.0), snr_db=10 * np.log10(power / noise[:, None]),
                           surface_bin=surface_bin)


def db_of(z_lin):
    """Reflectivity [dBZ] of linear values [mm6 m-3], NaN where not positive."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return 10.0 * np.log10(np.where(z_lin > 0, z_lin, np.nan))


def noise_threshold(radar):
    """Detection threshold [dBZ]: the maximum reflectivity of the interior rays in NOISE_BAND_M, far above any cloud,
    rounded up to 0.5 dBZ."""
    band = (radar.h > NOISE_BAND_M[0]) & (radar.h < NOISE_BAND_M[1])
    v = db_of(radar.z_lin)[band]
    return np.ceil(2 * np.nanmax(v)) / 2


def clutter_top(radar, thr):
    """Surface clutter top [m]: CLUTTER_PERCENTILE of the highest clear-signal bin below ECHO_FREE_ABOVE_M in the rays
    without echo above it, rounded up to CLUTTER_STEP_M; CLUTTER_FALLBACK_M when every ray has echo aloft."""
    zdb = db_of(radar.z_lin)
    echo_free = ~np.any((zdb >= thr) & (radar.h > ECHO_FREE_ABOVE_M), axis=1)
    if not echo_free.any():
        print(f"[i] {radar.frame}: no ray without echo above {ECHO_FREE_ABOVE_M:.0f} m, surface clutter top set to "
              f"{CLUTTER_FALLBACK_M:.0f} m", flush=True)
        return CLUTTER_FALLBACK_M
    tops = []
    for j in np.flatnonzero(echo_free):
        n = radar.surface_bin[j]
        sel = np.flatnonzero((radar.snr_db[j, :n] > CLUTTER_SNR_DB) & (radar.h[j, :n] < ECHO_FREE_ABOVE_M))
        tops.append(radar.h[j, sel].max() if sel.size else 0.0)
    return np.ceil(np.percentile(tops, CLUTTER_PERCENTILE) / CLUTTER_STEP_M) * CLUTTER_STEP_M


def regrid_rows(heights, values, grid, fill_zero):
    """Each row of values interpolated from its own heights onto the height grid (NaN outside them, or zero with
    fill_zero)."""
    out = np.full((values.shape[0], grid.size), np.nan)
    for j in range(values.shape[0]):
        ok = np.isfinite(values[j]) & np.isfinite(heights[j])
        if ok.sum() > 1:
            order = np.argsort(heights[j][ok])
            out[j] = np.interp(grid, heights[j][ok][order], values[j][ok][order], left=np.nan, right=np.nan)
    return np.nan_to_num(out, nan=0.0) if fill_zero else out


def detected(z_lin_grid, thr):
    """Reflectivity [dBZ] of gridded linear values where it reaches the detection threshold thr, NaN elsewhere."""
    z = db_of(z_lin_grid)
    return np.where(z >= thr, z, np.nan)


def radar_curtain(radar, rays, grid, thr):
    """Detected CPR reflectivity [dBZ] of the rays `rays` (indices into the interior run) on the height grid."""
    return detected(regrid_rows(radar.h[rays], radar.z_lin[rays], grid, True), thr)


def above_clutter(z, grid, clutter):
    """Curtain [ray, height] with the bins at or below the clutter top set to NaN."""
    return np.where(grid[None, :] > clutter, z, np.nan)


def echo_mask(z, grid, clutter):
    """Smoothed 0/1 echo mask [ray, height]; the bins below the clutter top continue the lowest bin above it and are
    masked."""
    below = grid <= clutter
    mask = np.isfinite(z).astype(float)
    mask[:, below] = mask[:, ~below][:, :1]
    return np.ma.masked_where(np.broadcast_to(below, mask.shape), scipy.ndimage.gaussian_filter(mask, ECHO_SMOOTH))


def echo_top_km(z, grid, clutter):
    """Highest height [km] of the curtain z [ray, height] with a finite value above the clutter top; 0 without
    echo."""
    hit = np.isfinite(above_clutter(z, grid, clutter))
    return float(grid[np.flatnonzero(hit.any(axis=0))].max() / 1e3) if hit.any() else 0.0


def z_scale():
    """Colour map, norm and colourbar ticks of the reflectivity: Z_BIN_DBZ bins over Z_RANGE_DBZ."""
    cmap = getattr(cmc, Z_CMAP)
    edges = np.arange(Z_RANGE_DBZ[0], Z_RANGE_DBZ[1] + Z_BIN_DBZ, Z_BIN_DBZ)
    ticks = np.arange(int(Z_RANGE_DBZ[0]), int(Z_RANGE_DBZ[1]) + 1, Z_TICK_DBZ)
    return cmap, BoundaryNorm(edges, cmap.N, extend="both"), ticks


def read_swath(frame, F):
    """MSI 10.8 um swath, longest run of rows reaching the interior of F plus SWATH_ROW_MARGIN: x, y [km], row times,
    interior mask and brightness temperature [K], NaN outside the interior and where the quality flag is set."""
    with h5py.File(product_path(frame, "imager"), "r") as f:
        s = f["ScienceData"]
        lat, lon = clean(s["latitude"][:]), clean(s["longitude"][:])
        x, y = sm.to_km(F, lon, lat)
        rows = longest_run(st.inside(x, y, F.interior).any(axis=1))
        if rows.stop == rows.start:
            stop(f"{frame}: the MSI swath does not reach the interior of {F.sim}")
        sl = slice(max(rows.start - SWATH_ROW_MARGIN, 0), rows.stop + SWATH_ROW_MARGIN)
        bands = [b.decode() if isinstance(b, bytes) else str(b) for b in s["band"][:]]
        band = bands.index(IMAGER_BAND)
        tb = clean(s["pixel_values"][band, sl])
        quality = s["pixel_quality_status"][band, sl]
        times = s["time"][sl]
    cols = np.isfinite(x[sl]).all(axis=0)
    x, y, tb, quality = x[sl][:, cols], y[sl][:, cols], tb[:, cols], quality[:, cols]
    inside = st.inside(x, y, F.interior)
    return SimpleNamespace(x=x, y=y, t=times, inside=inside, tb=np.where(inside & (quality == 0), tb, np.nan))


def swath_outline(swath, boxes):
    """Edge ring (x, y) [km] of the swath pixel grid, NaN outside any of the boxes ((x0, x1), (y0, y1))."""
    x, y = swath.x, swath.y
    ring_x = np.concatenate([x[:, 0], x[-1], x[::-1, -1], x[0, ::-1]])
    ring_y = np.concatenate([y[:, 0], y[-1], y[::-1, -1], y[0, ::-1]])
    shown = np.all([st.inside(ring_x, ring_y, box) for box in boxes], axis=0)
    return np.where(shown, ring_x, np.nan), np.where(shown, ring_y, np.nan)


def read_lidar(frame, t_window):
    """ATLID cloud tops within LIDAR_WINDOW_S of the time window [s since 2000-01-01]: latitude, height above sea
    level [m] (geoid offset removed) and whether the quality flag is good (LIDAR_GOOD_FLAGS)."""
    with h5py.File(product_path(frame, "lidar"), "r") as f:
        s = f["ScienceData"]
        t = s["time"][:]
        sel = (t >= t_window[0] - LIDAR_WINDOW_S) & (t <= t_window[1] + LIDAR_WINDOW_S)
        cth = s["ATLID_cloud_top_height"][:][sel].astype(float)
        ok = cth < FILL_LIMIT
        lat = s["latitude"][:][sel][ok]
        height = (cth - s["geoid_offset"][:][sel])[ok]
        quality = s["quality_status"][:][sel][ok]
    return SimpleNamespace(lat=lat, h=height, good=np.isin(quality, LIDAR_GOOD_FLAGS))
