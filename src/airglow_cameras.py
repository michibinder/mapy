import functools
import glob
import hashlib
import json
import multiprocessing
import os
import subprocess
import sys
import time as wallclock
import warnings
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import netCDF4
import numpy as np
import shapefile
import xarray as xr
from pyproj import Proj, Transformer
from matplotlib.textpath import TextPath
from scipy.ndimage import binary_dilation, binary_erosion, label, map_coordinates, median_filter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

import plt_helper
from oh_cameras import (AIRCRAFT_FONTSIZE_MAP, CAMERA_NX, CAMERA_NY, CAMERA_STYLE, ICON_HALO_LW, OH_CAMERAS,
                        OH_COAST_STYLE, OH_TRACK_STYLE, pixel_coordinates, pixel_directions, pixel_grid)
from plt_helper import add_inset_label, halo

plt.style.use(Path(__file__).with_name("latex_default.mplstyle"))

USAGE = ("airglow_cameras.py FLIGHT [notest] [force] [--time=HH:MM] [--layer=KM] [--block=S] [--map=fade|loops] "
         "[--stage=reduce|animate|all]: reduce into S-second blocks if the file is missing or forced, then a test "
         "frame or all frames, the map with fading swath or with LOOP_S loops")
ON_JUPITER = Path("/e/project1/gwturb").is_dir()
BASE = "/e/project1/gwturb/binder5" if ON_JUPITER else "/work/bd0620/b309199"
MAPY = f"{BASE}/mapy"
RAW_DIR = f"{BASE}/data/wavecloud/lidar/raw"
REDUCED_DIR = f"{BASE}/data/waveguide_airglow"
OUTBASE = f"{MAPY}/data/airglow-animations"
TEST_DIR = f"{BASE}/claude/tmp/wavecloud_ircam/reduce"
NATURAL_EARTH = Path.home() / ".local/share/cartopy/shapefiles/natural_earth"
COAST_FILE = str(NATURAL_EARTH / "physical/ne_10m_coastline.shp")
BORDER_FILE = str(NATURAL_EARTH / "cultural/ne_10m_admin_0_boundary_lines_land.shp")
MAP_MARGIN_KM = 350.0
MAP_PARALLEL_OFFSET_DEG = 4.0
MAP_ASPECT = 1.9
CAMERA_ORDER = ("left", "zenith", "right")
OFFSET_COUNTS = {"left": 6080.0, "zenith": 5550.0, "right": 6450.0}
GAIN_MODES = ("high", "low")
HIGH, LOW = range(len(GAIN_MODES))
LOW_GAIN_OFFSET_COUNTS = {"left": 2752.0, "zenith": 2692.0, "right": 3221.0}
LOW_GAIN_RATIO = 10.5
GAIN_GAP_S = 5.0
GAIN_PERCENTILE = 1.0
GAIN_FRAME_STEP = 10
MIN_LOW_GAIN_BAD_BACKGROUNDS = 3
MASK_SUN_MAX_DEG = -12.0
MIN_NIGHT_BACKGROUNDS = 10
LOW_GAIN_MASK_SUN_MAX_DEG = -10.0
REPEAT_KEYS = ("serial", "stamp", "latitude", "longitude", "altitude", "roll", "pitch", "trueheading")
NAV_KEYS = ("time", "serial", "exposure_time", "latitude", "longitude", "altitude", "roll", "pitch", "trueheading")
POSITION_KEYS = ("latitude", "longitude", "altitude", "roll", "pitch")
ATTITUDE_KEYS = POSITION_KEYS + ("trueheading",)
TRACK_KEYS = ("time", "sun", "exposure_time") + ATTITUDE_KEYS
BLOCK_KEYS = ("time",) + ATTITUDE_KEYS + ("sun",)
MISSING_BELOW = -900.0
STAMP_GAP_S = 1.5
EXPOSURE_S = 0.5
SATURATION_COUNTS = 16000.0
SATURATION_GROW_PX = 3
MIN_SIGNAL_COUNTS = 800.0
SIGNAL_SUBSAMPLE = 7
SUN_ELEVATION_MAX_DEG = -7.5
ALTITUDE_MIN_M = 10000.0
ROLL_LIMIT_DEG = 5.0
NAV_MAX_GAP_S = 1.0
BLOCK_S = 20.0
MIN_BLOCK_FRACTION = 0.5
MIN_PIXEL_FRAMES = 10
MIN_BACKGROUND_FRAMES = 120
MAX_BACKGROUND_GAP_S = 930.0
BACKGROUND_SIGMA_S = 302.0
BACKGROUND_SIDE_ENTRIES = 4
HEADING_TOL_DEG = 15.0
CLIP_SIGMA = 3.0
CLIP_PASSES = 2
MAD_TO_STD = 1.4826
HOT_FILTER_PX = 5
HOT_SIGMA = 8.0
NOISE_FACTOR = 3.0
BAD_FILE_FRACTION = 0.5
VALID_TOL = 1.0e-4
LEVEL_SUN_FULL_DEG = -11.0
LEVEL_SUN_NONE_DEG = -13.0
LEVEL_WINDOW_S = 60.0
LEVEL_MAX_GAP_S = 30.0
NEAREST_BLOCK_FRACTION = 0.5
FEATHER_KM = 4.7
LAYER_HEIGHT_M = 85500.0
LAYER_COORDINATE_DIGITS = 4
LAYER_ITERATIONS = 3
WGS84_A = 6378137.0
WGS84_B = WGS84_A * (1.0 - 1.0 / 298.257223563)
J2000_UNIX = 946728000.0
TRACK_STEP_S = 1.0
BORDER_STEP_PX = 4
MOSAIC_DX_KM = 1.0
ANOMALY_LIM_PCT = 11.0
IMAGE_CMAP = "gray"
NO_DATA_COLOR = "#a8d9d0"
FADE_START_S = 5400.0
FADE_END_S = 7200.0
MAP_MODES = ("fade", "loops")
GRATICULE_LAT_STEPS = (1.0, 2.0, 5.0, 10.0)
GRATICULE_LON_STEPS = (2.0, 5.0, 10.0, 20.0, 30.0)
GRATICULE_MAX_LINES = 10
GRATICULE_STYLE = {"colors": "0.4", "linewidths": 0.5}
GRATICULE_ZORDER = -1.0
GRATICULE_LABEL_KW = {"color": "0.25", "fontsize": 11, "textcoords": "offset points"}
GRATICULE_LABEL_HALO = 2.0
GRATICULE_LABEL_TOP_GAP = 0.08
GRATICULE_LABEL_MARGIN = 0.03
LOOP_S = 600.0
FIG_DPI = 110
FIG_SIZE_IN = (15.0, 12.9)
HEIGHT_RATIOS = (0.4, 1.9, 3.85)
ORIENTED_FIG_SIZE_IN = (15.0, 14.8)
ORIENTED_HEIGHT_RATIOS = (0.4, 2.85, 3.85)
SIGNED_PERMUTATIONS = (tuple(((a, 0), (0, b)) for a in (1, -1) for b in (1, -1))
                       + tuple(((0, a), (b, 0)) for a in (1, -1) for b in (1, -1)))
LAYOUT_PADS = {"w_pad": 0.052, "h_pad": 0.088, "wspace": 0.0, "hspace": 0.0}
CBAR_COLUMNS = (1.0, 2.0, 1.0)
CBAR_LABEL = r"OH brightness perturbation / %"
COAST_STYLE = {**OH_COAST_STYLE, "lw": 0.6, "halo_lw": 1.2}
BORDER_STYLE = {**COAST_STYLE, "lw": 0.4, "halo_lw": 0.9, "ls": (0, (4, 2))}
FIELD_STYLE = {"color": "cyan", "halo": "black", "lw": 0.8, "halo_lw": 1.8, "ls": (0, (4, 3))}
ARROW_STYLE = {"color": "white", "halo": "black", "lw": 1.6, "halo_lw": 3.2}
TRACK_ZORDER = 4.0
AIRCRAFT_ZORDER = 4.5
LABEL_ZORDER = 5
ARROW_LENGTH_PX = 42.0
ARROW_MARGIN_PX = 26.0
ARROW_TEXT_PX = 13.0
ARROW_FONTSIZE = 9
ARROW_STEP = 1.0e-3
ARROW_TARGETS = {"left": "zenith", "zenith": "port", "right": "zenith"}
ARROW_BOX = {"boxstyle": "round,pad=0.15", "lw": 0.5, "facecolor": "white", "edgecolor": "black"}
STAGES = ("reduce", "animate", "all")
OPTIONS = ("time", "layer", "stage", "block", "map")
NPROC = int(os.environ.get("AIRGLOW_CAMERAS_NPROC", "32"))
FPS = 12
EARTH_RADIUS_M = 6371000.0
ZENITH_LIMIT_DEG = 80.0
TREND_MIN_PIXELS = 2000
TREND_ORDER = 2
REASONS = ("valid", "over_exposed", "ground", "horizon", "other")
VALID, OVEREXPOSED, GROUND, HORIZON, OTHER = range(len(REASONS))
REASON_LABELS = {OVEREXPOSED: "over-exposed", GROUND: "ground", HORIZON: "horizon"}
MOON_LABEL = "Moon"
MOON_NEAR_PX = 20.0
MOON_MEAN_LONGITUDE = (218.32, 481267.881)
MOON_PARALLAX_DEG = 0.9508
MOON_LONGITUDE_TERMS = ((6.29, 135.0, 477198.87), (-1.27, 259.3, -413335.36), (0.66, 235.7, 890534.22),
                        (0.21, 269.9, 954397.74), (-0.19, 357.5, 35999.05), (-0.11, 186.5, 966404.03))
MOON_LATITUDE_TERMS = ((5.13, 93.3, 483202.02), (0.28, 228.2, 960400.89), (-0.28, 318.3, 6003.15),
                       (-0.17, 217.6, -407332.21))
MOON_PARALLAX_TERMS = ((0.0518, 135.0, 477198.87), (0.0095, 259.3, -413335.38), (0.0078, 235.7, 890534.22),
                       (0.0028, 269.9, 954397.70))
MASK_LABEL_FONTSIZE = 8
MASK_LABEL_PAD_PX = 4.0
MASK_LABEL_MARGIN_PX = 3
MASK_LABEL_BOX = {"boxstyle": "round,pad=0.25", "lw": 0.5, "facecolor": "white", "edgecolor": "black"}
MASK_LABEL_KEEP_OUT = ((0.0, 0.25, 0.0, 0.1), (0.88, 1.0, 0.0, 0.12), (0.0, 0.28, 0.66, 1.0), (0.6, 1.0, 0.86, 1.0))
MASK_BOUNDARY_STYLE = {"colors": "black", "linewidths": 0.6}
PANEL_PX_PER_IMAGE_PX = 1.62
KM_TICK_STEPS = ((5.0, 1.0), (10.0, 2.0), (20.0, 5.0), (25.0, 5.0), (50.0, 10.0), (100.0, 20.0))
KM_TICK_MAX_INTERVALS = 7
KM_TICK_GAP_PX = 3.0
KM_LABEL_FONTSIZE = 9
KM_LABEL_HALO = 1.6
KM_LABEL_GAP_PT = 3.0
KM_LABEL_PAD_PT = 2.0
ALONG_LABEL = "along track / km"
ROW_GAP_IN = 0.15
ROW_HOLDER = "camera row"
MAP_LABEL = "map"
NOMINAL_NAV = {"time": 0.0, "latitude": 70.0, "longitude": 0.0, "altitude": 12000.0, "roll": 0.0, "pitch": 0.0,
               "trueheading": 0.0, "sun": -20.0}


def robust_spread(values, axis=None):
    """Standard deviation estimated from the median absolute deviation, ignoring NaN."""
    median = np.nanmedian if np.isnan(values).any() else np.median
    centre = median(values, axis=axis, keepdims=axis is not None)
    return MAD_TO_STD * median(np.abs(values - centre), axis=axis)


def sun_elevation(t, lat, lon):
    """Elevation of the Sun [deg] at unix times t seen from lat, lon [deg] (low-precision almanac, no refraction)."""
    days = (np.asarray(t, dtype=float) - J2000_UNIX) / 86400.0
    g = np.radians(357.528 + 0.9856003 * days)
    lam = np.radians(280.460 + 0.9856474 * days + 1.915 * np.sin(g) + 0.020 * np.sin(2.0 * g))
    eps = np.radians(23.439 - 4.0e-7 * days)
    ra = np.arctan2(np.cos(eps) * np.sin(lam), np.cos(lam))
    dec = np.arcsin(np.sin(eps) * np.sin(lam))
    hour = np.radians(280.46061837 + 360.98564736629 * days + np.asarray(lon)) - ra
    phi = np.radians(lat)
    return np.degrees(np.arcsin(np.sin(phi) * np.sin(dec) + np.cos(phi) * np.cos(dec) * np.cos(hour)))


def periodic_sum(terms, centuries, fn):
    """Sum of amplitude * fn(phase + rate * centuries) [deg] over the (amplitude, phase, rate) terms of a series."""
    return sum(a * fn(np.radians(p + r * centuries)) for a, p, r in terms)


def moon_direction(t, lat, lon, height):
    """Earth-fixed unit vector from the observer at lat, lon [deg] and height [m] to the Moon at unix time t
    (low-precision series of the Astronomical Almanac, about 0.3 deg, with the parallax)."""
    days = (float(t) - J2000_UNIX) / 86400.0
    cent = days / 36525.0
    lam = np.radians(MOON_MEAN_LONGITUDE[0] + MOON_MEAN_LONGITUDE[1] * cent
                     + periodic_sum(MOON_LONGITUDE_TERMS, cent, np.sin))
    beta = np.radians(periodic_sum(MOON_LATITUDE_TERMS, cent, np.sin))
    parallax = np.radians(MOON_PARALLAX_DEG + periodic_sum(MOON_PARALLAX_TERMS, cent, np.cos))
    ecliptic = WGS84_A / np.sin(parallax) * np.array([np.cos(beta) * np.cos(lam), np.cos(beta) * np.sin(lam),
                                                      np.sin(beta)])
    fixed = (rotation(2, 280.46061837 + 360.98564736629 * days) @ rotation(0, -(23.439 - 4.0e-7 * days))
             @ ecliptic)
    d = fixed - ecef_from_geodetic(lat, lon, height)
    return d / np.linalg.norm(d)


def rotation(axis, angle_deg):
    """Passive rotation matrices about coordinate axis 0, 1 or 2 by angle [deg], vectorised over the angle."""
    a = np.radians(np.asarray(angle_deg, dtype=float))
    c, s = np.cos(a), np.sin(a)
    m = np.zeros(a.shape + (3, 3))
    i, j = [(1, 2), (2, 0), (0, 1)][axis]
    m[..., axis, axis] = 1.0
    m[..., i, i] = c
    m[..., j, j] = c
    m[..., i, j] = s
    m[..., j, i] = -s
    return m


def ned_from_ecef(lat, lon):
    """Rotation matrices from Earth-fixed axes to the local geodetic North-East-Down frame at lat, lon [deg]."""
    p, q = np.radians(np.asarray(lat, dtype=float)), np.radians(np.asarray(lon, dtype=float))
    sp, cp, sq, cq = np.sin(p), np.cos(p), np.sin(q), np.cos(q)
    rows = [np.stack([-sp * cq, -sp * sq, cp], -1), np.stack([-sq, cq, np.zeros_like(sq)], -1),
            np.stack([-cp * cq, -cp * sq, -sp], -1)]
    return np.stack(rows, -2)


def body_from_ned(roll, pitch, heading):
    """Rotation matrices NED -> aircraft body (x forward, y starboard, z down): R_x(roll) R_y(pitch) R_z(heading)."""
    return rotation(0, roll) @ rotation(1, pitch) @ rotation(2, heading)


def body_from_ecef(nav):
    """Rotation matrices Earth-fixed -> aircraft body for the position and attitude in nav."""
    return (body_from_ned(nav["roll"], nav["pitch"], nav["trueheading"])
            @ ned_from_ecef(nav["latitude"], nav["longitude"]))


def ecef_from_geodetic(lat, lon, height):
    """Earth-fixed coordinates [m], (..., 3), of WGS84 geodetic lat, lon [deg] and height [m]."""
    x, y, z = Transformer.from_crs("EPSG:4979", "EPSG:4978", always_xy=True).transform(lon, lat, height)
    return np.stack([x, y, z], -1)


def geodetic_from_ecef(points):
    """WGS84 geodetic latitude, longitude [deg] and height [m] of Earth-fixed points (..., 3) [m]."""
    lon, lat, height = Transformer.from_crs("EPSG:4978", "EPSG:4979", always_xy=True).transform(
        points[..., 0], points[..., 1], points[..., 2])
    return lat, lon, height


def ellipsoid_roots(origin, directions, height_m):
    """Both ray distances [m] (NaN if none) at which rays from origin along unit directions (n, 3) meet the ellipsoid
    with the WGS84 semi-axes plus height_m."""
    scale = 1.0 / np.array([WGS84_A + height_m, WGS84_A + height_m, WGS84_B + height_m])
    o, d = origin * scale, directions * scale
    qa = np.sum(d * d, axis=-1)
    qb = 2.0 * np.sum(o * d, axis=-1)
    qc = np.sum(o * o, axis=-1) - 1.0
    root = np.sqrt(np.where(qb ** 2 - 4.0 * qa * qc >= 0.0, qb ** 2 - 4.0 * qa * qc, np.nan))
    return (-qb - root) / (2.0 * qa), (-qb + root) / (2.0 * qa)


def layer_points(origin, directions, height_m):
    """Earth-fixed points where rays from origin (below the layer) along unit directions (n, 3) meet the surface of
    constant geodetic height height_m (ellipsoid start, Newton steps along the ray); NaN if the Earth is hit first."""
    s = ellipsoid_roots(origin, directions, height_m)[1]
    points = origin + s[:, None] * directions
    for _ in range(LAYER_ITERATIONS):
        lat, lon, h = geodetic_from_ecef(points)
        up = -ned_from_ecef(lat, lon)[:, 2, :]
        s = s + (height_m - h) / np.sum(directions * up, axis=-1)
        points = origin + s[:, None] * directions
    return np.where(earth_blocked(origin, directions)[:, None], np.nan, points)


def earth_blocked(origin, directions):
    """Whether rays from origin along unit directions (n, 3) meet the Earth (WGS84 ellipsoid) ahead of origin."""
    near = ellipsoid_roots(origin, directions, 0.0)[0]
    return np.isfinite(near) & (near > 0.0)


def layer_coordinates(points):
    """Geodetic latitude and longitude [deg], float32, of Earth-fixed layer points (..., 3); NaN where there is none."""
    lat, lon, _ = geodetic_from_ecef(points)
    hit = np.isfinite(points).all(axis=-1)
    return np.where(hit, lat, np.nan).astype(np.float32), np.where(hit, lon, np.nan).astype(np.float32)


def view_coordinates(cam, points, origin, matrix):
    """Pixel coordinates (x column, y row) in camera `cam` of Earth-fixed points seen from origin with the attitude
    matrix (Earth-fixed -> body); NaN behind the camera."""
    d = points - origin
    d = d / np.linalg.norm(d, axis=-1, keepdims=True)
    return pixel_coordinates(cam, d @ matrix.T)


def pixel_view(cam, x, y, origin, matrix, height_m):
    """Earth-fixed layer points of the lines of sight of pixels (x, y) of camera `cam` seen from origin with the attitude
    matrix."""
    rays = pixel_directions(cam, x, y).reshape(-1, 3) @ matrix
    return layer_points(origin, rays, height_m).reshape(np.shape(x) + (3,))


def zenith_cosines(cam, roll, pitch):
    """Cosine of the zenith angle of the line of sight of every pixel of camera `cam` at the given roll and pitch
    [deg] (the heading does not change it); (CAMERA_NY, CAMERA_NX)."""
    up = body_from_ned(roll, pitch, 0.0) @ np.array([0.0, 0.0, -1.0])
    return pixel_directions(cam, *pixel_grid()) @ up


def van_rhijn(cos_zenith, altitude_m, layer_m):
    """Slant-path enhancement 1 / sqrt(1 - ((R + h_a) / (R + h_L))^2 sin^2 z) of a thin layer at height layer_m seen
    from altitude_m at zenith angle z."""
    k = (EARTH_RADIUS_M + altitude_m) / (EARTH_RADIUS_M + layer_m)
    with np.errstate(invalid="ignore"):
        return 1.0 / np.sqrt(1.0 - k * k * (1.0 - np.asarray(cos_zenith) ** 2))


def visible(origin, direction):
    """Whether a line of sight from origin along the unit direction (3,) misses the Earth (WGS84 ellipsoid)."""
    return not earth_blocked(origin, np.asarray(direction, dtype=float)[None, :])[0]


def sample(image, valid, x, y):
    """Bilinear samples of image at pixel coordinates (x column, y row); NaN where a contributing pixel is invalid, the
    point is outside the image or the coordinates are NaN."""
    inside = np.isfinite(x) & np.isfinite(y)
    coords = np.stack([np.where(inside, y, -10.0).ravel(), np.where(inside, x, -10.0).ravel()])
    values = map_coordinates(np.where(valid, image, 0.0).astype(np.float32), coords, order=1, mode="constant", cval=0.0)
    weight = map_coordinates(valid.astype(np.float32), coords, order=1, mode="constant", cval=0.0)
    return np.where(weight > 1.0 - VALID_TOL, values, np.nan).reshape(np.shape(x))


def image_border():
    """Pixel coordinates (x, y) around the image border, every BORDER_STEP_PX, closed."""
    xs = np.arange(0.0, CAMERA_NX - 1, BORDER_STEP_PX)
    ys = np.arange(0.0, CAMERA_NY - 1, BORDER_STEP_PX)
    x = np.concatenate([xs, np.full(ys.size, CAMERA_NX - 1.0), xs[::-1] + 1.0, np.zeros(ys.size)])
    y = np.concatenate([np.zeros(xs.size), ys, np.full(xs.size, CAMERA_NY - 1.0), ys[::-1] + 1.0])
    return np.append(x, x[0]), np.append(y, y[0])


def grown_saturation(image):
    """Pixels at or above SATURATION_COUNTS, grown by SATURATION_GROW_PX."""
    return binary_dilation(image >= SATURATION_COUNTS, iterations=SATURATION_GROW_PX)


def fine_times(stamps):
    """Acquisition time of every frame of a file: a linear fit of the whole-second stamps against the frame order, per
    stretch without recording gaps."""
    stamps = np.asarray(stamps, dtype=float)
    out = stamps.copy()
    for seg in np.split(np.arange(stamps.size), np.flatnonzero(np.diff(stamps) > STAMP_GAP_S) + 1):
        u, first = np.unique(stamps[seg], return_index=True)
        if u.size > 2:
            p = np.polyfit(first[1:], u[1:] - u[0], 1)
            out[seg] = u[0] + np.polyval(p, np.arange(seg.size))
    return out


def read_navigation(path):
    """Per-frame 1D variables of a camera file (missing values NaN, `time` rebuilt to sub-second resolution, raw stamps
    in `stamp`), the sun elevation, the gain mode and the flags `valid`, `usable` and `selected`."""
    with netCDF4.Dataset(path) as nc:
        nav = {k: np.ma.filled(nc.variables[k][:].astype(float), np.nan) for k in NAV_KEYS}
    for k in ATTITUDE_KEYS:
        nav[k][nav[k] <= MISSING_BELOW] = np.nan
    nav["stamp"] = nav["time"]
    nav["time"] = fine_times(nav["stamp"])
    nav["valid"] = np.all([np.isfinite(nav[k]) for k in ATTITUDE_KEYS], axis=0)
    nav["sun"] = sun_elevation(nav["time"], nav["latitude"], nav["longitude"])
    nav["gain"] = gain_modes(path, nav)
    nav["usable"] = (nav["valid"] & (nav["sun"] < SUN_ELEVATION_MAX_DEG) & (nav["altitude"] > ALTITUDE_MIN_M)
                     & np.isclose(nav["exposure_time"], EXPOSURE_S))
    nav["selected"] = nav["usable"] & (np.abs(nav["roll"]) < ROLL_LIMIT_DEG)
    return nav


def gain_modes(path, nav):
    """Gain mode (HIGH, LOW) of every frame of a file: a camera's frames between recording gaps of more than GAIN_GAP_S
    are low gain when the median of their GAIN_PERCENTILE percentiles lies below the camera's high-gain zero level."""
    gain = np.full(nav["time"].size, HIGH, dtype=np.int8)
    with netCDF4.Dataset(path) as nc:
        var = nc.variables["image_raw"]
        var.set_auto_mask(False)
        for cam in CAMERA_ORDER:
            idx = np.flatnonzero(nav["serial"] == OH_CAMERAS[cam]["serial"])
            for run in np.split(idx, np.flatnonzero(np.diff(nav["time"][idx]) > GAIN_GAP_S) + 1):
                if run.size == 0:
                    continue
                flat = var[run[::GAIN_FRAME_STEP]].reshape(-1, CAMERA_NY * CAMERA_NX)[:, ::SIGNAL_SUBSAMPLE]
                if np.median(np.percentile(flat, GAIN_PERCENTILE, axis=1)) < OFFSET_COUNTS[cam]:
                    gain[run] = LOW
    return gain


def zero_level(cam, gain):
    """Zero level [counts, float32] of camera `cam` in the gain mode(s) gain."""
    return np.where(np.asarray(gain) == LOW, LOW_GAIN_OFFSET_COUNTS[cam], OFFSET_COUNTS[cam]).astype(np.float32)


def min_signal(gain):
    """Least signal above the zero level [counts, float32] of a lit frame in the gain mode(s) gain."""
    return np.where(np.asarray(gain) == LOW, MIN_SIGNAL_COUNTS / LOW_GAIN_RATIO, MIN_SIGNAL_COUNTS).astype(np.float32)


def mark_repeats(navs):
    """Flag `repeat` on frames with navigation that an earlier file of navs already holds (same REPEAT_KEYS) and drop
    them from the selection; returns their number."""
    seen, total = set(), 0
    for nav in navs:
        rows = np.ascontiguousarray(np.column_stack([nav[k] for k in REPEAT_KEYS]))
        keys = [row.tobytes() if ok else None for row, ok in zip(rows, nav["valid"])]
        nav["repeat"] = np.array([k is not None and k in seen for k in keys], dtype=bool)
        seen.update(k for k in keys if k is not None)
        nav["usable"] &= ~nav["repeat"]
        nav["selected"] &= ~nav["repeat"]
        total += int(nav["repeat"].sum())
    return total


def navigation_at(nav, t):
    """Position, attitude and sun elevation interpolated to time t from the valid samples of nav; None when the nearest
    valid sample is more than NAV_MAX_GAP_S away."""
    ok = nav["valid"]
    times = nav["time"][ok]
    if times.size == 0 or np.min(np.abs(times - t)) > NAV_MAX_GAP_S:
        return None
    out = {k: float(np.interp(t, times, nav[k][ok])) for k in POSITION_KEYS}
    out["trueheading"] = float(np.mod(np.interp(t, times, np.unwrap(nav["trueheading"][ok], period=360.0)), 360.0))
    out["time"] = float(t)
    out["sun"] = float(sun_elevation(t, out["latitude"], out["longitude"]))
    return out


def centre_usable(nav):
    """Whether a block-centre navigation exists and passes the selection apart from the roll (altitude, darkness)."""
    return nav is not None and nav["altitude"] > ALTITUDE_MIN_M and nav["sun"] < SUN_ELEVATION_MAX_DEG


def centre_selected(nav):
    """Whether a block-centre navigation passes the frame selection (altitude, darkness, roll)."""
    return centre_usable(nav) and abs(nav["roll"]) < ROLL_LIMIT_DEG


def flight_files(flight):
    """Camera files of a flight in time order."""
    return sorted(glob.glob(f"{RAW_DIR}/{flight}/ircam/IR-*.nc"))


def flights():
    """Sorted names of the flights that have raw camera files or a reduced file."""
    raw = glob.glob(f"{RAW_DIR}/*/ircam/IR-*.nc")
    reduced = glob.glob(f"{REDUCED_DIR}/*/*_airglow_cameras_*.nc")
    return sorted({p.split("/")[-3] for p in raw} | {p.split("/")[-2] for p in reduced})


def flight_date(flight):
    """ISO date of a flight: from the year and day of year in the raw file names IR-<yyyy><ddd>-<nnnn>.nc, else the
    flight_date attribute of its reduced file."""
    files = flight_files(flight)
    if files:
        name = os.path.basename(files[0])
        return datetime.strptime(name[3:10], "%Y%j").date().isoformat()
    with netCDF4.Dataset(sorted(glob.glob(f"{REDUCED_DIR}/{flight}/*_airglow_cameras_*.nc"))[0]) as nc:
        return str(nc.flight_date)


def camera_frames(nav, cam, extra=None, flag="selected"):
    """Indices of the frames of camera `cam` in a file that carry the flag (`selected`, or `usable`: all but the roll
    test), and the extra mask."""
    keep = nav[flag] & (nav["serial"] == OH_CAMERAS[cam]["serial"])
    return np.flatnonzero(keep if extra is None else keep & extra)


def lit_frames(cube, cam, gain, sky=None):
    """Frames whose median counts (over the pixels in the per-frame mask sky, default all) lie at least min_signal
    above the camera's zero level in the frame's gain mode (gain per frame; dark frames fail)."""
    flat = cube.reshape(len(cube), CAMERA_NY * CAMERA_NX)[:, ::SIGNAL_SUBSAMPLE]
    if sky is None:
        level = np.median(flat, axis=1)
    else:
        keep = sky.reshape(len(sky), CAMERA_NY * CAMERA_NX)[:, ::SIGNAL_SUBSAMPLE]
        level = np.array([np.median(f[m]) if m.any() else -np.inf for f, m in zip(flat, keep)])
    return level - zero_level(cam, gain) >= min_signal(gain)


def heading_difference(a, b):
    """Absolute difference of headings [deg], 0..180."""
    return np.abs((np.asarray(a) - np.asarray(b) + 180.0) % 360.0 - 180.0)


def mean_heading(headings):
    """Circular mean of headings [deg]."""
    h = np.radians(headings)
    return float(np.degrees(np.arctan2(np.sin(h).mean(), np.cos(h).mean())) % 360.0)


def heading_segments(headings):
    """Split frames into runs whose heading stays within HEADING_TOL_DEG of the run's first frame; list of index
    arrays."""
    starts, first = [0], headings[0] if len(headings) else 0.0
    for k in range(1, len(headings)):
        if heading_difference(headings[k], first) > HEADING_TOL_DEG:
            starts.append(k)
            first = headings[k]
    return np.split(np.arange(len(headings)), starts[1:])


def mode_segments(headings, gains):
    """heading_segments of the frames of each gain mode (the frames of one mode on both sides of a stretch of the
    other mode together); list of index arrays."""
    return [run[seg] for run in (np.flatnonzero(gains == mode) for mode in np.unique(gains))
            for seg in heading_segments(headings[run])]


def segment_entries(cam, nav, idx, cube):
    """Background entries of the frames idx (counts cube) of camera `cam` in one file: one per gain mode and heading
    segment with at least MIN_BACKGROUND_FRAMES frames."""
    entries = []
    for seg in mode_segments(nav["trueheading"][idx], nav["gain"][idx]):
        if seg.size < MIN_BACKGROUND_FRAMES:
            continue
        part = cube[seg]
        noise = robust_spread(np.diff(part, axis=0), axis=0) / np.sqrt(2.0)
        entries.append({"camera": cam, "gain": int(nav["gain"][idx[seg[0]]]),
                        "time": float(nav["time"][idx[seg]].mean()),
                        "heading": mean_heading(nav["trueheading"][idx[seg]]), "frames": int(seg.size),
                        "roll": float(nav["roll"][idx[seg]].mean()), "pitch": float(nav["pitch"][idx[seg]].mean()),
                        "altitude": float(nav["altitude"][idx[seg]].mean()), "sun": float(nav["sun"][idx[seg]].mean()),
                        "median": np.median(part, axis=0), "noise": noise.astype(np.float32), "peak": part.max(axis=0)})
    return entries


def background_task(task):
    """Pass 1 worker: the background entries of the selected lit frames of one file (segment_entries), those of its
    frames with the Sun below MASK_SUN_MAX_DEG for the masks, and per camera the number of frames rejected as dark."""
    path, nav = task
    entries, masks, dark = [], [], {}
    with netCDF4.Dataset(path) as nc:
        var = nc.variables["image_raw"]
        var.set_auto_mask(False)
        for cam in CAMERA_ORDER:
            idx = camera_frames(nav, cam)
            cube = var[idx].astype(np.float32) if idx.size else np.empty((0, CAMERA_NY, CAMERA_NX), np.float32)
            lit = lit_frames(cube, cam, nav["gain"][idx])
            dark[cam] = int((~lit).sum())
            idx, cube = idx[lit], cube[lit]
            found = segment_entries(cam, nav, idx, cube)
            entries += found
            night = nav["sun"][idx] < MASK_SUN_MAX_DEG
            masks += found if night.all() else segment_entries(cam, nav, idx[night], cube[night])
    return entries, masks, dark


def bad_pixels(have):
    """Hot, dead and noisy pixels of one camera: background spikes or temporal noise out of range (constants HOT_*,
    NOISE_FACTOR) in at least BAD_FILE_FRACTION of the background entries where the pixel never saturates."""
    flagged = np.zeros((CAMERA_NY, CAMERA_NX), dtype=int)
    seen = np.zeros((CAMERA_NY, CAMERA_NX), dtype=int)
    for entry in have:
        median, noise = entry["median"], entry["noise"]
        ok = ~grown_saturation(entry["peak"])
        residual = median - median_filter(median, size=HOT_FILTER_PX, mode="nearest")
        spread = robust_spread(residual[ok])
        typical = np.median(noise[ok])
        flag = ((np.abs(residual) > HOT_SIGMA * spread) | (noise > NOISE_FACTOR * typical)
                | (noise < typical / NOISE_FACTOR))
        flagged += flag & ok
        seen += ok
    return (seen > 0) & (flagged >= BAD_FILE_FRACTION * seen)


def entry_chain(times, j):
    """Indices of up to BACKGROUND_SIDE_ENTRIES entries on each side of the pair (j - 1, j) that follow each other
    within MAX_BACKGROUND_GAP_S."""
    lo, hi = j - 1, j
    while lo > 0 and j - 1 - lo < BACKGROUND_SIDE_ENTRIES - 1 and times[lo] - times[lo - 1] <= MAX_BACKGROUND_GAP_S:
        lo -= 1
    while (hi < times.size - 1 and hi - j < BACKGROUND_SIDE_ENTRIES - 1
           and times[hi + 1] - times[hi] <= MAX_BACKGROUND_GAP_S):
        hi += 1
    return np.arange(lo, hi + 1)


def background_at(t, heading, gain, series):
    """Backgrounds at frame times t from the entries of the frame's gain mode within HEADING_TOL_DEG: between two
    entries the Gaussian-weighted mean of those around t (unmasked beyond the pair), else the nearest; attitude, flag."""
    out = np.full((len(t), CAMERA_NY, CAMERA_NX), np.nan, dtype=np.float32)
    attitude = np.full((len(t), 3), np.nan)
    nearest = np.zeros(len(t), dtype=bool)
    for k, tk in enumerate(t):
        match = np.flatnonzero((heading_difference(series[1], heading[k]) <= HEADING_TOL_DEG)
                               & (series[3] == gain[k]))
        times, stack, att, raw = (series[i][match] for i in (0, 2, 4, 5))
        j = int(np.searchsorted(times, tk))
        if 0 < j < times.size and times[j] - times[j - 1] <= MAX_BACKGROUND_GAP_S:
            use = entry_chain(times, j)
            w = np.exp(-0.5 * ((tk - times[use]) / BACKGROUND_SIGMA_S) ** 2)
            w /= w.sum()
            pair = (use == j - 1) | (use == j)
            out[k] = np.tensordot(w, np.where(pair[:, None, None], stack[use], raw[use]), axes=1)
            attitude[k] = w @ att[use]
        elif times.size:
            near = int(np.argmin(np.abs(times - tk)))
            if abs(times[near] - tk) <= MAX_BACKGROUND_GAP_S / 2.0:
                out[k] = stack[near]
                attitude[k] = att[near]
                nearest[k] = True
    return out, attitude, nearest


def twilight_weight(sun):
    """Weight of the block level at the Sun elevation sun [deg]: 1 above LEVEL_SUN_FULL_DEG, 0 below
    LEVEL_SUN_NONE_DEG, linear in between."""
    return float(np.clip((sun - LEVEL_SUN_NONE_DEG) / (LEVEL_SUN_FULL_DEG - LEVEL_SUN_NONE_DEG), 0.0, 1.0))


def attitude_ratio(cam, attitude, background_attitude, layer_m):
    """Van Rhijn brightness of the pixels of camera `cam` at the attitude (roll, pitch, altitude) over that at the
    background's."""
    v = [van_rhijn(zenith_cosines(cam, a[0], a[1]), a[2], layer_m) for a in (attitude, background_attitude)]
    return (v[0] / v[1]).astype(np.float32)


def flat_field(have, cam, layer_m):
    """Flat field of one camera for the turns: the median over the flight's background entries of (median - offset)
    divided by the van Rhijn factor of the entry's mean attitude and by its own spatial median; NaN where saturated."""
    off = OFFSET_COUNTS[cam]
    if not have:
        return np.full((CAMERA_NY, CAMERA_NX), np.nan, dtype=np.float32)
    norm = []
    for e in have:
        n = (np.where(grown_saturation(e["median"]), np.nan, e["median"]) - off) / van_rhijn(
            zenith_cosines(cam, e["roll"], e["pitch"]), e["altitude"], layer_m)
        norm.append(n / np.nanmedian(n))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(np.array(norm), axis=0).astype(np.float32)


def turn_backgrounds(cube, sky_cos, cam, flat, altitude_m, layer_m):
    """Expected counts of turn frames, offset + s F V(z) (flat field F, van Rhijn V of sky_cos, frame level s from its
    unsaturated pixels within ZENITH_LIMIT_DEG); NaN beyond it and in frames with under TREND_MIN_PIXELS such pixels."""
    off = OFFSET_COUNTS[cam]
    model = flat * van_rhijn(sky_cos, altitude_m, layer_m)
    sky = sky_cos >= np.cos(np.radians(ZENITH_LIMIT_DEG))
    use = sky & np.isfinite(model) & (cube < SATURATION_COUNTS)
    level = np.array([np.median((c[u] - off) / m[u]) if u.sum() >= TREND_MIN_PIXELS else np.nan
                      for c, m, u in zip(cube, model, use)])
    return np.where(sky, off + level[:, None, None] * model, np.nan).astype(np.float32)


def perturbation(counts, background, cam, gain, bad):
    """Relative brightness perturbation [%] against the background with the zero level of the gain mode, zero where
    invalid, and the validity (unsaturated, no bad pixel, background at least min_signal above the offset)."""
    off = zero_level(cam, gain)
    with np.errstate(invalid="ignore"):
        valid = ~grown_saturation(counts) & ~bad & (background - off >= min_signal(gain))
    a = 100.0 * ((counts - off) / np.where(valid, background - off, 1.0) - 1.0)
    return np.where(valid, a, 0.0).astype(np.float32), valid


def clipped_mean(stack, min_frames=MIN_PIXEL_FRAMES):
    """Per-pixel mean over axis 0 after CLIP_PASSES passes of clipping at CLIP_SIGMA standard deviations (start: median
    and MAD), and the number of frames kept; NaN where fewer than min_frames remain."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        centre = np.nanmedian(stack, axis=0)
        spread = robust_spread(stack, axis=0)
    for _ in range(CLIP_PASSES):
        keep = np.abs(stack - centre) <= CLIP_SIGMA * np.maximum(spread, 1e-6)
        count = keep.sum(axis=0)
        n = np.maximum(count, 1)
        centre = np.where(keep, stack, 0.0).sum(axis=0) / n
        spread = np.sqrt(np.where(keep, (stack - centre) ** 2, 0.0).sum(axis=0) / n)
    return np.where(count >= min_frames, centre, np.nan).astype(np.float32), count.astype(np.uint8)


def warped_stack(cube, backgrounds, cam, gain, bad, points, origins, matrices):
    """Perturbation frames (n, ny, nx) of one camera in one gain mode sampled where the block's layer points appear from
    each frame's navigation (NaN where invalid), and per pixel the number of frames that see the point saturated."""
    stack = np.empty((len(cube), CAMERA_NY, CAMERA_NX), dtype=np.float32)
    seen = np.zeros((CAMERA_NY, CAMERA_NX), dtype=np.int32)
    saturated = np.zeros((CAMERA_NY, CAMERA_NX), dtype=np.int32)
    everywhere = np.ones((CAMERA_NY, CAMERA_NX), dtype=bool)
    for k in range(len(cube)):
        a, valid = perturbation(cube[k], backgrounds[k], cam, gain, bad)
        x, y = view_coordinates(cam, points, origins[k], matrices[k])
        stack[k] = sample(a, valid, x, y)
        s = sample(grown_saturation(cube[k]).astype(np.float32), everywhere, x, y)
        seen += np.isfinite(s)
        saturated += s > 0.0
    return stack, seen, saturated


def remove_trend(image):
    """Image minus its robust quadratic surface in the normalised pixel coordinates (least squares with CLIP_PASSES
    of CLIP_SIGMA clipping), and the TREND_ORDER surface coefficients; NaN image if too few valid pixels."""
    basis = trend_basis()
    ok = np.isfinite(image)
    if ok.sum() < TREND_MIN_PIXELS:
        return np.full_like(image, np.nan), np.full(len(basis), np.nan, dtype=np.float32)
    g, v = basis[:, ok].T, image[ok].astype(float)
    keep = np.ones(v.size, dtype=bool)
    for _ in range(CLIP_PASSES + 1):
        coef = np.linalg.lstsq(g[keep], v[keep], rcond=None)[0]
        r = v - g @ coef
        keep = np.abs(r) <= CLIP_SIGMA * robust_spread(r[keep])
    return (image - np.tensordot(coef, basis, axes=1)).astype(np.float32), coef.astype(np.float32)


def trend_basis():
    """Polynomial basis 1, u, v, u^2, u v, v^2 (up to TREND_ORDER) of the normalised pixel coordinates u, v in -1..1;
    (n, CAMERA_NY, CAMERA_NX)."""
    gx, gy = pixel_grid()
    u, v = 2.0 * gx / (CAMERA_NX - 1) - 1.0, 2.0 * gy / (CAMERA_NY - 1) - 1.0
    return np.stack([u ** i * v ** (n - i) for n in range(TREND_ORDER + 1) for i in range(n, -1, -1)])


def mask_reason(image, seen, saturated, points, sky_cos, turn):
    """Reason code per pixel of a co-add (REASONS): valid; over-exposed (saturated in most of the frames that see it);
    ground (the line of sight meets the Earth); horizon (turn images, beyond ZENITH_LIMIT_DEG); other."""
    reason = np.full((CAMERA_NY, CAMERA_NX), OTHER, dtype=np.uint8)
    if turn:
        reason[sky_cos < np.cos(np.radians(ZENITH_LIMIT_DEG))] = HORIZON
    reason[2 * saturated > seen] = OVEREXPOSED
    reason[~np.isfinite(points).all(axis=-1)] = GROUND
    reason[np.isfinite(image)] = VALID
    return reason


def min_block_frames(block_s):
    """Fewest frames of a camera in a block of block_s seconds that still make a co-add."""
    return int(np.ceil(MIN_BLOCK_FRACTION * block_s / EXPOSURE_S))


def frame_backgrounds(nav, idx, cube, cam, series, flat, turn, altitude_m, layer_m):
    """Backgrounds of the frames idx of a file (background_at, in level flight scaled by the attitude ratio, or
    turn_backgrounds), the turn mask within ZENITH_LIMIT_DEG (None in level flight), median ratio and nearest flag."""
    if not turn:
        bg, attitude, nearest = background_at(nav["time"][idx], nav["trueheading"][idx], nav["gain"][idx], series)
        applied = np.ones(idx.size)
        off = zero_level(cam, nav["gain"][idx])
        for k, i in enumerate(idx):
            if np.isfinite(attitude[k]).all():
                ratio = attitude_ratio(cam, (nav["roll"][i], nav["pitch"][i], nav["altitude"][i]), attitude[k], layer_m)
                bg[k] = off[k] + (bg[k] - off[k]) * ratio
                applied[k] = np.median(ratio)
        return bg, None, applied, nearest
    sky_cos = np.array([zenith_cosines(cam, nav["roll"][k], nav["pitch"][k]) for k in idx]).reshape(
        -1, CAMERA_NY, CAMERA_NX)
    return (turn_backgrounds(cube, sky_cos, cam, flat, altitude_m, layer_m),
            sky_cos >= np.cos(np.radians(ZENITH_LIMIT_DEG)), np.ones(idx.size), np.zeros(idx.size, dtype=bool))


def block_task(task):
    """Pass 2 worker: motion-compensated, clipped co-adds per camera of every level and turn block of one file from the
    frames of the camera's majority gain mode, with navigation, gain, frame statistics, mask reasons and coordinates."""
    path, nav, backgrounds, bad, layer_m, block_s, flats = task
    t = nav["time"]
    nblocks = max(1, int(round((t[-1] - t[0]) / block_s)))
    block = np.minimum(((t - t[0]) // block_s).astype(int), nblocks - 1)
    origins = ecef_from_geodetic(nav["latitude"], nav["longitude"], nav["altitude"])
    matrices = body_from_ecef(nav)
    gx, gy = pixel_grid()
    min_frames = min_block_frames(block_s)
    out = []
    with netCDF4.Dataset(path) as nc:
        var = nc.variables["image_raw"]
        var.set_auto_mask(False)
        for b in range(nblocks):
            centre = navigation_at(nav, t[0] + (b + 0.5) * block_s)
            if not centre_usable(centre):
                continue
            turn = not centre_selected(centre)
            origin = ecef_from_geodetic(centre["latitude"], centre["longitude"], centre["altitude"])
            matrix = body_from_ecef(centre)
            rec = {"nav": centre, "turn": turn, "image": {}, "count": {}, "frames": {}, "reason": {}, "trend": {},
                   "layer": {}, "gain": {}, "roll": [], "ratio": {}, "nearest": {}}
            for cam in CAMERA_ORDER:
                idx = camera_frames(nav, cam, block == b, "usable" if turn else "selected")
                mode = LOW if 2 * np.count_nonzero(nav["gain"][idx] == LOW) > idx.size else HIGH
                idx = idx[nav["gain"][idx] == mode]
                if idx.size < min_frames or (turn and mode == LOW):
                    continue
                cube = var[idx].astype(np.float32)
                bg, sky, applied, nearest = frame_backgrounds(nav, idx, cube, cam, backgrounds[cam], flats[cam], turn,
                                                              centre["altitude"], layer_m)
                keep = np.isfinite(bg).any(axis=(1, 2)) & lit_frames(cube, cam, nav["gain"][idx], sky)
                idx, bg, cube, applied, nearest = idx[keep], bg[keep], cube[keep], applied[keep], nearest[keep]
                if idx.size < min_frames:
                    continue
                points = pixel_view(cam, gx, gy, origin, matrix, layer_m)
                stack, seen, saturated = warped_stack(cube, bg, cam, mode, bad[cam][mode], points, origins[idx],
                                                      matrices[idx])
                image, rec["count"][cam] = clipped_mean(stack, min(MIN_PIXEL_FRAMES, min_frames))
                if turn:
                    image, rec["trend"][cam] = remove_trend(image)
                rec["reason"][cam] = mask_reason(image, seen, saturated, points,
                                                 zenith_cosines(cam, centre["roll"], centre["pitch"]), turn)
                rec["image"][cam] = image
                rec["ratio"][cam] = float(np.median(applied))
                rec["nearest"][cam] = float(np.mean(nearest))
                rec["layer"][cam] = layer_coordinates(points)
                rec["frames"][cam] = idx.size
                rec["gain"][cam] = mode
                rec["roll"].extend(nav["roll"][idx])
            if rec["image"]:
                out.append(rec)
    return out


def smoothed_level(times, ratios, breaks, window_s=LEVEL_WINDOW_S, max_gap_s=LEVEL_MAX_GAP_S):
    """Level per block: running median of the image medians of 1 + a/100 over window_s, cut at gaps over max_gap_s and
    where breaks is set."""
    t = np.asarray(times, dtype=float)
    r = np.asarray(ratios, dtype=float)
    segment = np.cumsum(np.r_[True, (np.diff(t) > max_gap_s) | np.asarray(breaks, dtype=bool)[1:]])
    level = np.ones(t.size)
    for s in np.unique(segment):
        idx = np.flatnonzero(segment == s)
        for k in idx:
            near = idx[np.abs(t[idx] - t[k]) <= window_s / 2.0]
            values = r[near][np.isfinite(r[near])]
            level[k] = np.median(values) if values.size else 1.0
    return level


def apply_levels(blocks):
    """Divide the level-block co-adds of each camera in place by smoothed_level to the power max(twilight_weight, 1 for
    blocks that took the nearest background entry); the applied factor goes to rec["level"]."""
    blocks.sort(key=lambda r: r["nav"]["time"])
    for rec in blocks:
        rec["level"] = {}
    for cam in CAMERA_ORDER:
        have = [k for k, r in enumerate(blocks) if cam in r["image"] and not r["turn"]]
        if not have:
            continue
        after_turn = [any(r["turn"] for r in blocks[a + 1:b]) for a, b in zip(have[:-1], have[1:])]
        gains = [blocks[k]["gain"][cam] for k in have]
        breaks = np.r_[True, np.array(after_turn, dtype=bool) | (np.diff(gains) != 0)]
        with np.errstate(invalid="ignore"):
            medians = [np.nanmedian(1.0 + blocks[k]["image"][cam] / 100.0) for k in have]
        level = smoothed_level([blocks[k]["nav"]["time"] for k in have], medians, breaks)
        for k, value in zip(have, level):
            rec = blocks[k]
            w = max(twilight_weight(rec["nav"]["sun"]), float(rec["nearest"][cam] > NEAREST_BLOCK_FRACTION))
            rec["level"][cam] = float(value ** w)
            rec["image"][cam] = (100.0 * ((1.0 + rec["image"][cam] / 100.0) / rec["level"][cam] - 1.0)).astype(
                np.float32)


def neighbour_backgrounds(series, t0, t1):
    """The background entries (times, headings, stacks, ...) of one camera that can serve frames between t0 and t1."""
    reach = BACKGROUND_SIDE_ENTRIES * MAX_BACKGROUND_GAP_S
    keep = (series[0] >= t0 - reach) & (series[0] <= t1 + reach)
    return tuple(v[keep] for v in series)


def flight_track(navs):
    """Navigation of the whole flight, one sample per TRACK_STEP_S, from the per-file frame tables without repeats."""
    cat = {k: np.concatenate([n[k][~n["repeat"]] for n in navs]) for k in ("valid",) + TRACK_KEYS}
    order = np.argsort(cat["time"], kind="stable")
    step = np.floor(cat["time"][order] / TRACK_STEP_S)
    first = order[np.flatnonzero(np.r_[True, np.diff(step) > 0])]
    track = {k: v[first] for k, v in cat.items()}
    track["valid"] = track["valid"].astype(bool)
    return track


def provenance():
    """Code version at the start of a run: git HEAD of the mapy checkout, git status line of this file and its sha256."""
    def run(*args):
        """Output of a git command in the mapy checkout."""
        try:
            return subprocess.run(["git", "-C", MAPY, *args], capture_output=True, text=True, timeout=30).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return "unknown"
    return {"code": os.path.abspath(__file__), "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "code_git_head": run("rev-parse", "HEAD") or "unknown",
            "code_git_status": run("status", "--porcelain", "--", __file__) or "committed"}


def reduced_path(flight, layer_m, block_s=BLOCK_S):
    """Path of the reduced file of a flight for a layer height and a block length."""
    return f"{REDUCED_DIR}/{flight}/{flight}_airglow_cameras_{block_s:g}s_z{layer_m / 1e3:g}km.nc"


def processing_attributes(flight, layer_m, files, code, block_s, repeats):
    """Global attributes that record the processing constants, the camera models, the repeated frames and the code
    version."""
    return {
        "title": f"HALO OH airglow imager, {flight}: motion-compensated {block_s:g} s co-adds of the relative brightness "
                 "perturbation",
        "flight": flight, "flight_date": flight_date(flight), "campaign": "WAVEGUIDE",
        "cameras": " ".join(CAMERA_ORDER), "camera_serials": " ".join(str(OH_CAMERAS[c]["serial"]) for c in CAMERA_ORDER),
        "camera_models": json.dumps({c: OH_CAMERAS[c] for c in CAMERA_ORDER}),
        "camera_model_convention": "pixel (x column, y row, row 0 at the top of the stored image, pixel centres at "
                                   "integer x and y) -> normalised "
                                   "(x - cx, y - cy) / f -> undistorted with r_d = r + k1 r^3 -> camera vector "
                                   "(xn, yn, 1) -> body = cam_to_body @ camera; body x forward, y starboard, z down; "
                                   "NED -> body = R_x(roll) R_y(pitch) R_z(heading) with passive rotations "
                                   "(R_z(h) has the rows (cos h, sin h, 0), (-sin h, cos h, 0), (0, 0, 1))",
        "block_s": block_s, "layer_height_m": layer_m, "layer_surface": "constant height above the WGS84 ellipsoid",
        "offset_counts": json.dumps(OFFSET_COUNTS), "exposure_s": EXPOSURE_S,
        "low_gain_offset_counts": json.dumps(LOW_GAIN_OFFSET_COUNTS), "low_gain_ratio": LOW_GAIN_RATIO,
        "gain_definition": f"per camera, the frames between recording gaps of more than {GAIN_GAP_S:g} s are low gain "
                           f"when the median of their {GAIN_PERCENTILE:g} % percentiles (every {GAIN_FRAME_STEP}th "
                           "frame) lies below offset_counts; low gain uses low_gain_offset_counts and "
                           "min_signal_counts / low_gain_ratio; backgrounds and co-adds from frames of one mode (the "
                           "majority of a block's frames); no low-gain turn blocks",
        "mask_background_definition": "bad_pixel and turn_flat from medians of the high-gain frames with the Sun below "
                                      f"{MASK_SUN_MAX_DEG:g} deg (per file, gain mode and heading segment, as the "
                                      f"backgrounds) when the camera has at least {MIN_NIGHT_BACKGROUNDS} of them, "
                                      "else from all its high-gain backgrounds",
        "low_gain_offset_definition": "line fit of low-gain counts against high-gain signal over the usable gain "
                                      "switches of WG10, WG11 and WG14 (5 for the left, 6 for the zenith and the "
                                      "right camera), each from the mean images of the frames within 20 s before and "
                                      "after the switch, averaged over the pixels valid in every switch; "
                                      "low_gain_ratio is the high- to low-gain signal ratio of that fit (left 11.1, "
                                      "zenith 10.5, right 10.4), rounded",
        "bad_pixel_low_gain_definition": "bad_pixel plus the pixels the same test finds on the low-gain backgrounds "
                                         "with a mean Sun elevation below "
                                         f"{LOW_GAIN_MASK_SUN_MAX_DEG:g} deg, when there are at least "
                                         f"{MIN_LOW_GAIN_BAD_BACKGROUNDS} of them",
        "repeated_frames": repeats,
        "repeated_frames_definition": "frames with position and attitude that an earlier raw file already holds "
                                      "(same camera serial, raw time stamp and navigation values); only the first "
                                      "copy in file order is used",
        "offset_definition": "counts at zero sky signal for 0.5 s exposure, from the regression of side-camera on "
                             "zenith-camera counts in their common field (flights WG02, WG03, WG08, WG10)",
        "saturation_counts": SATURATION_COUNTS, "saturation_grow_px": SATURATION_GROW_PX,
        "sun_elevation_max_deg": SUN_ELEVATION_MAX_DEG, "altitude_min_m": ALTITUDE_MIN_M,
        "roll_limit_deg": ROLL_LIMIT_DEG, "min_block_fraction": MIN_BLOCK_FRACTION,
        "min_pixel_frames": min(MIN_PIXEL_FRAMES, min_block_frames(block_s)), "min_background_frames": MIN_BACKGROUND_FRAMES,
        "min_signal_counts": MIN_SIGNAL_COUNTS, "signal_subsample": SIGNAL_SUBSAMPLE,
        "max_background_gap_s": MAX_BACKGROUND_GAP_S, "heading_tol_deg": HEADING_TOL_DEG,
        "background_sigma_s": BACKGROUND_SIGMA_S, "background_side_entries": BACKGROUND_SIDE_ENTRIES,
        "clip_sigma": CLIP_SIGMA, "clip_passes": CLIP_PASSES,
        "hot_filter_px": HOT_FILTER_PX, "hot_sigma": HOT_SIGMA, "noise_factor": NOISE_FACTOR,
        "bad_file_fraction": BAD_FILE_FRACTION, "valid_tolerance": VALID_TOL,
        "altitude_note": "the files' altitude (above mean sea level) is used as height above the ellipsoid",
        "perturbation_definition": "100 * ((counts - offset) / (background - offset) - 1), offset = offset_counts in "
                                   "high gain and low_gain_offset_counts in low gain; background = temporal median of "
                                   "the selected frames of one gain mode in one heading segment of a file (entry); "
                                   "for a frame between two entries within heading_tol_deg of its heading the mean "
                                   "of up to background_side_entries entries on each side that follow each other "
                                   "within max_background_gap_s, with weights exp(-dt^2 / (2 background_sigma_s^2)), "
                                   "dt = frame time minus mean time of the entry; a pixel needs the two entries next "
                                   "to the frame to be unsaturated, the entries beyond them enter with their medians "
                                   "as measured; else the nearest entry; in level blocks scaled by the attitude ratio "
                                   "(attitude_definition); "
                                   "level-block co-adds are divided by level (level_definition)",
        "turn_definition": "turn block: block centre fails only the roll test (|roll| >= roll_limit_deg); frames: "
                           "all of the block that pass the selection apart from the roll test; not on the map",
        "turn_background_definition": "offset + s F V(z): F = turn_flat, the median over the background entries of "
                                      "(B - offset) / V(z0) / its spatial median, z0 = zenith angle of the pixel at "
                                      "the entry's mean roll, pitch and altitude; z = at the frame's attitude; "
                                      "V(z) = 1 / sqrt(1 - ((R + h_aircraft) / (R + h_layer))^2 sin^2 z) (van Rhijn); "
                                      "s = median of (counts - offset) / (F V) over the frame's unsaturated pixels "
                                      "within zenith_limit_deg; pixels beyond zenith_limit_deg invalid",
        "attitude_definition": "level blocks: background = offset + (B - offset) * V(z_frame) / V(z_background) per "
                               "pixel, V the van Rhijn factor of turn_background_definition, z_frame the zenith angle "
                               "at the frame's roll, pitch and altitude, z_background at the background entries' mean "
                               "roll, pitch and altitude combined with the weights of the background",
        "level_definition": "level blocks: L = running median over the block centres within "
                            f"{LEVEL_WINDOW_S:g} s of the image medians of 1 + a/100 of one camera, in segments cut at "
                            f"gaps over {LEVEL_MAX_GAP_S:g} s, turns and gain switches; level = L^w, w = 1 with the Sun "
                            f"above {LEVEL_SUN_FULL_DEG:g} deg, 0 below {LEVEL_SUN_NONE_DEG:g} deg, linear in between, "
                            f"and 1 if more than {NEAREST_BLOCK_FRACTION:g} of the frames took the nearest background "
                            "entry",
        "earth_radius_m": EARTH_RADIUS_M, "zenith_limit_deg": ZENITH_LIMIT_DEG,
        "turn_trend_definition": "turn blocks: the co-add minus its least-squares surface (variable trend) in the "
                                 "pixel coordinates, with clip_passes passes of clip_sigma clipping; no image with "
                                 f"fewer than {TREND_MIN_PIXELS} valid pixels; level blocks unchanged",
        "source_files": " ".join(os.path.basename(f) for f in files), "source_dir": os.path.dirname(files[0]),
        **code, "created": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def write_reduced(path, flight, layer_m, files, blocks, entries, bad, track, code, block_s, flats, repeats):
    """Write the reduced file: per block the co-adds, frame counts, navigation, turn flag, gain, mask reasons, trends
    and layer coordinates; the background entries, bad-pixel masks per gain, turn flat fields and the flight track."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    blocks = sorted(blocks, key=lambda r: r["nav"]["time"])
    nb, ne = len(blocks), len(entries)
    with netCDF4.Dataset(path + ".tmp", "w") as nc:
        nc.setncatts(processing_attributes(flight, layer_m, files, code, block_s, repeats))
        for name, size in (("block", nb), ("camera", 3), ("y", CAMERA_NY), ("x", CAMERA_NX), ("background", ne),
                           ("track", track["time"].size)):
            nc.createDimension(name, size)
        nc.createVariable("camera", str, ("camera",))[:] = np.array(CAMERA_ORDER, dtype=object)
        nc.createVariable("serial", "i4", ("camera",))[:] = [OH_CAMERAS[c]["serial"] for c in CAMERA_ORDER]
        pert = nc.createVariable("perturbation", "f4", ("block", "camera", "y", "x"), zlib=True, complevel=4,
                                 chunksizes=(1, 1, CAMERA_NY, CAMERA_NX), fill_value=np.float32(np.nan))
        pert.setncatts({"units": "%", "long_name": "co-added relative OH brightness perturbation",
                        "orientation": "stored sensor orientation, row 0 at the top, geometry of the block centre",
                        "coordinates": "layer_latitude layer_longitude"})
        cnt = nc.createVariable("count", "u1", ("block", "camera", "y", "x"), zlib=True, complevel=4,
                                chunksizes=(1, 1, CAMERA_NY, CAMERA_NX))
        cnt.long_name = "frames kept by the clipped mean"
        for k in range(nb):
            for c, cam in enumerate(CAMERA_ORDER):
                if cam in blocks[k]["image"]:
                    pert[k, c] = blocks[k]["image"][cam]
                    cnt[k, c] = blocks[k]["count"][cam]
                else:
                    cnt[k, c] = np.zeros((CAMERA_NY, CAMERA_NX), np.uint8)
        frames = nc.createVariable("frames_used", "i2", ("block", "camera"))
        frames[:] = [[blocks[k]["frames"].get(cam, 0) for cam in CAMERA_ORDER] for k in range(nb)]
        for key, source, default, attrs in (
                ("level", "level", 1.0, {"long_name": "level the co-add was divided by: 1 + a/100 = "
                                                      "(1 + perturbation/100) * level",
                                         "comment": "level_definition; 1 where nothing was applied"}),
                ("attitude_ratio", "ratio", 1.0, {"long_name": "median over the frames of the median attitude ratio "
                                                               "applied to their backgrounds (attitude_definition)",
                                                  "comment": "without it 1 + a/100 is about (1 + perturbation/100) * "
                                                             "level * attitude_ratio (image mean, not per pixel)"}),
                ("background_nearest", "nearest", 0.0, {"long_name": "fraction of the frames that took the nearest "
                                                                     "background entry instead of the weighted "
                                                                     "mean of the entries around them"})):
            v = nc.createVariable(key, "f4", ("block", "camera"))
            v[:] = [[blocks[k].get(source, {}).get(cam, default) for cam in CAMERA_ORDER] for k in range(nb)]
            v.setncatts(attrs)
        gain = nc.createVariable("gain_mode", "u1", ("block", "camera"))
        gain[:] = [[blocks[k]["gain"].get(cam, HIGH) for cam in CAMERA_ORDER] for k in range(nb)]
        gain.setncatts({"long_name": "gain mode of the frames of the co-add (high where frames_used is 0)",
                        "flag_values": np.arange(len(GAIN_MODES), dtype=np.uint8),
                        "flag_meanings": " ".join(GAIN_MODES)})
        nc.createDimension("coefficient", len(trend_basis()))
        turn = nc.createVariable("turn", "u1", ("block",))
        turn[:] = [int(r["turn"]) for r in blocks]
        turn.setncatts({"long_name": "block in a turn", "flag_values": np.array([0, 1], np.uint8),
                        "flag_meanings": "level turn"})
        why = nc.createVariable("mask_reason", "u1", ("block", "camera", "y", "x"), zlib=True, complevel=4,
                                chunksizes=(1, 1, CAMERA_NY, CAMERA_NX))
        why.setncatts({"long_name": "why a pixel of the co-add is invalid",
                       "flag_values": np.arange(len(REASONS), dtype=np.uint8), "flag_meanings": " ".join(REASONS),
                       "comment": "over_exposed: saturated (grown) in more than half of the frames that see the "
                                  "point; ground: the line of sight meets the Earth; horizon: turn blocks, zenith "
                                  "angle beyond zenith_limit_deg; other: bad pixel, outside the frames, too few "
                                  "frames, no background; precedence ground, over_exposed, horizon, other"})
        trend = nc.createVariable("trend", "f4", ("block", "camera", "coefficient"), fill_value=np.float32(np.nan))
        trend.setncatts({"units": "%", "long_name": "surface removed from the co-adds of turn blocks",
                         "basis": "1 u v u^2 u*v v^2 with u = 2 x / (nx - 1) - 1, v = 2 y / (ny - 1) - 1"})
        units = {"time": "seconds since 1970-01-01 00:00:00 UTC", "latitude": "degree_north", "longitude": "degree_east",
                 "altitude": "m", "roll": "degree", "pitch": "degree", "trueheading": "degree", "sun": "degree",
                 "exposure_time": "s"}
        layer = []
        for key in ("latitude", "longitude"):
            v = nc.createVariable(f"layer_{key}", "f4", ("block", "camera", "y", "x"), zlib=True, complevel=4,
                                  chunksizes=(1, 1, CAMERA_NY, CAMERA_NX), fill_value=np.float32(np.nan),
                                  least_significant_digit=LAYER_COORDINATE_DIGITS)
            v.setncatts({"units": units[key],
                         "long_name": f"geodetic {key} of the point where the line of sight of the pixel centre meets "
                                      "the layer",
                         "comment": "layer at layer_height_m above the WGS84 ellipsoid, seen from the position and "
                                    "with the attitude of the block centre; NaN where the line of sight meets the "
                                    "Earth and for a camera without an image in the block"})
            layer.append(v)
        for k in range(nb):
            for c, cam in enumerate(CAMERA_ORDER):
                why[k, c] = blocks[k]["reason"].get(cam, np.full((CAMERA_NY, CAMERA_NX), OTHER, np.uint8))
                if cam in blocks[k]["trend"]:
                    trend[k, c] = blocks[k]["trend"][cam]
                if cam in blocks[k]["layer"]:
                    layer[0][k, c], layer[1][k, c] = blocks[k]["layer"][cam]
        for key in BLOCK_KEYS:
            v = nc.createVariable(key, "f8", ("block",))
            v[:] = [r["nav"][key] for r in blocks]
            v.units = units[key]
            v.comment = "at the block centre" if key != "sun" else "solar elevation at the block centre"
        for key, fn in (("roll_min", np.min), ("roll_max", np.max)):
            nc.createVariable(key, "f4", ("block",))[:] = [fn(r["roll"]) for r in blocks]
        bgv = nc.createVariable("background", "f4", ("background", "y", "x"), zlib=True, complevel=4,
                                chunksizes=(1, CAMERA_NY, CAMERA_NX), fill_value=np.float32(np.nan))
        bgv.setncatts({"units": "counts", "long_name": "temporal median of the selected frames of one heading segment "
                                                       "of a file, saturated area (grown) NaN"})
        for e, entry in enumerate(entries):
            bgv[e] = np.where(grown_saturation(entry["median"]), np.nan, entry["median"])
        nc.createVariable("background_camera", "i1", ("background",))[:] = [CAMERA_ORDER.index(e["camera"])
                                                                              for e in entries]
        bgg = nc.createVariable("background_gain", "u1", ("background",))
        bgg[:] = [e["gain"] for e in entries]
        bgg.setncatts({"long_name": "gain mode of the frames of the background",
                       "flag_values": np.arange(len(GAIN_MODES), dtype=np.uint8),
                       "flag_meanings": " ".join(GAIN_MODES)})
        for key, kind, unit in (("time", "f8", units["time"]), ("heading", "f4", "degree"), ("frames", "i2", "1"),
                                ("roll", "f4", "degree"), ("pitch", "f4", "degree"), ("altitude", "f4", "m"),
                                ("sun", "f4", "degree")):
            v = nc.createVariable(f"background_{key}", kind, ("background",))
            v[:] = [e[key] for e in entries]
            v.units = unit
        nc.createVariable("bad_pixel", "u1", ("camera", "y", "x"), zlib=True)[:] = np.stack(
            [bad[c][HIGH] for c in CAMERA_ORDER]).astype(np.uint8)
        low = nc.createVariable("bad_pixel_low_gain", "u1", ("camera", "y", "x"), zlib=True)
        low[:] = np.stack([bad[c][LOW] for c in CAMERA_ORDER]).astype(np.uint8)
        low.long_name = "bad pixels of the low-gain frames (bad_pixel_low_gain_definition)"
        flat = nc.createVariable("turn_flat", "f4", ("camera", "y", "x"), zlib=True, fill_value=np.float32(np.nan))
        flat[:] = np.stack([flats[c] for c in CAMERA_ORDER])
        flat.long_name = "flat field of the turn backgrounds (turn_background_definition), 1 = image median"
        for key in TRACK_KEYS:
            v = nc.createVariable(f"track_{key}", "f8", ("track",), zlib=True)
            v[:] = track[key]
            v.units = units[key]
        nc.createVariable("track_valid", "u1", ("track",), zlib=True)[:] = track["valid"].astype(np.uint8)
    os.replace(path + ".tmp", path)


def reduce_flight(flight, layer_m, block_s=BLOCK_S):
    """Reduce a flight: frame tables, file backgrounds (pass 1), bad pixels, block co-adds (pass 2), reduced file."""
    start = wallclock.time()
    code = provenance()
    files = flight_files(flight)
    with multiprocessing.Pool(NPROC) as pool:
        navs = pool.map(read_navigation, files)
        repeats = mark_repeats(navs)
        sel = sum(int(n["selected"].sum()) for n in navs)
        total = sum(n["time"].size for n in navs)
        low = sum(int((n["gain"] == LOW).sum()) for n in navs)
        print(f"[i] {flight}: {len(files)} files, {total} frames ({low} low gain, {repeats} repeated in a later file), "
              f"{sel} selected ({wallclock.time() - start:.0f} s)", flush=True)
        results, night_results, dark = zip(*pool.map(background_task, list(zip(files, navs))))
        entries = sorted((e for r in results for e in r), key=lambda e: e["time"])
        nights = [e for r in night_results for e in r if e["gain"] == HIGH]
        print(f"[i] pass 1 (backgrounds) done ({wallclock.time() - start:.0f} s); selected frames rejected as dark: "
              + ", ".join(f"{cam} {sum(d[cam] for d in dark)}" for cam in CAMERA_ORDER), flush=True)
        series, bad, flats = {}, {}, {}
        for cam in CAMERA_ORDER:
            have = [e for e in entries if e["camera"] == cam]
            high = [e for e in have if e["gain"] == HIGH]
            night = [e for e in nights if e["camera"] == cam]
            masked = night if len(night) >= MIN_NIGHT_BACKGROUNDS else high
            low = [e for e in have if e["gain"] == LOW and e["sun"] < LOW_GAIN_MASK_SUN_MAX_DEG]
            bad_high = bad_pixels(masked)
            bad[cam] = (bad_high, bad_high | bad_pixels(low) if len(low) >= MIN_LOW_GAIN_BAD_BACKGROUNDS else bad_high)
            series[cam] = (np.array([e["time"] for e in have]), np.array([e["heading"] for e in have]),
                           np.array([np.where(grown_saturation(e["median"]), np.nan, e["median"]) for e in have],
                                    dtype=np.float32).reshape(-1, CAMERA_NY, CAMERA_NX),
                           np.array([e["gain"] for e in have], dtype=np.int8),
                           np.array([[e["roll"], e["pitch"], e["altitude"]] for e in have]).reshape(-1, 3),
                           np.array([e["median"] for e in have], dtype=np.float32).reshape(-1, CAMERA_NY, CAMERA_NX))
            flats[cam] = flat_field(masked, cam, layer_m)
            print(f"[i] {cam}: {len(have)} background entries ({len(have) - len(high)} low gain), masks from "
                  f"{len(masked)} high-gain and {len(low)} low-gain ones, {int(bad[cam][HIGH].sum())} bad pixels, "
                  f"{int(bad[cam][LOW].sum())} in low gain", flush=True)
        tasks = [(path, nav, {cam: neighbour_backgrounds(series[cam], nav["time"][0], nav["time"][-1])
                              for cam in CAMERA_ORDER}, bad, layer_m, block_s, flats) for path, nav in zip(files, navs)
                 if nav["usable"].any()]
        blocks = []
        for k, res in enumerate(pool.imap(block_task, tasks)):
            blocks.extend(res)
            print(f"[ok] file {k + 1}/{len(tasks)}: {len(res)} blocks, {sum(r['turn'] for r in res)} of them in turns "
                  f"({wallclock.time() - start:.0f} s)", flush=True)
    apply_levels(blocks)
    path = reduced_path(flight, layer_m, block_s)
    write_reduced(path, flight, layer_m, files, blocks, entries, bad, flight_track(navs), code, block_s, flats,
                  repeats)
    print(f"[ok] {path}: {len(blocks)} blocks, {sum(r['turn'] for r in blocks)} of them in turns, "
          f"{sum(LOW in r['gain'].values() for r in blocks)} with low-gain images ({wallclock.time() - start:.0f} s)",
          flush=True)
    return path


def load_reduced(path):
    """Contents of a reduced file as a namespace (all co-adds in memory)."""
    with netCDF4.Dataset(path) as nc:
        nc.set_auto_mask(False)
        R = SimpleNamespace(flight=nc.flight, layer_m=float(nc.layer_height_m), block_s=float(nc.block_s), path=path,
                            measured=True)
        R.image = nc["perturbation"][:]
        R.count = nc["count"][:]
        R.frames = nc["frames_used"][:]
        R.nav = {k: nc[k][:] for k in ("time", "sun") + ATTITUDE_KEYS}
        R.track = {k: nc[f"track_{k}"][:] for k in TRACK_KEYS}
        R.track["valid"] = nc["track_valid"][:].astype(bool)
        R.turn = (nc["turn"][:].astype(bool) if "turn" in nc.variables
                  else np.zeros(R.nav["time"].size, dtype=bool))
        R.reason = nc["mask_reason"][:] if "mask_reason" in nc.variables else None
        R.gain = nc["gain_mode"][:] if "gain_mode" in nc.variables else np.full(R.frames.shape, HIGH, dtype=np.uint8)
    return R


def block_nav(R, b):
    """Navigation dict of block b."""
    return {k: float(v[b]) for k, v in R.nav.items()}


def topo_frame(path):
    """proj4 and extent [km] of the model domain of a topography file."""
    with xr.open_dataset(path) as ds:
        return ds.attrs["proj4"], tuple(float(v) for v in (ds.x.min(), ds.x.max(), ds.y.min(), ds.y.max()))


def map_frame(flight, track):
    """proj4 and extent [km] of a flight's map: a Lambert conformal conic map centred on the dark part of the track,
    that part's box plus a margin widened to the panel aspect."""
    ok = track["valid"]
    dark = ok & (track["sun"] < SUN_ELEVATION_MAX_DEG) & (track["altitude"] > ALTITUDE_MIN_M)
    lat0 = 0.5 * (track["latitude"][dark].min() + track["latitude"][dark].max())
    lon0 = 0.5 * (track["longitude"][dark].min() + track["longitude"][dark].max())
    off = MAP_PARALLEL_OFFSET_DEG
    proj4 = (f"+proj=lcc +lat_0={lat0:.2f} +lon_0={lon0:.2f} +lat_1={lat0 - off:.2f} +lat_2={lat0 + off:.2f} "
             "+x_0=0 +y_0=0 +datum=WGS84 +units=m")
    x, y = Proj(proj4)(track["longitude"][dark], track["latitude"][dark])
    return proj4, padded_extent(x, y, MAP_MARGIN_KM, MAP_ASPECT)


def padded_extent(x, y, margin_km, aspect):
    """Extent [km] of the box around the map points x, y [m] plus margin_km, widened to the aspect (width / height)."""
    m = margin_km
    x0, x1, y0, y1 = x.min() / 1e3 - m, x.max() / 1e3 + m, y.min() / 1e3 - m, y.max() / 1e3 + m
    grow_x = max(aspect * (y1 - y0) - (x1 - x0), 0.0) / 2.0
    grow_y = max((x1 - x0) / aspect - (y1 - y0), 0.0) / 2.0
    return tuple(float(v) for v in (x0 - grow_x, x1 + grow_x, y0 - grow_y, y1 + grow_y))


def mosaic_axes(extent, dx_km=MOSAIC_DX_KM):
    """Cell-centre coordinates [km] of the mosaic grid over the map extent at dx_km."""
    x = np.arange(extent[0], extent[1] + 1e-6, dx_km)
    y = np.arange(extent[2], extent[3] + 1e-6, dx_km)
    return x, y


def footprint(cam, nav, proj4, layer_m):
    """Map coordinates [km] of the image border of camera `cam` projected onto the layer at the block geometry."""
    origin = ecef_from_geodetic(nav["latitude"], nav["longitude"], nav["altitude"])
    bx, by = image_border()
    lat, lon, _ = geodetic_from_ecef(pixel_view(cam, bx, by, origin, body_from_ecef(nav), layer_m))
    x, y = Proj(proj4)(lon, lat)
    return x / 1e3, y / 1e3


def camera_cells(image, count, cam, nav, grid, layer_m):
    """Mosaic cells inside the layer footprint box of camera `cam` at the block geometry: index slices into the grid,
    and the bilinearly sampled perturbation (NaN outside the valid image) and frame count there."""
    proj4, gxs, gys = grid
    fx, fy = footprint(cam, nav, proj4, layer_m)
    if not np.isfinite(fx).any():
        return None
    i0, i1 = np.searchsorted(gxs, np.nanmin(fx)), np.searchsorted(gxs, np.nanmax(fx), side="right")
    j0, j1 = np.searchsorted(gys, np.nanmin(fy)), np.searchsorted(gys, np.nanmax(fy), side="right")
    if i1 <= i0 or j1 <= j0:
        return None
    X, Y = np.meshgrid(gxs[i0:i1] * 1e3, gys[j0:j1] * 1e3)
    lon, lat = Proj(proj4)(X, Y, inverse=True)
    points = ecef_from_geodetic(lat.ravel(), lon.ravel(), np.full(lat.size, layer_m))
    origin = ecef_from_geodetic(nav["latitude"], nav["longitude"], nav["altitude"])
    d = points - origin
    blocked = earth_blocked(origin, d / np.linalg.norm(d, axis=-1, keepdims=True))
    x, y = view_coordinates(cam, points, origin, body_from_ecef(nav))
    x, y = np.where(blocked, np.nan, x).reshape(X.shape), np.where(blocked, np.nan, y).reshape(X.shape)
    valid = np.isfinite(image)
    return (slice(j0, j1), slice(i0, i1)), sample(image, valid, x, y), sample(count.astype(np.float32), valid, x, y)


def empty_patch(feather=False):
    """Mosaic patch that covers no cell (with an empty weight array when feather)."""
    return (np.empty(0, np.int64), np.empty(0, np.float32)) + ((np.empty(0, np.float32),) if feather else ())


def feather_weights(layer_m):
    """Per camera image of the feather weight: 0 at the rear image edge, rising linearly to 1 at FEATHER_KM along the
    track from it, in the level-flight geometry of NOMINAL_NAV."""
    origin = ecef_from_geodetic(NOMINAL_NAV["latitude"], NOMINAL_NAV["longitude"], NOMINAL_NAV["altitude"])
    matrix = body_from_ecef(NOMINAL_NAV)
    gx, gy = pixel_grid()
    out = {}
    for cam in CAMERA_ORDER:
        lat = geodetic_from_ecef(pixel_view(cam, gx, gy, origin, matrix, layer_m))[0]
        along = np.radians(lat - NOMINAL_NAV["latitude"]) * EARTH_RADIUS_M / 1e3
        forward = image_direction(cam, [1.0, 0.0, 0.0])
        if abs(forward[0]) > abs(forward[1]):
            rear = along[:, :1] if forward[0] > 0 else along[:, -1:]
        else:
            rear = along[:1, :] if forward[1] > 0 else along[-1:, :]
        out[cam] = np.nan_to_num(np.clip((along - rear) / FEATHER_KM, 0.0, 1.0), nan=1.0).astype(np.float32)
    return out


def patch_task(task):
    """Pool worker: flat mosaic indices covered by one block and the frame-count-weighted mean perturbation of its
    cameras there."""
    images, counts, nav, grid, layer_m, *rest = task
    feather = bool(rest and rest[0])
    weights = feather_weights(layer_m) if feather else None
    idx, num, den, wsum = [], [], [], []
    for c, cam in enumerate(CAMERA_ORDER):
        cells = camera_cells(images[c], counts[c], cam, nav, grid, layer_m)
        if cells is None:
            continue
        (sj, si), value, n = cells
        jj, ii = np.meshgrid(np.arange(sj.start, sj.stop), np.arange(si.start, si.stop), indexing="ij")
        ok = np.isfinite(value) & (n > 0)
        if feather:
            w = camera_cells(np.where(np.isfinite(images[c]), weights[cam], np.nan), counts[c], cam, nav, grid,
                             layer_m)[1]
            ok &= np.isfinite(w)
            wsum.append((w * n)[ok])
        idx.append((jj * grid[1].size + ii)[ok])
        num.append((value * n)[ok])
        den.append(n[ok])
    if not idx:
        return empty_patch(feather)
    idx = np.concatenate(idx)
    cells, inverse = np.unique(idx, return_inverse=True)
    norm = np.bincount(inverse, np.concatenate(den))
    value = np.bincount(inverse, np.concatenate(num)) / norm
    if feather:
        return cells, value.astype(np.float32), (np.bincount(inverse, np.concatenate(wsum)) / norm).astype(np.float32)
    return cells, value.astype(np.float32)


def frame_table(R):
    """Times of the animation frames and their block (-1 = none): every block, plus one empty frame per missing block
    step inside gaps."""
    times, blocks = [R.nav["time"][0]], [0]
    for b in range(1, R.nav["time"].size):
        gap = R.nav["time"][b] - R.nav["time"][b - 1]
        missing = int(round(gap / R.block_s)) - 1
        for j in range(1, missing + 1):
            times.append(R.nav["time"][b - 1] + j * gap / (missing + 1))
            blocks.append(-1)
        times.append(R.nav["time"][b])
        blocks.append(b)
    return np.array(times), np.array(blocks)


def map_box(proj, extent):
    """Range of longitude and latitude (lon0, lat0, lon1, lat1) [deg] along the border of the map extent [km]."""
    ex = np.linspace(extent[0], extent[1], 50) * 1e3
    ey = np.linspace(extent[2], extent[3], 50) * 1e3
    bx = np.concatenate([ex, np.full(50, ex[-1]), ex[::-1], np.full(50, ex[0])])
    by = np.concatenate([np.full(50, ey[0]), ey, np.full(50, ey[-1]), ey[::-1]])
    lon, lat = proj(bx, by, inverse=True)
    return lon.min(), lat.min(), lon.max(), lat.max()


def graticule(proj4, extent, max_lines=(GRATICULE_MAX_LINES, GRATICULE_MAX_LINES)):
    """Meridians and parallels of the map, each a list of (degrees, (n, 2) array [km]), at the smallest steps that
    give at most max_lines (meridians, parallels) intervals."""
    proj = Proj(proj4)
    lon0, lat0, lon1, lat1 = map_box(proj, extent)
    dlon = plt_helper.tick_step(lon1 - lon0, GRATICULE_LON_STEPS, max_lines[0])
    dlat = plt_helper.tick_step(lat1 - lat0, GRATICULE_LAT_STEPS, max_lines[1])
    along_lon = np.linspace(lon0 - 5.0, lon1 + 5.0, 400)
    along_lat = np.linspace(max(lat0 - 2.0, -89.9), min(lat1 + 2.0, 89.9), 200)
    meridians = [(v, np.column_stack(proj(np.full(along_lat.size, v), along_lat)) / 1e3)
                 for v in np.arange(np.ceil(lon0 / dlon) * dlon, lon1 + 1e-9, dlon)]
    parallels = [(v, np.column_stack(proj(along_lon, np.full(along_lon.size, v))) / 1e3)
                 for v in np.arange(np.ceil(lat0 / dlat) * dlat, lat1 + 1e-9, dlat)]
    return meridians, parallels


def degree_label(value, hemispheres):
    """Label of a longitude or latitude, e.g. 10°W, with the letters for positive and negative values."""
    return f"{abs(value):g}°" + ("" if value == 0 else hemispheres[0] if value > 0 else hemispheres[1])


def draw_graticule(ax, R, zorder, label_lat=None, parallel_edges=None):
    """Grey meridians and parallels at zorder, labelled inside the frame at the bottom and right edge, or (if given) the
    meridians where they cross the parallel label_lat and the parallels at the first of parallel_edges they meet."""
    ax.add_collection(LineCollection([xy for _, xy in R.meridians + R.parallels], zorder=zorder, **GRATICULE_STYLE))
    x0, x1, y0, y1 = R.extent
    effects = halo(GRATICULE_LABEL_HALO, "white")
    if label_lat is not None:
        label_crossings(ax, R, [(v, v, label_lat) for v, _ in R.meridians], "EW", effects)
    for value, xy in R.meridians if label_lat is None else ():
        x = np.interp(y0, xy[:, 1], xy[:, 0], left=np.nan, right=np.nan)
        if x0 < x < x1:
            ax.annotate(degree_label(value, "EW"), (x, y0), xytext=(3, 3), ha="left", va="bottom",
                        path_effects=effects, zorder=LABEL_ZORDER, **GRATICULE_LABEL_KW)
    if parallel_edges is not None:
        label_edges(ax, R, R.parallels, "NS", parallel_edges, effects)
    for value, xy in R.parallels if parallel_edges is None else ():
        y = np.interp(x1, xy[:, 0], xy[:, 1], left=np.nan, right=np.nan)
        if y0 < y < y1 - GRATICULE_LABEL_TOP_GAP * (y1 - y0):
            ax.annotate(degree_label(value, "NS"), (x1, y), xytext=(-3, 3), ha="right", va="bottom",
                        path_effects=effects, zorder=LABEL_ZORDER, **GRATICULE_LABEL_KW)


def label_crossings(ax, R, entries, hemispheres, effects):
    """Graticule labels centred on the map points of (value, longitude, latitude) entries that lie inside the frame by
    more than GRATICULE_LABEL_MARGIN of its width and height."""
    x0, x1, y0, y1 = R.extent
    mx, my = GRATICULE_LABEL_MARGIN * (x1 - x0), GRATICULE_LABEL_MARGIN * (y1 - y0)
    for value, lon, lat in entries:
        x, y = np.array(Proj(R.proj4)(lon, lat)) / 1e3
        if x0 + mx < x < x1 - mx and y0 + my < y < y1 - my:
            ax.annotate(degree_label(value, hemispheres), (x, y), xytext=(0, 0), ha="center", va="center",
                        path_effects=effects, zorder=LABEL_ZORDER, **GRATICULE_LABEL_KW)


def edge_crossings(xy, axis, value):
    """The other coordinate of the points where the polyline xy (n, 2) crosses the line coordinate[axis] == value."""
    d = xy[:, axis] - value
    k = np.flatnonzero(d[:-1] * d[1:] < 0.0)
    return xy[k, 1 - axis] + d[k] / (d[k] - d[k + 1]) * (xy[k + 1, 1 - axis] - xy[k, 1 - axis])


def label_edges(ax, R, lines, hemispheres, edges, effects):
    """Labels of graticule lines (value, xy) inside the frame at their first crossing with the first of the edges
    ("left", "right", "bottom", "top") they meet within GRATICULE_LABEL_MARGIN of its ends."""
    x0, x1, y0, y1 = R.extent
    mx, my = GRATICULE_LABEL_MARGIN * (x1 - x0), GRATICULE_LABEL_MARGIN * (y1 - y0)
    spec = {"left": (0, x0, (y0 + my, y1 - my), (3, 3), "left"), "right": (0, x1, (y0 + my, y1 - my), (-3, 3), "right"),
            "bottom": (1, y0, (x0 + mx, x1 - mx), (3, 3), "left"), "top": (1, y1, (x0 + mx, x1 - mx), (3, -3), "left")}
    for value, xy in lines:
        for edge in edges:
            axis, at, (lo, hi), offset, ha = spec[edge]
            other = np.sort(edge_crossings(xy, axis, at))
            other = other[(other > lo) & (other < hi)]
            if other.size:
                point = (at, other[0]) if axis == 0 else (other[0], at)
                ax.annotate(degree_label(value, hemispheres), point, xytext=offset, ha=ha,
                            va="bottom" if offset[1] > 0 else "top", path_effects=effects, zorder=LABEL_ZORDER,
                            **GRATICULE_LABEL_KW)
                break


def shape_lines(shapefile_path, proj4, extent):
    """Line segments of a Natural Earth shapefile (coast, borders) inside the map, as a list of (n, 2) arrays [km] in
    the map projection."""
    proj = Proj(proj4)
    lon0, lat0, lon1, lat1 = map_box(proj, extent)
    box = (lon0 - 5.0, lat0 - 2.0, lon1 + 5.0, min(lat1 + 2.0, 90.0))
    lines = []
    for shape in shapefile.Reader(shapefile_path).iterShapes():
        if shape.bbox[2] < box[0] or shape.bbox[0] > box[2] or shape.bbox[3] < box[1] or shape.bbox[1] > box[3]:
            continue
        pts = np.asarray(shape.points)
        for part in np.split(pts, shape.parts[1:]):
            x, y = proj(part[:, 0], part[:, 1])
            xy = np.column_stack([x, y]) / 1e3
            inside = ((xy[:, 0] > extent[0]) & (xy[:, 0] < extent[1]) & (xy[:, 1] > extent[2]) & (xy[:, 1] < extent[3]))
            if inside.any():
                lines.append(xy)
    return lines


def track_settings(flight, track, frame=None, layer_m=LAYER_HEIGHT_M, block_s=BLOCK_S):
    """animation_settings without camera data: blocks every block_s over the dark part of the navigation `track`
    (a sample per TRACK_STEP_S, keys of TRACK_KEYS and `valid`), turn blocks by the roll test, no images."""
    centres = np.arange(track["time"][0] + 0.5 * block_s, track["time"][-1], block_s)
    navs = [n for n in (navigation_at(track, c) for c in centres) if centre_usable(n)]
    if not navs:
        raise ValueError("no block of the track is dark and above ALTITUDE_MIN_M")
    nav = {k: np.array([n[k] for n in navs]) for k in ("time", "sun") + ATTITUDE_KEYS}
    turn = np.array([not centre_selected(n) for n in navs])
    R = SimpleNamespace(flight=flight, layer_m=layer_m, block_s=block_s, path=None, measured=False, nav=nav,
                        track=track, turn=turn, frames=np.zeros((len(navs), 3), dtype=int))
    return frame_settings(R, frame)


def animation_settings(path, frame=None):
    """Reduced data, frame table, map frame, mosaic grid, coastlines and track in map coordinates for the animation."""
    return frame_settings(load_reduced(path), frame)


def frame_settings(R, frame=None):
    """Frame table, map frame (`frame` = proj4 and extent [km], else the flight's map), mosaic grid, coastlines and
    track in map coordinates added to the settings R."""
    R.proj4, R.extent = frame or map_frame(R.flight, R.track)
    gx, gy = mosaic_axes(R.extent)
    R.grid = (R.proj4, gx, gy)
    R.frame_time, R.frame_block = frame_table(R)
    R.coast = shape_lines(COAST_FILE, R.proj4, R.extent)
    R.borders = shape_lines(BORDER_FILE, R.proj4, R.extent)
    R.meridians, R.parallels = graticule(R.proj4, R.extent)
    tx, ty = Proj(R.proj4)(R.track["longitude"], R.track["latitude"])
    R.track_xy = np.column_stack([tx, ty]) / 1e3
    return R


def block_patches(R, last_block, feather=False):
    """Mosaic patches of blocks 0..last_block, computed in parallel, with feather weights when feather; turn blocks get
    none."""
    level = [b for b in range(last_block + 1) if not R.turn[b]]
    tasks = [(R.image[b], R.count[b], block_nav(R, b), R.grid, R.layer_m, feather) for b in level]
    with multiprocessing.Pool(NPROC) as pool:
        patches = dict(zip(level, pool.map(patch_task, tasks, chunksize=4)))
    return [patches.get(b, empty_patch(feather)) for b in range(last_block + 1)]


def paint(mosaic, patches, blocks, stamp=None, times=None):
    """Paint the patches of the given blocks onto the flat mosaic in time order (the latest wins, feather weights blend
    with what lies under); with stamp, note the block time (times) of every painted cell in it."""
    for b in blocks:
        cells, values, *weights = patches[b]
        if weights:
            under = mosaic[cells]
            values = np.where(np.isfinite(under), weights[0] * values + (1.0 - weights[0]) * under, values)
        mosaic[cells] = values
        if stamp is not None:
            stamp[cells] = times[b]


def fade(stamp, t):
    """Opacity of mosaic cells painted at times stamp, seen at time t: 1 up to FADE_START_S of age, falling linearly
    to 0 at FADE_END_S; 0 for cells never painted."""
    with np.errstate(invalid="ignore"):
        alpha = np.clip((FADE_END_S - (t - stamp)) / (FADE_END_S - FADE_START_S), 0.0, 1.0)
    return np.where(np.isfinite(stamp), alpha, 0.0)


def image_cmap(cmap=IMAGE_CMAP):
    """Colormap (a colormap or its matplotlib name) of the camera images and the mosaic, NO_DATA_COLOR for invalid
    pixels."""
    return plt.get_cmap(cmap).with_extremes(bad=NO_DATA_COLOR)


def image_direction(cam, vector):
    """Unit direction (column, row) in which a body-frame vector points in the image of camera `cam`, at the image
    centre."""
    ray = pixel_directions(cam, (CAMERA_NX - 1) / 2.0, (CAMERA_NY - 1) / 2.0)
    x0, y0 = pixel_coordinates(cam, ray)
    x1, y1 = pixel_coordinates(cam, ray + ARROW_STEP * np.asarray(vector))
    d = np.array([x1 - x0, y1 - y0], dtype=float)
    return d / np.linalg.norm(d)


def label_row(ax, text):
    """Image row (data y) of the vertical centre of the inset label `text` of axes ax; needs a completed layout."""
    box = next(t for t in ax.texts if t.get_text() == text).get_window_extent()
    return float(ax.transData.inverted().transform((box.x0, 0.5 * (box.y0 + box.y1)))[1])


def geometry_arrows(ax, cam, nav, row, transform=None):
    """Two labelled arrows in the lower left of a camera image at the block attitude: forward and zenith (zenith camera:
    port), turned by the display transform if given; the label of the lower arrow is centred on image row `row`."""
    zenith = body_from_ned(nav["roll"], nav["pitch"], nav["trueheading"]) @ np.array([0.0, 0.0, -1.0])
    vectors = {"fwd": np.array([1.0, 0.0, 0.0]), "zenith": zenith, "port": np.array([0.0, -1.0, 0.0])}
    turn = np.eye(2) if transform is None else np.asarray(transform)
    dirs = {name: turn @ image_direction(cam, vectors[name]) for name in ("fwd", ARROW_TARGETS[cam])}
    tips = np.array(list(dirs.values())) * ARROW_LENGTH_PX
    lower = np.array(list(dirs.values()))[np.argmax(tips[:, 1])]
    anchor = np.array([ARROW_MARGIN_PX - min(tips[:, 0].min(), 0.0), row - (ARROW_LENGTH_PX + ARROW_TEXT_PX) * lower[1]])
    for name, d in dirs.items():
        tip = anchor + ARROW_LENGTH_PX * d
        arrow = ax.annotate("", xy=tip, xytext=anchor, arrowprops={"arrowstyle": "-|>", "color": ARROW_STYLE["color"],
                                                                     "lw": ARROW_STYLE["lw"], "shrinkA": 0, "shrinkB": 0})
        arrow.arrow_patch.set_path_effects(halo(ARROW_STYLE["halo_lw"], ARROW_STYLE["halo"]))
        ax.text(*(tip + ARROW_TEXT_PX * d), name, ha="center", va="center", fontsize=ARROW_FONTSIZE, bbox=ARROW_BOX,
                zorder=LABEL_ZORDER)


def gap_reason(R, t):
    """Why there is no valid block at time t, from the flight track."""
    if np.min(np.abs(R.track["time"] - t)) > NAV_MAX_GAP_S:
        return "no camera data"
    nav = navigation_at(R.track, t)
    if nav is None:
        return "no position or attitude"
    if nav["altitude"] <= ALTITUDE_MIN_M:
        return f"altitude {nav['altitude'] / 1e3:.1f} km"
    if nav["sun"] >= SUN_ELEVATION_MAX_DEG:
        return f"Sun at {nav['sun']:.0f}°"
    if abs(nav["roll"]) >= ROLL_LIMIT_DEG:
        return f"roll {nav['roll']:+.0f}° (turn)"
    exposure = R.track["exposure_time"][np.argmin(np.abs(R.track["time"] - t))]
    if not np.isclose(exposure, EXPOSURE_S):
        return f"exposure {exposure:.1f} s"
    return "no valid camera frames"


def mean_label(R):
    """Text of the label that names the averaging time of the camera images."""
    return f"{R.block_s:g} s mean"


def block_label(R, b):
    """Text of the lower-right label of panel a for block b (-1 = none): the averaging time, for a turn block also the
    roll at its centre."""
    if b >= 0 and R.turn[b]:
        return f"{mean_label(R)}, turn, roll {R.nav['roll'][b]:+.0f}°"
    return mean_label(R)


def moon_pixel(cam, nav):
    """Image position (x column, y row) of the Moon in camera `cam` at the position and attitude nav; None when the
    Moon is behind the camera, beyond the lens model or below the Earth's limb."""
    origin = ecef_from_geodetic(nav["latitude"], nav["longitude"], nav["altitude"])
    d = moon_direction(nav["time"], nav["latitude"], nav["longitude"], nav["altitude"])
    if not visible(origin, d):
        return None
    x, y = pixel_coordinates(cam, body_from_ecef(nav) @ d)
    return (float(x), float(y)) if np.isfinite(x) and np.isfinite(y) else None


def label_size(text):
    """Width and height [image pixels] of the box of a mask label `text` in a camera panel."""
    ext = TextPath((0.0, 0.0), text, size=MASK_LABEL_FONTSIZE).get_extents()
    scale = FIG_DPI / 72.0 / PANEL_PX_PER_IMAGE_PX
    return ext.width * scale + 2.0 * MASK_LABEL_PAD_PX, MASK_LABEL_FONTSIZE * scale + 2.0 * MASK_LABEL_PAD_PX


def mask_labels(reason, moon=None):
    """Labels (x, y, text) of the masked regions of a co-add that hold their box, at the interior point nearest their
    centroid; an over-exposed region within MOON_NEAR_PX of moon (x, y) is MOON_LABEL, placed nearest the Moon."""
    gx, gy = np.meshgrid(np.arange(reason.shape[1], dtype=float), np.arange(reason.shape[0], dtype=float))
    free = ~kept_out(gx, gy, MASK_LABEL_KEEP_OUT, reason.shape)
    out = []
    for code, text in REASON_LABELS.items():
        regions, n = label(reason == code, structure=np.ones((3, 3)))
        for r in range(1, n + 1):
            region = regions == r
            target = (gx[region].mean(), gy[region].mean())
            name = text
            if code == OVEREXPOSED and moon is not None and np.min(np.hypot(gx[region] - moon[0],
                                                                             gy[region] - moon[1])) <= MOON_NEAR_PX:
                name, target = MOON_LABEL, moon
            w, h = label_size(name)
            box = np.ones((int(np.ceil(h)) + 2 * MASK_LABEL_MARGIN_PX, int(np.ceil(w)) + 2 * MASK_LABEL_MARGIN_PX),
                          dtype=bool)
            if region.sum() < box.size:
                continue
            inner = binary_erosion(region & free, structure=box)
            if not inner.any():
                continue
            k = np.argmin(np.hypot(gx[inner] - target[0], gy[inner] - target[1]))
            out.append((float(gx[inner][k]), float(gy[inner][k]), name))
    return out


def kept_out(x, y, boxes, shape=(CAMERA_NY, CAMERA_NX)):
    """Whether image positions (x column, y row) of an image of the given shape lie in one of the boxes (x0, x1, y0, y1)
    given as image fractions."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    out = np.zeros(np.broadcast(x, y).shape, dtype=bool)
    for x0, x1, y0, y1 in boxes:
        out |= (x >= x0 * shape[1]) & (x < x1 * shape[1]) & (y >= y0 * shape[0]) & (y < y1 * shape[0])
    return out


@functools.lru_cache(maxsize=None)
def display_transform(cam):
    """Signed permutation (2 x 2) of image offsets (column, row) that shows camera `cam` as seen from above the layer:
    the aircraft's forward axis up and its starboard side right (image directions at level attitude, image centre)."""
    forward, starboard = image_direction(cam, (1.0, 0.0, 0.0)), image_direction(cam, (0.0, 1.0, 0.0))
    return max(SIGNED_PERMUTATIONS, key=lambda m: (starboard @ np.asarray(m).T)[0] - (forward @ np.asarray(m).T)[1])


def oriented_shape(transform, shape=(CAMERA_NY, CAMERA_NX)):
    """Shape of an image of the given shape after the display transform."""
    return tuple(shape) if transform[0][1] == 0 else tuple(shape)[::-1]


def orient_image(image, transform):
    """Stored image (ny, nx) after the display transform (90 deg turns and mirror images only)."""
    if transform[0][1] == 0:
        return image[::transform[1][1], ::transform[0][0]]
    return image.T[::transform[1][0], ::transform[0][1]]


def orient_point(point, transform, shape=(CAMERA_NY, CAMERA_NX)):
    """Image position (x, y) of a stored image of the given shape after the display transform; None stays None."""
    if point is None:
        return None
    ny, nx = oriented_shape(transform, shape)
    d = np.asarray(transform) @ np.array([point[0] - (shape[1] - 1) / 2.0, point[1] - (shape[0] - 1) / 2.0])
    return float(d[0] + (nx - 1) / 2.0), float(d[1] + (ny - 1) / 2.0)


def layer_offsets(cam, nav, layer_m, transform, x, y):
    """Distance [km] across (starboard positive) and along (forward positive) the track, on the layer from the point
    above the aircraft (local tangent plane; NaN off the layer), of displayed pixels (x, y) of camera `cam`."""
    turn = np.asarray(transform, dtype=float)
    ny, nx = oriented_shape(transform)
    origin = ecef_from_geodetic(nav["latitude"], nav["longitude"], nav["altitude"])
    above = ecef_from_geodetic(nav["latitude"], nav["longitude"], layer_m)
    sx, sy = turn.T @ np.stack([np.asarray(x, dtype=float) - (nx - 1) / 2.0,
                                np.asarray(y, dtype=float) - (ny - 1) / 2.0])
    points = pixel_view(cam, sx + (CAMERA_NX - 1) / 2.0, sy + (CAMERA_NY - 1) / 2.0, origin, body_from_ecef(nav),
                        layer_m)
    north, east = ((points - above) @ ned_from_ecef(nav["latitude"], nav["longitude"]).T)[:, :2].T
    h = np.radians(nav["trueheading"])
    return (east * np.cos(h) - north * np.sin(h)) / 1e3, (east * np.sin(h) + north * np.cos(h)) / 1e3


@functools.lru_cache(maxsize=None)
def track_line(cam):
    """Displayed column of camera `cam` for the along-track axis (the centre column if the camera sees the point above
    the aircraft, else its edge nearer to it) and the displayed row of the line y = 0 there, at level attitude."""
    turn = display_transform(cam)
    ny, nx = oriented_shape(turn)
    across = layer_offsets(cam, NOMINAL_NAV, LAYER_HEIGHT_M, turn, np.arange(nx), np.full(nx, (ny - 1) / 2.0))[0]
    finite = across[np.isfinite(across)]
    column = ((nx - 1) / 2.0 if finite.min() < 0.0 < finite.max()
              else 0.0 if abs(across[0]) < abs(across[-1]) else nx - 1.0)
    rows = np.arange(ny, dtype=float)
    along = layer_offsets(cam, NOMINAL_NAV, LAYER_HEIGHT_M, turn, np.full(ny, column), rows)[1]
    return column, float(crossings(rows, along, 0.0)[0])


def crossings(pix, coord, value):
    """Pixel positions where a coordinate profile crosses value (linear between neighbouring finite samples)."""
    d = coord - value
    k = np.flatnonzero(np.isfinite(d[:-1]) & np.isfinite(d[1:]) & ((d[:-1] < 0.0) != (d[1:] < 0.0)))
    return pix[k] + d[k] / (d[k] - d[k + 1]) * (pix[k + 1] - pix[k])


def tick_values(pix, coord):
    """Pixel positions and values of the major ticks and positions of the minor ticks where a coordinate profile [km]
    crosses round values; no tick within KM_TICK_GAP_PX of one kept before it."""
    finite = coord[np.isfinite(coord)]
    if finite.size < 2:
        return [], [], []
    major, minor = next(((a, b) for a, b in KM_TICK_STEPS if np.ptp(finite) / a <= KM_TICK_MAX_INTERVALS),
                        KM_TICK_STEPS[-1])
    candidates = []
    for value in np.arange(np.ceil(finite.min() / minor) * minor, finite.max() + 1e-9, minor):
        is_major = abs(value / major - round(value / major)) < 1e-6
        candidates += [(float(p), float(value), is_major) for p in crossings(pix, coord, value)]
    kept = []
    for c in sorted(candidates, key=lambda c: (not c[2], abs(c[1]))):
        if all(abs(c[0] - k[0]) >= KM_TICK_GAP_PX for k in kept):
            kept.append(c)
    majors = sorted((p, v) for p, v, m in kept if m)
    return [p for p, _ in majors], [v for _, v in majors], sorted(p for p, _, m in kept if not m)


def km_text(value):
    """Tick label of a distance [km] with a typographic minus."""
    return f"{value + 0.0:g}".replace("-", "\N{MINUS SIGN}")


def distance_ticks(axes, nav, layer_m, transforms, shown):
    """Black inward distance ticks of the oriented camera row: along track on the vertical edges of all panels (labelled
    left of panel a), across track on the bottom and top edges of the panels with an image (labelled inside)."""
    lines = [track_line(cam) for cam in CAMERA_ORDER]
    ny_a = oriented_shape(transforms[0])[0]
    rows = np.arange(ny_a, dtype=float)
    along = layer_offsets(CAMERA_ORDER[0], nav, layer_m, transforms[0], np.full(ny_a, lines[0][0]), rows)[1]
    y_major, y_values, y_minor = tick_values(rows, along)
    for k, (ax, cam, turn, (_, zero), image) in enumerate(zip(axes, CAMERA_ORDER, transforms, lines, shown)):
        ny, nx = oriented_shape(turn)
        limits = ax.get_xlim(), ax.get_ylim()
        across = layer_offsets(cam, nav, layer_m, turn, np.arange(nx), np.full(nx, zero))[0]
        x_major, x_values, x_minor = tick_values(np.arange(nx, dtype=float), across) if image else ([], [], [])
        ax.set_xticks(x_major, [km_text(v) for v in x_values])
        ax.set_xticks(x_minor, minor=True)
        shift = zero - lines[0][1]
        inside = [(p + shift, v) for p, v in zip(y_major, y_values) if -0.5 <= p + shift <= ny - 0.5]
        ax.set_yticks([p for p, _ in inside], [km_text(v) for _, v in inside])
        ax.set_yticks([p + shift for p in y_minor if -0.5 <= p + shift <= ny - 0.5], minor=True)
        ax.set_xlim(limits[0])
        ax.set_ylim(limits[1])
        ax.tick_params(which="both", direction="in", color="black", top=True, bottom=True, left=True, right=True,
                       labeltop=False, labelright=False, labelleft=k == 0, labelbottom=True)
        ax.tick_params(axis="x", labelsize=KM_LABEL_FONTSIZE,
                       pad=-(KM_LABEL_FONTSIZE + plt.rcParams["xtick.major.size"] + KM_LABEL_PAD_PT))
    axes[0].set_ylabel(ALONG_LABEL)


def text_box(text, renderer):
    """Display extent of a text with its box, if it has one."""
    patch = text.get_bbox_patch()
    return (patch or text).get_window_extent(renderer)


def thin_distance_labels(ax):
    """Blank the across-track labels of a drawn camera axes that overlap a label placed in axes fractions or one nearer
    to zero, name the unit at the rightmost label that has room for it, and outline the labels in white."""
    renderer = ax.figure.canvas.get_renderer()
    gap = KM_LABEL_GAP_PT * ax.figure.dpi / 72.0
    fixed = [text_box(t, renderer).padded(gap) for t in ax.texts
             if getattr(t, "xycoords", None) == "axes fraction" or t.get_transform() == ax.transAxes]
    positions, labels = ax.get_xticks(), ax.get_xticklabels()
    texts = [t.get_text() for t in labels]
    kept = []
    for k in sorted(range(len(texts)), key=lambda k: abs(float(texts[k].replace("\N{MINUS SIGN}", "-")))):
        box = labels[k].get_window_extent(renderer).padded(gap)
        if not any(box.overlaps(f) for f in fixed + [labels[j].get_window_extent(renderer) for j in kept]):
            kept.append(k)
    for k in sorted(kept, key=lambda k: -positions[k]):
        labels[k].set_text(f"{texts[k]} km")
        box = labels[k].get_window_extent(renderer).padded(gap)
        if not any(box.overlaps(f) for f in fixed + [labels[j].get_window_extent(renderer) for j in kept if j != k]):
            texts[k] = labels[k].get_text()
            break
        labels[k].set_text(texts[k])
    ax.set_xticks(positions, [texts[k] if k in kept else "" for k in range(len(texts))])
    for t in ax.get_xticklabels():
        t.set_path_effects(halo(KM_LABEL_HALO, "white"))


def place_camera_row(fig, axes, transforms):
    """Put the oriented camera axes at one pixel scale between the left and right edge of the map axes, aligned on
    their lines y = 0, the lowest edge on the bottom of the row's cell, panel a's y label in line with the map's."""
    holder = next(a for a in fig.axes if a.get_label() == ROW_HOLDER)
    ax_map = next(a for a in fig.axes if a.get_label() == MAP_LABEL)
    width, height = fig.get_size_inches()
    frame, cell = ax_map.get_position(), holder.get_position()
    shapes = [oriented_shape(t) for t in transforms]
    zeros = [track_line(cam)[1] for cam in CAMERA_ORDER]
    gap = ROW_GAP_IN / width
    scale = (frame.width - (len(axes) - 1) * gap) / sum(nx for _, nx in shapes)
    scale_y = scale * width / height
    base = cell.y0 + max(ny - 0.5 - z for (ny, _), z in zip(shapes, zeros)) * scale_y
    x = frame.x0
    for ax, (ny, nx), z in zip(axes, shapes, zeros):
        ax.set_position([x, base - (ny - 0.5 - z) * scale_y, nx * scale, ny * scale_y])
        x += nx * scale + gap
    renderer = fig.canvas.get_renderer()
    target = ax_map.yaxis.label.get_window_extent(renderer)
    box = axes[0].get_window_extent(renderer)
    axes[0].yaxis.set_label_coords(0.0, 0.5)
    label = axes[0].yaxis.label.get_window_extent(renderer)
    axes[0].yaxis.set_label_coords((target.x0 + target.x1 - label.x0 - label.x1) / (2.0 * box.width), 0.5)


def camera_figure(oriented=False):
    """Figure of the camera layout: the colourbar axes on top, the three camera axes (lettered a to c; oriented: placed
    by place_camera_row at the end) and the map axes (d) below them."""
    size, ratios = (ORIENTED_FIG_SIZE_IN, ORIENTED_HEIGHT_RATIOS) if oriented else (FIG_SIZE_IN, HEIGHT_RATIOS)
    fig = plt.figure(figsize=plt_helper.macro_block_figsize(*size, FIG_DPI), layout="constrained")
    fig.get_layout_engine().set(**LAYOUT_PADS)
    gs = fig.add_gridspec(3, 3, height_ratios=ratios)
    cax = fig.add_subplot(gs[0, :].subgridspec(1, 3, width_ratios=CBAR_COLUMNS)[0, 1])
    if oriented:
        holder = fig.add_subplot(gs[1, :], label=ROW_HOLDER)
        holder.axis("off")
        axes = [fig.add_axes((0.0, 0.0, 0.1, 0.1), label=cam) for cam in CAMERA_ORDER]
        for ax in axes:
            ax.set_in_layout(False)
    else:
        axes = [fig.add_subplot(gs[1, c]) for c in range(3)]
    ax_map = fig.add_subplot(gs[2, :], label=MAP_LABEL if oriented else "")
    for ax, letter in zip(axes + [ax_map], "abcd"):
        plt_helper.add_panel_label(ax, letter)
    return fig, cax, axes, ax_map


def camera_panel(ax, image, cam, cmap, vlim, note=None, corner=None, labels=None, reason=None, suffix=""):
    """Image of camera `cam` within +-vlim with its label (plus suffix) and the optional middle note, lower-right corner
    label, small labels (x, y, text) and lines between masked regions of different reasons; returns the image."""
    im = ax.imshow(image, cmap=cmap, vmin=-vlim, vmax=vlim, interpolation="nearest", origin="upper", aspect="auto")
    if reason is not None and np.isin(tuple(REASON_LABELS), reason).sum() > 1:
        limits = ax.get_xlim(), ax.get_ylim()
        ax.contour(np.ma.masked_where(~np.isin(reason, tuple(REASON_LABELS)), reason.astype(float)),
                   levels=np.arange(min(REASON_LABELS), max(REASON_LABELS)) + 0.5, zorder=LABEL_ZORDER - 1,
                   **MASK_BOUNDARY_STYLE)
        ax.set_xlim(limits[0])
        ax.set_ylim(limits[1])
    for x, y, text in labels or ():
        ax.text(x, y, text, ha="center", va="center", fontsize=MASK_LABEL_FONTSIZE, bbox=MASK_LABEL_BOX,
                zorder=LABEL_ZORDER)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.minorticks_off()
    add_inset_label(ax, f"{cam} camera{suffix}", zorder=LABEL_ZORDER)
    if corner is not None:
        add_inset_label(ax, corner, zorder=LABEL_ZORDER, anchor=(1.0, 0.0))
    if note is not None:
        ax.text(0.5, 0.5, note, transform=ax.transAxes, ha="center", va="center", bbox=plt_helper.LABEL_BOX_ROUND,
                zorder=LABEL_ZORDER)
    return im


def finish_camera_figure(fig, cax, axes, im, navs, corner, cbar_label, path, transforms=None):
    """Top colourbar of the mappable im, the placed camera row with thinned across-track labels (with transforms), the
    geometry arrows of the cameras whose navigation in navs is not None, then save and close the figure."""
    fig.colorbar(im, cax=cax, orientation="horizontal", extend="both", label=cbar_label)
    cax.xaxis.set_ticks_position("top")
    cax.xaxis.set_label_position("top")
    fig.draw_without_rendering()
    if transforms is not None:
        fig.draw_without_rendering()
        fig.set_layout_engine("none")
        place_camera_row(fig, axes, transforms)
        fig.draw_without_rendering()
        for ax in axes:
            thin_distance_labels(ax)
    row = label_row(axes[0], corner)
    rows = [row] * len(axes)
    if transforms is not None:
        rows = [oriented_shape(t)[0] - (oriented_shape(transforms[0])[0] - row) for t in transforms]
    for ax, cam, nav, r, turn in zip(axes, CAMERA_ORDER, navs, rows, transforms or [None] * len(axes)):
        if nav is not None:
            geometry_arrows(ax, cam, nav, r, turn)
    fig.savefig(path, dpi=FIG_DPI)
    plt.close(fig)


def heading_on_map(R, t):
    """Direction of flight on the map at time t [deg, counter-clockwise from +x]: the track chord over
    +-plt_helper.TRACK_HEADING_WINDOW_S."""
    x0, y0 = aircraft_position(R, t - plt_helper.TRACK_HEADING_WINDOW_S)
    x1, y1 = aircraft_position(R, t + plt_helper.TRACK_HEADING_WINDOW_S)
    return float(np.degrees(np.arctan2(y1 - y0, x1 - x0)))


def aircraft_position(R, t):
    """Map position [km] of the aircraft at time t, interpolated between the track samples that have a position."""
    ok = np.isfinite(R.track_xy).all(axis=1)
    return tuple(float(np.interp(t, R.track["time"][ok], R.track_xy[ok, i])) for i in (0, 1))


def draw_line(ax, xy, style, **kw):
    """Line in the given style with its halo."""
    ax.plot(xy[:, 0], xy[:, 1], color=style["color"], lw=style["lw"], ls=style.get("ls", "-"),
            path_effects=halo(style["halo_lw"], style["halo"]), **kw)


def draw_footprints(ax, R, b):
    """Layer footprints of the three cameras of block b: the image border dashed, the outline of the valid part solid."""
    nav = block_nav(R, b)
    for c, cam in enumerate(CAMERA_ORDER):
        fx, fy = footprint(cam, nav, R.proj4, R.layer_m)
        draw_line(ax, np.column_stack([fx, fy]), FIELD_STYLE, zorder=TRACK_ZORDER)
        if R.frames[b, c] == 0:
            continue
        cells = camera_cells(R.image[b, c], R.count[b, c], cam, nav, R.grid, R.layer_m)
        if cells is None or min(cells[1].shape) < 2 or not np.isfinite(cells[1]).any():
            continue
        (sj, si), value, _ = cells
        cs = ax.contour(R.grid[1][si], R.grid[2][sj], np.isfinite(value).astype(float), levels=[0.5],
                        colors=CAMERA_STYLE["color"], linewidths=CAMERA_STYLE["lw"], zorder=TRACK_ZORDER)
        cs.set_path_effects(halo(CAMERA_STYLE["halo_lw"], CAMERA_STYLE["halo"]))


def draw_coast(ax, R, coast_style=COAST_STYLE, border_style=BORDER_STYLE):
    """National borders and coastlines of R (map coordinates [km]) in the given styles (halo only if a style has one)."""
    for lines, style in ((R.borders, border_style), (R.coast, coast_style)):
        effects = halo(style["halo_lw"], style["halo"]) if "halo" in style else None
        ax.add_collection(LineCollection(lines, colors=style["color"], linewidths=style["lw"],
                                         linestyles=style.get("ls", "-"), path_effects=effects, zorder=3.0))


def map_overlays(ax, R, n, label, graticule_zorder=GRATICULE_ZORDER):
    """Everything on the map of frame n but its field: borders and coast, the footprints of the frame's block, the
    track and the aircraft, limits, grid and axis labels, `label` at the top left and the UTC time at the top centre."""
    draw_coast(ax, R)
    t, b = R.frame_time[n], R.frame_block[n]
    k = int(np.searchsorted(R.track["time"], t, side="right"))
    shown = R.track_xy[:k]
    if b >= 0 and not R.turn[b]:
        draw_footprints(ax, R, b)
    if np.isfinite(shown).all(axis=1).sum() > 1:
        draw_line(ax, shown, OH_TRACK_STYLE, zorder=TRACK_ZORDER)
        plt_helper.draw_aircraft(ax, *aircraft_position(R, t), AIRCRAFT_FONTSIZE_MAP, color=OH_TRACK_STYLE["color"],
                                 rotation=heading_on_map(R, t), zorder=AIRCRAFT_ZORDER,
                                 path_effects=halo(ICON_HALO_LW, OH_TRACK_STYLE["halo"]))
    ax.set_xlim(R.extent[0], R.extent[1])
    ax.set_ylim(R.extent[2], R.extent[3])
    ax.set_aspect("equal")
    ax.set_facecolor(NO_DATA_COLOR)
    ax.grid(False)
    draw_graticule(ax, R, graticule_zorder)
    ax.set_xlabel("x / km")
    ax.set_ylabel("y / km")
    add_inset_label(ax, label, zorder=LABEL_ZORDER)
    add_inset_label(ax, f"{datetime.fromtimestamp(t, timezone.utc):%Y-%m-%d  %H:%M:%S} UTC", zorder=LABEL_ZORDER,
                    anchor=(0.5, 1.0))


def draw_map(ax, R, n, mosaic, stamp, cmap):
    """Swath mosaic of frame n, older parts fading out by their times in stamp, under the map overlays; returns the
    image."""
    gx, gy = R.grid[1], R.grid[2]
    h = MOSAIC_DX_KM / 2.0
    alpha = np.where(np.isfinite(mosaic), fade(stamp, R.frame_time[n]), 0.0).reshape(gy.size, gx.size)
    im = ax.imshow(mosaic.reshape(gy.size, gx.size), cmap=cmap, vmin=-ANOMALY_LIM_PCT, vmax=ANOMALY_LIM_PCT,
                   alpha=alpha, origin="lower", extent=(gx[0] - h, gx[-1] + h, gy[0] - h, gy[-1] + h),
                   interpolation="nearest")
    map_overlays(ax, R, n, f"{R.flight}  |  OH layer {R.layer_m / 1e3:g} km")
    return im


def render_frame(R, n, mosaic, stamp, path):
    """Render and save animation frame n: the co-added images of the left, zenith and right camera as seen from above
    the layer (display_transform) above the swath mosaic."""
    b = R.frame_block[n]
    reason = gap_reason(R, R.frame_time[n]) if b < 0 else "too few valid frames"
    corner = block_label(R, b)
    cmap = image_cmap()
    fig, cax, axes, ax_map = camera_figure(oriented=True)
    navs, transforms = [], []
    for c, (ax, cam) in enumerate(zip(axes, CAMERA_ORDER)):
        turn = display_transform(cam)
        shown = b >= 0 and R.frames[b, c] > 0
        image = R.image[b, c] if b >= 0 else np.full((CAMERA_NY, CAMERA_NX), np.nan)
        nav = block_nav(R, b) if shown else None
        why = orient_image(R.reason[b, c], turn) if shown and R.reason is not None else None
        labels = None if why is None else mask_labels(why, orient_point(moon_pixel(cam, nav), turn))
        camera_panel(ax, orient_image(image, turn), cam, cmap, ANOMALY_LIM_PCT,
                     None if shown else f"no valid block\n{reason}", corner if c == 0 else None, labels, why,
                     ", low gain" if shown and R.gain[b, c] == LOW else "")
        navs.append(nav)
        transforms.append(turn)
    if b >= 0 and not R.turn[b]:
        distance_ticks(axes, block_nav(R, b), R.layer_m, transforms, [nav is not None for nav in navs])
    im = draw_map(ax_map, R, n, mosaic, stamp, cmap)
    finish_camera_figure(fig, cax, axes, im, navs, corner, CBAR_LABEL, path, transforms)


def blocks_until(R, t):
    """Indices of the blocks with centre time at or before t."""
    return np.flatnonzero(R.nav["time"] <= t + 1e-6)


def loop_order(times, t):
    """Blocks to paint for the looped map at time t, in order: each completed LOOP_S bin not yet faded out replays its
    blocks cyclically from the loop phase (later ones first), bins in time order, then the running bin up to t."""
    bins = np.floor(times / LOOP_S).astype(int)
    running = int(np.floor(t / LOOP_S))
    phase = t - running * LOOP_S
    order = []
    for k in np.unique(bins[(bins < running) & (loop_ends(times) > t - FADE_END_S)]):
        idx = np.flatnonzero(bins == k)
        late = times[idx] - k * LOOP_S > phase
        order.extend(idx[late])
        order.extend(idx[~late])
    order.extend(np.flatnonzero((bins == running) & (times <= t + 1e-6)))
    return order


def loop_ends(times):
    """End of the LOOP_S bin of UTC that each time lies in."""
    return (np.floor(times / LOOP_S) + 1.0) * LOOP_S


def render_frames(R, patches, frames, paths, map_mode=MAP_MODES[0]):
    """Render the given frames in increasing order; map mode "fade": blocks painted as time advances, each fading by its
    own age; "loops": every frame repaints loop_order, a loop fading by the age of its bin's end."""
    mosaic = np.full(R.grid[1].size * R.grid[2].size, np.nan, dtype=np.float32)
    stamp = np.full(mosaic.size, np.nan)
    done = 0
    for n, path in zip(frames, paths):
        if map_mode == "loops":
            mosaic[:] = np.nan
            paint(mosaic, patches, loop_order(R.nav["time"], R.frame_time[n]), stamp, loop_ends(R.nav["time"]))
        else:
            blocks = blocks_until(R, R.frame_time[n])
            paint(mosaic, patches, blocks[done:], stamp, R.nav["time"])
            done = blocks.size
        render_frame(R, n, mosaic, stamp, path)
        print(f"[ok] frame {n}", flush=True)


def output_dir(flight, layer_m, block_s, map_mode=MAP_MODES[0]):
    """Animation folder of a flight, also the name of its mp4 (with a suffix for a non-default layer height, block length
    and map mode)."""
    suffix = (("" if layer_m == LAYER_HEIGHT_M else f"_z{layer_m / 1e3:g}km")
              + ("" if block_s == BLOCK_S else f"_{block_s:g}s") + ("" if map_mode == MAP_MODES[0] else f"_{map_mode}"))
    return f"{OUTBASE}/airglow_cameras{suffix}_{flight}"


def animate(path, full, hhmm=None, map_mode=MAP_MODES[0]):
    """Test frame into TEST_DIR (the frame nearest HH:MM UTC, else the middle one) or all frames and the mp4, with the
    map in the given mode."""
    R = animation_settings(path)
    outdir = output_dir(R.flight, R.layer_m, R.block_s, map_mode)
    os.makedirs(outdir, exist_ok=True)
    print(f"[i] {R.flight}: {R.nav['time'].size} blocks, {R.frame_time.size} frames, map {R.proj4}, extent "
          f"{tuple(round(v, 1) for v in R.extent)} km", flush=True)
    if not full:
        n = frame_nearest(R.frame_time, hhmm)
        patches = block_patches(R, int(blocks_until(R, R.frame_time[n]).max()), True)
        stamp = datetime.fromtimestamp(R.frame_time[n], timezone.utc).strftime("%H%M")
        os.makedirs(TEST_DIR, exist_ok=True)
        out = f"{TEST_DIR}/test_{R.flight}_{stamp}{'' if map_mode == MAP_MODES[0] else '_' + map_mode}.png"
        render_frames(R, patches, [n], [out], map_mode)
        print(f"[ok] {out}", flush=True)
        return
    plt_helper.clear_pngs(outdir)
    start = wallclock.time()
    patches = block_patches(R, R.nav["time"].size - 1, True)
    print(f"[i] {len(patches)} mosaic patches ({wallclock.time() - start:.0f} s); rendering {R.frame_time.size} "
          f"frames with {NPROC} processes", flush=True)
    render_parallel(functools.partial(render_frames, R, patches, map_mode=map_mode), outdir, R.frame_time.size)
    plt_helper.create_animation(outdir, fps=FPS)


def frame_nearest(frame_time, hhmm=None):
    """Index of the frame (unix times [s]) nearest HH:MM UTC on the day of the first frame, else the middle one."""
    if hhmm is None:
        return frame_time.size // 2
    target = plt_helper.seconds_on_day(hhmm, frame_time[0])
    return plt_helper.nearest_record(frame_time, np.arange(frame_time.size), target)


def render_parallel(render, outdir, n_frames, nproc=NPROC, contiguous=False):
    """Frames 0..n_frames-1 rendered as outdir/frame_####.png by render(frames, paths) in up to nproc forked processes
    (frames dealt round-robin, or in contiguous runs); stops unless every frame was written."""
    start = wallclock.time()
    ctx = multiprocessing.get_context("fork")
    frames = np.arange(n_frames)
    parts = ([c for c in np.array_split(frames, nproc) if c.size] if contiguous
             else [frames[w::nproc] for w in range(min(nproc, frames.size))])
    procs = [ctx.Process(target=render, args=(part, [f"{outdir}/frame_{n:04d}.png" for n in part])) for part in parts]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    failed = [w for w, p in enumerate(procs) if p.exitcode != 0]
    written = len(glob.glob(f"{outdir}/frame_*.png"))
    print(f"[i] {written} of {frames.size} frames written ({wallclock.time() - start:.0f} s); failed workers: "
          f"{failed or 'none'}", flush=True)
    if failed or written != frames.size:
        raise SystemExit("rendering incomplete, no mp4 written")


def command_options(args, flags, options):
    """Command-line options --name=value (dict) and the arguments that are neither one of the flags nor such an option
    with a name in options."""
    opts = dict(a[2:].split("=", 1) for a in args if a.startswith("--") and "=" in a)
    unknown = [a for a in args if a not in flags and (not a.startswith("--") or "=" not in a
                                                      or a[2:].split("=", 1)[0] not in options)]
    return opts, unknown


def main():
    """Reduce and animate the flight of the command line (USAGE)."""
    flight = sys.argv[1]
    args = sys.argv[2:]
    opts, unknown = command_options(args, ("notest", "force"), OPTIONS)
    map_mode = opts.get("map", MAP_MODES[0])
    if flight not in flights() or unknown or opts.get("stage", "all") not in STAGES or map_mode not in MAP_MODES:
        raise SystemExit(f"usage: {USAGE}; FLIGHT one of {', '.join(flights())}")
    stage = opts.get("stage", "all")
    layer_m = float(opts.get("layer", LAYER_HEIGHT_M / 1e3)) * 1e3
    block_s = float(opts.get("block", BLOCK_S))
    path = reduced_path(flight, layer_m, block_s)
    if stage == "reduce" or (stage == "all" and ("force" in args or not os.path.exists(path))):
        reduce_flight(flight, layer_m, block_s)
    if stage != "reduce":
        animate(path, "notest" in args, opts.get("time"), map_mode)


if __name__ == "__main__":
    main()
