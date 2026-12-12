import datetime as dt
import glob
import os
import re
import sys
from collections import namedtuple
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import h5py
import numpy as np
import xarray as xr
from pyproj import Transformer

from airglow_cameras import BASE

DATA_ROOT = f"{BASE}/data"
DAY_FORMAT = "%Y%m%d"
UNIX_EPOCH = dt.datetime(1970, 1, 1)
MAX_GRANULE_GAP_S = 60.0
BIN_KM = 2.5
TRACK_EXTEND_S = 600.0
TRACK_FIT_POINTS = 5
TRACK_CENTRE_STEP_S = 1.0
VIIRS_PLATFORMS = {"npp": "Suomi NPP", "j01": "NOAA-20", "j02": "NOAA-21", "j03": "NOAA-22", "j04": "NOAA-23"}
VIIRS_SDR_FILE = re.compile(r"SVM15_(?P<platform>[a-z0-9]+)_d(?P<day>\d{8})_t(?P<start>\d{7})_e(?P<end>\d{7})"
                            r"_b(?P<orbit>\d+)_")
VIIRS_GEO_FILE = "GMTCO_{platform}_d{day}_t{start}_e{end}_b{orbit}_*.h5"
VIIRS_SDR_GROUP = "All_Data/VIIRS-M15-SDR_All"
VIIRS_GEO_GROUP = "All_Data/VIIRS-MOD-GEO-TC_All"
VIIRS_FILL_MIN = 65528
VIIRS_GEO_FILL = -900.0
VIIRS_IET_EPOCH = dt.datetime(1958, 1, 1)
VIIRS_IET_LEAP_S = 37.0
ECEF_CRS = "EPSG:4978"
GEODETIC_CRS = "EPSG:4979"
SLSTR_PLATFORMS = {"S3A": "Sentinel-3A", "S3B": "Sentinel-3B", "S3C": "Sentinel-3C", "S3D": "Sentinel-3D"}
SLSTR_FRAME_FILE = re.compile(r"(?P<platform>S3[A-D])_SL_1_RBT____(?P<start>\d{8}T\d{6})_(?P<end>\d{8}T\d{6})_")
SLSTR_TIME_FORMAT = "%Y%m%dT%H%M%S"
SLSTR_BT = ("S8_BT_in.nc", "S8_BT_in")
SLSTR_GEO = ("geodetic_in.nc", "latitude_in", "longitude_in")
SLSTR_ZENITH = ("geometry_tn.nc", "sat_zenith_tn")
SLSTR_TIE_GEO = ("geodetic_tx.nc", "latitude_tx", "longitude_tx")
SLSTR_TIME = ("time_in.nc", "time_stamp_i")
SLSTR_EPOCH = dt.datetime(2000, 1, 1)
SLSTR_LEAP_S = 18.0
SLSTR_TRACK_ROW_STRIDE = 20
SECONDS_PER_MICROSECOND = 1e-6
Instrument = namedtuple("Instrument", ("folder", "name", "granules", "pixels", "ground_track"))


def epoch_seconds(epoch, microseconds, leap_s=0.0):
    """Seconds since 1970-01-01 UTC of times given as microseconds since epoch on a clock leap_s ahead of UTC."""
    seconds = np.asarray(microseconds, dtype=float) * SECONDS_PER_MICROSECOND
    return (epoch - UNIX_EPOCH).total_seconds() + seconds - leap_s


def viirs_granules(folder):
    """VIIRS M15 SDR granules of a folder that have their terrain-corrected geolocation file: satellite, start, end
    (whole seconds, UTC) and the (SDR, geolocation) paths."""
    granules = []
    for path in sorted(glob.glob(f"{folder}/SVM15_*.h5")):
        m = VIIRS_SDR_FILE.match(os.path.basename(path))
        if m is None:
            continue
        geo = sorted(glob.glob(f"{folder}/{VIIRS_GEO_FILE.format(**m.groupdict())}"))
        if not geo:
            print(f"[warn] {os.path.basename(path)}: no geolocation file GMTCO_*, left out", flush=True)
            continue
        start, end = (dt.datetime.strptime(m["day"] + m[k][:6], DAY_FORMAT + "%H%M%S") for k in ("start", "end"))
        granules.append({"satellite": VIIRS_PLATFORMS.get(m["platform"], m["platform"]), "start": start,
                         "end": end + dt.timedelta(days=1) if end < start else end, "files": (path, geo[0])})
    return granules


def viirs_pixels(granule):
    """Longitude, latitude [deg] and brightness temperature [K] of a VIIRS M15 granule; NaN at fill values and where
    the geolocation is missing."""
    sdr, geo = granule["files"]
    with h5py.File(sdr, "r") as f:
        g = f[VIIRS_SDR_GROUP]
        dn = g["BrightnessTemperature"][:]
        scale, offset = g["BrightnessTemperatureFactors"][:]
    with h5py.File(geo, "r") as f:
        g = f[VIIRS_GEO_GROUP]
        lat, lon = g["Latitude"][:], g["Longitude"][:]
    tb = np.where(dn >= VIIRS_FILL_MIN, np.nan, dn * scale + offset)
    tb[(lat < VIIRS_GEO_FILL) | (lon < VIIRS_GEO_FILL)] = np.nan
    return lon, lat, tb


def viirs_ground_track(granule):
    """Sub-satellite points of a VIIRS granule from the spacecraft position of every scan: time [s since 1970 UTC],
    longitude and latitude [deg]."""
    with h5py.File(granule["files"][1], "r") as f:
        g = f[VIIRS_GEO_GROUP]
        mid, pos = g["MidTime"][:], g["SCPosition"][:].astype(float)
    valid = mid > 0
    mid, pos = mid[valid], pos[valid]
    to_geodetic = Transformer.from_crs(ECEF_CRS, GEODETIC_CRS, always_xy=True)
    lon, lat, _ = to_geodetic.transform(pos[:, 0], pos[:, 1], pos[:, 2])
    return {"t": epoch_seconds(VIIRS_IET_EPOCH, mid, VIIRS_IET_LEAP_S), "lon": lon, "lat": lat}


def slstr_granules(folder):
    """Sentinel-3 SLSTR level-1 RBT frames (SAFE folders) of a folder: satellite, start, end (UTC) and the frame
    folder."""
    granules = []
    for path in sorted(glob.glob(f"{folder}/*.SEN3")):
        m = SLSTR_FRAME_FILE.match(os.path.basename(path))
        if m is None:
            continue
        start, end = (dt.datetime.strptime(m[k], SLSTR_TIME_FORMAT) for k in ("start", "end"))
        granules.append({"satellite": SLSTR_PLATFORMS.get(m["platform"], m["platform"]), "start": start, "end": end,
                         "files": path})
    return granules


def slstr_pixels(granule):
    """Longitude, latitude [deg] and S8 brightness temperature [K] of the nadir view of an SLSTR frame; NaN where the
    brightness temperature or the position is missing."""
    path = granule["files"]
    with xr.open_dataset(f"{path}/{SLSTR_BT[0]}") as ds:
        tb = ds[SLSTR_BT[1]].values.astype(float)
    with xr.open_dataset(f"{path}/{SLSTR_GEO[0]}") as ds:
        lat, lon = (ds[v].values.astype(float) for v in SLSTR_GEO[1:])
    tb[~np.isfinite(lat) | ~np.isfinite(lon)] = np.nan
    return lon, lat, tb


def slstr_ground_track(granule):
    """Points of an SLSTR frame where the nadir-view satellite zenith angle is smallest across a row (every
    SLSTR_TRACK_ROW_STRIDE-th tie-point row): time [s since 1970 UTC], longitude and latitude [deg]."""
    path = granule["files"]
    with xr.open_dataset(f"{path}/{SLSTR_ZENITH[0]}") as ds:
        zenith = ds[SLSTR_ZENITH[1]].values[::SLSTR_TRACK_ROW_STRIDE]
    with xr.open_dataset(f"{path}/{SLSTR_TIE_GEO[0]}") as ds:
        lat, lon = (ds[v].values[::SLSTR_TRACK_ROW_STRIDE] for v in SLSTR_TIE_GEO[1:])
    with xr.open_dataset(f"{path}/{SLSTR_TIME[0]}", decode_times=False) as ds:
        times = epoch_seconds(SLSTR_EPOCH, ds[SLSTR_TIME[1]].values[::SLSTR_TRACK_ROW_STRIDE], SLSTR_LEAP_S)
    rows = np.arange(zenith.shape[0])
    c = np.clip(np.nanargmin(zenith, axis=1), 1, zenith.shape[1] - 2)
    below, mid, above = zenith[rows, c - 1], zenith[rows, c], zenith[rows, c + 1]
    column = c - (above - below) / (2 * (above - 2 * mid + below))
    lon, lat = (np.array([np.interp(column[i], np.arange(zenith.shape[1]), v[i]) for i in rows]) for v in (lon, lat))
    return {"t": times, "lon": lon, "lat": lat}


def instruments():
    """Registry of the instruments by key: data folder below DATA_ROOT, display name and the readers of granules,
    pixels and ground track."""
    return {"viirs": Instrument("viirs", "VIIRS M15", viirs_granules, viirs_pixels, viirs_ground_track),
            "slstr": Instrument("slstr", "SLSTR S8", slstr_granules, slstr_pixels, slstr_ground_track)}


def data_folders(key, days):
    """Existing data folders DATA_ROOT/<instrument folder>/<yyyymmdd> of instrument key for the given dates."""
    folders = (f"{DATA_ROOT}/{instruments()[key].folder}/{day:{DAY_FORMAT}}" for day in days)
    return [f for f in folders if os.path.isdir(f)]


def group_passes(key, granules, max_gap_s=MAX_GRANULE_GAP_S):
    """Passes of instrument key: granules of one satellite in which each starts at most max_gap_s after the previous
    one ends, with satellite, start, end, middle and granules, in time order."""
    passes = []
    for g in sorted(granules, key=lambda g: (g["satellite"], g["start"])):
        last = passes[-1] if passes else None
        if last and last["satellite"] == g["satellite"] and (g["start"] - last["end"]).total_seconds() <= max_gap_s:
            last["granules"].append(g)
            last["end"] = max(last["end"], g["end"])
        else:
            passes.append({"instrument": key, "satellite": g["satellite"], "start": g["start"], "end": g["end"],
                           "granules": [g]})
    for p in passes:
        p["middle"] = p["start"] + (p["end"] - p["start"]) / 2
    return sorted(passes, key=lambda p: p["start"])


def find_passes(key, days):
    """Passes of instrument key in its data folders of the given dates."""
    reader = instruments()[key].granules
    return group_passes(key, [g for folder in data_folders(key, days) for g in reader(folder)])


def read_pixels(p):
    """Longitude, latitude [deg] and brightness temperature [K] of all pixels of pass p as flat arrays."""
    parts = [instruments()[p["instrument"]].pixels(g) for g in p["granules"]]
    return tuple(np.concatenate([part[i].ravel() for part in parts]) for i in range(3))


def bin_pixels(x, y, value, xlim, ylim, bin_km=BIN_KM):
    """Mean of the finite values at the points x, y [km] on a regular grid of bin_km from the lower limits; returns
    the edges and the field [x, y], NaN in empty bins."""
    xe = np.arange(xlim[0], xlim[1] + bin_km, bin_km)
    ye = np.arange(ylim[0], ylim[1] + bin_km, bin_km)
    ok = np.isfinite(value)
    total, _, _ = np.histogram2d(x[ok], y[ok], bins=[xe, ye], weights=value[ok])
    count, _, _ = np.histogram2d(x[ok], y[ok], bins=[xe, ye])
    with np.errstate(invalid="ignore", divide="ignore"):
        return xe, ye, np.where(count > 0, total / count, np.nan)


def bin_pass(p, project, xlim, ylim, bin_km=BIN_KM):
    """Brightness temperature of pass p binned onto the map grid (bin_pixels) after project(lon, lat) -> x, y [km]."""
    lon, lat, tb = read_pixels(p)
    x, y = project(lon, lat)
    return bin_pixels(x, y, tb, xlim, ylim, bin_km)


def pass_track(p, project):
    """Ground track of pass p as times [s since 1970 UTC] and map coordinates x, y [km] from project(lon, lat)."""
    parts = [instruments()[p["instrument"]].ground_track(g) for g in p["granules"]]
    x, y = project(np.concatenate([q["lon"] for q in parts]), np.concatenate([q["lat"] for q in parts]))
    return {"t": np.concatenate([q["t"] for q in parts]), "x": x, "y": y}


def extend_track(track, extend_s=TRACK_EXTEND_S):
    """The track in time order with one straight continuation point extend_s before its first and after its last
    sample, at the velocity fitted to the TRACK_FIT_POINTS samples at that end."""
    order = np.argsort(track["t"])
    t, x, y = (track[k][order] for k in ("t", "x", "y"))
    out = {"t": t, "x": x, "y": y}
    for side, (sel, edge) in enumerate(zip((slice(None, TRACK_FIT_POINTS), slice(-TRACK_FIT_POINTS, None)), (0, -1))):
        vx, vy = (np.polyfit(t[sel] - t[edge], v[sel], 1)[0] for v in (x, y))
        shift = (-extend_s, extend_s)[side]
        new = (t[edge] + shift, x[edge] + vx * shift, y[edge] + vy * shift)
        for key, value in zip(("t", "x", "y"), new):
            out[key] = np.concatenate([[value], out[key]] if side == 0 else [out[key], [value]])
    return out


def inside(x, y, limits):
    """Boolean mask of the points x, y inside limits ((x0, x1), (y0, y1))."""
    return (x >= limits[0][0]) & (x <= limits[0][1]) & (y >= limits[1][0]) & (y <= limits[1][1])


def track_position(track, t):
    """Position x, y and direction [deg, counter-clockwise from +x] of a track in time order at time t, or None
    outside its time range."""
    if not track["t"][0] <= t <= track["t"][-1]:
        return None
    i = int(np.clip(np.searchsorted(track["t"], t), 1, track["t"].size - 1))
    return (np.interp(t, track["t"], track["x"]), np.interp(t, track["t"], track["y"]),
            float(np.degrees(np.arctan2(track["y"][i] - track["y"][i - 1], track["x"][i] - track["x"][i - 1]))))


def track_centre(track, limits, step_s=TRACK_CENTRE_STEP_S):
    """Position and direction (track_position) at the middle time of the part of the track inside limits
    ((x0, x1), (y0, y1)), or None when the track does not cross them."""
    t = np.arange(track["t"][0], track["t"][-1], step_s)
    t = t[inside(np.interp(t, track["t"], track["x"]), np.interp(t, track["t"], track["y"]), limits)]
    return track_position(track, (t[0] + t[-1]) / 2) if t.size else None
