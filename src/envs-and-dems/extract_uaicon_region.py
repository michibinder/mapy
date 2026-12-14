import sys
import time
from pathlib import Path

import netCDF4 as nc
import numpy as np
import xarray as xr
from pmaputils.preprocessing.background.ifs import area_bounds

CONFIG = {
    "run_root": "/work/bd1022/b309306/IFS_ICON_2026",
    "ini": "20261125",
    "time_frame": ("2026-11-26T00:00", "2026-11-27T06:00"),
    "area": "73/-45/51/20",
    "variables": {"t": "temp", "u": "u", "v": "v", "w": "w", "p": "pres", "rho": "rho"},
    "out": "/work/bd0620/b309199/data/uaicon/uaicon_iceland_261126_ini{ini}.nc",
}

RUN_DIR = "{root}/run_ICON_R2B7_ifs_ini{ini}"
FILE_GLOB = "cont/output/ICON_176_DOM01_HL_*.nc"
TIME_UNITS = "hours since 2026-01-01 00:00:00"
TIME_EPOCH = np.datetime64("2026-01-01T00:00")
EDGE_TOL_DEG = 1e-6
VARIABLE_ATTRS = {
    "t": ("K", "air temperature"),
    "u": ("m s-1", "eastward wind"),
    "v": ("m s-1", "northward wind"),
    "w": ("m s-1", "vertical wind"),
    "p": ("Pa", "air pressure"),
    "rho": ("kg m-3", "air density"),
    "ddt_u_sso": ("m s-2", "zonal wind tendency of the subgrid orography scheme"),
    "ddt_u_gwd": ("m s-2", "zonal wind tendency of the non-orographic gravity wave drag scheme"),
}
DIMS = ("time", "level", "latitude", "longitude")
CHECK_PAIR_COUNT = 3


def run_dir(cfg):
    """Folder of the ICON run of the configured initialisation date."""
    return Path(RUN_DIR.format(root=cfg["run_root"], ini=cfg["ini"]))


def decode_hours(raw):
    """Time axis 'day as %Y%m%d.%f' as datetime64 rounded to the hour."""
    day = np.floor(raw).astype(int)
    hour = np.rint((raw - day) * 24).astype(int)
    return np.array([np.datetime64(f"{str(d)[:4]}-{str(d)[4:6]}-{str(d)[6:8]}T00") + np.timedelta64(int(h), "h")
                     for d, h in zip(day, hour)])


def time_index(cfg):
    """Map of valid time -> (file, record) over all files of the run."""
    index = {}
    for path in sorted(run_dir(cfg).glob(FILE_GLOB)):
        with nc.Dataset(path) as ds:
            for record, valid in enumerate(decode_hours(ds["time"][:])):
                index[valid] = (path, record)
    return index


def frame_times(start, end):
    """Hourly datetime64 times from start to end, both included."""
    return np.arange(np.datetime64(start, "h"), np.datetime64(end, "h") + np.timedelta64(1, "h"), np.timedelta64(1, "h"))


def covering_range(coord, low, high):
    """Smallest index range (first, last) of an ascending coordinate whose values enclose low and high."""
    first = int(np.searchsorted(coord, low + EDGE_TOL_DEG, side="right")) - 1
    last = int(np.searchsorted(coord, high - EDGE_TOL_DEG, side="left"))
    if first < 0 or last >= len(coord):
        raise SystemExit(f"area edge {low}..{high} lies outside the source grid {coord[0]}..{coord[-1]}")
    return first, last


def area_ranges(path, area):
    """Covering lat and lon index ranges of an N/W/S/E area in the grid of one source file."""
    north, west, south, east = area_bounds(area)
    with nc.Dataset(path) as ds:
        lat, lon, alt = ds["lat"][:].data, ds["lon"][:].data, ds["alt"][:].data
    if not np.all(np.diff(alt) < 0):
        raise SystemExit("alt is not strictly descending")
    return covering_range(lat, south, north), covering_range(lon, west, east), lat, lon, alt


def read_record(path, record, name, level, lat_range, lon_range):
    """One variable at one record, ascending level and descending latitude, optionally one level only."""
    (j0, j1), (i0, i1) = lat_range, lon_range
    with nc.Dataset(path) as ds:
        var = ds[name]
        data = var[record, :, j0:j1 + 1, i0:i1 + 1] if level is None else var[record, level, j0:j1 + 1, i0:i1 + 1]
    data = np.asarray(data)[..., ::-1, :]
    return data[::-1] if level is None else data


def create_output(tmp, cfg, times, lat, lon, alt):
    """Create the output file with coordinates, variables and global attributes; returns the open dataset."""
    out = nc.Dataset(tmp, "w", format="NETCDF4")
    for name, size in zip(DIMS, (None, len(alt), len(lat), len(lon))):
        out.createDimension(name, size)
    coords = {"time": ("i8", times, {"units": TIME_UNITS, "calendar": "standard"}),
              "level": ("f8", alt, {"units": "m", "long_name": "geometric height above mean sea level"}),
              "latitude": ("f8", lat, {"units": "degrees_north"}),
              "longitude": ("f8", lon, {"units": "degrees_east"})}
    for name, (kind, values, attrs) in coords.items():
        var = out.createVariable(name, kind, (name,))
        var.setncatts(attrs)
        var[:] = values
    for name in cfg["variables"]:
        var = out.createVariable(name, "f4", DIMS, chunksizes=(1, 1, len(lat), len(lon)))
        var.units, var.long_name = VARIABLE_ATTRS[name]
    out.setncatts({"source_run_dir": str(run_dir(cfg)), "initialisation_date": cfg["ini"], "area_NWSE": cfg["area"],
                   "level_type": "geometric height above mean sea level [m]"})
    return out


def extract(cfg):
    """Write the area and time frame of one ICON run to the configured netCDF file; returns its path."""
    times = frame_times(*cfg["time_frame"])
    index = time_index(cfg)
    missing = [str(np.datetime_as_string(t, unit="m")) for t in times if t not in index]
    if missing:
        raise SystemExit(f"{len(missing)} of {len(times)} times missing in {run_dir(cfg)}: {', '.join(missing)}")
    lat_range, lon_range, lat, lon, alt = area_ranges(index[times[0]][0], cfg["area"])
    (j0, j1), (i0, i1) = lat_range, lon_range
    print(f"lat index {j0}..{j1} ({lat[j0]:.2f}..{lat[j1]:.2f}), lon index {i0}..{i1} ({lon[i0]:.2f}..{lon[i1]:.2f})")
    target = Path(cfg["out"].format(ini=cfg["ini"]))
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    hours = ((times - TIME_EPOCH) / np.timedelta64(1, "h")).astype("i8")
    out = create_output(tmp, cfg, hours, lat[j0:j1 + 1][::-1], lon[i0:i1 + 1], alt[::-1])
    start = time.time()
    for it, valid in enumerate(times):
        path, record = index[valid]
        for name, source_name in cfg["variables"].items():
            out[name][it] = read_record(path, record, source_name, None, lat_range, lon_range)
        print(f"{valid} ({it + 1}/{len(times)}) {path.name}[{record}] {time.time() - start:.0f} s", flush=True)
    out.close()
    tmp.rename(target)
    return target


def check(cfg, target):
    """Print the content of the output and compare three records bit for bit against the source; raises on failure."""
    ds = xr.open_dataset(target)
    steps = np.unique(np.diff(ds["time"].values))
    print(f"dims {dict(ds.sizes)}")
    print(f"time {ds['time'].values[0]} .. {ds['time'].values[-1]}, steps {steps}")
    level = ds["level"].values
    print(f"level {level.min():.1f} .. {level.max():.1f} m, strictly ascending {bool(np.all(np.diff(level) > 0))}")
    print(f"latitude {ds['latitude'].values[0]:.2f} .. {ds['latitude'].values[-1]:.2f}, "
          f"longitude {ds['longitude'].values[0]:.2f} .. {ds['longitude'].values[-1]:.2f}")
    for name in cfg["variables"]:
        data = ds[name]
        print(f"{name}: min {float(data.min()):.6g} max {float(data.max()):.6g} NaN {int(data.isnull().sum())}")
    failures = []
    if not (np.all(np.diff(level) > 0) and np.all(np.diff(ds["latitude"].values) < 0) and np.all(steps == np.timedelta64(1, "h"))):
        failures.append("coordinate order or time step")
    index = time_index(cfg)
    lat_range, lon_range, *_ = area_ranges(index[ds["time"].values[0].astype("datetime64[h]")][0], cfg["area"])
    n_time, n_level = ds.sizes["time"], ds.sizes["level"]
    pairs = [(round(f * (n_time - 1)), round(f * (n_level - 1))) for f in np.linspace(0, 1, CHECK_PAIR_COUNT)]
    for it, ilevel in pairs:
        valid = ds["time"].values[it].astype("datetime64[h]")
        path, record = index[valid]
        for name, source_name in cfg["variables"].items():
            expected = read_record(path, record, source_name, n_level - 1 - ilevel, lat_range, lon_range)
            same = np.array_equal(ds[name].isel(time=it, level=ilevel).values, expected)
            print(f"identical to source: time {valid} level {level[ilevel]:.1f} m {name}: {same}")
            if not same:
                failures.append(f"{name} at {valid}, level {ilevel}")
    ds.close()
    if failures:
        raise RuntimeError(f"check failed: {failures}")
    print("check passed")


def main():
    """Extract with the CONFIG, overridden by INI [START END] on the command line, then check."""
    cfg = dict(CONFIG)
    if len(sys.argv) > 1:
        cfg["ini"] = sys.argv[1]
    if len(sys.argv) > 3:
        cfg["time_frame"] = (sys.argv[2], sys.argv[3])
    check(cfg, extract(cfg))


if __name__ == "__main__":
    main()
