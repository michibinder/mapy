import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import yaml
from pyproj import Proj

import plt_helper

USAGE = "build_allive_curtain.py RUNDIR OUT.nc"
MODEL = "PMAP"
Z_TOP_M = 90000.0
NORTH_STEP_DEG = 0.01
TRACK_FIELDS = {"t": "temperature", "w": "uvelz", "ux": "uvelx", "uy": "uvely"}
UNITS = {"t": "K", "w": "m s-1", "u": "m s-1", "v": "m s-1"}
LONG_NAMES = {"t": "temperature", "w": "vertical wind", "u": "eastward wind", "v": "northward wind"}


def run_geometry(run):
    """(projection, grid spacing in m) of a run, from the orography file its config names."""
    with open(run / "config.yml") as handle:
        config = yaml.safe_load(handle)
    with xr.open_dataset(config["define_orography"]["args"]["filename"]) as topo:
        return Proj(topo.attrs["proj4"]), float(topo.attrs["dx_m"])


def track_fields(run, proj):
    """Track of the run and its t, w, u, v profiles, the winds turned to east and north."""
    path = run / "track.nc"
    track = plt_helper.read_track(path, "temperature")
    raw = {key: plt_helper.read_track(path, name).trk_profile for key, name in TRACK_FIELDS.items()}
    lon, lat = proj(track.trk_x, track.trk_y, inverse=True)
    x2, y2 = proj(lon, lat + NORTH_STEP_DEG)
    norm = np.hypot(x2 - track.trk_x, y2 - track.trk_y)
    nx, ny = ((x2 - track.trk_x) / norm)[:, None], ((y2 - track.trk_y) / norm)[:, None]
    return track, {"t": raw["t"], "w": raw["w"], "u": raw["ux"] * ny - raw["uy"] * nx,
                   "v": raw["ux"] * nx + raw["uy"] * ny}


def main(run, target):
    """Write the run's track output as the virtual ALIMA product on the time axis of the flight, with the positions of
    the profiles, for allive --model-curtain."""
    run = Path(run)
    proj, dx = run_geometry(run)
    track, fields = track_fields(run, proj)
    step = float(np.median(np.diff(track.trk_t)))
    with xr.open_dataset(run / "track.nc", decode_times=False) as raw:
        reftime = pd.Timestamp(raw.attrs["reftime"])
    data = {}
    for name, field in fields.items():
        curtain, t_s, z_km = plt_helper.alima_curtain(track, field, 0.0, None)
        keep = z_km * 1e3 <= Z_TOP_M
        curtain[plt_helper.track_gap(t_s, track.trk_t, step)] = np.nan
        data[name] = (("time", "z"), curtain[:, keep].astype(np.float32),
                      {"long_name": LONG_NAMES[name], "units": UNITS[name]})
    lon, lat = proj(np.interp(t_s, track.trk_t, track.trk_x), np.interp(t_s, track.trk_t, track.trk_y), inverse=True)
    data["lon"] = (("time",), lon, {"units": "degrees_east"})
    data["lat"] = (("time",), lat, {"units": "degrees_north"})
    data["alt"] = (("time",), np.interp(t_s, track.trk_t, track.trk_alt),
                   {"units": "m", "long_name": "aircraft altitude"})
    when = reftime.tz_convert(None) + pd.to_timedelta(t_s, unit="s")
    coords = {"time": ("time", when.values, {"long_name": "time (UTC) of the profile"}),
              "z": ("z", z_km[keep] * 1e3, {"units": "m"})}
    ds = xr.Dataset(data, coords=coords)
    ds.attrs = {
        "model": MODEL,
        "label": f"{MODEL} {dx:g} m run {reftime:%d %b %H} UTC",
        "run": run.name,
        "source": f"{run}/track.nc: model columns at the aircraft position every {step:g} s",
        "product": f"{plt_helper.ALIMA_PRODUCT}: running mean over 1 min and 1500 m, a profile every "
                   f"{plt_helper.LIDAR_GRID_TIME_S:g} s, 100 m height grid, NaN below the ground",
    }
    encoding = {name: {"zlib": True, "complevel": 4} for name in UNITS}
    encoding["time"] = {"units": "seconds since 1970-01-01", "dtype": "float64"}
    ds.to_netcdf(target, encoding=encoding)
    print(ds)
    for name in UNITS:
        values = ds[name].values
        print(name, float(np.nanmin(values)), float(np.nanmax(values)), int(np.isnan(values).sum()))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(f"usage: {USAGE}")
    main(*sys.argv[1:])
