import sys

import numpy as np
import pandas as pd
import xarray as xr
from pyproj import Proj

TIME_COLUMN = "unix_time_s"
LAT_COLUMN = "latitude_deg_n"
LON_COLUMN = "longitude_deg_e"
ALTITUDE_COLUMN = "altitude_m"
TIME_FORMAT = "%Y-%m-%dT%H:%M:%SZ"
DEFAULT_STEP_S = 60.0


def resample(track, step_s):
    """Track every step_s seconds on multiples of step_s, linear in time between the recorded points."""
    recorded = track[TIME_COLUMN].to_numpy(float)
    times = np.arange(np.ceil(recorded[0] / step_s) * step_s, recorded[-1] + 1e-9, step_s)
    columns = {name: np.interp(times, recorded, track[name].to_numpy(float))
               for name in (LAT_COLUMN, LON_COLUMN, ALTITUDE_COLUMN)}
    return pd.DataFrame({TIME_COLUMN: times, **columns})


def model_positions(track, grid_file):
    """Track positions in the model frame of a topography or grid file with a proj4 attribute."""
    with xr.open_dataset(grid_file) as grid:
        projection = Proj(grid.attrs["proj4"])
    return projection(track[LON_COLUMN].to_numpy(), track[LAT_COLUMN].to_numpy())


def main(flown_csv, grid_file, out_csv, step_s=DEFAULT_STEP_S):
    """Write the track file of PMAP's output_track block (time_utc, x, y, altitude), a row every step_s seconds."""
    track = resample(pd.read_csv(flown_csv), float(step_s))
    x, y = model_positions(track, grid_file)
    times = pd.to_datetime(track[TIME_COLUMN], unit="s", utc=True).dt.strftime(TIME_FORMAT)
    out = pd.DataFrame({"time_utc": times, "x": np.round(x, 1), "y": np.round(y, 1),
                        "altitude": np.round(track[ALTITUDE_COLUMN], 1)})
    out.to_csv(out_csv, index=False)
    print(f"{len(out)} rows, {out.time_utc.iloc[0]} .. {out.time_utc.iloc[-1]}, every {float(step_s):g} s -> {out_csv}")


if __name__ == "__main__":
    main(*sys.argv[1:5])
