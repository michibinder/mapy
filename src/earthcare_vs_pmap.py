import glob
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import netCDF4 as nc
import numpy as np
import xarray as xr

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import airglow_cameras as ac
import earthcare as ec
import plt_helper
import earthcare_vs_pmap_3d as e3d
import satellite_maps as sm
import satellite_tb as st
from dyn_overview import MAPY_DATA, km_tag, sim_reftime, surface_height, utc_stamp, with_retries
from satellite_clouds import TIME_PATTERN, stop
from weather_map import WEATHER_LAND_M, clean, model_time_of

plt.style.use(Path(__file__).with_name("latex_default.mplstyle"))

USAGE = ("earthcare_vs_pmap.py SIM FRAME [--time=HH:MM] [--3d] [--lat=SOUTH,NORTH] [--map=X0,X1,Y0,Y1]: EarthCARE "
         "frame FRAME (data/earthcare/FRAME) against the 3D file of run SIM nearest the overpass or the UTC time; "
         "--3d the 3D twin; --lat the latitudes of the section; --map the map box [km] in the run's projection frame")
PLOT_NAME = "earthcare_vs_pmap"
PLOT_NAME_3D = "earthcare_vs_pmap_3d"
OPTIONS = ("time", "lat", "map")
FLAG_3D = "--3d"
SETTINGS = {
    "default": {"lat": None, "map_km": None, "satellite_km": None, "height_km": None,
                "view": (28.0, None, 1.75), "exaggeration": None, "label_top_km": None},
    "14373C": {"lat": (71.0, 75.2), "map_km": (-280.0, 734.0, -414.0, 414.0), "satellite_km": 130.0,
               "height_km": 8.0, "view": (28.0, -45.0, 1.75), "exaggeration": 30.0, "label_top_km": (10.9, 6.6)},
}
DATA_FILES = "data_*.nc"
SLICES_FILE = "slices_z.nc"
COLUMN_FIELDS = ("zcr", "theta_total", "exner_total", "density", "rice", "rsnow")
MAP_FIELDS = ("brightness_temperature", "total_cloud_cover")
CACHE_DIR = f"{MAPY_DATA}/earthcare"
CACHE_FIELDS = ("zcr", "temperature", "density", "rice", "rsnow")
COLUMN_TOP_M = 15000.0
HEIGHT_STEP_M = 100.0
HEIGHT_TICK_KM = 2.0
HEIGHT_PAD_KM = 1.0
HOGAN_A, HOGAN_B, HOGAN_C, HOGAN_D = 0.000580, 0.0923, 0.00706, 0.992
IWC_MIN_G_M3 = 1e-9
KELVIN = 273.15
MAP_ASPECT = 1014.0 / 828.0
MAP_MARGIN_KM = 200.0
GRATICULE_MAX_LINES = (10, 5)
CROP_CELLS = 2
SATELLITE_FRACTION = 0.25
DAY_S = 86400.0
MODEL_NAME = "PMAP"
TB_TEXT = "10.8 $\\mu$m $T_B$"
DISTANCE_LABEL = "along-track distance / km"
FIGSIZE = (12.5, 8.1)
WIDTH_RATIOS = (4.1, 7.0)
LAYOUT_PADS = {"w_pad": 0.02, "h_pad": 0.03, "wspace": 0.0, "hspace": 0.0}
CBAR_INSET = (0.1, 1.06, 0.8, 0.045)
MAP_SATELLITE_ZORDER = 7
LAT_LABEL_OFFSET_PT = 7.0
LAT_LABEL_EDGE_PT = 4.0
LAT_LABEL_EDGE_KM = 1.0
SECTION_ZORDER = 4
SECTION_SPINE_LW = 1.5
CURTAIN_GRID_STYLE = {"color": "0.65", "linewidth": 0.4, "alpha": 0.8}
CURTAIN_LEGEND_KW = {"loc": "lower right", "bbox_to_anchor": (1.0, 0.09), "fontsize": 8, "frameon": False,
                     "handlelength": 1.5}


def numbers(opts, name, count):
    """The count comma-separated numbers of option --name, or None when it is not given; stops on a malformed value."""
    if name not in opts:
        return None
    try:
        values = tuple(float(v) for v in opts[name].split(","))
    except ValueError:
        values = ()
    if len(values) != count:
        stop(f"--{name} needs {count} comma-separated numbers; got {opts[name]}")
    return values


def parse_options(argv):
    """Run, frame and the options of the command line (USAGE)."""
    if len(argv) < 2 or any(a.startswith("--") for a in argv[:2]):
        stop(f"usage: {USAGE}")
    opts, unknown = ac.command_options(argv[2:], (FLAG_3D,), OPTIONS)
    if unknown:
        stop(f"unknown argument {' '.join(unknown)}; usage: {USAGE}")
    when = opts.get("time")
    if when is not None and not TIME_PATTERN.fullmatch(when):
        stop(f"--time must be HH:MM; got {when}")
    lat, box = numbers(opts, "lat", 2), numbers(opts, "map", 4)
    if lat is not None and not lat[0] < lat[1]:
        stop(f"--lat needs SOUTH < NORTH; got {opts['lat']}")
    if box is not None and not (box[0] < box[1] and box[2] < box[3]):
        stop(f"--map needs X0 < X1 and Y0 < Y1; got {opts['map']}")
    return SimpleNamespace(sim=argv[0], frame=argv[1], time=when, three_d=FLAG_3D in argv[2:], lat=lat, map_km=box)


def frame_settings(frame, opt, table=SETTINGS):
    """The table entry of the frame (the default entry for a frame without one) with the command-line overrides, and
    the name tags of the overrides that differ from it."""
    entry = dict(table.get(frame, table["default"]))
    tags = ""
    if opt.lat is not None and opt.lat != entry["lat"]:
        tags += "_lat" + "_".join(f"{'m' if v < 0 else ''}{abs(v):g}" for v in opt.lat)
    if opt.map_km is not None and opt.map_km != entry["map_km"]:
        tags += "_map" + "_".join(km_tag(v * 1e3) for v in opt.map_km)
    entry["lat"] = entry["lat"] if opt.lat is None else opt.lat
    entry["map_km"] = entry["map_km"] if opt.map_km is None else opt.map_km
    return entry, tags


def file_time(path):
    """Model time [s] of the first record of a 3D file."""
    with nc.Dataset(path) as d:
        return float(d["time"][0])


def data_files(folder):
    """Model time [s] and path of the run's 3D files, in time order."""
    return sorted((with_retries(file_time, p), p) for p in glob.glob(f"{folder}/{DATA_FILES}"))


def missing_fields(path):
    """Fields of COLUMN_FIELDS and MAP_FIELDS that the 3D file lacks."""
    with nc.Dataset(path) as d:
        return [v for v in COLUMN_FIELDS + MAP_FIELDS if v not in d.variables]


def check_run(sim):
    """Model time 0 (UTC) and the 3D files (model time [s], path) of a run; stops when the run folder, its config,
    reftime, slices_z.nc or 3D files are missing or the 3D files lack fields the figures need."""
    folder = plt_helper.run_dir(sim)
    if not os.path.isdir(folder):
        stop(f"{sim}: no run folder {folder}")
    if not os.path.exists(f"{folder}/{sm.RUN_CONFIG}") or not os.path.exists(f"{folder}/{SLICES_FILE}"):
        stop(f"{sim}: the run folder has no {sm.RUN_CONFIG} or no {SLICES_FILE}")
    t0 = sim_reftime(sim)
    if t0 is None:
        stop(f"{sim}: its config has no reftime, so the UTC of model time 0 is unknown")
    files = data_files(folder)
    if not files:
        stop(f"{sim}: no 3D files {DATA_FILES} in {folder}")
    missing = missing_fields(files[0][1])
    if missing:
        stop(f"{sim}: {os.path.basename(files[0][1])} lacks {', '.join(missing)}; the figures need the ice and snow "
             f"mixing ratios (CLOUDSC) and the 2D diagnostics {' and '.join(MAP_FIELDS)}")
    return t0, files


def model_seconds(t0, seconds_2000):
    """Model time [s] of a time in seconds since 2000-01-01, model time 0 being t0 (ISO string)."""
    return float((ec.utc(seconds_2000) - np.datetime64(t0)) / np.timedelta64(1, "s"))


def wanted_time(clock, hhmm, t_ref):
    """Model time [s] of the HH:MM UTC nearest the model time t_ref, or t_ref itself without hhmm."""
    if hhmm is None:
        return t_ref
    t = model_time_of(clock, hhmm)
    return t + round((t_ref - t) / DAY_S) * DAY_S


def land_grid(sim):
    """Grid [km] and surface height [m] of the run from its slices_z.nc; stops when it has no surface level."""
    with xr.open_dataset(f"{plt_helper.run_dir(sim)}/{SLICES_FILE}", decode_times=False) as ds:
        terrain = surface_height(ds)
        x, y = ds.x.values / 1e3, ds.y.values / 1e3
    if terrain is None:
        stop(f"{sim}: {SLICES_FILE} has no surface level (z = 0) for the land mask")
    return x, y, terrain


def grid_index(coord_m, axis_m):
    """Index of the nearest point of the regular axis [m], clipped to the axis, and whether the point lies on it."""
    i = np.rint(np.nan_to_num((coord_m - axis_m[0]) / (axis_m[1] - axis_m[0]), nan=-1.0)).astype(int)
    return np.clip(i, 0, axis_m.size - 1), (i >= 0) & (i < axis_m.size)


def extract_columns(path, x_m, y_m, terrain):
    """Grid indices, zcr, temperature, density, rice and rsnow of the model columns nearest the points x, y [m], read
    from their bounding box up to the first level above COLUMN_TOP_M in the column of lowest terrain [x, y]."""
    with nc.Dataset(path) as d:
        d.set_auto_mask(False)
        (ix, _), (iy, _) = grid_index(x_m, d["x"][:]), grid_index(y_m, d["y"][:])
        low = int(np.argmin(terrain[ix, iy]))
        nk = int(np.searchsorted(d["zcr"][ix[low], iy[low], :], COLUMN_TOP_M)) + 1
        box = (slice(ix.min(), ix.max() + 1), slice(iy.min(), iy.max() + 1), slice(0, nk))
        cols = {}
        for name in COLUMN_FIELDS:
            var = d[name]
            block = np.asarray(var[((0,) if "time" in var.dimensions else ()) + box], dtype=np.float32)
            cols[name] = block[ix - ix.min(), iy - iy.min()]
    cols["temperature"] = cols.pop("theta_total") * cols.pop("exner_total")
    return {"ix": ix, "iy": iy, **cols}


def cache_valid(path, source, t_rays):
    """True when the cache file at path holds CACHE_FIELDS of the 3D file source (same path and modification time) at
    the ray times t_rays."""
    if not os.path.exists(path):
        return False
    with nc.Dataset(path) as d:
        return (d.getncattr("source") == source and d.getncattr("source_mtime") == os.path.getmtime(source)
                and all(v in d.variables for v in CACHE_FIELDS) and d["t"].size == t_rays.size
                and np.array_equal(d["t"][:], t_rays))


def write_cache(path, source, t_rays, cols):
    """Write the columns of the 3D file source at the ray times t_rays to path (through a temporary file)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with nc.Dataset(tmp, "w") as d:
        d.createDimension("ray", t_rays.size)
        d.createDimension("level", cols["zcr"].shape[1])
        d.createVariable("t", "f8", ("ray",))[:] = t_rays
        for name in ("ix", "iy"):
            d.createVariable(name, "i4", ("ray",))[:] = cols[name]
        for name in CACHE_FIELDS:
            d.createVariable(name, "f4", ("ray", "level"))[:] = cols[name]
        d.setncattr("source", source)
        d.setncattr("source_mtime", os.path.getmtime(source))
        d.setncattr("note", "t: CPR ray time [s since 2000-01-01]; columns of the model cell nearest each ray; "
                            "temperature = theta_total x exner_total")
    os.replace(tmp, path)


def track_columns(sim, frame, radar, source, hhmm, terrain):
    """Model columns of the 3D file source at the interior CPR rays, from the cache file of frame, time and run, built
    (extract_columns) when it is missing or stale."""
    path = f"{CACHE_DIR}/columns_{frame}_{hhmm}_{sim}.nc"
    r = radar.interior
    t_rays = radar.t[r]
    if not cache_valid(path, source, t_rays):
        print(f"[i] extracting the model columns along {t_rays.size} CPR rays from {source}", flush=True)
        start = time.time()
        cols = with_retries(extract_columns, source, radar.x[r] * 1e3, radar.y[r] * 1e3, terrain)
        write_cache(path, source, t_rays, cols)
        print(f"[i] {cols['zcr'].shape[1]} levels extracted in {time.time() - start:.0f} s, cached in {path}",
              flush=True)
    with nc.Dataset(path) as d:
        d.set_auto_mask(False)
        return {name: d[name][:] for name in CACHE_FIELDS}


def model_curtain(cols, rays, grid, thr):
    """Reflectivity estimate [dBZ] of the model columns `rays` on the height grid from the ice and snow water content
    and the temperature (Hogan et al. 2006, 94 GHz), where it reaches the detection threshold thr."""
    iwc = cols["density"][rays] * (cols["rice"][rays] + cols["rsnow"][rays]) * 1e3
    tc = cols["temperature"][rays] - KELVIN
    with np.errstate(divide="ignore", invalid="ignore"):
        z_db = (np.log10(np.maximum(iwc, 1e-30)) + HOGAN_C * tc + HOGAN_D) / (HOGAN_B + HOGAN_A * tc)
    z_db = np.where(iwc > IWC_MIN_G_M3, z_db, -np.inf)
    z_lin = np.where(np.isfinite(z_db), 10 ** (z_db / 10.0), 0.0)
    return ec.detected(ec.regrid_rows(cols["zcr"][rays], z_lin, grid, True), thr)


def map_fields(path):
    """Grid [km and m], brightness temperature [K] and the cloud cover smoothed over sm.CLOUD_SMOOTH_KM of a 3D file."""
    with nc.Dataset(path) as d:
        d.set_auto_mask(False)
        x_m, y_m = d["x"][:], d["y"][:]
        tb = clean(d["brightness_temperature"][0])
        tcc = clean(d["total_cloud_cover"][0])
    dx = float(x_m[1] - x_m[0]) / 1e3
    return SimpleNamespace(x=x_m / 1e3, y=y_m / 1e3, x_m=x_m, y_m=y_m, tb=tb, tcc=sm.smooth_cloud(tcc, dx))


def sample_nearest(fields, field, x, y, valid):
    """Model field [x, y] at the points x, y [km] (nearest cell), NaN outside the grid and where valid is False."""
    (ix, on_x), (iy, on_y) = grid_index(x * 1e3, fields.x_m), grid_index(y * 1e3, fields.y_m)
    return np.where(valid & on_x & on_y, field[ix, iy], np.nan)


def crop(x, y, box, cells=CROP_CELLS):
    """Index slices of the grid x, y [km] that cover the box (x0, x1, y0, y1) [km] and `cells` more cells around."""
    i = np.flatnonzero((x >= box[0]) & (x <= box[1]))
    j = np.flatnonzero((y >= box[2]) & (y <= box[3]))
    if i.size == 0 or j.size == 0:
        stop(f"the map box {box} lies outside the model grid")
    return slice(max(i[0] - cells, 0), i[-1] + cells + 1), slice(max(j[0] - cells, 0), j[-1] + cells + 1)


def fit_box(box, limits):
    """The box (x0, x1, y0, y1) [km] shrunk about its centre at its aspect until it fits the limits ((x0, x1), (y0,
    y1)), then moved inside them."""
    w, h = box[1] - box[0], box[3] - box[2]
    scale = min(1.0, (limits[0][1] - limits[0][0]) / w, (limits[1][1] - limits[1][0]) / h)
    w, h = w * scale, h * scale
    cx = float(np.clip((box[0] + box[1]) / 2, limits[0][0] + w / 2, limits[0][1] - w / 2))
    cy = float(np.clip((box[2] + box[3]) / 2, limits[1][0] + h / 2, limits[1][1] - h / 2))
    return (cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2)


def window_ends(dist, lat, order, lat_window):
    """Along-track positions [km] of the window's ends: the latitudes lat_window interpolated on the rays (dist, lat,
    `order` sorting lat), or the first and last ray without a window; in ascending order."""
    if lat_window is None:
        return dist[0], dist[-1]
    return tuple(sorted(np.interp(lat_window, lat[order], dist[order])))


def section(radar, lat_window):
    """Interior CPR rays between the latitudes lat_window (south, north; None: all) with position, tangent and distance
    [km] from the window's first end, the window length and all interior rays' latitude and distance, by latitude."""
    r = radar.interior
    lat, lon = radar.lat[r], radar.lon[r]
    if not (np.all(np.diff(lat) < 0) or np.all(np.diff(lat) > 0)):
        stop(f"{radar.frame}: the latitude of the CPR rays in the interior is not monotonic (turning latitude of the "
             f"orbit), so the section cannot be given by latitudes")
    order = np.argsort(lat)
    dist = ec.along_track_km(lon, lat)
    ends = window_ends(dist, lat, order, lat_window)
    rays = np.flatnonzero((dist >= ends[0]) & (dist <= ends[1]))
    if rays.size < 2:
        stop(f"{radar.frame}: fewer than two CPR rays in the interior between latitudes {lat_window}")
    dist = ec.along_track_km(lon, lat, rays[0])
    ends = window_ends(dist, lat, order, lat_window)
    tx, ty = ec.unit_tangent(radar.x[r], radar.y[r])
    return SimpleNamespace(rays=rays, x=radar.x[r][rays], y=radar.y[r][rays], lat=lat[rays], t=radar.t[r][rays],
                           tx=tx[rays], ty=ty[rays], dist=dist[rays] - ends[0], length=ends[1] - ends[0],
                           lat_sorted=lat[order], dist_sorted=dist[order] - ends[0])


def cell_edges(centres):
    """Cell edges of a 1D axis of centres: midpoints, the end cells as wide as their neighbours."""
    c = centres
    return np.concatenate([c[:1] - (c[1] - c[0]) / 2, (c[1:] + c[:-1]) / 2, c[-1:] + (c[-1] - c[-2]) / 2])


def track_line(radar, sec):
    """Map position [km] of the CPR rays in the model domain outside the section, NaN between the pieces."""
    r = radar.interior
    rest = radar.in_domain.copy()
    rest[r.start + sec.rays] = False
    return np.where(rest, radar.x, np.nan), np.where(rest, radar.y, np.nan)


def lat_ticks(sec):
    """Whole degrees of latitude inside the section window and their along-track positions [km]."""
    along = np.argsort(sec.dist_sorted)
    span = np.interp((0.0, sec.length), sec.dist_sorted[along], sec.lat_sorted[along])
    ticks = np.arange(np.ceil(span.min()), np.floor(span.max()) + 1)
    return ticks, np.interp(ticks, sec.lat_sorted, sec.dist_sorted)


def curtain_height_km(entry, tops_km):
    """Top of the curtains [km]: the table entry's, else the highest echo or lidar top plus HEIGHT_PAD_KM rounded up
    to HEIGHT_TICK_KM, at most COLUMN_TOP_M."""
    if entry["height_km"] is not None:
        return min(float(entry["height_km"]), COLUMN_TOP_M / 1e3)
    return min(np.ceil((max(tops_km) + HEIGHT_PAD_KM) / HEIGHT_TICK_KM) * HEIGHT_TICK_KM, COLUMN_TOP_M / 1e3)


def map_box(entry, sec, F):
    """Map box (x0, x1, y0, y1) [km]: the table entry's or option's, else the section with MAP_MARGIN_KM widened to
    MAP_ASPECT and kept inside the model domain."""
    if entry["map_km"] is not None:
        return tuple(float(v) for v in entry["map_km"])
    return fit_box(ac.padded_extent(sec.x * 1e3, sec.y * 1e3, MAP_MARGIN_KM, MAP_ASPECT), (F.model_xlim, F.model_ylim))


def figure_data(opt, table=SETTINGS):
    """Everything both figures draw, for the run and frame of the command line (opt) and the settings table."""
    t0, files = check_run(opt.sim)
    entry, tags = frame_settings(opt.frame, opt, table)
    F = sm.run_frame(opt.sim)
    radar = ec.read_radar(opt.frame, F)
    sec = section(radar, entry["lat"])
    clock = SimpleNamespace(t0=t0, multi_day=False)
    t_interior = radar.t[radar.interior]
    t_pass = model_seconds(t0, 0.5 * (t_interior[0] + t_interior[-1]))
    t_want = wanted_time(clock, opt.time, t_pass)
    t_file, source = min(files, key=lambda f: abs(f[0] - t_want))
    hhmm = utc_stamp(clock, t_file)
    print(f"[i] {opt.sim}: 3D file {os.path.basename(source)} at {hhmm} UTC, "
          f"{(t_file - t_pass) / 60:+.0f} min from the middle of the overpass", flush=True)
    gx, gy, terrain = land_grid(opt.sim)
    cols = track_columns(opt.sim, opt.frame, radar, source, hhmm.replace(":", ""), terrain)
    thr = ec.noise_threshold(radar)
    clutter = ec.clutter_top(radar, thr)
    full_grid = np.arange(0.0, COLUMN_TOP_M + 1.0, HEIGHT_STEP_M)
    z_obs = ec.radar_curtain(radar, sec.rays, full_grid, thr)
    z_mod = model_curtain(cols, sec.rays, full_grid, thr)
    lidar = ec.read_lidar(opt.frame, (t_interior[0], t_interior[-1]))
    lidar_x = np.interp(lidar.lat, sec.lat_sorted, sec.dist_sorted, left=np.nan, right=np.nan)
    keep = lidar.good & (lidar_x >= 0.0) & (lidar_x <= sec.length)
    tops = [ec.echo_top_km(z, full_grid, clutter) for z in (z_obs, z_mod)]
    tops.append(float(lidar.h[keep].max(initial=0.0) / 1e3))
    height = curtain_height_km(entry, tops)
    grid = full_grid[full_grid <= height * 1e3 + 1e-6]
    z_obs, z_mod = z_obs[:, :grid.size], z_mod[:, :grid.size]
    box = map_box(entry, sec, F)
    fields = with_retries(map_fields, source)
    swath = ec.read_swath(opt.frame, F)
    shown = np.isfinite(swath.tb) & st.inside(swath.x, swath.y, (box[:2], box[2:]))
    rows = shown.any(axis=1) if shown.any() else np.isfinite(swath.tb).any(axis=1)
    mx, my = crop(fields.x, fields.y, box)
    lx, ly = crop(gx, gy, box)
    satellite_km = SATELLITE_FRACTION * sec.length if entry["satellite_km"] is None else entry["satellite_km"]
    ticks, ticks_km = lat_ticks(sec)
    model_time = f"{hhmm} UTC"
    D = SimpleNamespace(
        sim=opt.sim, frame=opt.frame, F=F, box=box,
        layers=sm.map_layers(SimpleNamespace(proj4=F.proj4, extent=box, xlim=box[:2], ylim=box[2:]),
                             GRATICULE_MAX_LINES, natural_earth=False),
        land=(gx[lx], gy[ly], (terrain[lx, ly] > WEATHER_LAND_M).astype(float)),
        show_absorbers=not (st.inside(np.array(box[:2]), np.array(box[2:]), F.interior).all()),
        sec=sec, xe=cell_edges(sec.dist), track=track_line(radar, sec),
        satellite=int(np.argmin(np.abs(sec.dist - satellite_km))),
        grid=grid, ye=np.append(grid - HEIGHT_STEP_M / 2, grid[-1] + HEIGHT_STEP_M / 2) / 1e3, height_km=height,
        height_ticks=np.arange(0.0, height + 0.1, HEIGHT_TICK_KM), content_top_km=max(tops),
        clutter=clutter, z_obs=z_obs, z_mod=z_mod,
        masks=(ec.echo_mask(z_obs, grid, clutter), ec.echo_mask(z_mod, grid, clutter)),
        lidar_x=lidar_x[keep], lidar_h=lidar.h[keep], lat_ticks=ticks, lat_ticks_km=ticks_km,
        swath=swath, swath_outline=ec.swath_outline(swath, (F.interior, (box[:2], box[2:]))),
        cloud=sample_nearest(fields, fields.tcc, swath.x, swath.y, swath.inside),
        model=SimpleNamespace(x=fields.x[mx], y=fields.y[my], tb=fields.tb[mx, my]),
        view=entry["view"], exaggeration=entry["exaggeration"], label_top_km=entry["label_top_km"],
        texts=SimpleNamespace(
            swath=f"EarthCARE | MSI {TB_TEXT} | {ec.span_text(swath.t[rows])} UTC",
            radar=f"EarthCARE | CPR radar reflectivity $Z$ | {ec.span_text(sec.t)} UTC",
            model_tb=f"{MODEL_NAME} | {TB_TEXT} | {model_time}",
            model_z=f"{MODEL_NAME} | $Z$ estimate (Hogan et al. 2006) | {model_time}",
            scene_obs=f"EarthCARE | MSI {TB_TEXT} and CPR $Z$ | {ec.span_text(np.append(swath.t[rows], sec.t))} UTC",
            scene_model=f"{MODEL_NAME} | $T_B$ and $Z$ estimates | {model_time}",
            cloud_edge=f"{MODEL_NAME} cloud edge {model_time}", model_line=f"{MODEL_NAME} {model_time}"),
        name_tags=f"_{opt.frame}_{hhmm.replace(':', '')}{tags}_{opt.sim}")
    return D


def draw_section(ax, D, satellite=True):
    """Thick section line, the thin black CPR track outside it and, optionally, the satellite icon pointing along the
    flight direction."""
    sec = D.sec
    ax.plot(sec.x, sec.y, color=ec.SECTION_COLOR, lw=ec.SECTION_LW, zorder=SECTION_ZORDER)
    ax.plot(*D.track, zorder=SECTION_ZORDER, **ec.TRACK_STYLE)
    if satellite:
        k = D.satellite
        sm.draw_satellite(ax, (sec.x[k], sec.y[k]), np.degrees(np.arctan2(sec.ty[k], sec.tx[k])),
                          zorder=MAP_SATELLITE_ZORDER)


def draw_map_base(ax, D, satellite=True):
    """Sea and land from the model's land mask with the coast, graticule, section and track, the absorber edge when the
    box reaches the absorbers, and the limits of one map panel."""
    sm.draw_mask_base(ax, *D.land)
    sm.draw_graticule(ax, D.layers)
    draw_section(ax, D, satellite)
    if D.show_absorbers:
        sm.draw_domain(ax, D.F)
    ax.set_xlim(*D.box[:2])
    ax.set_ylim(*D.box[2:])
    ax.set_aspect("equal")


def draw_swath_map(ax, D):
    """MSI brightness temperature at its place with the model's cloud edge inside the swath; returns the mesh."""
    cmap, norm, _ = sm.tb_scale()
    sw = D.swath
    mesh = ax.pcolormesh(sw.x, sw.y, np.ma.masked_invalid(sw.tb), shading="nearest", rasterized=True, cmap=cmap,
                         norm=norm)
    sm.draw_cloud_edge(ax, sw.x, sw.y, D.cloud)
    return mesh


def draw_model_map(ax, D):
    """Model brightness temperature over the map with the outline of the swath."""
    cmap, norm, _ = sm.tb_scale()
    m = D.model
    ax.pcolormesh(m.x, m.y, np.ma.masked_invalid(m.tb).T, rasterized=True, cmap=cmap, norm=norm)
    ax.plot(*D.swath_outline, **ec.SWATH_STYLE)


def flat_map(ax, D, scene):
    """The full flat map of scene 0 (EarthCARE swath) or 1 (model) without the satellite icon."""
    draw_map_base(ax, D, satellite=False)
    (draw_swath_map, draw_model_map)[scene](ax, D)


def draw_curtain(ax, D, z):
    """Reflectivity curtain (along track across, height up) above the clutter; returns the mesh."""
    cmap, norm, _ = ec.z_scale()
    return ax.pcolormesh(D.xe, D.ye, ec.above_clutter(z, D.grid, D.clutter).T, cmap=cmap, norm=norm, shading="flat",
                         rasterized=True)


def label_latitudes(ax, D):
    """Latitude labels inside the bottom edge of a curtain at the whole degrees; at the ends of the section aligned
    inwards."""
    for x, value in zip(D.lat_ticks_km, D.lat_ticks):
        end = x > D.sec.length - LAT_LABEL_EDGE_KM
        start = x < LAT_LABEL_EDGE_KM
        shift = -LAT_LABEL_EDGE_PT if end else LAT_LABEL_EDGE_PT if start else 0.0
        ax.annotate(ac.degree_label(value, "NS"), xy=(x, 0.0), xycoords=("data", "axes fraction"),
                    xytext=(shift, LAT_LABEL_OFFSET_PT), textcoords="offset points",
                    ha="right" if end else "left" if start else "center", va="bottom",
                    fontsize=plt.rcParams["xtick.labelsize"], zorder=6)


def colour_section_axes(ax):
    """Spines and tick marks of ax in the section colour; tick labels and axis labels stay black."""
    for spine in ax.spines.values():
        spine.set_color(ec.SECTION_COLOR)
        spine.set_linewidth(SECTION_SPINE_LW)
    ax.tick_params(which="both", color=ec.SECTION_COLOR)


def draw_figure(D, path):
    """The 2D figure: swath map (a) and radar curtain (b) of EarthCARE on top, the model map (c) and curtain (d)
    below."""
    _, _, tb_ticks = sm.tb_scale()
    _, _, z_ticks = ec.z_scale()
    fig = plt.figure(figsize=FIGSIZE, layout="constrained")
    fig.get_layout_engine().set(**LAYOUT_PADS)
    gs = fig.add_gridspec(2, 2, width_ratios=WIDTH_RATIOS)
    a = fig.add_subplot(gs[0, 0])
    c = fig.add_subplot(gs[1, 0], sharex=a, sharey=a)
    b = fig.add_subplot(gs[0, 1])
    d = fig.add_subplot(gs[1, 1], sharex=b)
    for ax in (a, c):
        draw_map_base(ax, D)
    mt = draw_swath_map(a, D)
    draw_model_map(c, D)
    a.legend([Line2D([], [], **ec.TRACK_STYLE), Line2D([], [], color=ec.SECTION_COLOR, lw=ec.SECTION_LW),
              sm.line_handle(ec.MODEL_LINE_COLOR)], ["EarthCARE track", "section shown in b and d", D.texts.cloud_edge],
             **sm.MAP_LEGEND_KW)
    for ax, bottom in ((a, False), (c, True)):
        sm.set_degree_labels(ax, D.layers, True, bottom, labelsize=plt.rcParams["xtick.labelsize"])
    yc = D.grid / 1e3
    mz = draw_curtain(b, D, D.z_obs)
    draw_curtain(d, D, D.z_mod)
    for ax in (b, d):
        for mask, color in zip(D.masks, (ec.OBS_LINE_COLOR, ec.MODEL_LINE_COLOR)):
            ax.contour(D.sec.dist, yc, mask.T, levels=[ec.ECHO_LEVEL], colors=color, linewidths=ec.OUTLINE_LW)
        ax.plot(D.lidar_x, D.lidar_h / 1e3, **ec.LIDAR_STYLE)
        ax.set_ylim(0, D.height_km)
        ax.set_yticks(D.height_ticks)
        ax.set_ylabel("height / km")
        ax.yaxis.set_label_position("right")
        ax.tick_params(labelleft=False, labelright=True)
        ax.grid(True, **CURTAIN_GRID_STYLE)
        ax.set_axisbelow(False)
    b.set_xlim(0.0, D.sec.length)
    d.legend([sm.line_handle(ec.OBS_LINE_COLOR), sm.line_handle(ec.MODEL_LINE_COLOR), Line2D([], [], **ec.LIDAR_STYLE)],
             ["CPR", D.texts.model_line, "ATLID lidar cloud top"], **CURTAIN_LEGEND_KW)
    for ax, letter, text in ((a, "a", D.texts.swath), (c, "c", D.texts.model_tb), (b, "b", D.texts.radar),
                             (d, "d", D.texts.model_z)):
        sm.label_panel(ax, letter, text)
    d.set_xticks(D.lat_ticks_km)
    for ax in (b, d):
        ax.tick_params(labelbottom=False)
        label_latitudes(ax, D)
    below = d.secondary_xaxis("bottom", functions=(lambda v: v, lambda v: v))
    below.set_xlabel(DISTANCE_LABEL)
    below.tick_params(which="both", direction="out")
    for ax in (b, d, below):
        colour_section_axes(ax)
    below.spines["bottom"].set_color(ec.SECTION_COLOR)
    fig.colorbar(mt, cax=a.inset_axes(CBAR_INSET), orientation="horizontal", ticklocation="top", ticks=tb_ticks,
                 label=sm.TB_LABEL)
    fig.colorbar(mz, cax=b.inset_axes(CBAR_INSET), orientation="horizontal", ticklocation="top", ticks=z_ticks,
                 label=ec.Z_LABEL)
    fig.savefig(path, dpi=ec.FIG_DPI)
    plt.close(fig)


def main(argv=None, table=SETTINGS):
    """earthcare_vs_pmap.py SIM FRAME [options] (USAGE): the 2D figure, or with --3d its 3D twin, into post/ of the run."""
    opt = parse_options(sys.argv[1:] if argv is None else argv)
    D = figure_data(opt, table)
    name = (PLOT_NAME_3D if opt.three_d else PLOT_NAME) + D.name_tags
    path = f"{plt_helper.post_dir(opt.sim)}/{name}.png"
    if opt.three_d:
        e3d.draw_figure(D, path, flat_map)
    else:
        draw_figure(D, path)
    print(f"[i] saved {path}", flush=True)


if __name__ == "__main__":
    main()
