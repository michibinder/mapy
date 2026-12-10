import functools
import glob
import os
import sys
import time as wallclock
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import netCDF4
import numpy as np
from pyproj import Geod, Proj

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MplPath

import airglow_cameras as ac
import plt_helper
from oh_cameras import ICON_HALO_LW
from plt_helper import add_inset_label, halo

plt.style.use(Path(__file__).with_name("latex_default.mplstyle"))

PLOT_NAME = "airglow_cameras_all_flights"
CAMPAIGN = "WAVEGUIDE"
OUTDIR = f"{ac.OUTBASE}/{PLOT_NAME}_{CAMPAIGN}"
TEST_DIR = f"{ac.BASE}/claude/tmp/airglow_flights"
LAND_FILE = str(ac.NATURAL_EARTH / "physical/ne_50m_land.shp")
COAST_FILE = str(ac.NATURAL_EARTH / "physical/ne_50m_coastline.shp")
AIRPORTS = {"Oberpfaffenhofen": (48.0814, 11.2836), "Kiruna": (67.8220, 20.3364)}
FLIGHT_PALETTE = (
    "#e6194b", "#f58231", "#ffe119", "#bfef45", "#3cb44b", "#42d4f4", "#5a8dff", "#c77dff", "#ffffff", "#ffa8a8",
    "#e0b870", "#9a6324", "#808000", "#911eb4", "#1e3fbf", "#800000", "#ff69b4", "#00a000", "#ff4500", "#000000",
)
FIRST_FLIGHT_NUMBER = 2
GPS_MIN_FIX = 3
TAKEOFF_SPEED_MS = 60.0
AIRBORNE_HEIGHT_M = 30.0
PARKED_FIXES = 50
TRACK_DT_S = 10.0
TRACK_GAP_S = 60.0
FRAME_STEP_S = 60.0
CELL_KM = 2.0
MARGIN_KM = 350.0
MAP_ASPECT = 0.65
PANEL_ASPECT = 0.9
Y_SQUEEZE = MAP_ASPECT / PANEL_ASPECT
GRATICULE_LABEL_LAT = 55.0
GRATICULE_PARALLEL_EDGES = ("left", "top")
LAND_COLOR = "#ddd8c4"
SEA_COLOR = ac.NO_DATA_COLOR
COAST_STYLE = {"color": "black", "lw": 0.5}
BORDER_STYLE = {"color": "black", "lw": 0.3, "ls": (0, (4, 2))}
TRACK_LW = 1.6
TRACK_HALO_LW = 3.0
AIRCRAFT_FONTSIZE = 18
FLIGHT_LABEL_OFFSET_PT = (10.0, 7.0)
FLIGHT_LABEL_BOX_PT = (30.0, 11.0)
FLIGHT_LABEL_LINE_PT = 12.0
FLIGHT_LABEL_KW = {"fontsize": 10, "fontweight": "bold", "textcoords": "offset points", "ha": "left", "va": "bottom"}
FLIGHT_LABEL_HALO = 2.5
AIRPORT_MARKER = {"marker": "s", "ms": 6, "mfc": "white", "mec": "black", "mew": 1.0, "ls": "none"}
AIRPORT_LABEL_KW = {"fontsize": 9, "textcoords": "offset points", "ha": "right", "va": "top", "color": "black"}
AIRPORT_LABEL_OFFSET_PT = (-6.0, -5.0)
AIRPORT_ZORDER = 4.2
KEY_KW = {"loc": "lower left", "bbox_to_anchor": (0.045, 0.008), "fontsize": 10, "title_fontsize": 10,
          "alignment": "left", "handlelength": 1.6, "borderpad": 0.0, "labelspacing": 0.35, "frameon": False}
KEY_HALO = 2.5
CBAR_KW = {"location": "bottom", "shrink": 0.8, "aspect": 45, "pad": 0.01, "extend": "both"}
FIG_DPI = 110
FIG_SIZE_IN = (12.45, 14.8)
FPS = 24
NPROC = int(os.environ.get("AIRGLOW_FLIGHTS_NPROC", "32"))
OPTIONS = ("time", "flights")


def read_gps(flight):
    """GPS fixes (time, latitude, longitude, altitude_msl, speed_over_ground) of a flight with at least a GPS_MIN_FIX
    fix, in time order, from the GPS files of the camera system."""
    keys = ("time", "latitude", "longitude", "altitude_msl", "speed_over_ground", "fix_type")
    parts = {k: [] for k in keys}
    for path in sorted(glob.glob(f"{ac.RAW_DIR}/{flight}/gps/ALG-*.nc")):
        with netCDF4.Dataset(path) as nc:
            for k in keys:
                parts[k].append(np.ma.filled(nc[k][:].astype(float), np.nan))
    if not parts["time"]:
        raise SystemExit(f"{flight}: no GPS files in {ac.RAW_DIR}/{flight}/gps")
    gps = {k: np.concatenate(v) for k, v in parts.items()}
    ok = (gps["fix_type"] >= GPS_MIN_FIX) & np.isfinite(gps["latitude"]) & np.isfinite(gps["longitude"])
    order = np.argsort(gps["time"][ok], kind="stable")
    return {k: v[ok][order] for k, v in gps.items()}


def airborne_fixes(gps):
    """Indices of the first and last airborne GPS fix: ground speed above TAKEOFF_SPEED_MS or height more than
    AIRBORNE_HEIGHT_M above the parked position (median of the first or last PARKED_FIXES fixes)."""
    fast = gps["speed_over_ground"] > TAKEOFF_SPEED_MS
    start = np.nanmedian(gps["altitude_msl"][:PARKED_FIXES]) + AIRBORNE_HEIGHT_M
    end = np.nanmedian(gps["altitude_msl"][-PARKED_FIXES:]) + AIRBORNE_HEIGHT_M
    first = np.flatnonzero(fast | (gps["altitude_msl"] > start))[0]
    return first, np.flatnonzero(fast | (gps["altitude_msl"] > end))[-1]


def nearest_airport(lat, lon):
    """Name of the airport of AIRPORTS nearest to lat, lon [deg] and its distance [km]."""
    geod = Geod(ellps="WGS84")
    dist = {name: geod.inv(lon, lat, a[1], a[0])[2] / 1e3 for name, a in AIRPORTS.items()}
    name = min(dist, key=dist.get)
    return name, dist[name]


def flight_record(flight, gps):
    """Take-off and landing of a flight (first and last airborne GPS fix, airborne_fixes), their airports, and the
    airborne track every TRACK_DT_S in seconds since take-off, NaN rows across GPS gaps above TRACK_GAP_S."""
    i0, i1 = airborne_fixes(gps)
    takeoff, landing = gps["time"][i0], gps["time"][i1]
    t = gps["time"][i0:i1 + 1] - takeoff
    keep = np.union1d(np.flatnonzero(np.r_[True, np.diff(np.floor(t / TRACK_DT_S)) > 0]), [t.size - 1])
    t, lat, lon = t[keep], gps["latitude"][i0:i1 + 1][keep], gps["longitude"][i0:i1 + 1][keep]
    gap = np.flatnonzero(np.diff(t) > TRACK_GAP_S)
    t = np.insert(t, gap + 1, t[gap] + 0.5 * np.diff(t)[gap])
    lat, lon = np.insert(lat, gap + 1, np.nan), np.insert(lon, gap + 1, np.nan)
    origin, d_origin = nearest_airport(gps["latitude"][i0], gps["longitude"][i0])
    destination, d_destination = nearest_airport(gps["latitude"][i1], gps["longitude"][i1])
    return SimpleNamespace(flight=flight, color=flight_color(flight), takeoff=takeoff, duration=landing - takeoff,
                           origin=origin, origin_km=d_origin, destination=destination, destination_km=d_destination,
                           gps_span=(gps["time"][0], gps["time"][-1]),
                           track={"time": t, "latitude": lat, "longitude": lon})


def map_frame(records):
    """proj4 and extent [km] of the map: stereographic, centred on the latitude-longitude box of all airborne fixes;
    their box plus MARGIN_KM, widened to MAP_ASPECT."""
    lat = np.concatenate([F.track["latitude"] for F in records])
    lon = np.concatenate([F.track["longitude"] for F in records])
    ok = np.isfinite(lat) & np.isfinite(lon)
    lat, lon = lat[ok], lon[ok]
    lat0, lon0 = 0.5 * (lat.min() + lat.max()), 0.5 * (lon.min() + lon.max())
    proj4 = f"+proj=stere +lat_0={lat0:.2f} +lon_0={lon0:.2f} +k=1 +x_0=0 +y_0=0 +datum=WGS84 +units=m"
    x, y = Proj(proj4)(lon, lat)
    return proj4, ac.padded_extent(x, y, MARGIN_KM, MAP_ASPECT)


def land_path(proj4, extent):
    """Natural Earth land polygons that reach into the map, as one compound path in map coordinates [km]."""
    rings = ac.shape_lines(LAND_FILE, proj4, extent)
    return MplPath.make_compound_path(*(MplPath(r, closed=True) for r in rings if np.isfinite(r).all()))


def flight_layer(F, grid):
    """Mosaic patches of the level blocks of flight F in its window (j0, j1, i0, i1) of the map grid: per block the cell
    indices in the window and the perturbation, and the block times since take-off."""
    R = ac.load_reduced(ac.reduced_path(F.flight, ac.LAYER_HEIGHT_M))
    R.grid = grid
    patches = ac.block_patches(R, R.nav["time"].size - 1)
    keep = [b for b, (cells, _) in enumerate(patches) if cells.size]
    nx = grid[1].size
    j, i = np.divmod(np.concatenate([patches[b][0] for b in keep]), nx)
    j0, j1, i0, i1 = int(j.min()), int(j.max()) + 1, int(i.min()), int(i.max()) + 1
    local = []
    for b in keep:
        jj, ii = np.divmod(patches[b][0], nx)
        local.append((((jj - j0) * (i1 - i0) + ii - i0).astype(np.int32), patches[b][1]))
    F.window, F.patches, F.times = (j0, j1, i0, i1), local, R.nav["time"][keep] - F.takeoff
    F.blocks, F.level_blocks = R.nav["time"].size, len(keep)
    return F


def flight_color(flight):
    """Colour of a flight from FLIGHT_PALETTE by its number (WG02 first), wrapping around after the last."""
    return FLIGHT_PALETTE[(int(flight[2:]) - FIRST_FLIGHT_NUMBER) % len(FLIGHT_PALETTE)]


def available_flights(names=None):
    """Flights of airglow_cameras.flights() (or the given names) that have a reduced file."""
    names = names or ac.flights()
    return [f for f in names if os.path.exists(ac.reduced_path(f, ac.LAYER_HEIGHT_M))]


def settings(flights):
    """Flight records with their mosaic layers, map frame, grid, land, coast, borders, graticule and frame times."""
    start = wallclock.time()
    records = [flight_record(f, read_gps(f)) for f in flights]
    S = SimpleNamespace(flights=records)
    S.proj4, S.extent = map_frame(records)
    gx, gy = ac.mosaic_axes(S.extent, CELL_KM)
    S.grid = (S.proj4, gx, gy)
    S.land = land_path(S.proj4, S.extent)
    S.coast = ac.shape_lines(COAST_FILE, S.proj4, S.extent)
    S.borders = ac.shape_lines(ac.BORDER_FILE, S.proj4, S.extent)
    S.meridians, S.parallels = ac.graticule(S.proj4, S.extent)
    proj = Proj(S.proj4)
    S.airports = {name: np.array(proj(a[1], a[0])) / 1e3 for name, a in AIRPORTS.items()
                  if any(name in (F.origin, F.destination) for F in records)}
    print(f"[i] map {S.proj4}, extent {tuple(round(v, 1) for v in S.extent)} km, grid {gx.size} x {gy.size} cells of "
          f"{CELL_KM:g} km", flush=True)
    for F in records:
        x, y = proj(F.track["longitude"], F.track["latitude"])
        F.track_xy = np.column_stack([x, y]) / 1e3
        flight_layer(F, S.grid)
        print(f"[ok] {F.flight}: take-off {utc(F.takeoff)} at {F.origin} ({F.origin_km:.1f} km off), landing "
              f"{utc(F.takeoff + F.duration)} at {F.destination} ({F.destination_km:.1f} km off), "
              f"{elapsed_label(F.duration)} airborne; GPS {utc(F.gps_span[0])}-{utc(F.gps_span[1])}; "
              f"{F.blocks} blocks, {F.level_blocks} on the map from T + {elapsed_label(F.times[0])} to "
              f"T + {elapsed_label(F.times[-1])}; "
              f"window {F.window} ({wallclock.time() - start:.0f} s)", flush=True)
    n = int(np.ceil(max(F.duration for F in records) / FRAME_STEP_S)) + 1
    S.frame_time = np.arange(n) * FRAME_STEP_S
    return S


def utc(t):
    """UTC date and time of unix time t."""
    return datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def elapsed_label(seconds):
    """Elapsed time as h:mm."""
    minutes = int(round(seconds / 60.0))
    return f"{minutes // 60}:{minutes % 60:02d}"


def draw_layer(ax, S, F, mosaic, cmap, zorder):
    """Mosaic of flight F as painted so far, opaque, in the flight's window of the grid."""
    j0, j1, i0, i1 = F.window
    alpha = np.isfinite(mosaic).astype(float).reshape(j1 - j0, i1 - i0)
    if not alpha.any():
        return
    gx, gy, h = S.grid[1], S.grid[2], CELL_KM / 2.0
    ax.imshow(mosaic.reshape(j1 - j0, i1 - i0), cmap=cmap, vmin=-ac.ANOMALY_LIM_PCT, vmax=ac.ANOMALY_LIM_PCT,
              alpha=alpha, origin="lower", extent=(gx[i0] - h, gx[i1 - 1] + h, gy[j0] - h, gy[j1 - 1] + h),
              interpolation="antialiased", zorder=zorder)


def heading_on_panel(F, t):
    """Direction of flight as drawn [deg, counter-clockwise from +x]: the map heading with the panel's Y_SQUEEZE."""
    heading = np.radians(ac.heading_on_map(F, t))
    return float(np.degrees(np.arctan2(Y_SQUEEZE * np.sin(heading), np.cos(heading))))


def draw_flight(ax, F, t):
    """Track of flight F up to time t since take-off in its colour and, while airborne, the aircraft turned to its
    heading; returns the aircraft position [km] while airborne, else None."""
    k = int(np.searchsorted(F.track["time"], t, side="right"))
    if k < 1:
        return None
    airborne = t <= F.duration
    x, y = ac.aircraft_position(F, min(t, F.duration))
    shown = np.vstack([F.track_xy[:k], [x, y]]) if airborne else F.track_xy[:k]
    style = {"color": F.color, "lw": TRACK_LW, "halo": "black", "halo_lw": TRACK_HALO_LW}
    ac.draw_line(ax, shown, style, zorder=ac.TRACK_ZORDER)
    if airborne:
        plt_helper.draw_aircraft(ax, x, y, AIRCRAFT_FONTSIZE, color=F.color, rotation=heading_on_panel(F, t),
                                 zorder=ac.AIRCRAFT_ZORDER, path_effects=halo(ICON_HALO_LW, "black"))
        return x, y
    return None


def draw_flight_labels(ax, S, anchors):
    """Names of the airborne flights beside their aircraft (pairs of flight and position [km]); a name that would
    overlap the name of an earlier flight moves down by one line until it is free."""
    km_per_pt = (S.extent[1] - S.extent[0]) / (72.0 * FIG_SIZE_IN[0])
    w = FLIGHT_LABEL_BOX_PT[0] * km_per_pt
    h, line = (v * km_per_pt / Y_SQUEEZE for v in (FLIGHT_LABEL_BOX_PT[1], FLIGHT_LABEL_LINE_PT))
    placed = []
    for F, (x, y) in anchors:
        k = 0
        while any(abs(x - px) < w and abs(y - k * line - py) < h for px, py in placed):
            k += 1
        placed.append((x, y - k * line))
        offset = (FLIGHT_LABEL_OFFSET_PT[0], FLIGHT_LABEL_OFFSET_PT[1] - k * FLIGHT_LABEL_LINE_PT)
        ax.annotate(F.flight, (x, y), xytext=offset, color=F.color, zorder=ac.LABEL_ZORDER,
                    path_effects=halo(FLIGHT_LABEL_HALO, "black"), **FLIGHT_LABEL_KW)


def draw_airports(ax, S):
    """Departure airports: a marker and the name."""
    effects = halo(ac.GRATICULE_LABEL_HALO, "white")
    for name, (x, y) in S.airports.items():
        ax.plot(x, y, zorder=AIRPORT_ZORDER, **AIRPORT_MARKER)
        ax.annotate(name, (x, y), xytext=AIRPORT_LABEL_OFFSET_PT, path_effects=effects, zorder=ac.LABEL_ZORDER,
                    **AIRPORT_LABEL_KW)


def draw_key(ax, S):
    """Key of the flights without a frame: track colour, flight, date and take-off time (UTC)."""
    handles = [Line2D([], [], color=F.color, lw=TRACK_LW, path_effects=halo(TRACK_HALO_LW, "black")) for F in S.flights]
    labels = [f"{F.flight}   {datetime.fromtimestamp(F.takeoff, timezone.utc):%d %b   %H:%M}" for F in S.flights]
    key = ax.legend(handles, labels, title="take-off (UTC)", **KEY_KW)
    for text in [key.get_title(), *key.get_texts()]:
        text.set_path_effects(halo(KEY_HALO, SEA_COLOR))
    key.set_zorder(ac.LABEL_ZORDER)


def render_frame(S, n, mosaics, path):
    """Render and save frame n: land, sea, graticule, coast, the mosaics of all flights as painted so far (later
    flight on top), tracks, aircraft, airports, labels, the key and the colourbar."""
    t = S.frame_time[n]
    cmap = ac.image_cmap()
    fig, ax = plt.subplots(figsize=plt_helper.macro_block_figsize(*FIG_SIZE_IN, FIG_DPI), layout="constrained")
    ax.set_facecolor(SEA_COLOR)
    ax.add_patch(PathPatch(S.land, facecolor=LAND_COLOR, edgecolor="none", zorder=ac.GRATICULE_ZORDER - 1))
    ac.draw_graticule(ax, S, ac.GRATICULE_ZORDER, GRATICULE_LABEL_LAT, GRATICULE_PARALLEL_EDGES)
    ac.draw_coast(ax, S, COAST_STYLE, BORDER_STYLE)
    for k, (F, mosaic) in enumerate(zip(S.flights, mosaics)):
        draw_layer(ax, S, F, mosaic, cmap, k * 1e-3)
    anchors = [(F, draw_flight(ax, F, t)) for F in S.flights]
    draw_flight_labels(ax, S, [(F, xy) for F, xy in anchors if xy is not None])
    draw_airports(ax, S)
    ax.set_xlim(S.extent[0], S.extent[1])
    ax.set_ylim(S.extent[2], S.extent[3])
    ax.set_aspect(Y_SQUEEZE)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.minorticks_off()
    ax.grid(False)
    add_inset_label(ax, f"T + {elapsed_label(t)}", zorder=ac.LABEL_ZORDER)
    year = datetime.fromtimestamp(S.flights[0].takeoff, timezone.utc).year
    add_inset_label(ax, f"{CAMPAIGN} {year}", zorder=ac.LABEL_ZORDER, anchor=(0.5, 1.0))
    draw_key(ax, S)
    fig.colorbar(ScalarMappable(Normalize(-ac.ANOMALY_LIM_PCT, ac.ANOMALY_LIM_PCT), cmap), ax=ax, label=ac.CBAR_LABEL,
                 **CBAR_KW)
    fig.savefig(path, dpi=FIG_DPI)
    plt.close(fig)


def render_frames(S, frames, paths):
    """Render the given frames in increasing order; each flight's mosaic is painted block by block as time advances."""
    sizes = [(F.window[1] - F.window[0]) * (F.window[3] - F.window[2]) for F in S.flights]
    mosaics = [np.full(m, np.nan, dtype=np.float32) for m in sizes]
    done = [0] * len(S.flights)
    for n, path in zip(frames, paths):
        for k, (F, mosaic) in enumerate(zip(S.flights, mosaics)):
            upto = int(np.searchsorted(F.times, S.frame_time[n], side="right"))
            ac.paint(mosaic, F.patches, range(done[k], upto))
            done[k] = upto
        render_frame(S, n, mosaics, path)
        print(f"[ok] frame {n}", flush=True)


def frame_index(S, hmm):
    """Index of the frame nearest the elapsed time H:MM, else the middle frame."""
    if hmm is None:
        return S.frame_time.size // 2
    h, m = (int(v) for v in hmm.split(":"))
    return int(np.argmin(np.abs(S.frame_time - 3600.0 * h - 60.0 * m)))


def main():
    """airglow_flights_map.py [notest] [--time=H:MM] [--flights=WG02,WG03,...]: one test frame at the elapsed time H:MM
    into TEST_DIR, or with notest all frames and the mp4 in OUTDIR."""
    args = sys.argv[1:]
    opts, unknown = ac.command_options(args, ("notest",), OPTIONS)
    if unknown:
        raise SystemExit("usage: airglow_flights_map.py [notest] " + " ".join(f"[--{o}=...]" for o in OPTIONS))
    flights = available_flights(opts["flights"].split(",") if "flights" in opts else None)
    print(f"[i] flights with a reduced file: {', '.join(flights)}; without: "
          f"{', '.join(f for f in ac.flights() if f not in flights) or 'none'}", flush=True)
    S = settings(flights)
    print(f"[i] {S.frame_time.size} frames, T + 0:00 to T + {elapsed_label(S.frame_time[-1])}", flush=True)
    if "notest" not in args:
        n = frame_index(S, opts.get("time"))
        os.makedirs(TEST_DIR, exist_ok=True)
        tag = "" if "flights" not in opts else "_" + "_".join(flights)
        out = f"{TEST_DIR}/test_T{elapsed_label(S.frame_time[n]).replace(':', '')}{tag}.png"
        render_frames(S, [n], [out])
        print(f"[ok] {out}", flush=True)
        return
    outdir = OUTDIR if "flights" not in opts else f"{ac.OUTBASE}/{PLOT_NAME}_{'_'.join(flights)}"
    os.makedirs(outdir, exist_ok=True)
    plt_helper.clear_pngs(outdir)
    ac.render_parallel(functools.partial(render_frames, S), outdir, S.frame_time.size, NPROC)
    plt_helper.create_animation(outdir, fps=FPS)


if __name__ == "__main__":
    main()
