import datetime as dt
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import numpy as np
import xarray as xr

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import airglow_cameras as ac
import plt_helper
import satellite_maps as sm
import satellite_tb as st
from dyn_overview import FPS, OUTBASE, RUNDIR, draw_flight_marks, render_records, sim_reftime, utc_of, utc_stamp
from weather_map import (CLOUD_LABEL, CLOUD_TICKS_KM, PRECIP_LABEL, PRECIP_TICKS, WEATHER_LABEL, clean, draw_weather,
                         missing_fields, model_time_of, weather_settings)

plt.style.use(Path(__file__).with_name("latex_default.mplstyle"))

USAGE = ("satellite_clouds.py SIM [notest] [--times=HH:MM,...] [--margin=KM] [--instruments=viirs,slstr]: test "
         "frames at the given UTC times (default the last record) or, with notest, all frames and the mp4")
PLOT_NAME = "satellite_clouds"
OPTIONS = ("times", "margin", "instruments")
TIME_PATTERN = re.compile(r"([01]\d|2[0-3]):[0-5]\d")
TEST_TAG = "_test"
SLICES_FILE = "slices_z.nc"
TRACK_FILE = "track.nc"
MODEL_FIELD = "brightness_temperature"
TB_PANEL = "pmap"
WEATHER_PANEL = "weather"
MODEL_PANELS = (TB_PANEL, WEATHER_PANEL)
TB_PANEL_LABEL = "PMAP | emulated 10.8 $\\mu$m $T_B$ | {} UTC"
WEATHER_PANEL_LABEL = "PMAP | {} | {} UTC"
PASS_LABEL = "{} {} | {} UTC | {}"
LETTERS = "abcdefghijklmnopqrstuvwxyz"
MAP_MARGIN_KM = 50.0
FIG_DPI = 120
FRAME_WIDTH_PX = 1920
COLUMNS = 2
FIXED_WIDTH_IN = 0.38
FIXED_HEIGHT_IN = 0.35
STRIP_HEIGHT_IN = 0.75
STRIP_CBAR_BOX = (0.1, 0.7, 0.8, 0.18)
WEATHER_CBAR_BOXES = ((0.1, 0.7, 0.38, 0.18), (0.52, 0.7, 0.38, 0.18))
PRECIP_LABELLED = (0.01, 0.1, 1.0, 8.0)
CLOUD_EDGE_LABEL = "PMAP cloud edge {} UTC"
CLOUD_EDGE_LEGEND_KW = {**sm.MAP_LEGEND_KW, "frameon": True, "framealpha": 1.0, "facecolor": "white",
                        "edgecolor": "black"}
STRIP_LABEL_Y = -2.3
CLOUD_VAR = "cloud_top_temperature"
WEATHER_COAST_STYLE = {"color": "#7a5230", "lw": 0.6}
PANEL_PADS = {"w_pad": 0.02, "h_pad": 0.03, "wspace": 0.02, "hspace": 0.02}
DAY_S = 86400.0
NPROC = int(os.environ.get("SATELLITE_CLOUDS_NPROC", "32"))


def offset_text(seconds):
    """Signed distance of a pass from the frame time [s] (minus: the pass is earlier) as 'h min' text."""
    minutes = int(round(seconds / 60))
    sign = "-" if minutes < 0 else "+"
    h, m = divmod(abs(minutes), 60)
    return f"{sign}{h} h {m:02d} min" if h else f"{sign}{m} min"


def model_seconds(t0, when):
    """Model time [s] of the UTC datetime `when`, model time 0 being t0 (ISO string)."""
    return (when - dt.datetime.fromisoformat(t0)).total_seconds()


def run_days(t0, seconds):
    """UTC dates from the first to the last of the model times seconds [s]."""
    first, last = (dt.datetime.fromisoformat(t0) + dt.timedelta(seconds=float(s)) for s in (seconds[0], seconds[-1]))
    return [first.date() + dt.timedelta(days=n) for n in range((last.date() - first.date()).days + 1)]


def pass_items(key, days, F, t0):
    """Panel items of the passes of instrument key with data on the map of F: satellite, instrument, start, end and
    middle as model times [s], binned brightness temperature and extended ground track [km]."""
    name, project = st.instruments()[key].name, sm.projector(F)
    items = []
    for p in st.find_passes(key, days):
        xe, ye, tb = st.bin_pass(p, project, F.xlim, F.ylim)
        if not np.isfinite(tb).any():
            print(f"[i] left out {p['satellite']} {name} {p['start']:%H:%M}-{p['end']:%H:%M} UTC: no data on the map",
                  flush=True)
            continue
        items.append({"satellite": p["satellite"], "instrument": name,
                      **{k: model_seconds(t0, p[k]) for k in ("start", "end", "middle")},
                      "field": {"xe": xe, "ye": ye, "tb": tb.astype(np.float32)},
                      "track": st.extend_track(st.pass_track(p, project))})
    return items


def cloud_edges(items, path, times, records, x, y):
    """Adds to every pass item the smoothed cloud mask (CLOUD_VAR finite) of the complete record nearest to its middle,
    sampled at the bin centres of the pass (NaN where the pass has no data), and that record's model time [s]."""
    dx = float(x[1] - x[0])
    with xr.open_dataset(path, decode_times=False) as ds:
        for item in items:
            k = plt_helper.nearest_record(times, records, item["middle"])
            mask = np.isfinite(clean(ds[CLOUD_VAR].isel(time=k).values)).astype(float)
            cover = sm.smooth_cloud(mask, dx)
            field = item["field"]
            index = []
            for edges, coord in ((field["xe"], x), (field["ye"], y)):
                i = np.rint((0.5 * (edges[:-1] + edges[1:]) - coord[0]) / (coord[1] - coord[0])).astype(int)
                index.append(np.where((i >= 0) & (i < coord.size), i, -1))
            ix, iy = np.meshgrid(*index, indexing="ij")
            sampled = np.where((ix >= 0) & (iy >= 0), cover[np.maximum(ix, 0), np.maximum(iy, 0)], np.nan)
            item["cloud"] = {"cover": np.where(np.isfinite(field["tb"]), sampled, np.nan).astype(np.float32),
                             "time": float(times[k])}


def flight_track(sim):
    """Flown track of the run's track.nc for dyn_overview.draw_flight_marks (trk_t [s], trk_x, trk_y [m], trk_dt), or
    None for a run without one."""
    path = f"{RUNDIR}/{sim}/{TRACK_FILE}"
    if not os.path.exists(path):
        return None
    track = plt_helper.read_track(path)
    return SimpleNamespace(trk_t=track.trk_t, trk_x=track.trk_x, trk_y=track.trk_y,
                           trk_dt=float(np.median(np.diff(track.trk_t))))


def panel_grid(model_panels, instruments):
    """(key, row, column) of every panel in row-major order: the model panels down the left column, the instruments
    down the right one."""
    cells = [(k, r, 0) for r, k in enumerate(model_panels)] + [(k, r, 1) for r, k in enumerate(instruments)]
    return sorted(cells, key=lambda cell: cell[1:])


def stop(message):
    """End the script with a one-line message."""
    sys.exit(f"[x] {message}")


def parse_options(argv):
    """Options of the command line (USAGE): full render, times, margin [km] and instrument keys."""
    opts, unknown = ac.command_options(argv, ("notest",), OPTIONS)
    if unknown:
        stop(f"unknown argument {' '.join(unknown)}; usage: {USAGE}")
    registry = st.instruments()
    keys = tuple(opts["instruments"].split(",")) if "instruments" in opts else tuple(registry)
    if not keys or any(k not in registry for k in keys) or len(set(keys)) < len(keys):
        stop(f"--instruments must be distinct keys of {', '.join(registry)}")
    times = opts["times"].split(",") if "times" in opts else None
    if times is not None and not all(TIME_PATTERN.fullmatch(t) for t in times):
        stop(f"--times must be HH:MM,...; got {opts['times']}")
    try:
        margin = float(opts.get("margin", MAP_MARGIN_KM))
    except ValueError:
        stop("--margin must be a number of km")
    if margin < 0:
        stop("--margin must not be negative")
    return SimpleNamespace(full="notest" in argv, times=times, margin_km=margin, instruments=keys)


def check_run(sim):
    """Path of the run's slices_z.nc; stops when the run, its config or a 2D field (MODEL_FIELD, CLOUD_VAR) is missing."""
    folder = f"{RUNDIR}/{sim}"
    path = f"{folder}/{SLICES_FILE}"
    if not os.path.isdir(folder):
        stop(f"{sim}: no run folder {folder}")
    if not os.path.exists(path) or not os.path.exists(f"{folder}/{sm.RUN_CONFIG}"):
        stop(f"{sim}: the run folder has no {SLICES_FILE} or no {sm.RUN_CONFIG}")
    missing = missing_fields(path, (MODEL_FIELD, CLOUD_VAR))
    if missing:
        stop(f"{sim}: {SLICES_FILE} lacks the 2D fields {', '.join(missing)}")
    return path


def settings(sim, opt):
    """Everything the frames share: run, map frame and layers, clock, records, weather settings, panel grid and frame
    size, flown track and model grid, output name; and the pass items of the instruments."""
    path = check_run(sim)
    weather = weather_settings(sim)
    t0 = sim_reftime(sim)
    if t0 is None:
        stop(f"{sim}: its config has no reftime, so the UTC of model time 0 is unknown")
    with xr.open_dataset(path, decode_times=False) as ds:
        times = ds.time.values.astype(float)
        x, y = ds.x.values / 1e3, ds.y.values / 1e3
    records = plt_helper.complete_records(path, times)
    if records.size == 0:
        stop(f"{sim}: {SLICES_FILE} holds no complete record")
    days = run_days(t0, times[records])
    F = sm.run_frame(sim, opt.margin_km)
    items = {key: pass_items(key, days, F, t0) for key in opt.instruments}
    keys = [k for k in opt.instruments if items[k]]
    if not keys:
        folders = [f for k in opt.instruments for f in st.data_folders(k, days)] or ["none"]
        stop(f"{sim}: no pass of {', '.join(opt.instruments)} with data on the map "
             f"(data folders: {', '.join(folders)})")
    for key in keys:
        cloud_edges(items[key], path, times, records, x, y)
    rows = max(len(MODEL_PANELS), len(keys))
    width_in = FRAME_WIDTH_PX / FIG_DPI
    row_in = (width_in - FIXED_WIDTH_IN) / COLUMNS * sm.map_aspect(F)
    height_in = FIXED_HEIGHT_IN + rows * row_in + STRIP_HEIGHT_IN
    tags = ("" if opt.instruments == tuple(st.instruments()) else "_" + "_".join(opt.instruments))
    tags += "" if opt.margin_km == MAP_MARGIN_KM else f"_margin{opt.margin_km:g}"
    S = SimpleNamespace(sim=sim, path=path, times=times, records=records, frame=F, layers=sm.map_layers(F),
                        clock=SimpleNamespace(t0=t0, multi_day=len(days) > 1), weather=weather,
                        panels=panel_grid(MODEL_PANELS, keys), rows=rows, row_height_in=row_in,
                        figsize=plt_helper.macro_block_figsize(width_in, height_in, FIG_DPI),
                        flight=flight_track(sim), x=x, y=y, name=f"{PLOT_NAME}{tags}_{sim}")
    return S, items


def nearest_pass(items, t_s):
    """The pass item whose middle is nearest to model time t_s."""
    return min(items, key=lambda item: abs(item["middle"] - t_s))


def span_text(clock, item):
    """UTC span of a pass: its start as dyn_overview.utc_stamp (with the date for a run over several days), its end as
    HH:MM."""
    return f"{utc_stamp(clock, item['start'])}-{str(utc_of(clock, item['end']))[11:16]}"


def pass_label(clock, item, t_s):
    """Label of a satellite panel: satellite, instrument, UTC span and the signed distance of the pass middle from the
    frame time t_s."""
    return PASS_LABEL.format(item["satellite"], item["instrument"], span_text(clock, item),
                             offset_text(item["middle"] - t_s))


def model_field(S, dsz, k):
    """Model brightness temperature of record k of slices_z (dsz) averaged onto the map bins."""
    field = clean(dsz[MODEL_FIELD].isel(time=k).values)
    gx, gy = np.meshgrid(S.x, S.y, indexing="ij")
    xe, ye, tb = st.bin_pixels(gx.ravel(), gy.ravel(), field.ravel(), S.frame.xlim, S.frame.ylim)
    return {"xe": xe, "ye": ye, "tb": tb}


def frame_task(S, items, k, folder):
    """What a worker needs for the frame of record k: settings, record, its model time, output path and the nearest
    pass of every satellite panel (None for the model panels)."""
    t_s = float(S.times[k])
    return {"S": S, "k": int(k), "t": t_s, "path": f"{folder}/frame_{k:04d}.png",
            "items": [nearest_pass(items[p], t_s) if p in items else None for p, _, _ in S.panels]}


def draw_weather_field(ax, args):
    """weather_map.draw_weather for args = (weather settings, model time [s], slices_z, record) without its own coast
    and absorber edge (the panel draws the map's); returns the cloud and precipitation meshes."""
    W, t_s, dsz, k = args
    return draw_weather(ax, W, t_s, dsz, k, marks=False)


def strip_colorbar(fig, mesh, cax, label, **kwargs):
    """Horizontal colourbar of the strip with the baseline of its label at STRIP_LABEL_Y of the bar's height."""
    fig.colorbar(mesh, cax=cax, orientation="horizontal", **kwargs).set_label(label, va="baseline")
    cax.xaxis.set_label_coords(0.5, STRIP_LABEL_Y)


def add_colorbars(fig, cells, tb_mesh, weather_meshes):
    """Colourbars in the strip cells below the columns: cloud-top height and precipitation rate side by side under the
    left one, brightness temperature under the right one; all PRECIP_TICKS are ticks, PRECIP_LABELLED are labelled."""
    _, _, ticks = sm.tb_scale()
    cax, = plt_helper.cell_colorbar_axes(fig, cells[1], [STRIP_CBAR_BOX])
    strip_colorbar(fig, tb_mesh, cax, sm.TB_LABEL, ticks=ticks, extend="both")
    cax_cloud, cax_precip = plt_helper.cell_colorbar_axes(fig, cells[0], WEATHER_CBAR_BOXES)
    strip_colorbar(fig, weather_meshes[0], cax_cloud, CLOUD_LABEL, ticks=CLOUD_TICKS_KM, extend="max")
    strip_colorbar(fig, weather_meshes[1], cax_precip, PRECIP_LABEL, ticks=PRECIP_TICKS)
    cax_precip.set_xticklabels([f"{t:g}" if t in PRECIP_LABELLED else "" for t in PRECIP_TICKS])


def draw_panel(ax, S, key, item, dsz, k, t_s):
    """One panel of the frame: the model brightness temperature, the weather map or a satellite pass with its ground
    track, the flown track on the model panels; returns the panel label and the colour mesh."""
    stamp = utc_stamp(S.clock, t_s)
    if key == TB_PANEL:
        mesh, label = sm.draw_map(ax, S.frame, S.layers, model_field(S, dsz, k)), TB_PANEL_LABEL.format(stamp)
    elif key == WEATHER_PANEL:
        mesh = sm.draw_map(ax, S.frame, S.layers, (S.weather, t_s, dsz, k), draw=draw_weather_field,
                           coast=WEATHER_COAST_STYLE)
        label = WEATHER_PANEL_LABEL.format(WEATHER_LABEL, stamp)
    else:
        mesh, label = sm.draw_map(ax, S.frame, S.layers, item["field"]), pass_label(S.clock, item, t_s)
        sm.draw_ground_track(ax, item["track"], S.frame)
        field = item["field"]
        sm.draw_cloud_edge(ax, 0.5 * (field["xe"][:-1] + field["xe"][1:]), 0.5 * (field["ye"][:-1] + field["ye"][1:]),
                           item["cloud"]["cover"].T)
        legend = ax.legend([sm.line_handle(sm.MODEL_LINE_COLOR)],
                           [CLOUD_EDGE_LABEL.format(utc_stamp(S.clock, item["cloud"]["time"]))], **CLOUD_EDGE_LEGEND_KW)
        legend.get_frame().set_linewidth(plt_helper.LABEL_BOX_ROUND["lw"])
    if item is None and S.flight is not None:
        draw_flight_marks([ax], S.flight, t_s)
    return label, mesh


def render_frame(task):
    """Draw and save the frame of a task (frame_task): the panels on the two columns, the colourbar strip below them,
    degree labels on the outer edges and the panel labels; returns the record index."""
    S, t_s, k = task["S"], task["t"], task["k"]
    fig = plt.figure(figsize=S.figsize, dpi=FIG_DPI, layout="constrained")
    fig.get_layout_engine().set(**PANEL_PADS)
    gs = fig.add_gridspec(S.rows + 1, COLUMNS, height_ratios=(*(S.row_height_in,) * S.rows, STRIP_HEIGHT_IN))
    axes, labels, meshes = [], [], {}
    with xr.open_dataset(S.path, decode_times=False) as dsz:
        for (key, row, col), item in zip(S.panels, task["items"]):
            ax = fig.add_subplot(gs[row, col], sharex=axes[0] if axes else None, sharey=axes[0] if axes else None)
            label, meshes[key] = draw_panel(ax, S, key, item, dsz, k, t_s)
            axes.append(ax)
            labels.append(label)
    add_colorbars(fig, (gs[S.rows, 0], gs[S.rows, 1]), meshes[TB_PANEL], meshes[WEATHER_PANEL])
    occupied = {cell[1:] for cell in S.panels}
    for i, (ax, (_, row, col)) in enumerate(zip(axes, S.panels)):
        sm.set_degree_labels(ax, S.layers, col == 0, (row + 1, col) not in occupied)
        sm.label_panel(ax, LETTERS[i], labels[i])
    fig.savefig(task["path"], dpi=FIG_DPI)
    plt.close(fig)
    return k


def chosen_records(S, times):
    """Complete records nearest the HH:MM UTC times, each on the day of model time 0 or, if earlier than the run start,
    the day after."""
    seconds = [model_time_of(S.clock, hhmm) for hhmm in times]
    return [plt_helper.nearest_record(S.times, S.records, s + DAY_S if s < 0 else s) for s in seconds]


def describe(S, items):
    """Print the run, map, passes and layout."""
    F, first, last = S.frame, S.times[S.records[0]], S.times[S.records[-1]]
    print(f"[i] {S.sim}: model time 0 = {S.clock.t0} UTC, {S.records.size} complete records "
          f"{utc_stamp(S.clock, first)}-{utc_stamp(S.clock, last)} UTC", flush=True)
    print(f"[i] map {F.proj4}; x {F.xlim[0]:.1f}..{F.xlim[1]:.1f} km, y {F.ylim[0]:.1f}..{F.ylim[1]:.1f} km "
          f"(margin {F.margin_km:g} km); flown track: {'track.nc' if S.flight is not None else 'none'}", flush=True)
    for key, passes in items.items():
        spans = ", ".join(f"{p['satellite']} {span_text(S.clock, p)}" for p in passes)
        print(f"[i] {key}: {len(passes)} passes with data on the map: {spans or 'none'}", flush=True)
    w, h = (round(v * FIG_DPI) for v in S.figsize)
    grid = ", ".join(f"{LETTERS[i]} {key} (row {row + 1}, column {col + 1})"
                     for i, (key, row, col) in enumerate(S.panels))
    print(f"[i] panels {grid}; frame {w} x {h} px", flush=True)


def main():
    """satellite_clouds.py SIM [notest] [--times=HH:MM,...] [--margin=KM] [--instruments=KEY,...]: test frames into
    OUTBASE/<name>_test, or all frames and the mp4 into OUTBASE/<name> (USAGE)."""
    if len(sys.argv) < 2 or sys.argv[1].startswith("--") or sys.argv[1] == "notest":
        stop(f"usage: {USAGE}")
    sim = sys.argv[1]
    opt = parse_options(sys.argv[2:])
    S, items = settings(sim, opt)
    describe(S, items)
    folder = f"{OUTBASE}/{S.name}" + ("" if opt.full else TEST_TAG)
    os.makedirs(folder, exist_ok=True)
    if opt.full:
        frames = list(S.records)
        plt_helper.clear_pngs(folder)
    else:
        frames = chosen_records(S, opt.times) if opt.times else [int(S.records[-1])]
    print(f"[i] rendering {len(frames)} frame(s) into {folder}", flush=True)
    render_records(render_frame, [frame_task(S, items, k, folder) for k in frames], NPROC)
    if opt.full:
        plt_helper.create_animation(folder, fps=FPS)


if __name__ == "__main__":
    main()
