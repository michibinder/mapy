import glob
import os
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import numpy as np
import scipy.ndimage
import xarray as xr
import yaml

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap
from cmcrameri import cm as cmc

import cmaps
import plt_helper
from dyn_overview import (DEFAULT_T0_UTC, FIG_DPI, FIGBASE, FPS, ISOBAR_COLOR, OUTBASE, PRESSURE_SMOOTH_CELLS, RUNDIR,
                          SURFACE_LAYOUT_PADS, SURFACE_PANEL_W_IN, draw_flight_marks, draw_surface_marks, map_pressure,
                          open_slices, panel_label, panel_letter, render_records, sim_reftime, sponge_params,
                          static_field, surface_k, utc_of, utc_stamp, with_retries)

plt.style.use(Path(__file__).with_name("latex_default.mplstyle"))

NPROC = int(os.environ.get("CLOUD_NPROC", "32"))
FILL_LIMIT = 1.0e29
KELVIN = 273.15
FIG_MARGIN_IN = (0.9, 1.7)
CBAR_ROW_RATIO = 0.3
CBAR_BOX = (0.1, 0.25, 0.8, 0.5)
IR_RANGE_C = (-50.0, 10.0)
CLOUD_CMAP = LinearSegmentedColormap.from_list("cloud_top", ["0.98", "0.62"])
SEA_COLOR = "#c3d6e6"
LAND_COLOR = "#dcd3ba"
BASE_CMAP = ListedColormap([SEA_COLOR, LAND_COLOR])
WATER_PATH_LEVELS = np.array([0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0])
PRECIP_LEVELS = np.array([0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0])
COVER_LEVELS = np.linspace(0.0, 1.0, 11)
FLUX_LEVELS = np.arange(-800.0, 801.0, 100.0)
BLH_LEVELS = np.arange(0.0, 3.01, 0.25)
SNOW_SHARE = 0.5
SNOW_STYLE = {"colors": "black", "linewidths": 0.6, "linestyles": "solid"}
ISOBAR_LABEL_EVERY = 4
CAPE_CONTOUR_LEVELS = (25.0, 50.0, 100.0, 200.0)
CAPE_CONTOUR_COLORS = ("#e31a1c", "#c2185b", "#8e24aa", "#4a148c")
CAPE_CONTOUR_LW = 1.8
WEATHER_ISOBAR_STEP_HPA = 1.0
WEATHER_ISOBAR_MAJOR_EVERY = 5
WEATHER_ISOBAR_COLOR = "0.25"
WEATHER_ISOBAR_LW = (0.3, 0.7)
OROG_MASK_M = 500.0
WEATHER_LAND_M = 1.0
CAPE_SMOOTH_CELLS = 12.0
CAPE_LABEL_FONTSIZE = 7.5
CAPE_FIELD = "sbcape"
WEATHER_LABEL = "clouds, precipitation, CAPE (hourly, interpolated)"
WEATHER_LABEL_NO_CAPE = "clouds, precipitation"
WEATHER_FIG_WIDTH_IN = 7.5
WEATHER_FIG_EXTRA_IN = (1.0, 1.6)
PRECIP_LABEL = r"precipitation rate / mm$\,$h$^{-1}$"
CLOUD_VARS = ("cloud_top_temperature", "surface_temperature", "liquid_water_path", "ice_water_path",
              "surface_precipitation", "snowfall", "total_cloud_cover", "surface_sensible_heat_flux",
              "surface_latent_heat_flux", "boundary_layer_height", "sea_level_pressure")


def clean(a):
    """Float array with the cube's fill values (1e30) and non-finite values set to NaN."""
    a = np.asarray(a, dtype=float)
    return np.where(np.isfinite(a) & (np.abs(a) < FILL_LIMIT), a, np.nan)


def read_record(path, it):
    """The 2D fields of cube record `it` (cleaned) and the static land mask (zorog > 1 m) as a dict."""
    with xr.open_dataset(path, decode_times=False) as ds:
        out = {v: clean(ds[v].isel(time=it).values) for v in CLOUD_VARS}
        out["land"] = (ds.zorog.isel(time=it).values > 1.0).astype(float)
        out["zorog"] = ds.zorog.isel(time=it).values
    return out


def cape_index(sim):
    """Sorted (model time [s], path) of the run's hourly CAPE files in FIGBASE."""
    out = []
    for path in glob.glob(f"{FIGBASE}/cape_cin_{sim}/cape_cin_t*utc_{sim}.nc"):
        with xr.open_dataset(path) as ds:
            out.append((float(ds.attrs["model_time_s"]), path))
    return sorted(out)


def weather_settings(sim):
    """Run-derived settings without the track: cube path, grid [km], frames, UTC origin, absorber widths, domain edges
    and the CAPE files."""
    path = f"{RUNDIR}/{sim}/cube_0.nc"
    with xr.open_dataset(path, decode_times=False) as ds:
        times = ds.time.values
        x, y = ds.x.values / 1e3, ds.y.values / 1e3
    frames = plt_helper.complete_records(path, times)
    cfg = yaml.safe_load(open(f"{RUNDIR}/{sim}/config.yml"))
    S = SimpleNamespace(sim=sim, cube=path, times=times, frames=frames, x=x, y=y,
                        t0=sim_reftime(sim) or DEFAULT_T0_UTC, sponge=sponge_params(sim),
                        domain_x=np.array([cfg["xmin"], cfg["xmax"]]) / 1e3,
                        domain_y=np.array([cfg["ymin"], cfg["ymax"]]) / 1e3, has_track=False, cape=cape_index(sim))
    days = {str(utc_of(S, times[it]))[:10] for it in (frames[0], frames[-1])}
    S.multi_day = len(days) > 1
    if not S.cape:
        print(f"[i] no CAPE files in {FIGBASE}/cape_cin_{sim}: no CAPE contours", flush=True)
    return S


def cloud_settings(sim):
    """weather_settings plus the flight track when the run has one."""
    S = weather_settings(sim)
    track = f"{RUNDIR}/{sim}/track.nc"
    if os.path.exists(track):
        S.__dict__.update(plt_helper.read_track(track).__dict__)
        S.trk_dt = float(np.median(np.diff(S.trk_t)))
        S.has_track = True
    return S


def log_norm(levels, cmap):
    """Colour step per interval for the levels, white below the first one."""
    return BoundaryNorm(levels, cmap.N, extend="max")


def draw_common(ax, S, r, base=None, coast=None, isobar_labels=True, isobars=True):
    """draw_surface_marks for a cube record r: coastline of `base` = (x, y, land) if given, else of r; isobars (labelled
    unless `isobar_labels` is False; none unless `isobars`); absorber edges of the domain; limits of the cube."""
    slp = scipy.ndimage.gaussian_filter(r["sea_level_pressure"] / 100.0, PRESSURE_SMOOTH_CELLS) if isobars else None
    draw_surface_marks(ax, S.x, S.y, slp, (S.x, S.y, r["land"]) if base is None else base,
                       (S.domain_x, S.domain_y, S.sponge), ISOBAR_LABEL_EVERY if isobar_labels else None, ISOBAR_COLOR,
                       coast)


def draw_base(ax, x, y, land):
    """Sea and land in two quiet pale tones from the land mask (1 over land)."""
    ax.pcolormesh(x, y, land.T, cmap=BASE_CMAP, vmin=0.0, vmax=1.0, rasterized=True)


def draw_cloud_top(ax, S, r):
    """Cloud-top temperature [deg C] in light greys (cold tops lighter), only where a column has cloud."""
    return ax.pcolormesh(S.x, S.y, (r["cloud_top_temperature"] - KELVIN).T, cmap=CLOUD_CMAP, vmin=IR_RANGE_C[0],
                         vmax=IR_RANGE_C[1], rasterized=True)


def panel_cloud_top(ax, S, r):
    """Cloud-top temperature [deg C] in light greys (cold bright) over the sea and land tones."""
    draw_base(ax, S.x, S.y, r["land"])
    return draw_cloud_top(ax, S, r)


def panel_water_path(ax, S, r):
    """Liquid plus ice water path [kg m-2] on logarithmic levels."""
    cmap = cmc.devon_r.with_extremes(under="white")
    return ax.pcolormesh(S.x, S.y, (r["liquid_water_path"] + r["ice_water_path"]).T, cmap=cmap,
                         norm=log_norm(WATER_PATH_LEVELS, cmap), rasterized=True)


def panel_precip(ax, S, r, under="white", snow=True):
    """Precipitation rate [mm h-1] on logarithmic levels (colour `under` below the lowest); with `snow` the contour
    where snow is at least SNOW_SHARE of it."""
    cmap = cmc.navia_r.with_extremes(under=under)
    rate = r["surface_precipitation"] * 3600.0
    pc = ax.pcolormesh(S.x, S.y, rate.T, cmap=cmap, norm=log_norm(PRECIP_LEVELS, cmap), rasterized=True)
    share = np.where(rate > PRECIP_LEVELS[0], r["snowfall"] * 3600.0 / np.maximum(rate, 1e-12), np.nan)
    if snow and np.nanmax(share, initial=0.0) > SNOW_SHARE > np.nanmin(share, initial=1.0):
        ax.contour(S.x, S.y, np.nan_to_num(share).T, levels=[SNOW_SHARE], **SNOW_STYLE)
    return pc


def panel_cover(ax, S, r):
    """Total cloud cover (0..1) in grey."""
    return ax.pcolormesh(S.x, S.y, r["total_cloud_cover"].T, cmap="gray_r", vmin=0.0, vmax=1.0, rasterized=True)


def panel_heat_flux(ax, S, r):
    """Upward turbulent heat flux, -(sensible + latent) [W m-2], diverging around zero."""
    cmap = cmaps.get_vik_white_cmap()
    flux = -(r["surface_sensible_heat_flux"] + r["surface_latent_heat_flux"])
    return ax.pcolormesh(S.x, S.y, flux.T, cmap=cmap, norm=BoundaryNorm(FLUX_LEVELS, cmap.N, extend="both"),
                         rasterized=True)


def panel_blh(ax, S, r):
    """Boundary-layer height [km]."""
    cmap = cmc.batlow
    return ax.pcolormesh(S.x, S.y, r["boundary_layer_height"].T / 1e3, cmap=cmap,
                         norm=BoundaryNorm(BLH_LEVELS, cmap.N, extend="max"), rasterized=True)


def cape_at(S, tval):
    """Surface-based CAPE [J kg-1] at model time tval: the two hourly files that bracket it blended linearly (the nearest
    one outside their range), lightly smoothed; (x [km], y [km], field) or None without CAPE files."""
    if not S.cape:
        return None
    times = np.array([t for t, _ in S.cape])
    k = int(np.clip(np.searchsorted(times, tval) - 1, 0, max(times.size - 2, 0)))
    pair = S.cape[k:k + 2]
    weight = 0.0 if len(pair) == 1 else float(np.clip((tval - pair[0][0]) / (pair[1][0] - pair[0][0]), 0.0, 1.0))
    fields = []
    for _, path in pair:
        with xr.open_dataset(path) as ds:
            fields.append(ds[CAPE_FIELD].values.astype(float))
            x, y = ds.x.values / 1e3, ds.y.values / 1e3
    field = fields[0] if len(fields) == 1 else (1.0 - weight) * fields[0] + weight * fields[1]
    return x, y, scipy.ndimage.gaussian_filter(np.nan_to_num(field), CAPE_SMOOTH_CELLS)


def surface_pressure_terrain(dsz, it):
    """Sea-level pressure [hPa] of slices_z record `it` (lowest level reduced from its physical height to z = 0) and the
    height [m] of that level."""
    kz = surface_k(dsz)
    return map_pressure(dsz, it, kz, True), static_field(dsz.zcr.isel(z=kz)).values


def draw_dense_isobars(ax, dsz, it):
    """Sea-level pressure of the whole domain every WEATHER_ISOBAR_STEP_HPA, thin, every WEATHER_ISOBAR_MAJOR_EVERY-th line
    thicker and labelled; masked where the terrain is above OROG_MASK_M."""
    slp, terr = surface_pressure_terrain(dsz, it)
    slp = np.where(terr > OROG_MASK_M, np.nan, scipy.ndimage.gaussian_filter(slp, PRESSURE_SMOOTH_CELLS))
    if not np.isfinite(slp).any():
        return
    step = WEATHER_ISOBAR_STEP_HPA
    levels = np.arange(np.ceil(np.nanmin(slp) / step), np.floor(np.nanmax(slp) / step) + 1) * step
    ratio = levels / (step * WEATHER_ISOBAR_MAJOR_EVERY)
    major = np.isclose(ratio, np.round(ratio))
    x, y = dsz.x.values / 1e3, dsz.y.values / 1e3
    for sel, lw in ((~major, WEATHER_ISOBAR_LW[0]), (major, WEATHER_ISOBAR_LW[1])):
        if sel.any():
            cs = ax.contour(x, y, slp.T, levels=levels[sel], colors=WEATHER_ISOBAR_COLOR, linewidths=lw)
            if sel is major:
                ax.clabel(cs, fontsize=6, fmt="%.0f", colors=WEATHER_ISOBAR_COLOR)


def draw_weather(ax, S, tval, dsz, it, coast=None):
    """Weather map at model time tval on slices_z (`dsz`, record `it`): land tones, clouds and precipitation of the
    nearest cube record, CAPE, dense isobars, coast, absorbers; returns the precipitation mesh and whether CAPE is drawn."""
    r = read_record(S.cube, plt_helper.nearest_record(S.times, S.frames, tval))
    terr = static_field(dsz.zcr.isel(z=surface_k(dsz))).values
    base = (dsz.x.values / 1e3, dsz.y.values / 1e3, (terr > WEATHER_LAND_M).astype(float))
    draw_base(ax, *base)
    draw_cloud_top(ax, S, r)
    pc = panel_precip(ax, S, r, under=(0.0, 0.0, 0.0, 0.0), snow=False)
    cape = cape_at(S, tval)
    if cape is not None and cape[2].max() > CAPE_CONTOUR_LEVELS[0]:
        cs = ax.contour(*cape[:2], cape[2].T, levels=CAPE_CONTOUR_LEVELS, colors=CAPE_CONTOUR_COLORS,
                        linewidths=CAPE_CONTOUR_LW)
        ax.clabel(cs, fontsize=CAPE_LABEL_FONTSIZE, fmt="%.0f")
    draw_dense_isobars(ax, dsz, it)
    draw_common(ax, S, r, base, coast, isobars=False)
    ax.set_xlim(base[0][0], base[0][-1])
    ax.set_ylim(base[1][0], base[1][-1])
    return pc, cape is not None


def panels():
    """Drawing function, label, colourbar label and colourbar ticks of the six panels of a frame."""
    return (
        (panel_cloud_top, "cloud-top $T$", r"cloud-top $T$ / $^\circ$C", None),
        (panel_water_path, "LWP + IWP", r"liquid + ice water path / kg$\,$m$^{-2}$", WATER_PATH_LEVELS),
        (panel_precip, "precipitation", r"precipitation rate / mm$\,$h$^{-1}$", PRECIP_LEVELS),
        (panel_cover, "cloud cover", "total cloud cover", COVER_LEVELS[::2]),
        (panel_heat_flux, "heat flux", r"$-(H+LE)$ / W$\,$m$^{-2}$", FLUX_LEVELS[::2]),
        (panel_blh, "BL height", "boundary-layer height / km", BLH_LEVELS[::2]),
    )


def model_time_of(S, hhmm):
    """Model time [s] of HH:MM UTC on the day of model time 0."""
    return plt_helper.seconds_on_day(hhmm, 0.0, S.t0)


def render_weather_panel(S, hhmm, outdir):
    """Save the weather panel alone at HH:MM UTC to outdir/weather_panel_t<HHMM>utc_<SIM>.png; returns the path."""
    tval = model_time_of(S, hhmm)
    dsz = open_slices(S.sim)[0]
    times = dsz.time.values
    it = plt_helper.nearest_record(times, plt_helper.complete_records(f"{RUNDIR}/{S.sim}/slices_z.nc", times), tval)
    aspect = (dsz.y.values[-1] - dsz.y.values[0]) / (dsz.x.values[-1] - dsz.x.values[0])
    size = (WEATHER_FIG_WIDTH_IN + WEATHER_FIG_EXTRA_IN[0], WEATHER_FIG_WIDTH_IN * aspect + WEATHER_FIG_EXTRA_IN[1])
    fig, ax = plt.subplots(figsize=plt_helper.macro_block_figsize(*size, FIG_DPI), layout="constrained")
    fig.get_layout_engine().set(**SURFACE_LAYOUT_PADS)
    pc, has_cape = draw_weather(ax, S, tval, dsz, it)
    ax.set_aspect("equal")
    panel_letter(ax, "a")
    panel_label(ax, (WEATHER_LABEL if has_cape else WEATHER_LABEL_NO_CAPE) + f"  |  {hhmm} UTC")
    ax.set_xlabel("x / km")
    ax.set_ylabel("y / km")
    fig.colorbar(pc, ax=ax, orientation="horizontal", shrink=0.8, ticks=PRECIP_LEVELS, label=PRECIP_LABEL)
    path = f"{outdir}/weather_panel_t{hhmm.replace(':', '')}utc_{S.sim}.png"
    fig.savefig(path, dpi=FIG_DPI)
    plt.close(fig)
    dsz.close()
    return path


def render_frame(args):
    """Render and save one 2 x 3 frame; args = (record index, output dir, settings)."""
    it, outdir, S = args
    r = read_record(S.cube, it)
    tval = float(S.times[it])
    aspect = (S.y[-1] - S.y[0]) / (S.x[-1] - S.x[0])
    size = plt_helper.macro_block_figsize(3 * SURFACE_PANEL_W_IN + FIG_MARGIN_IN[0],
                                          2 * SURFACE_PANEL_W_IN * aspect + FIG_MARGIN_IN[1], FIG_DPI)
    fig = plt.figure(figsize=size, constrained_layout=True)
    fig.get_layout_engine().set(**SURFACE_LAYOUT_PADS)
    gs = fig.add_gridspec(4, 3, height_ratios=[CBAR_ROW_RATIO, 1.0, 1.0, CBAR_ROW_RATIO])
    axes = []
    for n, (draw, label, cb_label, ticks) in enumerate(panels()):
        row, col = divmod(n, 3)
        ax = fig.add_subplot(gs[1 + row, col], sharex=axes[0] if axes else None, sharey=axes[0] if axes else None)
        axes.append(ax)
        pc = draw(ax, S, r)
        draw_common(ax, S, r)
        panel_letter(ax, "abcdef"[n])
        panel_label(ax, label + (f"  |  {utc_stamp(S, tval)} UTC" if n == 0 else ""))
        ax.tick_params(labelbottom=row == 1, labelleft=col == 0)
        if row == 1:
            ax.set_xlabel("x / km")
        if col == 0:
            ax.set_ylabel("y / km")
        cax = plt_helper.cell_colorbar_axes(fig, gs[3 if row else 0, col], (CBAR_BOX,))[0]
        cb = fig.colorbar(pc, cax=cax, orientation="horizontal", label=cb_label,
                          ticks=None if ticks is None else ticks, extend="both" if n in (0, 4) else None)
        if not row:
            cb.ax.xaxis.set_ticks_position("top")
            cb.ax.xaxis.set_label_position("top")
    if S.has_track:
        draw_flight_marks(axes, S, tval)
    fig.savefig(f"{outdir}/frame_{it:04d}.png", dpi=FIG_DPI)
    plt.close(fig)
    return it


def main():
    """cloud_overview.py SIM [notest]: test frame (last complete record), or all frames + mp4;
    cloud_overview.py SIM --weather-panel=HH:MM: the weather panel alone at that UTC time in FIGBASE/weather_panel_<SIM>/."""
    sim = sys.argv[1]
    panel = [a.split("=", 1)[1] for a in sys.argv[2:] if a.startswith("--weather-panel=")]
    if panel:
        outdir = f"{FIGBASE}/weather_panel_{sim}"
        os.makedirs(outdir, exist_ok=True)
        print(f"[ok] {render_weather_panel(with_retries(weather_settings, sim), panel[0], outdir)}", flush=True)
        return
    full = "notest" in sys.argv[2:]
    outdir = f"{OUTBASE}/cloud_overview_{sim}"
    os.makedirs(outdir, exist_ok=True)
    S = with_retries(cloud_settings, sim)
    print(f"[i] T0 {S.t0}; {len(S.frames)} complete cube records; track {'yes' if S.has_track else 'no'}; "
          f"sponges wx={S.sponge['wx']/1e3:.1f} km wy={S.sponge['wy']/1e3:.1f} km", flush=True)
    frames = S.frames if full else [S.frames[-1]]
    if full:
        plt_helper.clear_pngs(outdir)
    render_records(render_frame, [(it, outdir, S) for it in frames], NPROC)
    if full:
        plt_helper.create_animation(outdir, fps=FPS)


if __name__ == "__main__":
    main()
