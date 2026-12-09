import argparse
from pathlib import Path
from types import SimpleNamespace

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from cmcrameri import cm as cmc
from matplotlib.colors import BoundaryNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

import cmaps
import coral_epot
import coral_jawara_hours
import coral_jawara_season as season
import dyn_overview
import jawara_column
import mw_propagation as mw
import plt_helper

ROOT = Path(__file__).resolve().parents[2]
OUTDIR = ROOT / "mapy/data/figures/coral_jawara_night"
STYLE = Path(__file__).with_name("latex_default.mplstyle")
DEFAULT_TPRIME_PRODUCT = "T15"
DEFAULT_EP_PRODUCT = "T60"
DEFAULT_CUTOFF_KM = 20.0
AXIS_MARGIN = np.timedelta64(3, "h")
Z_TOP_KM = 100.0
TPRIME_FROM_K = 0.5
TPRIME_CLIM_K = 16.0
EP_EDGES = 10.0 ** np.arange(0.0, 3.01, 0.25)
EP_TICKS = (1.0, 10.0, 100.0, 1000.0)
EP_CMAP = cmc.lajolla_r
LAYER_CMAP = cmc.batlow
U_EDGES = np.arange(-120.0, 120.1, 10.0)
U_TICKS = np.arange(-120.0, 120.1, 40.0)
V_EDGES = np.arange(-60.0, 60.1, 5.0)
V_TICKS = np.arange(-60.0, 60.1, 20.0)
TIDE_STEP_MS = 10.0
TIDE_LEVELS = np.concatenate([np.arange(-100.0, 0.0, TIDE_STEP_MS), np.arange(TIDE_STEP_MS, 100.1, TIDE_STEP_MS)])
MINIMUM_MAX_JUMP_KM = 10.0
ZERO_V_COLOR = "0.45"
HOUR_TICK_MAX_INTERVALS = 9
LABEL_HEADROOM = 0.45
LEGEND_FOOTROOM = 0.3
FIGSIZE = (15.0, 12.0)
COLORBAR_WIDTH = 0.025
DPI = 200


def night_dates(t0, t1):
    """Date(s) of the night as '16/17 Jun 2018'."""
    d0, d1 = (np.datetime64(t, "D").item() for t in (t0, t1))
    if d0 == d1:
        return f"{d0.day} {d1:%b %Y}"
    if d0.month == d1.month:
        return f"{d0.day}/{d1.day} {d1:%b %Y}"
    return f"{d0.day} {d0:%b}/{d1.day} {d1:%b %Y}"


def km(values_m):
    """Metres to kilometres, inf to NaN so that open values are not drawn."""
    values = np.asarray(values_m, dtype=float) / 1e3
    return np.where(np.isinf(values), np.nan, values)


def axis_range(t0, t1):
    """Lidar window widened by AXIS_MARGIN on both sides and rounded outward to full hours."""
    lo = (t0 - AXIS_MARGIN).astype("datetime64[h]")
    hi = (t1 + AXIS_MARGIN).astype("datetime64[h]")
    hi = hi if hi == t1 + AXIS_MARGIN else hi + np.timedelta64(1, "h")
    return lo.astype(t0.dtype), hi.astype(t0.dtype)


def with_tprime(ds):
    """Profile times of a night_products Dataset that hold any T'."""
    return ds.time.values[np.isfinite(ds.tprime.values).any(axis=1)]


def lidar_fields(stem, tprime_product, ep_product, cutoff_m):
    """T' of one product and single-profile Ep above noise of another; a reason string if either holds nothing."""
    tp = coral_epot.night_products(stem, tprime_product, cutoff_m, dt_s=0.0)
    ep = coral_epot.night_products(stem, ep_product, cutoff_m, dt_s=0.0)
    ep_shown = coral_epot.above_noise(ep.ep.values, ep.ep.values, ep.ep_noise.values)
    if not np.isfinite(tp.tprime.values).any():
        return f"no T' in {tprime_product}"
    if not np.isfinite(ep_shown).any():
        return f"no Ep above noise in {ep_product}"
    hours_e, ep_hourly = coral_epot.hourly(coral_epot.layer_means(ep_shown, ep.z.values), ep.time.values)
    if not np.isfinite(ep_hourly).any():
        return f"no hourly layer Ep above noise in {ep_product}"
    seen = np.sort(np.concatenate([with_tprime(tp), with_tprime(ep)]))
    return dict(stem=stem, tprime_product=tprime_product, ep_product=ep_product, cutoff_m=cutoff_m,
                t0=seen[0], t1=seen[-1], tp_times=tp.time.values, tp_z=tp.z.values, tprime=tp.tprime.values,
                ep_times=ep.time.values, ep_z=ep.z.values, ep=ep_shown, hours_e=hours_e, ep_hourly=ep_hourly)


def assemble(stem, tprime_product, ep_product, cutoff_m):
    """Every field the panels draw as one namespace, or a reason string when the night cannot be drawn."""
    lidar = lidar_fields(stem, tprime_product, ep_product, cutoff_m)
    if isinstance(lidar, str):
        return lidar
    x0, x1 = axis_range(lidar["t0"], lidar["t1"])
    jw = jawara_column.load_window(jawara_column.OUT, x0, x1)
    times = jw.time.values
    night = (times >= lidar["t0"]) & (times <= lidar["t1"])
    if not night.any():
        return "no JAWARA hour inside the lidar window"
    return SimpleNamespace(**lidar, x0=x0, x1=x1, wind=coral_jawara_hours.wind_diagnostics(jw), times=times,
                           night=night)


def layer_colors():
    """Colour of each Ep layer: the batlow colour of its mid-height."""
    return [LAYER_CMAP(0.5 * (lo + hi) / Z_TOP_KM) for lo, hi in coral_epot.LAYERS_KM]


def time_axis(ax, t0, t1, label):
    """Two-digit UTC hour ticks between t0 and t1 at the step plt_helper.tick_step picks; labels only if label."""
    span_h = (t1 - t0) / np.timedelta64(1, "h")
    step = int(plt_helper.tick_step(span_h, dyn_overview.HOUR_TICK_STEPS_H, HOUR_TICK_MAX_INTERVALS))
    ax.xaxis.set_major_locator(mdates.HourLocator(byhour=range(0, 24, step)))
    ax.xaxis.set_minor_locator(mdates.HourLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H"))
    ax.set_xlim(t0, t1)
    if label:
        ax.set_xlabel("UTC / h")
    else:
        ax.tick_params(labelbottom=False)


def height_axis(ax, label):
    """Height axis 0 to Z_TOP_KM; tick labels and the axis label only if label (outer left column)."""
    ax.set_ylim(0.0, Z_TOP_KM)
    if label:
        ax.set_ylabel("z / km")
    else:
        ax.tick_params(labelleft=False)


def colorbar_axes(fig, cell):
    """Colourbar axes of CBAR_SHRINK of a grid cell's height, centred in it."""
    slot = fig.add_subplot(cell)
    slot.axis("off")
    return slot.inset_axes([0.0, 0.5 * (1.0 - season.CBAR_SHRINK), 1.0, season.CBAR_SHRINK])


def time_height(D, field):
    """Matplotlib date numbers, heights in km and the transposed (z, time) array of a JAWARA field."""
    return mdates.date2num(D.times), D.wind.z.values / 1e3, np.asarray(field).T


def zonal_lines(ax, D):
    """Bold u = 0 contour and the dashed height of the u minimum above the jet, both with a white halo."""
    (_, _, critical_width, _), (_, minimum_style, minimum_width, _) = season.ZONAL_LINES
    halo = season.level_halo()
    cs = ax.contour(*time_height(D, D.wind.u.values), levels=[0.0], colors="black", linewidths=critical_width)
    cs.set(path_effects=halo)
    heights = km(D.wind.zonal_minimum_level.values)
    times, heights = coral_jawara_hours.broken_at_jumps(D.times, heights, MINIMUM_MAX_JUMP_KM, measured=heights)
    ax.plot(times, heights, color="black", lw=minimum_width, ls=minimum_style, path_effects=halo)


def window_lines(ax, D):
    """Thin vertical lines at the start and end of the lidar window."""
    for edge in (D.t0, D.t1):
        ax.axvline(edge, color="black", lw=0.7)


def plot_tprime(ax, cax, D):
    """Panel a: lidar T'(t, z) with the zonal lines and the legend of the lines of a to d and f."""
    scale, ticks, fmt = dyn_overview.tprime_scale(SimpleNamespace(t_doubling_from=TPRIME_FROM_K, t_clim=TPRIME_CLIM_K))
    mesh = ax.pcolormesh(D.tp_times, D.tp_z / 1e3, D.tprime.T, cmap=cmaps.get_wave_cmap(), rasterized=True, **scale)
    zonal_lines(ax, D)
    handles = [*season.level_handles(), Line2D([], [], color="black", lw=0.7)]
    labels = [r"$u = 0$ (critical level, wave vector to the west)", r"height of the $u$ minimum above the jet",
              "lidar window"]
    ax.legend(handles, labels, loc="lower center", ncol=2, fontsize=8, handlelength=2.4, columnspacing=1.2,
              framealpha=0.9)
    ax.figure.colorbar(mesh, cax=cax, location="left", label=r"$T'$ / K", ticks=ticks, format=fmt, extend="both")
    plt_helper.add_inset_label(ax, f"CORAL {D.tprime_product} $T'$, cutoff {D.cutoff_m / 1e3:g} km, "
                                   f"{night_dates(D.t0, D.t1)}")
    plt_helper.add_panel_label(ax, "a")


def plot_energy(ax, cax, D):
    """Panel c: Ep(t, z) of single lidar profiles above noise, with the zonal lines."""
    norm = BoundaryNorm(EP_EDGES, EP_CMAP.N, extend="both")
    mesh = ax.pcolormesh(D.ep_times, D.ep_z / 1e3, D.ep.T, cmap=EP_CMAP, norm=norm, rasterized=True)
    zonal_lines(ax, D)
    cbar = ax.figure.colorbar(mesh, cax=cax, location="left", label=r"$E_p$ / J$\,$kg$^{-1}$", extend="both")
    season.finish_colorbar(cbar, EP_TICKS, [f"{t:g}" for t in EP_TICKS])
    plt_helper.add_inset_label(ax, f"CORAL {D.ep_product} $E_p$ of single profiles above noise")
    plt_helper.add_panel_label(ax, "c")


def plot_wind_component(ax, cax, D, name, edges, ticks, letter):
    """Panels b and d: one JAWARA wind component with contours of its tidal part."""
    full = D.wind[name].values
    filled = ax.contourf(*time_height(D, full), levels=edges, cmap=cmaps.get_vik_white_cmap(), extend="both")
    ax.contour(*time_height(D, full - D.wind[f"{name}_free"].values), levels=TIDE_LEVELS, colors="black",
               linewidths=0.6)
    window_lines(ax, D)
    ax.figure.colorbar(filled, cax=cax, location="right", label=rf"${name}$ / m$\,$s$^{{-1}}$", ticks=ticks)
    plt_helper.add_inset_label(ax, rf"JAWARA ${name}$, contours: tidal part every {TIDE_STEP_MS:g} m$\,$s$^{{-1}}$")
    plt_helper.add_panel_label(ax, letter)


def plot_zonal_wind(ax, cax, D):
    """Panel b: JAWARA u(t, z) with its tidal contours and the zonal lines."""
    plot_wind_component(ax, cax, D, "u", U_EDGES, U_TICKS, "b")
    zonal_lines(ax, D)


def plot_meridional_wind(ax, cax, D):
    """Panel d: JAWARA v(t, z) with its tidal contours and a thin grey v = 0 contour."""
    plot_wind_component(ax, cax, D, "v", V_EDGES, V_TICKS, "d")
    ax.contour(*time_height(D, D.wind.v.values), levels=[0.0], colors=ZERO_V_COLOR, linewidths=0.8)


def log_axis_labels(ax):
    """Plain-number labels at 1 and 3 times the decades of a logarithmic y axis."""
    ax.yaxis.set_major_locator(LogLocator(subs=(1.0, 3.0)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _pos: f"{y:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())


def headroom(lo, hi, top, bottom, log=False):
    """Axis limits around [lo, hi] with fractions top and bottom of the span added (of the decades if log)."""
    if log:
        a, b = headroom(np.log10(lo), np.log10(hi), top, bottom)
        return 10.0 ** a, 10.0 ** b
    span = hi - lo
    return lo - bottom * span, hi + top * span


def plot_layer_energy(ax, D):
    """Panel e: hourly Ep of single profiles above noise per layer."""
    for k, ((lo, hi), color) in enumerate(zip(coral_epot.LAYERS_KM, layer_colors())):
        ax.plot(D.hours_e, D.ep_hourly[:, k], color=color, marker="o", ms=3.5, lw=1.2, label=f"{lo:g}–{hi:g} km")
    ax.set_yscale("log")
    ax.set_ylim(*headroom(np.nanmin(D.ep_hourly), np.nanmax(D.ep_hourly), LABEL_HEADROOM, LEGEND_FOOTROOM, log=True))
    log_axis_labels(ax)
    ax.set_ylabel(r"$E_p$ / J$\,$kg$^{-1}$")
    ax.legend(loc="lower center", ncol=4, fontsize=8, handlelength=1.8, columnspacing=1.2, framealpha=0.9)
    plt_helper.add_inset_label(ax, f"CORAL {D.ep_product} $E_p$ above noise, layer mean")
    plt_helper.add_panel_label(ax, "e")


def plot_layer_zonal_wind(ax, D):
    """Panel f: hourly u per layer, full and tide-free, with the lidar window marked; y axis on the right."""
    z = D.wind.z.values
    full, free = ([mw.layer_mean(D.wind[name].values, z, lo * 1e3, hi * 1e3) for lo, hi in coral_epot.LAYERS_KM]
                  for name in ("u", "u_free"))
    for a, b, color in zip(full, free, layer_colors()):
        ax.plot(D.times, a, color=color, lw=1.4)
        ax.plot(D.times, b, color=color, lw=1.2, ls="--")
    ax.axhline(0.0, color="black", lw=0.6)
    window_lines(ax, D)
    both = np.concatenate([np.ravel(full), np.ravel(free), [0.0]])
    ax.set_ylim(*headroom(np.nanmin(both), np.nanmax(both), LABEL_HEADROOM, LEGEND_FOOTROOM))
    ax.tick_params(labelleft=False, labelright=True)
    ax.yaxis.set_label_position("right")
    ax.set_ylabel(r"$u$ / m$\,$s$^{-1}$")
    handles = [Line2D([], [], color="black", lw=1.4), Line2D([], [], color="black", lw=1.2, ls="--")]
    ax.legend(handles, ["full wind", "tide-free"], loc="lower center", ncol=2, fontsize=8, handlelength=2.0,
              columnspacing=1.2, framealpha=0.9)
    plt_helper.add_inset_label(ax, "JAWARA $u$, layer mean")
    plt_helper.add_panel_label(ax, "f")


def draw(D):
    """The six-panel night figure on one time axis, colourbars and tick labels on the outside of the panel grid."""
    fig = plt.figure(figsize=FIGSIZE, layout="constrained")
    gs = fig.add_gridspec(3, 4, width_ratios=(COLORBAR_WIDTH, 1.0, 1.0, COLORBAR_WIDTH))
    ax_a = fig.add_subplot(gs[0, 1])
    ax_b, ax_c, ax_d = (fig.add_subplot(gs[r, c], sharex=ax_a, sharey=ax_a) for r, c in ((0, 2), (1, 1), (1, 2)))
    ax_e, ax_f = (fig.add_subplot(gs[2, c], sharex=ax_a) for c in (1, 2))
    cax_a, cax_b, cax_c, cax_d = (colorbar_axes(fig, gs[r, c]) for r, c in ((0, 0), (0, 3), (1, 0), (1, 3)))
    plot_tprime(ax_a, cax_a, D)
    plot_zonal_wind(ax_b, cax_b, D)
    plot_energy(ax_c, cax_c, D)
    plot_meridional_wind(ax_d, cax_d, D)
    plot_layer_energy(ax_e, D)
    plot_layer_zonal_wind(ax_f, D)
    for ax in (ax_a, ax_b, ax_c, ax_d):
        height_axis(ax, label=ax in (ax_a, ax_c))
    for ax in (ax_a, ax_b, ax_c, ax_d, ax_e, ax_f):
        time_axis(ax, D.x0, D.x1, label=ax in (ax_e, ax_f))
    return fig


def output_path(stem, cutoff_km):
    """Figure path, with a _cut<km> tag before the stem when the cutoff is not the default."""
    tag = f"_cut{cutoff_km:g}" if cutoff_km != DEFAULT_CUTOFF_KM else ""
    return OUTDIR / f"coral_jawara_night{tag}_{stem}.png"


def summary(D):
    """Cross-check numbers of the night as text lines."""
    w = D.wind.isel(time=D.night)
    return [
        f"[i] {D.stem}: axis {str(D.x0)[:16]} to {str(D.x1)[:16]}, lidar window {str(D.t0)[:16]} to "
        f"{str(D.t1)[:16]}, JAWARA hours inside {str(w.time.values[0])[11:13]}-{str(w.time.values[-1])[11:13]} UTC",
        "[i] u = 0 level (km): " + " ".join(f"{c:.1f}" for c in km(w.zonal_critical_level.values)),
        "[i] u minimum height (km): " + " ".join(f"{c:.1f}" for c in km(w.zonal_minimum_level.values)),
        "[i] u minimum (m/s): " + " ".join(f"{c:.1f}" for c in w.zonal_minimum_wind.values),
    ]


def main():
    """Command-line entry point: render the night figure of one lidar night, or say why it cannot be drawn."""
    parser = argparse.ArgumentParser()
    parser.add_argument("stem")
    parser.add_argument("--tprime-product", default=DEFAULT_TPRIME_PRODUCT)
    parser.add_argument("--ep-product", default=DEFAULT_EP_PRODUCT)
    parser.add_argument("--cutoff-km", type=float, default=DEFAULT_CUTOFF_KM)
    args = parser.parse_args()
    D = assemble(args.stem, args.tprime_product, args.ep_product, args.cutoff_km * 1e3)
    if isinstance(D, str):
        print(f"[i] {args.stem}: skipped, {D}")
        return
    plt.style.use(STYLE)
    fig = draw(D)
    out = output_path(args.stem, args.cutoff_km)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    print("\n".join(summary(D) + [f"[i] wrote {out}"]))


if __name__ == "__main__":
    main()
