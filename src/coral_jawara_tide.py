import argparse
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
from scipy import sparse
from cmcrameri import cm as cmc
from matplotlib.cm import ScalarMappable
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator

import cmaps
import coral_jawara_hours
import plt_helper
from coral_epot import MIN_ROWS, masked_mean
from coral_jawara_season import (MONTH_LETTERS, MONTHS, STYLE, by_month, category_axis, month_axis, shrunk_colorbar,
                                 symmetric_edges)
from dyn_overview import nearest_index

ROOT = Path(__file__).resolve().parents[2]
OUT_TEMPLATE = "mapy/data/figures/coral_jawara_tide{tag}{window}{nights}{reference}_2017-2025.png"
PARTS = {"total": ("ep", "", "total $E_p$"),
         "stationary": ("ep_stationary", "_stationary", "stationary $E_p$ (periods above 6 h)"),
         "moving": ("ep_moving", "_moving", "moving $E_p$ (periods 2–6 h)")}
FIGSIZE = (15.0, 11.0)
DPI = 200
Z_LIMITS_KM = (20.0, 95.0)
AXIS_LIMITS_KM = (20.0, 95.0)
AXIS_TICKS_KM = np.arange(20.0, 90.1, 10.0)
ACTIVE_LAYER_KM = (35.0, 50.0)
ACTIVE_MIN_EP = 10.0
REFERENCE_KM = 55.0
NIGHT_HOURS = (22, 23, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)
LAGS_H = np.arange(-6, 7)
TIDE_PERIOD_H = 12.0
MIN_HARMONIC_PERCENT = 5.0
N_BOOT = 300
SEED = 20261206
INTERVAL = (2.5, 97.5)
SDT_EDGES, SDT_DOUBLINGS = plt_helper.doubling_scale(1.0, 64.0)
SDT_TICKS = (-64.0, -16.0, -4.0, 0.0, 4.0, 16.0, 64.0)
SDT_TICK_LABELS = ("−64", "−16", "−4", "±1", "4", "16", "64")
RMS_EDGES = np.concatenate([[0.0], SDT_EDGES[SDT_EDGES > 0]])
RMS_TICKS = SDT_DOUBLINGS[SDT_DOUBLINGS > 0]
RMS_CMAP = cmc.batlow
EP_CMAP = cmaps.get_vik_white_cmap()
WIND_CMAP = cmc.batlow
RATIO_EDGES = np.linspace(-np.log(1.5), np.log(1.5), 12)
RATIO_TICKS = (1.0 / 1.5, 0.8, 1.0, 1.25, 1.5)
ANOMALY_STEP, ANOMALY_LIMIT = 3.0, 30.0
ANOMALY_TICKS = (-30.0, -15.0, 0.0, 15.0, 30.0)
SDT_CONTOURS = np.arange(-15.0, 15.1, 2.5)
SDT_CONTOUR_LABELS = (-10.0, -5.0, 5.0, 10.0)
SDT_CONTOUR_MAX_MS = 15.0
NIGHT_CHOICES = {"all": "", "long": "_long"}
REFERENCE_CHOICES = {"night": "", "all": "_refall"}
REFERENCE_TEXT = {"night": "inside nights", "all": "against the overall mean"}
ANOMALY_TEXT = {"night": "inside the night", "all": "against the overall mean"}
WINDOW_CHOICES = {"15": ("", "", ""), "5": ("_narrow", "_dz5", " (5 km layers)")}
BAR_HEIGHT_KM = 8.0
BAR_COLORS = ("0.85", "0.35")
BAR_WIDTHS = (0.8, 0.45)
BAR_FONTSIZE = 6
BAR_CAPTION_KM = 7.0
BAR_TEXT_BOX = {"boxstyle": "round,pad=0.15", "facecolor": "white", "edgecolor": "none", "alpha": 0.8}
TIDE_MIN_MS = 2.0
RATIO_LABEL = r"$E_p$ ratio, $u_{\mathrm{SDT}}>0$ over $u_{\mathrm{SDT}}<0$"
ACTIVE_TEXT = (rf"wave-active: $E_p$({ACTIVE_LAYER_KM[0]:g}–{ACTIVE_LAYER_KM[1]:g} km) $\geq$ {ACTIVE_MIN_EP:g} "
               r"J$\,$kg$^{-1}$")
HOUR_LABEL_STEP = 2
LAG_TICKS = (-6, -3, 0, 3, 6)
FADE_ALPHA = 0.7
FADE_CMAP = ListedColormap([(1.0, 1.0, 1.0, FADE_ALPHA)])
PALE_TEXT = "pale: 95 % interval includes 1"
LAG_JUMP_H = 3.0
LONG_NIGHT_H = 10.0
LONG_NIGHTS_TAG = rf"nights $\geq$ {LONG_NIGHT_H:g} h"
BAR_TEXT = f"hours per UTC hour: all nights (light), {LONG_NIGHTS_TAG} (dark)"
PROFILE_XLIM = (0.7, 1.6)
PROFILE_TICKS = (0.7, 0.8, 1.0, 1.25, 1.5)
PROFILE_COLORS = (cmc.batlow(0.1), cmc.batlow(0.65))
PROFILE_BLACK = "black"
PROFILE_BAND_ALPHA = 0.25
PROFILE_LABEL = (rf"$E_p$ ratio, $u_{{\mathrm{{SDT}}}}$({REFERENCE_KM:g} km) $>0$ over $<0$")
BEST_LAG_HALO = 3.0
REPORT_HEIGHTS_KM = (50.0, 55.0, 60.0, 65.0, 70.0, 75.0)


def log_ratio(y, tide, night, group, rng):
    """ln of the Ep ratio (tide > 0 over tide < 0) at one height with one free mean per reference group of rows, and its
    95 % interval from resampling whole nights; NaN when a class has fewer than MIN_ROWS rows."""
    ok = np.isfinite(y) & np.isfinite(tide) & (tide != 0)
    sign = np.sign(tide[ok])
    if min((sign > 0).sum(), (sign < 0).sum()) < MIN_ROWS:
        return np.full(3, np.nan)
    nights, first, member = np.unique(night[ok], return_index=True, return_inverse=True)
    sums = np.stack([np.bincount(member), np.bincount(member, sign), np.bincount(member, y[ok]),
                     np.bincount(member, sign * y[ok]), np.bincount(member, sign**2)], axis=1).astype(float)
    code = np.unique(group[ok][first], return_inverse=True)[1]
    indicator = sparse.csr_array((np.ones(nights.size), (np.arange(nights.size), code)))
    draws = rng.multinomial(nights.size, np.full(nights.size, 1.0 / nights.size), N_BOOT)
    weights = np.vstack([np.ones(nights.size), draws])
    n, s, yy, sy, ss = (np.asarray(indicator.T @ (weights * column).T).T for column in sums.T)
    present = n > 0
    with np.errstate(invalid="ignore", divide="ignore"):
        num = np.where(present, sy - s * yy / n, 0.0).sum(axis=1)
        den = np.where(present, ss - s**2 / n, 0.0).sum(axis=1)
        diff = 2.0 * num / den
    return np.array([diff[0], *np.nanpercentile(diff[1:], INTERVAL)])


def ratio_profile(ln_ep, tide, night, group, rng):
    """log_ratio at every height: (estimate, low, high) by height."""
    return np.stack([log_ratio(ln_ep[:, k], tide[:, k], night, group, rng) for k in range(ln_ep.shape[1])], axis=1)


def harmonic(curves):
    """Amplitude (%) and lag of the maximum (h) of the 12 h harmonic of log-ratio curves (lag, height), from all lags
    but the last (one full period)."""
    lags = LAGS_H[:-1]
    c = (curves[:-1] * np.exp(2j * np.pi * lags / TIDE_PERIOD_H)[:, None]).sum(axis=0) * 2.0 / lags.size
    lag = (np.angle(c) * TIDE_PERIOD_H / (2.0 * np.pi) + TIDE_PERIOD_H / 2.0) % TIDE_PERIOD_H - TIDE_PERIOD_H / 2.0
    return 100.0 * np.expm1(np.abs(c)), lag


def hour_effects(ln_ep, hour, group):
    """ln Ep of every UTC hour of NIGHT_HOURS at each height from a fit with one free mean per reference group, minus
    the row-weighted mean of the hours; NaN for an hour with fewer than MIN_ROWS values."""
    out = np.full((len(NIGHT_HOURS), ln_ep.shape[1]), np.nan)
    classes = np.stack([hour == h for h in NIGHT_HOURS], axis=1)
    for k in range(ln_ep.shape[1]):
        ok = np.isfinite(ln_ep[:, k])
        use = (classes & ok[:, None]).sum(axis=0) >= MIN_ROWS
        ok &= classes[:, use].any(axis=1)
        if use.sum() < 2:
            continue
        member = np.unique(group[ok], return_inverse=True)[1]
        count = np.bincount(member)
        inside = lambda a: a - (np.bincount(member, a) / count)[member]
        X = classes[ok][:, use].astype(float)
        effect = np.linalg.lstsq(np.stack([inside(c) for c in X.T], axis=1), inside(ln_ep[ok, k]), rcond=None)[0]
        out[use, k] = effect - np.average(effect, weights=X.sum(axis=0))
    return out


def hour_mean(field, hour):
    """Mean of field (rows, heights) over the rows of each of NIGHT_HOURS, NaN where fewer than MIN_ROWS rows have
    a value."""
    return np.stack([masked_mean(field[hour == h], MIN_ROWS) for h in NIGHT_HOURS])


def wave_active(table):
    """Rows whose layer-mean Ep over ACTIVE_LAYER_KM is at least ACTIVE_MIN_EP."""
    layer = (table.layer_bottom_km.values == ACTIVE_LAYER_KM[0]) & (table.layer_top_km.values == ACTIVE_LAYER_KM[1])
    return table.ep_layer.values[:, np.flatnonzero(layer)[0]] >= ACTIVE_MIN_EP


def aggregate(table, rng, part, nights, reference, window):
    """Every field of the six panels on the lidar heights inside Z_LIMITS_KM, as one namespace."""
    zk = table.z_lidar.values / 1e3
    keep = (zk >= Z_LIMITS_KM[0] - 0.5) & (zk <= Z_LIMITS_KM[1] + 0.5)
    months, hour, night = table.time.dt.month.values, table.time.dt.hour.values, table.night.values
    ep = table[PARTS[part][0] + WINDOW_CHOICES[window][0]].values[:, keep].astype(float)
    ln_ep = np.log(np.where(ep > 0, ep, np.nan))
    tides = coral_jawara_hours.column_at_rows(table, "u_sdt", LAGS_H)[..., keep].astype(float)
    now = tides[LAGS_H == 0][0]
    reference_tide = np.broadcast_to(now[:, [nearest_index(zk[keep], REFERENCE_KM)]], now.shape)
    group = night if reference == "night" else np.zeros_like(night)
    active = wave_active(table)
    night_hours = ((table.night_window_end - table.night_window_start) / np.timedelta64(1, "h")).values[night]
    long_night = night_hours >= LONG_NIGHT_H
    selected = active & long_night if nights == "long" else active
    by_rows = [selected & (months == m) for m in MONTHS]
    profile_rows = (active, active & long_night, active & ~long_night)
    profiles = np.stack([ratio_profile(ln_ep[r], reference_tide[r], night[r], group[r], rng) for r in profile_rows])
    ratio_lag = np.stack([ratio_profile(ln_ep[selected], t[selected], night[selected], group[selected], rng)
                          for t in tides])
    amplitude, best_lag = harmonic(ratio_lag[:, 0])
    return SimpleNamespace(
        z=zk[keep], rms=by_month(now, months, lambda a: np.sqrt(np.mean(a**2, axis=0))),
        n_active=by_month(selected, months, np.sum), n_rows=by_month(selected, months, np.size),
        n_nights=np.unique(night[selected]).size, nights=nights, reference=reference, window=window,
        ratio=np.stack([ratio_profile(ln_ep[r], now[r], night[r], group[r], rng) for r in by_rows]),
        profiles=profiles, profile_nights=[np.unique(night[r]).size for r in profile_rows], part=part,
        ratio_lag=ratio_lag, amplitude=amplitude, best_lag=best_lag,
        hour_rows=np.array([[(hour[r] == h).sum() for h in NIGHT_HOURS] for r in (active, active & long_night)]),
        sdt_hour=hour_mean(now[selected], hour[selected]),
        anomaly_hour=100.0 * np.expm1(hour_effects(ln_ep[selected], hour[selected], group[selected])))


def part_text(S):
    """Name of the Ep part with the vertical window when it is not the standard one."""
    return PARTS[S.part][2] + WINDOW_CHOICES[S.window][2]


def night_tag(S):
    """Label suffix naming the long-night selection, empty for all nights."""
    return f", {LONG_NIGHTS_TAG}" if S.nights == "long" else ""


def tide_heights(S):
    """Heights where the hourly mean tide of panel d reaches TIDE_MIN_MS in some hour."""
    return np.nanmax(np.abs(S.sdt_hour), axis=0, initial=0.0) >= TIDE_MIN_MS


def hour_axis(ax):
    """x axis of the UTC hours of the night, labels every HOUR_LABEL_STEP hours."""
    positions = np.arange(len(NIGHT_HOURS))
    category_axis(ax, positions, [f"{h:02d}" if h % HOUR_LABEL_STEP == 0 else "" for h in NIGHT_HOURS], "UTC / h")


def binned_mesh(ax, x, S, values, edges, cmap, extend="both"):
    """Field (x, height) drawn in the colour bins of edges."""
    norm = BoundaryNorm(edges, cmap.N, extend=extend)
    return ax.pcolormesh(x, S.z, values.T, cmap=cmap, norm=norm, shading="nearest", rasterized=True)


def label(ax, text, letter, note=None):
    """Descriptive label top-left, panel letter top-right and an optional note bottom-left."""
    plt_helper.add_inset_label(ax, text)
    plt_helper.add_panel_label(ax, letter)
    if note:
        plt_helper.add_inset_label(ax, note, anchor=(0.0, 0.0))


def plot_rms(ax, S):
    """Panel a: root-mean-square of the zonal semidiurnal tide per month and height, all rows."""
    mesh = binned_mesh(ax, MONTHS, S, S.rms, RMS_EDGES, RMS_CMAP, extend="max")
    month_axis(ax)
    ax.set_ylabel("z / km")
    shrunk_colorbar(ax, mesh, "top", r"rms $u_{\mathrm{SDT}}$ / m$\,$s$^{-1}$", RMS_TICKS, [f"{t:g}" for t in RMS_TICKS])
    label(ax, "zonal semidiurnal tide, rms, all lidar hours", "a")


def ratio_colorbar(ax, mesh, location):
    """Colourbar of the Ep ratio panels."""
    return shrunk_colorbar(ax, mesh, location, RATIO_LABEL, np.log(RATIO_TICKS), [f"{round(t, 2):g}" for t in RATIO_TICKS])


def plot_ratio(ax, x, S, ratio, text, note, letter, location):
    """Ep ratio (tide > 0 over tide < 0) in log colour bins, washed out where the 95 % interval includes 1."""
    mesh = binned_mesh(ax, x, S, ratio[:, 0], RATIO_EDGES, EP_CMAP)
    significant = (ratio[:, 1] > 0) | (ratio[:, 2] < 0)
    faded = np.ma.masked_where(significant | ~np.isfinite(ratio[:, 0]), np.ones(significant.shape))
    ax.pcolormesh(x, S.z, faded.T, cmap=FADE_CMAP, vmin=0.0, vmax=1.0, shading="nearest", rasterized=True)
    ratio_colorbar(ax, mesh, location)
    label(ax, text, letter, note)


def plot_month_ratio(ax, S, letter):
    """Panel b: Ep ratio per month and height on the selected wave-active rows."""
    plot_ratio(ax, MONTHS, S, S.ratio, f"{part_text(S)} ratio, tide at the same height and hour",
               f"{REFERENCE_TEXT[S.reference]}{night_tag(S)}; {PALE_TEXT}", letter, "top")
    month_axis(ax)


def plot_profile(ax, S):
    """Panel c: Ep ratio profile for the tide at REFERENCE_KM, all nights and long and shorter nights, with bands."""
    spacer = ScalarMappable(norm=BoundaryNorm(RATIO_EDGES, EP_CMAP.N, extend="both"), cmap=EP_CMAP)
    ratio_colorbar(ax, spacer, "top").ax.set_visible(False)
    names = ("all nights", rf"nights $\geq${LONG_NIGHT_H:g} h", rf"nights $<${LONG_NIGHT_H:g} h")
    for profile, color, name, n in zip(S.profiles, (PROFILE_BLACK, *PROFILE_COLORS), names, S.profile_nights):
        estimate, low, high = np.exp(profile)
        ax.fill_betweenx(S.z, low, high, color=color, alpha=PROFILE_BAND_ALPHA, lw=0)
        ax.plot(estimate, S.z, color=color, lw=1.5, label=f"{name} ({n})")
    ax.axvline(1.0, color="black", lw=0.5)
    ax.set_xscale("log")
    ax.set_xlim(*PROFILE_XLIM)
    ax.xaxis.set_major_locator(FixedLocator(PROFILE_TICKS))
    ax.xaxis.set_major_formatter(FixedFormatter([f"{t:g}" for t in PROFILE_TICKS]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel(PROFILE_LABEL)
    ax.legend(loc="lower right", fontsize=8, title="number of nights", title_fontsize=8)
    label(ax, f"{part_text(S)} ratio, tide at {REFERENCE_KM:g} km, {REFERENCE_TEXT[S.reference]}", "c",
          "bands: 95 % interval")


def plot_hour_bars(ax, S):
    """Grey bars at the bottom of the panel: wave-active hours per UTC hour of all nights (wide) and of the long nights
    (narrow) on one scale, with both counts above each bar and a caption."""
    x = np.arange(len(NIGHT_HOURS))
    heights = BAR_HEIGHT_KM * S.hour_rows / S.hour_rows[0].max()
    for h, color, width in zip(heights, BAR_COLORS, BAR_WIDTHS):
        ax.bar(x, h, bottom=AXIS_LIMITS_KM[0], width=width, color=color, edgecolor="black", lw=0.4, zorder=3)
    for xi, h, a, n in zip(x, heights[0], *S.hour_rows):
        ax.text(xi, AXIS_LIMITS_KM[0] + h + 0.5, f"{a}\n{n}", ha="center", va="bottom", fontsize=BAR_FONTSIZE, zorder=4,
                bbox=BAR_TEXT_BOX)
    ax.text(x[0] - 0.3, AXIS_LIMITS_KM[0] + BAR_HEIGHT_KM + BAR_CAPTION_KM, BAR_TEXT, ha="left", va="bottom",
            fontsize=BAR_FONTSIZE + 1, zorder=4, bbox=BAR_TEXT_BOX)


def plot_sdt(ax, S):
    """Panel d: mean zonal semidiurnal tide per UTC hour of the night and height on all heights, selected rows."""
    mesh = binned_mesh(ax, np.arange(len(NIGHT_HOURS)), S, S.sdt_hour, SDT_EDGES, WIND_CMAP)
    hour_axis(ax)
    ax.set_ylabel("z / km")
    shrunk_colorbar(ax, mesh, "bottom", r"$u_{\mathrm{SDT}}$ / m$\,$s$^{-1}$", SDT_TICKS, SDT_TICK_LABELS)
    plot_hour_bars(ax, S)
    label(ax, f"zonal semidiurnal tide, wave-active hours{night_tag(S)}\n{ACTIVE_TEXT}", "d")


def plot_anomaly(ax, S):
    """Panel e: Ep anomaly per UTC hour and height, selected wave-active rows, with contours of panel d at the
    tide_heights, up to the highest level with Ep data and for |tide| up to SDT_CONTOUR_MAX_MS."""
    x = np.arange(len(NIGHT_HOURS))
    mesh = binned_mesh(ax, x, S, S.anomaly_hour, symmetric_edges(ANOMALY_STEP, ANOMALY_LIMIT), EP_CMAP)
    has_ep = np.isfinite(S.anomaly_hour).any(axis=0)
    shown = tide_heights(S) & (S.z <= S.z[has_ep].max())
    tide = np.ma.masked_invalid(np.where(shown[None, :] & (np.abs(S.sdt_hour) <= SDT_CONTOUR_MAX_MS), S.sdt_hour,
                                         np.nan).T)
    contours = ax.contour(x, S.z, tide, levels=SDT_CONTOURS, colors="black",
                          linewidths=[1.6 if c == 0 else 0.6 for c in SDT_CONTOURS])
    ax.clabel(contours, levels=[c for c in contours.levels if c in SDT_CONTOUR_LABELS], fmt="%g", fontsize=7,
              inline_spacing=1)
    hour_axis(ax)
    shrunk_colorbar(ax, mesh, "bottom", r"$E_p$ anomaly / %", ANOMALY_TICKS)
    label(ax, f"{part_text(S)} anomaly {ANOMALY_TEXT[S.reference]}{night_tag(S)}", "e", "contours: tide of d")


def plot_lag(ax, S):
    """Panel f: Ep ratio against the lag of the tide on the wave-active rows, with the lag of the maximum where the
    harmonic reaches MIN_HARMONIC_PERCENT at the tide_heights and some lag has an interval that excludes 1."""
    plot_ratio(ax, LAGS_H, S, S.ratio_lag,
               f"{part_text(S)} ratio against the lag of the tide{night_tag(S)}",
               f"{REFERENCE_TEXT[S.reference]}; line: best lag; {PALE_TEXT}", "f", "bottom")
    category_axis(ax, LAGS_H, ["" for _ in LAGS_H], "lag of the tide / h")
    ax.set_xticks(LAG_TICKS, [f"{t:+d}".replace("-", "−") if t else "0" for t in LAG_TICKS])
    ax.axvline(0.0, color="black", lw=0.7)
    excludes_one = ((S.ratio_lag[:, 1] > 0) | (S.ratio_lag[:, 2] < 0)).any(axis=0)
    best = np.where((S.amplitude >= MIN_HARMONIC_PERCENT) & tide_heights(S) & excludes_one, S.best_lag, np.nan)
    ax.plot(*coral_jawara_hours.broken_at_jumps(best, S.z, LAG_JUMP_H), "-o", color="black", lw=1.3, ms=2.5, zorder=4,
            path_effects=plt_helper.halo(BEST_LAG_HALO, "white"))


def draw(S):
    """The tide figure: monthly and profile panels on top, hour and lag panels of the wave-active rows below."""
    fig, axes = plt.subplots(2, 3, figsize=FIGSIZE, layout="constrained", sharey=True)
    plot_rms(axes[0, 0], S)
    plot_month_ratio(axes[0, 1], S, "b")
    plot_profile(axes[0, 2], S)
    plot_sdt(axes[1, 0], S)
    plot_anomaly(axes[1, 1], S)
    plot_lag(axes[1, 2], S)
    axes[0, 0].set_ylim(*AXIS_LIMITS_KM)
    axes[0, 0].set_yticks(AXIS_TICKS_KM)
    return fig


def interval_text(ratio, k):
    """Ratio with its interval at height index k as text."""
    estimate, lo, hi = np.exp(ratio[:, k])
    return f"{estimate:.2f} [{lo:.2f}, {hi:.2f}]"


def summary(S):
    """Cross-check numbers as text lines."""
    lag0 = S.ratio_lag[int(np.flatnonzero(LAGS_H == 0)[0])]
    lines = [f"[i] options: part {S.part}, nights {S.nights}, reference {S.reference}, window {S.window} km",
             f"[i] rows used {int(S.n_active.sum())} of {int(S.n_rows.sum())}, nights {S.n_nights}",
             "[i] by month (active / all): " + " ".join(f"{MONTH_LETTERS[m]} {int(S.n_active[m])}/{int(S.n_rows[m])}"
                                                         for m in range(12)),
             f"[i] hours per UTC hour {list(NIGHT_HOURS)}: all nights {S.hour_rows[0].tolist()}, "
             f"nights >= {LONG_NIGHT_H:g} h {S.hour_rows[1].tolist()}",
             f"[i] part {S.part}; nights per profile (all, long, shorter): {S.profile_nights}",
             f"[i] z | profile tide at {REFERENCE_KM:g} km: all nights | nights >= {LONG_NIGHT_H:g} h | "
             f"nights < {LONG_NIGHT_H:g} h | ratio, tide at z, lag 0 | best lag h, amplitude %"]
    for h in REPORT_HEIGHTS_KM:
        k = nearest_index(S.z, h)
        lines.append(f"  {S.z[k]:5.1f} | " + " | ".join(interval_text(p, k) for p in S.profiles) + f" | {interval_text(lag0, k)} | "
                     f"{S.best_lag[k]:+5.1f} h, {S.amplitude[k]:5.1f} %")
    return lines


def main():
    """Render the tide figure from the hourly CORAL-JAWARA table and print the cross-check numbers."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=sorted(PARTS), default="total")
    parser.add_argument("--nights", choices=sorted(NIGHT_CHOICES), default="all")
    parser.add_argument("--reference", choices=sorted(REFERENCE_CHOICES), default="night")
    parser.add_argument("--window", choices=sorted(WINDOW_CHOICES), default="15")
    parser.add_argument("--table", default=coral_jawara_hours.TABLE)
    args = parser.parse_args()
    out = ROOT / OUT_TEMPLATE.format(tag=PARTS[args.part][1], window=WINDOW_CHOICES[args.window][1],
                                     nights=NIGHT_CHOICES[args.nights], reference=REFERENCE_CHOICES[args.reference])
    S = aggregate(coral_jawara_hours.load_table(args.table), np.random.default_rng(SEED), args.part, args.nights,
                  args.reference, args.window)
    plt.style.use(STYLE)
    fig = draw(S)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    print("\n".join(summary(S) + [f"[i] wrote {out}"]))


if __name__ == "__main__":
    main()
