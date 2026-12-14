#!/usr/bin/env python
"""Does the big brother's interior wind drift away from its forcing?  (suspect 1 of the
lost-wave problem: self-induced mean-flow deceleration by gravity-wave drag.)

background_vs_coral.py established that the forcing background CAN carry the observed
55-65 km phase line (subsaturated, lambda_z supported).  If the simulations still lose the
wave, the next suspect is the model's own mean flow: early breaking deposits momentum,
decelerates u in the interior, shortens lambda_z = 2 pi u/N locally, and forces yet more
breaking -- a feedback the lateral-boundary forcing cannot correct mid-domain.  This
figure measures exactly that drift: the bb's u minus the transient-BC input's u, at and
around the CORAL location, over the whole night.

Panels (letters a-h), altitude 20-100 km everywhere:
  row 1 -- X-AVERAGED over +-XAVG_KM along the CORAL xz slice (averaging across the
  stationary wave's phase, so this is the MEAN flow):
  a : input (ERA5+JAWARA, hourly) u
  b : big brother u  (slices_y, y = CORAL)
  c : b - a, the drift (input linearly interpolated to the slice cadence)
  d : u profiles at PROF_HOURS_UTC, model (solid) vs input (dashed)
  row 2 -- single column AT CORAL (contains the stationary wave's persistent u'):
  e/f/g : same as a/b/c for the CORAL column
  h : band-mean drift time series (BANDS_KM, x-averaged; the CORAL column of the first
      band as a thin line -- the offset between thin and thick is the stationary wave)

Reading: if c shows a growing negative anomaly at 45-60 km, the model decelerates its own
wave duct (drag feedback confirmed) and stronger input winds there (e.g. a lower
ERA5->JAWARA blend, BLEND_M (40,60) -> ~(30,50)) attack the problem twice: more initial
headroom AND a weaker feedback.  If c stays near zero, the small simulated lambda_z is a
property of the resolved wave (projection/transience), not of the mean flow.

Run on JUPITER:
    module load Stages/2026 GCC Python/3.13.5 netCDF
    cd .../mapy/src && .../venvs/post-venv/bin/python wind_evolution_vs_input.py \
        [CASE]        # any CASES key of lidar_obs_sims_curtains, default sam_z120_aniso
"""

import datetime as dt
import glob
import sys
from pathlib import Path

import numpy as np
import xarray as xr

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D

import plt_helper
from lidar_obs_sims_curtains import (
    CASES, LABEL_BOX_CIRCLE, LABEL_BOX_ROUND, OUTDIR, XLBL, XPP, YPP,
    run_config, run_reftime,
)

XAVG_KM = 100.0                  # half width of the x average (row 1)
UNIFORM_Z = np.arange(0.0, 120000.0 + 1.0, 100.0)
ZLIM_KM = (20.0, 100.0)
BANDS_KM = ((45.0, 60.0), (60.0, 75.0))
PROF_HOURS_UTC = (22, 1, 4, 7)
BLEND_KM = (40.0, 60.0)          # blend_m of the background builder, marked on the drift maps

WIND_CLIM = (0.0, 120.0)
WIND_CMAP = "viridis"
DIFF_CLIM = (-25.0, 25.0)
DIFF_CMAP = "RdBu_r"
PROF_COLORS = ("#332288", "#44AA99", "#DDCC77", "#CC6677")   # one per PROF_HOURS_UTC

CBAR_WIDTH_FRAC = 0.62
FIGSIZE = (16.8, 9.6)
DPI = 150


def columns_to_uniform(u_cols, zcr_cols):
    """(ncol, z) columns on terrain-following zcr -> mean profile on UNIFORM_Z."""
    acc = np.zeros(UNIFORM_Z.size)
    for ic in range(u_cols.shape[0]):
        acc += np.interp(UNIFORM_Z, zcr_cols[ic], u_cols[ic])
    return acc / u_cols.shape[0]


def x_selection(xv, half_km):
    """Column indices for the x window (or the single nearest column for half_km 0)."""
    if half_km <= 0.0:
        return np.array([int(np.argmin(np.abs(xv)))])
    return np.flatnonzero(np.abs(xv) <= half_km * 1e3)


def model_u(rundir, t0, half_km):
    """u of the run's CORAL xz slice, x-averaged over +-half_km, on (times UTC, UNIFORM_Z)."""
    ds = xr.open_dataset(Path(rundir) / "slices_y.nc", decode_times=False)
    sel = x_selection(np.asarray(ds["x"].values, float), half_km)
    u = ds["uvelx"].isel(y=0).values[:, sel, :]              # (t, ncol, z)
    zcr = plt_helper.repeat_static_zcr(ds)["zcr"].isel(y=0).values[:, sel, :]
    secs = np.asarray(ds["time"].values, float)
    ds.close()
    ok = np.isfinite(secs)                                   # running sims preallocate records
    u, zcr, secs = u[ok], zcr[ok], secs[ok]
    out = np.array([columns_to_uniform(u[it], zcr[it]) for it in range(u.shape[0])])
    times = np.array([t0 + dt.timedelta(seconds=float(s)) for s in secs])
    return times, out


def input_u(input_dir, half_km):
    """u of the hourly transient-BC input files, same column window, on UNIFORM_Z."""
    files = sorted(glob.glob(f"{input_dir}/input_*.nc"),
                   key=lambda f: int(f.split("_")[-1].split(".")[0]))
    times, profs = [], []
    for fn in files:
        ds = xr.open_dataset(fn, decode_times=False)
        if ds.attrs.get("input_layout") == "slim":
            raise ValueError(f"{fn} is a slim input file (zero outside the absorber zones): this reads the interior, use a set built with BG3D_SLIM=0")
        sel = x_selection(np.asarray(ds["x"].values, float), half_km)
        iy = int(np.argmin(np.abs(np.asarray(ds["y"].values, float))))
        u = ds["uvelx"].isel(time=0, y=iy).values[sel]       # (ncol, z)
        zcr = ds["zcr"].isel(y=iy).values[sel]
        stamp = ds.attrs.get("valid_time_utc")
        ds.close()
        if stamp is None:
            continue
        profs.append(columns_to_uniform(u, zcr))
        times.append(dt.datetime.fromisoformat(str(stamp).replace("Z", "")))
    return np.array(times), np.array(profs)


def to_epoch(times):
    return np.array([(t - dt.datetime(1970, 1, 1)).total_seconds() for t in times])


def drift(m_times, m_u, i_times, i_u):
    """model - input on the model's time axis (input linearly interpolated in time)."""
    me, ie = to_epoch(m_times), to_epoch(i_times)
    i_on_m = np.empty_like(m_u)
    for iz in range(UNIFORM_Z.size):
        i_on_m[:, iz] = np.interp(me, ie, i_u[:, iz])
    return m_u - i_on_m, i_on_m


def band_mean(field, band_km):
    sel = (UNIFORM_Z >= band_km[0] * 1e3) & (UNIFORM_Z < band_km[1] * 1e3)
    return np.nanmean(field[:, sel], axis=1)


def curtain(ax, times, field, clim, cmap):
    z_km = UNIFORM_Z / 1000.0
    zsel = (z_km >= ZLIM_KM[0] - 1.0) & (z_km <= ZLIM_KM[1] + 1.0)
    ax.pcolormesh(mdates.date2num(times), z_km[zsel], field[:, zsel].T, cmap=cmap,
                  vmin=clim[0], vmax=clim[1], shading="nearest", rasterized=True)


def main():
    argv = [a.lower() for a in sys.argv[1:]]
    key = next((a for a in argv if a in CASES), "sam_z120_aniso")
    case = CASES[key]
    _, rundir = case["big_brother"]
    t0 = run_reftime(rundir, case["t0_utc"])
    input_dir = str(run_config(rundir).get("time_dependent_bc", {}).get("input_directory")).strip()
    xlim = case["xlim_utc"]
    print(f"[i] case {key}: {Path(rundir).name} vs {Path(input_dir).name}")

    data = {}
    for tag, half in (("xavg", XAVG_KM), ("point", 0.0)):
        m_t, m_v = model_u(rundir, t0, half)
        i_t, i_v = input_u(input_dir, half)
        d, i_on_m = drift(m_t, m_v, i_t, i_v)
        data[tag] = {"m_t": m_t, "m_u": m_v, "i_t": i_t, "i_u": i_v, "d": d}
        print(f"[i] {tag}: model {m_t[0]:%H:%M}-{m_t[-1]:%H:%M} ({m_t.size} records), "
              f"input {i_t.size} hourly files")

    # numbers: band-mean drift at a few instants + the night extreme
    for band in BANDS_KM:
        bm = band_mean(data["xavg"]["d"], band)
        m_t = data["xavg"]["m_t"]
        me = to_epoch(m_t)
        stamps = []
        for hh in (23, 1, 3, 5, 7):
            for day in {xlim[0].date(), xlim[1].date()}:
                when = dt.datetime.combine(day, dt.time(hh))
                if xlim[0] <= when <= xlim[1]:
                    break
            i = int(np.argmin(np.abs(me - to_epoch([when])[0])))
            stamps.append(f"{m_t[i]:%H} UTC {bm[i]:+5.1f}")
        print(f"[drift] x-avg {band[0]:.0f}-{band[1]:.0f} km: " + " | ".join(stamps)
              + f"  || night min {bm.min():+5.1f} m/s at {m_t[int(np.argmin(bm))]:%H:%M}")

    # ---- figure ----
    fig = plt.figure(figsize=FIGSIZE, constrained_layout=True)
    fig.get_layout_engine().set(h_pad=0.01, hspace=0.012)
    gs = fig.add_gridspec(3, 4, height_ratios=[0.16, 1, 1],
                          width_ratios=[1, 1, 1, 0.85])
    fig.add_subplot(gs[0, :]).axis("off")
    ax = np.empty((2, 4), dtype=object)
    ax[0, 0] = fig.add_subplot(gs[1, 0])
    for i in range(2):
        for j in range(4):
            if (i, j) == (0, 0):
                continue
            if (i, j) == (0, 3):                     # profile panel: own x, shared altitude
                ax[i, j] = fig.add_subplot(gs[i + 1, j], sharey=ax[0, 0])
            elif (i, j) == (1, 3):                   # time-series panel: own y, shared time
                ax[i, j] = fig.add_subplot(gs[i + 1, j], sharex=ax[0, 0])
            else:
                ax[i, j] = fig.add_subplot(gs[i + 1, j], sharex=ax[0, 0], sharey=ax[0, 0])
    ax_h = ax[1, 3]

    for i, tag in enumerate(("xavg", "point")):
        src = data[tag]
        curtain(ax[i, 0], src["i_t"], src["i_u"], WIND_CLIM, WIND_CMAP)
        curtain(ax[i, 1], src["m_t"], src["m_u"], WIND_CLIM, WIND_CMAP)
        curtain(ax[i, 2], src["m_t"], src["d"], DIFF_CLIM, DIFF_CMAP)
        for zb in BLEND_KM:
            ax[i, 2].axhline(zb, color="0.3", lw=0.7, ls="--", alpha=0.8)

    # d: model vs input profiles at fixed hours (x-averaged)
    src = data["xavg"]
    for hh, color in zip(PROF_HOURS_UTC, PROF_COLORS):
        for day in {xlim[0].date(), xlim[1].date()}:
            when = dt.datetime.combine(day, dt.time(hh))
            if xlim[0] <= when <= xlim[1]:
                break
        im = int(np.argmin(np.abs(to_epoch(src["m_t"]) - to_epoch([when])[0])))
        ii = int(np.argmin(np.abs(to_epoch(src["i_t"]) - to_epoch([when])[0])))
        ax[0, 3].plot(src["m_u"][im], UNIFORM_Z / 1e3, color=color, lw=1.2,
                      label=f"{when:%H} UTC")
        ax[0, 3].plot(src["i_u"][ii], UNIFORM_Z / 1e3, color=color, lw=1.0, ls="--")
    ax[0, 3].axhspan(*BLEND_KM, color="0.92", zorder=0)
    ax[0, 3].axvline(0.0, color="0.6", lw=0.6, zorder=1)
    ax[0, 3].set_xlim(-15.0, 130.0)
    ax[0, 3].set_xlabel(r"$u$ / m$\,$s$^{-1}$")
    ax[0, 3].xaxis.set_ticks_position("top")
    ax[0, 3].xaxis.set_label_position("top")
    hour_handles = [Line2D([], [], color=c, lw=1.2, label=f"{h:02d} UTC")
                    for h, c in zip(PROF_HOURS_UTC, PROF_COLORS)]
    style_handles = [Line2D([], [], color="0.25", lw=1.2, label="model"),
                     Line2D([], [], color="0.25", lw=1.0, ls="--", label="input")]
    ax[0, 3].legend(handles=hour_handles + style_handles, loc="lower right", fontsize=7,
                    framealpha=0.9, handlelength=1.4)

    # h: band-mean drift time series
    band_colors = ("#0072B2", "#CC6677")
    for band, color in zip(BANDS_KM, band_colors):
        ax_h.plot(mdates.date2num(data["xavg"]["m_t"]), band_mean(data["xavg"]["d"], band),
                  color=color, lw=1.2, label=f"{band[0]:.0f}-{band[1]:.0f} km (x-avg)")
    ax_h.plot(mdates.date2num(data["point"]["m_t"]), band_mean(data["point"]["d"], BANDS_KM[0]),
              color=band_colors[0], lw=0.7, alpha=0.7,
              label=f"{BANDS_KM[0][0]:.0f}-{BANDS_KM[0][1]:.0f} km (CORAL column)")
    ax_h.axhline(0.0, color="0.4", lw=0.7)
    ax_h.set_ylim(-25.0, 15.0)
    ax_h.set_ylabel(r"$\Delta u$ (model $-$ input) / m$\,$s$^{-1}$")
    ax_h.yaxis.set_label_position("right")
    ax_h.yaxis.tick_right()
    ax_h.legend(loc="lower left", fontsize=7, framealpha=0.9, handlelength=1.4)

    # cosmetics
    ax[0, 0].set_ylim(*ZLIM_KM)
    ax[0, 0].set_xlim(mdates.date2num(xlim[0]), mdates.date2num(xlim[1]))
    for a in np.concatenate([ax[0, :3], ax[1, :]]):
        a.xaxis.set_major_locator(mdates.HourLocator(interval=2))
        a.xaxis.set_major_formatter(mdates.DateFormatter("%H"))
    for a in ax[1, :]:
        a.set_xlabel(f"time (UTC), {xlim[0]:%d}-{xlim[1]:%d %b %Y}")
    for a in ax[0, :3]:
        a.tick_params(labelbottom=False)
    for a in ax[:, 0]:
        a.set_ylabel("altitude / km")
    for a in np.concatenate([ax[0, 1:3], ax[1, 1:3], [ax[0, 3]]]):
        a.tick_params(labelleft=False)
    ax_h.tick_params(labelleft=False)
    for a in ax.ravel():
        a.grid(True)

    labels = (
        (ax[0, 0], rf"input $u$, $|x| \leq$ {XAVG_KM:.0f} km"),
        (ax[0, 1], rf"model $u$, $|x| \leq$ {XAVG_KM:.0f} km"),
        (ax[0, 2], r"$\Delta u$ = model $-$ input (mean flow)"),
        (ax[0, 3], r"$u$ profiles, x-averaged"),
        (ax[1, 0], "input $u$ at CORAL"),
        (ax[1, 1], "model $u$ at CORAL"),
        (ax[1, 2], r"$\Delta u$ at CORAL (incl. wave $u'$)"),
        (ax_h, r"band-mean $\Delta u$"),
    )
    for a, txt in labels:
        a.text(XLBL, YPP, txt, transform=a.transAxes, weight="bold",
               bbox=LABEL_BOX_ROUND, zorder=6)
    for label, a in zip("abcdefgh", ax.ravel()):
        a.text(XPP, YPP, label, transform=a.transAxes, ha="right", weight="bold",
               bbox=LABEL_BOX_CIRCLE, zorder=6)
    ax[0, 1].text(XLBL, 0.025, case["big_brother"][0], transform=ax[0, 1].transAxes,
                  fontsize=7, color="0.25", bbox=LABEL_BOX_ROUND, zorder=6)

    # colorbars into the reserved strip
    fig.canvas.draw()
    fig.set_layout_engine("none")
    inv = fig.transFigure.inverted()
    renderer = fig.canvas.get_renderer()
    top = max(a.get_tightbbox(renderer).transformed(inv).y1 for a in ax[0])
    bar_y, bar_h = top + 0.008, 0.016
    for cols, mappable, label in (
            ((0, 1), ScalarMappable(Normalize(*WIND_CLIM), WIND_CMAP), r"$u$ / m$\,$s$^{-1}$"),
            ((2, 2), ScalarMappable(Normalize(*DIFF_CLIM), DIFF_CMAP),
             r"$\Delta u$ / m$\,$s$^{-1}$")):
        x0 = ax[0, cols[0]].get_position().x0
        span = ax[0, cols[1]].get_position().x1 - x0
        cax = fig.add_axes([x0 + 0.5 * (1.0 - CBAR_WIDTH_FRAC) * span, bar_y,
                            CBAR_WIDTH_FRAC * span, bar_h])
        cb = fig.colorbar(mappable, cax=cax, orientation="horizontal", extend="both")
        cb.set_label(label)
        cb.ax.xaxis.set_ticks_position("top")
        cb.ax.xaxis.set_label_position("top")

    OUTDIR.mkdir(parents=True, exist_ok=True)
    out = OUTDIR / f"wind_vs_input_180616_{key}.png"
    fig.savefig(out, dpi=DPI, facecolor="w")
    plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    main()
