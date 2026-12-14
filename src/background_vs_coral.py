#!/usr/bin/env python
"""Eight-panel background/stability diagnosis at the CORAL lidar: is the ambient state
(ERA5 below, JAWARA above) capable of carrying the observed mountain wave to 55-65 km?

Motivation: all sam_180616 big brothers lose the primary mountain wave above ~50 km while
the CORAL measurement keeps a distinct phase line at 55-65 km.  Where the wave saturates is
set by the ambient wind/stability, which every run shares (ERA5 pure below 40 km, quintic
ramp to JAWARA over BLEND_M = 40-60 km, JAWARA pure above) -- so this figure compares that
shared background against the measurement's own fingerprints before any more SGS tuning.

Panels (letters a-h), altitude on every y axis (20-100 km):
  a/e : CORAL measurement, absolute T (a) and vertical-Butterworth T' (e) -- the same two
        curtains as panels d/i of lidar_obs_sims_curtains.py.
  b   : night-mean (21-09 UTC) BACKGROUND temperature profiles at the CORAL location:
        CORAL (T - T'), ERA5, JAWARA, and the balanced input actually fed to the big
        brother (input_*.nc virtual lidar; includes the blend + thermal-wind adjustment
        of the pmap-utils background builder).  Every profile is low-passed with the same 20 km
        Butterworth as the CORAL background -- ERA5 (and hence the input) carries its own
        resolved stationary mountain wave at the CORAL point (raw night-mean N^2 peaks at
        9.0e-4 s^-2 at 42 km vs 6.0e-4 in the CORAL background), which would otherwise
        masquerade as ambient stability structure here.
  c   : N^2 from the same night-mean profiles (g/T (dT/dz + g/cp)).
  d   : THE FINGERPRINT PANEL -- vertical wavelength vs altitude.  Lines: the stationary
        mountain-wave prediction lambda_z = 2 pi u/N (solid; zonal wind ~ along-wavevector)
        and 2 pi |U|/N (dotted, upper bound) from each background.  Markers: dominant
        lambda_z of the time-mean CORAL T' from a sliding vertical FFT (marker area ~ modal
        amplitude); filled = the standard 20 km high-pass of panel e, open = a 30 km cutoff
        (if the two disagree at some height, the 20 km filter is clipping the real wave).
        If the observed points sit far right of the background curves, the model winds are
        too weak aloft and no SGS setting can rescue the deep propagation.
  f/g : time curtains of |U| = sqrt(u^2 + v^2) at the CORAL location from hourly ERA5 (f)
        and JAWARA (g); dashed white lines mark the 40-60 km ERA5->JAWARA blend band.
        (ERA5 winds are sponge-damped above ~45 km -- taken from JAWARA there anyway.)
  h   : night-mean u (solid) and v (dashed) of ERA5, JAWARA and the balanced input.

The grey band at 40-60 km in the profile panels is blend_m of the background builder: above it
the model background is pure JAWARA, i.e. the 55-65 km phase-line region.

A summary table (55-65 km band and neighbours) prints per source: u, |U|, N, the predicted
lambda_z and the saturation amplitude T'_sat = T N u / g, next to the measured lambda_z.

Run on JUPITER (site-aware paths also resolve on Levante):
    module load Stages/2026 GCC Python/3.13.5 netCDF
    cd .../mapy/src && .../venvs/post-venv/bin/python background_vs_coral.py \
        [CASE] [t2|t15|t60]
    CASE: sam_180616 (default)
"""

import datetime as dt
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

from filter import butterworth_filter
from lidar_obs_sims_curtains import (
    BW_ORDER, LABEL_BOX_CIRCLE, LABEL_BOX_ROUND, OBS_RES, OBS_RES_ORDER, OUTDIR,
    PERT_CLIM, PERT_CMAP, SCRATCH, TEMP_CLIM, TEMP_CMAP, VERT_CUTOFF_KM, WORK,
    XLBL, XPP, YPP, find_obs, load_input_lidar, load_obs, run_config, vertical_primes,
)

CASES = {
    "sam_180616": {
        "obs_stamp": "20180616-2101",
        "xlim_utc": (dt.datetime(2018, 6, 16, 21, 0), dt.datetime(2018, 6, 17, 9, 0)),
        "era5": WORK / "data/era5-data/sam3d_180616-ml-int.nc",
        "jawara": WORK / "mapy/data/jawara/jawara_sam_180616.nc",
        # The bb named here only serves to NAME the input directory (its config snapshot's
        # time_dependent_bc.input_directory) whose balanced columns panels b/c/d/h show.
        # NB the campaign no longer shares ONE input set: since 2026-08-06 the production
        # runs use the WIND-BLEND set (BLEND_M_WIND (30,50), mass fields still BLEND_M
        # (40,60)). Pointing this at a pre-wblend run is not cosmetic -- balance_adjust_theta
        # adjusts theta to balance the BLENDED WINDS, so the input's N^2 in panel c differs
        # between the two sets even though BLEND_M itself is unchanged.
        "input_from": SCRATCH / "sam_dear_moist_21utc_z120_aniso_wb",
        "out": "background_vs_coral_180616.png",
    },
    # the pre-2026-08-06 (40,60)-wind input set, kept so the two backgrounds can be diffed
    "sam_180616_oldblend": {
        "obs_stamp": "20180616-2101",
        "xlim_utc": (dt.datetime(2018, 6, 16, 21, 0), dt.datetime(2018, 6, 17, 9, 0)),
        "era5": WORK / "data/era5-data/sam3d_180616-ml-int.nc",
        "jawara": WORK / "mapy/data/jawara/jawara_sam_180616.nc",
        "input_from": SCRATCH / "sam_dear_moist_21utc_z120_aniso",
        "out": "background_vs_coral_180616_oldblend.png",
    },
    # darwin_240718: raw sources per the input files' provenance attrs; on Jupiter only
    # after transfer_era5_jawara_levante_to_jupiter.sh has pulled them (added 2026-08-07).
    # Its BC inputs were built with blend_m_wind (40,60) -- this figure answers whether
    # the (30,50) wind blend should be adopted for this case too.
    "darwin_240718": {
        "obs_stamp": "20240718-2136",
        "xlim_utc": (dt.datetime(2024, 7, 18, 20, 0), dt.datetime(2024, 7, 19, 4, 0)),
        "era5": WORK / "data/era5-data/sam3d_240718-ml-int.nc",
        "jawara": WORK / "mapy/data/jawara/jawara_sam_240718.nc",
        "input_from": SCRATCH / "darwin_dear_moist_aniso",
        "out": "background_vs_coral_240718.png",
    },
}

G = 9.80665
CP = 1004.7
BLEND_KM = (40.0, 60.0)          # blend_m of the background builder, ERA5 -> JAWARA
ZLIM_KM = (20.0, 100.0)
OBS_PROF_ZMAX_M = 85.0e3         # CORAL night-mean profiles are photon-noise above this
UMIN_MS = 2.0                    # below this the lambda_z prediction is meaningless
LZ_CUTOFFS_KM = (VERT_CUTOFF_KM, 30.0)   # standard filter + a longer one (clipping check)
LZ_CENTERS_KM = np.arange(30.0, 82.5, 5.0)
LZ_HALF_KM = 12.0                # sliding FFT window half width
LZ_RANGE_KM = (5.0, 28.0)        # accepted dominant wavelengths (window resolves no more)
DIAG_BANDS_KM = ((40, 50), (50, 60), (55, 65), (60, 70), (70, 80))

WIND_CLIM = (0.0, 120.0)
WIND_CMAP = "viridis"

C_OBS, C_ERA5, C_JAW, C_INP = "#E31A1C", "#E69F00", "#56B4E9", "#009E73"
PROF_LW = 1.2

CBAR_WIDTH_FRAC = 0.62
FIGSIZE = (16.8, 9.6)
DPI = 150


def primes(temp, dz_m, cutoff_km):
    """T' of a (time, z) field: vertical Butterworth high-pass with a given cutoff."""
    tp, _ = butterworth_filter(temp, cutoff=1.0 / cutoff_km,
                               fs=1.0 / (dz_m / 1000.0), order=BW_ORDER, mode="both")
    return tp


def lowpass_profile(prof, z):
    """Background part (lambda_z > VERT_CUTOFF_KM) of one profile on a uniform grid --
    the same separation the CORAL background gets, so N^2 / lambda_z compare like with
    like.  ERA5 carries its own resolved stationary mountain wave at the CORAL point
    (N^2 up to 9e-4 near 42 km); without this the 'background' N^2 would include it."""
    good = np.isfinite(prof)
    if good.sum() < 16:
        return prof
    out = prof.copy()
    dz_m = float(np.median(np.diff(z[good])))
    out[good] = prof[good] - primes(prof[None, good], dz_m, VERT_CUTOFF_KM)[0]
    return out


def load_point_column(path, lat, lon):
    """t, u, v of a (time, level, lat, lon) dataset bilinearly interpolated to one point.
    Returns (times UTC, z m, {'t','u','v'} on (time, z)).  Times are decoded from the
    file's own units attribute, so any reference date works (sam vs darwin cutouts)."""
    ds = xr.open_dataset(path)                     # decode_times=True -> datetime64
    col = ds[["t", "u", "v"]].interp(latitude=lat, longitude=lon)
    ns = np.asarray(ds["time"].values, "datetime64[ns]").astype(np.int64)
    times = np.array([dt.datetime(1970, 1, 1) + dt.timedelta(seconds=float(s) / 1e9)
                      for s in ns])
    z = np.asarray(ds["level"].values, float)
    fields = {k: np.asarray(col[k].values, float) for k in ("t", "u", "v")}
    ds.close()
    return times, z, fields


def window_mean(times, field, xlim):
    """Night-mean profile of a (time, z) field over the case window."""
    sel = np.array([xlim[0] <= t <= xlim[1] for t in times])
    if not sel.any():
        return np.full(field.shape[1], np.nan)
    return np.nanmean(field[sel], axis=0)


def brunt_squared(t_bar, z):
    """N^2 = g/T (dT/dz + g/cp) of a night-mean temperature profile."""
    with np.errstate(invalid="ignore"):
        return G / t_bar * (np.gradient(t_bar, z) + G / CP)


def theory_lz(u_bar, n2):
    """Stationary-wave lambda_z = 2 pi u / N in km, masked where u or N make it meaningless."""
    n = np.sqrt(np.where(n2 > 0.0, n2, np.nan))
    lz = 2.0 * np.pi * u_bar / n / 1000.0
    lz[np.asarray(u_bar) < UMIN_MS] = np.nan
    return lz


def dominant_lz(tp_bar, z):
    """Dominant vertical wavelength of a time-mean T' profile from a sliding, Hann-windowed,
    zero-padded FFT.  Returns a list of (z_center km, lambda_z km, modal amplitude K)."""
    dz_km = float(np.median(np.diff(z))) / 1000.0
    out = []
    for zc in LZ_CENTERS_KM:
        sel = np.abs(z / 1000.0 - zc) <= LZ_HALF_KM
        seg = tp_bar[sel]
        if seg.size < 16 or np.isfinite(seg).mean() < 0.8:
            continue
        seg = np.where(np.isfinite(seg), seg, 0.0)
        seg = seg - seg.mean()
        win = np.hanning(seg.size)
        n = 8 * seg.size
        spec = np.abs(np.fft.rfft(seg * win, n))
        freq = np.fft.rfftfreq(n, d=dz_km)              # cycles / km
        with np.errstate(divide="ignore"):
            lz = np.where(freq > 0.0, 1.0 / freq, np.inf)
        ok = (lz >= LZ_RANGE_KM[0]) & (lz <= LZ_RANGE_KM[1])
        if not ok.any():
            continue
        i = int(np.argmax(spec[ok]))
        amp = 2.0 * spec[ok][i] / win.sum()             # modal amplitude in K
        out.append((float(zc), float(lz[ok][i]), float(amp)))
    return out


def band_mean(z, prof, band_km):
    sel = (z >= band_km[0] * 1e3) & (z < band_km[1] * 1e3)
    return float(np.nanmean(prof[sel])) if sel.any() else np.nan


def print_diagnostics(sources, obs_lz, xlim):
    """Per band: u, |U|, N, predicted lambda_z and saturation T'_sat for every background,
    next to the measured lambda_z / amplitude."""
    for band in DIAG_BANDS_KM:
        print(f"--- {band[0]}-{band[1]} km (night mean {xlim[0]:%H}-{xlim[1]:%H} UTC) ---")
        for src in sources:
            u = band_mean(src["z"], src["u_bar"], band)
            uu = band_mean(src["z"], np.hypot(src["u_bar"], src["v_bar"]), band)
            n2 = band_mean(src["z"], src["n2"], band)
            tb = band_mean(src["z"], src["t_bar"], band)
            n = np.sqrt(n2) if n2 > 0 else np.nan
            lz = 2 * np.pi * u / n / 1e3 if u > UMIN_MS else np.nan
            sat = tb * n * u / G if u > 0 else np.nan
            print(f"  {src['short']:>7}: u = {u:6.1f}  |U| = {uu:6.1f} m/s   "
                  f"N = {n * 1e2:5.2f}e-2 s-1   lambda_z(u) = {lz:5.1f} km   "
                  f"T'_sat = {sat:5.1f} K")
        for cutoff, points in obs_lz.items():
            hits = [p for p in points if band[0] <= p[0] <= band[1]]
            for zc, lz, amp in hits:
                print(f"  CORAL ({cutoff:.0f} km filter): z = {zc:.0f} km  "
                      f"lambda_z = {lz:5.1f} km  amplitude = {amp:4.1f} K")


def draw_time_axis(ax, xlim):
    ax.set_xlim(mdates.date2num(xlim[0]), mdates.date2num(xlim[1]))
    ax.xaxis.set_major_locator(mdates.HourLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H"))


def main():
    argv = [a.lower() for a in sys.argv[1:]]
    case = CASES[next((a for a in argv if a in CASES), "sam_180616")]
    obs_want = next((OBS_RES[a] for a in argv if a in OBS_RES), OBS_RES_ORDER[0])
    xlim = case["xlim_utc"]

    # ---- CORAL ----
    obs_file, obs_res = find_obs(case["obs_stamp"], obs_want)
    o_times, o_z, o_temp = load_obs(obs_file)
    with xr.open_dataset(obs_file, decode_times=False) as ds:
        lat = float(ds["station_latitude"].values[0])
        lon = float(ds["station_longitude"].values[0]) % 360.0
    print(f"CORAL {obs_res} at ({lat:.3f}, {lon - 360.0:.3f}): "
          f"{o_times[0]:%d %H:%M} - {o_times[-1]:%d %H:%M} UTC")
    o_dz = float(np.median(np.diff(o_z)))
    o_tp = vertical_primes(o_temp, o_dz)
    o_sel = np.array([xlim[0] <= t <= xlim[1] for t in o_times])
    frac = np.isfinite(o_temp[o_sel]).mean(axis=0)
    o_bg_bar = np.nanmean((o_temp - o_tp)[o_sel], axis=0)
    o_bg_bar[(frac < 0.5) | (o_z > OBS_PROF_ZMAX_M)] = np.nan   # gaps up high + photon noise
    obs_lz = {}
    for cutoff in LZ_CUTOFFS_KM:
        tp_bar = np.nanmean(primes(o_temp, o_dz, cutoff)[o_sel], axis=0)
        tp_bar[(frac < 0.5) | (o_z > OBS_PROF_ZMAX_M)] = np.nan
        obs_lz[cutoff] = dominant_lz(tp_bar, o_z)

    # ---- backgrounds at the CORAL point ----
    e_times, e_z, e_f = load_point_column(case["era5"], lat, lon)
    j_times, j_z, j_f = load_point_column(case["jawara"], lat, lon)

    sources = [
        {"short": "ERA5", "color": C_ERA5, "times": e_times, "z": e_z,
         "t_bar": window_mean(e_times, e_f["t"], xlim),
         "u_bar": window_mean(e_times, e_f["u"], xlim),
         "v_bar": window_mean(e_times, e_f["v"], xlim),
         "speed": np.hypot(e_f["u"], e_f["v"])},
        {"short": "JAWARA", "color": C_JAW, "times": j_times, "z": j_z,
         "t_bar": window_mean(j_times, j_f["t"], xlim),
         "u_bar": window_mean(j_times, j_f["u"], xlim),
         "v_bar": window_mean(j_times, j_f["v"], xlim),
         "speed": np.hypot(j_f["u"], j_f["v"])},
    ]

    input_dir = run_config(case["input_from"]).get("time_dependent_bc", {}).get("input_directory")
    if input_dir:
        i_times, i_z, i_fields = load_input_lidar(str(input_dir).strip())
        if i_times.size:
            sources.append({"short": "input", "color": C_INP, "times": i_times, "z": i_z,
                            "t_bar": window_mean(i_times, i_fields["temp"], xlim),
                            "u_bar": window_mean(i_times, i_fields["u"], xlim),
                            "v_bar": window_mean(i_times, i_fields["v"], xlim)})
    for src in sources:                     # night mean -> background (see lowpass_profile)
        for key in ("t_bar", "u_bar", "v_bar"):
            src[key] = lowpass_profile(src[key], src["z"])
        src["n2"] = brunt_squared(src["t_bar"], src["z"])

    print_diagnostics(sources, obs_lz, xlim)

    # ---- figure: strip for the horizontal colorbars + 2 x 4 panels, shared altitude ----
    fig = plt.figure(figsize=FIGSIZE, constrained_layout=True)
    fig.get_layout_engine().set(h_pad=0.01, hspace=0.012)
    gs = fig.add_gridspec(3, 4, height_ratios=[0.16, 1, 1],
                          width_ratios=[1.25, 0.85, 0.85, 0.85])
    fig.add_subplot(gs[0, :]).axis("off")                # reserves the colorbar strip
    ax = np.empty((2, 4), dtype=object)
    ax[0, 0] = fig.add_subplot(gs[1, 0])
    ax[1, 0] = fig.add_subplot(gs[2, 0], sharex=ax[0, 0], sharey=ax[0, 0])
    for j in (1, 2, 3):
        ax[0, j] = fig.add_subplot(gs[1, j], sharey=ax[0, 0])
    ax[1, 1] = fig.add_subplot(gs[2, 1], sharex=ax[0, 0], sharey=ax[0, 0])
    ax[1, 2] = fig.add_subplot(gs[2, 2], sharex=ax[0, 0], sharey=ax[0, 0])
    ax[1, 3] = fig.add_subplot(gs[2, 3], sharey=ax[0, 0])

    # a/e: the measurement, same rendering as the curtain-comparison figure
    z_km = o_z / 1000.0
    zsel = (z_km >= ZLIM_KM[0] - 1.0) & (z_km <= ZLIM_KM[1] + 1.0)
    x = mdates.date2num(o_times)
    ax[0, 0].pcolormesh(x, z_km[zsel], o_temp[:, zsel].T, cmap=TEMP_CMAP,
                        vmin=TEMP_CLIM[0], vmax=TEMP_CLIM[1], shading="nearest", rasterized=True)
    ax[1, 0].pcolormesh(x, z_km[zsel], o_tp[:, zsel].T, cmap=PERT_CMAP,
                        vmin=PERT_CLIM[0], vmax=PERT_CLIM[1], shading="nearest", rasterized=True)

    # f/g: |U| time curtains of the two backgrounds
    for a, src in zip((ax[1, 1], ax[1, 2]), sources[:2]):
        zc = src["z"] / 1000.0
        a.pcolormesh(mdates.date2num(src["times"]), zc, src["speed"].T, cmap=WIND_CMAP,
                     vmin=WIND_CLIM[0], vmax=WIND_CLIM[1], shading="nearest", rasterized=True)
        for zb in BLEND_KM:
            a.axhline(zb, color="w", lw=0.8, ls="--", alpha=0.8)

    # profile panels: blend band + the lines
    for a in (ax[0, 1], ax[0, 2], ax[0, 3], ax[1, 3]):
        a.axhspan(*BLEND_KM, color="0.92", zorder=0)
    ax[0, 1].text(0.97, (BLEND_KM[0] + BLEND_KM[1]) / 2, "ERA5 $\\to$ JAWARA\nblend",
                  transform=ax[0, 1].get_yaxis_transform(), ha="right", va="center",
                  fontsize=7, color="0.4")

    ax[0, 1].plot(o_bg_bar, z_km, color=C_OBS, lw=PROF_LW, label="CORAL background")
    for src in sources:
        ax[0, 1].plot(src["t_bar"], src["z"] / 1000.0, color=src["color"], lw=PROF_LW,
                      label={"input": "input (balanced blend)"}.get(src["short"], src["short"]))
        ax[0, 2].plot(src["n2"] * 1e4, src["z"] / 1000.0, color=src["color"], lw=PROF_LW)
        ax[0, 3].plot(theory_lz(src["u_bar"], src["n2"]), src["z"] / 1000.0,
                      color=src["color"], lw=PROF_LW)
        ax[0, 3].plot(theory_lz(np.hypot(src["u_bar"], src["v_bar"]), src["n2"]),
                      src["z"] / 1000.0, color=src["color"], lw=PROF_LW * 0.8, ls=":")
        ax[1, 3].plot(src["u_bar"], src["z"] / 1000.0, color=src["color"], lw=PROF_LW)
        ax[1, 3].plot(src["v_bar"], src["z"] / 1000.0, color=src["color"], lw=PROF_LW, ls="--")
    o_n2 = brunt_squared(o_bg_bar, o_z)
    ax[0, 2].plot(o_n2 * 1e4, z_km, color=C_OBS, lw=PROF_LW)

    # d: measured lambda_z markers, area ~ modal amplitude
    for cutoff, filled in zip(LZ_CUTOFFS_KM, (True, False)):
        pts = obs_lz[cutoff]
        if not pts:
            continue
        zc, lz, amp = np.array(pts).T
        ax[0, 3].scatter(lz, zc, s=np.clip(14.0 * amp, 12.0, 160.0),
                         facecolors=C_OBS if filled else "none", edgecolors=C_OBS,
                         lw=1.1, zorder=5)
    ax[0, 3].axvline(VERT_CUTOFF_KM, color="0.5", lw=0.7, ls="--")
    ax[0, 3].text(VERT_CUTOFF_KM, 0.99, " $T'$ cutoff", transform=ax[0, 3].get_xaxis_transform(),
                  ha="left", va="top", fontsize=7, color="0.4", rotation=90)

    # axes cosmetics
    ax[0, 0].set_ylim(*ZLIM_KM)
    draw_time_axis(ax[0, 0], xlim)
    for a in (ax[1, 0], ax[1, 1], ax[1, 2]):
        a.set_xlabel(f"time (UTC), {xlim[0]:%d}-{xlim[1]:%d %b %Y}")
    ax[0, 0].tick_params(labelbottom=False)
    for a, lbl, lim in ((ax[0, 1], "temperature / K", (165.0, 295.0)),
                        (ax[0, 2], r"$N^2$ / $10^{-4}$ s$^{-2}$", (0.0, 9.0)),
                        (ax[0, 3], r"$\lambda_z$ / km", (0.0, 30.0))):
        a.set_xlim(*lim)
        a.set_xlabel(lbl)
        a.xaxis.set_ticks_position("top")
        a.xaxis.set_label_position("top")
    ax[1, 3].set_xlim(-40.0, 130.0)
    ax[1, 3].set_xlabel(r"$u$, $v$ / m$\,$s$^{-1}$")
    ax[1, 3].axvline(0.0, color="0.6", lw=0.6, zorder=1)
    for a in (ax[0, 0], ax[1, 0]):
        a.set_ylabel("altitude / km")
    for a in ax.ravel()[np.array([1, 2, 3, 5, 6, 7])]:
        a.tick_params(labelleft=False)
    for a in ax.ravel():
        a.grid(True)

    # legends
    ax[0, 1].legend(loc="lower right", fontsize=7, framealpha=0.9, handlelength=1.4)
    ax[0, 3].legend(handles=[
        Line2D([], [], color="0.25", lw=PROF_LW, label=r"$2\pi\,\bar u/N$"),
        Line2D([], [], color="0.25", lw=PROF_LW * 0.8, ls=":", label=r"$2\pi\,|\bar U|/N$"),
        Line2D([], [], color=C_OBS, marker="o", ls="none", label=f"CORAL ({LZ_CUTOFFS_KM[0]:.0f} km filter)"),
        Line2D([], [], color=C_OBS, marker="o", mfc="none", ls="none", label=f"CORAL ({LZ_CUTOFFS_KM[1]:.0f} km filter)"),
    ], loc="lower right", fontsize=7, framealpha=0.9, handlelength=1.4)
    ax[1, 3].legend(handles=[
        Line2D([], [], color="0.25", lw=PROF_LW, label=r"$\bar u$"),
        Line2D([], [], color="0.25", lw=PROF_LW, ls="--", label=r"$\bar v$"),
    ], loc="lower right", fontsize=7, framealpha=0.9, handlelength=1.4)

    # panel labels
    night = f"{o_times[0]:%d %b %Y}"
    win = f"{xlim[0]:%H}-{xlim[1]:%H} UTC"
    for a, txt, bold in ((ax[0, 0], f"CORAL {obs_res} ({night})", True),
                         (ax[0, 1], rf"$\bar T$ {win}", True),
                         (ax[0, 2], r"$N^2$ from $\bar T$", True),
                         (ax[0, 3], r"$\lambda_z$: background vs measured", True),
                         (ax[1, 0], rf"$T'$ ($\lambda_z <$ {VERT_CUTOFF_KM:.0f} km)", False),
                         (ax[1, 1], r"ERA5 $|U|$ at CORAL", True),
                         (ax[1, 2], r"JAWARA $|U|$ at CORAL", True),
                         (ax[1, 3], rf"$\bar u$, $\bar v$ {win}", True)):
        a.text(XLBL, YPP, txt, transform=a.transAxes, weight="bold" if bold else None,
               bbox=LABEL_BOX_ROUND, zorder=6)
    ax[1, 1].text(XLBL, 0.025, "sponge-damped above ~45 km", transform=ax[1, 1].transAxes,
                  fontsize=7, color="0.25", bbox=LABEL_BOX_ROUND, zorder=6)
    for label, a in zip("abcdefgh", ax.ravel()):
        a.text(XPP, YPP, label, transform=a.transAxes, ha="right", weight="bold",
               bbox=LABEL_BOX_CIRCLE, zorder=6)

    # colorbars into the reserved strip, centred over their columns (reference style);
    # the strip must clear the b/c/d top-side tick + axis labels -> tightbbox, not position
    fig.canvas.draw()
    fig.set_layout_engine("none")
    inv = fig.transFigure.inverted()
    renderer = fig.canvas.get_renderer()
    top = max(a.get_tightbbox(renderer).transformed(inv).y1 for a in ax[0])
    bar_y, bar_h = top + 0.008, 0.016
    for cols, mappable, label in (
            ((0, 0), ScalarMappable(Normalize(*TEMP_CLIM), TEMP_CMAP), "temperature / K"),
            ((1, 1), ScalarMappable(Normalize(*PERT_CLIM), PERT_CMAP), r"$T'$ / K"),
            ((2, 3), ScalarMappable(Normalize(*WIND_CLIM), WIND_CMAP), r"$|U|$ / m$\,$s$^{-1}$")):
        x0 = ax[0, cols[0]].get_position().x0
        span = ax[0, cols[1]].get_position().x1 - x0
        cax = fig.add_axes([x0 + 0.5 * (1.0 - CBAR_WIDTH_FRAC) * span, bar_y,
                            CBAR_WIDTH_FRAC * span, bar_h])
        cb = fig.colorbar(mappable, cax=cax, orientation="horizontal", extend="both")
        cb.set_label(label)
        cb.ax.xaxis.set_ticks_position("top")
        cb.ax.xaxis.set_label_position("top")

    OUTDIR.mkdir(parents=True, exist_ok=True)
    out = OUTDIR / case["out"]
    fig.savefig(out, dpi=DPI, facecolor="w")
    plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    main()
