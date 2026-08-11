#!/usr/bin/env python
"""Quantitative SGS-sensitivity comparison at CORAL: 3 h mean vertical profiles.

One row of four panels sharing the altitude axis, each showing every simulation of the
2018-06-16/17 sensitivity set plus the CORAL measurement, averaged over a fixed window
(default 03:00-06:00 UTC on 17 June, i.e. 6-9 h into the 21 UTC runs):

  a  mean temperature T(z)
  b  mean static stability N^2(z) = g/T (dT/dz + g/cp), computed per record from the
     Butterworth BACKGROUND T_bwf (lambda_z > 20 km) and then time-averaged
  c  wave amplitude sqrt(<T'^2>) with T' = T - T_bwf (vertical Butterworth, 20 km cutoff)
  d  a fourth, selectable panel (CLI token, default "small"):
       small : sqrt(<T'^2>) of a 3-10 km BAND of vertical wavelengths -- the scales the
               SGS scheme actually acts on, still resolved by both model and lidar.  This
               is the panel that separates the schemes; panel c is dominated by the
               primary mountain wave, which no SGS choice changes much.
       ep    : gravity-wave potential energy density Ep = 0.5 (g/N)^2 <(T'/T_bwf)^2>,
               the standard lidar quantity (combines c and b in one number)
       wind  : mean u (solid) and v (dashed) -- models only, no measurement, but it shows
               the self-induced deceleration that shortens lambda_z in the duct

All model columns are virtual lidars at the CORAL grid point (slices_x.nc, x=y=0) and are
box-car degraded to the effective resolution of the CORAL product in use (T<t>Z<dz> ->
<t> min x <dz> m running mean, as in lidar_obs_sims_curtains) BEFORE the Butterworth
filter, so model and measurement are compared at the same resolution.  CLI "raw" disables
the matching.

The measured amplitudes in panels c/d carry photon noise, which is small at 40 km but
several K above 70 km.  The dashed black curve is the noise-corrected observation: the
per-point `temperature_err` is propagated through the SAME filter chain by Monte Carlo
(white noise, box-car correlated over the product's vertical resolution) and subtracted in
variance, sqrt(max(rms^2 - rms_noise^2, 0)).  The solid black curve is the raw one.

A metric table (mean T bias, N^2 bias, T' rms ratio and the correlation of the 3 h mean T'
profile = phase skill) is printed per altitude band, which is what the figure is for:
deciding which SGS setting reproduces the observed wave field best.

Runs that have not yet reached the end of the window are drawn dashed and their partial
coverage is printed and put in the legend -- the script is safe to run while jobs are still
going, it just averages what exists inside the window.

"extra" adds the members of EXTRA_RUNS -- runs that are not SGS variants (the z0 twin), kept
out of the default figure so it stays a clean closure comparison.

Run on JUPITER (site-aware paths also resolve on Levante):
    module load Stages/2026 GCC Python/3.13.5 netCDF
    cd .../mapy/src && .../venvs/post-venv/bin/python sgs_profiles_vs_coral.py \
        [small|ep|wind] [t2|t15|t60] [HH-HH | HH:MM-HH:MM] [raw] [nosmooth] [extra]
"""

import datetime as dt
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import xarray as xr

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.ndimage import uniform_filter1d

from filter import butterworth_filter
# single source of truth for paths, the CORAL reader and the virtual-lidar extraction
from lidar_obs_sims_curtains import (
    DZ_UNIFORM_M, OBS_RES, OBS_RES_ORDER, OUTDIR, SCRATCH,
    find_obs, load_obs, load_virtual_lidar, match_lidar_sampling, obs_resolution,
    run_reftime, slices_file,
)

HERE = Path(__file__).resolve().parent
plt.style.use(HERE / "latex_default.mplstyle")

# ---------------------------------------------------------------- the experiment ----
# 2026-08-08 diffusion/SGS sensitivity set on the wind-blend reference: every member is
# ONE switch away from the reference (z120/nz541 grid, top_tscale 150, imex 0.5,
# BLEND_M_WIND (30,50) inputs, 21 UTC start).  See the campaign notes for why "no SGS"
# needs two runs: diffusion.enabled False also deletes the surface drag, so member "iles"
# keeps the drag with K=0 and member "nodiff" drops both -- their difference IS the
# surface-stress contribution.
OBS_STAMP = "20180616-2101"                        # CORAL night 16 -> 17 June 2018
T0_DEFAULT = dt.datetime(2018, 6, 16, 21, 0)       # fallback if a run has no reftime
WINDOW_UTC = (dt.datetime(2018, 6, 17, 3, 0), dt.datetime(2018, 6, 17, 6, 0))

RUNS = [
    ("aniso Deardorff (reference)", "aniso", "sam_dear_moist_21utc_z120_aniso_wb", "#0072B2"),
    ("isotropic Deardorff", "iso", "sam_dear_moist_21utc_z120_iso_wb", "#009E73"),
    ("aniso + molecular visc.", "aniso+mv", "sam_dear_moist_21utc_z120_aniso_wb_mv", "#E69F00"),
    ("ILES ($K=0$, surface drag on)", "iles", "sam_dear_moist_21utc_z120_iles_wb", "#CC79A7"),
    ("no diffusion (no SGS, no drag)", "nodiff", "sam_dear_moist_21utc_z120_nodiff_wb", "#7B3FA0"),
]
# Not SGS variants -- kept out of the default figure so it stays a clean closure comparison.
# CLI token "extra" appends them (job 1293574: the z0 0.5 -> 0.1 m twin of the reference,
# testing whether less surface stress means less wave forcing, as iles-vs-nodiff implied).
EXTRA_RUNS = [
    (r"aniso, $z_0 = 0.1$ m", "z0=0.1", "sam_dear_moist_21utc_z120_aniso_wb_z01", "#D55E00"),
    # block-MEAN orography, the only change from the reference (ridge -18.3%, terrain
    # amplitude ratio 0.74-0.80). Expect ~20% less T' and the 36-48 km saturation ratio
    # dropping from ~1.0-1.16 to ~0.8-0.93, i.e. onto the measured profile.
    # RERUN as job 1307120 (2026-08-11), which replaced job 1301577 in the same output dir:
    # 1301577's config had `&infile` pointing at the block-MAX input set while its BC
    # directory was the meanorog one, so its initial/ambient/relaxation state sat on a
    # terrain-following grid differing by up to 1008 m at the surface (0 above ~13 km).
    ("aniso, block-mean orography", "meanorog",
     "sam_dear_moist_21utc_z120_aniso_wb_meanorog", "#000080"),
    # job 1307106: the meanorog run above, but fed the b3050_sharp8s6 inputs -- mass blend
    # (30,50) plus a Gaussian +8 K at 60 km, sigma 6 km, giving the background a real
    # stratopause instead of JAWARA's near-isothermal 55-70 km layer. The one variable that
    # targets the 55-60 km amplitude through the BACKGROUND rather than through the SGS.
    ("aniso, mean orog + sharp stratopause", "meanorog+sharp",
     "sam_dear_moist_21utc_z120_aniso_meanorog_sharp", "#8C510A"),
]
OBS_COLOR = "black"

VERT_CUTOFF_KM = 20.0      # T' = T - T_bwf, vertical Butterworth (same as every other script)
BW_ORDER = 5
SMALL_BAND_KM = (3.0, 10.0)   # panel "small": band-passed lambda_z, SGS-sensitive scales
ZLIM_KM = (25.0, 85.0)
STAT_BANDS_KM = ((25.0, 40.0), (40.0, 55.0), (55.0, 70.0), (70.0, 85.0))

MIN_VALID_FRAC = 0.5       # a level needs this fraction of finite records to be averaged
N_NOISE = 20               # Monte-Carlo realisations for the measurement-noise correction
NOISE_SEED = 20180616
# A 3 h average over a quasi-stationary mountain wave leaves the wave's own nodes in
# sqrt(<T'^2>): the profile oscillates with lambda_z/2, which makes six curves unreadable
# and says nothing about the SGS scheme.  The VARIANCE is therefore running-averaged over
# roughly one vertical wavelength to give the amplitude ENVELOPE (CLI "nosmooth" disables).
SMOOTH_VAR_KM = 5.0

G = 9.80665
CP = 1004.5

MATCH_LIDAR_SAMPLING = True
PANELS = ("small", "ep", "wind")

LW = 1.3
LW_OBS = 2.0
FIGSIZE = (15.0, 6.6)
DPI = 150
XLBL, YPP = 0.04, 0.955
LABEL_BOX_CIRCLE = {"boxstyle": "circle", "lw": 0.67, "facecolor": "white", "edgecolor": "black"}


# ------------------------------------------------------------------- diagnostics ----
def highpass(temp, dz_m, cutoff_km):
    """Perturbation (lambda_z < cutoff) and background (> cutoff) of a (time, z) field."""
    return butterworth_filter(temp, cutoff=1.0 / cutoff_km, fs=1.0 / (dz_m / 1000.0),
                              order=BW_ORDER, mode="both")


def bandpass(temp, dz_m, band_km):
    """Keep only band_km[0] < lambda_z < band_km[1] of a (time, z) field."""
    short, _ = highpass(temp, dz_m, band_km[1])          # lambda_z < long end
    _, keep = highpass(short, dz_m, band_km[0])          # drop lambda_z < short end
    return keep


def brunt_vaisala_sq(tbg, z_m):
    """N^2 from a background temperature profile: g/T (dT/dz + g/cp), on (time, z)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dtdz = np.gradient(tbg, z_m, axis=1)
        return G / tbg * (dtdz + G / CP)


def window_mean(field, keep):
    """Time mean over the selected records, masked where too few of them are finite."""
    sel = field[keep]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mean = np.nanmean(sel, axis=0)
    enough = np.isfinite(sel).sum(axis=0) >= max(1, int(MIN_VALID_FRAC * sel.shape[0]))
    return np.where(enough, mean, np.nan)


def smooth_profile(prof, dz_m, win_km=None):
    """NaN-aware running mean of a profile over win_km (the amplitude envelope)."""
    win_km = SMOOTH_VAR_KM if win_km is None else win_km
    n = int(round(win_km * 1000.0 / dz_m))
    if n <= 1:
        return prof
    good = np.isfinite(prof)
    filled = np.where(good, prof, 0.0)
    num = uniform_filter1d(filled, size=n, axis=-1, mode="nearest")
    den = uniform_filter1d(good.astype(float), size=n, axis=-1, mode="nearest")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.where(good & (den > 0.0), num / den, np.nan)


def window_var(field, keep, dz_m, smooth):
    """<field^2> over the selected records, running-averaged in z to the envelope."""
    var = window_mean(field ** 2, keep)
    return smooth_profile(var, dz_m) if smooth else var


def noise_var(err, dz_m, res_z_m, keep, kind, band_km, smooth):
    """Monte-Carlo variance that pure measurement noise produces in a filtered quantity.

    `err` is the (time, z) 1-sigma temperature error.  White noise on the 100 m grid would
    understate the noise left after the Butterworth filter, because the CORAL product is
    already smoothed over res_z_m: the noise is correlated over that many bins.  So the
    realisations are box-car correlated over res_z_m, renormalised to unit variance, scaled
    by `err`, and pushed through the SAME filter chain as the data.
    """
    rng = np.random.default_rng(NOISE_SEED)
    n_box = max(1, int(round(res_z_m / dz_m)))
    finite = np.isfinite(err)
    acc = np.zeros(err.shape)
    for _ in range(N_NOISE):
        w = rng.standard_normal(err.shape)
        if n_box > 1:
            w = uniform_filter1d(w, size=n_box, axis=1, mode="nearest") * np.sqrt(n_box)
        w = np.where(finite, w * err, np.nan)
        f = (bandpass(w, dz_m, band_km) if kind == "small"
             else highpass(w, dz_m, VERT_CUTOFF_KM)[0])
        acc += np.where(np.isfinite(f), f ** 2, np.nan)
    return window_var(np.sqrt(acc / N_NOISE), keep, dz_m, smooth)


def denoise(var, var_noise):
    """Observed amplitude with the noise variance removed (never below zero)."""
    return np.sqrt(np.maximum(var - var_noise, 0.0))


# ------------------------------------------------------------------------ sources ----
def prepare(src, obs_res, match, panel, smooth):
    """Filter one source and reduce it to the window means the panels need."""
    dz = src["dz_m"]
    if match and src["is_model"]:
        match_lidar_sampling(src, *obs_resolution(obs_res))

    tprime, tbg = highpass(src["temp"], dz, VERT_CUTOFF_KM)
    n2 = brunt_vaisala_sq(tbg, src["z"])
    keep = src["keep"]

    src["mean_temp"] = window_mean(src["temp"], keep)
    src["mean_n2"] = window_mean(n2, keep)
    src["mean_tbg"] = window_mean(tbg, keep)
    src["var_tprime"] = window_var(tprime, keep, dz, smooth)
    src["rms_tprime"] = np.sqrt(src["var_tprime"])
    src["mean_tprime"] = window_mean(tprime, keep)      # 3 h mean T' = quasi-stationary wave

    if panel == "small":
        src["var4"] = window_var(bandpass(src["temp"], dz, SMALL_BAND_KM), keep, dz, smooth)
        src["panel4"] = np.sqrt(src["var4"])
    elif panel == "ep":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ep = 0.5 * (G ** 2 / np.maximum(n2, 1e-6)) * (tprime / tbg) ** 2
        src["panel4"] = window_mean(ep, keep)
        if smooth:
            src["panel4"] = smooth_profile(src["panel4"], dz)
    else:                                                # wind: models only
        src["panel4"] = window_mean(src["u"], keep) if "u" in src else None
        src["panel4_v"] = window_mean(src["v"], keep) if "v" in src else None

    if not src["is_model"]:                              # measurement-noise correction
        res_z_m = obs_resolution(obs_res)[1]
        nvar = noise_var(src["err"], dz, res_z_m, keep, "prime", SMALL_BAND_KM, smooth)
        src["rms_tprime_dn"] = denoise(src["var_tprime"], nvar)
        if panel == "small":
            nvar4 = noise_var(src["err"], dz, res_z_m, keep, "small", SMALL_BAND_KM, smooth)
            src["panel4_dn"] = denoise(src["var4"], nvar4)
        elif panel == "ep":
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                n_ep = 0.5 * (G ** 2 / np.maximum(src["mean_n2"], 1e-6)) \
                    * nvar / src["mean_tbg"] ** 2
            src["panel4_dn"] = np.maximum(src["panel4"] - n_ep, 0.0)
    return src


def load_runs(window, obs_res, match, panel, smooth, extra=False):
    """Every existing member of the sensitivity set as a virtual lidar at CORAL."""
    sources = []
    for label, short, dirname, color in RUNS + (EXTRA_RUNS if extra else []):
        rundir = SCRATCH / dirname
        path = slices_file(rundir, (0.0, 0.0))
        if not path.exists():
            print(f"[!] {short}: no {path.name} in {rundir} -- skipped")
            continue
        t0 = run_reftime(rundir, T0_DEFAULT)
        times, z, fields = load_virtual_lidar(path, t0, (0.0, 0.0))
        if times.size == 0:
            print(f"[!] {short}: no written records yet -- skipped")
            continue
        keep = np.array([window[0] <= t <= window[1] for t in times])
        if not keep.any():
            print(f"[!] {short}: simulated {times[0]:%H:%M}-{times[-1]:%H:%M} UTC, "
                  f"nothing inside {window[0]:%H:%M}-{window[1]:%H:%M} -- skipped")
            continue
        covered = (times[keep][-1] - times[keep][0]).total_seconds() / 3600.0
        full = times[-1] >= window[1] - dt.timedelta(seconds=1)
        print(f"{short:>9}: {times[0]:%H:%M}-{times[-1]:%H:%M} UTC simulated, "
              f"{keep.sum()} records in the window ({covered:.2f} h"
              f"{'' if full else ', PARTIAL'})")
        sources.append(prepare({"label": label, "short": short, "color": color,
                                "is_model": True, "times": times, "z": z,
                                "dz_m": DZ_UNIFORM_M, "keep": keep, "full": full,
                                "covered": covered, **fields},
                               obs_res, match, panel, smooth))
    return sources


def load_measurement(obs_res, window, match, panel, smooth):
    """CORAL absolute temperature + its error, restricted to the same window."""
    path, res = find_obs(OBS_STAMP, obs_res)
    times, z, temp = load_obs(path)
    ds = xr.open_dataset(path, decode_times=False)
    err = np.where(temp > 0, np.asarray(ds["temperature_err"].values, float), np.nan)
    ds.close()
    err = np.where(np.isfinite(temp), err, np.nan)

    keep = np.array([window[0] <= t <= window[1] for t in times])
    if not keep.any():
        raise SystemExit(f"CORAL {res} covers {times[0]:%H:%M}-{times[-1]:%H:%M}, "
                         f"not the window {window[0]:%H:%M}-{window[1]:%H:%M}")
    print(f"    CORAL: {times[0]:%H:%M}-{times[-1]:%H:%M} UTC measured, "
          f"{keep.sum()} records in the window")
    src = {"label": f"CORAL {res}", "short": "CORAL", "color": OBS_COLOR, "is_model": False,
           "times": times, "z": z, "dz_m": float(np.median(np.diff(z))), "temp": temp,
           "err": err, "keep": keep, "full": True, "covered": 3.0}
    return prepare(src, res, match, panel, smooth), res


# --------------------------------------------------------------------- the metrics ----
def band_metrics(sources, obs, panel):
    """Per altitude band: how far each run sits from the measurement, and its phase skill."""
    print(f"\n{'band':>12} {'run':>10} {'dT':>7} {'dN2':>9} {'T_rms':>7} {'ratio':>6} "
          f"{'corr(T~)':>9} {'panel d':>9}")
    print("-" * 78)
    for z0, z1 in STAT_BANDS_KM:
        for src in sources:
            zi = src["z"] / 1000.0
            band = (zi >= z0) & (zi <= z1)
            ob = np.interp(src["z"], obs["z"], obs["mean_temp"], left=np.nan, right=np.nan)
            ob_n2 = np.interp(src["z"], obs["z"], obs["mean_n2"], left=np.nan, right=np.nan)
            ob_rms = np.interp(src["z"], obs["z"], obs.get("rms_tprime_dn", obs["rms_tprime"]),
                               left=np.nan, right=np.nan)
            ob_pr = np.interp(src["z"], obs["z"], obs["mean_tprime"], left=np.nan, right=np.nan)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                dT = np.nanmean((src["mean_temp"] - ob)[band])
                dn2 = np.nanmean((src["mean_n2"] - ob_n2)[band]) * 1e4
                rms = np.nanmean(src["rms_tprime"][band])
                ratio = rms / np.nanmean(ob_rms[band])
                a, b = src["mean_tprime"][band], ob_pr[band]
                ok = np.isfinite(a) & np.isfinite(b)
                corr = np.corrcoef(a[ok], b[ok])[0, 1] if ok.sum() > 10 else np.nan
                p4 = (np.nanmean(src["panel4"][band])
                      if src.get("panel4") is not None else np.nan)
            print(f"{f'{z0:.0f}-{z1:.0f} km':>12} {src['short']:>10} {dT:+7.2f} {dn2:+9.2f} "
                  f"{rms:7.2f} {ratio:6.2f} {corr:+9.2f} {p4:9.3f}")
        obs_p4 = obs.get("panel4_dn", obs.get("panel4"))
        if obs_p4 is not None and panel != "wind":
            zi = obs["z"] / 1000.0
            band = (zi >= z0) & (zi <= z1)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                print(f"{'':>12} {'CORAL':>10} {0.0:+7.2f} {0.0:+9.2f} "
                      f"{np.nanmean(obs.get('rms_tprime_dn', obs['rms_tprime'])[band]):7.2f} "
                      f"{1.0:6.2f} {1.0:+9.2f} {np.nanmean(obs_p4[band]):9.3f}")
        print()
    print("dT / dN2 = run minus CORAL (N^2 in 1e-4 s^-2); T_rms = model sqrt(<T'^2>) and its\n"
          "ratio to the noise-corrected measurement; corr(T~) = correlation of the 3 h MEAN\n"
          "T' profiles = how well the quasi-stationary wave phase is reproduced.")


# ----------------------------------------------------------------------- plotting ----
def band_limits(sources, key, pad=0.05, floor=None):
    """x limits from the plotted altitude band only (auto-scaling on the whole column
    would let the very cold/hot ends outside ZLIM_KM stretch the axis)."""
    lo, hi = np.inf, -np.inf
    for src in sources:
        v = src.get(key)
        if v is None:
            continue
        z_km = src["z"] / 1000.0
        v = np.asarray(v)[(z_km >= ZLIM_KM[0]) & (z_km <= ZLIM_KM[1])]
        if np.isfinite(v).any():
            lo, hi = min(lo, np.nanmin(v)), max(hi, np.nanmax(v))
    if not np.isfinite(lo):
        return None
    span = max(hi - lo, 1e-9)
    return (lo - pad * span if floor is None else floor, hi + pad * span)


def draw(sources, obs, panel, obs_res, window, match, out):
    fig, axes = plt.subplots(1, 4, figsize=FIGSIZE, sharey=True, constrained_layout=True)

    all_src = sources + [obs]      # the measurement has no panel-d curve in "wind" mode
    for src in all_src:
        z_km = src["z"] / 1000.0
        ls = "-" if src["full"] else "--"
        lw = LW_OBS if not src["is_model"] else LW
        lbl = src["label"] if src["full"] else f"{src['label']} [{src['covered']:.1f} h only]"
        axes[0].plot(src["mean_temp"], z_km, color=src["color"], lw=lw, ls=ls, label=lbl)
        axes[1].plot(src["mean_n2"] * 1e4, z_km, color=src["color"], lw=lw, ls=ls)
        axes[2].plot(src["rms_tprime"], z_km, color=src["color"], lw=lw, ls=ls)
        if src.get("panel4") is not None:
            axes[3].plot(src["panel4"], z_km, color=src["color"], lw=lw, ls=ls)
        if panel == "wind" and src.get("panel4_v") is not None:
            axes[3].plot(src["panel4_v"], z_km, color=src["color"], lw=lw, ls=":")

    z_km = obs["z"] / 1000.0                  # noise-corrected measurement on top
    axes[2].plot(obs["rms_tprime_dn"], z_km, color=OBS_COLOR, lw=LW_OBS, ls="--")
    if obs.get("panel4_dn") is not None:
        axes[3].plot(obs["panel4_dn"], z_km, color=OBS_COLOR, lw=LW_OBS, ls="--")
    axes[0].plot([], [], color=OBS_COLOR, lw=LW_OBS, ls="--", label="CORAL, noise-corrected")

    axes[0].set_xlabel("temperature / K")
    axes[1].set_xlabel(r"$N^2$ / $10^{-4}\,$s$^{-2}$")
    axes[2].set_xlabel(r"$\sqrt{\langle T'^2\rangle}$ / K"
                       f"  ($\\lambda_z <$ {VERT_CUTOFF_KM:.0f} km)")
    if panel == "small":
        axes[3].set_xlabel(r"$\sqrt{\langle T'^2\rangle}$ / K  "
                           rf"(${SMALL_BAND_KM[0]:.0f} < \lambda_z < {SMALL_BAND_KM[1]:.0f}$ km)")
    elif panel == "ep":
        axes[3].set_xlabel(r"$E_p = \frac{1}{2}(g/N)^2\langle (T'/\bar{T})^2\rangle$ / J$\,$kg$^{-1}$")
        axes[3].set_xscale("log")
    else:
        axes[3].set_xlabel(r"$\bar{u}$ (solid), $\bar{v}$ (dotted) / m$\,$s$^{-1}$")
        axes[3].axvline(0.0, color="0.6", lw=0.6, zorder=1)
        axes[3].legend(handles=[Line2D([], [], color="0.25", lw=LW, label=r"$u$"),
                                Line2D([], [], color="0.25", lw=LW, ls=":", label=r"$v$")],
                       loc="lower right", fontsize=8, framealpha=0.9, handlelength=1.6)
    for j, key, floor in ((0, "mean_temp", None), (1, "mean_n2", None),
                          (2, "rms_tprime", 0.0),
                          (3, "panel4", 0.0 if panel == "small" else None)):
        if j == 3 and panel == "ep":     # log scale: keep three decades below the maximum,
            lim = band_limits(all_src, key)   # the noise-corrected obs can reach zero
            if lim is not None:
                axes[3].set_xlim(lim[1] / 300.0, lim[1] * 1.3)
            continue
        lim = band_limits(all_src, key, floor=floor)
        if j == 3 and panel == "wind":          # v must fit in the same axis as u
            lim_v = band_limits(all_src, "panel4_v")
            lim = lim if lim_v is None else (min(lim[0], lim_v[0]), max(lim[1], lim_v[1]))
        if lim is not None:
            scale = 1e4 if key == "mean_n2" else 1.0
            axes[j].set_xlim(lim[0] * scale, lim[1] * scale)

    axes[0].set_ylim(*ZLIM_KM)
    axes[0].set_ylabel("altitude / km")
    for ax in axes:
        ax.grid(True)
    for label, ax in zip("abcd", axes):
        ax.text(1.0 - XLBL, YPP, label, transform=ax.transAxes, ha="right", va="top",
                weight="bold", bbox=LABEL_BOX_CIRCLE, zorder=6)
    axes[0].legend(loc="lower left", fontsize=7.5, framealpha=0.92, handlelength=1.8)

    res_t_s, res_z_m = obs_resolution(obs_res)
    sub = (f"sampled as CORAL {obs_res}: {res_z_m:.0f} m x {res_t_s / 60.0:.0f} min"
           if match else "model at native resolution (raw)")
    fig.suptitle(f"CORAL, {window[0]:%d %b %Y %H:%M}-{window[1]:%H:%M} UTC mean "
                 f"({(window[1] - window[0]).total_seconds() / 3600.0:.0f} h)  |  {sub}")

    OUTDIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=DPI, facecolor="w")
    plt.close(fig)
    print("\nsaved", out)


def parse_window(argv):
    """'HH-HH' or 'HH:MM-HH:MM' from the CLI; hours <= 12 belong to the second night day."""
    for a in argv:
        m = re.fullmatch(r"(\d{1,2})(?::(\d{2}))?-(\d{1,2})(?::(\d{2}))?", a)
        if not m:
            continue
        h0, m0, h1, m1 = (int(g or 0) for g in m.groups())
        day0 = T0_DEFAULT.date() + dt.timedelta(days=1 if h0 < T0_DEFAULT.hour else 0)
        day1 = T0_DEFAULT.date() + dt.timedelta(days=1 if h1 < T0_DEFAULT.hour else 0)
        return (dt.datetime.combine(day0, dt.time(h0, m0)),
                dt.datetime.combine(day1, dt.time(h1, m1)))
    return WINDOW_UTC


def main():
    argv = [a.lower() for a in sys.argv[1:]]
    panel = next((a for a in argv if a in PANELS), PANELS[0])
    obs_want = next((OBS_RES[a] for a in argv if a in OBS_RES), OBS_RES_ORDER[0])
    match = MATCH_LIDAR_SAMPLING and "raw" not in argv
    smooth = SMOOTH_VAR_KM > 0.0 and "nosmooth" not in argv
    window = parse_window(argv)
    print(f"[i] window {window[0]:%Y-%m-%d %H:%M} - {window[1]:%H:%M} UTC, "
          f"panel d = '{panel}'{'' if match else ', raw model resolution'}"
          f"{f', variance envelope over {SMOOTH_VAR_KM:.0f} km' if smooth else ', no envelope'}")

    extra = "extra" in argv
    obs, obs_res = load_measurement(obs_want, window, match, panel, smooth)
    sources = load_runs(window, obs_res, match, panel, smooth, extra)
    if not sources:
        raise SystemExit("no simulation has data inside the window yet")

    band_metrics(sources, obs, panel)
    out = OUTDIR / (f"sgs_profiles_vs_coral_180616_{window[0]:%H%M}-{window[1]:%H%M}"
                    f"_{panel}{'_extra' if extra else ''}"
                    f"{'' if match else '_raw'}{'' if smooth else '_nosmooth'}.png")
    draw(sources, obs, panel, obs_res, window, match, out)


if __name__ == "__main__":
    main()
