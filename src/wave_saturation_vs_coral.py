#!/usr/bin/env python
"""Is the wave saturation-limited, and does the run destroy its own duct?

The companion of sgs_profiles_vs_coral.py: that one shows WHAT the profiles look like, this
one shows WHY the amplitude stops where it does.  For the same 3 h window at CORAL it reports

  1. the 48-62 km cold/warm couplet in the 3 h mean temperature (the feature CORAL shows at
     51/56 km and the runs under-produce)
  2. the dominant vertical wavelength of the 3 h mean T' between 40 and 75 km, per source
  3. amplitude sqrt(2)*rms against the LOCAL static saturation amplitude

         T_sat = T_bwf N^2 lambda_z / (2 pi g)

     which uses each source's own lambda_z and therefore avoids the unknown wave-vector
     direction that the more common T N u / g quietly assumes away (with |u| it comes out
     ~40% too generous here).  Ratio ~1 = the wave is riding at saturation and cannot grow.
  4. the model mean wind MINUS the wind it was forced with (the run's own ERA5+JAWARA input
     files at CORAL) -- i.e. how much of the duct each run destroys for itself
  5. the waviness of the background N^2 (std about a 25 km running mean) and its dominant
     vertical scale, for the measurement, the forcing and every run -- the thermal signature
     of stacked gravity-wave drag layers

and draws a two-panel figure: the saturation ratio and the wind drift, sharing the altitude
axis.  Everything is loaded through sgs_profiles_vs_coral so the window, the CORAL-resolution
box-car matching and the Butterworth conventions are identical by construction.

Run on JUPITER (site-aware paths also resolve on Levante):
    module load Stages/2026 GCC Python/3.13.5 netCDF
    cd .../mapy/src && .../venvs/post-venv/bin/python wave_saturation_vs_coral.py \
        [t2|t15|t60] [HH-HH | HH:MM-HH:MM] [raw] [noextra]
"""

import sys
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sgs_profiles_vs_coral as S
from lidar_obs_sims_curtains import load_input_lidar, run_config

HERE = Path(__file__).resolve().parent
plt.style.use(HERE / "latex_default.mplstyle")

LZ_BAND_KM = (40.0, 75.0)      # where the dominant lambda_z is measured
BANDS = np.arange(36.0, 76.0, 4.0)
N2_BAND_KM = (40.0, 80.0)
N2_SMOOTH_KM = 25.0
FIGSIZE = (9.6, 6.6)
DPI = 150
XLBL, YPP = 0.04, 0.955
LABEL_BOX_CIRCLE = {"boxstyle": "circle", "lw": 0.67, "facecolor": "white", "edgecolor": "black"}


def band_mean(src, key, z0, z1):
    z = src["z"] / 1e3
    m = (z >= z0) & (z <= z1)
    v = np.asarray(src[key], float)[m]
    return np.nan if not np.isfinite(v).any() else np.nanmean(v)


def dominant_lambda_z(src):
    """Peak vertical wavelength of the 3 h mean T' over LZ_BAND_KM (Hann window, zero padded)."""
    z = src["z"] / 1e3
    m = (z >= LZ_BAND_KM[0]) & (z <= LZ_BAND_KM[1])
    p = np.asarray(src["mean_tprime"], float)[m]
    zz = z[m][np.isfinite(p)]
    p = p[np.isfinite(p)]
    if p.size < 32:
        return np.nan
    dz = np.median(np.diff(zz))
    sp = np.abs(np.fft.rfft((p - p.mean()) * np.hanning(p.size), n=8 * p.size))
    lam = np.r_[np.inf, 1.0 / np.fft.rfftfreq(8 * p.size, d=dz)[1:]]
    keep = (lam > 4.0) & (lam < 40.0)
    return lam[keep][np.argmax(sp[keep])]


def saturation_profile(src, lam_km):
    """T_sat(z) = T_bwf N^2 lambda_z / (2 pi g) and the wave amplitude sqrt(2) * rms."""
    n2 = np.maximum(np.asarray(src["mean_n2"], float), 0.0)
    tsat = np.asarray(src["mean_tbg"], float) * n2 * lam_km * 1e3 / (2.0 * np.pi * S.G)
    return np.sqrt(2.0) * np.asarray(src["rms_tprime"], float), tsat


def load_forcing(window, obs_res, match, smooth):
    """The ERA5+JAWARA input the reference run was fed, as a virtual lidar at CORAL."""
    bb = S.SCRATCH / S.RUNS[0][2]
    idir = run_config(bb).get("time_dependent_bc", {}).get("input_directory")
    if idir is None:
        return None
    times, z, fields = load_input_lidar(str(idir).strip())
    if times.size == 0:
        return None
    keep = np.array([window[0] <= t <= window[1] for t in times])
    if not keep.any():
        return None
    print(f"    forcing: {keep.sum()} hourly input files in the window")
    return S.prepare({"label": "ERA5 + JAWARA (input)", "short": "input", "color": "0.35",
                      "is_model": True, "times": times, "z": z, "dz_m": S.DZ_UNIFORM_M,
                      "keep": keep, "full": True, "covered": 3.0, **fields},
                     obs_res, match, "wind", smooth)


def report_couplet(sources):
    print("\n=== 1. the 48-62 km couplet in the 3 h MEAN temperature ===")
    for s in sources:
        z = s["z"] / 1e3
        m = (z >= 48) & (z <= 62)
        t = np.asarray(s["mean_temp"], float)[m]
        zz = z[m][np.isfinite(t)]
        t = t[np.isfinite(t)]
        if t.size == 0:
            continue
        print(f"{s['short']:>9}: min {t.min():6.1f} K @ {zz[np.argmin(t)]:5.1f} km | "
              f"max {t.max():6.1f} K @ {zz[np.argmax(t)]:5.1f} km | "
              f"peak-to-peak {t.max() - t.min():5.1f} K")


def report_saturation(sources, lam):
    print(f"\n=== 2/3. amplitude sqrt(2)*rms / T_sat(lambda_z), lambda_z from {LZ_BAND_KM[0]:.0f}"
          f"-{LZ_BAND_KM[1]:.0f} km ===")
    print("     " + "  ".join(f"{s['short']}={lam[s['short']]:.1f} km" for s in sources))
    print(f"\n{'band':>10} " + "".join(f"{s['short']:>18}" for s in sources))
    for z0 in BANDS[:-1]:
        z1 = z0 + 4.0
        row = f"{f'{z0:.0f}-{z1:.0f}':>10} "
        for s in sources:
            amp, tsat = saturation_profile(s, lam[s["short"]])
            s["_amp"], s["_tsat"] = amp, tsat
            a = band_mean({**s, "a": amp, "z": s["z"]}, "a", z0, z1)
            t = band_mean({**s, "t": tsat, "z": s["z"]}, "t", z0, z1)
            row += f"{a:6.1f}/{t:5.1f}={a / t:4.2f} "
        print(row)
    print("  ratio ~1 = statically saturated; the wave cannot exceed it without breaking")


def report_wind(runs, forcing):
    if forcing is None:
        print("\n[!] no forcing input available -- wind drift skipped")
        return
    print("\n=== 4. model mean wind MINUS the wind it was forced with ===")
    print(f"{'band':>10} {'input u':>9} " + "".join(f"{s['short']:>11}" for s in runs))
    for z0 in BANDS[:-1]:
        z1 = z0 + 4.0
        ui = band_mean(forcing, "panel4", z0, z1)
        print(f"{f'{z0:.0f}-{z1:.0f}':>10} {ui:9.1f} "
              + "".join(f"{band_mean(s, 'panel4', z0, z1) - ui:+11.1f}" for s in runs))


def report_n2(sources):
    print(f"\n=== 5. background N^2 waviness ({N2_BAND_KM[0]:.0f}-{N2_BAND_KM[1]:.0f} km, std about"
          f" a {N2_SMOOTH_KM:.0f} km running mean) ===")
    for s in sources:
        z = s["z"] / 1e3
        m = (z >= N2_BAND_KM[0]) & (z <= N2_BAND_KM[1])
        n2 = np.asarray(s["mean_n2"], float)[m]
        resid = n2 - S.smooth_profile(n2, np.median(np.diff(z)) * 1e3, win_km=N2_SMOOTH_KM)
        zz, rr = z[m][np.isfinite(resid)], resid[np.isfinite(resid)]
        if rr.size < 32:
            continue
        sp = np.abs(np.fft.rfft((rr - rr.mean()) * np.hanning(rr.size), n=8 * rr.size))
        lam = np.r_[np.inf, 1.0 / np.fft.rfftfreq(8 * rr.size, d=np.median(np.diff(zz)))[1:]]
        keep = (lam > 8.0) & (lam < 60.0)
        print(f"{s['short']:>9}: {np.nanstd(rr) * 1e4:5.2f} x 1e-4 s^-2   "
              f"dominant scale {lam[keep][np.argmax(sp[keep])]:5.1f} km")


def draw(sources, runs, forcing, lam, window, out):
    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE, sharey=True, constrained_layout=True)
    for s in sources:
        amp, tsat = saturation_profile(s, lam[s["short"]])
        with np.errstate(invalid="ignore", divide="ignore"):
            ratio = np.where(tsat > 0.1, amp / tsat, np.nan)
        axes[0].plot(S.smooth_profile(ratio, s["dz_m"]), s["z"] / 1e3, color=s["color"],
                     lw=S.LW_OBS if not s["is_model"] else S.LW, label=s["label"])
    axes[0].axvline(1.0, color="0.4", lw=0.9, ls=":", zorder=1)
    axes[0].set_xlabel(r"$\sqrt{2}\,\mathrm{rms}(T')\ /\ T_\mathrm{sat}(\lambda_z)$")
    axes[0].set_xlim(0.0, 1.6)
    # upper LEFT: at these altitudes every curve sits at ratio > 0.4, so the corner is free
    axes[0].legend(loc="upper left", fontsize=7, framealpha=0.92, handlelength=1.6)

    if forcing is not None:
        for s in runs:
            ui = np.interp(s["z"], forcing["z"], np.asarray(forcing["panel4"], float),
                           left=np.nan, right=np.nan)
            axes[1].plot(np.asarray(s["panel4"], float) - ui, s["z"] / 1e3,
                         color=s["color"], lw=S.LW)
        axes[1].axvline(0.0, color="0.4", lw=0.9, ls=":", zorder=1)
    axes[1].set_xlabel(r"$\bar{u}$ minus forcing $\bar{u}$ / m$\,$s$^{-1}$")

    axes[0].set_ylim(*S.ZLIM_KM)
    axes[0].set_ylabel("altitude / km")
    for label, ax in zip("ab", axes):
        ax.grid(True)
        ax.text(1.0 - XLBL, YPP, label, transform=ax.transAxes, ha="right", va="top",
                weight="bold", bbox=LABEL_BOX_CIRCLE, zorder=6)
    fig.suptitle(f"CORAL, {window[0]:%d %b %Y %H:%M}-{window[1]:%H:%M} UTC mean  |  "
                 r"saturation state and self-induced wind drift")
    S.OUTDIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=DPI, facecolor="w")
    plt.close(fig)
    print("\nsaved", out)


def main():
    argv = [a.lower() for a in sys.argv[1:]]
    obs_want = next((S.OBS_RES[a] for a in argv if a in S.OBS_RES), S.OBS_RES_ORDER[0])
    match = S.MATCH_LIDAR_SAMPLING and "raw" not in argv
    smooth = S.SMOOTH_VAR_KM > 0.0
    extra = "noextra" not in argv
    window = S.parse_window(argv)
    print(f"[i] window {window[0]:%Y-%m-%d %H:%M} - {window[1]:%H:%M} UTC"
          f"{'' if match else ', raw model resolution'}")

    obs, obs_res = S.load_measurement(obs_want, window, match, "wind", smooth)
    runs = S.load_runs(window, obs_res, match, "wind", smooth, extra)
    if not runs:
        raise SystemExit("no simulation has data inside the window yet")
    forcing = load_forcing(window, obs_res, match, smooth)

    sources = [obs] + runs
    lam = {s["short"]: dominant_lambda_z(s) for s in sources}
    report_couplet(sources)
    report_saturation(sources, lam)
    report_wind(runs, forcing)
    report_n2(([forcing] if forcing else []) + sources)
    draw(sources, runs, forcing, lam, window,
         S.OUTDIR / f"wave_saturation_vs_coral_180616_{window[0]:%H%M}-{window[1]:%H%M}.png")


if __name__ == "__main__":
    main()
