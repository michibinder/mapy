#!/usr/bin/env python
"""How ONE BC input set is built, step by step, at the CORAL column.

Companion to input_sets_vs_coral.py.  That figure compares finished sets against each other,
which mixes sets built with DIFFERENT blend windows on one axis -- easy to misread, because a
curve at 50 km may be mid-blend for one set and pure JAWARA for another.  This figure shows a
SINGLE set and every stage of its construction, so each curve has one unambiguous meaning:

    ERA5 raw  --+
                +--> (1-w) E + w J  --> + Gaussian(s) --> balance_adjust_theta --> input_*.nc
    JAWARA raw -+        blend            correction        + horiz. interp

Everything is RAW (unfiltered) -- that is what the background builder
(pmaputils.preprocessing.background) actually operates on.
The 20 km Butterworth appears only where CORAL is involved, and is labelled where it is.

Panels:
  a  T(z) for every stage plus the measurement.  The blend band is shaded, its top marked on
     the curve: above that ring the profile is JAWARA + correction and nothing else.
  b  the two ingredients on their own axes -- the blend weight w(z) (0..1, bottom) and the
     Gaussian correction dT(z) (K, top).  Reading a and b together answers "how much of each
     source, plus how much correction, at this altitude" without any arithmetic.
  c  N^2 of every stage.  The dry-adiabatic floor (g/T)(g/cp) is drawn: an isothermal layer
     sits exactly on it, which is what JAWARA does through 55-70 km.
  d  the increments themselves: w*(J-E) (what blending does to ERA5), the Gaussian, and
     built - (blend+Gaussian) (what the balance step and horizontal interpolation add).

Run on JUPITER (site-aware paths also resolve on Levante):
    module load Stages/2026 GCC Python/3.13.5 netCDF
    cd .../mapy/src && .../venvs/post-venv/bin/python input_set_construction.py [SET] [t2|t15]
    SET: a key of SETS below (default the newest)
"""

import sys
import datetime as dt
from pathlib import Path

import numpy as np
from pmaputils.preprocessing.background.builder import temperature_correction, tf

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from lidar_obs_sims_curtains import (
    LABEL_BOX_CIRCLE, LABEL_BOX_ROUND, OBS_RES, OUTDIR, VERT_CUTOFF_KM, WORK,
    XLBL, XPP, YPP, find_obs, load_input_lidar, load_obs,
)
from input_sets_vs_coral import (
    CORAL_LATLON, ERA5_FILE, G, CP, JAWARA_FILE, NESTS, NIGHT, OBS_PROF_ZMAX_M, ZLIM_KM,
    background, brunt2, load_source_column,
)

HERE = Path(__file__).resolve().parent
plt.style.use(HERE / "latex_default.mplstyle")

# ---------------------------------------------------------------------------------------
# the sets this script knows how to reconstruct: the arguments the background builder was
# given, so the stages shown here are the stages that actually ran
# ---------------------------------------------------------------------------------------
SETS = {
    "b3050_sharp": {
        "dir": NESTS / "sam_180616_era5_input_z120_meanorog_b3050_sharp8s6_21utc",
        "title": "block-MEAN orography, blend (30,50), stratopause Gaussian $+8$ K @ 60 km, "
                 r"$\sigma$ 6 km",
        "blend": (30e3, 50e3),
        "gaussians": [(8.0, 60e3, 6e3)],
        "out": "input_construction_180616_b3050_sharp.png",
    },
    "meanorog": {
        "dir": NESTS / "sam_180616_era5_input_z120_meanorog_wblend_21utc",
        "title": "block-MEAN orography, blend (40,60), no temperature correction",
        "blend": (40e3, 60e3),
        "gaussians": [],
        "out": "input_construction_180616_meanorog.png",
    },
    "max": {
        "dir": NESTS / "sam_180616_era5_input_z120_beta_moist_wblend_21utc",
        "title": "block-MAX orography, blend (40,60), no temperature correction",
        "blend": (40e3, 60e3),
        "gaussians": [],
        "out": "input_construction_180616_max.png",
    },
}

C_ERA5, C_JAW = "#8A8A8A", "#111111"
C_BLEND, C_CORR, C_BUILT, C_CORAL = "#0072B2", "#D55E00", "#009E73", "#E31A1C"
ERA5_LS, JAW_LS = (0, (5, 2)), (0, (1, 1.6))
FIGSIZE = (13.0, 9.4)
DPI = 150


def main(argv):
    key = next((a for a in argv if a in SETS), "b3050_sharp")
    want = OBS_RES[next((a for a in argv if a in OBS_RES), "t15")]
    cfg = SETS[key]
    b0, b1 = cfg["blend"]
    print(f"[i] set '{key}': {cfg['dir'].name}")
    print(f"    blend {b0/1e3:.0f}-{b1/1e3:.0f} km, Gaussians "
          + (", ".join(f"+{a:.1f} K @ {z/1e3:.0f} km (sigma {s/1e3:.1f})"
                       for a, z, s in cfg["gaussians"]) or "none"))

    # ---- the two raw sources, on the builder's working grid --------------------------
    e_z, e_t, _ = load_source_column(ERA5_FILE, *CORAL_LATLON)
    j_z, j_t, _ = load_source_column(JAWARA_FILE, *CORAL_LATLON)
    zw = np.arange(0.0, 128001.0, 100.0)

    def to_work(z, t):
        v = np.interp(zw, z, t, left=np.nan, right=np.nan)
        ok = np.isfinite(v)
        return np.where(ok, v, v[ok][-1])          # clamp above the source top, as the builder does

    E, J = to_work(e_z, e_t), to_work(j_z, j_t)
    # for PLOTTING only: hide the clamped tail above each source's own top (the builder does
    # clamp, but ERA5 carries zero blend weight up there, so drawing it as data misleads)
    E_show = np.where(zw <= e_z.max(), E, np.nan)
    J_show = np.where(zw <= j_z.max(), J, np.nan)
    print(f"    source tops: ERA5 {e_z.max()/1e3:.0f} km, JAWARA {j_z.max()/1e3:.0f} km "
          f"(clamped above, weight w={np.interp(e_z.max(), zw, w) if False else 1.0:.0f} for JAWARA)")

    # ---- the stages -------------------------------------------------------------------
    w = tf((zw - b0) / (b1 - b0))
    blend = (1 - w) * E + w * J
    corr = temperature_correction(zw, cfg["gaussians"])
    blend_corr = blend + corr

    # ---- what was actually written ----------------------------------------------------
    i_t, i_z, i_f = load_input_lidar(str(cfg["dir"]))
    sel = np.array([NIGHT[0] <= t <= NIGHT[1] for t in i_t])
    built = np.nanmean(np.asarray(i_f["temp"])[sel], axis=0)
    print(f"    built from {sel.sum()} files, {i_t[0]:%d %H:%M}-{i_t[-1]:%d %H:%M} UTC")

    # ---- the measurement (its background needs the 20 km filter; said so on the panel) --
    ob, ores = find_obs("20180616-2101", want)
    o_t, o_z, o_temp = load_obs(ob)
    osel = np.array([NIGHT[0] <= t <= NIGHT[1] for t in o_t])
    o_prof = np.where(o_z <= OBS_PROF_ZMAX_M, np.nanmean(o_temp[osel], axis=0), np.nan)
    ok = np.isfinite(o_prof)
    o_bg = np.full_like(o_prof, np.nan)
    o_bg[ok] = background(o_prof[ok], o_z[1] - o_z[0])

    # ---- figure -----------------------------------------------------------------------
    fig, ax = plt.subplots(2, 2, figsize=FIGSIZE, dpi=DPI)
    for a in ax.ravel():
        a.set_ylim(*ZLIM_KM)
        a.set_ylabel("altitude / km")
        a.grid(alpha=0.25, ls=":")
        a.axhspan(b0 / 1e3, b1 / 1e3, color="0.87", zorder=0, lw=0)
        for bb in (b0, b1):
            a.axhline(bb / 1e3, color=C_BLEND, lw=0.7, ls=(0, (4, 3)), alpha=0.7, zorder=1)

    # a -- every stage
    a = ax[0, 0]
    a.plot(E_show, zw / 1e3, color=C_ERA5, ls=ERA5_LS, lw=1.0,
           label=f"1. ERA5 (raw source, to {e_z.max()/1e3:.0f} km)")
    a.plot(J_show, zw / 1e3, color=C_JAW, ls=JAW_LS, lw=1.0,
           label=f"2. JAWARA (raw source, to {j_z.max()/1e3:.0f} km)")
    a.plot(blend, zw / 1e3, color=C_BLEND, lw=1.3,
           label=rf"3. blend $(1-w)E + wJ$, {b0/1e3:.0f}-{b1/1e3:.0f} km")
    if cfg["gaussians"]:
        a.plot(blend_corr, zw / 1e3, color=C_CORR, lw=1.3, label="4. + Gaussian correction")
    a.plot(built, i_z / 1e3, color=C_BUILT, lw=1.6,
           label="5. written input (after balance)", zorder=6)
    a.plot(o_bg, o_z / 1e3, color=C_CORAL, lw=1.6, zorder=7,
           label=f"CORAL {ores} background (20 km low-pass)")
    a.plot(background(built, i_z[1] - i_z[0]), i_z / 1e3, color=C_BUILT, lw=1.0, ls=(0, (3, 2)),
           zorder=6, label="5b. written input, same low-pass\n(the like-for-like CORAL match)")
    a.plot(np.interp(b1, i_z, built), b1 / 1e3, marker="o", ms=5.5, mfc="white",
           mec=C_BLEND, mew=1.4, zorder=8, clip_on=False)
    a.text(0.985, b1 / 1e3 + 2.5, "above here: JAWARA + correction only",
           transform=a.get_yaxis_transform(), ha="right", va="bottom",
           fontsize=6, color=C_BLEND)
    a.set_xlabel("temperature / K")
    a.set_xlim(180, 290)
    a.legend(fontsize=6.2, loc="upper right", framealpha=0.92)

    # b -- the ingredients
    a = ax[0, 1]
    a.plot(w, zw / 1e3, color=C_BLEND, lw=1.4, label=r"blend weight $w$ (JAWARA fraction)")
    a.set_xlabel(r"blend weight $w$   [0 = pure ERA5, 1 = pure JAWARA]", color=C_BLEND)
    a.set_xlim(-0.02, 1.02)
    a.tick_params(axis="x", colors=C_BLEND)
    for frac in (0.5, 1.0):
        zc = np.interp(frac, w[zw <= b1 + 1], zw[zw <= b1 + 1]) if frac < 1 else b1
        a.plot(frac, zc / 1e3, marker="o", ms=4, color=C_BLEND, zorder=6)
        a.text(frac - 0.03, zc / 1e3, f"{zc/1e3:.0f} km", fontsize=6, color=C_BLEND,
               ha="right", va="center")
    a2 = a.twiny()
    a2.plot(corr, zw / 1e3, color=C_CORR, lw=1.4)
    a2.set_xlabel(r"Gaussian correction $\Delta T$ / K", color=C_CORR)
    a2.tick_params(axis="x", colors=C_CORR)
    a2.set_xlim(-0.5, max(9.0, corr.max() * 1.15))
    a2.set_ylim(*ZLIM_KM)
    for amp, z0, sg in cfg["gaussians"]:
        # z0 as a line, sigma as a marked interval ON the curve -- NOT as a shaded band:
        # a Gaussian has no edges, and its tails still matter far outside z0 +/- sigma
        a2.axhline(z0 / 1e3, color=C_CORR, lw=0.8, ls=(0, (6, 2, 1, 2)), alpha=0.8)
        a2.annotate("", xy=(amp * np.exp(-1), (z0 - sg) / 1e3),
                    xytext=(amp * np.exp(-1), (z0 + sg) / 1e3),
                    arrowprops=dict(arrowstyle="<->", color=C_CORR, lw=0.9))
        a2.text(amp * np.exp(-1) + 0.25, z0 / 1e3, rf"$\pm\sigma$ = {sg/1e3:.0f} km",
                fontsize=6.2, color=C_CORR, va="center")
        a2.text(amp * 0.98, z0 / 1e3 - 8.5,
                f"$+{amp:.0f}$ K @ $z_0$ = {z0/1e3:.0f} km\n"
                f"still $+${amp*np.exp(-((50e3-z0)/sg)**2):.1f} K at 50 km, "
                f"$+${amp*np.exp(-((70e3-z0)/sg)**2):.1f} K at 70 km",
                fontsize=6.0, color=C_CORR, ha="right", va="top")
    a.legend(fontsize=6.5, loc="lower right")

    # c -- N^2 of every stage, ALL from 20 km low-passed profiles (CORAL included), because
    #      N^2 of a raw profile is dominated by the resolved waves in it, not by the ambient
    #      stability being compared
    a = ax[1, 0]
    for arr, z, c, ls, lab in ((E_show, zw, C_ERA5, ERA5_LS, "ERA5"), (J_show, zw, C_JAW, JAW_LS, "JAWARA"),
                               (blend, zw, C_BLEND, "-", "blend"),
                               (blend_corr, zw, C_CORR, "-", "blend + Gaussian"),
                               (built, i_z, C_BUILT, "-", "written input")):
        if lab == "blend + Gaussian" and not cfg["gaussians"]:
            continue
        a.plot(brunt2(background(arr, z[1] - z[0]), z) * 1e4, z / 1e3, color=c, ls=ls,
               lw=1.3 if c != C_BUILT else 1.6, label=lab)
    a.plot(brunt2(np.where(ok, o_bg, np.nan)[ok], o_z[ok]) * 1e4, o_z[ok] / 1e3,
           color=C_CORAL, lw=1.6, label="CORAL background", zorder=7)
    t_ad = np.interp(np.linspace(*ZLIM_KM, 60) * 1e3, i_z, built)
    a.plot((G / t_ad) * (G / CP) * 1e4, np.linspace(*ZLIM_KM, 60), color="0.35", lw=0.9,
           ls=":", label=r"dry-adiabatic floor $(g/T)(g/c_p)$")
    a.set_xlabel(r"$N^2$ / $10^{-4}$ s$^{-2}$    (every curve 20 km low-passed)")
    a.set_xlim(0, 8)
    a.legend(fontsize=6.2, loc="upper right")

    # d -- what each step contributed
    a = ax[1, 1]
    a.axvline(0.0, color="0.6", lw=0.8)
    a.plot(w * (J - E), zw / 1e3, color=C_BLEND, lw=1.3,
           label=r"blending: $w\,(J-E)$  (vs pure ERA5)")
    if cfg["gaussians"]:
        a.plot(corr, zw / 1e3, color=C_CORR, lw=1.3, label="Gaussian correction")
    a.plot(built - np.interp(i_z, zw, blend_corr), i_z / 1e3, color=C_BUILT, lw=1.3,
           label="balance + horiz. interpolation")
    a.plot(np.interp(o_z[ok], i_z, built) - o_bg[ok], o_z[ok] / 1e3, color=C_CORAL, lw=1.6,
           label="RESULT $-$ CORAL", zorder=7)
    a.set_xlabel(r"$\Delta T$ / K")
    a.set_xlim(-22, 22)
    a.legend(fontsize=6.2, loc="upper right")

    for k, (a, ttl) in enumerate(zip(ax.ravel(), (
            "a  every stage of the construction", "b  the two ingredients",
            r"c  $N^2$ of every stage", "d  what each step contributed"))):
        a.text(XLBL, YPP, ttl[3:], transform=a.transAxes, va="top", ha="left",
               fontsize=8, bbox=LABEL_BOX_ROUND)
        a.text(XPP, YPP, "abcd"[k], transform=a.transAxes, va="top", ha="right",
               fontsize=8, bbox=LABEL_BOX_CIRCLE)

    fig.suptitle(cfg["title"], fontsize=9.5, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    out = Path(OUTDIR) / cfg["out"]
    fig.savefig(out, bbox_inches="tight")
    print(f"saved {out}")

    # ---- the same thing as numbers -----------------------------------------------------
    print(f"\n{'z km':>5}{'w':>7}{'ERA5':>8}{'JAWARA':>8}{'blend':>8}{'+corr':>8}"
          f"{'built':>8}{'blt_lp':>8}{'CORAL':>8}{'lp-COR':>8}")
    for zz in (30, 35, 40, 42, 45, 48, 50, 52, 55, 58, 60, 62, 65, 70, 75, 80):
        k = int(np.searchsorted(zw, zz * 1e3))
        bl = np.interp(zz * 1e3, i_z, built)
        blp = np.interp(zz * 1e3, i_z, background(built, i_z[1] - i_z[0]))
        c = np.interp(zz * 1e3, o_z[ok], o_bg[ok]) if zz * 1e3 <= o_z[ok].max() else np.nan
        print(f"{zz:5d}{w[k]:7.3f}{E[k]:8.1f}{J[k]:8.1f}{blend[k]:8.1f}{blend_corr[k]:8.1f}"
              f"{bl:8.1f}{blp:8.1f}{c:8.1f}{blp - c:+8.1f}")


if __name__ == "__main__":
    main(sys.argv[1:])
