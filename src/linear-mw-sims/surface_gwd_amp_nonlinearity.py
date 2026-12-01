"""Finite-amplitude (h0) sensitivity of the simulated surface GWD — companion figure to
panel b of surface_gwd_sensitivity_3d.png, answering WHY the h0 = 100 m runs deviate
from the linear reference at large L.

Three panels:
    a   cumulative cospectral drag excess vs kL for the h0 scan at L = 100 km
        (10 m reference; the 5 m curve doubles as the noise indicator): the surface drag D = int p' dh/dx dx is decomposed by
        horizontal wavenumber via Parseval, D = sum_k C(k) with
        C(k) = (dx/n) 2 Re[P(k) Hx(k)*]; runs are normalized by rho0 N u_e h0^2, so
        for a LINEAR response all curves would collapse and the difference to the
        smallest amplitude isolates the finite-amplitude part. It accumulates in
        kL ~ 1-5: harmonics of the fundamental, ABOVE the inertial cutoff
        kL = f L / u_e = 1 (dotted).
    b   total excess drag Delta D* vs nondimensional height hhat = N h0 / u_e
        (log-log) with an hhat^2 guide line: the excess is second order in
        amplitude, i.e. the leading weakly-nonlinear correction. The f = 0 pair
        (star) carries the SAME absolute excess as the rotating run.
    c   the excess across ALL half-widths L (h0 = 100 m vs 10 m series, from the
        surface_gwd_sensitivity drags CSV): absolute Delta D* is nearly constant
        (~0.03) over the hydrostatic range while the RELATIVE excess grows toward
        large L only because the (rotationally suppressed) linear reference decays;
        at the small-L end the nonhydrostatic cutoff removes the harmonics
        themselves and both shrink together. f = 0 stars at L = 100 km.

Two-stage like surface_gwd_sensitivity.py:

    /home/b/b309199/venvs/post-venv/bin/python surface_gwd_amp_nonlinearity.py [process|plot|all]
    (default: plot if the npz exists, else all)

Scan runs (amp5..amp80, 20 d, ny 33) and the 30-d runs (pmap_ld, pmap_amp100, ny 65)
are compared over a common late-time window (model days 10-20, damping the slow
near-inertial convergence transient that dominates the low-k cospectrum of any single
snapshot) to avoid the convergence-state mismatch of the raw t = -2 snapshots; the
2-d L = 10 km runs use their last half day.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import yaml

import matplotlib.pyplot as plt

SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR))

plt.style.use(str(SRC_DIR / "latex_default.mplstyle"))

FOLDER = "/work/bd0620/b309199/linear-mws"
DATA_DIR = SRC_DIR.parent / "data" / "pmap"
NPZ = DATA_DIR / "surface_gwd_amp_nonlinearity.npz"
DRAGS_CSV = DATA_DIR / "surface_gwd_sensitivity_drags.csv"
FIG = DATA_DIR / "surface_gwd_amp_nonlinearity.png"

U, N, RHO0 = 10.0, 0.01, 1.0
FCOR = 1.4584e-4 * np.sin(np.deg2rad(43.29))

SCAN_100 = [("pmap_amp5_MW_100km", 5), ("pmap_amp10_MW_100km", 10),
            ("pmap_amp20_MW_100km", 20), ("pmap_amp40_MW_100km", 40),
            ("pmap_amp80_MW_100km", 80), ("pmap_amp100_MW_100km", 100)]
SCAN_010 = [("pmap_ld_MW_010km", 10), ("pmap_amp20_MW_010km", 20),
            ("pmap_amp40_MW_010km", 40), ("pmap_amp100_MW_010km", 100)]
F0_PAIR = [("pmap_f0_MW_100km", 10), ("pmap_f0_amp100_MW_100km", 100)]

WINDOW_100 = (10.0, 20.0)
WINDOW_010 = (1.5, 2.0)

PANEL_LABEL_PAD_PT = 8


def _load_cfg(fpath):
    with open(f"{fpath}/config.yml") as f:
        cfg = yaml.safe_load(f)
    cfg["dx"] = (cfg["xmax"] - cfg["xmin"]) / (cfg["nx"] - 1)
    R = cfg["constants"]["Ravo"] * cfg["constants"]["Rbol"]
    Rd = 1000 * R / cfg["constants"]["Rmd"]
    cfg["cpd_over_rd"] = (cfg["constants"]["gamma"]
                          / (cfg["constants"]["gamma"] - 1.0))
    return cfg


def surface_diags(sim, window_days):
    """Window-averaged surface drag diagnostics + drag cospectrum for one run.

    Returns dict with the normalized totals (gwd, mfx, mfang; mean over the
    window) and the window-mean cumulative cospectrum on the sponge-free grid.
    """
    fpath = f"{FOLDER}/{sim}"
    cfg = _load_cfg(fpath)
    amp = cfg["define_orography"]["args"]["amplitude"]
    L = cfg["define_orography"]["args"]["halfwidth"]
    drag0 = RHO0 * U * N * amp**2

    n0 = int(cfg["absorber"]["widthx"] / cfg["dx"]) if cfg["absorber"]["xboundaries"] else 0
    n1 = cfg["nx"] - n0 if n0 else cfg["nx"]

    ds = xr.open_dataset(f"{fpath}/slices_y.nc", decode_times=False).isel(y=0, z=0)
    tmask = ((ds.time.values >= window_days[0] * 86400)
             & (ds.time.values <= window_days[1] * 86400))
    p0c = cfg["constants"]["p0"]
    exp = cfg["cpd_over_rd"]
    p = p0c * ds["exner_total"].isel(time=tmask).values.astype(np.float64) ** exp
    pref = p0c * ds["exner_total"].isel(time=0).values.astype(np.float64) ** exp
    pprime = p - pref
    zs = ds["zcr"].isel(time=0).values.astype(np.float64)
    x = ds.x.values.astype(np.float64)
    hx = np.gradient(zs, cfg["dx"])

    gwd = np.trapezoid(pprime[:, n0:n1] * hx[n0:n1], x[n0:n1], axis=1) / drag0
    up = ds["uvelx"].isel(time=tmask).values.astype(np.float64) - U
    vp = ds["uvely"].isel(time=tmask).values.astype(np.float64)
    wp = ds["uvelz"].isel(time=tmask).values.astype(np.float64)
    mfx = -RHO0 * np.trapezoid(up[:, n0:n1] * wp[:, n0:n1], x[n0:n1], axis=1) / drag0
    mfang = mfx - FCOR * RHO0 * np.trapezoid(
        vp[:, n0:n1] * zs[n0:n1], x[n0:n1], axis=1) / drag0
    ds.close()

    xin, ppin, hxin = x[n0:n1], pprime[:, n0:n1], hx[n0:n1]
    n = len(xin)
    P = np.fft.rfft(ppin, axis=1)
    HX = np.fft.rfft(hxin)
    k = 2 * np.pi * np.fft.rfftfreq(n, cfg["dx"])
    c = 2.0 * np.real(P * np.conj(HX)[None, :]) * cfg["dx"] / n
    c[:, 0] *= 0.5
    if n % 2 == 0:
        c[:, -1] *= 0.5
    cum = np.cumsum(c, axis=1).mean(axis=0) / drag0

    return dict(sim=sim, amp=amp, L=L, k=k, cum=cum,
                gwd=gwd.mean(), mfx=mfx.mean(), mfang=mfang.mean())


def process():
    out = {}
    for sims, window in ((SCAN_100, WINDOW_100), (SCAN_010, WINDOW_010),
                         (F0_PAIR, WINDOW_100)):
        for sim, _ in sims:
            print(f"  {sim} ...")
            r = surface_diags(sim, window)
            for key in ("k", "cum"):
                out[f"{sim}_{key}"] = r[key]
            out[f"{sim}_totals"] = np.array([r["amp"], r["L"], r["gwd"],
                                             r["mfx"], r["mfang"]])
            print(f"    h0 {r['amp']:5.0f}  GWD* {r['gwd']:.4f}  "
                  f"MFx* {r['mfx']:.4f}  MFang* {r['mfang']:.4f}")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(NPZ, **out)
    print(f"saved {NPZ}")


C1, C2, C3 = "#133C55", "#58A4B0", "#B7410E"


def _panel_label(ax, letter):
    ax.annotate(letter, xy=(1, 1), xycoords="axes fraction",
                xytext=(-PANEL_LABEL_PAD_PT, -PANEL_LABEL_PAD_PT),
                textcoords="offset points", ha="right", va="top", weight="bold",
                bbox={"boxstyle": "circle", "lw": 0.67,
                      "facecolor": "white", "edgecolor": "black"})


def _desc_label(ax, text):
    ax.annotate(text, xy=(0, 1), xycoords="axes fraction",
                xytext=(PANEL_LABEL_PAD_PT, -PANEL_LABEL_PAD_PT),
                textcoords="offset points", ha="left", va="top",
                bbox={"boxstyle": "round", "lw": 0.67,
                      "facecolor": "white", "edgecolor": "black"})


def plot():
    d = np.load(NPZ)
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.1))
    ax_a, ax_b, ax_c = axes

    ref = "pmap_amp10_MW_100km"
    kref, cumref = d[f"{ref}_k"], d[f"{ref}_cum"]
    L100 = d[f"{ref}_totals"][1]
    cmap = plt.cm.viridis
    for sim, h0 in SCAN_100:
        if sim == ref:
            continue
        cum = np.interp(kref, d[f"{sim}_k"], d[f"{sim}_cum"])
        col = ("grey" if h0 == 5
               else cmap(np.log10(h0 / 10) / np.log10(12)))
        lw, ls = ((0.8, "--") if h0 == 5 else (1.2, "-"))
        lbl = ("$h_0$ = 5$\\,$m (noise)" if h0 == 5 else f"$h_0$ = {h0:.0f}$\\,$m")
        ax_a.plot(kref[1:] * L100, (cum - cumref)[1:], color=col, lw=lw, ls=ls,
                  label=lbl)
    ax_a.axvline(FCOR / U * L100, color="k", ls=":", lw=1)
    ax_a.text(FCOR / U * L100 * 1.15, 0.06, "$k = |f|\\,u_e^{-1}$", fontsize=8,
              transform=ax_a.get_xaxis_transform())
    ax_a.set_xscale("log")
    ax_a.set_xlim(2e-2, 4e1)
    ax_a.set_xlabel("$k\\,L$")
    ax_a.set_ylabel(r"cum. drag excess vs. 10$\,$m ($\rho_0 N u_e h_0^2$)$^{-1}$ / -")
    ax_a.legend(fontsize=8, loc="center left")
    _desc_label(ax_a, "$L$ = 100$\\,$km, days 10–20")

    href = d[f"{ref}_totals"]
    hh, dg, dm = [], [], []
    for sim, h0 in SCAN_100[2:]:
        t = d[f"{sim}_totals"]
        hh.append(N * t[0] / U)
        dg.append(t[2] - href[2])
        dm.append(t[4] - href[4])
    ax_b.plot(hh, dg, "o", color=C2, ms=6, label="$GWD$, $L$ = 100$\\,$km")
    ax_b.plot(hh, dm, "x", color=C1, ms=7, label="$MF_\\mathrm{x,ang}$, $L$ = 100$\\,$km")

    ref010 = d["pmap_ld_MW_010km_totals"]
    hh10, dg10 = [], []
    for sim, h0 in SCAN_010[1:]:
        t = d[f"{sim}_totals"]
        hh10.append(N * t[0] / U)
        dg10.append(t[2] - ref010[2])
    ax_b.plot(hh10, dg10, "o", mfc="none", mec="grey", ms=6,
              label="$GWD$, $L$ = 10$\\,$km")

    f0r = d["pmap_f0_MW_100km_totals"]
    f0a = d["pmap_f0_amp100_MW_100km_totals"]
    ax_b.plot([N * f0a[0] / U], [f0a[2] - f0r[2]], "*", color=C3, ms=13,
              label="$GWD$, $L$ = 100$\\,$km, $f$ = 0")

    hfit = np.array([8e-3, 0.13])
    ax_b.plot(hfit, 3.2 * hfit**2, "k--", lw=0.9,
              label=r"$\propto \hat{h}^2$")
    ax_b.set_xscale("log")
    ax_b.set_yscale("log")
    ax_b.set_xlabel(r"$\hat{h} = N\,h_0\,u_e^{-1}$")
    ax_b.set_ylabel(r"total drag excess ($\rho_0 N u_e h_0^2$)$^{-1}$ / -")
    ax_b.set_ylim(2e-4, 2e-1)
    ax_b.legend(fontsize=8, loc="upper left")

    df = pd.read_csv(DRAGS_CSV)
    ld = df[df.flavor == "pmap_ld"].set_index("L").sort_index()
    a100 = df[df.flavor == "pmap_amp100"].set_index("L").sort_index()
    xr_ = ld.index.values * N / U
    dabs = a100["drag"].values - ld["drag"].values
    dabs_m = a100["drag_angmom"].values - ld["drag_angmom"].values
    rel = 100 * (a100["drag"].values / ld["drag"].values - 1)
    rel_m = 100 * (a100["drag_angmom"].values / ld["drag_angmom"].values - 1)

    ax_c.plot(xr_, dabs, "o-", color=C2, ms=5, lw=1, label="$\\Delta GWD$ (abs.)")
    ax_c.plot(xr_, dabs_m, "x-", color=C1, ms=6, lw=1,
              label="$\\Delta MF_\\mathrm{x,ang}$ (abs.)")
    ax_c.plot([L100 * N / U], [f0a[2] - f0r[2]], "*", color=C3, ms=13, zorder=6)
    ax_c.set_xscale("log")
    ax_c.set_xlabel("$L\\,N\\,u_e^{-1}$")
    ax_c.set_ylabel(r"drag excess 100$\,$m $-$ 10$\,$m ($\rho_0 N u_e h_0^2$)$^{-1}$ / -")
    ax_c.set_ylim(0, 0.075)

    ax_c2 = ax_c.twinx()
    ax_c2.plot(xr_, rel, "o--", color=C2, ms=3.5, lw=0.8, alpha=0.55)
    ax_c2.plot(xr_, rel_m, "x--", color=C1, ms=4, lw=0.8, alpha=0.55)
    ax_c2.plot([L100 * N / U], [100 * (f0a[2] / f0r[2] - 1)], "*", color=C3,
               ms=13, alpha=0.55, zorder=6)
    ax_c2.set_ylabel("relative excess (dashed, faint) / %")
    ax_c2.set_ylim(0, 30)
    hnd, lbl = ax_c.get_legend_handles_labels()
    ax_c.legend(hnd, lbl, fontsize=8, loc="upper left")

    for ax, letter in ((ax_a, "a"), (ax_b, "b"), (ax_c, "c")):
        ax.grid()
        _panel_label(ax, letter)

    fig.tight_layout()
    fig.savefig(FIG, facecolor="w", dpi=300, bbox_inches="tight")
    print(f"saved {FIG}")


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else None
    if mode is None:
        mode = "plot" if NPZ.exists() else "all"
    if mode in ("process", "all"):
        process()
    if mode in ("plot", "all"):
        plot()


if __name__ == "__main__":
    main()
