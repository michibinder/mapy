"""Why the h0 = 100 m runs deviate from linear theory increasingly at large L.

Companion to panel b of surface_gwd_sensitivity_3d.png. One panel:

    relative surface-drag excess  [GWD(100 m) - GWD(10 m)] / GWD(10 m)   vs   L N / u_e

SHOW_F0 gates the f = 0 control pairs. They are OFF by default (2026-09-12): at f = 0 the
surface drag depends strongly and monotonically on the top-absorber timescale (10 m baseline
0.654 / 0.747 / 0.828 for tscale 900 / 3600 / 14400 s at L = 100 km, increment 0.073 / 0.033 /
0.013), so those pairs are not a clean control without an absorber-convergence study. The
rotating series is absorber-insensitive at 10 m and changes its 100 m increment by ~16 %
between tscale 3600 and 14400 s (0.0258 -> 0.0216 at L = 100 km).

Marker = mean of the excess over the LAST 10 % of each run's output times (WFRAC), bar =
1-sigma temporal scatter of the instantaneous excess over that same window, divided by the
mean GWD(10 m). The bars are residual unsteadiness, not standard errors and not the
convergence bias (the 60-d f = 0 runs showed 20-30 d values ~10 % below converged).

The measured deviation grows from ~2 % in the hydrostatic plateau to ~17 % in the
IGW regime. It is NOT a growth of the nonlinear drag itself (the absolute excess is
roughly constant) but of the wave's STEEPNESS per unit nondimensional height:

    u'/u_e = m h0 = h_hat * G,     G = m u_e / N = sqrt(1-(u_e k/N)^2) / sqrt(1-(f/(u_e k))^2)

m is the vertical wavenumber of the steady mountain wave. Rotation (f/(u_e k) -> 1,
i.e. large L) SHORTENS lambda_z and hence steepens the wave for the same h0; non-
hydrostatic effects (u_e k/N -> 1, small L) do the opposite. h_hat = N h0/u_e measures
nonlinearity only in the hydrostatic non-rotating limit, where G = 1. The curve is
    deviation = C * h_hat^2 * <G^2>,
<G^2> = drag-weighted mean of G^2 over the linear (Blumen) drag spectrum, C fitted
once on the hydrostatic plateau (L = 10 km). The f = 0 run at L = 100 km is the
control: same L, same h_hat, G = 1 -> the deviation must fall back to the plateau.

    /home/b/b309199/venvs/post-venv/bin/python surface_gwd_amplitude_deviation.py [process|plot|all]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import yaml
from scipy.integrate import quad

import matplotlib.pyplot as plt

SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR))
plt.style.use(str(SRC_DIR / "latex_default.mplstyle"))

FOLDER = "/work/bd0620/b309199/linear-mws"
DATA_DIR = SRC_DIR.parent / "data" / "pmap"
CSV = DATA_DIR / "surface_gwd_amplitude_deviation.csv"
ANALYTIC_CSV = DATA_DIR / "surface_gwd_sensitivity_analytic.csv"
FIG = DATA_DIR / "surface_gwd_amplitude_deviation.png"

U, N, RHO0 = 10.0, 0.01, 1.0
FCOR = 1.4584e-4 * np.sin(np.deg2rad(43.29))
WFRAC = 0.1
SHOW_F0 = False

F0_PAIRS = [("025km", 2.5e4, "pmap_f0_amp10_MW_025km", "pmap_f0_amp100_MW_025km"),
            ("050km", 5e4, "pmap_f0_amp10_MW_050km", "pmap_f0_amp100_MW_050km"),
            ("075km", 7.5e4, "pmap_f0_amp10_MW_075km", "pmap_f0_amp100_MW_075km"),
            ("100km", 1e5, "pmap_f0long_amp10_MW_100km", "pmap_f0long_amp100_MW_100km"),
            ("125km", 1.25e5, "pmap_f0_amp10_MW_125km", "pmap_f0_amp100_MW_125km")]

LKEYS = ["000km", "001km", "002km", "003km", "005km", "010km",
         "025km", "050km", "075km", "100km", "125km", "150km"]
LVALS = [500., 1e3, 2e3, 3e3, 5e3, 1e4, 2.5e4, 5e4, 7.5e4, 1e5, 1.25e5, 1.5e5]


def _finished(sim):
    """True once the run wrote its final output (model.log reports the end)."""
    logs = sorted((Path(FOLDER) / sim).glob("model.log*"))
    return any("Finished simulation" in lg.read_text(errors="ignore") for lg in logs)


def drag_series(sim):
    """Normalized surface pressure drag for every output time in the analysis window."""
    fp = f"{FOLDER}/{sim}"
    with open(f"{fp}/config.yml") as f:
        cfg = yaml.safe_load(f)
    dx = (cfg["xmax"] - cfg["xmin"]) / (cfg["nx"] - 1)
    cp_r = cfg["constants"]["gamma"] / (cfg["constants"]["gamma"] - 1.0)
    amp = cfg["define_orography"]["args"]["amplitude"]
    n0 = int(cfg["absorber"]["widthx"] / dx) if cfg["absorber"]["xboundaries"] else 0
    n1 = cfg["nx"] - n0 if n0 else cfg["nx"]

    ds = xr.open_dataset(f"{fp}/slices_y.nc", decode_times=False).isel(y=0, z=0)
    t = ds.time.values
    tm = t >= t[-1] * (1.0 - WFRAC)
    p0c = cfg["constants"]["p0"]
    pp = p0c * (ds["exner_total"].isel(time=tm).values.astype(np.float64) ** cp_r
                - ds["exner_total"].isel(time=0).values.astype(np.float64) ** cp_r)
    zs = ds["zcr"].isel(time=0).values.astype(np.float64)
    x = ds.x.values.astype(np.float64)
    ds.close()
    hx = np.gradient(zs, dx)
    d = np.trapezoid(pp[:, n0:n1] * hx[n0:n1], x[n0:n1], axis=1)
    return d / (RHO0 * U * N * amp**2), amp


def g2_weighted(L, f=FCOR):
    """Drag-weighted mean of G^2 over the linear 2D (Blumen) drag spectrum."""
    b, mu = f * L / U, U / (N * L)
    lo, hi = max(b, 1e-9), 1.0 / mu
    if lo >= hi:
        return np.nan
    W = lambda s: s * np.exp(-2 * s) * np.sqrt(max(1 - (mu * s)**2, 0)) \
        * np.sqrt(max(1 - (b / s)**2, 0))
    WG = lambda s: s * np.exp(-2 * s) * max(1 - (mu * s)**2, 0)**1.5 \
        / np.sqrt(max(1 - (b / s)**2, 1e-14))
    d0, _ = quad(W, lo, hi, limit=400)
    d2, _ = quad(WG, lo, hi, limit=400)
    return d2 / d0


def process():
    rows = []
    for key, L in zip(LKEYS, LVALS):
        a, _ = drag_series(f"pmap_ld_MW_{key}")
        b, _ = drag_series(f"pmap_amp100_MW_{key}")
        n = min(a.size, b.size)
        exc = b[-n:] - a[-n:]
        rows.append(dict(case=f"{L/1e3:g}km", L=L, f=FCOR, d10=a.mean(), d100=b.mean(),
                         exc=exc.mean(), exc_sd=exc.std(),
                         rel=100 * (b.mean() / a.mean() - 1),
                         rel_sd=100 * exc.std() / a.mean(), g2=g2_weighted(L)))
        print(f"  L {L/1e3:6.1f} km  D*10 {a.mean():.4f}  D*100 {b.mean():.4f}  "
              f"rel {rows[-1]['rel']:+6.2f} +- {rows[-1]['rel_sd']:.2f} %  <G2> {rows[-1]['g2']:.2f}")
    for key, L, s10, s100 in F0_PAIRS:
        if not all(_finished(s) for s in (s10, s100)):
            print(f"  f=0 pair {key}: not finished yet, skipped")
            continue
        a, _ = drag_series(s10)
        b, _ = drag_series(s100)
        n = min(a.size, b.size)
        exc = b[-n:] - a[-n:]
        rows.append(dict(case=f"{key}_f0", L=L, f=0.0, d10=a.mean(), d100=b.mean(),
                         exc=exc.mean(), exc_sd=exc.std(), rel=100 * (b.mean() / a.mean() - 1),
                         rel_sd=100 * exc.std() / a.mean(), g2=g2_weighted(L, f=0.0)))
        print(f"  f=0, L {L/1e3:6.1f} km  rel {rows[-1]['rel']:+6.2f} +- {rows[-1]['rel_sd']:.2f} %  "
              f"<G2> {rows[-1]['g2']:.2f}")
    df = pd.DataFrame(rows)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(CSV, index=False)
    print(f"saved {CSV}")


C1, C2, C3 = "#133C55", "#58A4B0", "#B7410E"
PAD = 8


def plot():
    df = pd.read_csv(CSV)
    ana = pd.read_csv(ANALYTIC_CSV)
    rot = df[df.f > 0].sort_values("L")
    f0s = df[df.f == 0].sort_values("L")
    xa = ana["L"].values * N / U

    fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(6.6, 7.6), sharex=True,
                                     gridspec_kw={"hspace": 0.05})

    ax_a.plot(xa, ana["Blumen65"], "-", color="black", lw=1.4, zorder=3,
              label=r"linear theory, 2D ridge ($f$ as in the runs)")
    if SHOW_F0:
        ax_a.plot(xa, ana["Blumen65_nh"], "--", color="grey", lw=1.1, zorder=3,
                  label=r"linear theory, $f = 0$")
    ax_a.plot(rot.L * N / U, rot.d10, "o", mfc="none", mec="black", ms=6, mew=0.8,
              zorder=4, label=r"simulated, $h_0 = 10\,$m")
    if SHOW_F0:
        ax_a.plot(f0s.L * N / U, f0s.d10, "D", mfc="none", mec="black", ms=5.5, mew=0.8,
                  zorder=4)
    ax_a.errorbar(rot.L * N / U, rot.exc, yerr=rot.exc_sd, fmt="o-", ms=6.5, lw=1,
                  color=C2, mec=C1, mew=0.8, ecolor=C1, elinewidth=0.8, capsize=2.5,
                  zorder=6, label=r"increment $GWD_{100\,\mathrm{m}} - GWD_{10\,\mathrm{m}}$")
    if SHOW_F0:
        ax_a.errorbar(f0s.L * N / U, f0s.exc, yerr=f0s.exc_sd, fmt="D", ms=7, color=C3,
                      mec="black", mew=0.6, ecolor=C3, elinewidth=0.8, capsize=2.5,
                      zorder=7, label=r"same, $f = 0$")
    ax_a.set_yscale("log")
    ax_a.set_ylabel(r"$F\,(\rho_0 N u_e h_0^2)^{-1}$ / -")
    ax_a.legend(loc="lower left", bbox_to_anchor=(0.0, 0.0), fontsize=8, framealpha=0.92,
                edgecolor="none", handlelength=1.8, ncol=1)
    ax_a.set_ylim(2e-3, 1.6)

    ax_b.errorbar(rot.L * N / U, rot.rel, yerr=rot.rel_sd, fmt="o-", ms=6.5, lw=1,
                  color=C2, mec=C1, mew=0.8, ecolor=C1, elinewidth=0.8, capsize=2.5,
                  zorder=6, label=r"$h_0 = 100\,$m vs. $10\,$m ($f$ as in the runs)")
    if SHOW_F0:
        ax_b.errorbar(f0s.L * N / U, f0s.rel, yerr=f0s.rel_sd, fmt="D", ms=7, color=C3,
                      mec="black", mew=0.6, ecolor=C3, elinewidth=0.8, capsize=2.5,
                      zorder=7, label=r"same pairs, $f = 0$")
    ax_b.set_ylim(0, 16)
    ax_b.set_ylabel(r"$(GWD_{100\,\mathrm{m}} - GWD_{10\,\mathrm{m}})\;"
                    r"GWD_{10\,\mathrm{m}}^{-1}$ / %")
    ax_b.set_xlabel(r"$L\,N\,u_e^{-1}$")
    ax_b.legend(loc="upper left", bbox_to_anchor=(0.0, 0.86), fontsize=8.5,
                framealpha=0.92, edgecolor="none", handlelength=1.8)
    ax_b.annotate(r"$h_0/L = 0.2$", xy=(500 * N / U, rot.rel.iloc[0]), xytext=(7, 7),
                  textcoords="offset points", fontsize=8.5, color="grey")

    for ax in (ax_a, ax_b):
        for xv in (1.0, 100.0):
            ax.axvline(xv, color="black", ls=":", lw=0.9, zorder=1)
        ax.set_xscale("log")
        ax.set_xlim(3e-1, 2.8e2)
        ax.grid()
    ax_b.text(1.0 * 1.15, 0.5, r"$L = u_e/N$", fontsize=9, va="bottom", ha="left")
    ax_b.text(100.0 * 0.87, 0.5, r"$L = u_e/|f|$", fontsize=9, va="bottom", ha="right")

    for ax, letter, desc in ((ax_a, "a", "absolute drag and finite-amplitude increment"),
                             (ax_b, "b", "relative deviation")):
        ax.annotate(letter, xy=(1, 1), xycoords="axes fraction",
                    xytext=(-PAD, -PAD), textcoords="offset points", ha="right",
                    va="top", weight="bold",
                    bbox={"boxstyle": "circle", "lw": 0.67, "facecolor": "white",
                          "edgecolor": "black"})
        ax.annotate(desc, xy=(0, 1), xycoords="axes fraction",
                    xytext=(PAD, -PAD), textcoords="offset points", ha="left", va="top",
                    bbox={"boxstyle": "round", "lw": 0.67, "facecolor": "white",
                          "edgecolor": "black"})
    axt = ax_a.secondary_xaxis("top", functions=(lambda v: v * FCOR / N, lambda v: v * N / FCOR))
    axt.set_xlabel(r"$L\,|f|\,u_e^{-1}$")

    fig.savefig(FIG, facecolor="w", dpi=300, bbox_inches="tight")
    print(f"saved {FIG}")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ("plot" if CSV.exists() else "all")
    if mode in ("process", "all"):
        process()
    if mode in ("plot", "all"):
        plot()
