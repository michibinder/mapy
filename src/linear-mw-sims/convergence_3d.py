"""Steadiness of the large-L runs — revision check B4 (JAS-D-26-0071).

Drag time series for the four largest half-widths of three families:
    ridge  pmap_ld_MW_*        y = 0 line integral   / (rho0 N u_e h0^2)
    circle pmap_circle_ny257_* area integral         / (rho0 N u_e h0^2 L)
    bell   pmap_bell_ny257_*   area integral         / (rho0 N u_e h0^2 L)

Motivation: the only unexplained number in the corrected circle series is the circle-only
+13 %/+9 % excess at L = 100/125 km, which sits exactly where convergence is slowest. The
paper's criterion |F(t) - F_end|/F_end is defined to vanish at the end of the run, so it
measures approach to the last sample rather than true stationarity. This script therefore
reports BOTH: that criterion, and end-window metrics that do not presuppose F_end --
the drift across the final quarter of the integration and its peak-to-peak spread.

    process : drag(t) for every run              -> CONV_CSV
    plot    : convergence figure                 -> FIG
    all     : both        (default: plot if the CSV exists, else all)

p' handling matches surface_gwd_sensitivity.py: p = p0 * exner_total^(cpd/Rd), referenced to
the base state. Runs whose slice record 0 is not the true t = 0 state (an `output_steps` list
without 0) use the zcr-interpolated base-state reference from REF_T0_RUN.
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import yaml
from scipy import integrate

import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator

SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR))
sys.path.insert(0, str(SRC_DIR / "linear-mw-sims"))
from surface_gwd_sensitivity import (FOLDER, RHO0, N, U, ABS_FACTOR, DATA_DIR,
                                     _surface_exner_table)

plt.style.use(str(SRC_DIR / "latex_default.mplstyle"))

LKEYS = ["075km", "100km", "125km", "150km"]
FAMILIES = {
    "ridge": ("pmap_ld_MW_%s", "1d"),
    "circle": ("pmap_circle_ny257_MW_%s", "2d"),
    "circle_long": ("pmap_circle_ny257_long_MW_%s", "2d"),
    "bell": ("pmap_bell_ny257_MW_%s", "2d"),
}
FAM_COLOR = {"ridge": "grey", "circle": "#133C55", "circle_long": "#58A4B0",
             "bell": "#808000"}
FAM_LABEL = {"ridge": "2D ridge", "circle": "Agnesi (3456 steps)",
             "circle_long": "Agnesi (6912 steps)", "bell": "Bell (3456 steps)"}

CONV_CSV = DATA_DIR / "convergence_3d.csv"
FIG_NAME = "convergence_3d.png"
END_FRACTION = 0.25


def _cfg(fpath):
    with open(os.path.join(fpath, "config.yml")) as fh:
        cfg = yaml.safe_load(fh)
    cfg["dx"] = (cfg["xmax"] - cfg["xmin"]) / (cfg["nx"] - 1)
    cfg["dy"] = (cfg["ymax"] - cfg["ymin"]) / (cfg["ny"] - 1)
    c = cfg["constants"]
    c["Rd"] = 1000 * c["Ravo"] * c["Rbol"] / c["Rmd"]
    c["cpd"] = c["gamma"] / (c["gamma"] - 1.0) * c["Rd"]
    return cfg


def drag_series(sim, kind):
    """Normalized surface pressure drag at every output time of one run."""
    fpath = os.path.join(FOLDER, sim)
    cfg = _cfg(fpath)
    L = cfg["define_orography"]["args"]["halfwidth"]
    amp = cfg["define_orography"]["args"]["amplitude"]
    expo = cfg["constants"]["cpd"] / cfg["constants"]["Rd"]
    p0 = cfg["constants"]["p0"]

    ds = xr.open_dataset(os.path.join(fpath, "slices_z.nc"), decode_times=False).isel(z=0)
    t = ds.time.values.astype(np.float64)
    zs = ds["zcr"].isel(time=0).values.astype(np.float64)

    if t[0] > 0.0:
        ztab, extab = _surface_exner_table()
        pref = p0 * np.interp(zs, ztab, extab) ** expo
    else:
        pref = p0 * ds["exner_total"].isel(time=0).values.astype(np.float64) ** expo

    nx0 = int(cfg["absorber"]["widthx"] / cfg["dx"] * ABS_FACTOR)
    nx1 = cfg["nx"] - nx0
    ny0 = int(cfg["absorber"]["widthy"] / cfg["dy"] * ABS_FACTOR)
    ny1 = cfg["ny"] - ny0
    x = ds.x.values.astype(np.float64)
    y = ds.y.values.astype(np.float64)
    dzdx = np.gradient(zs, cfg["dx"], axis=1)
    iy0 = int(np.argmin(np.abs(y)))

    d0 = RHO0 * U * N * amp**2
    out = np.empty(t.size)
    for it in range(t.size):
        p = p0 * ds["exner_total"].isel(time=it).values.astype(np.float64) ** expo
        integrand = (p - pref) * dzdx
        if kind == "1d":
            out[it] = integrate.trapezoid(integrand[iy0, nx0:nx1], x[nx0:nx1]) / d0
        else:
            row = integrate.trapezoid(integrand[ny0:ny1, nx0:nx1], x[nx0:nx1], axis=1)
            out[it] = integrate.trapezoid(row, y[ny0:ny1]) / (d0 * L)
    ds.close()
    return t, out, L


def process():
    rows = []
    for fam, (pat, kind) in FAMILIES.items():
        for k in LKEYS:
            sim = pat % k
            if not os.path.isdir(os.path.join(FOLDER, sim)):
                print(f"  {sim}: MISSING")
                continue
            t, d, L = drag_series(sim, kind)
            n_end = max(2, int(round(END_FRACTION * t.size)))
            tail = d[-n_end:]
            drift = (d[-2] - tail[0]) / d[-2] * 100
            spread = (tail.max() - tail.min()) / abs(d[-2]) * 100
            print(f"  {sim:30} F(t=-2) {d[-2]:7.4f}  drift(last {END_FRACTION:.0%}) "
                  f"{drift:+6.2f}%  p2p {spread:5.2f}%  t_end {t[-1]/86400:6.2f} d")
            for ti, di in zip(t, d):
                rows.append({"family": fam, "sim": sim, "L": L,
                             "time_d": ti / 86400.0, "drag": di})
    df = pd.DataFrame(rows)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(CONV_CSV, index=False)
    print(f"saved {CONV_CSV}")
    return df


def plot(df):
    Ls = sorted(df.L.unique())
    fig, axes = plt.subplots(2, len(Ls), figsize=(3.1 * len(Ls), 6.4),
                             sharex="col", layout="constrained")
    for j, L in enumerate(Ls):
        for fam in FAMILIES:
            d = df[(df.family == fam) & (df.L == L)].sort_values("time_d")
            if d.empty:
                continue
            t = d.time_d.values
            f = d.drag.values
            axes[0, j].plot(t, f, color=FAM_COLOR[fam], lw=1.1,
                            label=FAM_LABEL[fam] if j == 0 else None)
            axes[1, j].plot(t, np.abs(f - f[-1]) / abs(f[-1]) * 100,
                            color=FAM_COLOR[fam], lw=1.1)
        axes[1, j].axhspan(0, 2, alpha=0.2, color="grey")
        axes[1, j].set_yscale("log")
        axes[1, j].set_ylim(1e-2, 2e2)
        axes[1, j].set_xlabel("model time / d")
        for ax in (axes[0, j], axes[1, j]):
            ax.grid()
            ax.xaxis.set_minor_locator(AutoMinorLocator())
        axes[0, j].text(0.05, 0.91, f"L = {L/1e3:.0f}$\\,$km", transform=axes[0, j].transAxes,
                        bbox={"boxstyle": "round", "lw": 0.67,
                              "facecolor": "white", "edgecolor": "black"})
    axes[0, 0].set_ylabel("$F$ (normalized) / -")
    axes[1, 0].set_ylabel("|$F-F_\\mathrm{end}$| / %")
    axes[0, 0].legend(frameon=False, fontsize=9, loc="lower right")
    letters = "abcdefgh"
    for i, ax in enumerate(axes.flatten()):
        ax.annotate(letters[i], xy=(1, 1), xycoords="axes fraction",
                    xytext=(-8, -8), textcoords="offset points",
                    ha="right", va="top", weight="bold",
                    bbox={"boxstyle": "circle", "lw": 0.67,
                          "facecolor": "white", "edgecolor": "black"})
    fpath = DATA_DIR / FIG_NAME
    fig.savefig(fpath, facecolor="w", edgecolor="w", format="png",
                dpi=300, bbox_inches="tight")
    print(f"saved {fpath}")


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else ("plot" if CONV_CSV.exists() else "all")
    if mode in ("process", "all"):
        process()
    if mode in ("plot", "all"):
        plot(pd.read_csv(CONV_CSV))


if __name__ == "__main__":
    main()
