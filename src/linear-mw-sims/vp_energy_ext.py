"""Fig. 5 extension (JAS-D-26-0071, response to R1 Comment 12): total wave energy and the
earth-relative zonal energy flux for the ridge reference series pmap_ld_MW_* (L = 1-100 km).

Panels a-c reproduce cell 4 of pmap_vp_flux.ipynb (the submitted Fig. 5 = vp_energy.png)
unchanged, panel b additionally carries E_0 = E_p + E_k, and a new panel d shows the
earth-relative (ground-based) zonal energy flux

    EF_x,ground(z) = EF_x + u_e * rho_bar(z) * E_0        (Kruse & Smith 2015, Eq. D5)

with EF_x = <u'p'>, E_p = 1/2 (g/N)^2 <(T'/T_e)^2>, E_k = 1/2 <u'^2 + v'^2 + w'^2>; <.> is the
zonal mean over the y = 0 xz slice between the two x-absorbers, per model level, at the same
output record as the figure (T_INDEX = -1, the last one). rho_bar(z) is the model's own
reference density (record t = 0), i.e. the Bacmeister-Schoeberl isothermal constant-N base state
rho_0 exp(-z/H) with H = R_d/(c_p stb00) = 28.0 km. All profiles get the figure's vertical
Gaussian filter (LAMBDA_Z = 6.25 km) before plotting; the CSV keeps raw and filtered columns.

Two-stage pipeline (like surface_gwd_sensitivity.py):

    process : read the 8 runs at T_INDEX and T_CHECK           -> PROFILES_CSV
    plot    : read the CSV, draw the 2x2 figure (+ 1x4 variant) -> FIG, FIG_ROW
    table   : print the numbers for the memory file / Sec. 5c
    all     : process + plot + table

    /home/b/b309199/venvs/post-venv/bin/python vp_energy_ext.py [process|plot|table|all]
    (default: plot + table if the CSV exists, else all)
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator

SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR))
import plt_helper
import filter as vfilter

plt.style.use(str(SRC_DIR / "latex_default.mplstyle"))

FOLDER = "/work/bd0620/b309199/linear-mws"
OUTDIR = SRC_DIR.parent / "data" / "pmap"
PROFILES_CSV = OUTDIR / "vp_energy_ext_profiles.csv"
FIG = OUTDIR / "vp_energy_ext.png"
FIG_ROW = OUTDIR / "vp_energy_ext_row.png"

LKEYS = ["001", "002", "005", "010", "025", "050", "075", "100"]
SIMS = [f"pmap_ld_MW_{k}km" for k in LKEYS]
LABELS = [rf"L: {int(k)}$\,$km" for k in LKEYS]

T_INDEX = -1
T_CHECK = -2
LAMBDA_Z = 6250.0
DZ = 50.0
HSPONGE_KM = 20.0
ZTOP_KM = 32.0
ZLIM = (0.0, 32.0)
TABLE_LEVELS_KM = (6.0, 12.0, 18.0)
HYDROSTATIC_L = (2, 5, 10)

XLIM_A = (-0.0018, 0.0004)
XLIM_B = (-0.00001, 0.00036)
XTICKS_B = [0.0, 1e-4, 2e-4, 3e-4]
XLIM_C = (0.5, 2.5)
XLIM_D = (-1.5e-5, 4.6e-3)
XLINTHRESH_D = 1.0e-4
XTICKS_D = [0.0, 1e-4, 3e-4, 1e-3, 2e-3]
XTICKLABELS_D = ["0", "0.1", "0.3", "1", "2"]
XMINOR_D = [2e-4, 4e-4, 5e-4, 6e-4, 7e-4, 8e-4, 9e-4, 3e-3]

CIRCLE = {"boxstyle": "circle", "lw": 0.67, "facecolor": "white", "edgecolor": "black"}
ROUND = {"boxstyle": "round", "lw": 0.67, "facecolor": "white", "edgecolor": "black"}
LW = 1.0


def palette():
    cmap = plt.get_cmap("Spectral")
    cols = [cmap(i / 10) for i in range(11)]
    for _ in range(3):
        cols.pop(4)
    return cols[::-1]


# ---------------------------------------------------------------- process ---

def run_constants(cfg):
    amb = cfg["ambient_fields"]
    con = cfg["constants"]
    return {
        "u0": amb["velocity_x"],
        "grav": con["gravity0"],
        "N": np.sqrt(amb["stb00"] * con["gravity0"]),
        "p00": amb["p00"],
        "cap": con["cap"],
        "f": con["fcoriolis0"] * np.sin(np.deg2rad(con["angle0"])),
    }


def profiles(sim, t):
    """Per-level zonal-mean profiles of one run at output record t, exactly as in
    pmap_vp_flux.ipynb cell 4 (same loader, same x-window, same perturbation definitions),
    plus the new quantities e0, ed = rho_bar*e0 and efx_ground."""
    fpath = os.path.join(FOLDER, sim)
    ds, _, cfg = plt_helper.preprocess_pmap(fpath, t=t, slices={"x": 0, "y": 0, "z": [0]})
    c = run_constants(cfg)
    n0 = int(cfg["absorber"]["widthx"] / cfg["dx"])
    n1 = cfg["nx"] - n0
    sl = slice(n0, n1)

    f64 = lambda name: ds[name].values.astype(np.float64)
    zcr = ds["zcr"][:, 0].values.astype(np.float64) / 1000.0
    up = f64("u") - c["u0"]
    vp = f64("v")
    w = f64("w")
    rho = f64("rho")
    th = f64("th")
    thp = f64("thprime")
    p = f64("p")
    pp = f64("pprime")
    the = th - thp
    dthdz = np.gradient(the, cfg["dz"], axis=0)

    efx = up * pp
    efy = vp * pp
    tte = the * (p / c["p00"]) ** c["cap"]
    tloc = th * (p / c["p00"]) ** c["cap"]
    tp = tloc - tte
    ek = 0.5 * (up**2 + vp**2 + w**2)
    ep = 0.5 * (c["grav"] / c["N"]) ** 2 * (tp / tte) ** 2
    mfx = rho * w * up
    mfx_ang = rho * (w * up - c["f"] * vp * thp / dthdz)

    pe = p - pp
    tte_e = the * (pe / c["p00"]) ** c["cap"]
    ep_alt = 0.5 * (c["grav"] / c["N"]) ** 2 * ((tloc - tte_e) / tte_e) ** 2

    with xr.open_dataset(os.path.join(fpath, "slices_y.nc"), decode_times=False) as dsy:
        rho0 = dsy["density"].isel(time=0, y=0).values.astype(np.float64)
        time_s = float(dsy["time"].values[t])

    xm = lambda a: a[:, sl].mean(axis=1)
    raw = {
        "efx": xm(efx), "efy": xm(efy), "ep": xm(ep), "ek": xm(ek), "ep_alt": xm(ep_alt),
        "mfx": xm(mfx), "mfx_ang": xm(mfx_ang), "rho": xm(rho0),
        "u_mean": xm(up), "v_mean": xm(vp), "w_mean": xm(w), "p_mean": xm(pp), "th_mean": xm(thp),
    }
    raw["e0"] = raw["ep"] + raw["ek"]
    raw["ed"] = raw["rho"] * raw["e0"]
    raw["efx_ground"] = raw["efx"] + c["u0"] * raw["ed"]

    dev = lambda a: a - xm(a)[:, None]
    ek_eddy = 0.5 * (dev(up)**2 + dev(vp)**2 + dev(w)**2)
    ep_eddy = 0.5 * (c["grav"] / c["N"]) ** 2 * (dev(tp) / tte) ** 2
    efx_eddy = dev(up) * dev(pp)
    raw["ek_eddy"] = xm(ek_eddy)
    raw["ep_eddy"] = xm(ep_eddy)
    raw["efx_eddy"] = xm(efx_eddy)
    raw["e0_eddy"] = raw["ep_eddy"] + raw["ek_eddy"]
    raw["efx_ground_eddy"] = raw["efx_eddy"] + c["u0"] * raw["rho"] * raw["e0_eddy"]
    filt = {f"{k}_f": vfilter.gaussian_filter_fft_1D(v, LAMBDA_Z, DZ)
            for k, v in raw.items() if k != "rho"}

    df = pd.DataFrame({"sim": sim, "L_km": int(sim.split("_MW_")[1][:3]), "t_index": t,
                       "time_s": time_s, "z_km": zcr, **raw, **filt})
    df.attrs = c
    return df, c


def process():
    frames = []
    for sim in SIMS:
        for t in (T_INDEX, T_CHECK):
            df, c = profiles(sim, t)
            frames.append(df)
            i = df["z_km"].sub(12.0).abs().idxmin()
            print(f"{sim} t={t:3d} time={df['time_s'][0]:10.0f} s  u0={c['u0']} N={c['N']:.4f} "
                  f"f={c['f']:.3e}  @12 km: EFx={df['efx_f'][i]:.3e} EFx,ground={df['efx_ground_f'][i]:.3e} "
                  f"E0={df['e0_f'][i]:.3e} rho={df['rho'][i]:.3f}")
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(PROFILES_CSV, index=False)
    print(f"wrote {PROFILES_CSV} ({len(out)} rows)")


# ------------------------------------------------------------------- plot ---

def _style(ax, letter, xlim, xlabel, ylabel=None, sci=False):
    ax.set_xlim(xlim)
    ax.set_ylim(ZLIM)
    ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.text(1 - 0.07, 0.92, letter, ha="right", transform=ax.transAxes, weight="bold", bbox=CIRCLE)
    ax.tick_params(axis="x", which="both", top=True, labeltop=True, bottom=True, labelbottom=False)
    ax.xaxis.set_label_position("top")
    ax.tick_params(axis="y", which="both", direction="in", right=True)
    ax.grid(visible=True)
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.fill_between(xlim, [HSPONGE_KM] * 2, [ZTOP_KM] * 2, facecolor="lightgrey", alpha=0.33)
    ax.axhline(0.0, lw=1, color="lightgrey")
    ax.axvline(0.0, lw=1, color="lightgrey")
    ax.axhline(HSPONGE_KM, lw=1, ls="--", color="grey", zorder=0)
    ax.set_xlim(xlim)
    if sci:
        ax.ticklabel_format(axis="x", style="sci", scilimits=(-2, 2))
        ax.figure.canvas.draw()
        offset = ax.xaxis.get_offset_text()
        offset.set_visible(False)
        ax.annotate(offset.get_text(), xy=(1, 1.01), xycoords="axes fraction", ha="right", va="bottom")


def draw_panels(axes, groups, cols):
    ax_a, ax_b, ax_c, ax_d = axes
    handles = []
    for g, col, lab in zip(groups, cols, LABELS):
        z = g["z_km"].values
        ax_a.plot(g["efx_f"], z, lw=LW, color=col)
        ax_a.plot(g["efy_f"], z, lw=LW, ls="dotted", color=col)
        ax_b.plot(g["ep_f"], z, lw=LW, color=col)
        ax_b.plot(g["ek_f"], z, lw=LW, ls="dotted", color=col)
        ax_b.plot(g["e0_f"], z, lw=LW, ls="dashed", color=col)
        ax_c.plot(g["ek_f"] / g["ep_f"], z, lw=LW, color=col)
        (h,) = ax_d.plot(g["efx_ground_f"], z, lw=LW, color=col, label=lab)
        handles.append(h)
    _style(ax_a, "a", XLIM_A, r"$EF_\mathrm{x}$ & $EF_\mathrm{y}$ [$\cdot \cdot$] / W$\,$m$^{-2}$",
           ylabel=r"altitude z / km", sci=True)
    _style(ax_b, "b", XLIM_B,
           r"$E_\mathrm{p}$, $E_\mathrm{k}$ [$\cdot \cdot$] & $E_0$ [$-\,-$] / m$^2\,$s$^{-2}$", sci=True)
    ax_b.set_xticks(XTICKS_B)
    _style(ax_c, "c", XLIM_C, r"$E_\mathrm{k}\,E_\mathrm{p}^{-1}$ / -")
    ax_c.set_xticks([1, 2])
    _style(ax_d, "d", XLIM_D,
           r"$EF_\mathrm{x,ground} = EF_\mathrm{x} + u_\mathrm{e}\,\bar{\rho}\,E_0$ / W$\,$m$^{-2}$")
    ax_d.set_xscale("symlog", linthresh=XLINTHRESH_D, linscale=0.6)
    ax_d.set_xlim(XLIM_D)
    ax_d.set_xticks(XTICKS_D)
    ax_d.set_xticklabels(XTICKLABELS_D)
    ax_d.set_xticks(XMINOR_D, minor=True)
    ax_d.set_xticklabels([], minor=True)
    ax_d.annotate("1e\u22123", xy=(1, 1.01), xycoords="axes fraction", ha="right", va="bottom")
    ax_c.text(0.7, 0.65, r"$\uparrow$ sponge $\uparrow$", transform=ax_c.transAxes, color="grey")
    return handles


def plot(layout="2x2", fig_path=FIG):
    df = pd.read_csv(PROFILES_CSV)
    df = df[df["t_index"] == T_INDEX]
    groups = [df[df["sim"] == sim].sort_values("z_km") for sim in SIMS]
    cols = palette()

    if layout == "2x2":
        fig = plt.figure(figsize=(9.0, 8.6))
        gs = fig.add_gridspec(2, 3, width_ratios=[4, 4, 1.4], wspace=0.0, hspace=0.24)
        ax_a = fig.add_subplot(gs[0, 0])
        ax_b = fig.add_subplot(gs[0, 1], sharey=ax_a)
        ax_c = fig.add_subplot(gs[1, 0], sharey=ax_a)
        ax_d = fig.add_subplot(gs[1, 1], sharey=ax_a)
        ax_leg = fig.add_subplot(gs[:, 2])
        for ax in (ax_b, ax_d):
            ax.tick_params(axis="y", labelleft=False)
        axes = (ax_a, ax_b, ax_c, ax_d)
        ylabel_axes = (ax_a, ax_c)
    else:
        fig = plt.figure(figsize=(14.0, 4.5))
        gs = fig.add_gridspec(1, 5, width_ratios=[4, 4, 4, 4, 1.6], wspace=0.0)
        ax_a = fig.add_subplot(gs[0, 0])
        ax_b = fig.add_subplot(gs[0, 1], sharey=ax_a)
        ax_c = fig.add_subplot(gs[0, 2], sharey=ax_a)
        ax_d = fig.add_subplot(gs[0, 3], sharey=ax_a)
        ax_leg = fig.add_subplot(gs[0, 4])
        for ax in (ax_b, ax_c, ax_d):
            ax.tick_params(axis="y", labelleft=False)
        axes = (ax_a, ax_b, ax_c, ax_d)
        ylabel_axes = (ax_a,)
    ax_leg.axis("off")

    handles = draw_panels(axes, groups, cols)
    for ax in ylabel_axes:
        ax.set_ylabel(r"altitude z / km")
    ax_leg.legend(handles, LABELS, loc="center left", bbox_to_anchor=(0.0, 0.5), framealpha=0)

    fig.tight_layout()
    fig.savefig(fig_path, facecolor="w", edgecolor="w", format="png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {fig_path}")


FIG_E0 = OUTDIR / "vp_energy_E0.png"
XLIM_A_SYMLOG = (-2.2e-3, 3.2e-3)
XLINTHRESH_A = 1.0e-4
XTICKS_A_SYMLOG = [-1e-3, -1e-4, 0.0, 1e-4, 1e-3]
XTICKLABELS_A_SYMLOG = [r"$-10^{-3}$", r"$-10^{-4}$", "0", r"$10^{-4}$", r"$10^{-3}$"]


def plot_e0(fig_path=FIG_E0):
    """Drop-in replacement for Fig. 5 with the same three panels: (a) EF_x, EF_y and the earth-relative
    EF_x,ground (symlog axis), (b) the total wave energy E_0 only, (c) E_k/E_p."""
    df = pd.read_csv(PROFILES_CSV)
    df = df[df["t_index"] == T_INDEX]
    groups = [df[df["sim"] == sim].sort_values("z_km") for sim in SIMS]
    cols = palette()
    fig, axes = plt.subplots(1, 4, figsize=(11, 4.5), sharey=True, gridspec_kw={"wspace": 0, "width_ratios": [4, 4, 4, 2]})
    ax_a, ax_b, ax_c, ax_leg = axes
    ax_leg.axis("off")
    handles = []
    for g, col, lab in zip(groups, cols, LABELS):
        z = g["z_km"].values
        ax_a.plot(g["efx_f"], z, lw=LW, color=col)
        ax_a.plot(g["efy_f"], z, lw=LW, ls="dotted", color=col)
        ax_a.plot(g["efx_ground_f"], z, lw=LW, ls="dashed", color=col)
        (h,) = ax_b.plot(g["e0_f"], z, lw=LW, color=col, label=lab)
        ax_c.plot(g["ek_f"] / g["ep_f"], z, lw=LW, color=col)
        handles.append(h)
    _style(ax_a, "a", XLIM_A_SYMLOG,
           r"$EF_\mathrm{x}$, $EF_\mathrm{y}$ [$\cdot \cdot$] & $EF_\mathrm{x,ground}$ [$-\,-$] / W$\,$m$^{-2}$",
           ylabel=r"altitude z / km")
    ax_a.set_xscale("symlog", linthresh=XLINTHRESH_A, linscale=0.5)
    ax_a.set_xlim(XLIM_A_SYMLOG)
    ax_a.set_xticks(XTICKS_A_SYMLOG)
    ax_a.set_xticklabels(XTICKLABELS_A_SYMLOG)
    ax_a.set_xticks([-3e-4, -3e-5, 3e-5, 3e-4, 3e-3], minor=True)
    ax_a.set_xticklabels([], minor=True)
    _style(ax_b, "b", XLIM_B, r"$E_0 = E_\mathrm{p} + E_\mathrm{k}$ / m$^2\,$s$^{-2}$", sci=True)
    ax_b.set_xticks(XTICKS_B)
    _style(ax_c, "c", XLIM_C, r"$E_\mathrm{k}\,E_\mathrm{p}^{-1}$ / -")
    ax_c.set_xticks([1, 2])
    ax_c.text(0.7, 0.65, r"$\uparrow$ sponge $\uparrow$", transform=ax_c.transAxes, color="grey")
    for ax in (ax_b, ax_c):
        ax.tick_params(axis="y", labelleft=False)
    ax_leg.legend(handles, LABELS, loc="center left", bbox_to_anchor=(0.0, 0.5), framealpha=0)
    fig.tight_layout()
    fig.savefig(fig_path, facecolor="w", edgecolor="w", format="png", dpi=300, bbox_inches="tight")
    fig.savefig(Path(fig_path).with_suffix(".pdf"), facecolor="w", edgecolor="w", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {fig_path} (+ .pdf)")


XLIM_B_GROUND = (-0.2e-4, 5.0e-4)
XTICKS_B_GROUND = [0.0, 1e-4, 2e-4, 3e-4, 4e-4]


def plot_row4(fig_path=FIG_ROW):
    """The 1 x 4 row Michi chose (2026-09-19): (a) EF_x & EF_y as in Fig. 5, (b) EF_x,ground on a linear axis
    (near-surface IGW tails clipped), (c) E_0 only, (d) E_k/E_p; legend in one row below the panels. Values are
    plotted in units of 10^-3 / 10^-4 stated in the axis labels (no offset text)."""
    df = pd.read_csv(PROFILES_CSV)
    df = df[df["t_index"] == T_INDEX]
    groups = [df[df["sim"] == sim].sort_values("z_km") for sim in SIMS]
    cols = palette()
    fig, axes = plt.subplots(1, 4, figsize=(13, 4.8), sharey=True, gridspec_kw={"wspace": 0})
    ax_a, ax_b, ax_c, ax_d = axes
    handles = []
    for g, col, lab in zip(groups, cols, LABELS):
        z = g["z_km"].values
        ax_a.plot(g["efx_f"], z, lw=LW, color=col)
        ax_a.plot(g["efy_f"], z, lw=LW, ls="dotted", color=col)
        (h,) = ax_b.plot(g["efx_ground_f"], z, lw=LW, color=col, label=lab)
        ax_c.plot(g["e0_f"], z, lw=LW, color=col)
        ax_d.plot(g["ek_f"] / g["ep_f"], z, lw=LW, color=col)
        handles.append(h)
    _style(ax_a, "a", XLIM_A, r"$EF_\mathrm{x}$ & $EF_\mathrm{y}$ [$\cdot \cdot$] / W$\,$m$^{-2}$",
           ylabel=r"altitude z / km", sci=True)
    _style(ax_b, "b", XLIM_B_GROUND, r"$EF_\mathrm{x,ground}$ / W$\,$m$^{-2}$", sci=True)
    ax_b.set_xticks(XTICKS_B_GROUND)
    _style(ax_c, "c", XLIM_B, r"$E_0$ / m$^2\,$s$^{-2}$", sci=True)
    ax_c.set_xticks(XTICKS_B)
    _style(ax_d, "d", XLIM_C, r"$E_\mathrm{k}\,E_\mathrm{p}^{-1}$ / -")
    ax_d.set_xticks([1, 2])
    ax_d.text(0.7, 0.65, r"$\uparrow$ sponge $\uparrow$", transform=ax_d.transAxes, color="grey")
    for ax in (ax_b, ax_c, ax_d):
        ax.tick_params(axis="y", labelleft=False)
    fig.legend(handles, LABELS, loc="lower center", ncol=len(LABELS), frameon=False, bbox_to_anchor=(0.5, -0.06),
               columnspacing=2.0, handlelength=2.0)
    fig.tight_layout()
    fig.savefig(fig_path, facecolor="w", edgecolor="w", format="png", dpi=300, bbox_inches="tight")
    fig.savefig(Path(fig_path).with_suffix(".pdf"), facecolor="w", edgecolor="w", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {fig_path} (+ .pdf)")


# ------------------------------------------------------------------ table ---

def _at(g, col, zkm):
    return float(np.interp(zkm, g["z_km"].values, g[col].values))


def linear_ratio(L, u0=10.0, N=0.01, f=1.0e-4, zkm=None, t_run=None, x_window=None, ns=200000):
    """Linear-theory ratio EF_x,ground / |EF_x| for the Agnesi ridge (spectrum |h(k)|^2 ~ exp(-2kL)),
    stationary 2D waves with rotation and non-hydrostatic effects, per mode k (omega = u0 k):
        u'p'          = -1/2 rho u0 (N^2 - omega^2) |zeta|^2
        EF_x,ground   =  1/2 rho u0 [f^2 (N^2 - omega^2)/(omega^2 - f^2) + omega^2] |zeta|^2
    summed over the propagating band f < u0 k < N (Parseval). The rotational term is log-divergent
    at the inertial cutoff, so with f > 0 the band is regularized by the run's finite integration
    time (modes must reach zkm: c_gz t_run >= z) and by the analysis window (downstream
    displacement z c_gx,ground / c_gz <= x_window); pass f=0 for the pure non-hydrostatic value."""
    k = np.linspace(max(f, 1e-12) / u0, N / u0, ns + 2)[1:-1]
    om2 = (u0 * k) ** 2
    w = np.exp(-2.0 * k * L)
    flux = (N**2 - om2) * w
    rot = f**2 * (N**2 - om2) / (om2 - f**2) if f > 0 else 0.0
    ground = (rot + om2) * w
    keep = np.ones_like(k, dtype=bool)
    if zkm is not None:
        z = zkm * 1e3
        m = k * np.sqrt((N**2 - om2) / (om2 - f**2))
        cgz = m * k**2 * (N**2 - f**2) / (np.sqrt(om2) * (k**2 + m**2) ** 2)
        rk = ground / flux
        cgx = u0 * rk / (1.0 + rk)
        if t_run is not None:
            keep &= cgz * t_run >= z
        if x_window is not None:
            keep &= z * cgx / cgz <= x_window
    return float(np.trapezoid(ground[keep], k[keep]) / np.trapezoid(flux, k))


def table():
    df = pd.read_csv(PROFILES_CSV)
    main = df[df["t_index"] == T_INDEX]
    chk = df[df["t_index"] == T_CHECK]
    rows = []
    for sim in SIMS:
        g = main[main["sim"] == sim].sort_values("z_km")
        gc = chk[chk["sim"] == sim].sort_values("z_km")
        L = int(g["L_km"].iloc[0])
        below = g[g["z_km"] < HSPONGE_KM]
        core = g[(g["z_km"] >= 2.0) & (g["z_km"] <= 18.0)]
        ratio = (below["efx_ground_f"].abs() / below["efx_f"].abs())
        ratio_core = (core["efx_ground_f"].abs() / core["efx_f"].abs())
        r = {"L_km": L,
             "max|EFx|": below["efx_f"].abs().max(),
             "max|EFxg|": below["efx_ground_f"].abs().max(),
             "z(max|EFxg|)": below.loc[below["efx_ground_f"].abs().idxmax(), "z_km"],
             "max ratio 0-20": ratio.max(),
             "max ratio 2-18": ratio_core.max(),
             "frac EFxg>0 (0-20 km)": (below["efx_ground_f"] > 0).mean(),
             "EFxg(18)/EFxg(6)": _at(g, "efx_ground_f", 18.0) / _at(g, "efx_ground_f", 6.0),
             "MFxang(18)/MFxang(6)": _at(g, "mfx_ang_f", 18.0) / _at(g, "mfx_ang_f", 6.0),
             "EFx(18)/EFx(6)": _at(g, "efx_f", 18.0) / _at(g, "efx_f", 6.0),
             "Ek/Ep(12)": _at(g, "ek_f", 12.0) / _at(g, "ep_f", 12.0),
             "dEp_alt max %": (100 * (below["ep_alt_f"] - below["ep_f"]).abs() / below["ep_f"]).max(),
             "meanflow Ek share(12) %": 100 * 0.5 * (_at(g, "u_mean", 12.0)**2 + _at(g, "v_mean", 12.0)**2) / _at(g, "ek", 12.0),
             "u_mean(12) mm/s": 1e3 * _at(g, "u_mean", 12.0),
             "v_mean(12) mm/s": 1e3 * _at(g, "v_mean", 12.0),
             "dE0 eddy(12) %": 100 * (_at(g, "e0_eddy_f", 12.0) / _at(g, "e0_f", 12.0) - 1),
             "lin ratio f=0": linear_ratio(L * 1e3, f=0.0),
             "lin ratio reg(12)": linear_ratio(L * 1e3, zkm=12.0, t_run=float(g["time_s"].iloc[0]), x_window=409.0e3),
             "lin ratio reg(6)": linear_ratio(L * 1e3, zkm=6.0, t_run=float(g["time_s"].iloc[0]), x_window=409.0e3),
             "lin ratio reg(18)": linear_ratio(L * 1e3, zkm=18.0, t_run=float(g["time_s"].iloc[0]), x_window=409.0e3),
             }
        for zk in TABLE_LEVELS_KM:
            r[f"EFx({zk:.0f})"] = _at(g, "efx_f", zk)
            r[f"EFxg({zk:.0f})"] = _at(g, "efx_ground_f", zk)
            r[f"ratio({zk:.0f})"] = abs(_at(g, "efx_ground_f", zk)) / abs(_at(g, "efx_f", zk))
            r[f"ratio eddy({zk:.0f})"] = abs(_at(g, "efx_ground_eddy_f", zk)) / abs(_at(g, "efx_eddy_f", zk))
            r[f"chk dEFxg({zk:.0f}) %"] = 100 * (_at(gc, "efx_ground_f", zk) - _at(g, "efx_ground_f", zk)) / abs(_at(g, "efx_ground_f", zk))
            r[f"chk dEFx({zk:.0f}) %"] = 100 * (_at(gc, "efx_f", zk) - _at(g, "efx_f", zk)) / abs(_at(g, "efx_f", zk))
        r["chk dmax|EFxg| %"] = 100 * (gc[gc["z_km"] < HSPONGE_KM]["efx_ground_f"].abs().max() / r["max|EFxg|"] - 1)
        rows.append(r)
    tab = pd.DataFrame(rows).set_index("L_km")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 60)
    pd.set_option("display.float_format", lambda v: f"{v:.4g}")
    print("\n=== per-L summary (filtered profiles, record t = %d) ===" % T_INDEX)
    print(tab.T)
    print("\nEq. 28 test (hydrostatic L = %s): max |EFx + u_e rho E0| / |EFx| below the sponge:" % (HYDROSTATIC_L,))
    for L in HYDROSTATIC_L:
        print(f"  L = {L:3d} km: 0-20 km {tab.loc[L, 'max ratio 0-20']:.4f}   2-18 km {tab.loc[L, 'max ratio 2-18']:.4f}"
              f"   at 6/12/18 km {tab.loc[L, 'ratio(6)']:.4f}/{tab.loc[L, 'ratio(12)']:.4f}/{tab.loc[L, 'ratio(18)']:.4f}")
    tab.to_csv(OUTDIR / "vp_energy_ext_table.csv")
    print(f"\nwrote {OUTDIR / 'vp_energy_ext_table.csv'}")
    return tab


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ("plot" if PROFILES_CSV.exists() else "all")
    if mode in ("process", "all"):
        process()
    if mode in ("plot", "all"):
        plot("2x2", FIG)
        plot_row4()
        plot_e0()
    if mode == "e0":
        plot_e0()
    if mode == "row":
        plot_row4()
    if mode in ("table", "all", "plot"):
        table()
