"""EP-relation residual cross-section for the L = 100 km ridge run (JAS-D-26-0071, R2 General Comment 3).

Local (x, z) fields on the y = 0 plane of pmap_ld_MW_100km at the output record of Figs. 3-5 (T_INDEX = -1):

    A      = -p'w'                                   (vertical energy flux, sign as in Eq. 23)
    B_rot  = u_e rho_bar (u'w' + f v' eta')          eta' = -theta'/(d theta_e/dz)  (Fig. 3 notebook, Sec. 5b)
    B_nr   = u_e rho_bar u'w'                        (non-rotating form, Eq. 21)
    R_rot  = A - B_rot,   R_nr = A - B_nr

everything normalized by A0 = zonal mean of |p'w'| at the lowest model level over the interior (between the
x-absorbers). rho_bar = density of record t = 0 (the model base state); p' = p(t) - p(0), u' = u - u_e, v' = v.
The perturbation/eta' definitions and the loader are those of pmap_vp_flux.ipynb cell 3 (Fig. 3), so the zonal
means of these fields are the published profiles (there u_e -> u and rho_bar -> rho, both O(h-hat) differences).

Stages:  process -> NPZ (fields) + STATS_CSV + printed numbers;  plot -> FIG;  all
    /home/b/b309199/venvs/post-venv/bin/python ep_residual_xz.py [process|plot|runmean|check|all]

runmean (2026-09-17, Michi's request): the same residuals averaged with a boxcar running mean along x over
one wavelength (RUNMEAN_W_KM, default 2 pi u_e/f = 2 pi L = 628 km for this case), normalized by the NET surface
vertical energy flux F0 = |<p'w'>_{z=0}| = u_e F_GWD / D_x -> FIG_RM (2 panels: <R_rot>_lambda, <R_nr>_lambda,
with contours of <-p'w'>_lambda) + STATS_RM_CSV (region stats, level stats, window sensitivity).
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator, MultipleLocator

SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR))
import plt_helper
import cmaps

plt.style.use(str(SRC_DIR / "latex_default.mplstyle"))

FOLDER = "/work/bd0620/b309199/linear-mws"
SIM = "pmap_ld_MW_100km"
L_M = 100.0e3
SIX_L_KM = (1, 10, 100)
SIX_W_KM = {1: 4 * np.pi * 1.0, 10: 2 * np.pi * 10.0, 100: 2 * np.pi * 100.0}
SIX_LAMBDA_W_KM = {1: 12.0, 10: 63.0, 100: 512.0}
SIX_SIGMA_FACTOR = 1.0
SIX_SIGMA_Z_KM = 0.25
SIX_KIND = "gauss"
SIX_SCALE = {1: 1.0, 10: 1.0, 100: 1.0}
SIX_XLIM_L = None
SIX_LABEL_INSET = 0.05
SIX_LABEL_VINSET = 0.062
SIX_CBAR_SHRINK = 0.7
SIX_ZTOP_KM = 26.0
SIX_LEVELS = {"abs": [-256, -128, -64, -32, -16, -8, -4, -2, 2, 4, 8, 16, 32, 64, 128, 256],
              "F0": [-1e4, -3e3, -1e3, -300, -100, -30, -10, 10, 30, 100, 300, 1e3, 3e3, 1e4],
              "peak": [-64, -32, -16, -8, -4, -2, -1, -0.5, 0.5, 1, 2, 4, 8, 16, 32, 64]}
SIX_TICKS = {"abs": [-128, -32, -8, -2, 2, 8, 32, 128], "F0": [-1e4, -1e3, -100, -10, 10, 100, 1e3, 1e4],
             "peak": [-64, -32, -16, -8, -4, -2, -1, -0.5, 0.5, 1, 2, 4, 8, 16, 32, 64]}
SIX_TICKLABELS = {"abs": None, "F0": [r"$-10^4$", r"$-10^3$", r"$-10^2$", r"$-10$", r"$10$", r"$10^2$", r"$10^3$", r"$10^4$"],
                  "peak": None}
T_INDEX = -1
OUTDIR = SRC_DIR.parent / "data" / "pmap"
TMPDIR = SRC_DIR.parents[1] / "claude" / "tmp"
NPZ = TMPDIR / "ep_residual_xz_MW_100km.npz"


def npz_for(L_km):
    return TMPDIR / f"ep_residual_xz_MW_{int(L_km):03d}km.npz"


def sim_for(L_km):
    return f"pmap_ld_MW_{int(L_km):03d}km"
STATS_CSV = OUTDIR / "ep_residual_xz_MW_100km_stats.csv"
FIG = OUTDIR / "ep_residual_xz_MW_100km.png"
FIG_RM = OUTDIR / "ep_residual_xz_MW_100km_runmean.png"
STATS_RM_CSV = OUTDIR / "ep_residual_xz_MW_100km_runmean_stats.csv"

HSPONGE_KM = 20.0
ZTOP_KM = 32.0
Z_LINES_KM = (2.0, 6.0, 12.0)
MOUNTAIN_FACTOR = 3.0
MARGIN_KM = 500.0
XPLOT_KM = (-1600.0, 4200.0)
CHECK_RECORDS = (-2, -11)
RUNMEAN_W_KM = None
RUNMEAN_KIND = "hann"
RUNMEAN_W_FACTORS = (0.5, 0.75, 1.0, 1.18, 1.5, 2.0)
RM_CLIM = None
RM_CLIM_PCTL = 99.0
A_CONTOURS = (-8, -2, 2, 8)
RM_SYMLOG_LINTHRESH = 1.0
RM_VMAX = 100.0
RM_ZTOP_KM = 22.0
RM_XPLOT_KM = (-1600.0, 4200.0)
RM_SHOW_RATIO_PANEL = True
WAVE_BAND_KM = (300.0, 800.0)
CLIM_PCTL = 98.0
FLUX_CLIM = None
RES_CLIM = None

CIRCLE = {"boxstyle": "circle", "lw": 0.67, "facecolor": "white", "edgecolor": "black"}
ROUND = {"boxstyle": "round", "lw": 0.67, "facecolor": "white", "edgecolor": "black"}
XLBL, YPP = 0.02, 0.92
XPP = 1 - XLBL


def run_constants(cfg):
    amb, con = cfg["ambient_fields"], cfg["constants"]
    return {"u0": amb["velocity_x"], "grav": con["gravity0"],
            "N": np.sqrt(amb["stb00"] * con["gravity0"]), "p00": amb["p00"], "cap": con["cap"],
            "f": con["fcoriolis0"] * np.sin(np.deg2rad(con["angle0"]))}


# ---------------------------------------------------------------- process ---

def process(L_km=None):
    sim = sim_for(L_km) if L_km is not None else SIM
    npz = npz_for(L_km) if L_km is not None else NPZ
    fpath = os.path.join(FOLDER, sim)
    ds, _, cfg = plt_helper.preprocess_pmap(fpath, t=T_INDEX, slices={"x": 0, "y": 0, "z": [0]})
    c = run_constants(cfg)
    n0 = int(cfg["absorber"]["widthx"] / cfg["dx"])
    n1 = cfg["nx"] - n0
    f64 = lambda name: ds[name].values.astype(np.float64)
    x_km = ds["x"].values.astype(np.float64) / 1e3
    z_km = ds["zcr"][:, 0].values.astype(np.float64) / 1e3
    up = f64("u") - c["u0"]
    vp = f64("v")
    w = f64("w")
    pp = f64("pprime")
    thp = f64("thprime")
    the = f64("th") - thp
    dthdz = np.gradient(the, cfg["dz"], axis=0)
    with xr.open_dataset(os.path.join(fpath, "slices_y.nc"), decode_times=False) as dsy:
        rho0 = dsy["density"].isel(time=0, y=0).values.astype(np.float64)
        time_s = float(dsy["time"].values[T_INDEX])
    eta = -thp / dthdz
    A = -pp * w
    B_rot = c["u0"] * rho0 * (up * w + c["f"] * vp * eta)
    B_nr = c["u0"] * rho0 * up * w
    R_rot = A - B_rot
    R_nr = A - B_nr
    A0 = float(np.mean(np.abs(A[0, n0:n1])))
    np.savez_compressed(npz, x_km=x_km, z_km=z_km, A=A / A0, B_rot=B_rot / A0, B_nr=B_nr / A0,
                        R_rot=R_rot / A0, R_nr=R_nr / A0, A0=A0, n0=n0, n1=n1, time_s=time_s,
                        u0=c["u0"], f=c["f"], N=c["N"], dx_km=float(x_km[1] - x_km[0]),
                        x_edges_km=np.array([x_km[n0], x_km[n1 - 1]]),
                        up=up.astype(np.float32), vp=vp.astype(np.float32), w=w.astype(np.float32),
                        pp=pp.astype(np.float32), eta=eta.astype(np.float32), rho0=rho0.astype(np.float32),
                        L_m=float(cfg["define_orography"]["args"]["halfwidth"]), widthx_km=cfg["absorber"]["widthx"] / 1e3,
                        w_field=w.astype(np.float32))
    print(f"{sim}: record {T_INDEX} = {time_s:.0f} s ({time_s / 86400:.2f} d); A0 = {A0:.4e} W m-2; "
          f"interior x = [{x_km[n0]:.1f}, {x_km[n1 - 1]:.1f}] km ({n1 - n0} of {len(x_km)} columns); "
          f"u0={c['u0']} f={c['f']:.3e} N={c['N']:.4f}; lambda_f = 2 pi u0/f = {2 * np.pi * c['u0'] / c['f'] / 1e3:.0f} km")
    print(f"wrote {npz}")
    if L_km is None:
        stats()


def _L_km(d):
    return float(d["L_m"]) / 1e3 if "L_m" in d else L_M / 1e3


def _region_masks(d):
    x, z = d["x_km"], d["z_km"]
    n0, n1 = int(d["n0"]), int(d["n1"])
    L = _L_km(d)
    margin = MARGIN_KM * L / 100.0
    xi = np.zeros_like(x, dtype=bool)
    xi[n0:n1] = True
    zi = z < HSPONGE_KM
    X, Z = np.meshgrid(x, z)
    interior = np.outer(zi, xi)
    mtn = interior & (np.abs(X) < MOUNTAIN_FACTOR * L)
    x_up, x_down = x[n0], x[n1 - 1]
    down = interior & (X > MOUNTAIN_FACTOR * L) & (X < x_down - margin)
    upst = interior & (X < -MOUNTAIN_FACTOR * L) & (X > x_up + margin)
    return {"interior (|x| < x_abs, z < 20 km)": interior,
            f"mountain (|x| < {MOUNTAIN_FACTOR:.0f}L)": mtn,
            f"downstream free field ({MOUNTAIN_FACTOR:.0f}L < x < x_abs - {margin:.0f} km)": down,
            f"upstream free field (-x_abs + {margin:.0f} km < x < -{MOUNTAIN_FACTOR:.0f}L)": upst}


def _peak_wavelength_km(sig, dx_km):
    sig = sig - sig.mean()
    win = np.hanning(sig.size)
    spec = np.abs(np.fft.rfft(sig * win)) ** 2
    k = np.fft.rfftfreq(sig.size, d=dx_km)
    spec[0] = 0.0
    i = int(np.argmax(spec))
    return 1.0 / k[i] if k[i] > 0 else np.inf


def stats(L_km=None):
    d = np.load(npz_for(L_km) if L_km is not None else NPZ)
    x, z = d["x_km"], d["z_km"]
    n0, n1 = int(d["n0"]), int(d["n1"])
    Lk = _L_km(d)
    rows = []
    for name, m in _region_masks(d).items():
        for q in ("R_rot", "R_nr", "A", "B_rot", "B_nr"):
            v = d[q][m]
            rows.append({"region": name, "field": q, "rms": np.sqrt(np.mean(v**2)),
                         "max|.|": np.max(np.abs(v)), "mean": np.mean(v)})
    st = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    pd.set_option("display.float_format", lambda v: f"{v:.4g}")
    print("\n=== |field| / A0 statistics ===")
    print(st.pivot(index="region", columns="field", values=["rms", "max|.|"]).to_string())
    print("\n=== relative residual: rms R / rms A, mean R / mean A per region ===")
    for name, m in _region_masks(d).items():
        a = d["A"][m]
        print(f"  {name:70s} rms R_rot/rms A = {np.sqrt(np.mean(d['R_rot'][m]**2)) / np.sqrt(np.mean(a**2)):.3f}"
              f"   rms R_nr/rms A = {np.sqrt(np.mean(d['R_nr'][m]**2)) / np.sqrt(np.mean(a**2)):.3f}"
              f"   <R_rot>/<A> = {np.mean(d['R_rot'][m]) / np.mean(a):+.3f}   <R_nr>/<A> = {np.mean(d['R_nr'][m]) / np.mean(a):+.3f}")

    print("\n=== zonal means over the interior at fixed heights (/A0) ===")
    zrows = []
    for zk in Z_LINES_KM:
        k = int(np.argmin(np.abs(z - zk)))
        r = {"z_km": z[k]}
        for q in ("A", "B_rot", "B_nr", "R_rot", "R_nr"):
            r[f"<{q}>"] = float(np.mean(d[q][k, n0:n1]))
        r["<R_rot>/<A>"] = r["<R_rot>"] / r["<A>"]
        r["<R_nr>/<A>"] = r["<R_nr>"] / r["<A>"]
        r["rms R_rot"] = float(np.sqrt(np.mean(d["R_rot"][k, n0:n1] ** 2)))
        r["rms R_nr"] = float(np.sqrt(np.mean(d["R_nr"][k, n0:n1] ** 2)))
        r["rms A"] = float(np.sqrt(np.mean(d["A"][k, n0:n1] ** 2)))
        r["lambda R_rot km"] = _peak_wavelength_km(d["R_rot"][k, n0:n1], float(d["dx_km"]))
        r["lambda R_nr km"] = _peak_wavelength_km(d["R_nr"][k, n0:n1], float(d["dx_km"]))
        r["lambda A km"] = _peak_wavelength_km(d["A"][k, n0:n1], float(d["dx_km"]))
        dx = float(d["dx_km"])
        norm = np.sum(np.abs(d["A"][k, n0:n1])) * dx
        c_rot = np.cumsum(d["R_rot"][k, n0:n1]) * dx / norm
        c_nr = np.cumsum(d["R_nr"][k, n0:n1]) * dx / norm
        r["max|C_rot|"] = float(np.max(np.abs(c_rot)))
        r["C_rot(x_down)"] = float(c_rot[-1])
        r["max|C_nr|"] = float(np.max(np.abs(c_nr)))
        r["C_nr(x_down)"] = float(c_nr[-1])
        r["<A>*D/int|A|"] = float(np.sum(d["A"][k, n0:n1]) * dx / norm)
        for name, cc in (("rot", c_rot), ("nr", c_nr)):
            beyond = np.flatnonzero(np.abs(cc) >= 0.01)
            r[f"closure x/L (|C_{name}| < 1 %)"] = float(x[n0:n1][beyond.max()] / Lk) if beyond.size else -np.inf
            r[f"|C_{name}| at x_down"] = float(abs(cc[-1]))
        zrows.append(r)
    zt = pd.DataFrame(zrows)
    print(zt.to_string(index=False))
    print(f"\nlambda_f = 2 pi u_e / f = {2 * np.pi * float(d['u0']) / float(d['f']) / 1e3:.0f} km;  2 pi L = {2 * np.pi * Lk:.0f} km")
    csv = OUTDIR / f"ep_residual_xz_MW_{int(Lk):03d}km_stats.csv"
    st.to_csv(csv, index=False)
    zt.to_csv(csv.with_name(csv.stem + "_levels.csv"), index=False)
    print(f"wrote {csv}")
    return st, zt


# ------------------------------------------------------------------- plot ---

PANEL_LABEL_PAD_PT = 8


def _panel_label(ax, letter, text=None):
    """Circled letter top-right and round descriptive box top-left, both at a fixed 8-pt inset from the
    panel corners (the codified multi-panel anchor of conventions.md / cube_track_profile.py)."""
    ax.annotate(letter, xy=(1, 1), xycoords="axes fraction", xytext=(-PANEL_LABEL_PAD_PT, -PANEL_LABEL_PAD_PT),
                textcoords="offset points", ha="right", va="top", weight="bold", bbox=CIRCLE, zorder=6)
    if text:
        ax.annotate(text, xy=(0, 1), xycoords="axes fraction", xytext=(PANEL_LABEL_PAD_PT, -PANEL_LABEL_PAD_PT),
                    textcoords="offset points", ha="left", va="top", bbox=ROUND, zorder=6)


def _decorate_mesh(ax, x, x_edges, L_km=100.0):
    ax.axvspan(x[0], x_edges[0], color="white", alpha=0.5, lw=0, zorder=2)
    ax.axvspan(x_edges[1], x[-1], color="white", alpha=0.5, lw=0, zorder=2)
    ax.axhspan(HSPONGE_KM, ZTOP_KM, color="white", alpha=0.5, lw=0, zorder=2)
    for xe in x_edges:
        ax.axvline(xe, color="grey", ls="--", lw=0.8, zorder=3)
    ax.axhline(HSPONGE_KM, color="grey", ls="--", lw=0.8, zorder=3)
    ax.axvline(0.0, color="black", ls=(0, (1, 2)), lw=0.7, zorder=3)
    ax.plot(0.0, 0.0, marker="^", color="black", ms=7, clip_on=False, zorder=4)
    ax.set_ylim(0, ZTOP_KM)
    ax.set_xlim(XPLOT_KM[0] * L_km / 100.0, XPLOT_KM[1] * L_km / 100.0)
    ax.xaxis.set_major_locator(MultipleLocator(10.0 * L_km))
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())


def plot(L_km=None):
    d = np.load(npz_for(L_km) if L_km is not None else NPZ)
    x, z = d["x_km"], d["z_km"]
    n0, n1 = int(d["n0"]), int(d["n1"])
    Lk = _L_km(d)
    fig_path = OUTDIR / f"ep_residual_xz_MW_{int(Lk):03d}km.png"
    x_edges = d["x_edges_km"]
    inter = np.outer(z < HSPONGE_KM, np.arange(x.size) >= n0) & np.outer(z < HSPONGE_KM, np.arange(x.size) < n1)
    vflux = FLUX_CLIM or float(np.percentile(np.abs(np.concatenate([d["A"][inter], d["B_rot"][inter]])), CLIM_PCTL))
    vres = RES_CLIM or vflux
    cmap = cmaps.get_vik_white_cmap()

    fig = plt.figure(figsize=(11.5, 9.6), layout="constrained")
    gs = fig.add_gridspec(4, 2, height_ratios=[1, 1, 1, 0.05], hspace=0.04, wspace=0.03)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0], sharex=ax_a, sharey=ax_a)
    ax_d = fig.add_subplot(gs[1, 1], sharex=ax_a, sharey=ax_a)
    ax_e = fig.add_subplot(gs[2, 0], sharex=ax_a, sharey=ax_a)
    ax_f = fig.add_subplot(gs[2, 1], sharex=ax_a, sharey=ax_a)
    cax1 = fig.add_subplot(gs[3, :])

    meshes = {}
    for ax, q, v in ((ax_a, "A", vflux), (ax_c, "B_rot", vflux), (ax_d, "B_nr", vflux),
                     (ax_e, "R_rot", vres), (ax_f, "R_nr", vres)):
        meshes[q] = ax.pcolormesh(x, z, d[q], cmap=cmap, vmin=-v, vmax=v, shading="nearest", rasterized=True)
        _decorate_mesh(ax, x, x_edges, Lk)
    _panel_label(ax_a, "a", r"$-p'w'$")
    _panel_label(ax_c, "c", r"$u_\mathrm{e}\,\bar{\rho}\,(u'w' + f\,v'\eta')$")
    _panel_label(ax_d, "d", r"$u_\mathrm{e}\,\bar{\rho}\,u'w'$")
    _panel_label(ax_e, "e", r"$R_\mathrm{rot}$ = a $-$ c")
    _panel_label(ax_f, "f", r"$R_\mathrm{nr}$ = a $-$ d")
    for ax in (ax_a, ax_c, ax_e):
        ax.set_ylabel(r"altitude z / km")
    for ax in (ax_d, ax_f):
        ax.tick_params(labelleft=False)
    for ax in (ax_a, ax_c, ax_d):
        ax.tick_params(labelbottom=False)
    for ax in (ax_e, ax_f):
        ax.set_xlabel(r"x / km")

    cb1 = fig.colorbar(meshes["A"], cax=cax1, orientation="horizontal", extend="both", shrink=0.5)
    cb1.set_label(r"energy-flux terms (a, c, d) and EP residuals (e, f) / $\hat{F}$,"
                  r"  $\hat{F} = \langle |p'w'| \rangle_x\,|_{z=0}$ = " + f"{float(d['A0']) * 1e6:.0f}" + r"$\,\mu$W$\,$m$^{-2}$")

    xi = x[n0:n1]
    dx = float(d["dx_km"])
    colors = plt.get_cmap("cmc.batlow")(np.linspace(0.15, 0.8, len(Z_LINES_KM))) if "cmc.batlow" in plt.colormaps() \
        else plt.get_cmap("viridis")(np.linspace(0.1, 0.8, len(Z_LINES_KM)))
    for zk, col in zip(Z_LINES_KM, colors):
        k = int(np.argmin(np.abs(z - zk)))
        norm = np.sum(np.abs(d["A"][k, n0:n1])) * dx
        c_rot = np.cumsum(d["R_rot"][k, n0:n1]) * dx / norm
        c_nr = np.cumsum(d["R_nr"][k, n0:n1]) * dx / norm
        ax_b.plot(xi, c_rot, color=col, lw=1.2, label=rf"z = {z[k]:.0f} km")
        ax_b.plot(xi, c_nr, color=col, lw=1.0, ls="dashed")
    ax_b.axhline(0.0, color="lightgrey", lw=1, zorder=0)
    ax_b.axvline(0.0, color="black", ls=(0, (1, 2)), lw=0.7)
    ax_b.set_xlim(XPLOT_KM[0] * Lk / 100.0, XPLOT_KM[1] * Lk / 100.0)
    ax_b.xaxis.set_major_locator(MultipleLocator(10.0 * Lk))
    ax_b.xaxis.set_minor_locator(AutoMinorLocator())
    ax_b.yaxis.set_minor_locator(AutoMinorLocator())
    ax_b.tick_params(labelbottom=False)
    ax_b.yaxis.set_label_position("right")
    ax_b.tick_params(labelleft=False, labelright=True, right=True)
    ax_b.set_ylabel(r"$\int_{x_\mathrm{up}}^{x} R\,\mathrm{d}x'\;/\;\int |p'w'|\,\mathrm{d}x'$ / -")
    ax_b.grid(visible=True)
    ax_b.legend(loc="lower right", framealpha=1, title=r"$R_\mathrm{rot}$ [—], $R_\mathrm{nr}$ [$-\,-$]")
    _panel_label(ax_b, "b", "cumulative zonal integral")

    fig.savefig(fig_path, facecolor="w", edgecolor="w", format="png", dpi=300)
    plt.close(fig)
    print(f"wrote {fig_path}  (flux clim ±{vflux:.3g}, residual clim ±{vres:.3g})")


def _fields_at(t):
    """A and R_rot (unnormalized) at output record t, for the steadiness check."""
    fpath = os.path.join(FOLDER, SIM)
    ds, _, cfg = plt_helper.preprocess_pmap(fpath, t=t, slices={"x": 0, "y": 0, "z": [0]})
    c = run_constants(cfg)
    f64 = lambda name: ds[name].values.astype(np.float64)
    up, vp, w, pp, thp = f64("u") - c["u0"], f64("v"), f64("w"), f64("pprime"), f64("thprime")
    the = f64("th") - thp
    dthdz = np.gradient(the, cfg["dz"], axis=0)
    with xr.open_dataset(os.path.join(fpath, "slices_y.nc"), decode_times=False) as dsy:
        rho0 = dsy["density"].isel(time=0, y=0).values.astype(np.float64)
        time_s = float(dsy["time"].values[t])
    A = -pp * w
    R = A - c["u0"] * rho0 * (up * w + c["f"] * vp * (-thp / dthdz))
    return A, R, time_s


def check():
    """Steadiness of the local pattern: correlation and rms ratio of A and R_rot between the plotted
    record and earlier records over the interior below the sponge."""
    d = np.load(NPZ)
    n0, n1 = int(d["n0"]), int(d["n1"])
    zi = d["z_km"] < HSPONGE_KM
    A1, R1, t1 = _fields_at(T_INDEX)
    for t in CHECK_RECORDS:
        A2, R2, t2 = _fields_at(t)
        for name, a, b in (("A", A1, A2), ("R_rot", R1, R2)):
            u, v = a[zi][:, n0:n1].ravel(), b[zi][:, n0:n1].ravel()
            corr = np.corrcoef(u, v)[0, 1]
            print(f"record {t:4d} (t = {t2:.0f} s, {(t1 - t2) / 3600:.1f} h earlier): {name:6s} corr = {corr:.4f}, "
                  f"rms ratio = {np.sqrt(np.mean(v**2)) / np.sqrt(np.mean(u**2)):.4f}, "
                  f"rms(diff)/rms = {np.sqrt(np.mean((u - v)**2)) / np.sqrt(np.mean(u**2)):.4f}")


# ------------------------------------------------------- running mean ---

def running_mean_x(field, x_km, w_km, kind=None):
    """Running mean along x (axis 1). kind='boxcar': uniform window of width w_km. kind='hann':
    Hann-weighted window of TOTAL width 2*w_km, whose equivalent (area/peak) width is w_km (noise-equivalent
    width 4w/3) and whose amplitude response is < 3 % for every wavelength shorter than w_km (a boxcar of
    width W leaks |sinc(W/P)| of a pattern of period P, up to 22 % for P in [0.55, 0.9] W). Odd number of
    columns (a nominal 628 km boxcar is realized as 635 km), edge columns extended (mode='nearest')."""
    from scipy.ndimage import convolve1d, gaussian_filter1d, uniform_filter1d
    kind = kind or RUNMEAN_KIND
    dx = float(x_km[1] - x_km[0])
    if kind == "gauss":
        return gaussian_filter1d(field, sigma=w_km / dx, axis=1, mode="nearest", truncate=4.0)
    if kind == "boxcar":
        n = max(1, int(round(w_km / dx)))
        n += 1 - n % 2
        return uniform_filter1d(field, size=n, axis=1, mode="nearest")
    n = max(3, int(round(2 * w_km / dx)))
    n += 1 - n % 2
    wgt = np.hanning(n + 2)[1:-1]
    wgt /= wgt.sum()
    return convolve1d(field, wgt, axis=1, mode="nearest")


def _runmean_setup(d):
    x = d["x_km"]
    n0, n1 = int(d["n0"]), int(d["n1"])
    lam_f = 2 * np.pi * float(d["u0"]) / float(d["f"]) / 1e3
    w = RUNMEAN_W_KM or lam_f
    F0 = float(abs(np.mean(d["A"][0, n0:n1])))
    return x, n0, n1, lam_f, w, F0


def _split_x(field, x_km, kcut):
    """Sharp FFT split along x (periodic over the full domain; the fields vanish in the absorbers) into the
    k < kcut and k >= kcut parts (kcut in rad/m)."""
    n = field.shape[1]
    k = 2 * np.pi * np.fft.rfftfreq(n, d=float(x_km[1] - x_km[0]) * 1e3)
    F = np.fft.rfft(field.astype(np.float64), axis=1)
    return np.fft.irfft(F * (k < kcut), n=n, axis=1), np.fft.irfft(F * (k >= kcut), n=n, axis=1)


def band_split(d):
    """Trapped (k < f/u_e, 'ee') and propagating (k >= f/u_e, 'pp') contributions to A = -p'w' and to
    R_rot = A - u_e rho_bar (u'w' + f v' eta'), built from the band-filtered fields (products of two same-band
    fields; the cross-band products are the remainder). Returned in units of A0 like the npz fields."""
    kcut = float(d["f"]) / float(d["u0"])
    x = d["x_km"]
    u0, f, A0 = float(d["u0"]), float(d["f"]), float(d["A0"])
    rho0 = d["rho0"].astype(np.float64)
    parts = {}
    for name in ("up", "vp", "w", "pp", "eta"):
        parts[name] = _split_x(d[name], x, kcut)
    out = {}
    for tag, i in (("ee", 0), ("pp", 1)):
        up, vp, w, pp, eta = (parts[n][i] for n in ("up", "vp", "w", "pp", "eta"))
        A = -pp * w
        B = u0 * rho0 * (up * w + f * vp * eta)
        out[f"A_{tag}"] = A / A0
        out[f"R_rot_{tag}"] = (A - B) / A0
        out[f"R_nr_{tag}"] = (A - u0 * rho0 * up * w) / A0
    return out


def stats_runmean():
    """Numbers for the running-mean residual, in units of the net surface vertical energy flux
    F0 = |<p'w'>_{z=0}| (= u_e F_GWD / D_x): region and per-level statistics of the total fields, the band
    split (trapped vs propagating), the extent/decay of the dipole, the raw zonal means, and the wave-band
    (300-800 km) power surviving each window in the wake."""
    d = np.load(NPZ)
    x, n0, n1, lam_f, w, F0 = _runmean_setup(d)
    z = d["z_km"]
    dx = float(x[1] - x[0])
    print(f"window: {RUNMEAN_KIND}, equivalent width {w:.0f} km (lambda_f = 2 pi u_e/f = {lam_f:.0f} km); "
          f"F0 = |<p'w'>_z=0| = {F0:.4f} A0 = {F0 * float(d['A0']):.3e} W m-2; A0 = {float(d['A0']):.3e} W m-2")
    masks = _region_masks(d)
    rm = {q: running_mean_x(d[q], x, w) / F0 for q in ("R_rot", "R_nr", "A")}
    rows = []
    for name, m in masks.items():
        for q in ("R_rot", "R_nr", "A"):
            v = rm[q][m]
            rows.append({"region": name, "field": q, "rms": np.sqrt(np.mean(v**2)), "max|.|": np.max(np.abs(v)),
                         "mean": np.mean(v)})
    st = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    pd.set_option("display.float_format", lambda v: f"{v:.4g}")
    print("\n=== running-mean fields / F0 per region (rms over the FULL region; ratios are window-invariant) ===")
    print(st.pivot(index="region", columns="field", values=["rms", "max|.|", "mean"]).to_string())
    plotted = np.outer(z < HSPONGE_KM, (x >= RM_XPLOT_KM[0]) & (x < x[n1 - 1]))
    print(f"  (rms over the plotted x-window {RM_XPLOT_KM[0]:.0f}..{x[n1 - 1]:.0f} km instead of the full interior: "
          f"R_rot {np.sqrt(np.mean(rm['R_rot'][plotted]**2)):.3f}, R_nr {np.sqrt(np.mean(rm['R_nr'][plotted]**2)):.3f}, "
          f"A {np.sqrt(np.mean(rm['A'][plotted]**2)):.3f})")

    bands = band_split(d)
    rmb = {q: running_mean_x(bands[q], x, w) / F0 for q in bands}
    print("\n=== per level (interior x): ratios of the running-mean fields, band split, raw zonal means (/F0) ===")
    zrows = []
    s_ = slice(n0, n1)
    for zk in (0.05, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 12.0, 15.0, 18.0):
        k = int(np.argmin(np.abs(z - zk)))
        rr, rn, aa = rm["R_rot"][k, s_], rm["R_nr"][k, s_], rm["A"][k, s_]
        rms = lambda v: float(np.sqrt(np.mean(v**2)))
        r = {"z_km": z[k],
             "rms<R_rot>/rms<A>": rms(rr) / rms(aa), "rms<R_nr>/rms<A>": rms(rn) / rms(aa),
             "max|<R_rot>|": float(np.max(np.abs(rr))), "x(max)": float(x[s_][int(np.argmax(np.abs(rr)))]),
             "max|<A>|": float(np.max(np.abs(aa))), "max|<R_nr>|": float(np.max(np.abs(rn))),
             "pp: rms<R_rot>/rms<A>": rms(rmb["R_rot_pp"][k, s_]) / rms(rmb["A_pp"][k, s_]),
             "pp: rms<R_nr>/rms<A>": rms(rmb["R_nr_pp"][k, s_]) / rms(rmb["A_pp"][k, s_]),
             "ee share of rms<R_rot>": rms(rmb["R_rot_ee"][k, s_]) / rms(rr),
             "max|R_rot_ee| unfiltered": float(np.max(np.abs(bands["R_rot_ee"][k, s_]))) / F0,
             "raw <A>": float(np.mean(d["A"][k, s_])) / F0,
             "raw <R_rot>/<A> %": 100 * float(np.mean(d["R_rot"][k, s_]) / np.mean(d["A"][k, s_])),
             "raw <R_nr>/<A> %": 100 * float(np.mean(d["R_nr"][k, s_]) / np.mean(d["A"][k, s_])),
             "pp: raw <R_rot>/<A> %": 100 * float(np.mean(bands["R_rot_pp"][k, s_]) / np.mean(bands["A_pp"][k, s_])),
             }
        zrows.append(r)
    zt = pd.DataFrame(zrows)
    print(zt.to_string(index=False))

    ratio = np.array([np.sqrt(np.mean(rm["R_rot"][k, s_]**2)) / np.sqrt(np.mean(rm["A"][k, s_]**2)) for k in range(len(z))])
    zi = z < HSPONGE_KM
    for thr in (0.5, 0.25, 0.1, 0.05):
        above = np.flatnonzero((ratio >= thr) & zi)
        print(f"  rms<R_rot>/rms<A> stays below {thr:4.2f} above z = {z[above.max() + 1]:.2f} km" if above.size else
              f"  rms<R_rot>/rms<A> < {thr} everywhere")

    rr2 = rm["R_rot"][zi][:, s_]
    X = np.broadcast_to(x[s_], rr2.shape)
    tot = np.sum(np.abs(rr2))
    print("  share of sum|<R_rot>| (z < 20 km) within |x| < nL:",
          ", ".join(f"{n}L: {np.sum(np.abs(rr2[np.abs(X) < n * L_M / 1e3])) / tot:.2f}" for n in (3, 5, 10, 15, 20)))
    prof = np.array([np.max(np.abs(rm["R_rot"][k, s_])) for k in range(len(z))])
    for za, zb in ((0.5, 2.0), (2.0, 4.0), (4.0, 8.0), (8.0, 12.0)):
        ka, kb = (int(np.argmin(np.abs(z - v))) for v in (za, zb))
        print(f"  e-folding height of max|<R_rot>| between {za} and {zb} km: {(z[kb] - z[ka]) / np.log(prof[ka] / prof[kb]):.2f} km")
    k1 = int(np.argmin(np.abs(z - 1.0)))
    print(f"  dipole at 1 km: min {rm['R_rot'][k1, s_].min():.1f} at x = {x[s_][np.argmin(rm['R_rot'][k1, s_])]:.0f} km, "
          f"max {rm['R_rot'][k1, s_].max():.1f} at x = {x[s_][np.argmax(rm['R_rot'][k1, s_])]:.0f} km")

    print("\n=== window sensitivity: wave-band (300-800 km) power in the wake (300 < x < 3600 km) surviving the running mean,")
    print("    as a fraction of the raw wave-band power; rms<R_rot> over the interior / F0; dipole amplitude at 1 km ===")
    wake = (x > 300) & (x < 3600)
    kk = np.fft.rfftfreq(int(wake.sum()), d=dx)
    band = (kk > 1.0 / WAVE_BAND_KM[1]) & (kk < 1.0 / WAVE_BAND_KM[0])
    def _bandpow(sig):
        sg = sig - sig.mean()
        return float(np.sum(np.abs(np.fft.rfft(sg * np.hanning(sg.size))) ** 2 * band))
    ks = [int(np.argmin(np.abs(z - zk))) for zk in (2.0, 6.0, 12.0)]
    raw_p = [_bandpow(d["R_rot"][k, wake] / F0) for k in ks]
    inter = list(masks.values())[0]
    print(f"  raw (per column): rms interior {np.sqrt(np.mean((d['R_rot'][inter] / F0)**2)):.3f}, "
          f"dipole 1 km {np.max(np.abs(d['R_rot'][k1, s_])) / F0:.1f}")
    srows = []
    for kind in ("boxcar", "hann"):
        for fac in RUNMEAN_W_FACTORS:
            r_ = running_mean_x(d["R_rot"], x, fac * lam_f, kind=kind) / F0
            row = {"kind": kind, "W/lambda_f": fac, "W_km": fac * lam_f, "rms interior": np.sqrt(np.mean(r_[inter]**2)),
                   "dipole 1 km": np.max(np.abs(r_[k1, s_]))}
            for (zk, k), p0 in zip(zip((2.0, 6.0, 12.0), ks), raw_p):
                row[f"band power fraction {zk:.0f} km"] = _bandpow(r_[k, wake]) / p0
            srows.append(row)
            print(f"  {kind:6s} W = {fac:4.2f} lambda_f = {fac * lam_f:5.0f} km: rms int {row['rms interior']:6.3f}, "
                  f"dipole {row['dipole 1 km']:5.1f} | surviving wave-band power 2/6/12 km: "
                  + " / ".join(f"{row[f'band power fraction {zk:.0f} km']:.4f}" for zk in (2.0, 6.0, 12.0)))
    st.to_csv(STATS_RM_CSV, index=False)
    zt.to_csv(STATS_RM_CSV.with_name(STATS_RM_CSV.stem + "_levels.csv"), index=False)
    pd.DataFrame(srows).to_csv(STATS_RM_CSV.with_name(STATS_RM_CSV.stem + "_window.csv"), index=False)
    print(f"wrote {STATS_RM_CSV} (+ _levels, _window)")


def _decorate_rm(ax, x, x_edges):
    ax.axvspan(x[0], x_edges[0], color="white", alpha=0.5, lw=0, zorder=2)
    ax.axvspan(x_edges[1], x[-1], color="white", alpha=0.5, lw=0, zorder=2)
    ax.axhspan(HSPONGE_KM, ZTOP_KM, color="white", alpha=0.5, lw=0, zorder=2)
    for xe in x_edges:
        ax.axvline(xe, color="grey", ls="--", lw=0.8, zorder=3)
    ax.axhline(HSPONGE_KM, color="grey", ls="--", lw=0.8, zorder=3)
    ax.axvline(0.0, color="black", ls=(0, (1, 2)), lw=0.7, zorder=3)
    ax.plot(0.0, 0.0, marker="^", color="black", ms=7, clip_on=False, zorder=4)
    ax.text(2200.0, HSPONGE_KM + 0.3, "sponge", color="grey", fontsize=8, va="bottom", zorder=5)
    ax.text(x_edges[1] - 40, 0.4, "absorber", color="grey", fontsize=8, ha="right", va="bottom", rotation=90, zorder=5)
    ax.set_ylim(0, RM_ZTOP_KM)
    ax.set_xlim(RM_XPLOT_KM)
    ax.xaxis.set_major_locator(MultipleLocator(1000))
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())


def plot_runmean(fig_path=None, w_km=None, symlog=True):
    from matplotlib.colors import SymLogNorm
    from scipy.ndimage import gaussian_filter1d
    fig_path = fig_path or FIG_RM
    d = np.load(NPZ)
    x, n0, n1, lam_f, w, F0 = _runmean_setup(d)
    w = w_km or w
    z = d["z_km"]
    x_edges = d["x_edges_km"]
    rr = running_mean_x(d["R_rot"], x, w) / F0
    rn = running_mean_x(d["R_nr"], x, w) / F0
    aa = running_mean_x(d["A"], x, w) / F0
    inter = np.outer(z < HSPONGE_KM, (np.arange(x.size) >= n0) & (np.arange(x.size) < n1))
    vmax = RM_VMAX or float(max(np.abs(rr[inter]).max(), np.abs(rn[inter]).max()))
    clipped = max(np.abs(rr[inter]).max(), np.abs(rn[inter]).max()) > vmax
    cmap = cmaps.get_vik_white_cmap()
    if symlog:
        norm = SymLogNorm(linthresh=RM_SYMLOG_LINTHRESH, linscale=0.8, vmin=-vmax, vmax=vmax, base=10)
        mesh_kw = {"norm": norm}
    else:
        v = RM_CLIM or float(np.percentile(np.abs(rn[inter]), RM_CLIM_PCTL))
        mesh_kw = {"vmin": -v, "vmax": v}
    aa_c = np.where(z[:, None] < HSPONGE_KM, aa, np.nan)
    aa_c = gaussian_filter1d(np.nan_to_num(aa_c), 3, axis=0)
    aa_c[z >= HSPONGE_KM, :] = np.nan

    ncol = 2 if RM_SHOW_RATIO_PANEL else 1
    fig = plt.figure(figsize=(8.0 if RM_SHOW_RATIO_PANEL else 6.5, 5.6), layout="constrained")
    gs = fig.add_gridspec(3, ncol, height_ratios=[1, 1, 0.06], width_ratios=[1, 0.26][:ncol], hspace=0.05, wspace=0.04)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[1, 0], sharex=ax_a, sharey=ax_a)
    cax = fig.add_subplot(gs[2, 0])
    meshes = []
    for ax, fld, letter, text in ((ax_a, rr, "a", r"$\langle R_\mathrm{rot}\rangle_{\lambda_f} = \langle {-}p'w' - u_\mathrm{e}\bar{\rho}\,(u'w' + f v'\eta')\rangle_{\lambda_f}$"),
                                  (ax_b, rn, "b", r"$\langle R_\mathrm{nr}\rangle_{\lambda_f} = \langle {-}p'w' - u_\mathrm{e}\bar{\rho}\,u'w'\rangle_{\lambda_f}$")):
        meshes.append(ax.pcolormesh(x, z, fld, cmap=cmap, shading="nearest", rasterized=True, **mesh_kw))
        lws = [0.9 if abs(l) >= 8 else 0.45 for l in A_CONTOURS]
        ax.contour(x, z, aa_c, levels=A_CONTOURS, colors="black", linewidths=lws,
                   linestyles=["dashed" if l < 0 else "solid" for l in A_CONTOURS])
        _decorate_rm(ax, x, x_edges)
        _panel_label(ax, letter, text)
        ax.set_ylabel(r"altitude z / km")
    ax_a.tick_params(labelbottom=False)
    ax_b.set_xlabel(r"x / km")
    ax_b.annotate(rf"$L$ = 100 km, $fL/u_\mathrm{{e}}$ = 1, $t$ = {float(d['time_s']) / 86400:.0f} d", xy=(1, 0),
                  xycoords="axes fraction", xytext=(-3 * PANEL_LABEL_PAD_PT, PANEL_LABEL_PAD_PT), textcoords="offset points",
                  ha="right", va="bottom", bbox=ROUND, zorder=6)

    cb = fig.colorbar(meshes[0], cax=cax, orientation="horizontal", extend="both" if clipped else "neither")
    if symlog:
        ticks = [-100, -30, -10, -3, -1, 0, 1, 3, 10, 30, 100]
        ticks = [t for t in ticks if abs(t) <= vmax]
        cb.set_ticks(ticks)
        cb.set_ticklabels([f"${t:g}$" for t in ticks])
        scale_txt = rf"; symmetric-log colour scale, linear for $|R| < {RM_SYMLOG_LINTHRESH:g}\,F_0$"
    else:
        scale_txt = ""
    if RUNMEAN_KIND == "hann":
        wlab = (rf"Hann running mean over $2\lambda_f = 4\pi u_\mathrm{{e}}/f$ = {2 * w:.0f} km (equivalent width $\lambda_f$ = {w:.0f} km)"
                if abs(w - lam_f) < 1 else rf"Hann running mean over {2 * w:.0f} km (equivalent width {w:.0f} km)")
    else:
        wlab = (rf"boxcar running mean over $\lambda_f = 2\pi u_\mathrm{{e}}/f$ = {w:.0f} km" if abs(w - lam_f) < 1
                else rf"boxcar running mean over {w:.0f} km = {w / lam_f:.2f} $\lambda_f$")
    cb.set_label(rf"EP residual, {wlab}, / $F_0$" + "\n"
                 rf"$F_0 = |\langle p'w'\rangle_x|_{{z=0}} = u_\mathrm{{e}} F_\mathrm{{GWD}}/D_x$ = "
                 + f"{F0 * float(d['A0']) * 1e6:.1f}" + r"$\,\mu$W$\,$m$^{-2}$" + scale_txt + "\n"
                 r"contours: $\langle {-}p'w'\rangle_{\lambda_f}$ = $\pm 2$ (thin), $\pm 8$ (thick) $F_0$, negative dashed",
                 fontsize=9)

    if RM_SHOW_RATIO_PANEL:
        ax_c = fig.add_subplot(gs[:2, 1], sharey=ax_a)
        bands = band_split(d)
        s_ = slice(n0, n1)
        rms = lambda v: np.sqrt(np.mean(v**2, axis=1))
        rm_pp_R = running_mean_x(bands["R_rot_pp"], x, w)
        rm_pp_A = running_mean_x(bands["A_pp"], x, w)
        prof_rot = rms(rr[:, s_]) / rms(aa[:, s_])
        prof_nr = rms(rn[:, s_]) / rms(aa[:, s_])
        prof_pp = rms(rm_pp_R[:, s_]) / rms(rm_pp_A[:, s_])
        cols = plt.get_cmap("cmc.batlow")([0.15, 0.55, 0.85]) if "cmc.batlow" in plt.colormaps() else ["k", "grey", "C0"]
        ax_c.plot(prof_rot, z, color=cols[0], lw=1.3, label=r"$R_\mathrm{rot}$, total")
        ax_c.plot(prof_nr, z, color=cols[0], lw=1.0, ls="dashed", label=r"$R_\mathrm{nr}$, total")
        ax_c.plot(prof_pp, z, color=cols[2], lw=1.3, label=r"$R_\mathrm{rot}$, $k > f/u_\mathrm{e}$")
        ax_c.axvline(1.0, color="lightgrey", lw=1, zorder=0)
        ax_c.axhline(HSPONGE_KM, color="grey", ls="--", lw=0.8, zorder=3)
        ax_c.axhspan(HSPONGE_KM, ZTOP_KM, color="white", alpha=0.5, lw=0, zorder=2)
        ax_c.set_xscale("log")
        ax_c.set_xlim(3e-3, 3.0)
        ax_c.set_xticks([0.01, 0.1, 1])
        ax_c.set_xticklabels(["0.01", "0.1", "1"])
        ax_c.set_xlabel(r"rms$\,\langle R\rangle_{\lambda_f}$ / rms$\,\langle {-}p'w'\rangle_{\lambda_f}$ / -")
        ax_c.tick_params(labelleft=False, right=True, labelright=True)
        ax_c.yaxis.set_minor_locator(AutoMinorLocator())
        ax_c.grid(visible=True, which="major")
        ax_c.legend(loc="upper left", fontsize=7.5, framealpha=1, handlelength=1.6, borderpad=0.4)
        _panel_label(ax_c, "c")

    fig.savefig(fig_path, facecolor="w", edgecolor="w", format="png", dpi=300)
    fig.savefig(Path(fig_path).with_suffix(".pdf"), facecolor="w", edgecolor="w")
    plt.close(fig)
    print(f"wrote {fig_path} (+ .pdf)  ({RUNMEAN_KIND} window {w:.0f} km, symlog={symlog}, vmax {vmax:.3g} F0, "
          f"max|<R>| = {max(np.abs(rr[inter]).max(), np.abs(rn[inter]).max()):.1f} F0, clipped={clipped})")


# --------------------------------------------------------- six panels ---

def _six_fields(L_km, norm, average=True):
    """Wavelength-averaged residuals of one run for the six-panel figure, rebuilt from the raw fields with
    p' re-referenced per level to its mean over the upstream absorber (removes the single-precision offset of
    the stored reference pressure), averaged in x with a Gaussian window of sigma = SIX_SIGMA_FACTOR x
    SIX_LAMBDA_W_KM[L] (no side lobes: the per-column wave pattern is suppressed to < 0.1 %) and in z with a
    Gaussian of sigma = SIX_SIGMA_Z_KM (SIX_KIND='gauss'; 'hann' = the plain Hann window SIX_W_KM[L], no z
    smoothing). Units uW m-2 times SIX_SCALE[L] (norm='abs') or units of the run's own F0 (norm='F0')."""
    from scipy.ndimage import gaussian_filter1d
    d = np.load(npz_for(L_km))
    x, z = d["x_km"], d["z_km"]
    n0, n1 = int(d["n0"]), int(d["n1"])
    A0 = float(d["A0"])
    u0, f = float(d["u0"]), float(d["f"])
    rho0 = d["rho0"].astype(np.float64)
    up, vp, w_, pp, eta = (d[k].astype(np.float64) for k in ("up", "vp", "w", "pp", "eta"))
    upstream = x < d["x_edges_km"][0]
    pp = pp - pp[:, upstream].mean(axis=1)[:, None]
    A = -pp * w_
    B_nr = u0 * rho0 * up * w_
    B_rot = B_nr + u0 * rho0 * f * vp * eta
    F0 = float(abs(np.mean(A[0, n0:n1])))
    if not average:
        w = 0.0
        sm = lambda a: a
    elif SIX_KIND == "gauss":
        w = SIX_SIGMA_FACTOR * SIX_LAMBDA_W_KM[L_km]
        sm = lambda a: gaussian_filter1d(running_mean_x(a, x, w, kind="gauss"), sigma=SIX_SIGMA_Z_KM / float(z[1] - z[0]),
                                         axis=0, mode="nearest") if SIX_SIGMA_Z_KM > 0 else running_mean_x(a, x, w, kind="gauss")
    else:
        w = SIX_W_KM[L_km]
        sm = lambda a: running_mean_x(a, x, w, kind="hann")
    A_sm = sm(A)
    Fpeak = float(np.max(np.abs(A_sm[0, n0:n1])))
    fac = {"abs": 1e6 * SIX_SCALE[L_km], "F0": 100.0 / F0, "peak": 100.0 / Fpeak}[norm]
    out = {"R_rot": sm(A - B_rot) * fac, "R_nr": sm(A - B_nr) * fac, "A": A_sm * fac}
    out.update(x=x, z=z, n0=n0, n1=n1, A0=A0, F0=F0, Fpeak=Fpeak, w=w, L=float(d["L_m"]) / 1e3, x_edges=d["x_edges_km"],
               widthx=float(d["widthx_km"]), raw=d, R_rot_col=(A - B_rot) * fac, A_col=A * fac)
    return out


def _six_xlim(L, x):
    """Plotted x range of one six-panel column: SIX_XLIM_L in units of L, or the whole section when it is None."""
    return (SIX_XLIM_L[0] * L, SIX_XLIM_L[1] * L) if SIX_XLIM_L else (float(x[0]), float(x[-1]))


def plot_six(norm="abs", fig_path=None, average=True):
    from matplotlib.colors import BoundaryNorm
    tag = {"abs": "", "F0": "_F0", "peak": "_pct"}[norm] + ("" if average else "_col")
    fig_path = fig_path or (OUTDIR / f"ep_residual_xz_6panel{tag}.png")
    lb, rb = (r"\langle ", r"\rangle") if average else ("", "")
    levels = np.array(SIX_LEVELS[norm], dtype=float)
    cmap = cmaps.get_wave_cmap()
    bnorm = BoundaryNorm(boundaries=levels, ncolors=cmap.N, clip=True)
    fig, axes = plt.subplots(3, 3, figsize=(12, 7), gridspec_kw={"hspace": 0.02, "wspace": 0.02, "height_ratios": [10, 10, 1]})
    contf = None
    for i, L in enumerate(SIX_L_KM):
        F = _six_fields(L, norm, average)
        x, z = F["x"], F["z"]
        print(f"  L = {L} km: F0 = {F['F0'] * 1e6:.2f}, peak surface flux = {F['Fpeak'] * 1e6:.1f} uW m-2 "
              f"(ratio {F['Fpeak'] / F['F0']:.1f}); max|R_rot| = {np.max(np.abs(F['R_rot'][z < HSPONGE_KM])):.3g}, "
              f"max|R_nr| = {np.max(np.abs(F['R_nr'][z < HSPONGE_KM])):.3g} (plot units)")
        xlim = _six_xlim(L, x)
        for row, q in enumerate(("R_rot", "R_nr")):
            ax = axes[row, i]
            contf = ax.contourf(x, z, F[q], levels=levels, cmap=cmap, norm=bnorm, extend="both")
            ax.plot(x, 100.0 * 0.010 * L**2 / (x**2 + L**2), lw=2, color="black")
            ax.axvspan(x[0], F["x_edges"][0], alpha=0.3, color="grey", lw=0)
            ax.axvspan(F["x_edges"][1], x[-1], alpha=0.3, color="grey", lw=0)
            ax.fill_between(F["x_edges"], [SIX_ZTOP_KM] * 2, [HSPONGE_KM] * 2, facecolor="grey", alpha=0.3, lw=0)
            ax.set_xlim(xlim)
            ax.set_ylim(0, SIX_ZTOP_KM)
            ax.grid()
            ax.xaxis.set_minor_locator(AutoMinorLocator())
            ax.yaxis.set_minor_locator(AutoMinorLocator())
            if row == 0:
                ax.xaxis.set_label_position("top")
                ax.set_xlabel("streamwise x / km")
                ax.tick_params(which="both", labeltop=True, labelbottom=False)
                ax.text(SIX_LABEL_INSET, 1 - SIX_LABEL_VINSET, rf"L = {L}$\,$km", transform=ax.transAxes,
                        ha="left", va="top", bbox=ROUND, zorder=6)
            else:
                ax.tick_params(which="both", labelbottom=False)
            if i == 0:
                ax.set_ylabel("altitude z / km")
                ax.text(SIX_LABEL_INSET, SIX_LABEL_VINSET,
                        (rf"${lb}{{-}}u_\mathrm{{e}}\bar{{\rho}}\,(u'w' + f v'\eta') - p'w'{rb}$" + "\n"
                         rf"$= {lb}{{-}}u_\mathrm{{e}} MF_\mathrm{{x,ang}} - EF_z{rb}$") if row == 0
                        else (rf"${lb}{{-}}u_\mathrm{{e}}\bar{{\rho}}\,u'w' - p'w'{rb}$" + "\n"
                              rf"$= {lb}{{-}}u_\mathrm{{e}} MF_\mathrm{{x}} - EF_z{rb}$"),
                        transform=ax.transAxes, ha="left", va="bottom", bbox=ROUND, zorder=6, linespacing=1.4)
            else:
                ax.tick_params(which="both", labelleft=False)
        axes[-1, i].axis("off")
    for k, ax in enumerate(axes[:2].flatten()):
        ax.text(1 - SIX_LABEL_INSET, 1 - SIX_LABEL_VINSET, "abcdef"[k], transform=ax.transAxes, ha="right", va="top",
                weight="bold", bbox=CIRCLE, zorder=6)
    core = rf"${lb}-\mathbf{{MF}} \cdot \mathbf{{u_e}} - EF_z{rb}$"
    label = {"abs": core + r" / $\mu$W$\,$m$^{-2}$",
             "F0": core + r" $EF_\mathrm{z,surf}^{-1}$ / $\%$",
             "peak": core + rf" $\left(\max_x {lb}EF_z{rb}|_{{z=0}}\right)^{{-1}}$ / $\%$"}[norm]
    cbar = fig.colorbar(contf, ax=axes[-1, :], location="bottom", fraction=1, shrink=SIX_CBAR_SHRINK, aspect=45,
                        ticks=SIX_TICKS[norm], label=label, pad=0, extend="both", anchor=(0.5, 0.0))
    cbar.ax.set_xticklabels(SIX_TICKLABELS[norm] or [f"${t:g}$" for t in SIX_TICKS[norm]])
    cbar.ax.tick_params(length=4, pad=4)
    fig.savefig(fig_path, facecolor="w", edgecolor="w", format="png", dpi=300, bbox_inches="tight")
    fig.savefig(Path(fig_path).with_suffix(".pdf"), facecolor="w", edgecolor="w", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {fig_path} (+ .pdf)  norm={norm}")


def stats_six():
    """Per-run numbers for the six-panel figure (windows SIX_W_KM): F0, running-mean residual amplitudes in uW m-2
    and in F0, rms residual / rms flux per level, raw zonal means, and the dominant wavelength of w."""
    rows = []
    for L in SIX_L_KM:
        F = _six_fields(L, "abs")
        d = F["raw"]
        x, z, n0, n1 = F["x"], F["z"], F["n0"], F["n1"]
        s_ = slice(n0, n1)
        zi = z < HSPONGE_KM
        xlo, xhi = _six_xlim(L, x)
        win = np.outer(zi, (x >= xlo) & (x <= xhi))
        quiet = np.outer(zi, (x < -25 * L) & (x > F["x_edges"][0] + 2 * L))
        print(f"\n=== L = {L} km: F0 = {F['F0'] * 1e6:.2f} uW m-2, A0 = {F['A0'] * 1e6:.1f} uW m-2, window ({SIX_KIND}) {F['w']:.1f} km, "
              f"noise floor (rms <R_rot> in the quiet upstream region) = {np.sqrt(np.mean(F['R_rot'][quiet]**2)):.2f} uW m-2, "
              f"interior |x| < {x[n1 - 1]:.1f} km; max|<R_rot>| / max|<R_nr>| / max|<A>| in the plotted window = "
              f"{np.max(np.abs(F['R_rot'][win])):.1f} / {np.max(np.abs(F['R_nr'][win])):.1f} / {np.max(np.abs(F['A'][win])):.1f} uW m-2; "
              f"p99 |<R_rot>| = {np.percentile(np.abs(F['R_rot'][win]), 99):.1f}")
        for zk in (0.5, 1.0, 2.0, 4.0, 6.0, 12.0, 18.0):
            k = int(np.argmin(np.abs(z - zk)))
            rms = lambda v: float(np.sqrt(np.mean(v**2)))
            r = {"L_km": L, "z_km": z[k], "window_km": F["w"], "F0_uW": F["F0"] * 1e6,
                 "rms R_rot(col)/rms A(col)": rms(F["R_rot_col"][k, s_]) / rms(F["A_col"][k, s_]),
                 "lambda_w_km": _peak_wavelength_km(d["w_field"][k, s_].astype(float), float(d["dx_km"])),
                 "rms<R_rot>/rms<A>": rms(F["R_rot"][k, s_]) / rms(F["A"][k, s_]),
                 "rms<R_nr>/rms<A>": rms(F["R_nr"][k, s_]) / rms(F["A"][k, s_]),
                 "max|<R_rot>| uW": float(np.max(np.abs(F["R_rot"][k, s_]))),
                 "max|<R_nr>| uW": float(np.max(np.abs(F["R_nr"][k, s_]))),
                 "max|<A>| uW": float(np.max(np.abs(F["A"][k, s_]))),
                 "max|<R_rot>|/F0": float(np.max(np.abs(F["R_rot"][k, s_]))) / (F["F0"] * 1e6),
                 "raw <R_rot>/<A> %": 100 * float(np.mean(d["R_rot"][k, s_]) / np.mean(d["A"][k, s_])),
                 "raw <R_nr>/<A> %": 100 * float(np.mean(d["R_nr"][k, s_]) / np.mean(d["A"][k, s_]))}
            rows.append(r)
    st = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    pd.set_option("display.float_format", lambda v: f"{v:.4g}")
    print(st.to_string(index=False))
    out = OUTDIR / "ep_residual_xz_6panel_stats.csv"
    st.to_csv(out, index=False)
    print(f"wrote {out}")


# ------------------------------------------------ running-mean window closure (Addendum 3) ---

WINDOW_L = (0.5, 1, 2, 4, 8, 12, 16, 24, 32, 48)
WINDOW_Z_KM = (2.0, 6.0, 12.0)
WINDOW_FIG_Z_KM = 6.0
FIG_WINDOW = OUTDIR / "ep_residual_runningmean_MW_100km.png"
WINDOW_CSV = OUTDIR / "ep_residual_runningmean_closure.csv"


def _fields_raw(L_km):
    """Per-column A = -p'w', B_rot, B_nr [W m-2] with p' re-referenced per level to the upstream absorber."""
    d = np.load(npz_for(L_km))
    x, z = d["x_km"], d["z_km"]
    u0, f = float(d["u0"]), float(d["f"])
    rho0 = d["rho0"].astype(np.float64)
    up, vp, w_, pp, eta = (d[k].astype(np.float64) for k in ("up", "vp", "w", "pp", "eta"))
    pp = pp - pp[:, x < d["x_edges_km"][0]].mean(axis=1)[:, None]
    A = -pp * w_
    B_nr = u0 * rho0 * up * w_
    B_rot = B_nr + u0 * rho0 * f * vp * eta
    return {"x": x, "z": z, "n0": int(d["n0"]), "n1": int(d["n1"]), "A": A, "B_rot": B_rot, "B_nr": B_nr,
            "L": _L_km(d), "lam_f": 2 * np.pi * u0 / f / 1e3}


def _closure_table(L_list, kind):
    """Running means of width W (boxcar) or equivalent width W (Gaussian, sigma = W/sqrt(2 pi), no side lobes) over
    the columns whose window (boxcar: +-W/2; Gaussian: +-2 sigma) lies fully inside the interior."""
    from scipy.ndimage import gaussian_filter1d, uniform_filter1d
    rows, curves = [], {}
    for L in L_list:
        F = _fields_raw(L)
        x, z, n0, n1 = F["x"], F["z"], F["n0"], F["n1"]
        dx = float(x[1] - x[0])
        for W in WINDOW_L:
            n = max(1, int(round(W * L / dx)))
            n += 1 - n % 2
            if kind == "boxcar":
                half = n // 2
                sm = lambda a: uniform_filter1d(a, n, mode="nearest")
            else:
                sig = W * L / dx / np.sqrt(2 * np.pi)
                half = int(round(2 * sig))
                sm = lambda a: gaussian_filter1d(a, sig, mode="nearest", truncate=4.0)
            valid = slice(n0 + half, n1 - half)
            if n1 - half <= n0 + half:
                continue
            for zk in WINDOW_Z_KM:
                k = int(np.argmin(np.abs(z - zk)))
                bar = {q: sm(F[q][k])[valid] for q in ("A", "B_rot", "B_nr")}
                Rrot, Rnr = bar["A"] - bar["B_rot"], bar["A"] - bar["B_nr"]
                amax, arms = np.max(np.abs(bar["A"])), np.sqrt(np.mean(bar["A"]**2))
                rows.append({"kind": kind, "L_km": L, "W/L": W, "W_km": W * L, "W/lambda_f": W * L / F["lam_f"], "z_km": float(z[k]),
                             "n_cols": int(n1 - n0 - 2 * half),
                             "max|R_rot|/max|A|": np.max(np.abs(Rrot)) / amax, "rms R_rot/rms A": np.sqrt(np.mean(Rrot**2)) / arms,
                             "max|R_nr|/max|A|": np.max(np.abs(Rnr)) / amax, "rms R_nr/rms A": np.sqrt(np.mean(Rnr**2)) / arms,
                             "max|A_bar| uW": amax * 1e6})
                if L == L_list[0] and abs(zk - WINDOW_FIG_Z_KM) < 0.1:
                    curves[W] = (x[valid], Rrot / amax, Rnr / amax)
    return pd.DataFrame(rows), curves


def window_closure(L_list=(100, 10)):
    """Closure of both EP forms as a function of the running-mean width W: Gaussian window (main, no side lobes)
    and boxcar (leakage reference). Table + figure."""
    tab, curves = _closure_table(L_list, "gauss")
    tab_box, _ = _closure_table(L_list, "boxcar")
    pd.set_option("display.width", 250)
    pd.set_option("display.float_format", lambda v: f"{v:.4g}")
    print("=== GAUSSIAN window (equivalent width W) ===")
    print(tab.to_string(index=False))
    print("\n=== BOXCAR window (width W) — leakage reference ===")
    print(tab_box.to_string(index=False))
    print("\nsmallest W (in L) with max|R|/max|A| below the threshold (Gaussian; per L, z, form):")
    for L in L_list:
        for zk in WINDOW_Z_KM:
            t = tab[(tab["L_km"] == L) & (np.abs(tab["z_km"] - zk) < 0.1)]
            for form in ("rot", "nr"):
                col = f"max|R_{form}|/max|A|"
                res = []
                for thr in (0.05, 0.01):
                    ok = t[t[col] < thr]
                    res.append(f"{ok['W/L'].iloc[0]:g} L" if len(ok) else "never (up to 48 L)")
                print(f"  L = {L:3d} km, z = {zk:4.1f} km, {form:3s}: < 5 % at W >= {res[0]:>18s}, < 1 % at W >= {res[1]:>18s}"
                      f"   [ratio at 48 L: {t[col].iloc[-1]:.4f}]")
    pd.concat([tab, tab_box]).to_csv(WINDOW_CSV, index=False)
    print(f"wrote {WINDOW_CSV}")

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained", gridspec_kw={"width_ratios": [1.5, 1]})
    cols = plt.get_cmap("cmc.batlow")(np.linspace(0.05, 0.92, len(WINDOW_L))) if "cmc.batlow" in plt.colormaps() \
        else plt.get_cmap("viridis")(np.linspace(0, 0.95, len(WINDOW_L)))
    L0 = L_list[0]
    for (W, (xv, rr, rn)), col in zip(curves.items(), cols):
        ax_a.plot(xv / L0, rr, color=col, lw=1.2, label=f"{W:g}")
    ax_a.axhline(0, color="lightgrey", lw=1, zorder=0)
    ax_a.axvline(0, color="black", ls=(0, (1, 2)), lw=0.7)
    ax_a.set_xlim(-41, 41)
    ax_a.set_xlabel(r"$x / L$")
    ax_a.set_ylabel(r"$\bar{R}_{W}\,/\,\max_x|\bar{A}_{W}|$ / -")
    ax_a.grid(visible=True)
    ax_a.xaxis.set_minor_locator(AutoMinorLocator())
    ax_a.yaxis.set_minor_locator(AutoMinorLocator())
    ax_a.legend(title=r"$W/L$", ncol=2, fontsize=8, title_fontsize=9, framealpha=1, loc="upper right")
    ax_a.text(0.02, 0.95, rf"L = {L0} km, z = {WINDOW_FIG_Z_KM:.0f} km, $-u_\mathrm{{e}} MF_\mathrm{{x,ang}} - EF_z$, Gaussian window",
              transform=ax_a.transAxes, ha="left", va="top", bbox=ROUND)
    _panel_label(ax_a, "a")
    styles = {L_list[0]: "-", L_list[1]: "--"} if len(L_list) > 1 else {L_list[0]: "-"}
    fcol = {"rot": "#1f4e79", "nr": "#c0504d"}
    for L in L_list:
        t = tab[(tab["L_km"] == L) & (np.abs(tab["z_km"] - WINDOW_FIG_Z_KM) < 0.1)]
        for form in ("rot", "nr"):
            lab = (r"$MF_\mathrm{x,ang}$" if form == "rot" else r"$MF_\mathrm{x}$") + f", L = {L} km"
            ax_b.plot(t["W/L"], t[f"max|R_{form}|/max|A|"], styles[L], color=fcol[form], marker="o", ms=3.5, lw=1.2, label=lab)
    for L in L_list:
        t = tab_box[(tab_box["L_km"] == L) & (np.abs(tab_box["z_km"] - WINDOW_FIG_Z_KM) < 0.1)]
        ax_b.plot(t["W/L"], t["max|R_rot|/max|A|"], styles[L], color="grey", lw=0.8, marker="x", ms=3,
                  label=(r"$MF_\mathrm{x,ang}$, boxcar" + f", L = {L} km"))
    for thr in (0.05, 0.01):
        ax_b.axhline(thr, color="grey", lw=0.8, ls=":")
    ax_b.set_xscale("log")
    ax_b.set_yscale("log")
    ax_b.set_xlabel(r"window width $W / L$")
    ax_b.set_ylabel(r"$\max_x|\bar{R}_{W}|\,/\,\max_x|\bar{A}_{W}|$ / -")
    ax_b.grid(visible=True, which="both", alpha=0.5)
    ax_b.legend(fontsize=7, framealpha=1, loc="lower left", ncol=1)
    ax_b.text(0.02, 0.95, rf"z = {WINDOW_FIG_Z_KM:.0f} km", transform=ax_b.transAxes, ha="left", va="top", bbox=ROUND)
    _panel_label(ax_b, "b")
    fig.savefig(FIG_WINDOW, facecolor="w", edgecolor="w", dpi=300)
    fig.savefig(Path(FIG_WINDOW).with_suffix(".pdf"), facecolor="w", edgecolor="w")
    plt.close(fig)
    print(f"wrote {FIG_WINDOW} (+ .pdf)")
    return tab


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ("plot" if NPZ.exists() else "all")
    if mode in ("process", "all"):
        process()
    if mode == "stats":
        stats()
    if mode == "check":
        check()
    if mode in ("runmean", "all"):
        stats_runmean()
        plot_runmean()
    if mode == "window":
        window_closure()
    if mode == "six":
        for L in SIX_L_KM:
            if not npz_for(L).exists():
                process(L)
        stats_six()
        plot_six("abs")
        plot_six("F0")
    if mode in ("plot", "all"):
        plot()
