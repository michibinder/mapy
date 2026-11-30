"""Surface-GWD sensitivity figure — script version of surface_gwd_sensitivity.ipynb.

Two-stage pipeline so plotting iterations do not re-read the raw runs:

    process : read all runs, compute the per-run drag diagnostics -> DRAGS_CSV;
              evaluate the analytic linear-theory curves            -> ANALYTIC_CSV
    plot    : read the two CSVs, draw the 4-panel figure            -> FIG (fast)
    all     : both

    /home/b/b309199/venvs/post-venv/bin/python surface_gwd_sensitivity.py [process|plot|all]
    (default: plot if the CSVs exist, else all)

Drag diagnostics per run (as in the notebook), from the y = 0 xz slice at the surface,
x-sponges excluded, normalized by D0 = rho0 * N * u_e * h0^2:
    drag          GWD  = int p' dh/dx dx
    drag_vertmom  MF_x = -rho0 int u'w' dx
    drag_f        rotational correction = -f rho0 int v' h dx
    drag_angmom   MF_x,ang = drag_vertmom + drag_f
    drag_comp     compressible correction = -f int rho' v' h dx (stored, not plotted)

NEW for the circular-mountain runs (revision R2-GC2): the same three diagnostics as
proper AREA integrals over the surface plane (slices_z.nc, z = 0 = lowest model level
= the terrain-following surface), x- AND y-sponges excluded, normalized by D0 * L —
the dimensionally consistent counterpart of the linear 3D drag:
    drag2d          = int int p' dh/dx dx dy / (D0 L)
    drag2d_vertmom  = -rho0 int int u'w' dx dy / (D0 L)
    drag2d_f        = -f rho0 int int v' h dx dy / (D0 L)
    drag2d_angmom   = drag2d_vertmom + drag2d_f
The previous circle diagnostic (y = 0 row only) is a drag per unit length through the
centerline and has no linear-theory counterpart in panel d; the 2D integral does.

Analytic curves: Blumen (1965) rotating + nonhydrostatic 2D ridge (as before), MJ92
bell-mountain rotating-hydrostatic drag pi/4 (1+2b) exp(-2b) with b = f L / u_e, and
NEW the same theory evaluated for the mountain the model actually uses — the radially
symmetric Witch of Agnesi h = h0 / (1 + (r/L)^2), whose 2D Fourier transform is
2 pi h0 L^2 K0(kappa L):
    D*(b) = pi * int_b^inf (s^2 - b^2) K0(s)^2 ds,     D*(0) = pi^3 / 32 ~ 0.969.
Plugging the MJ92 bell spectrum exp(-2s) into the same integral reproduces their
closed form exactly (validated at runtime), so the two curves differ only by the
mountain shape. Note D*(0) is 23 % ABOVE pi/4: the implemented Agnesi circle should
produce MORE normalized drag than the MJ92 bell, not less.
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy import integrate
from scipy.integrate import quad
from scipy.special import k0, k1

import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerTuple
from matplotlib.ticker import AutoMinorLocator, FuncFormatter

SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR))
import plt_helper

plt.style.use(str(SRC_DIR / "latex_default.mplstyle"))

FOLDER = "/work/bd0620/b309199/linear-mws"
TSTAMP = -2
ABS_FACTOR = 1

LKEYS = ["000km", "001km", "002km", "003km", "005km", "010km",
         "025km", "050km", "075km", "100km", "125km", "150km"]
FLAVORS = {
    "pmap_ld": [f"pmap_ld_MW_{k}" for k in LKEYS],
    "pmap_amp100": [f"pmap_amp100_MW_{k}" for k in LKEYS],
    "pmap_circle": [f"pmap_circle_MW_{k}" for k in LKEYS],
    "pmap_bcy1": [f"pmap_bcy1_MW_{k}" for k in LKEYS],
    "pmap_dy": ["pmap_ld_MW_000km", "pmap_ld_MW_001km"]
               + [f"pmap_dy_MW_{k}" for k in LKEYS[2:]],
    "pmap_circle_ny129": ["pmap_circle_ny129_MW_010km", "pmap_circle_ny129_MW_025km"],
    "pmap_bell_ny129": ["pmap_bell_ny129_MW_010km"],
    # L = 100/125 km were re-run with 6912 steps (2x); at 3456 steps they were not
    # stationary (see convergence_3d.py) -- each case is used at its converged length
    "pmap_circle_ny257": [f"pmap_circle_ny257{'_long' if k in ('100km', '125km') else ''}"
                          f"_MW_{k}" for k in LKEYS],
    "pmap_bell_ny257": [f"pmap_bell_ny257_MW_{k}" for k in LKEYS],
}
FLAVORS_2D = ("pmap_circle", "pmap_circle_ny129", "pmap_bell_ny129",
              "pmap_circle_ny257", "pmap_bell_ny257")

U = 10.0
N = 0.01
RHO0 = 1.0
FCOR = 1.4584e-4 * np.sin(np.deg2rad(43.29))

DATA_DIR = SRC_DIR.parent / "data" / "pmap"
DRAGS_CSV = DATA_DIR / "surface_gwd_sensitivity_drags.csv"
ANALYTIC_CSV = DATA_DIR / "surface_gwd_sensitivity_analytic.csv"
FIG_NAME = "surface_gwd_sensitivity_3d.png"
FIG_NAME_NORIDGE = "surface_gwd_sensitivity_3d_noridge.png"


# ---------------------------------------------------------------- process ---

REF_T0_RUN = "pmap_circle_ny257_MW_010km"
_exner_table = None


def _surface_exner_table():
    """(zcr, exner) pairs of REF_T0_RUN's true t = 0 surface record, sorted by zcr.
    The base state is horizontally uniform, so exner(t=0, k=0) is a function of zcr
    only and transfers between runs (identical vertical grid + base-state constants)."""
    global _exner_table
    if _exner_table is None:
        ds = xr.open_dataset(os.path.join(FOLDER, REF_T0_RUN, "slices_z.nc"),
                             decode_times=False).isel(time=0, z=0)
        zcr = ds["zcr"].values.ravel().astype(np.float64)
        ex = ds["exner_total"].values.ravel().astype(np.float64)
        order = np.argsort(zcr)
        _exner_table = (zcr[order], ex[order])
    return _exner_table


def slices_start_time(fpath):
    with xr.open_dataset(os.path.join(fpath, "slices_z.nc"), decode_times=False) as ds:
        return float(ds.time[0])


def rebuild_pprime_from_base_state(ds, dsxy, cfg):
    """Fix p' for runs whose slice record 0 is NOT the t = 0 base state (an
    `output_steps` list without 0 skips the initial write, so record 0 carries the
    impulsive-start pressure transient): replace the reference by the base-state
    surface pressure interpolated in zcr from REF_T0_RUN. Only the surface rows
    (index 0) used by the drag diagnostics are corrected."""
    ztab, extab = _surface_exner_table()
    expo = cfg["constants"]["cpd"] / cfg["constants"]["Rd"]
    p0 = cfg["constants"]["p0"]

    zs = ds["zcr"].values[0]
    pref = p0 * np.interp(zs.astype(np.float64), ztab, extab) ** expo
    pprime = ds["pprime"].values
    pprime[0] = ds["p"].values[0] - pref
    ds["pprime"] = (ds["pprime"].dims, pprime)

    zs2 = dsxy["zcr"].values[0]
    pref2 = p0 * np.interp(zs2.astype(np.float64), ztab, extab) ** expo
    pprime2 = dsxy["pprime"].values
    pprime2[0] = dsxy["p"].values[0] - pref2
    dsxy["pprime"] = (dsxy["pprime"].dims, pprime2)


def drags_1d(ds, cfg):
    """Centerline (y = 0) drag diagnostics from the xz slice, notebook-identical."""
    if cfg["absorber"]["xboundaries"]:
        n0 = int(cfg["absorber"]["widthx"] / cfg["dx"] * ABS_FACTOR)
        n1 = cfg["nx"] - n0
    else:
        n0, n1 = 0, cfg["nx"]

    zs = ds["zcr"][0, :].values
    dzdx = np.gradient(zs, cfg["dx"], axis=0)
    x = ds.x[n0:n1]

    pprime = ds["pprime"][0, n0:n1]
    drag = integrate.trapezoid(pprime * dzdx[n0:n1], x)

    if "u" not in ds:
        return float(drag), np.nan, np.nan, np.nan

    uprime = (ds["u"] - U)[0, n0:n1]
    vprime = ds["v"][0, n0:n1]
    wprime = ds["w"][0, n0:n1]
    rhoprime = ds["rhoprime"][0, n0:n1]

    drag_vertmom = -RHO0 * integrate.trapezoid(uprime * wprime, x)
    drag_f = -FCOR * RHO0 * integrate.trapezoid(vprime * zs[n0:n1], x)
    drag_comp = -FCOR * integrate.trapezoid(rhoprime * vprime * zs[n0:n1], x)
    return float(drag), float(drag_vertmom), float(drag_f), float(drag_comp)


def drags_2d(dsxy, cfg):
    """Area-integrated surface drag diagnostics from the full surface (xy) plane."""
    if cfg["absorber"]["xboundaries"]:
        nx0 = int(cfg["absorber"]["widthx"] / cfg["dx"] * ABS_FACTOR)
        nx1 = cfg["nx"] - nx0
    else:
        nx0, nx1 = 0, cfg["nx"]
    if cfg["absorber"]["yboundaries"]:
        ny0 = int(cfg["absorber"]["widthy"] / cfg["dy"] * ABS_FACTOR)
        ny1 = cfg["ny"] - ny0
    else:
        ny0, ny1 = 0, cfg["ny"]

    zs = dsxy["zcr"].values[0]
    dzdx = np.gradient(zs, cfg["dx"], axis=1)
    x = dsxy.x.values.astype(np.float64)[nx0:nx1]
    y = dsxy.y.values.astype(np.float64)[ny0:ny1]

    def area_int(field2d):
        sub = field2d[ny0:ny1, nx0:nx1]
        return integrate.trapezoid(integrate.trapezoid(sub, x, axis=1), y)

    pprime = dsxy["pprime"].values[0]
    drag = area_int(pprime * dzdx)

    if "u" not in dsxy:
        return float(drag), np.nan, np.nan

    uprime = dsxy["u"].values[0] - U
    vprime = dsxy["v"].values[0]
    wprime = dsxy["w"].values[0]

    drag_vertmom = -RHO0 * area_int(uprime * wprime)
    drag_f = -FCOR * RHO0 * area_int(vprime * zs)
    return float(drag), float(drag_vertmom), float(drag_f)


def process_runs():
    rows = []
    for flavor, sims in FLAVORS.items():
        print(f"---- {flavor} ----")
        for sim in sims:
            fpath = os.path.join(FOLDER, sim)
            try:
                ds, dsxy, cfg = plt_helper.preprocess_pmap(
                    fpath, t=TSTAMP, slices={"x": 0, "y": 0, "z": [0]})
            except Exception as exc:
                print(f"  {sim}: SKIPPED ({type(exc).__name__}: {exc})")
                continue
            if slices_start_time(fpath) > 0.0:
                rebuild_pprime_from_base_state(ds, dsxy, cfg)
            L = cfg["define_orography"]["args"]["halfwidth"]
            amp = cfg["define_orography"]["args"]["amplitude"]
            drag0 = RHO0 * U * N * amp**2

            drag, drag_vertmom, drag_f, drag_comp = drags_1d(ds, cfg)
            row = {
                "flavor": flavor, "sim": sim, "L": L, "amp": amp,
                "x_regime": L * N / U,
                "drag": drag / drag0,
                "drag_vertmom": drag_vertmom / drag0,
                "drag_f": drag_f / drag0,
                "drag_comp": drag_comp / drag0,
            }
            row["drag_angmom"] = row["drag_vertmom"] + row["drag_f"]

            if flavor in FLAVORS_2D:
                d2, d2_mf, d2_f = drags_2d(dsxy, cfg)
                row["drag2d"] = d2 / (drag0 * L)
                row["drag2d_vertmom"] = d2_mf / (drag0 * L)
                row["drag2d_f"] = d2_f / (drag0 * L)
                row["drag2d_angmom"] = row["drag2d_vertmom"] + row["drag2d_f"]

            rows.append(row)
            print(f"  {sim}: GWD {row['drag']:.4f}  MF_ang {row['drag_angmom']:.4f}"
                  + (f"  GWD_2D {row['drag2d']:.4f}  MF_ang_2D {row['drag2d_angmom']:.4f}"
                     if flavor in FLAVORS_2D else ""))

    df = pd.DataFrame(rows)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(DRAGS_CSV, index=False)
    print(f"saved {DRAGS_CSV}")
    return df


# --------------------------------------------------------------- analytic ---

def blumen65_nd(a, f):
    """Blumen (1965) normalized drag for the 2D Witch-of-Agnesi ridge (rotation +
    nonhydrostatic); D* -> pi/4 in the hydrostatic nonrotating limit."""
    mu = U / (a * N)
    beta = f * a / U
    kmin, kmax = beta, 1.0 / mu
    if kmin >= kmax:
        return 0.0

    def integrand(kappa):
        nh = max(1.0 - (mu * kappa) ** 2, 0.0)
        ff = 1.0 if beta == 0.0 else np.sqrt(max(1.0 - (beta / kappa) ** 2, 0.0))
        return kappa * np.exp(-2.0 * kappa) * np.sqrt(nh) * ff

    val, _ = quad(integrand, kmin, kmax, limit=400)
    return np.pi * val


def smith79_nd(L, a=1e-5):
    return np.pi * L**2 * (a / (2.0 * L)) * k1(2.0 * a * L)


def circular_drag_nd(b, spectrum2):
    """Rotating-hydrostatic normalized 3D drag D*(b) = pi int_b^inf (s^2-b^2) S(s) ds
    for an axisymmetric mountain with |h_hat(kappa)|^2 = 4 pi^2 h0^2 L^4 S(kappa L)."""
    val, _ = quad(lambda s: (s * s - b * b) * spectrum2(s), b, np.inf, limit=400)
    return np.pi * val


def circular_drag_nd_full(b, mu, spectrum2, ns=1500, nphi=600, smax=40.0):
    """Full (rotating + nonhydrostatic) normalized 3D drag for an axisymmetric mountain,

        D* = 4 int_0^{pi/2} int s cos(phi) sqrt(1 - mu^2 s^2 cos^2 phi)
             sqrt(s^2 cos^2 phi - b^2) S(s) ds dphi

    over the propagating band b < s cos(phi) < 1/mu, with s = kappa L, b = f L / u_e,
    mu = u_e / (N L). Reduces to circular_drag_nd for mu = 0."""
    s = np.linspace(1e-6, smax, ns)
    phi = np.linspace(0.0, np.pi / 2, nphi)
    sc = np.outer(s, np.cos(phi))
    band = (sc > b) & (mu * sc < 1.0)
    integrand = np.where(
        band,
        sc * np.sqrt(np.maximum(1.0 - (mu * sc) ** 2, 0.0))
        * np.sqrt(np.maximum(sc**2 - b * b, 0.0)),
        0.0) * spectrum2(s)[:, None]
    return 4.0 * np.trapezoid(np.trapezoid(integrand, phi, axis=1), s)


def mj92_nd(b):
    return np.pi / 4.0 * (1.0 + 2.0 * b) * np.exp(-2.0 * b)


def process_analytic():
    for b in (0.0, 0.5, 1.0):
        num = circular_drag_nd(b, lambda s: np.exp(-2.0 * s))
        ref = mj92_nd(b)
        assert abs(num - ref) < 1e-10, (b, num, ref)
        full = circular_drag_nd_full(b, 0.0, lambda s: np.exp(-2.0 * s))
        assert abs(full - ref) < 2e-3, (b, full, ref)
    print("circular-drag machinery reproduces the MJ92 closed form: OK")
    print(f"radial-Agnesi plateau D*(0) = {circular_drag_nd(0.0, lambda s: k0(s)**2):.6f}"
          f"  (pi^3/32 = {np.pi**3 / 32:.6f}, MJ92 bell pi/4 = {np.pi / 4:.6f})")

    L_vals = np.geomspace(100, 300000, 300)
    b_vals = FCOR * L_vals / U
    mu_vals = U / (N * L_vals)
    df = pd.DataFrame({
        "L": L_vals,
        "Smith79": [smith79_nd(L) for L in L_vals],
        "Blumen65_nh": [blumen65_nd(L, 0.0) for L in L_vals],
        "Blumen65": [blumen65_nd(L, FCOR) for L in L_vals],
        "MJ92": mj92_nd(b_vals),
        "CircAgnesi3D": [circular_drag_nd(b, lambda s: k0(s)**2) for b in b_vals],
        "CircAgnesi3D_full": [circular_drag_nd_full(b, mu, lambda s: k0(s)**2)
                              for b, mu in zip(b_vals, mu_vals)],
        "Bell3D_full": [circular_drag_nd_full(b, mu, lambda s: np.exp(-2.0 * s))
                        for b, mu in zip(b_vals, mu_vals)],
    })
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(ANALYTIC_CSV, index=False)
    print(f"saved {ANALYTIC_CSV}")
    return df


# ------------------------------------------------------------------- plot ---

C1 = "#133C55"
C2 = "#58A4B0"
C3 = "#B7410E"
CBELL = "#808000"
CBELL_LIGHT = "#D9C45E"
LW_CROSS = 1
LWALL = 1
MARKS = ["D", "x", "+", "2"]
SS, SS1, SS2 = 30, 40, 20


def scatter_series(ax, df, first_labels):
    """The three standard marker series (MF_x, MF_x,ang, GWD) for one flavor."""
    kw = dict(alpha=1, lw=LW_CROSS)
    for i, (_, r) in enumerate(df.iterrows()):
        lbl = first_labels if i == 0 else (None, None, None)
        ax.scatter(r.x_regime, r.drag_vertmom, marker="2", s=SS1, color=C3,
                   zorder=10, label=lbl[0], **kw)
        ax.scatter(r.x_regime, r.drag_angmom, marker="x", s=SS, color=C1,
                   zorder=10, label=lbl[1], **kw)
        ax.scatter(r.x_regime, r.drag, marker="D", s=SS2, color=C2,
                   zorder=9, label=lbl[2], **kw)


def plot_figure(df, dfana, panel_d_ridge=True):
    gskw = {"hspace": 0.04, "wspace": 0.04, "width_ratios": [1, 1]}
    fig, axes = plt.subplots(2, 2, sharex=True, sharey=True,
                             figsize=(8.8, 7.5), gridspec_kw=gskw)
    ax0, ax1, ax2, ax3 = axes.flatten()

    dfl = {flavor: df[df.flavor == flavor].reset_index(drop=True)
           for flavor in df.flavor.unique()}

    for ax in axes.flatten():
        if ax is ax3 and not panel_d_ridge:
            continue
        d = dfl["pmap_ld"]
        kw = dict(alpha=1, lw=LW_CROSS)
        lbl = (ax == ax0)
        if ax is not ax3:
            ax.scatter(d.x_regime, d.drag_vertmom, marker="+", s=SS1, color="grey",
                       zorder=10, label=r"$MF_\mathrm{x}$" if lbl else None, **kw)
        ax.scatter(d.x_regime, d.drag_angmom, marker="x", s=SS, color="grey",
                   zorder=10, label=r"$MF_\mathrm{x,ang}$" if lbl else None, **kw)
        ax.scatter(d.x_regime, d.drag, marker="D", s=SS2, color="lightgrey",
                   zorder=9, label=r"$GWD$" if lbl else None, **kw)

    scatter_series(ax0, dfl["pmap_bcy1"],
                   (r"$MF_\mathrm{x,p}$", r"$MF_\mathrm{x,ang,p}$", r"$GWD_\mathrm{p}$"))
    scatter_series(ax1, dfl["pmap_amp100"],
                   (r"$MF_\mathrm{x,10\,h_0}$", r"$MF_\mathrm{x,ang,10\,h_0}$",
                    r"$GWD_\mathrm{10\,h_0}$"))
    scatter_series(ax2, dfl["pmap_dy"],
                   (r"$MF_\mathrm{x,Dy}$", r"$MF_\mathrm{x,ang,Dy}$",
                    r"$GWD_\mathrm{Dy}$"))

    kw = dict(alpha=1, lw=LW_CROSS)
    h_mf_circ = h_gwd_circ = h_mf_bell = h_gwd_bell = None
    if "pmap_circle_ny257" in dfl:
        d = dfl["pmap_circle_ny257"]
        h_mf_circ = ax3.scatter(d.x_regime, d.drag2d_angmom, marker="x", s=SS,
                                color=C1, zorder=12, **kw)
        h_gwd_circ = ax3.scatter(d.x_regime, d.drag2d, marker="o", facecolor=C2,
                                 edgecolor=C2, s=SS2, zorder=9, **kw)
    if "pmap_bell_ny257" in dfl:
        d = dfl["pmap_bell_ny257"]
        h_mf_bell = ax3.scatter(d.x_regime, d.drag2d_angmom, marker="x", s=SS,
                                color=CBELL, zorder=12, **kw)
        h_gwd_bell = ax3.scatter(d.x_regime, d.drag2d, marker="o",
                                 facecolor=CBELL_LIGHT, edgecolor=CBELL_LIGHT,
                                 s=SS2, zorder=9, **kw)

    x_ana = dfana["L"] / 1000
    for ax in axes.flatten():
        if ax is ax3 and not panel_d_ridge:
            continue
        ax.plot(x_ana, dfana["Blumen65"], color="#2F2F2F", lw=LWALL + 1, ls="-",
                zorder=5, label="Blumen (1965)" if ax == ax0 else None)
    l_agnesi, = ax3.plot(x_ana, dfana["CircAgnesi3D_full"], color=C1,
                         lw=LWALL + 0.5, ls=":", zorder=5)
    l_mj, = ax3.plot(x_ana, dfana["MJ92"], color=CBELL, lw=LWALL, ls="--", zorder=5)
    l_bell, = ax3.plot(x_ana, dfana["Bell3D_full"], color=CBELL, lw=LWALL, ls=":",
                       zorder=5)

    numstr = ["a", "b", "c", "d"]
    ax_labels = [r"Open vs. periodic y-boundaries",
                 r"$h_0$: 10$\,$m vs. 100$\,$m",
                 r"$\mathcal{O}$(D$_\mathrm{y}$)$=\mathcal{O}$(D$_\mathrm{x}$) vs. "
                 r"D$_\mathrm{y}\, \ll \,$D$_\mathrm{x}$",
                 r"2D ridge vs. 3D axisymmetric mountains" if panel_d_ridge
                 else r"3D axisymmetric mountains"]
    for i, ax in enumerate(axes.flatten()):
        ax.text(0.035, 0.91, ax_labels[i], transform=ax.transAxes,
                bbox={"boxstyle": "round", "lw": 0.67,
                      "facecolor": "white", "edgecolor": "black"})
        ax.text(0.95, 0.91, numstr[i], transform=ax.transAxes,
                horizontalalignment="right", weight="bold",
                bbox={"boxstyle": "circle", "lw": 0.67,
                      "facecolor": "white", "edgecolor": "black"})
        ax.grid()
        ax.yaxis.set_minor_locator(AutoMinorLocator())
        if ax is ax3:
            ax.legend([(h_mf_circ, h_mf_bell), (h_gwd_circ, h_gwd_bell),
                       l_agnesi, l_bell, l_mj],
                      [r"$MF_\mathrm{x,ang,circ}^\mathrm{3D}$",
                       r"$GWD_\mathrm{circ}^\mathrm{3D}$",
                       "Agnesi (Phillips, 1984)", "Bell (Smith, 1980)",
                       "Bell (M & J, 1992)"],
                      handler_map={tuple: HandlerTuple(ndivide=None, pad=0.4)},
                      handlelength=2.0, loc="lower center", frameon=False,
                      fontsize=10)
        else:
            ax.legend(handlelength=1.5, loc="lower center", frameon=False,
                      fontsize=10)

    ax0.set_ylim([0, 1.12])
    ax0.set_xlim([3e-1, 2.8e2])
    ax0.set_xscale("log")

    # top axis = L |f| / u_e = (L N / u_e) * f / N; built from a transform (not fixed
    # labels) and only AFTER the parent is log-scaled -- a secondary axis created while
    # the parent is still linear loses its ticks when the scale changes
    ratio = FCOR / N
    for ax in (ax0, ax1):
        ax_t = ax.secondary_xaxis("top", functions=(lambda x: x * ratio,
                                                    lambda x: x / ratio))
        ax_t.set_xlabel(r"$L \, |f| \, u_e^{-1}$")
        ax_t.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax_t.minorticks_off()
    ax0.set_ylabel(r"$F\,$($\rho_0 \, N \, u_e \, h_0^2$)$^{-1}$ / -")
    ax2.set_ylabel(r"$F\,$($\rho_0 \, N \, u_e \, h_0^2$)$^{-1}$ / -")
    for ax in (ax1, ax3):
        ax.tick_params(which="both", right=True, labelright=True, labelleft=False)
        ax.yaxis.set_label_position("right")
    ax1.set_ylabel(r"$F\,$($\rho_0 \, N \, u_e \, h_0^2$)$^{-1}$ / -")
    ax3.set_ylabel(r"$F\,$($\rho_0 \, N \, u_e \, h_0^2 \, L$)$^{-1}$ / -")
    ax2.set_xlabel(r"$L\,N\,u_e^{-1}$")
    ax3.set_xlabel(r"$L\,N\,u_e^{-1}$")

    fpath = DATA_DIR / (FIG_NAME if panel_d_ridge else FIG_NAME_NORIDGE)
    fig.savefig(fpath, facecolor="w", edgecolor="w", format="png",
                dpi=300, bbox_inches="tight")
    print(f"saved {fpath}")


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else None
    if mode is None:
        mode = "plot" if (DRAGS_CSV.exists() and ANALYTIC_CSV.exists()) else "all"

    if mode in ("process", "all"):
        process_analytic()
        process_runs()
    if mode == "analytic":
        process_analytic()
    if mode in ("plot", "all"):
        df = pd.read_csv(DRAGS_CSV)
        dfana = pd.read_csv(ANALYTIC_CSV)
        for panel_d_ridge in (True, False):
            plot_figure(df, dfana, panel_d_ridge)


if __name__ == "__main__":
    main()
