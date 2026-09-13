"""Surface streamlines around the circular-mountain simulations (revision task R2-GC2).

Two-row figure for the JAS paper (Sec. 6e), circular-mountain runs L = 1, 10, 100 km.
Top row (a-c): surface flow — meridional wind perturbation v' shaded (v_e = 0, so
v' = v), streamlines of (u, v), topography as dashed contours.
Bottom row (d-f): w at z = 10 km — the 3D (ship-wave) pattern that spreads wave energy
laterally out of the y = 0 plane, the actual reason the y = 0 centerline diagnostics
see less wave signal than for the 2D ridge (the L = 100 km panel is scaled x10).

The surface row uses the z = 0 output slice, which is the LOWEST MODEL LEVEL k = 0
of the terrain-following (btf) grid: it hugs the terrain (zcr - h < 0.01 m
everywhere), i.e. it is the free-slip surface itself. The first interior level sits
at dz = 50 m, five times the mountain height h0 = 10 m.

Topography (verified against pmap.geometry.orography.agnesi and the output zcr):
radially symmetric Witch of Agnesi h(r) = h0 / (1 + (r/L)^2).

Run directly with the post-venv python (no SLURM job needed):
    /home/b/b309199/venvs/post-venv/bin/python surface_streamlines_circle.py

Output: mapy/data/pmap/surface_streamlines_circle.png plus stdout diagnostics
(max |v'|, rotational asymmetry, integrated streamline displacement in units of L).
"""

import sys
from pathlib import Path

import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
from matplotlib.ticker import AutoMinorLocator

SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR))
import cmaps

plt.style.use(str(SRC_DIR / "latex_default.mplstyle"))

FOLDER = Path("/work/bd0620/b309199/linear-mws")
SIMS = ["pmap_circle_MW_001km", "pmap_circle_MW_010km", "pmap_circle_MW_100km"]
HALFWIDTHS_M = [1e3, 1e4, 1e5]
LABELS = ["L = 1$\\,$km", "L = 10$\\,$km", "L = 100$\\,$km"]

TIDX = -1
H0 = 10.0
UE = 10.0
ZOOM_L = 10.0

VLEV = np.array([-8, -4, -2, -1, -0.5, 0.5, 1, 2, 4, 8]) * 1e-2
VLEV_TICKS = np.array([-8, -2, -0.5, 0.5, 2, 8]) * 1e-2
V_CBAR_LABEL = "v$'$ / m$\\,$s$^{-1}$"

W_ZIDX = 1
WLEV = np.array([-8, -4, -2, -1, -0.5, 0.5, 1, 2, 4, 8]) * 1e-3
WLEV_TICKS = np.array([-8, -2, -0.5, 0.5, 2, 8]) * 1e-3
W_CBAR_LABEL = "w$'$ / m$\\,$s$^{-1}$"
W_SCALE = [1, 1, 10]

TOPO_LEVELS_M = [1.0, 5.0, 9.0]
N_SEEDS = 13

OUTDIR = SRC_DIR.parent / "data" / "pmap"
FIG_NAME = "surface_streamlines_circle.png"


def load_slice(sim, halfwidth, zidx):
    """Return one z-index xy slice, zoomed to |x|, |y| <= ZOOM_L * L."""
    ds = xr.open_dataset(FOLDER / sim / "slices_z.nc").isel(z=zidx, time=TIDX)
    lim = ZOOM_L * halfwidth
    ds = ds.sel(x=slice(-lim, lim), y=slice(-lim, lim))
    return ds.load()


def streamline_displacement(ds):
    """Max lateral displacement |integral of (v/u) dx| over the zoom window, per y row."""
    dy = np.trapezoid(ds.v.values / ds.u.values, ds.x.values.astype(np.float64), axis=1)
    return np.max(np.abs(dy))


def print_diagnostics(sim, halfwidth, ds, ds_up):
    v = ds.v.values
    zcr = ds.zcr.values
    r = np.hypot(*np.meshgrid(ds.x.values, ds.y.values))
    h = H0 / (1.0 + (r / halfwidth) ** 2)
    dmax = streamline_displacement(ds)
    w_up = ds_up.w.values
    print(f"{sim}:")
    print(f"  slice level above terrain: max(zcr - h) = {np.max(zcr - h):.4f} m "
          f"(lowest model level k = 0 = surface; first interior level at 50 m)")
    print(f"  v' range: [{v.min():+.4f}, {v.max():+.4f}] m/s   "
          f"max|v'|/u_e = {np.max(np.abs(v)) / UE:.5f}")
    print(f"  north/south asymmetry max(v')/|min(v')| = {v.max() / abs(v.min()):.2f}")
    print(f"  max streamline displacement across the window: {dmax:.2f} m "
          f"= {dmax / halfwidth:.5f} L")
    print(f"  w' at z = {float(ds_up.z) / 1e3:.0f} km: "
          f"[{w_up.min():+.5f}, {w_up.max():+.5f}] m/s")
    print(f"  meridional sampling of the mountain: dy = {float(ds.y[1] - ds.y[0]):.0f} m "
          f"= {float(ds.y[1] - ds.y[0]) / halfwidth:.2f} L")


def uniform_axes_km(ds):
    xkm = np.linspace(float(ds.x[0]), float(ds.x[-1]), ds.x.size) / 1e3
    ykm = np.linspace(float(ds.y[0]), float(ds.y[-1]), ds.y.size) / 1e3
    return xkm, ykm


def style_panel(ax, lkm, letter, label, show_ylabel, show_xlabel):
    ax.set_aspect("equal")
    ax.set_xlim(-ZOOM_L * lkm, ZOOM_L * lkm)
    ax.set_ylim(-ZOOM_L * lkm, ZOOM_L * lkm)
    ticks = np.array([-10, -5, 0, 5, 10]) * lkm
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    if show_xlabel:
        ax.set_xlabel("streamwise x / km")
    if show_ylabel:
        ax.set_ylabel("spanwise y / km")
    ax.grid()
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.text(0.05, 0.91, label, transform=ax.transAxes,
            bbox={"boxstyle": "round", "lw": 0.67,
                  "facecolor": "white", "edgecolor": "black"})
    ax.text(0.95, 0.91, letter, transform=ax.transAxes,
            horizontalalignment="right", weight="bold",
            bbox={"boxstyle": "circle", "lw": 0.67,
                  "facecolor": "white", "edgecolor": "black"})


def add_topo_contours(ax, xkm, ykm, lkm):
    rkm = np.hypot(*np.meshgrid(xkm, ykm))
    h = H0 / (1.0 + (rkm / lkm) ** 2)
    ax.contour(xkm, ykm, h, colors="k", linestyles="dashed",
               linewidths=0.8, levels=TOPO_LEVELS_M)


def main():
    cmap_v = cmaps.get_wave_cmap()
    norm_v = BoundaryNorm(boundaries=VLEV, ncolors=cmap_v.N, clip=True)
    cmap_w = cmaps.get_wave_cmap()
    norm_w = BoundaryNorm(boundaries=WLEV, ncolors=cmap_w.N, clip=True)

    fig, axes = plt.subplots(
        2, 3, figsize=(12, 8.2), layout="constrained", sharex="col", sharey="col")

    contf_v = contf_w = None
    for i, (sim, halfwidth, label) in enumerate(zip(SIMS, HALFWIDTHS_M, LABELS)):
        ds = load_slice(sim, halfwidth, 0)
        ds_up = load_slice(sim, halfwidth, W_ZIDX)
        print_diagnostics(sim, halfwidth, ds, ds_up)

        xkm, ykm = uniform_axes_km(ds)
        lkm = halfwidth / 1e3

        ax = axes[0, i]
        contf_v = ax.contourf(
            xkm, ykm, ds.v.values, cmap=cmap_v, norm=norm_v, levels=VLEV, extend="both")
        seeds_y = np.linspace(ykm[0], ykm[-1], N_SEEDS + 2)[1:-1]
        seeds = np.column_stack([np.full_like(seeds_y, xkm[0] * 0.98), seeds_y])
        ax.streamplot(
            xkm, ykm, ds.u.values, ds.v.values, start_points=seeds,
            broken_streamlines=False, density=35, color="0.2", linewidth=0.7,
            arrowsize=0.7)
        add_topo_contours(ax, xkm, ykm, lkm)
        style_panel(ax, lkm, "abc"[i], label,
                    show_ylabel=(i == 0), show_xlabel=False)

        ax = axes[1, i]
        zkm_up = float(ds_up.z) / 1e3
        contf_w = ax.contourf(
            xkm, ykm, W_SCALE[i] * ds_up.w.values, cmap=cmap_w, norm=norm_w,
            levels=WLEV, extend="both")
        add_topo_contours(ax, xkm, ykm, lkm)
        label_w = f"z = {zkm_up:.0f}$\\,$km"
        if W_SCALE[i] != 1:
            label_w += f", w$' \\times$ {W_SCALE[i]}"
        style_panel(ax, lkm, "def"[i], label_w,
                    show_ylabel=(i == 0), show_xlabel=True)

    cbar_v = fig.colorbar(contf_v, ax=axes[0, :], location="right", shrink=0.9,
                          pad=0.01, ticks=VLEV_TICKS, label=V_CBAR_LABEL, extend="both")
    cbar_w = fig.colorbar(contf_w, ax=axes[1, :], location="right", shrink=0.9,
                          pad=0.01, ticks=WLEV_TICKS, label=W_CBAR_LABEL, extend="both")
    for cbar in (cbar_v, cbar_w):
        cbar.formatter.set_powerlimits((0, 0))
        cbar.formatter.set_useMathText(True)

    OUTDIR.mkdir(parents=True, exist_ok=True)
    fpath = OUTDIR / FIG_NAME
    fig.savefig(fpath, facecolor="w", edgecolor="w", format="png",
                dpi=300, bbox_inches="tight")
    print(f"saved {fpath}")


if __name__ == "__main__":
    main()
