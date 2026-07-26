"""Event-parameter relation scatter: peak->trough time vs vertical FWHM, colored by amplitude.

Companion to ``lidar_event_detect.py``: reads the three all-nights archive event tables
(modes level / box / bwf15) and draws one panel per mode -- x = Delta t_pt, y = vertical FWHM,
ALL candidates as dots colored by Delta T_pt on Crameri's lajolla (fixed 26-80 K across panels).
Filled light-grey marginal distributions of the two axes hug the bottom (Delta t_pt) and right
(FWHM, like panel f of the event figures) edges, scaled to MARGINAL_FRAC of the panel so the
centre stays free for the point cloud. Goal: find a t_pt/FWHM/amplitude relation usable to
characterise a vortex overpass.

Usage:  post-venv python lidar_event_scatter.py
Output: mapy/data/figures/coral_allnights_event_scatter.png
"""

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from cmcrameri import cm as cmc

import lidar_obs_model_compare as base

plt.style.use("/work/bd0620/b309199/mapy/src/latex_default.mplstyle")

FIG_DIR = base.OUTPUT_DIR
MODES = ("level", "box", "bwf15")
AMP_CLIM_K = (26.0, 60.0)       # fixed color range (max 60 K, user)
CONTOUR_THRESHOLDS_K = np.arange(30.0, 55.1, 5.0)   # one 75%-core contour per amp threshold
CONTOUR_LEVEL = 0.75            # single density level (fraction of each subset-KDE's maximum)
DT_XLIM_MIN = (0.0, 12.0)
FWHM_YLIM_KM = (0.0, 6.0)
DT_BIN_MIN = 0.5
FWHM_BIN_KM = 0.25
MARGINAL_FRAC = 0.15            # top (dt) marginal occupies at most this fraction of the panel
MARGINAL_FRAC_Y = 0.2           # right (FWHM) marginal fraction (the 10-12 min strip is empty)
DPI = 150

PANEL_LABEL_PAD_Y_PT = 8
PANEL_LABEL_PAD_X_PT = 14


def _add_panel_label(ax, letter):
    ax.annotate(letter, xy=(1, 1), xycoords="axes fraction",
                xytext=(-PANEL_LABEL_PAD_X_PT, -PANEL_LABEL_PAD_Y_PT), textcoords="offset points",
                ha="right", va="top", weight="bold", bbox=base.LABEL_BOX_CIRCLE, zorder=7)


def main():
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.1), sharey=True, constrained_layout=True)
    sc = None
    for letter, ax, mode in zip("abc", axes, MODES):
        df = pd.read_csv(FIG_DIR / f"coral_allnights_lidar_events_{mode}.csv")
        df = df[np.isfinite(df.fwhm_km)]
        n_out = int((df.fwhm_km > FWHM_YLIM_KM[1]).sum())
        dt = df.dt_peak_trough_min.values
        fwhm = df.fwhm_km.values
        amp = df.amp_k.values
        order = np.argsort(amp)                       # strongest drawn on top

        # filled marginal distributions (all candidates), hugging the bottom / right edges
        ax_mx = ax.twinx()
        cx, _, _ = ax_mx.hist(dt, bins=np.arange(DT_XLIM_MIN[0], DT_XLIM_MIN[1] + 1e-6,
                                                 DT_BIN_MIN),
                              color="0.85", zorder=1.2)
        ax_mx.set_ylim(max(cx.max(), 1.0) / MARGINAL_FRAC, 0)   # anchored at the TOP edge
        ax_mx.set_yticks([])
        for sp in ax_mx.spines.values():
            sp.set_visible(False)
        ax_my = ax.twiny()
        cy, _, _ = ax_my.hist(fwhm, bins=np.arange(FWHM_YLIM_KM[0], FWHM_YLIM_KM[1] + 1e-6,
                                                   FWHM_BIN_KM),
                              orientation="horizontal", color="0.85", zorder=1.2)
        ax_my.set_xlim(max(cy.max(), 1.0) / MARGINAL_FRAC_Y, 0)   # anchored at the RIGHT edge
        ax_my.set_xticks([])
        for sp in ax_my.spines.values():
            sp.set_visible(False)

        # each event = a thin horizontal bar spanning its 30-s sampling bin: the x-uncertainty
        # IS the bin, so the bars tile the quantised axis continuously without jittering, while
        # y keeps the full continuous FWHM resolution
        segs = np.stack([np.column_stack([dt[order] - DT_BIN_MIN / 2, fwhm[order]]),
                         np.column_stack([dt[order] + DT_BIN_MIN / 2, fwhm[order]])], axis=1)
        sc = LineCollection(segs, cmap=cmc.batlow,
                            norm=Normalize(*AMP_CLIM_K), linewidths=1.4, zorder=3)
        sc.set_array(amp[order])
        ax.add_collection(sc)

        # one 75%-core density contour per cumulative amplitude threshold, colored by the
        # threshold on the SAME batlow scale as the bars: a systematic migration of the core
        # with rising threshold = the amplitude-ordered shift of the population
        gx, gy = np.meshgrid(np.linspace(0.5, 10.5, 81), np.linspace(0.05, 6.0, 81))
        norm = Normalize(*AMP_CLIM_K)
        for thr in CONTOUR_THRESHOLDS_K:
            sel = amp >= thr
            if sel.sum() < 30:
                continue
            kde = gaussian_kde(np.vstack([dt[sel], fwhm[sel]]))
            dens = kde(np.vstack([gx.ravel(), gy.ravel()])).reshape(gx.shape)
            ax.contour(gx, gy, dens, levels=[CONTOUR_LEVEL * dens.max()],
                       colors=[cmc.batlow(norm(thr))], linewidths=1.6, zorder=4)
        ax.set_xlim(*DT_XLIM_MIN)
        ax.set_ylim(*FWHM_YLIM_KM)
        ax.set_xlabel(r"$\Delta t_{pt}$ $(0.5\,T)$ / min")
        ax.grid(True, alpha=0.25)
        ax.text(0.03, 0.955, mode, transform=ax.transAxes, va="top",
                bbox=base.LABEL_BOX_ROUND, zorder=6)
        _add_panel_label(ax, letter)
        print(f"{mode}: {len(df)} candidates plotted ({n_out} with FWHM > {FWHM_YLIM_KM[1]:.0f}"
              f" km outside the y-range)")
    axes[0].set_ylabel("vertical FWHM / km")
    cbar = fig.colorbar(sc, ax=axes, location="right", shrink=0.85, pad=0.012, extend="both")
    cbar.set_label(r"$\Delta T_{pt}$ / K")
    out = FIG_DIR / "coral_allnights_event_scatter.png"
    fig.savefig(out, dpi=DPI, facecolor="w", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
