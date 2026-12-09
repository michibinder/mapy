import os
import sys
from pathlib import Path

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import cmaps
import plt_helper
from dyn_overview import (FIG_DPI, FPS, OUTBASE, fixed_pressure_levels, km_label, nearest_index, open_slices,
                          panel_label, panel_letter, plot_tprime_map, render_records, run_settings, surface_height,
                          terrain_following, tprime_scale, utc_stamp, vertical_wind_scale, with_retries)

plt.style.use(Path(__file__).with_name("latex_default.mplstyle"))

NPROC = int(os.environ.get("ZMAPS_NPROC", "32"))
FIG_SIZE_IN = (8.6, 14.4)
DEFAULT_LEVELS_KM = (60.0, 45.0, 20.0, 10.0)
SCALE_CLIM = 32.0
SCALE_DOUBLING_FROM = 0.5
ROW_HEIGHT_RATIOS = [1.0, 1.0, 1.0, 1.0, 0.07]
COLORBAR_BOX = [0.06, 0.3, 0.88, 0.55]
LAYOUT_PADS = {"w_pad": 0.01, "h_pad": 0.01, "wspace": 0.01, "hspace": 0.01}


def zmaps_settings(sim, levels_km, region=None):
    """run_settings of the overview plus the picked z indices, isobar levels and the w and T' colour scales."""
    S = with_retries(run_settings, sim, "t", region)
    dsz = open_slices(sim)[0]
    S.kz_rows = tuple(nearest_index(dsz.z.values, lev * 1e3) for lev in levels_km)
    for kz in S.kz_rows:
        if kz not in S.reduce:
            S.reduce[kz] = terrain_following(dsz, kz)
            S.plevs[kz] = fixed_pressure_levels(dsz, kz, S.frames[-1], S.reduce[kz]) if S.isobars else np.empty(0)
    S.z_rows_m = [float(dsz.z.values[kz]) for kz in S.kz_rows]
    dsz.close()
    S.t_clim = S.w_clim = SCALE_CLIM
    S.t_doubling_from = S.w_doubling_from = SCALE_DOUBLING_FROM
    return S


def render_frame(args):
    """Render and save one 8-panel frame (rows = levels, left w, right T'); args = (time index, output dir, settings)."""
    it, outdir, S = args
    tval = float(S.times[it])
    dsz = open_slices(S.sim)[0]
    terr = surface_height(dsz)
    xname, yname = S.axis_names
    w_cmap = cmaps.get_vik_white_cmap()
    t_cmap = cmaps.get_wave_cmap()
    _, t_ticks, t_format = tprime_scale(S)
    _, w_ticks, w_format = vertical_wind_scale(S)

    fig = plt.figure(figsize=plt_helper.macro_block_figsize(*FIG_SIZE_IN, FIG_DPI), constrained_layout=True)
    fig.get_layout_engine().set(**LAYOUT_PADS)
    gs = fig.add_gridspec(len(S.kz_rows) + 1, 2, height_ratios=ROW_HEIGHT_RATIOS)
    cax_w, cax_t = (plt_helper.cell_colorbar_axes(fig, gs[-1, col], (COLORBAR_BOX,))[0] for col in range(2))

    n = len(S.kz_rows)
    for row, kz in enumerate(S.kz_rows):
        ax_w = fig.add_subplot(gs[row, 0])
        ax_t = fig.add_subplot(gs[row, 1])
        pc_w = plot_tprime_map(ax_w, dsz, it, kz, w_cmap, terr, S, sections=False, variant="w", isobars=False)
        pc_t = plot_tprime_map(ax_t, dsz, it, kz, t_cmap, terr, S, sections=False)
        z_txt = f"z: {km_label(dsz.z.values[kz])} km"
        stamp = f"  |  {utc_stamp(S, tval)} UTC" if row == 0 else ""
        for col, (ax, name) in enumerate(((ax_w, "$w$"), (ax_t, "$T'$"))):
            panel_letter(ax, "abcdefgh"[2 * row + col])
            panel_label(ax, f"{name} | {z_txt}" + (stamp if col == 0 else ""))
            if row < n - 1:
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xlabel(f"{xname} / km")
        ax_t.tick_params(labelleft=False)
        ax_w.set_ylabel(f"{yname} / km")

    fig.colorbar(pc_w, cax=cax_w, orientation="horizontal", label=r"$w$ / m$\,$s$^{-1}$", extend="both",
                 ticks=w_ticks, format=w_format)
    fig.colorbar(pc_t, cax=cax_t, orientation="horizontal", label=r"$T'$ / K", extend="both",
                 ticks=t_ticks, format=t_format)

    fig.savefig(f"{outdir}/frame_{it:04d}.png", dpi=FIG_DPI)
    plt.close(fig)
    dsz.close()
    return it


def parse_levels(argv):
    """Levels in km from --levels=A,B,C,D, else the defaults."""
    given = next((a.split("=", 1)[1] for a in argv if a.startswith("--levels=")), None)
    return DEFAULT_LEVELS_KM if given is None else tuple(float(v) for v in given.split(","))


def main():
    """zmaps_overview.py SIM [notest] [--levels=KM,KM,KM,KM] [--region=KEY]: test frame, or all frames + mp4."""
    sim = sys.argv[1]
    full = "notest" in sys.argv[2:]
    region = next((a.split("=", 1)[1] for a in sys.argv[2:] if a.startswith("--region=")), None)
    outdir = f"{OUTBASE}/zmaps_w_t_{sim}"
    os.makedirs(outdir, exist_ok=True)

    S = zmaps_settings(sim, parse_levels(sys.argv[2:]), region)
    print(f"[i] levels {[km_label(z) for z in S.z_rows_m]} km (z indices {list(S.kz_rows)}); T' high-pass "
          f"{S.cutoff/1e3:.0f} km; last complete record {S.frames[-1]} at {S.times[S.frames[-1]] / 3600:.2f} h",
          flush=True)
    frames = S.frames if full else [S.frames[-1]]
    if full:
        plt_helper.clear_pngs(outdir)
    print(f"[i] {sim}: rendering {len(frames)} frame(s)", flush=True)
    render_records(render_frame, [(it, outdir, S) for it in frames], NPROC)

    if full:
        plt_helper.create_animation(outdir, fps=FPS)


if __name__ == "__main__":
    main()
