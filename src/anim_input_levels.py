import glob
import os
import sys
from multiprocessing import Pool
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import numpy as np
import xarray as xr
import yaml
from scipy.ndimage import gaussian_filter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from cmcrameri import cm as cmc

import plt_helper
from dyn_overview import (BOX_CIR, BOX_RND, DEFAULT_T0_UTC, map_pressure,
                          nearest_index, pressure_hpa, shade_sponges_map, sim_reftime, sponge_params,
                          static_field, terrain_following, utc_of, with_retries)

plt.style.use(Path(__file__).with_name("latex_default.mplstyle"))

CORAL_FRAME = {
    "levels_m": (3000.0, 40000.0, 80000.0),
    "vmin": (0.0, 0.0, 0.0),
    "vmax": (40.0, 130.0, 130.0),
    "smooth_cells": (8.0, 10.0, 10.0),
    "barb_stride": 52,
    "surface_barbs": True,
    "site": ("CORAL", (0.0, 0.0)),
    "frame_dt_s": None,
    "row_labels": ("input", "PMAP"),
    "figsize_in": (16.5, 10.2),
    "tick_step_km": None,
    "labels_over_vectors": False,
}
REGIONS = {
    "default": {
        "levels_m": (3000.0, 30000.0, 50000.0),
        "vmin": (0.0, 0.0, 0.0),
        "vmax": (40.0, 100.0, 130.0),
        "smooth_cells": (8.0, 10.0, 10.0),
        "barb_stride": 52,
        "surface_barbs": False,
        "site": None,
        "frame_dt_s": None,
        "row_labels": ("input", "PMAP"),
        "figsize_in": (16.5, 11.4),
        "tick_step_km": None,
        "labels_over_vectors": True,
    },
    "darwin": CORAL_FRAME,
    "sam": CORAL_FRAME,
    "iceland": {
        "levels_m": (3000.0, 30000.0, 50000.0),
        "vmin": (0.0, 15.0, 30.0),
        "vmax": (40.0, 45.0, 110.0),
        "smooth_cells": (25.0, 25.0, 25.0),
        "barb_stride": 100,
        "surface_barbs": False,
        "site": None,
        "frame_dt_s": 1800.0,
        "row_labels": ("IFS T106", "PMAP"),
        "figsize_in": (16.5, 11.4),
        "tick_step_km": 300.0,
        "labels_over_vectors": True,
    },
    "iceland_3_10_40": {
        "levels_m": (3000.0, 10000.0, 40000.0),
        "vmin": (0.0, 5.0, 30.0),
        "vmax": (45.0, 60.0, 65.0),
        "smooth_cells": (40.0, 40.0, 40.0),
        "barb_stride": 160,
        "surface_barbs": False,
        "site": None,
        "frame_dt_s": 1800.0,
        "row_labels": ("IFS T106", "PMAP"),
        "figsize_in": (14.0, 13.2),
        "tick_step_km": 200.0,
        "labels_over_vectors": True,
    },
}
LEVEL_CMAPS = (cmc.tokyo, cmc.batlow, cmc.batlow)
NZLOW = 60
SNAP_TOL_M = 500.0
MAX_DT_S = 300.0
TIME_TOL_S = 1.0
ISOBAR_PERCENTILES = (3, 97)
N_ISOBARS = 13
QUIVER_SCALE = 2200
SITE_LABEL_DX_KM = 110.0
LETTER_PAD_PT = 8
LABEL_XY = (0.035, 0.965)
LABEL_ZORDER = 6
SPONGE_ZORDER = 5
FIG_DPI = 130
FPS = 2
INPUT_NPROC = int(os.environ.get("INPUTLEV_INPUT_NPROC", "8"))
RENDER_NPROC = int(os.environ.get("INPUTLEV_NPROC", "24"))


def region_entry(sim, region=None):
    """REGIONS entry for the given key (KeyError if unknown), else the sim-name prefix, else the default."""
    if region is not None:
        return REGIONS[region]
    return REGIONS.get(sim.split("_")[0], REGIONS["default"])


def run_config(sim):
    """The run's config snapshot <rundir>/config.yml."""
    with open(f"{plt_helper.run_dir(sim)}/config.yml") as f:
        return yaml.safe_load(f)


def input_files(directory):
    """input_N.nc files of a BC directory, ordered by N."""
    return sorted(glob.glob(f"{directory}/input_*.nc"), key=lambda f: int(f.split("_")[-1].split(".")[0]))


def input_schedule(cfg, n_files):
    """Valid model time of input_0..input_<n_files-1> and their interval, as PMAP derives them."""
    tdbc = cfg["time_dependent_bc"]
    bc0 = tdbc.get("bc_starttime")
    bc0 = float(cfg.get("model_starttime") or 0.0) if bc0 is None else float(bc0)
    nstep_start = int(tdbc.get("nstep_start") or 0)
    dt = tdbc.get("step_dtime")
    dt = (float(cfg["model_endtime"]) - bc0) / (int(tdbc["nstep"]) - nstep_start) if dt is None else float(dt)
    return bc0 + dt * (np.arange(n_files) - nstep_start), dt


def smooth_nan(a, sigma):
    """NaN-aware Gaussian smoothing that keeps the NaN mask."""
    m = np.isfinite(a).astype("float32")
    a0 = np.where(np.isfinite(a), a, 0.0).astype("float32")
    out = gaussian_filter(a0, sigma) / np.maximum(gaussian_filter(m, sigma), 1e-6)
    out[m < 0.5] = np.nan
    return out


def plot_levels(reg, z_out):
    """(label, height, slices_z index) per level; a level without an output level within SNAP_TOL_M snaps to the nearest."""
    levels = []
    for h in reg["levels_m"]:
        kz = nearest_index(z_out, h)
        label = rf"$z={h / 1e3:g}$ km"
        if abs(float(z_out[kz]) - h) > SNAP_TOL_M:
            print(f"[i]  no output level at {h / 1e3:.0f} km, using {float(z_out[kz]) / 1e3:.1f} km")
            h = float(z_out[kz])
            label = rf"$z={h / 1e3:.0f}$ km"
        levels.append((label, h, kz))
    return levels


def input_geometry(path, h_low, heights_up):
    """Grid and terrain of the input files, and the vertical indices/weights that put their fields on the plotted levels."""
    with xr.open_dataset(path, decode_times=False) as d0:
        zslab64 = d0.zcr.isel(z=slice(0, NZLOW)).values
        zcol = d0.zcr.isel(x=0, y=0).values
        xkm, ykm = d0.xcr.isel(y=0).values / 1e3, d0.ycr.isel(x=0).values / 1e3
    zslab = zslab64.astype("float32")
    above = zslab >= h_low
    k1 = np.clip(np.argmax(above, axis=2), 1, NZLOW - 1)
    k0 = k1 - 1
    z0 = np.take_along_axis(zslab, k0[..., None], axis=2)[..., 0]
    z1 = np.take_along_axis(zslab, k1[..., None], axis=2)[..., 0]
    grid = SimpleNamespace(xkm=xkm, ykm=ykm, orog=zslab64[:, :, 0])
    vint = SimpleNamespace(k0=k0, k1=k1, w_low=((h_low - z0) / (z1 - z0)).astype("float32"),
                           mask_low=(~above.any(axis=2)) | (zslab[:, :, 0] >= h_low),
                           k_up=[nearest_index(zcol, h) for h in heights_up])
    return grid, vint


def interp_low(slab, V):
    """Field on the low level, linear in geometric height; NaN below ground."""
    f0 = np.take_along_axis(slab, V.k0[..., None], axis=2)[..., 0]
    f1 = np.take_along_axis(slab, V.k1[..., None], axis=2)[..., 0]
    out = f0 * (1 - V.w_low) + f1 * V.w_low
    out[V.mask_low] = np.nan
    return out


def read_input_levels(args):
    """u, v, Exner on the plotted levels and the surface wind of one input file, each variable read whole once."""
    index, path, V = args
    out = {}
    with xr.open_dataset(path, decode_times=False) as ds:
        if ds.attrs.get("input_layout") == "slim":
            raise ValueError(f"{path} is a slim input file (zero outside the absorber zones): build the set with BG3D_SLIM=0 to animate it")
        for var, key in (("uvelx", "u"), ("uvely", "v"), ("exner_total", "exner")):
            a = ds[var].isel(time=0).values
            out[key] = [interp_low(a[:, :, :NZLOW], V)] + [np.ascontiguousarray(a[:, :, k]) for k in V.k_up]
            out[key + "_sfc"] = np.ascontiguousarray(a[:, :, 0])
            del a
        out["utc"] = ds.attrs.get("valid_time_utc")
    return index, out


def blend(a, b, w):
    """Linear interpolation in time between two input-level dicts (a itself at w = 0)."""
    if w == 0.0:
        return a
    return {k: ([(1 - w) * x + w * y for x, y in zip(a[k], b[k])] if isinstance(a[k], list)
                else (1 - w) * a[k] + w * b[k]) for k in ("u", "v", "exner", "u_sfc", "v_sfc")}


def input_fields(lev, surface_barbs):
    """Panel tuples (u, v, p, u_barb, v_barb) from an input-level dict."""
    fields = []
    for j in range(len(lev["u"])):
        u, v = lev["u"][j], lev["v"][j]
        ub, vb = (lev["u_sfc"], lev["v_sfc"]) if j == 0 and surface_barbs else (u, v)
        fields.append((u, v, pressure_hpa(lev["exner"][j]), ub, vb))
    return fields


def bracket(file_times, t):
    """Indices of the input files around time t and the weight of the later one."""
    i0 = int(np.searchsorted(file_times, t, side="right") - 1)
    if t <= file_times[i0] or i0 + 1 >= len(file_times):
        return i0, i0, 0.0
    return i0, i0 + 1, float((t - file_times[i0]) / (file_times[i0 + 1] - file_times[i0]))


def utc_label(stamp, offset_s, S, t):
    """Valid time 'YYYY-MM-DDTHH:MM:SS': the input file's stamp advanced by offset_s, else reftime + t."""
    if stamp is None:
        return str(utc_of(S, t))
    if offset_s == 0.0:
        return stamp
    return str(np.datetime64(stamp, "s") + np.timedelta64(int(round(offset_s)), "s"))


def model_record(S, t):
    """Complete slices_z record nearest model time t, or None beyond S.max_dt or after the newest complete record."""
    i = int(S.records[plt_helper.record_at(S.times[S.records], t)])
    if t > S.times[S.records[-1]] + TIME_TOL_S:
        return None
    return i if abs(S.times[i] - t) <= S.max_dt else None


def read_model_levels(S, it):
    """Panel tuples (u, v, p, u_barb, v_barb) of slices_z record it; p reduced to the nominal level height."""
    with xr.open_dataset(S.slices, decode_times=False) as ds:
        fields = []
        for j, (_, _, kz) in enumerate(S.levels):
            u = ds.uvelx.isel(time=it, z=kz).values
            v = ds.uvely.isel(time=it, z=kz).values
            p = map_pressure(ds, it, kz, terrain_following(ds, kz))
            if j == 0 and S.surface_barbs:
                ub = ds.uvelx.isel(time=it, z=S.kz_sfc).values
                vb = ds.uvely.isel(time=it, z=S.kz_sfc).values
            else:
                ub, vb = u, v
            fields.append((u, v, p, ub, vb))
    return fields


def run_settings(sim, region=None):
    """Region entry plus everything derived from the run: input files and times, levels, records, geometry."""
    reg = region_entry(sim, region)
    cfg = run_config(sim)
    files = input_files(str(cfg["time_dependent_bc"]["input_directory"]).strip())
    file_times, input_dt = input_schedule(cfg, len(files))
    slices = f"{plt_helper.run_dir(sim)}/slices_z.nc"
    with xr.open_dataset(slices, decode_times=False) as dsz:
        times = dsz.time.values.astype("float64")
        records = plt_helper.complete_records(slices, times)
        if records.size < 2:
            raise ValueError(f"{sim}: slices_z.nc holds fewer than 2 complete records; try again later")
        z_out = dsz.z.values
        kz_sfc = nearest_index(z_out, 0.0)
        orog_out = static_field(dsz.zcr.isel(z=kz_sfc)).values
    levels = plot_levels(reg, z_out)
    grid, vint = input_geometry(files[0], levels[0][1], [h for _, h, _ in levels[1:]])
    return SimpleNamespace(**reg, sim=sim, files=files, input_dt=input_dt, file_times=file_times,
                           frame_dt=reg["frame_dt_s"] or input_dt, slices=slices, times=times,
                           records=records, max_dt=min(MAX_DT_S, 0.5 * float(np.median(np.diff(times[records])))),
                           levels=levels, kz_sfc=kz_sfc, orog_out=orog_out, geometry=grid, vint=vint,
                           sponge=sponge_params(sim), t0=sim_reftime(sim) or DEFAULT_T0_UTC)


def frame_list(S):
    """(frame index, model time) from the first to the last frame time covered by complete output."""
    cand = np.arange(S.file_times[0], S.file_times[-1] + S.frame_dt / 2, S.frame_dt)
    covered = [k for k, t in enumerate(cand) if model_record(S, t) is not None]
    if not covered:
        return list(enumerate(cand))
    return [(k, float(cand[k])) for k in range(covered[0], covered[-1] + 1)]


def read_inputs(S, frames):
    """Input-level dicts of every file the frames need (and file 0 for the isobar levels), in parallel."""
    need = {0}
    for _, t in frames:
        i0, i1, _ = bracket(S.file_times, t)
        need |= {i0, i1}
    args = [(i, S.files[i], S.vint) for i in sorted(need)]
    with Pool(min(INPUT_NPROC, len(args))) as pool:
        return dict(pool.imap_unordered(read_input_levels, args))


def isobar_levels(S, first):
    """Fixed isobar levels per plotted level from the smoothed first input file, shared by both rows."""
    lo_pct, hi_pct = ISOBAR_PERCENTILES
    pcl = []
    for j, (_, _, p, _, _) in enumerate(input_fields(first, S.surface_barbs)):
        ps = smooth_nan(p, S.smooth_cells[j])
        pcl.append(np.linspace(np.nanpercentile(ps, lo_pct), np.nanpercentile(ps, hi_pct), N_ISOBARS))
    return pcl


def render_settings(S, inputs):
    """What the render workers need: S without the input interpolation weights, plus the isobar levels."""
    return SimpleNamespace(**{k: v for k, v in vars(S).items() if k != "vint"}, pcl=isobar_levels(S, inputs[0]))


def frame_jobs(S, frames, inputs, outdir):
    """Render arguments per frame: the input row interpolated in time to the frame time."""
    for k, t in frames:
        i0, i1, w = bracket(S.file_times, t)
        lev = blend(inputs[i0], inputs[i1], w)
        label = utc_label(inputs[i0]["utc"], t - S.file_times[i0], S, t)
        yield k, t, input_fields(lev, S.surface_barbs), label, outdir, S


def draw_sponge(ax, G, sp):
    """dyn_overview's absorber inner-edge lines, kept above the barbs."""
    first = len(ax.lines)
    shade_sponges_map(ax, G.xkm, G.ykm, sp)
    for line in ax.lines[first:]:
        line.set_zorder(SPONGE_ZORDER)


def draw_panel(ax, fields, j, letter, terrain, S):
    """Wind speed, isobars, terrain line, barbs (low level) or arrows, absorber edge and labels."""
    G = S.geometry
    label = S.levels[j][0]
    u, v, p, ub, vb = fields
    pm = ax.pcolormesh(G.xkm, G.ykm, np.hypot(u, v).T, cmap=LEVEL_CMAPS[j], vmin=S.vmin[j], vmax=S.vmax[j],
                       shading="auto", rasterized=True)
    cs = ax.contour(G.xkm, G.ykm, smooth_nan(p, S.smooth_cells[j]).T, levels=S.pcl[j], colors="k",
                    linewidths=0.5, zorder=3)
    if j == 0:
        ax.clabel(cs, cs.levels[::2], fmt="%.0f", fontsize=6)
    if S.site is not None:
        name, (xs, ys) = S.site
        ax.plot(xs, ys, marker="x", ms=11, mew=2.4, color="red", zorder=6)
        ax.text(xs + SITE_LABEL_DX_KM, ys, name, color="red", weight="bold", fontsize=10,
                va="center", ha="left", zorder=6)
    ax.contour(G.xkm, G.ykm, terrain.T, levels=[1.0], colors="0.25", linewidths=0.6, zorder=3.2)
    s = S.barb_stride
    if j == 0:
        ax.barbs(G.xkm[::s], G.ykm[::s], ub[::s, ::s].T, vb[::s, ::s].T, length=4.6, linewidth=0.45,
                 zorder=4)
    else:
        ax.quiver(G.xkm[::s], G.ykm[::s], ub[::s, ::s].T, vb[::s, ::s].T, scale=QUIVER_SCALE,
                  width=0.0022, zorder=4)
    draw_sponge(ax, G, S.sponge)
    ax.set_aspect("equal")
    ax.set_xlim(G.xkm[0], G.xkm[-1])
    ax.set_ylim(G.ykm[0], G.ykm[-1])
    if S.tick_step_km is not None:
        ax.xaxis.set_major_locator(MultipleLocator(S.tick_step_km))
        ax.yaxis.set_major_locator(MultipleLocator(S.tick_step_km))
    zorder = LABEL_ZORDER if S.labels_over_vectors else None
    ax.annotate(letter, xy=(1, 1), xycoords="axes fraction", xytext=(-LETTER_PAD_PT, -LETTER_PAD_PT),
                textcoords="offset points", ha="right", va="top", weight="bold", bbox=BOX_CIR,
                zorder=zorder)
    ax.text(*LABEL_XY, label, transform=ax.transAxes, ha="left", va="top", bbox=BOX_RND, zorder=zorder)
    return pm


def draw_empty(ax, G):
    """Grey placeholder for a time the run does not cover."""
    ax.set_aspect("equal")
    ax.set_xlim(G.xkm[0], G.xkm[-1])
    ax.set_ylim(G.ykm[0], G.ykm[-1])
    ax.set_facecolor("0.94")
    ax.text(0.5, 0.5, "no model output", transform=ax.transAxes, ha="center", va="center",
            color="0.4", fontsize=13)


def render_frame(args):
    """Render and save one six-panel frame; args from frame_jobs."""
    k, t, inp, utc, outdir, S = args
    it = model_record(S, t)
    outp = None if it is None else with_retries(read_model_levels, S, it)
    fig, axs = plt.subplots(2, 3, figsize=plt_helper.macro_block_figsize(*S.figsize_in, FIG_DPI),
                            sharex=True, sharey=True, layout="constrained")
    for j in range(len(S.levels)):
        pm = draw_panel(axs[0, j], inp[j], j, "abc"[j], S.geometry.orog, S)
        if outp is not None:
            draw_panel(axs[1, j], outp[j], j, "def"[j], S.orog_out, S)
        else:
            draw_empty(axs[1, j], S.geometry)
        axs[1, j].set_xlabel("x / km")
        cb = fig.colorbar(pm, ax=list(axs[:, j]), location="bottom", fraction=0.035, pad=0.01,
                          shrink=0.9, extend="both" if S.vmin[j] > 0 else "max")
        cb.set_label(r"$|\mathbf{v}_h|$ / m$\,$s$^{-1}$")
    axs[0, 0].set_ylabel("y / km")
    axs[1, 0].set_ylabel("y / km")
    axs[0, 0].text(0.5, 0.965, f"{utc.replace('T', '  ')} UTC", transform=axs[0, 0].transAxes,
                   ha="center", va="top", bbox=BOX_RND, zorder=LABEL_ZORDER)
    for row, text in enumerate(S.row_labels):
        axs[row, 0].text(0.035, 0.035, text, transform=axs[row, 0].transAxes, ha="left", va="bottom",
                         bbox=BOX_RND, zorder=LABEL_ZORDER)
    fig.savefig(f"{outdir}/frame_{k:03d}.png", dpi=FIG_DPI)
    plt.close(fig)
    print(f"frame {k}: {utc}" + ("" if outp is not None else "  (no output)"), flush=True)
    return k


def render_frames(S, frames, outdir):
    """Read the needed input files once, then render the frames in parallel."""
    inputs = read_inputs(S, frames)
    R = render_settings(S, inputs)
    jobs = frame_jobs(R, frames, inputs, outdir)
    if len(frames) == 1:
        render_frame(next(jobs))
        return
    with Pool(min(RENDER_NPROC, len(frames))) as pool:
        for _ in pool.imap_unordered(render_frame, jobs):
            pass


def main():
    """anim_input_levels.py SIM [notest] [--region=KEY]: newest covered frame, or all frames + mp4."""
    sim = sys.argv[1]
    full = "notest" in sys.argv[2:]
    region = next((a.split("=", 1)[1] for a in sys.argv[2:] if a.startswith("--region=")), None)
    tag = "" if region is None else f"_{region}"
    outdir = plt_helper.post_dir(sim, f"input_levels{tag}_{sim}")
    S = with_retries(run_settings, sim, region)
    sp = S.sponge
    print(f"[i] {sim}: {len(S.files)} input files every {S.input_dt:.0f} s from t = {S.file_times[0]:.0f} s, "
          f"frames every {S.frame_dt:.0f} s, {S.records.size} complete output records up to "
          f"t = {S.times[S.records[-1]]:.0f} s; sponges wx={sp['wx'] / 1e3:.0f} km, wy={sp['wy'] / 1e3:.0f} km",
          flush=True)
    frames = frame_list(S)
    if not full:
        frames = frames[-1:]
    else:
        for f in glob.glob(f"{outdir}/*.png") + glob.glob(f"{outdir}/*.mp4"):
            os.remove(f)
    print(f"[i] rendering {len(frames)} frame(s) into {outdir}", flush=True)
    render_frames(S, frames, outdir)
    if full:
        plt_helper.create_animation(outdir, fps=FPS)


if __name__ == "__main__":
    main()
