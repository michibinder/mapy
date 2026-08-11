"""Animate the ERA5+JAWARA nest INPUT files against the PMAP OUTPUT z-slices.

6-panel figure (2 rows x 3 columns), one frame per hourly input file -> mp4:
top row    = transient-BC input files (input_0..N.nc), interpolated to
             3 / 40 / 80 km geometric altitude;
bottom row = the simulation's slices_z.nc at the same altitudes and the
             nearest output time (blank when the run does not cover the hour).
Per panel: wind-speed shading + geopotential-analog pressure contours +
wind vectors (surface barbs on the 3 km column) and a red cross at the CORAL
lidar site. Purpose: compare the eastward-propagating synoptic low in the
forcing with what the free-running interior does.

NB the input row masks terrain above 3 km (geometric interpolation); the
output 3 km slice is terrain-following below the 10 km hybrid transition,
so it is gap-free but sits above 3 km over high orography (with SHOW_LOW the
low search there skips columns with orog > OROG_MASK_M).

Usage:  post-venv python anim_input_levels.py [SIM] [test]
        SIM default darwin_240718_era5_4km_beta_iles (pass the sam runs explicitly,
        e.g. sam_dear_moist_21utc_z120_aniso); "test" renders only
        the first output-covered frame.  The input directory and the sponge
        width are read from the run's own config snapshot (both absorber schemas
        are handled: new `xbnd_nwidth`*dx and old `widthx`).
"""
import os
import glob
import sys
from pathlib import Path
import numpy as np
import xarray as xr
import yaml
from scipy.ndimage import gaussian_filter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from cmcrameri import cm as cmc

SRC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC)
import plt_helper
plt.style.use(f"{SRC}/latex_default.mplstyle")

SIM = sys.argv[1] if len(sys.argv) > 1 else "darwin_240718_era5_4km_beta_iles"
TEST = "test" in sys.argv[2:]

ON_JUPITER = Path("/e/project1/gwturb").is_dir()
RUNDIR = "/e/scratch/gwturb/binder5" if ON_JUPITER else "/scratch/b/b309199"
OUTBASE = ("/e/project1/gwturb/binder5" if ON_JUPITER else "/work/bd0620/b309199") + "/mapy/data/pmap-animations"

P00, CP, RD = 1.0e5, 1004.0, 287.05
NZLOW = 60
SPONGE = {"wx": 600.0, "wy": 600.0}  # lateral absorber widths / km (config overrides)
SPONGE_COLOR = "black"               # inner-edge line, as in dyn_overview.py
SPONGE_LW = 1.0
SPONGE_LS = (0, (1, 1.4))
BARB_STRIDE = 52
MAX_DT_S = 300.0
OROG_MASK_M = 1000.0
CORAL_XY_KM = (0.0, 0.0)  # the era5 4 km grids are centred on the lidar
SHOW_LOW = False          # True -> also track the interior pressure minimum ("L")


def run_config(sim):
    """The run's config snapshot (any yml in the run dir carrying the grid)."""
    for f in sorted(glob.glob(f"{RUNDIR}/{sim}/*.yml")):
        try:
            c = yaml.safe_load(open(f))
        except Exception:
            continue
        if isinstance(c, dict) and "time_dependent_bc" in c:
            return c
    return {}


CFG = run_config(SIM)
IN = CFG.get("time_dependent_bc", {}).get("input_directory")
if IN is None:
    sys.exit(f"no time_dependent_bc.input_directory in {RUNDIR}/{SIM}/*.yml")
ABS = CFG.get("absorber", {})
if "xbnd_nwidth" in ABS or "ybnd_nwidth" in ABS:  # real_cases schema: width in cells
    dx = (float(CFG["xmax"]) - float(CFG["xmin"])) / (int(CFG["nx"]) - 1)
    dy = (float(CFG["ymax"]) - float(CFG["ymin"])) / (int(CFG["ny"]) - 1)
    SPONGE = {"wx": float(ABS.get("xbnd_nwidth", 0)) * dx / 1e3,
              "wy": float(ABS.get("ybnd_nwidth", 0)) * dy / 1e3}
elif "widthx" in ABS or "widthy" in ABS:
    SPONGE = {"wx": float(ABS.get("widthx", 0.0)) / 1e3,
              "wy": float(ABS.get("widthy", 0.0)) / 1e3}
print(f"[i] sponges: wx={SPONGE['wx']:.0f} km, wy={SPONGE['wy']:.0f} km")

FILES = sorted(glob.glob(f"{IN}/input_*.nc"),
               key=lambda f: int(f.split("_")[-1].split(".")[0]))
SLICES = f"{RUNDIR}/{SIM}/slices_z.nc"
FIG_DPI = 130
OUT = f"{OUTBASE}/{SIM}_inputlev"
os.makedirs(OUT, exist_ok=True)

LEVELS = [  # (label, height m, cmap, vmax, is_low_level, smooth_sigma_cells)
    (r"$z=3$ km",  3000.0,  cmc.tokyo,  40.0,  True,  8.0),
    (r"$z=40$ km", 40000.0, cmc.batlow, 130.0, False, 10.0),
    (r"$z=80$ km", 80000.0, cmc.batlow, 130.0, False, 10.0),
]
TAGS = ["3km", "40km", "80km"]
SIG = {tag: lev[5] for tag, lev in zip(TAGS, LEVELS)}

def press(exner):
    return P00 * np.power(exner, CP / RD)

def smooth_nan(a, sigma):
    """Gaussian smooth, NaN-aware, keeping the original NaN mask."""
    m = np.isfinite(a).astype("float32")
    a0 = np.where(np.isfinite(a), a, 0.0).astype("float32")
    out = gaussian_filter(a0, sigma) / np.maximum(gaussian_filter(m, sigma), 1e-6)
    out[m < 0.5] = np.nan
    return out

# ---- input grid + vertical interpolation weights (identical across files) ----
d0 = xr.open_dataset(FILES[0], decode_times=False)
xkm = d0.x.values / 1e3
ykm = d0.y.values / 1e3
orog = d0.zcr.isel(z=0).values  # (nx,ny)
zslab = d0.zcr.isel(z=slice(0, NZLOW)).values.astype("float32")  # (nx,ny,NZLOW)
zcol = d0.zcr.isel(x=0, y=0).values  # ocean column -> free-atmosphere heights

# per-column bracket for the 3 km surface
H3 = 3000.0
above = zslab >= H3
has = above.any(axis=2)
k1 = np.clip(np.argmax(above, axis=2), 1, NZLOW - 1)
k0 = k1 - 1
z0 = np.take_along_axis(zslab, k0[..., None], axis=2)[..., 0]
z1 = np.take_along_axis(zslab, k1[..., None], axis=2)[..., 0]
w3 = ((H3 - z0) / (z1 - z0)).astype("float32")
mask3 = (~has) | (zslab[:, :, 0] >= H3)
d0.close()

def interp3(fslab):
    f0 = np.take_along_axis(fslab, k0[..., None], axis=2)[..., 0]
    f1 = np.take_along_axis(fslab, k1[..., None], axis=2)[..., 0]
    out = f0 * (1 - w3) + f1 * w3
    out[mask3] = np.nan
    return out

def read_input_frame(fn):
    ds = xr.open_dataset(fn, decode_times=False)
    us = ds.uvelx.isel(time=0)
    vs = ds.uvely.isel(time=0)
    es = ds.exner_total.isel(time=0)
    u3 = interp3(us.isel(z=slice(0, NZLOW)).values.astype("float32"))
    v3 = interp3(vs.isel(z=slice(0, NZLOW)).values.astype("float32"))
    p3 = press(interp3(es.isel(z=slice(0, NZLOW)).values.astype("float32"))) / 100.0
    usurf = us.isel(z=0).values
    vsurf = vs.isel(z=0).values
    out = {"3km": (u3, v3, p3, usurf, vsurf)}
    for tag, k in kin.items():
        u = us.isel(z=k).values
        v = vs.isel(z=k).values
        p = press(es.isel(z=k).values) / 100.0
        out[tag] = (u, v, p, u, v)
    tutc = ds.attrs.get("valid_time_utc", os.path.basename(fn))
    ds.close()
    return out, tutc

# ---- output slices (z levels are true geometric altitudes over ocean) ----
dsl = xr.open_dataset(SLICES, decode_times=False)
tout = dsl.time.values.astype("float64")
tout_ok = np.isfinite(tout)
zsl = dsl.z.values
kz = {tag: int(np.abs(zsl - lev[1]).argmin()) for tag, lev in zip(TAGS, LEVELS)}
kz0 = int(np.abs(zsl).argmin())

# The upper columns are pinned to whatever the run actually wrote: output z
# grids differ per case (the darwin family stops at 60 km, sam_180616 reaches
# 100 km).  Snap the requested altitudes to the nearest output level, relabel,
# and use the snapped height for the input row too, so both rows stay at the
# same altitude instead of the panel quietly lying about it.
for j in range(1, len(LEVELS)):
    label, H, cmap, vmax, is_low, sigma = LEVELS[j]
    Hout = float(zsl[kz[TAGS[j]]])
    if abs(Hout - H) > 500.0:
        print(f"[i]  {TAGS[j]}: no output level at {H/1e3:.0f} km, "
              f"using the nearest one at {Hout/1e3:.1f} km")
        LEVELS[j] = (rf"$z={Hout/1e3:.0f}$ km", Hout, cmap, vmax, is_low, sigma)

# input-file indices for the (uniform) upper levels, at the snapped altitudes
kin = {tag: int(np.abs(zcol - lev[1]).argmin()) for tag, lev in zip(TAGS[1:], LEVELS[1:])}
it0 = int(np.argmax(tout_ok))
orog_out = dsl.zcr.isel(time=it0, z=kz0).values  # (nx,ny)

# the input directory usually spans more hours than the run: keep only the
# frames from the first to the last one the output covers (interior gaps stay
# and are drawn as "no model output")
covered = [i for i in range(len(FILES))
           if np.min(np.where(tout_ok, np.abs(tout - i * 3600.0), np.inf)) <= MAX_DT_S]
if covered:
    FRAMES = list(range(covered[0], covered[-1] + 1))
else:
    FRAMES = list(range(len(FILES)))

def read_output_frame(tmodel):
    """Nearest output record to model time tmodel [s], or None if uncovered."""
    dt = np.where(tout_ok, np.abs(tout - tmodel), np.inf)
    i = int(np.argmin(dt))
    if dt[i] > MAX_DT_S:
        return None
    out = {}
    for tag in TAGS:
        u = dsl.uvelx.isel(time=i, z=kz[tag]).values
        v = dsl.uvely.isel(time=i, z=kz[tag]).values
        p = press(dsl.exner_total.isel(time=i, z=kz[tag]).values) / 100.0
        if tag == "3km":
            ub = dsl.uvelx.isel(time=i, z=kz0).values
            vb = dsl.uvely.isel(time=i, z=kz0).values
        else:
            ub, vb = u, v
        out[tag] = (u, v, p, ub, vb)
    return out

# interior (non-sponge) mask, for locating the low centre
xin = (xkm >= xkm[0] + SPONGE["wx"]) & (xkm <= xkm[-1] - SPONGE["wx"])
yin = (ykm >= ykm[0] + SPONGE["wy"]) & (ykm <= ykm[-1] - SPONGE["wy"])
interior2d = np.outer(xin, yin)  # (nx,ny)

# fixed pressure-contour levels per altitude, from the smoothed first input
# frame -- shared by both rows so the isobars stay comparable
f0d, _ = read_input_frame(FILES[0])
pcl = {}
for tag, (_, _, p, *_) in f0d.items():
    ps = smooth_nan(p, SIG[tag])
    lo, hi = np.nanpercentile(ps, 3), np.nanpercentile(ps, 97)
    pcl[tag] = np.linspace(lo, hi, 13)

def draw_sponge(ax):
    """Thin dotted line along the lateral absorber's inner edge (as in dyn_overview)."""
    kw = dict(color=SPONGE_COLOR, lw=SPONGE_LW, ls=SPONGE_LS, zorder=5,
              solid_capstyle="butt")
    wx, wy = SPONGE["wx"], SPONGE["wy"]
    x0, x1, y0, y1 = xkm[0], xkm[-1], ykm[0], ykm[-1]
    xin0, xin1, yin0, yin1 = x0 + wx, x1 - wx, y0 + wy, y1 - wy
    ya, yb = (yin0, yin1) if wy > 0 else (y0, y1)
    xa, xb = (xin0, xin1) if wx > 0 else (x0, x1)
    if wx > 0:
        ax.plot([xin0, xin0], [ya, yb], **kw)
        ax.plot([xin1, xin1], [ya, yb], **kw)
    if wy > 0:
        ax.plot([xa, xb], [yin0, yin0], **kw)
        ax.plot([xa, xb], [yin1, yin1], **kw)

def draw_panel(ax, fields, lev, tag, letter, terrain, low_extra_mask=None):
    label, H, cmap, vmax, is_low, sigma = lev
    u, v, p, ub, vb = fields
    spd = np.hypot(u, v)
    psm = smooth_nan(p, sigma)
    pm = ax.pcolormesh(xkm, ykm, spd.T, cmap=cmap, vmin=0, vmax=vmax,
                       shading="auto", rasterized=True)
    cs = ax.contour(xkm, ykm, psm.T, levels=pcl[tag], colors="k",
                    linewidths=0.5, zorder=3)
    if is_low:
        ax.clabel(cs, cs.levels[::2], fmt="%.0f", fontsize=6)
        if SHOW_LOW:
            search = interior2d if low_extra_mask is None else interior2d & low_extra_mask
            masked = np.where(search, psm, np.nan)
            if np.isfinite(masked).any():
                ix, iy = np.unravel_index(np.nanargmin(masked), masked.shape)
                ax.plot(xkm[ix], ykm[iy], marker="x", ms=11, mew=2.4,
                        color="red", zorder=6)
                ax.text(xkm[ix] + 55, ykm[iy], "L", color="red", weight="bold",
                        fontsize=15, va="center", ha="left", zorder=6)
    ax.plot(*CORAL_XY_KM, marker="x", ms=11, mew=2.4, color="red", zorder=6)
    ax.text(CORAL_XY_KM[0] + 110, CORAL_XY_KM[1], "CORAL", color="red",
            weight="bold", fontsize=10, va="center", ha="left", zorder=6)
    ax.contour(xkm, ykm, terrain.T, levels=[1.0], colors="0.25",
               linewidths=0.6, zorder=3.2)
    S = BARB_STRIDE
    if is_low:
        ax.barbs(xkm[::S], ykm[::S], ub[::S, ::S].T, vb[::S, ::S].T,
                 length=4.6, linewidth=0.45, zorder=4)
    else:
        ax.quiver(xkm[::S], ykm[::S], ub[::S, ::S].T, vb[::S, ::S].T,
                  scale=2200, width=0.0022, zorder=4)
    draw_sponge(ax)
    ax.set_aspect("equal")
    ax.set_xlim(xkm[0], xkm[-1])
    ax.set_ylim(ykm[0], ykm[-1])
    ax.annotate(letter, xy=(1, 1), xycoords="axes fraction",
                xytext=(-8, -8), textcoords="offset points",
                ha="right", va="top", weight="bold",
                bbox={"boxstyle": "circle", "lw": 0.67,
                      "facecolor": "white", "edgecolor": "black"})
    ax.text(0.035, 0.965, label, transform=ax.transAxes,
            ha="left", va="top", bbox={"boxstyle": "round", "lw": 0.67,
                                       "facecolor": "white", "edgecolor": "black"})
    return pm

LABEL_BOX = {"boxstyle": "round", "lw": 0.67, "facecolor": "white",
             "edgecolor": "black"}

def render_frame(iframe, fn):
    inp, tutc = read_input_frame(fn)
    outp = read_output_frame(iframe * 3600.0)
    fig, axs = plt.subplots(2, 3, figsize=plt_helper.macro_block_figsize(16.5, 10.2, FIG_DPI),
                            sharex=True, sharey=True, layout="constrained")
    for j, (lev, tag) in enumerate(zip(LEVELS, TAGS)):
        pm = draw_panel(axs[0, j], inp[tag], lev, tag, "abc"[j], orog)
        if outp is not None:
            draw_panel(axs[1, j], outp[tag], lev, tag, "def"[j],
                       orog_out, low_extra_mask=(orog_out < OROG_MASK_M))
        else:
            axs[1, j].set_aspect("equal")
            axs[1, j].set_xlim(xkm[0], xkm[-1])
            axs[1, j].set_ylim(ykm[0], ykm[-1])
            axs[1, j].set_facecolor("0.94")
            axs[1, j].text(0.5, 0.5, "no model output", transform=axs[1, j].transAxes,
                           ha="center", va="center", color="0.4", fontsize=13)
        axs[1, j].set_xlabel("x / km")
        cb = fig.colorbar(pm, ax=list(axs[:, j]), location="bottom",
                          fraction=0.035, pad=0.01, shrink=0.9, extend="max")
        cb.set_label(r"$|\mathbf{v}_h|$ / m$\,$s$^{-1}$")
    axs[0, 0].set_ylabel("y / km")
    axs[1, 0].set_ylabel("y / km")
    axs[0, 0].text(0.5, 0.965, f"{tutc.replace('T', '  ')} UTC",
                   transform=axs[0, 0].transAxes, ha="center", va="top",
                   bbox=LABEL_BOX, zorder=6)
    axs[0, 0].text(0.035, 0.035, "input", transform=axs[0, 0].transAxes,
                   ha="left", va="bottom", bbox=LABEL_BOX, zorder=6)
    axs[1, 0].text(0.035, 0.035, "PMAP", transform=axs[1, 0].transAxes,
                   ha="left", va="bottom", bbox=LABEL_BOX, zorder=6)
    fig.savefig(f"{OUT}/frame_{iframe:03d}.png", dpi=FIG_DPI)
    plt.close(fig)
    print(f"frame {iframe}: {tutc}" + ("" if outp is not None else "  (no output)"))

if TEST:
    i = covered[0] if covered else 0
    render_frame(i, FILES[i])
    print("TEST ->", f"{OUT}/frame_{i:03d}.png")
    sys.exit(0)

for f in glob.glob(f"{OUT}/*.png"):
    os.remove(f)
for iframe in FRAMES:
    render_frame(iframe, FILES[iframe])

for f in glob.glob(f"{OUT}/*.mp4"):
    os.remove(f)
plt_helper.create_animation(OUT, f"anime_inputlev_{SIM}.mp4", fps=2)
print("DONE ->", f"{OUT}/anime_inputlev_{SIM}.mp4")
