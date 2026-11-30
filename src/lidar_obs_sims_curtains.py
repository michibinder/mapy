#!/usr/bin/env python
"""Ten-panel forcing/model/measurement curtain comparison at the CORAL lidar.

Columns (left to right), letters a-e (top row) / f-j (bottom row):
  a/e : ERA5(+JAWARA) INPUT to the big brother, virtual lidar at CORAL.  Hourly
        transient-BC files (input_*.nc) of the run's own input directory -- the
        forcing has no resolved waves by construction, it is shown to document
        what the simulation was fed.
  b/f : big-brother run (4 km), virtual lidar at CORAL (slices_x, x=0 / y=0)
  c/g : child run (800 m nest), same virtual lidar -- left empty with a note
        while the run does not exist / has written nothing yet
  d/h : CORAL measurement (mapy/data/coral/<stamp>_<res>.nc)
  e   : PROFILES at one instant (narrower column, same altitude axis): T(z) of all four
        sources.  The instant defaults to the centre of the case window (03 UTC for
        sam_180616), is settable on the command line and is marked by the dashed cursor
        in a-d/f-i; every source contributes its record nearest to it (printed to stdout).
  j   : u (solid) and v (dashed) of the three model sources at the same instant -- the
        quantity CORAL cannot provide, and the background that sets the critical levels
        behind the T' curtains.

Rows: absolute temperature (top) and the temperature perturbation T' from a vertical
Butterworth filter with 20 km cutoff (bottom, same filter as lidar_processor.calculate_primes),
so only the wave part remains.

The input/model columns are box-car averaged to the effective resolution of the CORAL product
in use (T<t>Z<dz> -> <t> min x <dz> m running mean, as in lidar_obs_model_compare) BEFORE the
T' filter, so all four sources are compared at the same resolution; the temporal average is
skipped where the slices cadence is already coarser than the measurement window.  CLI "raw"
shows the model at its native resolution instead.

All panels share one UTC time axis (model curtains cover only their simulated hours;
model time 0 comes from the run's `reftime`, falling back to the case default).
The two colorbars sit horizontally level with panel e's (top) x axis: temperature centred
over the a|b column pair, T' over c|d, both with ticks and label above the bar.

The measurement resolution defaults to the 15 min / 900 m product (T15Z900), which
integrates longer and therefore reaches higher than the 2 min one; the script falls
back to whatever variant of that night exists (T2Z900, T60Z900).

"offsets" repeats the whole figure for four more virtual-lidar positions, OFFSET_KM (32 km
by default, or a "<N>km" CLI token such as "20km") left / right / up / down of CORAL (x offsets come from the xz slice slices_y, y offsets from the
yz slice slices_x), and prints how far each moved column drifts from the one at CORAL
(RMS dT, T' rms, correlation of the T' curtains over the plotted band).  The measurement
does not move, so panels d/i stay identical.

Run on JUPITER (site-aware paths also resolve on Levante):
    module load Stages/2026 GCC Python/3.13.5 netCDF
    cd .../mapy/src && .../venvs/post-venv/bin/python lidar_obs_sims_curtains.py \
        [CASE] [t2|t15|t60] [HH | HH:MM | ISO stamp] [offsets] [<N>km] [raw]
    CASE: sam_180616 (default) | darwin_240718
"""

import datetime as dt
import glob
import re
import sys
from pathlib import Path

import numpy as np
import xarray as xr
import yaml
from scipy.ndimage import uniform_filter1d

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D

import cmaps
from plt_helper import obs_resolution
from filter import butterworth_filter

HERE = Path(__file__).resolve().parent
plt.style.use(HERE / "latex_default.mplstyle")

ON_JUPITER = Path("/e/project1/gwturb").is_dir()
WORK = Path("/e/project1/gwturb/binder5") if ON_JUPITER else Path("/work/bd0620/b309199")
SCRATCH = Path("/e/scratch/gwturb/binder5") if ON_JUPITER else Path("/scratch/b/b309199")
CORAL_DIR = WORK / "mapy/data/coral"

# 15 min integration reaches higher up than the 2 min one -> default; the rest are fallbacks
OBS_RES = {"t15": "T15Z900", "t2": "T2Z900", "t60": "T60Z900"}
OBS_RES_ORDER = ("T15Z900", "T2Z900", "T60Z900")

CASES = {
    "sam_180616": {
        "obs_stamp": "20180616-2101",                    # night 16 -> 17 June 2018
        "t0_utc": dt.datetime(2018, 6, 16, 21, 0),       # fallback if the run has no reftime
        "big_brother": ("PMAP 4 km (big brother)", SCRATCH / "sam_dear_moist_21utc"),
        # the chained child writes to the rpmap jobname dir, not the config name
        "child": ("PMAP 800 m (child)", SCRATCH / "sam_800m_21utc"),
        "xlim_utc": (dt.datetime(2018, 6, 16, 21, 0), dt.datetime(2018, 6, 17, 9, 0)),
        "out": "coral_obs_sims_curtains_180616.png",
    },
    # Same night, big brother WITH molecular viscosity (diffusion.molecular_viscosity: True).
    # No 800 m child was nested in this bb -- sam_800m_21utc belongs to the control run above,
    # so the child column stays empty here rather than showing a control-driven nest.
    "sam_180616_mv": {
        "obs_stamp": "20180616-2101",
        "t0_utc": dt.datetime(2018, 6, 16, 21, 0),
        "big_brother": ("PMAP 4 km (big brother, mol. visc.)", SCRATCH / "sam_dear_moist_21utc_mv"),
        "child": ("PMAP 800 m (child)", SCRATCH / "sam_800m_21utc_mv"),
        "xlim_utc": (dt.datetime(2018, 6, 16, 21, 0), dt.datetime(2018, 6, 17, 9, 0)),
        "out": "coral_obs_sims_curtains_180616_mv.png",
    },
    # ---- 2026-08-04/05 z120 campaign: five big brothers on the SAME grid (zmax 120 km,
    # nz 541, sponge base + stretching onset 95 km) and the SAME known-good base physics
    # (top_tscale 150, from_file ambient), differing by ONE ingredient each. Three completed
    # the full 12 h; both molecular-viscosity variants died at ~9h50m. The child column is
    # deliberately left empty (points at a nonexistent dir) so these compare bb vs obs only.
    "sam_z120": {
        "obs_stamp": "20180616-2101",
        "t0_utc": dt.datetime(2018, 6, 16, 21, 0),
        "big_brother": ("PMAP 4 km bb (z120 control, imex 0.5)", SCRATCH / "sam_dear_moist_21utc_z120"),
        "child": ("PMAP 800 m (child)", SCRATCH / "_no_child_for_this_bb"),
        "xlim_utc": (dt.datetime(2018, 6, 16, 21, 0), dt.datetime(2018, 6, 17, 9, 0)),
        "out": "coral_obs_sims_curtains_180616_sam_z120.png",
    },
    "sam_z120_mv": {
        "obs_stamp": "20180616-2101",
        "t0_utc": dt.datetime(2018, 6, 16, 21, 0),
        "big_brother": ("PMAP 4 km bb (z120 + molecular visc.)", SCRATCH / "sam_dear_moist_21utc_z120_mv"),
        "child": ("PMAP 800 m (child)", SCRATCH / "_no_child_for_this_bb"),
        "xlim_utc": (dt.datetime(2018, 6, 16, 21, 0), dt.datetime(2018, 6, 17, 9, 0)),
        "out": "coral_obs_sims_curtains_180616_sam_z120_mv.png",
    },
    "sam_z120_imex1": {
        "obs_stamp": "20180616-2101",
        "t0_utc": dt.datetime(2018, 6, 16, 21, 0),
        "big_brother": ("PMAP 4 km bb (z120, imex 1.0)", SCRATCH / "sam_dear_moist_21utc_z120_imex1"),
        "child": ("PMAP 800 m (child)", SCRATCH / "_no_child_for_this_bb"),
        "xlim_utc": (dt.datetime(2018, 6, 16, 21, 0), dt.datetime(2018, 6, 17, 9, 0)),
        "out": "coral_obs_sims_curtains_180616_sam_z120_imex1.png",
    },
    "sam_z120_aniso": {
        "obs_stamp": "20180616-2101",
        "t0_utc": dt.datetime(2018, 6, 16, 21, 0),
        "big_brother": ("PMAP 4 km bb (z120, anisotropic SGS)", SCRATCH / "sam_dear_moist_21utc_z120_aniso"),
        # the 800 m nest driven by THIS bb (job 1246708); it reached sim 9h35m of 11h40m
        # before a CFL abort, so its column ends ~06:35 UTC while the bb runs to 09:00
        "child": ("PMAP 800 m (child)", SCRATCH / "sam_800m_21utc_aniso"),
        "xlim_utc": (dt.datetime(2018, 6, 16, 21, 0), dt.datetime(2018, 6, 17, 9, 0)),
        "out": "coral_obs_sims_curtains_180616_sam_z120_aniso.png",
    },
    # 2026-08-06 wind-blend experiment: same aniso physics, but the BC inputs were built
    # with BLEND_M_WIND (30,50) km -- winds pure JAWARA above 50 km (+7..17 m/s at
    # 45-55 km vs the (40,60) set), mass fields unchanged. Single-variable test against
    # sam_z120_aniso of whether a stronger stratopause duct lets the mountain wave keep
    # its amplitude above 50 km (cf. background_vs_coral.py / wind_evolution_vs_input.py).
    "sam_z120_aniso_wb": {
        "obs_stamp": "20180616-2101",
        "t0_utc": dt.datetime(2018, 6, 16, 21, 0),
        "big_brother": ("PMAP 4 km bb (z120, aniso SGS, wind-blend)", SCRATCH / "sam_dear_moist_21utc_z120_aniso_wb"),
        "child": ("PMAP 800 m (child)", SCRATCH / "_no_child_for_this_bb"),
        "xlim_utc": (dt.datetime(2018, 6, 16, 21, 0), dt.datetime(2018, 6, 17, 9, 0)),
        "out": "coral_obs_sims_curtains_180616_sam_z120_aniso_wb.png",
    },
    # 2026-08-10 BLOCK-MEAN OROGRAPHY twin of sam_z120_aniso_wb (job 1301577). The GLO-90 DEM
    # had been coarsened by block MAXIMUM = an envelope orography (ridge cells 1555 -> 1271 m,
    # -18.3%; terrain amplitude ratio 0.74-0.80 in the wave-forcing bands), which put every
    # run at gravity-wave saturation already at 36-44 km where CORAL sits at 0.58-0.80. Its
    # own orography, z0 file and BC input set (zcr is terrain-following); physics identical,
    # including PMAP's DEFAULT Prandtl -- not the pri: 1.0 of the _pri1 member.
    "sam_z120_aniso_wb_meanorog": {
        "obs_stamp": "20180616-2101",
        "t0_utc": dt.datetime(2018, 6, 16, 21, 0),
        "big_brother": ("PMAP 4 km bb (aniso, wind-blend, block-mean orog)",
                        SCRATCH / "sam_dear_moist_21utc_z120_aniso_wb_meanorog"),
        "child": ("PMAP 800 m (child)", SCRATCH / "_no_child_for_this_bb"),
        "xlim_utc": (dt.datetime(2018, 6, 16, 21, 0), dt.datetime(2018, 6, 17, 9, 0)),
        "out": "coral_obs_sims_curtains_180616_sam_z120_aniso_wb_meanorog.png",
    },
    # 2026-08-09 z0 twin of sam_z120_aniso_wb (job 1293574): land roughness 0.5 -> 0.1 m, the
    # only config difference.  Tests the sign of the surface-stress response after the SGS set
    # showed that removing the drag entirely (nodiff vs iles) made the wave ~30% WEAKER, i.e.
    # the opposite of the textbook friction-damps-the-wave expectation.  If less stress really
    # means less forcing, this run should reduce the 44-48 km supersaturation that destroys the
    # duct and let more amplitude survive to the observed 56 km peak.
    "sam_z120_aniso_wb_z01": {
        "obs_stamp": "20180616-2101",
        "t0_utc": dt.datetime(2018, 6, 16, 21, 0),
        "big_brother": ("PMAP 4 km bb (aniso, wind-blend, z0 0.1 m)",
                        SCRATCH / "sam_dear_moist_21utc_z120_aniso_wb_z01"),
        "child": ("PMAP 800 m (child)", SCRATCH / "_no_child_for_this_bb"),
        "xlim_utc": (dt.datetime(2018, 6, 16, 21, 0), dt.datetime(2018, 6, 17, 9, 0)),
        "out": "coral_obs_sims_curtains_180616_sam_z120_aniso_wb_z01.png",
    },
    # Start-time ensemble members (2026-08-07): same aniso + wind-blend physics/inputs as
    # sam_z120_aniso_wb but initialised 6 h / 12 h later (17 Jun 03 / 09 UTC), to gauge how
    # much the initial file (forcing/tide phase + spin-up history) matters. NB the CORAL
    # night ends 09:11 UTC on the 17th: the 03 UTC member overlaps it for its first 6 h,
    # the 09 UTC member essentially not at all (its window ends when the NEXT night begins).
    "sam_z120_aniso_wb_03utc": {
        "obs_stamp": "20180616-2101",
        "t0_utc": dt.datetime(2018, 6, 17, 3, 0),
        "big_brother": ("PMAP 4 km bb (wind-blend, 03 UTC start)", SCRATCH / "sam_dear_moist_03utc_z120_aniso_wb"),
        "child": ("PMAP 800 m (child)", SCRATCH / "_no_child_for_this_bb"),
        "xlim_utc": (dt.datetime(2018, 6, 17, 3, 0), dt.datetime(2018, 6, 17, 15, 0)),
        "out": "coral_obs_sims_curtains_180616_sam_z120_aniso_wb_03utc.png",
    },
    "sam_z120_aniso_wb_09utc": {
        "obs_stamp": "20180616-2101",
        "t0_utc": dt.datetime(2018, 6, 17, 9, 0),
        "big_brother": ("PMAP 4 km bb (wind-blend, 09 UTC start)", SCRATCH / "sam_dear_moist_09utc_z120_aniso_wb"),
        "child": ("PMAP 800 m (child)", SCRATCH / "_no_child_for_this_bb"),
        "xlim_utc": (dt.datetime(2018, 6, 17, 9, 0), dt.datetime(2018, 6, 17, 21, 0)),
        "out": "coral_obs_sims_curtains_180616_sam_z120_aniso_wb_09utc.png",
    },
    "sam_z120_aniso_mv": {
        "obs_stamp": "20180616-2101",
        "t0_utc": dt.datetime(2018, 6, 16, 21, 0),
        "big_brother": ("PMAP 4 km bb (z120, aniso SGS + mol. visc.)", SCRATCH / "sam_dear_moist_21utc_z120_aniso_mv"),
        "child": ("PMAP 800 m (child)", SCRATCH / "_no_child_for_this_bb"),
        "xlim_utc": (dt.datetime(2018, 6, 16, 21, 0), dt.datetime(2018, 6, 17, 9, 0)),
        "out": "coral_obs_sims_curtains_180616_sam_z120_aniso_mv.png",
    },
    # ---- 2026-08-08 DIFFUSION SENSITIVITY SET on the wind-blend reference -----------------
    # All four are sam_z120_aniso_wb (job 1266042) with ONE ingredient changed; same grid,
    # same wblend BC inputs, same top_tscale 150 / imex 0.5 / from_file ambient.
    # Outcome: iso, iles and nodiff each COMPLETED the full 12 h; the molecular-viscosity
    # member died on CFL at sim 10h13m, so its curtain simply stops ~07:13 UTC.
    # No 800 m child is nested in any of them -> child column deliberately empty.
    "sam_z120_aniso_wb_mv": {
        "obs_stamp": "20180616-2101",
        "t0_utc": dt.datetime(2018, 6, 16, 21, 0),
        "big_brother": ("PMAP 4 km bb (wind-blend, aniso SGS + mol. visc.)", SCRATCH / "sam_dear_moist_21utc_z120_aniso_wb_mv"),
        "child": ("PMAP 800 m (child)", SCRATCH / "_no_child_for_this_bb"),
        "xlim_utc": (dt.datetime(2018, 6, 16, 21, 0), dt.datetime(2018, 6, 17, 9, 0)),
        "out": "coral_obs_sims_curtains_180616_sam_z120_aniso_wb_mv.png",
    },
    "sam_z120_iso_wb": {
        "obs_stamp": "20180616-2101",
        "t0_utc": dt.datetime(2018, 6, 16, 21, 0),
        "big_brother": ("PMAP 4 km bb (wind-blend, isotropic SGS)", SCRATCH / "sam_dear_moist_21utc_z120_iso_wb"),
        "child": ("PMAP 800 m (child)", SCRATCH / "_no_child_for_this_bb"),
        "xlim_utc": (dt.datetime(2018, 6, 16, 21, 0), dt.datetime(2018, 6, 17, 9, 0)),
        "out": "coral_obs_sims_curtains_180616_sam_z120_iso_wb.png",
    },
    # implicit LES: K = 0 everywhere (eddy_viscosity/ptke/background_viscosity False,
    # diffusion.constant 0.0) but diffusion.enabled stays True so the drag_law surface
    # stress is still applied. Only PPM's numerical dissipation acts on the cascade.
    "sam_z120_iles_wb": {
        "obs_stamp": "20180616-2101",
        "t0_utc": dt.datetime(2018, 6, 16, 21, 0),
        "big_brother": ("PMAP 4 km bb (wind-blend, implicit LES, drag on)", SCRATCH / "sam_dear_moist_21utc_z120_iles_wb"),
        "child": ("PMAP 800 m (child)", SCRATCH / "_no_child_for_this_bb"),
        "xlim_utc": (dt.datetime(2018, 6, 16, 21, 0), dt.datetime(2018, 6, 17, 9, 0)),
        "out": "coral_obs_sims_curtains_180616_sam_z120_iles_wb.png",
    },
    # diffusion.enabled: False -- the whole diffusion driver is gone, which ALSO removes
    # surface_layer() (no drag_law, z0 file unused). Pair with sam_z120_iles_wb: the
    # difference between the two is the surface-drag contribution alone.
    "sam_z120_nodiff_wb": {
        "obs_stamp": "20180616-2101",
        "t0_utc": dt.datetime(2018, 6, 16, 21, 0),
        "big_brother": ("PMAP 4 km bb (wind-blend, no diffusion, no surface drag)", SCRATCH / "sam_dear_moist_21utc_z120_nodiff_wb"),
        "child": ("PMAP 800 m (child)", SCRATCH / "_no_child_for_this_bb"),
        "xlim_utc": (dt.datetime(2018, 6, 16, 21, 0), dt.datetime(2018, 6, 17, 9, 0)),
        "out": "coral_obs_sims_curtains_180616_sam_z120_nodiff_wb.png",
    },
    # 2026-08-09/10 SGS thermal-diffusion test on the wind-blend reference: turbulence.pri
    # 3.0 -> 1.0, i.e. the Deardorff SGS mixes heat and momentum at the SAME rate instead of
    # heat up to 3x faster. `pri` was hardcoded in koefficient.py until 2026-08-09.
    # 2026-08-11, job 1307106: block-MEAN orography (as sam_z120_aniso_wb_meanorog) but fed
    # the b3050_sharp8s6 input set -- mass blend moved down to (30,50) to match the winds, and
    # a single Gaussian +8 K at 60 km / sigma 6 km added to the blended temperature before the
    # balance step. Purpose: JAWARA is nearly isothermal 55-70 km, which pins N^2 at the
    # dry-adiabatic floor; CORAL has a real stratopause at 59.9 km / 255.6 K. The correction
    # takes the N^2 contrast across it from 4% to 12.5% (CORAL 13%) and 55-65 km T from
    # 7.17 to 0.95 K RMS. Known cost: a -5.2 K lobe at 45.8 km from the (30,50) window.
    # NB this config also fixes the parent's `&infile`, which pointed at the block-MAX set.
    "sam_z120_meanorog_sharp": {
        "obs_stamp": "20180616-2101",
        "t0_utc": dt.datetime(2018, 6, 16, 21, 0),
        "big_brother": ("PMAP 4 km bb (mean orog, blend 30-50, sharp stratopause)",
                        SCRATCH / "sam_dear_moist_21utc_z120_aniso_meanorog_sharp"),
        "child": ("PMAP 800 m (child)", SCRATCH / "_no_child_for_this_bb"),
        "xlim_utc": (dt.datetime(2018, 6, 16, 21, 0), dt.datetime(2018, 6, 17, 9, 0)),
        "out": "coral_obs_sims_curtains_180616_sam_z120_meanorog_sharp.png",
    },
    "sam_z120_aniso_wb_pri1": {
        "obs_stamp": "20180616-2101",
        "t0_utc": dt.datetime(2018, 6, 16, 21, 0),
        "big_brother": ("PMAP 4 km bb (wind-blend, aniso SGS, pri 1.0)",
                        SCRATCH / "sam_dear_moist_21utc_z120_aniso_wb_pri1"),
        "child": ("PMAP 800 m (child)", SCRATCH / "_no_child_for_this_bb"),
        "xlim_utc": (dt.datetime(2018, 6, 16, 21, 0), dt.datetime(2018, 6, 17, 9, 0)),
        "out": "coral_obs_sims_curtains_180616_sam_z120_aniso_wb_pri1.png",
    },
    "darwin_240718": {
        "obs_stamp": "20240718-2136",
        "t0_utc": dt.datetime(2024, 7, 18, 20, 0),
        "big_brother": ("PMAP 4 km (big brother)", SCRATCH / "darwin_dear_moist"),
        "child": ("PMAP 800 m (child)", SCRATCH / "darwin_240718_800m_nest"),
        "xlim_utc": (dt.datetime(2024, 7, 18, 20, 0), dt.datetime(2024, 7, 19, 4, 0)),
        "out": "coral_obs_sims_curtains_240718.png",
    },
    # 2026-08-07 rerun of the darwin bb on dlr/real_cases (job 1279429, COMPLETED 8 h):
    # tke-deardorff-anisotropic + new-schema absorber (top_tscale 150) + the z90 STRETCHED
    # grid (nz 411, onset = sponge base = 70 km) with freshly built BC inputs on that grid
    # using BLEND_M_WIND (30,50). Three uniform-grid aniso attempts died from lid-adjacent
    # breaking; the grid coarsening above 70 km fixed it (sam z120 precedent). No child.
    "darwin_240718_aniso": {
        "obs_stamp": "20240718-2136",
        "t0_utc": dt.datetime(2024, 7, 18, 20, 0),
        "big_brother": ("PMAP 4 km bb (z90, aniso SGS, wind-blend)", SCRATCH / "darwin_dear_aniso"),
        # 400 m nest driven by THIS bb (job 1291257, COMPLETED the full 7h50m = the bb
        # cube's 47 x 600 s of valid coverage), physics matched to the parent
        "child": ("PMAP 400 m (child)", SCRATCH / "darwin_400m_nest_aniso"),
        "xlim_utc": (dt.datetime(2024, 7, 18, 20, 0), dt.datetime(2024, 7, 19, 4, 0)),
        "out": "coral_obs_sims_curtains_240718_aniso.png",
    },
}

VERT_CUTOFF_KM = 20.0        # vertical Butterworth cutoff wavelength
BW_ORDER = 5
DZ_UNIFORM_M = 100.0         # model profiles go on this uniform grid = CORAL's native 100 m
ZLIM_KM = (25.0, 80.0)

# Degrade the model/input columns to the effective resolution of the CORAL product in use
# (T<t>Z<dz>: <t> min temporal, <dz> m vertical running mean), the same box-car matching as
# lidar_obs_model_compare.resample_like_lidar -- otherwise the model panels show structure the
# lidar cannot resolve.  Temporal smoothing is skipped where the output cadence is already
# coarser than the window.  CLI "raw" turns the whole matching off.
MATCH_LIDAR_SAMPLING = True

# CLI "offsets": repeat the whole figure for virtual lidars moved off CORAL -- left/right
# along x (from the xz slice, slices_y) and down/up along y (from the yz slice, slices_x).
OFFSET_KM = 32.0   # default; override on the CLI with a "<N>km" token, e.g. "offsets 20km"
OFFSETS = [(0.0, 0.0), (-OFFSET_KM, 0.0), (OFFSET_KM, 0.0), (0.0, OFFSET_KM), (0.0, -OFFSET_KM)]

TEMP_CLIM = (190.0, 280.0)
TEMP_CMAP = "turbo"
PERT_CLIM = (-25.0, 25.0)
PERT_CMAP = cmaps.get_wave_cmap()
# colorbars: horizontal, level with panel e's x axis, centred on the a|b and c|d column pairs
CBAR_ROW_H = 0.09            # strip on top reserving room for their ticks and label
CBAR_HEIGHT_FRAC = 0.42      # bar height as a fraction of panel e's x-axis band
CBAR_WIDTH_FRAC = 0.56       # bar width as a fraction of its two-column span

# profile column (right): one clearly separated hue per source
PROF_COLORS = ("#009E73", "#0072B2", "#7B3FA0", "#E31A1C")   # input, bb, child, CORAL (red)
PROF_WIDTH = 0.85            # width of the profile column relative to a curtain column
PROF_LW = 1.1
CURSOR_KW = {"color": "black", "lw": 0.9, "ls": "--", "zorder": 5}

# panel-corner label placement (same convention as lidar_obs_model_compare.py)
XLBL, YPP = 0.03, 0.92
XPP = 1.0 - XLBL
XLET = XPP - 0.03          # panel letters (a, b, ...) sit slightly inside XPP
LABEL_BOX_ROUND = {"boxstyle": "round", "lw": 0.67, "facecolor": "white", "edgecolor": "black"}
LABEL_BOX_CIRCLE = {"boxstyle": "circle", "lw": 0.67, "facecolor": "white", "edgecolor": "black"}

FIGSIZE = (19.5, 9.4)
DPI = 150
OUTDIR = WORK / "mapy/data/figures"


def vertical_primes(temp, dz_m):
    """T' of a (time, z) field: vertical Butterworth, cutoff VERT_CUTOFF_KM (km-domain units)."""
    tprime, _ = butterworth_filter(temp, cutoff=1.0 / VERT_CUTOFF_KM,
                                   fs=1.0 / (dz_m / 1000.0), order=BW_ORDER, mode="both")
    return tprime


def run_config(rundir):
    """The run's config snapshot (the first yml in the run dir that carries the grid)."""
    for f in sorted(glob.glob(f"{rundir}/*.yml")):
        try:
            c = yaml.safe_load(open(f))
        except Exception:
            continue
        if isinstance(c, dict) and "nx" in c:
            return c
    return {}


def run_reftime(rundir, default):
    """UTC of model time 0 from the run's own config (`reftime`), else the case default.

    Runs whose yml predates the reftime entry carry PMAP's 2020-01-01 placeholder; any
    value that far from the case is not this night and gets ignored (the darwin ymls).
    """
    rt = run_config(rundir).get("reftime")
    if rt is None:
        return default
    iso = str(rt).strip().replace("Z", "").replace("+00:00", "").replace(" ", "T")
    t0 = dt.datetime.fromisoformat(iso)
    if abs((t0 - default).total_seconds()) > 30 * 86400.0:
        print(f"[i] {Path(rundir).name}: reftime {t0:%Y-%m-%d %H:%M} is not this case "
              f"(placeholder?), using {default:%Y-%m-%d %H:%M}")
        return default
    return t0


def find_obs(stamp, want):
    """The measurement file for one night, preferring `want` then the remaining products."""
    for res in (want,) + tuple(r for r in OBS_RES_ORDER if r != want):
        f = CORAL_DIR / f"{stamp}_{res}.nc"
        if f.exists():
            if res != want:
                print(f"[i] {want} not available for {stamp}, using {res}")
            return f, res
    raise SystemExit(f"no CORAL file {CORAL_DIR}/{stamp}_*.nc")


def load_obs(path):
    """CORAL absolute temperature: (times UTC, z m, T(time, z)) with the 0-fill set to NaN."""
    ds = xr.open_dataset(path, decode_times=False)
    unix_s = float(ds["time_offset"].values[0]) + np.asarray(ds["time"].values, float) / 1000.0
    z = (np.asarray(ds["altitude"].values, float)
         + float(ds["altitude_offset"].values[0]) + float(ds["station_height"].values[0]))
    temp = np.asarray(ds["temperature"].values, float)
    ds.close()
    temp = np.where(temp == 0.0, np.nan, temp)
    times = np.array([dt.datetime(1970, 1, 1) + dt.timedelta(seconds=float(s)) for s in unix_s])
    return times, z, temp


def to_uniform(fields, zcr):
    """Interpolate profiles from the terrain-following zcr onto a uniform DZ_UNIFORM_M grid
    (equidistant, as the Butterworth filter requires).

    `fields` maps a name to a (time, z) array (must contain "temp", whose finite points
    define the valid part of a column); returns (z uniform, dict of (time, z) arrays).
    """
    zu = np.arange(0.0, np.nanmax(zcr) + 1e-6, DZ_UNIFORM_M)
    out = {k: np.full((v.shape[0], zu.size), np.nan) for k, v in fields.items()}
    for it in range(fields["temp"].shape[0]):
        good = np.isfinite(fields["temp"][it]) & np.isfinite(zcr[it])
        if good.sum() >= 10:
            for k, v in fields.items():
                out[k][it] = np.interp(zu, zcr[it][good], v[it, good])
    return zu, out


def slices_file(rundir, off_km):
    """The slice that contains the wanted column: the yz slice (slices_x, CORAL's x plane)
    carries every y, the xz slice (slices_y, CORAL's y plane) carries every x."""
    return rundir / ("slices_y.nc" if abs(off_km[0]) > 0 else "slices_x.nc")


def column_index(ds, off_km):
    """Nearest (x, y) index pair to the offset position; a slice's singleton dim collapses
    to its only index on its own, so this works for both slices_x and slices_y."""
    return dict(x=int(np.argmin(np.abs(np.asarray(ds["x"].values, float) - off_km[0] * 1e3))),
                y=int(np.argmin(np.abs(np.asarray(ds["y"].values, float) - off_km[1] * 1e3))))


def load_virtual_lidar(slices_path, t0_utc, off_km=(0.0, 0.0)):
    """Virtual lidar of a run at CORAL + off_km, read from the slice that holds that column.

    Returns (times UTC, z m uniform, dict with T, u, v on (time, z)).  Half-written trailing
    records of a running/aborted run (NaN time, zero fields) come back dropped.
    """
    ds = xr.open_dataset(slices_path, decode_times=False)
    col = column_index(ds, off_km)
    print(f"{slices_path.parent.name} ({slices_path.name}): virtual lidar at "
          f"x = {float(ds['x'][col['x']]) / 1000.0:g} km, "
          f"y = {float(ds['y'][col['y']]) / 1000.0:g} km (CORAL = origin)")
    temp = (ds["theta_total"].isel(**col) * ds["exner_total"].isel(**col))
    temp = temp.transpose("time", "z").values
    fields = {"temp": temp,
              "u": ds["uvelx"].isel(**col).transpose("time", "z").values,
              "v": ds["uvely"].isel(**col).transpose("time", "z").values}
    zcr = ds["zcr"].isel(**col)
    zcr = zcr.transpose("time", "z").values if "time" in zcr.dims else \
        np.broadcast_to(np.asarray(zcr.values, float), temp.shape)
    seconds = np.asarray(ds["time"].values, float)
    ds.close()

    written = np.isfinite(seconds)                            # a running sim preallocates records
    seconds, zcr = seconds[written], zcr[written]             # (NaN time = not written)
    fields = {k: v[written] for k, v in fields.items()}
    fields["temp"] = np.where(fields["temp"] < 50.0, np.nan, fields["temp"])   # zero-filled -> NaN
    zu, uni = to_uniform(fields, zcr)
    times = np.array([t0_utc + dt.timedelta(seconds=float(s)) for s in seconds])
    keep = np.isfinite(uni["temp"]).any(axis=1)
    return times[keep], zu, {k: v[keep] for k, v in uni.items()}


def load_input_lidar(input_dir, off_km=(0.0, 0.0)):
    """Virtual lidar at CORAL + off_km from the hourly transient-BC input files (ERA5 + JAWARA).

    One column per input_*.nc; the timestamp is the file's own `valid_time_utc` attribute,
    so this is independent of the run's clock.
    """
    files = sorted(glob.glob(f"{input_dir}/input_*.nc"),
                   key=lambda f: int(f.split("_")[-1].split(".")[0]))
    if not files:
        return np.array([]), np.array([]), {}
    cols = {"temp": [], "u": [], "v": []}
    zcrs, times = [], []
    for k, fn in enumerate(files):
        ds = xr.open_dataset(fn, decode_times=False)
        if k == 0:
            col = column_index(ds, off_km)
            print(f"{Path(input_dir).name}: virtual lidar at "
                  f"x = {float(ds['x'][col['x']]) / 1000.0:g} km, "
                  f"y = {float(ds['y'][col['y']]) / 1000.0:g} km ({len(files)} hourly files)")
        t = (ds["theta_total"].isel(time=0, **col) * ds["exner_total"].isel(time=0, **col)).values
        u = ds["uvelx"].isel(time=0, **col).values
        v = ds["uvely"].isel(time=0, **col).values
        zcr = ds["zcr"].isel(**col)
        zcr = (zcr.isel(time=0) if "time" in zcr.dims else zcr).values
        stamp = ds.attrs.get("valid_time_utc")
        ds.close()
        if stamp is None:
            continue
        for key, val in (("temp", t), ("u", u), ("v", v)):
            cols[key].append(np.asarray(val, float))
        zcrs.append(np.asarray(zcr, float))
        times.append(dt.datetime.fromisoformat(str(stamp).replace("Z", "")))
    zu, uni = to_uniform({k: np.array(v) for k, v in cols.items()}, np.array(zcrs))
    return np.array(times), zu, uni


def match_lidar_sampling(src, res_t_s, res_z_m):
    """Box-car the model column to CORAL's effective resolution, on its own grid.

    Vertical: res_z_m / DZ_UNIFORM_M samples.  Temporal: res_t_s / output cadence samples,
    skipped when the run wrote its slices less often than the measurement integrates.
    """
    n_vert = max(1, int(round(res_z_m / src["dz_m"])))
    n_time, cadence = 1, np.nan
    if len(src["times"]) > 1:
        cadence = float(np.median([(b - a).total_seconds()
                                   for a, b in zip(src["times"][:-1], src["times"][1:])]))
        n_time = max(1, int(round(res_t_s / cadence)))
    for key in ("temp", "u", "v"):
        if key not in src:
            continue
        f = uniform_filter1d(src[key], size=n_vert, axis=1, mode="nearest")
        if n_time > 1:
            f = uniform_filter1d(f, size=n_time, axis=0, mode="nearest")
        src[key] = f
    print(f"[i] {src['short']}: matched to {res_z_m:.0f} m ({n_vert} samples) x "
          f"{res_t_s / 60.0:.0f} min ({n_time} x {cadence:.0f} s"
          f"{', native cadence coarser -> no time average' if n_time == 1 else ''})")


def draw_pair(ax_temp, ax_pert, src):
    """Temperature curtain (top) + vertical-BW T' curtain (bottom) for one source."""
    z_km = src["z"] / 1000.0
    zsel = (z_km >= ZLIM_KM[0] - 1.0) & (z_km <= ZLIM_KM[1] + 1.0)
    x = mdates.date2num(src["times"])
    ax_temp.pcolormesh(x, z_km[zsel], src["temp"][:, zsel].T, cmap=TEMP_CMAP,
                       vmin=TEMP_CLIM[0], vmax=TEMP_CLIM[1], shading="nearest", rasterized=True)
    ax_pert.pcolormesh(x, z_km[zsel], src["tprime"][:, zsel].T, cmap=PERT_CMAP,
                       vmin=PERT_CLIM[0], vmax=PERT_CLIM[1], shading="nearest", rasterized=True)


def nearest_record(src, when):
    """Index of the source's record closest to `when`, or None if it has none."""
    if src.get("times") is None or len(src["times"]) == 0:
        return None
    dt_s = np.array([(t - when).total_seconds() for t in src["times"]])
    i = int(np.argmin(np.abs(dt_s)))
    print(f"profile {src['short']}: {src['times'][i]:%d %b %H:%M} UTC "
          f"({dt_s[i] / 60.0:+.0f} min from {when:%H:%M})")
    return i


def draw_temp_profiles(ax, sources, when):
    """T(z) of every available source at the record nearest `when`."""
    for src in sources:
        i = nearest_record(src, when)
        if i is None:
            continue
        ax.plot(src["temp"][i], src["z"] / 1000.0, color=src["color"], lw=PROF_LW,
                label=f"{src['short']} ({src['times'][i]:%H:%M})")
    ax.set_xlim(*TEMP_CLIM)
    ax.legend(loc="lower right", fontsize=8, framealpha=0.9, handlelength=1.4)
    ax.set_xlabel("temperature / K")       # on top: nothing separates it from the T' row below
    ax.xaxis.set_ticks_position("top")
    ax.xaxis.set_label_position("top")


def draw_wind_profiles(ax, sources, when):
    """u (solid) and v (dashed) of the model sources -- the quantity the lidar cannot give,
    and what sets the critical levels behind the T' panels."""
    drawn = False
    for src in sources:
        if "u" not in src:
            continue
        i = nearest_record(src, when)
        if i is None:
            continue
        z_km = src["z"] / 1000.0
        ax.plot(src["u"][i], z_km, color=src["color"], lw=PROF_LW)
        ax.plot(src["v"][i], z_km, color=src["color"], lw=PROF_LW, ls="--")
        drawn = True
    ax.axvline(0.0, color="0.6", lw=0.6, zorder=1)
    ax.set_xlabel(r"$u$, $v$ / m$\,$s$^{-1}$")
    if drawn:      # one neutral key for the line styles; the colours are keyed in the T panel
        handles = [Line2D([], [], color="0.25", lw=PROF_LW, label=r"$u$"),
                   Line2D([], [], color="0.25", lw=PROF_LW, ls="--", label=r"$v$")]
        ax.legend(handles=handles, loc="lower right", fontsize=8, framealpha=0.9,
                  handlelength=1.4)


def empty_panel(ax, text):
    ax.text(0.5, 0.5, text, transform=ax.transAxes, ha="center", va="center", color="grey")


def parse_when(argv, xlim):
    """Profile timestamp from the CLI: 'HH', 'HH:MM' or a full ISO stamp; default = window centre."""
    mid = xlim[0] + (xlim[1] - xlim[0]) / 2
    for a in argv:
        if "t" in a or "-" in a:                       # ISO-ish: 2018-06-17T03:00
            try:
                return dt.datetime.fromisoformat(a.upper().replace("T", "T"))
            except ValueError:
                continue
        if a.replace(":", "").isdigit() and len(a) <= 5:   # HH or HH:MM inside the window
            hh, _, mm = a.partition(":")
            for day in {xlim[0].date(), xlim[1].date()}:
                cand = dt.datetime.combine(day, dt.time(int(hh), int(mm or 0)))
                if xlim[0] <= cand <= xlim[1]:
                    return cand
    return mid


def offset_tag(off_km):
    """Short tag / human label for a virtual-lidar offset from CORAL."""
    if off_km == (0.0, 0.0):
        return "centre", "at CORAL"
    axis, val = ("x", off_km[0]) if off_km[0] else ("y", off_km[1])
    return f"{axis}{val:+.0f}km", f"{axis} {val:+.0f} km from CORAL"


def build_sources(case, obs, obs_res, off_km, match):
    """The four sources for one virtual-lidar position (the measurement never moves)."""
    bb_label, bb_dir = case["big_brother"]
    ch_label, ch_dir = case["child"]
    o_times, o_z, o_temp = obs
    _, off_label = offset_tag(off_km)
    m = re.search(r"\d+(?:\.\d+)?\s*[km]?m", ch_label)
    ch_res = m.group(0) if m else "nest"

    sources = [{"label": "ERA5 + JAWARA (input)", "short": "input", "color": PROF_COLORS[0]},
               # `label` still carries the full setup description (used in the profile
               # legend and stdout); `panel` is what the curtain corner shows -- the details
               # go in the figure caption, not on the panel
               {"label": bb_label, "panel": "PMAP bb (4 km)", "short": "4 km bb",
                "color": PROF_COLORS[1]},
               # the nest resolution is read off the case's own child label (800 m for the
               # sam chain, 400 m for darwin), so panel/legend never contradict the run
               {"label": ch_label, "panel": f"PMAP child ({ch_res})", "short": f"{ch_res} child",
                "color": PROF_COLORS[2]},
               {"label": f"CORAL {obs_res} ({o_times[0]:%d %b %Y})", "short": "CORAL",
                "color": PROF_COLORS[3]}]

    input_dir = run_config(bb_dir).get("time_dependent_bc", {}).get("input_directory")
    if input_dir is None:
        sources[0]["note"] = "no input directory\nin the run config"
    else:
        i_times, i_z, i_fields = load_input_lidar(str(input_dir).strip(), off_km)
        if i_times.size == 0:
            sources[0]["note"] = "no input files"
        else:
            sources[0].update(times=i_times, z=i_z, dz_m=DZ_UNIFORM_M, **i_fields)
            print(f"input: {i_times[0]:%d %H:%M} - {i_times[-1]:%d %H:%M} UTC "
                  f"({i_times.size} hourly files)")

    for src, (label, rundir) in zip(sources[1:3], ((bb_label, bb_dir), (ch_label, ch_dir))):
        t0 = run_reftime(rundir, case["t0_utc"])
        path = slices_file(rundir, off_km)
        if not path.exists():
            src["note"] = f"{label}\n(not available yet)"
            continue
        m_times, m_z, m_fields = load_virtual_lidar(path, t0, off_km)
        if m_times.size == 0:
            src["note"] = f"{label}\n(no data yet)"
            continue
        src.update(times=m_times, z=m_z, dz_m=DZ_UNIFORM_M, **m_fields)
        print(f"{label}: {m_times[0]:%H:%M} - {m_times[-1]:%H:%M} UTC "
              f"({(m_times[-1] - m_times[0]).total_seconds() / 3600.0:.1f} h simulated)")

    sources[3].update(times=o_times, z=o_z, temp=o_temp, dz_m=float(np.median(np.diff(o_z))))

    # degrade model + input to the measurement's effective resolution, then filter for T'
    res_t_s, res_z_m = obs_resolution(obs_res)
    for src in sources[:3]:
        if src.get("times") is not None:
            src["column"] = off_label
            if match:
                match_lidar_sampling(src, res_t_s, res_z_m)
    for src in sources:
        if src.get("times") is not None:
            src["tprime"] = vertical_primes(src["temp"], src["dz_m"])
    return sources


def offset_sensitivity(centre, moved, off_km):
    """How much the moved column differs from the one at CORAL, over the plotted band:
    RMS temperature difference and correlation of the T' curtains."""
    _, label = offset_tag(off_km)
    for a, b in zip(centre[:3], moved[:3]):
        if a.get("times") is None or b.get("times") is None:
            continue
        nt, nz = min(a["temp"].shape[0], b["temp"].shape[0]), min(a["z"].size, b["z"].size)
        z_km = a["z"][:nz] / 1000.0
        band = (z_km >= ZLIM_KM[0]) & (z_km <= ZLIM_KM[1])
        dT = a["temp"][:nt, :nz][:, band] - b["temp"][:nt, :nz][:, band]
        pa = a["tprime"][:nt, :nz][:, band].ravel()
        pb = b["tprime"][:nt, :nz][:, band].ravel()
        ok = np.isfinite(pa) & np.isfinite(pb)
        r = np.corrcoef(pa[ok], pb[ok])[0, 1] if ok.sum() > 10 else np.nan
        print(f"[sens] {label:>18} vs centre | {a['short']:>12}: "
              f"RMS dT = {np.sqrt(np.nanmean(dT ** 2)):5.2f} K, "
              f"T' rms {np.sqrt(np.nanmean(pa[ok] ** 2)):4.2f} -> "
              f"{np.sqrt(np.nanmean(pb[ok] ** 2)):4.2f} K, corr(T') = {r:+.2f}")


def render(case, sources, obs_res, when, xlim, match, off_km):
    """One figure for one virtual-lidar position."""
    res_t_s, res_z_m = obs_resolution(obs_res)
    tag, off_label = offset_tag(off_km)
    # ---- layout: colorbar strip on top, 4 curtain columns + shared-y profile column ----
    fig = plt.figure(figsize=FIGSIZE, constrained_layout=True)
    fig.get_layout_engine().set(h_pad=0.01, hspace=0.012)   # rows close together
    gs = fig.add_gridspec(3, 5, height_ratios=[CBAR_ROW_H, 1, 1],
                          width_ratios=[1, 1, 1, 1, PROF_WIDTH])
    axes = np.empty((2, 5), dtype=object)
    axes[0, 0] = fig.add_subplot(gs[1, 0])
    for i in range(2):
        for j in range(5):
            if (i, j) == (0, 0):
                continue
            share_x = axes[0, 0] if j < 4 else None        # profile column: x = temperature
            axes[i, j] = fig.add_subplot(gs[i + 1, j], sharex=share_x, sharey=axes[0, 0])
    curtains = axes[:, :4]

    for cols in ((0, 2), (2, 4)):     # empty strip on top, reserving room for the colorbars
        fig.add_subplot(gs[0, cols[0]:cols[1]]).axis("off")

    for j, src in enumerate(sources):
        if src.get("times") is None:
            empty_panel(curtains[0, j], src["note"])
            continue
        draw_pair(curtains[0, j], curtains[1, j], src)
    for ax in curtains.ravel():
        ax.axvline(mdates.date2num(when), **CURSOR_KW)

    draw_temp_profiles(axes[0, 4], sources, when)
    draw_wind_profiles(axes[1, 4], sources, when)

    curtains[0, 0].set_xlim(mdates.date2num(xlim[0]), mdates.date2num(xlim[1]))
    axes[0, 0].set_ylim(*ZLIM_KM)
    for ax in curtains[1]:
        ax.xaxis.set_major_locator(mdates.HourLocator(interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H"))
        ax.set_xlabel(f"time (UTC), {xlim[0]:%d}-{xlim[1]:%d %b %Y}")
    for ax in curtains[0]:
        ax.tick_params(labelbottom=False)
    for ax in axes[:, 0]:
        ax.set_ylabel("altitude / km")
    for ax in axes[:, 1:].ravel():
        ax.tick_params(labelleft=False)
    for ax in axes.ravel():
        ax.grid(True)        # dotted grey, from latex_default.mplstyle

    for j, src in enumerate(sources):
        curtains[0, j].text(XLBL, YPP, src.get("panel", src["label"]),
                            transform=curtains[0, j].transAxes,
                            weight="bold", bbox=LABEL_BOX_ROUND, zorder=6)
        # the T' definition is the same for every curtain in the row, so it is stated once,
        # on panel f; repeating it on g/h/i only covered data. weight="bold" does not reach
        # mathtext, hence \mathbf / \boldsymbol around the symbols themselves.
        if j == 0:
            curtains[1, j].text(
                XLBL, YPP,
                rf"$\mathbf{{T'}}$ ($\boldsymbol{{\lambda_z}} <$ {VERT_CUTOFF_KM:.0f} km)",
                transform=curtains[1, j].transAxes, weight="bold",
                bbox=LABEL_BOX_ROUND, zorder=6)
    # footnote of the model columns: where the column sits, and at which resolution
    # the sampling footnote ("sampled as CORAL T15Z900: 900 m x 15 min") is caption
    # material and was cluttering every model panel -- only the virtual-lidar OFFSET, which
    # is what actually distinguishes the panels in "offsets" mode, stays on the figure
    parts = [off_label] if off_km != (0.0, 0.0) else []
    if parts:
        for j in range(3):
            if sources[j].get("times") is not None:
                curtains[0, j].text(XLBL, 0.025, "  |  ".join(parts),
                                    transform=curtains[0, j].transAxes,
                                    fontsize=7, color="0.25", bbox=LABEL_BOX_ROUND, zorder=6)
    axes[0, 4].text(XLBL, YPP, f"{when:%H:%M} UTC", transform=axes[0, 4].transAxes,
                    weight="bold", bbox=LABEL_BOX_ROUND, zorder=6)
    axes[1, 4].text(XLBL, YPP, "winds", transform=axes[1, 4].transAxes,
                    weight="bold", bbox=LABEL_BOX_ROUND, zorder=6)
    for label, ax in zip("abcdefghij", axes.ravel()):
        ax.text(XLET, YPP, label, transform=ax.transAxes, ha="right", weight="bold",
                bbox=LABEL_BOX_CIRCLE, zorder=6)

    # The colorbars go where panel e's x axis is: freeze the finished layout, then place them
    # in the band between the top of the panels and the top of e's label, centred on the a|b
    # and c|d column pairs.
    fig.canvas.draw()
    fig.set_layout_engine("none")
    band0 = axes[0, 4].get_position().y1
    band1 = (axes[0, 4].get_tightbbox(fig.canvas.get_renderer())
             .transformed(fig.transFigure.inverted()).y1)
    bar_h = CBAR_HEIGHT_FRAC * (band1 - band0)
    bar_y = band0 + 0.5 * (band1 - band0 - bar_h)
    for (j0, j1), mappable, label in (
            ((0, 1), ScalarMappable(Normalize(*TEMP_CLIM), TEMP_CMAP), "temperature / K"),
            ((2, 3), ScalarMappable(Normalize(*PERT_CLIM), PERT_CMAP), r"$T'$ / K")):
        x0 = axes[0, j0].get_position().x0
        span = axes[0, j1].get_position().x1 - x0
        cax = fig.add_axes([x0 + 0.5 * (1.0 - CBAR_WIDTH_FRAC) * span, bar_y,
                            CBAR_WIDTH_FRAC * span, bar_h])
        cb = fig.colorbar(mappable, cax=cax, orientation="horizontal", extend="both")
        cb.set_label(label)
        cb.ax.xaxis.set_ticks_position("top")
        cb.ax.xaxis.set_label_position("top")

    OUTDIR.mkdir(parents=True, exist_ok=True)
    stem = Path(case["out"]).stem
    out = OUTDIR / (case["out"] if off_km == (0.0, 0.0) else f"{stem}_{tag}.png")
    fig.savefig(out, dpi=DPI, facecolor="w")
    plt.close(fig)
    print("saved", out)


def main():
    argv = [a.lower() for a in sys.argv[1:]]
    case_key = next((a for a in argv if a in CASES), "sam_180616")
    obs_want = next((OBS_RES[a] for a in argv if a in OBS_RES), OBS_RES_ORDER[0])
    case = CASES[case_key]
    print(f"[i] case {case_key}")

    obs_file, obs_res = find_obs(case["obs_stamp"], obs_want)
    obs = load_obs(obs_file)
    print(f"CORAL {obs_res}: {obs[0][0]:%d %H:%M} - {obs[0][-1]:%d %H:%M} UTC")

    match = MATCH_LIDAR_SAMPLING and "raw" not in argv
    if not match:
        print("[i] model columns left at native resolution (raw)")

    xlim = (case["xlim_utc"][0] or obs[0][0], case["xlim_utc"][1] or obs[0][-1])
    when = parse_when(argv, xlim)
    print(f"[i] profiles at {when:%Y-%m-%d %H:%M} UTC")

    off_tok = next((a for a in argv if re.fullmatch(r"\d+(?:\.\d+)?km", a)), None)
    off_km_dist = float(off_tok[:-2]) if off_tok else OFFSET_KM
    offsets = (
        [(0.0, 0.0), (-off_km_dist, 0.0), (off_km_dist, 0.0), (0.0, off_km_dist), (0.0, -off_km_dist)]
        if "offsets" in argv
        else [(0.0, 0.0)]
    )
    if len(offsets) > 1:
        print(f"[i] virtual lidar moved {off_km_dist:.0f} km left/right/up/down as well")
    centre = None
    for off_km in offsets:
        print(f"--- {offset_tag(off_km)[1]} ---")
        sources = build_sources(case, obs, obs_res, off_km, match)
        render(case, sources, obs_res, when, xlim, match, off_km)
        if off_km == (0.0, 0.0):
            centre = sources
        elif centre is not None:
            offset_sensitivity(centre, sources, off_km)


if __name__ == "__main__":
    main()
