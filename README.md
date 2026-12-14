# mapy

Visualization and postprocessing software for NetCDF output of the numerical flow solvers
PMAP and EULAG and corresponding measurement data (lidar, AMTM, ...).

## Layout

- `src/` — analysis and plotting scripts (Python)
- `run/` — SLURM launcher scripts that submit the heavy `src/` jobs on HPC systems;
  see [run/README.md](run/README.md) for the launcher ↔ script mapping and the
  site-specific settings to adapt when porting to another machine
- `data/` — input data, figures and animation output (not tracked in git)
- `plot_logs/` — SLURM job logs of the launchers (not tracked in git)

## Main scripts (`src/`)

**PMAP animations** (frame-parallel renders, submitted via `run/`):
- `pmap_slc_lid.py` — slice + virtual-lidar animation from `slices_{x,y,z}.nc`
  (region/preset tables at the top). `--xlid=<km>` or `--xlid=cube<N>` places the virtual
  lidar (cube<N> = that cube's centre); the `REGIONS` default is frame-specific.
- `cube_lid.py` — 3D λ₂-isosurface multiview + virtual-lidar T′ curtain from a
  `cube_<N>.nc` sub-volume (PyVista headless render). Frame range via `--tlim=START,STOP`
  (e.g. `--tlim=0,360` = the first hour at a 10 s cube cadence); the old implicit
  `ANIMATION_START_OFFSET_S` knob was removed — starting mid-file misaligned the lidar
  time series against the rendered frames.
- `cube_track.py` / `cube_track_profile.py` — vortex-feature tracking in horizontal cube
  slices (trackpy, Geach et al. 2020) and its vertical-profile variant
- `dyn_overview.py` — 9-panel dynamics overview for ERA5-nested runs

**One-shot diagnostics** (run directly):
- `spectral_zslice.py` — scale decomposition + PSD of a horizontal slice
- `lidar_obs_model_compare.py`, `lidar_spectra_stats.py`, `lidar_event_detect.py` —
  CORAL lidar observation vs. model comparisons and event statistics.
  `lidar_obs_model_compare.py SIM [raw|matched] [--cube=N] [--xy=X,Y] [--tag=NAME]`:
  `--xy` pins the virtual-lidar column, `--tag` keeps several locations side by side
- `find_lidar_hotspot.py SIM [--cube N] [--zkm 57]` — the column of strongest
  peak-to-trough temperature amplitude in a cube, ≥10 km inside it so `cube_lid.py`'s
  window centres on it without clamping

**Environments & DEMs** (`src/envs-and-dems/`):
- `build_background_1d.py` — 1D ambient column (ERA5 + JAWARA + CORAL) for PMAP runs;
  the 3D boundary input files, their grid template, reference profile and check are in
  pmap-utils (`python -m pmaputils.preprocessing.background build|gridfile|reference`,
  `python -m pmaputils.preprocessing.input_files check`), submitted with `run/rbuild_background3d.sh`
- `download_era5_ml.py`, `download_ifs_ml.py` — ERA5 (CDS) and IFS (MARS) model-level downloads;
  the interpolation to geometric height is `pmaputils.preprocessing.background.model_levels`
- `extract_jawara_region.py` — regional cutouts from the global JAWARA files
- `download_copdem.py`, `build_topo_nest.py`, `build_topo_darwin800.py`,
  `dem_patagonia.ipynb` — Copernicus GLO-90 DEM download and model topographies

All plots use `src/latex_default.mplstyle`; shared helpers live in `src/plt_helper.py`
and `src/cmaps.py`.
