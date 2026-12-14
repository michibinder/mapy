# run/ — SLURM launcher scripts for the mapy postprocessing chain

Thin `sbatch` wrappers that submit the heavy `src/` scripts as batch jobs. Each script
documents its own usage in its header. Logs go to `mapy/plot_logs/`.

| Launcher | Drives | Purpose |
|---|---|---|
| `rplot_pmap.sh` | `src/pmap_slc_lid.py` | slice + virtual-lidar animation |
| `rcube_pmap.sh` | `src/cube_lid.py` | 3D λ₂ cube multiview animation |
| `rtrack_pmap.sh` | `src/cube_track.py` | vortex-feature tracking animation |
| `rprof_pmap.sh` | `src/cube_track_profile.py` | vertical-profile vortex tracking |
| `rdyn_pmap.sh` | `src/dyn_overview.py` | 9-panel dynamics-overview animation |
| `rinput_pmap.sh` | `src/anim_input_levels.py` | six-panel BC input vs model z-slice animation |
| `rzmaps_pmap.sh` | `src/zmaps_overview.py` | 8-panel w / T′ map animation at four levels (`rzmaps_pmap.sh SIM [notest] [--levels=KM,KM,KM,KM] [--region=KEY]`) |
| `rairglow_pmap.sh` | `src/virtual_airglow_alima.py` | model twin of the HALO measurements along the flown track: virtual OH cameras, virtual ALIMA curtain and winds (`--figure=virtual_airglow_alima_overview\|airglow_slice_comparison\|virtual_airglow_cameras`) |
| `rairglow_cameras.sh` | `src/airglow_cameras.py` | measured OH-airglow cameras on HALO: per-flight reduction (20 s co-adds) and animation |
| `rairglow_flights.sh` | `src/airglow_flights_map.py` | measured OH-airglow camera mosaics of all WAVEGUIDE flights on one map, take-offs synchronised (`rairglow_flights.sh [notest] [--time=H:MM] [--flights=WG02,...]`) |
| `rsatellite_pmap.sh` | `src/satellite_clouds.py` | PMAP on the left (emulated 10.8 µm brightness temperature, below it opaque cloud-top height and precipitation of `weather_map.py`), the satellite brightness temperature on the right (VIIRS, Sentinel-3 SLSTR from `data/<instrument>/<yyyymmdd>/`, nearest pass per frame, with the blue PMAP cloud edge of the nearest model record) (`rsatellite_pmap.sh SIM [notest] [--times=HH:MM,...] [--margin=KM] [--instruments=viirs,slstr]`) |
| `rearthcare_pmap.sh` | `src/earthcare_vs_pmap.py` | one EarthCARE frame (`data/earthcare/<FRAME>/`: MSI 10.8 µm swath, CPR curtain, ATLID cloud tops) against the model's 3D file nearest the overpass: maps and curtains along the section, `--3d` the 3D twin (`rearthcare_pmap.sh SIM FRAME [--time=HH:MM] [--3d] [--lat=SOUTH,NORTH] [--map=X0,X1,Y0,Y1]`) |
| `rsgw_pmap.sh` | `src/cube_sgw.py` | generation of secondary gravity waves from a 10 s cube: vortex tubes with w on the y = 0 wall, w series and curtain at one column, zonal momentum flux section and series (`rsgw_pmap.sh SIM [CUBE] [notest] [--tlim=START,STOP] [--hour=H]`) |
| `rbuild_background3d.sh` | `pmaputils.preprocessing.background build` (external pmap-utils package) | `BG3D_LOWER_FILE` (IFS or ERA5) below, `BG3D_UPPER_FILE` (JAWARA or UA-ICON) above → the 3D boundary input files of a run, slim by default (`input_0` complete, later files zero outside the absorber zones, compressed); each set `BG3D_*` variable becomes a build option, `BG3D_CONFIG` names the run config (it gives the Coriolis latitude and mode; `BG3D_ANGLE0` overrides the latitude and is needed only with `BG3D_SLIM=0` and no config); the lower file, grid, output and time variables are required (`rbuild_background3d.sh [RANGE]`) |
| `rera5_process.sh` | `src/envs-and-dems/download_era5_ml.py process` | ERA5 model-level → height interpolation |
| `rnest_pmap.sh` | `pmaputils.preprocessing.nesting` (external pmap-utils package) | a child run's boundary library, initial-condition files and config block from a parent run's cube, written to the child's `inputs/` folder (`rnest_pmap.sh PARENT_SIM CHILD_SIM CUBE DT [--anchor ISO] [--t0 ISO --t1 ISO] [--ic-at "ISO …"] [--config FILE] [--complevel N] [--workers N]`) |

## Porting to another HPC system (e.g. JUPITER)

The scripts were written for Levante (DKRZ). Site-specific values are concentrated at the
top of each script and in the `#SBATCH` block:

- `USER` and the hardcoded path roots (`/work/bd0620/$USER/...`, `/home/b/$USER/...`,
  `/scratch/b/$USER/...` in `rnest_pmap.sh`)
- `PLOT_VENV` / `VENV` / `NEST_VENV` — the postprocessing python venv
  (xarray, matplotlib, cmcrameri, pyvista, trackpy, ...)
- `#SBATCH --partition=compute`, `--account=bd0620`, and the memory/CPU/time requests

All internal paths are absolute, so the launchers can be invoked from any directory, e.g.
`bash mapy/run/rplot_pmap.sh over <sim> notest` from the work-dir root.
