import multiprocessing
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import netCDF4
import numpy as np
from pmaputils.postprocessing.config import SimulationConfig
from pmaputils.preprocessing.nesting import AbsorberParams, _absorber_params_from_config, _build_interior_mask

POSITIVE = ("theta_total", "density", "exner_total")
COORDINATES = ("xcr", "ycr", "zcr")
AMBIENT = ("uvelx_ambient", "uvely_ambient")
WIND_LIMIT_MS = 400.0
RVAPOUR_LIMIT = 0.03
SLAB_COLUMNS = 64
FILE_PATTERN = re.compile(r"input_(\d+)\.nc$")


def is_slim(ds):
    """True for a slim input file (interior zeroed, no coordinates)."""
    return getattr(ds, "input_layout", "complete") == "slim"


def sample_columns(nx, ny):
    """Corner and centre columns used to compare zcr between files."""
    return ((0, 0), (nx - 1, 0), (0, ny - 1), (nx - 1, ny - 1), (nx // 2, ny // 2))


def file_params(ds):
    """Absorber geometry a slim file records in its attributes."""
    nwx, nwy, depth = int(ds.kept_xbnd_nwidth), int(ds.kept_ybnd_nwidth), float(ds.kept_top_depth_m)
    return AbsorberParams(nwx > 0, nwx, nwy > 0, nwy, depth > 0.0, depth, False, 0.0)


def zone_geometry(params):
    """The kept widths and depth of AbsorberParams, as recorded in slim files."""
    return (params.xbnd_nwidth if params.xboundaries else 0, params.ybnd_nwidth if params.yboundaries else 0,
            float(params.top_depth) if params.top else 0.0)


def check_values(name, block, kept, problems, stats):
    """Finite, sign and range checks of one x-slab of a field; zeros outside the kept zone when kept is given."""
    if not np.isfinite(block).all():
        problems.add(f"{name} has non-finite values")
    inside = block if kept is None else block[kept]
    if kept is not None and np.any(block[~kept] != 0):
        problems.add(f"{name} is not zero outside the absorber zones")
    if inside.size == 0:
        return
    low, high = float(inside.min()), float(inside.max())
    stats[name] = (min(low, stats.get(name, (low, high))[0]), max(high, stats.get(name, (low, high))[1]))
    if name in POSITIVE and low <= 0:
        problems.add(f"{name} is not positive in the kept zone")
    if name == "rvapour" and (low < 0 or high > RVAPOUR_LIMIT):
        problems.add(f"rvapour outside 0..{RVAPOUR_LIMIT}")
    if name.startswith("uvel") and max(abs(low), abs(high)) > WIND_LIMIT_MS:
        problems.add(f"{name} exceeds {WIND_LIMIT_MS} m/s")


def check_file(path, ref, interior):
    """Problems of one input file against input_0 (ref): variables, shapes, coordinates and values."""
    problems, stats = set(), {}
    with netCDF4.Dataset(path) as ds:
        ds.set_auto_mask(False)
        slim = is_slim(ds)
        names = set(ds.variables)
        if Path(path).name == "input_0.nc" and slim:
            problems.add("input_0.nc is slim; it must be complete")
        expected = ref.fields - set(AMBIENT) if slim else ref.fields
        if {n for n in names if ds[n].ndim == 4} != expected:
            problems.add(f"fields {sorted(n for n in names if ds[n].ndim == 4)}, expected {sorted(expected)}")
        if slim and names & set(COORDINATES):
            problems.add(f"slim file holds {sorted(names & set(COORDINATES))}")
        if not slim and not set(COORDINATES) <= names:
            problems.add(f"complete file lacks {sorted(set(COORDINATES) - names)}")
        if slim and zone_geometry(file_params(ds)) != zone_geometry(ref.params):
            problems.add(f"recorded zones {zone_geometry(file_params(ds))} differ from {zone_geometry(ref.params)}")
        if "zcr" in names:
            for i, j in sample_columns(ref.nx, ref.ny):
                if not np.array_equal(np.asarray(ds["zcr"][i, j, :]), ref.zcr[i, j, :]):
                    problems.add(f"zcr differs from input_0 at column ({i}, {j})")
        time_s, stamp = float(ds["time"][0]), getattr(ds, "valid_time_utc", None)
        for name in sorted(expected & names):
            var = ds[name]
            if var.shape != (1, ref.nx, ref.ny, ref.nz):
                problems.add(f"{name} shape {var.shape}")
                continue
            for i0 in range(0, ref.nx, SLAB_COLUMNS):
                sl = slice(i0, min(i0 + SLAB_COLUMNS, ref.nx))
                check_values(name, np.asarray(var[0, sl]), None if not slim else ~interior[sl], problems, stats)
    summary = "; ".join(f"{k} {lo:.4g}..{hi:.4g}" for k, (lo, hi) in sorted(stats.items()))
    print(f"{Path(path).name} ({'slim' if slim else 'complete'}): {summary}", flush=True)
    return dict(path=path, problems=sorted(problems), time_s=time_s, stamp=stamp)


def check_files(paths, ref, interior, queue):
    """Check the given files one after another and put each result on the queue."""
    for path in paths:
        try:
            queue.put(check_file(path, ref, interior))
        except Exception as error:
            queue.put(dict(path=path, problems=[f"unreadable: {error!r}"], time_s=np.nan, stamp=None))


def reference(first, config):
    """input_0 facts every file is checked against, and the absorber geometry (config or slim attributes)."""
    with netCDF4.Dataset(first) as ds:
        ds.set_auto_mask(False)
        zcr = np.asarray(ds["zcr"][...], dtype=np.float64)
        fields = {n for n in ds.variables if ds[n].ndim == 4}
        grid_file = getattr(ds, "grid", None)
    nx, ny, nz = zcr.shape
    params = _absorber_params_from_config(SimulationConfig(config)) if config else None
    return SimpleNamespace(nx=nx, ny=ny, nz=nz, zcr=zcr, fields=fields, grid_file=grid_file, params=params)


def grid_problems(ref):
    """input_0's zcr against the grid file named in its attribute, when that file exists."""
    if not ref.grid_file or not Path(ref.grid_file).is_file():
        print(f"grid file {ref.grid_file} not found: zcr of input_0 not compared with it", flush=True)
        return []
    with netCDF4.Dataset(ref.grid_file) as g:
        if g["zcr"].shape != ref.zcr.shape:
            return [f"input_0.nc: zcr shape {ref.zcr.shape}, grid file {g['zcr'].shape}"]
        return [f"input_0.nc: zcr differs from the grid file at column ({i}, {j})" for i, j in sample_columns(ref.nx, ref.ny)
                if not np.array_equal(np.asarray(g["zcr"][i, j, :], dtype=np.float64), ref.zcr[i, j, :])]


def time_problems(results):
    """Uniform spacing of the time stamps and agreement of time with valid_time_utc."""
    times = np.array([r["time_s"] for r in results])
    stamps = [r["stamp"] for r in results]
    problems = []
    steps = np.diff(times)
    if len(steps) and (not np.all(steps == steps[0]) or steps[0] <= 0):
        problems.append(f"time stamps not uniform: {times.tolist()}")
    if None in stamps:
        problems.append("a file has no valid_time_utc")
    else:
        valid = np.array([np.datetime64(s) for s in stamps])
        if np.any((valid - valid[0]) / np.timedelta64(1, "s") != times - times[0]):
            problems.append("valid_time_utc does not follow the time variable")
    return problems


def main():
    """check_input_set.py SET_DIR [CONFIG] [--workers N]: check an input set (complete or slim layout); exit 1 on problems."""
    args = [a for a in sys.argv[1:] if not a.startswith("--workers")]
    workers = int(next((a.split("=")[1] for a in sys.argv[1:] if a.startswith("--workers=")), 0))
    set_dir, config = args[0], (args[1] if len(args) > 1 else None)
    found = {int(m.group(1)): str(p) for p in Path(set_dir).iterdir() if (m := FILE_PATTERN.search(p.name))}
    problems = [] if sorted(found) == list(range(len(found))) and found else [f"files are not input_0..: {sorted(found)}"]
    paths = [found[n] for n in sorted(found)]
    ref = reference(paths[0], config)
    problems += grid_problems(ref)
    slim_paths = []
    for path in paths:
        with netCDF4.Dataset(path) as ds:
            if is_slim(ds):
                slim_paths.append(path)
                ref.params = ref.params or file_params(ds)
    interior = _build_interior_mask(ref.params, ref) if slim_paths else None
    workers = workers or min(len(paths), len(os.sched_getaffinity(0)))
    context = multiprocessing.get_context("fork")
    queue = context.Queue()
    procs = [context.Process(target=check_files, args=(paths[w::workers], ref, interior, queue)) for w in range(workers)]
    for proc in procs:
        proc.start()
    results = sorted((queue.get() for _ in paths), key=lambda r: int(FILE_PATTERN.search(r["path"]).group(1)))
    for proc in procs:
        proc.join()
    problems += [f"{Path(r['path']).name}: {p}" for r in results for p in r["problems"]]
    problems += time_problems(results)
    for problem in problems:
        print("PROBLEM", problem, flush=True)
    print(f"INPUT CHECK {'FAILED' if problems else 'PASSED'}: {len(paths)} files ({len(slim_paths)} slim) in {set_dir}",
          flush=True)
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
