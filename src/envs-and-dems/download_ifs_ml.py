import datetime as dt
import os
import signal
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import eccodes
import numpy as np
import xarray as xr
from pmaputils.preprocessing.background.model_levels import prepare_ml_int

ON_JUPITER = Path("/e/project1/gwturb").is_dir()
BASE = "/e/project1/gwturb/binder5" if ON_JUPITER else "/work/bd0620/b309199"
SCRATCH = "/e/scratch/gwturb/binder5" if ON_JUPITER else "/scratch/b/b309199"

CONFIG = {
    "name": "ifs_iceland",
    "outdir": f"{SCRATCH}/ifs-data",
    "mode": "forecast",
    "base": "2026-11-21T12:00",
    "steps": list(range(99, 142, 3)),
    "step_chunks": [(99, 99), (102, 111), (114, 123), (126, 132), (135, 141)],
    "area": "73/-45/51/20",
    "convert_area": "69.2/-31.8/53.7/8.6",
    "grid": "0.1/0.1",
    "params_ml": "130/131/132",
    "truncation": None,
    "parallel": 10,
    "convert": False,
    "process": False,
    "z_top_m": 90000.0,
    "dz_m": 100.0,
    "proc_chunk_h": 1,
    "keep_raw": True,
}

LEVELS_ML = "1/to/137"
STAGES = ("plan", "download", "convert", "process", "all")
FATAL_MARS_CODES = ("MARS_EXPECTED_FIELDS", "MARS_RESTRICTED_ACCESS_TO_VALID_DATA")
COUNTED_KEYS = ("date", "time", "step", "levelist", "param")
EMBARGO_HOURS = None
RUN_LAG_HOURS = 7
BASE_CYCLE_HOURS = 12
CYCLE_HOURS = 6
COMPOSITE_STEPS = range(1, CYCLE_HOURS)
SCDA_HOURS = (6, 18)
OPER_0618_SINCE = dt.datetime(2026, 5, 12, 6)
STEP_SUMMARY_MAX_CHARS = 30
MARS_REQUESTS_PATH = "services/mars/requests"
AREA_TOL_DEG = 1e-6
STATIC_FIELDS = ("z",)


def area_string(cfg):
    """N/W/S/E MARS area: the configured box, else the box around lat/lon."""
    if "area" in cfg:
        return cfg["area"]
    n = cfg["lat"] + cfg["box_lat_deg"] / 2
    s = cfg["lat"] - cfg["box_lat_deg"] / 2
    w = cfg["lon"] - cfg["box_lon_deg"] / 2
    e = cfg["lon"] + cfg["box_lon_deg"] / 2
    return f"{n}/{w}/{s}/{e}"


def area_bounds(area):
    """N, W, S, E floats of an N/W/S/E area string."""
    return tuple(float(x) for x in area.split("/"))


def cycle_stream(cycle):
    """MARS stream of a cycle: scda for the 06/18 UTC runs before IFS 50r1, oper otherwise."""
    return "scda" if cycle.hour in SCDA_HOURS and cycle < OPER_0618_SINCE else "oper"


def floor_cycle(t, hours):
    """t rounded down to the last cycle of a grid spaced by hours from 00 UTC."""
    return t.replace(hour=t.hour // hours * hours, minute=0, second=0, microsecond=0)


def cycles_between(first, last):
    """6-hourly cycles c with first <= c <= last."""
    step = dt.timedelta(hours=CYCLE_HOURS)
    cycle = floor_cycle(first, CYCLE_HOURS)
    if cycle < first:
        cycle += step
    cycles = []
    while cycle <= last:
        cycles.append(cycle)
        cycle += step
    return cycles


def cartesian_products(cycles):
    """Per-stream date x time products that cover the cycles exactly, as lists of cycles."""
    by_hour = {}
    for cycle in sorted(cycles):
        by_hour.setdefault((cycle_stream(cycle), cycle.hour), []).append(cycle)
    products = {}
    for (stream, _), group in sorted(by_hour.items()):
        products.setdefault((stream, tuple(c.date() for c in group)), []).extend(group)
    return list(products.values())


def base_request(cfg, cycles):
    """Request keys shared by every MARS request of one date x time product of cycles."""
    (stream,) = {cycle_stream(c) for c in cycles}
    return {
        "class": "od",
        "stream": stream,
        "expver": "1",
        "date": "/".join(sorted({f"{c:%Y-%m-%d}" for c in cycles})),
        "time": "/".join(sorted({f"{c:%H}" for c in cycles})),
        "levtype": "ml",
        "grid": cfg["grid"],
        "area": area_string(cfg),
        **({"resol": str(cfg["truncation"])} if cfg.get("truncation") else {}),
    }


def base_time(cfg):
    """Configured forecast base time as a datetime."""
    return dt.datetime.fromisoformat(cfg["base"])


def file_stem(cfg):
    """Path prefix of every file of this download; a spectral truncation adds _t<N> to the name."""
    name = cfg["name"] + (f"_t{cfg['truncation']}" if cfg.get("truncation") else "")
    if cfg["mode"] == "forecast":
        base = base_time(cfg)
        return f"{cfg['outdir']}/{name}_{base:%y%m%d%H}"
    return f"{cfg['outdir']}/{name}"


def step_list(steps):
    """Explicit slash-joined MARS step list."""
    return "/".join(str(s) for s in steps)


def composite_requests(cfg):
    """Shortest-lead composite: exact analysis and fc step 1-5 products, ml and level 1 each."""
    stem = file_stem(cfg)
    start = dt.datetime.fromisoformat(cfg["start"])
    end = dt.datetime.fromisoformat(cfg["end"])
    hour = dt.timedelta(hours=1)
    an_cycles = cycles_between(start, end)
    if not an_cycles:
        raise ValueError("composite window must contain a 00/06/12/18 UTC cycle;"
                         " z comes from the analyses")
    fc_cycles = cycles_between(start - max(COMPOSITE_STEPS) * hour, end - min(COMPOSITE_STEPS) * hour)
    kinds = (
        ("an", an_cycles, {}, "129/152"),
        ("fc", fc_cycles, {"step": step_list(COMPOSITE_STEPS)}, "152"),
    )
    requests = []
    for kind, cycles, step, params_p in kinds:
        for product in cartesian_products(cycles):
            req = {**base_request(cfg, product), "type": kind, **step}
            tag = f"{req['stream']}-t{req['time'].replace('/', '')}"
            requests.append(({**req, "levelist": LEVELS_ML, "param": cfg["params_ml"]},
                             f"{stem}-{kind}-{tag}.grb"))
            requests.append(({**req, "levelist": "1", "param": params_p}, f"{stem}-{kind}-p-{tag}.grb"))
    return requests


def forecast_requests(cfg):
    """One forecast base time: z from the analysis, lnsp, model levels per step chunk."""
    stem = file_stem(cfg)
    base = base_time(cfg)
    common = base_request(cfg, [base])
    steps = cfg["steps"]
    chunks = [[s for s in steps if a <= s <= b] for a, b in cfg["step_chunks"]]
    if not all(chunks) or sorted(s for chunk in chunks for s in chunk) != sorted(steps):
        raise ValueError("step_chunks must be non-empty and cover every configured step exactly once")
    fc = {**common, "type": "fc"}
    requests = [
        ({**common, "type": "an", "levelist": "1", "param": "129"}, f"{stem}-an-p.grb"),
        ({**fc, "levelist": "1", "param": "152", "step": step_list(steps)}, f"{stem}-fc-p.grb"),
    ]
    for (a, b), chunk in zip(cfg["step_chunks"], chunks):
        requests.append((
            {**fc, "levelist": LEVELS_ML, "param": cfg["params_ml"], "step": step_list(chunk)},
            f"{stem}-fc-s{a:03d}-{b:03d}.grb",
        ))
    return requests


def build_requests(cfg):
    """List of (request, target) for the configured mode."""
    return forecast_requests(cfg) if cfg["mode"] == "forecast" else composite_requests(cfg)


def utc_now():
    """Current UTC time as a naive datetime."""
    return dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)


def newest_base(last_step_h, now):
    """Newest 00/12 UTC base that is in MARS at now and whose last step is released: it waits
    RUN_LAG_HOURS without an embargo, else the longer of that and the last step plus the embargo."""
    wait = RUN_LAG_HOURS if EMBARGO_HOURS is None else max(RUN_LAG_HOURS, last_step_h + EMBARGO_HOURS)
    return floor_cycle(now - dt.timedelta(hours=wait), BASE_CYCLE_HOURS)


def allowed_base(cfg):
    """Newest base time that is available now for the configured steps."""
    return newest_base(max(cfg["steps"]), utc_now())


def check_base(cfg):
    """Exit if a forecast base time is not available yet (not in MARS, or inside the embargo)."""
    if cfg["mode"] != "forecast":
        return
    allowed = allowed_base(cfg)
    if base_time(cfg) > allowed:
        reason = "not in MARS yet" if EMBARGO_HOURS is None else f"inside the {EMBARGO_HOURS} h embargo"
        raise SystemExit(f"base {cfg['base']} is not available: {reason}; "
                         f"newest allowed base is {allowed:%Y-%m-%dT%H:%M}")


def count_values(value):
    """Number of values in a MARS list such as a/b/c or a/to/b[/by/c]."""
    parts = str(value).split("/")
    if "to" not in parts:
        return len(parts)
    i = parts.index("to")
    has_by = len(parts) > i + 3 and parts[i + 2] == "by"
    by = int(parts[i + 3]) if has_by else 1
    span = (int(parts[i + 1]) - int(parts[i - 1])) // by + 1
    return len(parts) - (4 if has_by else 2) - 1 + span


def expected_fields(req):
    """Field count a request returns: product of its list lengths."""
    total = 1
    for key in COUNTED_KEYS:
        if key in req:
            total *= count_values(req[key])
    return total


def step_summary(req):
    """Short description of the request's step list."""
    if "step" not in req:
        return "-"
    steps = req["step"]
    if len(steps) <= STEP_SUMMARY_MAX_CHARS:
        return steps
    return f"{steps.split('/')[0]}../{steps.split('/')[-1]} ({count_values(steps)} steps)"


def plan(cfg):
    """Print every request with its stream, target and expected field count; return the total."""
    requests = build_requests(cfg)
    total = 0
    for req, target in requests:
        fields = expected_fields(req)
        total += fields
        print(f"[plan] {os.path.basename(target)}  stream={req['stream']} type={req['type']}"
              f" date={req['date']} time={req['time']} step={step_summary(req)}"
              f" lev={req['levelist']} param={req['param']} fields={fields}")
    print(f"[plan] total {len(requests)} requests, {total} fields into {cfg['outdir']}")
    if cfg["mode"] == "forecast":
        allowed = allowed_base(cfg)
        print(f"[plan] configured base {cfg['base']}, newest allowed base {allowed:%Y-%m-%dT%H:%M}")
    return total


def warn_pending_requests():
    """Warn about pending MARS requests, which hold the single execution slot."""
    try:
        from ecmwfapi import api

        key, url, email = api.get_apikey_values()
        connection = api.Connection(url, email, key, quiet=True)
        pending = connection.call(f"{url}/{MARS_REQUESTS_PATH}", method="GET")["mars"]
        listing = ", ".join(f"{p.get('name')}:{p.get('status')}" for p in pending)
    except Exception as exc:
        print(f"[warn] could not list pending MARS requests: {str(exc)[:200]}", flush=True)
        return
    if pending:
        print(f"[warn] {len(pending)} pending MARS request(s) may block the queue: {listing}",
              flush=True)


def count_messages(path):
    """Number of GRIB messages in a file."""
    with open(path, "rb") as handle:
        return eccodes.codes_count_in_file(handle)


def retrieve(server, req, target, out=None, tries=3):
    """Run one MARS request into target via .tmp, check the field count, skip if present."""
    if os.path.exists(target):
        print(f"[skip] {target}", file=out, flush=True)
        return
    expected = expected_fields(req)
    print(f"[mars] {target}  ({expected} fields, {req['type']} {req['date']} t={req['time']}"
          f" s={step_summary(req)} lev={req['levelist']})", file=out, flush=True)
    tmp = target + ".tmp"
    for attempt in range(1, tries + 1):
        try:
            server.execute(req, tmp)
        except Exception as exc:
            print(f"[warn] attempt {attempt}/{tries} failed: {str(exc)[:300]}", file=out, flush=True)
            if any(code in str(exc) for code in FATAL_MARS_CODES) or attempt == tries:
                raise
            continue
        found = count_messages(tmp)
        if found != expected:
            raise RuntimeError(f"{tmp}: expected {expected} fields, found {found}")
        os.replace(tmp, target)
        return


def normalize_longitude(ds):
    """ds with longitudes -180..180, ascending."""
    return ds.assign_coords(longitude=(ds["longitude"] + 180) % 360 - 180).sortby("longitude")


def crop_area(ds, area):
    """ds cut to an N/W/S/E area (bounds inclusive), longitudes -180..180; lazy for a lazily opened ds."""
    n, w, s, e = area_bounds(area)
    ds = normalize_longitude(ds)
    return ds.sel(latitude=slice(n + AREA_TOL_DEG, s - AREA_TOL_DEG),
                  longitude=slice(w - AREA_TOL_DEG, e + AREA_TOL_DEG))


def hourly_records(path, area=None, window=None):
    """Open one GRIB and split it into single-valid-time datasets, cropped to an N/W/S/E area and
    a (start, end) valid-time window before any data is read."""
    ds = xr.open_dataset(path, engine="cfgrib", backend_kwargs={"indexpath": ""})
    if area is not None:
        ds = crop_area(ds, area)
    for name in ("time", "step", "hybrid"):
        if name in ds.coords and name not in ds.dims:
            ds = ds.expand_dims(name)
    if "step" not in ds.dims:
        ds = ds.expand_dims(step=[np.timedelta64(0, "h")])
    records = []
    for i in range(ds.sizes["time"]):
        for j in range(ds.sizes["step"]):
            part = ds.isel(time=i, step=j)
            vt = (part["valid_time"].values if "valid_time" in part.coords
                  else part["time"].values + part["step"].values)
            if window is not None and not np.datetime64(window[0]) <= vt <= np.datetime64(window[1]):
                continue
            drop = [c for c in ("time", "step", "valid_time", "number") if c in part.coords]
            records.append(part.drop_vars(drop).expand_dims(time=[vt]))
    return records


def valid_time_records(gribs, area=None, window=None):
    """Records of all GRIB parts merged per valid time, in time order (area and window as in hourly_records)."""
    by_time = {}
    for path in gribs:
        for record in hourly_records(path, area, window):
            by_time.setdefault(record["time"].item(), []).append(record)
    return [xr.merge(by_time[t], combine_attrs="override") for t in sorted(by_time)]


def static_field(gribs, name, area=None):
    """Time-invariant field (z: analyses only) from every record of the GRIB parts that has it, at any
    valid time; ValueError if no record has it or the records differ."""
    fields = [record[name].isel(time=0, drop=True)
              for path in gribs for record in hourly_records(path, area) if name in record]
    if not fields:
        raise ValueError(f"no record of {gribs} has {name}")
    if not all(field.equals(fields[0]) for field in fields[1:]):
        raise ValueError(f"{name} differs between the records of {gribs}")
    return normalize_longitude(fields[0].rename({"hybrid": "level"}))


def build_netcdf(gribs, target, start, end, area=None, times=None, static=()):
    """Concatenate the GRIB parts by valid time (start..end, only `times` if given) into one ERA5-layout
    netcdf, optionally cropped to an N/W/S/E area; each `static` field is set at every time."""
    if os.path.exists(target):
        print(f"[skip] {target}")
        return
    records = valid_time_records(gribs, area, (start, end))
    if times is not None:
        records = [record for record in records if record["time"].values[0] in times]
        if len(records) != len(times):
            raise ValueError(f"{len(times) - len(records)} of {len(times)} times have no record in {gribs}")
    if not records:
        raise ValueError(f"no valid times in {start}..{end} in {gribs}")
    ds = xr.concat(records, dim="time", combine_attrs="override").rename({"hybrid": "level"})
    ds = normalize_longitude(ds)
    for name in static:
        ds[name] = static_field(gribs, name, area).expand_dims(time=ds["time"].values)
    ds = ds.transpose("time", "level", "latitude", "longitude")
    tmp = target + ".tmp"
    ds.to_netcdf(tmp)
    os.replace(tmp, target)
    print(f"[out ] {target}  ({ds.sizes['time']} times)")


def grib_groups(requests):
    """GRIB targets split into model-level and level-1 groups."""
    gribs_ml = [t for r, t in requests if r["levelist"] != "1"]
    gribs_p = [t for r, t in requests if r["levelist"] == "1"]
    return gribs_ml, gribs_p


def conversion_window(cfg):
    """Valid-time window (start, end) kept in the converted netcdfs: convert_start/convert_end if
    set, else the whole download window."""
    if cfg["mode"] == "forecast":
        base = base_time(cfg)
        first, last = min(cfg["steps"]), max(cfg["steps"])
        start, end = ((base + dt.timedelta(hours=h)).isoformat() for h in (first, last))
    else:
        start, end = cfg["start"], cfg["end"]
    return cfg.get("convert_start", start), cfg.get("convert_end", end)


def convert(cfg, gribs_ml, gribs_p, file_ml, file_ml_p):
    """Offline GRIB -> netcdf conversion over the conversion window and convert_area (full box if unset)."""
    missing = [g for g in gribs_ml + gribs_p if not os.path.exists(g)]
    if missing:
        raise SystemExit(f"[fail] missing GRIB files: {missing}")
    start, end = conversion_window(cfg)
    area = cfg.get("convert_area")
    print(f"[conv] {start}..{end}, area {area or area_string(cfg)}", flush=True)
    build_netcdf(gribs_ml, file_ml, start, end, area)
    with xr.open_dataset(file_ml) as ds_ml:
        times = ds_ml["time"].values
    build_netcdf(gribs_p, file_ml_p, start, end, area, times, STATIC_FIELDS)


def log_utc(message, out=None):
    """UTC-stamped line to out (stdout if None) as one flushed write, so threads never splice
    lines; also the ecmwfapi client logger."""
    print(f"{utc_now():%Y-%m-%d %H:%M:%S}Z {message}\n", end="", file=out, flush=True)


def fetch(client, req, target, tries=3):
    """Run one request with its own client in at most `tries` submissions, logging to target's .log
    (with the traceback of a failure); True on success."""
    log_utc(f"[run ] {target}")
    try:
        with open(os.path.splitext(target)[0] + ".log", "a", buffering=1) as out:
            try:
                retrieve(client("mars", log=partial(log_utc, out=out)), req, target, out, tries)
            except Exception:
                traceback.print_exc(file=out)
                raise
    except Exception as exc:
        error = str(exc).partition("\n")[0]
        log_utc(f"[fail] {target}: {type(exc).__name__}: {error}")
        return False
    log_utc(f"[ok  ] {target}")
    return True


def main(stage="all", cfg=CONFIG):
    """Run the requested stage(s) for the configured download."""
    sys.stdout.reconfigure(line_buffering=True)
    if stage == "plan":
        plan(cfg)
        return
    os.makedirs(cfg["outdir"], exist_ok=True)
    stem = file_stem(cfg)
    file_ml = f"{stem}-ml.nc"
    file_ml_p = f"{stem}-ml-p.nc"
    file_ml_int = f"{stem}-ml-int.nc"
    requests = build_requests(cfg)
    gribs_ml, gribs_p = grib_groups(requests)

    if stage in ("download", "all"):
        check_base(cfg)
        warn_pending_requests()
        from ecmwfapi import ECMWFService

        with ThreadPoolExecutor(max_workers=cfg["parallel"]) as pool:
            try:
                succeeded = list(pool.map(lambda job: fetch(ECMWFService, *job), requests))
            except KeyboardInterrupt:
                log_utc("[intr] interrupted; submitted requests keep running at ECMWF,"
                        " their request ids are in the per-request .log files")
                os._exit(128 + signal.SIGINT)
        failed = [target for (_, target), ok in zip(requests, succeeded) if not ok]
        if failed:
            print(f"[fail] {len(failed)} of {len(requests)} requests failed, conversion skipped:")
            for target in failed:
                print(f"[fail] {target}")
            raise SystemExit(1)
        if cfg["convert"]:
            convert(cfg, gribs_ml, gribs_p, file_ml, file_ml_p)
        print(f"[done] download stage complete ({len(requests)} requests)")

    if stage == "convert":
        convert(cfg, gribs_ml, gribs_p, file_ml, file_ml_p)

    if stage == "process" or (stage == "all" and cfg["process"]):
        print(f"[proc] interpolating model levels -> {file_ml_int}", flush=True)
        prepare_ml_int(
            file_ml,
            file_ml_p,
            file_ml_int,
            z_top=cfg["z_top_m"],
            dz=cfg["dz_m"],
            time_chunk=cfg["proc_chunk_h"],
        )
        print(f"[out ] {file_ml_int}")

        if not cfg["keep_raw"]:
            for f in gribs_ml + gribs_p:
                if os.path.exists(f):
                    os.remove(f)


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "all"
    if arg not in STAGES:
        raise SystemExit(f"usage: {sys.argv[0]} [{'|'.join(STAGES)}] [TRUNCATION]  (got {arg!r})")
    main(arg, {**CONFIG, "truncation": int(sys.argv[2])} if len(sys.argv) > 2 else CONFIG)
