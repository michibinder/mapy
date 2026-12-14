import sys
from pathlib import Path

from pmaputils.preprocessing.background import ifs
from pmaputils.preprocessing.background.ifs import (
    BASE_CYCLE_HOURS,
    CYCLE_HOURS,
    RUN_LAG_HOURS,
    STATIC_FIELDS,
    area_bounds,
    build_netcdf,
    count_messages,
    expected_fields,
    fetch,
    grib_groups,
    log_utc,
    normalize_longitude,
    retrieve,
    step_list,
)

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

STAGES = ("plan", "download", "convert", "process", "all")
SETTING_KEYS = {
    "grid": "grid",
    "params_ml": "params_ml",
    "truncation": "truncation",
    "parallel": "parallel",
    "convert_area": "convert_area",
    "convert_start": "convert_start",
    "convert_end": "convert_end",
    "z_top_m": "z_top_m",
    "dz_m": "dz_m",
    "proc_chunk_h": "time_chunk",
    "keep_raw": "keep_grib",
}
__all__ = (
    "BASE", "BASE_CYCLE_HOURS", "CONFIG", "CYCLE_HOURS", "RUN_LAG_HOURS", "SCRATCH", "STATIC_FIELDS", "area_bounds",
    "area_string", "base_request", "base_time", "build_netcdf", "build_requests", "count_messages", "expected_fields",
    "fetch", "file_stem", "grib_groups", "log_utc", "main", "normalize_longitude", "retrieve", "settings", "step_list",
)


def area_string(cfg):
    """N/W/S/E MARS area: the configured box, else the box around lat/lon."""
    if "area" in cfg:
        return cfg["area"]
    n = cfg["lat"] + cfg["box_lat_deg"] / 2
    s = cfg["lat"] - cfg["box_lat_deg"] / 2
    w = cfg["lon"] - cfg["box_lon_deg"] / 2
    e = cfg["lon"] + cfg["box_lon_deg"] / 2
    return f"{n}/{w}/{s}/{e}"


def settings(cfg):
    """pmaputils settings of a configuration dictionary, with this module's forecast availability constants."""
    if cfg["mode"] == "forecast":
        chunks = cfg.get("step_chunks")
        window = {"base": cfg["base"], "steps": tuple(cfg["steps"]),
                  "step_chunks": tuple(tuple(chunk) for chunk in chunks) if chunks else None}
    else:
        window = {"start": cfg["start"], "end": cfg["end"]}
    values = {key: cfg[name] for name, key in SETTING_KEYS.items() if name in cfg}
    return ifs.Settings(name=cfg["name"], outdir=cfg["outdir"], area=area_string(cfg), run_lag_hours=RUN_LAG_HOURS,
                        base_cycle_hours=BASE_CYCLE_HOURS, **window, **values)


def base_request(cfg, cycles):
    """Request keys shared by every MARS request of one date x time product of cycles."""
    return ifs.base_request(settings(cfg), cycles)


def base_time(cfg):
    """Configured forecast base time as a datetime."""
    return settings(cfg).base_time


def file_stem(cfg):
    """Path prefix of every file of this download; a spectral truncation adds _t<N> to the name."""
    return ifs.file_stem(settings(cfg))


def build_requests(cfg):
    """List of (request, target) for the configured mode."""
    return ifs.build_requests(settings(cfg))


def stages(stage, cfg):
    """pmaputils stages of a stage: download also converts when cfg["convert"], all also processes when cfg["process"]."""
    if stage not in ("download", "all"):
        return [stage]
    return ["download"] + ["convert"] * bool(cfg["convert"]) + ["process"] * (stage == "all" and bool(cfg["process"]))


def main(stage="all", cfg=CONFIG):
    """Run the requested stage(s) for the configured download."""
    sys.stdout.reconfigure(line_buffering=True)
    ifs.run(settings(cfg), stages(stage, cfg))


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "all"
    if arg not in STAGES:
        raise SystemExit(f"usage: {sys.argv[0]} [{'|'.join(STAGES)}] [TRUNCATION]  (got {arg!r})")
    main(arg, {**CONFIG, "truncation": int(sys.argv[2])} if len(sys.argv) > 2 else CONFIG)
