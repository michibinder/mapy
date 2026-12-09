import argparse
import datetime as dt
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import xarray as xr

import coral_epot
import jawara_column
import mw_propagation as mw

REFERENCE_WAVELENGTH_M = 200e3
CRITICAL_START_M = mw.LAUNCH_LAYER_M[1]
SECTOR_AZIMUTHS_DEG = np.arange(180.0, 300.1, 2.0)
POLAR_AZIMUTHS_DEG = np.arange(0.0, 360.0, 5.0)
WAVELENGTHS_M = 10.0 ** np.linspace(4.0, 6.0, 41)
JET_LAYER_M = (20e3, 70e3)
MINIMUM_TOP_M = 100e3
ROOT = Path(__file__).resolve().parents[2]
TABLE = ROOT / "mapy/data/jawara/coral_jawara_hours.nc"
PRODUCT = "T60"
CUTOFF_M = 20e3
CUTOFF_ALT_M = 15e3
SINGLE_PROFILE_DT_S = 0.0
NARROW_DZ_M = 5e3
Z_STEP = 10
EP_NOISE = dict(ep="ep_noise", ep_stationary="ep_noise_stationary", ep_moving="ep_noise_moving")
EP_VARIANTS = dict(_narrow=("T60", CUTOFF_M, NARROW_DZ_M), _cut15=("T60", CUTOFF_ALT_M, coral_epot.DEFAULT_DZ_M),
                   _t15=("T15", CUTOFF_M, coral_epot.DEFAULT_DZ_M))
LAYER_FIELDS = ("ep_layer", "ep_leak_layer", "ep_layer_15km")
NIGHT_ATTRS = ("stem", "window_start", "window_end", "hours_with_data", "hours_in_window")
N_WORKERS = 8
ZLIB_LEVEL = 4


def headwind_of(u, v, z, u_min):
    """Per hour: launch wind, forcing azimuth, headwind (time, z) and critical level of the wave pointing against the launch wind."""
    u_launch, v_launch = (mw.layer_mean(x, z, *mw.LAUNCH_LAYER_M) for x in (u, v))
    azimuth = mw.forcing_azimuth(u_launch, v_launch)
    u_par = np.stack([mw.along_wave_wind(uu, vv, az)[:, 0] for uu, vv, az in zip(u, v, azimuth)])
    launch = -np.hypot(u_launch, v_launch)
    critical = mw.critical_level(z, u_par[..., None], launch[:, None], u_min, CRITICAL_START_M)[:, 0]
    return u_launch, v_launch, azimuth, -u_par, critical


def zonal_levels(u, z):
    """Per hour: lowest height above the launch layer with u <= 0 (NaN for an easterly launch wind, inf if none), and height
    and value of the minimum of u between the jet maximum of 20-70 km and 100 km (NaN height if it lies at 100 km)."""
    launch = mw.layer_mean(u, z, *mw.LAUNCH_LAYER_M)
    critical = mw.critical_level(z, -u[..., None], -launch[:, None], 0.0, CRITICAL_START_M)[:, 0]
    in_jet = (z >= JET_LAYER_M[0]) & (z <= JET_LAYER_M[1])
    jet = z[in_jet][np.argmax(u[:, in_jet], axis=1)]
    above = np.where((z > jet[:, None]) & (z <= MINIMUM_TOP_M), u, np.inf)
    k = np.argmin(above, axis=1)
    return critical, np.where(z[k] < MINIMUM_TOP_M, z[k], np.nan), u[np.arange(len(k)), k]


def broken_at_jumps(x, y, jump, measured=None):
    """x and y with a point (x repeated, y NaN) inserted wherever consecutive values of measured (default x) differ by
    more than jump, so that a line breaks there."""
    measured = x if measured is None else measured
    cut = np.flatnonzero(np.abs(np.diff(measured)) > jump) + 1
    return np.insert(x, cut, x[cut]), np.insert(y, cut, np.nan)


def wind_diagnostics(jw):
    """Hourly mountain-wave diagnostics of a JAWARA window (jawara_column.load_window), with and without tides."""
    z = jw.z.values.astype(float)
    u, v, t = (jw[k].values.astype(float) for k in ("u", "v", "t"))
    u_free, v_free = u - jw.u_tide.values, v - jw.v_tide.values
    u_min = float(mw.inertial_limit(REFERENCE_WAVELENGTH_M, mw.coriolis(jawara_column.SITE_LAT)))
    u_launch, v_launch, azimuth, headwind, critical = headwind_of(u, v, z, u_min)
    _, _, azimuth_free, headwind_free, critical_free = headwind_of(u_free, v_free, z, u_min)
    n2 = mw.buoyancy_frequency_sq(t, z, mw.gravity(z))
    lambda_z = mw.vertical_wavelength(mw.vertical_wavenumber_sq(-headwind[..., None], n2, mw.scale_height(t)))[..., 0]
    reach, _ = mw.highest_level(z, u, v, t, POLAR_AZIMUTHS_DEG, WAVELENGTHS_M, jawara_column.SITE_LAT)
    sector, _ = mw.highest_level(z, u, v, t, SECTOR_AZIMUTHS_DEG, WAVELENGTHS_M, jawara_column.SITE_LAT)
    sector_free, _ = mw.highest_level(z, u_free, v_free, t, SECTOR_AZIMUTHS_DEG, WAVELENGTHS_M, jawara_column.SITE_LAT)
    profiles = dict(u=u, v=v, t=t, p=jw.p.values, u_free=u_free, v_free=v_free, u_sdt=jw.u_sdt.values,
                    v_sdt=jw.v_sdt.values, headwind=headwind,
                    headwind_free=headwind_free, lambda_z=np.where(headwind > u_min, lambda_z, np.nan),
                    share=mw.reaching_share(z, sector), share_free=mw.reaching_share(z, sector_free))
    zonal = dict(zip(("zonal_critical_level", "zonal_minimum_level", "zonal_minimum_wind"), zonal_levels(u, z)))
    zonal_free = {f"{k}_free": a for k, a in zip(zonal, zonal_levels(u_free, z))}
    hourly = dict(u_launch=u_launch, v_launch=v_launch, forcing_azimuth=azimuth, forcing_azimuth_free=azimuth_free,
                  critical_level=critical, critical_level_free=critical_free, **zonal, **zonal_free)
    out = xr.Dataset(
        {**{k: (("time", "z"), a.astype(np.float32)) for k, a in profiles.items()},
         **{k: (("time",), a) for k, a in hourly.items()},
         "reach": (("time", "azimuth", "wavelength"), reach.astype(np.float32))},
        coords=dict(time=jw.time.values, z=z, azimuth=POLAR_AZIMUTHS_DEG, wavelength=WAVELENGTHS_M),
    )
    out.attrs.update(u_min=u_min, reference_wavelength_m=REFERENCE_WAVELENGTH_M, launch_layer_m=mw.LAUNCH_LAYER_M,
                     critical_start_m=CRITICAL_START_M, sector_azimuths_deg=SECTOR_AZIMUTHS_DEG[[0, -1]],
                     site_latitude=jawara_column.SITE_LAT)
    return out


def hourly_fields(ds, names):
    """Window of the profiles of a night_products Dataset that hold T', the full hours inside it and the named fields
    at these hours; None without T'."""
    finite = np.flatnonzero(np.isfinite(ds.tprime.values).any(axis=1))
    if len(finite) == 0:
        return None
    sel = slice(finite[0], finite[-1] + 1)
    times = ds.time.values[sel]
    fields = {k: coral_epot.hourly(ds[k].values[sel], times)[1] for k in names}
    return (times[0], times[-1]), coral_epot.hourly(ds.tprime.values[sel], times)[0].astype("datetime64[ns]"), fields


def energy_parts(fields):
    """Total, stationary and moving Ep of hourly fields, each NaN where not above its own noise term."""
    return {k: coral_epot.above_noise(fields[k], fields[k], fields[n]) for k, n in EP_NOISE.items()}


def on_hours(values, hours, target):
    """Rows of values (given at hours) placed on the target hours, NaN where an hour is missing."""
    out = np.full((len(target),) + values.shape[1:], np.nan)
    found = np.isin(target, hours)
    out[found] = values[np.searchsorted(hours, target[found])]
    return out


def lidar_hours(stem):
    """Hourly lidar fields of one night as a dict (window, hours, 1 km profiles, layer means), or (None, reason)."""
    names = (*EP_NOISE, *EP_NOISE.values(), "ep_leak", "ep_noleak")
    night = coral_epot.night_products(stem, PRODUCT, CUTOFF_M, SINGLE_PROFILE_DT_S)
    main = hourly_fields(night, names)
    if main is None:
        return None, "no_finite_tprime"
    window, hours, fields = main
    if len(hours) == 0:
        return None, "no_full_hour"
    z = night.z.values
    profiles = dict(energy_parts(fields), ep_noise=fields["ep_noise"], ep_leak=fields["ep_leak"],
                    ep_noleak=coral_epot.above_noise(fields["ep_noleak"], fields["ep_noleak"], fields["ep_noise"]))
    layers = dict(ep_layer=coral_epot.layer_means(fields["ep"], z), ep_leak_layer=coral_epot.layer_means(fields["ep_leak"], z))
    for suffix, (product, cutoff_m, dz_m) in EP_VARIANTS.items():
        other = coral_epot.night_products(stem, product, cutoff_m, SINGLE_PROFILE_DT_S, dz_m)
        variant = hourly_fields(other, tuple(EP_NOISE) + tuple(EP_NOISE.values()))
        if not np.array_equal(other.z.values, z):
            raise ValueError(f"height grid of {product} differs from {PRODUCT}")
        if variant is None:
            profiles.update({f"{k}{suffix}": np.full(fields["ep"].shape, np.nan) for k in EP_NOISE})
            continue
        profiles.update({f"{k}{suffix}": on_hours(v, variant[1], hours) for k, v in energy_parts(variant[2]).items()})
        if suffix == "_cut15":
            layers["ep_layer_15km"] = on_hours(coral_epot.layer_means(variant[2]["ep"], z), variant[1], hours)
    return dict(window=window, hours=hours, z=z[::Z_STEP], profiles={k: v[:, ::Z_STEP] for k, v in profiles.items()},
                layers=layers, data_hours=int(np.isfinite(fields["ep"]).any(axis=1).sum()), n_hours=len(hours)), None


def night_rows(stem):
    """Rows of one night as a Dataset on (time, ...), or (None, reason) when the night gives no row."""
    try:
        lidar, reason = lidar_hours(stem)
        if lidar is None:
            return None, reason
        hours = lidar["hours"]
        jw = jawara_column.load_window(jawara_column.OUT, hours[0], hours[-1])
        keep = np.isin(hours, jw.time.values)
        if not keep.any():
            return None, "no_jawara"
        diag = wind_diagnostics(jw.sel(time=hours[keep]))
    except Exception as exc:
        return None, f"error_{type(exc).__name__}"
    layers = dict(layer=np.arange(len(coral_epot.LAYERS_KM)),
                  layer_bottom_km=("layer", [lo for lo, _ in coral_epot.LAYERS_KM]),
                  layer_top_km=("layer", [hi for _, hi in coral_epot.LAYERS_KM]))
    profile = {k: (("time", "z_lidar"), v[keep].astype(np.float32)) for k, v in lidar["profiles"].items()}
    layer = {k: (("time", "layer"), lidar["layers"][k][keep]) for k in LAYER_FIELDS}
    out = diag.assign(**profile, **layer).assign_coords(z_lidar=lidar["z"], **layers)
    out.attrs.update(stem=stem, window_start=str(lidar["window"][0]), window_end=str(lidar["window"][1]),
                     hours_with_data=lidar["data_hours"], hours_in_window=lidar["n_hours"])
    return out, None


def build_table(out=TABLE, workers=N_WORKERS, limit=None):
    """Run all nights in a process pool, write the table file, return the count of nights without rows by reason."""
    stems = sorted(p.name[: -len(f"_{PRODUCT}Z900.nc")] for p in (ROOT / "mapy/data/coral").glob(f"*_{PRODUCT}Z900.nc"))[:limit]
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(night_rows, stems, chunksize=4))
    parts = [r for r, _ in results if r is not None]
    reasons = {}
    for _, reason in results:
        if reason is not None:
            reasons[reason] = reasons.get(reason, 0) + 1
    nights = [p.attrs for p in parts]
    wind_attrs = {k: v for k, v in parts[0].attrs.items() if k not in NIGHT_ATTRS}
    table = xr.concat([p.assign(night=("time", np.full(p.sizes["time"], i, np.int32))).drop_attrs() for i, p in enumerate(parts)],
                      dim="time", data_vars="all", coords="minimal", compat="override")
    table = table.assign(
        night_stem=("night_index", [n["stem"] for n in nights]),
        night_window_start=("night_index", np.array([n["window_start"] for n in nights], "datetime64[ns]")),
        night_window_end=("night_index", np.array([n["window_end"] for n in nights], "datetime64[ns]")),
        night_hours_with_data=("night_index", np.array([n["hours_with_data"] for n in nights], np.int32)),
        night_hours_in_window=("night_index", np.array([n["hours_in_window"] for n in nights], np.int32)))
    table.attrs.update(wind_attrs, products=PRODUCT, cutoff_m=CUTOFF_M, cutoff_alt_m=CUTOFF_ALT_M,
                       single_profile_dt_s=SINGLE_PROFILE_DT_S, z_step_levels=Z_STEP, nights_total=len(stems),
                       slow_cutoff_s=coral_epot.SLOW_CUTOFF_S, narrow_dz_m=NARROW_DZ_M,
                       nights_with_rows=len(parts), nights_without_rows=str(reasons),
                       created=dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    encoding = {k: dict(zlib=True, complevel=ZLIB_LEVEL) for k, v in table.data_vars.items() if v.dtype.kind in "fiu"}
    table.to_netcdf(out, format="NETCDF4", encoding=encoding)
    return reasons


def load_table(path=TABLE):
    """The table of hourly CORAL Ep and JAWARA wind diagnostics, loaded."""
    with xr.open_dataset(path) as ds:
        return ds.load()


def column_at_rows(table, name, lags_h=(0,), path=jawara_column.OUT):
    """Column-file variable at the row times plus each lag (h), on the lidar heights (nearest level): (lag, time, z_lidar)."""
    with xr.open_dataset(path) as col:
        times, z, field = col.time.values, col.z.values, col[name].values
    rows = np.searchsorted(times, table.time.values)
    if not np.array_equal(times[rows], table.time.values):
        raise ValueError("a row time is missing from the column file")
    kz = np.abs(z[None, :] - table.z_lidar.values[:, None]).argmin(axis=1)
    return np.stack([field[rows + lag][:, kz] for lag in lags_h])


def main():
    """Command-line entry point: build the table."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=TABLE)
    parser.add_argument("--workers", type=int, default=N_WORKERS)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    print(build_table(args.out, args.workers, args.limit), file=sys.stderr)


if __name__ == "__main__":
    main()
