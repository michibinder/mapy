from pathlib import Path

import netCDF4
import numpy as np
import xarray as xr
from scipy.ndimage import uniform_filter1d

import jawara_column
import mw_propagation as mw
from filter import butterworth_filter

ROOT = Path(__file__).resolve().parents[2]
SEARCH_DIRS = (ROOT / "mapy/data/coral", ROOT / "data/coral-2018-06")
Z_RANGE_M = (15000.0, 100000.0)
MAX_ERROR_K = 20.0
MIN_STRETCH_M = 20000.0
TOP_GUARD_M = 2000.0
MIN_FILL = 0.9
MIN_ROWS = 30
BW_ORDER = 5
LAYERS_KM = ((20.0, 35.0), (35.0, 50.0), (50.0, 65.0), (65.0, 80.0))
DEFAULT_CUTOFF_M = 20e3
DEFAULT_DT_S = 10800.0
DEFAULT_DZ_M = 15e3
SLOW_CUTOFF_S = 6 * 3600.0
MIN_TIME_WEIGHT = 0.9
NOISE_DEPTH_KM = (0.5, 1.5, 2.5, 4.0, 6.25, 8.75, 12.5, 17.5, 25.0, 40.0)
NOISE_SHARE = {"T60": (0.49, 0.47, 0.51, 0.57, 0.62, 0.65, 0.73, 0.91, 1.0, 1.0),
               "T15": (0.51, 0.50, 0.54, 0.60, 0.64, 0.65, 0.71, 0.80, 0.95, 1.0)}


def night_path(stem, product):
    """Path of the CORAL file of one night and product (T2, T15, T60) in the search folders."""
    for folder in SEARCH_DIRS:
        path = folder / f"{stem}_{product}Z900.nc"
        if path.exists():
            return path
    raise FileNotFoundError(f"{stem}_{product}Z900.nc in {SEARCH_DIRS}")


def read_night(path):
    """Raw CORAL night file as float arrays: unix seconds, heights in m, temperature and its error, the file's fill kept."""
    with netCDF4.Dataset(path) as d:
        d.set_auto_mask(False)
        unix = float(d["time_offset"][0]) + d["time"][:].astype(float) / 1000.0
        z = d["altitude"][:].astype(float) + float(d["altitude_offset"][0]) + float(d["station_height"][0])
        temp = d["temperature"][:].astype(float)
        err = d["temperature_err"][:].astype(float)
    return unix, z, temp, err


def load_night(path):
    """Dataset of temperature and error (NaN where missing) on (time, z) between 15 and 100 km, with integration and step seconds as attributes."""
    unix, z, temp, err = read_night(path)
    with netCDF4.Dataset(path) as d:
        d.set_auto_mask(False)
        integration_s = float(np.median(d["integration_end_time"][:] - d["integration_start_time"][:])) / 1000.0
    times = np.datetime64(0, "s") + np.floor(unix).astype(np.int64).astype("timedelta64[s]")
    ms = np.rint((unix - unix[0]) * 1000.0)
    step_s = float(np.median(np.diff(ms))) / 1000.0 if len(ms) > 1 else np.nan
    bad = ~np.isfinite(temp) | (temp <= 0) | ~np.isfinite(err) | (err > MAX_ERROR_K)
    temp[bad] = np.nan
    err[bad] = np.nan
    keep = (z >= Z_RANGE_M[0]) & (z <= Z_RANGE_M[1])
    order = np.argsort(times)
    ds = xr.Dataset(
        {"temperature": (("time", "z"), temp[order][:, keep]), "error": (("time", "z"), err[order][:, keep])},
        coords={"time": times[order].astype("datetime64[ns]"), "z": z[keep]},
    )
    ds.attrs.update(integration_s=integration_s, step_s=step_s, source=str(path))
    return ds


def longest_run_only(temp, dz_m):
    """Copy of a (time, z) field with everything outside the longest finite stretch of each profile set to NaN, and short stretches removed."""
    out = np.full(temp.shape, np.nan)
    min_len = int(round(MIN_STRETCH_M / dz_m))
    for i, row in enumerate(temp):
        edges = np.diff(np.concatenate(([0], np.isfinite(row).astype(int), [0])))
        starts, stops = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
        if len(starts) == 0:
            continue
        k = np.argmax(stops - starts)
        if stops[k] - starts[k] >= min_len:
            out[i, starts[k]:stops[k]] = row[starts[k]:stops[k]]
    return out


def below_top_guard(field, dz_m):
    """Copy of a (time, z) field with the uppermost TOP_GUARD_M of the finite values of every profile set to NaN."""
    finite = np.isfinite(field)
    above = np.cumsum(finite[:, ::-1], axis=1)[:, ::-1]
    return np.where(finite & (above > int(round(TOP_GUARD_M / dz_m))), field, np.nan)


def highpass(temp, z, cutoff_m):
    """Perturbation and background of a (time, z) field from the vertical Butterworth filter of filter.py with the profile
    mirrored at both ends, after masking to the longest finite stretch; the perturbation ends TOP_GUARD_M below the top."""
    dz = float(np.median(np.diff(z)))
    masked = longest_run_only(temp, dz)
    tprime, background = butterworth_filter(masked, cutoff=1.0 / cutoff_m, fs=1.0 / dz, order=BW_ORDER, mode="both",
                                            mirror_top=True)
    return below_top_guard(tprime, dz), background


def top_height(field, z):
    """Height of the uppermost finite value of every profile of a (time, z) field, NaN for a profile without one."""
    finite = np.isfinite(field)
    top = z[field.shape[1] - 1 - np.argmax(finite[:, ::-1], axis=1)]
    return np.where(finite.any(axis=1), top, np.nan)


def noise_amplitude(error, temp, z, product):
    """Random noise of T': the stated error times its measured share NOISE_SHARE at the depth below the top of the
    profile's longest finite stretch; the stated error itself for a product without a measured share."""
    if product not in NOISE_SHARE:
        return error
    top = top_height(longest_run_only(temp, float(np.median(np.diff(z)))), z)
    return error * np.interp((top[:, None] - z[None, :]) / 1e3, NOISE_DEPTH_KM, NOISE_SHARE[product])


def highpass_gain(lambda_z_m, cutoff_m, dz_m=100.0):
    """Amplitude kept by highpass for a sine of vertical wavelength lambda_z (zero-phase Butterworth, bilinear frequency warping)."""
    ratio = np.tan(np.pi * dz_m / np.asarray(lambda_z_m, float)) / np.tan(np.pi * dz_m / cutoff_m)
    return ratio ** (2 * BW_ORDER) / (1.0 + ratio ** (2 * BW_ORDER))


def jawara_on_lidar(times, z, name="t"):
    """JAWARA variable interpolated linearly in time and height to the lidar grid (NaN outside the JAWARA range)."""
    margin = np.timedelta64(2, "h")
    ds = jawara_column.load_window(jawara_column.OUT, times[0] - margin, times[-1] + margin)
    return ds[name].interp(time=times, z=z).values


def energy_density(tprime, background, z):
    """Pointwise potential energy 0.5 (g/N)^2 (T'/T0)^2 in J/kg, NaN where N^2 is not positive."""
    g = mw.gravity(z)
    n2 = mw.buoyancy_frequency_sq(background, z, g)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n2 > 0, 0.5 * g ** 2 / n2 * (tprime / background) ** 2, np.nan)


def windowed(field, times, z, dt_s, dz_m):
    """Running mean over dt_s x dz_m around every point (edges inclusive), NaN where under 90 % of the nominal window holds data."""
    ts = (times - times[0]) / np.timedelta64(1, "s")
    step = float(np.median(np.diff(ts))) if len(ts) > 1 else np.inf
    size = 2 * int(round(dz_m / 2.0 / float(np.median(np.diff(z))))) + 1
    nominal = (int(np.floor(dt_s / step + 1e-9)) + 1) * size
    finite = np.isfinite(field)
    sum_v = uniform_filter1d(np.where(finite, field, 0.0), size, axis=1, mode="constant", cval=0.0) * size
    sum_n = uniform_filter1d(finite.astype(float), size, axis=1, mode="constant", cval=0.0) * size
    inside = (np.abs(ts[:, None] - ts[None, :]) <= dt_s / 2.0 + 1e-6).astype(float)
    total_v, total_n = inside @ sum_v, inside @ sum_n
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where((total_n > 0) & (total_n >= MIN_FILL * nominal - 1e-6), total_v / total_n, np.nan)


def potential_energy(tprime, noise_amplitude, background, times, z, dt_s, dz_m):
    """Windowed Ep with the same window of the noise amplitude subtracted (never below zero), and the windowed noise term."""
    e = energy_density(tprime, background, z)
    e_noise = np.where(np.isfinite(e), energy_density(noise_amplitude, background, z), np.nan)
    ep = windowed(e, times, z, dt_s, dz_m)
    ep_noise = windowed(e_noise, times, z, dt_s, dz_m)
    return np.maximum(ep - ep_noise, 0.0), ep_noise


def time_split(tprime, error, times, cutoff_s, integration_s):
    """T' split along time by a Gaussian low-pass with half amplitude at the period cutoff_s: slow part, fast part and the
    noise amplitude of each for overlapping profiles, NaN where under MIN_TIME_WEIGHT of the kernel holds data."""
    ts = (times - times[0]) / np.timedelta64(1, "s")
    sigma = cutoff_s * np.sqrt(np.log(2.0) / 2.0) / np.pi
    step = float(np.median(np.diff(ts))) if len(ts) > 1 else np.inf
    lag = np.abs(ts[:, None] - ts[None, :])
    kernel = np.exp(-0.5 * (lag / sigma) ** 2)
    overlap = np.clip(1.0 - lag / integration_s, 0.0, None) if integration_s > 0 else np.eye(len(ts))
    finite = np.isfinite(tprime) & np.isfinite(error)
    err = np.where(finite, error, 0.0)
    weight = kernel @ finite.astype(float)
    filled = finite & (weight >= MIN_TIME_WEIGHT * max(np.sqrt(2.0 * np.pi) * sigma / step, 1.0))
    summed = kernel ** 2 @ err ** 2
    for d in range(1, len(ts)):
        shared = np.diagonal(overlap, d)
        if not shared.any():
            break
        summed += 2.0 * (kernel[:, :-d] * kernel[:, d:]) @ (shared[:, None] * err[:-d] * err[d:])
    with np.errstate(invalid="ignore", divide="ignore"):
        slow = np.where(filled, kernel @ np.where(finite, tprime, 0.0) / weight, np.nan)
        var_slow = np.where(filled, summed / weight ** 2, np.nan)
        var_fast = np.maximum(err ** 2 - 2.0 * err * ((kernel * overlap) @ err) / weight + var_slow, 0.0)
    return slow, tprime - slow, np.sqrt(var_slow), np.sqrt(var_fast)


def time_split_gain(period_s, cutoff_s=SLOW_CUTOFF_S):
    """Amplitude that time_split leaves in the slow part for a wave of the given period (long record)."""
    return 0.5 ** ((cutoff_s / np.asarray(period_s, float)) ** 2)


def above_noise(profile, signal, noise):
    """Profile kept only where the noise-corrected signal exceeds its noise term."""
    return np.where(signal > noise, profile, np.nan)


def masked_mean(values, min_count=1, axis=0):
    """Mean of the finite values along axis, NaN where fewer than min_count are finite."""
    count = np.isfinite(values).sum(axis=axis)
    return np.where(count >= min_count, np.nansum(values, axis=axis) / np.maximum(count, 1), np.nan)


def layer_means(ep, z):
    """Arithmetic mean of Ep per time over the layers LAYERS_KM, shape (time, layer)."""
    out = np.full((ep.shape[0], len(LAYERS_KM)), np.nan)
    for k, (lo, hi) in enumerate(LAYERS_KM):
        out[:, k] = masked_mean(ep[:, (z >= lo * 1e3) & (z < hi * 1e3)], axis=1)
    return out


def hourly(field, times):
    """Hours (datetime64[s]) fully inside the night and the field linearly interpolated to them along axis 0, no extrapolation."""
    first = times[0].astype("datetime64[h]")
    first = first if first >= times[0] else first + np.timedelta64(1, "h")
    last = times[-1].astype("datetime64[h]")
    hours = np.arange(first, last + np.timedelta64(1, "h"), np.timedelta64(1, "h")).astype("datetime64[s]")
    ts = (times - times[0]) / np.timedelta64(1, "s")
    hs = (hours - times[0]) / np.timedelta64(1, "s")
    i0 = np.clip(np.searchsorted(ts, hs, side="right") - 1, 0, len(ts) - 1)
    i1 = np.minimum(i0 + 1, len(ts) - 1)
    span = ts[i1] - ts[i0]
    w = np.where(span > 0, (hs - ts[i0]) / np.where(span > 0, span, 1.0), 0.0)
    w = w.reshape((-1,) + (1,) * (field.ndim - 1))
    return hours, np.where(w == 0, field[i0], (1 - w) * field[i0] + w * field[i1])


def night_products(stem, product="T60", cutoff_m=DEFAULT_CUTOFF_M, dt_s=DEFAULT_DT_S, dz_m=DEFAULT_DZ_M,
                   slow_cutoff_s=SLOW_CUTOFF_S):
    """Dataset on (time, z) of one night: T', background, noise amplitude, Ep and its noise term; the same for the slow
    (stationary) and the fast (moving) part of T' in time; the JAWARA leak and Ep with the leak removed from T'."""
    night = load_night(night_path(stem, product))
    times, z = night["time"].values, night["z"].values
    temp, err = night["temperature"].values, night["error"].values
    tprime, background = highpass(temp, z, cutoff_m)
    noise = noise_amplitude(err, temp, z, product)
    slow, fast, noise_slow, noise_fast = time_split(tprime, noise, times, slow_cutoff_s, night.attrs["integration_s"])
    ep, ep_noise = potential_energy(tprime, noise, background, times, z, dt_s, dz_m)
    ep_stationary, ep_noise_stationary = potential_energy(slow, noise_slow, background, times, z, dt_s, dz_m)
    ep_moving, ep_noise_moving = potential_energy(fast, noise_fast, background, times, z, dt_s, dz_m)
    leak_temp = np.where(np.isfinite(temp), jawara_on_lidar(times, z), np.nan)
    tprime_leak, background_leak = highpass(leak_temp, z, cutoff_m)
    ep_leak = windowed(energy_density(tprime_leak, background_leak, z), times, z, dt_s, dz_m)
    ep_noleak, _ = potential_energy(tprime - tprime_leak, noise, background, times, z, dt_s, dz_m)
    fields = dict(temperature=temp, error=err, noise=noise, tprime=tprime, background=background, tprime_stationary=slow,
                  ep=ep, ep_noise=ep_noise, ep_stationary=ep_stationary, ep_noise_stationary=ep_noise_stationary,
                  ep_moving=ep_moving, ep_noise_moving=ep_noise_moving, tprime_leak=tprime_leak, ep_leak=ep_leak,
                  ep_noleak=ep_noleak)
    ds = xr.Dataset({k: (("time", "z"), v) for k, v in fields.items()}, coords={"time": times.astype("datetime64[ns]"), "z": z})
    ds.attrs.update(night.attrs, stem=stem, product=product, cutoff_m=cutoff_m, dt_s=dt_s, dz_m=dz_m,
                    slow_cutoff_s=slow_cutoff_s, min_fill=MIN_FILL)
    return ds
