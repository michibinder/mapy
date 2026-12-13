#!/usr/bin/env python3

import argparse
import os
import time
from functools import partial
from multiprocessing import Pool
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cube_sgw")
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import matplotlib
matplotlib.use("Agg")
import imageio.v2 as imageio
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.cm import ScalarMappable
from matplotlib.colors import ListedColormap, LogNorm, Normalize
import netCDF4
import numpy as np
import pyvista as pv
import xarray as xr
from cmcrameri import cm
from matplotlib.transforms import blended_transform_factory
from scipy.ndimage import gaussian_filter
from scipy.signal import find_peaks
from vtkmodules.vtkRenderingCore import vtkCoordinate

import cmaps
import cube_lid as cl
import dyn_overview
import filter as mfilter
import plt_helper
from airglow_cameras import km_text

PLOT_NAME = "cube_sgw"
STYLE_FILE = Path(__file__).with_name("latex_default.mplstyle")

Y_WALL_M = 0.0
WINDOW_WIDTH_M = 25000.0
WINDOW_TOP_M = 25000.0
LAMBDA2_PERCENTILE = 8.0
VORTICITY_PERCENTILE = 99.5
SCALE_PERCENTILE = 99.5
RANGE_ZMIN_OFFSET_M = 5000.0
DOUBLING_MAXIMA = (0.2, 0.8, 2.0, 8.0, 16.0, 32.0, 64.0, 256.0)
DOUBLING_STEPS = 5
N_FLUX_ALTITUDES = 6
SERIES_REPORT_HOURS = (2.5, 3.0, 3.5, 4.0)

MF_CUTOFF_M = 15000.0
MF_DENSITY_WEIGHTED = True
MF_SCALE = 1.0e3 if MF_DENSITY_WEIGHTED else 1.0
MF_LABEL = (r"MF$_x$ / mPa" if MF_DENSITY_WEIGHTED else r"$\overline{u'w'}$ / m$^2\,$s$^{-2}$")
MF_SYMBOL = (r"MF$_x = \bar\rho\,\overline{u'w'}$" if MF_DENSITY_WEIGHTED else r"$\overline{u'w'}$")

W_CMAP = cmaps.get_w_cmap()
W_LABEL = r"$w$ / m$\,$s$^{-1}$"
VORTICITY_CMAP = cmaps.get_centered_cmap(cm.bam, "0.6")
LAMBDA2_SURFACE_STYLE = {"silhouette": {"color": "black", "line_width": 1.5}}
HEIGHT_CMAP = cm.batlow
HEIGHT_CMAP_TOP = 0.9
TICK_STEPS = (0.5, 1.0, 2.0, 2.5, 5.0, 10.0, 20.0, 25.0, 50.0, 100.0)

PROFILE_WIDTH_PX = 140.0
PROFILE_GAP_PX = 22.0
PROFILE_LABEL_FONT_SIZE = 9
PROFILE_MARGIN = 1.05
PROFILE_NEGATIVE_FRAC = 0.05
PROFILE_COLOR = "#00a000"
PROFILE_LINE_WIDTH = 1.8
PROFILE_HALO = plt_helper.halo(3.2, "white")
PROFILE_FILL = {"color": "0.55", "alpha": 0.8, "linewidth": 0.0}
PROFILE_FONT_SIZE = 10
ISENTROPE_LINE_WIDTH = 0.45
ISENTROPE_LINE_COLOR = "black"
TEXT_HALO = plt_helper.halo(2.5, "white")

TRACE_RISE_KM = 4.0
TRACE_AXIS_OFFSET_PT = 4.0
TRACE_AXIS_WIDTH = 1.6
PEAK_PROMINENCE_FRAC = 0.2
PEAK_MARKER = {"marker": "o", "markersize": 3.5, "markeredgecolor": "black", "markeredgewidth": 0.5,
               "linestyle": "none", "zorder": 3}
PERIOD_LABEL_X = 0.015
PERIOD_LABEL_DZ_KM = 0.3
PERIOD_FONT_SIZE = 10
PERIOD_LABEL_ZORDER = 5

OVERTURN_CMAP_TOP = 0.8
OVERTURN_CMAP = ListedColormap(cm.lajolla_r(np.linspace(0.0, OVERTURN_CMAP_TOP, 256)))
OVERTURN_BAND_FRACS = (0.25, 0.75)
OVERTURN_LINE_FRACS = (0.25, 0.5, 0.75)
OVERTURN_HALF_WIDTH_M = 500.0
OVERTURN_CLIM_DECADES = 2.0
OVERTURN_REPORT_STEP_M = 2500.0
OVERTURN_LINE_STYLE = {"color": "black", "linestyle": "--", "linewidth": 0.9,
                       "path_effects": plt_helper.halo(2.4, "white")}
OVERTURN_LABEL = r"share of cells with $\partial\theta/\partial z < 0$"
OVERTURN_SHORT_LABEL = r"$\partial\theta/\partial z < 0$ share"
LOG_TICK_MANTISSAS = (1.0, 3.0)

WAVE_POINT_OFFSET_M = 5000.0
STRENGTH_SCALE = 1.0e5
STRENGTH_UNIT = r"10$^{-5}$ s$^{-2}$"
GAUSSIAN_TRUNCATE = 4.0
STRIP_MARGIN = 0.05
STRIP_TICKS = 4
STRIP_TICK_EDGE = 0.12
STRIP_LABEL_PAD_PT = 4.0
STRIP_FONT_SIZE = 9
STRIP_LINE_WIDTH = 1.0
STRIP_COLOR = "black"
SKIPPED_PEAK_MARKER = {**PEAK_MARKER, "markerfacecolor": "none"}
STRIP_MARKER = {**PEAK_MARKER, "color": "white"}
WAVE_POINT_MARKER = {"marker": "o", "markersize": 7.0, "markerfacecolor": "black", "markeredgecolor": "white",
                     "markeredgewidth": 1.2, "linestyle": "none", "zorder": 4}

ISENTROPE_SPACING_M = 250.0
SPLIT_LINE_COLOR = "black"
SPLIT_LINE_WIDTH = 2.0
WALL_NUDGE = 5e-3
CAMERA_AZIMUTH_DEG = -10.0
CAMERA_ELEVATION_DEG = 2.0
CAMERA_ZOOM = 1.0
WALL_CORNER = "xmax_ymin" if CAMERA_AZIMUTH_DEG < 0 else "xmin_ymin"
WINDOW_SIZE_3D = (1950, 1430)
LABEL_STEPS_KM = (1.0, 2.0, 5.0, 10.0, 20.0)
X_LABEL_MAX_INTERVALS = 8
Z_LABEL_MAX_INTERVALS = 4
Z_LABEL_OFFSET_M = 150.0
FONT_SIZE_3D = 20
IMAGE_PAD_FRACS = (0.0, 0.065)

CURSOR_STYLE = {"color": "black", "linestyle": "--", "linewidth": 1.4, "zorder": 4,
                "path_effects": plt_helper.halo(3.0, "white")}
LEVEL_LINE_WIDTH = 1.3
SERIES_LINE_WIDTH = 0.9
ZERO_LINE_STYLE = {"color": "0.5", "linewidth": 0.6}
FIGURE_SIZE_IN = (16.0, 11.0)
DPI = 150
GRID_WIDTHS = (1.55, 0.06, 0.95)
GRID_HEIGHTS = (0.09, 1.0, 0.25, 0.28, 0.11)
ROW_FIT_PASSES = 3
ROW_FIT_TOL_PX = 1.5
CBAR_A_SPAN = (0.1, 0.8)
CBAR_TOP_BOX = (0.1, 0.0, 0.8, 0.35)
CBAR_BOTTOM_BOX = (0.1, 0.72, 0.8, 0.28)
CBAR_PAIR_BOXES = ((0.1, 0.72, 0.38, 0.28), (0.52, 0.72, 0.38, 0.28))

FPS = 15
READ_NPROC = max(1, min(16, len(os.sched_getaffinity(0)) - 2))
READ_BLOCK = 10
RENDER_NPROC = max(1, min(48, len(os.sched_getaffinity(0)) - 2))

DEFAULT_SETTINGS = {
    "x_window_m": None,
    "z_window_m": None,
    "lambda2_level": None,
    "lambda2_sigma": 0.0,
    "vorticity_clim": None,
    "z_exaggeration": 1.0,
    "w_split_m": 20000.0,
    "w_doubling": None,
    "w_upper_factor": None,
    "flux_zmin_m": 20000.0,
    "flux_x_m": None,
    "section_w_doubling": None,
    "flux_altitudes_m": None,
    "flux_skip_peaks": 0,
    "section_zmin_m": None,
    "isentrope_spacing_m": 1000.0,
    "z_top_m": None,
    "profile_lim_mpa": None,
    "trace_scale_mpa_per_km": None,
    "overturn_z_m": None,
    "overturn_x_m": None,
    "overturn_clim": None,
    "period_from_s": None,
    "wave_point_m": None,
    "strip_x_m": None,
}
RUN_SETTINGS = {
    "sgw_s15j35z12a05z25_n020_h1200_200m": {
        "x_window_m": (0.0, 30000.0),
        "z_window_m": (12000.0, 20000.0),
        "lambda2_level": -2.0e-4,
        "lambda2_sigma": 1.0,
        "vorticity_clim": 0.04,
        "z_exaggeration": 1.0,
        "w_split_m": 16000.0,
        "w_doubling": (0.5, 16.0),
        "w_upper_factor": 2.0,
        "flux_x_m": (5000.0, 60000.0),
        "section_w_doubling": (0.125, 8.0),
        "flux_altitudes_m": (25000.0, 30000.0, 35000.0, 40000.0, 45000.0),
        "flux_skip_peaks": 1,
        "section_zmin_m": 18000.0,
        "isentrope_spacing_m": 1000.0,
        "z_top_m": 50000.0,
        "trace_scale_mpa_per_km": 2.5,
        "overturn_z_m": (14000.0, 17000.0),
        "overturn_x_m": (10000.0, 15000.0, 20000.0),
        "overturn_clim": (0.003, 0.3),
        "period_from_s": 8280.0,
        "wave_point_m": (25000.0, 25000.0),
        "strip_x_m": 15000.0,
    },
}


def round_sig(value, digits=2):
    """value rounded to the given number of significant digits."""
    return float(f"{value:.{digits}g}")


def run_settings(simulation):
    """DEFAULT_SETTINGS updated by the RUN_SETTINGS entry of the run."""
    entry = RUN_SETTINGS.get(simulation, {})
    unknown = sorted(set(entry) - set(DEFAULT_SETTINGS))
    if unknown:
        raise KeyError(f"RUN_SETTINGS[{simulation!r}] sets unknown {unknown}")
    return {**DEFAULT_SETTINGS, **entry}


def zonal_flux(u, w, rho, dx_m):
    """Zonal momentum flux G[rho](G[uw] - G[u]G[w]) of (..., x) arrays; G: Gaussian low-pass, response 1/e at MF_CUTOFF_M."""
    shape = np.shape(u)

    def lowpass(field):
        """G of a field along its last axis."""
        rows = np.asarray(field, dtype=np.float64).reshape(-1, shape[-1])
        return mfilter.gaussian_fft_smoothing(rows, 0.0, MF_CUTOFF_M, 1.0, dx_m).reshape(shape)

    u = np.asarray(u, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    covariance = lowpass(u * w) - lowpass(u) * lowpass(w)
    return lowpass(rho) * covariance if MF_DENSITY_WEIGHTED else covariance


def scale_percentile(values):
    """SCALE_PERCENTILE of |values|, nan for an empty array."""
    values = np.abs(np.asarray(values))
    return float(np.percentile(values, SCALE_PERCENTILE)) if values.size else np.nan


def doubling_range(value):
    """(lo, hi) of a doubling scale: hi the smallest of DOUBLING_MAXIMA at or above value, lo DOUBLING_STEPS doublings lower."""
    hi = next((m for m in DOUBLING_MAXIMA if m >= value), DOUBLING_MAXIMA[-1])
    return hi / 2 ** DOUBLING_STEPS, hi


def doubling_colors(cmap, lo, hi):
    """dyn_overview.symmetric_scale of cmap from ±lo to ±hi, with a listed colormap of its bin colours for PyVista."""
    kwargs, ticks, fmt = dyn_overview.symmetric_scale(hi, lo)
    norm = kwargs["norm"]
    middles = 0.5 * (norm.boundaries[1:] + norm.boundaries[:-1])
    return SimpleNamespace(norm=norm, ticks=ticks, fmt=fmt, cmap=cmap, bins=ListedColormap(cmap(norm(middles))))


def binned(values, norm):
    """Bin index of each value in the BoundaryNorm norm, values beyond its ends in the end bins."""
    index = np.searchsorted(norm.boundaries, values, side="right") - 1
    return np.clip(index, 0, len(norm.boundaries) - 2).astype(float)


def overturned_share(theta):
    """Share of the inner levels of (t, x, y, z) theta with a negative centred difference along z,
    over y and z: (t, x)."""
    return (theta[..., 2:] - theta[..., :-2] < 0.0).mean(axis=(2, 3))


def tube_strength(spec, u, v, w):
    """Mean of max(-lambda2, 0) over all y, the levels spec.inner_z and the columns spec.inner_x of one record's
    (x, y, z) winds, lambda2 smoothed by spec.sigma as for the surface of panel c."""
    winds = (np.transpose(f, (2, 1, 0)) for f in (u, v, w))
    lambda2 = cl.compute_lambda2_and_vorticity(*winds, spec.x_strength, spec.y, spec.z_strength)[0]
    if spec.sigma:
        lambda2 = gaussian_filter(lambda2, sigma=spec.sigma, truncate=GAUSSIAN_TRUNCATE)
    return float(np.maximum(-lambda2[spec.inner_z][:, :, spec.inner_x], 0.0).mean())


def read_block(spec, block):
    """For the records of block: x-mean flux at the levels spec.iz_section and w at the wave point on the
    y = Y_WALL_M plane, overturned share per x of the box, tube strength at the strip column."""
    t0, t1 = block
    with netCDF4.Dataset(spec.nc_path) as nc:
        nc.set_auto_mask(False)
        plane = {name: np.asarray(nc.variables[name][t0:t1, :, spec.jy, :], dtype=np.float64)
                 for name in (cl.U_NAME, cl.W_NAME, cl.DENSITY_NAME)}
        theta = np.asarray(nc.variables[cl.THETA_NAME][t0:t1, spec.ix_box, :, spec.iz_overturn], dtype=np.float64)
        winds = [np.asarray(nc.variables[name][t0:t1, spec.ix_strength, :, spec.iz_strength], dtype=np.float64)
                 for name in (cl.U_NAME, cl.V_NAME, cl.W_NAME)]
    rows = (np.moveaxis(plane[n][:, :, spec.iz_section], 1, -1) for n in (cl.U_NAME, cl.W_NAME, cl.DENSITY_NAME))
    flux = zonal_flux(*rows, spec.dx)[..., spec.x_mean_mask].mean(axis=-1) * MF_SCALE
    strength = [tube_strength(spec, *(f[k] for f in winds)) for k in range(t1 - t0)]
    return t0, flux, overturned_share(theta), plane[cl.W_NAME][:, spec.ix_wave, spec.iz_wave], np.array(strength)


def read_series(spec, n_times):
    """x-mean flux(t, section level) in MF units, overturned share(t, box x), w at the wave point(t) and tube
    strength(t) of all records, read in READ_NPROC processes."""
    flux = np.empty((n_times, len(spec.iz_section)))
    overturn = np.empty((n_times, spec.ix_box.stop - spec.ix_box.start))
    wave, strength = np.empty(n_times), np.empty(n_times)
    blocks = [(t, min(t + READ_BLOCK, n_times)) for t in range(0, n_times, READ_BLOCK)]
    with Pool(READ_NPROC) as pool:
        for t0, mf, share, w, tube in pool.imap_unordered(partial(read_block, spec), blocks):
            t1 = t0 + len(mf)
            flux[t0:t1], overturn[t0:t1], wave[t0:t1], strength[t0:t1] = mf, share, w, tube
    return flux, overturn, wave, strength


def section_field(S, time_index, name=cl.W_NAME):
    """Variable name on the y = Y_WALL_M plane over the x window of the box and the levels of panel a at one record,
    as a (z, x) array."""
    with netCDF4.Dataset(S.nc_path) as nc:
        nc.set_auto_mask(False)
        field = nc.variables[name][time_index, :, S.jy, S.flux_section_iz]
    return np.asarray(field, dtype=np.float64)[S.section_mask].T


def isentrope_levels(S, theta):
    """Mean theta of the (z, x) section at every S.isentrope_spacing_m of height (cl.level_mean_profile), increasing."""
    spacing = S.isentrope_spacing_m
    heights = np.broadcast_to(S.z_section[:, None, None], (len(S.z_section), 1, theta.shape[1]))
    targets = np.arange(np.ceil(S.z_section[0] / spacing) * spacing, S.z_section[-1], spacing)
    levels = cl.level_mean_profile(theta[:, None, :], heights, targets)
    return np.unique(levels[np.isfinite(levels)])


def nearest(values, targets):
    """Indices of the entries of values nearest to each of the targets."""
    return np.array([dyn_overview.nearest_index(values, t) for t in targets])


def window(ds, S):
    """The open cube ds restricted to the 3D box of panel c."""
    return ds.sel({cl.X_NAME: slice(*S.x_window), cl.Y_NAME: slice(None, S.y_wall), cl.Z_NAME: slice(*S.z_window)})


def box_fields(S, time_index, level, sigma):
    """cube_lid scene of the box of panel c at one record, its derived fields smoothed by sigma."""
    with xr.open_dataset(S.nc_path, decode_times=False) as ds:
        return cl.prepare_scene_data_for_time(window(ds, S), time_index, level, smooth_sigma=sigma)


def box_scene(S, time_index):
    """Scene of panel c: walls from the unsmoothed fields, lambda2 surface of the fields smoothed by S.lambda2_sigma."""
    scene = box_fields(S, time_index, S.lambda2_level, 0.0)
    if S.lambda2_sigma:
        scene["surface"] = box_fields(S, time_index, S.lambda2_level, S.lambda2_sigma)["surface"]
    return scene


def reference_lambda2(S, time_index):
    """lambda2 and omega_z of the box of panel c at one record, smoothed by S.lambda2_sigma, as flat arrays."""
    grid = box_fields(S, time_index, 0.0, S.lambda2_sigma)["grid"]
    return np.asarray(grid.point_data["lambda2"]), np.asarray(grid.point_data["vorticity_scalar"])


def reference_w(S, time_index):
    """SCALE_PERCENTILE of |w| in the box of panel c at one record, below and above S.split."""
    grid = box_fields(S, time_index, 0.0, 0.0)["grid"]
    w, below = np.asarray(grid.point_data["w"]), grid.points[:, 2] < S.split
    return scale_percentile(w[below]), scale_percentile(w[~below])


def band_mask(coords, centre, half_width=OVERTURN_HALF_WIDTH_M):
    """True for the coords within half_width of centre."""
    return np.abs(coords - centre) <= half_width + 1e-6


def band_series(values, coords, centre):
    """Mean of (t, coord) values over the coords within OVERTURN_HALF_WIDTH_M of centre: (t,)."""
    return values[:, band_mask(coords, centre)].mean(axis=1)


def later_peaks(S, series):
    """series_peaks of the part of a series from S.period_from on, as indices of the whole series."""
    first = int(np.searchsorted(S.times, S.period_from))
    peaks, period = series_peaks(S.times[first:], series[first:])
    return peaks + first, period


def strip_limits(S, series, symmetric):
    """Value limits of a strip from the part of its series from S.period_from on, padded by STRIP_MARGIN of the
    range (symmetric about 0 if asked)."""
    later = series[int(np.searchsorted(S.times, S.period_from)):]
    if symmetric:
        top = (1.0 + STRIP_MARGIN) * float(np.max(np.abs(later)))
        return -top, top
    lo, hi = float(np.min(later)), float(np.max(later))
    return lo - STRIP_MARGIN * (hi - lo), hi + STRIP_MARGIN * (hi - lo)


def peak_line(S, name, peaks, period, skip=0):
    """One [period] log line: name, number and model times of the peaks, the skipped ones, mean period."""
    times = ", ".join(cl.format_elapsed_hms(S.times[i]) for i in peaks)
    skipped = ", ".join(cl.format_elapsed_hms(S.times[i]) for i in peaks[:skip])
    note = f"; skipped {skipped}" if skip else ""
    return f"[period] {name}: {len(peaks)} peaks at {times or '-'}{note}; mean period {period / 60.0:.1f} min"


def series_peaks(times, series, prominence_frac=PEAK_PROMINENCE_FRAC, skip=0):
    """Indices of the main maxima of a series (prominence a fraction of its range) and the mean period of those
    after the first skip ones (nan below two counted maxima)."""
    peaks, _ = find_peaks(series, prominence=prominence_frac * float(np.ptp(series)))
    counted = peaks[skip:]
    period = (times[counted[-1]] - times[counted[0]]) / (len(counted) - 1) if len(counted) > 1 else np.nan
    return peaks, period


def profile_limits(S):
    """Value limits of the profile strip: the largest x-mean flux of the run from S.flux_zmin + RANGE_ZMIN_OFFSET_M up,
    and its most negative one there if of real size, else 0."""
    values = S.flux_mean[:, S.z_section >= S.flux_zmin + RANGE_ZMIN_OFFSET_M]
    top, low = PROFILE_MARGIN * float(np.max(values)), float(np.min(values))
    return top, (PROFILE_MARGIN * low if low < -PROFILE_NEGATIVE_FRAC * top else 0.0)


def series_strip(S, values, label, name, symmetric):
    """One series strip of panel d: values, value limits, peaks and mean period from S.period_from, label, log name."""
    peaks, period = later_peaks(S, values)
    return SimpleNamespace(values=values, lim=strip_limits(S, values, symmetric), peaks=peaks, period=period,
                           label=label, name=name)


def report_overturn(S):
    """Print the mean overturned share from S.period_from on every OVERTURN_REPORT_STEP_M of the box, the peaks and
    periods at S.overturn_x and those of the strips, for the log."""
    first = int(np.searchsorted(S.times, S.period_from))
    steps = np.arange(np.ceil(S.x_box[0] / OVERTURN_REPORT_STEP_M), np.floor(S.x_box[-1] / OVERTURN_REPORT_STEP_M) + 1)
    values = ", ".join(f"{x / 1e3:g} km {band_series(S.overturn[first:], S.x_box, x).mean():.3f}"
                       for x in steps * OVERTURN_REPORT_STEP_M)
    print(f"[overturn] mean share from {cl.format_elapsed_hms(S.times[first])} over x "
          f"+-{OVERTURN_HALF_WIDTH_M / 1e3:g} km: {values}")
    for x, peaks, period in zip(S.overturn_x, S.overturn_peaks, S.overturn_periods):
        print(peak_line(S, f"overturn x = {x / 1e3:g} km", peaks, period))
    for strip in S.strips:
        later = strip.values[first:]
        print(peak_line(S, strip.name, strip.peaks, strip.period) +
              f"; from {cl.format_elapsed_hms(S.times[first])} mean {later.mean():.4g}, std {later.std():.4g}")


def report_flux_series(S):
    """Print the x-mean flux of panel b at SERIES_REPORT_HOURS and the peaks and periods of its lines for the log."""
    for hour in SERIES_REPORT_HOURS:
        it = dyn_overview.nearest_index(S.times, hour * 3600.0)
        values = ", ".join(f"{z / 1e3:g} km {v:.4f}" for z, v in zip(S.flux_alts, S.flux_mean[it, S.trace_k]))
        print(f"[mf] x-mean MF_x over x = {S.flux_x[0] / 1e3:g}-{S.flux_x[1] / 1e3:g} km at "
              f"{cl.format_elapsed_hms(S.times[it])} (mPa): {values}")
    for alt, peaks, period in zip(S.flux_alts, S.trace_peaks, S.trace_periods):
        print(peak_line(S, f"{alt / 1e3:g} km", peaks, period, S.flux_skip))


def resolve(simulation, nc_path):
    """All values the frames need: settings of the run, derived defaults, the y = 0 series."""
    cfg = run_settings(simulation)
    with xr.open_dataset(nc_path, decode_times=False) as ds:
        x = np.asarray(ds[cl.X_NAME].values, dtype=float)
        y = np.asarray(ds[cl.Y_NAME].values, dtype=float)
        z = np.asarray(ds[cl.Z_NAME].values, dtype=float)
        times = np.asarray(ds[cl.TIME_NAME].values, dtype=float)
    centre = 0.5 * (x[0] + x[-1])
    x_window = cfg["x_window_m"] or (max(x[0], centre - WINDOW_WIDTH_M / 2), min(x[-1], centre + WINDOW_WIDTH_M / 2))
    z_window = cfg["z_window_m"] or (z[0], min(WINDOW_TOP_M, z[-1]))
    split = cfg["w_split_m"]
    flux_zmin = cfg["flux_zmin_m"]
    overturn_z = cfg["overturn_z_m"] or tuple(z_window[0] + f * (split - z_window[0]) for f in OVERTURN_BAND_FRACS)
    overturn_x = cfg["overturn_x_m"] or tuple(np.round([x_window[0] + f * (x_window[1] - x_window[0])
                                                        for f in OVERTURN_LINE_FRACS], -3))
    flux_alts = cfg["flux_altitudes_m"] or tuple(
        np.round(np.linspace(flux_zmin + 5000.0, z[-1] - 5000.0, N_FLUX_ALTITUDES), -3))
    flux_x = tuple(float(v) for v in (cfg["flux_x_m"] or (x[0], x[-1])))
    wave_point = cfg["wave_point_m"] or (0.5 * sum(flux_x), flux_zmin + WAVE_POINT_OFFSET_M)
    strip_x = cfg["strip_x_m"] or overturn_x[len(overturn_x) // 2]
    sigma = float(cfg["lambda2_sigma"])
    margin = int(np.ceil(GAUSSIAN_TRUNCATE * sigma)) + 1
    jy = dyn_overview.nearest_index(y, Y_WALL_M)
    z_top = float(cfg["z_top_m"] or z[-1])
    section_zmin = float(cfg["section_zmin_m"] or flux_zmin)
    section_iz = np.flatnonzero((z >= section_zmin) & (z <= z_top + 1e-6))
    ix_box = np.flatnonzero((x >= x_window[0]) & (x <= x_window[1]))
    iz_overturn = np.flatnonzero((z >= overturn_z[0]) & (z <= overturn_z[1]))
    ix_strip = np.flatnonzero(band_mask(x, strip_x))
    ix_strength = slice(max(ix_strip[0] - margin, 0), min(ix_strip[-1] + margin + 1, len(x)))
    iz_strength = slice(max(iz_overturn[0] - margin, 0), min(iz_overturn[-1] + margin + 1, len(z)))
    ix_wave, iz_wave = dyn_overview.nearest_index(x, wave_point[0]), dyn_overview.nearest_index(z, wave_point[1])
    S = SimpleNamespace(
        simulation=simulation, nc_path=str(nc_path), x=x, z=z, times=times,
        x_window=tuple(float(v) for v in x_window), z_window=tuple(float(v) for v in z_window), split=float(split),
        jy=jy, y_min=float(y[0]), y_wall=float(y[jy]), dx=float(x[1] - x[0]), flux_x=flux_x,
        flux_mask=(x >= flux_x[0]) & (x <= flux_x[1]), section_mask=(x >= x_window[0]) & (x <= x_window[1]),
        isentrope_spacing_m=float(cfg["isentrope_spacing_m"]),
        flux_section_iz=section_iz, z_section=z[section_iz], trace_k=nearest(z[section_iz], flux_alts),
        flux_zmin=float(flux_zmin), x_box=x[ix_box], overturn_z=(float(z[iz_overturn[0]]), float(z[iz_overturn[-1]])),
        overturn_x=tuple(float(v) for v in overturn_x), period_from=float(cfg["period_from_s"] or times[0]),
        wave_point=(float(x[ix_wave]), float(z[iz_wave])), strip_x=float(strip_x), lambda2_sigma=sigma,
        z_exaggeration=float(cfg["z_exaggeration"]), flux_skip=int(cfg["flux_skip_peaks"]), z_top=z_top,
    )
    S.flux_alts = S.z_section[S.trace_k]
    spec = SimpleNamespace(nc_path=S.nc_path, jy=jy, iz_section=section_iz, dx=S.dx, x_mean_mask=S.flux_mask,
                           ix_box=slice(ix_box[0], ix_box[-1] + 1),
                           iz_overturn=slice(max(iz_overturn[0] - 1, 0), min(iz_overturn[-1] + 2, len(z))),
                           ix_wave=ix_wave, iz_wave=iz_wave, ix_strength=ix_strength, iz_strength=iz_strength,
                           x_strength=x[ix_strength], y=y, z_strength=z[iz_strength], sigma=sigma,
                           inner_x=slice(ix_strip[0] - ix_strength.start, ix_strip[-1] - ix_strength.start + 1),
                           inner_z=slice(iz_overturn[0] - iz_strength.start, iz_overturn[-1] - iz_strength.start + 1))
    t_read = time.time()
    S.flux_mean, S.overturn, wave, strength = read_series(spec, len(times))
    print(f"[i]  y = {y[jy]:.0f} m plane series, overturned share and tube strength of {len(times)} records read in "
          f"{time.time() - t_read:.0f} s")
    if cfg["w_doubling"] is None or cfg["w_upper_factor"] is None:
        w_below, w_above = reference_w(S, len(times) - 1)
    S.w_doubling = tuple(cfg["w_doubling"] or doubling_range(w_below))
    S.w_factor = float(cfg["w_upper_factor"] or (2.0 ** np.round(np.log2(w_below / w_above))
                                                 if np.isfinite(w_below / w_above) else 1.0))
    if cfg["section_w_doubling"] is None:
        section = section_field(S, len(times) - 1)
        S.section_w_doubling = doubling_range(
            scale_percentile(section[S.z_section >= flux_zmin + RANGE_ZMIN_OFFSET_M]))
    else:
        S.section_w_doubling = tuple(cfg["section_w_doubling"])
    S.profile_lim = tuple(cfg["profile_lim_mpa"] or profile_limits(S))
    traces = S.flux_mean[:, S.trace_k]
    S.trace_scale = float(cfg["trace_scale_mpa_per_km"] or round_sig(np.max(traces) / TRACE_RISE_KM, 1))
    peaks = [series_peaks(S.times, traces[:, k], skip=S.flux_skip) for k in range(len(S.trace_k))]
    S.trace_peaks = [p for p, _ in peaks]
    S.trace_periods = np.array([period for _, period in peaks])
    peaks = [later_peaks(S, band_series(S.overturn, S.x_box, x)) for x in S.overturn_x]
    S.overturn_peaks = [p for p, _ in peaks]
    S.overturn_periods = np.array([period for _, period in peaks])
    top = round_sig(scale_percentile(S.overturn[int(np.searchsorted(times, S.period_from)):]), 1)
    S.overturn_clim = tuple(cfg["overturn_clim"] or (top / 10.0 ** OVERTURN_CLIM_DECADES, top))
    x_text, z_text, s_text = (km_text(v / 1e3) for v in (*S.wave_point, S.strip_x))
    S.strips = [
        series_strip(S, wave, rf"$w$ / m$\,$s$^{{-1}}$" "\n" f"x = {x_text}, z = {z_text} km",
                     f"w at x = {x_text} km, z = {z_text} km", symmetric=True),
        series_strip(S, band_series(S.overturn, S.x_box, S.strip_x), f"{OVERTURN_SHORT_LABEL}\nx = {s_text} km",
                     f"overturned share at x = {s_text} km", symmetric=False),
        series_strip(S, strength * STRENGTH_SCALE,
                     rf"$\langle\max(-\lambda_2, 0)\rangle$ / {STRENGTH_UNIT}" "\n" f"x = {s_text} km",
                     f"tube strength at x = {s_text} km / 1e-5 s-2", symmetric=False),
    ]
    S.lambda2_level, S.vorticity_clim = cfg["lambda2_level"], cfg["vorticity_clim"]
    if S.lambda2_level is None or S.vorticity_clim is None:
        lambda2, omega_z = reference_lambda2(S, len(times) - 1)
        if S.lambda2_level is None:
            S.lambda2_level = round_sig(cl.choose_single_lambda2_level(lambda2, percentile=LAMBDA2_PERCENTILE), 1)
        if S.vorticity_clim is None:
            S.vorticity_clim = round_sig(cl.choose_symmetric_clim(omega_z, VORTICITY_PERCENTILE)[1], 1)
    for name in ("x_window", "z_window", "lambda2_level", "lambda2_sigma", "vorticity_clim", "z_exaggeration", "split",
                 "w_doubling", "w_factor", "flux_alts", "flux_x", "flux_zmin", "section_w_doubling", "profile_lim",
                 "trace_scale", "z_top", "flux_skip", "isentrope_spacing_m", "overturn_z", "overturn_x", "period_from", "overturn_clim", "wave_point", "strip_x"):
        print(f"[i]  {name} = {getattr(S, name)}")
    report_flux_series(S)
    report_overturn(S)
    return S


def height_colors(n):
    """n HEIGHT_CMAP colours from its dark end to HEIGHT_CMAP_TOP, lowest altitude first."""
    return HEIGHT_CMAP(HEIGHT_CMAP_TOP * np.arange(n) / max(n - 1, 1))


def horizontal_colorbar(fig, cax, mappable, label, top, **kwargs):
    """Horizontal colourbar in cax with its ticks and label above it (top) or below it."""
    cbar = fig.colorbar(mappable, cax=cax, orientation="horizontal", **kwargs)
    cbar.set_label(label)
    if top:
        cax.xaxis.set_ticks_position("top")
        cax.xaxis.set_label_position("top")
    return cbar


def doubling_colorbar(fig, cax, scale, label, top):
    """Colourbar of a doubling scale (doubling_colors), white middle bin labelled once."""
    return horizontal_colorbar(fig, cax, ScalarMappable(norm=scale.norm, cmap=scale.cmap), label, top,
                               extend="both", ticks=scale.ticks, format=scale.fmt)


def far_wall_x(x):
    """x of the visible far yz wall of the box: the end away from the viewer-facing corner WALL_CORNER."""
    return float(np.min(x)) if "xmax" in WALL_CORNER else float(np.max(x))


def add_split_lines(plotter, x, y, split):
    """Thin line at the split height on the y = 0 wall and on the far x wall."""
    xmin, xmax, ymin, ymax = float(x.min()), float(x.max()), float(y.min()), float(y.max())
    y_line = ymax - WALL_NUDGE * (ymax - ymin)
    x_wall = far_wall_x(x)
    x_line = x_wall + WALL_NUDGE * (xmin + xmax - 2.0 * x_wall)
    segments = [((xmin, y_line, split), (xmax, y_line, split)), ((x_line, ymin, split), (x_line, ymax, split))]
    plotter.add_mesh(cl._polyline_grid(segments), color=SPLIT_LINE_COLOR, line_width=SPLIT_LINE_WIDTH,
                     render_lines_as_tubes=False)


def unlit_since(plotter, names_before):
    """Turn off the lighting of the actors added after names_before, so their colours match the colourbars."""
    for name, actor in plotter.actors.items():
        if name not in names_before and hasattr(actor, "prop"):
            actor.prop.lighting = False


def place_camera(plotter, x, y, z):
    """Camera south of the box, CAMERA_AZIMUTH_DEG toward the west (negative: east), CAMERA_ELEVATION_DEG up."""
    focal = np.array([x.mean(), y.mean(), z.mean()])
    az, el = np.radians(CAMERA_AZIMUTH_DEG), np.radians(CAMERA_ELEVATION_DEG)
    direction = np.array([-np.sin(az) * np.cos(el), -np.cos(az) * np.cos(el), np.sin(el)])
    plotter.camera_position = [tuple(focal + 1e5 * direction), tuple(focal), (0.0, 0.0, 1.0)]
    plotter.reset_camera()
    plotter.camera.zoom(CAMERA_ZOOM)


def label_step_km(values, max_intervals):
    """Smallest of LABEL_STEPS_KM that splits the range of values (m) into at most max_intervals intervals, in km."""
    span = (float(np.max(values)) - float(np.min(values))) / 1e3
    return plt_helper.tick_step(span, LABEL_STEPS_KM, max_intervals)


def x_label_count(x):
    """Number of evenly spread x labels of the box that puts them a round LABEL_STEPS_KM step apart."""
    span = (float(np.max(x)) - float(np.min(x))) / 1e3
    return int(round(span / label_step_km(x, X_LABEL_MAX_INTERVALS))) + 1


def add_z_labels(plotter, x, y, z, scale):
    """Labels of the real heights z at the multiples of a round step beside the leftmost vertical edge of the box in
    the view, placed at scale times their height (the stretched scene)."""
    az = np.radians(CAMERA_AZIMUTH_DEG)
    right = np.array([np.cos(az), -np.sin(az), 0.0])
    edge = np.array([float(np.min(x)), float(np.min(y) if az < 0 else np.max(y)), 0.0])
    step = 1e3 * label_step_km(z, Z_LABEL_MAX_INTERVALS)
    heights = np.arange(np.ceil(float(np.min(z)) / step), np.floor(float(np.max(z)) / step) + 1) * step
    points = edge - Z_LABEL_OFFSET_M * right + scale * heights[:, None] * np.array([0.0, 0.0, 1.0])
    plotter.add_point_labels(points, [f"{h / 1e3:g}" for h in heights], font_size=FONT_SIZE_3D, show_points=False,
                             shape=None, bold=False, always_visible=True, justification_horizontal="right",
                             justification_vertical="center", text_color="black")


def stretched(mesh, scale):
    """The mesh with its z coordinates multiplied by scale (in place)."""
    mesh.points = np.asarray(mesh.points) * np.array([1.0, 1.0, scale])
    return mesh


def wall_top_columns(plotter, x, y, z, image_width):
    """Pixel columns of an image_width wide screenshot at the two x ends of the top edge of the far y wall of the box."""
    coord = vtkCoordinate()
    coord.SetCoordinateSystemToWorld()
    columns = []
    for x_end in (float(np.min(x)), float(np.max(x))):
        coord.SetValue(x_end, float(np.max(y)), float(np.max(z)))
        columns.append(coord.GetComputedDoubleDisplayValue(plotter.renderer)[0] * image_width / plotter.window_size[0])
    return columns


def render_cube(S, scene, w_scale):
    """Panel c: lambda2 tubes coloured by omega_z, binned w and isentropes on the far walls, overturning column, floor
    shadow; z stretched by S.z_exaggeration. Returns the image and the columns of the far wall's top corners in it."""
    scale, x, y, z_real = S.z_exaggeration, scene["x"], scene["y"], scene["z"]
    grid, surface = scene["grid"], scene["surface"]
    w = np.asarray(grid.point_data["w"])
    grid.point_data["w_bin"] = binned(np.where(grid.points[:, 2] < S.split, w, S.w_factor * w), w_scale.norm)
    grid, surface, z = stretched(grid, scale), stretched(surface, scale), scale * z_real
    plotter = pv.Plotter(off_screen=True, window_size=WINDOW_SIZE_3D)
    try:
        plotter.set_background("white")
        plotter.add_mesh(grid.outline(), color="black", line_width=1)
        if surface.n_points > 0:
            plotter.add_mesh(surface, scalars="vorticity_scalar", cmap=VORTICITY_CMAP,
                             clim=(-S.vorticity_clim, S.vorticity_clim), smooth_shading=True, show_scalar_bar=False,
                             **LAMBDA2_SURFACE_STYLE)
        names_before = set(plotter.actors)
        cl.add_field_backdrop(plotter, grid, x, y, z, "w_bin", w_scale.bins, (-0.5, w_scale.bins.N - 0.5),
                              removed_corner=WALL_CORNER, isentrope_spacing_m=scale * ISENTROPE_SPACING_M)
        unlit_since(plotter, names_before)
        if S.w_factor != 1.0:
            add_split_lines(plotter, x, y, scale * S.split)
        y_line = float(y.max()) - WALL_NUDGE * float(y.max() - y.min())
        cl.add_virtual_lidar_line(plotter, S.strip_x, y_line, *(scale * v for v in S.overturn_z))
        cl.add_lambda2_floor_shadow(plotter, surface, x, y, z)
        add_z_labels(plotter, x, y, z_real, scale)
        plotter.add_bounding_box(color="black")
        ranges = [float(v) / 1e3 for v in (x.min(), x.max(), y.min(), y.max(), z_real.min(), z_real.max())]
        n_x = x_label_count(x)
        axes = plotter.show_bounds(grid="back", location="outer", xtitle="x / km", ztitle="z / km", show_yaxis=False,
                                   axes_ranges=ranges, fmt="%.0f", n_xlabels=n_x, n_zlabels=2,
                                   font_size=FONT_SIZE_3D, use_3d_text=False)
        axes.SetAxisLabels(0, cl._km_axis_label_array(ranges[0], ranges[1], n_x))
        axes.SetAxisLabels(2, cl._km_axis_label_array(ranges[4], ranges[5], 2, blank_first=True, blank_last=True))
        place_camera(plotter, x, y, z)
        image = plotter.screenshot(filename=None, return_img=True)
        columns = wall_top_columns(plotter, x, y, z, image.shape[1])
    finally:
        plotter.close()
    row0, row1, column0, column1 = cl._content_bbox(image)
    image = image[row0:row1, column0:column1]
    top, bottom = (int(frac * image.shape[0]) for frac in IMAGE_PAD_FRACS)
    return np.pad(image, ((top, bottom), (0, 0), (0, 0)), constant_values=255), [c - column0 for c in columns]


def time_axis(ax, S):
    """Model-time axis of the whole cube with the cube_lid tick steps and labels."""
    ax.set_xlim(S.times[0], S.times[-1])
    ax.xaxis.set_major_locator(cl.elapsed_time_locator(S.times[0], S.times[-1]))
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(cl.format_elapsed_tick_label))


def right_y_axis(ax, label):
    """y ticks and label on the right side of ax."""
    ax.yaxis.tick_right()
    ax.yaxis.set_label_position("right")
    ax.set_ylabel(label)


def lambda2_text(level):
    """LaTeX mantissa-exponent text of a lambda2 level."""
    exponent = int(np.floor(np.log10(abs(level))))
    sign = "{-}" if level < 0 else ""
    return rf"{sign}{abs(level) / 10.0 ** exponent:g}\times10^{{{exponent}}}"


def value_ticks(top):
    """0 and the largest of TICK_STEPS at or below top."""
    return np.array([0.0, max((step for step in TICK_STEPS if step <= top), default=TICK_STEPS[0])])


def inner_ticks(ticks, lim, low_frac, high_frac):
    """The ticks more than low_frac (from below) and high_frac (from above) of the range lim inside it."""
    lo, hi = lim
    return ticks[(ticks > lo + low_frac * (hi - lo)) & (ticks < hi - high_frac * (hi - lo))]


def log_ticks(lo, hi):
    """LOG_TICK_MANTISSAS times the powers of ten from lo to hi."""
    exponents = np.arange(np.floor(np.log10(lo)), np.ceil(np.log10(hi)) + 1.0)
    ticks = np.sort(np.outer(10.0 ** exponents, LOG_TICK_MANTISSAS).ravel())
    return ticks[(ticks >= lo * (1.0 - 1e-9)) & (ticks <= hi * (1.0 + 1e-9))]


def period_text(period):
    """'T = ... min' of a period in s, empty for nan."""
    return f"T = {period / 60.0:.1f} min" if np.isfinite(period) else ""


def period_label(ax, y, period):
    """period_text at the left end of ax just above the height y (data units)."""
    if np.isfinite(period):
        ax.text(PERIOD_LABEL_X, y + PERIOD_LABEL_DZ_KM, period_text(period),
                transform=blended_transform_factory(ax.transAxes, ax.transData), ha="left", va="bottom",
                fontsize=PERIOD_FONT_SIZE, path_effects=TEXT_HALO, zorder=PERIOD_LABEL_ZORDER)


def panel_profile(ax, S, profile):
    """Strip right of panel a on its altitude axis: the x-mean flux of the frame per level, zero at the right."""
    z_km = S.z_section / 1e3
    ax.fill_betweenx(z_km, profile, 0.0, **PROFILE_FILL)
    ax.plot(profile, z_km, color=PROFILE_COLOR, linewidth=PROFILE_LINE_WIDTH, path_effects=PROFILE_HALO)
    if S.profile_lim[1] < 0.0:
        ax.axvline(0.0, **ZERO_LINE_STYLE)
    ax.set_xlim(*S.profile_lim)
    ax.set_ylim(z_km[0], z_km[-1])
    ticks = value_ticks(S.profile_lim[0])
    ax.set_xticks(ticks, labels=[f"{v:g}" for v in ticks])
    ax.xaxis.set_minor_locator(mticker.NullLocator())
    ax.xaxis.set_ticks_position("top")
    ax.xaxis.set_label_position("top")
    ax.tick_params(axis="x", labeltop=True, labelbottom=False, labelsize=PROFILE_FONT_SIZE)
    ax.tick_params(axis="y", which="both", labelleft=False)
    ax.set_xlabel(rf"mean {MF_LABEL}" "\n" rf"over x = {km_text(S.flux_x[0] / 1e3)}–{km_text(S.flux_x[1] / 1e3)} km",
                  fontsize=PROFILE_LABEL_FONT_SIZE)


def panel_w_section(fig, ax, cax, S, section, theta, w_scale):
    """Panel a: w on the y = 0 section over the x window of panel c above S.section_zmin with isentropes, point of the
    w strip of d, levels of b."""
    x_km, z_km = S.x[S.section_mask] / 1e3, S.z_section / 1e3
    ax.pcolormesh(x_km, z_km, section, cmap=W_CMAP, norm=w_scale.norm, shading="nearest", rasterized=True)
    ax.contour(x_km, z_km, theta, levels=isentrope_levels(S, theta), colors=ISENTROPE_LINE_COLOR,
               linewidths=ISENTROPE_LINE_WIDTH)
    ax.hlines(S.flux_alts / 1e3, x_km[0], x_km[-1], colors=height_colors(len(S.flux_alts)), linestyles="--",
              linewidth=LEVEL_LINE_WIDTH)
    ax.plot(S.wave_point[0] / 1e3, S.wave_point[1] / 1e3, **WAVE_POINT_MARKER)
    ax.set_xlim(x_km[0], x_km[-1])
    ax.set_ylim(z_km[0], z_km[-1])
    ax.tick_params(axis="x", labeltop=True, labelbottom=False)
    ax.xaxis.set_label_position("top")
    ax.set_xlabel("x / km")
    ax.set_ylabel("z / km")
    plt_helper.add_inset_label(ax, rf"$w$ and isentropes every {S.isentrope_spacing_m / 1e3:g} km, "
                                   rf"y = {km_text(S.y_wall / 1e3)} km")
    plt_helper.add_panel_label(ax, "a")
    doubling_colorbar(fig, cax, w_scale, W_LABEL, top=True)


def trace_axes(ax, S, colors):
    """A small y-axis right of panel b for every line: ticks in MF units from 0 at its altitude, one label for all."""
    ticks = value_ticks(TRACE_RISE_KM * S.trace_scale)
    for k, (alt_km, color) in enumerate(zip(S.flux_alts / 1e3, colors)):
        twin = ax.twinx()
        twin.set_ylim(ax.get_ylim())
        positions = alt_km + ticks / S.trace_scale
        twin.set_yticks(positions, labels=[f"{v:g}" if v else "" for v in ticks])
        twin.yaxis.set_minor_locator(mticker.NullLocator())
        twin.tick_params(axis="y", direction="out", colors=color, labelcolor="black")
        for name, spine in twin.spines.items():
            spine.set_visible(name == "right")
        twin.spines["right"].set_bounds(positions[0], positions[-1])
        twin.spines["right"].set_position(("outward", TRACE_AXIS_OFFSET_PT))
        twin.spines["right"].set_color(color)
        twin.spines["right"].set_linewidth(TRACE_AXIS_WIDTH)
        if k == len(colors) // 2:
            twin.set_ylabel(rf"{MF_LABEL}, 0 at each level")


def panel_flux_traces(ax, S, t_now):
    """Panel b: x-mean flux at S.flux_alts against model time, each line drawn from its altitude, peaks and periods."""
    colors = height_colors(len(S.flux_alts))
    for k, (alt_km, color) in enumerate(zip(S.flux_alts / 1e3, colors)):
        trace = alt_km + S.flux_mean[:, S.trace_k[k]] / S.trace_scale
        ax.axhline(alt_km, **ZERO_LINE_STYLE)
        ax.plot(S.times, trace, color=color, linewidth=SERIES_LINE_WIDTH + 0.3)
        peaks = S.trace_peaks[k]
        ax.plot(S.times[peaks[S.flux_skip:]], trace[peaks[S.flux_skip:]], color=color, **PEAK_MARKER)
        ax.plot(S.times[peaks[:S.flux_skip]], trace[peaks[:S.flux_skip]], color=color, **SKIPPED_PEAK_MARKER)
        period_label(ax, alt_km, S.trace_periods[k])
    ax.axvline(t_now, **CURSOR_STYLE)
    ax.tick_params(axis="x", labelbottom=False)
    ax.tick_params(axis="y", which="both", labelleft=False)
    ax.grid(True, axis="x", alpha=0.25)
    plt_helper.add_inset_label(ax, rf"model time {cl.format_elapsed_hms(t_now)}, mean over "
                                   rf"x = {km_text(S.flux_x[0] / 1e3)}–{km_text(S.flux_x[1] / 1e3)} km",
                               anchor=(0.0, 0.0))
    plt_helper.add_panel_label(ax, "b")
    trace_axes(ax, S, colors)


def panel_cube(fig, ax, cax_pair, S, image, w_scale):
    """Panel c with the omega_z and the binned w colourbar below it."""
    ax.imshow(image)
    ax.axis("off")
    smoothing = rf" (Gaussian $\sigma$ = {S.lambda2_sigma:g} cell)" if S.lambda2_sigma else ""
    stretch = rf", z stretched $\times${S.z_exaggeration:g}" if S.z_exaggeration != 1.0 else ""
    plt_helper.add_inset_label(ax, rf"$\lambda_2 = {lambda2_text(S.lambda2_level)}$ s$^{{-2}}${smoothing}, "
                                   rf"y = ${S.y_min / 1e3:g}$ to ${S.y_wall / 1e3:g}$ km{stretch}", anchor=(0.0, 0.0))
    plt_helper.add_panel_label(ax, "c")
    cax_vort, cax_w = cax_pair
    vort = ScalarMappable(norm=Normalize(-S.vorticity_clim, S.vorticity_clim), cmap=VORTICITY_CMAP)
    horizontal_colorbar(fig, cax_vort, vort, r"$\omega_z$ / s$^{-1}$", top=False, extend="both")
    factor = rf" ($\times${S.w_factor:g} above {S.split / 1e3:g} km)" if S.w_factor != 1.0 else ""
    doubling_colorbar(fig, cax_w, w_scale, W_LABEL + factor, top=False)


def panel_strips(holder, S, t_now, ax_time):
    """Panel d: the series of S.strips stacked without gaps in holder on the time axis of ax_time, peaks, periods."""
    holder.axis("off")
    n = len(S.strips)
    for k, item in enumerate(S.strips):
        ax = holder.inset_axes([0.0, 1.0 - (k + 1) / n, 1.0, 1.0 / n], sharex=ax_time)
        if item.lim[0] < 0.0 < item.lim[1]:
            ax.axhline(0.0, **ZERO_LINE_STYLE)
        ax.plot(S.times, item.values, color=STRIP_COLOR, linewidth=STRIP_LINE_WIDTH)
        ax.plot(S.times[item.peaks], item.values[item.peaks], **STRIP_MARKER)
        ax.axvline(t_now, **CURSOR_STYLE)
        ax.set_ylim(*item.lim)
        ax.set_yticks(inner_ticks(mticker.MaxNLocator(STRIP_TICKS).tick_values(*item.lim), item.lim,
                                  STRIP_TICK_EDGE, STRIP_TICK_EDGE))
        ax.yaxis.tick_right()
        ax.tick_params(axis="x", labelbottom=False)
        ax.tick_params(axis="y", labelsize=STRIP_FONT_SIZE)
        ax.grid(True, axis="x", alpha=0.25)
        plt_helper.add_inset_label(ax, f"{item.label}, {period_text(item.period)}", pad_pt=STRIP_LABEL_PAD_PT,
                                   fontsize=STRIP_FONT_SIZE)
        if k == 0:
            plt_helper.add_panel_label(ax, "d")


def panel_overturn(fig, ax, cax, S, t_now):
    """Panel e: overturned share against model time and x, period lines, colourbar below."""
    norm = LogNorm(*S.overturn_clim)
    ax.pcolormesh(S.times, S.x_box / 1e3, np.ma.masked_less_equal(S.overturn.T, 0.0), cmap=OVERTURN_CMAP,
                  norm=norm, shading="nearest", rasterized=True)
    for x, peaks, period in zip(S.overturn_x, S.overturn_peaks, S.overturn_periods):
        ax.axhline(x / 1e3, **OVERTURN_LINE_STYLE)
        ax.plot(S.times[peaks], np.full(len(peaks), x / 1e3), **STRIP_MARKER)
        period_label(ax, x / 1e3, period)
    ax.axvline(t_now, **CURSOR_STYLE)
    ax.set_ylim(S.x_box[0] / 1e3, S.x_box[-1] / 1e3)
    ax.set_yticks(inner_ticks(ax.get_yticks(), ax.get_ylim(), 1e-6, -1e-6))
    time_axis(ax, S)
    ax.set_xlabel("model time")
    right_y_axis(ax, "x / km")
    plt_helper.add_inset_label(ax, rf"{OVERTURN_SHORT_LABEL}" "\n" rf"z = {km_text(S.overturn_z[0] / 1e3)}–"
                                   rf"{km_text(S.overturn_z[1] / 1e3)} km, all y")
    plt_helper.add_panel_label(ax, "e")
    cbar = horizontal_colorbar(fig, cax, ScalarMappable(norm=norm, cmap=OVERTURN_CMAP), OVERTURN_LABEL, top=False,
                               extend="both", ticks=log_ticks(*S.overturn_clim), format="%g")
    cbar.minorticks_off()


def fit_rows(fig, grid, ax_c, shape):
    """Set the row heights of grid so that the cell of ax_c is as tall as its image of the given shape is at the
    cell's width, the rest going to the row above (panel a); leaves the figure drawn."""
    width_px, height_px = fig.canvas.get_width_height()
    for _ in range(ROW_FIT_PASSES):
        fig.canvas.draw()
        cell = ax_c.get_position(original=True)
        target, have = cell.width * width_px * shape[0] / shape[1], cell.height * height_px
        if abs(have - target) <= ROW_FIT_TOL_PX:
            return
        ratios = list(grid.get_height_ratios())
        before = ratios[2] + ratios[3]
        ratios[2:4] = [r * target / have for r in ratios[2:4]]
        ratios[1] += before - ratios[2] - ratios[3]
        grid.set_height_ratios(ratios)
    fig.canvas.draw()


def align_panel_a(fig, ax_a, cax_a, ax_profile, ax_c, columns):
    """Fix the layout, then put the left and right edge of panel a at the figure x of the box columns in the image of
    ax_c, the profile strip right of it and its colourbar over the middle of its width."""
    inverse = fig.transFigure.inverted()
    left, right = (inverse.transform(ax_c.transData.transform((c - 0.5, 0.0)))[0] for c in columns)
    bar = inverse.transform_bbox(cax_a.get_window_extent())
    fig.set_layout_engine("none")
    pos, width_px = ax_a.get_position(), fig.canvas.get_width_height()[0]
    ax_a.set_position([left, pos.y0, right - left, pos.height])
    ax_profile.set_position([right + PROFILE_GAP_PX / width_px, pos.y0, PROFILE_WIDTH_PX / width_px, pos.height])
    cax_a.set_axes_locator(None)
    cax_a.set_position([left + CBAR_A_SPAN[0] * (right - left), bar.y0, CBAR_A_SPAN[1] * (right - left), bar.height])


def render_frame(S, time_index, frames_dir):
    """Render the panels of one record into frames_dir; returns the record index."""
    scene = box_scene(S, time_index)
    w_scale = doubling_colors(W_CMAP, *S.w_doubling)
    section_scale = doubling_colors(W_CMAP, *S.section_w_doubling)
    image, columns = render_cube(S, scene, w_scale)
    section, theta = section_field(S, time_index), section_field(S, time_index, cl.THETA_NAME)
    t_now = float(S.times[time_index])

    fig = plt.figure(figsize=plt_helper.macro_block_figsize(*FIGURE_SIZE_IN, DPI), dpi=DPI, layout="constrained")
    grid = fig.add_gridspec(len(GRID_HEIGHTS), 3, width_ratios=GRID_WIDTHS, height_ratios=GRID_HEIGHTS)
    ax_a = fig.add_subplot(grid[1, 0])
    ax_profile = fig.add_subplot(grid[1, 1], sharey=ax_a)
    ax_e = fig.add_subplot(grid[3, 2])
    ax_b = fig.add_subplot(grid[1, 2], sharex=ax_e, sharey=ax_a)
    ax_c = fig.add_subplot(grid[2:4, 0])
    cax_a = plt_helper.cell_colorbar_axes(fig, grid[0, 0], (CBAR_TOP_BOX,))[0]
    cax_c = plt_helper.cell_colorbar_axes(fig, grid[4, 0], CBAR_PAIR_BOXES)
    cax_e = plt_helper.cell_colorbar_axes(fig, grid[4, 2], (CBAR_BOTTOM_BOX,))[0]
    panel_w_section(fig, ax_a, cax_a, S, section, theta, section_scale)
    panel_profile(ax_profile, S, S.flux_mean[time_index])
    panel_overturn(fig, ax_e, cax_e, S, t_now)
    panel_strips(fig.add_subplot(grid[2, 2]), S, t_now, ax_e)
    panel_flux_traces(ax_b, S, t_now)
    panel_cube(fig, ax_c, cax_c, S, image, w_scale)
    fit_rows(fig, grid, ax_c, image.shape)
    align_panel_a(fig, ax_a, cax_a, ax_profile, ax_c, columns)
    fig.canvas.draw()
    rgb = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    imageio.imwrite(cl.frame_png_path(frames_dir, time_index), rgb)
    return time_index


def frame_indices(S, notest, tlim, hour):
    """Records to render: all (or the --tlim index range) with notest, else the one nearest --hour (default the last)."""
    if notest:
        start, stop = tlim or (None, None)
        return list(range(len(S.times)))[slice(start, stop)]
    if hour is None:
        return [len(S.times) - 1]
    return [dyn_overview.nearest_index(S.times, hour * 3600.0)]


def parse_args():
    """Command line: run name, notest, --cube, --tlim, --hour."""
    parser = argparse.ArgumentParser(description="Secondary-gravity-wave animation of one PMAP cube.")
    parser.add_argument("simulation")
    parser.add_argument("mode", nargs="?", default="test")
    parser.add_argument("--cube", type=int, default=0)
    parser.add_argument("--tlim", default=None, help="record index range START,STOP (Python slice)")
    parser.add_argument("--hour", type=float, default=None, help="model time [h] of the test frame")
    return parser.parse_args()


def main():
    """Resolve the run, read the y = 0 series, render the frames and, with notest, the mp4."""
    args = parse_args()
    plt.style.use(STYLE_FILE)
    simulation = os.path.basename(os.path.normpath(args.simulation))
    nc_path = cl.resolve_nc_path(simulation, args.cube)
    print(f"[i]  cube file {nc_path}")
    notest = args.mode == "notest"
    tlim = tuple(int(v) if v else None for v in args.tlim.split(",")) if args.tlim else None
    S = resolve(simulation, nc_path)
    out_dir = Path(plt_helper.post_dir(simulation, f"{PLOT_NAME}_cube{args.cube}_{simulation}"))
    frames_dir = out_dir if notest else out_dir / "test"
    frames_dir.mkdir(parents=True, exist_ok=True)
    if notest:
        plt_helper.clear_pngs(frames_dir)
    indices = frame_indices(S, notest, tlim, args.hour)
    print(f"[i]  rendering {len(indices)} frame(s) into {frames_dir} with {min(RENDER_NPROC, len(indices))} process(es)")
    cl.configure_headless_rendering()
    t_render = time.time()
    dyn_overview.render_records(partial(render_frame, S, frames_dir=frames_dir), indices, RENDER_NPROC)
    print(f"[i]  frames rendered in {time.time() - t_render:.0f} s")
    if notest and len(indices) > 1:
        movie = cl.build_mp4_from_pngs(frames_dir, out_dir / f"{out_dir.name}.mp4", fps=FPS)
        print(f"[i]  saved {movie}")


if __name__ == "__main__":
    main()
