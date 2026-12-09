import glob
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import numba
import numpy as np
import xarray as xr
import scipy.ndimage

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
from cmcrameri import cm as cmc

import plt_helper
from dyn_overview import (CP, DEFAULT_T0_UTC, FIGBASE, G, PRESSURE_SMOOTH_CELLS, RD, RUNDIR, SURFACE_LAYOUT_PADS,
                          SURFACE_PANEL_W_IN, draw_surface_marks, panel_label, panel_letter, pressure_hpa, sim_reftime,
                          sponge_params, utc_of, with_retries)

plt.style.use(Path(__file__).with_name("latex_default.mplstyle"))

RV = 461.5
EPS = RD / RV
LV = 2.501e6
KAPPA = RD / CP
ZTOP_M = 16000.0
MU_DEPTH_M = 3000.0
MOIST_DP_PA = 500.0
MIN_VAPOUR = 1.0e-10
LEVEL_MARGIN = 2
FIELDS = ("sbcape", "sbcin", "sblfc", "sbel", "mucape", "mucin")
FIELD_UNITS = {"sbcape": "J kg-1", "sbcin": "J kg-1", "sblfc": "m", "sbel": "m", "mucape": "J kg-1",
               "mucin": "J kg-1"}
CAPE_LEVELS = np.array([10, 25, 50, 75, 100, 150, 200, 300, 500, 1000], dtype=float)
CIN_LEVELS = np.array([-300, -200, -150, -100, -75, -50, -25, -10], dtype=float)
CAPE_CMAP = cmc.lapaz_r.with_extremes(under="white")
CIN_CMAP = cmc.bilbao.with_extremes(over="white")
CAPE_LABEL = r"CAPE / J$\,$kg$^{-1}$"
CIN_LABEL = r"CIN / J$\,$kg$^{-1}$"
MARGIN_IN = (1.0, 1.6)
CBAR_ROW_FRACTION = 0.09
CBAR_BOX = (0.1, 0.3, 0.8, 0.45)
FIG_DPI = 130
BARBS_ACROSS = 14
BARB_LENGTH = 4.5
BARB_LW = 0.6
ISOBAR_LABEL_EVERY = 5
ISOBAR_LABEL_COLOR = "0.3"


@numba.njit(cache=True)
def sat_vapour_pressure(t):
    """Saturation vapour pressure over liquid water [Pa], Bolton (1980) as MetPy, t in K."""
    return 611.2 * np.exp(17.67 * (t - 273.15) / (t - 29.65))


@numba.njit(cache=True)
def sat_mixing_ratio(t, p):
    """Saturation mixing ratio over liquid water [kg/kg] at t [K], p [Pa]."""
    es = min(sat_vapour_pressure(t), 0.99 * p)
    return EPS * es / (p - es)


@numba.njit(cache=True)
def virtual_temperature(t, r):
    """Virtual temperature [K] of air at t [K] with water-vapour mixing ratio r [kg/kg]."""
    return t * (1.0 + r / EPS) / (1.0 + r)


@numba.njit(cache=True)
def moist_slope(t, p):
    """dT/dp [K/Pa] along a pseudo-adiabat at t [K], p [Pa]."""
    rs = sat_mixing_ratio(t, p)
    return (RD * t + LV * rs) / (p * (CP + LV * LV * rs * EPS / (RD * t * t)))


@numba.njit(cache=True)
def moist_ascent(t, p_from, p_to):
    """Temperature [K] after lifting a saturated parcel pseudo-adiabatically from p_from to p_to [Pa] (midpoint steps)."""
    n = int(np.ceil((p_from - p_to) / MOIST_DP_PA))
    h = (p_to - p_from) / n
    p = p_from
    for _ in range(n):
        k1 = moist_slope(t, p)
        k2 = moist_slope(t + 0.5 * h * k1, p + 0.5 * h)
        t += h * k2
        p += h
    return t


@numba.njit(cache=True)
def segment_areas(z1, b1, z2, b2):
    """Positive area, negative area and the height of the zero crossing of the buoyancy segment (z1, b1)-(z2, b2)."""
    dz = z2 - z1
    if b1 >= 0.0 and b2 >= 0.0:
        return 0.5 * (b1 + b2) * dz, 0.0, z1
    if b1 <= 0.0 and b2 <= 0.0:
        return 0.0, 0.5 * (b1 + b2) * dz, z2
    zc = z1 + dz * b1 / (b1 - b2)
    if b1 > 0.0:
        return 0.5 * b1 * (zc - z1), 0.5 * b2 * (z2 - zc), zc
    return 0.5 * b2 * (z2 - zc), 0.5 * b1 * (zc - z1), zc


@numba.njit(cache=True)
def parcel_cape(T, p, r, z, n, k0):
    """CAPE, CIN (<= 0), LFC and EL heights of the parcel lifted from level k0 of one column (levels 0..n-1)."""
    t0 = np.float64(T[k0])
    p0 = np.float64(p[k0])
    r0 = max(np.float64(r[k0]), MIN_VAPOUR)
    ratio = np.log(r0 * p0 / (EPS + r0) / 611.2)
    td = min(273.15 + 243.5 * ratio / (17.67 - ratio), t0)
    t_lcl = 1.0 / (1.0 / (td - 56.0) + np.log(t0 / td) / 800.0) + 56.0
    p_lcl = p0 * (t_lcl / t0) ** (1.0 / KAPPA)
    t_cur, p_cur = t_lcl, p_lcl
    cape = 0.0
    cin = 0.0
    lfc = np.nan
    el = np.nan
    found = False
    z_prev = np.float64(z[k0])
    b_prev = 0.0
    for k in range(k0 + 1, n):
        pk = np.float64(p[k])
        if pk >= p_lcl:
            tpar = t0 * (pk / p0) ** KAPPA
            rpar = r0
        else:
            tpar = moist_ascent(t_cur, p_cur, pk)
            t_cur, p_cur = tpar, pk
            rpar = sat_mixing_ratio(tpar, pk)
        tv_env = virtual_temperature(np.float64(T[k]), max(np.float64(r[k]), 0.0))
        b = G * (virtual_temperature(tpar, rpar) / tv_env - 1.0)
        if pk >= p_lcl and b > 0.0:
            b = 0.0
        zk = np.float64(z[k])
        pos, neg, zc = segment_areas(z_prev, b_prev, zk, b)
        if not found:
            if pos > 0.0:
                found = True
                lfc = zc if b_prev < 0.0 else z_prev
                cape += pos
                cin += neg if b_prev < 0.0 else 0.0
            else:
                cin += neg
        else:
            cape += pos
            if b_prev > 0.0 and b <= 0.0:
                el = zc
        z_prev, b_prev = zk, b
    if not found:
        return 0.0, 0.0, np.nan, np.nan
    if b_prev > 0.0:
        el = z_prev
    return cape, cin, lfc, el


@numba.njit(parallel=True, cache=True)
def column_cape(T, p, r, z, ztop, mu_depth):
    """Surface-based and most-unstable CAPE/CIN of every row (column) of T, p, r, z; returns the FIELDS as rows."""
    nc, nz = T.shape
    out = np.full((6, nc), np.nan, dtype=np.float32)
    for i in numba.prange(nc):
        n = 0
        while n < nz and z[i, n] <= ztop:
            n += 1
        if n < 3 or not (np.isfinite(T[i, 0]) and np.isfinite(p[i, 0]) and np.isfinite(r[i, 0])):
            continue
        best_cape = 0.0
        best_cin = 0.0
        for k0 in range(n - 1):
            if z[i, k0] - z[i, 0] > mu_depth:
                break
            cape, cin, lfc, el = parcel_cape(T[i], p[i], r[i], z[i], n, k0)
            if k0 == 0:
                out[0, i], out[1, i], out[2, i], out[3, i] = cape, cin, lfc, el
            if cape > best_cape:
                best_cape, best_cin = cape, cin
        out[4, i], out[5, i] = best_cape, best_cin
    return out


def cape_cin(T, p, q, z, ztop=ZTOP_M, mu_depth=MU_DEPTH_M):
    """SB and MU CAPE/CIN (J/kg, CIN <= 0, 0 if no LFC), SB LFC/EL (m) of (x, y, z) arrays T [K], p [Pa], q [kg/kg], z [m]."""
    shape, nz = T.shape[:-1], T.shape[-1]
    flat = [np.ascontiguousarray(a).reshape(-1, nz) for a in (T, p, q, z)]
    out = column_cape(*flat, float(ztop), float(mu_depth))
    return {name: out[i].reshape(shape) for i, name in enumerate(FIELDS)}


def level_count(zcr_column, ztop=ZTOP_M):
    """Number of levels of a column to keep so that every column reaches ztop: those below it plus LEVEL_MARGIN."""
    return int(np.searchsorted(zcr_column, ztop)) + LEVEL_MARGIN


def read_thermo(ds, nlev):
    """T [K], p [Pa], vapour mixing ratio [kg/kg] and zcr [m] of the lowest nlev levels, as (x, y, z) arrays."""
    sel = ds.isel(time=0, z=slice(0, nlev))
    exner = sel.exner_total.transpose("x", "y", "z").values
    theta = sel.theta_total.transpose("x", "y", "z").values
    return (theta * exner, pressure_hpa(exner) * 100.0, sel.rvapour.transpose("x", "y", "z").values,
            sel.zcr.transpose("x", "y", "z").values)


def sea_column_levels(ds):
    """Level count that reaches ztop in every column, taken from the column over the lowest ground."""
    orog = ds.zorog.values.squeeze()
    ix, iy = np.unravel_index(np.argmin(orog), orog.shape)
    return level_count(ds.zcr.isel(x=ix, y=iy).values)


def file_fields(path):
    """CAPE/CIN fields and the model time of one data file."""
    with xr.open_dataset(path, decode_times=False) as ds:
        nlev = sea_column_levels(ds)
        fields = cape_cin(*read_thermo(ds, nlev))
        return fields, float(ds.time.values[0])


def save_fields(path, fields, x, y, time_s):
    """Write the computed fields to a netCDF file."""
    data = {k: (("x", "y"), v.astype(np.float32), {"units": FIELD_UNITS[k]}) for k, v in fields.items()}
    xr.Dataset(data, coords={"x": x, "y": y}, attrs={"model_time_s": time_s}).to_netcdf(path)


def domain_maps(ds):
    """Coastline mask (zorog > 1 m), smoothed sea-level pressure [hPa] and 10 m wind of a data file."""
    sel = ds.isel(time=0)
    land = (sel.zorog.values > 1.0).astype(float)
    slp = scipy.ndimage.gaussian_filter(sel.sea_level_pressure.values / 100.0, PRESSURE_SMOOTH_CELLS)
    wind = tuple(sel[v].isel(z=0).values for v in ("uvelx", "uvely"))
    return land, slp, wind


def draw_panel(ax, x, y, field, norm, cmap, maps, sponge):
    """One CAPE/CIN map with coastline, isobars (dyn_overview.draw_surface_marks), wind barbs and absorber edges."""
    land, slp, (u, v) = maps
    pc = ax.pcolormesh(x, y, field.T, cmap=cmap, norm=norm, rasterized=True)
    draw_surface_marks(ax, x, y, slp, (x, y, land), (x, y, sponge), ISOBAR_LABEL_EVERY, ISOBAR_LABEL_COLOR)
    s = max(1, x.size // BARBS_ACROSS)
    ax.barbs(x[::s], y[::s], u[::s, ::s].T, v[::s, ::s].T, length=BARB_LENGTH, linewidth=BARB_LW, color="black")
    return pc


def plot_file(path, fields, time_s, S, outpng):
    """Three-panel figure (SB CAPE, MU CAPE, SB CIN) of one data file."""
    with xr.open_dataset(path, decode_times=False) as ds:
        x, y = ds.x.values / 1e3, ds.y.values / 1e3
        maps = domain_maps(ds)
    width = 3 * SURFACE_PANEL_W_IN + MARGIN_IN[0]
    height = SURFACE_PANEL_W_IN * (y[-1] - y[0]) / (x[-1] - x[0]) + MARGIN_IN[1]
    fig = plt.figure(figsize=(width, height), constrained_layout=True)
    fig.get_layout_engine().set(**SURFACE_LAYOUT_PADS)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, CBAR_ROW_FRACTION * 3])
    cape_norm = BoundaryNorm(CAPE_LEVELS, CAPE_CMAP.N, extend="max")
    cin_norm = BoundaryNorm(CIN_LEVELS, CIN_CMAP.N, extend="min")
    spec = (("sbcape", "SB CAPE", cape_norm, CAPE_CMAP, CAPE_LABEL), ("mucape", "MU CAPE", cape_norm, CAPE_CMAP, CAPE_LABEL),
            ("sbcin", "SB CIN", cin_norm, CIN_CMAP, CIN_LABEL))
    stamp = f"{str(utc_of(S, time_s))[11:16]} UTC"
    first = None
    for col, (name, label, norm, cmap, cb_label) in enumerate(spec):
        ax = fig.add_subplot(gs[0, col], sharex=first, sharey=first)
        first = first or ax
        pc = draw_panel(ax, x, y, fields[name], norm, cmap, maps, S.sponge)
        panel_letter(ax, "abc"[col])
        panel_label(ax, label + (f"  |  {stamp}" if col == 0 else ""))
        ax.set_xlabel("x / km")
        if col == 0:
            ax.set_ylabel("y / km")
        else:
            ax.tick_params(labelleft=False)
        cax = plt_helper.cell_colorbar_axes(fig, gs[1, col], (CBAR_BOX,))[0]
        fig.colorbar(pc, cax=cax, orientation="horizontal", label=cb_label, ticks=norm.boundaries)
    fig.savefig(outpng, dpi=FIG_DPI)
    plt.close(fig)


def data_files(sim, records):
    """Paths of the run's data_<N>.nc files (all, or the records given), ascending in N."""
    paths = sorted(glob.glob(f"{RUNDIR}/{sim}/data_[0-9]*.nc"), key=lambda f: int(re.findall(r"data_(\d+)\.nc", f)[0]))
    return [f for f in paths if not records or int(re.findall(r"data_(\d+)\.nc", f)[0]) in records]


def main():
    """cape_cin.py SIM [RECORD ...]: CAPE/CIN figure and netCDF of every data_<N>.nc (or of the records given)."""
    sim = sys.argv[1]
    records = {int(a) for a in sys.argv[2:]}
    S = SimpleNamespace(t0=sim_reftime(sim) or DEFAULT_T0_UTC, sponge=sponge_params(sim))
    outdir = f"{FIGBASE}/cape_cin_{sim}"
    os.makedirs(outdir, exist_ok=True)
    for path in data_files(sim, records):
        fields, time_s = with_retries(file_fields, path)
        stem = f"{outdir}/cape_cin_t{str(utc_of(S, time_s))[11:16].replace(':', '')}utc_{sim}"
        with xr.open_dataset(path, decode_times=False) as ds:
            save_fields(f"{stem}.nc", fields, ds.x.values, ds.y.values, time_s)
        plot_file(path, fields, time_s, S, f"{stem}.png")
        print(f"[ok] {os.path.basename(path)} -> {stem}.png (SBCAPE max {np.nanmax(fields['sbcape']):.1f}, "
              f"MUCAPE max {np.nanmax(fields['mucape']):.1f} J/kg)", flush=True)


if __name__ == "__main__":
    main()
