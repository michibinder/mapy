import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from pmaputils.preprocessing.background.builder import CP, G
from scipy.ndimage import gaussian_filter1d

from build_background_1d import BASE, ON_JUPITER, hydrostatic, n2_from_t, quintic_blend, write_profile

sys.path.append(str(Path(__file__).resolve().parent.parent))
import matplotlib.pyplot as plt
import plt_helper

SCRATCH = Path("/e/scratch/gwturb/binder5") if ON_JUPITER else Path("/scratch/b/b309199")

IFS_FILE = BASE / "data/ifs-data/ifs_janmayen_26120612-ml-int.nc"
COLUMN_LATLON = (70.9, -9.2)
TIME_UTC = "2026-12-08T10:00"
SITE = "janmayen"
COLUMN_TAG = "fc0612_709N092W"

NZ = 1801
DZ = 50.0

SMOOTH_SIGMA_KM = 2.5
SMOOTH_ONSET_KM = (14.0, 18.0)
N2_MIN = 1.0e-5

LOW_LAYER_M = (1000.0, 3000.0)
MOUNTAIN_H0_M = 2231.4
MOUNTAIN_A_M = 4000.0

SHEAR_RANGES_KM = ((0.0, 1.0), (1.0, 14.0), (14.0, 90.0))
TABLE_HEIGHTS_KM = (0.0, 1.5, 5.0, 10.0, 12.0, 20.0, 30.0, 50.0, 70.0)
HYDROSTATIC_CHECK_TOP_M = 30000.0

OUT_DIR = BASE / "mapy/data/envs"
FIG_DIR = BASE / "claude/tmp/janmayen_261208"

FIG_SIZE = (9.0, 7.5)
FIG_DPI = 200
ROW_YLIMS_KM = ((0.0, 90.0), (0.0, 20.0))
RAW_STYLE = {"colors": ("0.55", "0.55"), "lw": 0.6, "labelled": False}
FINAL_STYLE = {"colors": ("tab:red", "tab:blue"), "lw": 1.2, "labelled": True}
BAND_COLOR = "tab:orange"
LEGEND_FONTSIZE = 6
DOT_STYLE = {"ls": "none", "marker": ".", "ms": 1.5}


def output_stem():
    """Common file stem of profile and figure, built from the CONFIG."""
    stamp = pd.Timestamp(TIME_UTC).strftime("%y%m%dT%H")
    smooth = f"_vsm{SMOOTH_SIGMA_KM:g}" if SMOOTH_SIGMA_KM > 0 else ""
    return f"ifs_{SITE}_{stamp}_{COLUMN_TAG}{smooth}_{DZ:g}m_l{NZ}"


def load_ifs_column():
    """Nearest IFS column and time: heights, t, u, v, p on the file levels."""
    lat, lon = COLUMN_LATLON
    with xr.open_dataset(IFS_FILE) as ds:
        col = ds.sel(latitude=lat, longitude=lon, time=TIME_UTC, method="nearest").load()
    print(f"selected column lat {float(col.latitude):.2f} lon {float(col.longitude):.2f} "
          f"time {str(col.time.values)[:16]}")
    fields = {name: col[name].values.astype(float) for name in ("t", "u", "v", "p")}
    return {"z": col.level.values, **fields}


def to_model_grid(column, zmodel):
    """Linear interpolation of t, u, v onto the model grid."""
    return {name: np.interp(zmodel, column["z"], column[name]) for name in ("t", "u", "v")}


def smooth_above_onset(zmodel, field):
    """Raw field below the onset, Gaussian-smoothed above it, quintic blend in between."""
    if SMOOTH_SIGMA_KM <= 0:
        return field
    smoothed = gaussian_filter1d(field, SMOOTH_SIGMA_KM * 1000.0 / DZ, mode="nearest")
    return quintic_blend(field, smoothed, zmodel / 1e3, *SMOOTH_ONSET_KM)


def apply_n2_floor(zmodel, t):
    """Upward sweep raising T so that every layer has N^2 >= N2_MIN; prints what changed."""
    if N2_MIN <= 0:
        return t
    out = t.copy()
    dz = np.diff(zmodel)
    coef = N2_MIN / (2.0 * G)
    for k in range(1, len(out)):
        floor = (out[k - 1] * (1.0 / dz[k - 1] + coef) - G / CP) / (1.0 / dz[k - 1] - coef)
        out[k] = max(out[k], floor)
    changed = np.flatnonzero(out != t)
    if changed.size:
        print(f"N2 floor {N2_MIN:g}: adjusted {changed.size} levels between {zmodel[changed[0]]:g} and "
              f"{zmodel[changed[-1]]:g} m, largest temperature change {np.max(out - t):.3f} K")
    else:
        print(f"N2 floor {N2_MIN:g}: no level adjusted")
    return out


def speed_and_direction(u, v):
    """Wind speed and meteorological direction (degrees the wind comes from)."""
    return np.hypot(u, v), np.degrees(np.arctan2(-u, -v)) % 360.0


def layer_mask(zmodel, bounds):
    """Boolean mask of the model levels within [bounds[0], bounds[1]] metres."""
    return (zmodel >= bounds[0]) & (zmodel <= bounds[1])


def forcing_wind(zmodel, profile):
    """Vector-mean (u, v) over the forcing layer."""
    mask = layer_mask(zmodel, LOW_LAYER_M)
    return profile["u"][mask].mean(), profile["v"][mask].mean()


def layer_bulk_n(zmodel, th):
    """Bulk buoyancy frequency of the forcing layer from theta."""
    bottom, top = (int(np.argmin(np.abs(zmodel - z))) for z in LOW_LAYER_M)
    return np.sqrt(G * np.log(th[top] / th[bottom]) / (zmodel[top] - zmodel[bottom]))


def along_wind_component(profile, u_mean, v_mean):
    """Wind component along the forcing-layer mean wind direction."""
    return (profile["u"] * u_mean + profile["v"] * v_mean) / np.hypot(u_mean, v_mean)


def directional_critical_level(zmodel, component):
    """Lowest height above the forcing layer where the component changes sign, or None."""
    start = int(np.searchsorted(zmodel, LOW_LAYER_M[1]))
    for k in range(start, len(zmodel) - 1):
        if component[k] * component[k + 1] < 0:
            return zmodel[k] + component[k] / (component[k] - component[k + 1]) * (zmodel[k + 1] - zmodel[k])
    return None


def gradient_richardson(z, first, second, n2, shear2_min=0.0):
    """Gradient Richardson number (infinite where the squared shear is below shear2_min) and shear magnitude of two
    wind components."""
    shear2 = np.gradient(first, z) ** 2 + np.gradient(second, z) ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        ri = np.where(shear2 < shear2_min, np.inf, n2 / shear2)
    return ri, np.sqrt(shear2)


def richardson_and_n2(zmodel, profile):
    """Gradient Richardson number and N^2 of a (t, u, v) profile."""
    n2 = n2_from_t(zmodel, profile["t"])
    return gradient_richardson(zmodel, profile["u"], profile["v"], n2)[0], n2


def print_minimum(label, zmodel, values, mask):
    """Print the minimum of values within mask and its height."""
    index = np.flatnonzero(mask)[np.argmin(values[mask])]
    print(f"  {label}: {values[index]:.4g} at {zmodel[index] / 1e3:.2f} km")


def print_stability(zmodel, profile):
    """Print minimum Ri per height range and minimum N^2."""
    ri, n2 = richardson_and_n2(zmodel, profile)
    for low, high in SHEAR_RANGES_KM:
        mask = layer_mask(zmodel, (low * 1e3, high * 1e3)) & np.isfinite(ri)
        print_minimum(f"min Ri {low:g}-{high:g} km", zmodel, ri, mask)
    print_minimum("min N^2 (s^-2)", zmodel, n2, np.ones_like(zmodel, dtype=bool))


def print_forcing_summary(zmodel, final, th):
    """Print forcing-layer wind, N, nondimensional numbers and the directional critical level."""
    u_mean, v_mean = forcing_wind(zmodel, final)
    speed, direction = speed_and_direction(u_mean, v_mean)
    n_layer = layer_bulk_n(zmodel, th)
    print(f"forcing layer {LOW_LAYER_M[0]:g}-{LOW_LAYER_M[1]:g} m")
    print(f"  vector-mean wind: {speed:.2f} m/s from {direction:.1f} deg")
    print(f"  bulk N: {n_layer:.4e} s^-1")
    print(f"  N h0 / U: {n_layer * MOUNTAIN_H0_M / speed:.3f}")
    print(f"  N a / U: {n_layer * MOUNTAIN_A_M / speed:.3f}")
    level = directional_critical_level(zmodel, along_wind_component(final, u_mean, v_mean))
    print("  directional critical level: " + ("none" if level is None else f"{level / 1e3:.3f} km"))


def print_hydrostatic_check(zmodel, raw, column, psurf):
    """Print the rebuilt-vs-IFS pressure mismatch of the unsmoothed column."""
    rebuilt = hydrostatic(zmodel, raw["t"], psurf)[0]
    reference = np.interp(zmodel, column["z"], column["p"])
    mask = zmodel < HYDROSTATIC_CHECK_TOP_M
    print(f"hydrostatic self-check: max |p_rebuilt/p_ifs - 1| below {HYDROSTATIC_CHECK_TOP_M / 1e3:g} km = "
          f"{np.max(np.abs(rebuilt / reference - 1.0)[mask]):.3e}")


def print_wind_table(zmodel, raw, final):
    """Print speed and direction of raw and final profile at the table heights."""
    print("height / km | raw |U| dir | final |U| dir")
    for height in TABLE_HEIGHTS_KM:
        k = int(np.argmin(np.abs(zmodel - height * 1e3)))
        (sr, dr), (sf, df) = (speed_and_direction(p["u"][k], p["v"][k]) for p in (raw, final))
        print(f"  {height:5.1f} | {sr:6.2f} {dr:6.1f} | {sf:6.2f} {df:6.1f}")


def with_plot_fields(zmodel, profile, u_mean, v_mean):
    """Profile extended by speed, direction, along-wind component and N in 1e-2 s^-1."""
    speed, direction = speed_and_direction(profile["u"], profile["v"])
    n_scaled = np.sqrt(np.clip(n2_from_t(zmodel, profile["t"]), 0.0, None)) * 1e2
    return {**profile, "speed": speed, "direction": direction,
            "along": along_wind_component(profile, u_mean, v_mean), "n": n_scaled}


def draw_speed(ax, zk, profile, style):
    """Wind speed (solid) and along-wind component (dashed)."""
    color = style["colors"][0]
    ax.plot(profile["speed"], zk, color=color, lw=style["lw"], label="|U|" if style["labelled"] else None)
    ax.plot(profile["along"], zk, color=color, lw=style["lw"], ls="--",
            label="along forcing wind" if style["labelled"] else None)


def draw_direction(ax, zk, profile, style):
    """Wind direction (from) as small dots."""
    ax.plot(profile["direction"], zk, color=style["colors"][0], **DOT_STYLE)


def draw_uv(ax, zk, profile, style):
    """Eastward and northward wind components."""
    for name, color in zip(("u", "v"), style["colors"]):
        ax.plot(profile[name], zk, color=color, lw=style["lw"], label=name if style["labelled"] else None)


def draw_temperature(ax, zk, profile, style):
    """Temperature."""
    ax.plot(profile["t"], zk, color=style["colors"][0], lw=style["lw"])


def draw_n(ax, zk, profile, style):
    """Buoyancy frequency."""
    ax.plot(profile["n"], zk, color=style["colors"][0], lw=style["lw"])


def column_specs():
    """Per figure column: drawing function, x label and corner label."""
    return (
        (draw_speed, r"wind speed / m$\,$s$^{-1}$", "speed"),
        (draw_direction, r"direction (from) / $^\circ$", "direction"),
        (draw_uv, r"$u$, $v$ / m$\,$s$^{-1}$", "u, v"),
        (draw_temperature, "T / K", "temperature"),
        (draw_n, r"N / $10^{-2}\,$s$^{-1}$", "stability"),
    )


def make_figure(zmodel, raw, final, out_png):
    """Two rows of five panels: full column and lowest 20 km, raw IFS against final profile."""
    zk = zmodel / 1e3
    fig, axes = plt.subplots(2, 5, figsize=FIG_SIZE, sharey="row", layout="constrained")
    for row, ylim in enumerate(ROW_YLIMS_KM):
        for col, (draw, xlabel, label) in enumerate(column_specs()):
            ax = axes[row, col]
            draw(ax, zk, raw, RAW_STYLE)
            draw(ax, zk, final, FINAL_STYLE)
            ax.set_ylim(*ylim)
            ax.set_xlabel(xlabel)
            if col == 0:
                ax.set_ylabel("z / km")
            if row == 0:
                ax.axhspan(*SMOOTH_ONSET_KM, color=BAND_COLOR, alpha=0.15, lw=0)
            if draw is draw_direction:
                ax.set_xlim(0, 360)
                ax.set_xticks(range(0, 361, 90))
            if row == 1 and draw in (draw_speed, draw_uv):
                ax.legend(loc="lower right", fontsize=LEGEND_FONTSIZE)
            plt_helper.add_panel_label(ax, "abcdefghij"[row * 5 + col])
            plt_helper.add_corner_label(ax, label)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=FIG_DPI, facecolor="w")
    print(f"wrote {out_png}")


def main():
    """Build the 1D PMAP ambient profile from one IFS column, print its diagnostics, draw the figure."""
    zmodel = np.arange(NZ) * DZ
    column = load_ifs_column()
    psurf = float(column["p"][0])
    raw = to_model_grid(column, zmodel)
    final = {name: smooth_above_onset(zmodel, raw[name]) for name in raw}
    final["t"] = apply_n2_floor(zmodel, final["t"])
    _, th, rho, exner = hydrostatic(zmodel, final["t"], psurf)
    stem = output_stem()
    write_profile(zmodel, final["u"], final["v"], th, rho, exner, OUT_DIR / f"{stem}.nc")

    print_forcing_summary(zmodel, final, th)
    print_stability(zmodel, final)
    print_hydrostatic_check(zmodel, raw, column, psurf)
    print_wind_table(zmodel, raw, final)

    u_mean, v_mean = forcing_wind(zmodel, final)
    make_figure(zmodel, with_plot_fields(zmodel, raw, u_mean, v_mean),
                with_plot_fields(zmodel, final, u_mean, v_mean), FIG_DIR / f"{stem}.png")


if __name__ == "__main__":
    main()
