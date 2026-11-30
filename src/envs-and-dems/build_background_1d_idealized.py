import json
import re
import sys
from pathlib import Path

import numpy as np
import xarray as xr

from build_background_1d import BASE, CP, G, hydrostatic, smoothstep, write_profile
from build_background_1d_ifs import (along_wind_component, draw_direction, draw_n, draw_speed, draw_temperature,
                                     forcing_wind, richardson_and_n2, speed_and_direction)

sys.path.append(str(Path(__file__).resolve().parent.parent))
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import plt_helper

NZ = 1801
DZ = 50.0

OUT_DIR = BASE / "mapy/data/envs"
FIG_DIR = BASE / "claude/tmp/sgw_sensitivity/profile"
REFERENCE_NC = BASE / "mapy/data/envs/ifs_iceland_261126T15_fc2212_625N185W_vsm1.5_50m_l1801.nc"
REFERENCE_LABEL = "IFS 62.5N 18.5W"
STYLE_FILE = BASE / "mapy/src/latex_default.mplstyle"

DEFAULT_PROFILE = {
    "forcing_from_deg": 270.0,
    "u_forcing": 25.0,
    "u_jet": 40.0,
    "z_jet": 9500.0,
    "jet_depth_below": 6500.0,
    "jet_depth_above": 3000.0,
    "z_shear_bottom": 9500.0,
    "z_shear_top": 19500.0,
    "u_aloft": 20.0,
    "turn_deg": 180.0,
    "t_surface": 283.0,
    "p_surface": 100000.0,
    "n_troposphere": 0.012,
    "n_stratosphere": 0.0206,
    "z_tropopause": 9500.0,
    "tropopause_depth": 1000.0,
}
PRESETS = {
    "rev180": {},
    "turn90": {"turn_deg": 90.0},
    "icelike": {"forcing_from_deg": 154.0, "u_forcing": 23.0, "u_jet": 36.0, "jet_depth_above": 2500.0,
                "z_shear_bottom": 10000.0, "z_shear_top": 22000.0, "u_aloft": 15.0, "turn_deg": 101.0},
}
PROFILE_RANGES = {
    "forcing_from_deg": (0.0, 360.0),
    "u_forcing": (5.0, 40.0),
    "u_jet": (5.0, 80.0),
    "z_jet": (5000.0, 40000.0),
    "jet_depth_below": (500.0, 12000.0),
    "jet_depth_above": (500.0, 30000.0),
    "z_shear_bottom": (5000.0, 40000.0),
    "z_shear_top": (6000.0, 60000.0),
    "u_aloft": (0.0, 80.0),
    "turn_deg": (0.0, 180.0),
    "t_surface": (250.0, 300.0),
    "p_surface": (90000.0, 105000.0),
    "n_troposphere": (0.008, 0.016),
    "n_stratosphere": (0.018, 0.024),
    "z_tropopause": (6000.0, 16000.0),
    "tropopause_depth": (200.0, 4000.0),
}
MIN_SHEAR_LAYER_DEPTH = 1000.0
DEFAULT_MOUNTAIN = {"height_ref": 300.0, "factors": (1.0, 1.5, 2.0, 3.0), "halfwidth": 10000.0,
                    "ridge_length": 20000.0, "crest_angle_deg": 90.0}
DEFAULT_GRID = {"dx": 400.0, "dz": 200.0, "z_sponge": 60000.0}
MOUNTAIN_RANGES = {"height_ref": (10.0, 2500.0), "halfwidth": (5000.0, 30000.0), "ridge_length": (0.0, 200000.0),
                   "crest_angle_deg": (0.0, 180.0)}
GRID_RANGES = {"dx": (100.0, 2000.0), "dz": (25.0, 500.0), "z_sponge": (20000.0, 85000.0)}
MAX_FACTORS = 8
NAME_PATTERN = re.compile(r"[a-z0-9_]+")
TOP_LEVEL_KEYS = ("name", "profile", "mountain", "grid")

CRITICAL_TOL = 1.0e-3
SHEAR2_MIN = 1.0e-12
RI_UNSTABLE = 0.25
RI_MARGINAL = 1.0
T_LIMITS_K = (150.0, 330.0)
LAMBDA_Z_HEIGHTS_KM = (3.0, 6.0, 9.5, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 18.0)

FIG_SIZE = (12.0, 7.6)
FIG_DPI = 200
ROW_YLIMS_KM = ((0.0, 90.0), (0.0, 25.0))
IDEAL_STYLE = {"colors": ("tab:red",), "lw": 1.3, "labelled": False}
REFERENCE_STYLE = {"colors": ("0.5",), "lw": 0.8, "labelled": False}
VEER_LIMITS = (-90.0, 270.0)
RI_LIMITS = (0.1, 1.0e4)
RI_MARKS = (RI_UNSTABLE, RI_MARGINAL)
CRITICAL_LINE = {"color": "k", "lw": 0.6, "ls": ":"}
SPONGE_SHADE = {"color": "0.85", "lw": 0}
LEGEND_FONTSIZE = 6

plt.style.use(str(STYLE_FILE))


def as_number(where, value):
    """Finite float of a JSON number; raises ValueError otherwise."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            number = float(value)
        except OverflowError:
            number = np.inf
        if np.isfinite(number):
            return number
    raise ValueError(f"{where} must be a finite number, got {value!r}")


def check_keys(where, given, allowed, required):
    """Raise ValueError on unknown or missing keys of a parameter section."""
    if not isinstance(given, dict):
        raise ValueError(f"{where} must be a JSON object, got {type(given).__name__}")
    unknown = sorted(set(given) - set(allowed))
    missing = sorted(set(required) - set(given))
    if unknown or missing:
        raise ValueError(f"{where}: unknown keys {unknown}, missing keys {missing}")


def check_range(where, value, limits):
    """Raise ValueError unless value lies inside the closed range limits."""
    low, high = limits
    if not low <= value <= high:
        raise ValueError(f"{where} = {value!r} outside the valid range [{low:g}, {high:g}]")


def validate_profile(profile):
    """Profile section as floats in the key order of DEFAULT_PROFILE; raises on bad keys or values out of range."""
    check_keys("profile", profile, DEFAULT_PROFILE, DEFAULT_PROFILE)
    out = {key: as_number(f"profile.{key}", profile[key]) for key in DEFAULT_PROFILE}
    for key, limits in PROFILE_RANGES.items():
        check_range(f"profile.{key}", out[key], limits)
    if out["z_shear_top"] < out["z_shear_bottom"] + MIN_SHEAR_LAYER_DEPTH:
        raise ValueError(f"profile.z_shear_top = {out['z_shear_top']:g} must be at least z_shear_bottom + "
                         f"{MIN_SHEAR_LAYER_DEPTH:g} = {out['z_shear_bottom'] + MIN_SHEAR_LAYER_DEPTH:g}")
    return out


def validate_factors(where, value):
    """Ladder factors as a list of 1 to MAX_FACTORS positive floats."""
    if not isinstance(value, (list, tuple)) or not 1 <= len(value) <= MAX_FACTORS:
        raise ValueError(f"{where} must be a list of 1 to {MAX_FACTORS} numbers, got {value!r}")
    factors = [as_number(where, factor) for factor in value]
    if min(factors) <= 0:
        raise ValueError(f"{where} must be positive, got {factors}")
    return factors


def validate_optional(where, section, defaults, ranges):
    """Optional mountain or grid section merged into its defaults, every value inside its range."""
    check_keys(where, section, defaults, ())
    out = {}
    for key, default in defaults.items():
        value = section.get(key, default)
        if key == "factors":
            out[key] = validate_factors(f"{where}.factors", value)
            continue
        out[key] = as_number(f"{where}.{key}", value)
        check_range(f"{where}.{key}", out[key], ranges[key])
    return out


def validate_parameters(raw):
    """Complete, normalised parameter set (name, profile, mountain, grid) of a parsed parameter file."""
    check_keys("parameter file", raw, TOP_LEVEL_KEYS, ("name", "profile"))
    name = raw["name"]
    if not isinstance(name, str) or not NAME_PATTERN.fullmatch(name):
        raise ValueError(f"name must be lower-case letters, digits and underscores, got {name!r}")
    return {"name": name, "profile": validate_profile(raw["profile"]),
            "mountain": validate_optional("mountain", raw.get("mountain", {}), DEFAULT_MOUNTAIN, MOUNTAIN_RANGES),
            "grid": validate_optional("grid", raw.get("grid", {}), DEFAULT_GRID, GRID_RANGES)}


def load_parameters(path):
    """Read and validate a JSON parameter file."""
    return validate_parameters(json.loads(Path(path).read_text()))


def preset_parameters(name):
    """Validated parameter set of a named preset with the default mountain and grid."""
    return validate_parameters({"name": name, "profile": {**DEFAULT_PROFILE, **PRESETS[name]}})


def parameters_json(params):
    """JSON text of a parameter set, as written to the parameter file and the netCDF attribute."""
    return json.dumps(params, indent=2)


def flow_axes(forcing_from_deg):
    """Unit vectors (east, north) along the forcing wind and 90 degrees to its left."""
    phi = np.radians(forcing_from_deg)
    along = (-np.sin(phi), -np.cos(phi))
    return along, (-along[1], along[0])


def wind(z, profile):
    """Idealized wind (forcing wind, jet, blend to the turned wind aloft) as along and cross components and u, v."""
    z_jet = profile["z_jet"]
    jet = np.where(z <= z_jet, smoothstep(z, z_jet - profile["jet_depth_below"], z_jet),
                   1.0 - smoothstep(z, z_jet, z_jet + profile["jet_depth_above"]))
    u_low = profile["u_forcing"] + (profile["u_jet"] - profile["u_forcing"]) * jet
    s = smoothstep(z, profile["z_shear_bottom"], profile["z_shear_top"])
    turn = np.radians(profile["turn_deg"])
    along = u_low * (1.0 - s) + profile["u_aloft"] * np.cos(turn) * s
    cross = -profile["u_aloft"] * np.sin(turn) * s
    e_f, e_l = flow_axes(profile["forcing_from_deg"])
    return {"along": along, "cross": cross,
            "u": along * e_f[0] + cross * e_l[0], "v": along * e_f[1] + cross * e_l[1]}


def constant_n_temperature(z, t_surface, n2):
    """Temperature of a dry atmosphere with constant N^2 above the surface temperature t_surface."""
    t_eq = G ** 2 / (CP * n2)
    return t_eq + (t_surface - t_eq) * np.exp(n2 * z / G), t_eq


def thermodynamics(z, profile):
    """Temperature, lapse rate and analytic N^2: constant-N troposphere blended to a linear-T stratosphere."""
    nt2 = profile["n_troposphere"] ** 2
    tstar, t_eq = constant_n_temperature(z, profile["t_surface"], nt2)
    tstar_tropopause, _ = constant_n_temperature(profile["z_tropopause"], profile["t_surface"], nt2)
    gamma_s = profile["n_stratosphere"] ** 2 * tstar_tropopause / G - G / CP
    half = 0.5 * profile["tropopause_depth"]
    weight = smoothstep(z, profile["z_tropopause"] - half, profile["z_tropopause"] + half)
    lapse = (1.0 - weight) * (nt2 / G) * (tstar - t_eq) + weight * gamma_s
    t = np.cumsum(np.concatenate(([profile["t_surface"]], 0.5 * (lapse[1:] + lapse[:-1]) * np.diff(z))))
    if t.min() <= 0.0:
        raise ValueError(f"temperature falls to {t.min():.1f} K at {z[np.argmin(t)] / 1e3:.1f} km (T* "
                         f"{tstar_tropopause:.1f} K at the tropopause, stratospheric lapse rate {gamma_s:.3e} K/m)")
    return {"t": t, "lapse": lapse, "n2": (G / t) * (lapse + G / CP), "gamma_s": gamma_s,
            "tstar_tropopause": tstar_tropopause}


def build_column(z, profile):
    """Wind, thermodynamics and the hydrostatic p, th, rho, exner of a profile parameter set."""
    column = {**wind(z, profile), **thermodynamics(z, profile)}
    column["p"], column["th"], column["rho"], column["exner"] = hydrostatic(z, column["t"], profile["p_surface"])
    return column


def critical_level(z, along):
    """Critical level of the main wave (along-forcing wind down to CRITICAL_TOL) as index, height and reversal
    flag, or None."""
    below = np.flatnonzero(along[1:] <= CRITICAL_TOL) + 1
    if below.size == 0:
        return None
    k = int(below[0])
    reverses = bool(along.min() < -CRITICAL_TOL)
    height = (z[k - 1] + along[k - 1] / (along[k - 1] - along[k]) * (z[k] - z[k - 1])) if reverses else z[k]
    return {"k": k, "z": float(height), "reverses": reverses}


def richardson(z, along, cross, n2):
    """Gradient Richardson number (infinite without shear) and shear magnitude."""
    shear2 = np.gradient(along, z) ** 2 + np.gradient(cross, z) ** 2
    with np.errstate(divide="ignore"):
        ri = np.where(shear2 < SHEAR2_MIN, np.inf, n2 / shear2)
    return ri, np.sqrt(shear2)


def vertical_wavelength(along, n):
    """Hydrostatic stationary vertical wavelength 2 pi U_par / N, zero where U_par <= 0."""
    return np.where(along > 0, 2.0 * np.pi * along / n, 0.0)


def saturation_height(along, n, rho):
    """Mountain height that saturates a 2D ridge wave at each level, WKB with constant flux."""
    ratio = np.clip(rho * n * along / (rho[0] * n[0] * along[0]), 0.0, None)
    return np.where(along > 0, along / n * np.sqrt(ratio), 0.0)


def first_overturning(h_sat, height):
    """Lowest level index where a 2D ridge of the given height overturns, or None."""
    levels = np.flatnonzero(h_sat <= height)
    return int(levels[0]) if levels.size else None


def travel_time(z, along, n, k_critical, halfwidth):
    """Hydrostatic group travel time of the main wave from the ground, infinite from the critical level."""
    stop = len(z) if k_critical is None else k_critical
    kh = 1.0 / halfwidth
    slowness = np.full(len(z), np.inf)
    slowness[:stop] = n[:stop] / (kh * along[:stop] ** 2)
    tau = np.concatenate(([0.0], np.cumsum(0.5 * (slowness[1:] + slowness[:-1]) * np.diff(z))))
    tau[stop:] = np.inf
    return tau


def pmap_tilt(crest_angle_deg, forcing_from_deg):
    """PMAP orography tilt (degrees) of a crest at crest_angle_deg counter-clockwise from the forcing wind."""
    return (crest_angle_deg + 90.0 - (forcing_from_deg + 180.0) % 360.0) % 180.0


def diagnostics(z, column, params):
    """Diagnostics of a built column (critical level, Ri, wavelength, saturation, travel time, time step) for the
    mountain ladder and grid of params."""
    mountain, grid = params["mountain"], params["grid"]
    along, cross = column["along"], column["cross"]
    n = np.sqrt(column["n2"])
    critical = critical_level(z, along)
    ri, shear = richardson(z, along, cross, column["n2"])
    h_sat = saturation_height(along, n, column["rho"])
    tau = travel_time(z, along, n, None if critical is None else critical["k"], mountain["halfwidth"])
    heights = [mountain["height_ref"] * factor for factor in mountain["factors"]]
    return {"u0": along[0], "n0": n[0], "rho0": column["rho"][0], "n": n,
            "nondim_heights": [n[0] * h / along[0] for h in heights],
            "nondim_width": n[0] * mountain["halfwidth"] / along[0],
            "critical": critical, "ri": ri, "shear": shear,
            "k_min_ri": int(np.argmin(ri)), "k_max_shear": int(np.argmax(shear)),
            "lambda_z": vertical_wavelength(along, n), "h_sat": h_sat, "tau": tau,
            "heights": heights, "k_overturning": [first_overturning(h_sat, h) for h in heights],
            "dt": 0.5 * grid["dx"] / np.max(np.hypot(along, cross)),
            "tilt": pmap_tilt(mountain["crest_angle_deg"], params["profile"]["forcing_from_deg"])}


def level_index(z, height_m):
    """Index of the level nearest to height_m."""
    return int(np.argmin(np.abs(z - height_m)))


def ladder_rows(z, column, diag, grid_dz):
    """Table lines of the mountain ladder: overturning height, wind, wavelength and travel time there."""
    rows = ["   h / m   N0h/U0   z_ovt / km   U_par / m/s   lambda_z / km   levels/lambda_z   tau / h"]
    for height, nondim, k in zip(diag["heights"], diag["nondim_heights"], diag["k_overturning"]):
        if k is None:
            rows.append(f"  {height:6.1f}   {nondim:6.3f}   no 2D overturning below {z[-1] / 1e3:g} km")
            continue
        lam = diag["lambda_z"][k]
        rows.append(f"  {height:6.1f}   {nondim:6.3f}   {z[k] / 1e3:10.2f}   {column['along'][k]:11.2f}   "
                    f"{lam / 1e3:13.2f}   {lam / grid_dz:15.1f}   {diag['tau'][k] / 3600.0:7.3f}")
    return rows


def warning_lines(ri_min, t_min, t_max):
    """Warnings on a base state that is unstable to shear or too cold or warm up to the sponge base."""
    lines = []
    if ri_min < RI_UNSTABLE:
        lines.append(f"WARNING: min Ri {ri_min:.2f} is below {RI_UNSTABLE:g}: the background flow itself is unstable")
    elif ri_min < RI_MARGINAL:
        lines.append(f"WARNING: min Ri {ri_min:.2f} is below {RI_MARGINAL:g}: the shear layer is close to instability")
    if t_min < T_LIMITS_K[0] or t_max > T_LIMITS_K[1]:
        lines.append(f"WARNING: temperature up to the sponge base ({t_min:.1f} to {t_max:.1f} K) leaves the range "
                     f"{T_LIMITS_K[0]:g} to {T_LIMITS_K[1]:g} K")
    return lines


def report_lines(z, column, diag, params, out_nc):
    """Printed diagnostics of one parameter set."""
    profile, mountain, grid = params["profile"], params["mountain"], params["grid"]
    speed, direction = speed_and_direction(column["u"], column["v"])
    direction = np.round(direction, 6) % 360.0
    k_jet, k_top = int(np.argmax(speed)), len(z) - 1
    critical = diag["critical"]
    crit_text = ("none (the wind along the forcing never falls to 1e-3 m/s)" if critical is None else
                 f"{critical['z'] / 1e3:.3f} km ({'wind reverses' if critical['reverses'] else 'no reversal'})")
    lam_text = ", ".join(f"{h:g}: {diag['lambda_z'][level_index(z, h * 1e3)] / 1e3:.2f}" for h in LAMBDA_Z_HEIGHTS_KM)
    t_sponge = column["t"][:min(int(np.rint(grid["z_sponge"] / DZ)), k_top) + 1]
    k_tmin, k_tmax = int(np.argmin(t_sponge)), int(np.argmax(t_sponge))
    return [
        f"ideal_{params['name']}: {out_nc}",
        "parameters: " + json.dumps(params),
        f"forcing (z = 0): U0 {diag['u0']:.2f} m/s from {profile['forcing_from_deg']:.1f} deg, "
        f"N0 {diag['n0']:.5e} s^-1, rho0 {diag['rho0']:.4f} kg m^-3",
        f"  N0 a / U0 = {diag['nondim_width']:.3f} (halfwidth a {mountain['halfwidth']:g} m); ridge length "
        f"{mountain['ridge_length']:g} m; PMAP tilt for a crest at {mountain['crest_angle_deg']:g} deg to the "
        f"forcing: {diag['tilt']:g} deg",
        f"jet: max |U| {speed[k_jet]:.2f} m/s from {direction[k_jet]:.1f} deg at {z[k_jet] / 1e3:.2f} km",
        f"top (z = {z[k_top] / 1e3:g} km): |U| {speed[k_top]:.2f} m/s from {direction[k_top]:.1f} deg "
        f"(forcing + turn = {(profile['forcing_from_deg'] + profile['turn_deg']) % 360.0:.1f} deg)",
        f"tropopause: T* {column['tstar_tropopause']:.4f} K at {profile['z_tropopause'] / 1e3:g} km, "
        f"stratospheric lapse rate gamma_s {column['gamma_s']:.6e} K m^-1",
        f"critical level of the main wave: {crit_text}",
        f"min Ri {diag['ri'][diag['k_min_ri']]:.6f} at {z[diag['k_min_ri']] / 1e3:.2f} km; "
        f"max shear {diag['shear'][diag['k_max_shear']]:.8f} s^-1 at {z[diag['k_max_shear']] / 1e3:.2f} km",
        f"lambda_z = 2 pi U_par / N (height / km: lambda_z / km): {lam_text}",
        f"time-step estimate 0.5 dx / max |U| = {diag['dt']:.3f} s (dx {grid['dx']:g} m)",
        f"T up to z_sponge {grid['z_sponge'] / 1e3:g} km: min {t_sponge[k_tmin]:.3f} K at "
        f"{z[k_tmin] / 1e3:.2f} km, max {t_sponge[k_tmax]:.3f} K at {z[k_tmax] / 1e3:.2f} km",
        *warning_lines(diag["ri"][diag["k_min_ri"]], t_sponge[k_tmin], t_sponge[k_tmax]),
        f"mountain ladder (first overturning of a 2D ridge, linear hydrostatic WKB; travel time for "
        f"kh = 1 / {mountain['halfwidth']:g} m; levels at grid dz {grid['dz']:g} m):",
        *ladder_rows(z, column, diag, grid["dz"]),
    ]


def veering_angle(along, cross):
    """Wind direction relative to the forcing wind in degrees, positive veering, wrapped to [-90, 270)."""
    return (np.degrees(np.arctan2(-cross, along)) + 90.0) % 360.0 - 90.0


def flow_frame_fields(z, along, cross, t, n2, ri):
    """Plot fields of a profile in the flow frame: heights in km, N in 1e-2 s^-1."""
    return {"zk": z / 1e3, "speed": np.hypot(along, cross), "along": along, "cross": cross,
            "veer": veering_angle(along, cross), "t": t, "n": np.sqrt(np.clip(n2, 0.0, None)) * 1e2, "ri": ri}


def reference_fields():
    """IFS reference profile in its own flow frame (forcing = 1-3 km vector-mean wind)."""
    with xr.open_dataset(REFERENCE_NC) as ds:
        z = ds["level"].values.astype(float)
        profile = {"u": ds["u"].values, "v": ds["v"].values, "t": ds["th"].values * ds["exner"].values}
    u_mean, v_mean = forcing_wind(z, profile)
    ri, n2 = richardson_and_n2(z, profile)
    return flow_frame_fields(z, along_wind_component(profile, u_mean, v_mean),
                             along_wind_component(profile, -v_mean, u_mean), profile["t"], n2, ri)


def draw_veer(ax, zk, fields, style):
    """Veering angle relative to the forcing wind as dots (draw_direction of the IFS builder)."""
    draw_direction(ax, zk, {"direction": fields["veer"]}, style)


def draw_components(ax, zk, fields, style):
    """Components along (solid) and across (dashed, positive to the left) the forcing wind."""
    ax.plot(fields["along"], zk, color=style["colors"][0], lw=style["lw"])
    ax.plot(fields["cross"], zk, color=style["colors"][0], lw=style["lw"], ls="--")


def draw_ri(ax, zk, fields, style):
    """Gradient Richardson number."""
    ax.plot(fields["ri"], zk, color=style["colors"][0], lw=style["lw"])


def column_specs():
    """Per figure column: drawing function and x label."""
    return (
        (draw_speed, r"wind speed / m$\,$s$^{-1}$"),
        (draw_veer, r"veering / $^\circ$"),
        (draw_components, r"$u_\parallel$, $u_\perp$ / m$\,$s$^{-1}$"),
        (draw_temperature, "T / K"),
        (draw_n, r"N / $10^{-2}\,$s$^{-1}$"),
        (draw_ri, "Ri"),
    )


def below_height(fields, top_km):
    """Fields restricted to heights up to top_km, so that each row scales its own x range."""
    mask = fields["zk"] <= top_km
    return {name: values[mask] for name, values in fields.items()}


def legend_line(style, label):
    """Legend handle in the colour and line width of a profile style."""
    return Line2D([], [], color=style["colors"][0], lw=style["lw"], label=label)


def style_legends(ax_speed, ax_components, ax_veer):
    """Legends: line colours and the critical level in the veering panel, line styles in speed and components."""
    ax_veer.legend(handles=[legend_line(IDEAL_STYLE, "idealized"), legend_line(REFERENCE_STYLE, REFERENCE_LABEL),
                            Line2D([], [], label="critical level", **CRITICAL_LINE)],
                   loc="lower right", fontsize=LEGEND_FONTSIZE)
    for ax, labels in ((ax_speed, (r"$|U|$", r"$u_\parallel$")), (ax_components, (r"$u_\parallel$", r"$u_\perp$"))):
        ax.legend(handles=[Line2D([], [], color="k", lw=0.8, label=labels[0]),
                           Line2D([], [], color="k", lw=0.8, ls="--", label=labels[1])],
                  loc="lower left", fontsize=LEGEND_FONTSIZE)


def make_figure(z, column, diag, params, out_png):
    """Two rows of six panels (0-90 km, 0-25 km): idealized profile against the IFS reference in the flow frame."""
    ideal = flow_frame_fields(z, column["along"], column["cross"], column["t"], column["n2"], diag["ri"])
    reference = reference_fields()
    critical = diag["critical"]
    specs = column_specs()
    fig, axes = plt.subplots(len(ROW_YLIMS_KM), len(specs), figsize=FIG_SIZE, sharey="row", layout="constrained")
    for row, ylim in enumerate(ROW_YLIMS_KM):
        for col, (draw, xlabel) in enumerate(specs):
            ax = axes[row, col]
            for fields, style in ((below_height(reference, ylim[1]), REFERENCE_STYLE),
                                  (below_height(ideal, ylim[1]), IDEAL_STYLE)):
                draw(ax, fields["zk"], fields, style)
            if critical is not None:
                ax.axhline(critical["z"] / 1e3, **CRITICAL_LINE)
            if params["grid"]["z_sponge"] / 1e3 < ylim[1]:
                ax.axhspan(params["grid"]["z_sponge"] / 1e3, ylim[1], zorder=0, **SPONGE_SHADE)
            if draw is draw_veer:
                ax.set_xlim(*VEER_LIMITS)
                ax.set_xticks(np.arange(VEER_LIMITS[0], VEER_LIMITS[1] + 1.0, 90.0))
            if draw is draw_ri:
                ax.set_xscale("log")
                ax.set_xlim(*RI_LIMITS)
                for mark in RI_MARKS:
                    ax.axvline(mark, color="k", lw=0.5, ls="--")
            ax.set_ylim(*ylim)
            ax.set_xlabel(xlabel)
            if col == 0:
                ax.set_ylabel("z / km")
            plt_helper.add_panel_label(ax, "abcdefghijkl"[row * len(specs) + col])
    plt_helper.add_corner_label(axes[0, 1], params["name"])
    style_legends(axes[1, 0], axes[1, 2], axes[1, 1])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=FIG_DPI, facecolor="w")
    plt.close(fig)
    print(f"wrote {out_png}")


def output_paths(name, out_dir, fig_dir):
    """Profile file, parameter file, figure and log of a parameter set."""
    return {"nc": out_dir / f"ideal_{name}_{DZ:g}m_l{NZ}.nc", "json": out_dir / f"ideal_{name}.json",
            "png": fig_dir / f"ideal_{name}.png", "log": fig_dir / f"ideal_{name}.log"}


def build(params, out_dir, fig_dir, figure=True):
    """Write profile file and parameter file of one parameter set, print and save its diagnostics, draw its figure."""
    z = np.arange(NZ) * DZ
    column = build_column(z, params["profile"])
    paths = output_paths(params["name"], out_dir, fig_dir)
    text = parameters_json(params)
    write_profile(z, column["u"], column["v"], column["th"], column["rho"], column["exner"], paths["nc"],
                  attrs={"parameters": text, "builder": "mapy/src/envs-and-dems/build_background_1d_idealized.py"})
    paths["json"].write_text(text + "\n")
    print(f"wrote {paths['json']}")
    diag = diagnostics(z, column, params)
    lines = report_lines(z, column, diag, params, paths["nc"])
    print("\n".join(lines))
    paths["log"].parent.mkdir(parents=True, exist_ok=True)
    paths["log"].write_text("\n".join(lines) + "\n")
    if figure:
        make_figure(z, column, diag, params, paths["png"])
    return z, column, diag


def main(argv):
    """Build the profiles of the given parameter files, or of the three presets without arguments."""
    params_list = [load_parameters(path) for path in argv] or [preset_parameters(name) for name in PRESETS]
    for params in params_list:
        build(params, OUT_DIR, FIG_DIR)


if __name__ == "__main__":
    main(sys.argv[1:])
