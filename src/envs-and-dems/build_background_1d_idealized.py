import json
import re
import sys
from pathlib import Path

import numpy as np
import xarray as xr
from pmaputils.preprocessing.background.builder import CP, G, P0, RD, density_of

from build_background_1d import BASE, write_profile
from build_background_1d_ifs import (along_wind_component, draw_direction, draw_n, draw_speed, draw_temperature,
                                     forcing_wind, gradient_richardson, richardson_and_n2, speed_and_direction)

sys.path.append(str(Path(__file__).resolve().parent.parent))
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import plt_helper

NZ = 1801
DZ = 50.0
DEFINITION = "gauss-1"

OUT_DIR = BASE / "mapy/data/envs"
FIG_DIR = BASE / "claude/tmp/sgw_sensitivity/profile"
REFERENCE_NC = BASE / "mapy/data/envs/ifs_iceland_261126T15_fc2212_625N185W_vsm1.5_50m_l1801.nc"
REFERENCE_LABEL = "IFS 62.5N 18.5W"
STYLE_FILE = BASE / "mapy/src/latex_default.mplstyle"

WIND_KEYS = ("surface", "jet", "z_jet", "aloft", "z_aloft")
WIND_TOP_KEYS = ("top", "z_top")
WIND_SPEED_KEYS = ("surface", "jet", "aloft", "top")
WIND_COMPONENTS = ("u", "v")
WIND_SPEED_LIMITS = (-80.0, 80.0)
Z_JET_LIMITS = (3000.0, 40000.0)
Z_NODE_MAX = 80000.0
MIN_NODE_SPACING = 1500.0
MIN_SURFACE_SPEED = 1.0
WIDTH_DIVISOR = 3.0
THERMO_KEYS = {
    "two_layer": ("t_surface", "p_surface", "n_troposphere", "z_tropopause"),
    "bacmeister_schoeberl": ("t0", "p_surface"),
}
THERMO_OPTIONAL_KEYS = {"two_layer": (), "bacmeister_schoeberl": ("gamma",)}
THERMO_RANGES = {
    "t_surface": (250.0, 300.0),
    "p_surface": (90000.0, 105000.0),
    "n_troposphere": (0.008, 0.016),
    "z_tropopause": (6000.0, 16000.0),
    "t0": (180.0, 300.0),
    "gamma": (1.02, 1.67),
}
PRESETS = {
    "sgw_s10j30z12a05z25": {
        "wind": {"u": {"surface": 10.0, "jet": 30.0, "z_jet": 12000.0, "aloft": -5.0, "z_aloft": 25000.0},
                 "v": {"surface": 0.0, "jet": 0.0, "z_jet": 12000.0, "aloft": 0.0, "z_aloft": 25000.0}},
        "thermo": {"type": "two_layer", "t_surface": 280.0, "p_surface": 100000.0, "n_troposphere": 0.01,
                   "z_tropopause": 10000.0},
        "mountain": {"height_ref": 1500.0, "factors": [1.0]},
        "grid": {"dx": 200.0, "dz": 100.0, "z_sponge": 60000.0}},
    "g_t180": {
        "wind": {"u": {"surface": 25.0, "jet": 40.0, "z_jet": 10000.0, "aloft": -10.0, "z_aloft": 18000.0},
                 "v": {"surface": 0.0, "jet": 0.0, "z_jet": 10000.0, "aloft": 0.0, "z_aloft": 18000.0}},
        "thermo": {"type": "two_layer", "t_surface": 280.0, "p_surface": 100000.0, "n_troposphere": 0.01,
                   "z_tropopause": 10000.0},
        "mountain": {"height_ref": 2400.0, "factors": [1.0]},
        "grid": {"dx": 200.0, "dz": 100.0, "z_sponge": 60000.0}},
    "g_t180j20": {
        "wind": {"u": {"surface": 25.0, "jet": 40.0, "z_jet": 20000.0, "aloft": -10.0, "z_aloft": 28000.0},
                 "v": {"surface": 0.0, "jet": 0.0, "z_jet": 20000.0, "aloft": 0.0, "z_aloft": 28000.0}},
        "thermo": {"type": "two_layer", "t_surface": 280.0, "p_surface": 100000.0, "n_troposphere": 0.01,
                   "z_tropopause": 10000.0},
        "mountain": {"height_ref": 2400.0, "factors": [1.0]},
        "grid": {"dx": 200.0, "dz": 100.0, "z_sponge": 60000.0}},
}
DEFAULT_MOUNTAIN = {"height_ref": 300.0, "factors": (1.0, 1.5, 2.0, 3.0), "halfwidth": 10000.0,
                    "ridge_length": 20000.0, "crest_angle_deg": 90.0}
DEFAULT_GRID = {"dx": 400.0, "dz": 200.0, "z_sponge": 60000.0}
MOUNTAIN_RANGES = {"height_ref": (10.0, 4000.0), "halfwidth": (5000.0, 30000.0), "ridge_length": (0.0, 200000.0),
                   "crest_angle_deg": (0.0, 180.0)}
GRID_RANGES = {"dx": (100.0, 2000.0), "dz": (25.0, 500.0), "z_sponge": (20000.0, 85000.0)}
MAX_FACTORS = 8
NAME_PATTERN = re.compile(r"[a-z0-9_]+")
TOP_LEVEL_KEYS = ("name", "definition", "wind", "thermo", "mountain", "grid")
REQUIRED_KEYS = ("name", "definition", "wind", "thermo")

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



def gaussian_component(z, node):
    """One wind component: Gaussian around the jet node, relaxing to the surface value below and to the aloft value
    above; an optional top node adds a Gaussian step from the aloft to the top value above z_aloft."""
    z_jet = node["z_jet"]
    below = node["surface"] + (node["jet"] - node["surface"]) * np.exp(-0.5 * ((z - z_jet) / (z_jet / WIDTH_DIVISOR)) ** 2)
    width_above = (node["z_aloft"] - z_jet) / WIDTH_DIVISOR
    above = node["aloft"] + (node["jet"] - node["aloft"]) * np.exp(-0.5 * ((z - z_jet) / width_above) ** 2)
    if "top" in node:
        width_top = (node["z_top"] - node["z_aloft"]) / WIDTH_DIVISOR
        step = 1.0 - np.exp(-0.5 * (np.maximum(z - node["z_aloft"], 0.0) / width_top) ** 2)
        above = above + (node["top"] - node["aloft"]) * step
    return np.where(z <= z_jet, below, above)


def validate_wind_component(where, node):
    """Wind component node as floats in key order, with the optional top node; raises on bad keys, ranges or
    node order."""
    check_keys(where, node, WIND_KEYS + WIND_TOP_KEYS, WIND_KEYS)
    given_top = [key for key in WIND_TOP_KEYS if key in node]
    if len(given_top) == 1:
        raise ValueError(f"{where}: top and z_top must be given together")
    out = {key: as_number(f"{where}.{key}", node[key]) for key in (*WIND_KEYS, *given_top)}
    for key in WIND_SPEED_KEYS:
        if key in out:
            check_range(f"{where}.{key}", out[key], WIND_SPEED_LIMITS)
    check_range(f"{where}.z_jet", out["z_jet"], Z_JET_LIMITS)
    check_range(f"{where}.z_aloft", out["z_aloft"], (out["z_jet"] + MIN_NODE_SPACING, Z_NODE_MAX))
    if given_top:
        check_range(f"{where}.z_top", out["z_top"], (out["z_aloft"] + MIN_NODE_SPACING, Z_NODE_MAX))
    return out


def validate_wind(wind):
    """Wind section with both components validated and a realised surface speed of at least MIN_SURFACE_SPEED."""
    check_keys("wind", wind, WIND_COMPONENTS, WIND_COMPONENTS)
    out = {name: validate_wind_component(f"wind.{name}", wind[name]) for name in WIND_COMPONENTS}
    speed0 = np.hypot(*(gaussian_component(np.zeros(1), out[name])[0] for name in WIND_COMPONENTS))
    if speed0 < MIN_SURFACE_SPEED:
        raise ValueError(f"wind speed at z = 0 is {speed0:.3f} m/s, below the minimum {MIN_SURFACE_SPEED:g} m/s")
    return out


def validate_thermo(thermo):
    """Thermo section as floats in the key order of its type; raises on unknown type, keys or ranges."""
    if not isinstance(thermo, dict) or thermo.get("type") not in THERMO_KEYS:
        raise ValueError(f"thermo.type must be one of {sorted(THERMO_KEYS)}, got "
                         f"{thermo.get('type') if isinstance(thermo, dict) else thermo!r}")
    kind = thermo["type"]
    check_keys("thermo", thermo, ("type", *THERMO_KEYS[kind], *THERMO_OPTIONAL_KEYS[kind]), ("type", *THERMO_KEYS[kind]))
    out = {"type": kind}
    for key in (*THERMO_KEYS[kind], *(key for key in THERMO_OPTIONAL_KEYS[kind] if key in thermo)):
        out[key] = as_number(f"thermo.{key}", thermo[key])
        check_range(f"thermo.{key}", out[key], THERMO_RANGES[key])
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
    """Complete, normalised parameter set (name, definition, wind, thermo, mountain, grid) of a parsed parameter file."""
    check_keys("parameter file", raw, TOP_LEVEL_KEYS, REQUIRED_KEYS)
    name = raw["name"]
    if not isinstance(name, str) or not NAME_PATTERN.fullmatch(name):
        raise ValueError(f"name must be lower-case letters, digits and underscores, got {name!r}")
    if raw["definition"] != DEFINITION:
        raise ValueError(f"definition must be {DEFINITION!r}, got {raw['definition']!r}")
    return {"name": name, "definition": DEFINITION, "wind": validate_wind(raw["wind"]),
            "thermo": validate_thermo(raw["thermo"]),
            "mountain": validate_optional("mountain", raw.get("mountain", {}), DEFAULT_MOUNTAIN, MOUNTAIN_RANGES),
            "grid": validate_optional("grid", raw.get("grid", {}), DEFAULT_GRID, GRID_RANGES)}


def load_parameters(path):
    """Read and validate a JSON parameter file."""
    return validate_parameters(json.loads(Path(path).read_text()))


def preset_parameters(name):
    """Validated parameter set of a named preset."""
    return validate_parameters({"name": name, "definition": DEFINITION, **PRESETS[name]})


def parameters_json(params):
    """JSON text of a parameter set, as written to the parameter file and the netCDF attribute."""
    return json.dumps(params, indent=2)


def flow_axes(forcing_from_deg):
    """Unit vectors (east, north) along the forcing wind and 90 degrees to its left."""
    phi = np.radians(forcing_from_deg)
    along = (-np.sin(phi), -np.cos(phi))
    return along, (-along[1], along[0])


def forcing_direction(u0, v0):
    """Meteorological direction (degrees) the wind (u0, v0) at the ground blows from."""
    return float((270.0 - np.degrees(np.arctan2(v0, u0))) % 360.0)


def wind(z, wind_params):
    """u, v and their components along and across (to the left of) the wind at z = 0."""
    u, v = (gaussian_component(z, wind_params[name]) for name in WIND_COMPONENTS)
    forcing_from = forcing_direction(u[0], v[0])
    e_f, e_l = flow_axes(forcing_from)
    return {"u": u, "v": v, "forcing_from_deg": forcing_from, "along": u * e_f[0] + v * e_f[1],
            "cross": u * e_l[0] + v * e_l[1]}


def heat_capacity(thermo):
    """cp of the thermo section: the standard value, or gamma / (gamma - 1) RD when it names an isentropic exponent."""
    return thermo["gamma"] / (thermo["gamma"] - 1.0) * RD if "gamma" in thermo else CP


def layered_state(z, t_surface, p_surface, s_lower, z_split, cp=CP):
    """Theta, exner and N^2 of a state with theta ~ exp(s z) up to z_split and isothermal above, closed form."""
    pi_s = (p_surface / P0) ** (RD / cp)
    th_s = t_surface / pi_s
    lower = np.minimum(z, z_split)
    th = th_s * np.exp(s_lower * lower)
    pi = pi_s - G / (cp * th_s * s_lower) * (1.0 - np.exp(-s_lower * lower))
    t_split = th_s * np.exp(s_lower * z_split) * (pi_s - G / (cp * th_s * s_lower) * (1.0 - np.exp(-s_lower * z_split)))
    s_upper = G / (cp * t_split)
    above = np.maximum(z - z_split, 0.0)
    return th * np.exp(s_upper * above), pi * np.exp(-s_upper * above), G * np.where(z <= z_split, s_lower, s_upper)


def thermodynamics(z, thermo):
    """Temperature, p, theta, rho, exner and N^2 of the thermo section (two_layer or bacmeister_schoeberl; the latter
    with the gas of the optional gamma)."""
    cp = heat_capacity(thermo)
    if thermo["type"] == "two_layer":
        th, exner, n2 = layered_state(z, thermo["t_surface"], thermo["p_surface"],
                                      thermo["n_troposphere"] ** 2 / G, thermo["z_tropopause"])
    else:
        th, exner, n2 = layered_state(z, thermo["t0"], thermo["p_surface"], G / (cp * thermo["t0"]), z[-1], cp)
    p = P0 * exner ** (1.0 / (RD / cp))
    t = th * exner
    return {"t": t, "p": p, "th": th, "rho": density_of(p, t), "exner": exner, "n2": n2}


def build_column(z, params):
    """Wind and thermodynamics of a parameter set on the levels z."""
    return {**wind(z, params["wind"]), **thermodynamics(z, params["thermo"])}


def closed_form_critical_level(wind_params):
    """Critical level of a zonal reversal (v identically zero, u > 0 at the ground) from the closed form, else None;
    with a top node only when it lies below z_aloft."""
    node = wind_params["u"]
    if any(wind_params["v"].get(key, 0.0) != 0.0 for key in WIND_SPEED_KEYS):
        return None
    if not (node["surface"] > 0.0 and node["jet"] > 0.0 > node["aloft"]):
        return None
    width = (node["z_aloft"] - node["z_jet"]) / WIDTH_DIVISOR
    level = float(node["z_jet"] + width * np.sqrt(2.0 * np.log((node["jet"] - node["aloft"]) / -node["aloft"])))
    return None if "top" in node and level > node["z_aloft"] else level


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
    ri, shear = gradient_richardson(z, along, cross, column["n2"], SHEAR2_MIN)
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
            "tilt": pmap_tilt(mountain["crest_angle_deg"], column["forcing_from_deg"])}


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
    mountain, grid, thermo = params["mountain"], params["grid"], params["thermo"]
    speed, direction = speed_and_direction(column["u"], column["v"])
    direction = np.round(direction, 6) % 360.0
    k_jet, k_top = int(np.argmax(speed)), len(z) - 1
    critical = diag["critical"]
    crit_text = ("none (the wind along the forcing never falls to 1e-3 m/s)" if critical is None else
                 f"{critical['z'] / 1e3:.3f} km ({'wind reverses' if critical['reverses'] else 'no reversal'})")
    closed = closed_form_critical_level(params["wind"])
    closed_text = "n/a (v not identically zero or no reversal of u)" if closed is None else f"{closed / 1e3:.3f} km"
    lam_text = ", ".join(f"{h:g}: {diag['lambda_z'][level_index(z, h * 1e3)] / 1e3:.2f}" for h in LAMBDA_Z_HEIGHTS_KM)
    t_sponge = column["t"][:min(int(np.rint(grid["z_sponge"] / DZ)), k_top) + 1]
    k_tmin, k_tmax = int(np.argmin(t_sponge)), int(np.argmax(t_sponge))
    widths = "; ".join(f"{name}: below {node['z_jet'] / WIDTH_DIVISOR:g} m, above "
                       f"{(node['z_aloft'] - node['z_jet']) / WIDTH_DIVISOR:g} m"
                       + (f", top node (z_top - z_aloft) / 3 = {(node['z_top'] - node['z_aloft']) / WIDTH_DIVISOR:g} m"
                          if "top" in node else "")
                       for name, node in params["wind"].items())
    n_values = np.unique(np.round(diag["n"], 12))
    return [
        f"ideal_{params['name']}: {out_nc}",
        "parameters: " + json.dumps(params),
        f"forcing (z = 0): U0 {diag['u0']:.2f} m/s from {column['forcing_from_deg']:.1f} deg, "
        f"N0 {diag['n0']:.5e} s^-1, rho0 {diag['rho0']:.4f} kg m^-3",
        f"  N0 a / U0 = {diag['nondim_width']:.3f} (halfwidth a {mountain['halfwidth']:g} m); ridge length "
        f"{mountain['ridge_length']:g} m; PMAP tilt for a crest at {mountain['crest_angle_deg']:g} deg to the "
        f"forcing: {diag['tilt']:g} deg",
        f"Gaussian widths (z_jet / 3 and (z_aloft - z_jet) / 3) per component, {widths}",
        f"jet: max |U| {speed[k_jet]:.2f} m/s from {direction[k_jet]:.1f} deg at {z[k_jet] / 1e3:.2f} km",
        f"top (z = {z[k_top] / 1e3:g} km): |U| {speed[k_top]:.2f} m/s from {direction[k_top]:.1f} deg",
        f"thermo {thermo['type']}: T at 10 km {column['t'][level_index(z, 1e4)]:.4f} K, p at 10 km "
        f"{column['p'][level_index(z, 1e4)] / 100:.4f} hPa, N^2 piecewise constant with N = "
        + ", ".join(f"{n:.6f}" for n in n_values) + " s^-1",
        f"critical level of the main wave: numeric {crit_text}; closed form {closed_text}",
        f"min Ri {diag['ri'][diag['k_min_ri']]:.6f} at {z[diag['k_min_ri']] / 1e3:.2f} km; "
        f"max shear {diag['shear'][diag['k_max_shear']] * 1e3:.4f} m/s per km at {z[diag['k_max_shear']] / 1e3:.2f} km",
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
            if row == 0:
                ax.xaxis.set_label_position("top")
                ax.xaxis.tick_top()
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
    column = build_column(z, params)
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
