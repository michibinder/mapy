#!/usr/bin/env python
"""Six-panel comparison of the sam_180616 BC INPUT SETS against the CORAL measurement.

Compares the ambient state the big brothers are actually fed -- before any simulation is
run -- so the effect of an input change can be judged without spending node-hours.

Sets (edit SETS below):
  * block-MAX orography + wind blend .................. the 2026-08-06 production set
  * block-MEAN orography + wind blend ................. the 2026-08-09 rebuild
  * block-MEAN orography + wind blend + sharp stratopause  BG3D_STRATOPAUSE_DT_K = 8 K

Panels:
  a  night-mean background T(z) at CORAL: the measurement, the raw ERA5 and JAWARA sources,
     and every input set.  All profiles carry the SAME 20 km Butterworth low-pass as the
     CORAL background (T - T'), so resolved waves cannot masquerade as ambient structure.
  b  dT(z) of each input set relative to the FIRST set -- isolates what a change actually
     did.  The stratopause Gaussian must appear here as a clean bell curve peaking at its
     nominal amplitude; the orography change must be invisible above ~30 km.
  c  N^2(z) = (g/T)(dT/dz + g/cp) from the same profiles, with the dry-adiabatic floor
     (g/T)(g/cp) marked.  An isothermal layer pins N^2 to that floor -- which is exactly
     what JAWARA does between 50 and 70 km, and what CORAL does not.
  d  THE PAYOFF PANEL -- the WKB parameter delta = |dm/dz| / m^2 for a stationary mountain
     wave, m = N/|u|.  Partial reflection needs delta approaching 1; a background with a
     genuine stratopause has a delta peak just above the temperature maximum, and that peak
     is the mechanism that traps energy underneath and holds the 55-60 km amplitude up.
     **Every curve here uses the SAME wind profile** (that of the first set), so the panel
     isolates the STABILITY contribution and nothing else -- CORAL supplies no wind, and
     using different winds per curve would confound the comparison it exists to make.
  e  lambda_z = 2 pi u / N per background, with the measured CORAL lambda_z overlaid
     (sliding vertical FFT of the time-mean T', marker area ~ modal amplitude).
  f  orography cross-section through the CORAL latitude for each GRID_FILE -- the source
     change that goes with the mean-boxing rebuild, on the same figure as its consequences.

Run on JUPITER (site-aware paths also resolve on Levante):
    module load Stages/2026 GCC Python/3.13.5 netCDF
    cd .../mapy/src && .../venvs/post-venv/bin/python input_sets_vs_coral.py [t2|t15|t60]

Sets whose input_*.nc do not exist yet are skipped with a note, so this can be run while a
generation job is still in flight.
"""

import datetime as dt
import sys
from pathlib import Path

import numpy as np
import xarray as xr

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import mw_propagation as mw
from lidar_obs_sims_curtains import (
    LABEL_BOX_CIRCLE, LABEL_BOX_ROUND, OBS_RES, OUTDIR, VERT_CUTOFF_KM, WORK,
    XLBL, XPP, YPP, find_obs, load_input_lidar, load_obs, vertical_primes,
)
# the sliding Hann-windowed FFT that background_vs_coral.py's panel d already uses for the
# measured lambda_z -- reused rather than reimplemented so both figures report the same
# numbers for the same measurement
from background_vs_coral import dominant_lz

HERE = Path(__file__).resolve().parent
plt.style.use(HERE / "latex_default.mplstyle")

NESTS = WORK / "data/nests"
TOPOS = WORK / "mapy/data/pmap-topos"

# ---------------------------------------------------------------------------------------
# the sets to compare; the FIRST one is the reference for panel b and supplies the wind
# used by every curve in panel d
# ---------------------------------------------------------------------------------------
SETS = [
    {
        "label": "block-MAX orog + wblend",
        "short": "max",
        "dir": NESTS / "sam_180616_era5_input_z120_beta_moist_wblend_21utc",
        "topo": TOPOS / "sam_4000m_1100x900_fullorog.nc",
        "blend": (40e3, 60e3),
        "color": "#7B3FA0",
        "ls": "-",
    },
    {
        "label": "block-MEAN orog + wblend",
        "short": "mean",
        "dir": NESTS / "sam_180616_era5_input_z120_meanorog_wblend_21utc",
        "topo": TOPOS / "sam_4000m_1100x900_meanorog.nc",
        "blend": (40e3, 60e3),
        "color": "#0072B2",
        "ls": "-",
    },
    {
        "label": r"block-MEAN orog + blend (30,50) + sharp stratopause ($+8$ K, $\sigma$ 6 km)",
        "short": "mean+b3050+sharp",
        "dir": NESTS / "sam_180616_era5_input_z120_meanorog_b3050_sharp8s6_21utc",
        "topo": TOPOS / "sam_4000m_1100x900_meanorog.nc",
        "blend": (30e3, 50e3),
        "strat": (8.0, 60e3, 6e3),           # (A, z0, sigma) of the stratopause Gaussian
        "color": "#D55E00",
        "ls": "-",
        # Until those files exist, PREDICT the set from an already-built one (see
        # predicted_set): dashed, and labelled as a prediction in the legend.
        "predict": {"from": "mean", "base_blend": (40e3, 60e3), "blend": (30e3, 50e3),
                    "strat": (8.0, 60e3, 6e3)},
    },
]

ERA5_FILE = WORK / "data/era5-data/sam3d_180616-ml-int.nc"
JAWARA_FILE = WORK / "mapy/data/jawara/jawara_sam_180616.nc"
CORAL_LATLON = (-53.7868, -67.7511)          # Rio Grande
OBS_STAMP = "20180616-2101"
NIGHT = (dt.datetime(2018, 6, 16, 21, 0), dt.datetime(2018, 6, 17, 9, 0))

G = 9.80665
CP = 1004.7
ZLIM_KM = (20.0, 100.0)
OBS_PROF_ZMAX_M = 85.0e3                      # CORAL profiles are photon-noise above this
BLEND_KM = (40.0, 60.0)                       # BLEND_M   (mass fields)
BLEND_KM_WIND = (30.0, 50.0)                  # BLEND_M_WIND
C_CORAL, C_ERA5, C_JAW = "#E31A1C", "#8A8A8A", "#111111"
SRC_KW = {"lw": 1.0, "zorder": 2}          # raw sources: grey, dashed -> read as
ERA5_LS, JAW_LS = (0, (5, 2)), (0, (1, 1.6))  # a different CLASS from the sets
DELTA_UMIN = 5.0                              # m/s floor on |u| in m = N/|u| (panel d)
DELTA_SMOOTH_KM = 5.0                         # vertical smoothing before d/dz in panel d
MIN_COVER_H = 8.0                             # a set must span this much of the night to be
                                              # averaged from disk; a generation job still in
                                              # flight would otherwise contribute a few hours
                                              # of tide phase masquerading as a night mean
FIGSIZE = (17.5, 9.6)
DPI = 150


# ---------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------
def background(temp_z, dz_m):
    """The >20 km-lambda_z part of a single profile: T - T', same filter as the CORAL bg."""
    tp = vertical_primes(temp_z[None, :], dz_m)[0]
    return temp_z - tp


def brunt2(t_bg, z):
    """N^2 = (g/T)(dT/dz + g/cp) on a uniform z grid [m]."""
    return mw.buoyancy_frequency_sq(t_bg, z, G, CP)


def wkb_delta(n2, u, z):
    """delta = |dm/dz| / m^2 with m = N/|u| -- WKB validity / partial-reflection parameter.

    delta << 1 is smooth WKB propagation; delta -> 1 is where the background varies on the
    wave's own vertical scale and reflects part of it.
    """
    m = np.sqrt(np.maximum(n2, 1e-12)) / np.maximum(np.abs(u), DELTA_UMIN)
    return np.abs(np.gradient(m, z)) / np.maximum(m**2, 1e-30)


def smooth_z(f, z, win_km=3.0):
    """Running mean over win_km -- keeps d/dz of a measured profile from being noise."""
    n = max(1, int(round(win_km * 1000.0 / (z[1] - z[0]))))
    if n % 2 == 0:
        n += 1
    pad = np.pad(f, n // 2, mode="edge")
    return np.convolve(pad, np.ones(n) / n, mode="valid")


def night_mean(times, z, field, zmax=None):
    """Mean over the CORAL night of a (time, z) field, NaN-aware."""
    sel = np.array([NIGHT[0] <= t <= NIGHT[1] for t in times])
    if not sel.any():
        sel = np.ones(len(times), bool)
    prof = np.nanmean(np.asarray(field)[sel], axis=0)
    if zmax is not None:
        prof = np.where(z <= zmax, prof, np.nan)
    return prof


def tf_ramp(zeta):
    """build_background_3d's 5th-order ERA5 -> JAWARA transition weight."""
    zeta = np.clip(zeta, 0.0, 1.0)
    return zeta**3 * (10.0 - 15.0 * zeta + 6.0 * zeta**2)


def predicted_set(spec, built, zw, e_i, j_i):
    """Temperature a not-yet-generated set will have, as a DIFFERENCE from a built one.

        T_pred = T_built + [blend_raw(new) - blend_raw(base)] + Gaussian

    Predicting the difference rather than the whole profile is what makes this usable: the
    horizontal interpolation onto the model grid and balance_adjust_theta's hydrostatic /
    thermal-wind correction both act on the built profile too, so to first order they cancel
    and only the parts that genuinely changed survive.  It is still a PREDICTION -- the
    balance correction is not exactly linear in T -- so the curve is drawn dashed and the
    residual of this same construction against an already-built set is printed for scale.

    Above blend[1] the new profile is pure JAWARA + Gaussian, so up there the only
    approximation left is the balance correction itself.
    """
    A, z0, sg = spec["strat"]
    d_blend = ((1 - tf_ramp((zw - spec["blend"][0]) / (spec["blend"][1] - spec["blend"][0]))) * e_i
               + tf_ramp((zw - spec["blend"][0]) / (spec["blend"][1] - spec["blend"][0])) * j_i) \
        - ((1 - tf_ramp((zw - spec["base_blend"][0]) / (spec["base_blend"][1] - spec["base_blend"][0]))) * e_i
           + tf_ramp((zw - spec["base_blend"][0]) / (spec["base_blend"][1] - spec["base_blend"][0])) * j_i)
    gauss = A * np.exp(-(((zw - z0) / sg) ** 2))
    # CRITICAL: `built["t_bg"]` has been through the 20 km Butterworth low-pass, so the
    # increment must be too.  Adding a raw increment to a filtered profile mixes two
    # different quantities and inflates every sharp feature -- at 45 km, where ERA5 and
    # JAWARA disagree by 17 K, that alone exaggerated the blend step by roughly a factor 2.
    incr = np.interp(built["z"], zw, d_blend + gauss)
    return background(incr + 250.0, built["z"][1] - built["z"][0]) - 250.0


def load_source_column(path, lat, lon):
    """Night-mean T and u of a raw ERA5/JAWARA file at the CORAL column."""
    ds = xr.open_dataset(path)
    col = ds.sel(latitude=lat, longitude=lon % 360 if float(ds.longitude.max()) > 180 else lon,
                 method="nearest")
    z = np.asarray(col["level"].values, float)
    tsel = np.array([NIGHT[0] <= np.datetime64(t).astype("datetime64[s]").astype(dt.datetime)
                     <= NIGHT[1] for t in col["time"].values])
    if not tsel.any():
        tsel = np.ones(col.sizes["time"], bool)
    t = np.asarray(col["t"].values, float)[tsel].mean(axis=0)
    u = np.asarray(col["u"].values, float)[tsel].mean(axis=0)
    ds.close()
    return z, t, u


def coral_lambda_z(times, z, temp, cutoff_km):
    """Measured dominant lambda_z vs altitude, via background_vs_coral's dominant_lz().

    The T' filter cutoff is the variable: at 20 km it is the standard high-pass, at 30 km it
    is loose enough to keep a wave whose lambda_z approaches the cutoff -- where the two
    disagree, the 20 km filter is clipping the real wave.
    """
    from filter import butterworth_filter
    from lidar_obs_sims_curtains import BW_ORDER
    dz_km = float(np.median(np.diff(z))) / 1000.0
    # NaN-safe: fill, filter, then re-mask, so the photon-noise ceiling above ~85 km cannot
    # ring back down into the band of interest as a filter edge effect
    ok = np.isfinite(temp)
    filled = np.where(ok, temp, np.nan)
    filled = np.where(np.isfinite(filled), filled, np.nanmean(temp))
    tp, _ = butterworth_filter(filled, cutoff=1.0 / cutoff_km, fs=1.0 / dz_km,
                               order=BW_ORDER, mode="both")
    tp = np.where(ok, tp, np.nan)
    tp_bar = np.nanmean(tp, axis=0)
    got = dominant_lz(tp_bar, z)
    if not got:
        return np.array([]), np.array([]), np.array([])
    zc, lz, amp = map(np.array, zip(*got))
    return zc, lz, amp


# ---------------------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------------------
def main(argv):
    want = OBS_RES[next((a for a in argv if a in OBS_RES), "t15")]

    # ---- CORAL ------------------------------------------------------------------------
    obs_path, obs_res = find_obs(OBS_STAMP, want)
    o_times, o_z, o_temp = load_obs(obs_path)
    print(f"CORAL {obs_res}: {o_times[0]:%d %H:%M} - {o_times[-1]:%d %H:%M} UTC")
    o_prof = night_mean(o_times, o_z, o_temp, zmax=OBS_PROF_ZMAX_M)  # obs cover the full night
    ok = np.isfinite(o_prof)
    o_bg = np.full_like(o_prof, np.nan)
    o_bg[ok] = background(o_prof[ok], o_z[1] - o_z[0])
    o_n2 = np.full_like(o_prof, np.nan)
    o_n2[ok] = brunt2(smooth_z(o_bg[ok], o_z[ok]), o_z[ok])

    # ---- input sets -------------------------------------------------------------------
    # Load first, average second: the sets must be compared over a COMMON time window.
    # A set whose generation job is still running has fewer files than a finished one, and
    # averaging each over its own window would show the difference between two nights'
    # fractions as if it were the difference between two input configurations.
    raw, pending = [], []
    for s in SETS:
        if not sorted(Path(s["dir"]).glob("input_*.nc")):
            if s.get("predict"):
                print(f"[i] '{s['label']}': not generated yet -> PREDICTED from "
                      f"'{s['predict']['from']}'")
                pending.append(dict(s))
            else:
                print(f"[i] SKIP '{s['label']}': no input_*.nc in {s['dir']}")
            continue
        i_times, i_z, i_f = load_input_lidar(str(s["dir"]))
        if not len(i_times):
            print(f"[i] SKIP '{s['label']}': empty")
            continue
        cover_h = (i_times[-1] - i_times[0]).total_seconds() / 3600.0
        if cover_h < MIN_COVER_H:
            if s.get("predict"):
                print(f"[i] '{s['label']}': only {cover_h:.0f} h on disk "
                      f"(< {MIN_COVER_H:.0f} h) -> PREDICTED from '{s['predict']['from']}' "
                      f"instead of averaging a partial night")
                pending.append(dict(s))
            else:
                print(f"[i] SKIP '{s['label']}': only {cover_h:.0f} h on disk")
            continue
        raw.append((dict(s), i_times, i_z, i_f))
    if not raw:
        raise SystemExit("no input set has any input_*.nc yet -- nothing to compare")

    win = (max(NIGHT[0], max(t[0] for _, t, _, _ in raw)),
           min(NIGHT[1], min(t[-1] for _, t, _, _ in raw)))
    print(f"[i] common averaging window across {len(raw)} set(s): "
          f"{win[0]:%d %H:%M} - {win[1]:%d %H:%M} UTC")

    # raw sources, on the builder's own working grid, for the blend reconstruction
    e_z, e_t, e_u = load_source_column(ERA5_FILE, *CORAL_LATLON)
    j_z, j_t, j_u = load_source_column(JAWARA_FILE, *CORAL_LATLON)
    e_bg, j_bg = background(e_t, e_z[1] - e_z[0]), background(j_t, j_z[1] - j_z[0])
    zw = np.arange(0.0, 128001.0, 100.0)

    def _to_work(z, t):
        v = np.interp(zw, z, t, left=np.nan, right=np.nan)
        good = np.isfinite(v)
        return np.where(good, v, v[good][-1])          # clamp above the source top

    e_i, j_i = _to_work(e_z, e_t), _to_work(j_z, j_t)

    live = []
    for s, i_times, i_z, i_f in raw:
        sel = np.array([win[0] <= t <= win[1] for t in i_times])
        s["z"] = i_z
        s["t_bg"] = background(np.nanmean(np.asarray(i_f["temp"])[sel], axis=0), i_z[1] - i_z[0])
        s["u"] = np.nanmean(np.asarray(i_f["u"])[sel], axis=0)
        s["n2"] = brunt2(s["t_bg"], i_z)
        live.append(s)
        print(f"    {s['label']}: {len(i_times)} files on disk, {sel.sum()} in window")

    # ---- predicted sets ---------------------------------------------------------------
    by_short = {s["short"]: s for s in live}
    for s in pending:
        base = by_short.get(s["predict"]["from"])
        if base is None:
            print(f"[i] SKIP prediction '{s['label']}': base set "
                  f"'{s['predict']['from']}' is not available")
            continue
        s["z"] = base["z"]
        s["t_bg"] = base["t_bg"] + predicted_set(s["predict"], base, zw, e_i, j_i)
        s["u"] = base["u"]                       # winds already used (30,50) in both sets
        s["n2"] = brunt2(s["t_bg"], s["z"])
        s["ls"] = "--"
        s["label"] += "  [predicted]"
        s["short"] += "*"
        live.append(s)

        # honesty check: rebuild the BASE set the same way from raw sources and report how
        # far that lands from the file actually on disk -- the scale of the prediction error
        w0 = tf_ramp((zw - 40e3) / 20e3)
        recon = np.interp(base["z"], zw, (1 - w0) * e_i + w0 * j_i)
        recon = background(recon, base["z"][1] - base["z"][0])
        m = (base["z"] >= 45e3) & (base["z"] <= 75e3)
        print(f"[i] prediction check: reconstructing '{base['short']}' from raw ERA5/JAWARA "
              f"differs from the built file by {np.sqrt(np.mean((recon-base['t_bg'])[m]**2)):.2f} K "
              f"RMS / {np.max(np.abs((recon-base['t_bg'])[m])):.2f} K max over 45-75 km "
              f"(balance + horizontal interpolation). The DIFFERENCE-based prediction "
              f"cancels most of this.")
    ref = live[0]


    # ---- figure -----------------------------------------------------------------------
    fig, ax = plt.subplots(2, 3, figsize=FIGSIZE, dpi=DPI)
    blend_bands = sorted({tuple(s.get("blend", (40e3, 60e3))) for s in live})
    strat_specs = sorted({tuple(s["strat"]) for s in live if s.get("strat")})
    for a in ax.ravel()[:5]:
        a.set_ylim(*ZLIM_KM)
        a.set_ylabel("altitude / km")
        a.grid(alpha=0.25, ls=":")
        for k, (b0, b1) in enumerate(blend_bands):
            users = [t for t in live if tuple(t.get("blend", (40e3, 60e3))) == (b0, b1)]
            edge = users[0]["color"] if len(users) == 1 else "0.62"
            a.axhspan(b0 / 1e3, b1 / 1e3, color="0.86", alpha=0.65 if len(blend_bands) > 1 else 1.0,
                      zorder=0, lw=0)
            for bb in (b0, b1):
                a.axhline(bb / 1e3, color=edge, lw=0.7, ls=(0, (4, 3)), alpha=0.75, zorder=1)
        for amp, z0, sg in strat_specs:
            a.axhline(z0 / 1e3, color="0.30", lw=0.8, ls=(0, (6, 2, 1, 2)), alpha=0.8, zorder=1)

    # a -- background temperature
    a = ax[0, 0]
    a.plot(o_bg, o_z / 1e3, color=C_CORAL, lw=1.6, label="CORAL background", zorder=6)
    a.plot(e_bg, e_z / 1e3, color=C_ERA5, ls=ERA5_LS, label="ERA5 (source)", **SRC_KW)
    a.plot(j_bg, j_z / 1e3, color=C_JAW, ls=JAW_LS, label="JAWARA (source)", **SRC_KW)
    for s in live:
        a.plot(s["t_bg"], s["z"] / 1e3, color=s["color"], ls=s["ls"], lw=1.3, label=s["label"])
    # blend TOP marker on each set's own curve: above it that set is pure JAWARA + correction
    for t in live:
        btop = tuple(t.get("blend", (40e3, 60e3)))[1]
        a.plot(np.interp(btop, t["z"], t["t_bg"]), btop / 1e3, marker="o", ms=4.5,
               mfc="white", mec=t["color"], mew=1.3, zorder=7, clip_on=False)
    a.set_xlabel("temperature / K")
    a.set_xlim(180, 290)
    a.text(0.03, 0.02, f"model curves averaged {win[0]:%d %H:%M}-{win[1]:%d %H:%M} UTC "
                       f"(common window); CORAL over the full night",
           transform=a.transAxes, fontsize=5.5, color="0.35", va="bottom")
    from matplotlib.lines import Line2D
    h, l = a.get_legend_handles_labels()
    h.append(Line2D([], [], marker="o", ms=4.5, mfc="white", mec="0.3", mew=1.3, ls="none"))
    l.append("blend top (pure JAWARA above)")
    a.legend(h, l, fontsize=6.0, loc="upper right", framealpha=0.9)
    for b0, b1 in blend_bands:
        users = [t for t in live if tuple(t.get("blend", (40e3, 60e3))) == (b0, b1)]
        a.text(0.30, (b0 + b1) / 2e3,
               f"ERA5 $\\to$ JAWARA blend {b0/1e3:.0f}-{b1/1e3:.0f} km\n"
               + ", ".join(t["short"] for t in users),
               transform=a.get_yaxis_transform(), ha="center", va="center", fontsize=5.5,
               color=users[0]["color"] if len(users) == 1 else "0.40")
    for amp, z0, sg in strat_specs:
        a.text(0.985, z0 / 1e3 + 1.2,
               f"Gaussian $+{amp:.0f}$ K @ {z0/1e3:.0f} km, $\\sigma$ {sg/1e3:.0f} km "
               "(tails reach well beyond $\\sigma$)",
               transform=a.get_yaxis_transform(), ha="right", va="bottom",
               fontsize=5.5, color="0.25")

    # b -- difference against the reference set
    a = ax[0, 1]
    a.axvline(0.0, color="0.6", lw=0.8)
    for s in live[1:]:
        d = s["t_bg"] - np.interp(s["z"], ref["z"], ref["t_bg"])
        a.plot(d, s["z"] / 1e3, color=s["color"], ls=s["ls"], lw=1.3,
               label=f"{s['short']} $-$ {ref['short']}")
    a.set_xlabel(rf"$\Delta T$ vs '{ref['short']}' / K")
    if len(live) > 1:
        a.legend(fontsize=7, loc="upper right")
    else:
        a.text(0.5, 0.5, "only one set available", transform=a.transAxes,
               ha="center", va="center", color="0.5", fontsize=8)

    # c -- N^2
    a = ax[0, 2]
    a.plot(o_n2 * 1e4, o_z / 1e3, color=C_CORAL, lw=1.6, label="CORAL background", zorder=6)
    for s in live:
        a.plot(s["n2"] * 1e4, s["z"] / 1e3, color=s["color"], ls=s["ls"], lw=1.3, label=s["short"])
    z_ad = np.linspace(*ZLIM_KM, 50)
    t_ad = np.interp(z_ad * 1e3, ref["z"], ref["t_bg"])
    a.plot((G / t_ad) * (G / CP) * 1e4, z_ad, color="0.35", lw=0.9, ls=":",
           label=r"dry-adiabatic floor $(g/T)(g/c_p)$")
    a.set_xlabel(r"$N^2$ / $10^{-4}$ s$^{-2}$")
    a.set_xlim(0, 8)
    a.legend(fontsize=6.5, loc="upper right")

    # d -- WKB parameter, common wind.  N^2 is smoothed over DELTA_SMOOTH_KM before the
    # d/dz: delta is a second derivative of T, so without it the panel shows the
    # differentiation noise of the measurement rather than the structure being compared.
    a = ax[1, 0]
    u_ref = smooth_z(ref["u"], ref["z"], DELTA_SMOOTH_KM)
    o_ok = np.isfinite(o_n2)
    a.plot(wkb_delta(smooth_z(o_n2[o_ok], o_z[o_ok], DELTA_SMOOTH_KM),
                     np.interp(o_z[o_ok], ref["z"], u_ref), o_z[o_ok]),
           o_z[o_ok] / 1e3, color=C_CORAL, lw=1.6, label="CORAL background", zorder=6)
    for s in live:
        n2i = np.interp(ref["z"], s["z"], s["n2"])
        a.plot(wkb_delta(smooth_z(n2i, ref["z"], DELTA_SMOOTH_KM), u_ref, ref["z"]),
               ref["z"] / 1e3, color=s["color"], ls=s["ls"], lw=1.3, label=s["short"])
    a.set_xlabel(rf"$\delta = |\mathrm{{d}}m/\mathrm{{d}}z| / m^2$  "
                 rf"(common $\bar u$, {DELTA_SMOOTH_KM:.0f} km smoothing)")
    a.set_xlim(0, 0.5)
    a.legend(fontsize=6.5, loc="upper right")

    # e -- lambda_z
    a = ax[1, 1]
    for s in live:
        lam = 2 * np.pi * np.abs(s["u"]) / np.sqrt(np.maximum(s["n2"], 1e-12)) / 1e3
        a.plot(lam, s["z"] / 1e3, color=s["color"], ls=s["ls"], lw=1.3, label=rf"{s['short']}: $2\pi\bar u/N$")
    for cut, fill, lab in ((VERT_CUTOFF_KM, True, "20 km filter"), (30.0, False, "30 km filter")):
        mz, ml, ma = coral_lambda_z(o_times, o_z, o_temp, cut)
        a.scatter(ml, mz, s=np.clip(ma, 0.5, 30) * 6, facecolor=C_CORAL if fill else "none",
                  edgecolor=C_CORAL, lw=0.9, zorder=6, label=f"CORAL ({lab})")
    a.axvline(VERT_CUTOFF_KM, color="0.5", lw=0.8, ls=":")
    a.set_xlabel(r"$\lambda_z$ / km")
    a.set_xlim(0, 30)
    a.legend(fontsize=6.5, loc="upper right")

    # f -- orography cross-section
    a = ax[1, 2]
    seen = {}
    for s in live:
        key = str(s["topo"])
        if key in seen or not Path(s["topo"]).exists():
            continue
        seen[key] = True
        ds = xr.open_dataset(s["topo"])
        vn = next((v for v in ("orog", "topo", "z", "height") if v in ds), None)
        og = np.asarray(ds[vn].values, float)
        xk = np.asarray(ds["x"].values, float) if "x" in ds else np.arange(og.shape[0], dtype=float)
        # orog is (x, y): take the row along x at the CORAL latitude (domain centre)
        row = og[:, og.shape[1] // 2] if og.ndim == 2 else og
        if len(xk) != len(row):
            xk = np.arange(len(row), dtype=float)
        ds.close()
        a.plot(xk, row, color=s["color"], lw=0.9,
               label=f"{Path(s['topo']).stem}\nmax {np.nanmax(og):.0f} m")
    a.set_xlabel("x / km  (row through the CORAL latitude)")
    a.set_ylabel("orography / m")
    a.set_xlim(-1500, 1500)
    a.grid(alpha=0.25, ls=":")
    a.legend(fontsize=6, loc="upper right")

    titles = (r"background $\bar T$ (21-09 UTC)", r"$\Delta T$ between input sets",
              r"$N^2$ from $\bar T$", r"WKB parameter $\delta$",
              r"$\lambda_z$: background vs measured", "orography cross-section")
    for k, (a, ttl) in enumerate(zip(ax.ravel(), titles)):
        a.text(XLBL, YPP, ttl, transform=a.transAxes, va="top", ha="left",
               fontsize=8, bbox=LABEL_BOX_ROUND)
        a.text(XPP, YPP, "abcdef"[k], transform=a.transAxes, va="top", ha="right",
               fontsize=8, bbox=LABEL_BOX_CIRCLE)

    fig.tight_layout()
    out = Path(OUTDIR) / "input_sets_vs_coral_180616.png"
    fig.savefig(out, bbox_inches="tight")
    print(f"saved {out}")

    # ---- band table -------------------------------------------------------------------
    print("\n--- night-mean background, key bands ---")
    for lo, hi in ((45, 55), (50, 60), (55, 65), (60, 70)):
        print(f"--- {lo}-{hi} km ---")
        m = (o_z >= lo * 1e3) & (o_z <= hi * 1e3) & np.isfinite(o_n2)
        if m.any():
            print(f"    {'CORAL':<14s} T = {np.nanmean(o_bg[m]):6.1f} K   "
                  f"N = {np.sqrt(np.nanmean(o_n2[m])):.3e} s-1")
        for s in live:
            m = (s["z"] >= lo * 1e3) & (s["z"] <= hi * 1e3)
            n = np.sqrt(np.nanmean(s["n2"][m]))
            u = np.nanmean(s["u"][m])
            print(f"    {s['short']:<14s} T = {np.nanmean(s['t_bg'][m]):6.1f} K   "
                  f"N = {n:.3e} s-1   u = {u:5.1f} m/s   "
                  f"lambda_z = {2*np.pi*abs(u)/n/1e3:5.1f} km   "
                  f"T'_sat = {np.nanmean(s['t_bg'][m])*n*abs(u)/G:5.1f} K")


if __name__ == "__main__":
    main(sys.argv[1:])
