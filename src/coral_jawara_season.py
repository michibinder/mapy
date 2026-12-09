import calendar
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
from cmcrameri import cm as cmc
from matplotlib.collections import LineCollection
from matplotlib.colors import BoundaryNorm, ListedColormap, LogNorm, Normalize
from matplotlib.lines import Line2D

import cmaps
import coral_jawara_hours
from coral_epot import MIN_ROWS, masked_mean
from dyn_overview import nearest_index
import plt_helper

ROOT = Path(__file__).resolve().parents[2]
STYLE = Path(__file__).with_name("latex_default.mplstyle")
OUT = ROOT / "mapy/data/figures/coral_jawara_season_2017-2025.png"
FIGSIZE = (15.0, 16.0)
DPI = 200
MONTHS = np.arange(1, 13)
MONTH_EDGES = np.arange(0.5, 13.0)
MONTH_LETTERS = "JFMAMJJASOND"
Z_TOP_KM = 100.0
HODO_BOTTOM_KM = 0.5
HODO_MARKS_KM = (20.0, 40.0, 60.0, 80.0, 100.0)
ELLIPSE_KM = (60.0, 80.0, 100.0)
ELLIPSE_POINTS = 181
HODO_ROUND_MS = 10.0
HODO_MARGIN_MS = 5.0
HODO_LABEL_ROOM_MS = 30.0
MARK_CANDIDATES = np.concatenate([r * np.exp(1j * np.radians(np.arange(0.0, 360.0, 22.5))) for r in (10.0, 15.0)])
LABEL_ASPECT = 2.0
HEIGHT_CMAP = ListedColormap(cmc.batlow(np.linspace(0.0, 0.9, 256)))
REACH_EDGES = np.arange(0.0, 100.1, 10.0)
REACH_CMAP = ListedColormap(cmc.devon_r(np.linspace(0.12, 1.0, 256)))
RING_KM = (10.0, 100.0, 1000.0)
POLAR_ORIGIN = 0.6
RING_LABEL_DEG = 140.0
RIDGE_COLOR = "0.3"
EP_LIMITS = (1.0, 300.0)
EP_TICKS = (1.0, 3.0, 10.0, 30.0, 100.0, 300.0)
EP_CMAP = cmc.lajolla_r
WIND_CMAP = cmaps.get_vik_white_cmap()
U_STEP_MS, U_LIMIT_MS = 10.0, 120.0
V_STEP_MS = 5.0
TIDE_LEVELS_MS = (10.0, 20.0, 40.0)
LEVEL_HALO = 3.5
ZONAL_LINES = (("zonal_critical_level", "-", 1.6, "$u$ = 0 (critical level, wave vector to the west)"),
               ("zonal_minimum_level", "--", 1.2, "height of the $u$ minimum above the jet"))
CBAR_SHRINK = 0.8
BLOCK_HEIGHTS = (4.0, 4.9, 7.1)
REPORT_WIND_KM = (20.0, 50.0, 80.0)
REPORT_EP_KM = (30.0, 45.0, 60.0, 75.0)
REPORT_TIDE_KM = (60.0, 80.0, 90.0)
REPORT_REACH = (270.0, 200e3)


def by_month(values, months, reduce):
    """reduce(rows of one calendar month) stacked over the twelve months."""
    return np.stack([reduce(values[months == m]) for m in MONTHS])


def circular_mean_deg(azimuths):
    """Circular mean of compass azimuths in degrees, 0..360."""
    rad = np.radians(azimuths)
    return np.degrees(np.arctan2(np.sin(rad).mean(), np.cos(rad).mean())) % 360.0


def geometric_mean(values):
    """Geometric mean over the rows of the positive values per column, NaN where fewer than MIN_ROWS rows have one."""
    return np.exp(masked_mean(np.log(np.where(values > 0, values, np.nan)), MIN_ROWS))


def sigma_ellipse(samples):
    """One-standard-deviation ellipse (2, n) of paired samples (rows, 2), from their mean and covariance."""
    values, vectors = np.linalg.eigh(np.cov(samples.T))
    angle = np.linspace(0.0, 2.0 * np.pi, ELLIPSE_POINTS)
    circle = np.sqrt(np.maximum(values, 0.0))[:, None] * np.stack([np.cos(angle), np.sin(angle)])
    return samples.mean(axis=0)[:, None] + vectors @ circle


def aggregate(ds):
    """Every monthly field the figure and the summary need, as one namespace."""
    months = ds.time.dt.month.values
    keep = ds.z.values > 0
    zk = ds.z.values[keep] / 1e3
    u, v = ds.u.values[:, keep], ds.v.values[:, keep]
    tide_u, tide_v = u - ds.u_free.values[:, keep], v - ds.v_free.values[:, keep]
    top_m = float(ds.z.values[-1])
    mean, std = (lambda a: a.mean(axis=0)), (lambda a: a.std(axis=0))
    uv = np.stack([u, v], axis=-1)
    ellipses = [by_month(uv[:, nearest_index(zk, h)], months, sigma_ellipse) for h in ELLIPSE_KM]
    launch = np.stack([ds.u_launch.values, ds.v_launch.values], axis=-1)
    levels = {k: by_month(np.where(np.isinf(ds[k].values), top_m, ds[k].values) / 1e3, months, np.nanmedian)
              for k, *_ in ZONAL_LINES}
    return SimpleNamespace(
        n=np.bincount(months, minlength=13)[1:], zk=zk, u=by_month(u, months, mean), v=by_month(v, months, mean),
        tide_u=by_month(tide_u, months, std), tide_v=by_month(tide_v, months, std), ellipses=np.stack(ellipses, axis=1),
        launch=by_month(launch, months, mean), launch_speed=by_month(np.hypot(*launch.T), months, np.mean),
        azimuth=by_month(ds.forcing_azimuth.values, months, circular_mean_deg),
        levels=levels, minimum_wind=by_month(ds.zonal_minimum_wind.values, months, np.nanmedian),
        reach=by_month(np.nan_to_num(ds.reach.values, nan=0.0), months, lambda a: np.median(a, axis=0)) / 1e3,
        azimuths=ds.azimuth.values, wavelengths=ds.wavelength.values, ridge=ds.attrs["sector_azimuths_deg"],
        ep=by_month(ds.ep.values, months, geometric_mean), z_lidar=ds.z_lidar.values / 1e3,
        product=ds.attrs["products"])


def hodograph_limits(S):
    """Common u and v limits of all hodograph panels: every profile point and ellipse, rounded outward."""
    shown = (S.zk >= HODO_BOTTOM_KM) & (S.zk <= Z_TOP_KM)
    us = np.concatenate([S.u[:, shown].ravel(), S.ellipses[:, :, 0].ravel(), [0.0]])
    vs = np.concatenate([S.v[:, shown].ravel(), S.ellipses[:, :, 1].ravel(), [0.0]])
    return [(HODO_ROUND_MS * np.floor((a.min() - HODO_MARGIN_MS) / HODO_ROUND_MS),
             HODO_ROUND_MS * np.ceil((a.max() + HODO_MARGIN_MS + room) / HODO_ROUND_MS))
            for a, room in ((us, 0.0), (vs, HODO_LABEL_ROOM_MS))]


def mark_label_positions(marks, obstacles):
    """Label position of each mark (complex u + iv): the candidate offset farthest from the obstacles and from the
    earlier labels, whose distance counts horizontally LABEL_ASPECT times less (text is wide)."""
    placed = []
    for mark in marks:
        candidates = mark + MARK_CANDIDATES
        clear = np.abs(candidates[:, None] - obstacles[None, :]).min(axis=1)
        gaps = candidates[:, None] - np.asarray(placed, dtype=complex)[None, :]
        apart = np.hypot(gaps.real / LABEL_ASPECT, gaps.imag).min(axis=1, initial=np.inf)
        placed.append(candidates[np.argmax(np.minimum(clear, apart))])
    return placed


def draw_hodograph(ax, S, k, norm):
    """Hodograph of one month: mean wind coloured by height, marks, 1-sigma ellipses and the mean launch wind."""
    shown = (S.zk >= HODO_BOTTOM_KM) & (S.zk <= Z_TOP_KM)
    zk, u, v = S.zk[shown], S.u[k, shown], S.v[k, shown]
    ax.axhline(0.0, color="0.6", lw=0.5, zorder=0)
    ax.axvline(0.0, color="0.6", lw=0.5, zorder=0)
    points = np.stack([u, v], axis=-1)
    line = LineCollection(np.stack([points[:-1], points[1:]], axis=1), cmap=HEIGHT_CMAP, norm=norm, lw=1.8,
                          capstyle="round", joinstyle="round")
    line.set_array(0.5 * (zk[:-1] + zk[1:]))
    ax.add_collection(line)
    for h, path in zip(ELLIPSE_KM, S.ellipses[k]):
        ax.plot(*path, color=HEIGHT_CMAP(norm(h)), lw=0.8)
    marks = np.array([u[nearest_index(zk, h)] + 1j * v[nearest_index(zk, h)] for h in HODO_MARKS_KM])
    for h, mark, where in zip(HODO_MARKS_KM, marks, mark_label_positions(marks, np.concatenate([u + 1j * v, marks]))):
        ax.plot(mark.real, mark.imag, "o", ms=4.5, color=HEIGHT_CMAP(norm(h)), mec="black", mew=0.6, zorder=4)
        ax.text(where.real, where.imag, f"{h:g}", ha="center", va="center", fontsize=7, zorder=5,
                path_effects=plt_helper.halo(2.0, "white"))
    ax.annotate("", xy=tuple(S.launch[k]), xytext=(0.0, 0.0),
                arrowprops=dict(arrowstyle="-|>", color="black", lw=1.4, shrinkA=0.0, shrinkB=0.0), zorder=5)
    plt_helper.add_inset_label(ax, f"{calendar.month_name[k + 1]}, {S.n[k]} h")


def plot_hodographs(subfig, S):
    """Block a: twelve monthly hodographs with one height colourbar at the right."""
    axes = subfig.subplots(2, 6, sharex=True, sharey=True)
    norm = Normalize(0.0, Z_TOP_KM)
    xlim, ylim = hodograph_limits(S)
    for k, ax in enumerate(axes.flat):
        draw_hodograph(ax, S, k, norm)
        ax.set(xlim=xlim, ylim=ylim, aspect="equal")
    for ax in axes[-1]:
        ax.set_xlabel(r"$u$ / m$\,$s$^{-1}$")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$v$ / m$\,$s$^{-1}$")
    plt_helper.add_panel_label(axes[0, 0], "a")
    mappable = plt.cm.ScalarMappable(norm=norm, cmap=HEIGHT_CMAP)
    subfig.colorbar(mappable, ax=axes, location="right", shrink=CBAR_SHRINK, label="z / km")


def log_wavelength_edges(wavelengths_m):
    """Cell edges in log10(km) of a logarithmic wavelength axis."""
    lw = np.log10(wavelengths_m / 1e3)
    half = 0.5 * np.diff(lw)
    return np.concatenate([[lw[0] - half[0]], lw[:-1] + half, [lw[-1] + half[-1]]])


def draw_polar(ax, S, k, norm, show_rings):
    """Polar plot of one month: median highest level per wave-vector azimuth and wavelength, ridge arc and mean
    forcing azimuth."""
    step = np.diff(S.azimuths)[0]
    theta = np.radians(np.append(S.azimuths, S.azimuths[-1] + step) - 0.5 * step)
    reach = np.ma.masked_equal(S.reach[k].T, 0.0)
    mesh = ax.pcolormesh(theta, log_wavelength_edges(S.wavelengths), reach, cmap=REACH_CMAP, norm=norm,
                         rasterized=True)
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    rmin, rmax = np.log10(RING_KM[0]), np.log10(RING_KM[-1])
    ax.set_rlim(rmin, rmax)
    ax.set_rorigin(POLAR_ORIGIN)
    ridge = np.radians(np.linspace(*S.ridge, 121))
    ax.plot(ridge, np.full(ridge.shape, rmax), color=RIDGE_COLOR, lw=5.0, solid_capstyle="butt", clip_on=False,
            zorder=4)
    ax.plot(np.radians([S.azimuth[k]] * 2), [rmin, rmax], color="black", ls=":", lw=1.6, zorder=4)
    ax.set_xticks(np.radians([0.0, 90.0, 180.0, 270.0]), ["N", "E", "S", "W"])
    ax.set_yticks(np.log10(RING_KM), [])
    if show_rings:
        for r, text in zip(RING_KM, [f"{r:g}" for r in RING_KM[:-1]] + [f"{RING_KM[-1]:g} km"]):
            ax.annotate(text, (np.radians(RING_LABEL_DEG), np.log10(r)), xytext=(1.5, -1.5), textcoords="offset points",
                        ha="left", va="top", fontsize=8, path_effects=plt_helper.halo(2.5, "white"),
                        annotation_clip=False)
    ax.tick_params(axis="x", pad=1.0)
    ax.minorticks_off()
    ax.grid(color="0.45", lw=0.5, ls=":", alpha=0.8)
    plt_helper.add_inset_label(ax, calendar.month_name[k + 1], pad_pt=2.0)
    return mesh


def plot_polar(subfig, S):
    """Block b: twelve monthly polar plots of the median highest level with one colourbar at the right."""
    axes = subfig.subplots(2, 6, subplot_kw=dict(projection="polar"))
    norm = BoundaryNorm(REACH_EDGES, REACH_CMAP.N, extend="max")
    meshes = [draw_polar(ax, S, k, norm, k == 0) for k, ax in enumerate(axes.flat)]
    plt_helper.add_panel_label(axes[0, 0], "b", pad_pt=2.0)
    subfig.colorbar(meshes[0], ax=axes, location="right", shrink=CBAR_SHRINK, label="highest level / km",
                    ticks=REACH_EDGES[::2], extend="max")


def category_axis(ax, positions, labels, xlabel):
    """x axis with one cell per position, the given tick labels and no minor ticks."""
    ax.set_xticks(positions, labels)
    ax.tick_params(axis="x", which="minor", bottom=False, top=False)
    ax.set_xlim(positions[0] - 0.5, positions[-1] + 0.5)
    ax.set_xlabel(xlabel)


def month_axis(ax):
    """Month x axis, one cell per month, labelled J to D."""
    category_axis(ax, MONTHS, list(MONTH_LETTERS), "month")


def month_height_axis(ax, label_height):
    """Month x axis (J..D) and height y axis 0 to Z_TOP_KM, the height label only where asked."""
    month_axis(ax)
    ax.set_ylim(0.0, Z_TOP_KM)
    if label_height:
        ax.set_ylabel("z / km")
    else:
        ax.tick_params(axis="y", labelleft=False)


def finish_colorbar(cbar, ticks, labels=None):
    """Ticks of a colourbar at the given values, without minor ticks; returns it."""
    cbar.set_ticks(ticks, labels=labels)
    cbar.minorticks_off()
    return cbar


def shrunk_colorbar(ax, mesh, location, label, ticks, labels=None, **kwargs):
    """Colourbar of one panel, CBAR_SHRINK of its side, on the outer side given by location; returns it."""
    cbar = ax.figure.colorbar(mesh, ax=ax, location=location, shrink=CBAR_SHRINK, label=label, **kwargs)
    return finish_colorbar(cbar, ticks, labels)


def level_halo():
    """White halo path effect of the zonal level lines."""
    return plt_helper.halo(LEVEL_HALO, "white")


def level_handles():
    """Legend handles of ZONAL_LINES, in order."""
    return [Line2D([], [], color="black", lw=width, ls=style, path_effects=level_halo())
            for _, style, width, _ in ZONAL_LINES]


def level_steps(ax, S):
    """Monthly medians of the zonal levels (ZONAL_LINES) as black step lines with a white halo."""
    for name, style, width, _ in ZONAL_LINES:
        ax.stairs(S.levels[name], MONTH_EDGES, baseline=None, color="black", lw=width, ls=style,
                  path_effects=level_halo(), zorder=4)


def level_legend(ax):
    """Legend of the zonal level lines."""
    ax.legend(level_handles(), [label for *_, label in ZONAL_LINES], loc="lower center", ncol=1, fontsize=8,
              handlelength=2.2, framealpha=0.9)


def plot_energy(ax, S):
    """Panel c: geometric-mean hourly lidar Ep per month and height, with the zonal levels."""
    mesh = ax.pcolormesh(MONTHS, S.z_lidar, S.ep.T, cmap=EP_CMAP, norm=LogNorm(*EP_LIMITS), shading="nearest",
                         rasterized=True)
    level_steps(ax, S)
    level_legend(ax)
    month_height_axis(ax, True)
    shrunk_colorbar(ax, mesh, "bottom", r"$E_p$ / J$\,$kg$^{-1}$", EP_TICKS, [f"{t:g}" for t in EP_TICKS],
                    extend="both")
    plt_helper.add_inset_label(ax, f"CORAL {S.product} hourly $E_p$, geometric mean")
    plt_helper.add_panel_label(ax, "c")


def symmetric_edges(step, limit):
    """Colour edges from -limit to limit in steps of step."""
    return np.arange(-limit, limit + 0.5 * step, step)


def plot_wind(ax, S, name, step, limit, letter):
    """Panel d or e: monthly mean wind component, contours of the tidal standard deviation, zonal levels."""
    edges = symmetric_edges(step, limit)
    norm = BoundaryNorm(edges, WIND_CMAP.N, extend="both")
    mesh = ax.pcolormesh(MONTHS, S.zk, getattr(S, name).T, cmap=WIND_CMAP, norm=norm, shading="nearest",
                         rasterized=True)
    contours = ax.contour(MONTHS, S.zk, getattr(S, f"tide_{name}").T, levels=TIDE_LEVELS_MS, colors="black",
                          linewidths=0.7)
    ax.clabel(contours, fmt="%g", fontsize=7, inline_spacing=1)
    level_steps(ax, S)
    month_height_axis(ax, False)
    ax.figure.colorbar(mesh, ax=ax, location="bottom", shrink=CBAR_SHRINK, ticks=edges[::4],
                       label=rf"${name}$ / m$\,$s$^{{-1}}$")
    plt_helper.add_inset_label(ax, f"JAWARA mean ${name}$, contours: $\\sigma$ of tidal ${name}$")
    plt_helper.add_panel_label(ax, letter)


def plot_month_height(subfig, S):
    """Block c to e: lidar Ep, mean u and mean v per month and height side by side."""
    ax_c, ax_d, ax_e = subfig.subplots(1, 3, sharey=True)
    plot_energy(ax_c, S)
    plot_wind(ax_d, S, "u", U_STEP_MS, U_LIMIT_MS, "d")
    v_limit = V_STEP_MS * np.ceil(np.abs(S.v[:, S.zk <= Z_TOP_KM]).max() / V_STEP_MS)
    plot_wind(ax_e, S, "v", V_STEP_MS, v_limit, "e")


def draw(S):
    """The season figure: hodographs, polar plots of the highest level, month-height panels."""
    fig = plt.figure(figsize=FIGSIZE, layout="constrained")
    top, middle, bottom = fig.subfigures(3, 1, height_ratios=BLOCK_HEIGHTS)
    plot_hodographs(top, S)
    plot_polar(middle, S)
    plot_month_height(bottom, S)
    return fig


def at_heights(fields, z, heights):
    """Text of the given profiles (one value each) at the levels nearest to the heights, side by side."""
    return " ".join("".join(f"{f[nearest_index(z, h)]:6.1f}" for f in fields) for h in heights)


def summary(S):
    """Cross-check numbers per calendar month as text lines."""
    az, lam = nearest_index(S.azimuths, REPORT_REACH[0]), nearest_index(S.wavelengths, REPORT_REACH[1])
    head = ("mon    n " + " ".join(f"u{h:g} v{h:g}".rjust(12) for h in REPORT_WIND_KM)
            + "  |UL|   az   u=0  umin  uminw reach " + " ".join(f"ep{h:g}".rjust(6) for h in REPORT_EP_KM)
            + " " + " ".join(f"tu{h:g} tv{h:g}".rjust(12) for h in REPORT_TIDE_KM))
    lines = [f"[i] reach column: azimuth {S.azimuths[az]:g} deg, wavelength {S.wavelengths[lam] / 1e3:.1f} km", head]
    for k in range(12):
        levels = " ".join(f"{S.levels[name][k]:5.1f}" for name, *_ in ZONAL_LINES)
        lines.append(f"{MONTH_LETTERS[k]:>3} {S.n[k]:4d} {at_heights((S.u[k], S.v[k]), S.zk, REPORT_WIND_KM)} "
                     f"{S.launch_speed[k]:5.1f} {S.azimuth[k]:4.0f} {levels} {S.minimum_wind[k]:6.1f} "
                     f"{S.reach[k, az, lam]:5.1f} {at_heights((S.ep[k],), S.z_lidar, REPORT_EP_KM)} "
                     f"{at_heights((S.tide_u[k], S.tide_v[k]), S.zk, REPORT_TIDE_KM)}")
    return lines


def main():
    """Render the season figure from the hourly CORAL-JAWARA table and print the cross-check numbers."""
    S = aggregate(coral_jawara_hours.load_table())
    plt.style.use(STYLE)
    fig = draw(S)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=DPI)
    plt.close(fig)
    print("\n".join(summary(S) + [f"[i] wrote {OUT}"]))


if __name__ == "__main__":
    main()
