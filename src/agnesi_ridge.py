import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from scipy.ndimage import map_coordinates

import plt_helper
from janmayen_agnesi import (FIG_DIR, STYLE_FILE, TERRAIN_CMAP, TERRAIN_LEVELS_M, add_axes_in, draw_surface,
                             terrain_cbar_rect, terrain_colorbar, terrain_colors)

DRAG_GRID_N = 512
DRAG_GRID_DX_M = 2000.0
DRAG_AZIMUTH_FIRST_DEG = -89.5
DRAG_AZIMUTH_COUNT = 180
OPEN_TOL_MS = 1.0e-3

OUT_STEM = "agnesi_ridge"
DPI = 300
AMPLITUDE_M = 1000.0
HALFWIDTH_M = 10000.0
RIDGE_LENGTH_M = 20000.0
TILT_DEG = 90.0
CONTOUR_FRACTIONS = (0.02, 0.05, 0.1, 0.25, 0.5, 0.75)
CONTOUR_LABEL_FRACTIONS = (0.02, 0.05, 0.1, 0.25, 0.5)
CONTOUR_LABEL_SIDE = {0.5: -1.0}
CONTOUR_STYLE = {"colors": "black", "linewidths": 0.55}
CONTOUR_LABEL_FONTSIZE = 7
MAP_HALF_KM = 85.0
MAP_DX_KM = 0.25
MAP_TICKS_KM = (-60.0, -30.0, 0.0, 30.0, 60.0)
CREST_STYLE = {"color": "#b2182b", "lw": 2.4, "solid_capstyle": "butt", "zorder": 4}
CREST_OUTLINE = (patheffects.Stroke(linewidth=3.6, foreground="white"), patheffects.Normal())
FLOW_ARROW_KM = ((-80.0, -74.0), (-50.0, -74.0))
FLOW_ARROW = {"arrowstyle": "-|>", "lw": 1.4, "color": "black", "mutation_scale": 12}
VIEW_HALF_KM = 30.0
VIEW_DX_KM = 0.25
VIEW_TICKS_KM = (-20.0, 0.0, 20.0)
Z_TOP_M = 1000.0
Z_TICKS_M = (0.0, 500.0, 1000.0)
VERT_EXAG = 20.0
VIEW_ELEV_AZIM = (25.0, -62.0)
BOX_ZOOM = 0.92
LABELPAD_3D = 7.0
VIEW_LABEL_X = 0.1
Z_LABEL_LIFT = 1.12
SECTION_HALF_KM = 60.0
SECTION_TICKS_KM = (-40.0, -20.0, 0.0, 20.0, 40.0)
SECTION_Y_TOP_M = 1450.0
SECTION_Y_TICKS_M = (0.0, 250.0, 500.0, 750.0, 1000.0)
CREST_BAND_COLOR = "0.92"
NEW_STYLE = {"color": "black", "ls": "-", "lw": 1.4, "label": "round ends"}
OLD_STYLE = {"color": "#2166ac", "ls": (0, (4, 2)), "lw": 1.4, "label": "product form"}
LEGEND = {"loc": "upper right", "bbox_to_anchor": (1.0, 0.76), "fontsize": 9, "framealpha": 1.0,
          "handlelength": 2.4, "borderpad": 0.4}
FIGSIZE_IN = (8.6, 5.75)
MAP_RECTS_IN = ((0.6, 3.2, 2.45, 2.45), (3.2, 3.2, 2.45, 2.45))
VIEW_RECT = (0.651, 0.487, 0.314, 0.504)
CBAR_SPAN_IN = (0.6, 8.4)
CBAR_Y0_IN = 2.42
SECTION_RECTS_IN = ((0.6, 0.45, 2.45, 1.35), (3.2, 0.45, 2.45, 1.35), (5.8, 0.45, 2.45, 1.35))


def agnesi_ridge(x, y, amplitude, halfwidth, ridge_length, tilt=0.0, taper_halfwidth=None, round_ends=True,
                 xcenter=0.0, ycenter=0.0):
    """Height of PMAP's orography.agnesi_ridge (round ends, default) or of the product form of its
    agnesi_ridge_plateau without plateau, in float64; taper_halfwidth None means halfwidth."""
    taper_halfwidth = halfwidth if taper_halfwidth is None else taper_halfwidth
    t = np.deg2rad(tilt)
    dx = np.asarray(x, dtype=float) - xcenter
    dy = np.asarray(y, dtype=float) - ycenter
    along = dx * np.cos(t) + dy * np.sin(t)
    across = -dx * np.sin(t) + dy * np.cos(t)
    d_end = np.maximum(np.abs(along) - 0.5 * ridge_length, 0.0)
    if round_ends:
        return amplitude / (1.0 + (across / halfwidth) ** 2 + (d_end / taper_halfwidth) ** 2)
    return amplitude * (1.0 / (1.0 + (across / halfwidth) ** 2)) * (1.0 / (1.0 + (d_end / taper_halfwidth) ** 2))


def drag_azimuth_weights(ridge_length, halfwidth, crest_angle_deg=90.0):
    """Linear hydrostatic drag share W per wave-vector azimuth phi (degrees from the forcing direction,
    counter-clockwise) of the round-ended ridge with its crest at crest_angle_deg to that direction."""
    n = DRAG_GRID_N
    s = (np.arange(n) - n // 2) * DRAG_GRID_DX_M
    xf, yf = np.meshgrid(s, s, indexing="ij")
    power = np.abs(np.fft.fftshift(np.fft.fft2(agnesi_ridge(xf, yf, 1.0, halfwidth, ridge_length,
                                                             tilt=crest_angle_deg)))) ** 2
    dk = 2.0 * np.pi / (n * DRAG_GRID_DX_M)
    phi_deg = DRAG_AZIMUTH_FIRST_DEG + np.arange(DRAG_AZIMUTH_COUNT)
    phi = np.deg2rad(phi_deg)[:, np.newaxis]
    k = (np.arange(n // 2 - 1) + 0.5) * dk
    p = map_coordinates(power, [k * np.cos(phi) / dk + n // 2, k * np.sin(phi) / dk + n // 2], order=1)
    return phi_deg, np.cos(phi[:, 0]) ** 2 * np.sum(k ** 2 * p, axis=1) * dk


def open_drag_fraction(along, cross, weights, k_top):
    """Share of the drag whose azimuth keeps a wind component above OPEN_TOL_MS on levels 0..k_top (no critical
    level there); weights is the (phi_deg, W) pair of drag_azimuth_weights."""
    phi_deg, w = weights
    phi = np.deg2rad(phi_deg)[:, np.newaxis]
    wind = np.cos(phi) * np.asarray(along)[:k_top + 1] + np.sin(phi) * np.asarray(cross)[:k_top + 1]
    return w[wind.min(axis=1) > OPEN_TOL_MS].sum() / w.sum()


def km_grid(half_km, dx_km):
    """Square x, y mesh in km (x along axis 1) from -half_km to half_km."""
    s = np.arange(-half_km, half_km + 0.5 * dx_km, dx_km)
    return np.meshgrid(s, s)


def reference_mountain(x_m, y_m, round_ends=True, tilt=TILT_DEG):
    """Display mountain of the figure (AMPLITUDE_M, HALFWIDTH_M, RIDGE_LENGTH_M, by default crest along y)."""
    return agnesi_ridge(x_m, y_m, AMPLITUDE_M, HALFWIDTH_M, RIDGE_LENGTH_M, tilt=tilt, round_ends=round_ends)


def draw_map(ax, xk, yk, h, norm, label, letter):
    """Plan view: terrain-coloured heights, contours at CONTOUR_FRACTIONS of the amplitude, crest, flow arrow."""
    filled = ax.contourf(xk, yk, h, levels=TERRAIN_LEVELS_M, cmap=TERRAIN_CMAP, norm=norm, extend="both")
    lines = ax.contour(xk, yk, h, levels=[f * AMPLITUDE_M for f in CONTOUR_FRACTIONS], **CONTOUR_STYLE)
    labelled = [f * AMPLITUDE_M for f in CONTOUR_LABEL_FRACTIONS]
    positions = [(CONTOUR_LABEL_SIDE.get(f, 1.0) * 1e-3 * HALFWIDTH_M * np.sqrt(1.0 / f - 1.0), 0.0)
                 for f in CONTOUR_LABEL_FRACTIONS]
    ax.clabel(lines, levels=labelled, fmt={lev: f"{100 * lev / AMPLITUDE_M:g} %" for lev in labelled},
              manual=positions, fontsize=CONTOUR_LABEL_FONTSIZE, inline=True, inline_spacing=2)
    half = 0.5e-3 * RIDGE_LENGTH_M
    ax.plot([0.0, 0.0], [-half, half], path_effects=CREST_OUTLINE, **CREST_STYLE)
    (x0, y0), (x1, y1) = FLOW_ARROW_KM
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=FLOW_ARROW)
    ax.text(0.5 * (x0 + x1), y0 + 3.0, "flow", ha="center", va="bottom")
    ax.set_aspect("equal")
    ax.set_xlim(-MAP_HALF_KM, MAP_HALF_KM)
    ax.set_ylim(-MAP_HALF_KM, MAP_HALF_KM)
    ax.set_xticks(MAP_TICKS_KM)
    ax.set_yticks(MAP_TICKS_KM)
    ax.set_xlabel("x / km")
    plt_helper.add_corner_label(ax, label)
    plt_helper.add_panel_label(ax, letter)
    return filled


def draw_view(ax, norm):
    """3D view of the round-ended display mountain in the terrain colours, VERT_EXAG times exaggerated."""
    xk, yk = km_grid(VIEW_HALF_KM, VIEW_DX_KM)
    h = reference_mountain(1e3 * xk, 1e3 * yk)
    draw_surface(ax, xk, yk, h, terrain_colors(h, np.zeros_like(h, bool), norm),
                 window_km=(-VIEW_HALF_KM, VIEW_HALF_KM, -VIEW_HALF_KM, VIEW_HALF_KM), z_top_m=Z_TOP_M,
                 z_ticks_m=Z_TICKS_M, vert_exag=VERT_EXAG, zoom=BOX_ZOOM, elev_azim=VIEW_ELEV_AZIM,
                 labelpad=LABELPAD_3D, z_label_lift=Z_LABEL_LIFT)
    ax.set_xticks(VIEW_TICKS_KM)
    ax.set_yticks(VIEW_TICKS_KM)
    plt_helper.add_corner_label(ax, f"round ends\nvertical exaggeration {VERT_EXAG:.0f}", x=VIEW_LABEL_X)
    plt_helper.add_panel_label(ax, "c")


def draw_section(ax, x_km, y_km, s_km, label, letter, crest_band):
    """Height along one straight section, round-ended form solid and product form dashed."""
    if crest_band:
        ax.axvspan(-0.5e-3 * RIDGE_LENGTH_M, 0.5e-3 * RIDGE_LENGTH_M, color=CREST_BAND_COLOR, lw=0, zorder=0)
    ax.plot(s_km, reference_mountain(1e3 * x_km, 1e3 * y_km), **NEW_STYLE)
    ax.plot(s_km, reference_mountain(1e3 * x_km, 1e3 * y_km, round_ends=False), **OLD_STYLE)
    ax.set_xlim(-SECTION_HALF_KM, SECTION_HALF_KM)
    ax.set_xticks(SECTION_TICKS_KM)
    ax.set_ylim(0.0, SECTION_Y_TOP_M)
    ax.set_yticks(SECTION_Y_TICKS_M)
    plt_helper.add_corner_label(ax, label)
    plt_helper.add_panel_label(ax, letter)


def plot_figure():
    """Plan views of the round-ended and product forms (a, b), 3D view (c), three sections (d, e, f)."""
    fig = plt.figure(figsize=FIGSIZE_IN)
    norm = Normalize(TERRAIN_LEVELS_M[0], TERRAIN_LEVELS_M[-1])
    xk, yk = km_grid(MAP_HALF_KM, MAP_DX_KM)
    maps = [add_axes_in(fig, rect) for rect in MAP_RECTS_IN]
    filled = draw_map(maps[0], xk, yk, reference_mountain(1e3 * xk, 1e3 * yk), norm, "round ends", "a")
    draw_map(maps[1], xk, yk, reference_mountain(1e3 * xk, 1e3 * yk, round_ends=False), norm, "product form", "b")
    maps[0].set_ylabel("y / km")
    maps[1].tick_params(labelleft=False)
    terrain_colorbar(fig, filled, add_axes_in(fig, terrain_cbar_rect(*CBAR_SPAN_IN, CBAR_Y0_IN)))
    draw_view(fig.add_axes(VIEW_RECT, projection="3d"), norm)
    s = np.linspace(-SECTION_HALF_KM, SECTION_HALF_KM, 961)
    zero = np.zeros_like(s)
    a_km = 1e-3 * HALFWIDTH_M
    sections = ((s, zero, "across the crest, $y = 0$", "d", False),
                (zero, s, "along the crest, $x = 0$", "e", True),
                (zero + a_km, s, f"parallel, $x = a = {a_km:g}$ km", "f", True))
    axes = [add_axes_in(fig, rect) for rect in SECTION_RECTS_IN]
    for ax, (x_km, y_km, label, letter, band) in zip(axes, sections):
        draw_section(ax, x_km, y_km, s, label, letter, band)
    axes[0].set_xlabel("x / km")
    axes[1].set_xlabel("y / km")
    axes[2].set_xlabel("y / km")
    axes[0].set_ylabel("height / m")
    for ax in axes[1:]:
        ax.tick_params(labelleft=False)
    axes[2].legend(handles=[Line2D([], [], **NEW_STYLE), Line2D([], [], **OLD_STYLE)], **LEGEND)
    return fig


def main():
    """Draw the comparison figure of the round-ended and the product-form Agnesi ridge."""
    plt.style.use(STYLE_FILE)
    fig = plot_figure()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{OUT_STEM}.png", dpi=DPI)
    print(f"[out ] {FIG_DIR / OUT_STEM}.png")


if __name__ == "__main__":
    main()
