import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyproj
import rasterio
import xarray as xr
from matplotlib import patheffects
from matplotlib.colors import BoundaryNorm
from matplotlib.lines import Line2D
from matplotlib.transforms import offset_copy

from plt_helper import LABEL_BOX_CIRCLE, LABEL_BOX_ROUND
from janmayen_agnesi import (BASE, DEM_FILE, DEM_READ_LONLAT, DPI, DX_M, FIG_DIR, GRID_LCC_KM, STYLE_FILE,
                             SUMMIT_MARKER, TERRAIN_CMAP, TERRAIN_LEVELS_M, add_axes_in, cropped, load_dem,
                             terrain_cbar_rect, terrain_colorbar)
from build_topo_janmayen import GRIDS

DEM_DIR = BASE / "mapy/data/dems"
TOPO_DIR = BASE / "mapy/data/pmap-topos"
DEFAULT_CASE = "janmayen"

CASES = {
    "janmayen": {
        "grid": GRIDS["bb400m"],
        "absorber_cells": (250, 250),
        "absorber_label": "absorbers, 1/6 per side",
        "sections_km": {"x": (), "y": ()},
        "region_dem": DEM_DIR / "cop90m_janmayen_bb_9s.tif",
        "region_km": (-750.0, 750.0, -750.0, 750.0),
        "region_dx_m": 2000.0,
        "region_tick_km": 300.0,
        "place_labels": {
            "Greenland": (-590.0, 430.0),
            "Iceland": (-480.0, -680.0),
            "Jan Mayen": (12.0, 70.0),
        },
        "summit_in_region": True,
        "zoom_km": (-25.0, 25.0, -22.5, 24.0),
        "zoom_tick_km": 10.0,
        "contour_step_m": 200.0,
        "coast_dem": DEM_FILE,
        "coast_read_lonlat": DEM_READ_LONLAT,
        "coast_grid_km": GRID_LCC_KM,
        "coast_dx_m": DX_M,
        "coast_lw": 1.0,
        "summit": "Beerenberg",
        "zoom_legend_loc": "lower right",
        "margin_left_in": 0.62,
    },
    "iceland": {
        "grid": GRIDS["iceland800m"],
        "absorber_cells": (252, 240),
        "absorber_label": "absorbers, 1/8 per side",
        "sections_km": {"x": (-288.0, -88.0, 112.0, 312.0), "y": (308.0, 108.0, -92.0, -292.0)},
        "region_dem": DEM_DIR / "cop90m_iceland_bb_9s.tif",
        "region_km": (-1300.0, 1200.0, -1000.0, 1000.0),
        "region_dx_m": 2000.0,
        "region_tick_km": 500.0,
        "place_labels": {
            "Greenland": (-1057.0, 680.0),
            "Iceland": (-440.0, 650.0),
            "Faroes": (255.0, 75.0),
            "Shetland": (560.0, -45.0),
            "Scotland": (360.0, -470.0),
            "Norway": (1020.0, 240.0),
        },
        "summit_in_region": False,
        "zoom_km": (-650.0, -40.0, 0.0, 680.0),
        "zoom_tick_km": 100.0,
        "contour_step_m": 400.0,
        "coast_dem": DEM_DIR / "cop90m_iceland_bb_3s.tif",
        "coast_read_lonlat": (-27.3, 61.2, -11.8, 68.3),
        "coast_grid_km": (-660.0, -30.0, -10.0, 690.0),
        "coast_dx_m": 90.0,
        "coast_lw": 0.6,
        "summit": "Hvannadalshnúkur",
        "zoom_legend_loc": "lower right",
        "margin_left_in": 0.8,
    },
    "iceland500": {
        "grid": GRIDS["iceland500m"],
        "absorber_cells": (224, 308),
        "absorber_label": "absorbers, 1/8 per side",
        "sections_km": {"x": (69.5, 169.5, 269.5, -130.5), "y": (516.5, 416.5, 316.5, 116.5)},
        "region_dem": DEM_DIR / "cop90m_iceland_bb_9s.tif",
        "region_km": (-900.0, 1050.0, -600.0, 1150.0),
        "region_dx_m": 2000.0,
        "region_tick_km": 500.0,
        "place_labels": {
            "Greenland": (-690.0, 820.0),
            "Iceland": (-250.0, 790.0),
            "Faroes": (627.0, 345.0),
            "Shetland": (850.0, 255.0),
            "Scotland": (835.0, -290.0),
        },
        "summit_in_region": False,
        "zoom_km": (-290.0, 290.0, 330.0, 770.0),
        "zoom_tick_km": 100.0,
        "contour_step_m": 400.0,
        "coast_dem": DEM_DIR / "cop90m_iceland_r3_3s.tif",
        "coast_read_lonlat": (-26.6, 62.4, -11.4, 67.3),
        "coast_grid_km": (-310.0, 310.0, 310.0, 790.0),
        "coast_dx_m": 90.0,
        "coast_lw": 0.6,
        "summit": "Hvannadalshnúkur",
        "zoom_legend_loc": "lower left",
        "margin_left_in": 0.8,
    },
}

COAST_M = 0.5
REGION_LABEL = "GLO-90 DEM, {:g} km"
ZOOM_LABEL = "cell-mean orography, {:.0f} m"
COAST_LABEL = "{:.0f} m DEM coastline"
CBAR_LABEL = "elevation / m"
LABEL_FONT_PT = 10.0
LABEL_INSET_PT = 6.0
LEGEND_FONT_PT = 9.0

COAST_STYLE = {"colors": "black", "linewidths": 0.4}
DEM_COAST_COLOR = "#b2182b"
CONTOUR_STYLE = {"colors": "black", "linewidths": 0.35}
OUTLINES = {
    "domain": {"color": "black", "lw": 1.3, "ls": "-", "label": "domain"},
    "absorber": {"color": "black", "lw": 0.9, "ls": (0, (4.0, 2.0))},
    "sections": {"color": "#762a83", "lw": 0.6, "ls": "-", "label": "vertical cross sections"},
}
PLACE_STYLE = {"ha": "center", "va": "center", "fontsize": 9, "style": "italic"}
HALO = {"linewidth": 2.0, "foreground": "white"}
LEGEND = {"loc": "upper center", "fontsize": LEGEND_FONT_PT, "frameon": False, "handlelength": 2.0,
          "columnspacing": 1.5, "borderaxespad": 0.0}
ZOOM_LEGEND = {"fontsize": LEGEND_FONT_PT, "framealpha": 1.0, "handlelength": 2.0, "labelspacing": 0.3,
               "borderpad": 0.4, "borderaxespad": LABEL_INSET_PT / LEGEND_FONT_PT}

FIG_W_IN = 7.0
LAYOUT_IN = {"gap": 0.62, "right": 0.1, "bottom": 0.05, "key": 0.22, "below": 0.55, "cbar_gap": 0.15,
             "cbar_text": 0.45, "top": 0.02}


def bb_grid(path):
    """Absolute x, y (km) and (y, x) orography (m) of a big-brother topo file, and its proj4 projection."""
    with xr.open_dataset(path) as ds:
        return (ds.x.values + ds.attrs["center_x_m"] / 1e3, ds.y.values + ds.attrs["center_y_m"] / 1e3,
                ds.orog.values.T), ds.attrs["proj4"]


def aspect(bounds):
    """Width over height of bounds (x0, x1, y0, y1)."""
    return (bounds[1] - bounds[0]) / (bounds[3] - bounds[2])


def shrunk(bounds, dx, dy):
    """Bounds (x0, x1, y0, y1) moved inwards by dx on the x sides and by dy on the y sides."""
    return bounds[0] + dx, bounds[1] - dx, bounds[2] + dy, bounds[3] - dy


def outline(bounds):
    """Closed corner path (x, y) of bounds (x0, x1, y0, y1)."""
    x0, x1, y0, y1 = bounds
    return [x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0]


def ticks(lo, hi, step):
    """Multiples of step from lo to hi."""
    return step * np.arange(np.ceil(lo / step), np.floor(hi / step) + 1.0)


def inside_lonlat(x_m, y_m, box, proj):
    """Mask on the (y, x) grid in projection proj of the points inside the lon/lat box (w, s, e, n)."""
    lon, lat = pyproj.Proj(proj)(*np.meshgrid(x_m, y_m), inverse=True)
    west, south, east, north = box
    return (lon >= west) & (lon <= east) & (lat >= south) & (lat <= north)


def section_segments(sections_km, domain):
    """(x, y) end points (km) across the domain of the sections at constant x and at constant y."""
    x0, x1, y0, y1 = domain
    return [((x, x), (y0, y1)) for x in sections_km["x"]] + [((x0, x1), (y, y)) for y in sections_km["y"]]


def dem_peak_km(dem):
    """Position (km) of the maximum of a DEM grid (h, x, y)."""
    iy, ix = np.unravel_index(np.argmax(dem[0]), dem[0].shape)
    return dem[1][ix] / 1e3, dem[2][iy] / 1e3


def add_panel_labels(ax, text, letter):
    """Round-box text at the top left and circled letter at the top right of ax, LABEL_FONT_PT bold, both boxes
    LABEL_INSET_PT from their corners and centred on one height."""
    fig = ax.figure
    style = {"va": "center", "fontsize": LABEL_FONT_PT, "fontweight": "bold", "zorder": 6, "transform": ax.transAxes}
    labels = (ax.text(0.0, 1.0, text, ha="left", bbox=LABEL_BOX_ROUND, **style),
              ax.text(1.0, 1.0, letter, ha="center", bbox=LABEL_BOX_CIRCLE, **style))
    renderer = fig.canvas.get_renderer()
    boxes = []
    for label in labels:
        label.update_bbox_position_size(renderer)
        boxes.append(label.get_bbox_patch().get_window_extent(renderer))
    left, right = ax.transAxes.transform([(0.0, 1.0), (1.0, 1.0)])[:, 0]
    to_pt = 72.0 / fig.dpi
    dy = -LABEL_INSET_PT - to_pt * max(box.height for box in boxes) / 2.0
    shifts = (LABEL_INSET_PT - to_pt * (boxes[0].x0 - left), -LABEL_INSET_PT - to_pt * (boxes[1].x1 - right))
    for label, dx in zip(labels, shifts):
        label.set_transform(offset_copy(ax.transAxes, fig, dx, dy, units="points"))


def draw_terrain(ax, x_km, y_km, h_m, norm):
    """Terrain-coloured cells where h_m > COAST_M; the sea stays unpainted, as in dem_patagonia."""
    return ax.pcolormesh(x_km, y_km, np.ma.masked_less_equal(h_m, COAST_M), norm=norm, cmap=TERRAIN_CMAP,
                         shading="nearest", rasterized=True)


def style_map(ax, bounds, step):
    """Equal-aspect map axes over bounds (km) with ticks every step km on x and y."""
    ax.set_xlim(*bounds[:2])
    ax.set_ylim(*bounds[2:])
    ax.set_aspect("equal")
    ax.set_xticks(ticks(*bounds[:2], step))
    ax.set_yticks(ticks(*bounds[2:], step))
    ax.set_xlabel("x / km")
    ax.set_ylabel("y / km")


def outline_styles(case):
    """Line styles of OUTLINES with the case's absorber legend text; the section style only when the case has
    sections."""
    has_sections = any(case["sections_km"].values())
    styles = {key: dict(style) for key, style in OUTLINES.items() if key != "sections" or has_sections}
    styles["absorber"]["label"] = case["absorber_label"]
    return styles


def draw_region(ax, case, norm, domain, summit, proj):
    """Panel a: regional DEM, the domain with its absorber edge and the vertical cross sections."""
    with rasterio.open(case["region_dem"]) as src:
        bounds = tuple(src.bounds)
    h, x, y, _ = load_dem(case["region_dem"], bounds, case["region_km"], case["region_dx_m"], proj)
    if not inside_lonlat(x, y, bounds, proj).all():
        raise ValueError(f"region_km {case['region_km']} reaches outside {case['region_dem']}")
    draw_terrain(ax, x / 1e3, y / 1e3, h, norm)
    ax.contour(x / 1e3, y / 1e3, h, levels=[COAST_M], **COAST_STYLE)
    styles = outline_styles(case)
    for xs, ys in section_segments(case["sections_km"], domain):
        ax.plot(xs, ys, **styles["sections"])
    widths = (n * case["grid"]["dx"] / 1e3 for n in case["absorber_cells"])
    ax.plot(*outline(shrunk(domain, *widths)), **styles["absorber"])
    ax.plot(*outline(domain), **styles["domain"])
    if case["summit_in_region"]:
        ax.scatter(*summit, zorder=5, **SUMMIT_MARKER)
    halo = [patheffects.withStroke(**HALO)]
    for name, xy in case["place_labels"].items():
        ax.text(*xy, name, path_effects=halo, **PLACE_STYLE)
    style_map(ax, case["region_km"], case["region_tick_km"])
    add_panel_labels(ax, REGION_LABEL.format(case["region_dx_m"] / 1e3), "a")


def draw_zoom(ax, case, norm, orog, dem, summit):
    """Panel b: model orography (x, y, h) with height contours, the DEM coastline and the summit marker."""
    x, y, h = cropped(*orog, case["zoom_km"], pad_cells=1)
    mesh = draw_terrain(ax, x, y, h, norm)
    step = case["contour_step_m"]
    lines = ax.contour(x, y, h, levels=np.arange(step, h.max(), step), **CONTOUR_STYLE)
    ax.contour(dem[1] / 1e3, dem[2] / 1e3, dem[0], levels=[COAST_M], colors=DEM_COAST_COLOR,
               linewidths=case["coast_lw"])
    ax.scatter(*summit, zorder=5, **SUMMIT_MARKER)
    handles = [Line2D([], [], color=DEM_COAST_COLOR, lw=case["coast_lw"],
                      label=COAST_LABEL.format(case["coast_dx_m"])),
               Line2D([], [], ls="none", marker=SUMMIT_MARKER["marker"], color=SUMMIT_MARKER["color"],
                      markeredgecolor=SUMMIT_MARKER["edgecolor"], label=case["summit"])]
    ax.legend(handles=handles, loc=case["zoom_legend_loc"], **ZOOM_LEGEND)
    style_map(ax, case["zoom_km"], case["zoom_tick_km"])
    add_panel_labels(ax, ZOOM_LABEL.format(case["grid"]["dx"]), "b")
    return mesh, lines


def make_axes(case):
    """Figure with equal-height map axes a, b at their data aspect, a legend strip below both and a shared
    colourbar above both."""
    lay = LAYOUT_IN
    left = case["margin_left_in"]
    ratio_b = aspect(case["zoom_km"]) / aspect(case["region_km"])
    span = FIG_W_IN - left - lay["right"]
    w_a = (span - lay["gap"]) / (1.0 + ratio_b)
    h_maps = w_a / aspect(case["region_km"])
    y_maps = lay["bottom"] + lay["key"] + lay["below"]
    cbar = terrain_cbar_rect(left, left + span, y_maps + h_maps + lay["cbar_gap"])
    fig_h = cbar[1] + cbar[3] + lay["cbar_text"] + lay["top"]
    rects = ((left, y_maps, w_a, h_maps), (left + w_a + lay["gap"], y_maps, ratio_b * w_a, h_maps),
             (left, lay["bottom"], span, lay["key"]), cbar)
    fig = plt.figure(figsize=(FIG_W_IN, fig_h))
    axes = [add_axes_in(fig, rect) for rect in rects]
    axes[2].axis("off")
    return fig, axes


def plot_figure(case):
    """Two-panel domain figure: regional map (a) and the big-brother orography around the target (b)."""
    orog, proj = bb_grid(str(TOPO_DIR / case["grid"]["out"]))
    domain = (orog[0][0], orog[0][-1], orog[1][0], orog[1][-1])
    dem = load_dem(case["coast_dem"], case["coast_read_lonlat"], case["coast_grid_km"], case["coast_dx_m"],
                   proj)[:3]
    summit = dem_peak_km(dem)
    print(f"[dom ] x {domain[0]:.1f}..{domain[1]:.1f} km, y {domain[2]:.1f}..{domain[3]:.1f} km; "
          f"{case['summit']} ({summit[0]:.2f}, {summit[1]:.2f}) km")
    fig, (ax_a, ax_b, ax_key, cax) = make_axes(case)
    norm = BoundaryNorm(TERRAIN_LEVELS_M, TERRAIN_CMAP.N, extend="both")
    draw_region(ax_a, case, norm, domain, summit, proj)
    mesh, lines = draw_zoom(ax_b, case, norm, orog, dem, summit)
    cbar = terrain_colorbar(fig, mesh, cax)
    cbar.set_label(CBAR_LABEL)
    cbar.add_lines(lines)
    cbar.ax.xaxis.set_ticks_position("top")
    cbar.ax.xaxis.set_label_position("top")
    handles = [Line2D([], [], **style) for style in outline_styles(case).values()]
    ax_key.legend(handles=handles, ncol=len(handles), **LEGEND)
    return fig


def main():
    """Draw the domain figure of the case named on the command line (default janmayen) as png and pdf."""
    name = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_CASE
    if len(sys.argv) > 2 or name not in CASES:
        raise SystemExit(f"usage: janmayen_domain.py [CASE]\ncases: {', '.join(CASES)}")
    plt.style.use(STYLE_FILE)
    fig = plot_figure(CASES[name])
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"{name}_domain"
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"{stem}.{ext}", dpi=DPI)
    print(f"[out ] {FIG_DIR / stem}.png/.pdf")


if __name__ == "__main__":
    main()
