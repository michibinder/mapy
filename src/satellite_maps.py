import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import yaml
from cmcrameri import cm as cmc
from matplotlib.collections import LineCollection
from matplotlib.colors import BoundaryNorm
from matplotlib.lines import Line2D
from matplotlib.markers import MarkerStyle
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MplPath
from matplotlib.transforms import Affine2D
from pyproj import Proj

import airglow_cameras as ac
from anim_input_levels import smooth_nan
from airglow_flights_map import COAST_FILE, land_path
from dyn_overview import LABEL_ZORDER, shade_sponges_map, sponge_params
from plt_helper import add_inset_label, add_panel_label, halo, run_dir
from satellite_tb import track_centre
from weather_map import LAND_COLOR, SEA_COLOR, draw_base as draw_land_tones

RUN_CONFIG = "config.yml"
TB_CMAP = "lipari_r"
TB_RANGE_K = (230.0, 270.0)
TB_BIN_K = 2.0
TB_TICK_K = 10
TB_LABEL = "10.8 $\\mu$m brightness temperature / K"
LAND_ZORDER = 0.5
COAST_STYLE = {"color": "white", "lw": 0.6}
GRATICULE_MAX_LINES = (10, 4)
GRATICULE_STYLE = {"colors": "0.25", "linewidths": 0.6, "linestyles": "dotted"}
GRATICULE_ZORDER = 3
ABSORBER_STYLE = {"lw": 0.8, "zorder": 3.5}
OUTLINE_STYLE = {"color": "k", "lw": 0.6, "ls": "-", "zorder": 3.5}
TICK_FONTSIZE = 8.0
LABEL_FONTSIZE = 8.0
LABEL_PAD_PT = 9.0
GROUND_TRACK_STYLE = {"color": "k", "lw": 0.7, "ls": "--"}
GROUND_TRACK_HALO = ("white", 2.0)
GROUND_TRACK_ZORDER = 3.8
SATELLITE_RECTS = ((-0.30, -0.10, 0.50, 0.10), (-0.20, 0.15, 0.05, 0.50), (-0.20, -0.50, 0.05, -0.15),
                   (-0.12, -0.15, -0.08, 0.15))
SATELLITE_NOSE = ((0.20, -0.10), (0.36, 0.0), (0.20, 0.10))
SATELLITE_FACE = "white"
SATELLITE_EDGE = "black"
SATELLITE_MEW = 0.8
SATELLITE_SIZE_PT = 20.0
SATELLITE_ZORDER = 4.8
MODEL_LINE_COLOR = "dodgerblue"
OUTLINE_LW = 1.3
CLOUD_SMOOTH_KM = 4.0
CLOUD_LEVEL = 0.5
CLOUD_EDGE_ZORDER = 3
MAP_LEGEND_KW = {"loc": "lower right", "fontsize": 8, "frameon": False, "handlelength": 1.5}


def run_frame(sim, margin_km=0.0):
    """Map frame of a run: proj4 of its topography file, the domain [km] as cell edges in the config's projection frame,
    the map with margin_km on every side, the interior inside the lateral absorbers and their widths."""
    with open(f"{run_dir(sim)}/{RUN_CONFIG}") as f:
        c = yaml.safe_load(f)
    dx, dy = (c["xmax"] - c["xmin"]) / (c["nx"] - 1) / 1e3, (c["ymax"] - c["ymin"]) / (c["ny"] - 1) / 1e3
    xlim = (c["xmin"] / 1e3 - dx / 2, c["xmax"] / 1e3 + dx / 2)
    ylim = (c["ymin"] / 1e3 - dy / 2, c["ymax"] / 1e3 + dy / 2)
    sponge = sponge_params(sim)
    wx, wy = sponge["wx"] / 1e3, sponge["wy"] / 1e3
    map_x, map_y = (xlim[0] - margin_km, xlim[1] + margin_km), (ylim[0] - margin_km, ylim[1] + margin_km)
    interior = ((xlim[0] + wx, xlim[1] - wx), (ylim[0] + wy, ylim[1] - wy))
    return SimpleNamespace(sim=sim, proj4=ac.topo_frame(c["define_orography"]["args"]["filename"])[0],
                           model_xlim=xlim, model_ylim=ylim, margin_km=margin_km, xlim=map_x, ylim=map_y,
                           extent=(*map_x, *map_y), interior=interior, sponge=sponge)


def to_km(F, lon, lat):
    """Longitude, latitude [deg] to map coordinates x, y [km] of the run frame F."""
    x, y = Proj(F.proj4)(lon, lat)
    return np.asarray(x) / 1e3, np.asarray(y) / 1e3


def to_lonlat(F, x_km, y_km):
    """Map coordinates x, y [km] of the run frame F to longitude, latitude [deg]."""
    lon, lat = Proj(F.proj4)(np.asarray(x_km) * 1e3, np.asarray(y_km) * 1e3, inverse=True)
    return np.asarray(lon), np.asarray(lat)


def projector(F):
    """project(lon, lat) -> x, y [km] of the run frame F, for satellite_tb."""
    return partial(to_km, F)


def map_aspect(F):
    """Height over width of the map of F."""
    return (F.ylim[1] - F.ylim[0]) / (F.xlim[1] - F.xlim[0])


def edge_labels(lines, axis, value, span, hemispheres):
    """Positions [km] where the graticule lines (degrees, xy) cross the map edge coordinate[axis] == value inside span,
    and their degree labels."""
    found = sorted((float(p), ac.degree_label(deg, hemispheres)) for deg, xy in lines
                   for p in ac.edge_crossings(xy, axis, value) if span[0] <= p <= span[1])
    return [p for p, _ in found], [text for _, text in found]


def map_layers(F, max_lines=GRATICULE_MAX_LINES, natural_earth=True):
    """What every map of F shares: Natural Earth 50 m land and coastline (unless not natural_earth), the graticule with
    at most max_lines (meridians, parallels) intervals, and its crossings with the left and bottom map edges."""
    meridians, parallels = ac.graticule(F.proj4, F.extent, max_lines)
    return SimpleNamespace(land=land_path(F.proj4, F.extent) if natural_earth else None,
                           coast=ac.shape_lines(COAST_FILE, F.proj4, F.extent) if natural_earth else [],
                           borders=[], meridians=meridians, parallels=parallels,
                           left=edge_labels(parallels, 0, F.xlim[0], F.ylim, "NS"),
                           bottom=edge_labels(meridians, 1, F.ylim[0], F.xlim, "EW"))


def tb_scale():
    """Colour map, norm and colourbar ticks of the brightness temperature: TB_BIN_K bins over TB_RANGE_K."""
    cmap = getattr(cmc, TB_CMAP)
    edges = np.arange(TB_RANGE_K[0], TB_RANGE_K[1] + TB_BIN_K, TB_BIN_K)
    ticks = np.arange(int(TB_RANGE_K[0]), int(TB_RANGE_K[1]) + 1, TB_TICK_K)
    return cmap, BoundaryNorm(edges, cmap.N, extend="both"), ticks


def draw_base(ax, L, coast=COAST_STYLE):
    """Sea tone, land of the map layers L in the land tone, and the coastline in the style coast (default white)."""
    ax.set_facecolor(SEA_COLOR)
    ax.add_patch(PathPatch(L.land, facecolor=LAND_COLOR, edgecolor="none", zorder=LAND_ZORDER))
    ac.draw_coast(ax, L, coast, coast)


def draw_mask_base(ax, x, y, land):
    """Sea and land tones from a land mask [x, y] (1 over land) on the grid x, y [km], with the white coastline."""
    draw_land_tones(ax, x, y, land)
    if land.min() < 0.5 < land.max():
        ax.contour(x, y, land.T, levels=[0.5], colors=COAST_STYLE["color"], linewidths=COAST_STYLE["lw"])


def draw_tb(ax, field):
    """Binned brightness temperature (edges xe, ye, field tb [x, y]) as a colour mesh; returns the mesh."""
    cmap, norm, _ = tb_scale()
    return ax.pcolormesh(field["xe"], field["ye"], np.ma.masked_invalid(field["tb"]).T, cmap=cmap, norm=norm,
                         rasterized=True)


def draw_graticule(ax, L):
    """Dotted meridians and parallels of the map layers L."""
    lines = [xy for _, xy in L.meridians + L.parallels]
    ax.add_collection(LineCollection(lines, zorder=GRATICULE_ZORDER, **GRATICULE_STYLE))


def draw_domain(ax, F):
    """Dotted absorber inner edge of the model domain and, when the map has a margin, the domain outline."""
    shade_sponges_map(ax, F.model_xlim, F.model_ylim, F.sponge, **ABSORBER_STYLE)
    if F.margin_km:
        (x0, x1), (y0, y1) = F.model_xlim, F.model_ylim
        ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], **OUTLINE_STYLE)


def draw_map(ax, F, L, field, draw=draw_tb, coast=COAST_STYLE):
    """Map panel of the frame F with layers L: base map (coastline style coast), draw(ax, field) (default the brightness
    temperature), graticule, absorber edge and domain outline, limits and equal aspect; returns what draw returns."""
    draw_base(ax, L, coast)
    mesh = draw(ax, field)
    draw_graticule(ax, L)
    draw_domain(ax, F)
    ax.set_xlim(*F.xlim)
    ax.set_ylim(*F.ylim)
    ax.set_aspect("equal")
    return mesh


def set_degree_labels(ax, L, left, bottom, labelsize=TICK_FONTSIZE):
    """Degree ticks where the parallels cross the left and the meridians the bottom map edge; their labels only on the
    requested sides, in labelsize."""
    ax.set_yticks(L.left[0])
    ax.set_yticklabels(L.left[1])
    ax.set_xticks(L.bottom[0])
    ax.set_xticklabels(L.bottom[1])
    ax.tick_params(labelleft=left, labelbottom=bottom, labelsize=labelsize)


def satellite_marker(angle_deg):
    """Marker path of a simple satellite (body, nose, boom, two solar panels) pointing along +x, rotated by
    angle_deg."""
    verts, codes = [], []
    for x0, y0, x1, y1 in SATELLITE_RECTS:
        verts += [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
        codes += [MplPath.MOVETO, MplPath.LINETO, MplPath.LINETO, MplPath.LINETO, MplPath.CLOSEPOLY]
    verts += list(SATELLITE_NOSE) + [SATELLITE_NOSE[0]]
    codes += [MplPath.MOVETO, MplPath.LINETO, MplPath.LINETO, MplPath.CLOSEPOLY]
    return MarkerStyle(MplPath(verts, codes), transform=Affine2D().rotate_deg(angle_deg))


def draw_satellite(ax, pos, angle_deg, size_pt=SATELLITE_SIZE_PT, zorder=SATELLITE_ZORDER):
    """Satellite icon at pos (x, y or x, y, z) pointing at angle_deg (display angle, 0 = right, counter-clockwise)."""
    ax.plot(*[[c] for c in pos], marker=satellite_marker(angle_deg), ms=size_pt, mfc=SATELLITE_FACE, mec=SATELLITE_EDGE,
            mew=SATELLITE_MEW, ls="none", zorder=zorder)


def draw_ground_track(ax, track, F):
    """Ground track [km] of a satellite pass as a thin dashed line, the satellite icon at the middle of its part inside
    the map of F, pointing along the track."""
    ax.plot(track["x"], track["y"], zorder=GROUND_TRACK_ZORDER,
            path_effects=halo(GROUND_TRACK_HALO[1], GROUND_TRACK_HALO[0]), **GROUND_TRACK_STYLE)
    position = track_centre(track, (F.xlim, F.ylim))
    if position is not None:
        draw_satellite(ax, position[:2], position[2])


def label_panel(ax, letter, text):
    """Descriptive label in a round box top left and the bold circled letter top right, LABEL_PAD_PT inside the
    corners."""
    add_inset_label(ax, text, pad_pt=LABEL_PAD_PT, zorder=LABEL_ZORDER, fontsize=LABEL_FONTSIZE)
    add_panel_label(ax, letter, LABEL_PAD_PT, fontsize=None)


def smooth_cloud(cover, dx_km):
    """Cloud cover (1 where a column has cloud, NaN outside the data) smoothed over CLOUD_SMOOTH_KM on a grid of dx_km."""
    return smooth_nan(cover, CLOUD_SMOOTH_KM / dx_km)


def draw_cloud_edge(ax, x, y, cover):
    """Blue PMAP cloud edge: the CLOUD_LEVEL contour of the smoothed cover (masked where not finite) on x, y [km]."""
    ax.contour(x, y, np.ma.masked_invalid(cover), levels=[CLOUD_LEVEL], colors=MODEL_LINE_COLOR,
               linewidths=OUTLINE_LW, zorder=CLOUD_EDGE_ZORDER)


def line_handle(color):
    """Legend handle of an outline in the given colour."""
    return Line2D([], [], color=color, lw=OUTLINE_LW)
