import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import contourpy
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.lines import Line2D
from matplotlib.transforms import Affine2D, IdentityTransform
from mpl_toolkits.mplot3d import proj3d

import earthcare as ec
import satellite_maps as sm

plt.style.use(Path(__file__).with_name("latex_default.mplstyle"))

FIGSIZE = (12.5, 12.6)
SCENE_RECTS = ((0.0, 0.5275, 1.0, 0.445), (0.0, 0.0575, 1.0, 0.445))
CBAR_AXES = ((0.07, 0.9577, 0.4, 0.01), (0.55, 0.9577, 0.4, 0.01))
RASTER_PX_PER_KM = 2.0
LABEL_STRIP_PX = 44.0
LABEL_ABOVE_KM = 0.9
SATELLITE_ABOVE_KM = 2.0
BOX_ABOVE_SATELLITE_KM = 1.0
HEIGHT_BOX_FRACTION = 0.33
EXAGGERATION_STEP = 5.0
VIEW_AZIMUTHS = (-45.0, 45.0, 135.0, -135.0)
SAT_ARROW_KM = 45.0
SAT_ARROW_OFFSET_KM = 20.0
SAT_DASH_STYLE = {"color": "k", "lw": 0.8, "ls": (0, (3, 2)), "zorder": 6}
ARROW_STYLE = {"arrowstyle": "-|>", "color": "k", "lw": 1.2, "shrinkA": 0, "shrinkB": 0}
SATELLITE_SIZE_PT = 26.0
SATELLITE_ZORDER = 7
CURTAIN_KW = {"rstride": 1, "cstride": 1, "shade": False, "antialiased": False, "linewidth": 0, "zorder": 2}
CURTAIN_LINE_ZORDER = 3
LEGEND_KW = {"loc": "lower left", "bbox_transform": IdentityTransform(), "fontsize": 8, "frameon": False,
             "handlelength": 1.5}
GRATICULE_LABEL_FONTSIZE = 8.0
GRATICULE_LABEL_OFFSET_PX = 6.0
SCALE_STYLE = {"color": "k", "lw": 0.8, "zorder": 6}
SCALE_LABEL_FONTSIZE = 8.0
SCALE_TITLE_ABOVE_KM = 1.4
SCENE_SUFFIX = " | height $\\times${:g}"


def plane_affine(ax):
    """Affine map from plane (x, y) [km] at height 0 to figure pixels under the orthographic projection of ax."""
    proj = ax.get_proj()
    pts = [ax.transData.transform(proj3d.proj_transform(x, y, 0.0, proj)[:2])
           for x, y in ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0))]
    return Affine2D(np.array([[pts[1][0] - pts[0][0], pts[2][0] - pts[0][0], pts[0][0]],
                              [pts[1][1] - pts[0][1], pts[2][1] - pts[0][1], pts[0][1]], [0.0, 0.0, 1.0]]))


def project(ax, x, y, z=0.0):
    """Figure pixel position of the 3D point (x, y, z) [km]."""
    return ax.transData.transform(proj3d.proj_transform(x, y, z, ax.get_proj())[:2])


def raster_dpi(affine):
    """Raster dpi at which one point in the raster is one point on the figure, from the mean screen scale of the
    plane axes."""
    m = affine.get_matrix()
    return ec.FIG_DPI * RASTER_PX_PER_KM / np.mean((np.hypot(m[0, 0], m[1, 0]), np.hypot(m[0, 1], m[1, 1])))


def raster_map(D, flat_map, scene, dpi):
    """RGBA image of the flat map of a scene over the map box, drawn by flat_map(ax, D, scene) at the given dpi."""
    box = D.box
    fig = plt.figure(figsize=((box[1] - box[0]) * RASTER_PX_PER_KM / dpi, (box[3] - box[2]) * RASTER_PX_PER_KM / dpi),
                     dpi=dpi)
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    flat_map(ax, D, scene)
    ax.set_axis_off()
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba()).copy()
    plt.close(fig)
    return img


def contour_segments(x, y, field, level):
    """Contour lines of field [y, x] at level as a list of (x, y) arrays."""
    return [(seg[:, 0], seg[:, 1]) for seg in contourpy.contour_generator(x, y, field).lines(level)]


def default_azimuth(sec):
    """Of VIEW_AZIMUTHS the one that looks most nearly across the section, from the south on a tie."""
    theta = np.arctan2(sec.ty.sum(), sec.tx.sum())
    return max(VIEW_AZIMUTHS, key=lambda a: (round(abs(np.sin(np.radians(a) - theta)), 6), -np.sin(np.radians(a))))


def front_edges(D, azim):
    """The map edges nearest the viewer at azimuth azim: x of the edge along y, y of the edge along x [km]."""
    a = np.radians(azim)
    return D.box[1] if np.cos(a) > 0 else D.box[0], D.box[3] if np.sin(a) > 0 else D.box[2]


def draw_edge_labels(under, ax, D, azim):
    """Degree labels of the parallels and meridians where they cross the front edges of the flat map."""
    x_edge, y_edge = front_edges(D, azim)
    parallels = sm.edge_labels(D.layers.parallels, 0, x_edge, D.box[2:], "NS")
    meridians = sm.edge_labels(D.layers.meridians, 1, y_edge, D.box[:2], "EW")
    sign_x, sign_y = np.sign(x_edge - np.mean(D.box[:2])), np.sign(y_edge - np.mean(D.box[2:]))
    for y, text in zip(*parallels):
        px, py = project(ax, x_edge, y)
        under.text(px + sign_x * GRATICULE_LABEL_OFFSET_PX, py, text, ha="left" if sign_x > 0 else "right",
                   va="center", fontsize=GRATICULE_LABEL_FONTSIZE)
    for x, text in zip(*meridians):
        px, py = project(ax, x, y_edge)
        under.text(px, py + sign_y * GRATICULE_LABEL_OFFSET_PX, text, ha="center", va="bottom" if sign_y > 0 else "top",
                   fontsize=GRATICULE_LABEL_FONTSIZE)


def scale_corner(ax, D):
    """Map corner (x, y) [km] that is left-most on the figure."""
    return min(((x, y) for x in D.box[:2] for y in D.box[2:]), key=lambda q: project(ax, *q)[0])


def draw_height_scale(ax, D):
    """Vertical height scale in true km at the left-most corner of the flat map."""
    x0, y0 = scale_corner(ax, D)
    ticks = D.height_ticks
    ax.plot((x0, x0), (y0, y0), (0.0, ticks[-1]), **SCALE_STYLE)
    for h in ticks:
        ax.text(x0, y0, h, f"{h:.0f}", ha="right", va="center", fontsize=SCALE_LABEL_FONTSIZE, zorder=6)
    ax.text(x0, y0, ticks[-1] + SCALE_TITLE_ABOVE_KM, "height / km", ha="center", va="bottom",
            fontsize=SCALE_LABEL_FONTSIZE, zorder=6)


def draw_curtain_3d(ax, D, z):
    """Reflectivity curtain standing on the section line, transparent where there is no echo."""
    cmap, norm, _ = ec.z_scale()
    shown = ec.above_clutter(z, D.grid, D.clutter)
    rgba = cmap(norm(np.nan_to_num(shown, nan=norm.vmin)))
    rgba[..., 3] = np.isfinite(shown)
    shape = rgba.shape[:2]
    ax.plot_surface(np.broadcast_to(D.sec.x[:, None], shape), np.broadcast_to(D.sec.y[:, None], shape),
                    np.broadcast_to(D.grid[None, :] / 1e3, shape), facecolors=rgba, **CURTAIN_KW)


def draw_curtain_lines(ax, D):
    """Radar and model echo outlines and the good lidar cloud tops on the curtain plane."""
    sec = D.sec
    for mask, color in zip(D.masks, (ec.OBS_LINE_COLOR, ec.MODEL_LINE_COLOR)):
        for sx, sh in contour_segments(sec.dist, D.grid / 1e3, mask.T, ec.ECHO_LEVEL):
            ax.plot(np.interp(sx, sec.dist, sec.x), np.interp(sx, sec.dist, sec.y), sh, color=color, lw=ec.OUTLINE_LW,
                    zorder=CURTAIN_LINE_ZORDER)
    ax.plot(np.interp(D.lidar_x, sec.dist, sec.x), np.interp(D.lidar_x, sec.dist, sec.y), D.lidar_h / 1e3,
            **ec.LIDAR_STYLE)


def add_satellite(ax, D, height_km):
    """Satellite icon at height_km above its section ray with a dashed drop line and an arrow along the flight
    direction."""
    sec, k = D.sec, D.satellite
    x, y, tx, ty = sec.x[k], sec.y[k], sec.tx[k], sec.ty[k]
    ax.plot((x, x), (y, y), (0.0, height_km), **SAT_DASH_STYLE)
    a0 = (x + SAT_ARROW_OFFSET_KM * tx, y + SAT_ARROW_OFFSET_KM * ty, height_km)
    a1 = (x + (SAT_ARROW_OFFSET_KM + SAT_ARROW_KM) * tx, y + (SAT_ARROW_OFFSET_KM + SAT_ARROW_KM) * ty, height_km)
    ends = [proj3d.proj_transform(*q, ax.get_proj())[:2] for q in (a0, a1)]
    ax.annotate("", xy=ends[1], xytext=ends[0], arrowprops=ARROW_STYLE, zorder=6)
    p0, p1 = project(ax, x, y, height_km), project(ax, x + tx, y + ty, height_km)
    sm.draw_satellite(ax, (x, y, height_km), np.degrees(np.arctan2(p1[1] - p0[1], p1[0] - p0[0])), SATELLITE_SIZE_PT,
                      zorder=SATELLITE_ZORDER)


def scene_bounds(ax, D, top_km):
    """Left, right, bottom and top figure pixels of the flat map corners, of the height top_km above both ends of the
    section and of the height scale's title with LABEL_ABOVE_KM above it."""
    sec = D.sec
    corner = scale_corner(ax, D)
    pts = [project(ax, x, y) for x in D.box[:2] for y in D.box[2:]]
    pts += [project(ax, sec.x[k], sec.y[k], top_km) for k in (0, -1)]
    pts.append(project(ax, *corner, D.height_ticks[-1] + SCALE_TITLE_ABOVE_KM + LABEL_ABOVE_KM))
    xs, ys = zip(*pts)
    return min(xs), max(xs), min(ys), max(ys)


def add_scene_label(fig, ax, D, top_km, letter, text):
    """Label box and letter in a strip just above the scene, spanning the horizontal extent of the flat map."""
    x0, x1, _, top = scene_bounds(ax, D, top_km)
    w, h = fig.get_size_inches() * fig.dpi
    strip = fig.add_axes((x0 / w, top / h, (x1 - x0) / w, LABEL_STRIP_PX / h))
    strip.set_axis_off()
    sm.label_panel(strip, letter, text)


def make_scene(fig, under, rect, D, flat_map, scene, view, zmax_km, exaggeration):
    """One 3D scene: the flat map raster on the underlay, the standing curtain of the scene and the outlines in the 3D
    axes; returns the axes."""
    elev, azim, zoom = view
    box = D.box
    ax = fig.add_axes(rect, projection="3d")
    ax.set_proj_type("ortho")
    ax.patch.set_visible(False)
    ax.computed_zorder = False
    ax.set_xlim(*box[:2])
    ax.set_ylim(*box[2:])
    ax.set_zlim(0.0, zmax_km)
    ax.set_box_aspect((box[1] - box[0], box[3] - box[2], zmax_km * exaggeration), zoom=zoom)
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    fig.draw_without_rendering()
    affine = plane_affine(ax)
    img = raster_map(D, flat_map, scene, raster_dpi(affine))
    under.imshow(img, extent=box, origin="upper", transform=affine + under.transData, interpolation="bilinear",
                 zorder=1)
    draw_edge_labels(under, ax, D, azim)
    draw_curtain_3d(ax, D, (D.z_obs, D.z_mod)[scene])
    draw_curtain_lines(ax, D)
    draw_height_scale(ax, D)
    return ax


def draw_figure(D, path, flat_map):
    """The 3D twin: flat maps with the standing curtains, EarthCARE (a) above the model (b), drawn with
    flat_map(ax, D, scene) for the maps."""
    elev, azim, zoom = D.view
    view = (elev, default_azimuth(D.sec) if azim is None else azim, zoom)
    sat_km = D.height_km + SATELLITE_ABOVE_KM
    zmax_km = sat_km + BOX_ABOVE_SATELLITE_KM
    exaggeration = D.exaggeration or max(EXAGGERATION_STEP, EXAGGERATION_STEP * round(
        HEIGHT_BOX_FRACTION * (D.box[1] - D.box[0]) / zmax_km / EXAGGERATION_STEP))
    tops = D.label_top_km or (sat_km + LABEL_ABOVE_KM, D.content_top_km + LABEL_ABOVE_KM)
    fig = plt.figure(figsize=FIGSIZE, dpi=ec.FIG_DPI)
    under = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    under.set_xlim(0.0, FIGSIZE[0] * ec.FIG_DPI)
    under.set_ylim(0.0, FIGSIZE[1] * ec.FIG_DPI)
    under.set_axis_off()
    suffix = SCENE_SUFFIX.format(exaggeration)
    axes = []
    for scene, (letter, text) in enumerate((("a", D.texts.scene_obs), ("b", D.texts.scene_model))):
        ax = make_scene(fig, under, SCENE_RECTS[scene], D, flat_map, scene, view, zmax_km, exaggeration)
        add_scene_label(fig, ax, D, tops[scene], letter, text + suffix)
        axes.append(ax)
    add_satellite(axes[0], D, sat_km)
    left, _, bottom, _ = scene_bounds(axes[0], D, tops[0])
    fig.legend([Line2D([], [], **ec.TRACK_STYLE), Line2D([], [], color=ec.SECTION_COLOR, lw=ec.SECTION_LW)]
               + [Line2D([], [], color=c, lw=ec.OUTLINE_LW) for c in (ec.MODEL_LINE_COLOR, ec.MODEL_LINE_COLOR,
                                                                    ec.OBS_LINE_COLOR)]
               + [Line2D([], [], **ec.LIDAR_STYLE)],
               ["EarthCARE track", "section (curtains)", D.texts.cloud_edge, D.texts.model_line, "CPR",
                "ATLID lidar cloud top"], bbox_to_anchor=(left, bottom), **LEGEND_KW)
    tb_cmap, tb_norm, tb_ticks = sm.tb_scale()
    z_cmap, z_norm, z_ticks = ec.z_scale()
    fig.colorbar(cm.ScalarMappable(tb_norm, tb_cmap), cax=fig.add_axes(CBAR_AXES[0]), orientation="horizontal",
                 ticklocation="top", ticks=tb_ticks, extend="both", label=sm.TB_LABEL)
    fig.colorbar(cm.ScalarMappable(z_norm, z_cmap), cax=fig.add_axes(CBAR_AXES[1]), orientation="horizontal",
                 ticklocation="top", ticks=z_ticks, extend="both", label=ec.Z_LABEL)
    fig.savefig(path, dpi=ec.FIG_DPI)
    plt.close(fig)
