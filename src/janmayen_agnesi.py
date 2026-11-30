import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyproj
import rasterio
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LightSource, Normalize, to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject
from rasterio.windows import from_bounds
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares

import cmaps
import plt_helper

sys.path.append(str(Path(__file__).resolve().parent / "envs-and-dems"))
from build_topo_janmayen import PROJ4

ON_JUPITER = Path("/e/project1/gwturb").is_dir()
BASE = Path("/e/project1/gwturb/binder5") if ON_JUPITER else Path("/work/bd0620/b309199")
DEM_FILE = BASE / "mapy/data/dems/cop90m_janmayen_3s.tif"
STYLE_FILE = BASE / "mapy/src/latex_default.mplstyle"
FIG_DIR = BASE / "mapy/data/figures"
OUT_STEM = "janmayen_agnesi"

DEM_READ_LONLAT = (-11.0, 70.4, -6.0, 71.6)
GRID_LCC_KM = (-27.0, 33.0, -24.0, 30.0)
DX_M = 90.0

R_FIT_KM = 15.0
R_SENSITIVITY_KM = (10.0, 15.0, 20.0)
RING_STEP_KM = 2.5
A0_M = 3000.0
TILT_STARTS_DEG = (0.0, 60.0, 120.0)
AZIMUTH_STEP_DEG = 5.0
RADIAL_BOUNDS = ((0.0, 100.0), (1.0e4, 5.0e4))
HALFWIDTH_BOUNDS = ((100.0,), (5.0e4,))
ELLIPTIC_BOUNDS = ((0.0, 100.0, 100.0, -360.0), (1.0e4, 5.0e4, 5.0e4, 360.0))
BELL_HWHM_FACTOR = np.sqrt(2.0 ** (2.0 / 3.0) - 1.0)
SECTION_AZIMUTH_NOTE = ("section through the summit at azimuth tilt_deg (counter-clockwise from east); "
                        "rms_section_m is the misfit along that section")
FIT_INFO = {
    "1": ("radial Agnesi", "orography.agnesi (amplitude = h0, halfwidth = a)", "primary fit"),
    "2": ("radial Agnesi, h0 = summit", "orography.agnesi (amplitude = h0, halfwidth = a)",
          "h0 fixed to the 90 m DEM maximum"),
    "3": ("elliptic Agnesi",
          "orography.double_agnesi_plateau mountain a (amplitude_a = h0, halfwidthx_a, "
          "halfwidthy_a, tilt_a); mountain b off: amplitude_b = 0 with halfwidthx_b = "
          "halfwidthy_b = 1 (any nonzero value; 0 gives NaN); plateau_height = 0",
          "tilt = angle from east (counter-clockwise) of the halfwidthx axis, halfwidthx >= "
          "halfwidthy; hwhm = sqrt(halfwidthx * halfwidthy)"),
    "4": ("3D bell", "none on dlr/real_cases; bell_miranda_james in Levante's PMAP-LES-shared only",
          "comparison only: h0 (1 + r^2/a^2)^-1.5, hwhm = a sqrt(2^(2/3) - 1)"),
    "5z": ("1D zonal section", "orography.agnesi (amplitude = h0, halfwidth = a)",
           "fit along y = 0 within R; rms_disk for the radial Agnesi with this h0, a"),
    "5m": ("1D meridional section", "orography.agnesi (amplitude = h0, halfwidth = a)",
           "fit along x = 0 within R; rms_disk for the radial Agnesi with this h0, a"),
    "6": ("1D widest section", "orography.agnesi (amplitude = h0, halfwidth = a)", SECTION_AZIMUTH_NOTE),
    "7": ("1D widest section, h0 = summit", "orography.agnesi (amplitude = h0, halfwidth = a)",
          SECTION_AZIMUTH_NOTE + "; h0 fixed to the 90 m DEM maximum; widest = largest a of this fit"),
}
SENSITIVITY_NOTE = "sensitivity of fit 1 to the fit radius R_fit_km"
PRINT_COLUMNS = ["fit", "role", "model", "R_fit_km", "h0_m", "a_m", "halfwidthx_m", "halfwidthy_m",
                 "tilt_deg", "hwhm_m", "rms_disk_m", "rms_zonal_m", "rms_meridional_m", "rms_section_m",
                 "n_disk"]

WINDOW_KM = (-36.0, 12.0, -32.0, 12.0)
SECTION_HALF_KM = 20.0
SECTION_TICKS_KM = (-15.0, -10.0, -5.0, 0.0, 5.0, 10.0, 15.0)
Z_TOP_M = 2400.0
Z_TICKS_M = (0.0, 1000.0, 2000.0)
SECTION_Z_TOP_M = 2700.0
VERT_EXAG = 4.0
VIEW_ELEV_AZIM = (32.0, -58.0)
BOX_ZOOM = 1.0
LABELPAD_3D_XY = 6.0
Z_LABEL_LIFT = 1.1
SUMMIT_NAME_LIFT_M = 300.0
SUMMIT_NAME_FONTSIZE = 9
LIGHT_AZ_ALT_DEG = (315.0, 40.0)
TERRAIN_CMAP = cmaps.get_terrain_cmap()
TERRAIN_LEVELS_M = np.arange(-50.0, 2450.0, 50.0)
TERRAIN_TICKS_M = np.arange(0.0, 2800.0, 400.0)
TERRAIN_CBAR_SHRINK = 0.8
TERRAIN_CBAR_ASPECT = 35.0
SEA_COLOR = "#dce9f5"
SECTION_COLOR = "black"
SECTION_STRIPE_HALF_PX = 1
SUMMIT_MARKER = {"marker": "^", "s": 30, "color": "black", "edgecolor": "white", "linewidths": 0.6}
DEM_FILL_COLOR = "0.85"
OUTSIDE_FIT_COLOR = "0.95"
CURVES = {
    "radial": {"color": "#b2182b", "ls": "-", "lw": 1.5, "label": "radial Agnesi"},
    "elliptic": {"color": "#2166ac", "ls": (0, (5, 2)), "lw": 1.3, "label": "elliptic Agnesi"},
    "section": {"color": "#1b7837", "ls": (0, (1, 1.2)), "lw": 1.7, "label": "1D section fit"},
}
LEGEND = {"loc": "upper left", "bbox_to_anchor": (0.0, 0.85), "fontsize": 9, "framealpha": 1.0,
          "handlelength": 2.2, "labelspacing": 0.3, "borderpad": 0.4}
SECTION_PANELS = ((True, "x / km", "zonal section, $y = 0$", "c"),
                  (False, "y / km", "meridional section, $x = 0$", "d"))
FIGSIZE_IN = (7.0, 6.1)
AX3D_RECTS = ((0.0, 0.513, 0.45, 0.487), (0.485, 0.513, 0.45, 0.487))
CBAR_SPAN_IN = (0.0, FIGSIZE_IN[0])
CBAR_Y0_IN = 3.05
SECTION_GRID = {"left": 0.095, "right": 0.985, "bottom": 0.074, "top": 0.413, "wspace": 0.05}
DPI = 300


def load_dem(dem_file, read_lonlat, grid_km, dx_m, proj):
    """dem_file heights in the lon/lat window read_lonlat, bilinear on a dx_m grid in projection proj over
    grid_km (x0, x1, y0, y1), north-up, sea and nodata -> 0 m; also the window peak (h, lon, lat)."""
    x0, x1, y0, y1 = (1e3 * v for v in grid_km)
    nx, ny = int(round((x1 - x0) / dx_m)), int(round((y1 - y0) / dx_m))
    h = np.full((ny, nx), np.nan, np.float32)
    with rasterio.open(dem_file) as src:
        win = from_bounds(*read_lonlat, transform=src.transform)
        src_h = src.read(1, window=win)
        src_tf = src.window_transform(win)
        reproject(src_h, h, src_transform=src_tf, src_crs=src.crs,
                  dst_transform=from_origin(x0, y1, dx_m, dx_m), dst_crs=proj,
                  resampling=Resampling.bilinear, dst_nodata=np.nan)
    row, col = np.unravel_index(np.argmax(src_h), src_h.shape)
    peak = (float(src_h[row, col]), *(src_tf * (col + 0.5, row + 0.5)))
    h = np.where(np.isfinite(h) & (h > 0.0), h, 0.0).astype(float)
    return h, x0 + dx_m * (np.arange(nx) + 0.5), y1 - dx_m * (np.arange(ny) + 0.5), peak


def cropped(x, y, field, bounds, pad_cells=0):
    """x, y and the (y, x) field cut to bounds (x0, x1, y0, y1), widened by pad_cells grid spacings."""
    px, py = pad_cells * abs(x[1] - x[0]), pad_cells * abs(y[1] - y[0])
    cols = (x >= bounds[0] - px) & (x <= bounds[1] + px)
    rows = (y >= bounds[2] - py) & (y <= bounds[3] + py)
    return x[cols], y[rows], field[np.ix_(rows, cols)]


def report_summit(h, x, y, iy0, ix0, peak):
    """Print the summit height and position on the 90 m grid and in the 3-arcsec mosaic."""
    lon, lat = pyproj.Proj(PROJ4)(x[ix0], y[iy0], inverse=True)
    print(f"[summit] 90 m grid maximum {h[iy0, ix0]:.1f} m at case-projection x = "
          f"{x[ix0] / 1e3:.2f} km, y = {y[iy0] / 1e3:.2f} km ({lat:.4f} N, {-lon:.4f} W)")
    print(f"[summit] GLO-90 3-arcsec mosaic maximum {peak[0]:.1f} m at {peak[2]:.4f} N, "
          f"{-peak[1]:.4f} W")


def print_rings(h, xs, ys):
    """Print land fraction and mean height on complete rings around the summit, the basis of R_FIT_KM."""
    r = np.hypot(*np.meshgrid(xs, ys)) / 1e3
    r_grid = min(-xs[0], xs[-1], ys[0], -ys[-1]) / 1e3
    edges = RING_STEP_KM * np.arange(np.floor(r_grid / RING_STEP_KM) + 1.0)
    print(f"[ring] complete rings to {edges[-1]:.1f} km (the nearest grid edge is {r_grid:.1f} km "
          f"from the summit)")
    for r0, r1 in zip(edges[:-1], edges[1:]):
        ring = (r >= r0) & (r < r1)
        print(f"[ring] {r0:4.1f}-{r1:4.1f} km: land {100.0 * np.mean(h[ring] > 0.0):5.1f} %, "
              f"mean h {h[ring].mean():7.1f} m")


def agnesi(x, y, h0, a):
    """PMAP orography.agnesi: h0 / (1 + r^2 / a^2), a = half-width at half maximum."""
    return h0 / (1.0 + (np.hypot(x, y) / a) ** 2)


def agnesi_elliptic(x, y, h0, halfwidthx, halfwidthy, tilt):
    """One mountain of PMAP orography.double_agnesi_plateau with plateau 0 (tilt in degrees)."""
    t = np.deg2rad(tilt)
    cx = (x * np.cos(t) + y * np.sin(t)) / halfwidthx
    cy = (y * np.cos(t) - x * np.sin(t)) / halfwidthy
    return h0 / (1.0 + cx ** 2 + cy ** 2)


def bell(x, y, h0, a):
    """3D bell h0 (1 + r^2 / a^2)^(-3/2), as bell_miranda_james in Levante's PMAP-LES-shared."""
    return h0 * (1.0 + (np.hypot(x, y) / a) ** 2) ** -1.5


def fit_masks(xs, ys, r_km):
    """Disk mask on the (y, x) grid and zonal/meridional section masks within r_km of the summit."""
    r_m = 1e3 * r_km
    return np.hypot(*np.meshgrid(xs, ys)) <= r_m, np.abs(xs) <= r_m, np.abs(ys) <= r_m


def disk(h, xs, ys, r_km):
    """Summit-centred x, y (m) and heights of all pixels within r_km of the summit."""
    X, Y = np.meshgrid(xs, ys)
    inside = fit_masks(xs, ys, r_km)[0]
    return X[inside], Y[inside], h[inside]


def fit(model, p0, bounds, x, y, h):
    """Least-squares fit of model(x, y, *p) to the heights h."""
    return least_squares(lambda p: model(x, y, *p) - h, p0, bounds=bounds)


def fit_fixed_h0(h0, x, y, heights):
    """Half-width a of the radial Agnesi with the amplitude fixed to h0, fitted to the heights at (x, y)."""
    return fit(lambda x, y, a: agnesi(x, y, h0, a), (A0_M,), HALFWIDTH_BOUNDS, x, y, heights).x[0]


def section(h, iy0, ix0, azimuth_deg, r_km):
    """Coordinate s (m, 0 at the summit) and bilinear DEM heights along the summit section at azimuth_deg
    (counter-clockwise from east), DX_M apart within r_km."""
    n = int(1e3 * r_km // DX_M)
    s = DX_M * np.arange(-n, n + 1)
    t = np.deg2rad(azimuth_deg)
    rows, cols = iy0 - s * np.sin(t) / DX_M, ix0 + s * np.cos(t) / DX_M
    return s, map_coordinates(h, [rows, cols], order=1)


def fit_section(h, iy0, ix0, azimuth_deg, r_km, h0=None):
    """Radial Agnesi [h0, a] fitted along the section at azimuth_deg (h0 free unless given) and its RMS."""
    s, heights = section(h, iy0, ix0, azimuth_deg, r_km)
    if h0 is None:
        p = fit_radial(s, 0.0, heights, h[iy0, ix0])
    else:
        p = np.array([h0, fit_fixed_h0(h0, s, 0.0, heights)])
    return p, rms(agnesi(s, 0.0, *p) - heights)


def widest_section(h, iy0, ix0, r_km):
    """Widest summit section (largest a with h0 = summit): azimuth, free [h0, a] and RMS, summit-height
    [h0, a] and RMS, and the scan as (azimuth, summit-height [h0, a], RMS) per azimuth."""
    scan = [(az, *fit_section(h, iy0, ix0, az, r_km, h[iy0, ix0]))
            for az in np.arange(0.0, 180.0, AZIMUTH_STEP_DEG)]
    azimuth, p_fixed, rms_fixed = max(scan, key=lambda entry: entry[1][1])
    return azimuth, *fit_section(h, iy0, ix0, azimuth, r_km), p_fixed, rms_fixed, scan


def fit_radial(xd, yd, hd, h_start):
    """Radial Agnesi with h0 and a free fitted to the heights hd at (xd, yd), started from h_start, A0_M."""
    return fit(agnesi, (h_start, A0_M), RADIAL_BOUNDS, xd, yd, hd).x


def normalise_ellipse(p):
    """Elliptic parameters with halfwidthx >= halfwidthy and tilt in [-90, 90) degrees."""
    h0, hx, hy, tilt = p
    if hx < hy:
        hx, hy, tilt = hy, hx, tilt + 90.0
    return np.array([h0, hx, hy, (tilt + 90.0) % 180.0 - 90.0])


def fit_all(h, xs, ys, iy0, ix0, r_km):
    """Fits 1-5 within r_km of the summit as {id: (model, parameters)}."""
    hs = h[iy0, ix0]
    xd, yd, hd = disk(h, xs, ys, r_km)
    ell = min((fit(agnesi_elliptic, (hs, A0_M, A0_M, t0), ELLIPTIC_BOUNDS, xd, yd, hd)
               for t0 in TILT_STARTS_DEG), key=lambda res: res.cost)
    a_fixed = fit_fixed_h0(hs, xd, yd, hd)
    return {
        "1": (agnesi, fit_radial(xd, yd, hd, hs)),
        "2": (agnesi, np.array([hs, a_fixed])),
        "3": (agnesi_elliptic, normalise_ellipse(ell.x)),
        "4": (bell, fit(bell, (hs, A0_M), RADIAL_BOUNDS, xd, yd, hd).x),
        "5z": (agnesi, fit_section(h, iy0, ix0, 0.0, r_km)[0]),
        "5m": (agnesi, fit_section(h, iy0, ix0, 90.0, r_km)[0]),
    }


def shape_columns(model, p):
    """Half-width columns of one fit, NaN where a column does not apply."""
    cols = dict.fromkeys(("a_m", "halfwidthx_m", "halfwidthy_m", "tilt_deg"), np.nan)
    if model is agnesi_elliptic:
        cols.update(halfwidthx_m=p[1], halfwidthy_m=p[2], tilt_deg=p[3], hwhm_m=np.sqrt(p[1] * p[2]))
    else:
        cols.update(a_m=p[1], hwhm_m=p[1] * (BELL_HWHM_FACTOR if model is bell else 1.0))
    return cols


def rms(residual):
    """Root-mean-square of a residual array."""
    return float(np.sqrt(np.mean(residual ** 2)))


def fit_rows(fits, h, xs, ys, iy0, ix0, r_km, role, note=None, sections=None):
    """Table rows with parameters and RMS misfits (disk, zonal and meridional sections).
    note replaces the FIT_INFO note of every row when given; sections maps a fit id fitted along a section
    to (azimuth_deg, rms_section_m), stored in tilt_deg and rms_section_m."""
    sections = sections or {}
    X, Y = np.meshgrid(xs, ys)
    inside, zon, mer = fit_masks(xs, ys, r_km)
    rows = []
    for key, (model, p) in fits.items():
        name, pmap, fit_note = FIT_INFO[key]
        res = model(X, Y, *p) - h
        columns = shape_columns(model, p)
        azimuth, rms_section = sections.get(key, (np.nan, np.nan))
        if key in sections:
            columns["tilt_deg"] = azimuth
        rows.append({"fit": key, "role": role, "model": name, "R_fit_km": r_km, "h0_m": p[0],
                     **columns, "rms_disk_m": rms(res[inside]),
                     "rms_zonal_m": rms(res[iy0, zon]), "rms_meridional_m": rms(res[mer, ix0]),
                     "rms_section_m": rms_section,
                     "n_disk": int(inside.sum()), "pmap_orography": pmap, "note": note or fit_note})
    return rows


def section_rows(h, xs, ys, iy0, ix0, r_km):
    """Table rows 6 and 7 (widest section) and one row per scanned azimuth for the summit-height fit."""
    azimuth, p_free, rms_free, p_fixed, rms_fixed, scan = widest_section(h, iy0, ix0, r_km)
    args = (h, xs, ys, iy0, ix0, r_km)
    rows = fit_rows({"6": (agnesi, p_free), "7": (agnesi, p_fixed)}, *args, "main",
                    sections={"6": (azimuth, rms_free), "7": (azimuth, rms_fixed)})
    for az, p, rms_az in scan:
        rows += fit_rows({"7": (agnesi, p)}, *args, "azimuth_scan", sections={"7": (az, rms_az)})
    return rows


def terrain_cbar_rect(x0_in, x1_in, y0_in):
    """(x0, y0, w, h) in inches of a horizontal terrain colourbar centred under the span x0_in..x1_in:
    TERRAIN_CBAR_SHRINK of the span long, TERRAIN_CBAR_ASPECT times longer than thick (dem_patagonia)."""
    length = TERRAIN_CBAR_SHRINK * (x1_in - x0_in)
    return (x0_in + x1_in - length) / 2.0, y0_in, length, length / TERRAIN_CBAR_ASPECT


def add_axes_in(fig, rect_in):
    """Axes at rect_in (x0, y0, w, h) given in inches."""
    w_in, h_in = fig.get_size_inches()
    x0, y0, w, h = rect_in
    return fig.add_axes((x0 / w_in, y0 / h_in, w / w_in, h / h_in))


def terrain_colorbar(fig, mappable, cax):
    """Horizontal terrain colourbar on cax in the dem_patagonia format: both ends extended, 400 m ticks."""
    cbar = fig.colorbar(mappable, cax=cax, orientation="horizontal", extend="both", ticks=TERRAIN_TICKS_M)
    cbar.ax.minorticks_off()
    cbar.set_label("height / m")
    return cbar


def terrain_colors(z_m, sea, norm):
    """Hillshaded terrain colours of a height field (m) under norm, sea pixels in SEA_COLOR."""
    rgb = LightSource(*LIGHT_AZ_ALT_DEG).shade(
        z_m, cmap=TERRAIN_CMAP, norm=norm, vert_exag=VERT_EXAG, dx=DX_M, dy=DX_M, blend_mode="soft")
    rgb[sea] = to_rgba(SEA_COLOR)
    return rgb


def draw_surface(ax, Xk, Yk, z_m, colors, window_km=WINDOW_KM, z_top_m=Z_TOP_M, z_ticks_m=Z_TICKS_M,
                 vert_exag=VERT_EXAG, zoom=BOX_ZOOM, elev_azim=VIEW_ELEV_AZIM, labelpad=LABELPAD_3D_XY,
                 z_label_lift=Z_LABEL_LIFT):
    """3D surface (x, y in km, height in m) with the view, exaggerated box aspect and axis styling (Jan Mayen
    defaults); the height label tops the z axis at the (x_max, y_max) corner."""
    ax.plot_surface(Xk, Yk, z_m, facecolors=colors, rstride=1, cstride=1, linewidth=0,
                    antialiased=False, shade=False, rasterized=True, zorder=1)
    ax.set_xlim(*window_km[:2])
    ax.set_ylim(*window_km[2:])
    ax.set_zlim(0.0, z_top_m)
    ax.set_zticks(z_ticks_m)
    ax.set_box_aspect((window_km[1] - window_km[0], window_km[3] - window_km[2],
                       vert_exag * z_top_m / 1e3), zoom=zoom)
    ax.view_init(*elev_azim)
    ax.set_facecolor("none")
    ax.grid(False)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((1.0, 1.0, 1.0, 0.0))
        axis.minorticks_off()
    ax.set_xlabel("x / km", labelpad=labelpad)
    ax.set_ylabel("y / km", labelpad=labelpad)
    ax.text(window_km[1], window_km[3], z_label_lift * z_top_m, "height / m", ha="center",
            va="bottom")


def section_profiles(h, xs, ys, iy0, ix0, fits, zonal):
    """Coordinate (km), DEM heights and fitted curves along the zonal or meridional summit section."""
    s = xs if zonal else ys
    keep = np.abs(s) <= 1e3 * SECTION_HALF_KM
    sx, sy = (s[keep], 0.0) if zonal else (0.0, s[keep])
    curves = {"radial": agnesi(sx, sy, *fits["1"][1]),
              "elliptic": agnesi_elliptic(sx, sy, *fits["3"][1]),
              "section": agnesi(sx, sy, *fits["5z" if zonal else "5m"][1])}
    return s[keep] / 1e3, h[iy0, keep] if zonal else h[keep, ix0], curves


def draw_section(ax, s_km, h_dem, curves, xlabel, label, letter):
    """DEM profile (grey fill, black outline) and fitted curves along one summit section, heights in m."""
    for lo, hi in ((-SECTION_HALF_KM, -R_FIT_KM), (R_FIT_KM, SECTION_HALF_KM)):
        ax.axvspan(lo, hi, color=OUTSIDE_FIT_COLOR, lw=0, zorder=0)
    ax.fill_between(s_km, 0.0, h_dem, color=DEM_FILL_COLOR, lw=0)
    ax.plot(s_km, h_dem, color="black", lw=0.8)
    for key, h_fit in curves.items():
        ax.plot(s_km, h_fit, **CURVES[key])
    ax.set_xlim(-SECTION_HALF_KM, SECTION_HALF_KM)
    ax.set_xticks(SECTION_TICKS_KM)
    ax.set_ylim(0.0, SECTION_Z_TOP_M)
    ax.set_yticks(TERRAIN_TICKS_M)
    ax.set_xlabel(xlabel)
    plt_helper.add_corner_label(ax, label)
    plt_helper.add_panel_label(ax, letter)


def plot_figure(h, xs, ys, iy0, ix0, fits):
    """2x2 figure: DEM and primary-fit 3D surfaces (a, b) above their shared terrain colourbar, zonal and
    meridional sections (c, d)."""
    fig = plt.figure(figsize=FIGSIZE_IN)
    xw, yw, dem = cropped(xs, ys, h, tuple(1e3 * v for v in WINDOW_KM))
    Xk, Yk = np.meshgrid(xw / 1e3, yw / 1e3)
    model, p1 = fits["1"]
    norm = Normalize(TERRAIN_LEVELS_M[0], TERRAIN_LEVELS_M[-1])
    half = (SECTION_STRIPE_HALF_PX + 0.5) * DX_M / 1e3
    stripes = (((np.abs(Yk) < half) & (np.abs(Xk) <= SECTION_HALF_KM))
               | ((np.abs(Xk) < half) & (np.abs(Yk) <= SECTION_HALF_KM)))
    colors = terrain_colors(dem, dem <= 0.0, norm)
    colors[stripes] = to_rgba(SECTION_COLOR)

    ax_a = fig.add_axes(AX3D_RECTS[0], projection="3d", computed_zorder=False)
    draw_surface(ax_a, Xk, Yk, dem, colors)
    ax_a.scatter([0.0], [0.0], [h[iy0, ix0]], depthshade=False, zorder=4, **SUMMIT_MARKER)
    ax_a.text(0.0, 0.0, h[iy0, ix0] + SUMMIT_NAME_LIFT_M, "Beerenberg", ha="center",
              va="bottom", fontsize=SUMMIT_NAME_FONTSIZE, zorder=5)
    plt_helper.add_corner_label(ax_a, f"GLO-90 DEM\nvertical exaggeration {VERT_EXAG:.0f}")
    plt_helper.add_panel_label(ax_a, "a")

    ax_b = fig.add_axes(AX3D_RECTS[1], projection="3d", computed_zorder=False)
    fit_m = model(1e3 * Xk, 1e3 * Yk, *p1)
    draw_surface(ax_b, Xk, Yk, fit_m, terrain_colors(fit_m, np.zeros_like(fit_m, bool), norm))
    plt_helper.add_corner_label(ax_b, "radial Agnesi\n" + rf"$h_0 = {p1[0]:.0f}\,\mathrm{{m}},"
                                      rf"\ a = {p1[1] / 1e3:.2f}\,\mathrm{{km}}$")
    plt_helper.add_panel_label(ax_b, "b")
    cax = add_axes_in(fig, terrain_cbar_rect(*CBAR_SPAN_IN, CBAR_Y0_IN))
    terrain_colorbar(fig, ScalarMappable(norm, TERRAIN_CMAP), cax)

    gs = fig.add_gridspec(1, 2, **SECTION_GRID)
    ax_c = fig.add_subplot(gs[0, 0])
    ax_d = fig.add_subplot(gs[0, 1], sharey=ax_c)
    for ax, (zonal, xlabel, label, letter) in zip((ax_c, ax_d), SECTION_PANELS):
        draw_section(ax, *section_profiles(h, xs, ys, iy0, ix0, fits, zonal), xlabel, label, letter)
    ax_c.set_ylabel("height / m")
    handles = [Patch(facecolor=DEM_FILL_COLOR, edgecolor="black", lw=0.8, label="DEM")]
    ax_c.legend(handles=handles + [Line2D([], [], **style) for style in CURVES.values()], **LEGEND)
    ax_d.tick_params(labelleft=False)
    return fig


def main():
    """Fit Agnesi shapes to Beerenberg, print and write the fit table, draw the figure."""
    plt.style.use(STYLE_FILE)
    h, x, y, peak = load_dem(DEM_FILE, DEM_READ_LONLAT, GRID_LCC_KM, DX_M, PROJ4)
    iy0, ix0 = np.unravel_index(np.argmax(h), h.shape)
    xs, ys = x - x[ix0], y - y[iy0]
    report_summit(h, x, y, iy0, ix0, peak)
    print_rings(h, xs, ys)
    fits = fit_all(h, xs, ys, iy0, ix0, R_FIT_KM)
    rows = fit_rows(fits, h, xs, ys, iy0, ix0, R_FIT_KM, "main")
    rows += section_rows(h, xs, ys, iy0, ix0, R_FIT_KM)
    for r_km in R_SENSITIVITY_KM:
        p = fit_radial(*disk(h, xs, ys, r_km), h[iy0, ix0])
        rows += fit_rows({"1": (agnesi, p)}, h, xs, ys, iy0, ix0, r_km, "R_sensitivity",
                         SENSITIVITY_NOTE)
    table = pd.DataFrame(rows)
    print(table[PRINT_COLUMNS].to_string(index=False, float_format=lambda v: f"{v:.1f}"))
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(FIG_DIR / f"{OUT_STEM}_fits.csv", index=False, float_format="%.1f")
    fig = plot_figure(h, xs, ys, iy0, ix0, fits)
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"{OUT_STEM}.{ext}", dpi=DPI)
    print(f"[out ] {FIG_DIR / OUT_STEM}.png/.pdf and {OUT_STEM}_fits.csv")


if __name__ == "__main__":
    main()
