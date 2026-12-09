import numpy as np

CAMERA_NX = 320
CAMERA_NY = 256
NEWTON_ITERATIONS = 12
OH_TRACK_STYLE = {"color": "yellow", "halo": "black", "lw": 2.4, "halo_lw": 4.0}
CAMERA_STYLE = {"color": "cyan", "halo": "black", "lw": 1.2, "halo_lw": 2.6}
OH_COAST_STYLE = {"color": "#ff5cff", "halo": "black", "lw": 1.1, "halo_lw": 2.1}
ICON_HALO_LW = 2.5
AIRCRAFT_FONTSIZE_MAP = 28
OH_CAMERAS = {
    "left": {
        "serial": 11910, "f": 280.713578, "cx": 162.635704, "cy": 136.161927, "k1": -0.11836380,
        "cam_to_body": (
            (0.999995628815, -0.000516140518, -0.002911348605),
            (-0.002639857233, -0.599342437361, -0.800488397125),
            (-0.001331730273, 0.800492583587, -0.599341180061),
        ),
    },
    "zenith": {
        "serial": 11912, "f": 280.129816, "cx": 171.418590, "cy": 135.773239, "k1": -0.12384047,
        "cam_to_body": (
            (-0.005878583622, -0.998328696453, 0.057491356675),
            (-0.999960198074, 0.006254595762, 0.006362570173),
            (-0.006711521583, -0.057451665508, -0.998325729213),
        ),
    },
    "right": {
        "serial": 11911, "f": 279.371147, "cx": 160.324845, "cy": 136.914069, "k1": -0.12143225,
        "cam_to_body": (
            (-0.999480005988, 0.031725996714, -0.005760100881),
            (0.014443816494, 0.600222962283, 0.799702301931),
            (0.028828697417, 0.799203263682, -0.600369094412),
        ),
    },
}


def pixel_grid():
    """Image coordinates (x, y) of every pixel centre, each (CAMERA_NY, CAMERA_NX), row 0 at the top."""
    return np.meshgrid(np.arange(CAMERA_NX, dtype=float), np.arange(CAMERA_NY, dtype=float))


def pixel_directions(cam, x, y):
    """Body-frame unit lines of sight (x forward, y starboard, z down) of the image coordinates x (column) and y (row,
    0 at the top of the stored image) of camera `cam` of OH_CAMERAS."""
    c = OH_CAMERAS[cam]
    xd, yd = (np.asarray(x, dtype=float) - c["cx"]) / c["f"], (np.asarray(y, dtype=float) - c["cy"]) / c["f"]
    rd = np.hypot(xd, yd)
    rn = rd.copy()
    for _ in range(NEWTON_ITERATIONS):
        rn = rn - (rn + c["k1"] * rn ** 3 - rd) / (1.0 + 3.0 * c["k1"] * rn ** 2)
    scale = np.divide(rn, rd, out=np.ones_like(rd), where=rd > 0.0)
    v = np.stack([xd * scale, yd * scale, np.ones_like(rd)], axis=-1) @ np.asarray(c["cam_to_body"]).T
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def pixel_coordinates(cam, directions):
    """Image coordinates x (column) and y (row) of body-frame directions (..., 3) seen by camera `cam`; NaN behind the
    camera and beyond the radius where the lens distortion folds back."""
    c = OH_CAMERAS[cam]
    v = np.asarray(directions, dtype=float) @ np.asarray(c["cam_to_body"])
    ahead = v[..., 2] > 0.0
    vz = np.where(ahead, v[..., 2], 1.0)
    xn, yn = v[..., 0] / vz, v[..., 1] / vz
    r2 = xn ** 2 + yn ** 2
    ok = ahead & ((c["k1"] >= 0.0) | (r2 < -1.0 / (3.0 * c["k1"])))
    d = 1.0 + c["k1"] * r2
    return (np.where(ok, c["cx"] + c["f"] * d * xn, np.nan), np.where(ok, c["cy"] + c["f"] * d * yn, np.nan))


def body_axes(heading, pitch):
    """Rows: the body axes forward, starboard, down in a local frame (x, y, up) for a heading [rad, counter-clockwise
    from +x] and a pitch [rad, nose up], without roll."""
    forward = np.array([np.cos(heading), np.sin(heading), 0.0])
    starboard = np.array([np.sin(heading), -np.cos(heading), 0.0])
    up = np.array([0.0, 0.0, 1.0])
    return np.stack([np.cos(pitch) * forward + np.sin(pitch) * up, starboard, np.sin(pitch) * forward - np.cos(pitch) * up])
