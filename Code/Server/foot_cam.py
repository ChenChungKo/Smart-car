#!/usr/bin/env python3
"""Where things meet the floor, seen by the gimbal USB camera: the obstacle sensor.

The ultrasonic misses a block that covers only the edge of the lane (its beam passes beside it, or the echo is thrown
away by a slanted face). The camera sees the block from half a metre away. In every image column, the lowest pixel
that is not floor is where something meets the floor; where the camera is on the car (car_nav.json "gimbal_tags", the
mount solved from the wall tags) and the fisheye calibration turn that pixel into a floor point in the car frame
(x forward, y left).

What is floor is judged against the floor of the same picture (`FootCamera.scene`), not against fixed colours:
- colour as the distance from the floor's own colour in log(R/G), log(B/G). The camera's automatic white balance and
  exposure change with what fills the picture (a blue wall up close turns the floor orange); they shift every pixel
  alike, so the distance stays.
- brightness as a share of the bare floor's at that pixel, a smooth surface fitted to the floor (lamps, lens), and
  no darker than the floor reached from the frame bottom (a big grey face must not drag the floor down to its own);
Then each column is read from the bottom up (`_column_foot`):
- a shadow is floor with less light: same colour, 0.3-0.85 of the brightness, fading at its edge;
- a mirror image on the glossy floor is floor plus a share of the thing's picture: less colour than the thing;
- so the foot is the lowest row that is as unlike the floor as the thing's own face is, and it is an edge;
- a dark stretch counts as a thing if it stands up (a flat one is a shadow, a stain, a sticker), and under a coloured
  thing only if it is black, evenly grey with floor below it, or reaches above the horizon (no shadow does);
- a wall tag and its sheet stand, though white paper has the floor's colour;
- a face that fades into the frame bottom with no edge has its foot below the picture: the column gives a `close`
  point, the nearest floor seen there, "something at least this near".
`outlines` groups the feet into things (walls by the arena's edge, obstacles, things too near) with their outlines;
`cross_check` compares two views taken from two places: a foot is one point of the floor in both, the end of a mirror
image is not.

Measured on saved looks by tools/foot_eval.py (against the ultrasonic and the known walls), tools/foot_parallax.py
(two views) and drawn by tools/foot_show.py. Used by patrol/sensing.py, route_follow.py, lane_scan.py. Opening the
camera is `GimbalFeed`; one USB camera at a time works, three at once drop out.
"""

from __future__ import annotations

import json
import math
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from gimbal_mount import car_T_camera

SERVER = Path(__file__).resolve().parent
CALIB_DIR = SERVER / "calibration_patterns" / "captures" / "gimbal"
HARDWARE_PATH = SERVER / "camera_hardware.json"
WIDTH, HEIGHT = 640, 480
MIN_LIT = 40.0         # V under which a pixel's colour is not trusted (and is not used to find the floor)
BLUE_ONLY = 0.10       # log(B/R) of the least blue colour in view: above this even that is foam, no floor is seen
FLOOR_CHROMA = 0.08    # log-colour distance from the floor's colour within which a lit pixel can be floor
CHROMA_T = 0.12        # farther than this from the floor's colour is a coloured thing (foam: 0.35-0.55)
FLOOR_PEAK = 0.30      # _own_colour
STEP_SHARE = 0.25      # the foot is an edge: across it the face's colour or darkness changes by this share at least
TAG_PAPER = 1.45       # the sheet a wall tag is printed on, as a multiple of the tag's side
COLOUR_SHARE = 0.5     # a row with this share of the face's colour still is the face (a mirror image has less)
DARK_RATIO = 0.70      # darker than this share of the bare floor at that pixel is a candidate
BLACK_RATIO = 0.20     # darker than this is a black face: no shadow here is (the deepest are 0.3 of the floor)
FACE_RATIO = 0.40      # an evenly dark stretch under this, with floor below it, is a grey face
EVEN_FACE = 0.10       # ... evenly: three quarters of it within this of its darkest
MIN_RISE = 0.5         # a candidate must stand this share of the way to the horizon (5 cm at 0.5)
FLOOR_SHARE = 0.75     # the floor of a stop: this share of its pictures' floor fits lie below it (a corner hides half)
FLOOR_DROP = 0.6       # a picture's floor fit darker than this share of the floor already known is a face up close
SHADOW_NOISE = 0.03    # share of the floor's brightness the face of a foam block varies by
SHADOW_SHARE = 0.10    # within this share of the way from the face to the floor a row still is the face
FACE_WINDOW = 12       # rows above a row that tell whether it is as dark as the face (a shadow is lighter and fades)
TILT_SD_DEG = 1.0      # tilt_from_tags: the IMU's tilt is kept to within about this (flat stops 0.5-0.6 deg off the tags; the ramp)
TILT_PRIOR_PX = 2.0    # ... a TILT_SD_DEG off it costs as much as this many px of one tag corner (as aruco_localizer)
EDGE_DROP = 0.75       # going up a column, darker than this share of the brightest of the EDGE_ROWS below is an edge
EDGE_ROWS = 5          # ... the lamps' light and a wall's mirror image dim the floor slower; a thing's foot does not
LONE_COLUMNS, LONE_ROWS = 3, 14   # a foot needs two more within this many scanned columns and rows of it
COLUMN_STEP = 4
VIEW_DEG = 40.0       # use columns this far off the camera axis; the fisheye edge is the least accurate
SHADING_FILE = "colour_shading.npz"     # a fixed camera's lens: how far its floor is off in log(R/G), log(B/G), per pixel (tools/front_body.py)
BODY_ROWS_FILE = "body_rows.json"   # per pixel column of a fixed camera, the lowest row that is not the car itself
WALL_BAND_M = 0.05     # feet this near the arena's edge (or beyond it) are a wall's
LABEL_RANGE_M = 0.80   # outlines nearer than this get their range written under them
MAX_RANGE_M = 0.50     # beyond this a degree of tilt is over 4 cm and the points get sparse


def _own_colour(chroma: np.ndarray) -> float:
    """How far from its own colour the floor of a picture goes: up to where the peak of the colour distances round it has come
    down to FLOOR_PEAK of its height. Out of white balance the peak itself is wide. What comes after it is something else: a light
    blue ramp up close (a smear of 0.1-0.4) was counted as the floor's variation and raised the limit that should have told it
    (0.2-0.4 instead of 0.12)."""
    hist, _ = np.histogram(chroma, bins=40, range=(0.0, 0.4))
    hist = np.convolve(hist, [1, 2, 3, 2, 1], mode="same")
    top = int(np.argmax(hist[:5]))
    low = np.flatnonzero(hist[top:] < FLOOR_PEAK * hist[top])
    return 0.01 * (top + int(low[0])) if len(low) else math.inf


def _share(values: np.ndarray, q: float) -> float:
    """The value below which the share q of them lie (np.percentile is ten times slower on these short runs)."""
    i = int(q * (len(values) - 1))
    return float(np.partition(values, i)[i])


def _step(values: np.ndarray, at: int, end: int) -> float:
    """How much more of `values` there is just above row `at` than just below it.

    Below is rows at+2..at+7 whatever they are: the shadow under the thing, or the floor when the foot is the last row
    of the dark stretch (`end`). Stopping at `end` left nothing to compare with there, and a wall with a clean foot was
    taken for a shadow."""
    below = values[at + 2:max(end, at + 7) + 1][:6]
    if len(below) == 0:
        return 0.0
    return float(values[max(at - 5, 0):at].mean() - below.mean()) if at > 0 else 0.0


def _from_bottom(y: np.ndarray, floor: np.ndarray, end: np.ndarray | None = None) -> np.ndarray:
    """The floor pixels reached from the frame bottom going up each column, before the first edge.

    The car stands on the floor, so the bottom of the picture is floor (or a face up close, which `scene` deals with);
    up the column it goes on until something stands on it. Where a thing stands, its foot is an edge: the face is darker
    by EDGE_DROP within EDGE_ROWS rows. The lamps' light dims the floor too, but slowly. A column whose bottom rows are
    not floor (foam up close) gives nothing; two rows that are not floor stop it (a stain of one row does not).
    end: per column the lowest row that shows the scene (the car's own body below it); the frame bottom by default."""
    h = len(y)
    rows = np.arange(h)[:, None]
    if end is None:
        end = np.full(y.shape[1], h - 1)
    car = rows > end[None, :]
    pad = np.vstack([np.where(car, 0, y), np.zeros((EDGE_ROWS, y.shape[1]), y.dtype)])
    above = np.lib.stride_tricks.sliding_window_view(pad[1:], EDGE_ROWS, axis=0)[:h].max(axis=2)
    edge = y < EDGE_DROP * above
    edge[rows > end[None, :] - EDGE_ROWS] = False                # nothing below to compare with
    held = floor.copy()
    held[:-1] |= floor[1:]                                      # one row that is not floor is a stain
    held[1:] |= floor[:-1]
    ok = (held & ~edge) | car
    reached = np.cumprod(ok[::-1], axis=0)[::-1].astype(bool)
    return reached & floor


def _face_bottom(below: np.ndarray, darkest: float, tol: float) -> int:
    """Index of the lowest row of a dark stretch that is still the thing's face, not the shadow under it.

    A face is as dark as the rows just above it: a big face near the lamp is lit unevenly (a wall 15 cm away goes from
    0.33 of the floor at its top to 0.39 at its foot), so its darkest row is no measure of its foot. A shadow under it
    is lighter than the face just above and fades out, or lies evenly on the floor far lighter than the face (a black
    block's shadow, 0.5 under 0.1). So the foot is the lowest row as dark as its FACE_WINDOW rows above that is still
    within EVEN_FACE of the darkest (an evenly grey face); or the lowest row as dark as the darkest."""
    rows = np.flatnonzero(below <= darkest + tol)
    foot = int(rows[-1])
    face = darkest + max(tol, EVEN_FACE)
    for j in range(len(below) - 1, foot, -1):
        if below[j] <= face and j >= 3 and below[j] <= below[max(j - FACE_WINDOW, 0):j].min() + tol:
            return j
    return foot


def rot_z(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def car_from_camera(mount: dict) -> np.ndarray:
    """Car frame x forward, y left, z up. OpenCV camera x right, y down, z forward."""
    pitch = math.radians(float(mount["pitch_deg"]))
    forward = np.array([math.cos(pitch), 0.0, -math.sin(pitch)])
    right = np.array([0.0, -1.0, 0.0])
    down = np.array([-math.sin(pitch), 0.0, -math.cos(pitch)])
    rotation = rot_z(math.radians(float(mount.get("yaw_deg", 0.0)))) @ np.column_stack([right, down, forward])
    out = np.eye(4)
    out[:3, :3] = rotation
    out[:3, 3] = [mount["x_m"], mount.get("y_m", 0.0), mount["z_m"]]
    return out


@dataclass
class Scene:
    """The scanned columns of one frame against its floor (HEIGHT x columns)."""
    chroma: np.ndarray      # how far the colour is from the floor's (log R/G, log B/G), 0 for unlit pixels
    ratio: np.ndarray       # brightness as a share of the bare floor's at that pixel
    green: np.ndarray       # how much greener than the floor
    neutral: tuple          # the floor's (log R/G, log B/G) in this frame
    level: float            # the floor's brightness
    floor_seen: bool        # False: no floor in the frame, the last frame's floor was used
    coloured_from: float = 0.12     # chroma from which a pixel is a coloured thing in this frame
    tag: np.ndarray | None = None   # where a wall tag or its sheet is


@dataclass
class FootView:
    """One frame at one gimbal angle: foot points and the conservative 'at least this near' points."""
    pan: float
    cols: np.ndarray
    rows: np.ndarray
    points: np.ndarray      # (N, 2) car-frame floor points of the foot line, NaN where not seen
    close: np.ndarray       # (M, 2) nearest visible floor under columns whose foam reaches the frame bottom
    usable: np.ndarray      # which columns are inside VIEW_DEG
    frame: np.ndarray | None = None
    tops: np.ndarray | None = None      # per column, the top row of the thing whose foot it is
    kinds: np.ndarray | None = None     # per column, 1 = coloured thing, 2 = grey / black thing, 0 = nothing
    scene: Scene | None = None


class FootCamera:
    def __init__(self, car: dict, camera: str = "gimbal"):
        """camera: "gimbal" (the USB camera on the pan servo), or a fixed CSI camera of car_nav.json "camera_mounts"
        ("front"): its own fisheye calibration, its mount solved from the tags (tools/solve_mounts.py), the columns as
        far off its axis as car_nav.json "max_off_axis_deg" (the calibration's reach), and per column the lowest row
        that is not the car's own body (BODY_ROWS_FILE, tools/front_body.py)."""
        self.camera = camera
        folder = CALIB_DIR if camera == "gimbal" else CALIB_DIR.parent / camera
        self.k = np.load(folder / "camera_0_K.npy").astype(np.float64)  # calibrated at 640 x 480
        self.d = np.load(folder / "camera_0_D.npy").astype(np.float64).reshape(-1, 1)[:4]
        self.geometry = {"pivot_x_m": 0.08, "radius_m": 0.02, "z_m": 0.10, "pitch_deg": 0.0,
                         **car.get("gimbal_camera", {})}
        self.tag_mount = car.get("gimbal_tags")
        self.fixed = None if camera == "gimbal" else car_from_camera(car["camera_mounts"][camera])
        self.view_deg = VIEW_DEG if camera == "gimbal" else float(car.get("max_off_axis_deg", 55.0))
        self.columns = np.arange(COLUMN_STEP // 2, WIDTH, COLUMN_STEP)
        self.end = np.full(len(self.columns), HEIGHT - 1)      # per column the lowest row of the scene
        self.shading = None
        if camera != "gimbal" and (folder / SHADING_FILE).exists():
            with np.load(folder / SHADING_FILE) as s:
                self.shading = (s["u"], s["v"])
        self.blue_only = BLUE_ONLY     # a camera's colours are its own: the front CSI shows the floor bluer (0.0-0.3)
        body = folder / BODY_ROWS_FILE
        if camera != "gimbal" and body.exists():
            seen = json.loads(body.read_text(encoding="utf-8"))
            self.end = np.asarray(seen["rows"])[self.columns]
            self.blue_only = float(seen.get("blue_only", BLUE_ONLY))
        self.grid_rows = np.arange(HEIGHT, dtype=np.float32)[:, None]
        self.valid = self.grid_rows <= self.end[None, :]
        if self.fixed is not None:
            self.valid &= self._off_axis() <= self.view_deg      # the bottom middle of the front CSI is 90 deg off
            low = np.where(self.valid.any(axis=0), HEIGHT - 1 - np.argmax(self.valid[::-1], axis=0), -1)
            self.end = np.minimum(self.end, low)
            self.valid = self.grid_rows <= self.end[None, :]
            self.valid &= self._off_axis() <= self.view_deg
        self.angles = self._column_angles()
        self.horizon = self._horizon_rows()
        gx, gy = np.meshgrid(self.columns / WIDTH, np.arange(HEIGHT) / HEIGHT)
        gx, gy = gx.ravel(), gy.ravel()
        self.basis = np.column_stack([np.ones_like(gx), gx, gy, gx * gx, gx * gy, gy * gy]).astype(np.float32)
        self.tag_finder = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), cv2.aruco.DetectorParameters())
        self.memory = ((0.0, 0.0), 150.0)          # the floor of the last frame that showed one: colour, brightness
        self.reference = None                      # the floor's brightness at this stop (floor_reference), None while moving

    # ---- geometry ---------------------------------------------------------

    def pose(self, pan_deg: float) -> np.ndarray:
        """Camera frame in the car frame at this pan: the mount solved from the wall tags (car_nav.json "gimbal_tags",
        gimbal_mount.py) when there is one, so that tags and feet are seen by one and the same camera. A fixed camera
        is where it is whatever the pan."""
        if self.fixed is not None:
            return self.fixed
        if self.tag_mount is not None:
            return car_T_camera(self.tag_mount, pan_deg)
        g = self.geometry
        yaw = math.radians(pan_deg)
        return car_from_camera({"x_m": g["pivot_x_m"] + g["radius_m"] * math.cos(yaw), "y_m": g["radius_m"] * math.sin(yaw),
                                "z_m": g["z_m"], "yaw_deg": pan_deg, "pitch_deg": g["pitch_deg"]})

    def mount(self, pan_deg: float) -> dict:
        """Where the lens is over the floor (car frame)."""
        t = self.pose(pan_deg)
        return {"x_m": float(t[0, 3]), "y_m": float(t[1, 3]), "z_m": float(t[2, 3]), "yaw_deg": pan_deg}

    def rays(self, pixels: np.ndarray) -> np.ndarray:
        pts = np.asarray(pixels, np.float64).reshape(-1, 1, 2)
        norm = cv2.fisheye.undistortPoints(pts, self.k, self.d).reshape(-1, 2)
        return np.column_stack([norm, np.ones(len(norm))])

    def project(self, pixels: np.ndarray, pan_deg: float, tilt: tuple[float, float] = (0.0, 0.0)) -> np.ndarray:
        """Floor points (car frame, m) for pixels; NaN where the ray does not reach the floor.

        tilt: (nose up, right side up) of the car *against the floor*, in degrees. Not the IMU's roll and pitch: on the
        flat arena those read up to 2.5 deg either way with the heading (they are against gravity as the IMU believes it,
        and the car stands on the floor whatever the floor's slope), which moved every foot by 3-4 cm at 30 cm."""
        if len(pixels) == 0:
            return np.zeros((0, 2))
        t = self.pose(pan_deg)
        level = self.level(tilt)
        rays = (level @ t[:3, :3] @ self.rays(pixels).T).T
        origin = level @ t[:3, 3]
        out = np.full((len(rays), 2), np.nan)
        down = rays[:, 2] < -1e-3
        scale = -origin[2] / rays[down, 2]
        out[down] = origin[:2] + scale[:, None] * rays[down, :2]
        return out

    @staticmethod
    def level(tilt: tuple[float, float]) -> np.ndarray:
        """Car frame -> floor frame for a car standing (nose up, right side up) degrees against the floor."""
        p, r = math.radians(tilt[0]), math.radians(tilt[1])
        pitch = np.array([[math.cos(p), 0.0, -math.sin(p)], [0.0, 1.0, 0.0], [math.sin(p), 0.0, math.cos(p)]])
        roll = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(r), math.sin(r)], [0.0, -math.sin(r), math.cos(r)]])
        return pitch @ roll

    def tilt_from_tags(self, views, pose: tuple[float, float, float], world_corners: dict, prior=None):
        """The car's (nose up, right side up) degrees against the floor, and its heading, from the wall tags in a sweep.

        The camera finds a foot by how far below the horizon it lies, so a degree of tilt moves a foot 50 cm away by
        6 cm. The car does tilt: the arena's floor is not flat (place A/18 nose 1.4 deg down, the same spot turned round
        A/19 1.4 deg up). The wall tags give it: their corners are known in the arena (`world_corners`, aruco_localizer),
        and every picture of the sweep sees them through `pose(pan)` turned by the tilt. The position stays the one
        given (front and rear cameras): with the tags all at one height a position along the view trades for pitch,
        and fitted together it went 10-20 cm wrong. Fitted are heading, pitch and roll; None under two tags.
        prior: the IMU's (pitch, roll) (aruco_localizer.imu_tilt): the fit is kept near it (TILT_SD_DEG; few tags
        lean on it, many pull away from it).

        views: [(pan_deg, bgr)]; pose: (x, y, yaw) in the arena. Returns dict(pitch, roll, yaw, tags, res_px)."""
        from scipy.optimize import least_squares
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        finder = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), params)
        seen = []
        for pan, bgr in views:
            img = bgr if bgr.shape[1] == WIDTH else cv2.resize(bgr, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
            corners, ids, _ = finder.detectMarkers(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
            t = self.pose(pan)
            for quad, tag in zip(corners, [] if ids is None else ids.flatten()):
                if int(tag) in world_corners:
                    norm = cv2.fisheye.undistortPoints(quad.reshape(-1, 1, 2).astype(np.float64), self.k, self.d).reshape(-1, 2)
                    seen.append((int(tag), t, norm, np.asarray(world_corners[int(tag)], np.float64)))
        if len({s[0] for s in seen}) < 2:
            return None
        x, y = pose[0], pose[1]

        def residuals(q):
            c, s = math.cos(q[0]), math.sin(q[0])
            turn = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ self.level((q[1], q[2]))
            out = []
            for _tag, t, norm, world in seen:
                rot = turn @ t[:3, :3]
                at = turn @ t[:3, 3] + np.array([x, y, 0.0])
                p = (world - at) @ rot
                out.append((p[:, :2] / p[:, 2:3] - norm).ravel())
            out = np.concatenate(out) * self.k[0, 0]
            if prior is not None:
                out = np.concatenate([out, (np.asarray(q[1:3]) - np.asarray(prior)) / TILT_SD_DEG * TILT_PRIOR_PX])
            return out

        start = [pose[2], *(prior if prior is not None else (0.0, 0.0))]
        fit = least_squares(residuals, start, loss="soft_l1", f_scale=1.0)
        corners = fit.fun[:len(fit.fun) - (2 if prior is not None else 0)]
        return dict(yaw=float(fit.x[0]), pitch=float(fit.x[1]), roll=float(fit.x[2]), tags=len(seen),
                    res_px=float(np.sqrt(np.median(corners ** 2))))

    def _column_angles(self) -> np.ndarray:
        pixels = np.column_stack([self.columns, np.full(len(self.columns), self.k[1, 2])]).astype(np.float64)
        norm = cv2.fisheye.undistortPoints(pixels.reshape(-1, 1, 2), self.k, self.d).reshape(-1, 2)
        return np.degrees(np.arctan(norm[:, 0]))

    def _off_axis(self) -> np.ndarray:
        """Degrees off the optical axis of every scanned pixel, from the fisheye model itself (undistortPoints folds
        rays past 90 deg back in front of the lens, and the front CSI sees beyond 90 deg)."""
        u, v = np.meshgrid(self.columns, np.arange(HEIGHT))
        x = (u - self.k[0, 2]) / self.k[0, 0]
        y = (v - self.k[1, 2]) / self.k[1, 1]
        theta = np.radians(np.linspace(0.0, 110.0, 1101))
        k1, k2, k3, k4 = self.d.ravel()[:4]
        distorted = theta * (1 + k1 * theta ** 2 + k2 * theta ** 4 + k3 * theta ** 6 + k4 * theta ** 8)
        rising = np.flatnonzero(np.diff(distorted) <= 0)
        last = int(rising[0]) if len(rising) else len(theta) - 1
        return np.degrees(np.interp(np.hypot(x, y), distorted[:last + 1], theta[:last + 1], right=np.pi))

    def _horizon_rows(self) -> np.ndarray:
        """Per scanned column, the lowest row whose ray no longer reaches the floor (a fixed camera: going up from its
        lowest row of the scene, where the floor or the calibrated part of the lens ends)."""
        if self.fixed is not None:
            out = np.zeros(len(self.columns))
            for i, c in enumerate(self.columns):
                rows = np.arange(int(self.end[i]), -1, -1)
                if len(rows) == 0:
                    continue
                hit = ~np.isnan(self.project(np.column_stack([np.full(len(rows), c), rows]), 0.0)[:, 0]) & self.valid[rows, i]
                stop = np.flatnonzero(~hit)
                out[i] = rows[stop[0]] if len(stop) else 0
            return out
        rows = np.arange(HEIGHT)
        out = np.zeros(len(self.columns))
        for i, c in enumerate(self.columns):
            hit = ~np.isnan(self.project(np.column_stack([np.full(HEIGHT, c), rows]), 0.0)[:, 0])
            out[i] = rows[hit].min() if hit.any() else 0
        return out

    # ---- what is floor --------------------------------------------------

    def scene(self, bgr: np.ndarray) -> "Scene":
        """Every scanned column measured against the floor of this very picture.

        Colour is taken as log(R/G), log(B/G): the camera's automatic white balance multiplies the channels, which only
        shifts all of these by the same amount, so the *difference* from the floor's colour stays whatever it does.
        Brightness is taken as a share of the floor's own, which is a smooth surface fitted to the floor pixels (the
        lamps, the lens darkening to the corners), so a shadow is "floor at 0.7" wherever it lies."""
        img = bgr if bgr.shape[1] == WIDTH else cv2.resize(bgr, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
        f = cv2.GaussianBlur(img, (5, 5), 0)[:, self.columns].astype(np.float32) + 1.0
        u, v = np.log(f[:, :, 2] / f[:, :, 1]), np.log(f[:, :, 0] / f[:, :, 1])
        if self.shading is not None:                        # the front fisheye: green in the middle, pink to the sides (0.25 across one floor)
            u, v = u - self.shading[0], v - self.shading[1]
        y = f.max(axis=2)
        below = (self.grid_rows > self.horizon[None, :] + 4) & self.valid
        lit = below & (y > max(MIN_LIT, 0.4 * _share(y[below], 0.95)))      # the floor is among the brightest things down there
        neutral = self._neutral(u, v, lit, self.blue_only)
        seen = neutral is not None
        if not seen:                                        # no floor in the picture: what the last one had
            neutral = self.memory[0]
        du, dv = u - neutral[0], v - neutral[1]
        chroma = np.hypot(du, dv) * np.clip(y / (2.0 * MIN_LIT), 0.0, 1.0)      # the colour of a dark pixel is noise
        # the floor's own colour varies when the white balance is far out (a wall or a block fills the picture)
        near = lit & (chroma < min(2.0 * CHROMA_T, _own_colour(chroma[lit])))
        coloured_from = max(CHROMA_T, 2.0 * _share(chroma[near], 0.75)) if near.sum() >= 300 else CHROMA_T
        level, light = self.memory[1], None
        if seen:
            floor = lit & (chroma < FLOOR_CHROMA)
            light = self._light(y, floor, _from_bottom(y, floor, self.end))
        if light is not None and self.reference is not None and float(np.median(light[below])) < FLOOR_DROP * self.reference:
            # The brightest neutral thing down there is far darker than the floor of this stop: a grey face up close
            # fills the picture (or all of it: nothing but the face under the camera), and was fitted as the floor.
            # Against the floor it is dark, so the foot comes out where the real floor begins, or under the frame bottom.
            light, seen, level = None, False, self.reference
        if light is None:
            light = np.full(y.shape, level, np.float32)
        else:
            level = float(np.median(light[below]))
            self.memory = (neutral, level)
        # green: more G than the floor against both R and B. Lamps are white, the car's LEDs are green.
        green = np.minimum(-du, -dv)
        return Scene(chroma=chroma, ratio=y / light, green=green, neutral=neutral, level=level, floor_seen=seen,
                     coloured_from=coloured_from, tag=self._tags(img))

    def floor_reference(self, frames) -> float | None:
        """Sets the floor's brightness for a sweep of pictures taken at one stop, before reading them one by one;
        an empty list clears it (the car moves on).

        Each picture's own floor fit is taken alone. A picture filled by a face up close has the face fitted instead,
        far darker; in a corner that is half of the sweep (place A/16: 7 of 19 show floor), so the floor is the upper
        quarter of the fits, not their median. `scene` then sets aside a fit far darker than it.
        Only a sweep can tell: while driving, the camera's automatic exposure moves the floor from one picture to the
        next by a factor of two (patrol looks: 230 -> 110), as much as a face up close does."""
        self.reference = None
        levels = [sc.level for sc in (self.scene(bgr) for bgr in frames) if sc.floor_seen]
        self.reference = _share(np.array(levels), FLOOR_SHARE) if levels else None
        return self.reference

    def _tags(self, img: np.ndarray) -> np.ndarray:
        """Where wall tags and the sheets they are printed on are: white paper has the floor's colour, but a tag stands."""
        mask = np.zeros((HEIGHT, WIDTH), np.uint8)
        corners, ids, _ = self.tag_finder.detectMarkers(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        for quad in corners if ids is not None else ():
            q = quad.reshape(4, 2)
            centre = q.mean(axis=0)
            cv2.fillConvexPoly(mask, np.round(centre + (q - centre) * TAG_PAPER).astype(np.int32), 1)
        return mask[:, self.columns] > 0

    @staticmethod
    def _neutral(u: np.ndarray, v: np.ndarray, lit: np.ndarray, blue_only: float = BLUE_ONLY):
        """(log R/G, log B/G) of the floor: the least blue of the colours that fill the lower picture, None when the
        floor is not among them. The floor, the grey and black foam and the tag paper have one colour; the foam is bluer."""
        if lit.sum() < 300:
            return None
        blue = (v - u)[lit]
        hist, edges = np.histogram(blue, bins=96, range=(-1.2, 1.2))
        hist = np.convolve(hist, [1, 2, 3, 2, 1], mode="same")
        peaks = [i for i in range(1, 95) if hist[i] >= hist[i - 1] and hist[i] > hist[i + 1] and hist[i] >= 0.2 * hist.max()]
        if not peaks:
            return None
        at = 0.5 * (edges[peaks[0]] + edges[peaks[0] + 1])
        if at > blue_only:
            return None
        pick = lit & (np.abs((v - u) - at) < 0.06)
        return float(np.median(u[pick])), float(np.median(v[pick]))

    def _light(self, y: np.ndarray, floor: np.ndarray, seed: np.ndarray | None = None):
        """Brightness of the bare floor at every pixel: a quadratic surface through the floor pixels, fitted to the
        bright side (shadows and grey foam are darker floor-coloured pixels, they must not pull it down).

        A grey face is floor-coloured too, and a big one fills a third of the floor pixels (place A/20: a block 30 cm
        away); fitted with them the surface sinks over the face, which then is as bright as the floor and not seen.
        So a second surface is fitted only to `seed`, the floor reached from the frame bottom before an edge
        (_from_bottom). Up a column beyond the farthest seed row it would be a guess, and over that irregular stretch of
        floor a quadratic bends fast where it has no points (A/20: to 0.6 of the floor right above the block's foot), so
        there it goes no lower than at that row. The floor is the brighter of the two surfaces: one guessed too bright
        puts a foot short of where it is (a detour), one guessed too dark loses the thing (a crash). (A/06: the first
        surface is lifted by the white tag paper, and a grey wall is 0.3 of it but 0.6 of the floor at its foot.)
        Columns with no seed (foam up close) take the farthest row of the seed as a whole."""
        whole = self._surface(y, floor)
        if whole is None or seed is None or int(seed.sum()) < 300:
            return whole
        h, n = y.shape
        rows = np.arange(h)[:, None]
        any_seed = seed.any(axis=0)
        top = np.where(any_seed, np.argmax(seed, axis=0), h)
        top[~any_seed] = int(_share(np.flatnonzero(seed.ravel()) // n, 0.02))
        top = cv2.medianBlur(top.astype(np.uint16)[None, :], 5)[0].astype(int)   # a column stopped by a speck
        near = self._surface(y, floor & (rows >= top[None, :]))
        if near is None:
            return whole
        held = near[np.minimum(top, h - 1), np.arange(n)][None, :]
        near = np.where(rows < top[None, :], np.maximum(near, held), near)
        return np.maximum(whole, near)

    def _surface(self, y: np.ndarray, floor: np.ndarray):
        if floor.sum() < 300:
            return None
        z = y[floor]
        a = self.basis[floor.ravel()]
        if len(z) > 6000:
            step = len(z) // 6000 + 1
            z, a = z[::step], a[::step]
        keep = z > 0.6 * np.percentile(z, 90)
        if keep.sum() < 100:
            return None
        for _ in range(4):
            coef, *_ = np.linalg.lstsq(a[keep], z[keep], rcond=None)
            pred = a @ coef
            keep = (z > 0.85 * pred) & (z < 1.25 * pred)
            if keep.sum() < 100:
                return None
        mid = float(np.median(z[keep]))
        return np.clip((self.basis @ coef).reshape(y.shape), 0.6 * mid, 1.5 * mid).astype(np.float32)

    # ---- foot lines -------------------------------------------------------

    def feet(self, bgr: np.ndarray, full: bool = False):
        """(columns, foot rows): row -1 = nothing stands in the column, row HEIGHT = it reaches the frame bottom (for a
        fixed camera: the car's body, `end`)."""
        sc = self.scene(bgr)
        coloured = ((sc.chroma > sc.coloured_from) | sc.tag) & self.valid
        # Darkness alone, before colour is taken out: on a dark grey face the colour is noise that flickers across the
        # threshold, and opening the two masks apart would punch holes in the face (pieces too short to stand).
        # Only the coloured stretches that survive their own opening are taken out of it below.
        dark = (sc.ratio < DARK_RATIO) & self.valid
        k = np.ones((5, 1), np.uint8)
        coloured = cv2.morphologyEx(coloured.astype(np.uint8), cv2.MORPH_OPEN, k) > 0
        dark = cv2.morphologyEx(dark.astype(np.uint8), cv2.MORPH_OPEN, k)
        dark = (cv2.morphologyEx(dark, cv2.MORPH_CLOSE, k) > 0) & ~coloured
        n = len(self.columns)
        rows = np.full(n, -1, dtype=np.int32)
        tops = np.full(n, -1, dtype=np.int32)
        kinds = np.zeros(n, dtype=np.int8)
        for i in range(n):
            e = int(self.end[i]) + 1
            if e < 8:
                continue                            # the car's body fills the column
            rows[i], tops[i], kinds[i] = self._column_foot(coloured[:e, i], dark[:e, i], sc.chroma[:e, i], sc.ratio[:e, i], sc.tag[:e, i], self.horizon[i])
            if rows[i] == e:
                rows[i] = HEIGHT
        # a foot line is a line: a foot with no other within LONE_ROWS on either side is a speck (noise in a dark face, a glint)
        seen = (rows >= 0) & (rows < HEIGHT)
        for i in np.flatnonzero(seen):
            lo, hi = max(i - LONE_COLUMNS, 0), min(i + LONE_COLUMNS, n - 1)
            others = seen[lo:hi + 1] & (np.abs(rows[lo:hi + 1] - rows[i]) <= LONE_ROWS)
            if others.sum() < 3:                    # itself and two more
                near_bottom = (rows[lo:hi + 1] == HEIGHT).sum() > (hi - lo) // 2
                rows[i], kinds[i] = (HEIGHT if near_bottom else -1), (kinds[i] if near_bottom else 0)
        if full:
            return self.columns, rows, tops, kinds, sc
        return self.columns, rows

    @staticmethod
    def _column_foot(coloured: np.ndarray, dark: np.ndarray, chroma: np.ndarray, ratio: np.ndarray, tag: np.ndarray, horizon: float):
        """(foot row, top row, kind) of the nearest thing standing in the column; kind 1 = coloured, 2 = grey / black.

        What lies under a thing is a mix of it and the floor: its shadow is floor with less light, its mirror image on
        the glossy floor is floor plus a share of its picture. So the foot is the lowest row that is as much unlike the
        floor as the thing's own face is, by colour for a coloured thing and by darkness for a grey one."""
        coloured, dark = coloured.copy(), dark.copy()
        h = len(ratio)                            # the column's lowest row of the scene + 1: HEIGHT but for a fixed camera
        r = h - 1
        while r >= 0:
            if not (coloured[r] or dark[r]):
                r -= 1
                continue
            top = r
            while top > 0 and (coloured[top - 1] or dark[top - 1]):
                top -= 1
            if top > 0 and r - top + 1 < max(8.0, MIN_RISE * (r - horizon)):
                r = top - 1                       # flat on the floor with floor above it: a shadow, a stain, a sticker
                continue
            k = r
            while k >= top and not coloured[k]:
                k -= 1                            # rows k+1..r are dark, not coloured
            if k >= top:
                up = k
                while up > 0 and coloured[up - 1]:
                    up -= 1
                if up > 0 and k - up + 1 < max(8.0, MIN_RISE * (k - horizon)):
                    coloured[up:k + 1], dark[up:k + 1] = False, True     # a tint in a shadow (the mirror image of a wall), not a face
                    continue
            own_face = step = False
            if k < r:
                below = ratio[k + 1:r + 1]
                darkest, lightest = _share(below, 0.10), _share(below, 0.90)      # the face; the shadow under it, itself darker than floor
                # Dark with colour above it is that colour's shadow, unless it is a face of its own: black, or evenly grey
                # with floor under it. A shadow is neither: the darkest ones here are 0.3 of the floor and fade.
                black = darkest < BLACK_RATIO and int((below < BLACK_RATIO).sum()) >= 8
                even = r < h - 3 and len(below) >= 8 and darkest < FACE_RATIO and _share(below, 0.75) - darkest < EVEN_FACE
                # A shadow lies on the floor, so under the horizon; dark reaching above it stands (A/13: a grey wall,
                # 0.48 of the floor, under a painting on the room's wall).
                tall = k + 1 < horizon - 4
                own_face = k < top or black or even or tall
            if own_face:
                tol = max(SHADOW_NOISE, SHADOW_SHARE * (lightest - darkest))
                foot, kind = k + 1 + _face_bottom(below, darkest, tol), 2
                step = _step(-ratio, foot, r) >= max(SHADOW_NOISE, STEP_SHARE * (lightest - darkest))
                if not step and foot < h - 3 and r < h - 3:
                    if k < top:
                        r = top - 1                   # dark that fades into the floor all round: a shadow
                        continue
                    own_face = False                  # ... under a coloured thing: its shadow
            if own_face:
                up = foot
                while up > 0 and dark[up - 1]:
                    up -= 1
            else:
                face = _share(chroma[up:k + 1], 0.80)
                as_coloured = np.flatnonzero((chroma[up:k + 1] >= COLOUR_SHARE * face) | tag[up:k + 1])
                foot, kind = up + int(as_coloured[-1]), 1
                step = tag[foot] or _step(chroma, foot, r) >= STEP_SHARE * face
            if foot >= h - 3 or (r >= h - 3 and not step):
                foot = h           # no edge down to the frame bottom: the face fades out, its foot is below the picture
            return foot, up, kind
        return -1, -1, 0

    def observe(self, bgr: np.ndarray, pan_deg: float, keep_frame: bool = False, tilt: tuple[float, float] = (0.0, 0.0)) -> FootView:
        """Foot points of one frame, taken with the gimbal at `pan_deg` (+ = left)."""
        cols, rows, tops, kinds, scene = self.feet(bgr, full=True)
        usable = np.abs(self.angles) <= self.view_deg
        seen = (rows >= 0) & (rows < HEIGHT) & usable
        pts = np.full((len(cols), 2), np.nan)
        if seen.any():
            pts[seen] = self.project(np.column_stack([cols[seen], rows[seen]]), pan_deg, tilt)
        m = self.mount(pan_deg)
        reach = np.hypot(pts[:, 0] - m["x_m"], pts[:, 1] - m["y_m"])
        pts[~(reach < MAX_RANGE_M)] = np.nan
        blind = (rows == HEIGHT) & usable
        close = np.zeros((0, 2))
        if blind.any():
            close = self.project(np.column_stack([cols[blind], self.end[blind]]), pan_deg, tilt)
            close = close[~np.isnan(close[:, 0])]
        return FootView(pan_deg, cols, rows, pts, close, usable, bgr.copy() if keep_frame else None, tops, kinds, scene)

    def pixels(self, car_points: np.ndarray, pan_deg: float) -> np.ndarray:
        """Where points of the car frame (N, 3) are in the picture; NaN behind the camera."""
        t = self.pose(pan_deg)
        cam = (t[:3, :3].T @ (np.asarray(car_points, np.float64) - t[:3, 3]).T).T
        out = np.full((len(cam), 2), np.nan)
        front = cam[:, 2] > 0.02
        if front.any():
            pix, _ = cv2.fisheye.projectPoints(cam[front].reshape(-1, 1, 3), np.zeros(3), np.zeros(3), self.k, self.d)
            out[front] = pix.reshape(-1, 2)
        return out

    def outlines(self, view: FootView, pose=None, arena=None, wall_height_m: float = 0.15) -> list[dict]:
        """The things standing in the picture, each with its outline: its foot line and its top edge.

        A thing is a stretch of neighbouring columns whose feet are one kind and lie at one range (a block in front of a
        wall of its colour is nearer than the wall). With the car's pose (x, y, yaw) and the arena (width, height) a thing
        whose feet lie on the arena's edge is a wall and its top is drawn at the wall's height; the top of anything else
        is where its face ends in the picture. Columns whose face reaches the frame bottom make the "near" things."""
        cols, rows = view.cols, view.rows
        n = len(cols)
        foot = (rows >= 0) & (rows < HEIGHT)
        floor = np.full((n, 2), np.nan)
        if foot.any():
            floor[foot] = self.project(np.column_stack([cols[foot], rows[foot]]), view.pan)
        m = self.mount(view.pan)
        rng = np.hypot(floor[:, 0] - m["x_m"], floor[:, 1] - m["y_m"])
        seen = foot & ~np.isnan(rng)
        in_band = np.zeros(n, bool)
        if pose is not None and arena is not None:
            c, sn = math.cos(pose[2]), math.sin(pose[2])
            wx, wy = pose[0] + c * floor[:, 0] - sn * floor[:, 1], pose[1] + sn * floor[:, 0] + c * floor[:, 1]
            edge = np.minimum.reduce([wx, arena[0] - wx, wy, arena[1] - wy])
            in_band = seen & (np.nan_to_num(edge, nan=1.0) < WALL_BAND_M + 0.06 * np.nan_to_num(rng))     # farther feet are less exact
        # stretches of columns whose feet run on at one range (two columns may be missing), and stretches of near columns
        things, run = [], []
        for i in list(np.flatnonzero(seen)) + [None]:
            if run and (i is None or i - run[-1] > 3 or abs(rng[i] - rng[run[-1]]) > 0.03 + 0.15 * rng[run[-1]]):
                if len(run) >= 3:
                    things.append((np.array(run), "wall" if in_band[run].mean() >= 0.5 else "obstacle"))
                run = []
            if i is not None:
                run.append(int(i))
        near = rows == HEIGHT
        start = None
        for i in range(n + 1):
            if i < n and near[i]:
                start = i if start is None else start
            elif start is not None:
                if i - start >= 3:
                    things.append((np.arange(start, i), "near"))
                start = None
        out = []
        for idx, kind in things:
            a, b = int(idx[0]), int(idx[-1]) + 1
            if kind == "near":
                x0, x1 = int(cols[a]) - COLUMN_STEP // 2, int(cols[b - 1]) + COLUMN_STEP // 2
                polygon = np.array([[x0, HEIGHT - 1], [x1, HEIGHT - 1], [x1, HEIGHT - 10], [x0, HEIGHT - 10]], np.float64)
            else:
                base = np.column_stack([cols[idx], rows[idx]]).astype(np.float64)
                top = np.column_stack([cols[idx], np.maximum(view.tops[idx], 0)]).astype(np.float64)
                if kind == "wall":
                    up = self.pixels(np.column_stack([floor[idx], np.full(len(idx), wall_height_m)]), view.pan)
                    top = np.where(np.isnan(up), top, up)
                else:
                    k = min(9, len(idx) if len(idx) % 2 else len(idx) - 1)        # the top edge without its specks
                    if k >= 3:
                        top[:, 1] = np.array([np.median(top[max(j - k // 2, 0):j + k // 2 + 1, 1]) for j in range(len(idx))])
                polygon = np.vstack([base, top[::-1]])
            out.append(dict(kind=kind, face="coloured" if np.mean(view.kinds[idx] == 1) >= 0.5 else "grey", columns=(a, b),
                            range_m=None if kind == "near" else float(np.nanmin(rng[idx])), floor=floor[idx],
                            polygon=np.round(polygon).astype(np.int32)))
        return out

    def draw(self, view: FootView, things: list[dict] | None = None) -> np.ndarray:
        """The frame with the foot line (yellow), the near-blind columns (magenta along the bottom) and, when given, the
        outlines of the things: walls green, obstacles red, things too near to see the foot of magenta."""
        img = cv2.resize(view.frame, (WIDTH, HEIGHT)).copy()
        for thing in things or ():
            colour = {"wall": (0, 220, 0), "obstacle": (0, 0, 255), "near": (255, 0, 255)}[thing["kind"]]
            cv2.polylines(img, [thing["polygon"].reshape(-1, 1, 2)], True, colour, 2, cv2.LINE_AA)
            if thing["range_m"] is None or thing["range_m"] > LABEL_RANGE_M:
                continue
            feet = thing["polygon"][:len(thing["polygon"]) // 2]
            x, y = int(feet[:, 0].mean()), int(feet[:, 1].max())
            text = f"{thing['kind']} {thing['range_m'] * 100:.0f} cm"
            at = (max(min(x - 40, WIDTH - 110), 2), min(y + 16, HEIGHT - 14))
            cv2.putText(img, text, at, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img, text, at, cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1, cv2.LINE_AA)
        for c, r, ok in zip(view.cols, view.rows, view.usable):
            if 0 <= r < HEIGHT:
                cv2.circle(img, (int(c), int(r)), 2, (0, 255, 255) if ok else (120, 120, 120), -1)
            elif r == HEIGHT:
                cv2.circle(img, (int(c), HEIGHT - 4), 2, (255, 0, 255), -1)
        return img


BLIND_M = 0.18         # the camera sees no floor nearer than this
AGREE_M, AGREE_SHARE = 0.03, 0.08      # two views agree on a foot within this plus this share of its range


def cross_check(cam: FootCamera, view_a: FootView, pose_a, view_b: FootView, pose_b) -> np.ndarray:
    """Per column of view_b: +1 its foot was seen at the same place of the floor from view_a, -1 view_a saw floor
    through that place, 0 view_a cannot tell (out of its picture, too near, too far, or hidden behind something).

    The car has moved between the two. A real foot is a place on the floor, so both views put it at one point. The end
    of a mirror image is not: it lies under the floor, so each view puts it elsewhere, and so does a glint of a lamp.
    (A shadow does lie on the floor: it is told apart by its brightness and colour, not by this.)"""
    def world(pose, pts):
        c, s = math.cos(pose[2]), math.sin(pose[2])
        return np.column_stack([pose[0] + c * pts[:, 0] - s * pts[:, 1], pose[1] + s * pts[:, 0] + c * pts[:, 1]])

    m = cam.mount(view_a.pan)
    eye = world(pose_a, np.array([[m["x_m"], m["y_m"]]]))[0]
    # where each column of view_a looks, and how far it sees floor
    low = world(pose_a, cam.project(np.column_stack([view_a.cols, np.full(len(view_a.cols), HEIGHT - 1)]), view_a.pan))
    look = np.arctan2(low[:, 1] - eye[1], low[:, 0] - eye[0])
    seen = np.full(len(view_a.cols), np.nan)                       # NaN: cannot tell
    seen[view_a.rows == -1] = MAX_RANGE_M                          # floor all the way
    feet = ~np.isnan(view_a.points[:, 0])
    if feet.any():
        pa = world(pose_a, view_a.points[feet])
        seen[feet] = np.hypot(pa[:, 0] - eye[0], pa[:, 1] - eye[1])
    seen[~view_a.usable] = np.nan
    out = np.zeros(len(view_b.cols), np.int8)
    for j in np.flatnonzero(~np.isnan(view_b.points[:, 0])):
        p = world(pose_b, view_b.points[j:j + 1])[0]
        rng = math.hypot(p[0] - eye[0], p[1] - eye[1])
        off = np.abs((look - math.atan2(p[1] - eye[1], p[0] - eye[0]) + math.pi) % (2 * math.pi) - math.pi)
        i = int(np.nanargmin(off))
        if off[i] > math.radians(1.5) or np.isnan(seen[i]) or not BLIND_M < rng < MAX_RANGE_M:
            continue
        tol = AGREE_M + AGREE_SHARE * rng
        if abs(seen[i] - rng) <= tol and feet[i]:
            out[j] = 1
        elif seen[i] > rng + tol:
            out[j] = -1
    return out


class CameraScanner:
    """One look: for each gimbal angle, aim (the caller turns the gimbal and waits), grab a fresh frame, find the feet."""

    def __init__(self, cam: FootCamera, feed: "GimbalFeed"):
        self.cam = cam
        self.feed = feed

    def scan(self, aim, pans) -> list[FootView]:
        views = []
        for pan in pans:
            aim(pan)
            frame = self.feed.fresh(time.monotonic())
            views.append(self.cam.observe(frame, pan, keep_frame=True))
        return views

    def close(self) -> None:
        self.feed.close()


class GimbalFeed:
    """Latest frame of the gimbal USB camera, read on a thread (640 x 480 YUYV, the calibration size)."""

    def __init__(self, hardware_path: Path = HARDWARE_PATH):
        self.entry = json.loads(Path(hardware_path).read_text(encoding="utf-8"))["gimbal"]
        self._lock = threading.Lock()
        self._frame = None
        self._stamp = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True, name="gimbal-feed")
        self.error = ""

    def start(self) -> "GimbalFeed":
        self._thread.start()
        return self

    def _run(self):
        from camera_devices import resolve_usb_capture_index

        force_list = False
        while not self._stop.is_set():
            cap = None
            try:
                index, _note = resolve_usb_capture_index(self.entry, force_list=force_list)
                cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
                if not cap.isOpened():
                    raise RuntimeError(f"cannot open /dev/video{index}")
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"YUYV"))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                self.error = ""
                misses = 0
                while not self._stop.is_set():
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        misses += 1
                        if misses >= 4:
                            raise RuntimeError("no frames")
                        time.sleep(0.05)
                        continue
                    misses = 0
                    with self._lock:
                        self._frame, self._stamp = frame, time.monotonic()
            except Exception as exc:  # noqa: BLE001 - reopen after any camera hiccup
                self.error = str(exc)
                force_list = True
                self._stop.wait(0.5)
            finally:
                if cap is not None:
                    cap.release()

    def latest(self) -> tuple[np.ndarray | None, float]:
        with self._lock:
            return (None if self._frame is None else self._frame.copy()), self._stamp

    def fresh(self, after: float, timeout: float = 3.0) -> np.ndarray:
        """A frame captured after the monotonic time `after` (the gimbal has stopped moving by then)."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            frame, stamp = self.latest()
            if frame is not None and stamp > after:
                return frame
            time.sleep(0.02)
        raise RuntimeError(f"gimbal camera gave no fresh frame ({self.error or 'timeout'})")

    def wait_ready(self, timeout: float = 8.0) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and self.latest()[0] is None:
            time.sleep(0.1)
        if self.latest()[0] is None:
            raise RuntimeError(f"gimbal camera not ready ({self.error})")

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)
