"""What stands straight ahead of the car: an obstacle, or a slope to drive up?

Three looks, each telling what the one before cannot (2026-12-07, layout A's ramp and blocks):
  1. the front camera: the foot line of whatever stands in the way: how far, and how square the car faces it
     (in front of the ramp 17.1-17.5 cm against 17 true, within 1 deg).
  2. the ultrasonic, turned square on that line, level and tilted down. An upright face sends the echo back; a low one only
     with the beam down (the ramp's side: level 40 cm = the wall behind it, down 20 cm = the face). A slope sends the sound
     on and away: the reading is whatever is behind it (109 cm at each tilt).
  3. driving on (climb): the IMU's pitch must rise once the front wheels are on it, else stop and back off.
Only all three make it a ramp; what cannot be told counts as an obstacle. How high it looks is not used: the wall behind
the ramp is of the ramp's own blue, and the two join in the picture.
"""
from __future__ import annotations

import math
import time

import cv2
import numpy as np

import foot_cam as fc
from route_common import SONIC_ARM_M, SONIC_PIVOT_M
from scene_capture import SONIC_FRESH_S, csi_fresh, steady_pair

WAY_HALF_M = 0.11        # foot points this far to either side of straight ahead make the line (the car is 8.5 cm to a side)
COVER_M = 0.08           # the line must reach this far to both sides: the ramp must carry both wheels
MIN_COLUMNS = 8
UNDER_SHARE = 0.25       # with more of the columns covered down to the car's own body, its foot is under the picture
LINE_RMS_M = 0.010       # worse is no straight edge
MAX_FOOT_M = 0.40        # ahead of the car's centre: farther feet are not judged, go nearer (1 px is over 1 cm there)
SQUARE_DEG = 15.0        # further off square than this the echo of a face may go elsewhere: turn to it first
SONIC_Z_M = 0.10         # the ultrasonic's height (its foot echo comes slanting)
PAST_M = 0.12            # a reading this much longer than the way to the foot comes from behind it
DOWN_DEG = 15            # tilt servo degrees (the camera really goes about 10 down); at about 16 something stops it
READS = 5
RISE_BY_M = 0.11         # past the foot: the pitch must be up by here (explore_map RISE_DEG; it was at 8.0-8.6 cm)
CLIMB_M = 0.20           # past the foot: the slope stop (5 deg for 0.1 s) came at 13-14 cm
BACK_SHORT_M = 0.01      # backing ends this much short of where the drive began (a wall may be right behind it)
DRIVE_OFF_DEG = 5.0      # a heading further off square than this is turned first

ENDS_FROM_M = 0.18       # foot_ends: nearer, the car's red guards cover the line's ends
ENDS_STEP = 15.0         # ... and less colour (Lab a, b) across the line than this is no edge (the ramp: 35-43)

CHECK_DEG = 5            # Tilt: the picture is compared after every so many servo degrees
MOVED_SHARE = 0.4        # ... and must have moved at least this share of them (px from the lens's focal length)
ABOVE_DEG = 8            # level is always reached from this far above it: from below it stops about 1 deg higher


def picture_shift(a: np.ndarray, b: np.ndarray) -> tuple[float, float, int]:
    """(dx, dy) px the scene moved from a to b (dy < 0: up), the median of tracked corners, and how many."""
    ga, gb = (cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in (a, b))
    p = cv2.goodFeaturesToTrack(ga, 200, 0.01, 8)
    if p is None:
        return math.nan, math.nan, 0
    win = dict(winSize=(41, 41), maxLevel=4)
    q, ok, _ = cv2.calcOpticalFlowPyrLK(ga, gb, p, None, **win)
    r, ok2, _ = cv2.calcOpticalFlowPyrLK(gb, ga, q, None, **win)
    good = (ok.ravel() > 0) & (ok2.ravel() > 0) & (np.linalg.norm((p - r).reshape(-1, 2), axis=1) < 1.0)
    d = (q - p).reshape(-1, 2)[good]
    return (float(np.median(d[:, 0])), float(np.median(d[:, 1])), len(d)) if len(d) >= 8 else (math.nan, math.nan, len(d))


class Tilt:
    """The tilt servo; smaller servo angles look down (2026-12-07: 5 more moved the picture 40 px down = the camera up)."""

    def __init__(self, rig):
        from servo import load_gimbal_home
        self.rig, self.level = rig, load_gimbal_home()[1]
        self.down = 0
        self.steps = []          # (servo deg down, px the picture moved up in that step)
        self.px_per_deg = float(rig.loc.base_kd["gimbal"][0][1, 1]) * math.pi / 180.0

    def _write(self, down: int) -> None:
        for attempt in range(8):
            try:
                self.rig.servo.set_servo_pwm("1", self.level - down)
                break
            except BlockingIOError:
                time.sleep(0.05 * (attempt + 1))
        self.down = down

    def to(self, down: int) -> None:
        while self.down != down:
            self._write(self.down + (1 if down > self.down else -1))
            time.sleep(0.03)
        time.sleep(0.4)

    def home(self) -> None:
        self.to(-ABOVE_DEG)
        self.to(0)

    def picture(self) -> np.ndarray:
        return steady_pair(self.rig.feed.fresh)[0]

    def lower_to(self, down: int) -> str | None:
        """Down in checked steps; why it stopped short, or None."""
        while self.down < down:
            before, at = self.picture(), self.down
            self.to(min(down, at + CHECK_DEG))
            _dx, dy, n = picture_shift(before, self.picture())
            self.steps.append((self.down, round(-dy, 1)))
            want = (self.down - at) * self.px_per_deg
            if not -dy >= MOVED_SHARE * want:
                return f"at {self.down} deg down the picture moved {-dy:+.0f} px up, {want:.0f} expected ({n} corners)"
        return None


def foot_ahead(cam, img) -> dict | None:
    """The foot line in the car's way in a front picture, the car standing on the floor: foot_m ahead of the car's centre,
    off_deg (how far left of straight ahead its normal points: turn that much left to face it), from_m..to_m (how far it
    reaches to the right, - , and left), rms_m. None: no foot there. Where the foot is under the picture: foot_m None."""
    cols, rows = cam.feet(img)
    use = np.flatnonzero((np.abs(cam.angles) <= cam.view_deg) & (rows >= 0) & (cam.end >= 0))
    if not len(use):
        return None
    p = cam.project(np.column_stack([cols[use], np.minimum(rows[use], cam.end[use])]).astype(float), 0.0)
    way = (p[:, 0] > 0.0) & (np.abs(p[:, 1]) <= WAY_HALF_M) & (p[:, 0] < MAX_FOOT_M + 0.10)
    under = rows[use] == fc.HEIGHT
    seen = way & ~under
    if way.sum() < MIN_COLUMNS:
        return None
    if seen.sum() < MIN_COLUMNS or (way & under).sum() > UNDER_SHARE * way.sum():      # (what the others show is its upper edge: 2 cm
        return dict(foot_m=None)                                                       # before the ramp's dark side it read 5)
    x, y = p[seen, 0], p[seen, 1]
    keep = np.ones(len(x), bool)
    for _ in range(4):
        b, a = np.polyfit(y[keep], x[keep], 1)
        res = np.abs(x - (a + b * y))
        new = res <= max(0.01, 2.5 * float(np.sqrt(np.mean(res[keep] ** 2))))
        if new.sum() < MIN_COLUMNS:
            break
        keep = new
    return dict(foot_m=float(a), off_deg=math.degrees(math.atan(-b)), from_m=float(y[keep].min()), to_m=float(y[keep].max()),
                rms_m=float(np.sqrt(np.mean(res[keep] ** 2))))


def edge_behind(cam, img, pose, x_from: float, x_to: float, edge_y: float) -> float | None:
    """The car centre's y (m) from a straight edge it faces that the map knows (it lies along x from x_from to x_to at y =
    edge_y: a ramp's foot), by that edge's foot points in a front picture; `pose`'s x and heading are used, its y is not.
    None: too few points on it, or they do not lie along it."""
    cols, rows = cam.feet(img)
    use = np.flatnonzero((np.abs(cam.angles) <= cam.view_deg) & (rows >= 0) & (rows < fc.HEIGHT) & (cam.end >= 0))
    if not len(use):
        return None
    p = cam.project(np.column_stack([cols[use], rows[use]]).astype(float), 0.0)
    c, s = math.cos(pose[2]), math.sin(pose[2])
    wx, dy = pose[0] + c * p[:, 0] - s * p[:, 1], s * p[:, 0] + c * p[:, 1]
    on = (wx >= x_from) & (wx <= x_to) & (np.hypot(p[:, 0], p[:, 1]) < MAX_FOOT_M)
    if on.sum() < MIN_COLUMNS:
        return None
    at = float(np.median(dy[on]))
    near = np.abs(dy[on] - at) < 0.01
    return edge_y - float(np.mean(dy[on][near])) if near.mean() >= 0.6 else None


def foot_ends(cam, img, foot: dict, reach_m: float = 0.25) -> tuple[float | None, float | None]:
    """How far the thing at this foot line (foot_ahead) reaches to the right (-) and left (+) of straight ahead (m): the colour
    1-2 cm beyond the line against 1-2 cm before it, from the middle outwards until they are alike. None: not within reach_m, or
    the car's own red guards are in the way (nearer than ENDS_FROM_M). In front of the ramp, 3 places: its left end +-0.3 cm."""
    if foot["foot_m"] < ENDS_FROM_M:
        return None, None
    a, scale = math.radians(foot["off_deg"]), img.shape[1] / fc.WIDTH
    n, t = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    us = np.arange(-reach_m, reach_m + 1e-6, 0.0025)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)

    def colour(lo: float, hi: float) -> np.ndarray:
        rows = []
        for d in np.arange(lo, hi + 1e-6, 0.0025):
            at = np.array([foot["foot_m"], 0.0]) + us[:, None] * t + d * n
            px = (cam.pixels(np.column_stack([at, np.zeros(len(at))]), 0.0) * scale).astype(np.float32)
            rows.append(cv2.remap(lab, px[None, :, 0], px[None, :, 1], cv2.INTER_LINEAR)[0, :, 1:].astype(float))
        return np.mean(rows, axis=0)
    step = np.linalg.norm(colour(0.008, 0.02) - colour(-0.02, -0.008), axis=1)
    mid = len(us) // 2
    full = float(np.median(step[np.abs(us) <= 0.05]))
    if full < ENDS_STEP:
        return None, None
    out = []
    for side in (-1, 1):
        i = mid
        while 0 <= i < len(us) and step[i] > 0.5 * full:
            i += side
        out.append(float(us[i]) if 0 <= i < len(us) else None)
    return out[0], out[1]


def judge(foot: dict | None, level_cm: float | None, down_cm: float | None) -> tuple[str, str]:
    """("nothing" | "obstacle" | "slope?" | "unsure", why) from the foot line and the ultrasonic square on it. "slope?" is
    for climb to prove."""
    if foot is None:
        return "nothing", "no foot line in the way"
    if foot["foot_m"] is None:
        return "unsure", "it stands nearer than the front camera sees"
    if foot["foot_m"] > MAX_FOOT_M:
        return "unsure", f"{foot['foot_m'] * 100:.0f} cm ahead is too far to judge"
    if foot["rms_m"] > LINE_RMS_M:
        return "unsure", f"its foot is no straight line (rms {foot['rms_m'] * 1000:.0f} mm)"
    if abs(foot["off_deg"]) > SQUARE_DEG:
        return "unsure", f"the car faces it {foot['off_deg']:+.0f} deg off square"
    limit = (math.hypot(foot["foot_m"] - SONIC_PIVOT_M - SONIC_ARM_M, SONIC_Z_M) + PAST_M) * 100.0
    for name, cm in (("level", level_cm), ("down", down_cm)):
        if cm is None:
            return "unsure", f"no reading {name}"          # in the arena there is always a wall to hear
        if cm < limit:
            return "obstacle", f"an echo from it, {name}: {cm:.0f} cm (from behind it would be over {limit:.0f})"
    if foot["from_m"] > -COVER_M or foot["to_m"] < COVER_M:
        return "obstacle", (f"slope or not, it does not reach across the car's way ({foot['from_m'] * 100:+.0f} .. "
                            f"{foot['to_m'] * 100:+.0f} cm)")
    return "slope?", f"no echo from it: level {level_cm:.0f}, down {down_cm:.0f} cm (from it: under {limit:.0f})"


def look_ahead(rig, fcam) -> dict:
    """Looks 1 and 2, standing on the floor. dict(verdict, why, foot, level_cm, down_cm, picture); the gimbal ends straight
    ahead and level."""
    picture = steady_pair(lambda after: csi_fresh(rig.grabbers["front"], after))[0]
    foot = foot_ahead(fcam, picture)
    out = dict(foot=foot, level_cm=None, down_cm=None, picture=picture)
    if foot is not None and foot["foot_m"] is not None and abs(foot["off_deg"]) <= SQUARE_DEG:
        def read() -> float | None:
            time.sleep(SONIC_FRESH_S)
            got = [r for r in (rig.sonar.read(time.monotonic(), 0.5) for _ in range(READS)) if r is not None]
            return float(np.median(got)) if len(got) >= 3 else None
        rig.point(foot["off_deg"])
        out["level_cm"] = read()
        tilt = Tilt(rig)
        try:
            stopped = tilt.lower_to(DOWN_DEG)
            if stopped is None:
                out["down_cm"] = read()
            else:
                out["tilt_stopped"] = stopped
        finally:
            tilt.home()
        rig.point(0.0)
    out["verdict"], out["why"] = judge(foot, out["level_cm"], out["down_cm"])
    return out


def climb(car, foot_m: float, half, back_short: float = BACK_SHORT_M) -> dict:
    """Look 3: drive on over the foot line foot_m ahead of the car's centre until the IMU has it on a slope, then back down;
    if the nose does not rise in time, stop and back off. The ultrasonic, straight ahead and level, stays the stop for what
    is beyond. dict(slope bool, why, drove_m, backed_m, pitch_deg max)."""
    gap = foot_m - half[0]
    done, _dyaw, why = car.slide("forward", gap + CLIMB_M, half, rise_by=gap + RISE_BY_M)
    track = car.track
    slope = bool(why and why.startswith("a slope"))
    if slope:
        backed, _d = car.back_to_floor(track.x)
        rest = track.x - backed - back_short       # level again with the nose still over the slope: on to where it began
        if rest > 0.0:
            backed += car.slide("back", rest, half)[0]
    else:
        backed, _d, _w = car.slide("back", done, half)
    return dict(slope=slope, why=why, drove_m=done, backed_m=backed, pitch_deg=max((s[3] for s in track.samples), default=math.nan))
