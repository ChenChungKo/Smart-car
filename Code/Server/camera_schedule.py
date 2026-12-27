"""Which of the five cameras to use next to find out where the car stands: the most information for each second.

Known: where the tags are (arena_map.json), where each camera sits on the car and what it sees (its calibration), and the
filter's estimate with its error. Not known beforehand: what stands in between. So for every choice (a camera; the gimbal's
at one of several pans)

    value = r x E[information gain] / seconds

  E[..]    over places drawn from the estimate and its error: the tags that would be whole in the picture from there, the
           error a fix by them would have (the sigmas tag_localizer gives its poses), and by how much that would shrink the
           estimate's: 1/2 ln(det P / det P'), the entropy taken away. A camera that sees tags from half the places counts half.
  r        how often this camera, looking this way about here, has kept what was expected of it (`learn`): 1 at first, less
           once a block turns out to stand in the way.
  seconds  measured: to switch a side camera on, to turn the gimbal, to work the picture out.

`choose` gives the best one; its picture is taken, the estimate corrected, and it is asked again, until the error is small
enough for what comes next or nothing is worth its time. Entropy taken away is submodular (a second camera on the same tags adds
less): taking the best each time is then provably near the best set there is when every choice costs the same (Nemhauser et al.
1978); by gain per second, as here, it is the usual rule, without that proof.
At most two USB cameras at once: the gimbal's stays on, of the side ones one at a time, so one choice is one side camera.
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np

from aruco_localizer import car_from_camera
from gimbal_mount import car_T_camera

HERE = Path(__file__).resolve().parent
PICTURE = {"gimbal": (640, 480), "left": (640, 480), "right": (640, 480), "front": (1280, 960), "rear": (1280, 960)}
# s from the choice to the car's place, 2026-12-26: waiting for a picture and working it out; a side camera's switching on
SECONDS = {"gimbal": 0.2, "front": 0.3, "rear": 0.25, "left": 0.45, "right": 0.45}
GIMBAL_SETTLE_S, GIMBAL_DPS = 0.6, 250.0
# m: tags nearer are not read (76 stands of the real laps of 12/14 and 12/26; the side cameras: 0.19 m is the nearest there was)
NEAREST_M = {"gimbal": 0.14, "front": 0.14, "rear": 0.10, "left": 0.18, "right": 0.18}
OBLIQUE_DEG = 62.0                         # nor those seen flatter than this
CELL_M, CELL_DEG = 0.25, 45.0              # "about here"


def look_sigmas(near):
    """(m, rad) of a USB camera's fix by its nearest tag, as tag_localizer has it."""
    return np.hypot(0.02, 0.10 * near ** 2), np.radians(np.hypot(3.0, 3.0 * near ** 2))


def tag_sigmas(count, near):
    """(m, rad) of a CSI camera's fix, as tag_localizer has it."""
    good = (count >= 2) & (near <= 0.85)
    return np.where(good, 0.015, 0.06), np.radians(np.where(count >= 2, 2.0, 6.0))


@dataclass(frozen=True)
class Choice:
    camera: str
    pan_deg: float = 0.0       # the gimbal's

    def __str__(self) -> str:
        return f"gimbal {self.pan_deg:+.0f}" if self.camera == "gimbal" else self.camera


@dataclass
class Estimate:
    x: float
    y: float
    yaw: float
    sxy: float                 # 1 sigma, m, each way
    syaw: float                # rad

    def corrected(self, x: float, y: float, yaw: float, sxy: float, syaw: float) -> "Estimate":
        k, q = self.sxy ** 2 / (self.sxy ** 2 + sxy ** 2), self.syaw ** 2 / (self.syaw ** 2 + syaw ** 2)
        return Estimate(self.x + k * (x - self.x), self.y + k * (y - self.y),
                        self.yaw + q * math.remainder(yaw - self.yaw, 2 * math.pi),
                        self.sxy * math.sqrt(1 - k), self.syaw * math.sqrt(1 - q))


@dataclass
class Scheduler:
    arena: dict
    car: dict
    cameras: tuple = ("gimbal", "front", "rear", "left", "right")
    pans: tuple = (-90.0, -45.0, 0.0, 45.0, 90.0)
    places: int = 40
    worth: float = 0.15        # nats per second below which it is better to go on (0.15: 7 % less error after a second)
    kept: dict = field(default_factory=lambda: defaultdict(lambda: [1.0, 1.0]))      # -> [times kept, times expected] + 1

    def __post_init__(self) -> None:
        size = float(self.arena["tag_size_m"]) / 2.0
        tags = self.arena["tags"]
        self.centre = np.array([t["center_m"] for t in tags], float)
        face = np.radians([float(t["facing_deg"]) for t in tags])
        self.normal = np.column_stack([np.cos(face), np.sin(face), np.zeros(len(tags))])
        right = np.column_stack([-np.sin(face), np.cos(face), np.zeros(len(tags))]) * size
        up = np.array([0.0, 0.0, size])
        self.corners = np.stack([self.centre - right + up, self.centre + right + up, self.centre + right - up,
                                 self.centre - right - up], axis=1)                    # tags x 4 x 3
        folder = HERE / "calibration_patterns" / "captures"
        self.lens = {c: (np.load(folder / c / "camera_0_K.npy").astype(float),
                         np.load(folder / c / "camera_0_D.npy").astype(float).ravel()[:4].reshape(4, 1)) for c in self.cameras}
        self.noise = np.random.default_rng(0).standard_normal((self.places, 3))
        self.noise[0] = 0.0
        self.choices = [Choice(c) for c in self.cameras if c != "gimbal"]
        if "gimbal" in self.cameras:
            self.choices += [Choice("gimbal", p) for p in self.pans]
        self.on_car = {a: np.linalg.inv(car_T_camera(self.car["gimbal_tags"], a.pan_deg) if a.camera == "gimbal"
                                        else car_from_camera(self.car["camera_mounts"][a.camera])) for a in self.choices}

    def seen(self, a: Choice, poses: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(how many tags are whole in the picture, m to the nearest) from each pose (x, y, yaw)."""
        c, s = np.cos(poses[:, 2]), np.sin(poses[:, 2])
        d = self.corners[None] - np.column_stack([poses[:, :2], np.zeros(len(poses))])[:, None, None]      # poses x tags x 4 x 3
        car = np.stack([c[:, None, None] * d[..., 0] + s[:, None, None] * d[..., 1],
                        -s[:, None, None] * d[..., 0] + c[:, None, None] * d[..., 1], d[..., 2]], axis=-1)
        T = self.on_car[a]
        cam = car @ T[:3, :3].T + T[:3, 3]
        w, h = PICTURE[a.camera]
        K, D = self.lens[a.camera]
        px = cv2.fisheye.projectPoints(cam.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, D)[0].reshape(cam.shape[:3] + (2,))
        inside = ((cam[..., 2] > 0.02) & (px > 4).all(-1) & (px[..., 0] < w - 4) & (px[..., 1] < h - 4)).all(-1)
        eye = np.linalg.inv(T)[:3, 3]
        at = np.stack([poses[:, 0] + c * eye[0] - s * eye[1], poses[:, 1] + s * eye[0] + c * eye[1],
                       np.full(len(poses), eye[2])], axis=-1)
        to = at[:, None] - self.centre[None]
        far = np.linalg.norm(to, axis=-1)
        inside &= ((to * self.normal[None]).sum(-1) / far > math.cos(math.radians(OBLIQUE_DEG))) & (far >= NEAREST_M[a.camera])
        return inside.sum(-1), np.where(inside, far, np.inf).min(-1)

    def seconds(self, a: Choice, pan_now: float) -> float:
        turn = abs(a.pan_deg - pan_now) if a.camera == "gimbal" else 0.0
        return SECONDS[a.camera] + (GIMBAL_SETTLE_S + turn / GIMBAL_DPS if turn > 1.0 else 0.0)

    def fixes(self, a: Choice, e: Estimate) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(sees a tag, 1 sigma m, 1 sigma rad of its fix) from each of the places drawn from `e`."""
        n, near = self.seen(a, np.array([e.x, e.y, e.yaw]) + self.noise * (e.sxy, e.sxy, e.syaw))
        near = np.where(n > 0, near, 1.0)
        return (n > 0, *(look_sigmas(near) if a.camera in ("gimbal", "left", "right") else tag_sigmas(n, near)))

    def gain(self, a: Choice, e: Estimate, known: Estimate | None = None) -> float:
        """nats expected from one picture, were nothing in the way. `known`: what will be known without it (`after`)."""
        sees, sxy, syaw = self.fixes(a, e)
        k = known or e
        nats = np.log1p((k.sxy / sxy) ** 2) + 0.5 * np.log1p((k.syaw / syaw) ** 2)      # x and y, and the heading
        return float(np.where(sees, nats, 0.0).mean())

    def trust(self, a: Choice, e: Estimate) -> float:
        kept, expected = self.kept[self._about(a, e)]
        return kept / expected

    def after(self, e: Estimate, coming) -> Estimate:
        """`e` once the pictures of the choices `coming` have been worked out, as far as they can be expected to help."""
        ixy, iyaw = 1.0 / e.sxy ** 2, 1.0 / e.syaw ** 2
        for a in coming:
            sees, sxy, syaw = self.fixes(a, e)
            r = self.trust(a, e)
            ixy += r * float((sees / sxy ** 2).mean())
            iyaw += r * float((sees / syaw ** 2).mean())
        return replace(e, sxy=ixy ** -0.5, syaw=iyaw ** -0.5)

    def _about(self, a: Choice, e: Estimate) -> tuple:
        return str(a), round(e.x / CELL_M), round(e.y / CELL_M), round(math.degrees(e.yaw) / CELL_DEG) % round(360 / CELL_DEG)

    def values(self, e: Estimate, pan_now: float = 0.0, used=(), known: Estimate | None = None) -> list[tuple[float, Choice]]:
        """Every choice not yet used at this stop with its value (nats per second), the best first."""
        return sorted(((self.trust(a, e) * self.gain(a, e, known) / self.seconds(a, pan_now), a)
                       for a in self.choices if a not in used), key=lambda v: -v[0])

    def choose(self, e: Estimate, enough_m: float, enough_rad: float, pan_now: float = 0.0, used=(),
               known: Estimate | None = None) -> Choice | None:
        """What to look at next; None: sure enough already, or nothing here is worth its time."""
        k = known or e
        if k.sxy <= enough_m and k.syaw <= enough_rad:
            return None
        value, best = next(iter(self.values(e, pan_now, used, known)), (0.0, None))
        return best if value >= self.worth else None

    def learn(self, a: Choice, e: Estimate, fixed: bool) -> None:
        """What came of a choice made at `e`: a fix or none."""
        n = self.kept[self._about(a, e)]
        n[0] += fixed
        n[1] += 1.0


def load(**kw) -> Scheduler:
    return Scheduler(json.loads((HERE / "arena_map.json").read_text(encoding="utf-8")),
                     json.loads((HERE / "car_nav.json").read_text(encoding="utf-8")), **kw)
