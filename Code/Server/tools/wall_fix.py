"""Where the car stands near a wall, from all three: the ultrasonic's echoes square on the arena's walls give the position,
the wall tags in the gimbal's pictures (the position held) the heading, the IMU the tilt.

For places the tags alone are poor: in front of layout A's ramp (2026-12-07) the front camera sees two tags 1.5 m away at
its rim and the rear none, and the car standing still came out 3-7 cm and 4 deg apart; the echo off the wall 9 cm away
repeats to the mm. Against the tags' pose at 13+ stored runs' stops with 4+ tags (echoes within 8 cm of it, the others
are blocks): walls under 50 cm sd 1.1 cm, about 1 m 2.4 cm.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np

import stop_map as sm
from aruco_localizer import imu_tilt
from route_common import SONIC_ARM_M, SONIC_PIVOT_M
from scene_eval import place_pose

SQUARE_DEG = 15.0     # an echo counts for a wall when the ultrasonic looks this square on it (its cone still holds the wall's
                      # nearest point: 10-15 deg off sd 1.0 cm, 0-5 deg 1.2 cm, walls under 50 cm)
GATE_M = 0.10         # ... and puts the car within this of the tags' pose: else it came off a block in front of the wall


FAR_M, FAR_GATE_M = 0.60, 0.04     # walls farther than FAR_M: the beam is wide there and finds other things (2026-12-07: 80 cm off a
                      # block beside the way to the wall put the car 7 cm off)


def wall_echoes(obs: dict, pose, arena) -> list[tuple[str, int, float, float]]:
    """[(wall, axis 0 x / 1 y, that coordinate of the car's centre m, echo m)], the nearest wall first."""
    yaw, out = pose[2], []
    for wall, normal, axis, at, s in (("right", 0.0, 0, arena[0], 1), ("top", 90.0, 1, arena[1], 1),
                                      ("left", 180.0, 0, 0.0, -1), ("bottom", -90.0, 1, 0.0, -1)):
        looks = []
        for pan, v in obs["pans"].items():
            off = (math.degrees(yaw) + float(pan) - normal + 180.0) % 360.0 - 180.0
            if abs(off) <= SQUARE_DEG and len(v["sonic_cm"]) >= 2:
                looks.append((abs(off), off, float(np.median(v["sonic_cm"])) / 100.0))
        if looks:
            _a, off, d = min(looks)
            b = math.radians(normal + off)
            face = (SONIC_PIVOT_M * math.cos(yaw) + SONIC_ARM_M * math.cos(b),
                    SONIC_PIVOT_M * math.sin(yaw) + SONIC_ARM_M * math.sin(b))[axis]
            out.append((wall, axis, at - s * d - face, d))
    return sorted(out, key=lambda q: q[3])


def wall_pose(folder: Path, obs: dict, arena, far_gate: float = FAR_GATE_M) -> dict | None:
    """dict(pose (x, y, yaw), walls {axis: (wall, echo m)}, res_px, tags_pose) of a stop (rig.capture's folder and obs, with
    "imu"); an axis no wall gives keeps the tags'. None without a tags' pose to start from or tags for the heading."""
    start = place_pose(obs)
    if start is None:
        return None
    gcam = sm.CAMS["gimbal"][0]
    imgs = [(float(p), cv2.imread(str(folder / f"gimbal_pan{float(p):+04.0f}.jpg"))) for p in obs["pans"]]
    imgs = [(p, i) for p, i in imgs if i is not None]
    prior = imu_tilt(obs["imu"]["acc_g"]) if obs.get("imu") else None
    pose, walls, t = tuple(start[:3]), {}, None
    for _ in range(3):                       # the echoes' geometry needs the heading, the heading's fit the position
        at, walls = [start[0], start[1]], {}
        for wall, axis, c, d in wall_echoes(obs, pose, arena):
            if axis not in walls and abs(c - start[axis]) <= (GATE_M if d <= FAR_M else far_gate):
                at[axis], walls[axis] = c, (wall, d)
        t = gcam.tilt_from_tags(imgs, (*at, pose[2]), sm.TAG_CORNERS, prior)
        if t is None:
            return None
        pose = (at[0], at[1], t["yaw"])
    return dict(pose=pose, walls=walls, res_px=t["res_px"], tags_pose=tuple(start[:3]))


def wall_gap(pose, arena, half) -> float:
    """m from the body's nearest corner to the arena's nearest wall."""
    c, s = math.cos(pose[2]), math.sin(pose[2])
    corners = [(pose[0] + a * half[0] * c - b * half[1] * s, pose[1] + a * half[0] * s + b * half[1] * c)
               for a in (-1, 1) for b in (-1, 1)]
    return min(min(x, arena[0] - x, y, arena[1] - y) for x, y in corners)
