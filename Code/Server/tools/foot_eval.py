#!/usr/bin/env python3
"""Offline check of the foot line on saved patrol looks (nothing moves): each look has the picture, the gimbal pan,
the car pose, the IMU tilt and the ultrasonic range taken at the same moment.

Two references, neither needs a ruler:
- echo: the ultrasonic turns with the camera, so the nearest foot point inside its beam should be at the echo's range.
- wall: the arena is known, so no foot point can lie behind a wall; where nothing stands in front, the foot is the wall.

    python3 tools/foot_eval.py            # table for the detector in foot_cam.py
    python3 tools/foot_eval.py --old      # the detector kept as foot_cam_old.py, for comparison
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
from pathlib import Path

import cv2
import numpy as np

SERVER = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SERVER))
from route_common import SONIC_ARM_M, SONIC_PIVOT_M  # noqa: E402

ARENA = (1.39, 1.40)
BEAM_DEG = 12.0
USE_TILT = False     # the old detector was run with the IMU tilt applied


def looks(max_turn=None):
    """Every saved look with a picture: dict(path, pan, echo, pose, tilt)."""
    out = []
    for d in sorted(glob.glob(str(SERVER / "route_follow_debug/patrol/2026*"))):
        f = d + "/looks.jsonl"
        if not os.path.exists(f):
            continue
        for line in open(f):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            p = f"{d}/looks/{r.get('file')}"
            if r.get("file") and os.path.exists(p) and r.get("used") == "camera and echo":
                out.append(dict(path=p, pan=r["pan"], echo=r["echo"], pose=r["pose"], t=r["t"], tilt=tuple(r.get("tilt", (0, 0))), run=os.path.basename(d)))
    return out


def wall_range(origin, bearing):
    """Metres from a world point along a bearing to the arena wall."""
    c, s = math.cos(bearing), math.sin(bearing)
    best = math.inf
    for wall, o, d in ((0.0, origin[0], c), (ARENA[0], origin[0], c), (0.0, origin[1], s), (ARENA[1], origin[1], s)):
        if abs(d) > 1e-9 and (wall - o) / d > 0:
            best = min(best, (wall - o) / d)
    return best


def measure(cam, look, frame=None):
    """Per look: foot ranges against the echo and the wall."""
    from foot_cam import HEIGHT
    frame = cv2.imread(look["path"]) if frame is None else frame
    view = cam.observe(frame, look["pan"], tilt=look["tilt"] if USE_TILT else (0.0, 0.0))
    px, py, yaw = look["pose"]
    c, s = math.cos(yaw), math.sin(yaw)
    a = math.radians(look["pan"])
    son = np.array([SONIC_PIVOT_M + SONIC_ARM_M * math.cos(a), SONIC_ARM_M * math.sin(a)])
    m = cam.mount(look["pan"])
    camxy = np.array([m["x_m"], m["y_m"]])
    ok = ~np.isnan(view.points[:, 0])
    pts = view.points[ok]
    res = dict(n=int(ok.sum()), close=len(view.close), view=view)
    # wall: range of each foot point from the camera against the wall along the same bearing
    if len(pts):
        d = pts - camxy
        rng = np.hypot(d[:, 0], d[:, 1])
        brg = np.arctan2(d[:, 1], d[:, 0]) + yaw
        cw = np.array([px + c * camxy[0] - s * camxy[1], py + s * camxy[0] + c * camxy[1]])
        wall = np.array([wall_range(cw, b) for b in brg])
        res["wall_diff"] = rng - wall                 # > 0: behind the wall (impossible); about 0: the wall; < 0: something in front
    # echo: nearest foot point inside the beam, from the ultrasonic's face
    if len(pts):
        d = pts - son
        rng = np.hypot(d[:, 0], d[:, 1])
        off = np.degrees(np.abs((np.arctan2(d[:, 1], d[:, 0]) - a + math.pi) % (2 * math.pi) - math.pi))
        inside = off <= BEAM_DEG
        if inside.any():
            res["cam_range"] = float(rng[inside].min())
    if len(view.close):
        d = view.close - son
        res["close_range"] = float(np.hypot(d[:, 0], d[:, 1]).min())
    return res


def table(cam, rows, label):
    err, near_false, behind, n_pts, miss = [], 0, 0, 0, 0
    wall_err = []
    with_echo = 0
    for look in rows:
        frame = cv2.imread(look["path"])
        if frame is None:               # a picture cut short when the Pi lost power
            continue
        r = measure(cam, look, frame)
        if "wall_diff" in r:
            wd = r["wall_diff"]
            n_pts += len(wd)
            behind += int((wd > 0.06).sum())
            wall_err.extend(wd[np.abs(wd) < 0.06])
        e = look["echo"]
        if e is not None and 0.10 <= e <= 0.45:
            with_echo += 1
            cr = r.get("cam_range")
            if cr is None:
                miss += 1
            else:
                err.append(cr - e)
        elif e is None or e > 0.60:
            if r.get("cam_range") is not None and r["cam_range"] < 0.40:
                near_false += 1
    err = np.array(err)
    wall_err = np.array(wall_err)
    print(f"== {label}: {len(rows)} looks")
    print(f"  echo 10-45 cm: {with_echo} looks; camera saw nothing in the beam in {miss}")
    print(f"    camera - echo: median {np.median(err)*100:+.1f} cm, |err| median {np.median(np.abs(err))*100:.1f}, within 3 cm {np.mean(np.abs(err)<0.03)*100:.0f}%, "
          f"nearer by >5 cm {np.mean(err<-0.05)*100:.0f}%, farther by >5 cm {np.mean(err>0.05)*100:.0f}%")
    print(f"  no echo within 60 cm but the camera has a foot within 40 cm of the beam: {near_false} looks")
    print(f"  wall: {n_pts} foot points, behind the wall by >6 cm: {behind} ({behind/max(n_pts,1)*100:.1f}%); on the wall (+-6 cm): {len(wall_err)}, "
          f"median {np.median(wall_err)*100:+.1f} cm, spread (MAD) {np.median(np.abs(wall_err-np.median(wall_err)))*100:.1f} cm")
    return err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", action="store_true")
    ap.add_argument("--every", type=int, default=1)
    args = ap.parse_args()
    global USE_TILT
    if args.old:
        USE_TILT = True
        import foot_cam_old as fc
    else:
        import foot_cam as fc
    car = json.loads((SERVER / "car_nav.json").read_text(encoding="utf-8"))
    cam = fc.FootCamera(car)
    cam.geometry["pitch_deg"] = float(car.get("nav", {}).get("gimbal_pitch_deg", cam.geometry["pitch_deg"]))
    table(cam, looks()[::args.every], "old detector" if args.old else "foot_cam.py")


if __name__ == "__main__":
    main()
