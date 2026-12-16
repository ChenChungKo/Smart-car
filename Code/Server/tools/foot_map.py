#!/usr/bin/env python3
"""The map a saved run's looks give, drawn: camera feet and echoes put in exactly as patrol/sensing.py does, with the
detector in foot_cam.py (right) and, for comparison, the one kept as foot_cam_old.py with the IMU tilt (left).

    python3 tools/foot_map.py RUN out.jpg       # RUN: a folder name under route_follow_debug/patrol
"""
from __future__ import annotations
import json, math, sys
from pathlib import Path
import cv2
import numpy as np
SERVER = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SERVER)); sys.path.insert(0, str(SERVER / "tools"))
import foot_eval as fe
from patrol.sensing import camera_into_map
from patrol.world import FREE, OCCUPIED, RES_M, World
from route_common import SONIC_ARM_M, SONIC_PIVOT_M


def build(cam, rows, use_tilt):
    world = World(fe.ARENA)
    for r in rows:
        frame = cv2.imread(r["path"])
        px, py, yaw = r["pose"]
        a = math.radians(r["pan"])
        if r["echo"] is not None:
            c, s = math.cos(yaw), math.sin(yaw)
            ox, oy = SONIC_PIVOT_M + SONIC_ARM_M * math.cos(a), SONIC_ARM_M * math.sin(a)
            world.add_sonic((px + c * ox - s * oy, py + s * ox + c * oy), yaw + a, r["echo"])
        if frame is None:
            continue
        if use_tilt:                                    # as it ran on 2026-11-14: the IMU's tilt in every projection
            flat = type(cam).project
            cam.project = lambda pixels, pan, tilt=tuple(r["tilt"]), flat=flat: flat(cam, pixels, pan, tilt)
        camera_into_map(cam, world, cam.observe(frame, r["pan"]), r["pose"])
    return world


def picture(world, rows, title, k=4):
    log = world.snapshot()
    img = np.full(log.shape, 150, np.uint8)
    img[log < FREE] = 255
    img[log > OCCUPIED] = 0
    img = cv2.cvtColor(cv2.resize(np.flipud(img.T), None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
    h = img.shape[0]
    for a, b in zip(rows[:-1], rows[1:]):
        p = lambda r: (int(r["pose"][0] / RES_M * k), h - int(r["pose"][1] / RES_M * k))
        cv2.line(img, p(a), p(b), (0, 140, 255), 1, cv2.LINE_AA)
    cv2.putText(img, title, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1, cv2.LINE_AA)
    return img


def main():
    run, out = sys.argv[1], sys.argv[2]
    rows = [r for r in fe.looks() if r["run"] == run]
    car = json.loads((SERVER / "car_nav.json").read_text(encoding="utf-8"))
    import foot_cam, foot_cam_old
    old = foot_cam_old.FootCamera(car)
    old.geometry["pitch_deg"] = float(car.get("nav", {}).get("gimbal_pitch_deg", old.geometry["pitch_deg"]))
    new = foot_cam.FootCamera(car)
    cv2.imwrite(out, np.hstack([picture(build(old, rows, True), rows, f"{run} old detector"), picture(build(new, rows, False), rows, "new detector")]))


if __name__ == "__main__":
    main()
