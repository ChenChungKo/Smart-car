#!/usr/bin/env python3
"""Draw saved looks with the foot line found (yellow) and where the arena walls meet the floor by the logged pose (red)."""
from __future__ import annotations
import json, math, sys
from pathlib import Path
import cv2
import numpy as np
SERVER = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SERVER)); sys.path.insert(0, str(SERVER / "tools"))
import foot_eval as fe
from foot_cam import car_from_camera
from gimbal_mount import car_T_camera
TAGS = json.loads((SERVER / 'car_nav.json').read_text(encoding='utf-8'))['gimbal_tags']


def wall_pixels(cam, look, tilt=(0.0, 0.0), z=0.0):
    """Pixels of the arena's wall lines at height z, seen from the look's pose."""
    px, py, yaw = look["pose"]
    W, H = fe.ARENA
    t = np.linspace(0, 1, 140)
    segs = [np.column_stack([t * W, 0 * t]), np.column_stack([W + 0 * t, t * H]), np.column_stack([t * W, H + 0 * t]), np.column_stack([0 * t, t * H])]
    T = car_T_camera(TAGS, look["pan"])
    out = []
    c, s = math.cos(yaw), math.sin(yaw)
    for seg in segs:
        dx, dy = seg[:, 0] - px, seg[:, 1] - py
        car = np.column_stack([c * dx + s * dy, -s * dx + c * dy, np.full(len(seg), z)])
        camp = (T[:3, :3].T @ (car - T[:3, 3]).T).T
        ok = camp[:, 2] > 0.02
        if ok.sum() < 2:
            continue
        pix, _ = cv2.fisheye.projectPoints(camp[ok].reshape(-1, 1, 3), np.zeros(3), np.zeros(3), cam.k, cam.d)
        out.append(pix.reshape(-1, 2))
    return out


def draw(cam, look, frame, lines=True):
    view = cam.observe(frame, look["pan"], keep_frame=True)
    img = cam.draw(view, cam.outlines(view, look["pose"], fe.ARENA))
    for z, col in ((0.0, (0, 0, 120)), (0.15, (0, 90, 160))) if lines else ():
        for pix in wall_pixels(cam, look, z=z):
            for a, b in zip(pix[:-1], pix[1:]):
                if np.all(np.abs(a) < 3000) and np.all(np.abs(b) < 3000) and np.hypot(*(a - b)) < 80:
                    cv2.line(img, tuple(int(v) for v in a), tuple(int(v) for v in b), col, 1)
    e = look["echo"]
    cv2.putText(img, f"pan {look['pan']:+.0f}  echo {'-' if e is None else f'{e*100:.0f} cm'}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return img


if __name__ == "__main__":
    import foot_cam as fc
    car = json.loads((SERVER / "car_nav.json").read_text(encoding="utf-8"))
    cam = fc.FootCamera(car)
    cam.geometry["pitch_deg"] = float(sys.argv[2])
    rows = fe.looks()
    idx = [int(i) for i in sys.argv[3:]]
    tiles = [cv2.resize(draw(cam, rows[i], cv2.imread(rows[i]["path"])), (480, 360)) for i in idx]
    while len(tiles) % 3:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(sys.argv[1], np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]))
