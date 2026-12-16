#!/usr/bin/env python3
"""Two pictures taken from two places must put a foot at one point of the floor (foot_cam.cross_check). Offline, on saved
patrol looks: every pair of looks of one run less than 4 s apart between which the camera moved 6 cm or more.

    python3 tools/foot_parallax.py [picture.jpg]     # table; with a file name also a picture of some pairs
"""
from __future__ import annotations
import json, math, sys
from pathlib import Path
import cv2
import numpy as np
SERVER = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SERVER)); sys.path.insert(0, str(SERVER / "tools"))
import foot_eval as fe
import foot_cam as fc


def pairs(cam, rows, min_move=0.06, max_dt=4.0):
    def eye(r):
        m = cam.mount(r["pan"]); x, y, yaw = r["pose"]
        return np.array([x + math.cos(yaw) * m["x_m"] - math.sin(yaw) * m["y_m"], y + math.sin(yaw) * m["x_m"] + math.cos(yaw) * m["y_m"]])
    for i, b in enumerate(rows):
        for a in rows[max(i - 8, 0):i][::-1]:
            if a["run"] == b["run"] and b["t"] - a["t"] < max_dt and np.hypot(*(eye(a) - eye(b))) >= min_move:
                yield a, b
                break


def main():
    car = json.loads((SERVER / "car_nav.json").read_text(encoding="utf-8"))
    cam = fc.FootCamera(car)
    rows = fe.looks()
    counts = np.zeros(3, int)          # contradicted, cannot tell, confirmed
    shown = []
    views = {}
    def view(r):
        if r["path"] not in views:
            frame = cv2.imread(r["path"])
            views[r["path"]] = None if frame is None else cam.observe(frame, r["pan"], keep_frame=True)
        return views[r["path"]]
    n = 0
    for a, b in pairs(cam, rows):
        va, vb = view(a), view(b)
        if va is None or vb is None:
            continue
        n += 1
        status = fc.cross_check(cam, va, a["pose"], vb, b["pose"])
        has = ~np.isnan(vb.points[:, 0])
        for k in (-1, 0, 1):
            counts[k + 1] += int((status[has] == k).sum())
        if (status == -1).sum() >= 6 and len(shown) < 6 and n % 7 == 0:
            img = cam.draw(vb)
            for c, r, st in zip(vb.cols, vb.rows, status):
                if 0 <= r < fc.HEIGHT and st:
                    cv2.circle(img, (int(c), int(r)), 4, (0, 220, 0) if st > 0 else (0, 0, 255), 1)
            shown.append(np.hstack([cv2.resize(cam.draw(va), (480, 360)), cv2.resize(img, (480, 360))]))
        if len(views) > 40:
            views.clear()
    told = counts[0] + counts[2]
    print(f"{n} pairs of looks; {counts.sum()} feet in the later look")
    print(f"  the earlier look can tell for {told} ({told / counts.sum() * 100:.0f}%): same place {counts[2]} ({counts[2] / told * 100:.1f}%), "
          f"saw floor there {counts[0]} ({counts[0] / told * 100:.1f}%)")
    if len(sys.argv) > 1 and shown:
        cv2.imwrite(sys.argv[1], np.vstack(shown[:4]))


if __name__ == "__main__":
    main()
