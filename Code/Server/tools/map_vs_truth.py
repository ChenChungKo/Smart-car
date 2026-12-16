#!/usr/bin/env python3
"""An explored map (tools/explore_map.py) against the blocks' true places of a layout, only for checking.

    python3 tools/map_vs_truth.py explore-20261206-171549            # layout A
    python3 tools/map_vs_truth.py explore-20261206-171549 --layout B
Prints how much of the occupied cells lie on a true wall/block, how many free cells lie inside one (dangerous), how
near the car's body came to a true wall/block on its drives and in its turning circles (from the tag poses of
console.log), and how much of each quarter of the arena is still unknown. Writes <run>/map_vs_truth.png.
"""
from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path

import cv2
import numpy as np

SERVER = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(SERVER), str(SERVER / "tools")]
import stop_map as sm  # noqa: E402
from scene_eval import ARENA, SCENE, Truth  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--layout", default="A")
    a = ap.parse_args()
    run = SCENE / a.run
    g = sm.Grid()
    pgm = cv2.imread(str(run / "map.pgm"), 0)[::-1]
    free, occ = pgm == 254, pgm == 0
    lab = Truth(SCENE / a.layout / "truth.json").label(g.x, g.y)
    inside = (g.x > 0) & (g.x < ARENA[0]) & (g.y > 0) & (g.y < ARENA[1])
    solid, ramp = lab > 0, lab < 0
    d_solid = cv2.distanceTransform((~solid).astype(np.uint8), cv2.DIST_L2, 5)
    core = cv2.erode(solid.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    o = occ & inside
    print(f"occupied {o.sum()} cells: {100 * (o & (d_solid <= 3)).sum() / max(o.sum(), 1):.0f}% within 3 cm of a true wall/block, "
          f"{(o & ramp).sum()} on the ramp, {(o & (d_solid > 3) & ~ramp).sum()} elsewhere (false)")
    print(f"free {(free & inside).sum()} cells; free 2+ cm inside a true wall/block (dangerous): {(free & core).sum()}")
    # how near the body came, from the tag poses in the log
    poses = []
    for line in (run / "console.log").read_text(encoding="utf-8").splitlines():
        m = re.search(r"(?:tags:|front\+rear at start:) x=\s*([\d.]+) y=\s*([\d.]+) cm\s+h=\s*([+-][\d.]+)", line)
        if m:
            p = (float(m.group(1)) / 100, float(m.group(2)) / 100, math.radians(float(m.group(3))))
            if not poses or poses[-1] != p:
                poses.append(p)
    hard = lab != 0                       # walls, blocks and the ramp: the car may not touch any
    gap = lambda p: float(np.where(hard, sm.body_distance(g, p), 9.0).min() * 100)
    if len(poses) > 1:
        drive, turn = 99.0, 99.0
        for p, q in zip(poses, poses[1:]):
            L = math.hypot(q[0] - p[0], q[1] - p[1])
            yaw = math.atan2(q[1] - p[1], q[0] - p[0]) if L > 0.03 else p[2]
            drive = min(drive, min(gap((p[0] + s * (q[0] - p[0]), p[1] + s * (q[1] - p[1]), yaw)) for s in np.linspace(0, 1, 15)))
            turn = min(turn, min(gap((q[0], q[1], math.radians(h))) for h in range(0, 360, 10)))
        print(f"{len(poses)} tag poses; body nearest a true wall/block/ramp: {drive:.1f} cm on the drives, {turn:.1f} cm in the turning circles")
    unknown = ~free & ~occ & inside
    W, H = ARENA
    for name, sel in (("bottom-left", (g.x < W / 2) & (g.y < H / 2)), ("bottom-right", (g.x >= W / 2) & (g.y < H / 2)),
                      ("top-left", (g.x < W / 2) & (g.y >= H / 2)), ("top-right", (g.x >= W / 2) & (g.y >= H / 2))):
        floor = sel & inside & (lab == 0)
        print(f"  {name:12s}: unknown {100 * (unknown & floor).sum() / floor.sum():3.0f}% of its open floor")
    img = cv2.imread(str(run / "map_final.png"))
    if img is not None:
        k, head = 4, 44
        for mask, col in ((solid & inside, (0, 0, 255)), (ramp, (255, 128, 0))):
            m = cv2.resize(mask[::-1].astype(np.uint8), None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST)
            cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(img, [c + np.array([0, head]) for c in cs], -1, col, 1)
        cv2.putText(img, "red = true blocks, light blue = ramp (truth.json, only for checking)", (8, img.shape[0] - 8), 0, 0.4, (0, 0, 200), 1)
        cv2.imwrite(str(run / "map_vs_truth.png"), img)


if __name__ == "__main__":
    main()
