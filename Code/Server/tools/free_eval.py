#!/usr/bin/env python3
"""How far can the gimbal camera be trusted to say "the floor is free up to here"? Offline, on saved patrol looks.

The known arena walls are the test obstacle: each image column of each look is followed along the floor until it meets a
wall (car pose from the tags, camera mount from car_nav.json "gimbal_tags"). That is where the foot should be when nothing
stands in front. Per column:
  wall     the foot was found at the wall (within max(4 cm, 8% of the range): the pose is off by 2-4 cm): how far off
  front    the foot was found nearer: a block in front of the wall, or something seen that is not there
  none     no foot in the column: the floor would be called free through the wall
  behind   a foot behind the wall: the same. These two are the errors that make the car drive into something.
Binned by the wall's range from the lens. No range cut: the detector's rows are used as they are.

    python3 tools/free_eval.py [--old] [--every N] [--out table.json]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

SERVER = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SERVER))
sys.path.insert(0, str(SERVER / "tools"))
import foot_eval as fe  # noqa: E402

BINS = np.array([0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.80, 1.00, 1.25, 1.60])
KINDS = ("wall", "front", "none", "behind")
CAM = None
ARENA = fe.ARENA
_MAP = json.loads((SERVER / "arena_map.json").read_text(encoding="utf-8"))
SHEET_HALF_M = 0.5 * 1.45 * _MAP["tag_size_m"] + 0.01      # foot_cam.TAG_PAPER, and a centimetre of pose
TAGS = [(t["center_m"][0], t["center_m"][1]) for t in _MAP["tags"]]


def on_sheet(x: float, y: float) -> bool:
    """Is this wall point under a tag's white paper sheet (white paper is the floor's colour)?"""
    return any(math.hypot(x - tx, y - ty) < SHEET_HALF_M for tx, ty in TAGS)


def load_cam(old: bool):
    car = json.loads((SERVER / "car_nav.json").read_text(encoding="utf-8"))
    if old:
        import foot_cam_old as fc
    else:
        import foot_cam as fc
    return fc, fc.FootCamera(car)


class Floor:
    """Every scanned pixel's ray, once; per pan only the mount changes."""

    def __init__(self, cam, fc):
        self.cam = cam
        px = np.array([(c, r) for r in range(fc.HEIGHT) for c in cam.columns], np.float64)
        self.rays = cam.rays(px).reshape(fc.HEIGHT, len(cam.columns), 3)

    def car_points(self, pan: float, tilt: tuple[float, float] = (0.0, 0.0)) -> np.ndarray:
        """(HEIGHT, columns, 2) floor points in the car frame, NaN above the horizon; tilt as in FootCamera.project."""
        t = self.cam.pose(pan)
        level = self.cam.level(tilt)
        r = self.rays @ (level @ t[:3, :3]).T
        o = level @ t[:3, 3]
        out = np.full(r.shape[:2] + (2,), np.nan)
        down = r[..., 2] < -1e-3
        s = -o[2] / r[..., 2][down]
        out[down] = o[:2] + s[:, None] * r[..., :2][down]
        return out


def one(look):
    """Per column that meets a wall: (wall range, detected range, run, file, column, pan, standing, on a tag sheet).
    Detected range: inf = no foot in the column, -1 = something reaches the frame bottom."""
    cam, floor, fc = CAM
    img = cv2.imread(look["path"])
    if img is None:
        return None
    cols, rows = cam.feet(img)[:2]
    pan = look["pan"]
    usable = np.abs(cam.angles) <= fc.VIEW_DEG
    pts = floor.car_points(pan)
    m = cam.mount(pan)
    rng = np.hypot(pts[..., 0] - m["x_m"], pts[..., 1] - m["y_m"])
    px, py, yaw = look["pose"]
    c, s = math.cos(yaw), math.sin(yaw)
    wx = px + c * pts[..., 0] - s * pts[..., 1]
    wy = py + s * pts[..., 0] + c * pts[..., 1]
    inside = (wx > 0) & (wx < ARENA[0]) & (wy > 0) & (wy < ARENA[1])
    out = []
    for i in np.flatnonzero(usable):
        if not inside[-1, i]:
            continue                                     # the bottom of the frame is already past a wall: pose off
        outside = np.flatnonzero(~inside[:, i] & ~np.isnan(rng[:, i]))
        if len(outside) == 0:
            continue
        wall_row = outside.max() + 1                     # the lowest floor row inside the arena next to the wall
        if wall_row >= fc.HEIGHT - 1:
            continue
        r_wall = float(rng[wall_row, i])
        d = int(rows[i])
        if d == -1:
            r_det = math.inf
        elif d >= fc.HEIGHT:
            r_det = -1.0
        else:
            r_det = float(rng[d, i]) if not np.isnan(rng[d, i]) else math.inf
        wall_xy = (float(wx[wall_row - 1, i]), float(wy[wall_row - 1, i]))
        out.append((r_wall, r_det, look["run"], Path(look["path"]).name, int(cols[i]), look["pan"], look["still"], on_sheet(*wall_xy)))
    return out


def init(old):
    global CAM
    fc, cam = load_cam(old)
    CAM = (cam, Floor(cam, fc), fc)


def tol(r):
    """How far a foot may be from the wall and still be the wall: the pose (2-4 cm) and the row step grow with range."""
    return np.maximum(0.04, 0.08 * r)


def classify(r_wall, r_det):
    t = tol(r_wall)
    kind = np.full(len(r_wall), "wall", dtype=object)
    kind[r_det < r_wall - t] = "front"
    kind[np.isinf(r_det)] = "none"
    kind[np.isfinite(r_det) & (r_det > r_wall + t)] = "behind"
    return kind


def table(rows):
    r = np.array([x[0] for x in rows])
    d = np.array([x[1] for x in rows])
    k = classify(r, d)
    head = f"{'wall range':>12} {'columns':>8} " + " ".join(f"{c:>6}" for c in KINDS) + f" {'err med':>8} {'|err| P90':>9}"
    lines, res = [head], []
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        b = (r >= lo) & (r < hi)
        n = int(b.sum())
        if n == 0:
            continue
        ew = (d - r)[b & (k == "wall")]
        share = {c: float((b & (k == c)).sum() / n) for c in KINDS}
        row = dict(lo=float(lo), hi=float(hi), n=n, **share,
                   err_med=float(np.median(ew)) if len(ew) else None, err_p90=float(np.percentile(np.abs(ew), 90)) if len(ew) else None)
        res.append(row)
        f = lambda v: "   -" if v is None else f"{v * 100:+5.1f}"
        lines.append(f"{lo * 100:5.0f}-{hi * 100:3.0f} cm {n:8d} " + " ".join(f"{share[c] * 100:5.1f}%" for c in KINDS)
                     + f" {f(row['err_med']):>8} {f(row['err_p90']):>9}")
    return "\n".join(lines), res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", action="store_true", help="foot_cam_old.py")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--out")
    a = ap.parse_args()
    looks = fe.looks()
    for i, lk in enumerate(looks):                 # standing: the pose is the same as a neighbouring look's
        nb = [looks[j] for j in (i - 1, i + 1) if 0 <= j < len(looks) and looks[j]["run"] == lk["run"]]
        lk["still"] = any(math.hypot(lk["pose"][0] - o["pose"][0], lk["pose"][1] - o["pose"][1]) < 0.005
                          and abs(lk["pose"][2] - o["pose"][2]) < 0.01 for o in nb)
    looks = looks[::a.every]
    with Pool(4, initializer=init, initargs=(a.old,)) as pool:
        per = pool.map(one, looks, chunksize=8)
    rows = [x for p in per if p for x in p]
    text, res = table(rows)
    print(f"{len(looks)} looks, {len(rows)} columns that meet a wall (tolerance max(4 cm, 8% of range))")
    print(text)
    for name, keep in (("standing, not on a tag sheet", lambda x: x[6] and not x[7]),
                       ("moving, not on a tag sheet", lambda x: not x[6] and not x[7]),
                       ("tag sheets", lambda x: x[7])):
        sub = [x for x in rows if keep(x)]
        print(f"\n-- {name}: {len({(x[2], x[3]) for x in sub})} looks")
        print(table(sub)[0])
    if a.out:
        Path(a.out).write_text(json.dumps(dict(table=res, columns=rows), ensure_ascii=False))


if __name__ == "__main__":
    main()
