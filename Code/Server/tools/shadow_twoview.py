#!/usr/bin/env python3
"""Two views of the same floor, from two stops of a patrol (the idea of Xue et al., IJCV 2023, "Indoor obstacle
discovery on reflective ground": what lies ON the floor plane agrees between two views taken from known poses, what
stands above it does not, and a mirror image on a glossy floor behaves like a thing BELOW the floor).

Plane sweep: for every pixel of look A, its ray is cut at heights h = -12 .. +20 cm, the point is looked up in look B
(car poses and gimbal pans of both looks known), and the colour difference (log RGB, after one gain per channel for
the two exposures, summed over a 7 x 7 window) is the cost of that height. A shadow is painted on the floor: lowest cost
at h = 0 although it is dark. A face standing up: lowest cost above 0, or none (seen differently). A mirror image:
lowest cost below 0.

    python3 tools/shadow_twoview.py            # the 28 labelled pictures with a partner look (partners.json)
Saves route_follow_debug/shadow_study/twoview/ (height maps) and twoview.json, prints the scores.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

SERVER = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SERVER), str(SERVER / "tools")]
from shadow_eval import OUT, auc, foot_line, load, masks  # noqa: E402

HEIGHTS = np.round(np.arange(-0.12, 0.201, 0.01), 3)
STEP = 2               # every 2nd pixel of A
WIN = 7


def record(run, name):
    for line in open(SERVER / f"route_follow_debug/patrol/{run}/looks.jsonl"):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("file", "").startswith(name):
            return r
    return None


def to_world(pose, p):
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    return np.column_stack([x + c * p[:, 0] - s * p[:, 1], y + s * p[:, 0] + c * p[:, 1], p[:, 2]])


def to_car(pose, w):
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = w[:, 0] - x, w[:, 1] - y
    return np.column_stack([c * dx + s * dy, -s * dx + c * dy, w[:, 2]])


def sweep(cam, img_a, rec_a, img_b, rec_b):
    """(cost per height (H, h, w), valid mask per height) on the STEP grid of A."""
    hh, ww = 480 // STEP, 640 // STEP
    xs, ys = np.meshgrid(np.arange(ww) * STEP + STEP / 2, np.arange(hh) * STEP + STEP / 2)
    pix = np.column_stack([xs.ravel(), ys.ravel()])
    t = cam.pose(rec_a["pan"])
    dirs = (t[:3, :3] @ cam.rays(pix).T).T
    origin = t[:3, 3]
    la = np.log(cv2.resize(img_a, (ww, hh), interpolation=cv2.INTER_AREA).astype(np.float32) + 1.0)
    lb_full = np.log(img_b.astype(np.float32) + 1.0)
    costs = np.full((len(HEIGHTS), hh, ww), np.inf, np.float32)
    samples = []
    for k, h in enumerate(HEIGHTS):
        s = (h - origin[2]) / np.where(np.abs(dirs[:, 2]) > 1e-6, dirs[:, 2], np.nan)
        ok = s > 0.02
        p = origin + s[:, None] * dirs
        p[~ok] = np.nan
        pb = cam.pixels(to_car(rec_b["pose"], to_world(rec_a["pose"], p)), rec_b["pan"])
        mx = pb[:, 0].reshape(hh, ww).astype(np.float32)
        my = pb[:, 1].reshape(hh, ww).astype(np.float32)
        inside = (mx >= 0) & (mx < 639) & (my >= 0) & (my < 479)
        warped = cv2.remap(lb_full, np.nan_to_num(mx, nan=-1), np.nan_to_num(my, nan=-1), cv2.INTER_LINEAR)
        samples.append((warped, inside))
    # one gain per channel between the two exposures, from h = 0 where both see the floor's colour family
    w0, in0 = samples[list(HEIGHTS).index(0.0)]
    below = np.zeros((hh, ww), bool)
    below[hh // 2:] = True
    sel = in0 & below
    gain = np.median((la - w0)[sel], axis=0) if sel.sum() > 500 else np.zeros(3)
    for k, (warped, inside) in enumerate(samples):
        d = np.abs(la - (warped + gain)).mean(axis=2)
        d[~inside] = np.nan
        valid = cv2.boxFilter((~np.isnan(d)).astype(np.float32), -1, (WIN, WIN))
        c = cv2.boxFilter(np.nan_to_num(d, nan=0.0), -1, (WIN, WIN)) / np.maximum(valid, 1e-3)
        c[valid < 0.6] = np.inf
        costs[k] = c
    return costs


def main():
    import light_eval as le
    cam = le.camera()
    cols, looks = load()
    partners = json.loads((OUT / "partners.json").read_text())
    (OUT / "twoview").mkdir(parents=True, exist_ok=True)
    res = []
    tiles = []
    for i, lk in enumerate(looks):
        if lk["key"] not in partners:
            continue
        run, name = lk["key"].split("/")
        pname = partners[lk["key"]][0]
        ra, rb = record(run, name), record(run, pname)
        img_a = cv2.imread(str(lk["path"]))
        img_b = cv2.imread(str(SERVER / f"route_follow_debug/patrol/{run}/looks/{pname}.jpg"))
        costs = sweep(cam, img_a, ra, img_b, rb)
        best = np.argmin(costs, axis=0)
        cmin = np.min(costs, axis=0)
        c0 = costs[list(HEIGHTS).index(0.0)]
        h_best = HEIGHTS[best]
        known = np.isfinite(c0)
        # on the floor: h = 0 explains it about as well as the best height, and well
        on_floor = known & (c0 <= cmin + 0.02) & (c0 < 0.12)
        line = foot_line(cols, lk["rows"])
        floor, obj = masks(line)
        fl, ob = floor[::STEP, ::STEP], obj[::STEP, ::STEP]
        a = np.log(cv2.resize(img_a, (320, 240), interpolation=cv2.INTER_AREA).astype(np.float32) + 1).mean(axis=2)
        lit = np.median(a[fl & known]) if (fl & known).sum() > 50 else np.nan
        dark_floor = fl & known & (a < lit - np.log(1 / 0.75))        # floor darker than 3/4 of the lit floor: shadows
        dark_obj = ob & known & (a < lit - np.log(1 / 0.75))          # dark things (grey / black foam) at the foot
        row = dict(key=lk["key"], i=i, partner=pname, dist=partners[lk["key"]][1],
                   auc_c0=auc(c0[ob & known], c0[fl & known]) if (ob & known).sum() > 30 and (fl & known).sum() > 30 else None,
                   floor_on_plane=float(on_floor[fl & known].mean()) if (fl & known).sum() else None,
                   obj_on_plane=float(on_floor[ob & known].mean()) if (ob & known).sum() else None,
                   dark_floor_on_plane=float(on_floor[dark_floor].mean()) if dark_floor.sum() > 30 else None,
                   dark_obj_on_plane=float(on_floor[dark_obj].mean()) if dark_obj.sum() > 30 else None,
                   n_dark_floor=int(dark_floor.sum()), n_dark_obj=int(dark_obj.sum()))
        res.append(row)
        # picture: A | B | height map (blue below the floor, green on it, red above, black unknown)
        hm = np.zeros((240, 320, 3), np.uint8)
        hm[known & (h_best < -0.015)] = (255, 120, 0)
        hm[on_floor] = (0, 200, 0)
        hm[known & ~on_floor & (h_best > 0.015)] = (0, 0, 255)
        hm[known & ~on_floor & (np.abs(h_best) <= 0.015)] = (0, 200, 255)
        hm = cv2.resize(hm, (640, 480), interpolation=cv2.INTER_NEAREST)
        for x in range(0, 640, 3):
            if line[x] < 478:
                cv2.circle(hm, (x, int(line[x])), 1, (255, 255, 255), -1)
        t = np.hstack([img_a, img_b, hm])
        cv2.putText(t, f"{i:02d} {lk['key']} + {pname} ({partners[lk['key']][1]*100:.0f} cm)", (10, 30), 0, 0.9, (255, 255, 255), 2)
        cv2.imwrite(str(OUT / "twoview" / f"{i:02d}.jpg"), cv2.resize(t, (1440, 360)), [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(f"{i:02d} AUC {row['auc_c0'] if row['auc_c0'] is None else round(row['auc_c0'], 3)}  floor on plane {row['floor_on_plane']:.2f}  "
              f"objects on plane {row['obj_on_plane'] if row['obj_on_plane'] is None else round(row['obj_on_plane'], 2)}  "
              f"dark floor {row['dark_floor_on_plane'] if row['dark_floor_on_plane'] is None else round(row['dark_floor_on_plane'], 2)}  "
              f"dark objects {row['dark_obj_on_plane'] if row['dark_obj_on_plane'] is None else round(row['dark_obj_on_plane'], 2)}", flush=True)
    (OUT / "twoview.json").write_text(json.dumps(res))
    g = lambda k: [r[k] for r in res if r[k] is not None]
    print(f"\n{len(res)} pairs: AUC (cost at the floor plane, objects vs floor) mean {np.mean(g('auc_c0')):.3f}")
    print(f"share judged ON the floor plane: floor {np.mean(g('floor_on_plane')):.2f}, objects {np.mean(g('obj_on_plane')):.2f}, "
          f"DARK floor (shadows) {np.mean(g('dark_floor_on_plane')):.2f} in {len(g('dark_floor_on_plane'))} pictures, "
          f"DARK objects (grey/black foam) {np.mean(g('dark_obj_on_plane')):.2f} in {len(g('dark_obj_on_plane'))} pictures")


if __name__ == "__main__":
    main()
