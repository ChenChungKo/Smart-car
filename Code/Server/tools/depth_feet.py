#!/usr/bin/env python3
"""Foot line from a single-picture depth network (Depth Anything V2 Small, ONNX), scored on the 50 hand-labelled
gimbal pictures exactly as tools/shadow_eval.py scores foot_cam.py (nothing moves).

How the depth is turned into "what stands up from the floor" (no colour, no brightness):
1. The network gives a relative depth value p per pixel (larger = nearer), its scale unknown and different per picture.
2. The floor plane is known (gimbal camera mount solved from the wall tags, car_nav.json gimbal_tags), so for every
   pixel whose ray reaches the floor the floor's straight-line range from the lens is known.
3. On the floor p is a smooth decreasing function F of that range (checked on the labelled pictures: by straight-line
   range, not by depth along the lens axis, the fisheye's edge columns fall on the same curve). Things standing up are
   nearer than the floor behind them, so their p lies above the curve. F is fitted per picture as medians in
   log(range) bins, made decreasing, starting from a low percentile per bin and keeping a shrinking band around it.
4. Inverting F gives every pixel a range, hence a 3-D point and a height above the floor. In each column the lowest
   row from which the next FOOT_RUN rows stand higher than HEIGHT_M finds the thing; the foot is then the bend of a
   hinge fitted to the heights around it (flat floor below, a face rising linearly above).

    <venv>/bin/python -I tools/depth_feet.py MODEL.onnx [--size 364] [--undistort]
Needs onnxruntime (the system Python has none; a venv with --system-site-packages + pip install onnxruntime).
Output: route_follow_debug/shadow_study/depth/ (results.json, results.txt, sheets).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

SERVER = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SERVER), str(SERVER / "tools")]
import foot_cam  # noqa: E402
from foot_cam import HEIGHT, WIDTH  # noqa: E402
import shadow_eval as se  # noqa: E402
import shadow_survey20 as s20  # noqa: E402

OUT = se.OUT / "depth"
HEIGHT_M = 0.02        # a pixel this high above the floor is part of something standing
FOOT_RUN = 12          # ... and the foot needs this many rows in a row (80 %) above it standing
MAX_FLOOR_M = 2.0      # fit the floor only where it is nearer than this (far floor: g ~ 0, no leverage)
BOTTOM = 6             # a column standing already within this many rows of the bottom reaches the bottom
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])


class Depth:
    def __init__(self, model, size):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        self.s = ort.InferenceSession(str(model), opts, providers=["CPUExecutionProvider"])
        self.h = size
        self.w = int(round(size * WIDTH / HEIGHT / 14)) * 14

    def __call__(self, bgr):
        x = cv2.resize(bgr[:, :, ::-1], (self.w, self.h), interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255
        x = ((x - MEAN) / STD).astype(np.float32).transpose(2, 0, 1)[None]
        y = self.s.run(None, {self.s.get_inputs()[0].name: x})[0][0]
        return cv2.resize(y, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_LINEAR)


class Geometry:
    """Per pixel of the 640 x 480 fisheye picture: ray in the car frame and the floor's inverse depth along it."""

    def __init__(self, cam, undistort_k=None, axis_depth=False):
        t = cam.pose(0.0)              # the pan turns about the vertical: the floor seen from the camera is the same
        self.R, self.o = t[:3, :3], t[:3, 3]
        xs, ys = np.meshgrid(np.arange(WIDTH, dtype=np.float64), np.arange(HEIGHT, dtype=np.float64))
        pix = np.stack([xs.ravel(), ys.ravel()], 1).reshape(-1, 1, 2)
        if undistort_k is None:
            norm = cv2.fisheye.undistortPoints(pix, cam.k, cam.d).reshape(-1, 2)
        else:                          # the picture was undistorted to a pinhole camera with matrix undistort_k
            norm = (pix.reshape(-1, 2) - undistort_k[:2, 2]) / np.diag(undistort_k)[:2]
        r = np.column_stack([norm, np.ones(len(norm))])            # camera ray with z = 1: its length along z = depth Z
        self.w = (self.R @ r.T).T.reshape(HEIGHT, WIDTH, 3)        # car-frame direction per unit depth
        wz = self.w[:, :, 2]
        self.g = np.where(wz < -1e-4, -wz / self.o[2], 0.0)        # 1 / Z_floor (0 where the ray misses the floor)
        norm_w = np.linalg.norm(self.w, axis=2)
        self.uz = wz / norm_w                                       # vertical part of the unit ray
        # the distance the network's value follows: straight-line range on the fisheye picture (checked on the labelled
        # pictures); depth along the lens axis on an undistorted (pinhole) one, as the network was trained
        self.axis_depth = axis_depth
        self.floor_range = np.where(self.g > 0, (1.0 if axis_depth else norm_w) / np.maximum(self.g, 1e-9), np.inf)

    def height(self, r):
        """Height above the floor (m) of the point at that distance (range, or axis depth) along each pixel's ray."""
        return self.o[2] + r * (self.w[:, :, 2] if self.axis_depth else self.uz)


def fit_floor(p, geo, rng, bins=30):
    """F: p on the floor against x = log(range), as medians in range bins made decreasing.
    Start: a low percentile per bin (standing things only push p up); then the median of the points within a shrinking
    band around the curve. Returns (bin centres, curve, share of floor-range pixels kept) or None."""
    m = (geo.floor_range < MAX_FLOOR_M) & np.isfinite(p)
    if m.sum() < 500:
        return None
    x, pv = np.log(geo.floor_range[m]), p[m]
    idx = rng.choice(len(x), min(len(x), 60000), replace=False)
    x, pv = x[idx], pv[idx]
    edges = np.linspace(x.min(), x.max(), bins + 1)
    which = np.clip(np.digitize(x, edges) - 1, 0, bins - 1)
    count = np.bincount(which, minlength=bins)
    ok = count >= 30
    if ok.sum() < 5:
        return None
    centres = 0.5 * (edges[:-1] + edges[1:])
    curve = np.array([np.percentile(pv[which == i], 30) if ok[i] else np.nan for i in range(bins)])
    spread = np.percentile(pv, 95) - np.percentile(pv, 5) + 1e-6

    def tidy(c):
        c = np.interp(centres, centres[ok], c[ok])
        c = np.convolve(np.r_[c[0], c, c[-1]], np.ones(3) / 3, mode="valid")
        return np.minimum.accumulate(c)               # decreasing in range

    curve = tidy(curve)
    keep = np.ones(len(x), bool)
    for tol in (0.10, 0.05, 0.03):
        keep = np.abs(pv - np.interp(x, centres, curve)) < tol * spread
        curve = np.array([np.median(pv[(which == i) & keep]) if ((which == i) & keep).sum() >= 10 else np.nan
                          for i in range(bins)])
        ok = ~np.isnan(curve)
        if ok.sum() < 5:
            return None
        curve = tidy(curve)
    return centres, curve, float(keep.mean())


def height_map(p, geo, fit):
    """Every pixel's height above the floor, its range read off the floor curve F (straight lines past both ends)."""
    centres, curve, _ = fit
    s0 = (curve[1] - curve[0]) / (centres[1] - centres[0])
    s1 = (curve[-1] - curve[-2]) / (centres[-1] - centres[-2])
    s0, s1 = min(s0, -1e-3), min(s1, -1e-3)
    xs = np.r_[centres[0] - 1.0, centres, centres[-1] + 1.0]
    f = np.r_[curve[0] - s0 * 1.0, curve, curve[-1] + s1 * 1.0]
    f = f - np.arange(len(f)) * 1e-9                     # strictly decreasing for the inversion
    x = np.interp(-np.nan_to_num(p, nan=f[-1]), -f, xs, left=xs[0], right=xs[-1])
    return np.where(np.isfinite(p), geo.height(np.exp(x)), np.nan)


def hinge_foot(h, r_d, above=30, below=60):
    """Foot row near r_d: h(row) = c + s * max(0, r_b - row) fitted for every r_b (floor flat, face rising linearly)."""
    lo, hi = max(r_d - above, 0), min(r_d + below, HEIGHT - 1)
    rows = np.arange(lo, hi + 1)
    y = np.nan_to_num(h[lo:hi + 1], nan=0.0)
    best, best_e = r_d, np.inf
    for rb in range(r_d, hi + 1):
        u = np.maximum(0, rb - rows).astype(np.float64)
        A = np.column_stack([np.ones(len(rows)), u])
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        e = float(((A @ coef - y) ** 2).sum())
        if coef[1] > 0 and e < best_e:
            best, best_e = rb, e
    return best


def feet(hmap, horizon_rows, columns):
    """(columns, rows) like FootCamera.feet: -1 = nothing below the horizon, HEIGHT = reaches the bottom."""
    up = hmap > HEIGHT_M
    rows = np.full(len(columns), -1, np.int32)
    for i, c in enumerate(columns):
        col = up[:, c]
        top = int(horizon_rows[i])
        run = np.convolve(col[::-1].astype(np.float32), np.ones(FOOT_RUN) / FOOT_RUN, mode="full")[FOOT_RUN - 1:]
        # run[k] = share standing among rows HEIGHT-1-k ... HEIGHT-k-FOOT_RUN (k counted from the bottom, going up)
        for k in range(0, HEIGHT - top):
            if col[HEIGHT - 1 - k] and run[k] >= 0.8:
                r = hinge_foot(hmap[:, c], HEIGHT - 1 - k)
                rows[i] = HEIGHT if r >= HEIGHT - BOTTOM else r
                break
    return columns, rows


def score(dc, dr, cols, truth_rows):
    out = dict(ok=0, low=0, high=0, missed=0, n=0)
    for c, truth in zip(cols, truth_rows):
        if truth < 0:
            continue
        got = dr[int(np.argmin(np.abs(dc - c)))]
        out["n"] += 1
        if truth >= 474:
            k = "ok" if (got == HEIGHT or got >= 470) else ("missed" if got < 0 else "high")
        elif got < 0:
            k = "missed"
        elif got == HEIGHT:
            k = "low"
        elif abs(got - truth) <= se.FOOT_OK:
            k = "ok"
        else:
            k = "low" if got > truth else "high"
        out[k] += 1
    return out


def colour(h):
    """Height map as colour: floor grey, below the floor blue, standing up yellow -> red (0-10 cm)."""
    v = np.clip(np.nan_to_num(h, nan=0.0) / 0.10, -1, 1)
    img = np.full(h.shape + (3,), 150, np.uint8)
    up = v > HEIGHT_M / 0.10
    if up.any():
        img[up] = cv2.applyColorMap((v[up] * 255).astype(np.uint8).reshape(-1, 1), cv2.COLORMAP_AUTUMN).reshape(-1, 3)
    lo = v < -HEIGHT_M / 0.10
    img[lo] = (200, 120, 40)
    return img


def draw(img, cols, truth, dc, dr, fc, fr, title):
    out = img.copy()
    line = se.foot_line(cols, truth)
    for x in range(0, WIDTH, 2):
        cv2.circle(out, (x, int(min(line[x], HEIGHT - 2))), 1, (0, 255, 0), -1)
    for c, r in zip(fc, fr):
        if 0 <= r < HEIGHT:
            cv2.circle(out, (int(c), int(r)), 2, (0, 255, 255), -1)
    for c, r in zip(dc, dr):
        if 0 <= r < HEIGHT:
            cv2.circle(out, (int(c), int(r) + 3), 2, (0, 0, 255), -1)
        elif r == HEIGHT:
            cv2.circle(out, (int(c), HEIGHT - 4), 2, (255, 0, 255), -1)
    cv2.putText(out, title, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(out, title, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--size", type=int, default=364, help="network input height (multiple of 14)")
    ap.add_argument("--undistort", action="store_true", help="undistort the fisheye picture to a pinhole one first")
    a = ap.parse_args()
    tag = f"s{a.size}" + ("_undist" if a.undistort else "")
    (OUT / tag).mkdir(parents=True, exist_ok=True)
    car = json.loads((SERVER / "car_nav.json").read_text(encoding="utf-8"))
    cam = foot_cam.FootCamera(car)
    net = Depth(a.model, a.size)
    knew = None
    if a.undistort:
        knew = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(cam.k, cam.d, (WIDTH, HEIGHT), np.eye(3), balance=0.6)
        m1, m2 = cv2.fisheye.initUndistortRectifyMap(cam.k, cam.d, np.eye(3), knew, (WIDTH, HEIGHT), cv2.CV_32FC1)
        # back to the fisheye picture: where each fisheye pixel lands in the undistorted one
        xs, ys = np.meshgrid(np.arange(WIDTH, dtype=np.float64), np.arange(HEIGHT, dtype=np.float64))
        und = cv2.fisheye.undistortPoints(np.stack([xs.ravel(), ys.ravel()], 1).reshape(-1, 1, 2), cam.k, cam.d, P=knew)
        back = und.reshape(HEIGHT, WIDTH, 2).astype(np.float32)
        inside = ((m1 >= 0) & (m1 < WIDTH - 1) & (m2 >= 0) & (m2 < HEIGHT - 1)).astype(np.uint8)
        inside = cv2.erode(inside, np.ones((31, 31), np.uint8)) > 0     # the network's values next to the black frame are off
    geo = Geometry(cam, axis_depth=a.undistort)   # always in the fisheye picture: heights are mapped back before the feet are found
    cols, looks = se.load()
    keys = s20.keys()
    group = {keys[i]: g for i, g in s20.GROUP.items()}
    rng = np.random.default_rng(0)
    per, tiles = [], []
    for lk in looks:
        img = cv2.imread(str(lk["path"]))
        t0 = time.time()
        if a.undistort:
            und_img = cv2.remap(img, m1, m2, cv2.INTER_LINEAR)
            p_und = np.where(inside, net(und_img), np.nan).astype(np.float32)
            p = cv2.remap(p_und, back[:, :, 0], back[:, :, 1], cv2.INTER_LINEAR, borderValue=float("nan"))
            # fisheye pixels outside the undistorted view stay NaN: unknown, not fitted, never standing
        else:
            p = net(img)
        dt = time.time() - t0
        fit = fit_floor(p, geo, rng)
        if fit is None:
            dc, dr = cam.columns, np.full(len(cam.columns), -1, np.int32)
            hmap = np.full(p.shape, -1.0)
        else:
            hmap = height_map(p, geo, fit)
            dc, dr = feet(hmap, cam.horizon, cam.columns)
        fc, fr = cam.feet(img)
        s = dict(key=lk["key"], seconds=dt, fit=None if fit is None else [fit[0].tolist(), fit[1].tolist(), fit[2]],
                 group=group.get(lk["key"], ""))
        s["depth"] = score(dc, dr, cols, lk["rows"])
        s["foot_cam"] = score(fc, fr, cols, lk["rows"])
        per.append(s)
        d, f = s["depth"], s["foot_cam"]
        print(f"{lk['key']}  depth ok {d['ok']}/{d['n']}  foot_cam ok {f['ok']}/{f['n']}  "
              f"kept {'none' if fit is None else f'{fit[2]:.2f}'}  {dt:.2f} s", flush=True)
        vis = draw(img, cols, lk["rows"], dc, dr, fc, fr, f"{lk['key']}  depth {d['ok']}/{d['n']}  foot_cam {f['ok']}/{f['n']}")
        pv = cv2.applyColorMap(cv2.normalize(np.nan_to_num(p, nan=np.nanmin(p)), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8), cv2.COLORMAP_INFERNO)
        tiles.append(np.hstack([vis, pv, colour(hmap)]))
        cv2.imwrite(str(OUT / tag / (lk["key"].replace("/", "_") + ".jpg")), tiles[-1], [cv2.IMWRITE_JPEG_QUALITY, 85])

    lines = [f"Depth Anything V2 Small, input {net.h}x{net.w}{', undistorted first' if a.undistort else ''}; "
             f"HEIGHT_M {HEIGHT_M}, FOOT_RUN {FOOT_RUN}, hinge foot; {np.mean([p['seconds'] for p in per]):.2f} s/picture"]
    hdr = f"{'':24s} {'pics':>4s} | {'depth ok':>8s} {'low':>5s} {'high':>5s} {'miss':>5s} | {'foot_cam ok':>11s} {'low':>5s} {'high':>5s} {'miss':>5s}"
    lines.append(hdr)
    groups = [("all 50", per)] + [(f"survey20 {g}", [p for p in per if p["group"] == g]) for g in ("影子", "灰黑泡棉", "牆腳倒影")]
    for name, ps in groups:
        row = f"{name:24s} {len(ps):4d} |"
        for m in ("depth", "foot_cam"):
            n = sum(p[m]["n"] for p in ps)
            f = lambda k: 100.0 * sum(p[m][k] for p in ps) / max(n, 1)
            row += f" {f('ok'):7.1f}% {f('low'):4.1f}% {f('high'):4.1f}% {f('missed'):4.1f}% |" if m == "depth" else \
                   f" {f('ok'):10.1f}% {f('low'):4.1f}% {f('high'):4.1f}% {f('missed'):4.1f}%"
        lines.append(row)
    better = sum(p["depth"]["ok"] > p["foot_cam"]["ok"] for p in per)
    worse = sum(p["depth"]["ok"] < p["foot_cam"]["ok"] for p in per)
    lines.append(f"pictures where depth gets more feet right / fewer: {better} / {worse}")
    lines.append(f"floor fit failed: {sum(p['fit'] is None for p in per)}; share of floor-range pixels kept, median "
                 f"{np.median([p['fit'][2] for p in per if p['fit']]):.2f}")
    text = "\n".join(lines)
    print(text)
    (OUT / f"results_{tag}.txt").write_text(text + "\n", encoding="utf-8")
    (OUT / f"results_{tag}.json").write_text(json.dumps(per, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
