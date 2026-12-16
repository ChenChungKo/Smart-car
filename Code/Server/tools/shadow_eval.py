#!/usr/bin/env python3
"""Score shadow / floor-reflection removal methods on the 50 hand-labelled gimbal pictures (nothing moves).

route_follow_debug/shadow_study/labels50.json has, for each picture, the foot row (where the floor ends going up) at
16 columns, labelled by eye; shadows and mirror images on the floor count as floor. From it:
- floor  = every pixel more than FLOOR_GAP rows below the foot line (shadows, mirror images, lamp glare included);
- object = the band OBJ_BAND rows above the foot line (what stands there: blocks, walls, tag sheets).
Per picture, after the method has processed it:
1. floor spread: how much the floor still varies, brightness (log, 5-95 % range) and colour (95 % distance from the
   floor's median colour). Shadows widen the first, mirror images and colour casts the second. Lower is better.
2. separability: how well the distance from the floor's median (brightness and colour, each scaled by the floor's own
   spread) tells object pixels from floor pixels: the area under the ROC curve, 0.5 = cannot, 1 = perfectly. A method
   that only flattens everything lowers this; removing shadows and mirror images raises it.
3. feet: foot_cam.py (unchanged) run on the processed picture, against the labels: within 10 px, foot too low in the
   picture (= reported nearer, e.g. a shadow taken as the foot), too high (= farther / behind), missed.

    python3 tools/shadow_eval.py                     # every method in tools/shadow_methods.py
    python3 tools/shadow_eval.py none colour_grad    # some of them
Saves route_follow_debug/shadow_study/<method>/ (processed pictures) and results.json, results.txt.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

SERVER = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SERVER), str(SERVER / "tools")]
OUT = SERVER / "route_follow_debug" / "shadow_study"
FLOOR_GAP = 6
OBJ_BAND = (6, 26)
FOOT_OK = 10


def load():
    lab = json.loads((OUT / "labels50.json").read_text())
    cols = np.array(lab["columns"])
    looks = []
    for key, rows in lab["looks"].items():
        run, f = key.split("/")
        looks.append(dict(key=key, path=SERVER / "route_follow_debug/patrol" / run / "looks" / f"{f}.jpg",
                          rows=np.array(rows, float)))
    return cols, looks


def foot_line(cols, rows):
    """Foot row at every x (linear between labelled columns, flat beyond); NaN where not labelled."""
    ok = rows >= 0
    x = np.arange(640)
    line = np.interp(x, cols[ok], rows[ok])
    # columns between two labels where one is "reaches the bottom" and the other not: keep the step sharp
    return line


def features(bgr):
    f = cv2.GaussianBlur(bgr, (3, 3), 0).astype(np.float32) + 1.0
    lum = np.log(f.mean(axis=2))
    u = np.log(f[:, :, 2] / f[:, :, 1])
    v = np.log(f[:, :, 0] / f[:, :, 1])
    return lum, u, v


def auc(pos, neg):
    """P(score of an object pixel > score of a floor pixel)."""
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    allv = np.concatenate([pos, neg])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv))
    ranks[order] = np.arange(1, len(allv) + 1)
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def masks(line):
    rows = np.arange(480)[:, None]
    floor = rows > line[None, :] + FLOOR_GAP
    obj = (rows < line[None, :] - OBJ_BAND[0]) & (rows >= line[None, :] - OBJ_BAND[1]) & (line[None, :] < 474)
    return floor, obj


def score_image(img, line):
    floor, obj = masks(line)
    if floor.sum() < 200:
        return None
    lum, u, v = features(img)
    fl, fu, fv = lum[floor], u[floor], v[floor]
    ml, mu, mv = np.median(fl), np.median(fu), np.median(fv)
    dl = lum - ml
    dc = np.hypot(u - mu, v - mv)
    sl = 1.4826 * np.median(np.abs(fl - ml)) + 0.01
    sc = 1.4826 * np.median(dc[floor]) + 0.005
    s = np.maximum(np.abs(dl) / sl, dc / sc)
    rng = np.random.default_rng(0)
    pos, neg = s[obj], s[floor]
    if len(neg) > 20000:
        neg = rng.choice(neg, 20000, replace=False)
    if len(pos) > 20000:
        pos = rng.choice(pos, 20000, replace=False)
    return dict(floor_lum_range=float(np.percentile(fl, 95) - np.percentile(fl, 5)),
                floor_dark=float(ml - np.percentile(fl, 3)),
                floor_colour=float(np.percentile(dc[floor], 95)),
                sep=auc(pos, neg) if obj.sum() > 50 else np.nan)


def score_feet(cam, img, cols, rows):
    from foot_cam import HEIGHT
    dc, dr = cam.feet(img)
    out = dict(ok=0, low=0, high=0, missed=0, n=0)
    for c, truth in zip(cols, rows):
        if truth < 0:
            continue
        i = int(np.argmin(np.abs(dc - c)))
        got = dr[i]
        out["n"] += 1
        if truth >= 474:                 # reaches the bottom
            if got == HEIGHT or got >= 470:
                out["ok"] += 1
            elif got < 0:
                out["missed"] += 1
            else:
                out["high"] += 1
            continue
        if got < 0:
            out["missed"] += 1
        elif got == HEIGHT:
            out["low"] += 1
        elif abs(got - truth) <= FOOT_OK:
            out["ok"] += 1
        elif got > truth:
            out["low"] += 1
        else:
            out["high"] += 1
    return out


def evaluate(names=None, save_images=True):
    import foot_cam
    import shadow_methods as sm
    car = json.loads((SERVER / "car_nav.json").read_text(encoding="utf-8"))
    cols, looks = load()
    allm = dict(sm.METHODS, **{n: None for n in sm.PRECOMPUTED})
    methods = allm if not names else {n: allm[n] for n in names}
    path = OUT / "results.json"
    results = json.loads(path.read_text()) if path.exists() else {}
    for name, fn in methods.items():
        cam = foot_cam.FootCamera(car)
        per, t0 = [], time.time()
        (OUT / name).mkdir(parents=True, exist_ok=True)
        for lk in looks:
            img = cv2.imread(str(lk["path"]))
            t = time.time()
            if fn is None:                                   # made elsewhere (needs other software), read back
                out = cv2.imread(str(OUT / name / (lk["key"].replace("/", "_") + ".jpg")))
                if out is None:
                    break
            else:
                out = fn(img)
            dt = time.time() - t
            if save_images and fn is not None:
                cv2.imwrite(str(OUT / name / (lk["key"].replace("/", "_") + ".jpg")), out, [cv2.IMWRITE_JPEG_QUALITY, 92])
            line = foot_line(cols, lk["rows"])
            s = score_image(out, line) or {}
            s.update(score_feet(cam, out, cols, lk["rows"]))
            s["key"], s["seconds"] = lk["key"], dt
            per.append(s)
        results[name] = per
        print(f"{name}: {time.time() - t0:.0f} s", flush=True)
        path.write_text(json.dumps(results))
    return results


def summary(results):
    lines = [f"{'method':22s} {'floor lum':>9s} {'floor dark':>10s} {'floor col':>9s} {'separ.':>7s} | {'feet ok':>7s} {'low':>5s} {'high':>5s} {'miss':>5s} | {'s/pic':>6s}"]
    base = results.get("none")
    for name, per in results.items():
        g = lambda k: np.nanmean([p[k] for p in per if k in p])
        n = sum(p["n"] for p in per)
        f = lambda k: 100.0 * sum(p[k] for p in per) / n
        lines.append(f"{name:22s} {g('floor_lum_range'):9.3f} {g('floor_dark'):10.3f} {g('floor_colour'):9.3f} {g('sep'):7.3f} | "
                     f"{f('ok'):6.1f}% {f('low'):4.1f}% {f('high'):4.1f}% {f('missed'):4.1f}% | {g('seconds'):6.2f}")
        if base and name != "none":
            b = {p["key"]: p for p in base}
            d = [p["sep"] - b[p["key"]]["sep"] for p in per if "sep" in p and "sep" in b[p["key"]] and not np.isnan(p["sep"]) and not np.isnan(b[p["key"]]["sep"])]
            lines[-1] += f"  sep better/worse in {sum(x > 0.005 for x in d)}/{sum(x < -0.005 for x in d)} pics"
    return "\n".join(lines)


if __name__ == "__main__":
    names = sys.argv[1:] or None
    res = evaluate(names)
    text = summary(res)
    print(text)
    (OUT / "results.txt").write_text(text + "\n")
