#!/usr/bin/env python3
"""How far can the standing car trust "the floor is free up to here"? Offline, on tools/scene_capture.py places whose
blocks are known (route_follow_debug/scene/<layout>/truth.json, from the phone photos).

Per place the car pose comes from the front+rear tags (the gimbal's when those gave none); places on the ramp or with no
pose are left out (the floor model assumes the car stands on the flat floor). Per gimbal picture and scanned column the
floor is followed outwards from the bottom of the frame until it meets the first thing that stands: a wall, a block
(obstacle) or the ramp (drivable). That is where the foot should be. The detector (foot_cam.FootCamera.feet) gives its
own foot, or none. Per column:
  found    within max(4 cm, 8% of the range) of the truth
  front    nearer than that: something seen that is not there (costs a detour, never a crash)
  none     no foot: the floor would be called free through it
  behind   a foot beyond it: the same. These two are the ones that drive the car into something.
Columns whose truth is the ramp are counted apart: the ramp may be driven on, so a foot there is a false obstacle.

Task view: the car will only trust what is nearer than some range R. A column is dangerous at R when a wall or block
stands nearer than R and the detector says free beyond it; a block is missed at R when most of its columns nearer than
R are dangerous in one picture. The tables give both for R = 0.3 .. 1.0 m.
The ultrasonic (it turns with the gimbal) is compared with the nearest wall or block in its +-8 deg cone.

    python3 tools/scene_eval.py A [B ...] [--out scene_eval.json] [--maps]
--maps draws one map per place (route_follow_debug/scene/<layout>/eval/): truth outlines, the pose, every detected foot.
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
import foot_cam as fc  # noqa: E402
from free_eval import Floor, tol  # noqa: E402
from route_common import SONIC_ARM_M, SONIC_PIVOT_M  # noqa: E402

SCENE = SERVER / "route_follow_debug" / "scene"
ARENA = (1.39, 1.40)
BINS = np.array([0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.80, 1.00, 1.30, 1.80])
TRUST = (0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 1.00)
SONIC_HALF_DEG = 8.0
MIN_BLOCK_COLUMNS = 3
KINDS = ("found", "front", "none", "behind")
CAM = None
TILT = True             # the car's tilt from the wall tags of each sweep (FootCamera.tilt_from_tags); --flat: none
TAG_CORNERS = None


class Truth:
    """The arena, its obstacles (id 1..n) and drivable parts (id -1..-m), as rotated rectangles on the floor."""

    def __init__(self, path: Path):
        t = json.loads(path.read_text(encoding="utf-8"))
        self.obstacles = t["obstacles"]
        self.drivable = t.get("drivable", [])
        self.rects = [(i + 1, o) for i, o in enumerate(self.obstacles)] + [(-(i + 1), d) for i, d in enumerate(self.drivable)]

    @staticmethod
    def _inside(o: dict, x: np.ndarray, y: np.ndarray, grow: float = 0.0) -> np.ndarray:
        cx, cy = o["centre_m"]
        a = math.radians(o["yaw_deg"])
        dx, dy = x - cx, y - cy
        u = math.cos(a) * dx + math.sin(a) * dy
        v = -math.sin(a) * dx + math.cos(a) * dy
        return (np.abs(u) <= o["size_m"][0] / 2 + grow) & (np.abs(v) <= o["size_m"][1] / 2 + grow)

    def label(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """0 free floor, 99 outside the arena (wall), k an obstacle, -k a drivable part."""
        out = np.zeros(x.shape, np.int16)
        out[~((x > 0) & (x < ARENA[0]) & (y > 0) & (y < ARENA[1]))] = 99
        for k, o in self.rects:
            out[(out == 0) & self._inside(o, x, y)] = k
        return out

    def on_drivable(self, x: float, y: float, grow: float = 0.03) -> bool:
        return any(bool(self._inside(d, np.array(x), np.array(y), grow)) for d in self.drivable)

    def sonic_truth(self, x0: float, y0: float, heading: float, reach: float = 2.0) -> float:
        """Nearest wall or obstacle (not a drivable part) in the cone, m."""
        best = math.inf
        r = np.arange(0.02, reach, 0.005)
        for off in np.radians(np.arange(-SONIC_HALF_DEG, SONIC_HALF_DEG + 0.1, 1.0)):
            px, py = x0 + r * math.cos(heading + off), y0 + r * math.sin(heading + off)
            lab = self.label(px, py)
            hit = np.flatnonzero((lab > 0))
            if len(hit):
                best = min(best, float(r[hit[0]]))
        return best


def place_pose(obs: dict):
    """(x, y, yaw, source): the front+rear joint pose, else the median of the gimbal's per-pan poses."""
    p = obs["start"]["joint"]
    if p is not None:
        return p["x"], p["y"], p["yaw"], "front+rear"
    g = [q["pose"] for q in obs["pans"].values() if q["pose"]]
    if len(g) < 3:
        return None
    ref = g[0]["yaw"]
    yaw = ref + float(np.median([(q["yaw"] - ref + math.pi) % (2 * math.pi) - math.pi for q in g]))
    return float(np.median([q["x"] for q in g])), float(np.median([q["y"] for q in g])), yaw, "gimbal"


def init(tilt: bool = True):
    global CAM, TILT, TAG_CORNERS
    from aruco_localizer import ArucoLocalizer
    car = json.loads((SERVER / "car_nav.json").read_text(encoding="utf-8"))
    cam = fc.FootCamera(car)
    CAM = (cam, Floor(cam, fc))
    TILT = tilt
    TAG_CORNERS = ArucoLocalizer(json.loads((SERVER / "arena_map.json").read_text(encoding="utf-8")), car).world_corners


def one_place(job):
    """All gimbal pictures of one place, read as the car reads a stop: the floor's brightness from the whole sweep
    (FootCamera.floor_reference) and the car's tilt from the wall tags of the whole sweep (FootCamera.tilt_from_tags;
    per picture it was worse: a picture sees too few tags), then the pictures in the order they were taken."""
    layout, place, pans, pose, truth_path = job
    cam, _ = CAM
    truth = Truth(truth_path)
    imgs = [(pan, cv2.imread(str(SCENE / layout / place / f"gimbal_pan{pan:+04.0f}.jpg"))) for pan in pans]
    imgs = [(pan, img) for pan, img in imgs if img is not None]
    cam.floor_reference([img for _, img in imgs])
    tilt = (0.0, 0.0)
    if TILT:
        t = cam.tilt_from_tags(imgs, pose, TAG_CORNERS)
        if t is not None:
            pose, tilt = (pose[0], pose[1], t["yaw"]), (t["pitch"], t["roll"])
    return [one(layout, place, pan, pose, truth, img, tilt) for pan, img in imgs]


def one(layout, place, pan, pose, truth, img, tilt=(0.0, 0.0)):
    """Per scanned column of one gimbal picture: truth range and kind, detected range, and where things are."""
    cam, floor = CAM
    cols, rows = cam.feet(img)[:2]
    pts = floor.car_points(pan, tilt)
    m = cam.mount(pan)
    rng = np.hypot(pts[..., 0] - m["x_m"], pts[..., 1] - m["y_m"])
    px, py, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    wx = px + c * pts[..., 0] - s * pts[..., 1]
    wy = py + s * pts[..., 0] + c * pts[..., 1]
    valid = ~np.isnan(rng)
    lab = truth.label(np.nan_to_num(wx), np.nan_to_num(wy))
    lab[~valid] = 0
    usable = np.abs(cam.angles) <= fc.VIEW_DEG
    out = []
    for i in np.flatnonzero(usable):
        stand = np.flatnonzero((lab[:, i] != 0) & valid[:, i])
        if len(stand) == 0:
            continue                                    # nothing in reach of this column (it looks over everything)
        near = stand.max()                              # the nearest standing thing: the largest row
        if near >= fc.HEIGHT - 1:
            kind_truth, r_truth = int(lab[near, i]), 0.0  # it is already under the bottom of the frame
        else:
            kind_truth, r_truth = int(lab[near, i]), float(rng[near + 1, i])
        d = int(rows[i])
        if d == -1:
            r_det = math.inf
        elif d >= fc.HEIGHT:
            r_det = -1.0
        else:
            r_det = float(rng[d, i]) if valid[d, i] else math.inf
        foot = (float(wx[d, i]), float(wy[d, i])) if 0 <= d < fc.HEIGHT and valid[d, i] else None
        out.append(dict(layout=layout, place=place, pan=pan, col=int(cols[i]), truth=kind_truth, r_truth=r_truth,
                        r_det=r_det, foot=foot))
    return out


def classify(r_truth: np.ndarray, r_det: np.ndarray) -> np.ndarray:
    t = tol(r_truth)
    kind = np.full(len(r_truth), "found", dtype=object)
    kind[r_det < r_truth - t] = "front"
    kind[np.isinf(r_det)] = "none"
    kind[np.isfinite(r_det) & (r_det > r_truth + t)] = "behind"
    return kind


def table(rows: list[dict], title: str) -> list[str]:
    if not rows:
        return [f"-- {title}: none"]
    r = np.array([x["r_truth"] for x in rows])
    d = np.array([x["r_det"] for x in rows])
    k = classify(r, d)
    lines = [f"-- {title}: {len(rows)} columns",
             f"{'range':>12} {'columns':>8} " + " ".join(f"{c:>7}" for c in KINDS) + f" {'err med':>8} {'|err| P90':>9}"]
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        b = (r >= lo) & (r < hi)
        n = int(b.sum())
        if n == 0:
            continue
        ew = (d - r)[b & (k == "found")]
        f = lambda v: "   -" if v is None else f"{v * 100:+5.1f}"
        med = float(np.median(ew)) if len(ew) else None
        p90 = float(np.percentile(np.abs(ew), 90)) if len(ew) else None
        lines.append(f"{lo * 100:5.0f}-{hi * 100:3.0f} cm {n:8d} " + " ".join(f"{(b & (k == c)).sum() / n * 100:6.1f}%" for c in KINDS)
                     + f" {f(med):>8} {f(p90):>9}")
    return lines


def trust_table(rows: list[dict]) -> tuple[list[str], list[dict]]:
    """Per trust range R: dangerous columns among those with a wall or block nearer than R, and blocks missed."""
    r = np.array([x["r_truth"] for x in rows])
    d = np.array([x["r_det"] for x in rows])
    k = classify(r, d)
    bad = (k == "none") | (k == "behind")
    truth = np.array([x["truth"] for x in rows])
    pic = np.array([f"{x['layout']}/{x['place']}/{x['pan']:+.0f}" for x in rows])
    lines = ["-- trust only what is nearer than R (walls and blocks; the ramp apart)",
             f"{'R':>6} {'columns':>8} {'dangerous':>10} {'block views':>12} {'missed':>7}  missed blocks (place/pan: block)"]
    res = []
    for R in TRUST:
        inr = (r < R) & (truth > 0)
        n = int(inr.sum())
        dang = int((inr & bad).sum())
        views, missed = 0, []
        for p in np.unique(pic[inr & (truth != 99)]):
            for b in np.unique(truth[(pic == p) & inr & (truth != 99)]):
                sel = (pic == p) & inr & (truth == b)
                if sel.sum() < MIN_BLOCK_COLUMNS:
                    continue
                views += 1
                if bad[sel].mean() > 0.5:
                    missed.append(f"{p}: {b}")
        res.append(dict(R=R, columns=n, dangerous=dang, block_views=views, missed=missed))
        lines.append(f"{R * 100:4.0f}cm {n:8d} {dang / max(n, 1) * 100:9.1f}% {views:12d} {len(missed):7d}  {', '.join(missed[:6])}{' ...' if len(missed) > 6 else ''}")
    return lines, res


def sonic_rows(layouts: list[str], places: dict, truths: dict) -> list[str]:
    rows = []
    for (layout, place), pose in places.items():
        obs = json.loads((SCENE / layout / place / "obs.json").read_text(encoding="utf-8"))
        px, py, yaw = pose
        for key, p in obs["pans"].items():
            if not p["sonic_cm"]:
                continue
            a = math.radians(float(key))
            ox, oy = SONIC_PIVOT_M + SONIC_ARM_M * math.cos(a), SONIC_ARM_M * math.sin(a)
            x0 = px + math.cos(yaw) * ox - math.sin(yaw) * oy
            y0 = py + math.sin(yaw) * ox + math.cos(yaw) * oy
            t = truths[layout].sonic_truth(x0, y0, yaw + a)
            rows.append((t, float(np.median(p["sonic_cm"])) / 100.0))
    t = np.array([r[0] for r in rows])
    e = np.array([r[1] for r in rows])
    lines = ["-- ultrasonic vs the nearest wall or block in its +-8 deg cone",
             f"{'truth':>12} {'readings':>8} {'within 3cm':>10} {'nearer':>7} {'farther':>8} {'median err':>10}"]
    for lo, hi in ((0.0, 0.25), (0.25, 0.5), (0.5, 0.8), (0.8, 1.2), (1.2, 2.0)):
        b = (t >= lo) & (t < hi)
        n = int(b.sum())
        if not n:
            continue
        err = e[b] - t[b]
        lines.append(f"{lo * 100:5.0f}-{hi * 100:3.0f} cm {n:8d} {np.mean(np.abs(err) <= 0.03) * 100:9.1f}% {np.mean(err < -0.03) * 100:6.1f}% "
                     f"{np.mean(err > 0.03) * 100:7.1f}% {np.median(err) * 100:+9.1f}cm")
    return lines


def draw_map(layout: str, place: str, pose, truth: Truth, cols: list[dict], path: Path) -> None:
    scale = 400
    img = np.full((int(ARENA[1] * scale) + 20, int(ARENA[0] * scale) + 20, 3), 255, np.uint8)
    P = lambda x, y: (int(10 + x * scale), int(10 + (ARENA[1] - y) * scale))
    cv2.rectangle(img, P(0, ARENA[1]), P(*ARENA), (0, 0, 0), 2)
    for k, o in truth.rects:
        cx, cy = o["centre_m"]
        a = math.radians(o["yaw_deg"])
        l, w = o["size_m"][:2]
        pts = [(cx + math.cos(a) * u - math.sin(a) * v, cy + math.sin(a) * u + math.cos(a) * v)
               for u, v in ((-l / 2, -w / 2), (l / 2, -w / 2), (l / 2, w / 2), (-l / 2, w / 2))]
        cv2.polylines(img, [np.int32([P(*q) for q in pts])], True, (0, 160, 255) if k < 0 else (80, 80, 80), 2)
    kinds = classify(np.array([c["r_truth"] for c in cols]), np.array([c["r_det"] for c in cols])) if cols else []
    colour = {"found": (0, 160, 0), "front": (255, 0, 255), "behind": (0, 0, 255)}
    for c, k in zip(cols, kinds):
        if c["foot"] is not None and k in colour:
            cv2.circle(img, P(*c["foot"]), 2, colour[k], -1)
    px, py, yaw = pose
    cv2.circle(img, P(px, py), 6, (255, 0, 0), -1)
    cv2.line(img, P(px, py), P(px + 0.12 * math.cos(yaw), py + 0.12 * math.sin(yaw)), (255, 0, 0), 2)
    cv2.putText(img, f"{layout}/{place}  green found, magenta front, red behind (none: not drawn)", (14, 30), 0, 0.5, (0, 0, 0), 1)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("layouts", nargs="+")
    ap.add_argument("--out")
    ap.add_argument("--maps", action="store_true")
    ap.add_argument("--flat", action="store_true", help="take the car as standing level (no tilt from the tags)")
    a = ap.parse_args()
    jobs, places, truths, skipped = [], {}, {}, []
    for layout in a.layouts:
        tp = SCENE / layout / "truth.json"
        truths[layout] = Truth(tp)
        for d in sorted(p for p in (SCENE / layout).iterdir() if p.is_dir() and p.name.isdigit()):
            if not (d / "obs.json").exists():
                skipped.append(f"{layout}/{d.name}: no obs.json")
                continue
            obs = json.loads((d / "obs.json").read_text(encoding="utf-8"))
            pp = place_pose(obs)
            if pp is None:
                skipped.append(f"{layout}/{d.name}: no pose (on the ramp?)")
                continue
            if truths[layout].on_drivable(pp[0], pp[1]):
                skipped.append(f"{layout}/{d.name}: on the ramp ({pp[0] * 100:.0f}, {pp[1] * 100:.0f})")
                continue
            places[(layout, d.name)] = pp[:3]
            jobs.append((layout, d.name, [float(k) for k in obs["pans"]], pp[:3], tp))
    with Pool(4, initializer=init, initargs=(not a.flat,)) as pool:
        per = pool.map(one_place, jobs)
    rows = [x for place in per for pic in place for x in pic]
    print(f"{len(places)} places, {sum(len(p) for p in per)} gimbal pictures; left out: {'; '.join(skipped) or 'none'}")
    walls = [x for x in rows if x["truth"] == 99]
    blocks = [x for x in rows if 0 < x["truth"] < 99]
    ramp = [x for x in rows if x["truth"] < 0]
    for lines in (table(walls, "walls"), table(blocks, "blocks"), table(ramp, "ramp (drivable: 'found' / 'front' here is a false obstacle)")):
        print("\n".join(lines) + "\n")
    lines, res = trust_table([x for x in rows if x["truth"] > 0])
    print("\n".join(lines) + "\n")
    rr = np.array([x["r_truth"] for x in ramp])
    rd = np.array([x["r_det"] for x in ramp])
    if len(ramp):
        print("-- ramp, per trust range R: share of its columns nearer than R where a foot is put on it (a false obstacle)")
        for R in TRUST:
            b = rr < R
            if b.any():
                print(f"{R * 100:4.0f}cm {int(b.sum()):6d} columns  {np.mean(np.isfinite(rd[b]) & (rd[b] >= 0) & (rd[b] < rr[b] + tol(rr[b]))) * 100:5.1f}% called an obstacle")
        print()
    print("\n".join(sonic_rows(a.layouts, places, truths)))
    if a.maps:
        for (layout, place), pose in places.items():
            draw_map(layout, place, pose, truths[layout], [x for x in rows if x["layout"] == layout and x["place"] == place],
                     SCENE / layout / "eval" / f"{place}.png")
    if a.out:
        Path(a.out).write_text(json.dumps(dict(trust=res, columns=rows), ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()
