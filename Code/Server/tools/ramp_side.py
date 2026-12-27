#!/usr/bin/env python3
"""The car finds the ramp in the pictures and the map of its own exploration. No hardware; nothing about where the ramp is, how it
is turned or what colour it has is given.

    python3 tools/ramp_side.py explore-20261207-161218        # a stored run; explore_map.py does this by itself when it is done

Seen from its side a ramp's upper edge rises straight from the floor; a block's is level. So:
  1. on the map, every place at the border of the floor could be where such an edge begins, if one side of it is floor, the other
     is not, and nothing stands where the car would have to stand before it
  2. each such edge (tip, heading, slope: a line in space) is projected into the gimbal's pictures of all stops. It is there if one
     straight step in brightness lies along it, in the pictures of several stops that look at it from different sides: what only
     looks like a slope from one place does not fit from another
  3. two ends that face each other along one line, the ramp on the same side of it, are one ramp; it is as wide as there is no
     floor beside that line, at most to the arena's edge

Writes ramp_found.json and ramp_found.png into the run's folder. The laps do NOT read it: they still go by the ramp given by hand
(BY_HAND), which is printed and drawn beside it.
Tested on 16 stored explorations (2026-12-27), 15 with the ramp at one place and one with it at the opposite wall: both ends found in
15, one end in the other. Most feet within 4 cm, the worst 6.5; the heading up to 3.7 deg off. With every try near the ramp left out,
nothing else was taken for a ramp in any of them. 9-33 s on the Pi.
The run at the opposite wall was used to choose what is tried on the map (BACK_M, IN_M), so another place is still to be tested; so
are another ramp and an arena without one. A ramp whose sides cannot be seen is not found.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import multiprocessing
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

SERVER = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(SERVER), str(SERVER / "tools")]
import scene_map as smap  # noqa: E402
import stop_map as sm  # noqa: E402
from scene_eval import SCENE, place_pose  # noqa: E402

# What the laps are told (ramp_lap.py --feet and map_panel.py --line, lap_node.py ramp_line_m, ramp_feet_m, ramp_width_m), m.
# Only shown beside what is found, never used to find it.
BY_HAND = dict(ends=[[1.27, 0.365], [1.27, 1.11]], width_m=0.25)

# the edge looked for: its lowest part, this high or this long at most
EDGE_HIGH_M, EDGE_LONG_M = 0.07, 0.23
EDGE_POINTS = 40
SLOPES_DEG = (11, 14, 17, 20, 23)
MIN_SLOPE_DEG, MAX_SLOPE_DEG = 8, 25        # steeper is not for this car
# on the map
BORDER_M = 0.015                            # the floor's border is tried every so far
OFF_BORDER_DEG = (-14, -7, 0, 7, 14)        # and in these headings from the border's own there
BACK_M, IN_M = (0, 0.03, 0.06), (0, 0.02, 0.04)     # ... the tip up to so far back along it (at the tip itself the border turns
#                                             away) and in from it (the map draws what stands a little into the floor)
SAME_TRY = (0.01, 0.01, 6)                  # tries nearer to each other than this are one (m, m, deg)
COARSE_POINTS, COARSE_SHARE, COARSE_STEP = 10, 0.75, 15     # looked for quickly first: at so few points, asked for less
BESIDE_M = (0.03, 0.18)                     # along the edge: here one side must be floor, the other not
FLOOR_SHARE, NO_FLOOR_SHARE = 0.5, 0.4
BEFORE_FREE, BEFORE_BLOCKED = 0.15, 0.10    # where the car would stand before it: at least / at most (the rest is not seen yet)
# in the pictures
VIEW_M = 1.1
BESIDE_THE_EDGE_M = 0.05                    # the car stood on the floor's side of the edge, at least this far from its line
MIN_LINE_PX, RIM_PX = 25, 10
ACROSS_PX = 3                               # the brightness this far to either side of the line is compared
OFF_PX = 5                                  # the line may lie this far off (the pose, the tilt)
NEAR_PX = 3.0                               # ... when placing it the nearer the better (1 sigma)
STEP, FULL_STEP = 8, 60                     # grey levels: a step at one point; no more is counted
SEEN_SHARE, SEEN_STEP = 0.9, 20             # the edge is in a picture: along this share of it, and in the middle this strong
MIN_STOPS, MIN_SPREAD_DEG = 2, 15           # ... of this many stops, seen from directions this far apart
# the best few are placed finer and finer: m, deg of heading, deg of slope
CANDIDATES = 6
STARTS = 8                                  # ... each from this many of the edges tried there: from one alone it stops up to 3 cm away
PLACING = (((-0.02, 0, 0.02), (-16, -8, 0, 8, 16), (-3, 0, 3)), ((-0.01, 0, 0.01), (-4, 0, 4), (-1, 0, 1)),
           ((-0.005, 0, 0.005), (-2, 0, 2), (-1, 0, 1)))
SAME_M, SAME_DEG = 0.08, 40
LENGTH_M, FACING_DEG = (0.3, 1.3), 25       # two ends of one ramp
FREE, OCCUPIED = 254, 0                     # map.pgm

X, Y, UP, SLOPE, SIDE = range(5)            # one edge: its tip (m), the heading it rises in, its slope (deg), the ramp to its left 1 / right -1
STOPS: list[dict] = []                      # the run's stops; the workers are forked after it is filled


@dataclass
class End:
    x: float
    y: float
    up_deg: float
    slope_deg: float
    side: int
    score: float
    stops: int
    spread_deg: float


def apart(a, b):
    """deg between two headings"""
    return abs((a - b + 180) % 360 - 180)


# ---- the map ---------------------------------------------------------------------------------------------------------------------

class FloorMap:
    """map.pgm of a run, asked by m."""

    def __init__(self, path: Path):
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise SystemExit(f"no map: {path}")
        self.img, self.grid = img[::-1], sm.Grid()
        p = self.grid.ij([0.0, 0.1, 0.0], [0.0, 0.0, 0.1])
        self.origin, self.per_m = p[0], ((p[1][0] - p[0][0]) / 0.1, (p[2][1] - p[0][1]) / 0.1)

    def at(self, x: np.ndarray, y: np.ndarray, value: int) -> np.ndarray:
        """1 where the map has this value at (x, y); outside the map 0"""
        return cv2.remap((self.img == value).astype(np.float32), (self.origin[0] + self.per_m[0] * x).astype(np.float32),
                         (self.origin[1] + self.per_m[1] * y).astype(np.float32), cv2.INTER_NEAREST, borderValue=0)

    def share(self, edges: np.ndarray, along: tuple, towards_ramp: tuple, value: int) -> np.ndarray:
        """Per edge, how much of a box beside it has this value: m along the edge from its tip, m from it towards the ramp."""
        u, v = [q.ravel() for q in np.meshgrid(np.arange(along[0], along[1] + 1e-6, 0.015),
                                               np.arange(towards_ramp[0], towards_ramp[1] + 1e-6, 0.015))]
        c, s = np.cos(np.radians(edges[:, UP]))[:, None], np.sin(np.radians(edges[:, UP]))[:, None]
        v = edges[:, SIDE][:, None] * v
        out = [np.zeros(0, np.float32)]            # float32 as the thresholds are compared: a share of just 0.4 is not over 0.4
        for k in range(0, len(edges), 20000):       # cv2.remap takes at most 32767 rows
            h = slice(k, k + 20000)
            out.append(self.at(edges[h, X][:, None] + u * c[h] - v[h] * s[h], edges[h, Y][:, None] + u * s[h] + v[h] * c[h], value).mean(1))
        return np.concatenate(out)


def edges_on(m: FloorMap) -> np.ndarray:
    """Every edge a ramp could have, by the map alone: (n, 5)."""
    g = m.grid
    floor = cv2.GaussianBlur((m.img == FREE).astype(np.float32), (0, 0), 2.0)
    gy, gx = np.gradient(floor)
    places = {}
    for j, i in zip(*np.nonzero((floor > 0.3) & (floor < 0.7) & (g.x > 0.02) & (g.y > 0.02))):
        places.setdefault((int(g.x[j, i] / BORDER_M), int(g.y[j, i] / BORDER_M)), (j, i))
    if not places:
        return np.zeros((0, 5))
    j, i = np.array(list(places.values())).T
    x, y, to_floor = g.x[j, i], g.y[j, i], np.arctan2(gy[j, i], gx[j, i])
    edges = []
    for way in (90, -90):
        up = to_floor + math.radians(way)
        for back, into, off, slope in itertools.product(BACK_M, IN_M, OFF_BORDER_DEG, SLOPES_DEG):
            edges.append(np.column_stack([x - back * np.cos(up) - into * np.cos(to_floor), y - back * np.sin(up) - into * np.sin(to_floor),
                                          (np.degrees(up) + off) % 360, np.full(len(x), slope), np.full(len(x), 1 if way == 90 else -1)]))
    e = np.concatenate(edges)
    e = np.concatenate([e, e * [1, 1, 1, 1, -1]])
    e = e[np.unique(np.round(e / [*SAME_TRY, 1, 1]).astype(int), axis=0, return_index=True)[1]]
    e = e[m.share(e, BESIDE_M, (-0.06, -0.02), FREE) >= FLOOR_SHARE]
    e = e[m.share(e, BESIDE_M, (0.02, 0.08), FREE) <= NO_FLOOR_SHARE]
    before, width = (-sm.BODY[0] - 0.02, -0.06), (0.0, sm.BODY[1])
    e = e[m.share(e, before, width, FREE) >= BEFORE_FREE]
    return e[m.share(e, before, width, OCCUPIED) <= BEFORE_BLOCKED]


# ---- the pictures ----------------------------------------------------------------------------------------------------------------

def load_stop(folder: Path) -> dict | None:
    """One stop's gimbal pictures (grey), its pose and its tilt from the wall tags; None: no pose, or it stood on a slope."""
    from aruco_localizer import imu_tilt
    cam, _ = sm.CAMS["gimbal"]
    obs = json.loads((folder / "obs.json").read_text(encoding="utf-8"))
    got = place_pose(obs)
    if got is None:
        return None
    pose = got[:3]
    imgs = [(float(pan), cv2.imread(str(folder / f"gimbal_pan{float(pan):+04.0f}.jpg"))) for pan in obs["pans"]]
    imgs = [(pan, img) for pan, img in imgs if img is not None]
    prior = imu_tilt(obs["imu"]["acc_g"]) if obs.get("imu") else None
    tilt = prior or (0.0, 0.0)
    t = cam.tilt_from_tags(imgs, pose, sm.TAG_CORNERS, prior)
    if t is not None:
        pose, tilt = (pose[0], pose[1], t["yaw"]), (t["pitch"], t["roll"])
    if math.hypot(*tilt) > smap.SLOPE_DEG:
        return None
    grey = [(pan, cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (3, 3), 0)) for pan, img in imgs]
    return dict(place=folder.name, pose=pose, tilt=tilt, grey=grey)


def pixels(cam, pan: float, tilt, points: np.ndarray) -> np.ndarray:
    """Pixels of points (n, 3) over the floor, m from the car's centre; -99 behind the camera."""
    in_car = np.column_stack([points @ cam.level(tilt), np.ones(len(points))])
    p = (np.linalg.inv(cam.pose(pan)) @ in_car.T).T[:, :3]
    ahead = p[:, 2] > 0.02
    norm = np.where(ahead[:, None], p[:, :2] / np.where(ahead, p[:, 2], 1)[:, None], 0)
    out = cv2.fisheye.distortPoints(norm.reshape(-1, 1, 2).astype(np.float64), cam.k, cam.d).reshape(-1, 2)
    out[~ahead] = -99
    return out


def seen_at(job) -> np.ndarray:
    """Per edge, in the stop's best picture of it: (share of it with a step, how strong in the middle, what it counts)."""
    number, edges, placing, n_points = job
    stop, cam = STOPS[number], sm.CAMS["gimbal"][0]
    out = np.zeros((len(edges), 3), np.float32)
    if not len(edges):
        return out
    (x, y, yaw), up, slope = stop["pose"], np.radians(edges[:, UP]), np.tan(np.radians(edges[:, SLOPE]))
    r = np.linspace(0.02, 1, n_points)[None] * np.minimum(EDGE_HIGH_M / slope, EDGE_LONG_M)[:, None]
    dx, dy = edges[:, X][:, None] + r * np.cos(up)[:, None] - x, edges[:, Y][:, None] + r * np.sin(up)[:, None] - y
    c, s = math.cos(yaw), math.sin(yaw)
    points = np.stack([c * dx + s * dy, -s * dx + c * dy, r * slope[:, None]], -1)
    towards_ramp = edges[:, SIDE] * (-(x - edges[:, X]) * np.sin(up) + (y - edges[:, Y]) * np.cos(up))
    in_view = (towards_ramp < -BESIDE_THE_EDGE_M) & (np.hypot(edges[:, X] - x, edges[:, Y] - y) < VIEW_M)
    if not in_view.any():                       # OpenCV has no answer for no points
        return out
    offs = np.arange(-OFF_PX - ACROSS_PX, OFF_PX + ACROSS_PX + 1)
    nearer = np.exp(-(offs[ACROSS_PX:-ACROSS_PX] / NEAR_PX) ** 2 / 2) if placing else np.ones(2 * OFF_PX + 1)
    for pan, grey in stop["grey"]:
        high, wide = grey.shape
        px = np.full((len(edges), n_points, 2), -99.0)
        px[in_view] = pixels(cam, pan, stop["tilt"], points[in_view].reshape(-1, 3)).reshape(-1, n_points, 2)
        d = px[:, -1] - px[:, 0]
        long = np.hypot(*d.T)
        whole = (px > RIM_PX).all((1, 2)) & (px[..., 0] < wide - RIM_PX).all(1) & (px[..., 1] < high - RIM_PX).all(1)
        picked = np.flatnonzero(in_view & whole & (long >= MIN_LINE_PX))
        for k in range(0, len(picked), 1500):       # cv2.remap takes at most 32767 rows
            h = picked[k:k + 1500]
            across = np.stack([-d[h, 1], d[h, 0]], -1) / long[h, None]
            at = (px[h][:, None] + offs[None, :, None, None] * across[:, None, None]).reshape(-1, n_points, 2).astype(np.float32)
            v = cv2.remap(grey.astype(np.float32), at[..., 0], at[..., 1], cv2.INTER_LINEAR).reshape(len(h), len(offs), n_points)
            steps = v[:, 2 * ACROSS_PX:] - v[:, :-2 * ACROSS_PX]
            middle = np.median(steps, -1)
            share = (np.sign(middle)[..., None] * steps > STEP).mean(-1)
            counts = share * np.minimum(np.abs(middle), FULL_STEP) * nearer
            n, b = np.arange(len(h)), counts.argmax(1)
            better = counts[n, b] > out[h, 2]
            out[h[better]] = np.stack([share[n, b], np.abs(middle[n, b]), counts[n, b]], -1)[better]
    return out


def judge(seen: list[np.ndarray], edges: np.ndarray, seen_share: float = SEEN_SHARE,
          seen_step: float = SEEN_STEP) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per edge: its score (0: not there), how many stops see it, from directions how far apart (deg)."""
    e = np.stack(seen)
    yes = (e[..., 0] >= seen_share) & (e[..., 1] >= seen_step)
    score, stops, spread = (yes * e[..., 2] / FULL_STEP).sum(0), yes.sum(0), np.zeros(len(edges))
    stood = np.array([s["pose"][:2] for s in STOPS])
    for k in np.flatnonzero(stops >= MIN_STOPS):
        a = np.degrees(np.arctan2(*(stood[yes[:, k]] - edges[k, :2]).T[::-1]))
        spread[k] = apart(a[:, None], a[None]).max()
    return np.where(spread >= MIN_SPREAD_DEG, score, 0), stops, spread


# ---- the ramp --------------------------------------------------------------------------------------------------------------------

def find_ends(m: FloorMap, folder: Path) -> list[End]:
    """The ends of ramps in a run, the surest first."""
    fork = multiprocessing.get_context("fork")
    places = [d for d in sorted(folder.iterdir()) if (d / "obs.json").exists() and not d.name.endswith("_arrive")]
    with fork.Pool() as pool:
        STOPS[:] = [s for s in pool.map(load_stop, places, chunksize=1) if s is not None]
    if len(STOPS) < MIN_STOPS:
        return []
    with fork.Pool() as pool:
        def ask(edges: np.ndarray, placing: bool, coarse: bool = False):
            seen = pool.map(seen_at, [(k, edges, placing, COARSE_POINTS if coarse else EDGE_POINTS) for k in range(len(STOPS))], chunksize=1)
            return judge(seen, edges, COARSE_SHARE, COARSE_STEP) if coarse else judge(seen, edges)

        edges = edges_on(m)
        if not len(edges):
            return []
        edges = edges[ask(edges, False, coarse=True)[0] > 0]
        if not len(edges):
            return []
        score, *_ = ask(edges, False)
        best: list[np.ndarray] = []
        for k in np.argsort(-score):
            if score[k] <= 0 or len(best) >= CANDIDATES:
                break
            if all(math.hypot(*(edges[k, :2] - b[:2])) > 0.06 or apart(edges[k, UP], b[UP]) > 30 for b in best):
                best.append(edges[k])
        if not best:
            return []
        placed, *_ = ask(edges, True)
        starts, group = [], []
        for n, b in enumerate(best):
            near = np.flatnonzero((score > 0) & (edges[:, SIDE] == b[SIDE]) & (np.hypot(*(edges[:, :2] - b[:2]).T) <= 0.06) & (apart(edges[:, UP], b[UP]) <= 30))
            for k in near[np.argsort(-placed[near], kind="stable")][:STARTS]:
                starts.append(edges[k])
                group.append(n)
        keep = STARTS
        for by_m, by_deg, by_slope in PLACING:
            tries = [np.array([(b[X] + dx, b[Y] + dy, b[UP] + a, b[SLOPE] + s, b[SIDE]) for dx in by_m for dy in by_m for a in by_deg for s in by_slope
                               if MIN_SLOPE_DEG <= b[SLOPE] + s <= MAX_SLOPE_DEG]) for b in starts]
            together, at = np.concatenate(tries), np.cumsum([0] + [len(q) for q in tries])
            score, stops, spread = ask(together, True)
            top = [int(a + score[a:b].argmax()) for a, b in zip(at, at[1:])]
            keep = keep // 2                        # of each end the better half goes on
            top = [k for n in range(len(best)) for k in sorted((k for k, g in zip(top, group) if g == n), key=lambda k: -score[k])[:keep]]
            group = [n for n in range(len(best)) for g in range(min(keep, group.count(n)))]
            starts = [together[k] for k in top]
        found = []
        for n in range(len(best)):
            k = top[group.index(n)]
            b = together[k]
            found.append(End(float(b[X]), float(b[Y]), float(b[UP] % 360), float(b[SLOPE]), int(b[SIDE]), float(score[k]), int(stops[k]), float(spread[k])))
    ends: list[End] = []
    for e in sorted(found, key=lambda e: -e.score):
        if e.score > 0 and all(math.hypot(e.x - q.x, e.y - q.y) > SAME_M or apart(e.up_deg, q.up_deg) > SAME_DEG for q in ends):
            ends.append(e)
    return ends


def width_beside(m: FloorMap, a: tuple, b: tuple, side: int, arena) -> float:
    """How far there is no floor beside the line a -> b, towards the ramp, at most to the arena's edge (the median along the line)."""
    h = math.atan2(b[1] - a[1], b[0] - a[0])
    n = (-side * math.sin(h), side * math.cos(h))
    w = np.arange(0.04, max(arena), sm.CELL)
    out = []
    for t in np.linspace(0.1, 0.9, 17):
        x, y = a[0] + t * (b[0] - a[0]) + w * n[0], a[1] + t * (b[1] - a[1]) + w * n[1]
        ends = (m.at(x[None], y[None], FREE)[0] > 0) | (x < 0) | (x > arena[0]) | (y < 0) | (y > arena[1])
        out.append(float(w[ends.argmax()]) if ends.any() else float(w[-1]))
    return float(np.median(out))


def join(ends: list[End], m: FloorMap, arena) -> dict | None:
    """The ramp two of the ends make: the middles of its two feet, its width, its heading from the one to the other."""
    best = None
    for a in ends:
        for b in ends:
            long, h = math.hypot(b.x - a.x, b.y - a.y), math.degrees(math.atan2(b.y - a.y, b.x - a.x)) % 360
            if (LENGTH_M[0] < long < LENGTH_M[1] and h < 180 and a.side == -b.side and apart(a.up_deg, h) < FACING_DEG
                    and apart(b.up_deg, h + 180) < FACING_DEG and (best is None or a.score + b.score > best[0])):
                best = (a.score + b.score, a, b, long, h)
    if best is None:
        return None
    _score, a, b, long, h = best
    width = width_beside(m, (a.x, a.y), (b.x, b.y), a.side, arena)
    n = (-a.side * math.sin(math.radians(h)) * width / 2, a.side * math.cos(math.radians(h)) * width / 2)
    return dict(ends=[[q.x + n[0], q.y + n[1]] for q in (a, b)], width_m=width, length_m=long, heading_deg=h,
                slope_deg=(a.slope_deg + b.slope_deg) / 2)


def corners(ramp: dict) -> list[list[float]]:
    (ax, ay), (bx, by) = ramp["ends"]
    h, w = math.atan2(by - ay, bx - ax), ramp["width_m"] / 2
    n = (-math.sin(h) * w, math.cos(h) * w)
    return [[ax + n[0], ay + n[1]], [bx + n[0], by + n[1]], [bx - n[0], by - n[1]], [ax - n[0], ay - n[1]]]


def picture(m: FloorMap, found: dict) -> np.ndarray:
    """The map with the ramp found (red) and the one given by hand (blue)."""
    k, high = 4, m.img.shape[0]
    img = cv2.resize(cv2.cvtColor(m.img[::-1], cv2.COLOR_GRAY2BGR), None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST)

    def px(p):
        return int(round((p[0] + sm.MARGIN) / sm.CELL * k)), int(round((high - (p[1] + sm.MARGIN) / sm.CELL) * k))
    cv2.polylines(img, [np.array([px(p) for p in corners(BY_HAND)], np.int32)], True, (220, 120, 0), 2, cv2.LINE_AA)
    if found["ramp"]:
        cv2.polylines(img, [np.array([px(p) for p in corners(found["ramp"])], np.int32)], True, (0, 0, 220), 2, cv2.LINE_AA)
    for e in found["ends"]:
        a = math.radians(e["up_deg"])
        cv2.arrowedLine(img, px((e["x"], e["y"])), px((e["x"] + 0.12 * math.cos(a), e["y"] + 0.12 * math.sin(a))), (0, 0, 220), 2, cv2.LINE_AA, tipLength=0.25)
    head = np.full((26, img.shape[1], 3), 255, np.uint8)
    cv2.putText(head, "red: found in the pictures (arrows: up the slope); blue: given by hand, what the laps use", (8, 18), 0, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
    return np.vstack([head, img])


def cm(p) -> str:
    return f"({p[0] * 100:.1f}, {p[1] * 100:.1f})"


def text(found: dict) -> list[str]:
    out = [f"ramp end {k + 1}: the edge begins at {cm((e['x'], e['y']))} cm, up {e['up_deg']:.0f} deg, slope {e['slope_deg']:.0f}; seen from "
           f"{e['stops']} stops over {e['spread_deg']:.0f} deg" for k, e in enumerate(found["ends"])]
    r = found["ramp"]
    if r:
        out.append(f"ramp FOUND:   feet {cm(r['ends'][0])} and {cm(r['ends'][1])} cm, {r['width_m'] * 100:.0f} wide, heading {r['heading_deg']:.1f} deg, slope {r['slope_deg']:.0f}")
        out.append("     off it by " + " and ".join(f"({(p[0] - q[0]) * 100:+.1f}, {(p[1] - q[1]) * 100:+.1f})" for p, q in zip(r["ends"], BY_HAND["ends"])) + " cm")
    else:
        out.append("no ramp found" if not found["ends"] else "only one end of a ramp found" if len(found["ends"]) == 1 else "no two of the ends make one ramp")
    out.insert(-1 if r else len(out), f"ramp by hand: feet {cm(BY_HAND['ends'][0])} and {cm(BY_HAND['ends'][1])} cm, {BY_HAND['width_m'] * 100:.0f} wide (what the laps use)")
    return out


def in_chinese(found: dict) -> tuple[str, str]:
    """For the window: (what it found, the ramp by hand beside it)."""
    hand = f"手打的（藍框，繞圈用這個）：兩端 {cm(BY_HAND['ends'][0])}、{cm(BY_HAND['ends'][1])} cm"
    r = found["ramp"]
    if r:
        return "從照片找到坡道", f"找到的（紫框）：兩端 {cm(r['ends'][0])}、{cm(r['ends'][1])} cm，方向 {r['heading_deg']:.0f}°\n{hand}"
    if found["ends"]:
        e = found["ends"][0]
        return "只找到坡道的一端" if len(found["ends"]) == 1 else "找到幾個斜面的一端，但連不成一座坡道", f"坡腳邊角 {cm((e['x'], e['y']))} cm，朝 {e['up_deg']:.0f}°\n{hand}"
    return "照片裡沒有找到坡道", hand


def find(folder: Path, map_path: Path | None = None) -> dict:
    """What a run's pictures and map say about a ramp (ramp_found.json)."""
    cv2.setNumThreads(1)                    # one per process; and none that a fork would lose
    sm.init()
    arena = json.loads((SERVER / "arena_map.json").read_text(encoding="utf-8"))["arena_size_m"]
    m = FloorMap(map_path or folder / "map.pgm")
    ends = find_ends(m, folder)
    found = dict(run=folder.name, stops=len(STOPS), ends=[asdict(e) for e in ends], ramp=join(ends, m, arena), by_hand=BY_HAND)
    return found


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", metavar="RUN", help="route_follow_debug/scene/RUN")
    ap.add_argument("--dry", action="store_true", help="print only, write nothing into the run's folder")
    opts = ap.parse_args()
    for run in opts.runs:
        folder, t0 = SCENE / run, time.monotonic()
        found = find(folder)
        print(f"{run}: {found['stops']} stops, {time.monotonic() - t0:.0f} s")
        print("\n".join("  " + line for line in text(found)), flush=True)
        if not opts.dry:
            (folder / "ramp_found.json").write_text(json.dumps(found, indent=1) + "\n", encoding="utf-8")
            cv2.imwrite(str(folder / "ramp_found.png"), picture(FloorMap(folder / "map.pgm"), found))


if __name__ == "__main__":
    main()
