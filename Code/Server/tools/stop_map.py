#!/usr/bin/env python3
"""One map per stop from everything the standing car sensed there, and how far it may drive on it. Offline, on the
tools/scene_capture.py places whose blocks are known (route_follow_debug/scene/<layout>/truth.json).

The map is the arena in 1 cm cells, each free, occupied or unknown. Free is only what a camera saw as floor: from the
nearest floor of a column up to the foot of the first thing standing in it (or, where nothing stands, as far as the
camera is trusted). Occupied is a foot, a face that reaches the car's own body or the frame bottom (something at least
that near), and the ultrasonic's echo (an arc across its cone). A cell with any occupied evidence is occupied; with free
evidence only it is free; else unknown. Nothing is free because nothing was seen there.

Sensors: the gimbal camera at every pan of the sweep (the floor's brightness and the car's tilt from the whole sweep,
as tools/scene_eval.py), the front CSI (front_start.jpg, the same pose), the ultrasonic at every pan.

Task view: the car (mecanum) may move straight off in any direction. For each heading (every 5 deg) its body sweeps a
corridor; the map lets it go as far as the corridor is free, the truth as far as the corridor is clear of walls and
blocks (the ramp is floor). Dangerous: the map lets it go more than 2 cm past the first wall or block. Reach: how much of
the truly clear way (up to PLAN_M) the map gives.

    python3 tools/stop_map.py A [--maps] [--out stop_map.json]
--maps draws route_follow_debug/scene/<layout>/map/<place>.png: free green, occupied red, unknown grey, truth outlines.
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
from free_eval import Floor  # noqa: E402
from route_common import SONIC_ARM_M, SONIC_PIVOT_M  # noqa: E402
from scene_eval import ARENA, SCENE, Truth, place_pose  # noqa: E402

CELL = 0.01
MARGIN = 0.15                 # the grid reaches this far past the arena (the walls are cells outside it)
TRUST_M = {"gimbal": 0.50, "front": 0.30}   # free is believed this near the camera (front: 6.9 cm high, 1 px = 1.3 cm at 40 cm)
SONIC_HALF_DEG = 8.0
SONIC_MAX_M = 1.0             # echoes farther than this are not used
STRONG_CHROMA, STRONG_ROWS = 0.30, 5      # going out along a column, this many rows this far off the floor's colour: nothing beyond is
                              # free, whatever the foot detector makes of it (a ramp's low side was passed over as a flat stain
                              # and its pale top taken for the floor; a wall's mirror image is fainter)
PLAN_M = 0.50                 # how far past the body a heading is judged
HEADINGS = np.arange(-180, 180, 5)
DANGER_M = 0.02
CELL_RANGE_M = 0.60           # cells this near the car centre are counted
SECTORS = (("ahead +-30", 0, 30), ("+-30..90", 30, 90), ("90..180 (behind)", 90, 181))
SETS = {"gimbal": ("gimbal",), "gimbal+sonic": ("gimbal", "sonic"), "gimbal+front": ("gimbal", "front"),
        "all": ("gimbal", "front", "sonic"), "all+arena": ("gimbal", "front", "sonic", "arena")}
RING_M = 0.15                 # "remembered": the floor this near the body, which no sensor of the stop sees (the gimbal's
                              # nearest floor is 18 cm from its lens), taken from the truth as if from the stops before
CAMS = None
TAG_CORNERS = None
BODY = (0.275, 0.17)


class Grid:
    def __init__(self):
        self.nx = int(round((ARENA[0] + 2 * MARGIN) / CELL))
        self.ny = int(round((ARENA[1] + 2 * MARGIN) / CELL))
        ix, iy = np.meshgrid(np.arange(self.nx), np.arange(self.ny))
        self.x = (ix + 0.5) * CELL - MARGIN
        self.y = (iy + 0.5) * CELL - MARGIN

    def ij(self, x, y) -> np.ndarray:
        """Cell (column, row) for arena points, as float pixel coordinates for cv2."""
        return np.column_stack([(np.asarray(x) + MARGIN) / CELL - 0.5, (np.asarray(y) + MARGIN) / CELL - 0.5])

    def empty(self) -> np.ndarray:
        return np.zeros((self.ny, self.nx), np.uint8)


def to_world(pose, pts: np.ndarray) -> np.ndarray:
    px, py, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    return np.stack([px + c * pts[..., 0] - s * pts[..., 1], py + s * pts[..., 0] + c * pts[..., 1]], axis=-1)


def camera_view(grid: Grid, cam, floor: Floor, img, pan: float, tilt, pose, trust: float):
    """(free, occupied) cell masks of one picture."""
    free, occ = grid.empty(), grid.empty()
    cols, rows, _tops, _kinds, sc = cam.feet(img, full=True)
    strong = cv2.erode((sc.chroma > STRONG_CHROMA).astype(np.uint8), np.ones((STRONG_ROWS, 1), np.uint8), anchor=(0, STRONG_ROWS - 1)) > 0
    pts = floor.car_points(pan, tilt)
    m = cam.mount(pan)
    rng = np.hypot(pts[..., 0] - m["x_m"], pts[..., 1] - m["y_m"])
    w = to_world(pose, pts)
    ok = ~np.isnan(rng)
    usable = (np.abs(cam.angles) <= cam.view_deg) & (cam.end >= 0)
    spans, feet = {}, []
    for i in np.flatnonzero(usable):
        b, d = int(cam.end[i]), int(rows[i])
        if d == fc.HEIGHT:                              # a face down to the car or the frame bottom: at least this near
            if ok[b, i]:
                feet.append((i, w[b, i]))
            continue
        top = d + 1 if d >= 0 else int(cam.horizon[i]) + 1
        r = np.arange(b, top - 1, -1)                   # from the nearest floor outwards
        good = ok[r, i] & (rng[r, i] < trust)
        good &= ~strong[r, i]
        stop = np.flatnonzero(~good)
        r = r[:stop[0]] if len(stop) else r
        if len(r) >= 2:
            spans[i] = r
        if d >= 0 and ok[d, i] and rng[d, i] < trust:
            feet.append((i, w[d, i]))
    for i in spans:
        j = i + 1
        if j not in spans:
            continue
        far = max(spans[i][-1], spans[j][-1])           # the nearer of the two far ends
        a = [w[r, i] for r in spans[i] if r >= far][::4] + [w[far, i]]
        c = [w[far, j]] + [w[r, j] for r in spans[j] if r >= far][::4][::-1]
        poly = grid.ij(*np.array(a + c).T)
        cv2.fillPoly(free, [np.round(poly * 4).astype(np.int32)], 1, shift=2)
    prev = None
    for i, p in feet:
        q = grid.ij([p[0]], [p[1]])[0]
        if prev is not None and prev[0] == i - 1 and np.hypot(*(p - prev[1])) < 0.03:
            cv2.line(occ, tuple(np.round(grid.ij([prev[1][0]], [prev[1][1]])[0]).astype(int)), tuple(np.round(q).astype(int)), 1)
        else:
            cv2.circle(occ, tuple(np.round(q).astype(int)), 0, 1, -1)
        prev = (i, p)
    return free, occ


def sonic_view(grid: Grid, pan: float, reading_m: float, pose) -> np.ndarray:
    occ = grid.empty()
    if not (0.02 < reading_m < SONIC_MAX_M):
        return occ
    a = math.radians(pan)
    o = to_world(pose, np.array([SONIC_PIVOT_M + SONIC_ARM_M * math.cos(a), SONIC_ARM_M * math.sin(a)]))
    heading = pose[2] + a
    dx, dy = grid.x - o[0], grid.y - o[1]
    r = np.hypot(dx, dy)
    off = np.degrees(np.abs((np.arctan2(dy, dx) - heading + math.pi) % (2 * math.pi) - math.pi))
    occ[(np.abs(r - reading_m) <= CELL) & (off <= SONIC_HALF_DEG)] = 1
    return occ


USE_IMU_TILT = True


def init():
    global CAMS, TAG_CORNERS, BODY
    from aruco_localizer import ArucoLocalizer
    car = json.loads((SERVER / "car_nav.json").read_text(encoding="utf-8"))
    BODY = tuple(car.get("body_m", BODY))
    g, f = fc.FootCamera(car), fc.FootCamera(car, "front")
    CAMS = {"gimbal": (g, Floor(g, fc)), "front": (f, Floor(f, fc))}
    TAG_CORNERS = ArucoLocalizer(json.loads((SERVER / "arena_map.json").read_text(encoding="utf-8")), car).world_corners


def body_distance(grid: Grid, pose) -> np.ndarray:
    """Distance of every cell from the car's body rectangle (0 inside)."""
    px, py, yaw = pose
    dx, dy = grid.x - px, grid.y - py
    c, s = math.cos(-yaw), math.sin(-yaw)
    u, v = np.abs(c * dx - s * dy) - BODY[0] / 2, np.abs(s * dx + c * dy) - BODY[1] / 2
    return np.hypot(np.maximum(u, 0), np.maximum(v, 0))


def corridor_reach(grid: Grid, blocked: np.ndarray, pose) -> np.ndarray:
    """Per heading (car frame), how far past the body the car can move before its body meets a blocked cell (PLAN_M at most)."""
    px, py, yaw = pose
    dx, dy = grid.x - px, grid.y - py
    near = np.hypot(dx, dy) < PLAN_M + 0.25
    bx, by = dx[near & blocked], dy[near & blocked]
    c, s = math.cos(-yaw), math.sin(-yaw)
    u, v = c * bx - s * by, s * bx + c * by             # blocked cells in the car frame
    out = np.full(len(HEADINGS), PLAN_M)
    half_l, half_w = BODY[0] / 2, BODY[1] / 2
    for k, h in enumerate(np.radians(HEADINGS)):
        along = math.cos(h) * u + math.sin(h) * v
        perp = -math.sin(h) * u + math.cos(h) * v
        side = abs(half_l * math.sin(h)) + abs(half_w * math.cos(h))
        front = abs(half_l * math.cos(h)) + abs(half_w * math.sin(h))
        hit = (np.abs(perp) <= side) & (along > front)    # under the body itself is where the car stands
        if hit.any():
            out[k] = min(PLAN_M, max(0.0, float((along[hit] - front).min())))
    return out


def sense(layout: str, place: str, pans, pose, grid: Grid | None = None) -> dict:
    """Everything one stop sensed, as cell counts per sensor: free (gimbal, front) and occupied (gimbal, front, sonic).
    Only the car's own data: the pictures, the echoes and the pose from the tags; the car's tilt from the tags of
    the sweep (pose: x, y from the front+rear cameras, the heading refitted with it), kept near the IMU's where the
    stop has it (obs.json "imu", from 2026-12-07; USE_IMU_TILT), and the IMU's alone where the tags are too few."""
    from aruco_localizer import imu_tilt
    grid = grid or Grid()
    gcam, gfloor = CAMS["gimbal"]
    fcam, ffloor = CAMS["front"]
    d = SCENE / layout / place
    obs = json.loads((d / "obs.json").read_text(encoding="utf-8"))
    imgs = [(pan, cv2.imread(str(d / f"gimbal_pan{pan:+04.0f}.jpg"))) for pan in pans]
    imgs = [(pan, img) for pan, img in imgs if img is not None]
    for cam in (gcam, fcam):
        cam.memory = ((0.0, 0.0), 150.0)                # each stop on its own: a worker reads the stops in any order
    gcam.floor_reference([img for _, img in imgs])
    prior = imu_tilt(obs["imu"]["acc_g"]) if USE_IMU_TILT and obs.get("imu") else None
    tilt = prior or (0.0, 0.0)
    t = gcam.tilt_from_tags(imgs, pose, TAG_CORNERS, prior)
    if t is not None:
        pose, tilt = (pose[0], pose[1], t["yaw"]), (t["pitch"], t["roll"])
    free = {k: grid.empty().astype(np.int16) for k in ("gimbal", "front")}
    occ = {k: grid.empty().astype(np.int16) for k in ("gimbal", "front", "sonic")}
    for pan, img in imgs:
        f, o = camera_view(grid, gcam, gfloor, img, pan, tilt, pose, TRUST_M["gimbal"])
        free["gimbal"] += f
        occ["gimbal"] += o
        s = obs["pans"].get(f"{pan:+.0f}", {}).get("sonic_cm") or []
        if s:
            occ["sonic"] += sonic_view(grid, pan, float(np.median(s)) / 100.0, pose)
    front = cv2.imread(str(d / "front_start.jpg"))
    if front is not None:
        f, o = camera_view(grid, fcam, ffloor, front, 0.0, tilt, pose, TRUST_M["front"])
        free["front"] += f
        occ["front"] += o
    return dict(pose=pose, tilt=tilt, free=free, occ=occ, grid=grid)


def one_place(job):
    layout, place, pans, pose, truth_path = job
    truth = Truth(truth_path)
    sensed = sense(layout, place, pans, pose)
    grid, pose, tilt, free, occ = sensed["grid"], sensed["pose"], sensed["tilt"], sensed["free"], sensed["occ"]
    lab = truth.label(grid.x, grid.y)
    truly = (lab > 0)                                   # walls and blocks; the ramp (< 0) is floor
    occ["arena"] = ((grid.x < 0) | (grid.x > ARENA[0]) | (grid.y < 0) | (grid.y > ARENA[1])).astype(np.int16)
    ring = body_distance(grid, pose) < RING_M
    truth_reach = corridor_reach(grid, truly, pose)
    out = dict(layout=layout, place=place, pose=pose, tilt=tilt, truth_reach=truth_reach.tolist(), sets={})
    maps = {}
    near = np.hypot(grid.x - pose[0], grid.y - pose[1]) < CELL_RANGE_M
    inside = cv2.erode(truly.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0    # 2 cm into a wall or block
    clear = ~truly & near
    for name, use in SETS.items():
        F = sum(free[k] for k in use if k in free) > 0
        O = sum(occ[k] for k in use) > 0
        free_cells = F & ~O
        reach = corridor_reach(grid, ~free_cells, pose)
        known = np.where(ring & ~F & ~O, ~truly, free_cells)      # the ring's unseen cells as remembered
        out["sets"][name] = dict(reach=reach.tolist(), reach_ring=corridor_reach(grid, ~known, pose).tolist(), wrong_free=int((free_cells & inside & near).sum()),
                                 clear=int(clear.sum()), clear_free=int((free_cells & clear).sum()),
                                 clear_occ=int((O & clear & ~cv2.dilate(truly.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)).sum()))
        maps[name] = (free_cells, O)
    return out, maps, grid, truth


def summary(results: list[dict], key: str = "reach") -> list[str]:
    lines = [f"reach = share of the truly clear way (up to {PLAN_M * 100:.0f} cm past the body) the map gives, per sector of headings",
             f"{'sensors':>13} {'dangerous':>9}  " + " ".join(f"{n:>17}" for n, *_ in SECTORS) +
             f"  {'cells: wrong free':>17} {'clear seen free':>15} {'clear called occupied':>21}"]
    for name in SETS:
        dang, where = 0, []
        got = {n: [0.0, 0.0] for n, *_ in SECTORS}
        wrong = clear = cfree = cocc = 0
        for r in results:
            t = np.array(r["truth_reach"])
            m = np.array(r["sets"][name][key])
            bad = m > t + DANGER_M
            dang += int(bad.sum())
            if bad.any():
                where.append(f"{r['place']}({int(bad.sum())})")
            for n, lo, hi in SECTORS:
                sel = (np.abs(HEADINGS) >= lo) & (np.abs(HEADINGS) < hi)
                got[n][0] += float(np.minimum(m, t)[sel].sum())
                got[n][1] += float(t[sel].sum())
            c = r["sets"][name]
            wrong += c["wrong_free"]
            clear += c["clear"]
            cfree += c["clear_free"]
            cocc += c["clear_occ"]
        lines.append(f"{name:>13} {dang:9d}  " + " ".join(f"{got[n][0] / max(got[n][1], 1e-9) * 100:16.1f}%" for n, *_ in SECTORS) +
                     f"  {wrong:17d} {cfree / max(clear, 1) * 100:14.1f}% {cocc / max(clear, 1) * 100:20.1f}%"
                     + (f"   dangerous at {', '.join(where)}" if where else ""))
    lines.append(f"cells within {CELL_RANGE_M * 100:.0f} cm of the car centre; wrong free: 2 cm or more inside a wall or block yet free; "
                 "called occupied: 3 cm or more from any")
    return lines


def draw(path: Path, grid: Grid, truth: Truth, r: dict, free_cells, occ) -> None:
    img = np.full((grid.ny, grid.nx, 3), 170, np.uint8)
    img[free_cells] = (150, 230, 150)
    img[occ] = (40, 40, 220)
    img = cv2.resize(img[::-1], None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
    P = lambda x, y: tuple(np.round((np.array([(x + MARGIN) / CELL, grid.ny - (y + MARGIN) / CELL]) * 4)).astype(int))
    cv2.rectangle(img, P(0, 0), P(*ARENA), (0, 0, 0), 2)
    for k, o in truth.rects:
        cx, cy = o["centre_m"]
        a = math.radians(o["yaw_deg"])
        l, w = o["size_m"][:2]
        pts = [(cx + math.cos(a) * u - math.sin(a) * v, cy + math.sin(a) * u + math.cos(a) * v)
               for u, v in ((-l / 2, -w / 2), (l / 2, -w / 2), (l / 2, w / 2), (-l / 2, w / 2))]
        cv2.polylines(img, [np.array([P(*q) for q in pts], np.int32)], True, (0, 140, 255) if k < 0 else (0, 0, 0), 2)
    px, py, yaw = r["pose"]
    c, s = math.cos(yaw), math.sin(yaw)
    body = [(px + c * u - s * v, py + s * u + c * v) for u, v in ((BODY[0] / 2, BODY[1] / 2), (BODY[0] / 2, -BODY[1] / 2),
                                                                   (-BODY[0] / 2, -BODY[1] / 2), (-BODY[0] / 2, BODY[1] / 2))]
    cv2.polylines(img, [np.array([P(*q) for q in body], np.int32)], True, (255, 0, 0), 2)
    cv2.arrowedLine(img, P(px, py), P(px + 0.18 * c, py + 0.18 * s), (255, 0, 0), 2, tipLength=0.3)
    t = np.array(r["truth_reach"])
    m = np.array(r["sets"]["all+arena"]["reach_ring"])
    for h, tr, mr in zip(HEADINGS, t, m):
        if mr > tr + DANGER_M:
            a = yaw + math.radians(h)
            cv2.line(img, P(px, py), P(px + (0.2 + mr) * math.cos(a), py + (0.2 + mr) * math.sin(a)), (0, 0, 255), 2)
    cv2.putText(img, f"{r['layout']}/{r['place']}  green free, red occupied, grey unknown; red rays: dangerous headings",
                (8, 22), 0, 0.5, (0, 0, 0), 1)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("layouts", nargs="+")
    ap.add_argument("--out")
    ap.add_argument("--maps", action="store_true")
    a = ap.parse_args()
    jobs, skipped = [], []
    for layout in a.layouts:
        tp = SCENE / layout / "truth.json"
        truth = Truth(tp)
        for d in sorted(p for p in (SCENE / layout).iterdir() if p.is_dir() and p.name.isdigit()):
            if not (d / "obs.json").exists():
                continue
            obs = json.loads((d / "obs.json").read_text(encoding="utf-8"))
            pp = place_pose(obs)
            if pp is None or truth.on_drivable(pp[0], pp[1]):
                skipped.append(f"{layout}/{d.name}")
                continue
            jobs.append((layout, d.name, [float(k) for k in obs["pans"]], pp[:3], tp))
    with Pool(4, initializer=init) as pool:
        res = pool.map(one_place, jobs)
    results = [r for r, *_ in res]
    print(f"{len(results)} stops; left out (on the ramp or no pose): {', '.join(skipped) or 'none'}")
    print(f"headings every {HEADINGS[1] - HEADINGS[0]} deg; dangerous = the map lets the body go > {DANGER_M * 100:.0f} cm past a wall or block")
    print("-- what this stop sensed, nothing else")
    print("\n".join(summary(results)))
    print(f"\n-- the same, with the floor within {RING_M * 100:.0f} cm of the body remembered (no sensor of a stop sees it)")
    print("\n".join(summary(results, "reach_ring")[:-1]))
    if a.maps:
        for r, maps, grid, truth in res:
            free_cells, occ = maps["all+arena"]
            draw(SCENE / r["layout"] / "map" / f"{r['place']}.png", grid, truth, r, free_cells, occ)
    if a.out:
        Path(a.out).write_text(json.dumps(results, default=float))


if __name__ == "__main__":
    main()
