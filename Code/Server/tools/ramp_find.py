#!/usr/bin/env python3
"""The car finds the ramp itself, on the map it made: nothing about where it is or what it looks like is given.

    python3 tools/ramp_find.py --from explore-20261207-161218        # no hardware: the edges it would go and try, in a stored run
    python3 tools/ramp_find.py --from explore-20261207-161218 --arm --laps 1    # waits for the car to be put down on open floor

  1. narrow places the explorer could not turn in are looked into (body_plan.py finds the way for the car's outline)
  2. edges: wherever the car could stand facing something that reaches across its whole width (both wheels would meet it)
  3. the ultrasonic square on each, from wherever it is near enough: an echo from the edge itself is an upright face, no ramp.
     The readings of every stop made before count too.
  4. the rest, one by one: to stand right before it; ahead.py: the foot line, the ultrasonic level and tilted down, and what is
     still "slope?" is driven onto until the IMU's pitch rises. That is the ramp: its foot, its ends, its heading -> ramp.json
With --laps the car then drives over it and round (ramp_lap.py), where it also learns where the ramp ends.
Stops for good (three beeps) when something is not as expected. Writes route_follow_debug/scene/ramp_find-<time>/.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

SERVER = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(SERVER), str(SERVER / "tools")]
import scene_map as smap  # noqa: E402
import stop_map as sm  # noqa: E402
from ahead import DRIVE_OFF_DEG, ENDS_FROM_M, climb, foot_ahead, foot_ends, look_ahead  # noqa: E402
from body_plan import CLEAR_M  # noqa: E402
from explore_map import (COST_PER_M, MIN_BATTERY_V, MIN_GAIN, REPEAT_DEG, REPEAT_M, VIEW_IN_M, VIEW_OUT_M, Car, Mapper, draw,  # noqa: E402
                         stand, stop_from, wrap)
from ramp_lap import WALL_BAND_M, FACED_NEARER_M, Lap, NoWay, Trouble, clean_classes, read_runs, save_map, sonic_of  # noqa: E402
from live_view import Live, in_chinese  # noqa: E402
from ramp_track import LEVEL_DEG  # noqa: E402
from route_common import SONIC_ARM_M, SONIC_PIVOT_M  # noqa: E402
from scene_eval import SCENE, place_pose  # noqa: E402

STAND_GAPS = range(3, 10)         # cm from the nose to the edge, standing before it
GAP_WANTED = 5                    # foot_ends sees both ends from 4.3 cm on
FACE_DEGS = range(0, 360, 10)
COVER = 0.7                       # of the car's width the edge must be drawn on the map
EDGE_RMS, EDGE_SLANT_DEG = 1.0, 8.0    # cells, deg: a straight edge, about square ahead
NEAR_LOOK_M = 0.30                # an edge seen only from farther than this is drawn up to 3 cm off and ragged: worth a nearer look,
FLOOR_SHARE = 0.3                 # unknown floor counts this much of what it does for the explorer: edges are what is looked for
FAR_CELL_CM2 = 6.0                # ... each cell of it as much as this much unknown floor
SAME_M, SAME_DEG = 0.10, 35.0     # stances this near are before one edge
FACE_SAME_DEG = 25.0              # ... and found again on a later map, this near in heading
MIN_STANCES = 4
PING_DEG, PING_SIDE_M = 15.0, 0.06     # an echo counts for an edge: this square on it, this near its middle
PING_MIN_M, PING_MAX_M = 0.12, 0.80
ON_M, PAST_M = 0.06, 0.12         # the echo within this of the edge comes off it; this much farther from behind it
BOTH_SIDES_M = 0.08               # the edge must reach this far to both sides (as ahead.COVER_M)
NARROW_LOOKS = 2
LEAST_GAINS = (MIN_GAIN, MIN_GAIN / 3)    # cm^2 a look must settle; the second time round, if no ramp was found, less
NOT_HEARD = (1.0, 9.9)            # an "echo" that says nothing came back
FOOT_SLACK_M = 0.02               # the foot after a move, against what the one before and the move say
TRIES = 3                         # ways asked for before giving up on looking into narrow places


@dataclass
class Edge:
    foot: np.ndarray              # the point straight ahead on it
    yaw: float                    # facing it
    stand: tuple                  # the pose to judge it from
    echoes: list = field(default_factory=list)      # (m to the edge, m read)
    done: str = ""                # why it is no longer asked about
    maybe: bool = False

    @property
    def upright(self) -> bool:
        on = sum(abs(r - d) <= ON_M for d, r in self.echoes)
        return on > sum(r - d > PAST_M for d, r in self.echoes)

    def text(self) -> str:
        return (f"({self.foot[0] * 100:.0f},{self.foot[1] * 100:.0f}) facing {math.degrees(self.yaw):+.0f} deg" + (" (maybe)" if self.maybe else "")
                + (f", echoes {', '.join(f'{r * 100:.0f} for {d * 100:.0f}' for d, r in self.echoes[:4] if r < 9.0) or 'not to be had'} cm" if self.echoes else ", no echo yet"))


def find_edges(mapper: Mapper, maybe: bool = False) -> list[Edge]:
    """maybe: where there may be one: across the whole width it is not known floor, drawn as a straight edge or not (a ramp's front
    seen from the side only). Per heading the map is turned so that the car faces along the rows: where along its whole width something is drawn 3-9 cm
    before the nose, about square, with CLEAR_M round the rest of the body."""
    g, arena = mapper.grid, mapper.arena
    free, occ = clean_classes(mapper)
    # what is drawn in a wall's band is that wall, nothing to drive onto
    inner = (g.x >= WALL_BAND_M) & (g.x <= arena[0] - WALL_BAND_M) & (g.y >= WALL_BAND_M) & (g.y <= arena[1] - WALL_BAND_M)
    stands = occ & inner
    meets = inner & ~(cv2.morphologyEx(free.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0) if maybe else stands
    room = np.minimum(cv2.distanceTransform((~stands).astype(np.uint8), cv2.DIST_L2, 5) * sm.CELL,
                      np.minimum.reduce([g.x, arena[0] - g.x, g.y, arena[1] - g.y])).astype(np.float32)
    n = int(math.ceil(math.hypot(g.nx, g.ny))) + 4
    length, width = int(round(sm.BODY[0] / 2.0 / sm.CELL)), int(round(sm.BODY[1] / 2.0 / sm.CELL))
    nearer = int(math.ceil(FACED_NEARER_M / sm.CELL)) + (2 if maybe else 0)
    under = np.ones((2 * width + 1, 2 * length + 1), np.uint8)
    under[:, -nearer:] = 0                                       # to what it faces it may come that much nearer
    across = np.arange(-width, width + 1)
    first = 1 if maybe else STAND_GAPS[0] - 1
    found = []                # x, y, yaw deg, foot x, foot y, share, rms, slant deg, gap
    for deg in FACE_DEGS:
        c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
        m = np.array([[c, -s, g.nx / 2 - c * n / 2 + s * n / 2], [s, c, g.ny / 2 - s * n / 2 - c * n / 2]])
        turned = cv2.warpAffine(meets.astype(np.uint8), m, (n, n), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0
        least = cv2.erode(cv2.warpAffine(room, m, (n, n), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=-1.0), under,
                          anchor=(length, width), borderType=cv2.BORDER_CONSTANT, borderValue=-1.0)
        ahead = np.full((n, n), 999.0, np.float32)               # cells to the next occupied one
        run = np.full(n, 999.0, np.float32)
        for u in range(n - 1, -1, -1):
            run = np.where(turned[:, u], 0.0, run + 1.0)
            ahead[:, u] = run
        rows, cols = np.nonzero(least >= CLEAR_M - 0.5 * sm.CELL)
        use = (rows % 2 == 0) & (cols % 2 == 0) & (rows > width) & (rows < n - width - 1) & (cols + length < n - 1)
        for v, u in zip(rows[use], cols[use]):
            q = ahead[v + across, u + length]                    # from the nose on
            hit = (q >= first) & (q <= STAND_GAPS[-1] + 1)
            if hit.mean() < COVER or (q < first).any():
                continue
            b, a = np.polyfit(across[hit], q[hit], 1)
            rms = float(np.sqrt(np.mean((q[hit] - a - b * across[hit]) ** 2)))
            slant = math.degrees(math.atan(-b))
            if rms > (2.5 if maybe else 1.0) * EDGE_RMS or abs(slant) > (2.0 if maybe else 1.0) * EDGE_SLANT_DEG:
                continue
            du, dv = u - n / 2, v - n / 2
            x, y = (c * du - s * dv + g.nx / 2 + 0.5) * sm.CELL - sm.MARGIN, (s * du + c * dv + g.ny / 2 + 0.5) * sm.CELL - sm.MARGIN
            f = (length + a) * sm.CELL
            found.append((x, y, deg, x + c * f, y + s * f, hit.mean(), rms, slant, a))
    out = []
    if not found:
        return out
    A = np.array(found)
    score = A[:, 5] - 0.2 * A[:, 6] - 0.03 * np.abs(A[:, 7])
    left = np.ones(len(A), bool)
    while left.any():
        i = int(np.argmax(np.where(left, score, -9.0)))
        near = left & (np.hypot(A[:, 3] - A[i, 3], A[:, 4] - A[i, 4]) < SAME_M) & (np.abs((A[:, 2] - A[i, 2] + 180.0) % 360.0 - 180.0) <= SAME_DEG)
        left &= ~near
        K = A[near & (score >= score[i] - 0.10)]
        if near.sum() < MIN_STANCES:
            continue
        mid = K[:, 3:5].mean(axis=0)                             # before its middle, not its end
        k = K[int(np.argmin(np.hypot(K[:, 3] - mid[0], K[:, 4] - mid[1]) + 0.01 * np.abs(K[:, 8] - GAP_WANTED)))]
        out.append(Edge(k[3:5].copy(), wrap(math.radians(k[2])), (float(k[0]), float(k[1]), wrap(math.radians(k[2])))))
    for e in out:
        for s in mapper.stops:
            for pan, r in s.get("heard", {}).items():
                e.echoes += heard(e, s["pose"], pan, r)
    return out


def same(a: Edge, b: Edge) -> bool:
    """One edge, found twice. Two faces that meet at a corner are not: a ramp's front is near its side's end."""
    return bool(np.hypot(*(a.foot - b.foot)) < SAME_M and abs(math.degrees(wrap(a.yaw - b.yaw))) <= FACE_SAME_DEG)


def sonic_face(pose, pan_deg: float) -> tuple[np.ndarray, float]:
    """Where the ultrasonic's face is and which way it looks."""
    a = pose[2] + math.radians(pan_deg)
    return np.array([pose[0] + SONIC_PIVOT_M * math.cos(pose[2]) + SONIC_ARM_M * math.cos(a),
                     pose[1] + SONIC_PIVOT_M * math.sin(pose[2]) + SONIC_ARM_M * math.sin(a)]), a


def square_on(e: Edge, pose, pan_deg: float) -> float | None:
    """m from the ultrasonic to the edge if it looks square on its middle from there."""
    o, a = sonic_face(pose, pan_deg)
    n, t = np.array([math.cos(e.yaw), math.sin(e.yaw)]), np.array([-math.sin(e.yaw), math.cos(e.yaw)])
    d, side, off = float((e.foot - o) @ n), float((e.foot - o) @ t), wrap(a - e.yaw)
    if not PING_MIN_M <= d <= PING_MAX_M or abs(math.degrees(off)) > PING_DEG:
        return None
    return d if abs(side) <= PING_SIDE_M and abs(side - d * math.tan(off)) <= PING_SIDE_M + 0.02 else None


def heard(e: Edge, pose, pan_deg: float, r: float) -> list:
    d = square_on(e, pose, pan_deg)
    return [] if d is None else [(d, r)]


class Finder(Lap):
    """Lap's moves and looks (its pose from tags and walls), used to go and try edges."""

    def __init__(self, rig, car, mapper, root: Path, say, pose=None, live=None):
        super().__init__(rig, car, mapper, None, root, None, say, live)
        self.edges: list[Edge] = []
        self.tried: list[Edge] = []
        self.pose = pose

    # ---- moves: where it drove is floor

    def slide(self, way: str, d: float, go_on: bool = False) -> None:
        a = self.pose
        try:
            super().slide(way, d, go_on)
        finally:
            self.mapper.drove(a, self.pose, keep_heading=True)

    def show_edges(self, now: Edge | None = None) -> None:
        if self.ramp is not None:
            a = math.radians(self.ramp["heading_deg"])
            self.show(edges=[dict(foot=self.ramp["foot_mid"], yaw=a, colour="#ff8000", now=True)])
            return
        self.show(edges=[dict(foot=[float(v) for v in e.foot], yaw=e.yaw, maybe=e.maybe, now=e is now,
                              colour="#9040c0" if e.done else "#e00000" if e.upright else "#00a000") for e in self.edges])

    def locate(self) -> None:
        """Where it was put down."""
        self.doing("看四周，找出自己在哪裡")
        att = stand(self.car, self.rig)
        self.n += 1
        folder = self.root / f"{self.n:03d}"
        obs = self.rig.capture(folder, list(self.rig.pans))
        obs["imu"] = att
        (folder / "obs.json").write_text(json.dumps(obs) + "\n", encoding="utf-8")
        got = place_pose(obs)
        if got is None:
            raise Trouble("no tags where it stands")
        self.pose = tuple(float(v) for v in got[:3])
        self.at("stands at")
        s = stop_from(str(self.root.relative_to(SCENE)), folder.name, sorted(float(k) for k in obs["pans"]), self.pose)
        s["heard"] = sonic_of(obs)
        self.mapper.stood(self.pose)
        self.mapper.add(s)
        self.rebuild()
        self.rig.point(0.0)

    # ---- 1. narrow places

    def far_edges(self) -> np.ndarray:
        """Cells of things beside known floor that no look from within NEAR_LOOK_M has seen and no echo has told upright."""
        g, arena = self.mapper.grid, self.mapper.arena
        free, occ, _ = self.mapper.classes()
        near = np.full(occ.shape, np.inf)
        for s in self.mapper.stops:
            d, seen = np.hypot(g.x - s["pose"][0], g.y - s["pose"][1]), smap.unpack(s, "occ")
            near[seen] = np.minimum(near[seen], d[seen])
        beside = cv2.dilate(free.astype(np.uint8), np.ones((13, 13), np.uint8)) > 0
        for e in find_edges(self.mapper):
            if e.upright:
                occ = occ & ~self.near_cells(e)                  # an echo came off it: no ramp, however it is drawn
        return (occ & beside & (near > NEAR_LOOK_M) & (g.x >= WALL_BAND_M) & (g.x <= arena[0] - WALL_BAND_M)
                & (g.y >= WALL_BAND_M) & (g.y <= arena[1] - WALL_BAND_M))

    def best_look(self, banned, where: np.ndarray | None = None, least: float = MIN_GAIN):
        """(pose, cm^2): the place the body can be at, facing whichever way it can, that would settle most. The explorer's gain
        counts what is hidden behind things too (a ramp's whole top, again and again): it is only the most a place can give, and
        what it really can see is counted for the best of them until no other can beat it."""
        g = self.mapper.grid
        _free, occ, unknown = self.mapper.classes()
        need = np.where(unknown & self.mapper.inside, np.clip(smap.SURE - np.abs(self.mapper.evidence), 0.0, smap.SURE), 0.0)
        share = FLOOR_SHARE if where is None else 1.0
        if where is not None:
            need = np.where(where, need, 0.0)
        stops = [s for s in self.mapper.stops if not s.get("sloped")]
        most, _head = self.view.gain(need, stops, occ, may=lambda h: self.body.clear(h) >= CLEAR_M)
        far = self.far_edges() & (True if where is None else where)
        r = int(round(NEAR_LOOK_M / sm.CELL))
        disc = (np.hypot(*np.mgrid[-r:r + 1, -r:r + 1]) <= r).astype(np.float32)
        most = share * most + FAR_CELL_CM2 * cv2.filter2D(far.astype(np.float32), -1, disc, borderType=cv2.BORDER_CONSTANT)
        fx, fy = g.x[far], g.y[far]
        way = self.body._way_left(self.pose)
        can = (most >= least) & np.isfinite(way)
        can[1::2], can[:, 1::2] = False, False
        for b in banned:
            can &= np.hypot(g.x - b[0], g.y - b[1]) > 0.06
        cost = COST_PER_M * np.where(np.isfinite(way), way, 0.0)
        rows, cols = np.nonzero(can)
        order = np.argsort(-(most - cost)[rows, cols])
        gap = cv2.distanceTransform((~occ).astype(np.uint8), cv2.DIST_L2, 5) * sm.CELL
        cells = need > 0.0
        cx, cy, cn, cg = g.x[cells], g.y[cells], need[cells], gap[cells]
        best = None
        for k in order:
            j, i = rows[k], cols[k]
            if best is not None and most[j, i] - cost[j, i] <= best[2]:
                break
            x, y = float(g.x[j, i]), float(g.y[j, i])
            for h, _ks in self.view.kernels:
                if self.body.at(x, y, h) < CLEAR_M or any(math.hypot(x - s["pose"][0], y - s["pose"][1]) <= REPEAT_M and
                                                          abs(math.degrees(wrap(h - s["pose"][2]))) <= REPEAT_DEG for s in stops):
                    continue
                d = np.hypot(cx - x, cy - y)
                sees = (d >= VIEW_IN_M) & (d <= VIEW_OUT_M) & ((cx - x) * math.cos(h) + (cy - y) * math.sin(h) >= 0.0)
                adds = smap.W_FREE * smap.free_weight(d[sees], cg[sees])
                behind = smap.behind(g, occ & self.mapper.inside, (x, y, h))
                gain = share * float((np.minimum(cn[sees], adds) / cn[sees] * ~behind[cells][sees]).sum())
                d = np.hypot(fx - x, fy - y)
                gain += FAR_CELL_CM2 * float(((d >= VIEW_IN_M) & (d <= NEAR_LOOK_M) & ((fx - x) * math.cos(h) + (fy - y) * math.sin(h) >= 0.0)
                                              & ~behind[far]).sum())
                if gain >= least and (best is None or gain - cost[j, i] > best[2]):
                    best = ((x, y, wrap(h)), gain, gain - cost[j, i])
        return None if best is None else best[:2]

    def look_into(self, looks: int, where: np.ndarray | None = None, least: float = MIN_GAIN) -> bool:
        banned, seen = [], 0
        while seen < looks and len(banned) - seen < TRIES:
            best = self.best_look(banned, where, least)
            if best is None:
                break
            goal, gain = best
            self.doing("決定去哪裡看", f"去還沒看清楚的窄處看一看（{gain:.0f} 平方公分還不確定）")
            self.say(f"looks from ({goal[0] * 100:.0f},{goal[1] * 100:.0f}) facing {math.degrees(goal[2]):+.0f} deg: {gain:.0f} cm^2 to settle")
            try:
                self.stops = 0
                self.go_to(goal, 0.06, 15.0)
            except NoWay as exc:
                self.say(f"  {exc}")
                banned.append(goal)
                continue
            if not self.looked_here():
                self.sweep("looked")
            banned.append(goal)
            seen += 1
        return seen > 0

    # ---- 2, 3. edges and their echoes

    def refresh(self) -> None:
        """The edges on the map as it is now; what was tried before stays tried."""
        t0 = time.monotonic()
        self.doing("在地圖上找和車子一樣寬的邊")
        self.edges = find_edges(self.mapper)
        for e in find_edges(self.mapper, True):
            if not any(same(e, o) for o in self.edges):
                e.maybe = True
                self.edges.append(e)
        for e in self.edges:
            for old in self.tried:
                if old.maybe == e.maybe and same(e, old):
                    e.done = old.done
                    e.echoes += old.echoes
        up = sum(e.upright for e in self.edges)
        self.say(f"{len(self.edges)} edges as wide as the car, {up} upright by the echoes so far [{time.monotonic() - t0:.1f} s]; open:")
        for e in self.open():
            self.say("  " + e.text())
        self.show_edges()

    def open(self) -> list[Edge]:
        return [e for e in self.edges if not e.done and not e.upright]

    def in_sight(self, e: Edge, pose, pan: float) -> bool:
        o, _a = sonic_face(pose, pan)
        d = float(np.hypot(*(e.foot - o)))
        for s in np.arange(0.02, d - 0.04, 0.01):
            p = o + s / d * (e.foot - o)
            i, j = (int(round(float(v))) for v in self.mapper.grid.ij([p[0]], [p[1]])[0])
            if self.body.tall[j, i]:
                return False
        return True

    def ping(self) -> None:
        """Every open edge without an echo that is square before the ultrasonic from here."""
        for e in self.open():
            if e.echoes or e.maybe:                              # (nothing sure to hear there)
                continue
            pan = math.degrees(wrap(e.yaw - self.pose[2]))
            if abs(pan) > 90.0 + PING_DEG:
                continue
            pan = max(-90.0, min(90.0, pan))
            d = square_on(e, self.pose, pan)
            if d is None or not self.in_sight(e, self.pose, pan):
                continue
            from scene_capture import SONIC_FRESH_S
            self.doing("用超音波正對著邊量：有回音就是直立面，不是坡道")
            self.rig.point(pan)
            time.sleep(SONIC_FRESH_S)
            got = self.rig.sonic()
            if len(got) >= 2:
                e.echoes.append((d, float(np.median(got)) / 100.0))
                self.tried.append(e)
                self.say(f"  ultrasonic on {e.text()}: " + ("upright" if e.upright else "no echo from it"))
                self.show_edges()

    def ping_place(self, e: Edge):
        """The nearest place (and heading) from which the ultrasonic is square on it: (pose, m of way)."""
        way, best = self.body._way_left(self.pose), None
        for d in np.arange(0.20, 0.61, 0.05):
            o = e.foot - d * np.array([math.cos(e.yaw), math.sin(e.yaw)])
            for pan in range(-90, 91, 15):
                yaw = wrap(e.yaw - math.radians(pan))
                x = o[0] - SONIC_PIVOT_M * math.cos(yaw) - SONIC_ARM_M * math.cos(e.yaw)
                y = o[1] - SONIC_PIVOT_M * math.sin(yaw) - SONIC_ARM_M * math.sin(e.yaw)
                if self.body.at(x, y, yaw) < CLEAR_M + 0.01:
                    continue
                w = self.body._left(way, x, y) + 0.002 * abs(math.degrees(wrap(yaw - self.pose[2])))
                if w < math.inf and (best is None or w < best[1]) and self.in_sight(e, (x, y, yaw), pan):
                    best = ((float(x), float(y), yaw), w)
        return best

    # ---- 4. before an edge

    def near_cells(self, e: Edge) -> np.ndarray:
        g = self.mapper.grid
        dx, dy = g.x - e.foot[0], g.y - e.foot[1]
        along = dx * math.cos(e.yaw) + dy * math.sin(e.yaw)
        across = -dx * math.sin(e.yaw) + dy * math.cos(e.yaw)
        return (along > -0.03) & (along < 0.10) & (np.abs(across) < 0.16)

    def stand_before(self, e: Edge) -> dict | None:
        """To the place before it, then by the front camera: square, about GAP_WANTED before it. The foot line, or None."""
        self.faced, self.stops = self.near_cells(e), 0
        self.rebuild()
        x, y, yaw = e.stand
        if max(self.body.at(x + dx, y + dy, yaw) for dx in (-0.01, 0.0, 0.01) for dy in (-0.01, 0.0, 0.01)) < CLEAR_M - 0.005:
            self.say(f"  the floor at ({x * 100:.0f},{y * 100:.0f}) is not all known: looks there first")
            self.look_into(2, sm.body_distance(self.mapper.grid, e.stand) <= 0.05, 10.0)
        self.go_to(e.stand)
        foot = self.square_before()
        for _ in range(2):                                       # met slanting, turned square: its end may be before the car
            if foot is None or foot["foot_m"] is None or foot["rms_m"] > 0.01:
                break
            left, right = foot["to_m"] < BOTH_SIDES_M, foot["from_m"] > -BOTH_SIDES_M
            if left == right:                                    # it reaches across, or is narrower than the car
                break
            side = foot["to_m"] - 0.10 if left else foot["from_m"] + 0.10        # + to the left
            x, y, yaw = self.pose
            self.say(f"  it reaches {foot['from_m'] * 100:+.0f} .. {foot['to_m'] * 100:+.0f} cm across: {abs(side) * 100:.0f} cm to the {'left' if side > 0 else 'right'}")
            self.go_to((x - side * math.sin(yaw), y + side * math.cos(yaw), yaw), 0.02, 6.0)
            foot = self.square_before()
        return foot

    def square_before(self) -> dict | None:
        """By the front camera: square to the edge, about GAP_WANTED before it."""
        self.rig.point(0.0)
        from scene_capture import csi_fresh, steady_pair
        foot, want, most = None, self.half[0] + GAP_WANTED / 100.0, math.inf
        too_near = False                                         # it has been: no more forward
        for _ in range(5):
            img = steady_pair(lambda after: csi_fresh(self.rig.grabbers["front"], after))[0]
            foot = foot_ahead(self.fcam, img)
            if foot is None:
                self.say("  the front camera sees no foot line here")
                return None
            if foot["foot_m"] is not None and foot["foot_m"] > most:          # it drove on and the foot did not come nearer: that
                self.say(f"  a foot line {foot['foot_m'] * 100:.1f} cm ahead, after the move at most {most * 100:.1f}: not the same one")
                foot = dict(foot_m=None)                                      # is another line, the foot is under the picture
            most = math.inf
            if foot["foot_m"] is None:
                way, d, turn, too_near = "back", 0.02, 0.0, True
            else:
                turn = foot["off_deg"] if abs(foot["off_deg"]) > DRIVE_OFF_DEG and foot["rms_m"] < 0.01 else 0.0
                d = foot["foot_m"] - want
                way, d = ("forward", d) if d > 0 else ("back", -d)
            if turn and abs(turn) < 40.0 and self.body.at(self.pose[0], self.pose[1], self.pose[2] + math.radians(turn)) >= CLEAR_M - 0.005:
                self.turn(math.radians(turn))
                continue
            if d < 0.012 or foot["foot_m"] is not None and foot["foot_m"] > 0.45:
                break
            a = self.pose[2] + (math.pi if way == "back" else 0.0)
            if way == "back" and self.body.at(self.pose[0] + d * math.cos(a), self.pose[1] + d * math.sin(a), self.pose[2]) < CLEAR_M - 0.005:
                break                                            # no room behind: from here then
            a, d = self.pose, min(d, 0.10)
            if way == "forward":                                 # no nearer than the map lets it, whatever the picture says
                while d > 0.0 and self.body.at(a[0] + d * math.cos(a[2]), a[1] + d * math.sin(a[2]), a[2]) < CLEAR_M - 0.005:
                    d -= 0.01
                if too_near or d < 0.012:
                    break
            self.slide(way, d)
            if way == "forward":
                most = foot["foot_m"] - math.hypot(self.pose[0] - a[0], self.pose[1] - a[1]) + FOOT_SLACK_M
        return foot

    def try_edge(self, e: Edge) -> dict | None:
        """Is it the ramp? Then ramp.json's dict, proven by driving onto it."""
        from safe_surround_cruise import read_battery_voltage
        self.say(f"goes to try the edge at {e.text()}")
        self.doing("決定去查一個邊", "超音波打不到回音的邊，可能是坡道：開到它正前方確認")
        self.show_edges(e)
        try:
            foot = self.stand_before(e)
            if foot is not None:
                self.look("before the edge")
        except NoWay as exc:
            self.say(f"  {exc}")
            e.done = "no way to it"
            return None
        if foot is None:
            e.done = "no foot line"
            return None
        att = stand(self.car, self.rig)
        self.doing("判斷前面是坡道還是障礙物：底邊、超音波平視、超音波低頭")
        r = look_ahead(self.rig, self.fcam)
        picture, foot = r["picture"], r["foot"]
        cv2.imwrite(str(self.root / f"{self.n:03d}_edge.jpg"), picture, [cv2.IMWRITE_JPEG_QUALITY, 95])
        self.say(f"  {r['verdict'].upper()}: {r['why']}")
        if r["verdict"] != "slope?":
            e.done = r["verdict"]
            return None
        v = read_battery_voltage()
        if v is None or v < MIN_BATTERY_V:
            raise Trouble(f"battery {v} V")
        if att is None or abs(att["pitch_deg"]) > LEVEL_DEG or abs(foot["off_deg"]) > DRIVE_OFF_DEG:
            e.done = "not level or not square before it"
            self.say(f"  {e.done} ({foot['off_deg']:+.1f} deg)")
            return None
        self.look("before the slope", 0.10)                  # nothing upright is before it: the far wall's echo is the far wall's
        ramp = self.measure(picture, foot)
        self.rig.point(0.0)
        time.sleep(1.0)
        self.doing("可能是坡道：慢慢開上去，用 IMU 確認車頭有沒有抬起來")
        got = climb(self.car, foot["foot_m"], self.half, 0.02)
        self.say(f"  drove {got['drove_m'] * 100:.1f} cm, stopped: {got['why']}; pitch up to {got['pitch_deg']:+.1f} deg; backed {got['backed_m'] * 100:.1f} cm")
        if not got["slope"]:
            e.done = "the nose did not rise"
            return None
        if ramp is None:
            raise Trouble("a ramp, but its ends are not seen")
        return ramp

    def measure(self, picture, foot: dict) -> dict | None:
        """Where the thing before it is: its foot's middle, its width, which way it goes up (from its ends in the front picture; an
        end past the arena's wall is at the wall)."""
        x, y, yaw = self.pose
        up = wrap(yaw + math.radians(foot["off_deg"]))
        on = np.array([x, y]) + foot["foot_m"] * np.array([math.cos(yaw), math.sin(yaw)])
        t = np.array([-math.sin(up), math.cos(up)])
        ends = []
        for side, end in zip((-1.0, 1.0), foot_ends(self.fcam, picture, foot)):
            wall = min([(lim - on[k]) / (side * t[k]) for k in (0, 1) for lim in (0.0, self.arena[k]) if side * t[k] * (lim - on[k]) > 1e-9], default=math.inf)
            ends.append(side * min(abs(end) if end is not None else math.inf, wall))
            self.say(f"  its {'right' if side < 0 else 'left'} end: "
                     + (f"{end * 100:+.1f} cm by the picture" if end is not None else "not in the picture") + f", the wall at {side * wall * 100:+.1f}")
        if foot["foot_m"] < ENDS_FROM_M or not all(0.08 < abs(q) < 0.25 for q in ends):
            return None
        mid = on + 0.5 * (ends[0] + ends[1]) * t
        ramp = dict(line=float(mid[0]), width=float(ends[1] - ends[0]), feet=[float(mid[1]), None], heading_deg=math.degrees(up), foot_mid=[float(v) for v in mid])
        self.say(f"  it would be {ramp['width'] * 100:.1f} cm wide, its foot's middle at ({mid[0] * 100:.1f},{mid[1] * 100:.1f}) cm, up heading {math.degrees(up):+.1f} deg")
        return ramp

    # ---- all of it

    def find(self) -> dict | None:
        t0 = time.monotonic()
        for least in LEAST_GAINS:
            self.say(f"\nnarrow places ({time.monotonic() - t0:.0f} s)")
            self.look_into(NARROW_LOOKS, None, least)
            self.say(f"\nedges ({time.monotonic() - t0:.0f} s)")
            self.refresh()
            while self.open():
                self.ping()
                todo = self.open()
                ready = [e for e in todo if e.echoes and not e.maybe]         # nothing came back from them: worth going to
                if not ready:
                    if todo:
                        self.go_nearer(todo)
                    continue
                way = self.body._way_left(self.pose)
                e = min(ready, key=lambda q: self.body._left(way, *q.stand[:2]))
                ramp = self.try_edge(e)
                self.tried.append(e)
                self.faced = None
                self.rebuild()
                if ramp is not None:
                    self.ramp = ramp
                    self.doing("找到坡道了", f"坡道寬 {ramp['width'] * 100:.0f} cm，底邊中點在 ({ramp['foot_mid'][0] * 100:.0f}, {ramp['foot_mid'][1] * 100:.0f}) cm")
                    self.show_edges()
                    self.say(f"THE RAMP ({time.monotonic() - t0:.0f} s)")
                    return ramp
                self.doing("這個邊不是坡道，離開去查下一個", "")
                self.back_out()
                self.refresh()
        self.say(f"no ramp found ({time.monotonic() - t0:.0f} s)")
        return None

    def go_nearer(self, todo: list[Edge]) -> None:
        """To the nearest place that tells more: where an edge can be heard from, or, where there only may be one, near it to look."""
        way, best = self.body._way_left(self.pose), None
        for e in todo:
            if e.maybe:
                x, y, yaw = e.stand
                back = [(x - d * math.cos(yaw), y - d * math.sin(yaw), yaw) for d in (0.0, 0.03, 0.06, 0.10, 0.15)]
                q = next((p for p in back if self.body.at(*p) >= CLEAR_M + 0.005 and self.body._left(way, *p[:2]) < math.inf), None)
                if q is None:
                    e.done = "no place near it"
                    self.tried.append(e)
                    continue
                at = (q, self.body._left(way, *q[:2]))
            else:
                at = self.ping_place(e)
                if at is None:
                    e.echoes.append(NOT_HEARD)                   # no place to hear it from: it is tried as it is
                    continue
            if best is None or at[1] < best[0][1]:
                best = (at, e)
        if best is None:
            return
        (goal, _w), e = best
        self.say(f"to ({goal[0] * 100:.0f},{goal[1] * 100:.0f}) facing {math.degrees(goal[2]):+.0f} deg, to {'look at' if e.maybe else 'hear'} the edge at {e.text()}")
        self.doing("決定去哪裡看", "這裡可能有坡道的邊，還沒看清楚：靠近一點看" if e.maybe else "開到超音波能正對著這個邊的地方")
        self.show_edges(e)
        self.stops = 0
        try:
            self.go_to(goal, 0.04, 12.0)
        except NoWay as exc:
            self.say(f"  {exc}")
        else:
            if e.maybe and not self.looked_here():
                self.sweep("looked")
            elif e.maybe:
                self.say("  it has just looked round from here")
            else:
                self.ping()
        if e.maybe:
            e.done = "looked at"
            self.tried.append(e)
            self.refresh()
        elif not e.echoes:
            e.echoes.append(NOT_HEARD)


def save(finder: Finder, root: Path) -> None:
    save_map(finder.mapper, root, root.name, finder.trail)
    if finder.ramp is not None:
        (root / "ramp.json").write_text(json.dumps(finder.ramp, indent=1) + "\n", encoding="utf-8")


def draw_edges(mapper: Mapper, edges: list[Edge], path: Path) -> None:
    img = draw(mapper, None, [], "red: upright by the echoes; green: open")
    scale = (img.shape[1]) / mapper.grid.nx
    top = img.shape[0] - mapper.grid.ny * scale

    def px(x, y):
        i, j = mapper.grid.ij([x], [y])[0]
        return int((i + 0.5) * scale), int(top + (mapper.grid.ny - j - 0.5) * scale)
    for e in edges:
        t = np.array([-math.sin(e.yaw), math.cos(e.yaw)]) * 0.085
        col = (0, 0, 230) if e.upright else (0, 170, 0)
        cv2.line(img, px(*(e.foot - t)), px(*(e.foot + t)), col, 3)
        cv2.arrowedLine(img, px(*e.stand[:2]), px(*(e.foot - 0.02 * np.array([math.cos(e.yaw), math.sin(e.yaw)]))), col, 1)
    cv2.imwrite(str(path), img)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="runs", nargs="+", metavar="RUN", required=True, help="stored runs (route_follow_debug/scene/RUN) the map is made from")
    ap.add_argument("--arm", action="store_true", help="really drive")
    ap.add_argument("--laps", type=int, default=0, help="then so many laps over it")
    ap.add_argument("--now", action="store_true", help="the car already stands on the arena's floor")
    opts = ap.parse_args()
    arena = tuple(float(v) for v in json.loads((SERVER / "arena_map.json").read_text(encoding="utf-8"))["arena_size_m"])
    root = SCENE / ("ramp_find-" + time.strftime("%Y%m%d-%H%M%S"))
    if opts.arm:
        root.mkdir(parents=True)
        live = Live(root)
        live.doing("讀取之前建立的地圖", "、".join(opts.runs))
    mapper = read_runs(opts.runs, arena)
    if not opts.arm:
        t0 = time.monotonic()
        edges = find_edges(mapper)
        print(f"{len(edges)} edges, {time.monotonic() - t0:.1f} s")
        for e in edges:
            print(("upright  " if e.upright else "open     ") + e.text() + f"; stand ({e.stand[0] * 100:.0f},{e.stand[1] * 100:.0f})")
        out = SCENE / opts.runs[0] / "edges.png"
        draw_edges(mapper, edges, out)
        print(f"-> {out}")
        return

    from buzzer import Buzzer
    from scene_capture import Rig
    from sonic_tilt_test import wait_placed
    log = open(root / "console.log", "w", encoding="utf-8", buffering=1)

    def say(text: str) -> None:
        print(text, flush=True)
        log.write(text + "\n")

    buzzer = Buzzer()

    def beep(times: int) -> None:
        for _ in range(times):
            buzzer.set_state(True)
            time.sleep(0.1)
            buzzer.set_state(False)
            time.sleep(0.15)

    say("command: " + " ".join(sys.argv))
    rig = car = finder = None
    end = "沒有找到坡道，程式結束"
    live.map(mapper, clean_classes(mapper)[1])
    live.doing("開啟相機、IMU、超音波")
    try:
        rig = live.rig = Rig(15.0)
        car = live.car = Car(rig, True)
        if not opts.now:
            say("put the car on open floor ...")
            live.doing("請把車放到空地上，放好不動就會自己開始", "")
            wait_placed(car.imu, 6.0, say)
        beep(1)
        bias, std = car.gyro.calibrate(2.0)
        say(f"gyro z bias {bias:+.3f} deg/s (noise {std:.3f})")
        if std > 0.3:
            raise Trouble("the car was not still")
        finder = Finder(rig, car, mapper, root, say, live=live)
        finder.locate()
        ramp = finder.find()
        save(finder, root)
        if ramp is None:
            beep(3)
        else:
            beep(2)
            if opts.laps:
                finder.rebuild()
                finder.laps(opts.laps, beep)
                beep(2)
            end = "找到坡道" + (f"，也繞完 {opts.laps} 圈了" if opts.laps else "，完成")
    except Trouble as exc:
        say(f"STOPS HERE: {exc}")
        end = "停下來了：" + in_chinese(str(exc))
        if car is not None:
            car.stop()
        beep(3)
    except KeyboardInterrupt:
        say("Ctrl+C: stopped")
        end = "程式被手動停止"
    finally:
        if car is not None:
            car.stop()
        buzzer.set_state(False)
        buzzer.close()
        live.close(end if sys.exc_info()[0] is None else "程式出錯停止（看終端機的訊息）")
        if finder is not None:
            save(finder, root)
            (root / "trail.json").write_text(json.dumps(finder.trail) + "\n", encoding="utf-8")
        if car is not None:
            car.close()
        if rig is not None:
            rig.close()
        say(f"saved in {root}")


if __name__ == "__main__":
    main()
