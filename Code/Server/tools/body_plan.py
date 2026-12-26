"""The way from one pose to another for a body that can drive, back, strafe and turn on the spot: a search over (x, y, heading)
with the car's real outline on the map, the cheapest in seconds. Nothing about a place is remembered: where the car has to
strafe, where it may turn and which way round comes out of the map and the outline alone, from wherever it stands.

The explorer's planner (explore_map.Planner) moves only where the whole turning circle is clear; this one also finds the ways
through where it is not (behind layout A's ramp: 29 cm between its foot and the wall, the turning circle 32 cm).
"""
from __future__ import annotations

import heapq
import math

import cv2
import numpy as np

import stop_map as sm

STEP_M, TURN_DEG = 0.02, 15.0
BIN_M = 0.015             # poses this near are one place to the search (less than a step: else a step stays in its place)
CLEAR_M = 0.04            # the body no nearer than this to anything, as explore_map has it
MIN_CLEAR_M = 0.015       # standing nearer than CLEAR_M it may move off, never nearer than where it stands, this at least
NEAR_START_M = 0.12       # ... within this of where it stands
LOOK_S = 3.5              # stopping and seeing where it is
PIECE_M = {"forward": 0.45, "back": 0.25, "left": 0.20, "right": 0.20}     # at most this far before that
BLIND = 2.0               # backing costs this many times more: the ultrasonic cannot look behind, only the map does
S_PER_M = {k: (1.0 / 0.16 + LOOK_S / PIECE_M[k]) * (BLIND if k == "back" else 1.0) for k in PIECE_M}
TURN_S_PER_DEG = 1.0 / 55.0
WAY = {"forward": 0.0, "back": 180.0, "left": 90.0, "right": -90.0}       # deg off the heading
GREED = 1.7               # the search goes for the goal this much: up to that much dearer than the cheapest way, far quicker
LEG_S = 5.0               # another leg: stopping, the gimbal to the other side, where it is, the way again (no 2 cm legs for nothing)
TURN_LEG_S = 2.5
SLIP_S = 7.0              # ... and a leg sideways: about one in three went off diagonally (12/26, 16 of 44), some 20 s to look round, plan and
                          # drive again. So more than ~12 cm sideways is turned and driven where there is room to turn
SIDE_LEG_S = {"left": LEG_S + SLIP_S, "right": LEG_S + SLIP_S}
TIGHT = 0.5               # a step with room r costs 1 + TIGHT (CLEAR_M / r)^2
GOAL_M, GOAL_DEG = 0.015, 3.0
MAX_NODES = 250000


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def grid_inside(grid, occupied: np.ndarray) -> np.ndarray:
    """Cells not joined to the grid's border: the arena's outside is one piece with it."""
    n, lab = cv2.connectedComponents(occupied.astype(np.uint8), connectivity=4)
    return lab != lab[0, 0]


class BodyPlanner:
    def __init__(self, grid, body, occupied: np.ndarray, passable: np.ndarray, no_wheels: np.ndarray, wheels=(0.08, 0.085)):
        """occupied: what the body keeps CLEAR_M from. passable: where the body may be over. no_wheels: where no wheel may stand
        (the thin end of a ramp: the body passes over it, a wheel would climb it); wheels: their contacts' half length, width."""
        self.grid, self.half, self.wheels = grid, (body[0] / 2.0, body[1] / 2.0), wheels
        self.room = cv2.distanceTransform((~occupied).astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32) * sm.CELL
        self.tall = occupied & grid_inside(grid, occupied)       # what stands (an echo comes off it); not the walls outside
        self.over = passable.astype(np.float32)
        self.off = (~no_wheels).astype(np.float32)
        self.maps: dict[int, np.ndarray] = {}

    @staticmethod
    def _spread(half, step: float = 0.015):
        u = np.linspace(-half[0], half[0], int(math.ceil(2 * half[0] / step)) + 1)
        v = np.linspace(-half[1], half[1], int(math.ceil(2 * half[1] / step)) + 1)
        return np.array([(a, b) for a in u for b in v])

    def _least(self, src: np.ndarray, pts: np.ndarray, yaw: float, outside: float) -> np.ndarray:
        """Per cell: the least of src under the points (car frame) of a car standing there heading yaw."""
        c, s = math.cos(yaw), math.sin(yaw)
        offs = {(int(round((c * a - s * b) / sm.CELL)), int(round((s * a + c * b) / sm.CELL))) for a, b in pts}
        r = max(max(abs(a), abs(b)) for a, b in offs)
        kernel = np.zeros((2 * r + 1, 2 * r + 1), np.uint8)
        for a, b in offs:
            kernel[r + b, r + a] = 1
        return cv2.erode(src, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=outside)

    def clear(self, yaw: float) -> np.ndarray:
        """Per cell, how much room (m) the body has standing there heading yaw; -1 where it may not stand at all."""
        key = int(round(math.degrees(yaw))) % 360
        if key not in self.maps:
            y = math.radians(key)
            room = self._least(self.room, self._spread(self.half), y, 0.0)
            ok = (self._least(self.over, self._spread(self.half), y, 0.0) > 0.5) & (self._least(self.off, self._spread(self.wheels), y, 1.0) > 0.5)
            self.maps[key] = np.where(ok, room, -1.0).astype(np.float32)
        return self.maps[key]

    def at(self, x: float, y: float, yaw: float) -> float:
        i, j = int(round((x + sm.MARGIN) / sm.CELL - 0.5)), int(round((y + sm.MARGIN) / sm.CELL - 0.5))
        m = self.clear(yaw)
        return float(m[j, i]) if 0 <= j < m.shape[0] and 0 <= i < m.shape[1] else -1.0

    def allow_here(self, pose) -> None:
        """Where the car stands is floor, and its wheels may be there, whatever the map has."""
        here = sm.body_distance(self.grid, pose) <= sm.CELL
        self.over[here], self.off[here] = 1.0, 1.0
        self.maps.clear()

    def _way_left(self, goal) -> np.ndarray:
        """Per cell the least way (m) to the goal for a disc of the body's half width: what is left at least."""
        fits = (self.room >= min(self.half)) | (np.hypot(self.grid.x - goal[0], self.grid.y - goal[1]) < 0.05)
        out = np.full(fits.shape, np.inf)
        gi, gj = (int(round(float(v))) for v in self.grid.ij([goal[0]], [goal[1]])[0])
        out[gj, gi], heap = 0.0, [(0.0, gj, gi)]
        while heap:
            d, j, i = heapq.heappop(heap)
            if d > out[j, i]:
                continue
            for dj, di, w in ((0, 1, 1.0), (0, -1, 1.0), (1, 0, 1.0), (-1, 0, 1.0), (1, 1, 1.4142), (1, -1, 1.4142), (-1, 1, 1.4142), (-1, -1, 1.4142)):
                a, b = j + dj, i + di
                if 0 <= a < fits.shape[0] and 0 <= b < fits.shape[1] and fits[a, b] and d + w * sm.CELL < out[a, b] - 1e-9:
                    out[a, b] = d + w * sm.CELL
                    heapq.heappush(heap, (out[a, b], a, b))
        return out

    def _left(self, to: np.ndarray, x: float, y: float) -> float:
        i, j = (int(round(v)) for v in ((x + sm.MARGIN) / sm.CELL - 0.5, (y + sm.MARGIN) / sm.CELL - 0.5))
        return float(to[j, i]) if 0 <= j < to.shape[0] and 0 <= i < to.shape[1] else math.inf

    def plan(self, start, goal, max_nodes: int = MAX_NODES) -> dict | None:
        """The way found; where the search runs out of nodes, again more greedily."""
        for greed in (GREED, 2 * GREED):
            p, full = self.search(start, goal, greed, max_nodes)
            if p is not None or not full:
                return p
        return None

    def search(self, start, goal, greed: float, max_nodes: int = MAX_NODES) -> tuple[dict | None, bool]:
        """(the way or None, did it run out of nodes). The way: dict(legs [(kind, amount m or rad)], poses after each leg, rooms
        the least per leg (m), seconds, nodes)."""
        self.allow_here(start)
        here = self.at(*start)
        if here < MIN_CLEAR_M:
            return None, False
        g_yaw = goal[2]
        to = self._way_left(goal)

        def need(x: float, y: float) -> float:
            return min(CLEAR_M, here) if math.hypot(x - start[0], y - start[1]) <= NEAR_START_M else CLEAR_M

        def key(x: float, y: float, yaw: float, kind: str) -> tuple:
            return round((x - start[0]) / BIN_M), round((y - start[1]) / BIN_M), round(math.degrees(yaw) / 5.0) % 72, kind
        first = (start[0], start[1], wrap(start[2]))
        nodes = [(first, "", -1, 0.0)]                       # pose, kind of the move that led there, parent, seconds
        best = {key(*first, ""): 0.0}
        heap = [(0.0, 0)]
        while heap and len(nodes) < max_nodes:
            _f, n = heapq.heappop(heap)
            (x, y, yaw), kind, _p, c = nodes[n]
            if c > best.get(key(x, y, yaw, kind), math.inf) + 1e-9:
                continue
            if abs(x - goal[0]) <= GOAL_M and abs(y - goal[1]) <= GOAL_M and abs(math.degrees(wrap(yaw - g_yaw))) <= GOAL_DEG:
                return self._legs(nodes, n), False
            moves = []
            for k, deg in WAY.items():
                a = yaw + math.radians(deg)
                moves.append((k, x + STEP_M * math.cos(a), y + STEP_M * math.sin(a), yaw, STEP_M * S_PER_M[k]))
            to_goal = wrap(g_yaw - yaw)
            turns = [math.radians(TURN_DEG), -math.radians(TURN_DEG)]
            if 1e-6 < abs(to_goal) < math.radians(TURN_DEG):
                turns.append(to_goal)                        # onto the goal's own heading
            for t in turns:
                moves.append(("turn", x, y, wrap(yaw + t), abs(math.degrees(t)) * TURN_S_PER_DEG))
            for k, nx, ny, nyaw, sec in moves:
                r = self.at(nx, ny, nyaw)
                if r < need(nx, ny) - 1e-6 or r <= 0.0:
                    continue
                cc = c + sec * (1.0 + TIGHT * (CLEAR_M / r) ** 2) + (0.0 if k == kind else TURN_LEG_S if k == "turn" else SIDE_LEG_S.get(k, LEG_S))
                q = key(nx, ny, nyaw, k)
                if cc < best.get(q, math.inf) - 1e-9:
                    best[q] = cc
                    nodes.append(((nx, ny, nyaw), k, n, cc))
                    left = self._left(to, nx, ny)
                    if left < math.inf:
                        heapq.heappush(heap, (cc + greed * S_PER_M["forward"] * left, len(nodes) - 1))
        return None, len(nodes) >= max_nodes

    def follow(self, start, kept, off_m: float, done_m: float, done_rad: float) -> dict | None:
        """The rest of a way found earlier, from where the car really stands: as plan() gives it (and "kept": the earlier
        way's legs still to go, as given, so the next call measures against the same ends), or None if that way no
        longer holds (then plan again). kept: [(kind, pose after that leg)] of the earlier way. Each turn goes to its
        leg's heading, each slide as far as its leg's end along where the car now heads; legs already done are dropped
        (less than done_m / done_rad left; a slide also where the car stands within off_m of its end and has begun the
        turn after it). It does not hold where a slide would end more than off_m beside its leg's end, the heading is
        more than 2 x done_rad off a slide's, a slide ran more than off_m past its end, or the body would come nearer
        anything than the search allows (checked every STEP_M and TURN_DEG of the way)."""
        self.allow_here(start)
        here = self.at(*start)
        if here < MIN_CLEAR_M:
            return None

        def need(x: float, y: float) -> float:
            return min(CLEAR_M, here) if math.hypot(x - start[0], y - start[1]) <= NEAR_START_M else CLEAR_M

        x, y, yaw = start[0], start[1], wrap(start[2])
        legs, poses, rooms, seconds, rest = [], [], [], 0.0, []
        for kind, (bx, by, byaw) in kept:
            if kind.startswith("turn"):
                t = wrap(byaw - yaw)
                if abs(t) < done_rad:
                    continue
                n = max(int(math.ceil(abs(math.degrees(t)) / TURN_DEG)), 1)
                least = min(self.at(x, y, yaw + t * k / n) for k in range(1, n + 1))
                if least < need(x, y) - 1e-6 or least <= 0.0:
                    return None
                yaw = wrap(yaw + t)
                legs.append(("turn left" if t > 0 else "turn right", t))
                seconds += abs(math.degrees(t)) * TURN_S_PER_DEG + TURN_LEG_S
            else:
                if abs(wrap(byaw - yaw)) > 2.0 * done_rad:
                    if not legs and math.hypot(bx - x, by - y) <= off_m:
                        continue                                     # done; the turn after it begun
                    return None
                a = yaw + math.radians(WAY[kind])
                dx, dy = bx - x, by - y
                d = dx * math.cos(a) + dy * math.sin(a)              # along the slide
                if abs(-dx * math.sin(a) + dy * math.cos(a)) > off_m:   # beside its end
                    return None
                if d < done_m:
                    if d < -off_m:                                    # ran this far past its end: not this way
                        return None
                    continue
                n = max(int(math.ceil(d / STEP_M)), 1)
                least = math.inf
                for k in range(1, n + 1):
                    px, py = x + d * k / n * math.cos(a), y + d * k / n * math.sin(a)
                    r = self.at(px, py, yaw)
                    if r < need(px, py) - 1e-6 or r <= 0.0:
                        return None
                    least = min(least, r)
                x, y = x + d * math.cos(a), y + d * math.sin(a)
                legs.append((kind, d))
                seconds += d * S_PER_M[kind] + SIDE_LEG_S.get(kind, LEG_S)
            poses.append((x, y, yaw))
            rooms.append(least)
            rest.append((kind, (bx, by, byaw)))
        return dict(legs=legs, poses=poses, rooms=rooms, seconds=seconds, nodes=0, kept=rest)

    def _legs(self, nodes, n: int) -> dict:
        chain = []
        while n >= 0:
            chain.append(nodes[n])
            n = nodes[n][2]
        chain = chain[::-1]
        legs, poses, rooms = [], [], []
        for (a, _k, _p, _c), (b, kind, _p2, _c2) in zip(chain, chain[1:]):
            amount = wrap(b[2] - a[2]) if kind == "turn" else math.hypot(b[0] - a[0], b[1] - a[1])
            r = self.at(*b)
            if legs and legs[-1][0] == kind:
                legs[-1] = (kind, legs[-1][1] + amount)
                poses[-1], rooms[-1] = b, min(rooms[-1], r)
            else:
                legs.append((kind, amount))
                poses.append(b)
                rooms.append(r)
        legs = [("turn left" if a > 0 else "turn right", a) if k == "turn" else (k, a) for k, a in legs]
        return dict(legs=legs, poses=poses, rooms=rooms, seconds=chain[-1][3], nodes=len(nodes))


def legs_text(p: dict) -> str:
    return ", ".join(f"{k} {abs(math.degrees(a)):.0f} deg" if k.startswith("turn") else f"{k} {a * 100:.0f} cm" for k, a in p["legs"]) \
        + (f" (about {p['seconds']:.0f} s, the least room {min(p['rooms']) * 100:.1f} cm)" if p["legs"] else "nothing: there")
