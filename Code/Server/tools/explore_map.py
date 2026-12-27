#!/usr/bin/env python3
"""The car maps the arena by itself: stop, look, add to one map, go where the most is still unknown, again. Dry-run
unless --arm. Output like a ROS 2 SLAM run: map.pgm + map.yaml (nav2_map_server), a picture of the map after every stop.

    python3 tools/explore_map.py                 # one stop where the car stands: look, map, print the plan; nothing drives
    python3 tools/explore_map.py --arm           # explore: up to --stops stops, then back to where it started
    python3 tools/explore_map.py --replay A      # offline: the stored stops of layout A in order, the plan after each
    python3 tools/explore_map.py --replay A --sweep needed   # ... each stop read from only the pans it would take
    options: --stops 15  --step 15 (gimbal pan step, deg)  --minutes 20  --no-home  --no-window  --sweep full|needed

Cameras (never more than the gimbal USB and the two CSI at once; the side USB cameras stay closed):
  standing   gimbal camera, swept -90..+90 deg (feet of what stands, the floor between): the map, 18-50 cm out; with
             --sweep needed (the default) only the pans that would still settle something (Planner.choose_pans)
             front CSI (fisheye, fixed): the floor and feet 10-30 cm ahead of the bumper, where the gimbal cannot look
             front + rear CSI: the pose from the wall tags (the gimbal's tags when they see none)
             ultrasonic, turned with the gimbal: an echo arc at every pan
  driving    nothing is processed: the gimbal faces ahead and the ultrasonic is the emergency stop; the gyro holds the
             heading. The pose is dead-reckoned and replaced by the tags at the next stop.

One stop: the sweep is captured as tools/scene_capture.py does (route_follow_debug/scene/<run>/NN/, the same files), read
as tools/stop_map.py does, and all stops are put together as tools/scene_map.py does (evidence per cell, near is surer,
floor claimed behind what stands is dropped). The car also knows the floor it has stood and driven on: free.

Plan (frontier exploration, as explore_lite does on a SLAM map): the car turns on the spot only where a circle of half
its diagonal + CLEAR_M is free on the map, so it moves only through such places ("spin-safe"); then any heading is safe
there and any straight line between two of them is too. From where it stands, every spin-safe place it can reach is
scored by the unknown arena floor its next sweep would see (18-50 cm, the half facing the best way) less the way there;
it drives the first straight piece of the way (at most MAX_SEG_M), turns to look, and stops for the next sweep. Done
when no place would show MIN_GAIN cm^2 more; then it goes back to where it started.
Things the cameras missed: the ultrasonic, ahead while driving, stops the car when an echo comes nearer than where the
move ends. Floor never seen is never driven on.
When it is done and the car stands, tools/ramp_side.py looks for the ramp in the run's pictures (ramp_found.json, .png): shown
beside the one given by hand, not used by the laps.

Before --arm: the battery in (the board has no power on the bench supply alone), only the blocks in the arena, the car
put with 20 cm all round, the 車上 IMU viewer closed (it holds the cameras), nobody touching the car while it looks.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

SERVER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SERVER))
sys.path.insert(0, str(SERVER / "tools"))
import scene_map as smap  # noqa: E402
import stop_map as sm  # noqa: E402
from aruco_localizer import imu_tilt  # noqa: E402
from ramp_track import LEVEL_DEG, LEVEL_S, RampTrack  # noqa: E402
from scene_eval import SCENE, place_pose  # noqa: E402

CLEAR_M = 0.04            # the body no nearer than this to anything on the map (pose 1-3 cm, feet ~2 cm; 3 cm scraped a block
                          # corner 2026-12-06, with a drive 5 cm too long)
OVERSHOOT = (0.12, 0.02)  # a timed drive may end this share of its length + this much further: that floor must be safe too
                          # (2026-12-06, 7.8 V: 0.99-1.21 of the asked length before the speed was learned)
NODE_M = 0.02             # the planner's lattice
MAX_SEG_M = 0.45          # at most this far between two looks
MIN_SEG_M = 0.06          # a move shorter than this is only a turn
VIEW_IN_M, VIEW_OUT_M = 0.18, 0.50   # the gimbal sees floor from 18 cm and is trusted to 50 cm
VIEW_HEADINGS = 16        # the way to face for the sweep: one of these
MIN_GAIN = 150            # cm^2 a look must settle to be worth it: a strip 3 cm x 50 cm along a block or wall (free_model.json
                          # leaves such strips undecided until a look from within 30 cm; 400 ended runs with them open)
COST_PER_M = 800          # cm^2 of gain one metre of driving is worth
W_KNOWN = 2.0             # floor the body stood or drove on: free, surer than any one stop's foot
START_EXTRA_M = 0.02      # the start: the car put with this much more than its turning circle clear
NEAR_START_M = 0.06       # the first cells of a move may be closer to things than spin-safe (the car stands there)
RISE_DEG = 2.0            # Car.slide rise_by: driving up the ramp the pitch was this much up 8.0-8.6 cm past its foot (7 drives)
HEADING_OK_DEG = 3.0
SONIC_EXTRA_M = 0.04      # driving: an echo nearer than where the move ends + this is something on the way
SONIC_SETTLE_S = 0.25     # readings begun this long after the drive started (the gimbal faces ahead by then)
MIN_BATTERY_V = 6.8
RAMP_LOOK_S = 180.0       # after the run: looking for the ramp in its pictures takes 9-33 s
SLOPE_STOP_S = 0.1        # a drive the plan put on the floor that tilts past ramp_track.SLOPE_DEG this long met a slope:
                          # it stops, backs down to the floor and marks the way (tools/ramp_track.py)
ROLL_STOP_DEG = 6.0       # any move whose roll goes this far from where it started stops (a wheel over an edge)
POSE_FROM_DR_MOVES = 1    # without tags, the dead-reckoned pose is used for at most this many moves in a row
REPEAT_M, REPEAT_DEG = 0.12, 60.0
NEED_BINS = (0.15, 0.30, smap.SURE)   # gain: undecided cells grouped by how much evidence they still need
PAN_MIN_GAIN = 50.0       # cm^2 a pan must settle beyond the pans already chosen to be taken (one pan: ~1.7 s)
PAN_COVER = 2             # every cell worth seeing is counted until this many pans see it (a foot one picture misses
                          # another may find: the full sweep sees each direction ~5 times)
PAN_TAGS = 5              # the pans taken see at least this many wall tags (tilt_from_tags fits heading, pitch, roll: 2+;
                          # offline 13 runs: with 3 the tilt went up to 3.9 deg off the full sweep's)
TAG_VIEW_DEG, TAG_RANGE_M = 60.0, 1.5   # a tag counts as seen by a pan this near its axis and this near the camera
MAX_SHIFT_M = 0.30        # where it may not turn: it slides straight (mecanum) at most this far to a place where it may
# slides that keep the heading: (name, direction off the heading in deg, gimbal pan for the ultrasonic or None)
SHIFTS = (("forward", 0.0, 0.0), ("left", 90.0, 90.0), ("right", -90.0, -90.0), ("back", 180.0, None))


# ---------------------------------------------------------------- the map

class Mapper:
    """All stops put together, plus the floor the car itself has been on."""

    def __init__(self, arena_m):
        self.grid = sm.Grid()
        self.arena = arena_m
        self.stops: list[dict] = []
        self.known = np.zeros((self.grid.ny, self.grid.nx), np.float32)   # W_KNOWN where the body has been
        self.inside = (self.grid.x > 0) & (self.grid.x < arena_m[0]) & (self.grid.y > 0) & (self.grid.y < arena_m[1])
        self.base = 0.0                  # evidence of a map read from a file, under the stops'
        self.evidence = None
        self.seen = None
        self.ramp = np.zeros((self.grid.ny, self.grid.nx), np.float32)   # m above the floor where the car drove tilted
        self.ramp_mask = np.zeros((self.grid.ny, self.grid.nx), bool)

    def drove_tilted(self, start, yaw: float, track: RampTrack, width: float) -> int:
        """Where the wheels stood above the floor on a straight drive from `start` (pose) heading `yaw` (the IMU's
        RampTrack.wheel_way, `width` m across): a ramp it can drive, kept with the IMU's height. Until the planner drives
        ramps on purpose (from their end, square to them) they are kept out of its way like an obstacle. Returns cells."""
        before = int(self.ramp_mask.sum())
        dx, dy = self.grid.x - start[0], self.grid.y - start[1]
        along = dx * math.cos(yaw) + dy * math.sin(yaw)
        across = np.abs(-dx * math.sin(yaw) + dy * math.cos(yaw)) <= width / 2.0
        for at, h in track.wheel_way():
            cells = across & (np.abs(along - at) <= sm.CELL)
            self.ramp[cells] = np.maximum(self.ramp[cells], h)
            self.ramp_mask |= cells
        return int(self.ramp_mask.sum()) - before

    def body_cells(self, pose, grow: float = 0.0) -> np.ndarray:
        return sm.body_distance(self.grid, pose) <= grow

    def stood(self, pose, radius: float | None = None) -> None:
        cells = self.body_cells(pose) if radius is None else np.hypot(self.grid.x - pose[0], self.grid.y - pose[1]) <= radius
        self.known[cells] = W_KNOWN

    def drove(self, a, b, keep_heading: bool = False) -> None:
        """The body's swept area from pose a to pose b (straight; the heading of b, or of a for a slide)."""
        n = max(2, int(math.hypot(b[0] - a[0], b[1] - a[1]) / 0.01) + 1)
        for t in np.linspace(0.0, 1.0, n):
            self.stood((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), a[2] if keep_heading else b[2]))

    def add(self, stop: dict) -> None:
        if math.hypot(*stop["tilt"]) > smap.SLOPE_DEG:
            stop["sloped"] = True               # on the ramp: the floor plane the pictures are read on is wrong
        self.stops.append(stop)
        self.update()

    def update(self) -> None:
        used = [s for s in self.stops if not s.get("sloped")]
        for s in used:
            s.pop("shadow", None)
        ev = smap.fuse(self.grid, used)
        for s in used:
            s["shadow"] = smap.behind(self.grid, ev >= smap.SURE, s["pose"])
        ev = smap.fuse(self.grid, used) + self.base
        self.evidence = np.where(self.ramp_mask, np.maximum(ev, 2.0 * smap.SURE), ev - self.known)
        self.seen = (self.known > 0) | self.ramp_mask
        for s in used:
            self.seen |= ((smap.unpack(s, "free") & ~s["shadow"]) | smap.unpack(s, "occ"))

    def exported(self) -> np.ndarray:
        """The evidence for map.pgm: floor the cameras saw beyond the walls (the room, over the wall's top) is not
        the arena's, so it is left unknown there; the walls themselves stay."""
        wall = cv2.dilate(self.inside.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0     # the arena + 4 cm
        return np.where(wall, self.evidence, np.maximum(self.evidence, 0.0))

    def classes(self):
        """(free, occupied, unknown) masks; outside the arena (the walls, where the tags are) is occupied."""
        occ = (self.evidence >= smap.SURE) | ~self.inside
        free = (self.evidence <= -smap.SURE) & ~occ
        return free, occ, ~free & ~occ


# ---------------------------------------------------------------- the plan

class Planner:
    def __init__(self, grid, body):
        self.grid = grid
        self.half = (body[0] / 2.0, body[1] / 2.0)
        # turning on the spot the body's corners sweep a circle of half its diagonal; CLEAR_M kept around that, as a
        # straight move keeps it around the body's sides (until 2026-12-07 the corner of the body grown by CLEAR_M,
        # 1.5 cm more: the car could not turn between the left wall and block 2 of layout A, 42.5 cm apart)
        self.turn_r = math.hypot(self.half[0], self.half[1]) + CLEAR_M
        self.step = int(round(NODE_M / sm.CELL))
        r_out, r_in = int(round(VIEW_OUT_M / sm.CELL)), int(round(VIEW_IN_M / sm.CELL))
        yy, xx = np.mgrid[-r_out:r_out + 1, -r_out:r_out + 1]
        rr = np.hypot(xx, yy)
        ring = (rr >= r_in) & (rr <= r_out)
        # what one look adds to a cell's evidence (scene_map.fuse: floor seen free, as free_model.json has it): by the
        # distance, and by how near the cell is to a thing (the map's occupied cells now stand for the foot the look
        # will read there): beside a block only a near look counts, open floor counts from as far as the sweep trusts
        self.gap_edges = smap.FREE_MODEL[1] if smap.FREE_MODEL is not None else np.array([0.0])
        self.kernels = []
        for k in range(VIEW_HEADINGS):
            h = 2 * math.pi * k / VIEW_HEADINGS
            facing = ring & ((xx * math.cos(h) + yy * math.sin(h)) >= 0)          # the sweep: -90..+90 of the heading
            ks = []
            for gap in self.gap_edges:
                adds = smap.W_FREE * smap.free_weight(rr * sm.CELL, np.full(rr.shape, gap))
                # per group of cells: the share of what they still need that this look gives them
                ks.append([np.where(facing, np.minimum(need, adds) / need, 0.0).astype(np.float32) for need in NEED_BINS])
            self.kernels.append((h, ks))

    def gain(self, need: np.ndarray, stops=(), occ: np.ndarray | None = None, may=None):
        """Per cell: how much the best-facing sweep there would settle (cells' worth; a cell that is free or occupied
        once its evidence reaches SURE counts 1 when the look gives it all it still needs, a share otherwise), and that
        heading. `need`: per cell the evidence still missing (0 = decided). `occ`: the map's occupied cells. A look
        adds what free_model.json says it is worth there: floor beside a thing seen from 40 cm stays undecided and is
        worth going nearer to, as never-seen floor is.
        Near a stop already made (REPEAT_M), facing within REPEAT_DEG of it, nothing counts: that look would see again
        what it saw, and what it did not see from there (behind a block) it would not see this time either.
        `may`: may(heading) the cells it may stand on facing that way (default: any)."""
        if occ is not None and occ.any() and len(self.gap_edges) > 1:
            gb = smap.bin_of(cv2.distanceTransform((~occ).astype(np.uint8), cv2.DIST_L2, 5) * sm.CELL, self.gap_edges)
        else:
            gb = np.full(need.shape, len(self.gap_edges) - 1)
        groups = []                                  # (gap bin, need bin, cells)
        for gi in range(len(self.gap_edges)):
            lo = 0.0
            for ni, hi in enumerate(NEED_BINS):
                grp = (gb == gi) & (need > lo + 1e-6) & (need <= hi + 1e-6)
                if grp.any():
                    groups.append((gi, ni, grp.astype(np.float32)))
                lo = hi
        best, head = np.zeros(need.shape, np.float32), np.zeros(need.shape, np.float32)
        g_ = self.grid
        for h, ks in self.kernels:
            g = sum((cv2.filter2D(grp, -1, ks[gi][ni], borderType=cv2.BORDER_CONSTANT) for gi, ni, grp in groups),  # correlation
                    np.zeros(need.shape, np.float32))
            same = np.zeros(need.shape, bool)
            for st in stops:
                if abs(math.degrees(wrap(h - st["pose"][2]))) <= REPEAT_DEG:
                    same |= np.hypot(g_.x - st["pose"][0], g_.y - st["pose"][1]) <= REPEAT_M
            g[same] = 0.0
            if may is not None:
                g[~may(h)] = 0.0
            better = g > best
            best[better], head[better] = g[better], h
        return best, head

    def choose_pans(self, mapper: Mapper, pose, pans) -> tuple[list[float], dict]:
        """The pans of the sweep worth taking at `pose`: a pan sees the floor 15-50 cm from the camera, +-VIEW_DEG of its
        axis (foot_cam: the columns that are read); it is worth what it would settle there, as the gain counts it
        (free_model.json by the distance and the nearness to things). Taken greedily, the best first, while one adds
        PAN_MIN_GAIN cm^2 to those taken; then, if the taken see fewer than PAN_TAGS wall tags, the pans that add the
        most tags (the tilt and heading are fitted from them). Returns (pans in sweep order, why)."""
        gcam, _ = sm.CAMS["gimbal"]
        g = self.grid
        free, occ, unknown = mapper.classes()
        need = np.where(unknown & mapper.inside, np.clip(smap.SURE - np.abs(mapper.evidence), 0.0, smap.SURE), 0.0)
        gap = cv2.distanceTransform((~occ).astype(np.uint8), cv2.DIST_L2, 5) * sm.CELL
        adds = smap.W_FREE * smap.free_weight(np.hypot(g.x - pose[0], g.y - pose[1]), gap)
        share = np.where(need > 0, np.minimum(need, adds) / np.maximum(need, 1e-6), 0.0)
        c, s = math.cos(pose[2]), math.sin(pose[2])
        tags = {k: np.asarray(v, float).mean(axis=0)[:2] for k, v in sm.TAG_CORNERS.items()}
        sees, tag_sees = {}, {}
        for pan in pans:
            m = gcam.mount(pan)
            cx, cy = pose[0] + c * m["x_m"] - s * m["y_m"], pose[1] + s * m["x_m"] + c * m["y_m"]
            axis = pose[2] + math.radians(pan)
            dx, dy = g.x - cx, g.y - cy
            r = np.hypot(dx, dy)
            off = np.abs(np.degrees(np.arctan2(np.sin(np.arctan2(dy, dx) - axis), np.cos(np.arctan2(dy, dx) - axis))))
            sees[pan] = (off <= gcam.view_deg) & (r >= 0.15) & (r <= sm.TRUST_M["gimbal"])
            tag_sees[pan] = {k for k, (tx, ty) in tags.items() if math.hypot(tx - cx, ty - cy) <= TAG_RANGE_M
                             and abs(math.degrees(wrap(math.atan2(ty - cy, tx - cx) - axis))) <= TAG_VIEW_DEG}
        taken, views, worth = [], np.zeros(need.shape, np.int16), {}
        while len(taken) < len(pans):
            add = {p: float(share[sees[p] & (views < PAN_COVER)].sum()) / PAN_COVER for p in pans if p not in taken}
            best = max(add, key=add.get)
            if add[best] < PAN_MIN_GAIN / PAN_COVER:
                break
            taken.append(best)
            worth[best] = add[best]
            views[sees[best]] += 1
        seen_tags = set().union(*(tag_sees[p] for p in taken)) if taken else set()
        for_tags = []
        while len(seen_tags) < PAN_TAGS:
            add = {p: len(tag_sees[p] - seen_tags) for p in pans if p not in taken}
            if not add or max(add.values()) == 0:
                break
            best = max(add, key=add.get)
            taken.append(best)
            for_tags.append(best)
            seen_tags |= tag_sees[best]
        return sorted(taken), dict(worth_cm2={f"{p:+.0f}": round(v) for p, v in worth.items()},
                                   for_tags=for_tags, tags=sorted(seen_tags))

    def plan(self, mapper: Mapper, pose, home=None, banned=()) -> dict:
        """The next move: dict(kind, ...). home=(x, y, yaw): go there instead of exploring. banned: goals (x, y) a
        plan was refused for; places within 4 cm of them are not chosen again."""
        grid = self.grid
        free, occ, unknown = mapper.classes()
        # small unknown holes inside seen floor (a column of the picture with no answer) are floor
        closed = cv2.morphologyEx(free.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
        passable = closed & ~occ
        dist = cv2.distanceTransform(passable.astype(np.uint8), cv2.DIST_L2, 5) * sm.CELL   # m to the nearest not-passable cell
        spin_safe = dist >= self.turn_r + sm.CELL        # + one cell: the map's cells against the body's exact outline
        here = grid.ij([pose[0]], [pose[1]])[0]
        ci, cj = int(round(here[0])), int(round(here[1]))
        out = dict(pose=list(pose), turn_r=self.turn_r)
        # occupied under the turning circle where it stands: it may not turn; back out the way it came
        circle = np.hypot(grid.x - pose[0], grid.y - pose[1]) <= self.turn_r
        blocked_here = int((circle & occ & mapper.inside).sum())
        out["occupied_in_turning_circle"] = blocked_here
        if blocked_here:
            return self.escape(out, mapper, pose, spin_safe, passable, occ)
        # the lattice: every step-th cell that is spin-safe, plus where the car stands
        s = self.step
        sub = spin_safe[::s, ::s].copy()
        si, sj = int(round(cj / s)), int(round(ci / s))          # (row, col) of the car on the lattice
        si, sj = min(max(si, 0), sub.shape[0] - 1), min(max(sj, 0), sub.shape[1] - 1)
        sub[si, sj] = True
        # breadth-first by distance (8 neighbours; diagonal sqrt 2)
        cost = np.full(sub.shape, np.inf)
        parent = -np.ones(sub.shape + (2,), int)
        cost[si, sj] = 0.0
        q = deque([(si, sj)])
        moves = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0), (-1, -1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (1, 1, 1.414)]
        while q:                                    # a label-correcting search: few thousand nodes
            a, b = q.popleft()
            for da, db, w in moves:
                na, nb = a + da, b + db
                if 0 <= na < sub.shape[0] and 0 <= nb < sub.shape[1] and sub[na, nb]:
                    c = cost[a, b] + w * NODE_M
                    if c < cost[na, nb] - 1e-9:
                        cost[na, nb] = c
                        parent[na, nb] = (a, b)
                        q.append((na, nb))
        reach = np.isfinite(cost)
        out["reachable_places"] = int(reach.sum())
        if home is None:
            need = np.where(unknown & mapper.inside, np.clip(smap.SURE - np.abs(mapper.evidence), 0.0, smap.SURE), 0.0)
            g, head = self.gain(need, [st for st in mapper.stops if not st.get("sloped")], occ)
            g, head = g[::s, ::s], head[::s, ::s]
            score = np.where(reach & (g >= MIN_GAIN), g - COST_PER_M * cost, -np.inf)
            for bx, by in banned:
                score[np.hypot(grid.x[::s, ::s] - bx, grid.y[::s, ::s] - by) <= 0.04] = -np.inf
            out["best_gain_cm2"] = float(g[reach].max()) if reach.any() else 0.0
            if not np.isfinite(score).any():
                out["kind"] = "done"
                return out
            ta, tb = np.unravel_index(int(np.argmax(score)), score.shape)
            out.update(goal=[float(grid.x[ta * s, tb * s]), float(grid.y[ta * s, tb * s])], goal_gain_cm2=float(g[ta, tb]),
                       goal_way_m=float(cost[ta, tb]), view_yaw=float(head[ta, tb]))
        else:
            hi, hj = grid.ij([home[0]], [home[1]])[0]
            ta, tb = int(round(hj / s)), int(round(hi / s))
            near = np.zeros_like(reach)
            near[max(ta - 3, 0):ta + 4, max(tb - 3, 0):tb + 4] = True
            if not (reach & near).any():
                out["kind"] = "no way home"
                return out
            cand = np.argwhere(reach & near)
            k = int(np.argmin(np.hypot(cand[:, 0] - ta, cand[:, 1] - tb) * NODE_M + 0.1 * cost[cand[:, 0], cand[:, 1]]))
            ta, tb = cand[k]
            out.update(goal=[float(home[0]), float(home[1])], goal_way_m=float(cost[ta, tb]), view_yaw=float(home[2]))
        # the way back to the car, then the first straight piece of it
        path = [(ta, tb)]
        while tuple(path[-1]) != (si, sj):
            a, b = path[-1]
            path.append(tuple(parent[a, b]))
        path = path[::-1]
        pts = [(float(grid.x[a * s, b * s]), float(grid.y[a * s, b * s])) for a, b in path]
        pts[0] = (pose[0], pose[1])
        if home is not None:
            pts[-1] = (home[0], home[1])
        out["path"] = pts
        end = 0
        for k in range(1, len(pts)):
            L = math.hypot(pts[k][0] - pts[0][0], pts[k][1] - pts[0][1])
            if L > MAX_SEG_M + 1e-6:
                break
            far = (L + OVERSHOOT[0] * L + OVERSHOOT[1]) / max(L, 1e-6)     # where it ends if the drive runs long
            over = (pts[0][0] + far * (pts[k][0] - pts[0][0]), pts[0][1] + far * (pts[k][1] - pts[0][1]))
            if self.line_ok(pts[0], over, spin_safe, pose):
                end = k
        if len(pts) == 1:                          # the place to look from is where it stands
            out.update(kind="look", yaw=out["view_yaw"], d=0.0)
            return out
        if end == 0:
            out.update(kind="refused", why="no straight piece of the way is safe with the drive running long")
            return out
        tx, ty = pts[end]
        d = math.hypot(tx - pose[0], ty - pose[1])
        reached = end == len(pts) - 1
        if d < MIN_SEG_M:
            out.update(kind="look", yaw=out["view_yaw"], d=0.0)
        else:
            yaw = math.atan2(ty - pose[1], tx - pose[0])
            out.update(kind="move", yaw=yaw, d=d, to=[tx, ty], reaches_goal=reached,
                       then_yaw=out["view_yaw"] if reached else yaw)
            # the double check on the map itself: the body swept along it (any occupied cell within CLEAR_M) and the turn here
            sweep = self.swept(pose, yaw, d * (1 + OVERSHOOT[0]) + OVERSHOOT[1])
            out["occupied_on_the_way"] = int((sweep & occ).sum())
            out["unknown_on_the_way"] = int((sweep & unknown).sum())
            if out["occupied_on_the_way"]:
                out["kind"] = "refused"
        return out

    def escape(self, out: dict, mapper: Mapper, pose, spin_safe, passable, occ) -> dict:
        """Something within the turning circle: the shortest straight slide, heading kept, to a spin-safe place over
        floor that is on the map (seen, or where the car has been) with nothing within CLEAR_M of the body."""
        here = sm.body_distance(self.grid, pose) <= 0.0
        best = None
        for name, off, pan in SHIFTS:
            a = pose[2] + math.radians(off)
            for d in np.arange(0.02, MAX_SHIFT_M + 1e-6, 0.02):
                x, y = pose[0] + d * math.cos(a), pose[1] + d * math.sin(a)
                i, j = (int(round(v)) for v in self.grid.ij([x], [y])[0])
                if not (0 <= j < spin_safe.shape[0] and 0 <= i < spin_safe.shape[1]) or not spin_safe[j, i]:
                    continue
                sweep = np.zeros_like(occ)
                for t in np.linspace(0.0, d, max(2, int(d / 0.01) + 1)):
                    sweep |= sm.body_distance(self.grid, (pose[0] + t * math.cos(a), pose[1] + t * math.sin(a), pose[2])) <= CLEAR_M
                body = np.zeros_like(occ)
                for t in np.linspace(0.0, d, max(2, int(d / 0.01) + 1)):
                    body |= sm.body_distance(self.grid, (pose[0] + t * math.cos(a), pose[1] + t * math.sin(a), pose[2])) <= 0.0
                if (sweep & occ & ~here).any() or (body & ~passable & ~here).any():
                    continue
                if best is None or d < best[1]:
                    best = (name, float(d), a, pan)
                break
        if best is None:
            out.update(kind="refused", why="something within its turning circle and no straight slide out of it")
            return out
        name, d, a, pan = best
        out.update(kind="shift", way=name, d=d, pan=pan, to=[pose[0] + d * math.cos(a), pose[1] + d * math.sin(a)],
                   why=f"{out['occupied_in_turning_circle']} occupied cells within its turning circle")
        return out

    def line_ok(self, a, b, spin_safe, pose) -> bool:
        n = max(2, int(math.hypot(b[0] - a[0], b[1] - a[1]) / 0.01) + 1)
        for t in np.linspace(0.0, 1.0, n):
            x, y = a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])
            if math.hypot(x - pose[0], y - pose[1]) < NEAR_START_M:
                continue
            i, j = self.grid.ij([x], [y])[0]
            i, j = int(round(i)), int(round(j))
            if not (0 <= j < spin_safe.shape[0] and 0 <= i < spin_safe.shape[1]) or not spin_safe[j, i]:
                return False
        return True

    def swept(self, pose, yaw, d) -> np.ndarray:
        g = self.grid
        out = np.zeros((g.ny, g.nx), bool)
        for t in np.linspace(0.0, d, max(2, int(d / 0.01) + 1)):
            p = (pose[0] + t * math.cos(yaw), pose[1] + t * math.sin(yaw), yaw)
            out |= sm.body_distance(g, p) <= CLEAR_M
        return out & ~(sm.body_distance(g, pose) <= 0.0)


# ---------------------------------------------------------------- pictures

def draw(mapper: Mapper, plan: dict | None, trail: list, title: str) -> np.ndarray:
    grid, k = mapper.grid, 4
    free, occ, _unknown = mapper.classes()
    img = np.full((grid.ny, grid.nx, 3), 205, np.uint8)
    img[free] = 254
    img[occ & mapper.inside] = 0
    img[mapper.ramp_mask] = (200, 90, 20)
    img[~mapper.inside] = (120, 120, 120)
    img = cv2.resize(img[::-1], None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST)
    P = lambda x, y: (int(round((x + sm.MARGIN) / sm.CELL * k)), int(round((grid.ny - (y + sm.MARGIN) / sm.CELL) * k)))
    for a, b in zip(trail, trail[1:]):
        cv2.line(img, P(*a[:2]), P(*b[:2]), (200, 120, 0), 2)
    for s in mapper.stops:
        px, py, yaw = s["pose"]
        c = (0, 140, 255) if s.get("sloped") else (255, 0, 0)
        cv2.circle(img, P(px, py), 5, c, -1)
        cv2.putText(img, s["place"], (P(px, py)[0] + 6, P(px, py)[1] - 6), 0, 0.4, c, 1)
    if plan:
        if plan.get("path"):
            pts = np.array([P(*p) for p in plan["path"]], np.int32)
            cv2.polylines(img, [pts], False, (0, 170, 0), 1)
        if plan.get("goal"):
            cv2.drawMarker(img, P(*plan["goal"]), (0, 150, 0), cv2.MARKER_TILTED_CROSS, 14, 2)
        if plan.get("kind") in ("move", "shift"):
            cv2.arrowedLine(img, P(*plan["pose"][:2]), P(*plan["to"]), (0, 0, 220), 2, tipLength=0.15)
        if plan.get("view_yaw") is not None and plan.get("goal"):
            gx, gy = plan["goal"]
            cv2.arrowedLine(img, P(gx, gy), P(gx + 0.1 * math.cos(plan["view_yaw"]), gy + 0.1 * math.sin(plan["view_yaw"])), (0, 120, 0), 2, tipLength=0.3)
    head = np.full((44, img.shape[1], 3), 255, np.uint8)
    cv2.putText(head, title, (8, 18), 0, 0.45, (0, 0, 0), 1)
    cv2.putText(head, "white free, black occupied, grey unknown, dark blue ramp (driven, IMU); blue stops; red arrow next move; green cross where it goes to look",
                (8, 36), 0, 0.33, (0, 0, 0), 1)
    return np.vstack([head, img])


def plan_text(p: dict) -> str:
    if p["kind"] == "shift":
        return f"it may not turn here ({p['why']}): slides {p['way']} {p['d'] * 100:.0f} cm, heading kept"
    if p["kind"] == "done":
        return f"done: no reachable place shows {MIN_GAIN} cm^2 more (best {p.get('best_gain_cm2', 0):.0f})"
    if p["kind"] == "no way home":
        return "no spin-safe way to the start on the map"
    if "goal" not in p:
        return f"REFUSED: {p.get('why', '?')}"
    goal = f"goal ({p['goal'][0] * 100:.0f},{p['goal'][1] * 100:.0f}) cm, {p['goal_way_m'] * 100:.0f} cm away" + \
           (f", shows {p['goal_gain_cm2']:.0f} cm^2 unknown facing {math.degrees(p['view_yaw']):+.0f} deg" if "goal_gain_cm2" in p else "")
    if p["kind"] == "look":
        return f"turn to {math.degrees(p['yaw']):+.0f} deg and look ({goal})"
    if p["kind"] == "move":
        return (f"turn to {math.degrees(p['yaw']):+.0f} deg, drive {p['d'] * 100:.0f} cm"
                + (f", turn to {math.degrees(p['then_yaw']):+.0f} deg" if p.get("reaches_goal") else "")
                + f" ({goal}; unknown cells on the way {p['unknown_on_the_way']})")
    return f"REFUSED: {p.get('why', 'occupied cells on the way')} ({p.get('occupied_on_the_way', 0)} cells; {goal})"


def stop_from(run: str, place: str, pans, pose) -> dict:
    s = smap.sense_stop((run, place, pans, pose))
    s["pose"] = tuple(float(v) for v in s["pose"])
    return s


# ---------------------------------------------------------------- offline replay of stored stops

def replay(layout: str, sweep: str = "full") -> None:
    sm.init()
    arena = json.loads((SERVER / "arena_map.json").read_text(encoding="utf-8"))
    size = tuple(float(v) for v in arena["arena_size_m"])
    mapper, planner = Mapper(size), Planner(sm.Grid(), sm.BODY)
    out = SCENE / layout / "explore_replay"
    out.mkdir(parents=True, exist_ok=True)
    trail, lines = [], []
    for d in sorted(p for p in (SCENE / layout).iterdir() if p.is_dir() and p.name.isdigit()):
        if not (d / "obs.json").exists():
            lines.append(f"{d.name}: no sweep stored (a place it only passed), skipped")
            continue
        obs = json.loads((d / "obs.json").read_text(encoding="utf-8"))
        pp = place_pose(obs)
        if pp is None:
            lines.append(f"{d.name}: no pose, skipped")
            continue
        t0 = time.monotonic()
        pans = sorted(float(k) for k in obs["pans"])
        if sweep == "needed" and mapper.stops:
            pans, why = planner.choose_pans(mapper, pp[:3], pans)
            lines.append(f"{d.name}: {len(pans)} pans {' '.join(f'{p:+.0f}' for p in pans)}; {why}")
        stop = stop_from(layout, d.name, pans, pp[:3])
        stop["pans"] = pans
        mapper.stood(stop["pose"])
        mapper.add(stop)
        t1 = time.monotonic()
        plan = planner.plan(mapper, stop["pose"])
        t2 = time.monotonic()
        trail.append(stop["pose"])
        free, occ, unk = mapper.classes()
        share = lambda m: 100.0 * (m & mapper.inside).sum() / mapper.inside.sum()
        line = (f"{d.name}: pose ({stop['pose'][0] * 100:.0f},{stop['pose'][1] * 100:.0f}) heading {math.degrees(stop['pose'][2]):+.0f} lean {math.hypot(*stop['tilt']):.1f} deg"
                f"{' (slope: not used)' if stop.get('sloped') else ''}; map free {share(free):.0f}% occupied {share(occ):.0f}% "
                f"unknown {share(unk):.0f}%; sense+fuse {t1 - t0:.1f} s, plan {t2 - t1:.2f} s; plan: {plan_text(plan)}")
        lines.append(line)
        print(line, flush=True)
        cv2.imwrite(str(out / f"map_{d.name}.png"), draw(mapper, plan, trail, f"replay {layout} after stop {d.name}: {plan_text(plan)[:110]}"))
    smap.save_ros_map(mapper.exported(), mapper.grid, out)
    (out / "replay.txt").write_text("\n".join(lines) + "\n")
    print(f"-> {out}")


# ---------------------------------------------------------------- on the car

# A timed drive: length = forward_mps * scale * time - START_LOSS_M. Fitted to the 198 drives the tags measured on 2026-12-06..08
# (24 runs, 7.0-8.0 V). On the runs left out of the fit, with Car.learn: 2.0 cm rms, 1 drive of 198 over 5 cm long; before
# (no start loss, half of every drive's error taken as speed: a short one slowed it, the next ran 5-8 cm long): 3.1 cm, 19.
SPEED_AT_V = (7.4, 1.148, 0.145)      # V, scale there, more per V
SPEED_LIMITS = (0.95, 1.25)
START_LOSS_M = 0.012                  # driving only: the strafe's speed was measured without
SPEED_SD = 0.06                       # 1 sigma of the scale from the voltage
SPEED_DRIFT = 0.01                    # ... more of it per drive
DRIVE_NOISE_M = 0.025                 # 1 sigma of one drive's length, whatever its length


def speed_scale(volts: float | None) -> float:
    """How much faster than car_nav.json's forward_mps the car drives on this battery (timed drives: a full one took it 57 cm for
    45). Where it starts from; every drive the tags measure then corrects it (Car.learn)."""
    if volts is None or volts < 6.0:                 # no battery: nothing drives
        return 1.0
    at, there, per_v = SPEED_AT_V
    return min(max(there + per_v * (volts - at), SPEED_LIMITS[0]), SPEED_LIMITS[1])


NO_SONIC = "no ultrasonic: no echo for 1 s (is the battery in, S1 on?)"      # Car.slide: it cannot watch the way


class Car:
    """Wheels and gyro, for the two moves the explorer makes: turn on the spot, drive straight."""

    def __init__(self, rig, arm: bool):
        from imu import Gy95t, YawGyro
        self.rig = rig
        self.motion = rig.car["motion"]
        self.vf = float(self.motion["forward_mps"])
        self.strafe = float(self.motion.get("strafe_mps", 0.6 * self.vf))
        self.fwd = np.array(self.motion.get("forward_wheel_pwm") or [self.motion["forward_pwm"]] * 4, float)
        t = int(self.motion["turn_pwm"])
        self.left = np.array([-t, -t, t, t], float)
        self.rate = math.radians(0.5 * (float(self.motion["turn_left_dps"]) + float(self.motion["turn_right_dps"])))
        self.coast = math.radians(2.0)
        from safe_surround_cruise import read_battery_voltage
        volts = read_battery_voltage()
        self.scale_var = SPEED_SD ** 2
        self.scale = speed_scale(volts)      # driving speed / car_nav.json's; then learned from the tags after every drive
        print(f"battery {volts} V: speed x{self.scale:.2f} to begin with", flush=True)
        self.track: RampTrack | None = None
        imu = Gy95t(rig.car["imu"].get("port")).start()
        self.imu = imu
        self.gyro = YawGyro(imu, scale=float(rig.car["imu"].get("gyro_z_scale", 1.0)))
        end = time.monotonic() + 3.0
        while not self.gyro.fresh() and time.monotonic() < end:
            time.sleep(0.05)
        if not self.gyro.fresh():
            raise SystemExit("the IMU sends nothing")
        bias, std = self.gyro.calibrate(2.0)
        if std > 0.3:
            raise SystemExit(f"the car was not still while the gyro bias was measured (noise {std:.2f} deg/s)")
        print(f"gyro z bias {bias:+.3f} deg/s (noise {std:.3f})", flush=True)
        self.motor, self.pwm = None, [0, 0, 0, 0]
        if arm:
            from motor import Ordinary_Car
            self.motor = Ordinary_Car()

    def send(self, pwm) -> None:
        self.pwm = [int(v) for v in pwm]             # for the window
        if self.motor is not None:
            self.motor.set_motor_model(*(int(v) for v in pwm))

    def stop(self) -> None:
        self.pwm = [0, 0, 0, 0]
        if self.motor is not None:
            try:
                self.motor.set_motor_model(0, 0, 0, 0)
            except Exception:  # noqa: BLE001
                pass

    def turn(self, angle: float) -> float:
        """Turn on the spot by `angle` rad (+ = left) until the gyro has it; returns what the gyro measured."""
        if abs(math.degrees(angle)) < HEADING_OK_DEG:
            return 0.0
        zero = self.gyro.peek()
        sign = 1.0 if angle > 0 else -1.0
        limit = time.monotonic() + 2.0 * abs(angle) / self.rate + 1.0
        self.send(sign * self.left)
        turned = 0.0
        while time.monotonic() < limit:
            g = self.gyro.peek()
            if g is None:
                break
            turned = g - zero
            if abs(turned) >= abs(angle) - self.coast:
                break
            time.sleep(0.01)
        self.stop()
        at_stop = turned
        time.sleep(0.25)
        g = self.gyro.peek()
        if g is not None:
            turned = g - zero
            self.coast = min(max(0.5 * self.coast + 0.5 * (abs(turned) - abs(at_stop)), 0.0), math.radians(10.0))
        return turned

    def slide(self, way: str, d: float, half, rise_by: float | None = None) -> tuple[float, float, str | None]:
        """Move d m straight without turning: forward, back (driving) or left, right (mecanum strafe); the heading held
        by the gyro. The ultrasonic, turned the way it goes by the caller (not for back), stops it when an echo comes
        nearer than where the move ends; the IMU when the car tilts onto a slope (driving: SLOPE_STOP_S) or its roll
        goes ROLL_STOP_DEG off (any move). The drive's IMU way is kept in self.track (ramp_track.RampTrack).
        rise_by: driving onto what should be a slope, the pitch must be RISE_DEG up within this many m, or it stops.
        Returns (m moved, heading change rad, why it stopped early)."""
        from route_common import HOLD_FULL_DEG, HOLD_MAX, SONIC_ARM_M, SONIC_PIVOT_M
        side = int(self.motion.get("strafe_pwm", 1200))
        wheels, speed = {"forward": (self.fwd, self.vf * self.scale), "back": (-self.fwd, self.vf * self.scale),
                         "left": (np.array([-side, side, side, -side], float), self.strafe),
                         "right": (np.array([side, -side, -side, side], float), self.strafe)}[way]
        face = {"forward": half[0] - SONIC_PIVOT_M - SONIC_ARM_M, "left": half[1] - SONIC_ARM_M,
                "right": half[1] - SONIC_ARM_M}.get(way)          # from the ultrasonic's face to the body's side it looks out of
        loss = START_LOSS_M if way in ("forward", "back") else 0.0
        rig = self.rig
        zero = self.gyro.peek()
        self.track = RampTrack(speed, -1.0 if way == "back" else 1.0)
        self.track.x = -loss
        first = self.imu.latest()
        roll0, last = (float(first.rpy_deg[0]), first.t) if first is not None else (None, None)
        # a slope met: only from the floor (standing on a ramp already, the drive is the way off it)
        from_floor = first is None or abs(float(first.rpy_deg[1])) <= LEVEL_DEG
        pitch0, risen = (float(first.rpy_deg[1]) if first is not None else 0.0), 0
        t0 = time.monotonic()
        why, turned = None, 0.0
        if face is not None and rig.sensors.sonic_silent():
            return 0.0, 0.0, NO_SONIC
        self.send(wheels)
        while True:
            t = time.monotonic() - t0
            done = max(speed * t - loss, 0.0)
            if done >= d:
                break
            g = self.gyro.peek()
            if g is None:
                why = "IMU silent"
                break
            turned = g - zero
            sample = self.imu.latest()
            if sample is not None and sample.t != last:
                last = sample.t
                roll = float(sample.rpy_deg[0])
                if way in ("forward", "back"):
                    self.track.add(t, float(sample.rpy_deg[1]))
                    if risen < 3:                                   # three samples in a row: a jolt is not a slope
                        risen = risen + 1 if float(sample.rpy_deg[1]) - pitch0 > RISE_DEG else 0
                    if from_floor and self.track.tilted(SLOPE_STOP_S):
                        why = f"a slope: pitch {sample.rpy_deg[1]:+.1f} deg"
                        break
                if roll0 is not None and abs(roll - roll0) > ROLL_STOP_DEG:
                    why = f"roll {roll - roll0:+.1f} deg off the start's (a wheel over an edge?)"
                    break
            if rise_by is not None and done >= rise_by and risen < 3:
                why = f"the nose did not rise within {rise_by * 100:.0f} cm"
                break
            if face is not None and rig.sensors.sonic_silent():
                why = NO_SONIC
                break
            began, cm = rig.sonar.latest
            if face is not None and cm is not None and began > t0 + SONIC_SETTLE_S:
                gap = cm / 100.0 - face
                if gap < (d - done) + SONIC_EXTRA_M:
                    why = f"ultrasonic: something {gap * 100:.0f} cm from the body, the move had {(d - done) * 100:.0f} cm left"
                    break
            hold = max(-HOLD_MAX, min(HOLD_MAX, -HOLD_MAX * math.degrees(turned) / HOLD_FULL_DEG))
            self.send(wheels + hold * self.left)
            time.sleep(0.02)
        self.stop()
        t = time.monotonic() - t0
        time.sleep(0.2)
        g = self.gyro.peek()
        if g is not None:
            turned = g - zero
        return min(max(speed * t - loss, 0.0), d), turned, why

    def back_to_floor(self, limit: float) -> tuple[float, float]:
        """Straight back (the heading held) until the IMU has the car level again (ramp_track LEVEL_DEG for LEVEL_S) or
        `limit` m (the way just driven: nothing is known behind where it began); after a slope met head on. Returns
        (m backed, heading change rad)."""
        from route_common import HOLD_FULL_DEG, HOLD_MAX
        speed = self.vf * self.scale
        track = RampTrack(speed, -1.0)
        track.x = -START_LOSS_M
        zero = self.gyro.peek()
        t0, last, level_since, turned = time.monotonic(), None, None, 0.0
        self.send(-self.fwd)
        while track.x < limit and time.monotonic() - t0 < (limit + START_LOSS_M) / speed + 0.2:
            t = time.monotonic() - t0
            g, sample = self.gyro.peek(), self.imu.latest()
            if g is None or sample is None:
                break
            turned = g - zero
            if sample.t != last:
                last = sample.t
                track.add(t, float(sample.rpy_deg[1]))
                level_since = (level_since or t) if abs(sample.rpy_deg[1]) < LEVEL_DEG else None
                if level_since is not None and t - level_since >= LEVEL_S:
                    break
            hold = max(-HOLD_MAX, min(HOLD_MAX, -HOLD_MAX * math.degrees(turned) / HOLD_FULL_DEG))
            self.send(-self.fwd + hold * self.left)
            time.sleep(0.02)
        self.stop()
        time.sleep(0.2)
        g = self.gyro.peek()
        if g is not None:
            turned = g - zero
        return max(track.x, 0.0), turned

    def learn(self, asked: float, measured: float) -> str:
        """A drive believed `asked` m long that the tags measured as `measured` m along its heading: the scale, weighted by how
        sure it is already and by the drive's length (a Kalman filter of one number)."""
        if asked < 0.10:
            return ""
        ratio = measured / asked
        if not 0.6 < ratio < 1.6:
            return f"(ratio {ratio:.2f} not believed)"
        per = (asked + START_LOSS_M) / self.scale          # forward_mps * the time it drove: m per 1.0 of scale
        self.scale_var += SPEED_DRIFT ** 2
        gain = self.scale_var * per / (per * per * self.scale_var + DRIVE_NOISE_M ** 2)
        self.scale = min(max(self.scale + gain * (measured - asked), 0.7), 1.5)
        self.scale_var *= 1.0 - gain * per
        return f"measured {measured * 100:.1f} cm of {asked * 100:.1f}: speed now x{self.scale:.2f}"

    def attitude(self, seconds: float = 0.5) -> dict | None:
        """The IMU standing still: mean acceleration (g, IMU axes: X car rear, Y car right, Z up) and the module's own
        roll/pitch over `seconds`. Kept in each stop's obs.json, to be calibrated against the tags' tilt."""
        acc, rpy, last, end = [], [], None, time.monotonic() + seconds
        while time.monotonic() < end:
            s = self.imu.latest()
            if s is not None and s.t != last:
                acc.append(s.acc_g)
                rpy.append(s.rpy_deg[:2])
                last = s.t
            time.sleep(0.01)
        if not acc:
            return None
        a, r = np.mean(acc, axis=0), np.mean(rpy, axis=0)
        return dict(acc_g=[round(float(v), 5) for v in a], acc_sd_g=round(float(np.std(acc, axis=0).max()), 5),
                    roll_deg=round(float(r[0]), 3), pitch_deg=round(float(r[1]), 3), samples=len(acc))

    def close(self) -> None:
        self.stop()
        if self.motor is not None:
            try:
                self.motor.close()
            except Exception:  # noqa: BLE001
                pass
        try:
            self.gyro.imu.close()
        except Exception:  # noqa: BLE001
            pass


def stand(car, rig) -> dict | None:
    """The IMU standing still (Car.attitude, kept in obs.json "imu"); its tilt goes to the rig's tag fits (on the ramp the
    flat fit is refused)."""
    att = car.attitude() if car is not None else None
    rig.tilt = imu_tilt(att["acc_g"]) if att else None
    return att


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def look_for_ramp(root: Path, live) -> None:
    """tools/ramp_side.py on the run just made. The car stands, its hardware is closed and the map is saved: nothing that goes
    wrong here can touch them. The result is shown beside the ramp given by hand; the laps still use that one."""
    import os
    import signal
    import subprocess
    import ramp_side
    live.after("建圖完成，正在從照片找坡道（約半分鐘）")
    child = None
    try:
        child = subprocess.Popen([sys.executable, str(SERVER / "tools" / "ramp_side.py"), root.name], stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True, start_new_session=True)
        text = child.communicate(timeout=RAMP_LOOK_S)[0]
        if child.returncode:
            raise RuntimeError(text.strip().splitlines()[-1] if text.strip() else f"exit code {child.returncode}")
        found = json.loads((root / "ramp_found.json").read_text(encoding="utf-8"))
        what, why = ramp_side.in_chinese(found)
        hand = ramp_side.corners(ramp_side.BY_HAND)
        live.after("建圖完成。" + what, why, ramp=[*map(min, zip(*hand)), *map(max, zip(*hand))],
                   ramp_found=ramp_side.corners(found["ramp"]) if found["ramp"] else None)
    except (Exception, KeyboardInterrupt) as exc:  # noqa: BLE001
        text = f"looking for the ramp: {exc!r}"
        live.after("建圖完成", "找坡道已停止" if isinstance(exc, KeyboardInterrupt) else f"找坡道時出錯：{exc}")
        if child is not None and child.poll() is None:
            os.killpg(child.pid, signal.SIGKILL)        # its workers too
            child.wait()
    print(text, flush=True)
    with open(root / "console.log", "a", encoding="utf-8") as log:
        log.write(text.rstrip() + "\n")


def explore(opts) -> None:
    from scene_capture import Rig, pose_text
    run = "explore-" + time.strftime("%Y%m%d-%H%M%S")
    root = SCENE / run
    root.mkdir(parents=True)
    log = open(root / "console.log", "w", encoding="utf-8", buffering=1)

    def say(text: str) -> None:
        print(text, flush=True)
        log.write(text + "\n")

    say("command: " + " ".join(sys.argv))
    sm.init()
    arena = json.loads((SERVER / "arena_map.json").read_text(encoding="utf-8"))
    size = tuple(float(v) for v in arena["arena_size_m"])
    mapper, planner = Mapper(size), Planner(sm.Grid(), sm.BODY)
    half_l = sm.BODY[0] / 2.0
    import os
    from live_view import Live, in_chinese, viewer_open
    live, end = Live(root, window=False), "建圖完成"
    live.doing("開啟相機、IMU、超音波")
    try:
        rig = live.rig = Rig(opts.step)
    except BaseException as exc:
        live.close(f"相機打不開：{exc}")
        raise
    live.preview()
    car = None
    # Qt aborts the whole program (no exception) when there is no display: only open a window where there is one
    window = None if opts.no_window or viewer_open() or not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")) else "explore map"
    events, trail = [], []
    start_pose, pose, dr_moves = None, None, 0
    t_end = time.monotonic() + opts.minutes * 60.0
    try:
        car = live.car = Car(rig, opts.arm)
        if opts.arm:
            from safe_surround_cruise import read_battery_voltage
            v = read_battery_voltage()
            if v is None or v < MIN_BATTERY_V:
                raise SystemExit(f"battery {v} V: put the battery in (on the bench supply alone the motors have no power)")
            say(f"ARMED, battery {v:.2f} V. Starting in 3 s; Ctrl+C stops the car.")
            time.sleep(3.0)
        n, looks, homing, slid = 0, 0, False, False
        while True:
            n += 1
            place = f"{n:02d}"
            looking = not homing and not slid      # after a slide of a few cm the map is the same: only the pose again
            slid = False
            if looking:
                looks += 1
            if not looking:
                rig.frames = {}
                (root / place).mkdir(parents=True, exist_ok=True)
                att = stand(car, rig)
                obs = dict(start=rig.csi(root / place, "start"), pans={}, imu=att)
                got = place_pose(obs) if obs["start"]["joint"] else None
            else:
                pans, why = list(rig.pans), "the first stop: the whole sweep"
                if opts.sweep == "needed" and pose is not None:
                    pans, w = planner.choose_pans(mapper, pose, rig.pans)
                    why = f"worth (cm^2) {w['worth_cm2']}, for the tags {w['for_tags']}, tags {w['tags']}"
                say(f"\nstop {place}: looking ({len(pans)} pans: {' '.join(f'{p:+.0f}' for p in pans)}; {why}) ...")
                t0 = time.monotonic()
                live.put(path=[], goal=None)             # the last plan: driven, or to be made anew from this look
                live.doing(f"第 {looks} 站：停下來看四周（雲台 {len(pans)} 個角度）", f"最多 {opts.stops} 站")
                att = stand(car, rig)
                obs = rig.capture(root / place, pans)
                if att is not None:
                    obs["imu"] = att
                    (root / place / "obs.json").write_text(json.dumps(obs) + "\n", encoding="utf-8")
                got = place_pose(obs)
                say(f"  captured in {time.monotonic() - t0:.0f} s, battery {obs.get('battery_v')}; tags: {pose_text(obs['start']['joint'])}")
            if got is not None:
                if pose is not None:
                    say(f"  tags put it {math.hypot(got[0] - pose[0], got[1] - pose[1]) * 100:.1f} cm, "
                        f"{math.degrees(wrap(got[2] - pose[2])):+.1f} deg from the dead reckoning")
                pose, dr_moves = (float(got[0]), float(got[1]), float(got[2])), 0
            elif pose is None:
                raise SystemExit("no pose from the tags where it starts")
            elif dr_moves > POSE_FROM_DR_MOVES:
                say("  no tags here and none at the stop before: the pose is not known well enough to go on")
                end = "停下來了：看不到定位標籤"
                break
            else:
                say("  no tags here: the dead-reckoned pose is used")
            if start_pose is None:
                start_pose = pose
                mapper.stood(pose, planner.turn_r + START_EXTRA_M)       # the car was put with this clear
            mapper.stood(pose)
            trail.append(pose)
            live.put(pose=pose, trail=list(trail), path=[], goal=None)
            if looking:
                t0 = time.monotonic()
                live.doing(f"第 {looks} 站：把看到的加進地圖")
                stop = stop_from(run, place, [float(k) for k in obs["pans"]], pose)
                stop["pose"] = pose if got is None else stop["pose"]
                mapper.add(stop)
                say(f"  mapped in {time.monotonic() - t0:.1f} s; lean {math.hypot(*stop['tilt']):.1f} deg"
                    + (" (on the slope: not added)" if stop.get("sloped") else ""))
            if not homing and (looks >= opts.stops or time.monotonic() > t_end):
                say(f"  {'stops' if looks >= opts.stops else 'time'} used up")
                plan = dict(kind="done")
            else:
                plan = planner.plan(mapper, pose, home=start_pose if homing else None)
                banned = []
                while plan["kind"] == "refused" and plan.get("goal") and not homing and len(banned) < 5:
                    say(f"  {plan_text(plan)}: another goal")
                    banned.append(tuple(plan["goal"]))
                    plan = planner.plan(mapper, pose, banned=banned)
            free, occ, unk = mapper.classes()
            share = lambda m: 100.0 * (m & mapper.inside).sum() / mapper.inside.sum()
            say(f"  map: free {share(free):.0f}%, occupied {share(occ):.0f}%, unknown {share(unk):.0f}% of the arena; plan: {plan_text(plan)}")
            live.map(mapper)
            live.put(goal=[float(v) for v in plan["goal"][:2]] if plan.get("goal") is not None else None,
                     path=[[float(v) for v in q[:2]] for q in (plan["path"] if plan.get("path") is not None else [])])
            live.doing("決定下一步", f"空地 {share(free):.0f}%，有東西 {share(occ):.0f}%，還不知道 {share(unk):.0f}%" + ("；正在回起點" if homing else ""))
            events.append(dict(place=place, pose=pose, tags=got is not None, plan={k: v for k, v in plan.items() if k != "path"}))
            img = draw(mapper, plan, trail, f"{run} stop {place}: {plan_text(plan)[:110]}")
            cv2.imwrite(str(root / f"map_{place}.png"), img)
            smap.save_ros_map(mapper.exported(), mapper.grid, root)
            if window:
                try:
                    cv2.imshow(window, img)
                    cv2.waitKey(1)
                except cv2.error as exc:
                    say(f"  no window ({exc.__class__.__name__}): the map is in {root}")
                    window = None
            if not opts.arm:
                say("DRY-RUN: nothing drives. Add --arm to explore.")
                break
            if plan["kind"] == "done":
                if homing or opts.no_home:
                    break
                homing = True
                say("exploring done: back to the start")
                if math.hypot(pose[0] - start_pose[0], pose[1] - start_pose[1]) < 0.03:
                    break
                plan = planner.plan(mapper, pose, home=start_pose)
                say(f"  plan: {plan_text(plan)}")
            if plan["kind"] in ("refused", "no way home"):
                say("  stops here: " + plan_text(plan))
                end = "停下來了：找不到安全的路" + ("回起點" if homing else "去下一站")
                break
            if homing and plan["kind"] == "look":
                car.turn(wrap(start_pose[2] - pose[2]))
                say("back at the start")
                break
            # the move
            if plan["kind"] == "shift":
                if plan["pan"] is not None:
                    rig.point(plan["pan"])
                live.doing(f"平移 {plan['d'] * 100:.0f} cm")
                done, dyaw, why = car.slide(plan["way"], plan["d"], planner.half)
                off = {"forward": 0.0, "left": 90.0, "right": -90.0, "back": 180.0}[plan["way"]]
                a = wrap(pose[2] + dyaw / 2.0 + math.radians(off))
                new = (pose[0] + done * math.cos(a), pose[1] + done * math.sin(a), wrap(pose[2] + dyaw))
                mapper.drove(pose, new, keep_heading=True)
                trail.append(new)
                pose, dr_moves = new, dr_moves + 1
                rig.point(0.0)
                say(f"  slid {plan['way']} {done * 100:.0f} of {plan['d'] * 100:.0f} cm" + (f"; STOPPED: {why}" if why else "")
                    + "; the pose from the tags, then a new plan")
                if why == NO_SONIC:
                    raise SystemExit(why)
                slid = why is None             # stopped by the ultrasonic: something new is there, look again
                mapper.update()
                continue
            live.doing("轉向下一站")
            turned = car.turn(wrap(plan["yaw"] - pose[2]))
            pose = (pose[0], pose[1], wrap(pose[2] + turned))
            if plan["kind"] == "move":
                rig.point(0.0)
                live.doing(f"前進 {plan['d'] * 100:.0f} cm")
                done, dyaw, why = car.slide("forward", plan["d"], planner.half)
                yaw = wrap(pose[2] + dyaw / 2.0)
                met = car.track if why and why.startswith("a slope") else None
                timed = not car.track.sloped          # on a slope the speed is not the floor's: nothing to learn from
                say(f"  drove {done * 100:.0f} of {plan['d'] * 100:.0f} cm" + (f"; STOPPED: {why}" if why else ""))
                if why == NO_SONIC:
                    raise SystemExit(why)
                if met is not None:
                    done = met.x                      # up the slope it was slower than timed
                    back, dyaw2 = car.back_to_floor(done)
                    cells = mapper.drove_tilted(pose, yaw, met, sm.BODY[1])
                    say(f"  the IMU on the slope: {met.text()}; backed {back * 100:.0f} cm to the floor; "
                        f"{cells} cells marked ramp (kept out of the plans for now)")
                    done, dyaw = done - back, dyaw + dyaw2
                new = (pose[0] + done * math.cos(yaw), pose[1] + done * math.sin(yaw), wrap(pose[2] + dyaw))
                mapper.drove(pose, new)
                trail.append(new)
                pose, dr_moves = new, dr_moves + 1
                live.put(pose=pose, trail=list(trail))
                live.doing("停下來定位")
                # where it really is, from the tags, before anything else (the drive is timed: it may have run long)
                start_of_drive = trail[-2]
                arrive = root / f"{place}_arrive"
                arrive.mkdir(exist_ok=True)
                stand(car, rig)
                q = rig.csi(arrive, "arrive")["joint"]
                if q is not None:
                    real = (q["x"], q["y"], q["yaw"])
                    along = (real[0] - start_of_drive[0]) * math.cos(yaw) + (real[1] - start_of_drive[1]) * math.sin(yaw)
                    say(f"  tags: {math.hypot(real[0] - pose[0], real[1] - pose[1]) * 100:.1f} cm from the dead reckoning; "
                        + (car.learn(done, along) if timed else "(a slope on the way: the speed not learned)"))
                    mapper.drove(start_of_drive, real)
                    pose, dr_moves = real, 0
                    trail[-1] = real
                    live.put(pose=pose, trail=list(trail))
                if why is None and plan.get("reaches_goal"):
                    free_, occ_, _u = mapper.classes()
                    circle = np.hypot(mapper.grid.x - pose[0], mapper.grid.y - pose[1]) <= planner.turn_r
                    if (circle & occ_ & mapper.inside).any():
                        say("  something on the map within its turning circle where it really is: no turn to look; the next plan decides")
                    else:
                        turned = car.turn(wrap(plan["then_yaw"] - pose[2]))
                        pose = (pose[0], pose[1], wrap(pose[2] + turned))
            mapper.update()
    except KeyboardInterrupt:
        say("stopped with Ctrl+C")
        end = "已手動停止"
    except SystemExit as exc:
        end = "停下來了：" + in_chinese(str(exc))
        raise
    except Exception as exc:
        end = f"程式出錯停止：{exc}"
        raise
    finally:
        if car is not None:
            car.stop()
        live.put(why=live.state["why"].replace("；正在回起點", ""))
        live.close(end)
        if car is not None:
            car.close()
        rig.close()
        if window:
            cv2.destroyAllWindows()
        if mapper.evidence is not None:
            smap.save_ros_map(mapper.exported(), mapper.grid, root)
            cv2.imwrite(str(root / "map_final.png"), draw(mapper, None, trail, f"{run}: {len(mapper.stops)} stops"))
        (root / "events.json").write_text(json.dumps(dict(events=events, trail=trail), default=float, indent=1))
        say(f"saved in {root} (map.pgm + map.yaml, map_final.png)")
        log.close()
    if opts.arm and end == "建圖完成" and (root / "map.pgm").exists():
        look_for_ramp(root, live)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", action="store_true")
    ap.add_argument("--replay", metavar="LAYOUT", help="offline: the stored stops of route_follow_debug/scene/LAYOUT")
    ap.add_argument("--stops", type=int, default=15)
    ap.add_argument("--step", type=float, default=15.0, help="gimbal pan step, deg")
    ap.add_argument("--minutes", type=float, default=20.0)
    ap.add_argument("--no-home", action="store_true")
    ap.add_argument("--no-window", action="store_true")
    ap.add_argument("--sweep", choices=("full", "needed"), default="needed",
                    help="needed: at each stop after the first only the pans that would still settle something")
    a = ap.parse_args()
    if a.replay:
        replay(a.replay, a.sweep)
    else:
        explore(a)


if __name__ == "__main__":
    main()
