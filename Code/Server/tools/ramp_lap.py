#!/usr/bin/env python3
"""Laps over the ramp: align in front of it, up, over and down, round through the arena back to its front, again.

    python3 tools/ramp_lap.py --build explore-20261207-161218 ../sonic_tilt-20261207-193121   # the map, from stored stops
    python3 tools/ramp_lap.py                # no hardware: the way round on the map, how much room each piece has
    python3 tools/ramp_lap.py --arm --laps 3     # waits for the car to be put in front of the ramp, then drives the laps

Where the ramp is: ramp.json in --map, as tools/ramp_find.py found it (up it must be heading +90 deg, a wall to the right), or
--line and --feet by hand. Everything else is on the map the car made, map.pgm in --map.
The way back to the ramp's front is not remembered: body_plan.py finds it for the car's outline from where the car is, the
first leg is driven, the car measures where it is, and the way is found again.
It stops for good (three beeps) whenever something is not as expected: an echo on the way, a pose far from where the move
should have ended, the IMU, no way on the map. Writes route_follow_debug/ramp_lap-<time>/.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

SERVER = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(SERVER), str(SERVER / "tools")]
import scene_map as smap  # noqa: E402
import stop_map as sm  # noqa: E402
from body_plan import CLEAR_M, MIN_CLEAR_M, PIECE_M, WAY, BodyPlanner, legs_text  # noqa: E402
from explore_map import HEADING_OK_DEG, MIN_BATTERY_V, OVERSHOOT, Car, Mapper, Planner, draw, stand, stop_from, wrap  # noqa: E402
from live_view import Live, in_chinese  # noqa: E402
from ramp_track import AXLE_M  # noqa: E402
from route_common import SONIC_ARM_M, SONIC_PIVOT_M  # noqa: E402
from scene_eval import SCENE, place_pose  # noqa: E402

OUT = SERVER / "route_follow_debug"
UP = math.pi / 2
WAY_ZH = {"forward": "前進", "back": "後退", "left": "向左平移", "right": "向右平移"}
BACK_STEP_M = 0.06         # backing out of a tight place, a step at a time
LOOKED_M, LOOKED_DEG = 0.03, 6.0      # looking round again this near to where it last did says nothing new
ENTRY_GAP_M = 0.0275     # in front of the ramp: the nose this far before its foot (6 cm behind the car to the wall)
ENTRY_SHORT_M = 0.02     # sideways to this much short of the line: align does the rest (3.5 cm from the right wall)
JUMP_M, JUMP_DEG = 0.10, 12.0    # a pose further than this from where the move should have ended is not believed: stop
NEAR_M = 0.008           # a slide this short is left out
MIN_TAGS = 3             # fewer in the front and rear cameras' view: 3-7 cm and 4 deg off in front of the ramp
ECHO_MAX_M = 0.60        # walls farther than this are not measured by their echo (under 50 cm sd 1 cm, at 1 m 2.4 cm)
PAN_OVER_DEG = 10.0      # the gimbal reaches 90 deg: a wall this much past it is still met squarely enough
THERE_M, THERE_DEG = 0.035, 6.0      # at the goal: align takes it from there
KEEP_M = THERE_M          # a kept way still holds while each slide ends this near its leg's end (else: planned again)
REJOIN_M = 0.30          # off a kept way: a short search back onto one of its leg ends this near (else planned anew)
REJOIN_STEP_M = 0.10     # ... its slides' points this far apart (and their ends)
REJOIN_ENDS = 3          # ... trying at most this many of them, the farthest along first
REJOIN_NODES = 20000     # ... each search at most this many nodes (the whole way round takes ~190000, 10-13 s)
LONG_CLEAR_M = 0.015     # ... and were the drive to run long, the body still this far from everything
MAX_LEGS = 25
MAX_UNSURE = 3           # moves with one axis dead reckoned (short ones, beside a wall) before the gimbal's tags are asked
FACE_DEG = 15.0
TURN_ROOM_M, TURN_PART_DEG = 0.065, 75.0      # with less room than this around a turn, at most this much of it at once
MAX_STOPS = 2            # a lap
TURN_LOOK_DEG = 30.0     # after a turn of more the car looks where it is: its centre wandered 3 cm in turns of 130 deg
ECHO_JUMP_M = 0.06       # an echo that puts it further than this from the dead reckoning came off something else: stop
WALL_BAND_M = 0.065
FOOT_OVER_M = 0.07
RAMP_WIDTH_M = 0.25      # only with --line and --feet
FACED_NEARER_M = 0.015   # 2.5 cm: the laps stand 2.7 cm before the ramp


class Trouble(Exception):
    pass


class NoWay(Trouble):
    """No way to that place; nothing is wrong with where the car is."""


def load_map(folder: Path, arena) -> Mapper:
    img = cv2.imread(str(folder / "map.pgm"), cv2.IMREAD_GRAYSCALE)
    m = Mapper(arena)
    if img is None or img.shape != (m.grid.ny, m.grid.nx):
        raise SystemExit(f"no map.pgm of this arena in {folder} (make it with --build)")
    img = img[::-1]
    m.base = np.where(img < 50, 2 * smap.SURE, np.where(img > 240, -2 * smap.SURE, 0.0)).astype(np.float32)
    m.evidence = m.base.copy()
    return m


def read_runs(runs: list[str], arena) -> Mapper:
    """One map from stored runs. Where fewer than three tags were in the front and rear cameras' view (the ramp's front) the
    echoes off the walls help. Each stop keeps its ultrasonic readings (stop["heard"]: pan deg -> m)."""
    from wall_fix import wall_pose
    sm.init()
    m = Mapper(arena)
    for run in runs:
        if (SCENE / run / "trail.json").exists() and not run.startswith("ramp_find"):       # laps driven: the floor the body was on
            trail = [tuple(q) for q in json.loads((SCENE / run / "trail.json").read_text(encoding="utf-8"))]
            moves = [(a, b) for a, b in zip(trail, trail[1:])
                     if math.hypot(a[0] - b[0], a[1] - b[1]) <= 0.5 and abs(math.degrees(wrap(a[2] - b[2]))) <= 10.0]   # no turn, not the ramp
            for a, b in moves:
                m.drove(a, b, keep_heading=True)
            m.update()
            print(f"{run}: {len(moves)} moves driven")
            continue
        for d in sorted(p for p in (SCENE / run).iterdir() if (p / "obs.json").exists() and not p.name.endswith("_arrive")):
            obs = json.loads((d / "obs.json").read_text(encoding="utf-8"))
            got, joint = place_pose(obs), obs["start"]["joint"]
            walls = wall_pose(d, obs, arena) if got is not None and (joint is None or len(joint["tags"]) < 3) else None
            if got is None:
                print(f"{run}/{d.name}: no pose, left out")
                continue
            s = stop_from(run, d.name, sorted(float(k) for k in obs["pans"]), walls["pose"] if walls else got[:3])
            s["heard"] = sonic_of(obs)
            m.stood(s["pose"])
            m.add(s)
            print(f"{run}/{d.name}: ({s['pose'][0] * 100:.0f},{s['pose'][1] * 100:.0f}) cm", flush=True)
    return m


def sonic_of(obs: dict) -> dict[float, float]:
    return {float(k): float(np.median(v["sonic_cm"])) / 100.0 for k, v in obs["pans"].items() if len(v["sonic_cm"]) >= 2}


def save_map(m: Mapper, folder: Path, title: str, trail=()) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    smap.save_ros_map(m.exported(), m.grid, folder)
    cv2.imwrite(str(folder / "map.png"), draw(m, None, list(trail), title[:110]))


def clean_classes(mapper: Mapper) -> tuple[np.ndarray, np.ndarray]:
    """(free, occupied) as map.pgm has them: occupied specks under smap.SPECK cells are noise, unknown."""
    free, occ, _ = mapper.classes()
    occ = occ & mapper.inside
    _n, lab, st, _ = cv2.connectedComponentsWithStats(occ.astype(np.uint8), connectivity=8)
    return free, occ & (st[lab, cv2.CC_STAT_AREA] >= smap.SPECK)


def body_planner(mapper: Mapper, ramp: dict | None = None, faced: np.ndarray | None = None) -> BodyPlanner:
    """The map as the body meets it. What it has within WALL_BAND_M of the arena's edge is the wall (drawn up to 6 cm thick);
    the wall itself is where the arena ends. `ramp` (ramp.json): the body may be over the FOOT_OVER_M at each end (it is, driving
    on and off: 2 cm high there), no wheel may, but for driving it. `faced`: cells of an edge the car goes to stand before: it may
    come FACED_NEARER_M nearer to those than to anything else."""
    g = mapper.grid
    free, occ = clean_classes(mapper)
    band = (g.x < WALL_BAND_M) | (g.x > mapper.arena[0] - WALL_BAND_M) | (g.y < WALL_BAND_M) | (g.y > mapper.arena[1] - WALL_BAND_M)
    none = np.zeros_like(occ)
    on_ramp = ends = none
    stands = occ & ~band
    if ramp is not None:
        line, half, feet = ramp["line"], ramp["width"] / 2.0, ramp["feet"]
        on_ramp = (np.abs(g.x - line) <= half) & (g.y >= feet[0]) & (g.y <= feet[1])
        thin = on_ramp & ((g.y <= feet[0] + FOOT_OVER_M) | (g.y >= feet[1] - FOOT_OVER_M))
        around = (np.abs(g.x - line) <= half + 0.03) & (g.y >= feet[0] - 0.04) & (g.y <= feet[1] + 0.04)     # as drawn on the map
        ends = around & ((g.y <= feet[0] + FOOT_OVER_M) | (g.y >= feet[1] - FOOT_OVER_M))
        # the body's room is kept from the ramp's sides and from where it is higher, but not from the thin ends it is over
        high = on_ramp & (g.y > feet[0] + FOOT_OVER_M + CLEAR_M) & (g.y < feet[1] - FOOT_OVER_M - CLEAR_M)
        stands = (stands & ~on_ramp & ~around) | high
        on_ramp_high = on_ramp & ~thin
    else:
        on_ramp_high = none
    stands = stands | ~mapper.inside
    closed = cv2.morphologyEx(free.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
    passable = (closed | band | ends) & mapper.inside & ~stands & ~on_ramp_high
    out = BodyPlanner(g, sm.BODY, stands, passable, on_ramp)
    if faced is not None:
        rest = BodyPlanner(g, sm.BODY, stands & ~faced, passable, on_ramp).room
        out.room = np.minimum(rest, out.room + np.float32(FACED_NEARER_M))
        out.room[stands] = 0.0
    out.tall |= on_ramp               # an echo may come off its side: no wall is measured across it
    return out


def load_ramp(folder: Path) -> dict:
    """ramp.json as tools/ramp_find.py wrote it, in m: line, width, feet (the far one None until the car has been over)."""
    path = folder / "ramp.json"
    if not path.exists():
        raise SystemExit(f"no ramp.json in {folder}: let the car find the ramp (tools/ramp_find.py), or give --line and --feet")
    return json.loads(path.read_text(encoding="utf-8"))


class Lap:
    def __init__(self, rig, car, mapper, body: BodyPlanner | None, root: Path, ramp: dict | None, say, live=None):
        self.live = live                                 # live_view.Live, or None
        self.rig, self.car, self.mapper, self.body = rig, car, mapper, body
        self.root, self.ramp, self.say = root, ramp, say
        self.arena = mapper.arena
        self.half = (sm.BODY[0] / 2.0, sm.BODY[1] / 2.0)
        self.n = 0
        self.pose = None
        self.trail: list = []
        self.unsure = self.stops = 0
        self.fcam = sm.CAMS["front"][0]
        self.view = Planner(mapper.grid, sm.BODY)        # which pans are worth taking
        self.swept = None                                # where it last looked round
        self.moves: list = []                            # slides (way, m) since the last turn: the way back out
        self.faced = None                                # cells of the edge it goes to stand before
        if body is None:
            self.rebuild()

    def rebuild(self) -> None:
        self.body = body_planner(self.mapper, self.ramp if self.ramp is not None and self.ramp["feet"][1] is not None else None, self.faced)
        if self.live is not None:
            self.live.map(self.mapper, clean_classes(self.mapper)[1])
            if self.ramp is not None and self.ramp["feet"][1] is not None:
                r = self.ramp
                self.live.put(ramp=[r["line"] - r["width"] / 2.0, r["feet"][0], r["line"] + r["width"] / 2.0, r["feet"][1]])

    def at(self, text: str) -> None:
        p = self.pose
        self.trail.append(p)
        self.say(f"  {text}: ({p[0] * 100:.1f},{p[1] * 100:.1f}) cm heading {math.degrees(p[2]):+.1f}")
        self.show()

    def stands_at(self, x: float, y: float, yaw: float) -> None:
        """Before the ramp, while it aligns itself: on the map from the first look on."""
        self.pose = (float(x), float(y), float(wrap(yaw)))
        self.trail.append(self.pose)
        self.show()

    def show(self, **more) -> None:
        if self.live is not None:
            self.live.put(pose=self.pose, trail=list(self.trail), **more)

    def doing(self, text: str, why: str | None = None) -> None:
        """For the window, in the user's language."""
        if self.live is not None:
            self.live.doing(text, why)

    def far(self, q) -> bool:
        return math.hypot(q[0] - self.pose[0], q[1] - self.pose[1]) > JUMP_M or abs(math.degrees(wrap(q[2] - self.pose[2]))) > JUMP_DEG

    def take(self, got, what: str, by: str) -> None:
        d = math.hypot(got[0] - self.pose[0], got[1] - self.pose[1])
        self.pose = (float(got[0]), float(got[1]), float(got[2]))
        self.at(f"{what} ({by}, {d * 100:.1f} cm from the dead reckoning)")

    def look(self, what: str, far_gate: float | None = None) -> None:
        """The pose from all the tags, the gimbal's too. far_gate: as wall_fix.wall_pose has it, where nothing but a low thing is
        before a far wall."""
        from wall_fix import wall_pose
        self.doing("停下來定位：雲台轉 5 個角度找牆上的標籤")
        att = stand(self.car, self.rig)
        self.n += 1
        folder = self.root / f"{self.n:03d}"
        obs = self.rig.capture(folder, [-90.0, -45.0, 0.0, 45.0, 90.0])
        obs["imu"] = att
        walls = wall_pose(folder, obs, self.arena, *([] if far_gate is None else [far_gate]))       # x, y from the walls' echoes where there are any, the rest the tags'
        got = walls["pose"] if walls else place_pose(obs)
        self.rig.point(0.0)
        if got is None:
            if self.retreat():                           # the way it came, where it did see some
                self.look(what + ", back where it came from")
                raise NoWay(f"{what}: no tags to be seen there")
            raise Trouble(f"{what}: no tags in view")
        if self.far(got):
            raise Trouble(f"{what}: the tags put it at ({got[0] * 100:.0f},{got[1] * 100:.0f}) {math.degrees(got[2]):+.0f} deg, the move "
                          f"should have ended at ({self.pose[0] * 100:.0f},{self.pose[1] * 100:.0f}) {math.degrees(self.pose[2]):+.0f}")
        self.take(got, what, "tags, the gimbal's too")

    def sweep(self, what: str) -> None:
        """Look round from here (the pans that would still settle something), add it to the map; the pose from the same look."""
        from wall_fix import wall_pose
        att = stand(self.car, self.rig)
        pans, _why = self.view.choose_pans(self.mapper, self.pose, self.rig.pans)
        self.doing(f"停下來環顧四周，更新地圖（雲台 {len(pans)} 個角度）")
        self.n += 1
        folder = self.root / f"{self.n:03d}"
        obs = self.rig.capture(folder, pans)
        obs["imu"] = att
        (folder / "obs.json").write_text(json.dumps(obs) + "\n", encoding="utf-8")
        self.rig.point(0.0)
        joint = obs["start"]["joint"]
        walls = wall_pose(folder, obs, self.arena) if joint is None or len(joint["tags"]) < MIN_TAGS else None
        got = walls["pose"] if walls else place_pose(obs)
        if got is None:
            raise Trouble(f"{what}: no tags in view")
        if self.far(got):
            raise Trouble(f"{what}: the tags put it at ({got[0] * 100:.0f},{got[1] * 100:.0f}) {math.degrees(got[2]):+.0f} deg, not where it should be")
        self.take(got, what, f"{len(pans)} pans")
        s = stop_from(os.path.relpath(self.root, SCENE), folder.name, sorted(float(k) for k in obs["pans"]), self.pose)
        s["heard"] = sonic_of(obs)
        self.mapper.stood(self.pose)
        self.mapper.add(s)
        self.swept = self.pose
        self.rebuild()

    def slide(self, way: str, d: float, go_on: bool = False) -> None:
        """d m, the heading kept; self.pose by dead reckoning. Stopped early it is trouble; with go_on, stopped by the
        ultrasonic it is not, MAX_STOPS times: where it is then and the way from there are found again."""
        if d < NEAR_M:
            return
        pan = {"forward": 0.0, "left": 90.0, "right": -90.0}.get(way)
        if pan is not None and self.rig.pan_deg != pan:
            self.rig.point(pan)
            time.sleep(1.0)                  # the ultrasonic's median still holds the last direction
        self.doing(f"{WAY_ZH[way]} {d * 100:.0f} cm")
        done, dyaw, why = self.car.slide(way, d, self.half)
        self.moves.append((way, done))
        a = self.pose[2] + dyaw / 2.0 + math.radians({"forward": 0.0, "left": 90.0, "right": -90.0, "back": 180.0}[way])
        self.pose = (self.pose[0] + done * math.cos(a), self.pose[1] + done * math.sin(a), wrap(self.pose[2] + dyaw))
        self.say(f"  slid {way} {done * 100:.1f} of {d * 100:.1f} cm, heading {math.degrees(dyaw):+.1f}" + (f"; STOPPED: {why}" if why else ""))
        if why:
            self.stops += 1
            if not go_on or not why.startswith("ultrasonic") or self.stops > MAX_STOPS:
                raise Trouble(f"slide {way}: {why}")

    def wall_in_view(self, wall: str) -> float | None:
        """The pan (deg) that turns the ultrasonic square on this wall, if it can and the map has nothing before the wall."""
        normal = {"right": 0.0, "top": 90.0, "left": 180.0, "bottom": -90.0}[wall]
        x, y, yaw = self.pose
        pan = math.degrees(wrap(math.radians(normal) - yaw))
        if abs(pan) > 90.0 + PAN_OVER_DEG:
            return None
        pan = max(-90.0, min(90.0, pan))
        a = yaw + math.radians(pan)
        sx, sy = x + SONIC_PIVOT_M * math.cos(yaw) + SONIC_ARM_M * math.cos(a), y + SONIC_PIVOT_M * math.sin(yaw) + SONIC_ARM_M * math.sin(a)
        far = {"right": self.arena[0] - sx, "top": self.arena[1] - sy, "left": sx, "bottom": sy}[wall]
        if far > ECHO_MAX_M:
            return None
        for off in (-12.0, -6.0, 0.0, 6.0, 12.0):
            for d in np.arange(0.02, far - WALL_BAND_M, 0.01):
                i, j = (int(round(float(v))) for v in self.mapper.grid.ij([sx + d * math.cos(a + math.radians(off))], [sy + d * math.sin(a + math.radians(off))])[0])
                if self.body.tall[j, i]:
                    return None
        return pan

    def echoes(self, what: str) -> set:
        """x and y from the echoes off the walls near it that nothing hides; returns the axes it has."""
        from scene_capture import SONIC_FRESH_S
        from wall_fix import wall_echoes
        pans, axes = {}, {}
        for wall, axis in (("top", 1), ("right", 0), ("bottom", 1), ("left", 0)):
            pan = self.wall_in_view(wall) if axis not in axes else None
            if pan is None:
                continue
            axes[axis] = wall
            if self.rig.pan_deg is None or abs(self.rig.pan_deg - pan) > 0.5:
                self.rig.point(pan)
            time.sleep(SONIC_FRESH_S)
            pans[f"{pan:+.1f}"] = dict(sonic_cm=self.rig.sonic())
        new, done = list(self.pose), []
        for wall, axis, c, _d in wall_echoes(dict(pans=pans), (0.0, 0.0, self.pose[2]), self.arena):
            if axes.get(axis) == wall:
                if abs(c - self.pose[axis]) > ECHO_JUMP_M:
                    raise Trouble(f"{what}: the {wall} wall's echo puts it at {'xy'[axis]} = {c * 100:.1f}, the dead reckoning at {self.pose[axis] * 100:.1f} cm")
                new[axis] = c
                done.append(wall)
        self.pose = tuple(new)
        self.at(f"{what} (echoes: {', '.join(done) or 'none'})")
        return {a for a, w in axes.items() if w in done}

    def where(self, what: str) -> None:
        """Where it is after a move: from the front and rear cameras' tags where they see enough of them; else from the walls'
        echoes; what neither gives, from the gimbal's tags."""
        self.doing("停下來定位：前後相機找標籤")
        att = stand(self.car, self.rig)
        self.n += 1
        folder = self.root / f"{self.n:03d}"
        folder.mkdir()
        self.rig.frames = {}
        obs = dict(start=self.rig.csi(folder, "start"), pans={}, imu=att)
        joint = obs["start"]["joint"]
        if joint is not None and len(joint["tags"]) >= MIN_TAGS:
            got = place_pose(obs)
            if got is not None and not self.far(got):
                self.take(got, what, f"{len(joint['tags'])} front+rear tags")
                self.unsure = 0
                return
        axes = self.echoes(what)
        if 1 not in axes and 0 in axes and self.ramp_foot():
            axes.add(1)
        if axes == {0, 1}:
            self.unsure = 0
            return
        if axes and self.unsure < MAX_UNSURE:
            self.unsure += 1                  # one axis measured, the other dead reckoned, for a few moves
            return
        self.look(what)
        self.unsure = 0

    def ramp_foot(self) -> bool:
        """y from the ramp's foot, where the car faces it and the front camera sees it (x from the right wall's echo)."""
        from ahead import edge_behind
        from scene_capture import csi_fresh, steady_pair
        if self.ramp is None or abs(math.degrees(wrap(self.pose[2] - UP))) > FACE_DEG or self.pose[1] > self.ramp["feet"][0]:
            return False
        line, half, foot_y = self.ramp["line"], self.ramp["width"] / 2.0, self.ramp["feet"][0]
        img = steady_pair(lambda after: csi_fresh(self.rig.grabbers["front"], after))[0]
        y = edge_behind(self.fcam, img, self.pose, line - half + 0.01, line + half - 0.025, foot_y)
        if y is None:
            return False
        if abs(y - self.pose[1]) > ECHO_JUMP_M:
            raise Trouble(f"the ramp's foot puts it at y = {y * 100:.1f}, the dead reckoning at {self.pose[1] * 100:.1f} cm")
        self.pose = (self.pose[0], y, self.pose[2])
        self.at(f"the ramp's foot {(foot_y - y - self.half[0]) * 100:.1f} cm before the nose")
        return True

    def before_foot(self) -> None:
        """In front of the ramp: the nose right before its foot, by the front camera."""
        backed = 0
        for _ in range(5):
            if not self.ramp_foot():
                if backed == 2 or self.pose[1] < self.entry_y() - 0.02:
                    raise Trouble("in front of the ramp: the front camera does not see its foot")
                self.say("  the ramp's foot is not in the front camera's picture (under it?): back 2 cm")
                self.slide("back", 0.02)
                backed += 1
                continue
            d = self.entry_y() - self.pose[1]
            if abs(d) <= 0.02:
                return
            self.slide("forward" if d > 0 else "back", abs(d))
        raise Trouble("in front of the ramp: not brought to its foot")

    def go_to(self, goal, there_m: float = THERE_M, there_deg: float = THERE_DEG, way=None) -> None:
        """The way from where it is, its first leg driven, where it is now, the way again (body_plan.py). Where the car
        ended near enough the way (KEEP_M) and nothing stopped it, the rest of that way is kept (BodyPlanner.follow:
        each leg again from where it really stands, checked on the map) instead of searching anew; off it, a short
        search back onto it (rejoin) before that. way: a way found before ([(kind, pose after it)], as kept), tried
        first. self.first_way: the first way it went by (to be given again next time)."""
        looked = False
        kept = (way, self.body, self.stops) if way else None   # (the way's legs as [(kind, pose after it)], planner, stops then)
        self.first_way = None
        for _ in range(MAX_LEGS):
            if math.hypot(goal[0] - self.pose[0], goal[1] - self.pose[1]) <= there_m and abs(math.degrees(wrap(goal[2] - self.pose[2]))) <= there_deg:
                return
            t0 = time.monotonic()
            p = None
            if kept is not None and kept[1] is self.body and kept[2] == self.stops:
                p = self.body.follow(self.pose, kept[0], KEEP_M, NEAR_M, math.radians(HEADING_OK_DEG))
                if p is not None and not p["legs"]:
                    p = None                             # its way done, yet not there: find it again
                if p is not None:
                    self.say(f"  the rest of the plan: {legs_text(p)} [{time.monotonic() - t0:.1f} s]")
                else:
                    p = self.rejoin(kept[0], t0)
                    if p is None:
                        self.say("  off the plan here: planned again")
            kept = None
            if p is None:
                p, swept = self.find_way(goal, t0, looked)
                looked = looked or swept
                if p is None:                             # it looked round or backed out: the way again from there
                    continue
                if not p["legs"]:
                    return
            kept = (p.get("kept") or [(k, q) for (k, _a), q in zip(p["legs"], p["poses"])], self.body, self.stops)
            if self.first_way is None:
                self.first_way = list(kept[0])
            self.show(path=[list(q) for q in p["poses"]])
            kind, amount = p["legs"][0]
            if kind.startswith("turn"):
                small = abs(math.degrees(amount)) < HEADING_OK_DEG          # Car.turn leaves those out
                part = p["rooms"][0] < TURN_ROOM_M and abs(math.degrees(amount)) > TURN_PART_DEG
                if part:                              # in a tight place the centre's wandering matters: a part, look, the rest
                    amount = math.copysign(math.radians(TURN_PART_DEG), amount)
                if not small:
                    self.turn(amount)
                if len(p["legs"]) == 1 and small:
                    return
                if not small and (abs(math.degrees(amount)) >= TURN_LOOK_DEG or len(p["legs"]) == 1):
                    self.where("turned")
                    continue
                if len(p["legs"]) == 1:
                    return
                kind, amount = p["legs"][1]          # never another turn: body_plan makes one of them
            d = min(amount, PIECE_M[kind])
            a = self.pose
            self.slide(kind, self.long_ok(kind, d), go_on=True)
            d = math.hypot(self.pose[0] - a[0], self.pose[1] - a[1])
            unsure = self.unsure
            self.where("arrived")
            if kind == "forward" and unsure == self.unsure == 0:
                along = (self.pose[0] - a[0]) * math.cos(a[2]) + (self.pose[1] - a[1]) * math.sin(a[2])
                text = self.car.learn(d, along)
                if text:
                    self.say("  " + text)
        raise Trouble(f"not there after {MAX_LEGS} legs")

    def rejoin(self, kept: list, t0: float) -> dict | None:
        """Off a kept way (a slide ended beside its leg, a turn left it off): a short search (REJOIN_NODES) from where it
        stands to a point of the way within REJOIN_M (on its slides, every REJOIN_STEP_M and their ends, heading as the
        slide; the farthest along first, REJOIN_ENDS of them), and the rest of the way from there (follow). As plan()
        gives a way, with "kept"; None if none holds. 12/14: off the way behind the ramp, the whole way round was
        searched again, 11-16 s each time."""
        points = []                                      # (leg index, how far along it, pose)
        for i, (kind, q) in enumerate(kept):
            if kind.startswith("turn"):
                continue
            if i > 0:
                a = kept[i - 1][1]
            else:                                        # its start not kept: where the car stands, onto its line
                w = q[2] + math.radians(WAY[kind])
                along = (q[0] - self.pose[0]) * math.cos(w) + (q[1] - self.pose[1]) * math.sin(w)
                a = (q[0] - along * math.cos(w), q[1] - along * math.sin(w), q[2]) if along > 0 else q
            n = max(int(math.hypot(q[0] - a[0], q[1] - a[1]) / REJOIN_STEP_M), 0)
            for j in range(1, n + 1):
                f = j / n if j < n else 1.0
                pt = (a[0] + f * (q[0] - a[0]), a[1] + f * (q[1] - a[1]), q[2])
                if math.hypot(pt[0] - self.pose[0], pt[1] - self.pose[1]) <= REJOIN_M:
                    points.append((i, f, pt))
            if n == 0 and math.hypot(q[0] - self.pose[0], q[1] - self.pose[1]) <= REJOIN_M:
                points.append((i, 1.0, q))
        for i, f, q in sorted(points, key=lambda e: (e[0], e[1]), reverse=True)[:REJOIN_ENDS]:
            p = self.body.plan(self.pose, q, REJOIN_NODES)
            if p is None or not p["legs"]:
                continue
            rest = kept[i + 1:] if f >= 1.0 else kept[i:]     # part way along a slide: the rest of that slide too
            more = self.body.follow(p["poses"][-1], rest, KEEP_M, NEAR_M, math.radians(HEADING_OK_DEG)) if rest else \
                dict(legs=[], poses=[], rooms=[], seconds=0.0, kept=[])
            if more is None:
                continue
            out = dict(legs=p["legs"] + more["legs"], poses=p["poses"] + more["poses"], rooms=p["rooms"] + more["rooms"],
                       seconds=p["seconds"] + more["seconds"], nodes=p["nodes"],
                       kept=[(k, pq) for (k, _a), pq in zip(p["legs"], p["poses"])] + more["kept"])
            self.say(f"  back onto the plan, its leg {i + 1} of {len(kept)} ({f * 100:.0f}% along): {legs_text(out)} "
                     f"[{time.monotonic() - t0:.1f} s, {p['nodes']} nodes]")
            return out
        return None

    def find_way(self, goal, t0: float, looked: bool) -> tuple[dict | None, bool]:
        """(the way searched from where it stands (body_plan.py), did it look round). No way where it first backed out or
        looked round (then the caller asks again); Trouble / NoWay where there is none."""
        self.doing("計算路線")
        self.show(goal=list(goal), path=[])
        p = self.body.plan(self.pose, goal)
        if p is None and self.back_out():
            return None, False
        if p is None and not looked and not self.looked_here():
            self.say(f"  no way on the map yet [{time.monotonic() - t0:.1f} s]: looks round from here")
            self.sweep("looked round")
            return None, True
        if p is None and self.body.at(*self.pose) < MIN_CLEAR_M:
            raise Trouble(f"stuck: {self.body.at(*self.pose) * 100:.1f} cm of room where it stands, and no way back out")
        if p is None:
            raise NoWay(f"no way from ({self.pose[0] * 100:.1f},{self.pose[1] * 100:.1f}) {math.degrees(self.pose[2]):+.0f} deg on the map "
                        f"(room where it stands {self.body.at(*self.pose) * 100:.1f} cm)")
        if p["legs"]:
            self.say(f"  plan: {legs_text(p)} [{time.monotonic() - t0:.1f} s, {p['nodes']} nodes]")
        return p, False

    def looked_here(self) -> bool:
        return self.swept is not None and math.hypot(self.pose[0] - self.swept[0], self.pose[1] - self.swept[1]) <= LOOKED_M \
            and abs(math.degrees(wrap(self.pose[2] - self.swept[2]))) <= LOOKED_DEG

    def undo(self) -> bool:
        """The last slide back again, BACK_STEP_M of it at most."""
        back = {"forward": "back", "back": "forward", "left": "right", "right": "left"}
        while self.moves:
            way, d = self.moves.pop()
            if d < NEAR_M:
                continue
            if d > BACK_STEP_M + NEAR_M:                 # no farther than it has to
                self.moves.append((way, d - BACK_STEP_M))
                d = BACK_STEP_M
            self.say(f"  {back[way]} {d * 100:.1f} cm, the way it came")
            self.slide(back[way], d, go_on=True)
            self.moves.pop()
            return True
        return False

    def retreat(self) -> bool:
        self.doing("這裡看不到標籤，沿原路退回去")
        return self.undo()

    def back_out(self) -> bool:
        """Too near something to plan from here: back the way it came since its last turn, until there is CLEAR_M again (that floor
        it has just driven on). True if it moved."""
        moved = False
        self.body.allow_here(self.pose)
        while self.body.at(*self.pose) < CLEAR_M:
            room = self.body.at(*self.pose)
            if not self.undo():
                break
            self.say(f"  (it had {room * 100:.1f} cm of room there)")
            self.body.allow_here(self.pose)
            moved = True
        if moved:
            self.where("backed out")
        return moved

    def long_ok(self, kind: str, d: float) -> float:
        """d, or less where the drive running long (explore_map OVERSHOOT) would bring the body too near something: then it
        goes most of the way, looks, and goes the rest."""
        a = self.pose[2] + math.radians(WAY[kind])
        while d > 0.05:
            e = d * (1.0 + OVERSHOOT[0]) + OVERSHOOT[1]
            if self.body.at(self.pose[0] + e * math.cos(a), self.pose[1] + e * math.sin(a), self.pose[2]) >= LONG_CLEAR_M:
                break
            d -= 0.02
        return d

    def turn(self, angle: float) -> None:
        self.doing(f"原地{'左' if angle > 0 else '右'}轉 {abs(math.degrees(angle)):.0f} 度")
        turned = self.car.turn(angle)
        self.moves.clear()
        self.pose = (*self.pose[:2], wrap(self.pose[2] + turned))
        self.say(f"  turned {math.degrees(turned):+.1f} of {math.degrees(angle):+.1f} deg")
        if abs(math.degrees(angle)) >= 3.0 and abs(math.degrees(turned - angle)) > 10.0:
            raise Trouble("the turn did not end where it should")
        time.sleep(0.8)                              # the ultrasonic's median: ahead as it now stands

    def laps(self, count: int, beep) -> None:
        from safe_surround_cruise import read_battery_voltage
        for k in range(1, count + 1):
            v = read_battery_voltage()
            self.say(f"\nlap {k} of {count}, battery {v} V")
            if v is None or v < MIN_BATTERY_V:
                raise Trouble("the battery is low")
            t0 = time.monotonic()
            self.doing(f"第 {k} 圈開始", f"繞坡道第 {k} 圈，共 {count} 圈")
            self.run()
            self.say(f"lap {k} done in {time.monotonic() - t0:.0f} s")
            beep(1)
        self.say("all laps done")

    def entry_y(self) -> float:
        return self.ramp["feet"][0] - ENTRY_GAP_M - self.half[0]

    def exit_y(self) -> float:
        """Over the ramp, level again: from the echo off the wall ahead (pan 0, standing)."""
        from scene_capture import SONIC_FRESH_S
        time.sleep(SONIC_FRESH_S)
        got = self.rig.sonic()
        if len(got) < 2:
            raise Trouble("over the ramp: no echo off the wall ahead")
        y = self.arena[1] - float(np.median(got)) / 100.0 - SONIC_PIVOT_M - SONIC_ARM_M
        if self.ramp["feet"][1] is not None and abs(y - self.ramp["feet"][1] - AXLE_M) > 0.08:
            raise Trouble(f"over the ramp: the echo ahead puts it at y = {y * 100:.0f} cm")
        return y

    def run(self) -> None:
        from ramp_test import align, drive
        if abs(self.ramp.get("heading_deg", 90.0) - 90.0) > 5.0:
            raise Trouble(f"the ramp goes up heading {self.ramp['heading_deg']:+.0f} deg: the laps are only written for +90 so far")
        folder = self.root / f"{self.n:03d}_ramp"
        folder.mkdir()
        self.doing("看四周找出自己的位置，對準坡道中心線")
        self.show(goal=None, path=[])
        self.moves.clear()
        rest = align(self.rig, self.car, folder, self.ramp["line"], True, self.say, self.stands_at)
        if rest is None:
            raise Trouble("not aligned")
        self.rig.point(0.0)
        time.sleep(1.0)
        samples: list = []
        self.doing("開過坡道")
        self.show(path=[[self.ramp["line"], (self.ramp["feet"][1] or self.arena[1] - 2 * self.half[0]) + AXLE_M]])
        ran, why, turned, track = drive(self.rig, self.car, 1.30, -rest, samples, over=True)
        (folder / "imu.json").write_text(json.dumps(samples) + "\n", encoding="utf-8")
        self.say(f"  ramp: {ran:.1f} s, {why}; {track.text()}")
        if not (track.went_up and track.went_down) or why is None or not (why.startswith("over") or why.startswith("ultrasonic")):
            raise Trouble("it is not over the ramp")
        # about where the drive ends: the echo that stopped it, the gyro; the walls' echoes or the tags then say where
        self.pose = (self.ramp["line"], self.exit_y(), UP + rest + math.radians(turned))
        self.unsure = self.stops = 0
        first = self.ramp["feet"][1] is None
        if first:                                    # the first time over: its rear wheels stand where the ramp ends
            self.ramp["feet"][1] = self.pose[1] - AXLE_M
            self.rebuild()
        self.where("over the ramp")
        if first:
            self.ramp["feet"][1] = self.pose[1] - AXLE_M
            self.say(f"  the ramp's far foot: y = {self.ramp['feet'][1] * 100:.1f} cm")
            self.rebuild()
        self.go_to((self.ramp["line"] - ENTRY_SHORT_M, self.entry_y(), UP))
        self.rig.point(0.0)
        self.before_foot()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", nargs="+", metavar="RUN", help="make the map from these runs (route_follow_debug/scene/RUN) and stop")
    ap.add_argument("--map", type=Path, default=OUT / "lap_map")
    ap.add_argument("--line", type=float, help="the ramp's centre line, x in cm, by hand (else ramp.json in --map)")
    ap.add_argument("--feet", type=float, nargs=2, default=[36.5, 111.0], metavar=("FRONT", "BACK"), help="... its two feet, y in cm")
    ap.add_argument("--arm", action="store_true", help="really drive")
    ap.add_argument("--laps", type=int, default=3)
    ap.add_argument("--now", action="store_true", help="the car already stands in front of the ramp")
    opts = ap.parse_args()
    arena = tuple(float(v) for v in json.loads((SERVER / "arena_map.json").read_text(encoding="utf-8"))["arena_size_m"])
    if opts.build:
        save_map(read_runs(opts.build, arena), opts.map, " + ".join(opts.build))
        (opts.map / "from.txt").write_text("\n".join(opts.build) + "\n", encoding="utf-8")
        print(f"-> {opts.map}")
        return
    sm.init()
    mapper = load_map(opts.map, arena)
    ramp = load_ramp(opts.map) if opts.line is None else dict(line=opts.line / 100.0, width=RAMP_WIDTH_M, feet=[v / 100.0 for v in opts.feet])
    if not opts.arm:
        t0 = time.monotonic()
        if ramp["feet"][1] is None:
            raise SystemExit("the ramp's far foot is not known before the car has been over it")
        body = body_planner(mapper, ramp)
        a = (ramp["line"], ramp["feet"][1] + AXLE_M, UP)
        p = body.plan(a, (ramp["line"] - ENTRY_SHORT_M, ramp["feet"][0] - ENTRY_GAP_M - sm.BODY[0] / 2.0, UP))
        if p is None:
            raise SystemExit(f"no way round on the map (room behind the ramp {body.at(*a) * 100:.1f} cm)")
        print(f"from behind the ramp to its front: {legs_text(p)}; room per leg " + ", ".join(f"{q * 100:.1f}" for q in p["rooms"])
              + f" cm; {p['nodes']} nodes, {time.monotonic() - t0:.1f} s")
        cv2.imwrite(str(opts.map / "way_round.png"), draw(mapper, None, [a, *p["poses"]], "the way round, if every move were exact"))
        print(f"-> {opts.map / 'way_round.png'}")
        return

    from buzzer import Buzzer
    from scene_capture import Rig
    from sonic_tilt_test import wait_placed
    root = OUT / ("ramp_lap-" + time.strftime("%Y%m%d-%H%M%S"))
    root.mkdir(parents=True)
    log = open(root / "console.log", "w", encoding="utf-8", buffering=1)

    def say(line_: str) -> None:
        print(line_, flush=True)
        log.write(line_ + "\n")

    buzzer = Buzzer()

    def beep(times: int) -> None:
        for _ in range(times):
            buzzer.set_state(True)
            time.sleep(0.1)
            buzzer.set_state(False)
            time.sleep(0.15)

    say("command: " + " ".join(sys.argv))
    rig = car = lap = None
    live, end = Live(root), "跑完了"
    live.doing("開啟相機、IMU、超音波")
    try:
        live.map(mapper, clean_classes(mapper)[1])
        rig = live.rig = Rig(15.0)
        car = live.car = Car(rig, True)
        if not opts.now:
            say("put the car in front of the ramp ...")
            live.doing("請把車放在坡道前面，放好不動就會自己開始")
            wait_placed(car.imu, 6.0, say)
        beep(1)
        bias, std = car.gyro.calibrate(2.0)
        say(f"gyro z bias {bias:+.3f} deg/s (noise {std:.3f})")
        if std > 0.3:
            raise Trouble("the car was not still")
        lap = Lap(rig, car, mapper, None, root, ramp, say, live)
        lap.laps(opts.laps, beep)
        beep(2)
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
        if lap is not None and lap.trail:
            cv2.imwrite(str(root / "trail.png"), draw(mapper, None, lap.trail, f"{root.name}: where it was"))
            (root / "trail.json").write_text(json.dumps(lap.trail) + "\n", encoding="utf-8")
        if car is not None:
            car.close()
        if rig is not None:
            rig.close()
        say(f"saved in {root}")


if __name__ == "__main__":
    main()
