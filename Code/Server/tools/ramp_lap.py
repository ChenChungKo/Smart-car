#!/usr/bin/env python3
"""Laps over the ramp: align in front of it, up, over and down, round through the arena back to its front, again.

    python3 tools/ramp_lap.py --build explore-20261207-161218 ../sonic_tilt-20261207-193121   # the map, from stored stops
    python3 tools/ramp_lap.py                # no hardware: the way round on the map, how much room each piece has
    python3 tools/ramp_lap.py --arm --laps 3     # waits for the car to be put in front of the ramp, then drives the laps

The ramp's line (x = --line cm, up it is heading +90 deg) is given by hand as for ramp_test.py --align. Everything else is on
the map the car made (explore_map.py), read from map.pgm in --map.
The way back to the ramp's front is not remembered: body_plan.py finds it for the car's outline from where the car is, the
first leg is driven, the car measures where it is, and the way is found again.
It stops for good (three beeps) whenever something is not as expected: an echo on the way, a pose far from where the move
should have ended, the IMU, no way on the map. Writes route_follow_debug/ramp_lap-<time>/.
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

SERVER = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(SERVER), str(SERVER / "tools")]
import scene_map as smap  # noqa: E402
import stop_map as sm  # noqa: E402
from body_plan import CLEAR_M, PIECE_M, WAY, BodyPlanner, legs_text  # noqa: E402
from explore_map import HEADING_OK_DEG, MIN_BATTERY_V, OVERSHOOT, Car, Mapper, draw, stand, stop_from, wrap  # noqa: E402
from route_common import SONIC_ARM_M, SONIC_PIVOT_M  # noqa: E402
from scene_eval import SCENE, place_pose  # noqa: E402

OUT = SERVER / "route_follow_debug"
UP = math.pi / 2
ENTRY_Y = 0.20           # the centre in front of the ramp: the nose 2-3 cm before its foot, 6 cm behind the car to the wall
EXIT_Y = 1.19            # ... about where the drive over it ends
ENTRY_SHORT_M = 0.02     # sideways to this much short of the line: align does the rest (3.5 cm from the right wall)
JUMP_M, JUMP_DEG = 0.10, 12.0    # a pose further than this from where the move should have ended is not believed: stop
NEAR_M = 0.008           # a slide this short is left out
MIN_TAGS = 3             # fewer in the front and rear cameras' view: 3-7 cm and 4 deg off in front of the ramp
ECHO_MAX_M = 0.60        # walls farther than this are not measured by their echo (under 50 cm sd 1 cm, at 1 m 2.4 cm)
PAN_OVER_DEG = 10.0      # the gimbal reaches 90 deg: a wall this much past it is still met squarely enough
THERE_M, THERE_DEG = 0.035, 6.0      # at the goal: align takes it from there
LONG_CLEAR_M = 0.015     # ... and were the drive to run long, the body still this far from everything
MAX_LEGS = 25
MAX_UNSURE = 3           # moves with one axis dead reckoned (short ones, beside a wall) before the gimbal's tags are asked
FACE_DEG = 15.0
TURN_ROOM_M, TURN_PART_DEG = 0.065, 75.0      # with less room than this around a turn, at most this much of it at once
MAX_STOPS = 2            # a lap
TURN_LOOK_DEG = 30.0     # after a turn of more the car looks where it is: its centre wandered 3 cm in turns of 130 deg
ECHO_JUMP_M = 0.06       # an echo that puts it further than this from the dead reckoning came off something else: stop
WALL_BAND_M = 0.065
RAMP_HALF_M, FOOT_OVER_M = 0.125, 0.07


class Trouble(Exception):
    pass


def load_map(folder: Path, arena) -> Mapper:
    img = cv2.imread(str(folder / "map.pgm"), cv2.IMREAD_GRAYSCALE)
    m = Mapper(arena)
    if img is None or img.shape != (m.grid.ny, m.grid.nx):
        raise SystemExit(f"no map.pgm of this arena in {folder} (make it with --build)")
    img = img[::-1]
    m.evidence = np.where(img < 50, 2 * smap.SURE, np.where(img > 240, -2 * smap.SURE, 0.0)).astype(np.float32)
    return m


def build(runs: list[str], arena, folder: Path) -> None:
    """Where fewer than three tags were in the front and rear cameras' view (the ramp's front) the echoes off the walls help."""
    from wall_fix import wall_pose
    sm.init()
    m = Mapper(arena)
    for run in runs:
        if (SCENE / run / "trail.json").exists():            # laps driven: the floor the body was on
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
            m.stood(s["pose"])
            m.add(s)
            print(f"{run}/{d.name}: ({s['pose'][0] * 100:.0f},{s['pose'][1] * 100:.0f}) cm", flush=True)
    folder.mkdir(parents=True, exist_ok=True)
    smap.save_ros_map(m.exported(), m.grid, folder)
    (folder / "from.txt").write_text("\n".join(runs) + "\n", encoding="utf-8")
    cv2.imwrite(str(folder / "map.png"), draw(m, None, [], " + ".join(runs)[:110]))
    print(f"-> {folder}")


def body_planner(mapper: Mapper, line: float, feet) -> BodyPlanner:
    """The map as the body meets it. What it has within WALL_BAND_M of the arena's edge is the wall (drawn up to 6 cm thick);
    the wall itself is where the arena ends. The ramp: its line and feet as given; the body may be over the FOOT_OVER_M at each
    end (it is, driving on and off: 2 cm high there), no wheel may, but for driving it."""
    g = mapper.grid
    free, occ, _ = mapper.classes()
    band = (g.x < WALL_BAND_M) | (g.x > mapper.arena[0] - WALL_BAND_M) | (g.y < WALL_BAND_M) | (g.y > mapper.arena[1] - WALL_BAND_M)
    ramp = (np.abs(g.x - line) <= RAMP_HALF_M) & (g.y >= feet[0]) & (g.y <= feet[1])
    thin = ramp & ((g.y <= feet[0] + FOOT_OVER_M) | (g.y >= feet[1] - FOOT_OVER_M))
    around = (np.abs(g.x - line) <= RAMP_HALF_M + 0.03) & (g.y >= feet[0] - 0.04) & (g.y <= feet[1] + 0.04)     # as drawn on the map
    ends = around & ((g.y <= feet[0] + FOOT_OVER_M) | (g.y >= feet[1] - FOOT_OVER_M))
    # the body's room is kept from the ramp's sides and from where it is higher, but not from the thin ends it is over
    high = ramp & (g.y > feet[0] + FOOT_OVER_M + CLEAR_M) & (g.y < feet[1] - FOOT_OVER_M - CLEAR_M)
    occ = (occ & mapper.inside & ~band & ~ramp & ~around) | high | ~mapper.inside
    closed = cv2.morphologyEx(free.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
    passable = (closed | band | ends) & mapper.inside & ~occ & ~(ramp & ~thin)
    out = BodyPlanner(g, sm.BODY, occ, passable, ramp)
    out.tall |= ramp                  # an echo may come off its side: no wall is measured across it
    return out


class Lap:
    def __init__(self, rig, car, mapper, body: BodyPlanner, root: Path, line_x: float, foot_y: float, say):
        self.rig, self.car, self.mapper, self.body = rig, car, mapper, body
        self.root, self.line, self.foot_y, self.say = root, line_x, foot_y, say
        self.arena = mapper.arena
        self.n = 0
        self.pose = None
        self.trail: list = []
        self.unsure = self.stops = 0
        self.fcam = sm.CAMS["front"][0]

    def at(self, text: str) -> None:
        p = self.pose
        self.trail.append(p)
        self.say(f"  {text}: ({p[0] * 100:.1f},{p[1] * 100:.1f}) cm heading {math.degrees(p[2]):+.1f}")

    def far(self, q) -> bool:
        return math.hypot(q[0] - self.pose[0], q[1] - self.pose[1]) > JUMP_M or abs(math.degrees(wrap(q[2] - self.pose[2]))) > JUMP_DEG

    def take(self, got, what: str, by: str) -> None:
        d = math.hypot(got[0] - self.pose[0], got[1] - self.pose[1])
        self.pose = (float(got[0]), float(got[1]), float(got[2]))
        self.at(f"{what} ({by}, {d * 100:.1f} cm from the dead reckoning)")

    def look(self, what: str) -> None:
        """The pose from all the tags, the gimbal's too."""
        from wall_fix import wall_pose
        att = stand(self.car, self.rig)
        self.n += 1
        folder = self.root / f"{self.n:03d}"
        obs = self.rig.capture(folder, [-90.0, -45.0, 0.0, 45.0, 90.0])
        obs["imu"] = att
        walls = wall_pose(folder, obs, self.arena)           # x, y from the walls' echoes where there are any, the rest the tags'
        got = walls["pose"] if walls else place_pose(obs)
        self.rig.point(0.0)
        if got is None:
            raise Trouble(f"{what}: no tags in view")
        if self.far(got):
            raise Trouble(f"{what}: the tags put it at ({got[0] * 100:.0f},{got[1] * 100:.0f}) {math.degrees(got[2]):+.0f} deg, the move "
                          f"should have ended at ({self.pose[0] * 100:.0f},{self.pose[1] * 100:.0f}) {math.degrees(self.pose[2]):+.0f}")
        self.take(got, what, "tags, the gimbal's too")

    def slide(self, way: str, d: float, go_on: bool = False) -> None:
        """d m, the heading kept; self.pose by dead reckoning. Stopped early it is trouble; with go_on, stopped by the
        ultrasonic it is not, MAX_STOPS times: where it is then and the way from there are found again."""
        if d < NEAR_M:
            return
        pan = {"forward": 0.0, "left": 90.0, "right": -90.0}.get(way)
        if pan is not None and self.rig.pan_deg != pan:
            self.rig.point(pan)
            time.sleep(1.0)                  # the ultrasonic's median still holds the last direction
        done, dyaw, why = self.car.slide(way, d, self.body.half)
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
        if abs(math.degrees(wrap(self.pose[2] - UP))) > FACE_DEG or self.pose[1] > self.foot_y:
            return False
        img = steady_pair(lambda after: csi_fresh(self.rig.grabbers["front"], after))[0]
        y = edge_behind(self.fcam, img, self.pose, self.line - RAMP_HALF_M + 0.01, self.line + RAMP_HALF_M - 0.025, self.foot_y)
        if y is None:
            return False
        if abs(y - self.pose[1]) > ECHO_JUMP_M:
            raise Trouble(f"the ramp's foot puts it at y = {y * 100:.1f}, the dead reckoning at {self.pose[1] * 100:.1f} cm")
        self.pose = (self.pose[0], y, self.pose[2])
        self.at(f"the ramp's foot {(self.foot_y - y - self.body.half[0]) * 100:.1f} cm before the nose")
        return True

    def before_foot(self) -> None:
        """In front of the ramp: the nose right before its foot, by the front camera."""
        backed = 0
        for _ in range(5):
            if not self.ramp_foot():
                if backed == 2 or self.pose[1] < ENTRY_Y - 0.02:
                    raise Trouble("in front of the ramp: the front camera does not see its foot")
                self.say("  the ramp's foot is not in the front camera's picture (under it?): back 2 cm")
                self.slide("back", 0.02)
                backed += 1
                continue
            d = ENTRY_Y - self.pose[1]
            if abs(d) <= 0.02:
                return
            self.slide("forward" if d > 0 else "back", abs(d))
        raise Trouble("in front of the ramp: not brought to its foot")

    def go_to(self, goal) -> None:
        """The way from where it is, its first leg driven, where it is now, the way again (body_plan.py)."""
        for _ in range(MAX_LEGS):
            if math.hypot(goal[0] - self.pose[0], goal[1] - self.pose[1]) <= THERE_M and abs(math.degrees(wrap(goal[2] - self.pose[2]))) <= THERE_DEG:
                return
            t0 = time.monotonic()
            p = self.body.plan(self.pose, goal)
            if p is None:
                raise Trouble(f"no way from ({self.pose[0] * 100:.1f},{self.pose[1] * 100:.1f}) {math.degrees(self.pose[2]):+.0f} deg on the map "
                              f"(room where it stands {self.body.at(*self.pose) * 100:.1f} cm)")
            if not p["legs"]:
                return
            self.say(f"  plan: {legs_text(p)} [{time.monotonic() - t0:.1f} s, {p['nodes']} nodes]")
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
        turned = self.car.turn(angle)
        self.pose = (*self.pose[:2], wrap(self.pose[2] + turned))
        self.say(f"  turned {math.degrees(turned):+.1f} of {math.degrees(angle):+.1f} deg")
        if abs(math.degrees(angle)) >= 3.0 and abs(math.degrees(turned - angle)) > 10.0:
            raise Trouble("the turn did not end where it should")
        time.sleep(0.8)                              # the ultrasonic's median: ahead as it now stands

    def run(self) -> None:
        from ramp_test import align, drive
        folder = self.root / f"{self.n:03d}_ramp"
        folder.mkdir()
        rest = align(self.rig, self.car, folder, self.line, True, self.say)
        if rest is None:
            raise Trouble("not aligned")
        self.rig.point(0.0)
        time.sleep(1.0)
        samples: list = []
        ran, why, turned, track = drive(self.rig, self.car, 1.30, -rest, samples, over=True)
        (folder / "imu.json").write_text(json.dumps(samples) + "\n", encoding="utf-8")
        self.say(f"  ramp: {ran:.1f} s, {why}; {track.text()}")
        if not (track.went_up and track.went_down) or why is None or not (why.startswith("over") or why.startswith("ultrasonic")):
            raise Trouble("it is not over the ramp")
        # about where the drive ends: the echo that stopped it, the gyro; the walls' echoes or the tags then say where
        self.pose = (self.line, EXIT_Y, UP + rest + math.radians(turned))
        self.unsure = self.stops = 0
        self.where("over the ramp")
        self.go_to((self.line - ENTRY_SHORT_M, ENTRY_Y, UP))
        self.rig.point(0.0)
        self.before_foot()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", nargs="+", metavar="RUN", help="make the map from these runs (route_follow_debug/scene/RUN) and stop")
    ap.add_argument("--map", type=Path, default=OUT / "lap_map")
    ap.add_argument("--line", type=float, default=127.0, help="the ramp's centre line, x in cm")
    ap.add_argument("--feet", type=float, nargs=2, default=[36.5, 111.0], metavar=("FRONT", "BACK"), help="... its two feet, y in cm")
    ap.add_argument("--arm", action="store_true", help="really drive")
    ap.add_argument("--laps", type=int, default=3)
    ap.add_argument("--now", action="store_true", help="the car already stands in front of the ramp")
    opts = ap.parse_args()
    arena = tuple(float(v) for v in json.loads((SERVER / "arena_map.json").read_text(encoding="utf-8"))["arena_size_m"])
    if opts.build:
        build(opts.build, arena, opts.map)
        return
    sm.init()
    mapper, line, feet = load_map(opts.map, arena), opts.line / 100.0, [v / 100.0 for v in opts.feet]
    body = body_planner(mapper, line, feet)
    if not opts.arm:
        t0 = time.monotonic()
        a = (line, EXIT_Y, UP)
        p = body.plan(a, (line - ENTRY_SHORT_M, ENTRY_Y, UP))
        if p is None:
            raise SystemExit(f"no way round on the map (room behind the ramp {body.at(*a) * 100:.1f} cm)")
        print(f"from behind the ramp to its front: {legs_text(p)}; room per leg " + ", ".join(f"{q * 100:.1f}" for q in p["rooms"])
              + f" cm; {p['nodes']} nodes, {time.monotonic() - t0:.1f} s")
        cv2.imwrite(str(opts.map / "way_round.png"), draw(mapper, None, [a, *p["poses"]], "the way round, if every move were exact"))
        print(f"-> {opts.map / 'way_round.png'}")
        return

    from buzzer import Buzzer
    from safe_surround_cruise import read_battery_voltage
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
    try:
        rig = Rig(15.0)
        car = Car(rig, True)
        if not opts.now:
            say("put the car in front of the ramp ...")
            wait_placed(car.imu, 6.0, say)
        beep(1)
        bias, std = car.gyro.calibrate(2.0)
        say(f"gyro z bias {bias:+.3f} deg/s (noise {std:.3f})")
        if std > 0.3:
            raise Trouble("the car was not still")
        lap = Lap(rig, car, mapper, body, root, line, feet[0], say)
        for k in range(1, opts.laps + 1):
            v = read_battery_voltage()
            say(f"\nlap {k} of {opts.laps}, battery {v} V")
            if v is None or v < MIN_BATTERY_V:
                raise Trouble("the battery is low")
            t0 = time.monotonic()
            lap.run()
            say(f"lap {k} done in {time.monotonic() - t0:.0f} s")
            beep(1)
        say("all laps done")
        beep(2)
    except Trouble as exc:
        say(f"STOPS HERE: {exc}")
        if car is not None:
            car.stop()
        beep(3)
    except KeyboardInterrupt:
        say("Ctrl+C: stopped")
    finally:
        if car is not None:
            car.stop()
        buzzer.set_state(False)
        buzzer.close()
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
