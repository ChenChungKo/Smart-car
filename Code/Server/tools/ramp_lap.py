#!/usr/bin/env python3
"""Laps over the ramp: align in front of it, up, over and down, round through the arena back to its front, again.

    python3 tools/ramp_lap.py --build explore-20261207-161218 ../sonic_tilt-20261207-193121   # the map, from stored stops
    python3 tools/ramp_lap.py                # no hardware: the way round on the map, how much room each piece has
    python3 tools/ramp_lap.py --arm --laps 3     # waits for the car to be put in front of the ramp, then drives the laps

The ramp's line (x = --line cm, up it is heading +90 deg) is given by hand as for ramp_test.py --align. Everything else is on
the map the car made (explore_map.py), read from map.pgm in --map.
Both ends of the ramp are too narrow to turn in (28-36 cm between its foot and the wall): the car leaves and reaches them
sideways, its heading kept (way_off), to and from the nearest place where the explorer's planner lets it turn. Between those
two places it goes as the explorer goes home: turn, drive a straight piece of at most 45 cm, the pose from the tags again.
Behind the ramp no tag is in the front and rear cameras' view: there the echoes off the top and the right wall give the
place, the gyro the heading.
It stops for good (three beeps) whenever something is not as expected: an echo on the way, a pose far from where the move
should have ended, the IMU, no way on the map. Writes route_follow_debug/ramp_lap-<time>/.
"""
from __future__ import annotations

import argparse
import heapq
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
from explore_map import MIN_BATTERY_V, Car, Mapper, Planner, draw, plan_text, stand, stop_from, wrap  # noqa: E402
from scene_eval import SCENE, place_pose  # noqa: E402

OUT = SERVER / "route_follow_debug"
UP = math.pi / 2
ENTRY_Y = 0.20           # the centre in front of the ramp: the nose 2-3 cm before its foot, 6 cm behind the car to the wall
EXIT_Y = 1.21            # ... behind it: the rear wheels 3 cm off it, 5 cm before the nose
ENTRY_SHORT_M = 0.02     # sideways to this much short of the line: align does the rest (3.5 cm from the right wall)
SLIDE_CLEAR_M = 0.02     # sideways at the ramp's ends: at least this between the body and what the map has (there is no more)
JUMP_M, JUMP_DEG = 0.10, 12.0    # a pose further than this from where the move should have ended is not believed: stop
NEAR_M = 0.008           # a slide this short is left out
EXACT_M = 0.015          # a leg ends this near its corner
ECHO_JUMP_M = 0.06       # an echo that puts it further than this from the dead reckoning came off something else: stop
WALL_BAND_M = 0.065
RAMP_HALF_M, FOOT_OVER_M = 0.125, 0.07
MAX_OFF_M = 0.70          # way_off looks this far from the ramp's end
CORNER_M = 0.10           # ... and takes this much longer a way rather than another change of direction
SLIDE_PIECE_M = 0.20     # sideways in pieces of at most this, the pose looked at between them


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


def spin_safe(mapper: Mapper, planner: Planner) -> np.ndarray:
    """Where the planner lets the car turn (as Planner.plan has it)."""
    free, occ, _ = mapper.classes()
    closed = cv2.morphologyEx(free.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
    return cv2.distanceTransform((closed & ~occ).astype(np.uint8), cv2.DIST_L2, 5) * sm.CELL >= planner.turn_r + sm.CELL


def way_off(mapper: Mapper, planner: Planner, end, feet) -> dict:
    """From the pose `end` (heading UP) at the ramp to a place where it may turn, the heading kept: straight legs sideways and
    along (a search over the places the body fits, dear where it is tight, dear to change direction). dict(legs: the corners
    (x, y) from `end` on, rooms: per leg the least between the body and the walls or anything occupied on the map, m).
    Left out: the ramp's own feet (y `feet`), which the body may stand over (it does, driving on and off: FOOT_OVER_M of a
    wedge is 2 cm high), and what the map has within WALL_BAND_M of the arena's edge: that is the wall, drawn up to 6 cm
    thick; the wall itself is where the arena ends."""
    g = mapper.grid
    occ = mapper.classes()[1] & mapper.inside
    occ &= (g.x > WALL_BAND_M) & (g.x < mapper.arena[0] - WALL_BAND_M) & (g.y > WALL_BAND_M) & (g.y < mapper.arena[1] - WALL_BAND_M)
    for foot, up in ((feet[0], 1), (feet[1], -1)):
        into = (g.y - foot) * up
        occ &= ~((np.abs(g.x - end[0]) <= RAMP_HALF_M + 0.02) & (into >= -0.04) & (into <= FOOT_OVER_M))
    ox, oy = g.x[occ], g.y[occ]

    def room(x: float, y: float) -> float:
        edge = min(x - planner.half[1], mapper.arena[0] - x - planner.half[1], y - planner.half[0], mapper.arena[1] - y - planner.half[0])
        d = np.hypot(np.maximum(np.abs(ox - x) - planner.half[1], 0.0), np.maximum(np.abs(oy - y) - planner.half[0], 0.0))
        return min(edge, float(d.min()))
    safe = spin_safe(mapper, planner)
    step, rooms = 0.02, {}

    def at(n) -> tuple[float, float]:
        return end[0] + n[0] * step, end[1] + n[1] * step

    def fits(n) -> float:
        if n not in rooms:
            rooms[n] = room(*at(n))
        return rooms[n]
    start = (0, 0, None)
    best, parent, heap, goal = {start: 0.0}, {}, [(0.0, 0, 0, "")], None
    while heap:
        c, i, j, way = heapq.heappop(heap)
        node = (i, j, way or None)
        if c > best.get(node, math.inf) + 1e-9:
            continue
        ci, cj = (int(round(v)) for v in g.ij([at((i, j))[0]], [at((i, j))[1]])[0])
        if safe[cj, ci]:
            goal = node
            break
        for di, dj, w in ((-1, 0, "x"), (1, 0, "x"), (0, -1, "y"), (0, 1, "y")):
            n = (i + di, j + dj)
            if abs(n[0] * step) > MAX_OFF_M or abs(n[1] * step) > MAX_OFF_M or fits(n) < SLIDE_CLEAR_M:
                continue
            cc = c + step * (1.0 + (0.04 / fits(n)) ** 2) + (CORNER_M if way and w != way else 0.0)
            if cc < best.get((*n, w), math.inf) - 1e-9:
                best[(*n, w)], parent[(*n, w)] = cc, node
                heapq.heappush(heap, (cc, *n, w))
    if goal is None:
        raise Trouble(f"no way off ({end[0] * 100:.0f},{end[1] * 100:.0f}) with the heading kept on the map")
    nodes = [goal]
    while nodes[-1] != start:
        nodes.append(parent[nodes[-1]])
    nodes = nodes[::-1]
    legs, per = [at(nodes[0])], []
    for k in range(1, len(nodes)):
        if k == 1 or nodes[k][2] != nodes[k - 1][2]:
            legs.append(at(nodes[k]))
            per.append(fits(nodes[k][:2]))
        else:
            legs[-1] = at(nodes[k])
            per[-1] = min(per[-1], fits(nodes[k][:2]))
    return dict(legs=legs, rooms=per)


def plan_only(mapper: Mapper, planner: Planner, off, on, folder: Path) -> None:
    pose, trail = (*off["legs"][-1], UP), [(*q, UP) for q in off["legs"]]
    goal = (*on["legs"][-1], UP)
    plan = None
    for _ in range(12):
        plan = planner.plan(mapper, pose, home=goal)
        print("  " + plan_text(plan))
        if plan["kind"] != "move":
            break
        pose = (*plan["to"], plan["yaw"])
        trail.append(pose)
    trail += [(*q, UP) for q in on["legs"][::-1]]
    cv2.imwrite(str(folder / "way_round.png"), draw(mapper, None, trail, "the way round, if every move were exact"))
    print(f"-> {folder / 'way_round.png'}")


class Lap:
    def __init__(self, rig, car, mapper, planner, root: Path, line_x: float, say):
        self.rig, self.car, self.mapper, self.planner = rig, car, mapper, planner
        self.root, self.line, self.say = root, line_x, say
        self.arena = mapper.arena
        self.n = 0
        self.pose = None
        self.trail: list = []
        self.fcam = sm.CAMS["front"][0]

    def at(self, text: str) -> None:
        p = self.pose
        self.trail.append(p)
        self.say(f"  {text}: ({p[0] * 100:.1f},{p[1] * 100:.1f}) cm heading {math.degrees(p[2]):+.1f}")

    def look(self, what: str) -> None:
        """The pose from the front and rear tags, else from the gimbal's; it must be near the dead reckoning."""
        self.n += 1
        folder = self.root / f"{self.n:03d}"
        folder.mkdir()
        att = stand(self.car, self.rig)
        self.rig.frames = {}
        obs = dict(start=self.rig.csi(folder, "start"), pans={}, imu=att)
        got = place_pose(obs) if obs["start"]["joint"] else None
        by = "front+rear tags"

        def far(q) -> bool:
            return (math.hypot(q[0] - self.pose[0], q[1] - self.pose[1]) > JUMP_M
                    or abs(math.degrees(wrap(q[2] - self.pose[2]))) > JUMP_DEG)
        if got is None or far(got):
            obs = self.rig.capture(folder, [-90.0, -45.0, 0.0, 45.0, 90.0])
            got, by = place_pose(obs), "tags, the gimbal's too"
            self.rig.point(0.0)
        if got is None:
            raise Trouble(f"{what}: no tags in view")
        if far(got):
            raise Trouble(f"{what}: the tags put it at ({got[0] * 100:.0f},{got[1] * 100:.0f}) {math.degrees(got[2]):+.0f} deg, the move "
                          f"should have ended at ({self.pose[0] * 100:.0f},{self.pose[1] * 100:.0f}) {math.degrees(self.pose[2]):+.0f}")
        d = math.hypot(got[0] - self.pose[0], got[1] - self.pose[1])
        self.pose = (float(got[0]), float(got[1]), float(got[2]))
        self.at(f"{what} ({by}, {d * 100:.1f} cm from the dead reckoning)")

    def slide(self, way: str, d: float) -> None:
        """d m, the heading kept; self.pose by dead reckoning."""
        if d < NEAR_M:
            return
        pan = {"forward": 0.0, "left": 90.0, "right": -90.0}.get(way)
        if pan is not None and self.rig.pan_deg != pan:
            self.rig.point(pan)
            time.sleep(1.0)                  # the ultrasonic's median still holds the last direction
        done, dyaw, why = self.car.slide(way, d, self.planner.half)
        a = self.pose[2] + dyaw / 2.0 + math.radians({"forward": 0.0, "left": 90.0, "right": -90.0, "back": 180.0}[way])
        self.pose = (self.pose[0] + done * math.cos(a), self.pose[1] + done * math.sin(a), wrap(self.pose[2] + dyaw))
        self.say(f"  slid {way} {done * 100:.1f} of {d * 100:.1f} cm, heading {math.degrees(dyaw):+.1f}" + (f"; STOPPED: {why}" if why else ""))
        if why:
            raise Trouble(f"slide {way}: {why}")

    def to(self, axis: int, goal: float, measure, what: str, exact: float = EXACT_M) -> None:
        """Heading about UP: sideways (axis 0) or along (1) until `measure` has it within `exact` m of goal, in pieces."""
        for _ in range(6):
            d = goal - self.pose[axis]
            if abs(d) <= exact:
                return
            self.slide((("right", "left"), ("forward", "back"))[axis][d < 0], min(abs(d), SLIDE_PIECE_M if axis == 0 else 0.45))
            measure(what)
        if abs(goal - self.pose[axis]) > 2 * exact:
            raise Trouble(f"{what}: {'xy'[axis]} = {goal * 100:.0f} cm not reached in 6 moves")

    def echoes(self, what: str, walls=("top", "right")) -> None:
        """At the ramp's ends: x from the right wall's echo, y from the top wall's, the heading from the gyro."""
        from scene_capture import SONIC_FRESH_S
        from wall_fix import wall_echoes
        pans = {}
        for wall in walls:
            pan = {"top": 0.0, "right": -90.0}[wall]
            if self.rig.pan_deg != pan:
                self.rig.point(pan)
            time.sleep(SONIC_FRESH_S)
            pans[f"{pan:+.0f}"] = dict(sonic_cm=self.rig.sonic())
        got = {w: c for w, _axis, c, _d in wall_echoes(dict(pans=pans), (0.0, 0.0, self.pose[2]), self.arena)}
        new = (got.get("right", self.pose[0]), got.get("top", self.pose[1]), self.pose[2])
        missing = [w for w in walls if w not in got]
        if missing or max(abs(new[0] - self.pose[0]), abs(new[1] - self.pose[1])) > ECHO_JUMP_M:
            raise Trouble(f"{what}: the echoes put it at ({new[0] * 100:.1f},{new[1] * 100:.1f}), not near "
                          f"({self.pose[0] * 100:.1f},{self.pose[1] * 100:.1f}) cm" + (f"; none off the {missing} wall" if missing else ""))
        self.pose = new
        self.at(f"{what} (echoes: {', '.join(walls)})")

    def before_foot(self, foot_y: float) -> None:
        """In front of the ramp: y from its foot line in the front camera's picture; moved until the nose is right before it."""
        from ahead import foot_ahead
        from scene_capture import csi_fresh, steady_pair
        for n in range(3):
            f = foot_ahead(self.fcam, steady_pair(lambda after: csi_fresh(self.rig.grabbers["front"], after))[0])
            if f is None:
                raise Trouble("in front of the ramp: no foot line in the front camera's picture")
            if f["foot_m"] is None:
                self.say("  the ramp's foot is under the front camera's picture: back")
                self.slide("back", 0.02)
                continue
            self.pose = (self.pose[0], foot_y - f["foot_m"], self.pose[2])
            self.at(f"in front of the ramp (its foot {f['foot_m'] * 100 - self.planner.half[0] * 100:.1f} cm before the nose, {f['off_deg']:+.1f} deg off square)")
            d = ENTRY_Y - self.pose[1]
            if abs(d) <= 0.015:
                return
            if abs(d) > 0.07:
                raise Trouble("that is not in front of the ramp")
            self.slide("forward" if d > 0 else "back", abs(d))

    def go_to(self, goal) -> None:
        """As the explorer goes home (explore_map.explore), over the map's floor where it may turn."""
        for _ in range(12):
            plan = self.planner.plan(self.mapper, self.pose, home=goal)
            self.say("  plan: " + plan_text(plan))
            if plan["kind"] == "shift":
                self.slide(plan["way"], plan["d"])
                self.look("after the slide")
                continue
            if plan["kind"] == "look":
                turned = self.car.turn(wrap(goal[2] - self.pose[2]))
                self.pose = (*self.pose[:2], wrap(self.pose[2] + turned))
                self.look("turned to the ramp's heading")
                return
            if plan["kind"] != "move":
                raise Trouble(plan_text(plan))
            self.rig.point(0.0)
            turned = self.car.turn(wrap(plan["yaw"] - self.pose[2]))
            self.pose = (*self.pose[:2], wrap(self.pose[2] + turned))
            time.sleep(0.8)                  # the ultrasonic's median: ahead as it now stands
            a = self.pose
            self.slide("forward", plan["d"])
            self.look("arrived")
            along = (self.pose[0] - a[0]) * math.cos(a[2]) + (self.pose[1] - a[1]) * math.sin(a[2])
            text = self.car.learn(plan["d"], along)
            if text:
                self.say("  " + text)
        raise Trouble("not there after 12 moves")

    def run(self, off: dict, on: dict, feet) -> None:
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
        # off the ramp's end by the echoes
        self.pose = (self.line, EXIT_Y - 0.02, UP + rest + math.radians(turned))
        self.echoes("behind the ramp")
        self.to(1, EXIT_Y, self.echoes, "behind the ramp")
        legs = off["legs"]
        for k, (a, b) in enumerate(zip(legs, legs[1:])):
            axis = int(abs(b[1] - a[1]) > abs(b[0] - a[0]))
            self.to(axis, b[axis], self.echoes if k == 0 else self.look, "off the ramp's end")
        self.go_to((*on["legs"][-1], UP))
        # to its front: the corners backwards, the last leg by the right wall's echo
        legs = on["legs"][::-1]
        for k, (a, b) in enumerate(zip(legs, legs[1:])):
            axis, last = int(abs(b[1] - a[1]) > abs(b[0] - a[0])), k == len(legs) - 2
            if last:
                self.to(0, b[0] - ENTRY_SHORT_M, lambda what: self.echoes(what, ("right",)), "to the ramp's front", 0.02)
            else:
                # a heading e off +90 carries the slide after this one sin(e) of its way up or down: begun that much lower
                side = legs[k + 2][0] - b[0] if axis == 1 else 0.0
                self.to(axis, b[axis] - side * math.sin(self.pose[2] - UP), self.look, "to the ramp's front")
        self.rig.point(0.0)
        self.before_foot(feet[0])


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
    mapper, planner = load_map(opts.map, arena), Planner(sm.Grid(), sm.BODY)
    line = opts.line / 100.0
    feet = [v / 100.0 for v in opts.feet]
    off, on = way_off(mapper, planner, (line, EXIT_Y, UP), feet), way_off(mapper, planner, (line, ENTRY_Y, UP), feet)
    text = "\n".join(f"{name}: " + ", ".join(f"({x * 100:.0f},{y * 100:.0f})" for x, y in w["legs"]) + " cm, room per leg "
                     + ", ".join(f"{q * 100:.1f}" for q in w["rooms"]) + " cm" for name, w in (("off the ramp", off), ("to its front, backwards", on)))
    if not opts.arm:
        print(text)
        plan_only(mapper, planner, off, on, opts.map)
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
    say(text)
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
        lap = Lap(rig, car, mapper, planner, root, line, say)
        for k in range(1, opts.laps + 1):
            v = read_battery_voltage()
            say(f"\nlap {k} of {opts.laps}, battery {v} V")
            if v is None or v < MIN_BATTERY_V:
                raise Trouble("the battery is low")
            t0 = time.monotonic()
            lap.run(off, on, feet)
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
