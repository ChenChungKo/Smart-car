#!/usr/bin/env python3
"""Drive straight up (or back down) the ramp once, the heading held by the gyro, the IMU's pitch and roll logged.

    python3 tools/ramp_test.py                      # dry run: the poses and the IMU only, nothing drives
    python3 tools/ramp_test.py --arm --dist 30      # 30 cm forward (up the ramp's first wedge)
    python3 tools/ramp_test.py --arm --dist 30 --back   # 30 cm backward (down again)
    python3 tools/ramp_test.py --arm --align 127 --over --dist 130 --wait-start-y 30   # waits for the car to be put in
                                                    # front of the ramp, aligns itself (x = 127 cm, +90 deg), drives over
    python3 tools/ramp_test.py --arm --meet --dist 40   # as the explorer meets a slope: stop, back down, mark it

Put the car square to the ramp's end, on its centre line, the nose a few cm before the wedge. The ramp is 25 cm wide and
the car 17: 4 cm each side, so a heading off by 3 deg over 75 cm puts a wheel over its 7.5 cm high side. The drive
stops when the IMU's roll goes past --roll-stop (a wheel going over the side), its pitch past --pitch-stop, the
ultrasonic sees something within --sonic-stop of the nose (forward only), or the time for --dist at the flat floor's
speed is up (uphill it covers less: the tags measure what it did).

Writes route_follow_debug/ramp_test-<time>/: front/rear pictures before and after, imu.json (every IMU sample of the
drive: time, pitch, roll, the gyro's heading change) and console.log.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

SERVER = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(SERVER), str(SERVER / "tools")]
from aruco_localizer import imu_tilt  # noqa: E402
from explore_map import MIN_BATTERY_V, SONIC_EXTRA_M, Car, stand  # noqa: E402
from ramp_track import RampTrack  # noqa: E402
from route_common import HOLD_FULL_DEG, HOLD_MAX  # noqa: E402

OUT = SERVER / "route_follow_debug"
ALIGN_PANS = [-90.0, 0.0, 30.0, 60.0]   # the right wall and the one ahead; the tags for the heading (6 stored looks: within
                         # 0.3 deg of 8 pans)
ALIGN_ECHO_M = 0.03      # an echo off the right wall this far from where the car should be is something else: no drive
ALIGN_M = 0.01           # nearer the line than this is on it (the ramp leaves the car 4 cm each side)
ALIGN_TURN_DEG = 3.0     # a heading further off than this is turned (Car.turn does no less); the drive steers the rest
ALIGN_MAX_M, ALIGN_MAX_DEG = 0.06, 12.0      # further off than this was not put in front of the ramp: no drive
ALIGN_GAP_M = 0.015      # no correction that brings a corner of the body nearer a wall than this


def right_wall_x(rig, yaw: float, arena) -> float | None:
    """The car centre's x (m) from the ultrasonic turned to the right wall, the car heading `yaw` (about +90 deg)."""
    from scene_capture import SONIC_FRESH_S
    from wall_fix import wall_echoes
    rig.point(-90.0)
    time.sleep(SONIC_FRESH_S)
    obs = dict(pans={"-90": dict(sonic_cm=rig.sonic())})
    return next((c for wall, _axis, c, _d in wall_echoes(obs, (0.0, 0.0, yaw), arena) if wall == "right"), None)


def align(rig, car, root: Path, line_x: float, arm: bool, say, at_pose=None) -> float | None:
    """Onto the line x = line_x (m) heading +90 deg: one look (wall_fix.wall_pose) for the heading and the place, then the
    gyro keeps the heading and the echo off the right wall alone the place. Returns the heading still off (rad, + = the
    car points left of it) once on it, else None. at_pose(x, y, yaw): told where the car is whenever that is known anew."""
    at_pose = at_pose or (lambda *_: None)
    import stop_map as sm
    from wall_fix import wall_gap, wall_pose
    sm.init()
    arena = tuple(float(v) for v in rig.arena["arena_size_m"])
    half = (sm.BODY[0] / 2.0, sm.BODY[1] / 2.0)
    t0 = time.monotonic()
    folder = root / "align"
    att = stand(car, rig)
    obs = rig.capture(folder, ALIGN_PANS)
    obs["imu"] = att
    (folder / "obs.json").write_text(json.dumps(obs) + "\n", encoding="utf-8")
    w = wall_pose(folder, obs, arena)
    if w is None or w["walls"].get(0, ("",))[0] != "right":
        say("no echo off the right wall agrees with the tags: no drive")
        return None
    x, y, yaw = w["pose"]
    at_pose(x, y, yaw)
    side, off = x - line_x, (yaw - math.pi / 2 + math.pi) % (2 * math.pi) - math.pi        # + = right of the line, left of 90
    say(f"look: x={x * 100:.1f} y={y * 100:.1f} cm h={math.degrees(yaw):.1f} deg; {side * 100:+.1f} cm right of the line, "
        f"heading {math.degrees(off):+.1f} deg off ({time.monotonic() - t0:.0f} s)")
    if abs(side) > ALIGN_MAX_M or abs(math.degrees(off)) > ALIGN_MAX_DEG:
        say("too far off to correct here: no drive")
        return None
    if not arm:
        return off
    if abs(math.degrees(off)) > ALIGN_TURN_DEG:
        if wall_gap((x, y, math.pi / 2), arena, half) < ALIGN_GAP_M:
            say("no room to turn: no drive")
            return None
        turned = car.turn(-off)
        say(f"  turned {math.degrees(turned):+.1f} deg (asked {-math.degrees(off):+.1f})")
        off += turned
        if abs(math.degrees(off)) > ALIGN_TURN_DEG:
            say("the turn did not bring it straight: no drive")
            return None
    for n in range(3):
        at = right_wall_x(rig, math.pi / 2 + off, arena)
        if at is None or abs(at - x) > ALIGN_ECHO_M:
            say(f"the right wall's echo puts it at {'nothing' if at is None else format(at * 100, '.1f') + ' cm'}, "
                f"not {x * 100:.1f}: no drive")
            return None
        x, side = at, at - line_x
        at_pose(x, y, math.pi / 2 + off)
        say(f"  right wall: x={x * 100:.1f} cm, {side * 100:+.1f} cm right of the line, heading {math.degrees(off):+.1f} deg off")
        if abs(side) <= ALIGN_M:
            say(f"aligned ({time.monotonic() - t0:.0f} s)")
            return off
        if n == 2:
            break
        to = (line_x, y, math.pi / 2 + off)
        if wall_gap(to, arena, half) < ALIGN_GAP_M:
            say(f"the correction would end {wall_gap(to, arena, half) * 100:.1f} cm from a wall: no drive")
            return None
        way = "left" if side > 0 else "right"
        rig.point(90.0 if way == "left" else -90.0)
        # Car.slide stops at an echo nearer than the move's end + SONIC_EXTRA_M (4 cm); on the line the body is 3.5 cm
        # from the right wall, so to the right that is ALIGN_GAP_M here (the body's side taken that much further in)
        less = SONIC_EXTRA_M - ALIGN_GAP_M if way == "right" else 0.0
        done, dyaw, why = car.slide(way, abs(side), (half[0], half[1] - less))
        say(f"  strafed {way} {done * 100:.1f} cm (asked {abs(side) * 100:.1f}); heading {math.degrees(dyaw):+.1f} deg"
            + (f"; STOPPED: {why}" if why else ""))
        x += -done if way == "left" else done
        off += dyaw
        at_pose(x, y, math.pi / 2 + off)
    say("not on the line after 2 strafes: no drive")
    return None


def drive(rig, car, d: float, aim: float, samples: list, back: bool = False, over: bool = False, roll_stop: float = 8.0,
          pitch_stop: float = 25.0, sonic_stop: float = 12.0):
    """Straight on for d m (timed at the flat floor's speed), steering `aim` rad to the left; the stops as in the module's
    text. Every IMU sample goes into `samples`. Returns (s driven, why it stopped early, deg turned by the gyro, RampTrack)."""
    sign = -1.0 if back else 1.0
    wheels, speed = sign * car.fwd, car.vf
    zero = car.gyro.peek()
    t0 = time.monotonic()
    why, last = None, None
    track = RampTrack(speed, sign)
    car.send(wheels)
    while True:
        t = time.monotonic() - t0
        if speed * t >= d:
            break
        g = car.gyro.peek()
        s = car.imu.latest()
        if g is None or s is None:
            why = "IMU silent"
            break
        turned = g - zero
        if s.t != last:
            last = s.t
            roll, pitch = float(s.rpy_deg[0]), float(s.rpy_deg[1])
            samples.append(dict(t=round(t, 3), pitch=pitch, roll=roll, acc_g=[round(float(a), 4) for a in s.acc_g],
                                turned_deg=round(math.degrees(turned), 2)))
            if abs(roll) > roll_stop:
                why = f"roll {roll:+.1f} deg (a wheel over the side?)"
                break
            if abs(pitch) > pitch_stop:
                why = f"pitch {pitch:+.1f} deg"
                break
            track.add(t, pitch)
            if over and track.over:
                why = "over the ramp: level again on the floor"
                break
        if not back and rig.sensors.sonic_silent():
            why = "no ultrasonic"
            break
        began, cm = rig.sonar.latest
        if not back and cm is not None and began > t0 + 0.25 and cm < sonic_stop:
            why = f"ultrasonic {cm:.0f} cm"
            break
        # the turn the gyro measures about the car's own up: on a 17 deg slope cos 17 = 0.96 of the turn about the
        # vertical, close enough to hold a heading by
        hold = max(-HOLD_MAX, min(HOLD_MAX, -HOLD_MAX * math.degrees(turned - aim) / HOLD_FULL_DEG))
        car.send(wheels + hold * car.left)
        time.sleep(0.01)
    car.stop()
    ran = time.monotonic() - t0
    time.sleep(0.5)
    g = car.gyro.peek()
    turned = math.degrees(g - zero) if g is not None else float("nan")
    return ran, why, turned, track


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", action="store_true", help="really drive (without it: poses and IMU only)")
    ap.add_argument("--dist", type=float, default=30.0, help="cm to drive (timed at the flat floor's speed)")
    ap.add_argument("--back", action="store_true", help="drive backward")
    ap.add_argument("--roll-stop", type=float, default=8.0, help="deg of roll (either side) that stops the drive")
    ap.add_argument("--pitch-stop", type=float, default=25.0, help="deg of pitch (either way) that stops the drive")
    ap.add_argument("--sonic-stop", type=float, default=12.0, help="cm from the ultrasonic's face that stops a forward drive")
    ap.add_argument("--over", action="store_true",
                    help="stop once the IMU has seen the car go up (pitch past +10), down (past -10) and level again "
                         "(within 3 deg for 0.3 s: all four wheels on the floor); --dist is then only the limit")
    ap.add_argument("--meet", action="store_true",
                    help="the explorer's own move (explore_map Car.slide, back_to_floor): drive --dist cm as if it were floor, "
                         "stop at the slope, back down to the floor; prints the ramp cells it would mark")
    ap.add_argument("--align", type=float, metavar="X_CM",
                    help="first onto the line x = X_CM, heading +90 deg (walls by ultrasonic, heading by the gimbal's tags, "
                         "tilt by the IMU); no drive if it does not get there. Without --arm: only measured")
    ap.add_argument("--wait-start-y", type=float, metavar="CM",
                    help="first wait (tags only, up to 10 min) until the car stands still at y below this (put there by "
                         "hand: 3 looks within 2 cm), then measure the gyro and go")
    opts = ap.parse_args()

    from scene_capture import Rig, pose_text
    root = OUT / ("ramp_test-" + time.strftime("%Y%m%d-%H%M%S"))
    root.mkdir(parents=True)
    log = open(root / "console.log", "w", encoding="utf-8", buffering=1)

    def say(text: str) -> None:
        print(text, flush=True)
        log.write(text + "\n")

    say("command: " + " ".join(sys.argv))
    rig = Rig(15.0)
    car = None
    samples = []
    try:
        if opts.wait_start_y is not None:
            say(f"waiting for the car to stand still at y < {opts.wait_start_y:.0f} cm ...")
            seen, end = [], time.monotonic() + 600.0
            while True:
                if time.monotonic() > end:
                    raise SystemExit("the car was not put at the start within 10 minutes")
                rig.frames = {}
                q = rig.csi(root, "wait")["joint"]
                if (q is None or q["y"] * 100 >= opts.wait_start_y or q["x"] < 1.15      # in front of layout A's ramp,
                        or abs(math.degrees(q["yaw"]) - 90.0) > (15.0 if opts.align is not None else 8.0)):   # facing it
                    seen = []
                    continue
                seen = (seen + [(q["x"], q["y"])])[-3:]
                if len(seen) == 3 and max(math.hypot(a[0] - seen[-1][0], a[1] - seen[-1][1]) for a in seen) < 0.02:
                    say(f"at the start: {pose_text(q)}")
                    break
        car = Car(rig, opts.arm)
        att = stand(car, rig)
        rig.frames = {}
        before = rig.csi(root, "start")["joint"]
        tilt = imu_tilt(att["acc_g"]) if att else None
        say(f"before: {pose_text(before)}; IMU pitch {tilt[0]:+.1f} roll {tilt[1]:+.1f} deg" if tilt else f"before: {pose_text(before)}; no IMU")
        if not opts.arm:
            if opts.align is not None:
                align(rig, car, root, opts.align / 100.0, False, say)
            say("DRY-RUN: nothing drives. Add --arm to drive.")
            return
        from safe_surround_cruise import read_battery_voltage
        v = read_battery_voltage()
        if v is None or v < MIN_BATTERY_V:
            raise SystemExit(f"battery {v} V: put the battery in")
        sign = -1.0 if opts.back else 1.0
        d = opts.dist / 100.0
        speed = car.vf
        say(f"ARMED, battery {v:.2f} V: {'back' if opts.back else 'forward'} {opts.dist:.0f} cm "
            f"({d / speed:.1f} s). Starting in 3 s; Ctrl+C stops the car.")
        time.sleep(3.0)
        aim = 0.0                            # rad the drive still has to turn left to head along the line
        if opts.align is not None:
            off = align(rig, car, root, opts.align / 100.0, True, say)
            if off is None:
                return
            aim = -off
        rig.point(0.0)
        if opts.meet:
            import stop_map as sm
            from explore_map import Mapper
            sm.init()
            mapper = Mapper(tuple(float(v) for v in rig.arena["arena_size_m"]))
            done, dyaw, why = car.slide("forward", d, (sm.BODY[0] / 2.0, sm.BODY[1] / 2.0))
            met = car.track
            samples += [dict(t=round(t, 3), pitch=p, x=round(x, 4), z=round(z, 4)) for t, x, z, p in met.samples]
            say(f"drove {done * 100:.1f} cm (timed); STOPPED: {why}; IMU way: {met.text()}")
            if why and why.startswith("a slope"):
                back, dyaw2 = car.back_to_floor(met.x)
                say(f"backed {back * 100:.1f} cm; heading change {math.degrees(dyaw):+.1f} then {math.degrees(dyaw2):+.1f} deg")
                if before:
                    n = mapper.drove_tilted((before["x"], before["y"], before["yaw"]), before["yaw"] + dyaw / 2.0, met, sm.BODY[1])
                    ys = mapper.grid.y[mapper.ramp_mask]
                    say(f"{n} cells marked ramp" + (f", y {ys.min() * 100:.0f} .. {ys.max() * 100:.0f} cm" if n else ""))
            att = stand(car, rig)
            after = rig.csi(root, "end")["joint"]
            tilt = imu_tilt(att["acc_g"]) if att else (float("nan"),) * 2
            say(f"after: {pose_text(after)}; IMU pitch {tilt[0]:+.1f} roll {tilt[1]:+.1f} deg")
            return
        ran, why, turned, track = drive(rig, car, d, aim, samples, opts.back, opts.over, opts.roll_stop, opts.pitch_stop, opts.sonic_stop)
        say(f"drove {ran:.1f} s" + (f"; STOPPED: {why}" if why else "") + f"; the gyro's heading change {turned:+.1f} deg")
        if samples:
            p = np.array([q["pitch"] for q in samples])
            r = np.array([q["roll"] for q in samples])
            say(f"IMU way: {track.text()}")
            say(f"during the drive: pitch {p.min():+.1f} .. {p.max():+.1f} deg, roll {r.min():+.1f} .. {r.max():+.1f} deg "
                f"({len(samples)} IMU samples)")
        att = stand(car, rig)
        after = rig.csi(root, "end")["joint"]
        tilt = imu_tilt(att["acc_g"]) if att else None
        say(f"after: {pose_text(after)}; IMU pitch {tilt[0]:+.1f} roll {tilt[1]:+.1f} deg" if tilt else f"after: {pose_text(after)}")
        if before and after:
            dx, dy = after["x"] - before["x"], after["y"] - before["y"]
            yaw = before["yaw"]
            along = dx * math.cos(yaw) + dy * math.sin(yaw)
            side = -dx * math.sin(yaw) + dy * math.cos(yaw)
            dyaw = math.degrees((after["yaw"] - yaw + math.pi) % (2 * math.pi) - math.pi)
            say(f"tags: moved {along * 100:+.1f} cm along the start heading (asked {sign * opts.dist:+.0f}), "
                f"{side * 100:+.1f} cm to the left of it; heading {dyaw:+.1f} deg")
    except KeyboardInterrupt:
        say("Ctrl+C: stopped")
    finally:
        if car is not None:
            car.stop()
        (root / "imu.json").write_text(json.dumps(samples) + "\n", encoding="utf-8")
        if car is not None:
            car.close()
        rig.close()
        say(f"saved in {root}")


if __name__ == "__main__":
    main()
