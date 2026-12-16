#!/usr/bin/env python3
"""Does the ultrasonic, tilted down, tell a slope from an upright face? Standing measurements only: no wheel turns.

    python3 tools/sonic_tilt_test.py                       # three places: ramp-end, ramp-side, floor, in that order
    python3 tools/sonic_tilt_test.py --places ramp-end     # only these

Put the car at each place by hand. The IMU notices it being moved, and once it has stood still for --still seconds the
program measures by itself: one beep = measuring, do not touch; two beeps = done, put it at the next place.

At each place: front/rear pictures, the gimbal's pictures and echoes at PANS (scene_capture), then straight ahead the
ultrasonic at each of DOWN_DEG, then level again. The tilt servo goes in small steps and every 5 deg the picture must
have moved up by about as much: if it did not (servo blocked, cable caught, wrong way) it goes no further and returns.
The camera is calibrated at the level tilt, so how far the picture is off after coming back is measured too, both
straight back and coming back from above.

Writes route_follow_debug/sonic_tilt-<time>/<place>/ (obs.json, pictures, tilt.json) and console.log.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

SERVER = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(SERVER), str(SERVER / "tools")]
from ahead import ABOVE_DEG, Tilt, picture_shift  # noqa: E402
from aruco_localizer import imu_tilt  # noqa: E402
from explore_map import Car  # noqa: E402
from scene_capture import SONIC_FRESH_S, Rig, pose_text  # noqa: E402

OUT = SERVER / "route_follow_debug"
PANS = [-90.0, -30.0, -15.0, 0.0, 15.0, 30.0, 60.0, 90.0]
DOWN_DEG = [0, 10, 15]    # 15 -> 20 moved the picture only 13 of 41 px (2026-12-07): something stops it at about 16
READS = 12
MOVING_DPS, MOVING_G = 8.0, 0.06     # the IMU past either: the car is being handled


def wait_placed(imu, still_s: float, say, limit_s: float = 1200.0) -> None:
    """Until the car has been handled and then stood still for still_s."""
    handled, calm, end = False, time.monotonic(), time.monotonic() + limit_s
    while time.monotonic() < end:
        s, now = imu.latest(), time.monotonic()
        if s is None or now - s.t > 1.0:
            calm = now
        elif (np.linalg.norm(s.gyro_dps) > MOVING_DPS or abs(np.linalg.norm(s.acc_g) - 1.0) > MOVING_G):
            if not handled:
                say("  the car is being moved")
            handled, calm = True, now
        elif handled and now - calm >= still_s:
            return
        time.sleep(0.01)
    raise SystemExit("the car was not put down within 20 minutes")


def tilt_sweep(rig: Rig, folder: Path, say) -> dict:
    tilt = Tilt(rig)
    out = dict(looks=[], stopped=None)
    rig.point(0.0)
    tilt.home()
    level = tilt.picture()
    cv2.imwrite(str(folder / "tilt_level.jpg"), level, [cv2.IMWRITE_JPEG_QUALITY, 95])
    try:
        for down in DOWN_DEG:
            out["stopped"] = tilt.lower_to(down)
            if out["stopped"]:
                say("  STOPPED: " + out["stopped"])
                break
            arrived = time.monotonic()
            cv2.imwrite(str(folder / f"tilt_down{down:02d}.jpg"), tilt.picture(), [cv2.IMWRITE_JPEG_QUALITY, 95])
            time.sleep(max(0.0, arrived + SONIC_FRESH_S - time.monotonic()))
            reads = []
            for _ in range(READS):
                reads.append(rig.sonar.read(time.monotonic(), 0.5))
                time.sleep(0.15)
            got = [r for r in reads if r is not None]
            out["looks"].append(dict(down_deg=down, sonic_cm=reads))
            say(f"  {down:2d} deg down: " + (f"{np.median(got):6.1f} cm ({min(got):.1f} .. {max(got):.1f}), " if got else "no echo, ")
                + f"{len(got)}/{READS} readings")
        for name, via in (("straight back", 0), ("from above", -ABOVE_DEG)):
            tilt.to(via)
            tilt.to(0)
            dx, dy, n = picture_shift(level, tilt.picture())
            out["steps"] = tilt.steps
            out[name.replace(" ", "_")] = dict(dx_px=dx, dy_px=dy, corners=n, pitch_deg=dy / tilt.px_per_deg)
            say(f"  level again, {name}: the picture is {dx:+.1f}, {dy:+.1f} px off = {dy / tilt.px_per_deg:+.2f} deg of tilt ({n} corners)")
    finally:
        tilt.home()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--places", nargs="+", default=["ramp-end", "ramp-side", "floor"])
    ap.add_argument("--still", type=float, default=6.0, help="s the car must stand still before it measures")
    ap.add_argument("--now", action="store_true", help="the car already stands at the first place: do not wait for it to be moved")
    opts = ap.parse_args()
    from buzzer import Buzzer
    from imu import Gy95t
    root = OUT / ("sonic_tilt-" + time.strftime("%Y%m%d-%H%M%S"))
    root.mkdir(parents=True)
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

    rig = imu = None
    try:
        rig = Rig(15.0)
        imu = Gy95t(rig.car["imu"].get("port")).start()
        for place in opts.places:
            if opts.now and place == opts.places[0]:
                say(f"{place}: the car stands there")
                time.sleep(1.0)
            else:
                say(f"{place}: put the car there ...")
                wait_placed(imu, opts.still, say)
            beep(1)
            folder = root / place
            folder.mkdir()
            att = Car.attitude(SimpleNamespace(imu=imu))
            rig.tilt = imu_tilt(att["acc_g"]) if att else None
            obs = rig.capture(folder, PANS)
            obs["imu"] = att
            (folder / "obs.json").write_text(json.dumps(obs) + "\n", encoding="utf-8")
            say(f"  {pose_text(obs['start']['joint'])}; " + ", ".join(
                f"{p}: {np.median(v['sonic_cm']):.0f}" for p, v in obs["pans"].items() if v["sonic_cm"]) + " cm")
            (folder / "tilt.json").write_text(json.dumps(tilt_sweep(rig, folder, say)) + "\n", encoding="utf-8")
            beep(2)
        say("all places done")
    except KeyboardInterrupt:
        say("Ctrl+C: stopped")
    finally:
        buzzer.set_state(False)
        buzzer.close()
        if imu is not None:
            imu.close()
        if rig is not None:
            rig.close()
        say(f"saved in {root}")


if __name__ == "__main__":
    main()
