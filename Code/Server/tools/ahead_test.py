#!/usr/bin/env python3
"""The car put in front of things by hand: does it tell a slope from an obstacle (tools/ahead.py)?

    python3 tools/ahead_test.py                 # judges only, no wheel turns
    python3 tools/ahead_test.py --arm           # where it says "slope?": drives on until the IMU proves it, and back down
    python3 tools/ahead_test.py --arm --places ramp-end

Places, in order: ramp-end, ramp-side, block, floor. One beep = it begins (do not touch), two = done, put it at the next. At
"floor" (nothing within 60 cm ahead), with --arm, it drives as if a slope began 5 cm before the nose: the nose does not rise,
so it must stop after about 16 cm and come back. Writes route_follow_debug/ahead-<time>/.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2

SERVER = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(SERVER), str(SERVER / "tools")]
import foot_cam as fc  # noqa: E402
from ahead import DRIVE_OFF_DEG, climb, look_ahead  # noqa: E402
from explore_map import MIN_BATTERY_V, Car, stand  # noqa: E402
from ramp_track import LEVEL_DEG  # noqa: E402
from scene_capture import Rig  # noqa: E402
from sonic_tilt_test import wait_placed  # noqa: E402

OUT = SERVER / "route_follow_debug"
PRETEND_GAP_M = 0.05
FLOOR_CLEAR_CM = 60.0
WANT = {"ramp-end": "slope?", "ramp-side": "obstacle", "block": "obstacle", "floor": "nothing"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", action="store_true", help="really drive where it says slope? (and at floor)")
    ap.add_argument("--places", nargs="+", default=list(WANT), choices=list(WANT))
    ap.add_argument("--still", type=float, default=6.0, help="s the car must stand still before it begins")
    ap.add_argument("--now", action="store_true", help="the car already stands at the first place")
    opts = ap.parse_args()
    from buzzer import Buzzer
    from safe_surround_cruise import read_battery_voltage
    root = OUT / ("ahead-" + time.strftime("%Y%m%d-%H%M%S"))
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

    rig = car = None
    results = []
    say("command: " + " ".join(sys.argv))
    try:
        rig = Rig(15.0)
        car = Car(rig, opts.arm)
        half = tuple(float(v) / 2.0 for v in rig.car.get("body_m", (0.275, 0.17)))
        fcam = fc.FootCamera(rig.car, "front")
        for place in opts.places:
            if not (opts.now and place == opts.places[0]):
                say(f"{place}: put the car there ...")
                wait_placed(car.imu, opts.still, say)
            beep(1)
            t0 = time.monotonic()
            att = stand(car, rig)
            r = look_ahead(rig, fcam)
            cv2.imwrite(str(root / f"{place}_front.jpg"), r.pop("picture"), [cv2.IMWRITE_JPEG_QUALITY, 95])
            f = r["foot"]
            if f is not None and f["foot_m"] is not None:
                say(f"  foot line {(f['foot_m'] - half[0]) * 100:.1f} cm before the nose, {f['off_deg']:+.1f} deg off square, "
                    f"{f['from_m'] * 100:+.0f} .. {f['to_m'] * 100:+.0f} cm across (rms {f['rms_m'] * 1000:.0f} mm)")
            good = "as it should be" if r["verdict"] == WANT[place] else f"WRONG, should be {WANT[place]}"
            say(f"  {place}: {r['verdict'].upper()}: {r['why']}; {good} ({time.monotonic() - t0:.0f} s)")
            if "tilt_stopped" in r:
                say(f"  the tilt servo: {r['tilt_stopped']}")
            drive = None
            if opts.arm and (r["verdict"] == "slope?" or (place == "floor" and r["verdict"] == "nothing")):
                v = read_battery_voltage()
                level = att is not None and abs(att["pitch_deg"]) <= LEVEL_DEG
                rig.point(0.0)
                time.sleep(1.0)
                ahead_cm = rig.sonar.read(time.monotonic(), 0.5)
                if v is None or v < MIN_BATTERY_V:
                    say(f"  no drive: battery {v} V")
                elif not level:
                    say("  no drive: the car does not stand level")
                elif place != "floor" and abs(f["off_deg"]) > DRIVE_OFF_DEG:
                    say(f"  no drive: {f['off_deg']:+.1f} deg off square")
                elif ahead_cm is None or (place == "floor" and ahead_cm < FLOOR_CLEAR_CM):
                    say(f"  no drive: the ultrasonic reads {ahead_cm} cm ahead")
                else:
                    drive = climb(car, half[0] + PRETEND_GAP_M if place == "floor" else f["foot_m"], half)
                    ok = drive["slope"] == (place == "ramp-end")
                    say(f"  drove {drive['drove_m'] * 100:.1f} cm, stopped: {drive['why']}; pitch up to {drive['pitch_deg']:+.1f} deg; "
                        f"backed {drive['backed_m'] * 100:.1f} cm => " + ("IT IS A SLOPE" if drive["slope"] else "NO SLOPE")
                        + (", as it should be" if ok else ", WRONG"))
            results.append(dict(place=place, imu=att, drive=drive, **r))
            (root / "results.json").write_text(json.dumps(results, default=float) + "\n", encoding="utf-8")
            beep(2)
        say("all places done")
    except KeyboardInterrupt:
        say("Ctrl+C: stopped")
    finally:
        if car is not None:
            car.stop()
        buzzer.set_state(False)
        buzzer.close()
        if car is not None:
            car.close()
        if rig is not None:
            rig.close()
        say(f"saved in {root}")


if __name__ == "__main__":
    main()
