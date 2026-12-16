#!/usr/bin/env python3
"""The left and right USB cameras' view of the wall tags at poses the car finds by itself (no ruler).

    python3 tools/side_survey.py cal3 --arm        # the arena must be EMPTY; about 10 min
    python3 tools/solve_mounts.py cal2+cal3 left right

The drive is gimbal_survey.py --walls: from the middle, for each of four headings (set there by the front and rear
cameras' tags, then held by the gyro), the car drives until the ultrasonic reads 22 cm to the wall ahead, then
sideways until it reads 22 cm to the wall on one side, later the other side: 8 poses near two walls each, the
position from the two echoes (about 1 cm) and the heading from the gyro. The tags hang 32-38 cm from the corners, so
there the side camera on the wall's side sees one close by, the other side camera the far wall. In the middle, at each
heading, it also records (pose from the front and rear cameras' tags): 12 poses in all.

The USB bus drops out when the 3 USB cameras stream while the gimbal turns (2026-11-09), and the ultrasonic is on the
gimbal: so the side cameras are opened only once the gimbal stands still at a pose, and closed before it turns again.
Saves route_follow_debug/survey/<label>/NN_x_y_h/ obs.json (the format of static_survey.py) and left.jpg, right.jpg.
"""
import sys
import time
from pathlib import Path

import cv2

SERVER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SERVER))
sys.path.insert(0, str(SERVER / "tools"))
from aruco_localizer import load_json  # noqa: E402
from gimbal_survey import walls  # noqa: E402
from static_survey import FLUSH_S, WARMUP_S, fresh_read, tags_json, usb_path  # noqa: E402

SIDES = ("left", "right")
FRAMES = 3


def record(car, point, folder: Path, obs: dict) -> None:
    """Gimbal still, the side cameras open, FRAMES pictures each, closed again."""
    import json

    point(0.0)
    time.sleep(0.8)                                  # the gimbal has arrived and stays there
    folder.mkdir(parents=True, exist_ok=True)
    hardware = load_json(SERVER / "camera_hardware.json")
    loc = car.localizer
    obs["cameras"] = {}
    caps = {}
    try:
        for name in SIDES:
            cap = cv2.VideoCapture(str(usb_path(hardware[name]["usb_bus"])), cv2.CAP_V4L2)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            if cap.isOpened():
                caps[name] = cap
            else:
                print(f"  WARNING: {name} camera did not open", flush=True)
        for cap in caps.values():
            fresh_read(cap, WARMUP_S)
        for name, cap in caps.items():
            entry, seen = {"size": [640, 480], "frames": []}, set()
            fresh_read(cap, FLUSH_S)
            for i in range(FRAMES):
                ok, frame = cap.read()
                if not ok:
                    continue
                if i == 0:
                    cv2.imwrite(str(folder / f"{name}.jpg"), frame)
                found, _fx = loc.detect(name, cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
                entry["frames"].append(tags_json(found))
                seen.update(int(t) for t in found)
                time.sleep(0.2)
            obs["cameras"][name] = entry
            print(f"  {name:5s} camera: tags {sorted(seen) or '-'}", flush=True)
    finally:
        for cap in caps.values():
            cap.release()
    time.sleep(0.3)                                  # closed before the gimbal turns again
    (folder / "obs.json").write_text(json.dumps(obs) + "\n")
    print(f"  saved {folder.name}", flush=True)


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if "--arm" not in sys.argv:
        print(__doc__)
        print("add --arm to drive (the arena must be empty)")
        return
    label = args[0] if args else time.strftime("side-%Y%m%d-%H%M")
    walls(label, at_pose=record, at_middle=record, next_step="solve_mounts.py cal2+{label} left right")


if __name__ == "__main__":
    main()
