#!/usr/bin/env python3
"""Hand the front and rear CSI cameras to ROS: grab them on the Pi, put the latest frames in shared memory.

The ROS container has no Raspberry Pi libcamera (CSI cameras on the Pi 5 need it); the Pi has it. This grabs the cameras
with aruco_localizer.CsiGrabber, the reader the car's tools use (picamera2, the IMX219's full field of view scaled to
1280 x 960, auto exposure and white balance), and writes each new frame to /dev/shm/car_csi_<name> (csi_shm.py); the
container's csi_camera_node publishes it as /camera/<name>/image_raw. ros2/run.sh starts this with the car's launch.

While it runs, the car's own tools cannot open these cameras (a camera has one owner), as with the ROS nodes.

    python3 tools/csi_bridge.py                       # front and rear, 1280 x 960
    python3 tools/csi_bridge.py --cameras front --max-fps 10
    python3 tools/csi_bridge.py --pace-fps 4          # what ros2/run.sh starts: 4 pictures a second, the camera's exposure
"""
from __future__ import annotations

import argparse
import json
import signal
import sys
import time
from pathlib import Path

SERVER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SERVER))

from aruco_localizer import CsiGrabber   # noqa: E402
from csi_shm import ShmFrameWriter       # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cameras", default="front,rear", help="comma separated: front, rear")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=960)
    ap.add_argument("--max-fps", type=float, default=None, help="cap the cameras' rate (default: their own)")
    ap.add_argument("--pace-fps", type=float, default=None,
                    help="take only this many pictures a second off each camera, which keeps its own rate and exposure "
                         "(default: every one)")
    args = ap.parse_args()

    mounts = json.loads((SERVER / "car_nav.json").read_text(encoding="utf-8"))["camera_mounts"]
    names = [n.strip() for n in args.cameras.split(",") if n.strip()]
    for n in names:
        if n not in ("front", "rear"):
            sys.exit(f"--cameras: front and/or rear, not {n!r}")
    grabbers = {n: CsiGrabber(n, int(mounts[n]["camera_num"]), args.width, args.height, args.max_fps,
                             args.pace_fps).start()
                for n in names}
    writers = {n: ShmFrameWriter(n, args.height, args.width) for n in names}
    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    signal.signal(signal.SIGINT, lambda *_: stop.append(1))
    print(f"csi_bridge: {', '.join(names)} {args.width}x{args.height} -> /dev/shm/car_csi_*", flush=True)

    last = {n: 0.0 for n in names}
    counts = {n: 0 for n in names}
    report = time.monotonic() + 10.0
    try:
        while not stop:
            for n, g in grabbers.items():
                frame, stamp = g.latest()
                if frame is not None and stamp != last[n]:
                    if frame.shape[:2] != (args.height, args.width):
                        continue
                    writers[n].write(frame, stamp)
                    last[n] = stamp
                    counts[n] += 1
            if time.monotonic() > report:
                rates = ", ".join(f"{n} {counts[n] / 10.0:.1f}/s" + (f" ({grabbers[n].error})" if not counts[n]
                                                                       and grabbers[n].error else "") for n in names)
                print(f"csi_bridge: {rates}", flush=True)
                counts = {n: 0 for n in names}
                report += 10.0
            time.sleep(0.005)
    finally:
        for g in grabbers.values():
            g.close()
        for w in writers.values():
            w.close()


if __name__ == "__main__":
    main()
