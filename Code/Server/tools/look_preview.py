#!/usr/bin/env python3
"""What the sweep going on now has seen so far, for the window only: the map itself takes a stop in as a whole, once its pose is
known from all its tags. live_view.Live starts this as a process of its own, at low priority, so that it can neither slow nor
stop the driving program; it reads the run's live.json ("look": the stop's folder, the pictures it has, the pose and the tilt)
and those pictures, and writes <stop>/preview.png (a px per cell, top row = far y; 0 nothing, 1 floor, 2 something stands).

    python3 tools/look_preview.py route_follow_debug/scene/explore-... <pid of the driving program>
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import cv2  # noqa: E402

import stop_map as sm  # noqa: E402
from live_view import replace  # noqa: E402


class Preview:
    """One stop's pictures, one after the other."""

    def __init__(self, root: Path, look: dict):
        self.folder, self.pose, self.tilt = root / look["place"], tuple(look["pose"]), tuple(look["tilt"])
        self.grid, self.done, self.imgs = sm.Grid(), set(), []
        self.free, self.occ = self.grid.empty(), self.grid.empty()
        for cam, _floor in sm.CAMS.values():
            cam.memory = ((0.0, 0.0), 150.0)             # as stop_map.sense: each stop on its own
        self.add("front", "front_start.jpg", 0.0)

    def add(self, camera: str, name: str, pan: float) -> None:
        cam, floor = sm.CAMS[camera]
        img = cv2.imread(str(self.folder / name))
        if img is None:
            return
        if camera == "gimbal":
            self.imgs.append(img)
            cam.floor_reference(self.imgs)
        free, occ = sm.camera_view(self.grid, cam, floor, img, pan, self.tilt, self.pose, sm.TRUST_M[camera])
        self.free |= free
        self.occ |= occ

    def update(self, pans) -> bool:
        """The pictures it has not had yet; True when there were any."""
        new = [p for p in pans if p not in self.done]
        for pan in new:
            self.done.add(pan)
            self.add("gimbal", f"gimbal_pan{pan:+04.0f}.jpg", pan)
        return bool(new)

    def write(self) -> None:
        out = self.free.copy()
        out[self.occ > 0] = 2
        replace(self.folder / "preview.png", cv2.imencode(".png", out[::-1])[1].tobytes())


def main() -> None:
    root, pid = Path(sys.argv[1]), int(sys.argv[2])
    os.nice(10)
    cv2.setNumThreads(1)
    sm.init()
    stamp, now = None, None
    while Path(f"/proc/{pid}").exists():
        time.sleep(0.1)
        try:
            t = (root / "live.json").stat().st_mtime_ns
            if t == stamp:
                continue
            stamp, s = t, json.loads((root / "live.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if s["over"]:
            break
        look = s.get("look")
        if not look:
            continue
        try:
            if now is None or now.folder.name != look["place"]:
                now = Preview(root, look)
                now.write()
            if now.update(look["pans"]):
                now.write()
        except Exception as exc:  # noqa: BLE001
            print(f"look preview: {exc!r}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
