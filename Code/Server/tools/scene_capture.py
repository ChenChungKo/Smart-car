#!/usr/bin/env python3
"""Standing captures among blocks, for judging offline how far the cameras can say "the floor is free".

    python3 tools/scene_capture.py A            # layout A: Enter at each place the car is put, q to finish
    python3 tools/scene_capture.py A --step 15  # coarser sweep (default 10 deg)
    python3 tools/scene_capture.py A --once     # capture the place the car is at now, keep it, and stop

Nothing drives. For each layout of blocks:
  1. Take one phone photo of the arena from straight above (several arena tags in it) and copy it into
     route_follow_debug/scene/<layout>/overhead/ : it gives where the blocks really are.
  2. Put the car by hand at 10-12 places (open floor, next to blocks, next to walls), press Enter at each.
     Do not touch the car while it captures (about 40 s).

At every place it saves route_follow_debug/scene/<layout>/NN/:
  front_start.jpg rear_start.jpg   the CSI cameras (1280x960; they are fixed on the car, so once is enough)
  gimbal_pan+NNN.jpg               the gimbal camera (640x480) at every pan from -90 (right) to +90 (left)
  front_end.jpg rear_end.jpg       again after the sweep: the car must not have moved
  obs.json                         per pan the ultrasonic readings (it turns with the gimbal) and the gimbal's tags;
                                   the car pose from the front+rear tags (start and end) and from each gimbal picture;
                                   how alike two frames taken a moment apart are (a camera that sends a broken frame
                                   is caught here: the car stands, so they must be nearly the same); the battery;
                                   the mounts from car_nav.json at that time.
It prints whether the poses agree. Exposure and white balance are the cameras' automatic ones.
Nothing else may be using the cameras (close the 車上 IMU viewer first). Only the gimbal, front and rear cameras are
opened, never the side USB cameras.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

SERVER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SERVER))
sys.path.insert(0, str(SERVER / "tools"))
from aruco_localizer import ArucoLocalizer, CAR_PATH, MAP_PATH, load_json, open_grabbers  # noqa: E402
from foot_cam import GimbalFeed  # noqa: E402
from gimbal_mount import car_T_camera  # noqa: E402
from static_survey import tags_json  # noqa: E402

OUT = SERVER / "route_follow_debug" / "scene"
SETTLE_S = 0.35            # after the pan servo has arrived (standing: no hurry; the picture must not be smeared)
TRAVEL_S_PER_DEG = 0.14 / 60.0
SONIC_READS = 3
SONIC_FRESH_S = 1.0        # a reading is the median of the last few echoes (SafetySensors: 3), so after a pan it still holds the last
                           # direction. capture() counts the new echoes and waits this long at most; others wait this long
SAME_FRAME = 6.0           # mean |difference| (grey levels, 160x120) above which two frames of a standing car disagree
FRAME_TRIES = 3
MOVED_PX = 2.0             # the start and end pictures of a fixed CSI camera shifted by more: the car was touched


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def difference(a: np.ndarray, b: np.ndarray) -> float:
    small = lambda f: cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (160, 120), interpolation=cv2.INTER_AREA).astype(np.float32)
    return float(np.mean(np.abs(small(a) - small(b))))


def shift_px(a: np.ndarray, b: np.ndarray) -> float:
    """How far a standing camera's picture moved between two frames (px). People walking by change little of it;
    the tag pose with only one or two far tags wanders 1-2 cm without any move, so this is the check."""
    g = lambda f: cv2.GaussianBlur(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float64), (0, 0), 2)
    (dx, dy), _resp = cv2.phaseCorrelate(g(a), g(b))
    return float(math.hypot(dx, dy))


def csi_fresh(grabber, after: float, timeout: float = 3.0) -> np.ndarray:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        frame, stamp = grabber.latest()
        if frame is not None and stamp > after:
            return frame.copy()
        time.sleep(0.02)
    raise RuntimeError(f"{grabber.name} camera gave no fresh frame ({grabber.error or 'timeout'})")


def steady_pair(fresh) -> tuple[np.ndarray, float, int]:
    """Two frames a moment apart that agree; returns the second, their difference and the tries it took."""
    diff = math.inf
    for attempt in range(1, FRAME_TRIES + 1):
        a = fresh(time.monotonic())
        b = fresh(time.monotonic())
        diff = difference(a, b)
        if diff <= SAME_FRAME:
            return b, diff, attempt
    return b, diff, FRAME_TRIES


def pose_of(joint) -> dict | None:
    if joint is None:
        return None
    return dict(x=joint.x, y=joint.y, yaw=joint.yaw, rms_px=joint.rms_px,
                tags=sorted({f"{f.camera}:{f.tag_id}" for f in joint.fixes}), nearest_m=min(f.distance for f in joint.fixes))


def pose_text(p: dict | None) -> str:
    if p is None:
        return "no pose"
    return f"x={p['x'] * 100:5.1f} y={p['y'] * 100:5.1f} cm  h={math.degrees(p['yaw']):+6.1f} deg  ({len(p['tags'])} tags)"


class Sonar(threading.Thread):
    """The ultrasonic read all the time on one thread (with nothing in range a read can wait for ever, and two threads
    must not read it at once). A reading counts only if it began after the moment asked for."""

    def __init__(self, sensors):
        super().__init__(daemon=True)
        self.sensors = sensors
        self.latest = (0.0, None)
        self.halt = threading.Event()
        self.start()

    def run(self) -> None:
        while not self.halt.is_set():
            began = time.monotonic()
            try:
                value = self.sensors.read_sonic()
            except Exception:  # noqa: BLE001
                value = None
            self.latest = (began, value)
            time.sleep(0.005)

    def read(self, after: float, timeout: float) -> float | None:
        """cm of a reading begun after `after`; None: no echo, or none within the timeout."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            began, value = self.latest
            if began >= after:
                return None if value is None else float(value)
            time.sleep(0.005)
        return None


class Rig:
    def __init__(self, step: float):
        import wheel_guard
        wheel_guard.refuse()                      # ROS 2 or another program has the car: say so before opening anything
        self.arena, self.car = load_json(MAP_PATH), load_json(CAR_PATH)
        self.gimbal_model = self.car.get("gimbal_tags")
        if self.gimbal_model is None:
            raise SystemExit("car_nav.json has no gimbal_tags (tools/solve_gimbal.py)")
        self.pans = [float(p) for p in np.arange(-90.0, 90.0 + 1e-6, step)]
        self.loc = ArucoLocalizer(self.arena, self.car)
        self.tilt = None   # the car's (nose up, right side up) degrees from an IMU, set by the caller: the CSI fits stand it so
        self.progress = None   # called with (folder, obs) during capture(), for a window (live_view.Live.looked)
        self.loc.kd("gimbal", 640, 480)
        from safe_surround_cruise import SafetySensors
        from servo import Servo, load_gimbal_home, load_left_90_pan, load_right_90_pan
        self.servo = Servo()                      # puts pan and tilt at gimbal_home.json
        self.home, _tilt = load_gimbal_home()
        self.right90, self.left90 = load_right_90_pan(self.home), load_left_90_pan()
        self.sensors = SafetySensors(SimpleNamespace(no_ir=True, no_sonic=False, active_high=False))
        self.sonar = Sonar(self.sensors)
        self.feed = GimbalFeed().start()
        self.grabbers = open_grabbers(self.car, 1280, 960, rear=True)
        try:
            self.feed.wait_ready()
        except RuntimeError as exc:
            raise SystemExit(f"{exc}: is another program (the 車上 IMU viewer) using the gimbal camera?")
        for g in self.grabbers.values():
            csi_fresh(g, 0.0, 8.0)
        self.pan_deg = None
        self.point(0.0)

    def point(self, pan: float) -> None:
        from servo import servo_pan_for_bearing
        before = self.pan_deg
        for attempt in range(8):        # the servo driver sometimes answers "Resource temporarily unavailable"
            try:
                self.servo.set_pan(servo_pan_for_bearing(self.home, self.right90, pan, self.left90))
                break
            except BlockingIOError:
                time.sleep(0.05 * (attempt + 1))
        travel = abs(pan - before) if before is not None else 180.0
        time.sleep(0.12 + travel * TRAVEL_S_PER_DEG)
        self.echoes_before = self.sensors.sonic.sensor.echoes          # from here on they come from the new direction
        time.sleep(SETTLE_S)
        self.pan_deg = pan

    def gimbal_fixes(self, frame, pan: float) -> list:
        name = f"gimbal{pan:+.1f}"
        if name not in self.loc.cam_T_car:
            self.loc.base_kd[name] = self.loc.base_kd["gimbal"]
            self.loc.cam_T_car[name] = np.linalg.inv(car_T_camera(self.gimbal_model, pan))
        return [f for f in self.loc.observe(name, frame)[0] if f.usable]

    def csi(self, folder: Path, when: str, before: dict | None = None) -> dict:
        """Front and rear pictures (each the second of an agreeing pair) and their joint tag pose; with `before` (the
        start pictures) also how far each picture shifted since."""
        out, fixes = {}, []
        for name, g in self.grabbers.items():
            frame, diff, tries = steady_pair(lambda after, g=g: csi_fresh(g, after))
            cv2.imwrite(str(folder / f"{name}_{when}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            found, _fx = self.loc.detect(name, cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
            got = [f for f in self.loc.observe(name, frame)[0] if f.usable]
            fixes += got
            out[name] = dict(tags=tags_json(found), frame_diff=diff, tries=tries, pose=pose_of(self.loc.fuse(got, tilt=self.tilt)) if got else None)
            if before is not None and name in before:
                out[name]["shift_px"] = shift_px(before[name], frame)
            self.frames[name] = frame
        out["joint"] = pose_of(self.loc.fuse(fixes, tilt=self.tilt)) if fixes else None
        return out

    def sonic(self) -> list[float]:
        reads = [self.sonar.read(time.monotonic(), 0.5) for _ in range(SONIC_READS)]
        return [r for r in reads if r is not None]

    def sonic_here(self) -> list[float]:
        """The readings once they hold only echoes of the direction the gimbal stands in: as many new ones as a reading is made of,
        and one more, as the first may have been sent while it still turned. They come while it settles and the picture is
        taken; where few or none come back, SONIC_FRESH_S after that."""
        sonic, end = self.sensors.sonic, time.monotonic() + SONIC_FRESH_S
        while sonic.sensor.echoes <= self.echoes_before + sonic.queue_len and time.monotonic() < end:
            time.sleep(0.005)
        return self.sonic()

    def capture(self, folder: Path, pans=None) -> dict:
        """The sweep at `pans` (default all of self.pans), each pan's picture, echoes and tags; front and rear before and after."""
        folder.mkdir(parents=True, exist_ok=True)
        obs = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), pans={},
                   mounts=dict(front=self.car["camera_mounts"]["front"], rear=self.car["camera_mounts"]["rear"], gimbal_tags=self.gimbal_model))
        try:
            from safe_surround_cruise import read_battery_voltage
            obs["battery_v"] = read_battery_voltage()
        except Exception:  # noqa: BLE001
            obs["battery_v"] = None
        self.point(0.0)
        self.frames = {}
        obs["start"] = self.csi(folder, "start")
        start_frames = dict(self.frames)
        print(f"  front+rear at start: {pose_text(obs['start']['joint'])}", flush=True)
        if self.progress is not None:
            self.progress(folder, obs)
        for pan in (self.pans if pans is None else pans):
            self.point(pan)
            frame, diff, tries = steady_pair(self.feed.fresh)
            echo = self.sonic_here()
            cv2.imwrite(str(folder / f"gimbal_pan{pan:+04.0f}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            found, _fx = self.loc.detect("gimbal", cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
            fixes = self.gimbal_fixes(frame, pan)
            pose = pose_of(self.loc.fuse(fixes, tilt=self.tilt)) if fixes else None
            obs["pans"][f"{pan:+.0f}"] = dict(sonic_cm=echo, tags=tags_json(found), frame_diff=diff, tries=tries, pose=pose)
            flag = "" if diff <= SAME_FRAME else f"  FRAMES DISAGREE ({diff:.1f})"
            echo_txt = f"{np.median(echo):5.1f} cm" if echo else "no echo "
            print(f"  pan {pan:+4.0f}: sonic {echo_txt}  tags {sorted(found) or '-'}{flag}", flush=True)
            if self.progress is not None:
                self.progress(folder, obs)
        self.point(0.0)
        obs["end"] = self.csi(folder, "end", start_frames)
        obs["checks"] = self.checks(obs)
        (folder / "obs.json").write_text(json.dumps(obs) + "\n", encoding="utf-8")
        return obs

    @staticmethod
    def checks(obs: dict) -> dict:
        out = {}
        a, b = obs["start"]["joint"], obs["end"]["joint"]
        out["shift_px"] = {n: obs["end"][n]["shift_px"] for n in ("front", "rear") if "shift_px" in obs["end"].get(n, {})}
        if a and b:
            out["moved_cm"] = math.hypot(a["x"] - b["x"], a["y"] - b["y"]) * 100
            out["turned_deg"] = abs(math.degrees(wrap(a["yaw"] - b["yaw"])))
        g = [p["pose"] for p in obs["pans"].values() if p["pose"]]
        if g and a:
            ref = a["yaw"]
            out["gimbal_poses"] = len(g)
            out["gimbal_minus_csi_cm"] = [float(np.median([(p["x"] - a["x"]) * 100 for p in g])), float(np.median([(p["y"] - a["y"]) * 100 for p in g]))]
            out["gimbal_minus_csi_deg"] = float(np.median([math.degrees(wrap(p["yaw"] - ref)) for p in g]))
        out["bad_frames"] = [k for k, p in obs["pans"].items() if p["frame_diff"] > SAME_FRAME] + \
                            [f"{w}:{n}" for w in ("start", "end") for n in ("front", "rear") if obs[w][n]["frame_diff"] > SAME_FRAME]
        out["no_echo_pans"] = [k for k, p in obs["pans"].items() if not p["sonic_cm"]]
        return out

    def close(self) -> None:
        for g in self.grabbers.values():
            try:
                g.close()
            except Exception:  # noqa: BLE001
                pass
        self.feed.close()
        try:
            self.point(0.0)
            self.servo.release_gimbal()
        except Exception:  # noqa: BLE001
            pass
        self.sonar.halt.set()
        try:
            self.sensors.close()
        except Exception:  # noqa: BLE001
            pass


def report(c: dict) -> bool:
    """Prints the checks; True when the place should be captured again."""
    redo = False
    shifts = c.get("shift_px", {})
    moved = any(v > MOVED_PX for v in shifts.values())
    print("  start vs end pictures: " + ", ".join(f"{n} {v:.1f} px" for n, v in shifts.items()) + ("   THE CAR MOVED" if moved else "  ok"))
    redo |= moved
    if "moved_cm" in c:
        print(f"  start vs end tag pose (front+rear): {c['moved_cm']:.1f} cm, {c['turned_deg']:.1f} deg (wanders 1-2 cm with few far tags)")
    else:
        print("  front+rear gave no pose at start or end: the place is kept, but its pose has to come from the gimbal")
    if "gimbal_poses" in c:
        dx, dy = c["gimbal_minus_csi_cm"]
        print(f"  gimbal poses ({c['gimbal_poses']} pans) minus front+rear: dx {dx:+.1f} dy {dy:+.1f} cm, dh {c['gimbal_minus_csi_deg']:+.1f} deg (median)")
    if c["bad_frames"]:
        print(f"  frames that disagreed even after {FRAME_TRIES} tries: {c['bad_frames']}")
        redo = True
    return redo


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("layout", help="name of this arrangement of blocks, e.g. A")
    ap.add_argument("--step", type=float, default=10.0, help="gimbal pan step, deg")
    ap.add_argument("--once", action="store_true", help="capture where the car stands now, no questions, then stop")
    a = ap.parse_args()
    root = OUT / a.layout
    (root / "overhead").mkdir(parents=True, exist_ok=True)
    print(f"layout {a.layout}: put the phone photo from above into {root / 'overhead'}", flush=True)
    rig = Rig(a.step)
    try:
        while True:
            n = len([p for p in root.iterdir() if p.is_dir() and p.name.isdigit()])
            if not a.once:
                text = input(f"\nplace {n + 1:02d}: put the car, then Enter (q = finish) > ").strip().lower()
                if text in ("q", "quit"):
                    break
            folder = root / f"{n + 1:02d}"
            print(f"capturing {folder.name} ... do not touch the car", flush=True)
            t0 = time.monotonic()
            obs = rig.capture(folder)
            print(f"  {time.monotonic() - t0:.0f} s, battery {obs['battery_v']}")
            redo = report(obs["checks"])
            if a.once:
                if redo:
                    print(f"  kept as {folder.name}; delete that folder if it should not count")
                break
            if redo:
                again = input("  capture this place again? (Enter = yes, n = keep it) > ").strip().lower()
                if again != "n":
                    for f in folder.iterdir():
                        f.unlink()
                    folder.rmdir()
                    print("  removed; put the car back and press Enter")
    finally:
        rig.close()
    print(f"saved under {root}")


if __name__ == "__main__":
    main()
