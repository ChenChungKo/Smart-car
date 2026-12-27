#!/usr/bin/env python3
"""A window on the car's desktop (seen over VNC) that says what a driving program is doing: the map with the car, the way it is
going and the edges it knows; what the front and the gimbal camera see now; in words what it does and why.

The window is a process of its own, so that nothing about the desktop can stop the car's program: that one writes live.json,
live_map.png and the two cameras' pictures into its run's folder (class Live), the window only reads them. SHARED (in memory, 10
times a second) has the run's folder, the IMU and the motors: the car's IMU window (gy95t_viewer.py) shows all this itself, it
lets go of the IMU and the cameras while a driving program runs. Where that one is open, no other window opens.

Between two poses from the tags the window's car moves by the motors' commands and the gyro (Live._move), and what a sweep has
seen so far is drawn before the map has it (Live.preview, look_preview.py). Neither is used for driving.

    python3 tools/live_view.py route_follow_debug/scene/ramp_find-...       # the window alone, for a run (again)
"""
from __future__ import annotations

import json
import math
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

PID = Path("/tmp/car_live_view.pid")
SCALE = 4                 # px per map cell (1 cm)
PERIOD_S = 0.5
SHARED = Path("/dev/shm/car_live.json")
SHARED_S = 0.1
COAST_S = 0.5             # after the wheels have stopped the car may still turn a little
UP_SPEED, DOWN_SPEED = 0.69, 0.98      # up and down the ramp / on the floor: 9 drives over it (2026-12-07, 08), the end within 5 cm
SLOPE_DEG = 5.0                        # (until then the car was drawn 20 cm too far, half outside the arena)
RAMP_BGR = (200, 120, 0)


def viewer_open() -> bool:
    for d in Path("/proc").iterdir():
        try:
            if d.name.isdigit() and any(a.endswith(b"gy95t_viewer.py") for a in (d / "cmdline").read_bytes().split(b"\0")[1:3]):
                return True
        except OSError:
            pass
    return False


def replace(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".new")
    tmp.write_bytes(data)
    os.replace(tmp, path)


REASONS = (("stuck", "離東西太近，也沒有原路可退"), ("no way", "地圖上找不到過去的路"), ("battery", "電池電壓太低"), ("the battery", "電池電壓太低"),
           ("the car was not still", "量陀螺儀時車子在動"), ("slide", "移動途中被安全檢查擋下"), ("the turn", "轉向沒有轉到該到的角度"),
           ("not aligned", "對不準坡道"), ("it is not over", "沒有開過坡道"), ("not there after", "走了太多段還沒到"),
           ("no tags", "看不到定位標籤"), ("a ramp, but", "確認是坡道，但看不到它的兩端"))


def in_chinese(reason: str) -> str:
    if "no ultrasonic" in reason:
        return "超音波沒有資料（電池裝了嗎？S1 開了嗎？）"
    for start, text in REASONS:
        if reason.startswith(start):
            return text
    if "no tags" in reason:
        return "看不到定位標籤"
    if "put it at" in reason or "puts it at" in reason:
        return "定位結果和走過的距離對不起來"
    return reason


class Live:
    """The driving program's side. Everything here may fail without it."""

    def __init__(self, root: Path, rig=None, window: bool = True):
        self.root, self.rig = Path(root), rig
        self.state = dict(doing="", why="", events=[], pose=None, trail=[], path=[], goal=None, edges=[], since=time.time(), over=False, look=None)
        self.lock = threading.Lock()
        self.ended, self.car = False, None
        self.at, self.before = None, None        # the car's pose now as estimated for the window; the sample it was moved on from
        self.helper, self.lost = None, False
        try:
            signal.signal(signal.SIGINT, signal.default_int_handler)     # the IMU window's stop button, however this was started
        except ValueError:
            pass
        if window and not viewer_open():
            self.open_window()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def open_window(self) -> None:
        try:
            old = int(PID.read_text())
            if b"live_view.py" in Path(f"/proc/{old}/cmdline").read_bytes():
                os.kill(old, signal.SIGTERM)
        except (OSError, ValueError):
            pass
        env = dict(os.environ)
        env.setdefault("DISPLAY", ":0")
        env.setdefault("XAUTHORITY", str(Path.home() / ".Xauthority"))
        try:
            log = open(self.root / "live_view.log", "w")
            p = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), str(self.root)], env=env, stdout=log, stderr=log,
                                 stdin=subprocess.DEVNULL, start_new_session=True)
            PID.write_text(str(p.pid))
        except OSError as exc:
            print(f"no window: {exc}", flush=True)

    def doing(self, text: str, why: str | None = None) -> None:
        with self.lock:
            s = self.state
            if text != s["doing"]:
                s["since"] = time.time()
                s["events"] = (s["events"] + [time.strftime("%H:%M:%S  ") + text])[-200:]
            s["doing"] = text
            if why is not None:
                s["why"] = why

    def put(self, **values) -> None:
        with self.lock:
            self.state.update(values)
            if "pose" in values:
                self.at = values["pose"]

    def preview(self) -> None:
        """Show what a sweep has seen before the map has it: looked() from now on, and the process that works it out."""
        try:
            self.helper = subprocess.Popen([sys.executable, str(Path(__file__).with_name("look_preview.py")), str(self.root), str(os.getpid())],
                                           stdin=subprocess.DEVNULL, start_new_session=True)
            self.rig.progress = self.looked
        except OSError as exc:
            print(f"no preview: {exc!r}", flush=True)

    def looked(self, folder: Path, obs: dict) -> None:
        """scene_capture.Rig.capture, after its first pictures and after every pan (its picture is on the disk)."""
        try:
            with self.lock:
                look = self.state["look"]
                if look is None or look["place"] != folder.name:
                    q, pose = obs["start"]["joint"], self.state["pose"]
                    if q is not None:
                        pose = self.state["pose"] = self.at = (q["x"], q["y"], q["yaw"])
                    if pose is None:
                        return
                    look = dict(place=folder.name, pose=[float(v) for v in pose], tilt=[float(v) for v in self.rig.tilt or (0.0, 0.0)])
                self.state["look"] = dict(look, pans=[float(p) for p in obs["pans"]])
        except Exception as exc:  # noqa: BLE001
            print(f"live view: {exc!r}", flush=True)

    def _move(self) -> None:
        """self.at moved on by what the wheels were told and the gyro turned since the last call. Only for the window: after every
        move the program puts the pose it has from the tags."""
        car, t = self.car, time.monotonic()
        pwm, deg = [float(v) for v in car.pwm], car.imu.yaw_integral()[0]
        before, self.before = self.before, (t, pwm, deg, t if any(pwm) else self.before[3] if self.before else 0.0)
        if before is None or t - before[3] > COAST_S:      # it stands: the gyro's drift is not a turn
            return
        with self.lock:
            if self.at is None:
                return
            side = (-1.0, 1.0, 1.0, -1.0)
            fwd = [float(v) for v in car.fwd]
            ahead = car.vf * car.scale * sum(a * b for a, b in zip(before[1], fwd)) / sum(b * b for b in fwd)
            sample = car.imu.latest()
            climb = math.copysign(float(sample.rpy_deg[1]), ahead * float(sample.rpy_deg[1])) if sample is not None else 0.0      # > 0: uphill
            if abs(climb) > SLOPE_DEG:
                ahead *= (UP_SPEED if climb > 0 else DOWN_SPEED) * math.cos(math.radians(climb))
            left = car.strafe * sum(a * b for a, b in zip(before[1], side)) / 4.0 / float(car.motion.get("strafe_pwm", 1200))
            x, y, yaw = (float(v) for v in self.at)
            turned, dt = math.radians(deg - before[2] - car.gyro.bias_dps * (t - before[0])), t - before[0]
            a = yaw + turned / 2.0
            at = [x + (ahead * math.cos(a) - left * math.sin(a)) * dt, y + (ahead * math.sin(a) + left * math.cos(a)) * dt]
            yaw += turned
            if self.rig is not None:                 # the walls are solid: the body stays inside them
                (w, h), (c, s) = self.rig.car.get("body_m", (0.275, 0.17)), (abs(math.cos(yaw)), abs(math.sin(yaw)))
                for k, reach in enumerate(((w * c + h * s) / 2.0, (w * s + h * c) / 2.0)):
                    at[k] = min(max(at[k], reach), float(self.rig.arena["arena_size_m"][k]) - reach)
            self.at = (at[0], at[1], yaw)

    def map(self, mapper, occ=None) -> None:
        import cv2
        import numpy as np
        free, o, _ = mapper.classes()
        occ = o & mapper.inside if occ is None else occ
        img = np.full((*free.shape, 3), 205, np.uint8)
        img[free], img[occ], img[mapper.ramp_mask], img[~mapper.inside] = 254, 0, RAMP_BGR, (120, 120, 120)
        img = cv2.resize(img[::-1], None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_NEAREST)
        replace(self.root / "live_map.png", cv2.imencode(".png", img)[1].tobytes())
        self.put(look=None)                      # the map has it now

    def _write(self) -> None:
        with self.lock:
            data = json.dumps(self.state, default=float, ensure_ascii=False).encode()
        replace(self.root / "live.json", data)

    def _share(self) -> None:
        out = dict(t=time.time(), root=str(self.root), pid=os.getpid(), imu=None, pwm=None)
        if self.car is not None:
            out["pwm"] = self.car.pwm
            i = self.car.imu.latest()
            if i is not None and time.monotonic() - i.t < 0.5:
                # as the module sends it: what the IMU window makes its gauges from
                out["imu"] = dict(acc=[round(v * 2048) for v in i.acc_g], gyr=[round(v * 16.4) for v in i.gyro_dps], mag=[round(v * 1000) for v in i.mag_gauss],
                                  roll=i.rpy_deg[0], pitch=i.rpy_deg[1], yaw=i.rpy_deg[2], temp=i.temperature_c, level=i.mag_level)
                out["turned"], out["bias"] = self.car.imu.yaw_integral(), self.car.gyro.bias_dps
            try:
                self._move()
                out["at"] = self.at
            except Exception as exc:  # noqa: BLE001   the rest must go out: without it the IMU window takes the port back
                if not self.lost:
                    print(f"live view: {exc!r}", flush=True)
                self.lost = True
        replace(SHARED, json.dumps(out, default=float).encode())

    def _run(self) -> None:
        import cv2
        last = 0.0
        while not self.ended:
            try:
                self._share()
                if time.monotonic() - last < PERIOD_S:
                    time.sleep(SHARED_S)
                    continue
                last = time.monotonic()
                self._write()
                if self.rig is not None:
                    for name, grab in (("front", self.rig.grabbers["front"].latest), ("gimbal", self.rig.feed.latest)):
                        frame, _stamp = grab()
                        if frame is not None:
                            small = cv2.resize(frame, (400, 300), interpolation=cv2.INTER_AREA)
                            replace(self.root / f"live_{name}.jpg", cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes())
            except Exception as exc:  # noqa: BLE001
                print(f"live view: {exc!r}", flush=True)
                time.sleep(5.0)

    def close(self, text: str) -> None:
        self.doing(text)
        self.put(over=True, path=[], goal=None, look=None)
        self.ended = True
        self.thread.join(2.0)
        if self.helper is not None:
            self.helper.terminate()
        try:
            self._write()
        except OSError:
            pass

    def after(self, text: str, why: str = "", **values) -> None:
        """Once closed: what is worked out from the stored run is still shown in the windows."""
        self.doing(text, why)
        self.put(**values)
        try:
            self._write()
        except OSError:
            pass


def window(root: Path) -> None:
    import math
    import tkinter as tk
    from PIL import Image, ImageTk
    margin, cell, half = 0.15, 0.01, (0.1375, 0.085)
    font = "Droid Sans Fallback"
    tkroot = tk.Tk()
    tkroot.title("車子正在做什麼")
    tkroot.geometry("+10+40")
    tkroot.configure(bg="#202020")
    big = tk.Label(tkroot, text="等待程式 ...", font=(font, 20, "bold"), fg="#ffffff", bg="#202020", anchor="w")
    big.grid(row=0, column=0, columnspan=2, sticky="we", padx=10, pady=(6, 0))
    why = tk.Label(tkroot, text="", font=(font, 13), fg="#ffd060", bg="#202020", anchor="w", justify="left")
    why.grid(row=1, column=0, columnspan=2, sticky="we", padx=10, pady=(0, 4))
    canvas = tk.Canvas(tkroot, width=676, height=680, bg="#787878", highlightthickness=0)
    canvas.grid(row=2, column=0, rowspan=2, padx=(10, 5), pady=4)
    side = tk.Frame(tkroot, bg="#202020")
    side.grid(row=2, column=1, sticky="n", padx=(5, 10), pady=4)
    pics = {}
    for name, text in (("front", "前相機"), ("gimbal", "雲台相機")):
        tk.Label(side, text=text, font=(font, 11), fg="#bbbbbb", bg="#202020", anchor="w").pack(fill="x")
        pics[name] = tk.Label(side, bg="black")
        pics[name].pack()
    events = tk.Label(tkroot, text="", font=(font, 10), fg="#dddddd", bg="#202020", anchor="nw", justify="left", wraplength=400)
    events.grid(row=3, column=1, sticky="nwe", padx=(5, 10))
    tk.Label(tkroot, text="白：空地　黑：有東西　灰：還不知道　藍框：車子（箭頭是車頭）　綠線：接下來的路　綠邊：還要查的邊　紅邊：直立面　紫邊：查過，不是坡道　橘邊：坡道",
             font=(font, 10), fg="#bbbbbb", bg="#202020", anchor="w").grid(row=4, column=0, columnspan=2, sticky="we", padx=10, pady=(0, 6))
    keep, stamps = {}, {}

    def image(path: Path):
        try:
            t = path.stat().st_mtime_ns
            if stamps.get(path) != t:
                keep[path] = ImageTk.PhotoImage(Image.open(path).convert("RGB"))
                stamps[path] = t
        except (OSError, SyntaxError, ValueError):
            pass
        return keep.get(path)

    def tick() -> None:
        try:
            s = json.loads((root / "live.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            tkroot.after(500, tick)
            return
        big.config(text=s["doing"] + ("" if s["over"] else f"　({time.time() - s['since']:.0f} 秒)"), fg="#ff9090" if s["over"] else "#ffffff")
        why.config(text=s["why"])
        events.config(text="\n".join(s["events"][-9:][::-1]))
        for name, label in pics.items():
            img = image(root / f"live_{name}.jpg")
            if img is not None:
                label.config(image=img)
        m = image(root / "live_map.png")
        canvas.delete("all")
        if m is not None:
            canvas.create_image(0, 0, image=m, anchor="nw")
            high = m.height()
            k = SCALE / cell

            def P(x, y):
                return (x + margin) * k, high - (y + margin) * k
            if len(s["trail"]) > 1:
                canvas.create_line(*[v for p in s["trail"] for v in P(*p[:2])], fill="#7ab8ff", width=2)
            for e in s["edges"]:
                (x, y), yaw = e["foot"], e["yaw"]
                tx, ty = -0.085 * math.sin(yaw), 0.085 * math.cos(yaw)
                canvas.create_line(*P(x - tx, y - ty), *P(x + tx, y + ty), fill=e["colour"], width=6 if e.get("now") else 3, dash=(5, 3) if e.get("maybe") else None)
            if s["goal"]:
                x, y = P(*s["goal"][:2])
                canvas.create_oval(x - 8, y - 8, x + 8, y + 8, outline="#00a000", width=3)
            if s["pose"]:
                if s["path"]:
                    canvas.create_line(*P(*s["pose"][:2]), *[v for p in s["path"] for v in P(*p[:2])], fill="#00a000", width=3)
                x, y, yaw = s["pose"]
                c, n = math.cos(yaw), math.sin(yaw)
                corners = [P(x + a * half[0] * c - b * half[1] * n, y + a * half[0] * n + b * half[1] * c) for a, b in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
                canvas.create_polygon(*[v for q in corners for v in q], outline="#0040ff", fill="", width=3)
                canvas.create_line(*P(x, y), *P(x + half[0] * c, y + half[0] * n), fill="#0040ff", width=3, arrow="last")
        tkroot.after(300, tick)
    tick()
    tkroot.mainloop()


if __name__ == "__main__":
    window(Path(sys.argv[1]))
