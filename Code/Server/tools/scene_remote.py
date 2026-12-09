#!/usr/bin/env python3
"""Drive the car by hand from a window, and capture a place (tools/scene_capture.py) wherever it stops.

    python3 tools/scene_remote.py A          # layout A; the places continue the numbering already in scene/A

Keys (hold to move, let go to stop):
    Up / Down       forward / back
    Left / Right    turn on the spot
    A / D           sideways left / right (mecanum wheels)
    Space           capture this place (about 20 s; the car does not move meanwhile)
    Esc             stop
The buttons in the window do the same with the mouse (press and hold).

Safety: the motors run only while a key or button is held; a watchdog stops them 0.3 s after the window stops saying
"still held" (a frozen window cannot leave them running). Forward is refused when the ultrasonic (gimbal straight ahead)
reads under 12 cm. The ramp is not seen by the ultrasonic: watch it yourself. Do not capture standing on the ramp.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import threading
import time
import tkinter as tk
from pathlib import Path

import cv2
from PIL import Image, ImageTk

SERVER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SERVER))
sys.path.insert(0, str(SERVER / "tools"))
from aruco_localizer import CAR_PATH, load_json  # noqa: E402
from scene_capture import MOVED_PX, OUT, SAME_FRAME, Rig  # noqa: E402

LEASE_S = 0.3           # the motors stop when the window has not renewed its hold for this long
STOP_CM = 12.0          # forward refused below this ultrasonic reading
RELEASE_DEBOUNCE_MS = 60  # X11 key repeat sends release+press pairs while a key is held
PREVIEW = (400, 300)
KEYS = {"Up": "forward", "Down": "reverse", "Left": "left", "Right": "right", "a": "strafe_left", "d": "strafe_right",
        "A": "strafe_left", "D": "strafe_right"}
NAMES = {"forward": "前進", "reverse": "後退", "left": "左轉", "right": "右轉", "strafe_left": "左橫移", "strafe_right": "右橫移"}


class Wheels:
    """Motor duties for each move (car_nav.json "motion"), with a watchdog lease."""

    def __init__(self):
        from motor import Ordinary_Car
        m = load_json(CAR_PATH)["motion"]
        fwd = tuple(int(v) for v in m.get("forward_wheel_pwm") or [m["forward_pwm"]] * 4)
        turn, side = int(m["turn_pwm"]), int(m.get("strafe_pwm", 1200))
        self.pwm = {"forward": fwd, "reverse": tuple(-v for v in fwd),
                    "left": (-turn, -turn, turn, turn), "right": (turn, turn, -turn, -turn),
                    "strafe_left": (-side, side, side, -side), "strafe_right": (side, -side, -side, side)}
        self.motor = Ordinary_Car()
        self.lock = threading.Lock()
        self.kind = None
        self.lease = 0.0
        self.halt = threading.Event()
        threading.Thread(target=self._watch, daemon=True).start()

    def hold(self, kind: str) -> None:
        with self.lock:
            self.lease = time.monotonic() + LEASE_S
            if kind != self.kind:
                self.motor.set_motor_model(*self.pwm[kind])
                self.kind = kind

    def stop(self) -> None:
        with self.lock:
            self.lease = 0.0
            self.kind = None
            self.motor.set_motor_model(0, 0, 0, 0)

    def _watch(self) -> None:
        while not self.halt.wait(0.05):
            with self.lock:
                expired = self.kind is not None and time.monotonic() > self.lease
            if expired:
                self.stop()

    def close(self) -> None:
        self.halt.set()
        self.stop()
        try:
            self.motor.close()
        except Exception:  # noqa: BLE001
            pass


class Remote:
    def __init__(self, layout: str, step: float):
        self.root_dir = OUT / layout
        (self.root_dir / "overhead").mkdir(parents=True, exist_ok=True)
        self.rig = Rig(step)
        self.wheels = Wheels()
        self.busy = False
        self.held: str | None = None
        self.release_job = None
        self.sonic_cm: float | None = None

        self.win = tk.Tk()
        self.win.title(f"遙控拍攝 擺法 {layout}")
        self.win.protocol("WM_DELETE_WINDOW", self.quit)
        top = tk.Frame(self.win)
        top.pack(side=tk.TOP)
        self.views = {}
        for name, label in (("gimbal", "雲台相機"), ("front", "前相機")):
            f = tk.Frame(top)
            f.pack(side=tk.LEFT, padx=4, pady=4)
            tk.Label(f, text=label).pack()
            v = tk.Label(f, width=PREVIEW[0], height=PREVIEW[1], bg="black")
            v.pack()
            self.views[name] = v
        pad = tk.Frame(self.win)
        pad.pack(side=tk.TOP, pady=4)
        layout_keys = [("strafe_left", 0, 0), ("forward", 0, 1), ("strafe_right", 0, 2),
                       ("left", 1, 0), ("reverse", 1, 1), ("right", 1, 2)]
        for kind, r, c in layout_keys:
            b = tk.Button(pad, text=NAMES[kind], width=8, height=2)
            b.grid(row=r, column=c, padx=3, pady=3)
            b.bind("<ButtonPress-1>", lambda e, k=kind: self.press(k))
            b.bind("<ButtonRelease-1>", lambda e: self.release_now())
        self.shoot = tk.Button(pad, text="拍攝這個位置\n(空白鍵)", width=14, height=2, command=self.capture)
        self.shoot.grid(row=0, column=3, rowspan=2, padx=12)
        tk.Button(pad, text="刪除上一個位置", width=14, command=self.delete_last).grid(row=0, column=4, padx=4)
        tk.Button(pad, text="停止 (Esc)", width=14, command=self.release_now).grid(row=1, column=4, padx=4)
        self.status = tk.Label(self.win, text="", justify=tk.LEFT, anchor="w", font=("TkFixedFont", 11))
        self.status.pack(side=tk.TOP, fill=tk.X, padx=8)
        self.result = tk.Label(self.win, text="方向鍵開車、A/D 橫移，空白鍵拍攝", justify=tk.LEFT, anchor="w", font=("TkFixedFont", 11))
        self.result.pack(side=tk.TOP, fill=tk.X, padx=8, pady=(0, 8))

        for key in KEYS:
            self.win.bind(f"<KeyPress-{key}>", lambda e, k=KEYS[key]: self.press(k))
            self.win.bind(f"<KeyRelease-{key}>", lambda e: self.release())
        self.win.bind("<space>", lambda e: self.capture())
        self.win.bind("<Escape>", lambda e: self.release_now())
        self.win.bind("<FocusOut>", lambda e: self.release_now())
        threading.Thread(target=self._sonic_loop, daemon=True).start()
        self.tick()
        self.preview()

    # --- driving -------------------------------------------------------------------------------------------------
    def press(self, kind: str) -> None:
        if self.release_job is not None:
            self.win.after_cancel(self.release_job)
            self.release_job = None
        if self.busy:
            return
        self.held = kind

    def release(self) -> None:
        if self.release_job is not None:
            self.win.after_cancel(self.release_job)
        self.release_job = self.win.after(RELEASE_DEBOUNCE_MS, self.release_now)

    def release_now(self) -> None:
        self.release_job = None
        self.held = None
        self.wheels.stop()

    def tick(self) -> None:
        """Renews the motors' lease while something is held (every 50 ms)."""
        kind = self.held
        blocked = kind == "forward" and self.sonic_cm is not None and self.sonic_cm < STOP_CM
        if kind is not None and not self.busy and not blocked:
            self.wheels.hold(kind)
        elif self.wheels.kind is not None:
            self.wheels.stop()
        n = self.places()
        sonic = "沒有回波" if self.sonic_cm is None else f"{self.sonic_cm:5.1f} cm"
        what = "拍攝中，不要動車" if self.busy else ("前方太近，不能前進" if blocked else (NAMES.get(kind, "停止")))
        self.status.config(text=f"已拍 {n} 個位置   正前方超音波 {sonic}   {what}")
        self.win.after(50, self.tick)

    def _sonic_loop(self) -> None:
        while True:
            if self.busy:
                time.sleep(0.1)
                continue
            r = self.rig.sonar.read(time.monotonic(), 0.4)
            self.sonic_cm = None if r is None else r
            time.sleep(0.05)

    # --- pictures ------------------------------------------------------------------------------------------------
    def preview(self) -> None:
        frames = {"gimbal": self.rig.feed.latest()[0], "front": self.rig.grabbers["front"].latest()[0]}
        for name, frame in frames.items():
            if frame is None:
                continue
            rgb = cv2.cvtColor(cv2.resize(frame, PREVIEW, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            img = ImageTk.PhotoImage(Image.fromarray(rgb))
            self.views[name].config(image=img, width=PREVIEW[0], height=PREVIEW[1])
            self.views[name].image = img
        self.win.after(150, self.preview)

    # --- places --------------------------------------------------------------------------------------------------
    def places(self) -> int:
        return len([p for p in self.root_dir.iterdir() if p.is_dir() and p.name.isdigit()])

    def capture(self) -> None:
        if self.busy:
            return
        self.release_now()
        self.busy = True
        folder = self.root_dir / f"{self.places() + 1:02d}"
        self.result.config(text=f"拍攝 {folder.name} 中 ... 不要碰車")

        def work():
            try:
                time.sleep(0.5)                       # the car has come to rest
                obs = self.rig.capture(folder)
                text = summary(folder.name, obs)
            except Exception as exc:  # noqa: BLE001
                text = f"{folder.name} 拍攝失敗: {exc}"
            self.win.after(0, lambda: self.done(text))
        threading.Thread(target=work, daemon=True).start()

    def done(self, text: str) -> None:
        self.busy = False
        self.result.config(text=text)

    def delete_last(self) -> None:
        if self.busy:
            return
        n = self.places()
        if n == 0:
            return
        folder = self.root_dir / f"{n:02d}"
        shutil.rmtree(folder)
        self.result.config(text=f"已刪除 {folder.name}")

    def quit(self) -> None:
        self.wheels.close()
        self.rig.close()
        self.win.destroy()

    def run(self) -> None:
        try:
            self.win.mainloop()
        finally:
            self.wheels.close()


def summary(name: str, obs: dict) -> str:
    c = obs["checks"]
    p = obs["start"]["joint"]
    where = "前後相機沒算出位置" if p is None else f"x={p['x'] * 100:.1f} y={p['y'] * 100:.1f} cm 車頭 {p['yaw'] * 57.2958:+.0f}°"
    shifts = c.get("shift_px", {})
    moved = any(v > MOVED_PX for v in shifts.values())
    lines = [f"{name} 完成：{where}，電池 {obs.get('battery_v')} V",
             "車子被碰到了，建議刪除重拍" if moved else "車子沒被碰到"]
    if "gimbal_poses" in c:
        dx, dy = c["gimbal_minus_csi_cm"]
        lines.append(f"雲台位置減前後相機：{dx:+.1f}, {dy:+.1f} cm，{c['gimbal_minus_csi_deg']:+.1f}°（{c['gimbal_poses']} 個角度有標籤）")
    if c["bad_frames"]:
        lines.append(f"畫格不一致（>{SAME_FRAME}）：{c['bad_frames']}，建議重拍")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("layout")
    ap.add_argument("--step", type=float, default=10.0)
    a = ap.parse_args()
    Remote(a.layout, a.step).run()


if __name__ == "__main__":
    main()
