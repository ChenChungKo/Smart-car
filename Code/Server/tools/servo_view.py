#!/usr/bin/env python3
"""雲台朝哪裡：一個小視窗，左邊俯視（左右轉），右邊側視（抬頭、低頭）。

    python3 tools/servo_view.py            # 顯示車上雲台現在的方向
    python3 tools/servo_view.py --demo     # 不讀硬體，畫面自己動，只看長什麼樣子

角度直接從伺服馬達控制晶片（PCA9685，I2C 0x40）讀出來，只讀不寫：不管是哪支程式在轉雲台都看得到，也不會讓雲台動。
這是「命令」的角度；伺服馬達沒有回報實際位置，被卡住或馬達沒電（S2 沒開）時，畫面和實際會不同。
脈波停掉（放鬆）之後雲台留在原地，畫面保留最後的方向。低頭 15 度的命令，相機實際大約低 10 度（2026-12-07 實測）。

「車上 IMU」視窗（gy95t_viewer.py）也有：左右畫在航向圖、上下畫在 Pitch 圖裡，角度一樣從 Gimbal 來。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import tkinter as tk
from pathlib import Path

SERVER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SERVER))
from servo import load_gimbal_home, load_left_90_pan, load_right_90_pan  # noqa: E402

PERIOD_MS = 50
POWER_S = 2.0             # how often the board's power is looked at
HELD_S = 0.3              # a direction kept this long was looked at: it leaves a line
FADE_S = 15.0
FONT = "Droid Sans Fallback"
BG, FG, DIM = "#1e1e1e", "#e8e8e8", "#8a8a8a"
BLUE, ORANGE, GREEN = "#6aa9ff", "#ffb84d", "#59d47a"


def field_of_view() -> tuple[float, float]:
    """The gimbal camera's (640 x 480, fisheye calibration), in degrees, across and up-down."""
    try:
        d = json.loads((SERVER / "calibration_patterns/captures/gimbal/intrinsic_result.json").read_text(encoding="utf-8"))
        k, (k1, k2, k3, k4) = d["K"], d["D"]
    except (OSError, ValueError, KeyError):
        return 118.0, 61.0

    def angle(r: float) -> float:
        a = r
        for _ in range(20):
            a = r / (1 + k1 * a ** 2 + k2 * a ** 4 + k3 * a ** 6 + k4 * a ** 8)
        return math.degrees(a)
    return 2 * angle(320 / k[0][0]), 2 * angle(240 / k[1][1])


class Chip:
    """The commanded angles, read from the PCA9685."""

    def __init__(self):
        import smbus
        self.bus = smbus.SMBus(1)
        self.power, self.power_t = None, -1e9

    def _off(self, channel: int) -> int:
        """The pulse's length in 1/4096 of 20 ms; 0 = no pulses. Low and high byte come one by one: read until two agree."""
        reg, last = 6 + 4 * channel + 2, None
        for _ in range(5):
            now = self.bus.read_byte_data(0x40, reg) | self.bus.read_byte_data(0x40, reg + 1) << 8
            if now == last:
                break
            last = now
        return 0 if now & 0x1000 else now

    def read(self) -> dict:
        """pan, tilt: servo angles (None = no pulses); power: the board is on."""
        if time.monotonic() - self.power_t > POWER_S:
            self.power_t = time.monotonic()
            try:
                self.bus.read_byte(0x48)          # the battery ADC is on the board's supply, the PCA9685 on the Pi's
                self.power = True
            except OSError:
                self.power = False
        us = [self._off(c) * 20000 / 4096 for c in (8, 9)]       # servo.set_servo_pwm the other way round
        return dict(pan=(2500 - us[0]) * 0.09 - 10 if us[0] else None, tilt=(us[1] - 500) * 0.09 - 10 if us[1] else None,
                    power=self.power)


class Demo:
    def __init__(self):
        self.t0 = time.monotonic()

    def read(self) -> dict:
        home, tilt = load_gimbal_home()
        steps = [(p, 0) for p in range(-90, 91, 15)] + [(0, 0), (0, -15), (0, -15), (0, 0), None, None, None]
        s = steps[int((time.monotonic() - self.t0) / 0.8) % len(steps)]
        if s is None:
            return dict(pan=None, tilt=None, power=True)
        return dict(pan=home - s[0] * 95 / 90, tilt=tilt + s[1], power=True)


class Gimbal:
    """Where the gimbal was told to look, in degrees from straight ahead: pan (left +), tilt (up +); None until it is known. After
    the pulses have stopped (pan_held, tilt_held) it stays where it was. update() reads the chip."""

    def __init__(self, source):
        self.source = source
        self.home, self.level = load_gimbal_home()
        self.right90 = load_right_90_pan(self.home)
        left = load_left_90_pan()
        self.left90 = left if left is not None else 2 * self.home - self.right90
        self.hfov, self.vfov = field_of_view()
        self.pan = self.tilt = None
        self.pan_held = self.tilt_held = False
        self.power, self.error, self.servo = True, None, (None, None)

    def bearing(self, servo: float) -> float:
        """servo.servo_pan_for_bearing the other way round."""
        span = self.home - self.left90 if servo <= self.home else self.right90 - self.home
        return (self.home - servo) * 90.0 / span

    def update(self) -> None:
        try:
            now = self.source.read()
        except OSError as e:
            self.error, self.pan_held, self.tilt_held = str(e), False, False
            return
        self.error, self.power, self.servo = None, now["power"], (now["pan"], now["tilt"])
        self.pan_held, self.tilt_held = now["pan"] is not None, now["tilt"] is not None
        if self.pan_held:
            self.pan = float(round(self.bearing(now["pan"])))
        if self.tilt_held:
            self.tilt = float(round(now["tilt"] - self.level))

    def name(self) -> str:
        return "雲台讀不到" if self.error else "雲台" if self.power else "雲台沒電"

    def pan_words(self) -> str:
        return self.words(self.pan, "左", "右", "正前方")

    def tilt_words(self) -> str:
        return self.words(self.tilt, "抬頭", "低頭", "水平")

    @staticmethod
    def words(deg, plus: str, minus: str, zero: str) -> str:
        return "--" if deg is None else zero if abs(deg) < 1 else f"{plus if deg > 0 else minus} {abs(deg):.0f}°"


class ServoPanel(tk.Frame):
    def __init__(self, parent, source, size: int = 300, bg: str = BG):
        super().__init__(parent, bg=bg)
        self.gimbal, self.size, self.drawn = Gimbal(source), size, None
        self.last, self.since, self.looked = None, time.monotonic(), []      # looked: (when last, degrees)
        row = tk.Frame(self, bg=bg)
        row.pack()
        self.side_w = int(size * 0.72)
        self.pan_text, self.top = self._view(row, "左右（從上面看，車頭朝上）", size, BLUE)
        self.tilt_text, self.side = self._view(row, "上下（從側面看）", self.side_w, ORANGE)
        self.status = tk.Label(self, bg=bg, fg=DIM, font=(FONT, 11), anchor="w")
        self.status.pack(fill="x", padx=8, pady=(2, 6))
        self.tick()

    def _view(self, row, title: str, width: int, colour: str):
        box = tk.Frame(row, bg=self["bg"])
        box.pack(side="left", padx=6, pady=(6, 0))
        tk.Label(box, text=title, bg=self["bg"], fg=DIM, font=(FONT, 10)).pack()
        text = tk.Label(box, text="--", bg=self["bg"], fg=colour, font=(FONT, 20, "bold"))
        text.pack()
        canvas = tk.Canvas(box, width=width, height=int(self.size * 0.86), bg="#111", highlightthickness=0)
        canvas.pack()
        return text, canvas

    def tick(self) -> None:
        g, t = self.gimbal, time.monotonic()
        g.update()
        if g.pan != self.last:
            self.last, self.since = g.pan, t
        elif g.pan_held and t - self.since >= HELD_S:
            self.looked = [(w, p) for w, p in self.looked if p != g.pan] + [(t, g.pan)]
        self.looked = [(w, p) for w, p in self.looked if t - w < FADE_S]
        self.say(self.pan_text, g.pan_words(), BLUE if g.pan_held else DIM)
        self.say(self.tilt_text, g.tilt_words(), ORANGE if g.tilt_held else DIM)
        if g.error:
            text, colour = f"讀不到伺服馬達控制晶片（{g.error}）", "#ff6b6b"
        elif not g.power:
            text, colour = "電路板沒電：雲台不會動，這是最後的命令", "#ff6b6b"
        elif g.pan_held:
            text, colour = "● 出力中", GREEN
        elif g.pan is None:
            text, colour = "○ 已放鬆；視窗打開後還沒有轉過，不知道方向", DIM
        else:
            text, colour = "○ 已放鬆，停在最後的方向", DIM
        if g.pan_held and g.tilt_held:
            text += f"　　伺服角度 {g.servo[0]:.0f} / {g.servo[1]:.0f}"
        self.say(self.status, text, colour)
        look = (g.pan, g.tilt, g.pan_held, g.tilt_held, int(t * 2) if self.looked else 0, len(self.looked))
        if look != self.drawn:
            self.drawn = look
            self.draw_top(t, g.pan_held)
            self.draw_side(g.tilt_held)
        self.after(PERIOD_MS, self.tick)

    @staticmethod
    def say(label, text: str, colour: str) -> None:
        if (label.cget("text"), label.cget("fg")) != (text, colour):       # only a change is drawn (and sent over VNC) again
            label.config(text=text, fg=colour)

    def draw_top(self, t: float, held: bool) -> None:
        c, s = self.top, self.size
        c.delete("all")
        x0, y0, r = s / 2, s * 0.50, s * 0.36                  # where the gimbal turns

        def at(deg, d):
            a = math.radians(deg)
            return x0 - d * math.sin(a), y0 - d * math.cos(a)
        if self.gimbal.pan is not None:
            c.create_arc(x0 - r, y0 - r, x0 + r, y0 + r, start=90 + self.gimbal.pan - self.gimbal.hfov / 2, extent=self.gimbal.hfov,
                         fill="#24496b" if held else "#333", outline="")
        c.create_arc(x0 - r, y0 - r, x0 + r, y0 + r, start=0, extent=180, style="arc", outline="#555")
        for d in range(-90, 91, 15):
            big = d % 30 == 0
            c.create_line(*at(d, r), *at(d, r + (7 if big else 4)), fill="#777")
            if big:
                c.create_text(*at(d, r + 17), text=str(abs(d)), fill=DIM, font=(FONT, 9))
        for when, p in self.looked:
            g = int(0x30 + 0x60 * max(0.0, 1 - (t - when) / FADE_S))
            c.create_line(*at(p, r * 0.55), *at(p, r), fill=f"#{g:02x}{g:02x}{g:02x}", width=2)
        w, h, top = s * 0.105, s * 0.30, y0 - s * 0.03          # the car: its front is just ahead of the gimbal
        for sx in (-1, 1):
            for y in (top + h * 0.18, top + h * 0.82):
                c.create_rectangle(x0 + sx * w - s / 60, y - s / 25, x0 + sx * w + s / 60, y + s / 25, fill="#000", outline="#666")
        c.create_rectangle(x0 - w, top, x0 + w, top + h, fill="#5a2832", outline="#c9c9c9")
        c.create_text(x0, top + h * 0.72, text="車", fill=FG, font=(FONT, 11))
        colour = BLUE if held else DIM
        if self.gimbal.pan is not None:
            c.create_line(x0, y0, *at(self.gimbal.pan, r * 0.97), fill=colour, width=3, arrow="last", arrowshape=(12, 14, 5))
        c.create_oval(x0 - 6, y0 - 6, x0 + 6, y0 + 6, fill=colour, outline="")

    def draw_side(self, held: bool) -> None:
        c, w, h = self.side, self.side_w, int(self.size * 0.86)
        c.delete("all")
        floor = h * 0.72
        c.create_line(0, floor, w, floor, fill="#666")
        x0, y0, r = w * 0.42, floor - h * 0.27, w * 0.50        # the camera; the car's front is on the right
        if self.gimbal.tilt is not None:
            c.create_arc(x0 - r, y0 - r, x0 + r, y0 + r, start=self.gimbal.tilt - self.gimbal.vfov / 2, extent=self.gimbal.vfov,
                         fill="#5c4420" if held else "#333", outline="")
        c.create_line(x0, y0, x0 + r, y0, fill="#777", dash=(3, 3))
        c.create_rectangle(w * 0.04, floor - h * 0.14, w * 0.48, floor - h * 0.07, fill="#5a2832", outline="#c9c9c9")
        c.create_line(x0, y0, x0, floor - h * 0.14, fill="#c9c9c9", width=3)
        for x in (w * 0.13, w * 0.39):
            c.create_oval(x - h * 0.05, floor - h * 0.10, x + h * 0.05, floor, fill="#000", outline="#777")
        colour = ORANGE if held else DIM
        if self.gimbal.tilt is not None:
            a = math.radians(self.gimbal.tilt)
            c.create_line(x0, y0, x0 + r * math.cos(a), y0 - r * math.sin(a), fill=colour, width=3, arrow="last", arrowshape=(12, 14, 5))
        c.create_oval(x0 - 6, y0 - 6, x0 + 6, y0 + 6, fill=colour, outline="")
        c.create_text(w * 0.82, floor + 14, text="車頭 →", fill=DIM, font=(FONT, 10))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demo", action="store_true", help="do not read the car, only show what it looks like")
    ap.add_argument("--size", type=int, default=300)
    args = ap.parse_args()
    root = tk.Tk()
    root.withdraw()
    root.title("雲台方向（示範）" if args.demo else "雲台方向")
    root.configure(bg=BG)
    root.attributes("-topmost", True)
    root.resizable(False, False)
    ServoPanel(root, Demo() if args.demo else Chip(), args.size).pack()
    root.update_idletasks()
    w, h = root.winfo_reqwidth(), root.winfo_reqheight()
    root.geometry(f"{w}x{h}+{root.winfo_screenwidth() - w - 12}+{root.winfo_screenheight() - h - 60}")
    root.deiconify()
    try:
        root.mainloop()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
