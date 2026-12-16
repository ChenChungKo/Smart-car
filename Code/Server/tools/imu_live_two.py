#!/usr/bin/env python3
"""Two (or more) GY-95T modules side by side in the terminal, refreshed in place (the layout of tools/imu_live.py).

    python3 tools/imu_live_two.py          # every USB serial port; Enter zeroes each yaw and integrated gyro z
    python3 tools/imu_live_two.py 0.2      # refresh every 0.2 s (default 0.1 s)

Columns per module: frames/s, the module's own roll / pitch / yaw, the gyro, the gyro z integrated since the last Enter,
the acceleration and its size, the tilt from level (from the accelerometer, whatever way the module is mounted), the
magnetic field and |B|, the module's magnetic-calibration level, the temperature.
Ports are named by their physical USB socket (/dev/serial/by-path), so a module unplugged and plugged back into the
same socket keeps its column; one plugged in while this runs appears within 2 s.
Nothing is written to the modules. A port has one reader at a time: close other programs that use the IMU first.
Ctrl+C = quit.
"""
import glob
import math
import pathlib
import select
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from imu import Gy95t  # noqa: E402

COL = 38


def find_ports():
    """{name: device}, by physical USB socket when the system gives one, else /dev/ttyUSB*."""
    out = {}
    for p in sorted(glob.glob("/dev/serial/by-path/*-usb-*")):
        if "usbv2" in p:
            continue
        out["USB " + p.split("-usb-0:")[1].split(":")[0]] = p
    if not out:
        out = {pathlib.Path(p).name: p for p in sorted(glob.glob("/dev/ttyUSB*"))}
    return out


def wrap_deg(a):
    return (a + 180.0) % 360.0 - 180.0


class Module:
    def __init__(self, name, device):
        self.name, self.device = name, device
        self.imu = Gy95t(device).start()
        self.yaw_zero = None
        self.gyro_z_sum = 0.0
        self.last_t = None
        self.rate, self.count_frames, self.count_t = 0.0, 0, time.monotonic()

    def update(self, now):
        s = self.imu.latest()
        if s is not None and s.t != self.last_t:
            if self.last_t is not None:
                self.gyro_z_sum += s.gyro_dps[2] * min(s.t - self.last_t, 0.2)
            self.last_t = s.t
            if self.yaw_zero is None:
                self.yaw_zero = s.rpy_deg[2]
        if now - self.count_t >= 1.0:
            self.rate = (self.imu.frames - self.count_frames) / (now - self.count_t)
            self.count_frames, self.count_t = self.imu.frames, now
        return s

    def zero(self):
        s = self.imu.latest()
        self.yaw_zero = s.rpy_deg[2] if s is not None else None
        self.gyro_z_sum = 0.0

    def lines(self, s, now):
        head = [f"{self.name}  ({pathlib.Path(self.device).resolve().name})"]
        if s is None or now - s.t > 1.0:
            why = "no data (another program reading it? unplugged?)" if s is None else f"no new frame for {now - s.t:.1f} s"
            return head + ["", why]
        ax, ay, az = s.acc_g
        a = math.sqrt(ax * ax + ay * ay + az * az)
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, az / a)))) if a > 1e-6 else float("nan")
        b = math.sqrt(sum(v * v for v in s.mag_gauss))
        yaw = wrap_deg(s.rpy_deg[2] - (self.yaw_zero or 0.0))
        return head + [
            f"{self.rate:3.0f} frames/s  bad {self.imu.bad_frames}  age {max(0.0, now - s.t):.2f} s",
            "",
            f"roll  {s.rpy_deg[0]:+8.2f} deg",
            f"pitch {s.rpy_deg[1]:+8.2f} deg",
            f"yaw   {yaw:+8.2f} deg  (raw {s.rpy_deg[2]:+.1f})",
            "",
            f"gyro x {s.gyro_dps[0]:+7.2f} deg/s",
            f"     y {s.gyro_dps[1]:+7.2f}",
            f"     z {s.gyro_dps[2]:+7.2f}",
            f"gyro z integrated {self.gyro_z_sum:+8.1f} deg",
            "",
            f"acc  x {ax:+7.3f} g",
            f"     y {ay:+7.3f}",
            f"     z {az:+7.3f}   |{a:.3f}|",
            f"tilt from level {tilt:6.2f} deg",
            "",
            f"mag  x {s.mag_gauss[0]:+7.3f} gauss",
            f"     y {s.mag_gauss[1]:+7.3f}",
            f"     z {s.mag_gauss[2]:+7.3f}   |{b:.3f}|",
            f"mag level {s.mag_level}",
            f"temperature {s.temperature_c:.1f} C",
        ]


def main():
    period = float(sys.argv[1]) if len(sys.argv) > 1 else 0.1
    modules, next_scan = {}, 0.0
    clear = "\x1b[2J\x1b[H" if sys.stdout.isatty() else ""
    try:
        while True:
            now = time.monotonic()
            if now >= next_scan:
                for name, dev in find_ports().items():
                    if name not in modules:
                        modules[name] = Module(name, dev)
                next_scan = now + 2.0
            if select.select([sys.stdin], [], [], 0)[0]:
                sys.stdin.readline()
                for m in modules.values():
                    m.zero()
            if not modules:
                out = "no IMU found (/dev/serial/by-path, /dev/ttyUSB*): plug one in, it shows up within 2 s"
            else:
                cols = [m.lines(m.update(now), now) for m in modules.values()]
                rows = max(len(c) for c in cols)
                out = "\n".join("".join(f"{(c[i] if i < len(c) else ''):<{COL}}" for c in cols) for i in range(rows))
                out = (f"{len(modules)} IMU" + ("s" if len(modules) > 1 else "") + " side by side\n\n" + out +
                       "\n\nEnter = zero every yaw and integrated gyro z,  Ctrl+C = quit")
            sys.stdout.write(clear + out + "\n")
            sys.stdout.flush()
            time.sleep(period)
    except KeyboardInterrupt:
        pass
    finally:
        for m in modules.values():
            m.imu.close()


if __name__ == "__main__":
    main()
