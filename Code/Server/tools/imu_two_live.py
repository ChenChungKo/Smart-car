#!/usr/bin/env python3
"""Two (or more) GY-95T modules side by side in the terminal, live. Nothing on the car moves.

    python3 tools/imu_two_live.py            # every /dev/ttyUSB*, a line every 0.5 s
    python3 tools/imu_two_live.py 0.25       # a line every 0.25 s

Each line, per module: |B| (gauss), the field x y z, the gyro (deg/s, to see which one is being moved), the tilt from
level (deg) and the module's own magnetic-calibration level. Values are means over the line's interval.
Type a word and Enter (e.g. "motor-left") = a mark: the means of the last 1 s of every module, with that word.
Ctrl+C = quit: the marks again as a table, and every frame saved to route_follow_debug/imu/two_live_<time>.csv.
"""
import csv
import glob
import math
import pathlib
import sys
import threading
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from imu import Gy95t  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parent.parent / "route_follow_debug" / "imu"


def norm(v):
    return math.sqrt(sum(c * c for c in v))


def tilt_deg(acc):
    return math.degrees(math.acos(max(-1.0, min(1.0, acc[2] / max(1e-6, norm(acc))))))


def mean_of(rows):
    """rows: (t, mx, my, mz, gyro, ax, ay, az, level) -> |B|, (mx, my, mz), gyro, tilt, level."""
    n = len(rows)
    m = [sum(r[k] for r in rows) / n for k in range(1, 8)]
    return norm(m[0:3]), tuple(m[0:3]), m[3], tilt_deg(m[4:7]), rows[-1][8]


def main():
    period = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
    # By the physical USB socket, not ttyUSBn: unplugged and plugged back into the same socket, a module comes back
    # under the same name (ttyUSBn can change) and the reader picks it up again by itself.
    ports = sorted(p for p in glob.glob("/dev/serial/by-path/*-usb-*") if "usbv2" not in p)
    names = ["P" + p.split("-usb-0:")[1].split(":")[0] for p in ports]
    if not ports:
        ports = sorted(glob.glob("/dev/ttyUSB*"))
        names = [p.replace("/dev/tty", "") for p in ports]
    if not ports:
        sys.exit("no IMU found (/dev/serial/by-path, /dev/ttyUSB*): is one plugged in?")
    imus = [Gy95t(p).start() for p in ports]
    frames = {p: [] for p in ports}          # every frame: (t, mx, my, mz, gyro, ax, ay, az, level)
    last = {p: None for p in ports}
    marks = []
    t0 = time.monotonic()
    lock = threading.Lock()

    def read_marks():
        while True:
            line = sys.stdin.readline()
            if not line:
                return                        # no terminal input (e.g. run from a script)
            label = line.strip() or f"mark{len(marks) + 1}"
            now = time.monotonic() - t0
            with lock:
                snap = []
                for p in ports:
                    rows = [r for r in frames[p] if r[0] >= now - 1.0]
                    snap.append(mean_of(rows) if rows else None)
            marks.append((now, label, snap))
            parts = [f"{n} |B| {s[0]:.3f} ({s[1][0]:+.3f} {s[1][1]:+.3f} {s[1][2]:+.3f})" if s else f"{n} -"
                     for n, s in zip(names, snap)]
            print(f"=== MARK {len(marks)} '{label}' t={now:.1f}s   " + "   ".join(parts), flush=True)

    threading.Thread(target=read_marks, daemon=True).start()
    print("ports: " + ", ".join(f"{n} = {p}" for n, p in zip(names, ports))
          + f"   (a line every {period} s; word + Enter = mark; Ctrl+C = quit)")
    print("columns per IMU: |B| gauss  (x y z) gauss  gyro deg/s  tilt deg  cal-level")
    next_print = time.monotonic() + period
    try:
        while True:
            for p, imu in zip(ports, imus):
                s = imu.latest()
                if s is not None and s is not last[p]:
                    last[p] = s
                    with lock:
                        frames[p].append((s.t - t0, *s.mag_gauss, norm(s.gyro_dps), *s.acc_g, s.mag_level))
            if time.monotonic() >= next_print:
                now = time.monotonic() - t0
                parts = []
                with lock:
                    for n, p in zip(names, ports):
                        rows = [r for r in frames[p] if r[0] >= now - period]
                        if rows:
                            b, v, g, tl, lv = mean_of(rows)
                            parts.append(f"{n} |B| {b:.3f} ({v[0]:+.3f} {v[1]:+.3f} {v[2]:+.3f}) "
                                         f"g{g:5.1f} t{tl:5.1f} L{lv:3d}")
                        else:
                            parts.append(f"{n} {'no data':>44}")
                print(f"{now:6.1f}s  " + " | ".join(parts), flush=True)
                next_print += period
            time.sleep(0.005)
    except KeyboardInterrupt:
        pass
    finally:
        for imu in imus:
            imu.close()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"two_live_{time.strftime('%Y%m%d-%H%M%S')}.csv"
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["port", "t", "mx", "my", "mz", "gyro", "ax", "ay", "az", "level"])
        for p in ports:
            w.writerows((p, *r) for r in frames[p])
    print(f"\nsaved {path}")
    if marks:
        print("\nmarks (means of the last 1 s):")
        print(f"{'#':>3} {'label':<16}" + "".join(f"{n + ' |B|':>14}" for n in names))
        for i, (t, label, snap) in enumerate(marks, 1):
            print(f"{i:>3} {label:<16}" + "".join(f"{s[0]:14.3f}" if s else f"{'-':>14}" for s in snap))


if __name__ == "__main__":
    main()
