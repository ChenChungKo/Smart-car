#!/usr/bin/env python3
"""Calibrate the GY-95 magnetometer on the car in 3D (hard iron + soft iron), the IMU stays mounted.

    python3 tools/mag_calibrate.py            # the whole procedure; result to mag_cal.json (the old one kept as .bak)
    python3 tools/mag_calibrate.py 90         # record 90 s instead of 60
    python3 tools/mag_calibrate.py --refit route_follow_debug/imu/magcal_<time>.csv   # fit a recording again

1. The module is put in raw mode (register 0x06 = 0x74: its own auto-calibration off, its calibration not loaded;
   not saved in the module, so every program that uses the calibration must put it there again, see raw_mode()).
2. Wait until the field stands still: right after power-up or a mode change it drifted 0.05-0.09 G for about a minute
   (2026-11-17). The car must not move during this part.
3. LOAD POWER OFF (motors and servos without current). You turn the whole car slowly in every direction for 60 s:
   nose up, nose down, left side up, right side up, upside down, and turn it around while tilted. The terminal shows
   how many of the 14 directions (6 faces + 8 corners) have been covered; aim for 12 or more.
4. An ellipsoid is fitted to the field: the centre is the car's and the chip's own field (hard iron), the shape is the
   iron that bends the earth's field (soft iron). After the correction every reading has the same size: the earth's.
   The fit is refused when the coverage is too small or the shape is not an ellipsoid.

The heading from the result (heading_deg) is tilt-compensated with the accelerometer. Check it with
`python3 tools/imu_test.py spin raw`: the spin then also scores "3D calibration (mag_cal.json)", fitted on none of
the spin's data. Axes of the module on the car: X = rear, Y = right, Z = up.
"""
from __future__ import annotations

import json
import math
import pathlib
import shutil
import sys
import threading
import time

import numpy as np

SERVER = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SERVER))
sys.path.insert(0, str(SERVER / "tools"))

CAL_FILE = SERVER / "mag_cal.json"
OUT = SERVER / "route_follow_debug" / "imu"
RAW_MODE = 0x74
STABLE_G = 0.003          # the still field moved less than this between two 10 s windows: settled
SETTLE_MAX_S = 300.0
MIN_COVERAGE = 10         # of the 14 directions

# 6 faces and 8 corners of a cube: the directions the car's "up" (the accelerometer) should visit
DIRECTIONS = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]] +
                      [[sx, sy, sz] for sx in (1, -1) for sy in (1, -1) for sz in (1, -1)], float)
DIRECTIONS /= np.linalg.norm(DIRECTIONS, axis=1)[:, None]


# ---- the module ---------------------------------------------------------------

def raw_mode(port_name: str | None = None) -> bool:
    """Register 0x06 = 0x74 (not saved); True when the module took it. The port must not be open elsewhere."""
    import serial
    from imu_regs import DEFAULT_STREAM, frame, read_regs, write_reg
    import glob
    name = port_name or (glob.glob("/dev/serial/by-id/usb-1a86_USB_Serial-if00-port0") or ["/dev/ttyUSB0"])[0]
    with serial.Serial(name, 115200, timeout=0.05) as port:
        write_reg(port, 0x06, RAW_MODE)
        regs = read_regs(port, 0x06, 1)
        port.write(frame(*DEFAULT_STREAM))
        time.sleep(0.2)
    return bool(regs) and regs[0] == RAW_MODE


# ---- the fit and its use --------------------------------------------------------

def fit_ellipsoid(m: np.ndarray):
    """General ellipsoid through the points: (centre, W) with |W (m - centre)| = the mean field size for every m.

    Quadric a x2 + b y2 + c z2 + 2f yz + 2g xz + 2h xy + 2p x + 2q y + 2r z = 1, solved by least squares, on the
    readings minus their sphere-fit centre: "= 1" fails when the origin lies near the surface, and on this car it
    did (2026-11-17: centre 0.54 from the origin, radius 0.59 -> radii 3.4 / 1.0 / 0.7, nonsense)."""
    a_s = np.column_stack([2 * m, np.ones(len(m))])
    shift = np.linalg.lstsq(a_s, (m * m).sum(axis=1), rcond=None)[0][:3]
    m = m - shift
    x, y, z = m[:, 0], m[:, 1], m[:, 2]
    d = np.column_stack([x * x, y * y, z * z, 2 * y * z, 2 * x * z, 2 * x * y, 2 * x, 2 * y, 2 * z])
    v = np.linalg.lstsq(d, np.ones(len(m)), rcond=None)[0]
    a = np.array([[v[0], v[5], v[4]], [v[5], v[1], v[3]], [v[4], v[3], v[2]]])
    b = v[6:9]
    centre = -np.linalg.solve(a, b)
    k = 1.0 + centre @ a @ centre
    mm = a / k
    vals, vecs = np.linalg.eigh(mm)
    if np.any(vals <= 0):
        raise ValueError(f"not an ellipsoid (eigenvalues {vals}): turn the car through more directions")
    radii = 1.0 / np.sqrt(vals)
    size = float(np.prod(radii) ** (1 / 3))                     # the earth's field, as the sensor counts it
    w = size * (vecs @ np.diag(np.sqrt(vals)) @ vecs.T)          # symmetric: no extra rotation of the axes
    return centre + shift, w, radii, size


def corrected(mag: np.ndarray, cal: dict) -> np.ndarray:
    return (np.asarray(mag, float).reshape(-1, 3) - np.array(cal["centre"])) @ np.array(cal["W"]).T


def heading_deg(mag, acc, cal: dict) -> np.ndarray:
    """Direction of the earth's horizontal field in the car's frame (deg), tilt-compensated. It turns the opposite
    way to the car, so the car's heading change is minus its change. Only differences mean anything here."""
    m = corrected(mag, cal)
    g = np.asarray(acc, float).reshape(-1, 3)
    up = g / np.linalg.norm(g, axis=1)[:, None]                  # the accelerometer reads +1 g up at rest
    xh = np.array([1.0, 0.0, 0.0]) - up[:, :1] * up              # the car's X axis laid flat
    xh /= np.linalg.norm(xh, axis=1)[:, None]
    yh = np.cross(up, xh)
    return np.degrees(np.arctan2(np.sum(m * yh, axis=1), np.sum(m * xh, axis=1)))


def load() -> dict | None:
    try:
        return json.loads(CAL_FILE.read_text())
    except (OSError, ValueError):
        return None


def coverage(acc: np.ndarray, within_deg: float = 35.0) -> list[bool]:
    up = acc / np.linalg.norm(acc, axis=1)[:, None]
    near = up @ DIRECTIONS.T > math.cos(math.radians(within_deg))
    return [bool(c) for c in near.sum(axis=0) >= 15]             # 15 frames = 0.3 s in that direction


# ---- the procedure ---------------------------------------------------------------

def main() -> None:
    from imu import Gy95t
    seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 60.0
    if not raw_mode():
        sys.exit("the IMU did not take raw mode (0x06 = 0x74): is it plugged in and no other program reading it?")
    print("IMU in raw mode (0x06 = 0x74, not saved)")
    imu = Gy95t().start()
    rows: list[tuple] = []
    stop = threading.Event()

    def collect():
        last = None
        while not stop.is_set():
            s = imu.latest()
            if s is not None and s is not last:
                last = s
                rows.append((s.t, *s.acc_g, *s.mag_gauss, *s.gyro_dps, s.temperature_c))
            time.sleep(0.004)

    th = threading.Thread(target=collect, daemon=True)
    th.start()
    try:
        # 2. settle
        print(f"\nstep 1: keep the car STILL until the field settles (up to {SETTLE_MAX_S:.0f} s) ...", flush=True)
        t0 = time.monotonic()
        prev = None
        while True:
            time.sleep(10.0)
            now = time.monotonic()
            w = np.array([r[4:7] for r in rows if r[0] >= now - 10.0])
            if len(w) < 100:
                continue
            mean = w.mean(axis=0)
            moved = None if prev is None else float(np.linalg.norm(mean - prev))
            print(f"  {now - t0:5.0f} s  field ({mean[0]:+.4f}, {mean[1]:+.4f}, {mean[2]:+.4f})"
                  + ("" if moved is None else f"  moved {moved:.4f} G in 10 s"), flush=True)
            if moved is not None and moved < STABLE_G:
                print("  settled.")
                break
            if now - t0 > SETTLE_MAX_S:
                print("  not settled in time; calibrating anyway (the result may be worse)")
                break
            prev = mean
        # 3. turn the car around
        input("\nstep 2: switch the LOAD POWER OFF, then press Enter and turn the car slowly in every direction "
              f"for {seconds:.0f} s ...")
        start = time.monotonic()
        while time.monotonic() - start < seconds:
            time.sleep(1.0)
            a = np.array([r[1:4] for r in rows if r[0] >= start])
            cov = coverage(a) if len(a) else [False] * len(DIRECTIONS)
            faces = "".join("x" if c else "." for c in cov[:6])
            corners = "".join("x" if c else "." for c in cov[6:])
            print(f"  {time.monotonic() - start:4.0f} s  covered {sum(cov):2d}/14   faces [{faces}] (+X -X +Y -Y up down)"
                  f"  corners [{corners}]", flush=True)
        print("  done: you can put the car down.")
    finally:
        stop.set()
        th.join(timeout=1.0)
        imu.close()
    data = np.array(rows, float)
    OUT.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    np.savetxt(OUT / f"magcal_{stamp}.csv", data, delimiter=",", fmt="%.5f",
               header="t,ax,ay,az,mx,my,mz,gx,gy,gz,temp", comments="")
    fit_and_save(data, start, stamp)


def refit(csv_path: str) -> None:
    """Fit again from a recording (magcal_<time>.csv): from 1 s before the car first turned to the end."""
    data = np.loadtxt(csv_path, delimiter=",", skiprows=1)
    turning = np.linalg.norm(data[:, 7:10], axis=1) > 5.0
    if not turning.any():
        sys.exit("the car never turned in this recording")
    start = data[np.argmax(turning), 0] - 1.0
    stamp = pathlib.Path(csv_path).stem.replace("magcal_", "")
    print(f"refit of {csv_path}: from {start - data[0, 0]:.1f} s")
    fit_and_save(data, start, stamp)


def fit_and_save(data: np.ndarray, start: float, stamp: str) -> None:
    sel = data[:, 0] >= start
    acc, mag = data[sel, 1:4], data[sel, 4:7]
    cov = coverage(acc)
    print(f"\n{len(mag)} readings while turning; directions covered {sum(cov)}/14")
    if sum(cov) < MIN_COVERAGE:
        sys.exit(f"too few directions (need {MIN_COVERAGE}): run it again and tilt the car further, also upside down")
    try:
        centre, w, radii, size = fit_ellipsoid(mag)
    except ValueError as exc:
        sys.exit(str(exc))
    cal = dict(centre=centre.tolist(), W=w.tolist(), field=size, radii=radii.tolist(), made=stamp,
               coverage=sum(cov), readings=int(len(mag)), mode="0x06=0x74 (raw)",
               note="m_corrected = W @ (m_raw - centre); X = car rear, Y = right, Z = up; raw/1000 as gauss")
    sizes = np.linalg.norm(corrected(mag, cal), axis=1)
    cal["size_spread"] = float(np.std(sizes) / size)
    print(f"hard iron (centre): ({centre[0]:+.4f}, {centre[1]:+.4f}, {centre[2]:+.4f}) G")
    print(f"ellipsoid radii:    {radii[0]:.4f} / {radii[1]:.4f} / {radii[2]:.4f}  (equal radii = no soft iron)")
    print(f"earth's field here: {size:.4f} (as raw/1000; Taiwan's is about 0.45 gauss, so the scale may be "
          f"{0.45 / size:.2f} x)")
    print(f"after the correction every reading should be the same size: spread {100 * cal['size_spread']:.1f} %"
          f" (a few % is good)")
    if CAL_FILE.exists():
        shutil.copy(CAL_FILE, CAL_FILE.with_suffix(f".json.bak-{stamp}"))
    CAL_FILE.write_text(json.dumps(cal, indent=1) + "\n")
    print(f"\nsaved {CAL_FILE} (raw data {OUT}/magcal_{stamp}.csv)")
    print("check it: python3 tools/imu_test.py spin raw   (the row '3D calibration (mag_cal.json)')")


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--refit":
        refit(sys.argv[2])
    else:
        main()
