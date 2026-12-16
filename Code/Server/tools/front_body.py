#!/usr/bin/env python3
"""Where a fixed CSI camera sees its own car: per pixel column, the lowest row that shows the scene.

The front fisheye looks down 15 deg from the bumper: the bottom of its picture is the car's red wheel guards and bumper,
and outside its image circle it is black. foot_cam.FootCamera(car, "front") reads each column only above that, as the
gimbal camera reads from the frame bottom.

The car is in every picture, the scene is not: the median of many pictures taken at different places (the scene
captures, tools/scene_capture.py) blurs the scene into grey floor and walls and keeps the car as it is. A pixel is the
car where that median is dark (the black rim, the mounts) or strongly coloured (the red guards); the floor and walls of
the median are neither. Per column, going up from the bottom, the scene starts at the first run of RUN rows that are not
the car, MARGIN rows inside it; where red or black comes again above that (the side guards, with a bit of floor showing under
them), above that too: until 2026-12-08 the side guards were read as things beside the car.

    python3 tools/front_body.py                      # front, from route_follow_debug/scene/*/*/front_*.jpg
    python3 tools/front_body.py --camera rear --show body.png
Writes calibration_patterns/captures/<camera>/body_rows.json and colour_shading.npz.

The lens colours the picture: the same floor is green in its middle and pink to its sides, 0.25 apart in log(R/G), log(B/G),
where a thing is told from the floor at 0.16-0.35 (2026-12-08, explore-20261208-151428/03: bare floor read as a thing beside the
car, the mapping stopped). It is the lens's, the same by day and by lamp light, so it is measured once (colour_shading: the
floor of many pictures, each less its own white balance) and foot_cam takes it out: 0.08 left.

It also measures the camera's floor colour. foot_cam takes the least blue colour that fills the lower picture as the
floor, and none at all when even that is bluer than BLUE_ONLY (the gimbal camera's floor is 0.0 in log B/R, a blue
wall up close 0.3 and more). The front CSI shows the floor at 0.0-0.3: with the gimbal's limit it found no floor in 13
of 20 places. Its limit is the bluest floor of these pictures + BLUE_MARGIN.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import cv2
import numpy as np

SERVER = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SERVER))
import foot_cam as fc  # noqa: E402

DARK_V = 45          # median brighter than this (0-255) is not the black rim or a mount
COLOUR_S = 0.35      # median saturation above this is the car's red (the scene's median is greyish)
RUN = 10             # rows of scene in a row that start it
MARGIN = 4           # rows inside the scene, for the blur and the car's small shifts on its springs
SHADING_IMAGES = 120
BLUE_MARGIN = 0.05   # the camera's floor may be this much bluer than the bluest floor of the pictures


def body_rows(frames: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    st = np.stack([cv2.resize(f, (fc.WIDTH, fc.HEIGHT), interpolation=cv2.INTER_AREA) for f in frames])
    med = np.median(st, axis=0).astype(np.uint8)
    hsv = cv2.cvtColor(med, cv2.COLOR_BGR2HSV)
    car = (hsv[..., 2] < DARK_V) | (hsv[..., 1] > COLOUR_S * 255)
    rows = np.full(fc.WIDTH, -1, int)
    for c in range(fc.WIDTH):
        run = 0
        for r in range(fc.HEIGHT - 1, -1, -1):
            run = run + 1 if not car[r, c] else 0
            if run >= RUN:
                rows[c] = r + RUN - 1 - MARGIN
                break
    return rows, med


def above_guards(rows: np.ndarray, med: np.ndarray, horizon: np.ndarray) -> np.ndarray:
    """rows, moved up over what is the car's (red or black) between them and the horizon."""
    hue, sat, val = cv2.split(cv2.cvtColor(med, cv2.COLOR_BGR2HSV))
    car = (val < DARK_V) | ((sat > COLOUR_S * 255) & ((hue < 15) | (hue > 150)))
    car = cv2.morphologyEx(car.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    out = rows.copy()
    for c in np.flatnonzero(rows >= 0):
        r0 = int(max(horizon[c], 0)) + 1
        up = np.flatnonzero(car[r0:rows[c] + 1, c])
        if len(up):
            out[c] = r0 + up[0] - 1 - MARGIN if up[0] > MARGIN + 3 else -1
    return out


def log_colours(bgr: np.ndarray, columns: np.ndarray):
    f = cv2.GaussianBlur(cv2.resize(bgr, (fc.WIDTH, fc.HEIGHT), interpolation=cv2.INTER_AREA), (5, 5), 0)[:, columns].astype(np.float32) + 1.0
    return np.log(f[:, :, 2] / f[:, :, 1]), np.log(f[:, :, 0] / f[:, :, 1]), f.max(axis=2)


def colour_shading(cam, frames) -> dict:
    """{u, v}: per row and scanned column how far the lens shifts log(R/G), log(B/G); a 4th order surface, 0 in the median."""
    cam.shading = None
    floors, shades = [], {}
    for bgr in frames:
        cam.memory = ((0.0, 0.0), 150.0)
        rows = cam.feet(bgr)[1]
        u, v, y = log_colours(bgr, cam.columns)
        top = np.where(rows < 0, cam.horizon + 12, np.where(rows >= fc.HEIGHT, fc.HEIGHT, rows + 6))      # floor: under the column's foot
        ok = cam.valid & (cam.grid_rows > top[None, :]) & (y > 60) & (y < 250)
        if ok.sum() > 3000:
            floors.append((u, v, ok))
    seen = np.array([ok for _u, _v, ok in floors])
    often = seen.sum(axis=0) >= max(8, 0.1 * len(floors))
    x, y = np.meshgrid(cam.columns / fc.WIDTH * 2 - 1, np.arange(fc.HEIGHT) / fc.HEIGHT * 2 - 1)
    basis = np.stack([x ** a * y ** b for a in range(5) for b in range(5 - a)], axis=-1)
    for k, name in enumerate("uv"):
        z, s = np.array([f[k] for f in floors]), np.zeros(x.shape)
        for _ in range(6):                           # each picture's white balance and the lens's surface in turn
            own = np.array([np.median((q - s)[ok]) for q, ok in zip(z, seen)])
            m = np.full(x.shape, np.nan)
            m[often] = np.nanmedian(np.where(seen, z - own[:, None, None], np.nan)[:, often], axis=0)
            s = basis @ np.linalg.lstsq(basis[often], m[often], rcond=None)[0]
            s -= np.median(s[often])
        shades[name] = np.clip(s, s[often].min(), s[often].max()).astype(np.float32)      # where no floor was seen: not beyond what was
    return shades


def floor_blues(cam, frames) -> list[float]:
    """Per picture the log(B/R) of the least blue colour filling its lower part (the floor, as foot_cam finds it)."""
    out = []
    for bgr in frames:
        img = cv2.resize(bgr, (fc.WIDTH, fc.HEIGHT), interpolation=cv2.INTER_AREA)
        f = cv2.GaussianBlur(img, (5, 5), 0)[:, cam.columns].astype(np.float32) + 1.0
        u, v, y = np.log(f[:, :, 2] / f[:, :, 1]), np.log(f[:, :, 0] / f[:, :, 1]), f.max(axis=2)
        if cam.shading is not None:
            u, v = u - cam.shading[0], v - cam.shading[1]
        below = (cam.grid_rows > cam.horizon[None, :] + 4) & cam.valid
        lit = below & (y > max(fc.MIN_LIT, 0.4 * fc._share(y[below], 0.95)))
        n = cam._neutral(u, v, lit, blue_only=9.0)
        if n is not None:
            out.append(float(n[1] - n[0]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", default="front")
    ap.add_argument("--images", help="glob of the pictures (default: the scene captures of this camera)")
    ap.add_argument("--shading-images", help="glob of the pictures for the lens's colours (default: the start pictures of all scene captures)")
    ap.add_argument("--show", help="write the median picture with the line drawn")
    a = ap.parse_args()
    paths = sorted(glob.glob(a.images or str(SERVER / "route_follow_debug" / "scene" / "*" / "*" / f"{a.camera}_*.jpg")))
    if len(paths) < 10:
        sys.exit(f"{len(paths)} pictures: need 10 or more taken at different places")
    frames = [cv2.imread(p) for p in paths]
    rows, med = body_rows(frames)
    out = fc.CALIB_DIR.parent / a.camera / fc.BODY_ROWS_FILE
    data = {"camera": a.camera, "width": fc.WIDTH, "height": fc.HEIGHT, "pictures": len(paths),
            "rule": f"median of the pictures; car = V < {DARK_V} or S > {COLOUR_S}; first {RUN} rows "
                    f"of scene from the bottom, {MARGIN} rows inside", "rows": rows.tolist()}
    car = json.loads((SERVER / "car_nav.json").read_text(encoding="utf-8"))
    cam = fc.FootCamera(car, a.camera)
    rows = above_guards(rows, med, np.interp(np.arange(fc.WIDTH), cam.columns, cam.horizon))
    data["rows"], data["rule"] = rows.tolist(), data["rule"] + "; above the guards"
    data["blue_only"] = cam.blue_only
    out.write_text(json.dumps(data) + "\n")
    many = sorted(glob.glob(a.shading_images or str(SERVER / "route_follow_debug" / "scene" / "*" / "[0-9][0-9]" / f"{a.camera}_start.jpg")))
    many = many[::max(1, round(len(many) / SHADING_IMAGES))]
    shade = colour_shading(fc.FootCamera(car, a.camera), [cv2.imread(p) for p in many])
    np.savez_compressed(out.with_name(fc.SHADING_FILE), **shade)
    print(f"the lens's colours from {len(many)} pictures: " + ", ".join(f"{k} {s.min():+.2f}..{s.max():+.2f}" for k, s in shade.items()))
    floors = floor_blues(fc.FootCamera(car, a.camera), frames)
    data["floor_blue"] = [round(b, 3) for b in floors]
    data["blue_only"] = round(max(floors) + BLUE_MARGIN, 3)
    out.write_text(json.dumps(data) + "\n")
    print(f"{len(paths)} pictures -> {out}; scene from row {rows.max()} (middle) up, {int((rows < 0).sum())} columns all car; "
          f"floor log(B/R) {min(floors):+.2f}..{max(floors):+.2f} -> blue_only {data['blue_only']:+.2f}")
    if a.show:
        for c in range(0, fc.WIDTH, 2):
            if rows[c] >= 0:
                cv2.circle(med, (c, int(rows[c])), 1, (0, 255, 0), -1)
        cv2.imwrite(a.show, med)


if __name__ == "__main__":
    main()
