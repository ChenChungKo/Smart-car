#!/usr/bin/env python3
"""Shadows taken out of a gimbal picture before the foot line is looked for (nothing moves).

A shadow is the same floor under less light: every colour channel is multiplied by the same share, so in log(R),
log(G), log(B) a shadow only adds the same amount to all three, and its edge is soft (the arena's lamps are large, a
shadow fades over many pixels). A thing standing on the floor has an edge of its own: sharp, and often a change of
colour. So, in the log picture:
1. the change from each pixel to the next (the gradient) is computed for the brightness and for the colour;
2. a change that is soft (under SOFT per pixel) and does not change the colour is light, not a thing: it is set to 0;
3. the picture is rebuilt from the changes that are left (a Poisson equation, solved with the cosine transform);
4. the rebuilt picture is set to the original's brightness where nothing was taken out (the lit floor).
What was taken out (original minus rebuilt) is the light: shadows, the lamps' gradient across the floor, soft shading.

    python3 tools/shadow_free.py RUN/LOOK [RUN/LOOK ...]     # e.g. 20261114-153044/00060; panels in the scratch folder
    python3 tools/shadow_free.py --out DIR RUN/LOOK ...

Each panel: original | the light taken out (darker = more shadow) | the picture without shadows, then the foot line
of foot_cam.py on the original and on the shadow-free picture.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.fft import dctn, idctn

SERVER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SERVER))

SCALE = 4           # the light is worked out on a picture this many times smaller (160 x 120)
SOFT = 0.12         # log-brightness change per small pixel below which an edge is light (a shadow to 0.5 over 6 px: 0.12)
COLOUR = 0.06       # log-colour change per small pixel above which the edge is a thing's, however soft
DARK = 12.0         # below this (0-255) a pixel's colour is noise: its changes are kept as they are


def _grad(a: np.ndarray):
    gx = np.zeros_like(a)
    gy = np.zeros_like(a)
    gx[:, :-1] = a[:, 1:] - a[:, :-1]
    gy[:-1, :] = a[1:, :] - a[:-1, :]
    return gx, gy


def _poisson(gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
    """The picture whose forward differences are closest to gx, gy (Neumann border), up to a constant."""
    div = np.zeros_like(gx)
    div[:, 0] = gx[:, 0]
    div[:, 1:] = gx[:, 1:] - gx[:, :-1]
    div[0, :] += gy[0, :]
    div[1:, :] += gy[1:, :] - gy[:-1, :]
    h, w = div.shape
    lam = (2 * np.cos(np.pi * np.arange(w) / w) - 2)[None, :] + (2 * np.cos(np.pi * np.arange(h) / h) - 2)[:, None]
    lam[0, 0] = 1.0
    f = dctn(div, type=2, norm="ortho") / lam
    f[0, 0] = 0.0
    return idctn(f, type=2, norm="ortho")


def remove_shadows(bgr: np.ndarray):
    """(shadow-free BGR uint8, light: log share of the light per pixel (0 = fully lit, -0.7 = half), light-edge mask).

    Worked out on a picture SCALE times smaller: averaging SCALE x SCALE pixels takes out the sensor noise, which is
    otherwise as large as a soft shadow's change per pixel. The light is one smooth field (a shadow dims all three
    channels alike), so it is solved there and enlarged back; each pixel is then divided by it."""
    h, w = bgr.shape[:2]
    small = cv2.resize(bgr, (w // SCALE, h // SCALE), interpolation=cv2.INTER_AREA).astype(np.float32) + 1.0
    logc = np.log(small)                                 # B, G, R
    lum = logc.mean(axis=2)
    u, v = logc[:, :, 2] - logc[:, :, 1], logc[:, :, 0] - logc[:, :, 1]
    lx, ly = _grad(lum)
    ux, uy = _grad(u)
    vx, vy = _grad(v)
    soft = np.hypot(lx, ly) < SOFT
    same_colour = np.hypot(np.hypot(ux, uy), np.hypot(vx, vy)) < COLOUR
    lit = small.max(axis=2) > DARK
    light_edge = soft & same_colour & lit
    gx = np.where(light_edge, lx, 0.0)
    gy = np.where(light_edge, ly, 0.0)
    light = _poisson(gx, gy)
    light -= np.percentile(light, 95)                    # the best-lit share of the picture is "fully lit"
    light = np.minimum(light, 0.0)
    full = cv2.resize(light.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    free = np.clip(bgr.astype(np.float32) * np.exp(-full)[:, :, None], 0, 255).astype(np.uint8)
    return free, full, light_edge


def _feet_drawing(cam, bgr):
    from foot_cam import HEIGHT
    cols, rows, tops, kinds, sc = cam.feet(bgr, full=True)
    out = bgr.copy()
    for c, r, k in zip(cols, rows, kinds):
        if 0 <= r < HEIGHT:
            cv2.circle(out, (int(c), int(r)), 4, (0, 255, 255) if k == 1 else (255, 0, 255), -1)
        elif r == HEIGHT:
            cv2.circle(out, (int(c), HEIGHT - 4), 4, (0, 0, 255), -1)
    return out


def panel(path: Path, cam=None):
    bgr = cv2.imread(str(path))
    free, light, _ = remove_shadows(bgr)
    shade = np.clip(255 + light * 255 / 1.2, 0, 255).astype(np.uint8)    # 0 taken out: white; -1.2 (0.3 of the light): black
    shade = cv2.cvtColor(shade, cv2.COLOR_GRAY2BGR)
    top = np.hstack([bgr, shade, free])
    if cam is None:
        return top
    blank = np.full_like(bgr, 40)
    cv2.putText(blank, path.parent.parent.name[-6:] + "/" + path.stem, (20, 60), 0, 1.0, (255, 255, 255), 2)
    cv2.putText(blank, "left: feet on original", (20, 120), 0, 0.8, (255, 255, 255), 2)
    cv2.putText(blank, "right: feet without shadows", (20, 160), 0, 0.8, (255, 255, 255), 2)
    bottom = np.hstack([_feet_drawing(cam, bgr), blank, _feet_drawing(cam, free)])
    return np.vstack([top, bottom])


def main():
    import json
    import tempfile
    ap = argparse.ArgumentParser()
    ap.add_argument("looks", nargs="+", help="RUN/LOOK, e.g. 20261114-153044/00060")
    ap.add_argument("--out", default=tempfile.gettempdir())
    ap.add_argument("--no-feet", action="store_true")
    args = ap.parse_args()
    cam = None
    if not args.no_feet:
        import foot_cam
        car = json.loads((SERVER / "car_nav.json").read_text(encoding="utf-8"))
        cam = foot_cam.FootCamera(car)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for look in args.looks:
        run, name = look.split("/")
        p = SERVER / "route_follow_debug/patrol" / run / "looks" / (name if name.endswith(".jpg") else name + ".jpg")
        img = panel(p, cam)
        dst = out / f"shadow_{run[-6:]}_{p.stem}.jpg"
        cv2.imwrite(str(dst), img)
        print(dst)


if __name__ == "__main__":
    main()
