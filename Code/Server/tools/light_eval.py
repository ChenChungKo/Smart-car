#!/usr/bin/env python3
"""The foot line (foot_cam.py) on every saved patrol look, sorted by the light in the picture (nothing moves).

    python3 tools/light_eval.py              # all looks: measures + outcome per look, tables, contact sheets
    python3 tools/light_eval.py --every 3    # every third look (quicker)
    python3 tools/light_eval.py --table      # the tables again from the saved looks.csv (no image work)

The light is measured on the FREE floor: inside the ultrasonic's beam and nearer than its echo (less 4 cm; 55 cm
when there is no echo within 60 cm) nothing stands, so there whatever is darker than the bare floor is a shadow (or a
stain) and whatever has colour is a mirror image: the conditions that can fool the foot line, measured where they
cannot be a thing. (The grey and black foam has the floor's colour and is darker, so a shadow measure over the whole
picture counts the blocks' faces as well.) Per look:
  shadow    share of the free floor at under 0.85 of the bare floor's brightness, with the floor's colour
  edge      how sharp those shadows' borders are: the brightness step (share of the floor) across 6 rows, 90th pct
  mirror    share of the free floor with colour (the mirror image of a block or wall on the glossy floor)
  gloss     share of the free floor brighter than 1.3 x the bare floor (lamps mirrored in the floor)
  clipped   share of the lower picture with a channel at 250 or more (over-exposed)
  level     the bare floor's brightness (0-255);  cast: how far the floor's colour is from its usual (white balance)
and the outcome against the two references of foot_eval.py (the ultrasonic on the gimbal, the known walls):
  ok        echo 10-45 cm, the camera's nearest foot in the beam within 5 cm of it
  ok wall   the camera's nearest foot in the beam is on a known wall (within 4 cm), whatever the echo (a slanted
            wall throws the echo away: the corners)
  ok beside echo 10-45 cm matched by a camera foot within 25 deg (the ultrasonic's cone is wider than 12 deg)
  ok close  echo 10-45 cm, the thing reaches the frame bottom ("at least this near"), not farther than the echo
  nearer    echo 10-45 cm, the camera's foot more than 5 cm nearer     (a false obstacle - or the echo missed the thing)
  farther   echo 10-45 cm, the camera's foot more than 5 cm farther    (a foot missed or placed too far)
  none      echo 10-45 cm, no foot in the beam at all                  (missed)
  phantom   no echo within 60 cm, a camera foot within 40 cm in the beam  (a false obstacle - or the echo missed it)
  behind    share of the look's foot points more than 6 cm behind a wall (impossible: a missed foot)
Saves route_follow_debug/light_eval/: looks.csv, table.txt, contact sheets <class>_<outcome>.jpg (foot line drawn).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

SERVER = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(SERVER), str(SERVER / "tools")]
import foot_cam as fc  # noqa: E402
import foot_eval as fe  # noqa: E402

OUT = SERVER / "route_follow_debug" / "light_eval"
SHADOW_HI = 0.85       # foot_cam: a shadow is floor at 0.3-0.85 of the light
GLOSS = 1.30
CLIP = 250
FREE_MARGIN_M = 0.04   # the free floor ends this short of the echo (the beam's width, the echo's own error)
NO_ECHO_FREE_M = 0.55  # no echo within 60 cm: the beam is free this far
WALL_OK_M = 0.04       # a foot this near the known wall along its bearing is the wall's foot
WIDE_BEAM_DEG = 25.0   # the ultrasonic's cone is wider than the 12 deg used to pick the camera's foot
HARD_EDGE = 0.30       # brightness step across 6 rows at a shadow's border: sharper is a hard shadow
CLASSES = ("no floor", "over-exposed", "no free floor", "hard shadow", "soft shadow", "mirror image", "gloss",
           "colour cast", "plain")
OUTCOMES = ("ok", "ok wall", "ok beside", "ok close", "nearer", "farther", "none", "phantom")
TEXT_KEYS = ("run", "file", "outcome", "path", "light")


def camera() -> fc.FootCamera:
    car = json.loads((SERVER / "car_nav.json").read_text(encoding="utf-8"))
    cam = fc.FootCamera(car)
    cam.geometry["pitch_deg"] = float(car.get("nav", {}).get("gimbal_pitch_deg", cam.geometry["pitch_deg"]))
    return cam


def floor_ranges(cam: fc.FootCamera) -> np.ndarray:
    """(HEIGHT x scanned columns) metres from the camera to where each pixel's ray meets the floor (NaN: above)."""
    n = len(cam.columns)
    pix = np.column_stack([np.repeat(cam.columns, fc.HEIGHT), np.tile(np.arange(fc.HEIGHT), n)]).astype(float)
    pts = cam.project(pix, 0.0)
    m = cam.mount(0.0)
    return np.hypot(pts[:, 0] - m["x_m"], pts[:, 1] - m["y_m"]).reshape(n, fc.HEIGHT).T


def light_features(cam: fc.FootCamera, frame: np.ndarray, sc: fc.Scene, ranges: np.ndarray, echo) -> dict:
    below = cam.grid_rows > cam.horizon[None, :] + 4
    img = frame[:, cam.columns]
    out = dict(clipped=float(((img.max(axis=2) >= CLIP) & below).sum() / max(int(below.sum()), 1)),
               level=float(sc.level), u=float(sc.neutral[0]), v=float(sc.neutral[1]), floor_seen=int(sc.floor_seen),
               free_px=0, shadow=0.0, edge=0.0, mirror=0.0, gloss=0.0)
    if echo is not None and 0.10 <= echo <= 0.45:
        reach = echo - FREE_MARGIN_M
    elif echo is None or echo > 0.60:
        reach = NO_ECHO_FREE_M
    else:
        return out
    beam = np.abs(cam.angles) <= fe.BEAM_DEG
    with np.errstate(invalid="ignore"):
        free = (ranges < reach) & (ranges > 0.05) & beam[None, :] & below
    n = int(free.sum())
    out["free_px"] = n
    if n < 50:
        return out
    r = sc.ratio
    shadow = free & (r < SHADOW_HI) & (sc.chroma < fc.CHROMA_T)
    lit = free & (r > 0.92)
    step = np.zeros_like(r)
    step[3:-3] = np.abs(r[6:] - r[:-6])
    border = np.zeros_like(shadow)
    border[3:-3] = (shadow[6:] & lit[:-6]) | (shadow[:-6] & lit[6:])
    out.update(shadow=float(shadow.sum() / n),
               edge=float(np.percentile(step[border], 90)) if border.sum() >= 10 else 0.0,
               mirror=float((free & (sc.chroma > fc.FLOOR_CHROMA) & (r > 0.5)).sum() / n),
               gloss=float((free & (r > GLOSS)).sum() / n))
    return out


def beam_points(cam: fc.FootCamera, look: dict, view) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For every foot point: its range from the ultrasonic's face, its angle off the beam, and how far it is in front
    of the known wall along its bearing from the camera (about 0: on the wall; > 0: behind it)."""
    px, py, yaw = look["pose"]
    c, s = math.cos(yaw), math.sin(yaw)
    a = math.radians(look["pan"])
    son = np.array([fe.SONIC_PIVOT_M + fe.SONIC_ARM_M * math.cos(a), fe.SONIC_ARM_M * math.sin(a)])
    m = cam.mount(look["pan"])
    camxy = np.array([m["x_m"], m["y_m"]])
    pts = view.points[~np.isnan(view.points[:, 0])]
    if not len(pts):
        return np.zeros(0), np.zeros(0), np.zeros(0)
    d = pts - son
    rng = np.hypot(d[:, 0], d[:, 1])
    off = np.degrees(np.abs((np.arctan2(d[:, 1], d[:, 0]) - a + math.pi) % (2 * math.pi) - math.pi))
    dc = pts - camxy
    brg = np.arctan2(dc[:, 1], dc[:, 0]) + yaw
    cw = np.array([px + c * camxy[0] - s * camxy[1], py + s * camxy[0] + c * camxy[1]])
    wall = np.hypot(dc[:, 0], dc[:, 1]) - np.array([fe.wall_range(cw, b) for b in brg])
    return rng, off, wall


def outcome(look: dict, res: dict, beam) -> str | None:
    """The outcome against the echo, unless the walls explain it: a foot on a known wall is right whatever the echo
    says (a slanted wall throws the echo away), and an echo matched by a foot just outside the 12 deg beam came from
    there (the ultrasonic's cone is wider)."""
    rng, off, wall = beam
    e, cr = look["echo"], res.get("cam_range")
    inside = off <= fe.BEAM_DEG
    nearest_on_wall = False
    if inside.any():
        i = np.flatnonzero(inside)[np.argmin(rng[inside])]
        nearest_on_wall = abs(wall[i]) <= WALL_OK_M
    if e is not None and 0.10 <= e <= 0.45:
        if cr is not None and abs(cr - e) <= 0.05:
            return "ok"
        if cr is not None and cr < e:
            return "ok wall" if nearest_on_wall else "nearer"
        close = res.get("close_range")
        if cr is None and close is not None and close <= e + 0.05:
            return "ok close"             # the thing reaches the frame bottom: "at least this near", nearer than the echo
        beside = (off <= WIDE_BEAM_DEG) & (np.abs(rng - e) <= 0.05)
        if beside.any():
            return "ok beside"
        return "none" if cr is None else "farther"
    if (e is None or e > 0.60) and cr is not None and cr < 0.40:
        return "ok wall" if nearest_on_wall else "phantom"
    return None          # no reference for this look (echo 45-60 cm, or nothing either way)


def classify(row: dict, usual: tuple[float, float]) -> str:
    """One class per look, the first that applies."""
    if not row["floor_seen"]:
        return "no floor"
    if row["clipped"] > 0.02:
        return "over-exposed"
    if row["free_px"] < 50:
        return "no free floor"
    if row["shadow"] > 0.05:
        return "hard shadow" if row["edge"] > HARD_EDGE else "soft shadow"
    if row["mirror"] > 0.05:
        return "mirror image"
    if row["gloss"] > 0.03:
        return "gloss"
    if math.hypot(row["u"] - usual[0], row["v"] - usual[1]) > 0.10:
        return "colour cast"
    return "plain"


def run(every: int) -> list[dict]:
    cam = camera()
    ranges = floor_ranges(cam)
    rows = []
    looks = fe.looks()[::every]
    for i, look in enumerate(looks):
        frame = cv2.imread(look["path"])
        if frame is None:               # a picture cut short when the Pi lost power
            continue
        res = fe.measure(cam, look, frame)
        view = res["view"]
        row = dict(run=look["run"], file=Path(look["path"]).name, pan=look["pan"], echo=look["echo"],
                   cam_range=res.get("cam_range"), outcome=outcome(look, res, beam_points(cam, look, view)), points=res["n"])
        wd = res.get("wall_diff")
        row["behind"] = float((wd > 0.06).mean()) if wd is not None and len(wd) else 0.0
        row.update(light_features(cam, frame, view.scene, ranges, look["echo"]))
        row["path"] = look["path"]
        rows.append(row)
        if (i + 1) % 250 == 0:
            print(f"  {i + 1}/{len(looks)} looks", flush=True)
    return rows


def rates(rs: list[dict]) -> str:
    k = max(len(rs), 1)
    s = {o: 100.0 * sum(r["outcome"] == o for r in rs) / k for o in OUTCOMES}
    good = s["ok"] + s["ok wall"] + s["ok beside"] + s["ok close"]
    return (f"right {good:3.0f}%  nearer {s['nearer']:3.0f}%  farther {s['farther']:3.0f}%  none {s['none']:3.0f}%"
            f"  phantom {s['phantom']:3.0f}%")


def table(rows: list[dict]) -> str:
    seen = [r for r in rows if r["floor_seen"]]
    usual = (float(np.median([r["u"] for r in seen])), float(np.median([r["v"] for r in seen])))
    for r in rows:
        r["light"] = classify(r, usual)
    out = [f"{len(rows)} looks, {sum(r['outcome'] is not None for r in rows)} with a reference; the floor's usual colour "
           f"(log R/G, log B/G) = ({usual[0]:+.3f}, {usual[1]:+.3f})", "",
           "light class      looks  ref |   ok  on wall beside close |  nearer farther  none phantom | wrong | behind wall"]
    for cls in CLASSES + ("all",):
        rs = [r for r in rows if (cls == "all" or r["light"] == cls) and r["outcome"] is not None]
        if not rs:
            continue
        k = len(rs)
        pct = {o: 100.0 * sum(r["outcome"] == o for r in rs) / k for o in OUTCOMES}
        wrong = pct["nearer"] + pct["farther"] + pct["none"] + pct["phantom"]
        every = [r for r in rows if cls == "all" or r["light"] == cls]
        pts = sum(r["points"] for r in every)
        behind = sum(r["behind"] * r["points"] for r in every) / max(pts, 1)
        out.append(f"{cls:15s} {len(every):5d} {k:4d} | {pct['ok']:4.0f}% {pct['ok wall']:6.0f}% {pct['ok beside']:5.0f}% {pct['ok close']:4.0f}% |"
                   f" {pct['nearer']:6.0f}% {pct['farther']:6.0f}% {pct['none']:4.0f}% {pct['phantom']:6.0f}% | {wrong:4.0f}% | {100.0 * behind:5.1f}%")
    out += ["", "class rules (the first that applies): no floor; clipped > 2 %; free floor < 50 px; shadow on the free floor",
            f"> 5 % (edge > {HARD_EDGE} hard, else soft); mirror image > 5 %; gloss > 3 %; colour cast > 0.10; else plain.",
            "", "the outcomes by one measure at a time (looks with a reference and free floor):"]
    ref = [r for r in rows if r["outcome"] is not None and r["free_px"] >= 50]
    for f, edges in (("shadow", (0, 0.01, 0.05, 0.15, 0.40, 1.01)), ("edge", (0, 0.001, 0.2, 0.3, 0.5, 9)),
                     ("mirror", (0, 0.01, 0.05, 0.20, 1.01)), ("gloss", (0, 0.005, 0.03, 1.01)),
                     ("level", (0, 90, 130, 170, 256))):
        out.append(f"  {f}")
        for lo, hi in zip(edges[:-1], edges[1:]):
            rs = [r for r in ref if lo <= r[f] < hi]
            if rs:
                out.append(f"    {lo:7.3f} - {hi:7.3f}: {len(rs):4d} looks   {rates(rs)}")
    return "\n".join(out)


def contact_sheets(rows: list[dict], per: int = 16) -> None:
    cam = camera()
    rng = np.random.default_rng(0)
    for cls in CLASSES:
        for oc in OUTCOMES:
            rs = [r for r in rows if r["light"] == cls and r["outcome"] == oc]
            if not rs:
                continue
            pick = [rs[i] for i in sorted(rng.choice(len(rs), min(per, len(rs)), replace=False))]
            tiles = []
            for r in pick:
                frame = cv2.imread(r["path"])
                img = cam.draw(cam.observe(frame, r["pan"], keep_frame=True))
                echo = "-" if r["echo"] is None else f"{r['echo'] * 100:.0f}"
                seen = "-" if r["cam_range"] is None else f"{r['cam_range'] * 100:.0f}"
                text = f"{r['run'][4:]} {r['file']} echo {echo} cam {seen}"
                cv2.putText(img, text, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
                cv2.putText(img, text, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                tiles.append(cv2.resize(img, (320, 240)))
            while len(tiles) % 4:
                tiles.append(np.zeros_like(tiles[0]))
            sheet = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])
            cv2.imwrite(str(OUT / f"{cls.replace(' ', '_')}_{oc}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 80])


def load(csv_path: Path) -> list[dict]:
    rows = []
    with open(csv_path) as f:
        for r in csv.DictReader(f):
            rows.append({k: (v if k in TEXT_KEYS else float(v)) if v not in ("", "None") else None for k, v in r.items()})
    for r in rows:
        r["floor_seen"] = int(r["floor_seen"])
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--table", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    csv_path = OUT / "looks.csv"
    rows = load(csv_path) if args.table else run(args.every)
    text = table(rows)
    print(text)
    (OUT / "table.txt").write_text(text + "\n")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    if not args.table:
        for old in OUT.glob("*.jpg"):
            old.unlink()
        contact_sheets(rows)
    print(f"\nsaved {OUT}/looks.csv, table.txt and the contact sheets <class>_<outcome>.jpg")


if __name__ == "__main__":
    main()
