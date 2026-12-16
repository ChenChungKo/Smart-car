#!/usr/bin/env python3
"""The whole arena as the car perceived it from all its stops, with no answer given: only its pictures, echoes and the
poses it got from the wall tags. Offline, on the tools/scene_capture.py places (route_follow_debug/scene/<layout>/NN).
truth.json is not read.

Each stop is sensed as tools/stop_map.py does (gimbal sweep, front CSI, ultrasonic; one stop's own map: a foot in any
of its pictures makes a cell occupied for that stop). The stops are then put together cell by cell, as an occupancy
grid adds evidence: a stop's camera foot +W_OCC, its seen floor -W_FREE, its echo arc +W_SONIC. The foot and the echo
are weighted by the distance (near is surer: a foot 25 cm away is good to 1-2 cm, one 50 cm away to 5); the floor by
free_model.json (tools/free_model.py, measured on stored runs): by the distance and by how near the stop's own foot
it lies, as a foot read too far leaves the floor just before it wrong, the more so the farther it is (from 30 cm a
cell 1-2 cm before the foot is inside the block one time in eight). An echo arc over open floor, or a foot nearer
than the thing, is outweighed by the floor other stops saw there.

A stop where the tags say the car leans more than SLOPE_DEG stands on the ramp: its floor is not the floor plane the
pictures are read on, so it adds nothing; its place is marked as sloped floor the car stood on.
The arena's size (arena_map.json, the frame the tags are given in) only tells walls from the things inside it.

    python3 tools/scene_map.py A
Writes route_follow_debug/scene/<layout>/map/perceived.png and perceived.json (the things found inside, the walls seen).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

SERVER = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SERVER))
sys.path.insert(0, str(SERVER / "tools"))
import stop_map as sm  # noqa: E402
from scene_eval import SCENE, place_pose  # noqa: E402

W_OCC, W_FREE, W_SONIC = 1.0, 0.5, 0.35
SURE = 0.45            # |evidence| from which a cell is called occupied / free
SLOPE_DEG = 4.0        # the flat arena leans the car 2 deg at most (A: -1.3 .. +2.1); the ramp 6.6
WALL_BAND_M = 0.04     # occupied cells this near the arena's edge are its wall
MIN_THING_CELLS = 12   # a thing inside is at least this many occupied cells (1 cm each)
PIVOT_M = 0.094        # the gimbal's pan axis ahead of the car centre (car_nav.json gimbal_tags)
BIN_DEG = 1.0
HIDDEN_PAST_M = 0.03   # floor this far beyond the first standing cell of a direction is hidden from that stop
NEARER_SHARE, NEARER_MAX_M, NEARER_GAP_M = 0.6, 0.30, 0.02     # fuse: a look from this share of the distance, this near, overrules
SPECK = 4              # SLAM-look cleaning: occupied groups under this many cells are noise
ISLAND = 30            # ... and free groups under this many cells
SLOPE_NEAR_M = 0.10    # a thing within this of where the car stood leaning is (at least partly) a slope it can drive on


def distance_weight(d: np.ndarray) -> np.ndarray:
    return np.clip(1.0 - (d - 0.30) / 0.30 * 0.6, 0.3, 1.0)


def bin_of(v: np.ndarray, edges) -> np.ndarray:
    """Index of the bin each value falls in; bins start at the edges (a value within 1e-6 below one counts as on it:
    1 cell in float32 m is 0.00999..), below the first is the first, the last runs on."""
    return np.clip(np.searchsorted(np.asarray(edges), np.asarray(v) + 1e-6, side="right") - 1, 0, len(edges) - 1)


def _free_model():
    p = SERVER / "free_model.json"
    if not p.exists():
        return None
    m = json.loads(p.read_text(encoding="utf-8"))
    return np.asarray(m["range_edges_m"]), np.asarray(m["gap_edges_m"]), np.asarray(m["weight"], np.float32)


FREE_MODEL = _free_model()


def free_weight(d: np.ndarray, gap: np.ndarray) -> np.ndarray:
    """What one look's "free" is worth at distance d (m, from the car centre) and gap (m, to that stop's nearest
    camera foot): free_model.json, or without it the distance alone."""
    if FREE_MODEL is None:
        return distance_weight(d)
    re, ge, w = FREE_MODEL
    return w[bin_of(d, re), bin_of(gap, ge)]


def foot_gap(s: dict) -> np.ndarray:
    """Per cell, m to the stop's own nearest camera foot (kept in the stop)."""
    if "gap" not in s:
        occ = unpack(s, "occ")
        s["gap"] = (cv2.distanceTransform((~occ).astype(np.uint8), cv2.DIST_L2, 5) * sm.CELL if occ.any()
                    else np.full(occ.shape, 9.0, np.float32))
    return s["gap"]


def sense_stop(job):
    layout, place, pans, pose = job
    s = sm.sense(layout, place, pans, pose)
    g = s["grid"]
    occ_cam = (s["occ"]["gimbal"] + s["occ"]["front"]) > 0
    free = ((s["free"]["gimbal"] + s["free"]["front"]) > 0) & ~occ_cam
    sonic = s["occ"]["sonic"] > 0
    return dict(place=place, pose=s["pose"], tilt=s["tilt"], occ=np.packbits(occ_cam), free=np.packbits(free),
                sonic=np.packbits(sonic), shape=occ_cam.shape)


def save_ros_map(evidence: np.ndarray, grid, out: Path, name: str = "map") -> np.ndarray:
    """The map as nav2_map_server reads it (map_saver_cli writes the same): <name>.pgm, white 254 free, black 0
    occupied, grey 205 unknown, top row = far y; <name>.yaml with the resolution and where the bottom-left cell is.
    Cleaned as a SLAM map looks: occupied specks under SPECK cells and free islands under ISLAND cells go unknown."""
    occ, free = evidence >= SURE, evidence <= -SURE
    n, lab, st, _ = cv2.connectedComponentsWithStats(occ.astype(np.uint8), connectivity=8)
    occ &= st[lab, cv2.CC_STAT_AREA] >= SPECK
    free &= ~occ
    n, lab, st, _ = cv2.connectedComponentsWithStats(free.astype(np.uint8), connectivity=4)
    free &= st[lab, cv2.CC_STAT_AREA] >= ISLAND
    img = np.full(occ.shape, 205, np.uint8)
    img[free] = 254
    img[occ] = 0
    img = img[::-1]
    cv2.imwrite(str(out / f"{name}.pgm"), img)
    (out / f"{name}.yaml").write_text(
        f"image: {name}.pgm\nmode: trinary\nresolution: {sm.CELL}\norigin: [{-sm.MARGIN}, {-sm.MARGIN}, 0.0]\n"
        "negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.25\n")
    return img


def unpack(s: dict, key: str) -> np.ndarray:
    n = s["shape"][0] * s["shape"][1]
    return np.unpackbits(s[key])[:n].reshape(s["shape"]).astype(bool)


def fuse(grid, stops: list[dict]) -> np.ndarray:
    """What every look says of a cell, added up; but what one claims to stand where a much nearer look saw floor, with the foot
    NEARER_GAP_M or more beyond, is left out (a foot read from 40 cm is drawn up to 3 cm too near; layout A, 2 maps: 14 false
    cells less, 1 true one)."""
    evidence = np.zeros((grid.ny, grid.nx))
    looks, nearest = [], np.full((grid.ny, grid.nx), np.inf)
    for s in stops:
        d = np.hypot(grid.x - s["pose"][0], grid.y - s["pose"][1])
        free = unpack(s, "free")
        if "shadow" in s:
            free &= ~s["shadow"]
        looks.append((s, d, free))
        near = free & (d <= NEARER_MAX_M) & (foot_gap(s) >= NEARER_GAP_M)
        nearest[near] = np.minimum(nearest[near], d[near])
    for s, d, free in looks:
        stands = distance_weight(d) * (W_OCC * unpack(s, "occ") + W_SONIC * unpack(s, "sonic"))
        evidence += np.where(nearest <= NEARER_SHARE * d, 0.0, stands) - W_FREE * free_weight(d, foot_gap(s)) * free
    return evidence.astype(np.float32)


def behind(grid, standing: np.ndarray, pose) -> np.ndarray:
    """Cells hidden from the gimbal's pan axis by a standing cell nearer along the same direction (1 deg bins)."""
    px, py, yaw = pose
    ox, oy = px + PIVOT_M * math.cos(yaw), py + PIVOT_M * math.sin(yaw)
    dx, dy = grid.x - ox, grid.y - oy
    r = np.hypot(dx, dy)
    b = np.floor((np.degrees(np.arctan2(dy, dx)) + 180.0) / BIN_DEG).astype(int) % int(360 / BIN_DEG)
    first = np.full(int(360 / BIN_DEG), np.inf)
    np.minimum.at(first, b[standing & (r > 0.12)], r[standing & (r > 0.12)])
    return r > first[b] + HIDDEN_PAST_M


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("layout")
    a = ap.parse_args()
    arena = json.loads((SERVER / "arena_map.json").read_text(encoding="utf-8"))
    size = tuple(arena.get("arena_size_m", sm.ARENA))
    jobs, skipped = [], []
    for d in sorted(p for p in (SCENE / a.layout).iterdir() if p.is_dir() and p.name.isdigit()):
        if not (d / "obs.json").exists():
            continue
        obs = json.loads((d / "obs.json").read_text(encoding="utf-8"))
        pp = place_pose(obs)
        if pp is None:
            skipped.append(f"{d.name}: too few tags for a pose")
            continue
        jobs.append((a.layout, d.name, [float(k) for k in obs["pans"]], pp[:3]))
    with Pool(4, initializer=sm.init) as pool:
        stops = pool.map(sense_stop, jobs)
    grid = sm.Grid()
    used = [s for s in stops if math.hypot(*s["tilt"]) <= SLOPE_DEG]
    sloped = [s for s in stops if math.hypot(*s["tilt"]) > SLOPE_DEG]
    evidence = fuse(grid, used)
    # A camera 7-11 cm above the floor sees no floor behind a wall or block 15 cm high: the floor one stop says it saw
    # beyond what the stops together are sure stands there was a foot it missed (the wall up close, A/07, A/16).
    hidden = 0
    for s in used:
        s["shadow"] = behind(grid, evidence >= SURE, s["pose"])
        hidden += int((s["shadow"] & unpack(s, "free")).sum())
    evidence = fuse(grid, used)
    print(f"floor claimed behind what stands (from the stop that claimed it), dropped: {hidden} cells")
    occupied, free = evidence >= SURE, evidence <= -SURE
    inside = (grid.x > 0) & (grid.x < size[0]) & (grid.y > 0) & (grid.y < size[1])
    edge = np.minimum.reduce([grid.x, size[0] - grid.x, grid.y, size[1] - grid.y])

    # walls: per side, the share of its length with an occupied cell within WALL_BAND_M of it
    walls = {}
    for name, sel, along in (("bottom (y=0)", np.abs(grid.y) < WALL_BAND_M, grid.x), ("top", np.abs(grid.y - size[1]) < WALL_BAND_M, grid.x),
                             ("left (x=0)", np.abs(grid.x) < WALL_BAND_M, grid.y), ("right", np.abs(grid.x - size[0]) < WALL_BAND_M, grid.y)):
        length = size[0] if name in ("bottom (y=0)", "top") else size[1]
        hit = np.unique(np.floor(along[sel & occupied] / 0.01).astype(int))
        walls[name] = round(100.0 * len(hit[(hit >= 0) & (hit < length / 0.01)]) / (length / 0.01), 1)

    # things inside: occupied cells away from the walls, grouped
    thing = (occupied & inside & (edge > WALL_BAND_M)).astype(np.uint8)
    joined = cv2.dilate(thing, np.ones((5, 5), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(joined)
    things = []
    for k in range(1, n):
        cells = (lab == k) & (thing > 0)
        if cells.sum() < MIN_THING_CELLS:
            continue
        xs, ys = grid.x[cells], grid.y[cells]
        (cx, cy), (w, h), ang = cv2.minAreaRect(np.column_stack([xs, ys]).astype(np.float32))
        box = cv2.boxPoints(((cx, cy), (w + 2 * SLOPE_NEAR_M, h + 2 * SLOPE_NEAR_M), ang)).astype(np.float32)
        stood = [s["place"] for s in sloped if cv2.pointPolygonTest(box, (float(s["pose"][0]), float(s["pose"][1])), False) >= 0]
        things.append(dict(centre_cm=[round(cx * 100, 1), round(cy * 100, 1)], seen_extent_cm=[round(max(w, h) * 100 + 1, 1), round(min(w, h) * 100 + 1, 1)],
                           cells=int(cells.sum()), seen_from=[s["place"] for s in used
                                                              if np.hypot(cx - s["pose"][0], cy - s["pose"][1]) < 0.55],
                           stood_on_slope=stood))
    things.sort(key=lambda t: (t["centre_cm"][1], t["centre_cm"][0]))

    a_in = inside.sum()
    print(f"{len(used)} stops used; on the ramp (lean > {SLOPE_DEG:.0f} deg, not used): "
          f"{', '.join(f'{s['place']} ({math.hypot(*s['tilt']):.1f} deg)' for s in sloped) or 'none'}; left out: {'; '.join(skipped) or 'none'}")
    print(f"inside the arena: free {free[inside].sum() / a_in * 100:.0f}%, occupied {occupied[inside].sum() / a_in * 100:.0f}%, "
          f"unknown {(~free & ~occupied)[inside].sum() / a_in * 100:.0f}%")
    print("walls seen (share of their length with a foot on them): " + ", ".join(f"{k} {v:.0f}%" for k, v in walls.items()))
    print(f"things inside ({len(things)}):  centre (x, y) cm   extent seen (long x short) cm   cells   stops that saw it near")
    for i, t in enumerate(things, 1):
        print(f"  {i:2d}  ({t['centre_cm'][0]:5.1f}, {t['centre_cm'][1]:5.1f})   {t['seen_extent_cm'][0]:5.1f} x {t['seen_extent_cm'][1]:4.1f}"
              f"   {t['cells']:5d}   {', '.join(t['seen_from'])}"
              + (f"   <- the car stood here leaning (stop {', '.join(t['stood_on_slope'])}): at least partly a slope it drives on" if t["stood_on_slope"] else ""))

    # picture
    k = 5
    img = np.full((grid.ny, grid.nx, 3), 175, np.uint8)
    strength = np.clip(np.abs(evidence) / 2.0, 0.35, 1.0)[..., None]
    img = np.where(free[..., None], (175 + (np.array([140, 225, 140]) - 175) * strength).astype(np.uint8), img)
    img = np.where(occupied[..., None], (175 + (np.array([40, 40, 210]) - 175) * strength).astype(np.uint8), img)
    img = cv2.resize(img[::-1], None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST)
    P = lambda x, y: (int(round((x + sm.MARGIN) / sm.CELL * k)), int(round((grid.ny - (y + sm.MARGIN) / sm.CELL) * k)))
    cv2.rectangle(img, P(0, 0), P(*size), (60, 60, 60), 1)
    for i, t in enumerate(things, 1):
        x, y = t["centre_cm"][0] / 100, t["centre_cm"][1] / 100
        cv2.putText(img, f"T{i}", (P(x, y)[0] + 8, P(x, y)[1] - 8), 0, 0.6, (0, 0, 120), 2)
    for s, colour in [(s, (255, 0, 0)) for s in used] + [(s, (0, 140, 255)) for s in sloped]:
        px, py, yaw = s["pose"]
        cv2.circle(img, P(px, py), 6, colour, -1)
        cv2.arrowedLine(img, P(px, py), P(px + 0.09 * math.cos(yaw), py + 0.09 * math.sin(yaw)), colour, 2, tipLength=0.35)
        cv2.putText(img, s["place"], (P(px, py)[0] - 22, P(px, py)[1] + 22), 0, 0.5, colour, 1)
    head = np.full((60, img.shape[1], 3), 255, np.uint8)
    cv2.putText(head, f"layout {a.layout}: perceived from {len(used)} stops, no answer used. T = things inside", (10, 22), 0, 0.55, (0, 0, 0), 1)
    cv2.putText(head, "green free, red occupied (darker = surer), grey unknown; blue stops, orange stop leaning (slope)",
                (10, 48), 0, 0.45, (0, 0, 0), 1)
    out = SCENE / a.layout / "map"
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "perceived.png"), np.vstack([head, img]))
    (out / "perceived.json").write_text(json.dumps(dict(stops=[dict(place=s["place"], pose=s["pose"], tilt=s["tilt"]) for s in used],
                                                        sloped=[dict(place=s["place"], pose=s["pose"], tilt=s["tilt"]) for s in sloped],
                                                        walls_seen_pct=walls, things=things), default=float, indent=1))
    pgm = save_ros_map(evidence, grid, out)
    view = cv2.resize(pgm, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
    view = cv2.copyMakeBorder(view, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=205)
    cv2.imwrite(str(out / "map_view.png"), view)
    print(f"-> {out / 'perceived.png'}; {out / 'map.pgm'} + map.yaml (nav2_map_server), preview {out / 'map_view.png'}")


if __name__ == "__main__":
    main()
