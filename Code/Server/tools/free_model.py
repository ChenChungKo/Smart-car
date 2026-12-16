#!/usr/bin/env python3
"""How much one stop's "this floor is free" is worth, measured: the inverse sensor model of the free floor
(Thrun, Burgard, Fox: Probabilistic Robotics 9.3, learning it from data) for scene_map.fuse and explore_map's gain.

Offline, on stored runs (route_follow_debug/scene/<run>/NN, as explore_map.py keeps them) and the true block places of
their layout (truth.json, only here: this is a calibration). Every stop is sensed as the car senses it
(scene_map.sense_stop); each cell it calls free is binned by
  - its distance from the car's centre, and
  - its distance to the stop's own nearest camera foot (a foot read 2-3 cm too far makes the floor just before it wrong),
and counted as truly floor (2+ cm from any block/wall) or truly inside a block (2+ cm in); the 2 cm band between is
the poses' and the truth's own slack and is not counted. Per bin e = P(inside a block | called free) (Jeffreys:
(k + 0.5) / (n + 1)), and the weight one look gets is the log-odds it earns over the prior, against what a look with
the error E_CAP earns:
    w = clip((logit(1 - e) - logit(1 - p_block)) / (logit(1 - E_CAP) - logit(1 - p_block)), 0, 1)
so a bin as good as E_CAP or better counts fully (1), a bin no better than the prior counts nothing (0). The looks of
different stops are added as independent (the occupancy grid's assumption); E_CAP caps what one look is worth.

    python3 tools/free_model.py explore-20261206-171549 explore-20261206-173136 ...   [--layout A] [--e-cap 0.003]
Writes free_model.json (read by tools/scene_map.py) and prints the table.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

SERVER = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(SERVER), str(SERVER / "tools")]
import scene_map as smap  # noqa: E402
import stop_map as sm  # noqa: E402
from scene_eval import ARENA, SCENE, Truth, place_pose  # noqa: E402

RANGE_EDGES_M = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65]
GAP_EDGES_M = [0.0, 0.01, 0.02, 0.03, 0.04, 0.06, 0.08, 0.12, 0.20]
SLACK_CELLS = 2            # the truth's and the poses' slack: cells this near a block's edge are not counted


def sense(job):
    run, place = job
    obs = json.loads((SCENE / run / place / "obs.json").read_text(encoding="utf-8"))
    if not obs.get("pans"):
        return None
    pp = place_pose(obs)
    if pp is None:
        return None
    s = smap.sense_stop((run, place, [float(k) for k in obs["pans"]], pp[:3]))
    return None if math.hypot(*s["tilt"]) > smap.SLOPE_DEG else s


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--layout", default="A", help="whose truth.json the runs were driven on")
    ap.add_argument("--e-cap", type=float, default=0.003, help="the error of a look that counts fully")
    a = ap.parse_args()
    g = sm.Grid()
    lab = Truth(SCENE / a.layout / "truth.json").label(g.x, g.y)
    solid = lab > 0                                   # blocks and walls (the ramp is floor the car may drive on)
    into = cv2.distanceTransform(solid.astype(np.uint8), cv2.DIST_L2, 5)
    off = cv2.distanceTransform((~solid).astype(np.uint8), cv2.DIST_L2, 5)
    inside = (g.x > 0) & (g.x < ARENA[0]) & (g.y > 0) & (g.y < ARENA[1])
    floor, block = inside & (off >= SLACK_CELLS), inside & (into >= SLACK_CELLS)
    p_block = float((solid & inside).sum() / inside.sum())
    jobs = [(r, p.name) for r in a.runs for p in sorted((SCENE / r).iterdir())
            if p.is_dir() and p.name.isdigit() and (p / "obs.json").exists()]
    t0 = time.monotonic()
    with Pool(4, initializer=sm.init) as pool:
        stops = [s for s in pool.map(sense, jobs) if s is not None]
    nr, ng = len(RANGE_EDGES_M), len(GAP_EDGES_M)
    n_floor, n_block = np.zeros((nr, ng), np.int64), np.zeros((nr, ng), np.int64)
    for s in stops:
        free = smap.unpack(s, "free")
        rb = smap.bin_of(np.hypot(g.x - s["pose"][0], g.y - s["pose"][1]), RANGE_EDGES_M)
        gb = smap.bin_of(smap.foot_gap(s), GAP_EDGES_M)
        np.add.at(n_floor, (rb[free & floor], gb[free & floor]), 1)
        np.add.at(n_block, (rb[free & block], gb[free & block]), 1)
    e = (n_block + 0.5) / (n_floor + n_block + 1.0)
    logit = lambda p: np.log(p / (1.0 - p))
    l0 = logit(1.0 - p_block)
    w = np.clip((logit(1.0 - e) - l0) / (logit(1.0 - a.e_cap) - l0), 0.0, 1.0)
    out = dict(
        notes=["tools/free_model.py: weight of one stop's free floor, by the cell's distance from the car centre (rows) "
               "and from the stop's own nearest camera foot (columns); bins start at the edges (m), the last runs on."],
        made=time.strftime("%Y-%m-%d %H:%M"), layout=a.layout, runs=a.runs, stops=len(stops), e_cap=a.e_cap,
        p_block=round(p_block, 4), range_edges_m=RANGE_EDGES_M, gap_edges_m=GAP_EDGES_M,
        weight=np.round(w, 3).tolist(), error=np.round(e, 5).tolist(),
        cells=(n_floor + n_block).tolist())
    (SERVER / "free_model.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"{len(stops)} stops of {len(a.runs)} runs in {time.monotonic() - t0:.0f} s; blocks {100 * p_block:.1f}% of the arena")
    print("weight (rows: from the car centre, cm; columns: from its own nearest foot, cm)")
    print("        " + "".join(f"{f'{x * 100:.0f}+':>6s}" for x in GAP_EDGES_M))
    for i, r in enumerate(RANGE_EDGES_M):
        print(f"{r * 100:4.0f}+  " + "".join(f"{v:6.2f}" for v in w[i]) + f"   n={int((n_floor + n_block)[i].sum())}")
    print(f"-> {SERVER / 'free_model.json'}")


if __name__ == "__main__":
    main()
