#!/usr/bin/env python3
"""One stop's gimbal sweep drawn like a lidar scan (offline, from a saved patrol run; nothing moves).

At a stop the car stands still and the gimbal turns; every look has the picture, the pan, the ultrasonic range and the
car pose (from the wall tags). Each picture's foot line (foot_cam.py) is put on the floor plane, so each image column
gives one range along one bearing, the way a lidar beam does.

    python3 tools/foot_scan.py RUN [--stop N] [--out file.jpg]     # RUN: a folder under route_follow_debug/patrol
    python3 tools/foot_scan.py RUN --list                           # the stops in that run

Picture (car frame, car centre at 0, forward = up):
  left   top view: camera foot points (solid within the 50 cm patrol uses, hollow beyond), points the camera can only
         say are "at least this near" (foam reaching the picture bottom), ultrasonic echoes with their 12 deg beam,
         and the arena walls placed by the tag pose (only as a guide: blocks are not known)
  right  the same as range against bearing (what a lidar's polar plot shows)
  bottom every picture of the sweep with its foot line (yellow) and blind columns (magenta)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SERVER = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SERVER))
sys.path.insert(0, str(SERVER / "tools"))
import foot_cam  # noqa: E402
import foot_eval as fe  # noqa: E402
from route_common import SONIC_ARM_M, SONIC_PIVOT_M  # noqa: E402

SHOW_M = 1.2            # draw camera points up to this range from the camera (patrol uses only MAX_RANGE_M)
CAR_W, CAR_L = 0.17, 0.25


def stops(run):
    """The run's stops: consecutive looks with the same pose, at least 3 pans."""
    out, cur = [], []
    for r in (r for r in fe.looks() if r["run"] == run):
        if cur and math.hypot(r["pose"][0] - cur[-1]["pose"][0], r["pose"][1] - cur[-1]["pose"][1]) < 0.01 \
                and abs(r["pose"][2] - cur[-1]["pose"][2]) < math.radians(2) and r["t"] - cur[-1]["t"] < 5:
            cur.append(r)
        else:
            if cur:
                out.append(cur)
            cur = [r]
    if cur:
        out.append(cur)
    return [s for s in out if len({round(x["pan"]) for x in s}) >= 3]


def to_car(pose, xy):
    """World point -> car frame."""
    px, py, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = xy[..., 0] - px, xy[..., 1] - py
    return np.stack([c * dx + s * dy, -s * dx + c * dy], -1)


def look_points(cam, look):
    """Foot points (car frame) of one look without the patrol's 50 cm cut, plus its blind 'at least this near' points."""
    frame = cv2.imread(look["path"])
    view = cam.observe(frame, look["pan"], keep_frame=True)
    seen = (view.rows >= 0) & (view.rows < foot_cam.HEIGHT) & view.usable
    pts = np.full((len(view.cols), 2), np.nan)
    if seen.any():
        pts[seen] = cam.project(np.column_stack([view.cols[seen], view.rows[seen]]), look["pan"])
    m = cam.mount(look["pan"])
    reach = np.hypot(pts[:, 0] - m["x_m"], pts[:, 1] - m["y_m"])
    pts[~(reach < SHOW_M)] = np.nan
    return pts, reach, view


def echo_point(look):
    """The ultrasonic's face and its echo point in the car frame (None without an echo)."""
    a = math.radians(look["pan"])
    face = np.array([SONIC_PIVOT_M + SONIC_ARM_M * math.cos(a), SONIC_ARM_M * math.sin(a)])
    if look["echo"] is None:
        return face, None
    return face, face + look["echo"] * np.array([math.cos(a), math.sin(a)])


def walls_in_car(pose):
    w, h = fe.ARENA
    corners = np.array([[0, 0], [w, 0], [w, h], [0, h], [0, 0]], float)
    return to_car(pose, corners)


def draw(run, stop, out):
    car = json.loads((SERVER / "car_nav.json").read_text(encoding="utf-8"))
    cam = foot_cam.FootCamera(car)
    pose = stop[0]["pose"]
    looks = sorted(stop, key=lambda r: r["pan"])
    # one look per pan (the latest), so a repeated pan does not pile up
    by_pan = {}
    for r in looks:
        by_pan[round(r["pan"])] = r
    looks = [by_pan[k] for k in sorted(by_pan)]

    fig = plt.figure(figsize=(15, 7.2), dpi=100)
    ax = fig.add_axes([0.04, 0.08, 0.42, 0.84])
    pax = fig.add_axes([0.53, 0.12, 0.45, 0.76])
    ink, muted = "#222222", "#888888"
    cam_c, near_c, echo_c, wall_c = "#1f6fd1", "#c2185b", "#e65100", "#9e9e9e"

    wl = walls_in_car(pose)
    ax.plot(-wl[:, 1], wl[:, 0], color=wall_c, lw=1.5, ls="--", zorder=1)
    for r in (0.2, 0.4, 0.6, 0.8, 1.0):
        ax.add_patch(plt.Circle((0, 0), r, fill=False, color="#dddddd", lw=0.8, zorder=0))
        ax.text(0.01, r + 0.01, f"{r * 100:.0f} cm", color=muted, fontsize=8)
    ax.add_patch(plt.Rectangle((-CAR_W / 2, -CAR_L / 2), CAR_W, CAR_L, fill=False, color=ink, lw=1.2))
    ax.annotate("", xy=(0, CAR_L / 2 + 0.05), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=ink))

    rows = []            # bearing (deg, + left), range (m from car centre), kind
    thumbs = []
    for lk in looks:
        pts, reach, view = look_points(cam, lk)
        ok = ~np.isnan(pts[:, 0])
        near = ok & (reach < foot_cam.MAX_RANGE_M)
        far = ok & ~near
        ax.scatter(-pts[near, 1], pts[near, 0], s=6, color=cam_c, zorder=3, linewidths=0)
        ax.scatter(-pts[far, 1], pts[far, 0], s=8, facecolors="none", edgecolors=cam_c, linewidths=0.6, zorder=3)
        if len(view.close):
            ax.scatter(-view.close[:, 1], view.close[:, 0], s=6, color=near_c, zorder=3, marker="x", linewidths=0.8)
        for p, kind in ((pts[near], "cam"), (pts[far], "cam_far"), (view.close, "blind")):
            for x, y in p:
                rows.append((math.degrees(math.atan2(y, x)), math.hypot(x, y), kind))
        face, hit = echo_point(lk)
        if hit is not None:
            a = math.radians(lk["pan"])
            arc = np.linspace(a - math.radians(fe.BEAM_DEG), a + math.radians(fe.BEAM_DEG), 20)
            ax.plot(-(face[1] + lk["echo"] * np.sin(arc)), face[0] + lk["echo"] * np.cos(arc), color=echo_c, lw=1.6, zorder=4)
            rows.append((math.degrees(math.atan2(hit[1], hit[0])), float(np.hypot(*hit)), "echo"))
        t = cam.draw(view)
        cv2.putText(t, f"pan {lk['pan']:+.0f}", (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(t, f"pan {lk['pan']:+.0f}", (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
        e = "no echo" if lk["echo"] is None else f"echo {lk['echo'] * 100:.0f} cm"
        cv2.putText(t, e, (8, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(t, e, (8, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 140, 255), 2, cv2.LINE_AA)
        thumbs.append(t)

    lim = 1.05
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-0.45, lim)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#cccccc")
    ax.set_title(f"{run}  stop at x {pose[0]:.2f} y {pose[1]:.2f} m, heading {math.degrees(pose[2]):.0f} deg  "
                 f"(top view, forward = up)", fontsize=10, color=ink, loc="left")
    handles = [
        plt.Line2D([], [], ls="", marker="o", ms=4, color=cam_c, label="camera foot point (within 50 cm, used)"),
        plt.Line2D([], [], ls="", marker="o", ms=5, mfc="none", color=cam_c, label="camera foot point (50-120 cm, not used)"),
        plt.Line2D([], [], ls="", marker="x", ms=5, color=near_c, label="camera: foam reaches picture bottom (at least this near)"),
        plt.Line2D([], [], color=echo_c, lw=1.6, label="ultrasonic echo (12 deg beam)"),
        plt.Line2D([], [], color=wall_c, lw=1.5, ls="--", label="arena wall placed by the tag pose (blocks unknown)"),
    ]
    ax.legend(handles=handles, loc="lower left", fontsize=7.5, frameon=False)

    # range against bearing
    b = np.array([r[0] for r in rows])
    rg = np.array([r[1] for r in rows])
    k = np.array([r[2] for r in rows])
    bb = np.linspace(-180, 180, 721)
    wall_rng = []
    for d in bb:
        a = pose[2] + math.radians(d)
        wall_rng.append(fe.wall_range(pose[:2], a))
    pax.plot(bb, np.array(wall_rng) * 100, color=wall_c, lw=1.5, ls="--", label="arena wall (tag pose)")
    m = k == "cam"
    pax.scatter(b[m], rg[m] * 100, s=5, color=cam_c, linewidths=0, label="camera (used)")
    m = k == "cam_far"
    pax.scatter(b[m], rg[m] * 100, s=7, facecolors="none", edgecolors=cam_c, linewidths=0.5, label="camera (not used)")
    m = k == "blind"
    pax.scatter(b[m], rg[m] * 100, s=8, color=near_c, marker="x", linewidths=0.7, label="camera: at least this near")
    m = k == "echo"
    pax.scatter(b[m], rg[m] * 100, s=40, color=echo_c, zorder=5, label="ultrasonic")
    pax.set_xlim(150, -150)
    pax.set_ylim(0, 130)
    pax.set_xlabel("bearing from the car's forward axis (deg, + = left)", fontsize=9, color=ink)
    pax.set_ylabel("range from the car centre (cm)", fontsize=9, color=ink)
    pax.axhline(foot_cam.MAX_RANGE_M * 100 + SONIC_PIVOT_M * 100, color="#cccccc", lw=0.8)
    pax.grid(color="#eeeeee", lw=0.6)
    for s in ("top", "right"):
        pax.spines[s].set_visible(False)
    pax.tick_params(colors=muted, labelsize=8)
    pax.set_title("the same scan as range against bearing (like a lidar polar plot)", fontsize=10, color=ink, loc="left")
    pax.legend(fontsize=7.5, frameon=False, loc="upper right")

    fig.canvas.draw()
    top = np.asarray(fig.canvas.buffer_rgba())[:, :, :3][:, :, ::-1].copy()
    plt.close(fig)
    ink_rows = np.where((top < 250).any(axis=(1, 2)))[0]          # trim the blank band above and below the plots
    top = top[max(ink_rows[0] - 12, 0):ink_rows[-1] + 12]

    w = top.shape[1]
    n = len(thumbs)
    per = math.ceil(n / math.ceil(n / 7))            # at most 7 a row, rows evenly filled
    tw = w // per
    th = int(tw * 0.75)
    strip_rows = []
    for i in range(0, n, per):
        row = [cv2.resize(t, (tw, th)) for t in thumbs[i:i + per]]
        row += [np.full((th, tw, 3), 255, np.uint8)] * (per - len(row))
        strip_rows.append(np.hstack(row))
    strip = np.vstack(strip_rows)
    strip = cv2.copyMakeBorder(strip, 0, 0, 0, w - strip.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255))
    cv2.imwrite(str(out), np.vstack([top, strip]), [cv2.IMWRITE_JPEG_QUALITY, 90])
    return len(looks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--stop", type=int, help="index from --list (default: the stop with the most pans)")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()
    ss = stops(a.run)
    if a.list or not ss:
        for i, s in enumerate(ss):
            print(i, f"t {s[0]['t']:.1f}", len(s), "looks, pans", sorted({round(x['pan']) for x in s}),
                  "pose", [round(v, 3) for v in s[0]["pose"]])
        return
    i = a.stop if a.stop is not None else max(range(len(ss)), key=lambda j: len({round(x["pan"]) for x in ss[j]}))
    out = Path(a.out) if a.out else SERVER / "route_follow_debug" / "foot_scan" / f"{a.run}_stop{i}.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    n = draw(a.run, ss[i], out)
    print(f"{out}  ({n} pans)")


if __name__ == "__main__":
    main()
