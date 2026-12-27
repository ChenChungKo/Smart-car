"""How well /turn and /drive do what they are asked, measured by the wall tags: one move per run.

    ros2 run car_bringup motion_check turn 90            # deg, + = left
    ros2 run car_bringup motion_check forward 0.3        # m; back, left, right too
    ros2 run car_bringup motion_check summary            # every move checked so far

Needs car.launch.py running with armed:=true (the move) and the tags in view. Before the move the car stands
STAND_S and the tag poses it gets (/tag_pose/<camera>, every camera) are put together; the same after the move,
once the car has stood SETTLE_S. That measure owes nothing to odometry or the gyro. The Kalman filter's pose
(/odometry/filtered) is printed beside it, and what the move itself says it did (the gyro's turn, odometry's
distance).

Put together: the median pose, the poses further than OUTLIER_M / OUTLIER_DEG from it left out, the rest weighed by
their covariance. A drive is measured along the heading the car had before it (and across it: the drift); a turn
by the heading change. Each check is added to motion_check.csv in ws/log (the container's /ws/log).
"""
from __future__ import annotations

import csv
import math
import sys
import threading
import time
from pathlib import Path

import rclpy
from car_interfaces.action import Drive, Turn
from geometry_msgs.msg import PoseWithCovarianceStamped
from nav_msgs.msg import Odometry
from rclpy.action import ActionClient
from rclpy.node import Node

STAND_S = 2.5
SETTLE_S = 1.0
OUTLIER_M, OUTLIER_DEG = 0.04, 4.0
CAMERAS = ("gimbal", "front", "rear", "right", "left")
CSV = Path("/ws/log/motion_check.csv")
FIELDS = ["time", "move", "asked", "reported", "tags", "tags_n", "tags_sd", "filter", "error_tags", "drift_cm",
          "heading_deg", "why"]
WAYS = {"forward": 0.0, "back": 180.0, "left": 90.0, "right": -90.0}


def yaw_of(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def wrap(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def combine(poses: list) -> dict | None:
    """poses: (x, y, yaw deg, var xy, var yaw, camera). The robust weighted mean (module text)."""
    if not poses:
        return None
    mx = sorted(p[0] for p in poses)[len(poses) // 2]
    my = sorted(p[1] for p in poses)[len(poses) // 2]
    ref = poses[0][2]
    myaw = ref + sorted(wrap(p[2] - ref) for p in poses)[len(poses) // 2]
    keep = [p for p in poses if math.hypot(p[0] - mx, p[1] - my) <= OUTLIER_M and abs(wrap(p[2] - myaw)) <= OUTLIER_DEG]
    if not keep:
        return None
    wxy = [1.0 / max(p[3], 1e-6) for p in keep]
    wyaw = [1.0 / max(p[4], 1e-6) for p in keep]
    x = sum(w * p[0] for w, p in zip(wxy, keep)) / sum(wxy)
    y = sum(w * p[1] for w, p in zip(wxy, keep)) / sum(wxy)
    yaw = myaw + sum(w * wrap(p[2] - myaw) for w, p in zip(wyaw, keep)) / sum(wyaw)
    spread = math.sqrt(sum((p[0] - x) ** 2 + (p[1] - y) ** 2 for p in keep) / len(keep))
    cams = {c: sum(1 for p in keep if p[5] == c) for c in CAMERAS}
    return dict(x=x, y=y, yaw=yaw, n=len(keep), dropped=len(poses) - len(keep), spread=spread,
                cams=", ".join(f"{c} {n}" for c, n in cams.items() if n))


class Check(Node):
    def __init__(self) -> None:
        super().__init__("motion_check")
        self.lock = threading.Lock()
        self.poses: list = []                # (monotonic, x, y, yaw deg, var xy, var yaw, camera)
        self.filter = None
        for cam in CAMERAS:
            self.create_subscription(PoseWithCovarianceStamped, f"tag_pose/{cam}", lambda m, c=cam: self._on_tag(m, c), 10)
        self.create_subscription(Odometry, "odometry/filtered", self._on_filter, 10)
        self.turn = ActionClient(self, Turn, "turn")
        self.drive = ActionClient(self, Drive, "drive")

    def _on_tag(self, m: PoseWithCovarianceStamped, cam: str) -> None:
        p, c = m.pose.pose, m.pose.covariance
        with self.lock:
            self.poses.append((time.monotonic(), p.position.x, p.position.y, math.degrees(yaw_of(p.orientation)),
                               max(c[0], c[7]), c[35], cam))

    def _on_filter(self, m: Odometry) -> None:
        p = m.pose.pose
        self.filter = (p.position.x, p.position.y, math.degrees(yaw_of(p.orientation)))

    def spin_for(self, seconds: float) -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.05)

    def connect(self, limit_s: float = 10.0) -> None:
        """Until the filter's first pose comes: the other nodes are found by then (discovery takes a few seconds), so the
        tags of the stand before the move are not missed."""
        end = time.monotonic() + limit_s
        while self.filter is None and time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.1)
        if self.filter is None:
            print(f"  no Kalman filter pose in {limit_s:.0f} s (ekf:=true?): the tags alone are measured")
        self.spin_for(0.5)

    def stand(self, what: str) -> dict | None:
        t0 = time.monotonic()
        self.spin_for(STAND_S)
        with self.lock:
            got = [(x, y, yaw, vxy, vyaw, cam) for t, x, y, yaw, vxy, vyaw, cam in self.poses if t >= t0]
        pose = combine(got)
        if pose is None:
            print(f"  {what}: no tags in {STAND_S:.1f} s ({len(got)} poses)")
        else:
            print(f"  {what}: tags ({pose['x'] * 100:.1f}, {pose['y'] * 100:.1f}) cm {pose['yaw']:+.1f} deg from "
                  f"{pose['n']} poses ({pose['cams']}; {pose['dropped']} left out, spread {pose['spread'] * 100:.1f} cm)")
        return pose

    def run(self, client: ActionClient, goal):
        if not client.wait_for_server(timeout_sec=5.0):
            raise SystemExit("motion_node does not answer: is car.launch.py running?")
        sent = client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, sent)
        handle = sent.result()
        if not handle.accepted:
            raise SystemExit("the move was refused (another move running?)")
        done = handle.get_result_async()
        rclpy.spin_until_future_complete(self, done)
        return done.result().result


def summary() -> None:
    if not CSV.exists():
        print("nothing checked yet")
        return
    rows = list(csv.DictReader(CSV.open(encoding="utf-8")))
    print(f"{'time':8} {'move':8} {'asked':>7} {'move says':>9} {'tags':>7} {'error':>7} {'drift':>6} {'filter':>7}  why")
    for r in rows:
        print(f"{r['time'][-8:]:8} {r['move']:8} {r['asked']:>7} {r['reported']:>9} {r['tags']:>7} {r['error_tags']:>7} "
              f"{r['drift_cm']:>6} {r['filter']:>7}  {r['why']}")
    for kind in ("turn", "drive"):
        errs = [abs(float(r["error_tags"])) for r in rows if r["error_tags"] not in ("", "-")
                and (r["move"] == "turn") == (kind == "turn")]
        if errs:
            unit = "deg" if kind == "turn" else "cm"
            print(f"{kind}s: {len(errs)} measured, error by the tags mean {sum(errs) / len(errs):.1f} {unit}, "
                  f"largest {max(errs):.1f} {unit}")


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--ros-args")]
    if not args or args[0] == "summary":
        summary()
        return
    move = args[0]
    if move not in ("turn", *WAYS) or len(args) < 2:
        raise SystemExit(__doc__)
    amount = float(args[1])
    rclpy.init()
    node = Check()
    try:
        print(f"{move} {amount:g}{' deg' if move == 'turn' else ' m'}")
        node.connect()
        before = node.stand("before")
        f0 = node.filter
        if move == "turn":
            r = node.run(node.turn, Turn.Goal(angle_deg=amount))
            reported = r.turned_deg
        else:
            r = node.run(node.drive, Drive.Goal(way=move, distance_m=amount, sonic_gap_m=-1.0 if move == "back" else 0.04))
            reported = r.moved_m
        print(f"  the move says: {reported:+.3f}{' deg (gyro)' if move == 'turn' else ' m (odometry)'}"
              + (f", heading {r.turned_deg:+.1f} deg" if move != "turn" else "") + (f"; stopped: {r.why}" if r.why else ""))
        node.spin_for(SETTLE_S)
        after = node.stand("after")
        f1 = node.filter
        row = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), move=move, asked=f"{amount:g}", reported=f"{reported:.3f}",
                   tags="-", tags_n="-", tags_sd="-", filter="-", error_tags="-", drift_cm="-", heading_deg="-", why=r.why)

        def measure(a, b):
            """(along the move: deg for a turn, m for a drive; drift m; heading change deg) from pose a to pose b."""
            dyaw = reported + wrap((b[2] - a[2]) - reported) if move == "turn" else wrap(b[2] - a[2])
            if move == "turn":
                return dyaw, math.hypot(b[0] - a[0], b[1] - a[1]), dyaw
            way = math.radians(a[2] + WAYS[move])
            dx, dy = b[0] - a[0], b[1] - a[1]
            return dx * math.cos(way) + dy * math.sin(way), -dx * math.sin(way) + dy * math.cos(way), dyaw

        if f0 is not None and f1 is not None:
            row["filter"] = f"{measure(f0, f1)[0] * (1 if move == 'turn' else 100):.1f}"
        if before is not None and after is not None:
            along, drift, dyaw = measure((before["x"], before["y"], before["yaw"]), (after["x"], after["y"], after["yaw"]))
            scale = 1.0 if move == "turn" else 100.0
            unit = "deg" if move == "turn" else "cm"
            err = along * scale - amount * scale
            row.update(tags=f"{along * scale:.1f}", tags_n=f"{before['n']}+{after['n']}",
                       tags_sd=f"{max(before['spread'], after['spread']) * 100:.1f}", error_tags=f"{err:+.1f}",
                       drift_cm=f"{drift * 100:.1f}", heading_deg=f"{dyaw:+.1f}")
            print(f"  by the tags: {along * scale:.1f} {unit} of {amount * scale:g} asked -> error {err:+.1f} {unit}"
                  + (f"; centre moved {drift * 100:.1f} cm" if move == "turn" else
                     f"; drift {drift * 100:+.1f} cm, heading {dyaw:+.1f} deg"))
        else:
            print("  by the tags: not measured (no tags before or after)")
        if row["filter"] != "-":
            print(f"  by the Kalman filter: {row['filter']} {'deg' if move == 'turn' else 'cm'}")
        new = not CSV.exists()
        CSV.parent.mkdir(parents=True, exist_ok=True)
        with CSV.open("a", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            if new:
                w.writeheader()
            w.writerow(row)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
