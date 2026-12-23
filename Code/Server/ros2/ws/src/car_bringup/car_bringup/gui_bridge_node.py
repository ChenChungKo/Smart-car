"""ROS 2 -> the car's desktop window (tools/gy95t_viewer.py, 車上 IMU): what its gauges, maps, cameras and motor bars show
while ROS has the hardware.

It only listens: it publishes nothing and moves nothing. The window is an ordinary program on the Pi, without ROS, so what
is on the topics is written for it as the files it already reads from the car's own driving tools (tools/live_view.py):

  /dev/shm/car_live.json      10 times a second: the IMU, the wheels' duties, the car's pose on both maps; "ros": true
  /dev/shm/car_ros/live.json  twice a second, when something changed: what runs, why a map is empty, trails, the plan
  /dev/shm/car_ros/arena.png  the arena's map (arena_map, the tags' map frame), 1 px a cell, as map_saver writes it
  /dev/shm/car_ros/lidar.png  slam_toolbox's map: only what the lidar saw
  /dev/shm/car_ros/live_gimbal.jpg, live_front.jpg    twice a second, 400 x 300

The two maps have frames of their own and nothing is laid over from one to the other: the arena's pose is the Kalman
filter's (tags, odometry, gyro), the lidar's is slam_toolbox's (/pose, carried on by /odom until its next scan), so they
can be compared.

The window touches /dev/shm/car_view_open once a second. While it is closed nothing is written, and only what the maps and
the trails need is subscribed to. Messages that come more often than they are shown are taken as bytes and only the
last one is unpacked (raw=True): unpacking every one is most of what a Python node costs.

Parameters (car.launch.py sets them): armed; lidar (none, scan, slam, both: what to say when there is no map);
arena_map, lidar_map (topics, "" = none); tags (the arena's position is being worked out); gimbal, front (cameras on).
"""
from __future__ import annotations

import json
import math
import os
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, Vector3Stamped
from nav_msgs.msg import OccupancyGrid, Odometry, Path as PathMsg
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import Image, Imu, LaserScan, MagneticField, Temperature
from std_msgs.msg import Int32MultiArray

from car_bringup.car_server import CAR_DIR
from car_bringup.spin import spin
from csi_shm import ShmFrameReader       # Code/Server/csi_shm.py
from imu import G                        # Code/Server/imu.py

SHARED = Path("/dev/shm/car_live.json")          # tools/live_view.py SHARED
ROOT = Path("/dev/shm/car_ros")
WINDOW = Path("/dev/shm/car_view_open")          # tools/map_panel.py touches it
SHARE_S, STATE_S = 0.1, 0.5
WINDOW_S = 3.0                    # the window touched it this long ago: it is closed
OTHER_S = 2.0                     # a driving tool wrote SHARED this short ago: the window shows that one
STALE_S = 1.0                     # older readings are not passed on
SCAN_LOST_S = 2.0
LOCATED_M = 0.3                   # 1 sigma: before the first tag the filter's is 1 m
TRAIL_STEP_M, TRAIL_KEEP = 0.01, 3000
POSE_STEP_M, POSE_STEP_RAD = 0.003, math.radians(0.3)     # smaller is noise: the window would redraw a standing car
ODOM_KEEP = 150                   # 5 s of /odom: a /pose is of a scan a little while ago
PICTURE = (400, 300)
NO_LIDAR = {"none": "這次沒有開光達（lidar:=none）。\n要光達地圖：啟動時加 lidar:=both",
            "scan": "光達有開，但沒有建圖（lidar:=scan）。\n要光達地圖：啟動時加 lidar:=both"}


def yaw_of(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def seconds(stamp) -> float:
    return stamp.sec + stamp.nanosec * 1e-9


def wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def compose(a: tuple, b: tuple) -> tuple:
    """Pose b, given in a's frame, in the frame a is given in."""
    c, s = math.cos(a[2]), math.sin(a[2])
    return a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], wrap(a[2] + b[2])


def inverse(a: tuple) -> tuple:
    c, s = math.cos(a[2]), math.sin(a[2])
    return -c * a[0] - s * a[1], s * a[0] - c * a[1], -a[2]


def as_picture(grid: OccupancyGrid) -> np.ndarray:
    """254 free, 0 occupied, 205 unknown; the top row is the far y (map_saver's map.pgm)."""
    cells = np.asarray(grid.data, np.int8).reshape(grid.info.height, grid.info.width)[::-1]
    out = np.full(cells.shape, 205, np.uint8)
    out[(cells >= 0) & (cells <= 25)] = 254
    out[cells >= 65] = 0
    return out


def at_time(poses, t: float):
    """The pose at t from (stamp, pose) in order of time, between the two nearest; the first or last one outside them. A turning
    car's 30 poses a second are 2 degrees apart: the nearest one would put a far wall off."""
    before = None
    for stamp, pose in poses:
        if stamp >= t:
            if before is None:
                return pose
            t0, p0 = before
            k = (t - t0) / (stamp - t0) if stamp > t0 else 1.0
            return p0[0] + k * (pose[0] - p0[0]), p0[1] + k * (pose[1] - p0[1]), wrap(p0[2] + k * wrap(pose[2] - p0[2]))
        before = (stamp, pose)
    return before[1] if before is not None else None


class Last:
    """The last message of a topic, still packed, and when it came."""

    def __init__(self, kind):
        self.kind, self.data, self.t = kind, None, -1e9

    def __call__(self, data: bytes) -> None:
        self.data, self.t = data, time.monotonic()

    def age(self) -> float:
        return time.monotonic() - self.t

    def get(self, within: float = STALE_S):
        return deserialize_message(self.data, self.kind) if self.data is not None and self.age() < within else None


class Track:
    """Where the car is on one map, and has been."""

    def __init__(self):
        self.pose, self.trail = None, []

    def move(self, pose) -> None:
        if pose is None:
            self.pose = None
            return
        old = self.pose
        if old is None or math.hypot(pose[0] - old[0], pose[1] - old[1]) > POSE_STEP_M or abs(wrap(pose[2] - old[2])) > POSE_STEP_RAD:
            self.pose = tuple(round(float(v), 4) for v in pose)
        if not self.trail or math.hypot(pose[0] - self.trail[-1][0], pose[1] - self.trail[-1][1]) > TRAIL_STEP_M:
            self.trail.append((round(float(pose[0]), 3), round(float(pose[1]), 3)))
            del self.trail[:-TRAIL_KEEP]


class GuiBridge(Node):
    def __init__(self) -> None:
        super().__init__("gui_bridge")

        def param(name, default):
            return self.declare_parameter(name, default).value
        self.armed, self.tags = bool(param("armed", False)), bool(param("tags", True))
        self.mode = str(param("lidar", "none"))
        arena_map, lidar_map = str(param("arena_map", "map")), str(param("lidar_map", ""))
        use_front = bool(param("front", True))
        self.owner = CAR_DIR.stat()               # the container's root writes for the Pi's user, whose tools write SHARED too
        ROOT.mkdir(exist_ok=True)
        os.chown(ROOT, self.owner.st_uid, self.owner.st_gid)
        for old in ROOT.iterdir():                # an earlier run's
            old.unlink()

        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)     # a map sent before this node was up
        self.grids, self.maps = {}, {}            # map -> the message not written yet; what live.json says about it
        for name, topic in (("arena", arena_map), ("lidar", lidar_map)):
            if topic:
                self.create_subscription(OccupancyGrid, topic, lambda m, n=name: self.grids.__setitem__(n, m), latched)
        self.filtered = Last(Odometry)
        self.create_subscription(Odometry, "odometry/filtered", self.filtered, qos_profile_sensor_data, raw=True)
        # only while the window is open (_watch): name -> topic, and its last message
        self.topics = {"imu": (Imu, "imu/data"), "rpy": (Vector3Stamped, "imu/module_rpy"), "mag": (MagneticField, "imu/mag"),
                       "temp": (Temperature, "imu/temperature"), "pwm": (Int32MultiArray, "base/wheel_pwm"), "scan": (LaserScan, "scan")}
        if bool(param("gimbal", True)):
            self.topics["gimbal"] = (Image, "camera/gimbal/image_raw")
        self.last, self.watching = {name: Last(kind) for name, (kind, _) in self.topics.items()}, []
        self.plan, self.goal = [], None
        self.create_subscription(PathMsg, "lap/plan", self._on_plan, 2)
        self.create_subscription(PoseStamped, "lap/goal", self._on_goal, 2)
        self.odoms, self.shift = deque(maxlen=ODOM_KEEP), None        # shift: odom's origin on the lidar's map
        if lidar_map:
            self.create_subscription(Odometry, "odom", self._on_odom, 20)
            self.create_subscription(PoseWithCovarianceStamped, "pose", self._on_slam_pose, 5)

        self.front = ShmFrameReader("front") if use_front else None
        self.arena, self.lidar = Track(), Track()
        self.turned, self.yaw = 0.0, None         # deg since the start, never wrapped; the last yaw
        self.mine, self.said, self.next_state, self.warned = None, None, 0.0, 0.0
        self.create_timer(SHARE_S, self._tick)
        self.get_logger().info(f"for the car's window: {SHARED}, {ROOT}; lidar:={self.mode}")

    # ---- topics ------------------------------------------------------------------------------------
    def _on_plan(self, m: PathMsg) -> None:
        self.plan = [(round(p.pose.position.x, 3), round(p.pose.position.y, 3)) for p in m.poses]
        if not self.plan:
            self.goal = None

    def _on_goal(self, m: PoseStamped) -> None:
        self.goal = (m.pose.position.x, m.pose.position.y)

    def _on_odom(self, m: Odometry) -> None:
        p = m.pose.pose
        self.odoms.append((seconds(m.header.stamp), (p.position.x, p.position.y, yaw_of(p.orientation))))

    def _on_slam_pose(self, m: PoseWithCovarianceStamped) -> None:
        """Where slam_toolbox puts the car at a scan: with /odom at that moment it says where odom's origin is on its map
        (the map -> odom of REP 105, which it sends to nobody in lidar:=both)."""
        if not self.odoms:
            return
        odom = at_time(self.odoms, seconds(m.header.stamp))
        p = m.pose.pose
        self.shift = compose((p.position.x, p.position.y, yaw_of(p.orientation)), inverse(odom))

    # ---- writing -----------------------------------------------------------------------------------
    def _write(self, path: Path, data: bytes) -> os.stat_result:
        """Whole or not at all, and the Pi user's: that one could not replace root's file in /dev/shm."""
        tmp = ROOT / f"{path.name}.new"
        tmp.write_bytes(data)
        os.chown(tmp, self.owner.st_uid, self.owner.st_gid)
        os.replace(tmp, path)
        return path.stat()

    def _tick(self) -> None:
        try:
            self._follow()
            now = time.time()
            try:
                looked = now - WINDOW.stat().st_mtime < WINDOW_S
            except OSError:
                looked = False
            self._watch(looked)
            if not looked:
                return
            if now >= self.next_state:
                self.next_state = now + STATE_S
                self._state()
                self._pictures()
            self._share(now)
        except Exception as exc:  # noqa: BLE001   nothing of the window's may end the node; said, not more than every 10 s
            if time.monotonic() - self.warned > 10.0:
                self.warned = time.monotonic()
                self.get_logger().warn(f"not written: {exc!r}")

    def _follow(self) -> None:
        m = self.filtered.get()
        located = m is not None and math.sqrt(max(m.pose.covariance[0], m.pose.covariance[7], 0.0)) < LOCATED_M
        self.arena.move((m.pose.pose.position.x, m.pose.pose.position.y, yaw_of(m.pose.pose.orientation)) if located else None)
        self.lidar.move(compose(self.shift, self.odoms[-1][1]) if self.shift is not None else None)

    def _watch(self, looked: bool) -> None:
        if looked and not self.watching:
            for name, (kind, topic) in self.topics.items():
                # best effort: one that is lost is not sent again. A picture is 1 MB: none waits in line
                qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT) if name == "gimbal" else qos_profile_sensor_data
                self.watching.append(self.create_subscription(kind, topic, self.last[name], qos, raw=True))
        elif not looked and self.watching:
            for sub in self.watching:
                self.destroy_subscription(sub)
            self.watching = []

    def _share(self, now: float) -> None:
        try:                                      # a driving tool of the car's own writes it: hands off
            there = SHARED.stat()
            if there.st_ino != self.mine and now - there.st_mtime < OTHER_S:
                return
        except OSError:
            pass
        out = dict(t=now, root=str(ROOT), pid=os.getpid(), ros=True, armed=self.armed, imu=None, pwm=None,
                   at=self.arena.pose, lidar_at=self.lidar.pose)
        pwm = self.last["pwm"].get()
        if pwm is not None:
            out["pwm"] = [int(v) for v in pwm.data]
        i, mag, rpy, temp = (self.last[n].get(5.0 if n == "temp" else STALE_S) for n in ("imu", "mag", "rpy", "temp"))
        if None not in (i, mag, rpy, temp):       # the window's gauges need them all (the temperature comes once a second)
            a, w = i.linear_acceleration, i.angular_velocity
            # back to the module's axes (X rear, Y right) and counts: what the window makes its gauges from
            f = mag.magnetic_field
            imu = dict(acc=[round(v / G * 2048) for v in (-a.x, -a.y, a.z)],
                       gyr=[round(math.degrees(v) * 16.4) for v in (-w.x, -w.y, w.z)],
                       mag=[round(v * 1e4 * 1000) for v in (-f.x, -f.y, f.z)], temp=temp.temperature,
                       roll=math.degrees(rpy.vector.x), pitch=math.degrees(rpy.vector.y), yaw=math.degrees(rpy.vector.z))
            yaw = yaw_of(i.orientation)
            self.turned += math.degrees(wrap(yaw - self.yaw)) if self.yaw is not None else 0.0
            self.yaw = yaw
            out.update(imu=imu, turned=(self.turned, self.last["imu"].t), bias=0.0)
        self.mine = self._write(SHARED, json.dumps(out).encode()).st_ino

    def _state(self) -> None:
        for name in list(self.grids):
            grid = self.grids.pop(name)
            if grid.info.width and grid.info.height:
                self._write(ROOT / f"{name}.png", cv2.imencode(".png", as_picture(grid), [cv2.IMWRITE_PNG_COMPRESSION, 1])[1].tobytes())
                o = grid.info.origin.position
                self.maps[name] = dict(res=grid.info.resolution, origin=(o.x, o.y), stamp=time.time())
        state = dict(ros=True, doing="ROS 2：用牆上的標籤定位" if self.mode != "slam" else "ROS 2", why=self._why_arena(),
                     pose=self.arena.pose, trail=self.arena.trail, path=self.plan, goal=self.goal, look=None, maps=self.maps,
                     lidar=dict(doing="ROS 2：光達地圖", why=self._why_lidar(), pose=self.lidar.pose, trail=self.lidar.trail))
        data = json.dumps(state, ensure_ascii=False).encode()
        if data != self.said:                     # the window draws again when the file is new
            self._write(ROOT / "live.json", data)
            self.said = data

    def _why_arena(self) -> str:
        if self.mode == "slam":
            return "這次是 lidar:=slam：沒有用標籤定位，\n看上面的「光達地圖」"
        if not self.tags:
            return "沒有開定位（localize、ekf 或相機關著）：不知道車在哪裡"
        if self.arena.pose is None:
            return "還沒看到牆上的標籤：不知道車在哪裡"
        return ""

    def _why_lidar(self) -> str:
        if self.mode in NO_LIDAR:
            return NO_LIDAR[self.mode]
        scan = self.last["scan"]
        if scan.data is None:
            return "光達還沒有資料：啟動要幾秒，\n一直沒有就檢查 USB 線"
        if scan.age() > SCAN_LOST_S:
            return "光達沒有新資料了：檢查 USB 線"
        return "" if "lidar" in self.maps else "光達有資料，等第一張地圖"

    def _pictures(self) -> None:
        image = self.last["gimbal"].get() if "gimbal" in self.last else None
        if image is not None and image.encoding == "bgr8":
            self._picture("gimbal", np.frombuffer(image.data, np.uint8).reshape(image.height, image.step)[:, :image.width * 3]
                          .reshape(image.height, image.width, 3))
        if self.front is not None:                # from csi_bridge.py's shared memory, as csi_camera_node: 3.7 MB less on DDS
            frame, stamp = self.front.latest()
            if frame is not None and time.monotonic() - stamp < STALE_S:
                self._picture("front", frame)

    def _picture(self, name: str, frame: np.ndarray) -> None:
        small = cv2.resize(frame, PICTURE, interpolation=cv2.INTER_AREA)
        self._write(ROOT / f"live_{name}.jpg", cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes())


def main() -> None:
    rclpy.init()
    node = GuiBridge()
    try:
        spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
