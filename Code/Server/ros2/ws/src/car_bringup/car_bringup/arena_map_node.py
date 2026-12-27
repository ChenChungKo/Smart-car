"""The arena in the map frame, for rviz2 and later for Nav2: /map and /arena_markers.

map frame = the arena (arena_map.json): origin at the inside corner of the bottom and left walls, x along the bottom
wall, y along the left wall, z up.

/map (nav_msgs/OccupancyGrid, transient local): a map the car made, as nav2_map_server reads it (map.yaml + map.pgm,
trinary: 0 occupied, 254 free, 205 unknown; tools/explore_map.py writes them in route_follow_debug/scene/explore-*/).
Parameter `map_yaml`: that file; "latest" (default) = the newest explore-*/map.yaml; "" = the walls only.

/arena_markers (visualization_msgs/MarkerArray, transient local): the four walls (5 cm thick, 15 cm high, the colours
of the arena), the wall tags as printed (their real ArUco pattern on white paper) with their ids, and the home pose.
Both are sent once: rviz2 takes them transient local (sending them again made it rebuild them every time).

/track (nav_msgs/Path, transient local): where the Kalman filter (/odometry/filtered) has had the car, a point every TRACK_STEP_M or
TRACK_STEP_DEG, the last TRACK_KEEP; sent at most TRACK_HZ times a second. One line in rviz2, much lighter than an
Odometry display keeping hundreds of arrows.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import Point, Quaternion
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid, Odometry, Path as PathMsg
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from visualization_msgs.msg import Marker, MarkerArray

from car_bringup.car_server import CAR_DIR
from car_bringup.spin import spin

WALL_T, WALL_H = 0.05, 0.15
BLUE, GREY = (0.1, 0.45, 0.9), (0.28, 0.28, 0.3)   # the arena's blue foam and dark grey walls; opaque (see-through ones
                                                     # washed out over the map and the dark background)
WALL_CELL = 0.01
TRACK_STEP_M, TRACK_STEP_DEG = 0.01, 3.0
TRACK_KEEP = 3000
TRACK_HZ = 2.0


def latest_map() -> Path | None:
    found = sorted((CAR_DIR / "route_follow_debug" / "scene").glob("explore-*/map.yaml"))
    return found[-1] if found else None


def _yaw(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def yaw_q(yaw: float) -> Quaternion:
    return Quaternion(z=math.sin(yaw / 2), w=math.cos(yaw / 2))


class ArenaMap(Node):
    def __init__(self) -> None:
        super().__init__("arena_map")
        self.frame = self.declare_parameter("frame_id", "map").value
        choice = self.declare_parameter("map_yaml", "latest").value
        self.arena = json.loads((CAR_DIR / "arena_map.json").read_text(encoding="utf-8"))
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub_map = self.create_publisher(OccupancyGrid, "map", latched)
        self.pub_markers = self.create_publisher(MarkerArray, "arena_markers", latched)

        path = latest_map() if choice == "latest" else (Path(choice) if choice else None)
        self.grid = self._load(path) if path is not None else None
        if self.grid is None:
            self.grid = self._walls_only()
            self.get_logger().info("map: the walls only")
        else:
            self.get_logger().info(f"map: {path}")
        self.markers = self._markers()
        self._publish()

        self.track = PathMsg()
        self.track.header.frame_id = self.frame
        self.track_new = False
        self.pub_track = self.create_publisher(PathMsg, "track", latched)       # rviz2 opened later gets it at once
        self.create_subscription(Odometry, "odometry/filtered", self._on_filtered, 5)
        self.create_timer(1.0 / TRACK_HZ, self._send_track)

    def _load(self, yaml_path: Path) -> OccupancyGrid | None:
        try:
            meta = {}
            for line in yaml_path.read_text(encoding="utf-8").splitlines():
                if ":" in line:
                    key, value = line.split(":", 1)
                    meta[key.strip()] = value.strip()
            img = cv2.imread(str(yaml_path.parent / meta["image"]), cv2.IMREAD_GRAYSCALE)
            origin = [float(v) for v in meta["origin"].strip("[]").split(",")]
            res = float(meta["resolution"])
        except (OSError, KeyError, ValueError) as exc:
            self.get_logger().warn(f"cannot read {yaml_path}: {exc}")
            return None
        if img is None:
            self.get_logger().warn(f"cannot read the picture of {yaml_path}")
            return None
        img = img[::-1]                               # the picture's top row is the far y; the grid's row 0 is y = origin
        data = np.full(img.shape, -1, np.int8)
        data[img >= 254] = 0
        data[img <= 0] = 100
        return self._grid(data, res, origin[0], origin[1])

    def _walls_only(self) -> OccupancyGrid:
        w, h = self.arena["arena_size_m"]
        m = 0.1                                       # margin around the walls
        nx, ny = int(round((w + 2 * m) / WALL_CELL)), int(round((h + 2 * m) / WALL_CELL))
        data = np.zeros((ny, nx), np.int8)
        xs = -m + (np.arange(nx) + 0.5) * WALL_CELL
        ys = -m + (np.arange(ny) + 0.5) * WALL_CELL
        inside_x, inside_y = (xs >= 0) & (xs <= w), (ys >= 0) & (ys <= h)
        data[:] = 100
        data[np.ix_(inside_y, inside_x)] = 0
        outer_x, outer_y = (xs < -WALL_T) | (xs > w + WALL_T), (ys < -WALL_T) | (ys > h + WALL_T)
        data[outer_y, :] = -1
        data[:, outer_x] = -1
        return self._grid(data, WALL_CELL, -m, -m)

    def _grid(self, data: np.ndarray, res: float, ox: float, oy: float) -> OccupancyGrid:
        g = OccupancyGrid()
        g.header.frame_id = self.frame
        g.info.resolution = float(res)
        g.info.height, g.info.width = data.shape
        g.info.origin.position.x, g.info.origin.position.y = float(ox), float(oy)
        g.info.origin.orientation.w = 1.0
        g.data = data.flatten().tolist()
        return g

    def _markers(self) -> MarkerArray:
        out, w, h = MarkerArray(), *self.arena["arena_size_m"]
        def marker(ns: str, i: int, kind: int) -> Marker:
            m = Marker()
            m.header.frame_id, m.ns, m.id, m.type, m.action = self.frame, ns, i, kind, Marker.ADD
            m.pose.orientation.w = 1.0
            m.color.a = 1.0
            return m
        # The bottom and top walls take the corners; the side walls fit between them. Overlapping corners put two
        # colours in the same faces and rviz shows them in stripes and patches (z-fighting).
        walls = [((w / 2, -WALL_T / 2), (w + 2 * WALL_T, WALL_T), BLUE),          # bottom
                 ((w + WALL_T / 2, h / 2), (WALL_T, h), BLUE),                     # right
                 ((w / 2, h + WALL_T / 2), (w + 2 * WALL_T, WALL_T), GREY),        # top
                 ((-WALL_T / 2, h / 2), (WALL_T, h), GREY)]                        # left
        for i, ((cx, cy), (sx, sy), rgb) in enumerate(walls):
            m = marker("walls", i, Marker.CUBE)
            m.pose.position.x, m.pose.position.y, m.pose.position.z = cx, cy, WALL_H / 2
            m.scale.x, m.scale.y, m.scale.z = sx, sy, WALL_H
            m.color.r, m.color.g, m.color.b = rgb
            out.markers.append(m)
        size = float(self.arena["tag_size_m"])
        cell = size / 6                                  # 4 x 4 bits and a black border cell all round
        dictionary = cv2.aruco.getPredefinedDictionary(
            getattr(cv2.aruco, self.arena.get("tag_dictionary", "DICT_4X4_50")))
        for tag in self.arena["tags"]:
            x, y, z = tag["center_m"]
            facing = math.radians(tag["facing_deg"])
            nx, ny = math.cos(facing), math.sin(facing)
            # The paper: white, one cell of margin round the black square.
            m = marker("tag_paper", int(tag["id"]), Marker.CUBE)
            m.pose.position.x, m.pose.position.y, m.pose.position.z = x + 0.002 * nx, y + 0.002 * ny, z
            m.pose.orientation = yaw_q(facing)
            m.scale.x, m.scale.y, m.scale.z = 0.003, size + 2 * cell, size + 2 * cell
            m.color.r = m.color.g = m.color.b = 0.95
            out.markers.append(m)
            # The printed pattern, cell by cell. Marker frame: x out of the wall, y = the tag's right as seen from the
            # front, z up (as aruco_localizer.world_from_tag); rotation_deg turns it in its plane (180 = upside down).
            img = self._pattern(dictionary, int(tag["id"]))
            rot = math.radians(float(tag.get("rotation_deg", 0.0)))
            c, s = math.cos(rot), math.sin(rot)
            m = marker("tags", int(tag["id"]), Marker.CUBE_LIST)
            m.pose.position.x, m.pose.position.y, m.pose.position.z = x + 0.004 * nx, y + 0.004 * ny, z
            m.pose.orientation = yaw_q(facing)
            m.scale.x, m.scale.y, m.scale.z = 0.002, cell, cell
            m.color.r = m.color.g = m.color.b = 0.02
            for row, col in zip(*np.nonzero(img < 128)):
                u, v = (col - 2.5) * cell, (2.5 - row) * cell   # picture column -> right, row -> down
                m.points.append(Point(x=0.0, y=float(c * u - s * v), z=float(s * u + c * v)))
            out.markers.append(m)
            t = marker("tag_ids", int(tag["id"]), Marker.TEXT_VIEW_FACING)
            # On the wall itself: just above its top, over the tag, so it reads from any side (the tag faces inwards).
            t.pose.position.x = x - WALL_T / 2 * nx
            t.pose.position.y = y - WALL_T / 2 * ny
            t.pose.position.z = WALL_H + 0.035
            t.scale.z = 0.07
            t.color.r, t.color.g, t.color.b = 1.0, 0.85, 0.1   # yellow: stands out on blue, grey and the map
            t.text = str(tag["id"])                      # no space: the container's font spaces it far apart
            out.markers.append(t)
        home = self.arena.get("home")
        if home:
            m = marker("home", 0, Marker.ARROW)
            m.pose.position.x, m.pose.position.y = home[0], home[1]
            m.pose.orientation = yaw_q(math.radians(home[2]) if len(home) > 2 else 0.0)
            m.scale.x, m.scale.y, m.scale.z = 0.12, 0.03, 0.03
            m.color.g = 0.8
            out.markers.append(m)
        return out

    @staticmethod
    def _pattern(dictionary, tag_id: int) -> np.ndarray:
        """The tag as printed, one pixel a cell (6 x 6), 0 black, 255 white."""
        if hasattr(dictionary, "generateImageMarker"):             # OpenCV >= 4.7
            return dictionary.generateImageMarker(tag_id, 6)
        return cv2.aruco.drawMarker(dictionary, tag_id, 6)

    def _on_filtered(self, msg: Odometry) -> None:
        p = msg.pose.pose
        if self.track.poses:
            q = self.track.poses[-1].pose
            dyaw = (math.degrees(_yaw(p.orientation) - _yaw(q.orientation)) + 180.0) % 360.0 - 180.0
            if math.hypot(p.position.x - q.position.x, p.position.y - q.position.y) < TRACK_STEP_M \
                    and abs(dyaw) < TRACK_STEP_DEG:
                return
        pose = PoseStamped()
        pose.header = msg.header
        pose.header.frame_id = self.frame
        pose.pose = p
        self.track.poses.append(pose)
        del self.track.poses[:-TRACK_KEEP]
        self.track_new = True

    def _send_track(self) -> None:
        if self.track_new:
            self.track.header.stamp = self.get_clock().now().to_msg()
            self.pub_track.publish(self.track)
            self.track_new = False

    def _publish(self) -> None:
        stamp = self.get_clock().now().to_msg()
        self.grid.header.stamp = stamp
        self.pub_map.publish(self.grid)
        for m in self.markers.markers:
            m.header.stamp = stamp
        self.pub_markers.publish(self.markers)


def main() -> None:
    rclpy.init()
    node = ArenaMap()
    try:
        spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
