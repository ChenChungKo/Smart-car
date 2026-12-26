"""The side USB cameras in turns: each time the car has come to a stand, one picture of the right and one of the left
-> /camera/<role>/image_raw and /camera/<role>/camera_info, for tag_localizer.

Why in turns: with all three USB cameras running the USB bus dropped out when the gimbal turned (2026-11-09), and five
cameras looked at all the time take the whole Pi (95 % of it, 2026-11-23). One round of pictures costs 0.1 s of one core.
So the gimbal camera stays on, and of these at most one runs at a time (v4l2_still.py: 0.4 s each, opening and closing it).

While the car moves (/odom) none runs: a camera running is closed at once and its picture dropped. They are only kept
awake then (v4l2_still.wake), so that a round takes 0.8 s after the stop and not 2.3 s. One round for each stand; while
tag_localizer is in doubt where the car is (/pose_unconfirmed, after a sideways move), up to `doubt_rounds`.

A picture the driver marks as damaged is not used, the next one is.
"""
from __future__ import annotations

import threading
import time

import rclpy
from cv_bridge import CvBridge
from nav_msgs.msg import Odometry
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Bool

from car_bringup.car_server import camera_hardware
from car_bringup.spin import spin
from car_bringup.usb_camera_node import fisheye_info, load_fisheye
from car_bringup.v4l2_still import Still, wake
from camera_devices import resolve_usb_capture_index      # Code/Server/camera_devices.py

STAND_S = 0.1            # this long without moving is standing
WAKE_EVERY_S = 1.0       # they fall asleep after 2 s
TRY_S = 1.5              # for one picture, then it is the other camera's turn
MOVE_MPS, TURN_RADPS = 1e-3, 0.05       # the gyro's rate also shows the gimbal shaking the car: up to ~0.02


class SideCameras(Node):
    def __init__(self) -> None:
        super().__init__("side_cameras")
        self.roles = list(self.declare_parameter("cameras", ["right", "left"]).value)
        self.skip = int(self.declare_parameter("skip_pictures", 2).value)          # the first ones after switching it on
        self.doubt_rounds = int(self.declare_parameter("doubt_rounds", 4).value)
        self.entries = {r: camera_hardware()[r] for r in self.roles}
        self.calib = {r: load_fisheye(r) for r in self.roles}
        self.bridge = CvBridge()
        self.pub = {r: self.create_publisher(Image, f"camera/{r}/image_raw", 2) for r in self.roles}
        self.pub_info = {r: self.create_publisher(CameraInfo, f"camera/{r}/camera_info", 2) for r in self.roles}
        self.moved_at = 0.0      # time.monotonic of the last /odom that moves
        self.doubt = False
        self.count = {r: 0 for r in self.roles}
        self.damaged = self.missing = 0
        self.after: list = []    # s from the stop to the round's last picture
        self.create_subscription(Odometry, "odom", self._on_odom, 10)
        self.create_subscription(Bool, "pose_unconfirmed", lambda m: setattr(self, "doubt", m.data),
                                 QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_timer(30.0, self._report)
        self.ending = threading.Event()
        self.thread = threading.Thread(target=self._run, name="side-cameras", daemon=True)
        self.thread.start()
        self.get_logger().info(f"{', '.join(self.roles)}: a picture of each, in turns, whenever the car has stopped")

    def _on_odom(self, m: Odometry) -> None:
        v = m.twist.twist
        if abs(v.linear.x) > MOVE_MPS or abs(v.linear.y) > MOVE_MPS or abs(v.angular.z) > TURN_RADPS:
            self.moved_at = time.monotonic()

    def _index(self, role: str) -> int:
        return resolve_usb_capture_index(self.entries[role])[0]

    def _run(self) -> None:
        stand, rounds, woken = -1.0, 0, 0.0
        while not self.ending.wait(0.02):
            now, moved = time.monotonic(), self.moved_at
            if now - moved < STAND_S:
                if now - woken > WAKE_EVERY_S:
                    woken = now
                    self._each(lambda r: wake(self._index(r)))
                continue
            if moved != stand:
                stand, rounds = moved, 0
            wanted = self.doubt_rounds if self.doubt else 1
            if rounds >= wanted or not all(p.get_subscription_count() for p in self.pub.values()):
                continue
            self._each(lambda r: self._picture(r, moved))
            if self.moved_at == moved:
                rounds += 1
                if moved:
                    self.after.append(time.monotonic() - moved)
                self.ending.wait(0.2)                    # what tag_localizer makes of it, before another one

    def _each(self, what) -> None:
        for role in self.roles:
            try:
                what(role)
            except (OSError, RuntimeError) as exc:       # unplugged, or open in another program
                self.get_logger().warn(f"{role} camera: {exc}", throttle_duration_sec=10.0)

    def _picture(self, role: str, moved: float) -> None:
        until, skip = time.monotonic() + TRY_S, self.skip
        if self.moved_at != moved:
            return
        with Still(self._index(role)) as cam:
            while time.monotonic() < until and not self.ending.is_set():
                picture, begun, whole = cam.read(timeout_s=0.1)
                if self.moved_at != moved:
                    return
                if picture is None:
                    self.damaged += bool(begun)
                    continue
                if skip > 0:
                    skip -= 1
                    continue
                break
            else:
                self.missing += 1
                return
        msg = self.bridge.cv2_to_imgmsg(picture, encoding="bgr8")
        msg.header.stamp = (self.get_clock().now() - Duration(seconds=max(time.monotonic() - begun, 0.0))).to_msg()
        msg.header.frame_id = f"{role}_camera_optical"
        self.pub[role].publish(msg)
        self.pub_info[role].publish(fisheye_info(*self.calib[role], msg.header, picture.shape[1], picture.shape[0]))
        self.count[role] += 1

    def _report(self) -> None:
        after = f", a round done {sorted(self.after)[len(self.after) // 2]:.1f} s after the stop" if self.after else ""
        if any(self.count.values()) or self.damaged or self.missing:
            self.get_logger().info("last 30 s: pictures " + ", ".join(f"{r} {n}" for r, n in self.count.items())
                                   + f"{after}; {self.damaged} damaged, {self.missing} missing")
        self.count = dict.fromkeys(self.roles, 0)
        self.damaged = self.missing = 0
        self.after = []

    def destroy_node(self) -> bool:
        self.ending.set()
        self.thread.join(3.0)                            # a camera running is put away first
        return super().destroy_node()


def main() -> None:
    rclpy.init()
    node = SideCameras()
    try:
        spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
