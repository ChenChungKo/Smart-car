"""The side USB cameras in turns: each time the car has come to a stand, one picture of the right and one of the left
-> /camera/<role>/image_raw and /camera/<role>/camera_info, for tag_localizer.

Why in turns: with all three USB cameras running the USB bus dropped out when the gimbal turned (2026-11-09), and five
cameras looked at all the time take the whole Pi (95 % of it, 2026-11-23). One round of pictures costs 0.1 s of one core.
So the gimbal camera stays on, and of these at most one runs at a time (v4l2_still.py: 0.4 s each, opening and closing it).

While the car moves (/odom) none runs: a camera running is closed at once and its picture dropped. They are only kept
awake then (v4l2_still.wake), so that a round takes 0.8 s after the stop and not 2.3 s. One round for each stand; while
tag_localizer is in doubt where the car is (/pose_unconfirmed, after a sideways move), up to `doubt_rounds`.

`choose` (sides:=choose): camera_schedule.py decides at each stand whether one of them is needed, and which first: the filter's
estimate and error, what the cameras that run anyway (`running`) can be expected to see from there, and what the side ones
could add for the time they take. None is switched on where the place is known well enough (`enough_m`, `enough_deg`). What
came of it is learned: a camera that has seen nothing about here before is not waited for the next time. Until it is through,
/side_cameras/looking (std_msgs/Bool, latched) is true: lap_node waits for that before it turns the gimbal.

A picture the driver marks as damaged is not used, the next one is.
"""
from __future__ import annotations

import math
import threading
import time

import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseWithCovarianceStamped
from nav_msgs.msg import Odometry
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, JointState
from std_msgs.msg import Bool

from car_bringup.car_server import camera_hardware
from car_bringup.spin import spin
from car_bringup.usb_camera_node import fisheye_info, load_fisheye
from car_bringup.v4l2_still import Still, wake
import camera_schedule                                    # Code/Server/camera_schedule.py
from camera_devices import resolve_usb_capture_index      # Code/Server/camera_devices.py

STAND_S = 0.1            # this long without moving is standing
WAKE_EVERY_S = 1.0       # they fall asleep after 2 s
TRY_S = 1.5              # for one picture, then it is the other camera's turn
RUNNING_S = 0.9          # by then the cameras that run have given a place, if they see one (each is looked at 2 a second)
FIX_S = 0.4              # ... and a side camera from its picture
DOUBT_M = 0.08           # 1 sigma more after a sideways move (tag_localizer strafe_sigma_m)
PAN_DEG = 8.0            # the gimbal this near one of the pans the choice knows
MOVE_MPS, TURN_RADPS = 1e-3, 0.05       # the gyro's rate also shows the gimbal shaking the car: up to ~0.02


class SideCameras(Node):
    def __init__(self) -> None:
        super().__init__("side_cameras")
        self.roles = list(self.declare_parameter("cameras", ["right", "left"]).value)
        self.skip = int(self.declare_parameter("skip_pictures", 2).value)          # the first ones after switching it on
        self.doubt_rounds = int(self.declare_parameter("doubt_rounds", 4).value)
        self.choose = bool(self.declare_parameter("choose", False).value)
        self.running = [r for r in self.declare_parameter("running", ["gimbal", "front", "rear"]).value if r]
        self.enough = (float(self.declare_parameter("enough_m", 0.03).value),
                       math.radians(float(self.declare_parameter("enough_deg", 3.0).value)))
        self.entries = {r: camera_hardware()[r] for r in self.roles}
        self.calib = {r: load_fisheye(r) for r in self.roles}
        self.bridge = CvBridge()
        self.pub = {r: self.create_publisher(Image, f"camera/{r}/image_raw", 2) for r in self.roles}
        self.pub_info = {r: self.create_publisher(CameraInfo, f"camera/{r}/camera_info", 2) for r in self.roles}
        self.moved_at = 0.0      # time.monotonic of the last /odom that moves
        self.moved_stamp = 0.0   # ... its stamp, s (ROS time)
        self.doubt = False
        self.count = {r: 0 for r in self.roles}
        self.damaged = self.missing = 0
        self.after: list = []    # s from the stop to the round's last picture
        self.create_subscription(Odometry, "odom", self._on_odom, 10)
        self.create_subscription(Bool, "pose_unconfirmed", lambda m: setattr(self, "doubt", m.data),
                                 QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        if self.choose:
            self.plan = camera_schedule.load()
            self.filter = None                           # the last /odometry/filtered
            self.pan, self.pan_stamp = 0.0, 0.0          # deg, and since when (s, ROS time)
            self.fix = dict.fromkeys(self.running + self.roles, 0.0)     # camera -> stamp of its last picture with a place
            self.looking = self.create_publisher(Bool, "side_cameras/looking", QoSProfile(
                depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
            self.said_looking = None
            self.create_subscription(Odometry, "odometry/filtered", lambda m: setattr(self, "filter", m), 5)
            self.create_subscription(JointState, "joint_states", self._on_joints, 10)
            for c in self.fix:
                self.create_subscription(PoseWithCovarianceStamped, f"tag_pose/{c}", lambda m, c=c: self._on_fix(c, m), 5)
        self.create_timer(30.0, self._report)
        self.ending = threading.Event()
        self.thread = threading.Thread(target=self._run, name="side-cameras", daemon=True)
        self.thread.start()
        self.get_logger().info(f"{', '.join(self.roles)}: "
                               + ("switched on when the car has stopped and its place is not known well enough" if self.choose else
                                  "a picture of each, in turns, whenever the car has stopped"))

    def _on_odom(self, m: Odometry) -> None:
        v = m.twist.twist
        if abs(v.linear.x) > MOVE_MPS or abs(v.linear.y) > MOVE_MPS or abs(v.angular.z) > TURN_RADPS:
            self.moved_stamp = Time.from_msg(m.header.stamp).nanoseconds * 1e-9
            self.moved_at = time.monotonic()

    def _on_joints(self, m: JointState) -> None:
        pan = math.degrees(dict(zip(m.name, m.position)).get("sonic_pan_joint", math.radians(self.pan)))
        if abs(pan - self.pan) > 0.5:
            self.pan, self.pan_stamp = pan, Time.from_msg(m.header.stamp).nanoseconds * 1e-9

    def _on_fix(self, camera: str, m: PoseWithCovarianceStamped) -> None:
        self.fix[camera] = Time.from_msg(m.header.stamp).nanoseconds * 1e-9

    def _index(self, role: str) -> int:
        return resolve_usb_capture_index(self.entries[role])[0]

    def _run(self) -> None:
        self.stand, self.rounds, self.woken = -1.0, 0, 0.0
        while not self.ending.wait(0.02):
            try:
                self._step()
            except Exception as exc:  # noqa: BLE001  (one stand is given up, not the cameras for good; /lap is not kept waiting)
                if self.ending.is_set() or not rclpy.ok():
                    return
                self.get_logger().error(f"nothing more from the side cameras at this stand: {exc!r}")
                self.rounds = self.doubt_rounds
                self._say_looking(False)

    def _step(self) -> None:
        now, moved = time.monotonic(), self.moved_at
        if now - moved < STAND_S:
            self._say_looking(True)
            if now - self.woken > WAKE_EVERY_S:
                self.woken = now
                self._each(lambda r: wake(self._index(r)))
            return
        if moved != self.stand:
            self.stand, self.rounds = moved, 0
        if self.choose:
            if self.rounds == 0 and all(p.get_subscription_count() for p in self.pub.values()) and self._look(moved):
                self.rounds = 1
                self._say_looking(False)
            return
        wanted = self.doubt_rounds if self.doubt else 1
        if self.rounds >= wanted or not all(p.get_subscription_count() for p in self.pub.values()):
            return
        self._each(lambda r: self._picture(r, moved))
        if self.moved_at == moved:
            self.rounds += 1
            if moved:
                self.after.append(time.monotonic() - moved)
            self.ending.wait(0.2)                        # what tag_localizer makes of it, before another one

    # ------------------------------------------------------------------ choosing
    def _say_looking(self, now: bool) -> None:
        if self.choose and self.said_looking != now:
            self.said_looking = now
            self.looking.publish(Bool(data=now))

    def _estimate(self) -> camera_schedule.Estimate | None:
        if self.filter is None:
            return None
        p, c = self.filter.pose.pose, self.filter.pose.covariance
        sxy = math.sqrt(max(c[0], c[7], 1e-6))
        return camera_schedule.Estimate(p.position.x, p.position.y, 2.0 * math.atan2(p.orientation.z, p.orientation.w),
                                        math.hypot(sxy, DOUBT_M) if self.doubt else sxy, math.sqrt(max(c[35], 1e-6)))

    def _sure(self, e: camera_schedule.Estimate) -> bool:
        return e.sxy <= self.enough[0] and e.syaw <= self.enough[1]

    def _given(self, camera: str) -> bool:
        """Has it given a place since the car stands (the gimbal's: and looks this way)?"""
        return self.fix[camera] > max(self.moved_stamp, self.pan_stamp if camera == "gimbal" else 0.0) + 0.05

    def _run_anyway(self) -> list:
        """The choices of the cameras that run, as they look now."""
        pan = min(self.plan.pans, key=lambda p: abs(p - self.pan))
        return [a for a in self.plan.choices if a.camera in self.running
                and (a.camera != "gimbal" or (a.pan_deg == pan and abs(pan - self.pan) <= PAN_DEG))]

    def _look(self, moved: float) -> bool:
        """One stand: the side cameras one after another as long as one is worth it. False: the car went on meanwhile."""
        began, used, rounds, first, said, sideways = time.monotonic(), [], 0, None, [], self.doubt
        others = [a for a in self.plan.choices if a.camera not in self.roles]
        while not self.ending.wait(0.03):
            if self.moved_at != moved:
                return False
            since, e = time.monotonic() - began, self._estimate()
            if e is None:                                # no filter (yet)
                if since < 5.0:
                    continue
                self._each(lambda r: self._picture(r, moved))
                return self.moved_at == moved
            first = first or e
            if self._sure(e):
                break
            coming = [a for a in self._run_anyway() if not self._given(a.camera)] if since < RUNNING_S else []
            # in doubt after a sideways move all are wanted at once: the car waits for two views that agree
            known = e if self.doubt else self.plan.after(e, coming)
            a = self.plan.choose(e, *self.enough, self.pan, others + used, known)
            if a is None:
                if coming:                               # they will do, or nothing here does better
                    continue
                if self.doubt and used and rounds + 1 < self.doubt_rounds:      # two views, or one twice, must agree
                    rounds, used = rounds + 1, []
                    continue
                break
            used.append(a)
            asked = self.get_clock().now().nanoseconds * 1e-9
            self._each(lambda r: self._picture(r, moved), [a.camera])
            until = time.monotonic() + FIX_S
            while time.monotonic() < until and self.fix[a.camera] < asked and self.moved_at == moved:
                time.sleep(0.01)
            if self.moved_at != moved:
                return False
            saw = self.fix[a.camera] >= asked
            self.plan.learn(a, e, saw)
            said.append(f"{a} {'saw' if saw else 'no'} tag {time.monotonic() - began:.1f} s")
            self.ending.wait(0.1)                        # the filter takes it in
        if first is None:
            return self.moved_at == moved
        for a in self._run_anyway():
            if self._given(a.camera) or (time.monotonic() - began >= RUNNING_S and self.plan.gain(a, first) > 0.1):
                self.plan.learn(a, first, self._given(a.camera))
        e = self._estimate()
        self.get_logger().info(
            f"stand ({first.x * 100:.0f},{first.y * 100:.0f}) {math.degrees(first.yaw):+.0f} deg, 1 sigma {first.sxy * 100:.1f} cm"
            f"{' (went sideways)' if sideways else ''}: {', '.join(said) or 'no side camera needed'}; running saw: "
            f"{', '.join(c for c in self.running if self._given(c)) or 'none'}; now {e.sxy * 100:.1f} cm "
            f"after {time.monotonic() - began:.1f} s")
        return self.moved_at == moved

    def _each(self, what, roles=None) -> None:
        for role in roles or self.roles:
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
