"""Where the car is in the arena, from the wall tags a camera sees -> /tag_pose; and, until a filter does, map -> odom.

The car's own localiser (aruco_localizer.py: detection on the raw and the rectified fisheye picture, one joint fit of
every tag corner, the largest set of tags that agree) on the pictures of camera/<role>/image_raw. Where the camera is
on the car comes from TF (base_footprint -> <role>_camera_optical; for the gimbal that follows /joint_states, the same
pose as gimbal_mount.car_T_camera), so any pan works and a side camera can be added. The latest TF is used:
pictures are only taken with the gimbal settled, and /joint_states (10 Hz) is often older than the picture.

Each camera is looked at `max_rate_hz` times a second at most (2: a 1280 x 960 CSI picture takes two detections, raw
and rectified; three cameras at 5 a second took 1.5 cores). Subscribed reliable, keeping only the latest picture
(`reliable_images`; false: best effort, the sensor-data QoS): a picture is many UDP fragments and best effort loses the
whole picture with any one of them (12/11: the front camera's 5 a second came 0.5 a second); pictures it has no time
for are still dropped, the newest one waits.

Skipped: pictures taken while the gimbal is still moving (`settle_s` after a pan or tilt change: the servo arrives
later than the command) and while the car turns faster than `max_turn_dps` (smeared).

/tag_pose (geometry_msgs/PoseWithCovarianceStamped, frame map = the arena: origin at the inside corner of the bottom and
left walls, arena_map.json): base_footprint at the picture's time, one per picture; the same on /tag_pose/<camera>,
one topic per camera (a filter can weigh each camera as its own measurement). 1 sigma as the car's tools take it:
the USB cameras (gimbal, left, right: one model) by their nearest tag (patrol/sensing.py look_sigmas, measured: 2.4 cm within
0.5 m ... 12 cm at 1.0-1.2 m; heading 3-5 deg; the right camera at the 21 ruler places of 11/09: 1.1 cm, within 0.55 m at most
1.8 cm and 1.7 deg); the front and rear CSI cameras by the tag count and the nearest tag (pose_kalman.tag_noise x
vio.VioFilter.TAG_SIGMA 0.5); larger while the car turns.

map -> odom (`publish_tf`, until the Kalman filter of step 2 publishes it): from every pose within `snap_sigma_m`,
map_T_odom = map_T_base(tag) x inverse(odom_T_base at the picture's time), worked out as soon as odom has reached
that time (/odom's TF comes 30 times a second, often just after the picture); republished at 20 Hz.

With the Kalman filter (publish_tf false, ekf_params.py): the filter weighs /tag_pose/<camera> and leaves out a pose
more than `reset_sigma` sigmas from its estimate. When `reset_count` such poses in a row agree with each other (each
one's map -> odom puts the car within 3 sigmas of the latest), the car is not where the filter thinks (carried by
hand, or lost): the latest pose goes to /set_pose and the filter starts again from it.

After a strafe the odometry is not believed (odom_node: some go off diagonally, up to 15 cm): as soon as the car stands and
two views (two cameras, or the gimbal's at two pans) agree where, or, where a single view sees tags at all, two pictures of it
(1 sigma within SOLO_M, heading as the gyro has it: a tag seen the wrong way round has it far off), the filter starts again from them and its own pose, each weighed
by its sigma, the filter's with `strafe_sigma_m` added. Until then /pose_unconfirmed (std_msgs/Bool, latched) is true: the
filter's sigma does not know of the doubt (lap_node waits for it). A place measured otherwise (/pose_measured: lap_node, by the
walls' echoes) ends the doubt too: the filter starts again from it.
"""
from __future__ import annotations

import json
import math
from itertools import combinations

import numpy as np
import rclpy
from geometry_msgs.msg import Pose, PoseWithCovarianceStamped, TransformStamped
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Image, Imu, JointState
from std_msgs.msg import Bool
from tf2_ros import Buffer, TransformBroadcaster, TransformListener

from car_bringup.car_server import CAR_DIR, car_nav
from car_bringup.ekf_params import REJECT_SIGMA
from car_bringup.spin import spin
from aruco_localizer import ArucoLocalizer      # Code/Server/aruco_localizer.py


SOLO_M = 0.035
USB_CAMERAS = ("gimbal", "left", "right")


def look_sigmas(nearest_m: float) -> tuple[float, float]:
    """(m, rad) of one USB camera's look by its nearest tag: patrol/sensing.py look_sigmas (kept equal; that module's imports
    are too heavy here)."""
    return math.hypot(0.02, 0.10 * nearest_m ** 2), math.radians(math.hypot(3.0, 3.0 * nearest_m ** 2))


def tag_sigmas(tag_count: int, nearest_m: float) -> tuple[float, float]:
    """(m, rad) of a CSI camera's pose: pose_kalman.tag_noise x vio.VioFilter.TAG_SIGMA (kept equal)."""
    far = nearest_m > 0.85 or tag_count < 2
    sigma_xy = 0.03 if tag_count >= 2 and nearest_m <= 0.85 else (0.12 if far else 0.05)
    sigma_yaw = math.radians(4.0 if tag_count >= 2 else 12.0)
    return 0.5 * sigma_xy, 0.5 * sigma_yaw


def weighed(poses: list) -> tuple | None:
    """[(map_T_base 3x3, sigma m, sigma rad)] -> (x, y, yaw, variance m2, variance rad2), each pose weighed by its sigmas;
    None if one is more than 3 of its sigmas from that."""
    ws, wa = [1.0 / s ** 2 for _m, s, _a in poses], [1.0 / a ** 2 for _m, _s, a in poses]
    yaws = [math.atan2(m[1, 0], m[0, 0]) for m, _s, _a in poses]
    x, y = (sum(w * m[i, 2] for w, (m, _s, _a) in zip(ws, poses)) / sum(ws) for i in (0, 1))
    yaw = yaws[0] + sum(w * math.remainder(q - yaws[0], 2 * math.pi) for w, q in zip(wa, yaws)) / sum(wa)
    for (m, s, a), q in zip(poses, yaws):
        if math.hypot(m[0, 2] - x, m[1, 2] - y) > 3.0 * s or abs(math.remainder(q - yaw, 2 * math.pi)) > 3.0 * a:
            return None
    return x, y, yaw, 1.0 / sum(ws), 1.0 / sum(wa)


def matrix(t) -> np.ndarray:
    """geometry_msgs Transform -> 4x4."""
    q, p = t.rotation, t.translation
    x, y, z, w = q.x, q.y, q.z, q.w
    m = np.eye(4)
    m[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                 [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                 [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    m[:3, 3] = [p.x, p.y, p.z]
    return m


def planar(x: float, y: float, yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, x], [s, c, y], [0.0, 0.0, 1.0]])


class TagLocalizer(Node):
    def __init__(self) -> None:
        super().__init__("tag_localizer")
        self.roles = list(self.declare_parameter("cameras", ["gimbal"]).value)
        self.base = self.declare_parameter("base_frame", "base_footprint").value
        self.odom_frame = self.declare_parameter("odom_frame", "odom").value
        self.map_frame = self.declare_parameter("map_frame", "map").value
        self.publish_tf = bool(self.declare_parameter("publish_tf", True).value)
        self.snap_sigma = float(self.declare_parameter("snap_sigma_m", 0.06).value)
        self.settle = float(self.declare_parameter("settle_s", 0.6).value)
        self.max_turn = math.radians(float(self.declare_parameter("max_turn_dps", 30.0).value))
        self.period = 1.0 / float(self.declare_parameter("max_rate_hz", 2.0).value)
        # Reliable: a picture is many UDP fragments (CSI 3.7 MB ~60), and best effort drops the whole picture for one
        # lost fragment (12/11: front camera 5 pictures in 10 s best effort, 43 reliable).
        self.reliable = bool(self.declare_parameter("reliable_images", True).value)
        self.reset_sigma = float(self.declare_parameter("reset_sigma", REJECT_SIGMA).value)
        self.reset_count = int(self.declare_parameter("reset_count", 3).value)

        arena = json.loads((CAR_DIR / "arena_map.json").read_text(encoding="utf-8"))
        self.loc = ArucoLocalizer(arena, car_nav())
        self.tf_buffer = Buffer(cache_time=Duration(seconds=10.0))
        self.tf_listener = TransformListener(self.tf_buffer, self, spin_thread=True)   # TF arrives during a lookup
        self.tf_out = TransformBroadcaster(self)
        self.pub = self.create_publisher(PoseWithCovarianceStamped, "tag_pose", 10)
        self.pub_cam = {r: self.create_publisher(PoseWithCovarianceStamped, f"tag_pose/{r}", 10) for r in self.roles}

        self.joints: dict[str, float] = {}
        self.joint_moved = -1e9          # s (ROS time) of the last gimbal pan/tilt change
        self.gz = 0.0
        # The joint fit lets the car stand tilted (kept near the IMU's tilt) and a little off the floor's height, as the
        # car's tools do (scene_capture: ArucoLocalizer.fuse(tilt=...)). 12/14: 18 cm from a tag the flat fit was 3-4 cm
        # and 6 deg off (29 px, refused there; elsewhere just under the limit it was taken: the lap's 4-5 cm), the
        # tilted fit 0.6 cm off at 1 px. False: flat, as before.
        # The IMU's tilt is already in the camera's TF (imu_node tilt_tf: base_footprint -> base_link, the start's level
        # taken off), so the fit's tilt is kept near none beyond it.
        self.fit_tilt = bool(self.declare_parameter("fit_tilt", True).value)
        # Standing still, a camera sees the same tags again and again: their poses share one error (12/14: three
        # CSI poses 1 sigma 6 cm each, 4-8 cm off the same way, left the filter at 1.9 cm sure of a start 5 cm off).
        # So within `repeat_window_s` of the first, while neither the car nor the gimbal moves and the tags are the
        # same, the k-th pose of a camera counts as k(k-1) times less sure: all of them together are worth at most
        # two; a new window brings a fresh one, so standing long the filter is still kept.
        self.repeat_window = float(self.declare_parameter("repeat_window_s", 5.0).value)
        self.moved_at = -1e9            # s (ROS time) the car last moved, from /odom's velocity
        self.repeat: dict = {}          # camera -> (first picture time s, tag ids, k)
        self.last_done: dict[str, float] = {}
        self.map_T_odom = None           # 3x3, planar
        self.pending = None              # (picture time, map_T_base 3x3) waiting for odom at that time
        self.count = self.used = 0
        self.got: dict = {}              # pictures received per camera (last 30 s), whether looked at or not
        self.filter_var = (0.0, 0.0, 0.0)  # x, y, yaw variance of the Kalman filter's estimate
        self.strays: list = []           # (map_T_odom 3x3, sigma m, sigma rad) of poses the filter would not take
        self.strafe_sigma = float(self.declare_parameter("strafe_sigma_m", 0.08).value)     # 12/26: 0-18 cm off, 16 of 44 over 8
        self.strafed_at = None           # s (ROS time) the car last went sideways, until the tags have placed it after that
        self.drove_at = -1e9             # s (ROS time) it was last told to drive (moved_at: also when the gimbal's turning shakes it)
        self.stood: dict = {}            # view (camera, the gimbal's pan) -> (map_T_odom 3x3, sigma m, sigma rad), since then
        self.checks: list = []           # tag poses waiting for TF (map and odom) to reach their picture's time
        self.resets = 0
        if not self.publish_tf:
            self.pub_reset = self.create_publisher(PoseWithCovarianceStamped, "set_pose", 1)
            self.pub_doubt = self.create_publisher(Bool, "pose_unconfirmed", QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
            self.pub_doubt.publish(Bool(data=False))
            self.create_subscription(PoseWithCovarianceStamped, "pose_measured", self._on_measured, 2)
            self.create_subscription(Odometry, "odometry/filtered", self._on_filtered, 5)
        self.create_subscription(JointState, "joint_states", self._on_joints, 10)
        self.create_subscription(Imu, "imu/data", self._on_imu, 20)
        self.create_subscription(Odometry, "odom", self._on_odom, 10)
        images = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE) if self.reliable else qos_profile_sensor_data
        for role in self.roles:
            self.create_subscription(Image, f"camera/{role}/image_raw", lambda m, r=role: self._on_image(r, m), images)
        self.create_timer(0.05, self._republish)
        self.create_timer(30.0, self._report)
        self.get_logger().info(f"tags from {', '.join(self.roles)}; map -> odom "
                               f"{'from the tags' if self.publish_tf else 'by the Kalman filter'}")

    def _now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_joints(self, msg: JointState) -> None:
        for name, pos in zip(msg.name, msg.position):
            if name.startswith("gimbal_") and abs(self.joints.get(name, pos) - pos) > 1e-4:
                self.joint_moved = Time.from_msg(msg.header.stamp).nanoseconds * 1e-9
            self.joints[name] = pos

    def _on_imu(self, m: Imu) -> None:
        self.gz = m.angular_velocity.z

    def _on_odom(self, m: Odometry) -> None:
        v = m.twist.twist
        if abs(v.linear.x) > 1e-3 or abs(v.linear.y) > 1e-3 or abs(v.angular.z) > 0.01:
            self.moved_at = Time.from_msg(m.header.stamp).nanoseconds * 1e-9
        if abs(v.linear.x) > 1e-3 or abs(v.linear.y) > 1e-3:
            self.drove_at = self.moved_at
            self.stood.clear()
            if abs(v.linear.y) > 1e-3 and not self.publish_tf:
                if self.strafed_at is None:
                    self.pub_doubt.publish(Bool(data=True))
                self.strafed_at = self.moved_at

    def _repeats(self, role: str, ts: float, tags: frozenset) -> int:
        """How many poses (this one included) `role` has given of the same view: the car and the gimbal not moved,
        the same tags, within repeat_window_s of the first."""
        first = self.repeat.get(role)
        if (first is not None and first[1] == tags and ts - first[0] < self.repeat_window and self.moved_at < first[0]
                and (role != "gimbal" or self.joint_moved < first[0])):
            k = first[2] + 1
            self.repeat[role] = (first[0], tags, k)
            return k
        self.repeat[role] = (ts, tags, 1)
        return 1

    def _on_image(self, role: str, msg: Image) -> None:
        self.got[role] = self.got.get(role, 0) + 1
        t = Time.from_msg(msg.header.stamp)
        ts = t.nanoseconds * 1e-9
        if ts - self.last_done.get(role, -1e9) < self.period:
            return
        if role == "gimbal" and ts - self.joint_moved < self.settle:
            return
        if abs(self.gz) > self.max_turn:
            return
        try:
            base_T_cam = matrix(self.tf_buffer.lookup_transform(self.base, msg.header.frame_id, Time()).transform)
        except Exception as exc:  # noqa: BLE001 (tf2 lookup errors)
            self.get_logger().warn(f"no TF {self.base} -> {msg.header.frame_id}: {exc}", throttle_duration_sec=5.0)
            return
        self.last_done[role] = ts
        self.count += 1
        if role not in self.loc.base_kd:
            self.loc.kd(role, msg.width, msg.height)       # calibration_patterns/captures/<role>
        self.loc.cam_T_car[role] = np.linalg.inv(base_T_cam)
        frame = np.frombuffer(bytes(msg.data), np.uint8).reshape(msg.height, msg.width, -1)
        if msg.encoding == "rgb8":
            frame = frame[..., ::-1]
        fixes = [f for f in self.loc.observe(role, frame)[0] if f.usable]
        joint = self.loc.fuse(fixes, ts, tilt=(0.0, 0.0) if self.fit_tilt else None) if fixes else None
        if joint is None:
            return
        self.used += 1
        nearest = min(f.distance for f in joint.fixes)
        if role in USB_CAMERAS:
            sxy, syaw = look_sigmas(nearest)
        else:
            sxy, syaw = tag_sigmas(len({f.tag_id for f in joint.fixes}), nearest)
        blur = 1.0 + math.degrees(abs(self.gz)) / 10.0
        sxy, syaw = sxy * blur, syaw * blur
        k = self._repeats(role, ts, frozenset(f.tag_id for f in joint.fixes))
        alike = math.sqrt(k * (k - 1)) if k > 1 else 1.0      # the filter's sigma for it; sxy / syaw stay for the checks

        out = PoseWithCovarianceStamped()
        out.header.stamp, out.header.frame_id = msg.header.stamp, self.map_frame
        p = out.pose.pose
        p.position.x, p.position.y = joint.x, joint.y
        p.orientation.z, p.orientation.w = math.sin(joint.yaw / 2), math.cos(joint.yaw / 2)
        cov = [0.0] * 36
        cov[0] = cov[7] = (sxy * alike) ** 2
        # z, roll, pitch are not measured: 0, as 2D localisers do (amcl_pose); a huge value fills rviz2 with its ellipsoid
        cov[35] = (syaw * alike) ** 2
        out.pose.covariance = cov
        self.pub.publish(out)
        self.pub_cam[role].publish(out)

        if self.publish_tf and sxy <= self.snap_sigma:
            self.pending = (t, planar(joint.x, joint.y, joint.yaw))
            self._snap()
        if not self.publish_tf:
            self.checks.append((role, out, t, planar(joint.x, joint.y, joint.yaw), sxy, syaw))
            self._run_checks()

    def _on_filtered(self, msg: Odometry) -> None:
        c = msg.pose.covariance
        self.filter_var = (c[0], c[7], c[35])

    def _planar_at(self, target: str, t: Time) -> np.ndarray | None:
        try:
            tr = self.tf_buffer.lookup_transform(target, self.base, t).transform
        except Exception:  # noqa: BLE001 (tf2 lookup errors)
            return None
        return planar(tr.translation.x, tr.translation.y, 2.0 * math.atan2(tr.rotation.z, tr.rotation.w))

    def _run_checks(self) -> None:
        """Check the waiting tag poses, in order, once TF has both the filter's and odom's pose at their time (the
        picture is often newer than the latest TF, 30 a second); dropped after 1 s (no filter running yet)."""
        while self.checks:
            role, pose, t, map_T_base, sxy, syaw = self.checks[0]
            if not (self.tf_buffer.can_transform(self.map_frame, self.base, t)
                    and self.tf_buffer.can_transform(self.odom_frame, self.base, t)):
                if (self.get_clock().now() - t).nanoseconds < 1e9:
                    return
                self.checks.pop(0)
                continue
            self.checks.pop(0)
            self._check(role, pose, t, map_T_base, sxy, syaw)

    def _check(self, role: str, pose: PoseWithCovarianceStamped, t: Time, map_T_base: np.ndarray, sxy: float, syaw: float) -> None:
        """Reset the Kalman filter when `reset_count` tag poses in a row agree with each other but not with it."""
        est = self._planar_at(self.map_frame, t)          # the filter's estimate at the picture's time
        odom_T_base = self._planar_at(self.odom_frame, t)
        if est is None or odom_T_base is None:
            return
        if self.strafed_at is not None:
            view = role if role != "gimbal" else f"gimbal {math.degrees(self.joints.get('gimbal_pan_joint', 0.0)):.0f}"
            if self._after_strafe(view, pose, t, map_T_base, sxy, syaw, est, odom_T_base):
                return
        d = np.linalg.inv(est) @ map_T_base
        vx, vy, vyaw = self.filter_var
        m2 = (d[0, 2] ** 2 / (sxy * sxy + vx) + d[1, 2] ** 2 / (sxy * sxy + vy)
              + math.atan2(d[1, 0], d[0, 0]) ** 2 / (syaw * syaw + vyaw))
        if m2 <= self.reset_sigma ** 2:
            self.strays.clear()
            return
        self.strays = (self.strays + [(map_T_base @ np.linalg.inv(odom_T_base), sxy, syaw)])[-self.reset_count:]
        if len(self.strays) < self.reset_count:
            return
        for map_T_odom, s1, y1 in self.strays[:-1]:     # each one's map -> odom, carried to the latest picture's time
            d = np.linalg.inv(map_T_base) @ map_T_odom @ odom_T_base
            if (math.hypot(d[0, 2], d[1, 2]) > 3.0 * math.hypot(s1, sxy)
                    or abs(math.atan2(d[1, 0], d[0, 0])) > 3.0 * math.hypot(y1, syaw)):
                return
        self._reset(pose.header, pose.pose.pose, list(pose.pose.covariance))
        p = pose.pose.pose
        self.get_logger().warn(f"{self.reset_count} tag poses agree but not with the Kalman filter: reset to "
                               f"x {p.position.x:.3f} y {p.position.y:.3f} "
                               f"yaw {math.degrees(2 * math.atan2(p.orientation.z, p.orientation.w)):.1f} deg")

    def _on_measured(self, m: PoseWithCovarianceStamped) -> None:
        self._reset(m.header, m.pose.pose, list(m.pose.covariance))
        self.strafed_at = None
        self.stood.clear()
        self.pub_doubt.publish(Bool(data=False))

    def _reset(self, header, pose, cov: list) -> None:
        reset = PoseWithCovarianceStamped()
        reset.header, reset.pose.pose = header, pose
        cov[14] = cov[21] = cov[28] = 1e-6
        reset.pose.covariance = cov
        self.pub_reset.publish(reset)
        self.resets += 1
        self.strays.clear()

    def _after_strafe(self, view: str, pose: PoseWithCovarianceStamped, t: Time, map_T_base: np.ndarray, sxy: float,
                      syaw: float, est: np.ndarray, odom_T_base: np.ndarray) -> bool:
        """Standing after a strafe: once two views agree, the filter starts again from them (see the top). True: it did."""
        if t.nanoseconds * 1e-9 <= self.drove_at + 0.1:          # a picture from before it stood
            return False
        now = (map_T_base, sxy, syaw)
        seen = {v: (m @ odom_T_base, s, a) for v, (m, s, a) in self.stood.items()}      # carried on by the gyro, should it have turned
        self.stood[view] = (map_T_base @ np.linalg.inv(odom_T_base), sxy, syaw)
        before, others = seen.get(view), [s for v, s in seen.items() if v != view]
        for n in range(len(others), 0, -1):                      # as many views as agree, this one among them
            got = next(filter(None, (weighed([now, *some]) for some in combinations(others, n))), None)
            if got:
                break
        else:
            # 12/26: behind the ramp only the gimbal at -90 saw a tag, 39 cm off
            got, n = weighed([before, now]) if before and not others and sxy <= SOLO_M else None, 0
            if not got or abs(math.remainder(got[2] - math.atan2(est[1, 0], est[0, 0]), 2 * math.pi)) > 3.0 * math.sqrt(syaw ** 2 + self.filter_var[2]):
                return False                                     # no two agree: wait for the next pictures
            got = (*got[:3], sxy ** 2, syaw ** 2)                # two pictures of one view share their error
        self.strafed_at = None
        self.stood.clear()
        x, y, yaw, vxy, vyaw = got
        off = math.hypot(est[0, 2] - x, est[1, 2] - y)
        own, own_yaw = max(self.filter_var[:2]) + self.strafe_sigma ** 2, self.filter_var[2] + math.radians(1.0) ** 2
        k, k_yaw = vxy / (vxy + own), vyaw / (vyaw + own_yaw)    # the filter's share
        x, y = x + k * (est[0, 2] - x), y + k * (est[1, 2] - y)
        yaw += k_yaw * math.remainder(math.atan2(est[1, 0], est[0, 0]) - yaw, 2 * math.pi)
        p = Pose()
        p.position.x, p.position.y = float(x), float(y)
        p.orientation.z, p.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        cov = [0.0] * 36
        cov[0] = cov[7] = (1.0 - k) * vxy
        cov[35] = (1.0 - k_yaw) * vyaw
        self._reset(pose.header, p, cov)
        self.pub_doubt.publish(Bool(data=False))
        self.get_logger().info(f"after a strafe {n + 1} view(s) put the car {off * 100:.1f} cm from the filter's place: started again "
                               f"from x {x:.3f} y {y:.3f} yaw {math.degrees(yaw):.1f} deg, 1 sigma {math.sqrt(cov[0]) * 100:.1f} cm")
        return True

    def _snap(self) -> None:
        """map -> odom from the pending tag pose, once odom reaches its time (dropped after 1 s)."""
        if self.pending is None:
            return
        t, map_T_base = self.pending
        if not self.tf_buffer.can_transform(self.odom_frame, self.base, t):
            if (self.get_clock().now() - t).nanoseconds > 1e9:
                self.pending = None
                self.get_logger().warn("no odom at a picture's time for 1 s: map -> odom not moved",
                                       throttle_duration_sec=10.0)
            return
        ob = self.tf_buffer.lookup_transform(self.odom_frame, self.base, t).transform
        yaw_ob = 2.0 * math.atan2(ob.rotation.z, ob.rotation.w)
        self.map_T_odom = map_T_base @ np.linalg.inv(planar(ob.translation.x, ob.translation.y, yaw_ob))
        self.pending = None

    def _republish(self) -> None:
        self._snap()
        self._run_checks()
        if not self.publish_tf or self.map_T_odom is None:
            return
        m = self.map_T_odom
        yaw = math.atan2(m[1, 0], m[0, 0])
        tf = TransformStamped()
        tf.header.stamp = self.get_clock().now().to_msg()
        tf.header.frame_id, tf.child_frame_id = self.map_frame, self.odom_frame
        tf.transform.translation.x, tf.transform.translation.y = float(m[0, 2]), float(m[1, 2])
        tf.transform.rotation.z, tf.transform.rotation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        self.tf_out.sendTransform(tf)

    def _report(self) -> None:
        resets = f", {self.resets} filter resets" if not self.publish_tf else ""
        got = ", ".join(f"{r} {self.got.get(r, 0)}" for r in self.roles)
        self.get_logger().info(f"last 30 s: received {got} ({'reliable' if self.reliable else 'best effort'}); "
                               f"{self.count} looked at, {self.used} with a pose{resets}")
        self.count = self.used = self.resets = 0
        self.got = {}


def main() -> None:
    rclpy.init()
    node = TagLocalizer()
    try:
        spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
