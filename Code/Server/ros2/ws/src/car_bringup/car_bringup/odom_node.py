"""/odom and the odom -> base_footprint transform, from what the wheels were given and the gyro.

The car has no wheel encoders, so this is dead reckoning, the same as the car's timed drives:
  - heading: the yaw of /imu/data (the z gyro, bias removed, car_nav.json gyro_z_scale); without the IMU the
    commanded turn rate;
  - distance: /base/cmd_applied times how much faster than car_nav.json the car drives on this battery
    (tools/explore_map.py speed_scale, from /battery).
  - start loss: every start forward or back (from standing, or turning the other way) the first `start_loss_m`
    (1.2 cm, tools/explore_map.py START_LOSS_M) is not driven: the wheels take that long to get going.
  - sideways: car_nav.json strafe_mps whatever the battery, less `side_loss_m` (0.5 cm) at every start. By the right wall's echo
    before and after, 14 strafes of 1-19 cm in the laps of 12/14 and 12/26 (7.0-7.6 V) went 0.4 cm less than speed x time
    (sd 0.8); times the battery's scale it said up to 4 cm too much. Across the floor's seam 2-3 cm less (12/26, tags). Some
    went diagonally instead, up to 15 cm forward or back: one diagonal pair of wheels had no grip. 12 of the 16 that
    began with that pair (LR, RF) along the seam of the floor's two boards, none of 28 others.
    Nothing here can see that: after a strafe tag_localizer has the tags place the car anew.
  - slopes (tools/ramp_track.py, measured on the ramp's 17 deg wedges): going up a slope the car covers UP_SCALE
    (0.84) of its floor speed, going down DOWN_SCALE (1.19); the way along the slope counts cos(pitch) on the floor and
    sin(climb) up. The height above the floor goes in /odom's pose z (not in the TF: base_footprint stays on the floor;
    imu_node lifts base_link by it). It is set back to 0 when the car stands level within 3 cm of the floor.
Without /base/cmd_applied for CMD_STALE_S (base_node has ended, the wheels stand) it stands still.
It drifts: drives are off by a few percent; the speed model was fitted at full drive power (car_nav.json forward_mps,
0.16 m/s: a drive at that speed gets the very wheel duties the car's tools use), so slower commands are off by more.
Something that sees the arena (tags now, the lidar later) has to correct it, through map -> odom.
"""
from __future__ import annotations

import math
import time

import rclpy
from geometry_msgs.msg import TransformStamped, TwistStamped
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import BatteryState, Imu
from tf2_ros import TransformBroadcaster

from car_bringup.car_server import tool
from car_bringup.spin import spin

ramp = tool("ramp_track")             # SLOPE_DEG, LEVEL_DEG, UP_SCALE, DOWN_SCALE

# tools/explore_map.py: SPEED_AT_V, SPEED_LIMITS and speed_scale() (kept equal; that tool's imports are too heavy here).
SPEED_AT_V = (7.4, 1.148, 0.145)      # V, scale there, more per V
SPEED_LIMITS = (0.95, 1.25)
START_LOSS_M = 0.012
SIDE_LOSS_M = 0.005
CMD_STALE_S = 0.5


def speed_scale(volts: float | None) -> float:
    if volts is None or volts < 6.0:
        return 1.0
    at, there, per_v = SPEED_AT_V
    return min(max(there + per_v * (volts - at), SPEED_LIMITS[0]), SPEED_LIMITS[1])


def yaw_of(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class OdomNode(Node):
    def __init__(self) -> None:
        super().__init__("odom_node")
        self.odom_frame = self.declare_parameter("odom_frame", "odom").value
        self.base_frame = self.declare_parameter("base_frame", "base_footprint").value
        self.publish_tf = bool(self.declare_parameter("publish_tf", True).value)
        self.x = self.y = self.yaw = 0.0
        self.dist = 0.0                               # metres driven, for the covariance
        self.start_loss = float(self.declare_parameter("start_loss_m", START_LOSS_M).value)
        self.side_loss = float(self.declare_parameter("side_loss_m", SIDE_LOSS_M).value)
        self.loss_left = self.side_left = 0.0         # of this start's loss, still to take off
        self.way = self.side_way = 0                  # -1 back / right, 0 standing, +1 forward / left
        self.imu_yaw0 = None
        self.imu_yaw = None
        self.imu_t = None
        self.imu_gz = 0.0
        self.pitch = 0.0                              # rad, REP 103: + = nose down
        self.z = 0.0                                  # m above the floor (on a ramp)
        self.volts = None
        self.cmd = (0.0, 0.0, 0.0)
        self.cmd_t = 0.0                              # time.monotonic() of the last /base/cmd_applied
        self.last = time.monotonic()
        self.create_subscription(TwistStamped, "base/cmd_applied", self._on_cmd, 10)
        self.create_subscription(Imu, "imu/data", self._on_imu, 50)
        self.create_subscription(BatteryState, "battery", self._on_battery, 2)
        self.pub = self.create_publisher(Odometry, "odom", 10)
        self.tf = TransformBroadcaster(self)
        self.create_timer(1.0 / 30.0, self._tick)

    def _on_cmd(self, msg: TwistStamped) -> None:
        self.cmd = (msg.twist.linear.x, msg.twist.linear.y, msg.twist.angular.z)
        self.cmd_t = time.monotonic()

    def _on_imu(self, msg: Imu) -> None:
        yaw = yaw_of(msg.orientation)
        if self.imu_yaw0 is None:
            self.imu_yaw0 = yaw - self.yaw            # keep the heading odom already has
        self.imu_yaw = yaw
        self.imu_gz = msg.angular_velocity.z
        q = msg.orientation
        self.pitch = math.asin(max(-1.0, min(1.0, 2.0 * (q.w * q.y - q.z * q.x))))
        self.imu_t = time.monotonic()

    def _on_battery(self, msg: BatteryState) -> None:
        self.volts = msg.voltage if msg.present else None

    def _tick(self) -> None:
        now = time.monotonic()
        dt, self.last = min(now - self.last, 0.2), now
        # base_node sends it 20 times a second, standing too: silent, it has ended and the wheels stand
        vx, vy, wz = self.cmd if now - self.cmd_t < CMD_STALE_S else (0.0, 0.0, 0.0)
        imu_ok = self.imu_t is not None and now - self.imu_t < 0.5
        if imu_ok:
            yaw = self.imu_yaw - self.imu_yaw0
            self.yaw = math.atan2(math.sin(yaw), math.cos(yaw))
        else:
            self.imu_yaw0 = None                      # re-anchor when it comes back
            self.yaw = math.atan2(math.sin(self.yaw + wz * dt), math.cos(self.yaw + wz * dt))
        k = speed_scale(self.volts)
        way = 0 if abs(vx) < 1e-4 else (1 if vx > 0 else -1)
        if way != 0 and way != self.way:
            self.loss_left = self.start_loss          # a new start forward or back
        self.way = way
        fwd = vx * k * dt                             # m along the car's x this tick
        take = min(abs(fwd), self.loss_left)
        self.loss_left -= take
        fwd -= math.copysign(take, fwd)
        climb = -math.degrees(self.pitch) * (1.0 if fwd >= 0 else -1.0)    # > 0: this way goes uphill
        if imu_ok and abs(climb) > ramp.SLOPE_DEG:
            fwd *= ramp.UP_SCALE if climb > 0 else ramp.DOWN_SCALE
        self.z = max(self.z + abs(fwd) * math.sin(math.radians(climb)), 0.0)
        if abs(math.degrees(self.pitch)) < ramp.LEVEL_DEG and self.z < 0.03:
            self.z = 0.0
        fwd *= math.cos(self.pitch)                   # on the floor
        side_way = 0 if abs(vy) < 1e-4 else (1 if vy > 0 else -1)
        if side_way != 0 and side_way != self.side_way:
            self.side_left = self.side_loss
        self.side_way = side_way
        side = vy * dt                                # (not the battery's scale: see above)
        take = min(abs(side), self.side_left)
        self.side_left -= take
        side -= math.copysign(take, side)
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        self.x += fwd * c - side * s
        self.y += fwd * s + side * c
        self.dist += math.hypot(fwd, side)

        stamp = self.get_clock().now().to_msg()
        odom = Odometry()
        odom.header.stamp, odom.header.frame_id, odom.child_frame_id = stamp, self.odom_frame, self.base_frame
        odom.pose.pose.position.x, odom.pose.pose.position.y, odom.pose.pose.position.z = self.x, self.y, self.z
        odom.pose.pose.orientation.z, odom.pose.pose.orientation.w = math.sin(self.yaw / 2), math.cos(self.yaw / 2)
        # 1 sigma: 1 cm plus 5 % of the distance driven (timed drives measured 2 cm per ~0.5 m segment,
        # project notes 2026-12-08); heading 3 deg with the IMU, 10 deg without.
        sxy = 0.01 + 0.05 * self.dist
        odom.pose.covariance[0] = odom.pose.covariance[7] = sxy * sxy
        odom.pose.covariance[35] = math.radians(3.0 if imu_ok else 10.0) ** 2
        # The velocity as driven above (the start loss taken off, slopes counted; the turn rate from the gyro).
        # 1 sigma: standing (nothing commanded) 1 mm/s; driving 5 mm/s plus 5 % (the speed model, project notes).
        odom.twist.twist.linear.x = fwd / dt if dt > 0 else 0.0     # on the floor (the filter works in the plane)
        odom.twist.twist.linear.y = side / dt if dt > 0 else 0.0
        odom.twist.twist.angular.z = self.imu_gz if imu_ok else wz
        for i, v in ((0, vx * k), (7, vy)):
            sv = 0.001 if (vx, vy, wz) == (0.0, 0.0, 0.0) else 0.005 + 0.05 * abs(v)
            odom.twist.covariance[i] = sv * sv
        odom.twist.covariance[35] = math.radians(0.5 if imu_ok else 10.0) ** 2
        self.pub.publish(odom)
        if self.publish_tf:
            t = TransformStamped()
            t.header.stamp, t.header.frame_id, t.child_frame_id = stamp, self.odom_frame, self.base_frame
            t.transform.translation.x, t.transform.translation.y = self.x, self.y
            t.transform.rotation.z, t.transform.rotation.w = math.sin(self.yaw / 2), math.cos(self.yaw / 2)
            self.tf.sendTransform(t)


def main() -> None:
    rclpy.init()
    node = OdomNode()
    try:
        spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
