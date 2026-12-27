"""GY-95T -> /imu/data, in the car's axes (x forward, y left, z up; REP 103).

The module is mounted with X to the car's rear and Y to its right (car_nav.json imu, project notes), so x and y change
sign. Reading uses imu.Gy95t, the same class the car's tools use.

Orientation: roll and pitch follow gravity (a complementary filter on the gyro, time constant `tilt_tau_s`), yaw is
the z gyro summed from start, minus the bias measured while the car stands still at start, times car_nav.json
imu.gyro_z_scale. The bias waits for the car to stand still: at launch the gimbal servo centres itself and shakes the
car, so `bias_seconds` windows are tried until one is quiet, for up to `bias_wait_s`. The magnetometer is not used for heading (the arena's field is too weak and bent; project notes).
The module's own roll/pitch/yaw are published untouched on /imu/module_rpy for comparison.

Tilt (`tilt_tf`, the launch turns it on): TF base_footprint -> base_link turns by roll and pitch (REP 105: the
footprint is the car's place on the floor, base_link the body), so the car, its cameras and the ultrasonic tip in
rviz2 as the real car does (lifted by hand, on the ramp), and the tag fit uses the cameras as they really point. Level
is how the car stands at start, measured with the gyro bias (the module is not mounted exactly level, and the cameras
were calibrated with the car on the floor); a start tilted more than `level_max_deg` is not taken as level (0 then). base_link is also lifted by the height
odom_node works out on a ramp (/odom pose z), so up there the cameras are where they really are.

Topics: /imu/data (sensor_msgs/Imu), /imu/mag (MagneticField), /imu/temperature (Temperature),
        /imu/module_rpy (geometry_msgs/Vector3Stamped, rad: x roll, y pitch, z yaw, the module's own axes).
"""
from __future__ import annotations

import math
import threading
import time

import rclpy
from geometry_msgs.msg import TransformStamped, Vector3Stamped
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu, MagneticField, Temperature
from tf2_ros import TransformBroadcaster

from car_bringup.car_server import car_nav
from car_bringup.spin import spin, stopping
from imu import G, Gy95t   # Code/Server/imu.py

DEG = math.pi / 180.0
WARN_EVERY_S = 30.0          # no IMU at the start: said after 5 s, then this often


def quaternion(roll: float, pitch: float, yaw: float) -> tuple[float, float, float, float]:
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return (sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy,
            cr * cp * cy + sr * sp * sy)


def to_car(v: tuple) -> tuple[float, float, float]:
    """Module axes (X rear, Y right, Z up) -> car axes (x forward, y left, z up)."""
    return -v[0], -v[1], v[2]


class ImuNode(Node):
    def __init__(self) -> None:
        super().__init__("imu_node")
        cfg = car_nav().get("imu", {})
        self.port = self.declare_parameter("port", cfg.get("port", "")).value or None
        self.frame = self.declare_parameter("frame_id", "imu_link").value
        self.z_scale = float(self.declare_parameter("gyro_z_scale", float(cfg.get("gyro_z_scale", 1.0))).value)
        self.tau = float(self.declare_parameter("tilt_tau_s", 1.0).value)
        still_s = float(self.declare_parameter("bias_seconds", 2.0).value)
        wait_s = float(self.declare_parameter("bias_wait_s", 20.0).value)
        self.tilt_tf = bool(self.declare_parameter("tilt_tf", False).value)
        self.footprint = self.declare_parameter("footprint_frame", "base_footprint").value
        self.base = self.declare_parameter("base_frame", "base_link").value
        self.level_max = math.radians(float(self.declare_parameter("level_max_deg", 3.0).value))
        self.level = (0.0, 0.0)                       # roll, pitch (rad) of the car standing level

        self.imu = Gy95t(self.port).start()
        self.get_logger().info(f"GY-95T on {self.imu.port}")
        self.bias = self._measure_bias(still_s, wait_s)

        self.pub = self.create_publisher(Imu, "imu/data", 50)
        self.pub_mag = self.create_publisher(MagneticField, "imu/mag", 10)
        self.pub_temp = self.create_publisher(Temperature, "imu/temperature", 2)
        self.pub_rpy = self.create_publisher(Vector3Stamped, "imu/module_rpy", 10)
        self.tf = TransformBroadcaster(self) if self.tilt_tf else None
        self.height = 0.0                             # m above the floor, from /odom (on a ramp)
        if self.tilt_tf:
            self.create_subscription(Odometry, "odom", lambda m: setattr(self, "height", m.pose.pose.position.z), 5)
        self.roll = self.pitch = self.yaw = 0.0
        self.last = None
        self.last_t = None
        self.count = 0
        # A thread that sleeps until the reader has a new frame (~50 a second), not a 200 Hz timer asking for one:
        # the timer alone took a third of a core (12/14).
        self._closing = False
        self._reading = threading.Thread(target=self._read, daemon=True, name="imu_publish")
        self._reading.start()

    def _measure_bias(self, seconds: float, wait_s: float) -> tuple[float, float, float]:
        """Gyro bias (rad/s, car axes) from the first `seconds` the car stands still within `wait_s`; zero (and a
        warning) if it never does. Without an IMU it waits until there is one."""
        said = time.monotonic() - WARN_EVERY_S + 5.0
        while self.imu.latest() is None:              # not plugged in: imu.Gy95t opens the port again every second
            if not rclpy.ok():
                raise ExternalShutdownException()
            if time.monotonic() - said > WARN_EVERY_S:
                said = time.monotonic()
                self.get_logger().warn(f"the IMU sends nothing on {self.imu.port} (plugged in?): waiting for it")
            time.sleep(0.05)
        give_up, tries, std = time.monotonic() + max(wait_s, seconds), 0, float("nan")
        while True:
            rows, accs, last, end = [], [], None, time.monotonic() + seconds
            while time.monotonic() < end:
                s = self.imu.latest()
                if s is not None and s is not last:
                    rows.append(to_car(s.gyro_dps))
                    accs.append(to_car(s.acc_g))
                    last = s
                time.sleep(0.004)
            tries += 1
            n = len(rows)
            if n >= 10:
                mean = [sum(r[i] for r in rows) / n for i in range(3)]
                std = max((sum((r[i] - mean[i]) ** 2 for r in rows) / n) ** 0.5 for i in range(3))
                if std <= 0.3:
                    break
            if time.monotonic() + seconds > give_up:
                self.get_logger().warn(f"the car never stood still for the gyro bias ({tries} tries, noise "
                                       f"{std:.2f} deg/s): bias 0, the heading will drift")
                return 0.0, 0.0, 0.0
        self.get_logger().info(f"gyro bias {mean[0]:+.3f} {mean[1]:+.3f} {mean[2]:+.3f} deg/s from {n} frames "
                               f"(noise {std:.3f}, try {tries}); yaw starts at 0")
        ax, ay, az = (sum(a[i] for a in accs) / len(accs) for i in range(3))
        roll0, pitch0 = math.atan2(ay, az), math.atan2(-ax, math.hypot(ay, az))
        if max(abs(roll0), abs(pitch0)) <= self.level_max:
            self.level = (roll0, pitch0)
            self.get_logger().info(f"level: roll {math.degrees(roll0):+.2f} pitch {math.degrees(pitch0):+.2f} deg")
        else:
            self.get_logger().warn(f"the car started tilted (roll {math.degrees(roll0):+.1f} pitch "
                                   f"{math.degrees(pitch0):+.1f} deg): level taken as 0")
        return mean[0] * DEG, mean[1] * DEG, mean[2] * DEG

    def _read(self) -> None:
        while rclpy.ok() and not self._closing:
            if self.imu.wait_new(0.5) is not None and not self._closing:
                try:
                    self._poll()
                except RuntimeError:                  # Ctrl+C while it publishes
                    if not stopping():
                        raise

    def _poll(self) -> None:
        s = self.imu.latest()
        if s is None or s is self.last:
            return
        self.last = s
        dt = 0.0 if self.last_t is None else min(max(s.t - self.last_t, 0.0), 0.1)
        self.last_t = s.t

        ax, ay, az = (a * G for a in to_car(s.acc_g))
        gx, gy, gz = (g * DEG - b for g, b in zip(to_car(s.gyro_dps), self.bias))
        gz *= self.z_scale

        # Tilt from gravity (valid while the car is not accelerating hard), blended with the gyro.
        roll_acc = math.atan2(ay, az)
        pitch_acc = math.atan2(-ax, math.hypot(ay, az))
        k = dt / (self.tau + dt) if dt > 0 else 1.0
        if abs(math.sqrt(ax * ax + ay * ay + az * az) - G) > 0.15 * G:
            k = 0.0                                   # shaken or bumped: trust the gyro alone for this frame
        self.roll = (1 - k) * (self.roll + gx * dt) + k * roll_acc
        self.pitch = (1 - k) * (self.pitch + gy * dt) + k * pitch_acc
        self.yaw = math.atan2(math.sin(self.yaw + gz * dt), math.cos(self.yaw + gz * dt))

        stamp = (self.get_clock().now() - Duration(seconds=max(time.monotonic() - s.t, 0.0))).to_msg()
        msg = Imu()
        msg.header.stamp, msg.header.frame_id = stamp, self.frame
        q = quaternion(self.roll, self.pitch, self.yaw)
        msg.orientation.x, msg.orientation.y, msg.orientation.z, msg.orientation.w = q
        msg.orientation_covariance = [0.0004, 0.0, 0.0, 0.0, 0.0004, 0.0, 0.0, 0.0, 0.003]
        msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z = gx, gy, gz
        msg.angular_velocity_covariance = [1e-5, 0.0, 0.0, 0.0, 1e-5, 0.0, 0.0, 0.0, 1e-5]
        msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z = ax, ay, az
        msg.linear_acceleration_covariance = [0.01, 0.0, 0.0, 0.0, 0.01, 0.0, 0.0, 0.0, 0.01]
        self.pub.publish(msg)
        if self.tf is not None:
            t = TransformStamped()
            t.header.stamp, t.header.frame_id, t.child_frame_id = stamp, self.footprint, self.base
            q = quaternion(self.roll - self.level[0], self.pitch - self.level[1], 0.0)
            t.transform.translation.z = float(self.height)
            t.transform.rotation.x, t.transform.rotation.y, t.transform.rotation.z, t.transform.rotation.w = q
            self.tf.sendTransform(t)

        self.count += 1
        if self.count % 5 == 0:                       # ~10 Hz for the slower ones
            rpy = Vector3Stamped()
            rpy.header = msg.header
            rpy.vector.x, rpy.vector.y, rpy.vector.z = (math.radians(a) for a in s.rpy_deg)
            self.pub_rpy.publish(rpy)
            mag = MagneticField()
            mag.header = msg.header
            mag.magnetic_field.x, mag.magnetic_field.y, mag.magnetic_field.z = (v * 1e-4 for v in to_car(s.mag_gauss))
            self.pub_mag.publish(mag)
        if self.count % 50 == 0:
            temp = Temperature()
            temp.header = msg.header
            temp.temperature = float(s.temperature_c)
            self.pub_temp.publish(temp)

    def destroy_node(self) -> bool:
        self._closing = True
        self._reading.join(timeout=1.0)
        self.imu.close()
        return super().destroy_node()


def main() -> None:
    rclpy.init()
    node = None
    try:
        node = ImuNode()
        spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
