"""/cmd_vel -> the four wheels, with the car's own mixing (patrol/drive.py Wheels and the car_nav.json motion calibration).

vx forward, vy left (the wheels strafe), wz counter-clockwise; m/s and rad/s. A turn on the spot uses the measured
turn curve (below ~15 deg/s the wheels do not turn at all); a move is the linear mix capped at PWM_LIMIT, as in the
car's own drives.

Safety:
  - nothing moves unless the node is started with armed:=true; unarmed it only publishes what it would send;
  - no /cmd_vel for `timeout_s` (0.5 s) -> stop; the node stopping -> stop;
  - speeds are clamped to max_vx / max_vy / max_wz.

Publishes /base/cmd_applied (TwistStamped: what the wheels were really given after clamping and the timeout, for odom;
zero when not armed) and /base/wheel_pwm (Int32MultiArray: left-front, left-rear, right-front, right-rear duties; when
not armed, the duties it would send).
"""
from __future__ import annotations

import math
import threading
import time

import rclpy
from geometry_msgs.msg import Twist, TwistStamped
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import Int32MultiArray

from car_bringup.car_server import car_nav
from patrol.drive import Wheels          # Code/Server/patrol/drive.py
from route_motion import MotionMixin     # Code/Server/route_motion.py: the wheel patterns (forward, strafe, turn)


class _Car(MotionMixin):
    """What Wheels needs from the car: the motion calibration, the wheel patterns and the motor."""

    def __init__(self, motion: dict, motor) -> None:
        self.motion = motion
        self.strafe_mps = float(motion.get("strafe_mps", 0.6 * float(motion["forward_mps"])))
        self.strafe_flip = False
        self.motor = motor


class BaseNode(Node):
    def __init__(self) -> None:
        super().__init__("base_node")
        self.armed = bool(self.declare_parameter("armed", False).value)
        self.max_vx = float(self.declare_parameter("max_vx", 0.20).value)
        self.max_vy = float(self.declare_parameter("max_vy", 0.20).value)
        self.max_wz = float(self.declare_parameter("max_wz", math.radians(60.0)).value)
        self.timeout = float(self.declare_parameter("timeout_s", 0.5).value)

        motor = None
        if self.armed:
            from motor import Ordinary_Car       # Code/Server/motor.py
            motor = Ordinary_Car()
        self.car = _Car(car_nav()["motion"], motor)
        self.wheels = Wheels(self.car, threading.Lock())
        self.get_logger().info(
            ("ARMED: the wheels follow /cmd_vel" if self.armed else "not armed: nothing moves (armed:=true to drive)")
            + f"; limits {self.max_vx:.2f} m/s, {self.max_vy:.2f} m/s, {math.degrees(self.max_wz):.0f} deg/s;"
            f" stops {self.timeout:.1f} s after the last /cmd_vel")

        self.cmd = (0.0, 0.0, 0.0)
        self.cmd_t = None
        self.sent = None
        self.create_subscription(Twist, "cmd_vel", self._on_cmd, 10)
        self.pub_applied = self.create_publisher(TwistStamped, "base/cmd_applied", 10)
        self.pub_pwm = self.create_publisher(Int32MultiArray, "base/wheel_pwm", 10)
        self.create_timer(0.05, self._tick)

    def _on_cmd(self, msg: Twist) -> None:
        def clamp(v: float, limit: float) -> float:
            return max(-limit, min(limit, float(v))) if math.isfinite(v) else 0.0
        self.cmd = (clamp(msg.linear.x, self.max_vx), clamp(msg.linear.y, self.max_vy), clamp(msg.angular.z, self.max_wz))
        self.cmd_t = time.monotonic()

    def _tick(self) -> None:
        fresh = self.cmd_t is not None and time.monotonic() - self.cmd_t < self.timeout
        vx, vy, wz = self.cmd if fresh else (0.0, 0.0, 0.0)
        pwm = self.wheels.mix(vx, vy, wz)
        if max(abs(v) for v in pwm) < 1:
            vx = vy = wz = 0.0                       # below what the wheels can do: standing
        if self.armed and (pwm != self.sent):
            if max(abs(v) for v in pwm) < 1:
                self.wheels.stop()
            else:
                self.wheels.send(vx, vy, wz)
            self.sent = pwm
        if not self.armed:
            vx = vy = wz = 0.0                       # the wheels were given nothing: odom must not move
        applied = TwistStamped()
        applied.header.stamp = self.get_clock().now().to_msg()
        applied.header.frame_id = "base_link"
        applied.twist.linear.x, applied.twist.linear.y, applied.twist.angular.z = vx, vy, wz
        self.pub_applied.publish(applied)
        self.pub_pwm.publish(Int32MultiArray(data=[int(v) for v in pwm]))

    def stop(self) -> None:
        if self.armed:
            try:
                self.wheels.stop()
            except Exception as exc:  # noqa: BLE001
                self.get_logger().error(f"stop failed: {exc}")


def main() -> None:
    rclpy.init()
    node = BaseNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.stop()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
