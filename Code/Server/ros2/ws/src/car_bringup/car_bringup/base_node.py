"""/cmd_vel -> the four wheels, with the car's own mixing (patrol/drive.py Wheels and the car_nav.json motion calibration).

vx forward, vy left (the wheels strafe), wz counter-clockwise; m/s and rad/s. A turn on the spot uses the measured
turn curve (below ~15 deg/s the wheels do not turn at all); a move is the linear mix capped at PWM_LIMIT, as in the
car's own drives.

Turn rate feedback (`rate_feedback`, default on): while the car moves, the turn rate asked of the mixing is the wz
of /cmd_vel corrected by the gyro (/imu/data angular_velocity.z): wz + kp x error + the integral of ki x error. So
the car turns at the rate it is told on any battery (the turn curve was measured at 7.63 V: open loop, on 8.0 V,
0.5 rad/s turned it 1.4 times faster), and wz = 0 holds the heading on a straight drive (the forward wheel trim does
not fit driving back). A turn on the spot is corrected on the duty itself: the curve's duty for wz, plus
turn_kp_pwm x error + the integral of turn_ki_pwm x error (deg/s). Not through the curve: once turning, the wheels
keep going far below the duty they need to start (on 8.0 V, 505 kept it turning 30 deg/s; the curve says 500 does
not turn at all). The battery moves the whole curve: every turn on the spot of 1 s or more hands half of what its
integral ended at to a learned offset the next turn starts from (on 8.0 V all rates settled ~150 below the curve).
Without fresh IMU data (0.15 s) it is open loop, as before.

Safety:
  - nothing moves unless the node is started with armed:=true; unarmed it only publishes what it would send;
  - no /cmd_vel for `timeout_s` (0.5 s) -> stop; the node stopping -> stop;
  - killed, crashed or hanging while the wheels turn -> a process of its own stops them (Code/Server/wheel_guard.py);
  - the wheels are this node's alone, armed or not: while another program of the car has them it does not start (and the
    launch ends), and while it runs the car's other programs are refused;
  - speeds are clamped to max_vx / max_vy / max_wz.

Publishes /base/cmd_applied (TwistStamped: what the wheels were really given after clamping and the timeout, for odom;
zero when not armed) and /base/wheel_pwm (Int32MultiArray: left-front, left-rear, right-front, right-rear duties; when
not armed, the duties it would send).
"""
from __future__ import annotations

import math
import threading
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Twist, TwistStamped
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import Imu
from std_msgs.msg import Int32MultiArray

from car_bringup.car_server import car_nav
from car_bringup.spin import spin
import wheel_guard                       # Code/Server/wheel_guard.py (on the path once car_server is imported)
from patrol.drive import PWM_LIMIT, Wheels   # Code/Server/patrol/drive.py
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
        self.feedback = bool(self.declare_parameter("rate_feedback", True).value)
        self.kp = float(self.declare_parameter("rate_kp", 0.6).value)
        self.ki = float(self.declare_parameter("rate_ki", 2.0).value)
        self.i_max = float(self.declare_parameter("rate_i_max", 0.35).value)     # rad/s
        self.kp_pwm = float(self.declare_parameter("turn_kp_pwm", 3.0).value)     # duty per deg/s
        self.ki_pwm = float(self.declare_parameter("turn_ki_pwm", 30.0).value)    # duty per deg/s per s
        self.i_max_pwm = float(self.declare_parameter("turn_i_max_pwm", 400.0).value)

        wheel_guard.take("ROS 2 (base_node)")
        self.guard_stops = wheel_guard.stops()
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
        self.gz = None                               # measured turn rate (rad/s) and when
        self.gz_t = 0.0
        self.rate_i = 0.0
        self.duty_i = 0.0
        self.duty_off = 0.0                          # learned: the curve's duties on this battery are off by this
        self.target = None
        self.target_t = 0.0
        self.last_tick = time.monotonic()
        self.create_subscription(Twist, "cmd_vel", self._on_cmd, 10)
        self.create_subscription(Imu, "imu/data", self._on_imu, 20)
        self.pub_applied = self.create_publisher(TwistStamped, "base/cmd_applied", 10)
        self.pub_pwm = self.create_publisher(Int32MultiArray, "base/wheel_pwm", 10)
        self.create_timer(0.05, self._tick)

    def _on_cmd(self, msg: Twist) -> None:
        def clamp(v: float, limit: float) -> float:
            return max(-limit, min(limit, float(v))) if math.isfinite(v) else 0.0
        self.cmd = (clamp(msg.linear.x, self.max_vx), clamp(msg.linear.y, self.max_vy), clamp(msg.angular.z, self.max_wz))
        self.cmd_t = time.monotonic()

    def _on_imu(self, msg: Imu) -> None:
        self.gz = msg.angular_velocity.z
        self.gz_t = time.monotonic()

    def _wheels_for(self, vx: float, vy: float, wz: float, dt: float) -> list:
        """Wheel duties for a move: the car's mixing, corrected by the gyro while it moves (module docstring)."""
        w = self.wheels
        kind = self._kind(vx, vy, wz)
        if kind != self.target:
            self._end_command()
            self.target, self.target_t = kind, time.monotonic()
        fresh = self.gz is not None and time.monotonic() - self.gz_t < 0.15
        if not (self.feedback and self.armed and fresh):
            return w.mix(vx, vy, wz)
        if vx == 0.0 and vy == 0.0 and w.curve is not None:
            want = math.degrees(abs(wz))              # a turn on the spot: PI on the duty
            err = want - math.degrees(self.gz) * (1.0 if wz > 0 else -1.0)
            self.duty_i = max(-self.i_max_pwm, min(self.i_max_pwm, self.duty_i + self.ki_pwm * err * dt))
            duty = float(np.interp(want, w.curve[0], w.curve[1])) + self.duty_off + self.kp_pwm * err + self.duty_i
            duty = max(0.0, min(float(PWM_LIMIT), duty))
            return [int(v) for v in np.sign(w.turn) * duty * (1 if wz > 0 else -1)]
        err = wz - self.gz                           # a move: correct the turn rate it is mixed with
        self.rate_i = max(-self.i_max, min(self.i_max, self.rate_i + self.ki * err * dt))
        om = wz + self.kp * err + self.rate_i
        return w.mix(vx, vy, max(-2.0 * self.max_wz, min(2.0 * self.max_wz, om)))

    @staticmethod
    def _kind(vx: float, vy: float, wz: float) -> tuple:
        """What a command does: a turn on the spot or a move, and which ways. The corrections carry on while it stays
        the same (a planner or a panel changes the speeds every tick) and start again when it changes."""
        sign = lambda v: (v > 0) - (v < 0)
        return (vx == 0.0 and vy == 0.0, sign(vx), sign(vy), sign(wz))

    def _end_command(self) -> None:
        """A command ends: a turn on the spot long enough to settle teaches the offset; corrections start again."""
        t = self.target
        if t is not None and t[0] and t[3] != 0 and time.monotonic() - self.target_t >= 1.0:
            self.duty_off = max(-self.i_max_pwm, min(self.i_max_pwm, self.duty_off + 0.5 * self.duty_i))
        self.rate_i = self.duty_i = 0.0
        self.target = None

    def _tick(self) -> None:
        now = time.monotonic()
        dt, self.last_tick = min(now - self.last_tick, 0.2), now
        wheel_guard.beat()
        if wheel_guard.stops() != self.guard_stops:
            self.guard_stops = wheel_guard.stops()
            self.get_logger().warning("the wheel guard stopped the wheels: this node had not answered for a while, or its own stop had failed")
            self.sent = None                         # the board no longer has what it was sent
        fresh = self.cmd_t is not None and now - self.cmd_t < self.timeout
        vx, vy, wz = self.cmd if fresh else (0.0, 0.0, 0.0)
        if max(abs(v) for v in self.wheels.mix(vx, vy, wz)) < 1:
            vx = vy = wz = 0.0                       # below what the wheels can do: standing
        if (vx, vy, wz) != (0.0, 0.0, 0.0):
            pwm = self._wheels_for(vx, vy, wz, dt)
        else:
            pwm = [0, 0, 0, 0]
            self._end_command()
        if self.armed and (pwm != self.sent):
            if max(abs(v) for v in pwm) < 1:
                self.wheels.stop()
            else:
                with self.wheels.i2c:
                    self.car.drive(tuple(pwm))
                self.wheels.pwm = pwm
            self.sent = None if not any(pwm) and wheel_guard.marked() else pwm     # a stop that failed: again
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
    try:
        node = BaseNode()
    except wheel_guard.WheelsBusy as exc:
        raise SystemExit(f"base_node: {exc}")
    try:
        spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.stop()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
