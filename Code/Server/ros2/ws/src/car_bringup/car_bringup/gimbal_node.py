"""The gimbal (pan servo channel 8, tilt channel 9) <- /gimbal/pan_deg and /gimbal/tilt_deg; -> /joint_states.

pan_deg: + left of straight ahead, mapped to the servo with servo.py's servo_pan_for_bearing() and the measured
gimbal_home.json (home, left_90_pan, right_90_pan), and set with Servo.set_pan() (always arriving from the same side,
so a pan points the same way every time). tilt_deg: + up, the servo angle is gimbal_home.json's tilt + tilt_sign x
tilt_deg (tilt_sign still to be checked on the car).

Nothing moves unless armed:=true (Servo() itself drives pan and tilt to gimbal_home.json when it starts). Unarmed,
the node only publishes the home angles, so the gimbal's frames exist in TF. When it ends the gimbal is turned
straight ahead and the servos are released (Servo.release_gimbal): held, they buzz, most of all at +90, the end of the pan servo's range.

/joint_states (rad): gimbal_pan_joint = the camera's real turn, commanded pan x car_nav.json gimbal_tags scale_left or
scale_right (gimbal_mount.car_T_camera); sonic_pan_joint = the commanded pan, as the tools place the ultrasonic;
gimbal_tilt_joint + = down (about y, left). + pan = counter-clockwise = left.
"""
from __future__ import annotations

import math
import time

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64

from car_bringup.car_server import car_nav
from car_bringup.spin import spin
from servo import load_gimbal_home, load_left_90_pan, load_right_90_pan, servo_pan_for_bearing  # Code/Server/servo.py


class GimbalNode(Node):
    def __init__(self) -> None:
        super().__init__("gimbal_node")
        self.armed = bool(self.declare_parameter("armed", False).value)
        self.tilt_sign = float(self.declare_parameter("tilt_sign", 1.0).value)
        self.pan_limit = float(self.declare_parameter("pan_limit_deg", 90.0).value)
        self.tilt_limit = float(self.declare_parameter("tilt_limit_deg", 30.0).value)
        tags = car_nav().get("gimbal_tags") or {}
        self.scale_left = float(tags.get("scale_left", 1.0))
        self.scale_right = float(tags.get("scale_right", 1.0))
        self.home_pan, self.home_tilt = load_gimbal_home()
        self.right90, self.left90 = load_right_90_pan(self.home_pan), load_left_90_pan()
        self.servo = None
        if self.armed:
            from servo import Servo
            self.servo = Servo()                    # goes to gimbal_home.json
        self.get_logger().info(("ARMED" if self.armed else "not armed: the gimbal stays where it is (armed:=true)")
                               + f"; home pan {self.home_pan} tilt {self.home_tilt}")
        self.pan_deg = 0.0
        self.tilt_deg = 0.0
        self.create_subscription(Float64, "gimbal/pan_deg", self._on_pan, 5)
        self.create_subscription(Float64, "gimbal/tilt_deg", self._on_tilt, 5)
        self.pub = self.create_publisher(JointState, "joint_states", 10)
        self.create_timer(0.1, self._publish)

    def _on_pan(self, msg: Float64) -> None:
        deg = max(-self.pan_limit, min(self.pan_limit, float(msg.data)))
        if self.servo is not None:
            self.servo.set_pan(servo_pan_for_bearing(self.home_pan, self.right90, deg, self.left90))
        self.pan_deg = deg
        self._publish()

    def _on_tilt(self, msg: Float64) -> None:
        deg = max(-self.tilt_limit, min(self.tilt_limit, float(msg.data)))
        if self.servo is not None:
            angle = int(round(self.home_tilt + self.tilt_sign * deg))
            self.servo.set_servo_pwm("1", max(0, min(180, angle)))
        self.tilt_deg = deg
        self._publish()

    def _publish(self) -> None:
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        real = self.pan_deg * (self.scale_left if self.pan_deg >= 0 else self.scale_right)
        msg.name = ["gimbal_pan_joint", "sonic_pan_joint", "gimbal_tilt_joint"]
        msg.position = [math.radians(real), math.radians(self.pan_deg), -math.radians(self.tilt_deg)]
        self.pub.publish(msg)

    def destroy_node(self) -> bool:
        if self.servo is not None:
            try:
                self.servo.apply_gimbal_home()
                time.sleep(0.5)                     # let it get there
                self.servo.release_gimbal()
            except OSError as exc:
                print(f"gimbal_node: the servos were not released ({exc})", flush=True)
        return super().destroy_node()


def main() -> None:
    rclpy.init()
    node = GimbalNode()
    try:
        spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
