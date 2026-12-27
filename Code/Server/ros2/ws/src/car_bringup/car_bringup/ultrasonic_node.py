"""The ultrasonic sensor (trigger GPIO 27, echo GPIO 22) -> /ultrasonic (sensor_msgs/Range), 10 times a second.

Read with ultrasonic.py (gpiozero, median of the last `queue_len` echoes; 3 is fresh ~0.2 s after the gimbal turns,
as tools/gimbal_survey.py uses it). The sensor sits on the gimbal, so its frame (sonic_link) turns with the pan.
Out of range -> +inf (REP 117).

gpiozero's distance waits until it has echoes; with the car board unpowered (S1 off, or a bench supply straight into
the Pi) none ever come and it waits for good; when they stop coming later on, it repeats its last readings. So the
reading runs on its own thread, and only readings with an echo in the last STALE_S are published; while there are
none the node says so once and /ultrasonic is silent (motion_node then stops a drive that watches it). Silent for
REOPEN_S, the sensor is closed and opened again, until it answers (12/27: one start in seven it never did). Stamped
with the time of the echo, not of sending: motion_node goes by it to leave out what came from where the gimbal looked
before.
"""
from __future__ import annotations

import math
import threading
import time

import rclpy
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import Range

import car_bringup.car_server  # noqa: F401  (puts Code/Server on the path)

from car_bringup.spin import spin

STALE_S = 0.5
REOPEN_S = 2.0


class UltrasonicNode(Node):
    def __init__(self) -> None:
        super().__init__("ultrasonic_node")
        from ultrasonic import Ultrasonic          # Code/Server/ultrasonic.py
        self.max_range = float(self.declare_parameter("max_range", 3.0).value)
        queue = int(self.declare_parameter("queue_len", 3).value)
        self.frame = self.declare_parameter("frame_id", "sonic_link").value
        self.sonic = Ultrasonic(max_distance=self.max_range, queue_len=queue)
        self.reading = (None, 0.0)                 # (cm, time.monotonic())
        self.started = time.monotonic()
        self.silent_said = False
        self.halt = threading.Event()
        self.reader = threading.Thread(target=self._read_loop, daemon=True, name="sonic")
        self.reader.start()
        self.pub = self.create_publisher(Range, "ultrasonic", 10)
        self.create_timer(0.1, self._tick)

    def _read_loop(self) -> None:
        opened, tries = time.monotonic(), 0
        while not self.halt.wait(0.05):
            if self.sonic.ready() and not self.sonic.silent():      # (get_distance would wait for good)
                self.reading = (self.sonic.get_distance(), time.monotonic() - self.sonic.echo_age())
                if tries:
                    self.get_logger().info(f"echoes again, the sensor opened {tries} times more")
                    tries = 0
            elif min(time.monotonic() - opened, self.sonic.echo_age()) > REOPEN_S:
                pin = self.sonic.reopen()
                opened, tries = time.monotonic(), tries + 1
                if tries == 1:
                    self.get_logger().warn(f"no echoes for {REOPEN_S:.0f} s (echo pin: {pin}): the sensor is opened again")

    def _tick(self) -> None:
        cm, t = self.reading
        age = time.monotonic() - t
        if age > STALE_S:
            if not self.silent_said and time.monotonic() - self.started > 3.0:
                self.get_logger().warn("no echoes: is the car board powered (battery in, S1 on)?")
                self.silent_said = True
            return
        if self.silent_said:
            self.silent_said = False
        msg = Range()
        msg.header.stamp = (self.get_clock().now() - Duration(seconds=max(age, 0.0))).to_msg()
        msg.header.frame_id = self.frame
        msg.radiation_type = Range.ULTRASOUND
        msg.field_of_view = math.radians(15.0)
        msg.min_range, msg.max_range = 0.02, self.max_range
        msg.range = math.inf if cm is None or cm / 100.0 >= self.max_range - 1e-3 else cm / 100.0
        self.pub.publish(msg)

    def destroy_node(self) -> bool:
        self.halt.set()
        self.reader.join(1.5)                      # it may be opening the sensor just now
        try:
            self.sonic.close()
        except Exception:  # noqa: BLE001
            pass
        return super().destroy_node()


def main() -> None:
    rclpy.init()
    node = UltrasonicNode()
    try:
        spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
