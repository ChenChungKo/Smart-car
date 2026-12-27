"""rclpy.spin for the car's nodes, with an ending that Ctrl+C cannot break off.

Ctrl+C reaches every node of a launch twice: from the terminal, and passed on by ros2 launch a few milliseconds later. The
first one ends spin(); the second came as a KeyboardInterrupt in whatever the node was putting away. For base_node that is
the stop of the wheels, eight writes to the motor board of about 10 ms together, and the board keeps the last duty it was
given: with 0.5 to 2 ms between the two, wheels went on turning after the program had ended (2026-12-23, on a fake board).
"""
from __future__ import annotations

import signal
import time

import rclpy


def stopping() -> bool:
    """After an error from rclpy: is ROS going down? The signal can come while a message is taken or sent, which then fails
    ("Unable to convert call argument", "publisher's context is invalid") a moment before ok() says so."""
    until = time.monotonic() + 0.5
    while rclpy.ok():
        if time.monotonic() > until:
            return False
        time.sleep(0.02)
    return True


def finish_undisturbed() -> None:
    """From here on Ctrl+C does nothing. (If the node hangs after all, launch ends it by SIGTERM 5 s later.)"""
    while True:
        try:
            signal.signal(signal.SIGINT, lambda *_: None)
            return
        except KeyboardInterrupt:
            pass


def spin(node, executor=None) -> None:
    """Until Ctrl+C. An error that Ctrl+C itself causes ends it as Ctrl+C does."""
    try:
        try:
            rclpy.spin(node) if executor is None else executor.spin()
        except RuntimeError:                      # rclpy's RCLError is one too
            if not stopping():
                raise
    finally:
        finish_undisturbed()
