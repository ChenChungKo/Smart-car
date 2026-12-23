"""One USB camera (role: gimbal, left or right) -> /camera/<role>/image_raw (sensor_msgs/Image, bgr8, 640 x 480)
and /camera/<role>/camera_info (distortion_model "equidistant" = OpenCV fisheye k1..k4, from
calibration_patterns/captures/<role>/camera_0_K.npy and camera_0_D.npy, the files aruco_localizer.py uses; scaled
if the frame is not 640 x 480).

Read with foot_cam.GimbalFeed pointed at camera_hardware.json's entry for the role, the reader the car's tools use:
the device is found by its USB socket (usb_bus), never by probing, YUYV 640 x 480 (the calibration size), reopened
after a hiccup. Torn frames (USB data lost mid-frame, the left camera, 2026-11-23) are dropped with
tools/camera_panel.is_torn, as the camera panel does.

Camera budget (project notes): the gimbal camera plus one other; never all three USB cameras at once (the USB bus
drops when the gimbal turns).
"""
from __future__ import annotations

import time

import rclpy
from cv_bridge import CvBridge
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
import numpy as np
from sensor_msgs.msg import CameraInfo, Image

from car_bringup.car_server import CAR_DIR, camera_hardware
from car_bringup.spin import spin

CALIB_W, CALIB_H = 640, 480                    # the size the intrinsics were calibrated at


def load_fisheye(role: str):
    """(K, D) of calibration_patterns/captures/<role> (at CALIB_W x CALIB_H), as aruco_localizer.py reads them."""
    folder = CAR_DIR / "calibration_patterns" / "captures" / role
    return (np.load(folder / "camera_0_K.npy").astype(np.float64),
            np.load(folder / "camera_0_D.npy").astype(np.float64).ravel()[:4])


def fisheye_info(K: np.ndarray, D: np.ndarray, header, width: int, height: int) -> CameraInfo:
    """CameraInfo for a frame of this size: K scaled from the calibration size, OpenCV fisheye = "equidistant"."""
    k = np.diag([width / CALIB_W, height / CALIB_H, 1.0]) @ K
    info = CameraInfo()
    info.header, info.width, info.height = header, width, height
    info.distortion_model = "equidistant"
    info.d = [float(v) for v in D]
    info.k = [float(v) for v in k.ravel()]
    info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    info.p = [float(v) for v in (k[0, 0], 0.0, k[0, 2], 0.0, 0.0, k[1, 1], k[1, 2], 0.0, 0.0, 0.0, 1.0, 0.0)]
    return info


class UsbCameraNode(Node):
    def __init__(self) -> None:
        super().__init__("usb_camera_node")
        self.role = self.declare_parameter("role", "gimbal").value
        fps = float(self.declare_parameter("fps", 10.0).value)
        entries = camera_hardware()
        if self.role not in ("gimbal", "left", "right") or self.role not in entries:
            raise ValueError(f"role must be gimbal, left or right, not {self.role!r}")
        from foot_cam import GimbalFeed            # Code/Server/foot_cam.py
        self.feed = GimbalFeed()
        self.feed.entry = entries[self.role]
        self.feed.start()
        try:
            from tools.camera_panel import is_torn  # Code/Server/tools/camera_panel.py
        except Exception as exc:  # noqa: BLE001
            self.get_logger().warn(f"no torn-frame check ({exc})")
            is_torn = None
        self.is_torn = is_torn
        self.good = None
        self.last_stamp = 0.0
        self.torn = 0
        self.bridge = CvBridge()
        self.frame_id = f"{self.role}_camera_optical"
        self.pub = self.create_publisher(Image, f"camera/{self.role}/image_raw", 2)
        self.pub_info = self.create_publisher(CameraInfo, f"camera/{self.role}/camera_info", 2)
        try:
            self.K, self.D = load_fisheye(self.role)
        except OSError as exc:
            self.get_logger().warn(f"no calibration for {self.role} ({exc}): no camera_info")
            self.K = None
        self.create_timer(1.0 / fps, self._tick)
        self.create_timer(5.0, self._report)
        self.get_logger().info(f"{self.role} camera ({self.feed.entry.get('usb_bus')}) -> /camera/{self.role}/image_raw")

    def _tick(self) -> None:
        frame, stamp = self.feed.latest()
        if frame is None or stamp == self.last_stamp:
            return
        self.last_stamp = stamp
        if self.is_torn is not None and self.good is not None and self.is_torn(frame, self.good):
            self.torn += 1
            return
        self.good = frame
        msg = self.bridge.cv2_to_imgmsg(frame, encoding="bgr8")
        age = max(time.monotonic() - stamp, 0.0)
        msg.header.stamp = (self.get_clock().now() - Duration(seconds=age)).to_msg()
        msg.header.frame_id = self.frame_id
        self.pub.publish(msg)
        if self.K is not None:
            self.pub_info.publish(fisheye_info(self.K, self.D, msg.header, frame.shape[1], frame.shape[0]))

    def _report(self) -> None:
        if self.feed.error:
            self.get_logger().warn(f"{self.role} camera: {self.feed.error}")
        if self.torn:
            self.get_logger().info(f"{self.role} camera: {self.torn} torn frames dropped so far")

    def destroy_node(self) -> bool:
        self.feed.close()                          # waits for its thread: still reading at the end, it aborts the process
        return super().destroy_node()


def main() -> None:
    rclpy.init()
    node = UsbCameraNode()
    try:
        spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
