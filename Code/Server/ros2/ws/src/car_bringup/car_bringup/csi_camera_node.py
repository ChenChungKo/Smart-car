"""One CSI camera (role: front or rear) -> /camera/<role>/image_raw (sensor_msgs/Image, bgr8, 1280 x 960) and
/camera/<role>/camera_info (fisheye "equidistant", calibration_patterns/captures/<role>, scaled from 640 x 480).

The container cannot open the CSI cameras (they need Raspberry Pi's libcamera): tools/csi_bridge.py on the Pi grabs
them as the car's tools do and leaves the latest frame in /dev/shm (csi_shm.py); this node reads it. ros2/run.sh starts
the bridge with the car's launch. Published 4 times a second (`fps`), as ros2/run.sh's bridge takes them (--pace-fps 4; the camera itself runs ~17). The stamp is the capture time (time.monotonic() on the Pi, the same clock here).
"""
from __future__ import annotations

import time

import rclpy
from cv_bridge import CvBridge
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image

from car_bringup.car_server import CAR_DIR  # noqa: F401  (puts Code/Server on the path)
from car_bringup.spin import spin
from car_bringup.usb_camera_node import fisheye_info, load_fisheye
from csi_shm import ShmFrameReader          # Code/Server/csi_shm.py


class CsiCameraNode(Node):
    def __init__(self) -> None:
        super().__init__("csi_camera_node")
        self.role = self.declare_parameter("role", "front").value
        if self.role not in ("front", "rear"):
            raise ValueError(f"role must be front or rear, not {self.role!r}")
        fps = float(self.declare_parameter("fps", 4.0).value)    # 3.7 MB a picture: the bridge takes 4 a second (12/14: the CPU was full)
        self.reader = ShmFrameReader(self.role)
        self.bridge = CvBridge()
        self.frame_id = f"{self.role}_camera_optical"
        self.pub = self.create_publisher(Image, f"camera/{self.role}/image_raw", 2)
        self.pub_info = self.create_publisher(CameraInfo, f"camera/{self.role}/camera_info", 2)
        try:
            self.K, self.D = load_fisheye(self.role)
        except OSError as exc:
            self.get_logger().warn(f"no calibration for {self.role} ({exc}): no camera_info")
            self.K = None
        self.sent = 0
        self.create_timer(1.0 / fps, self._tick)
        self.create_timer(10.0, self._report)
        self.get_logger().info(f"{self.role} CSI camera from {self.reader.path} -> /camera/{self.role}/image_raw")

    def _tick(self) -> None:
        frame, stamp = self.reader.latest()
        if frame is None:
            return
        msg = self.bridge.cv2_to_imgmsg(frame, encoding="bgr8")
        age = max(time.monotonic() - stamp, 0.0)
        msg.header.stamp = (self.get_clock().now() - Duration(seconds=age)).to_msg()
        msg.header.frame_id = self.frame_id
        self.pub.publish(msg)
        if self.K is not None:
            self.pub_info.publish(fisheye_info(self.K, self.D, msg.header, frame.shape[1], frame.shape[0]))
        self.sent += 1

    def _report(self) -> None:
        age = self.reader.age()
        if age is None or age > 2.0:
            self.get_logger().warn(f"no {self.role} CSI frames" + (f" for {age:.0f} s" if age is not None else "")
                                   + ": is tools/csi_bridge.py running on the Pi? (ros2/run.sh starts it)")
        self.sent = 0

    def destroy_node(self) -> bool:
        self.reader.close()
        return super().destroy_node()


def main() -> None:
    rclpy.init()
    node = CsiCameraNode()
    try:
        spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
