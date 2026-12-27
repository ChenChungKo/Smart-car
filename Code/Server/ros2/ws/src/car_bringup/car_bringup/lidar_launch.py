"""Launch pieces for the LSLIDAR N10 -> /scan (frame laser), shared by car.launch.py and lidar.launch.py.

driver "official": Leishen's ROS 2 driver (ws/src/lslidar_ros2, patched by ros2/patches/lslidar_driver_port_lost.patch
so that it exits when the port is lost instead of spinning at 100 % CPU) under respawn, so an unplugged / replugged
lidar or a USB reset comes back by itself; the port should be the /dev/serial/by-id name, since a replugged board
can come back as ttyACM1. The lidar stops only when told (motor_control 0); it is told 1 once at the start, in case
it was left stopped, and lidar_off stops it when the launch ends (the driver itself leaves it spinning). Its first few turns after a (re)start are wrong (made-up packets, spin-up), so slam starts later
(SLAM_DELAY in the launch files). With a body box, laser_filters' LaserScanBoxFilter drops the echoes off the car
(box on base_link: the car's outline + margin) between the driver's /lidar/scan_raw and /scan.

driver "own": car_bringup/lidar_node (the earlier own reader; reconnects, stops the motor on exit, drops spin-up turns,
the body filter built in).
"""
from __future__ import annotations

from launch.actions import ExecuteProcess, TimerAction
from launch_ros.actions import Node

PORT = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5CF0021745-if00"
SLAM_DELAY = 4.0          # s after the driver starts: the lidar is spinning steadily by then


def lidar_nodes(driver: str, port: str, range_min: float = 0.03, body: tuple | None = None,
                mount: tuple = (0.0, 0.0, 0.0), margin: float = 0.015) -> list:
    """Nodes that publish /scan in frame laser. body = (length, width) of the car on base_link (None: no body filter);
    mount = (x, y, yaw_deg) of the lidar on base_link (only the own driver needs it; the box filter uses TF)."""
    if driver == "own":
        params = {"port": port, "range_min": range_min}
        if body:
            params.update({"mount_x": mount[0], "mount_y": mount[1], "mount_yaw_deg": mount[2],
                           "body_length": float(body[0]), "body_width": float(body[1]), "body_margin": margin})
        return [Node(package="car_bringup", executable="lidar_node", output="screen", parameters=[params])]
    if driver != "official":
        raise RuntimeError(f"lidar_driver:={driver}: use official or own")
    nodes = [
        Node(package="lslidar_driver", executable="lslidar_driver_node", name="lslidar_driver_node",
             namespace="lidar", output="screen", respawn=True, respawn_delay=2.0,
             parameters=[{"lidar_type": "X10", "lidar_model": "N10", "serial_port": port, "frame_id": "laser",
                          "publish_scan": True, "laserscan_topic": "scan_raw" if body else "/scan",
                          "pointcloud_topic": "point_cloud", "min_range": range_min, "max_range": 12.0,
                          "use_time_service": False, "use_first_point_time": False, "use_high_precision": False,
                          "publish_multiecholaserscan": False, "enable_noise_filter": False,
                          "angle_disable_min": 0, "angle_disable_max": 0}]),
        # in case the motor was left stopped (motor_control 0 or the own lidar_node's exit); a power-up spins anyway
        TimerAction(period=2.0, actions=[ExecuteProcess(
            cmd=["ros2", "topic", "pub", "--once", "/lidar/motor_control", "std_msgs/msg/Int8", "{data: 1}"],
            output="log")]),
        Node(package="car_bringup", executable="lidar_off", name="lidar_off", output="screen", arguments=[port]),
    ]
    if body:
        hx, hy = float(body[0]) / 2 + margin, float(body[1]) / 2 + margin
        nodes.append(Node(package="laser_filters", executable="scan_to_scan_filter_chain", name="lidar_body_filter",
                          output="screen", remappings=[("scan", "/lidar/scan_raw"), ("scan_filtered", "/scan")],
                          parameters=[{"filter1.name": "car_body", "filter1.type": "laser_filters/LaserScanBoxFilter",
                                       "filter1.params.box_frame": "base_link",
                                       "filter1.params.min_x": -hx, "filter1.params.max_x": hx,
                                       "filter1.params.min_y": -hy, "filter1.params.max_y": hy,
                                       "filter1.params.min_z": -1.0, "filter1.params.max_z": 1.0,
                                       "filter1.params.invert": False}]))
    return nodes
