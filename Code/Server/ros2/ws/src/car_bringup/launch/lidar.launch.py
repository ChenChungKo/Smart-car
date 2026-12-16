"""The lidar alone, off the car: see its scan, or make a map by carrying it.

    ros2/run.sh ros2 launch car_bringup lidar.launch.py                  scan in rviz (frame laser)
    ros2/run.sh ros2 launch car_bringup lidar.launch.py slam:=true       slam_toolbox map from the scan alone

  port   the lidar's serial port (default the supplied USB board's /dev/serial/by-id name); the IMU is ttyUSB0,
         never give that
  driver official | own   Leishen's driver (patched, restarted if the port is lost) or car_bringup/lidar_node
  slam   false | true   slam_toolbox (online async). There is no odometry here: odom -> laser is fixed and the
                        scan matcher alone follows the motion, so carry it level and slowly (turns under ~45 deg/s)
  rviz   true | false
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, TimerAction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from car_bringup.lidar_launch import PORT, SLAM_DELAY, lidar_nodes
from car_bringup.slam_params import slam_nodes
from ament_index_python.packages import get_package_share_directory
import os


def _nodes(context):
    slam = LaunchConfiguration("slam").perform(context) == "true"
    rviz = LaunchConfiguration("rviz").perform(context) == "true"
    nodes = lidar_nodes(LaunchConfiguration("driver").perform(context), LaunchConfiguration("port").perform(context))
    if slam:
        nodes += [
            Node(package="tf2_ros", executable="static_transform_publisher", output="log",
                 arguments=["--frame-id", "odom", "--child-frame-id", "laser"]),
            TimerAction(period=SLAM_DELAY, actions=slam_nodes("laser", odometry=False)),
        ]
    if rviz:
        cfg = os.path.join(get_package_share_directory("car_bringup"), "rviz", "lidar.rviz")
        nodes.append(Node(package="rviz2", executable="rviz2", output="log",
                          arguments=["-d", cfg, "-f", "map" if slam else "laser"]))
    return nodes


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("port", default_value=PORT),
        DeclareLaunchArgument("driver", default_value="official"),
        DeclareLaunchArgument("slam", default_value="false"),
        DeclareLaunchArgument("rviz", default_value="true"),
        OpaqueFunction(function=_nodes),
    ])
