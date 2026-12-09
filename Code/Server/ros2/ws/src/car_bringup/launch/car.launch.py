"""The whole car in ROS 2.

  ros2 launch car_bringup car.launch.py                    sensors only; wheels and gimbal do not move
  ros2 launch car_bringup car.launch.py armed:=true        the wheels follow /cmd_vel, the gimbal /gimbal/*
  ros2 launch car_bringup car.launch.py cameras:=gimbal,left rviz:=false

Arguments:
  armed    false | true   wheels and gimbal (false: they only report what they would do)
  cameras  none | gimbal | left | right, comma separated (default gimbal). Never all three USB cameras at once.
  rviz     true | false   open rviz2 on the desktop
While this runs, the car's own tools (mapping, ramp laps, the car IMU window in direct mode) must not open the same
hardware.
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
from launch.substitutions import PathJoinSubstitution

from car_bringup.urdf import build


def _cameras(context):
    roles = [r.strip() for r in LaunchConfiguration("cameras").perform(context).split(",")
             if r.strip() and r.strip() != "none"]
    if len(roles) > 2:
        raise RuntimeError("at most two USB cameras at once (the gimbal camera plus one): the USB bus drops")
    return [Node(package="car_bringup", executable="usb_camera_node", name=f"{role}_camera",
                 parameters=[{"role": role}], output="screen") for role in roles]


def generate_launch_description() -> LaunchDescription:
    armed = LaunchConfiguration("armed")
    return LaunchDescription([
        DeclareLaunchArgument("armed", default_value="false"),
        DeclareLaunchArgument("cameras", default_value="gimbal"),
        DeclareLaunchArgument("rviz", default_value="true"),
        Node(package="robot_state_publisher", executable="robot_state_publisher",
             parameters=[{"robot_description": build()}], output="screen"),
        Node(package="car_bringup", executable="imu_node", output="screen"),
        Node(package="car_bringup", executable="battery_node", output="screen"),
        Node(package="car_bringup", executable="ultrasonic_node", output="screen"),
        Node(package="car_bringup", executable="gimbal_node", parameters=[{"armed": armed}], output="screen"),
        Node(package="car_bringup", executable="base_node", parameters=[{"armed": armed}], output="screen"),
        Node(package="car_bringup", executable="odom_node", output="screen"),
        OpaqueFunction(function=_cameras),
        Node(package="rviz2", executable="rviz2", output="log",
             arguments=["-d", PathJoinSubstitution([FindPackageShare("car_bringup"), "rviz", "car.rviz"])],
             condition=IfCondition(LaunchConfiguration("rviz"))),
    ])
