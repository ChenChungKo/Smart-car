"""Nav2 on the car: Smac 2D plans on the arena map, MPPI (omni) follows, a simple behaviour tree (no recoveries).

Started next to car.launch.py (which gives the map, TF map -> odom -> base_footprint, /odometry/filtered and base_node
taking /cmd_vel; nothing moves unless that one was started armed:=true):

    ./run.sh ros2 launch car_bringup nav.launch.py
    ./run.sh ros2 action send_goal /navigate_to_pose nav2_msgs/action/NavigateToPose \
        "{pose: {header: {frame_id: map}, pose: {position: {x: 0.6, y: 0.5}, orientation: {w: 1.0}}}}" --feedback

Not with /lap or /turn /drive at the same time: they drive /cmd_vel too.
"""
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    share = Path(get_package_share_directory("car_bringup"))
    params = LaunchConfiguration("params")
    bt = str(share / "config" / "nav_simple.xml")
    nodes = ["controller_server", "planner_server", "bt_navigator"]
    return LaunchDescription([
        DeclareLaunchArgument("params", default_value=str(share / "config" / "nav2_params.yaml")),
        Node(package="nav2_controller", executable="controller_server", output="screen", parameters=[params]),
        Node(package="nav2_planner", executable="planner_server", name="planner_server", output="screen",
             parameters=[params]),
        Node(package="nav2_bt_navigator", executable="bt_navigator", name="bt_navigator", output="screen",
             parameters=[params, {"default_nav_to_pose_bt_xml": bt}]),
        Node(package="nav2_lifecycle_manager", executable="lifecycle_manager", name="lifecycle_manager_navigation",
             output="screen", parameters=[{"autostart": True, "node_names": nodes, "bond_timeout": 10.0}]),
    ])
