"""The whole car in ROS 2.

  ros2 launch car_bringup car.launch.py                    sensors only; wheels and gimbal do not move
  ros2 launch car_bringup car.launch.py armed:=true        the wheels follow /cmd_vel, the gimbal /gimbal/*
  ros2 launch car_bringup car.launch.py cameras:=gimbal,left rviz:=false

Arguments:
  armed    false | true   wheels and gimbal (false: they only report what they would do)
  cameras  none | gimbal | left | right, comma separated (default gimbal). Never all three USB cameras at once.
  csi      none | front | rear, comma separated (default front,rear): the CSI cameras, through tools/csi_bridge.py on
           the Pi (ros2/run.sh starts it). The car's tools use the gimbal camera with both CSI cameras, never the side
           USB cameras with them.
  rviz     true | false | drive   open rviz2 on the desktop (fixed frame map: the arena). drive: rviz/car_drive.rviz,
           10 frames a second instead of 15, for while the car drives (rviz2 takes CPU the moves need). The gimbal
           camera's picture and the IMU box are off in both (tick them under Displays when wanted). rviz2 can also be
           opened and closed on its own while the car runs:
             ./run.sh rviz2 -d /ws/install/car_bringup/share/car_bringup/rviz/car.rviz
  localize true | false   tag_localizer: the car's place in the arena from the tags the gimbal and CSI cameras see
  ekf      true | false   the Kalman filter (robot_localization, car_bringup/ekf_params.py) weighs odometry, the gyro
           and the tag poses into map -> odom; false: tag_localizer moves map -> odom to each good tag pose itself
  map      latest | <path to map.yaml> | ""   the map arena_map shows (latest: the newest explore_map map; "": walls)
  lidar    none | scan | slam   the lidar (LSLIDAR N10 on lidar_port) -> /scan, echoes off the car cut out.
           slam: slam_toolbox maps from the scan and the car's odometry (map -> odom is slam_toolbox's), so the tags
           (localize) and arena_map are left out: the map frame is where the car stood at the start. slam starts
           a few seconds after the lidar (its first turns after a start are wrong).
  lidar_driver official | own   official: Leishen's driver (patched, restarted if the port is lost) + laser_filters'
               box filter (car_bringup/lidar_launch.py); own: car_bringup/lidar_node
  lidar_port   default the supplied USB board's /dev/serial/by-id name (a replugged board can come back as ttyACM1;
               the IMU is ttyUSB0)
  lidar_pose   "x,y,z,yaw_deg" of the lidar's centre and its triangle on base_link (m; x forward, y left, z up
               from the floor under the car's centre; yaw 0 = triangle forward). Measure it; default "0,0,0.15,0".
  lidar_range_min   drop echoes nearer than this (m, default 0.03). Echoes inside the car's outline (car_nav.json
               body_m + 1.5 cm, placed by lidar_pose) are dropped anyway, so a mount that sees part of the car is fine
  tilt     true | false   the car's roll and pitch from the IMU turn base_link on base_footprint (the car tips in rviz2,
           the cameras point as they really do); false: base_link is fixed flat on base_footprint
While this runs, the car's own tools (mapping, ramp laps, the car IMU window in direct mode) must not open the same
hardware.
"""
import math

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, TimerAction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
from launch.substitutions import PathJoinSubstitution

from car_bringup.ekf_params import ekf_parameters
from car_bringup.slam_params import slam_nodes
from car_bringup.urdf import build
from car_bringup.car_server import car_nav
from car_bringup.lidar_launch import PORT as LIDAR_PORT, SLAM_DELAY, lidar_nodes


def _rviz(context):
    choice = LaunchConfiguration("rviz").perform(context)
    if choice in ("false", "none", ""):
        return []
    name = "car_drive.rviz" if choice == "drive" else "car.rviz"
    return [Node(package="rviz2", executable="rviz2", output="log",
                 arguments=["-d", PathJoinSubstitution([FindPackageShare("car_bringup"), "rviz", name])])]


def _model(context):
    tilt = LaunchConfiguration("tilt").perform(context) == "true"
    return [Node(package="robot_state_publisher", executable="robot_state_publisher",
                 parameters=[{"robot_description": build(tilt)}], output="screen"),
            Node(package="car_bringup", executable="imu_node", parameters=[{"tilt_tf": tilt}], output="screen")]


def _cameras(context):
    roles = [r.strip() for r in LaunchConfiguration("cameras").perform(context).split(",")
             if r.strip() and r.strip() != "none"]
    if len(roles) > 2:
        raise RuntimeError("at most two USB cameras at once (the gimbal camera plus one): the USB bus drops")
    csi = [r.strip() for r in LaunchConfiguration("csi").perform(context).split(",")
           if r.strip() and r.strip() != "none"]
    nodes = [Node(package="car_bringup", executable="usb_camera_node", name=f"{role}_camera",
                  parameters=[{"role": role}], output="screen") for role in roles]
    nodes += [Node(package="car_bringup", executable="csi_camera_node", name=f"{role}_camera",
                   parameters=[{"role": role}], output="screen") for role in csi]
    tags = [r for r in ("gimbal", "front", "rear") if r in roles + csi]
    slam = LaunchConfiguration("lidar").perform(context) == "slam"
    if tags and slam and LaunchConfiguration("localize").perform(context) == "true":
        print("lidar:=slam: tag localization left out (slam_toolbox owns map -> odom)")
    if tags and not slam and LaunchConfiguration("localize").perform(context) == "true":
        ekf = LaunchConfiguration("ekf").perform(context) == "true"
        nodes.append(Node(package="car_bringup", executable="tag_localizer", output="screen",
                          parameters=[{"cameras": tags, "publish_tf": not ekf}]))
        if ekf:
            nodes.append(Node(package="robot_localization", executable="ekf_node", name="ekf_filter_node",
                              output="screen", parameters=[ekf_parameters(tags)]))
    return nodes


def _arena_map(context):
    if LaunchConfiguration("lidar").perform(context) == "slam":
        return []                    # slam_toolbox publishes /map, in its own map frame
    return [Node(package="car_bringup", executable="arena_map",
                 parameters=[{"map_yaml": LaunchConfiguration("map").perform(context)}], output="screen")]


def _lidar(context):
    mode = LaunchConfiguration("lidar").perform(context)
    if mode in ("none", "false", ""):
        return []
    if mode not in ("scan", "slam"):
        raise RuntimeError(f"lidar:={mode}: use none, scan or slam")
    x, y, z, yaw = (float(v) for v in LaunchConfiguration("lidar_pose").perform(context).split(","))
    # the car's own outline: echoes inside it are the car, not the world
    nodes = lidar_nodes(LaunchConfiguration("lidar_driver").perform(context),
                        LaunchConfiguration("lidar_port").perform(context),
                        range_min=float(LaunchConfiguration("lidar_range_min").perform(context)),
                        body=tuple(car_nav()["body_m"][:2]), mount=(x, y, yaw))
    nodes += [Node(package="tf2_ros", executable="static_transform_publisher", name="laser_mount", output="log",
                  arguments=["--x", str(x), "--y", str(y), "--z", str(z), "--yaw", str(math.radians(yaw)),
                             "--frame-id", "base_link", "--child-frame-id", "laser"])]
    if mode == "slam":
        nodes.append(TimerAction(period=SLAM_DELAY, actions=slam_nodes("base_footprint", odometry=True)))
    return nodes


def generate_launch_description() -> LaunchDescription:
    armed = LaunchConfiguration("armed")
    return LaunchDescription([
        # every argument before the first function that asks for one: they run in this order
        DeclareLaunchArgument("armed", default_value="false"),
        DeclareLaunchArgument("cameras", default_value="gimbal"),
        DeclareLaunchArgument("csi", default_value="front,rear"),
        DeclareLaunchArgument("rviz", default_value="true"),
        DeclareLaunchArgument("localize", default_value="true"),
        DeclareLaunchArgument("ekf", default_value="true"),
        DeclareLaunchArgument("map", default_value="latest"),
        DeclareLaunchArgument("tilt", default_value="true"),
        DeclareLaunchArgument("lidar", default_value="none"),
        DeclareLaunchArgument("lidar_driver", default_value="official"),
        DeclareLaunchArgument("lidar_port", default_value=LIDAR_PORT),
        DeclareLaunchArgument("lidar_pose", default_value="0,0,0.15,0"),
        DeclareLaunchArgument("lidar_range_min", default_value="0.03"),
        OpaqueFunction(function=_model),
        Node(package="car_bringup", executable="battery_node", output="screen"),
        Node(package="car_bringup", executable="ultrasonic_node", output="screen"),
        Node(package="car_bringup", executable="gimbal_node", parameters=[{"armed": armed}], output="screen"),
        Node(package="car_bringup", executable="base_node", parameters=[{"armed": armed}], output="screen"),
        Node(package="car_bringup", executable="odom_node", output="screen"),
        Node(package="car_bringup", executable="motion_node", output="screen"),
        Node(package="car_bringup", executable="lap_node", output="screen"),
        OpaqueFunction(function=_cameras),
        OpaqueFunction(function=_lidar),
        OpaqueFunction(function=_arena_map),
        OpaqueFunction(function=_rviz),
    ])
