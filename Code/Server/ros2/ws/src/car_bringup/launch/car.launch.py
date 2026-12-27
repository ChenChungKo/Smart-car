"""The whole car in ROS 2.

  ros2 launch car_bringup car.launch.py                    sensors only; wheels and gimbal do not move
  ros2 launch car_bringup car.launch.py armed:=true        the wheels follow /cmd_vel, the gimbal /gimbal/*
  ros2 launch car_bringup car.launch.py cameras:=gimbal,left rviz:=false

Arguments:
  armed    false | true   wheels and gimbal (false: they only report what they would do)
  cameras  none | gimbal | left | right, comma separated (default gimbal). Never all three USB cameras at once.
           gimbal,right: the car is also located with the right camera (a wall's tag beside it, without turning the
           gimbal). The left one only gives pictures: some came torn (11/23), the cause is still looked for.
  sides    false | true | choose   five cameras to locate the car, never more than two of the USB ones at once
           (side_cameras_node.py). true: the right and the left one in turns, a picture of each whenever the car has
           stopped. choose: camera_schedule.py decides whether one of them is needed and which, and where /lap turns the
           gimbal to look
  csi      none | front | rear, comma separated (default front,rear): the CSI cameras, through tools/csi_bridge.py on
           the Pi (ros2/run.sh starts it). The car's tools use the gimbal camera with both CSI cameras, never the side
           USB cameras with them.
  rviz     true | false | drive   open rviz2 on the desktop (fixed frame map: the arena). drive: rviz/car_drive.rviz,
           10 frames a second instead of 15, for while the car drives (rviz2 takes CPU the moves need). The gimbal
           camera's picture and the IMU box are off in both (tick them under Displays when wanted). rviz2 can also be
           opened and closed on its own while the car runs:
             ./run.sh rviz2 -d /ws/install/car_bringup/share/car_bringup/rviz/car.rviz
  localize true | false   tag_localizer: the car's place in the arena from the tags the gimbal, CSI and right cameras see
  ekf      true | false   the Kalman filter (robot_localization, car_bringup/ekf_params.py) weighs odometry, the gyro
           and the tag poses into map -> odom; false: tag_localizer moves map -> odom to each good tag pose itself
  map      latest | <path to map.yaml> | ""   the map arena_map shows (latest: the newest explore_map map; "": walls)
  lidar    none | scan | slam | both   the lidar (LSLIDAR N10 on lidar_port) -> /scan, echoes off the car cut out.
           slam: slam_toolbox maps from the scan and the car's odometry (map -> odom is slam_toolbox's), so the tags
           (localize) and arena_map are left out: the map frame is where the car stood at the start. slam starts
           a few seconds after the lidar (its first turns after a start are wrong).
           both: the tags keep the car's place and the arena's /map, and slam_toolbox makes its own map beside them
           from the same drive: /lidar_map and /pose, in a frame of its own (lidar_map) that is not in the TF tree.
  lidar_driver official | own   official: Leishen's driver (patched, restarted if the port is lost) + laser_filters'
               box filter (car_bringup/lidar_launch.py); own: car_bringup/lidar_node
  lidar_port   default the supplied USB board's /dev/serial/by-id name (a replugged board can come back as ttyACM1;
               the IMU is ttyUSB0)
  lidar_pose   "x,y,z,yaw_deg" of the lidar's centre and its triangle on base_link (m; x forward, y left, z up
               from the floor under the car's centre; yaw 0 = triangle forward). Measure it; default "0,0,0.15,0".
  lidar_range_min   drop echoes nearer than this (m, default 0.03). Echoes inside the car's outline (car_nav.json
               body_m + 1.5 cm, placed by lidar_pose) are dropped anyway, so a mount that sees part of the car is fine
  gui      true | false   gui_bridge: what the car's desktop window (車上 IMU) shows while ROS runs: the gauges, the
           cameras, the motors, the arena's map and the lidar's. Costs next to nothing while that window is closed.
  tilt     true | false   the car's roll and pitch from the IMU turn base_link on base_footprint (the car tips in rviz2,
           the cameras point as they really do); false: base_link is fixed flat on base_footprint
While this runs, the car is ROS 2's: the car's own tools (mapping, ramp laps) are refused (wheel_guard.py), and run.sh does
not start this launch while one of them runs. The car IMU window leaves ROS the hardware by itself.
"""
import math

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, Shutdown, TimerAction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
from launch.substitutions import PathJoinSubstitution

from car_bringup.ekf_params import ekf_parameters
from car_bringup.slam_params import BESIDE_MAP, BESIDE_TAGS, slam_nodes
from car_bringup.urdf import build
from car_bringup.car_server import car_nav
from car_bringup.lidar_launch import PORT as LIDAR_PORT, SLAM_DELAY, lidar_nodes


SECOND_USB_S = 5.0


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


def _names(context, argument):
    return [r.strip() for r in LaunchConfiguration(argument).perform(context).split(",") if r.strip() and r.strip() != "none"]


def _sides(context):
    sides = LaunchConfiguration("sides").perform(context)
    if sides not in ("false", "true", "choose"):
        raise RuntimeError(f"sides:={sides}: use false, true or choose")
    return sides


def _tag_cameras(context):
    """The cameras the car is located with, in this launch (none: it is not)."""
    if LaunchConfiguration("lidar").perform(context) == "slam" or LaunchConfiguration("localize").perform(context) != "true":
        return []
    on = [r for r in ("gimbal", "front", "rear", "right") if r in _names(context, "cameras") + _names(context, "csi")]
    return on + (["right", "left"] if _sides(context) != "false" else [])


def _cameras(context):
    roles, csi = _names(context, "cameras"), _names(context, "csi")
    if len(roles) > 2:
        raise RuntimeError("at most two USB cameras at once (the gimbal camera plus one): the USB bus drops")
    sides, tags = _sides(context), _tag_cameras(context)
    if sides != "false" and set(roles) - {"gimbal"}:
        raise RuntimeError(f"sides:={sides} switches the left and right cameras itself: leave them out of cameras:=")
    # a side camera: fewer pictures (its tags are looked at 2 a second), and after the others: four cameras started at
    # once pulled the battery's 5 V down (11/23)
    usb = [Node(package="car_bringup", executable="usb_camera_node", name=f"{role}_camera",
                parameters=[{"role": role, "fps": 10.0 if role == "gimbal" else 5.0}], output="screen") for role in roles]
    nodes = usb[:1] + [TimerAction(period=SECOND_USB_S, actions=[node]) for node in usb[1:]]
    if sides != "false" and tags:                    # not located by the tags: nobody wants their pictures
        running = [r for r in tags if r not in ("right", "left")]
        nodes.append(TimerAction(period=SECOND_USB_S, actions=[
            Node(package="car_bringup", executable="side_cameras", output="screen", parameters=[
                {"choose": sides == "choose", "running": running or [""]}])]))        # (launch cannot pass an empty list)
    nodes += [Node(package="car_bringup", executable="csi_camera_node", name=f"{role}_camera",
                   parameters=[{"role": role}], output="screen") for role in csi]
    if LaunchConfiguration("lidar").perform(context) == "slam":
        print("lidar:=slam: tag localization left out (slam_toolbox owns map -> odom)")
    if tags:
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
    if mode not in ("scan", "slam", "both"):
        raise RuntimeError(f"lidar:={mode}: use none, scan, slam or both")
    x, y, z, yaw = (float(v) for v in LaunchConfiguration("lidar_pose").perform(context).split(","))
    # the car's own outline: echoes inside it are the car, not the world
    nodes = lidar_nodes(LaunchConfiguration("lidar_driver").perform(context),
                        LaunchConfiguration("lidar_port").perform(context),
                        range_min=float(LaunchConfiguration("lidar_range_min").perform(context)),
                        body=tuple(car_nav()["body_m"][:2]), mount=(x, y, yaw))
    nodes += [Node(package="tf2_ros", executable="static_transform_publisher", name="laser_mount", output="log",
                  arguments=["--x", str(x), "--y", str(y), "--z", str(z), "--yaw", str(math.radians(yaw)),
                             "--frame-id", "base_link", "--child-frame-id", "laser"])]
    if mode in ("slam", "both"):
        nodes.append(TimerAction(period=SLAM_DELAY, actions=slam_nodes("base_footprint", odometry=True,
                                                                       extra=BESIDE_TAGS if mode == "both" else None)))
    return nodes


def _gui(context):
    if LaunchConfiguration("gui").perform(context) != "true":
        return []
    mode = LaunchConfiguration("lidar").perform(context)
    mode = "none" if mode in ("false", "") else mode
    return [Node(package="car_bringup", executable="gui_bridge", output="screen", parameters=[{
        "armed": LaunchConfiguration("armed").perform(context) == "true", "lidar": mode,
        "arena_map": "" if mode == "slam" else "/map", "lidar_map": {"slam": "/map", "both": BESIDE_MAP}.get(mode, ""),
        "tags": bool(_tag_cameras(context)) and LaunchConfiguration("ekf").perform(context) == "true",
        "gimbal": "gimbal" in _names(context, "cameras"), "front": "front" in _names(context, "csi")}])]


def generate_launch_description() -> LaunchDescription:
    armed = LaunchConfiguration("armed")
    return LaunchDescription([
        # every argument before the first function that asks for one: they run in this order
        DeclareLaunchArgument("armed", default_value="false"),
        DeclareLaunchArgument("cameras", default_value="gimbal"),
        DeclareLaunchArgument("csi", default_value="front,rear"),
        DeclareLaunchArgument("sides", default_value="false"),
        DeclareLaunchArgument("rviz", default_value="true"),
        DeclareLaunchArgument("localize", default_value="true"),
        DeclareLaunchArgument("ekf", default_value="true"),
        DeclareLaunchArgument("map", default_value="latest"),
        DeclareLaunchArgument("tilt", default_value="true"),
        DeclareLaunchArgument("gui", default_value="true"),
        DeclareLaunchArgument("lidar", default_value="none"),
        DeclareLaunchArgument("lidar_driver", default_value="official"),
        DeclareLaunchArgument("lidar_port", default_value=LIDAR_PORT),
        DeclareLaunchArgument("lidar_pose", default_value="0,0,0.15,0"),
        DeclareLaunchArgument("lidar_range_min", default_value="0.03"),
        OpaqueFunction(function=_model),
        Node(package="car_bringup", executable="battery_node", output="screen"),
        Node(package="car_bringup", executable="ultrasonic_node", output="screen"),
        Node(package="car_bringup", executable="gimbal_node", parameters=[{"armed": armed}], output="screen"),
        Node(package="car_bringup", executable="base_node", parameters=[{"armed": armed}], output="screen",
             on_exit=Shutdown(reason="base_node has ended")),        # no wheels, or they are another program's: no car
        Node(package="car_bringup", executable="odom_node", output="screen"),
        Node(package="car_bringup", executable="motion_node", output="screen"),
        OpaqueFunction(function=lambda context: [Node(package="car_bringup", executable="lap_node", output="screen",
                                                      parameters=[{"choose_cameras": _sides(context) == "choose"}])]),
        OpaqueFunction(function=_cameras),
        OpaqueFunction(function=_lidar),
        OpaqueFunction(function=_arena_map),
        OpaqueFunction(function=_gui),
        OpaqueFunction(function=_rviz),
    ])
