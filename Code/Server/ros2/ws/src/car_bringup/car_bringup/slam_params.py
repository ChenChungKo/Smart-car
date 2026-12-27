"""slam_toolbox (online async) settings for the 1.4 m arena, shared by lidar.launch.py and car.launch.py."""
import os

from ament_index_python.packages import get_package_share_directory


# Beside the tags (car.launch.py lidar:=both): its own map frame on a topic of its own, and no TF. map -> odom stays the
# Kalman filter's (a frame has one parent); where slam_toolbox puts the car is only on /pose.
BESIDE_MAP = "/lidar_map"
BESIDE_TAGS = {"map_frame": "lidar_map", "map_name": BESIDE_MAP, "transform_publish_period": 0.0}


def slam_parameters(base_frame: str, odometry: bool) -> list:
    """The package's online-async defaults, then ours. odometry=False: odom -> base is fixed (the lidar carried by
    hand), so every scan is matched (no travel threshold); True: the car's odometry moves it between scans."""
    defaults = os.path.join(get_package_share_directory("slam_toolbox"), "config", "mapper_params_online_async.yaml")
    ours = {
        "base_frame": base_frame,
        "odom_frame": "odom",
        "map_frame": "map",
        "resolution": 0.02,                 # the arena is 1.4 m: 2 cm cells
        "max_laser_range": 8.0,
        "map_update_interval": 1.0,
        "enable_interactive_mode": False,
    }
    if odometry:
        ours.update({"minimum_time_interval": 0.2, "minimum_travel_distance": 0.05, "minimum_travel_heading": 0.1,
                     # Trust the odometry (gyro heading) more: with the package defaults (search +-25 cm / +-20 deg,
                     # weak pull to the odometry) a replay of ws/log/room_drive1 (2026-12-15, 15.7 m driven) jumped
                     # 113 cm / 30 deg within 1 s while driving straight and was lost for 27 s; with these the largest
                     # 1-s change was 15 cm / 4 deg and the correction grew smoothly with the distance.
                     "correlation_search_space_dimension": 0.3,
                     "coarse_search_angle_offset": 0.175,          # +-10 deg
                     "distance_variance_penalty": 0.3,             # smaller = stronger pull to the odometry
                     "angle_variance_penalty": 0.3,
                     "link_match_minimum_response_fine": 0.2,
                     "loop_match_minimum_response_fine": 0.55,
                     "loop_match_minimum_response_coarse": 0.45})
    else:
        ours.update({"minimum_time_interval": 0.3, "minimum_travel_distance": 0.0, "minimum_travel_heading": 0.0})
    return [defaults, ours]


def slam_nodes(base_frame: str, odometry: bool, extra: dict | None = None) -> list:
    """slam_toolbox's async node and the two steps that start it: in Jazzy it is a lifecycle node and does
    nothing (takes no scans, no /map) until it is configured and activated, as its own online_async_launch.py does."""
    from launch.actions import EmitEvent, RegisterEventHandler
    from launch.events import matches_action
    from launch_ros.actions import LifecycleNode
    from launch_ros.event_handlers import OnStateTransition
    from launch_ros.events.lifecycle import ChangeState
    from lifecycle_msgs.msg import Transition

    node = LifecycleNode(package="slam_toolbox", executable="async_slam_toolbox_node", name="slam_toolbox",
                         namespace="", output="screen",
                         parameters=slam_parameters(base_frame, odometry)
                         + [{"use_lifecycle_manager": False, "use_sim_time": False, **(extra or {})}])
    configure = EmitEvent(event=ChangeState(lifecycle_node_matcher=matches_action(node),
                                            transition_id=Transition.TRANSITION_CONFIGURE))
    activate = RegisterEventHandler(OnStateTransition(
        target_lifecycle_node=node, start_state="configuring", goal_state="inactive",
        entities=[EmitEvent(event=ChangeState(lifecycle_node_matcher=matches_action(node),
                                              transition_id=Transition.TRANSITION_ACTIVATE))]))
    return [node, configure, activate]
