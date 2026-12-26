"""Parameters of the Kalman filter (robot_localization ekf_node) that puts the car in the arena: map -> odom.

One filter in the map frame (REP 105: odom_node keeps odom -> base_footprint, smooth and drifting; this filter
publishes map -> odom so that map -> base_footprint is its estimate). State x, y, yaw and their rates (two_d_mode).

Inputs, each with the covariance its node gives:
  odom0  /odom twist vx, vy        the velocity odom_node drove (commanded x the battery's speed scale, start loss off):
                                   1 mm/s standing, 5 mm/s + 5 % driving
  imu0   /imu/data vyaw            the z gyro (bias removed, gyro_z_scale), 0.18 deg/s
  poseN  /tag_pose/<camera>        x, y, yaw from the wall tags, one input per camera (gimbal, front, rear, right, left), stamped
                                   with the picture's time: smooth_lagged_data replays the filter from there, so a
                                   picture that took 0.3 s to work out still lands where the car was
  poseN  /echo_pose                x and y from the walls' ultrasonic echoes (lap_node, standing); 1 sigma of an axis no wall gave is huge
A tag pose more than `REJECT_SIGMA` sigmas (Mahalanobis, the filter's and the pose's covariance together) from the
estimate is not used: a wrong tag fit does not pull the car away. If the car really is elsewhere (carried by hand, or
the filter lost), tag_localizer sees several such poses agree with each other and resets the filter on /set_pose.

Process noise (per second): the car's position only changes through its velocity, which odom and the gyro measure, so
x, y and yaw get little (1 cm, 1 deg per sqrt s: wheel slip); the velocities get much (the car starts and stops in a
fraction of a second).
"""
from __future__ import annotations

REJECT_SIGMA = 5.0

# State order (robot_localization): x y z roll pitch yaw vx vy vz vroll vpitch vyaw ax ay az
_PROCESS = [1e-4, 1e-4, 1e-6, 1e-6, 1e-6, 3e-4, 0.02, 0.02, 1e-6, 1e-6, 1e-6, 0.05, 0.01, 0.01, 1e-6]
# At start the car can be anywhere in the arena, facing anywhere: the first tag pose is taken as it is.
_INITIAL = [1.0, 1.0, 1e-6, 1e-6, 1e-6, 10.0, 1e-3, 1e-3, 1e-6, 1e-6, 1e-6, 1e-3, 1e-3, 1e-3, 1e-6]


def _config(*names: str) -> list[bool]:
    order = ["x", "y", "z", "roll", "pitch", "yaw", "vx", "vy", "vz", "vroll", "vpitch", "vyaw", "ax", "ay", "az"]
    return [n in names for n in order]


def _diagonal(values: list[float]) -> list[float]:
    n = len(values)
    return [values[i] if i == j else 0.0 for i in range(n) for j in range(n)]


def ekf_parameters(cameras: list[str], base_frame: str = "base_footprint") -> dict:
    p = {
        "frequency": 20.0,                # 30 sometimes missed its rate (replaying late tag pictures)
        "sensor_timeout": 0.1,
        "two_d_mode": True,
        "publish_tf": True,
        "publish_acceleration": False,
        "map_frame": "map",
        "odom_frame": "odom",
        "base_link_frame": base_frame,
        "world_frame": "map",
        "smooth_lagged_data": True,
        "history_length": 2.0,
        "print_diagnostics": True,
        "process_noise_covariance": _diagonal(_PROCESS),
        "initial_estimate_covariance": _diagonal(_INITIAL),

        "odom0": "/odom",
        "odom0_config": _config("vx", "vy"),
        "odom0_queue_size": 10,
        "imu0": "/imu/data",
        "imu0_config": _config("vyaw"),
        "imu0_queue_size": 50,
    }
    for i, cam in enumerate(cameras):
        p[f"pose{i}"] = f"/tag_pose/{cam}"
        p[f"pose{i}_config"] = _config("x", "y", "yaw")
        p[f"pose{i}_queue_size"] = 5
        p[f"pose{i}_rejection_threshold"] = REJECT_SIGMA
    n = len(cameras)
    p[f"pose{n}"] = "/echo_pose"
    p[f"pose{n}_config"] = _config("x", "y")
    p[f"pose{n}_queue_size"] = 5
    p[f"pose{n}_rejection_threshold"] = REJECT_SIGMA
    return p
