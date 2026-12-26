from glob import glob

from setuptools import setup

package_name = "car_bringup"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.py")),
        ("share/" + package_name + "/rviz", glob("rviz/*.rviz")),
        ("share/" + package_name + "/config", glob("config/*")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    description="ROS 2 nodes for the Freenove 4WD car",
    license="MIT",
    entry_points={
        "console_scripts": [
            "imu_node = car_bringup.imu_node:main",
            "base_node = car_bringup.base_node:main",
            "odom_node = car_bringup.odom_node:main",
            "gimbal_node = car_bringup.gimbal_node:main",
            "ultrasonic_node = car_bringup.ultrasonic_node:main",
            "battery_node = car_bringup.battery_node:main",
            "usb_camera_node = car_bringup.usb_camera_node:main",
            "csi_camera_node = car_bringup.csi_camera_node:main",
            "side_cameras = car_bringup.side_cameras_node:main",
            "print_urdf = car_bringup.urdf:main",
            "teleop_panel = car_bringup.teleop_panel:main",
            "tag_localizer = car_bringup.tag_localizer_node:main",
            "arena_map = car_bringup.arena_map_node:main",
            "motion_node = car_bringup.motion_node:main",
            "lap_node = car_bringup.lap_node:main",
            "motion_check = car_bringup.motion_check:main",
            "lidar_node = car_bringup.lidar_node:main",
            "lidar_off = car_bringup.lidar_off:main",
            "gui_bridge = car_bringup.gui_bridge_node:main",
        ],
    },
)
