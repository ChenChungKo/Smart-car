#!/bin/bash
# Build the car's ROS 2 Jazzy image (car_ros:jazzy) from ros2/Dockerfile.
cd "$(dirname "$0")" && exec docker build -t car_ros:jazzy .
