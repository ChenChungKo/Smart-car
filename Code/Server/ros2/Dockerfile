# ROS 2 Jazzy (Ubuntu 24.04) for the car: lidar driver, mapping, IMU fusion and rviz2.
# Build: ros2/build.sh    Run: ros2/run.sh
FROM ros:jazzy-ros-base

ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        ros-jazzy-rviz2 \
        ros-jazzy-slam-toolbox \
        ros-jazzy-rplidar-ros \
        ros-jazzy-robot-localization \
        ros-jazzy-tf2-tools \
        ros-jazzy-demo-nodes-py \
        python3-serial \
        python3-colcon-common-extensions \
        git \
    && rm -rf /var/lib/apt/lists/*

# Every shell in the container has ROS and the car's own workspace (if built).
RUN echo 'source /opt/ros/jazzy/setup.bash' >> /root/.bashrc \
 && echo '[ -f /ws/install/setup.bash ] && source /ws/install/setup.bash' >> /root/.bashrc

WORKDIR /ws
