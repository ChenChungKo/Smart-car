# ROS 2 Jazzy (Ubuntu 24.04) for the car: its nodes (car_bringup), the lidar driver, mapping, IMU fusion, rviz2 and rqt.
# Build: ros2/build.sh    Run: ros2/run.sh
FROM ros:jazzy-ros-base

ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        ros-jazzy-rviz2 \
        ros-jazzy-rviz-imu-plugin \
        ros-jazzy-slam-toolbox \
        ros-jazzy-rplidar-ros \
        ros-jazzy-robot-localization \
        ros-jazzy-robot-state-publisher \
        ros-jazzy-tf2-tools \
        ros-jazzy-cv-bridge \
        ros-jazzy-teleop-twist-keyboard \
        ros-jazzy-rqt-plot \
        ros-jazzy-rqt-image-view \
        ros-jazzy-rqt-graph \
        ros-jazzy-rqt-topic \
        ros-jazzy-demo-nodes-py \
        python3-serial \
        python3-smbus \
        python3-lgpio \
        python3-gpiozero \
        python3-opencv \
        python3-numpy \
        v4l-utils \
        python3-colcon-common-extensions \
        python3-pip \
        git \
    && rm -rf /var/lib/apt/lists/*

# The car's tag localiser (aruco_localizer.py) uses cv2.aruco.ArucoDetector (OpenCV 4.7+); Ubuntu 24.04 has 4.6. The same
# OpenCV as on the Pi (4.10), over the apt one; --no-deps keeps the apt numpy that cv_bridge was built with.
RUN pip3 install --no-cache-dir --break-system-packages --no-deps opencv-python-headless==4.10.0.84

# rqt's TF tree (rqt --standalone rqt_tf_tree), added later: its own layer, so the build keeps the layers above.
RUN apt-get update && apt-get install -y --no-install-recommends ros-jazzy-rqt-tf-tree \
    && rm -rf /var/lib/apt/lists/*

# Nav2 (planner, controller with MPPI, costmaps, behaviour tree navigator), added later: its own layer.
RUN apt-get update && apt-get install -y --no-install-recommends ros-jazzy-navigation2 ros-jazzy-nav2-bringup \
    && rm -rf /var/lib/apt/lists/*

# LSLIDAR's own ROS 2 driver (ws/src/lslidar_ros2, github Lslidar/Lslidar_ROS2_driver branch LS-S1_V1.0, V5.2.0)
# needs PCL, libpcap and yaml-cpp, added later: its own layer (117 packages, ~830 MB).
RUN apt-get update && apt-get install -y --no-install-recommends ros-jazzy-pcl-conversions libpcl-dev libpcap-dev \
        libyaml-cpp-dev \
    && rm -rf /var/lib/apt/lists/*

# laser_filters: the lidar's echoes off the car's own body are cut out of /scan (LaserScanBoxFilter on base_link).
RUN apt-get update && apt-get install -y --no-install-recommends ros-jazzy-laser-filters \
    && rm -rf /var/lib/apt/lists/*

# The car's own code (Code/Server) is mounted at /car by run.sh; the nodes import it from there.
ENV CAR_SERVER_DIR=/car \
    PYTHONDONTWRITEBYTECODE=1 \
    LG_WD=/tmp \
    GPIOZERO_PIN_FACTORY=lgpio

# Every shell in the container has ROS and the car's own workspace (if built).
RUN echo 'source /opt/ros/jazzy/setup.bash' >> /root/.bashrc \
 && echo '[ -f /ws/install/setup.bash ] && source /ws/install/setup.bash' >> /root/.bashrc

WORKDIR /ws
