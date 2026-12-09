#!/bin/bash
# Open a shell in the car's ROS 2 Jazzy container (Ubuntu 24.04).
#   ros2/run.sh                 interactive shell
#   ros2/run.sh rviz2           run one command
# Windows (rviz2) appear on the Pi desktop, so they show in VNC.
# ros2/ws is the workspace, kept on the Pi at /ws in the container.
# The lidar's serial port is passed in when it exists (/dev/ttyAMA0 after dtoverlay=uart0-pi5).
here="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$here/ws/src"

args=(--rm -it --name car_ros --net=host --ipc=host
      -e DISPLAY=:0 -e QT_X11_NO_MITSHM=1
      -v /tmp/.X11-unix:/tmp/.X11-unix:ro
      -v "$HOME/.Xauthority:/root/.Xauthority:ro"
      -v "$here/ws:/ws")
[ -e /dev/dri ] && args+=(--device /dev/dri)
for d in /dev/ttyAMA0 /dev/ttyUSB0; do [ -e "$d" ] && args+=(--device "$d"); done

if [ $# -eq 0 ]; then
    exec docker run "${args[@]}" car_ros:jazzy bash
else
    exec docker run "${args[@]}" car_ros:jazzy bash -ic "$*"
fi
