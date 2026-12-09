#!/bin/bash
# Open a shell in the car's ROS 2 Jazzy container (Ubuntu 24.04).
#   ros2/run.sh                       interactive shell
#   ros2/run.sh ros2 launch car_bringup car.launch.py     run one command
# Windows (rviz2, rqt) appear on the Pi desktop, so they show in VNC.
# ros2/ws is the workspace (/ws in the container); Code/Server is /car, so the nodes use the car's own modules.
# The container gets the hardware (I2C, GPIO, serial, cameras): --privileged with /dev from the Pi.
# Files it writes in ws/ are given back to pi when the command ends.
here="$(cd "$(dirname "$0")" && pwd)"
server="$(dirname "$here")"
mkdir -p "$here/ws/src"

args=(--rm --net=host --ipc=host --privileged --ulimit core=0
      -v /dev:/dev
      -v /run/udev:/run/udev:ro
      -e DISPLAY=:0 -e QT_X11_NO_MITSHM=1
      -v /tmp/.X11-unix:/tmp/.X11-unix:ro
      -v "$HOME/.Xauthority:/root/.Xauthority:ro"
      -v "$here/ws:/ws"
      -v "$server:/car")
[ -t 0 ] && args+=(-it)

give_back='chown -R '"$(id -u):$(id -g)"' /ws/build /ws/install /ws/log 2>/dev/null'
if [ $# -eq 0 ]; then
    exec docker run "${args[@]}" car_ros:jazzy bash -c "bash; $give_back"
else
    exec docker run "${args[@]}" car_ros:jazzy bash -ic "$*; rc=\$?; $give_back; exit \$rc"
fi
