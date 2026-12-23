#!/bin/bash
# Open a shell in the car's ROS 2 Jazzy container (Ubuntu 24.04).
#   ros2/run.sh                       interactive shell
#   ros2/run.sh ros2 launch car_bringup car.launch.py     run one command
# Windows (rviz2, rqt, teleop_panel) appear on the Pi desktop, so they show in VNC; the Pi's Chinese font is lent to them.
# ros2/ws is the workspace (/ws in the container); Code/Server is /car, so the nodes use the car's own modules.
# The container gets the hardware (I2C, GPIO, serial, cameras): --privileged with /dev from the Pi.
# Files it writes in ws/ (build, install, log, state: what the nodes learned) are given back to pi when the command ends.
here="$(cd "$(dirname "$0")" && pwd)"
server="$(dirname "$here")"
mkdir -p "$here/ws/src"

args=(--rm --net=host --ipc=host --privileged --ulimit core=0
      -v /dev:/dev
      -v /run/udev:/run/udev:ro
      -e DISPLAY=:0 -e QT_X11_NO_MITSHM=1
      -v /tmp/.X11-unix:/tmp/.X11-unix:ro
      -v /usr/share/fonts/truetype/droid:/usr/share/fonts/truetype/droid:ro
      -v "$HOME/.Xauthority:/root/.Xauthority:ro"
      -v "$here/ws:/ws"
      -v "$server:/car")
[ -t 0 ] && args+=(-it)

give_back='chown -R '"$(id -u):$(id -g)"' /ws/build /ws/install /ws/log /ws/state 2>/dev/null'
if [ $# -eq 0 ]; then
    exec docker run "${args[@]}" car_ros:jazzy bash -c "bash; $give_back"
fi

# One argument is a shell line (./run.sh 'ros2 ... "{a: 1}"; ...'); several are one command, each argument kept whole
# (./run.sh ros2 action send_goal /turn car_interfaces/action/Turn "{angle_deg: 90}").
if [ $# -eq 1 ]; then cmd="$1"; else cmd="$(printf '%q ' "$@")"; fi

# The car's launch: the container cannot open the CSI cameras (they need the Pi's libcamera), so tools/csi_bridge.py
# grabs them here on the Pi into /dev/shm for the launch's csi_camera_node, and stops with it. csi:=none: not started.
if [[ "$*" == *car.launch.py* ]]; then
    export PYTHONDONTWRITEBYTECODE=1
    # One program at a time has the car. (base_node also holds the lock on the wheels, so a tool started later is refused.)
    python3 "$server/car_programs.py" || exit 1
    # What stops the wheels if base_node is killed or hangs (wheel_guard.py): here on the Pi, it outlives the container.
    setsid python3 "$server/wheel_guard.py" --guard < /dev/null > /dev/null 2>&1 &
    csi=front,rear
    [[ "$*" =~ csi:=([^[:space:]]*) ]] && csi="${BASH_REMATCH[1]}"
    if [ -n "$csi" ] && [ "$csi" != none ]; then
        if pgrep -f "tools/csi_bridge.py" > /dev/null; then
            echo "csi_bridge.py is already running: using it"
        else
            python3 "$server/tools/csi_bridge.py" --cameras "$csi" --pace-fps 4 > /tmp/car_csi_bridge.log 2>&1 &
            bridge=$!
            trap 'kill $bridge 2>/dev/null; wait $bridge 2>/dev/null' EXIT
            echo "csi_bridge.py ($csi) started, log /tmp/car_csi_bridge.log"
        fi
    fi
    docker run "${args[@]}" car_ros:jazzy bash -ic "$cmd; rc=\$?; $give_back; exit \$rc"
    exit $?
fi
exec docker run "${args[@]}" car_ros:jazzy bash -ic "$cmd; rc=\$?; $give_back; exit \$rc"
