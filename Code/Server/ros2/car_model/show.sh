#!/bin/bash
# The car's 3D model in RViz, on the Pi's desktop and without any of the car's hardware: turn it with the mouse, close the window to end.
W="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; SERVER="$(cd "$W/../.." && pwd)"; WS="$SERVER/ros2/ws"
echo '{"yaw":0}' > "$W/view.json"
[ -n "$(docker ps -q -f name=car_shape_view)" ] && docker exec car_shape_view pkill -INT rviz2; for i in $(seq 25); do [ -z "$(docker ps -aq -f name=car_shape_view)" ] && break; sleep .4; done   # an older window of this viewer is closed first
exec docker run --rm --name car_shape_view --net=host --ipc=host --device /dev/dri -e DISPLAY=:0 -e QT_X11_NO_MITSHM=1 -v /tmp/.X11-unix:/tmp/.X11-unix:ro -v "$HOME/.Xauthority:/root/.Xauthority:ro" -v "$WS:/ws" -v "$SERVER:/car" car_ros:jazzy bash /car/ros2/car_model/go.sh view.rviz
