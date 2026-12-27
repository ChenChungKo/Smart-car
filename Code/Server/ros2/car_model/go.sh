# inside the container (show.sh starts it): the URDF with the drawn looks, robot_state_publisher, the view and RViz
source /opt/ros/jazzy/setup.bash; cd /car/ros2/car_model; export PYTHONDONTWRITEBYTECODE=1
python3 view.py --print > car.urdf || exit 1
ros2 run robot_state_publisher robot_state_publisher car.urdf > /tmp/rsp.log 2>&1 &
python3 view.py > /tmp/view.log 2>&1 &
rviz2 -d ${1:-view.rviz} > /tmp/rviz.log 2>&1
