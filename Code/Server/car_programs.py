"""Which program of the car is running: for the desktop window, which leaves it the cameras, and for ros2/run.sh, which does not
start the car's launch beside it.

    python3 car_programs.py           # ends with 1 and says which, if a program has the car's hardware open (or ROS 2 runs)
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

SERVER = Path(__file__).resolve().parent
ROS = "ROS 2"
# 這些程式不用相機，在跑也不必讓出相機
NOT_CAR_PROGRAMS = {"gy95t_viewer.py", "open_car_imu.py", "battery_monitor.py", "gimbal_power_watch.py",
                    "camera_panel.py", "map_panel.py", "live_view.py", "look_preview.py", "servo_view.py", "car_status_panel.py",
                    "imu_live_two.py", "imu_regs.py", "wheel_guard.py", "car_programs.py"}
# 這些 ROS 節點會用車上的硬體（IMU、馬達、雲台、超音波、相機）；只看資料的節點、rviz、單獨的光達不算
ROS_HARDWARE_NODES = {b"imu_node", b"base_node", b"gimbal_node", b"ultrasonic_node", b"usb_camera_node", b"csi_camera_node"}
HARDWARE = re.compile(r"/dev/(i2c-|ttyUSB|ttyACM|ttyAMA|video|media|gpiochip|spidev)")


def is_ros(args: list) -> bool:
    """這個行程的命令列是不是車子的 ROS 節點，或正在啟動它們的 ros2 launch。節點在容器裡、用 root 跑，但主機看得到命令列。"""
    return any(b"/car_bringup/" in a and a.rsplit(b"/", 1)[-1] in ROS_HARDWARE_NODES for a in args) or \
        (b"launch" in args and any(a.endswith(b"car.launch.py") for a in args))


def running():
    """(pid, name) of every program of the car: its script in Code/Server, or ROS for a node or a launch of ROS 2."""
    me = os.getpid()
    for d in Path("/proc").iterdir():
        if not d.name.isdigit() or int(d.name) == me:
            continue
        try:
            args = (d / "cmdline").read_bytes().split(b"\0")
            if not args or b"python" not in Path(args[0].decode(errors="replace")).name.encode():
                continue
            if is_ros(args):
                yield int(d.name), ROS
                continue
            script = next((a.decode(errors="replace") for a in args[1:] if a.endswith(b".py")), "")
            if not script:
                continue
            path = Path(script) if script.startswith("/") else Path(os.readlink(d / "cwd")) / script
            path = path.resolve()
        except (OSError, ValueError):
            continue
        if SERVER in path.parents and path.name not in NOT_CAR_PROGRAMS:
            yield int(d.name), path.name


def car_program() -> str:
    """Code/Server 裡正在跑、可能要用相機的另一個 Python 程式（腳本名稱），或 ROS；沒有就是空字串。"""
    found = ""
    for _pid, name in running():
        if name in (ROS, "csi_bridge.py"):       # csi_bridge：ros2/run.sh 替 ROS 開的
            return ROS
        found = name
    return found


def has_hardware(pid: int) -> bool:
    """Has it a device of the car open? Another user's program (sudo) does not tell: yes."""
    try:
        for fd in os.scandir(f"/proc/{pid}/fd"):
            try:
                if HARDWARE.match(os.readlink(fd.path)):
                    return True
            except FileNotFoundError:
                continue
        return False
    except FileNotFoundError:
        return False                             # it has just ended
    except PermissionError:
        return True


def in_the_way() -> str:
    """Why ROS 2 cannot have the car now, "" if it can."""
    ros = False
    for pid, name in running():
        if name == ROS:
            ros = True
        elif name != "csi_bridge.py" and has_hardware(pid):
            return (f"{name}（pid {pid}）正在使用車子的硬體，ROS 2 沒有啟動。\n"
                    f"請先結束它：在它的視窗按 Ctrl+C 或按「停止」，或輸入  kill -INT {pid}")
    if ros:
        return ("車子的 ROS 2 已經在執行，沒有再啟動一份。\n"
                "請先到執行它的終端機按 Ctrl+C；如果那個終端機已經關掉，輸入：\n"
                '  docker ps -q | xargs -I{} docker exec {} pkill -INT -f "bin/ros2 launch"')
    import wheel_guard
    who = wheel_guard.owner()
    return f"{who} 正在使用輪子，ROS 2 沒有啟動。請先結束它。" if who else ""


if __name__ == "__main__":
    why = in_the_way()
    if why:
        print(why)
        sys.exit(1)
