"""A rosbag of one run (`ros2 bag record` as a child process), for looking at what happened afterwards.

What the car measured and decided, no pictures (a CSI picture is 3.7 MB; 5 a second would be ~1 GB a minute):
odometry, the Kalman filter, the gyro, each camera's tag pose, the filter's resets, the wheels' commands, the gimbal,
the ultrasonic, the battery, TF, the lap's plan and trail, and the /turn and /drive actions' feedback and status.

    rec = BagRecorder(root / "bag", say)
    rec.start()          # waits until the recorder is up (at most START_WAIT_S)
    ...
    rec.stop()           # SIGINT: the bag is closed properly (metadata.yaml written)

Read it back with `ros2 bag info <dir>` / `ros2 bag play <dir>`, or rosbag2_py in a script.
"""
from __future__ import annotations

import signal
import subprocess
import time
from pathlib import Path

TOPICS = (
    "/odom", "/odometry/filtered", "/imu/data",
    "/tag_pose", "/tag_pose/gimbal", "/tag_pose/front", "/tag_pose/rear", "/tag_pose/right", "/tag_pose/left", "/set_pose",
    "/cmd_vel", "/base/cmd_applied", "/joint_states", "/ultrasonic", "/battery",
    "/tf", "/tf_static",
    "/pose_unconfirmed", "/pose_measured", "/echo_pose", "/side_cameras/looking", "/lap/plan", "/lap/trail", "/lap/goal",
    "/turn/_action/feedback", "/turn/_action/status", "/drive/_action/feedback", "/drive/_action/status",
)
START_WAIT_S = 6.0       # the recorder's process starting and finding the topics (~2 s on the Pi)
STOP_WAIT_S = 10.0


class BagRecorder:
    def __init__(self, out: Path, say=print, topics=TOPICS):
        self.out, self.say, self.topics = Path(out), say, tuple(topics)
        self.proc: subprocess.Popen | None = None
        self.log = None

    def start(self) -> bool:
        """Start recording; True once the recorder has opened its bag."""
        self.log = open(self.out.parent / "bag_record.log", "w", encoding="utf-8")
        cmd = ["ros2", "bag", "record", "-o", str(self.out), "--include-hidden-topics", "--topics", *self.topics]
        try:
            self.proc = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT)
        except OSError as exc:
            self.say(f"  no rosbag: {exc}")
            self.proc = None
            return False
        end = time.monotonic() + START_WAIT_S
        while time.monotonic() < end:
            if self.proc.poll() is not None:
                self.say(f"  no rosbag: ros2 bag record ended at once (see {self.log.name})")
                self.proc = None
                return False
            if self.out.is_dir() and any(self.out.iterdir()):
                time.sleep(1.0)                    # the subscriptions matched (discovery)
                self.say(f"  recording {self.out}")
                return True
            time.sleep(0.1)
        self.say(f"  rosbag not ready after {START_WAIT_S:.0f} s; recording anyway ({self.out})")
        return True

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.send_signal(signal.SIGINT)
            try:
                self.proc.wait(STOP_WAIT_S)
            except subprocess.TimeoutExpired:
                self.proc.terminate()
                self.proc.wait(2.0)
        self.proc = None
        if self.log is not None:
            self.log.close()
            self.log = None
