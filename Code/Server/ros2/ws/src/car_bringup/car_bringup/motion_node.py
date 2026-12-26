"""The car's two moves as ROS actions, for programs that drive it (the ramp laps): turn on the spot, move straight.

  /turn   car_interfaces/action/Turn    turn by an angle until the gyro has it
  /drive  car_interfaces/action/Drive   forward, back, left or right (sideways) a distance, the heading held

They do what tools/explore_map.py's Car does, through ROS: /cmd_vel to base_node (which needs armed:=true to move
the wheels), /imu/data, /odom, /ultrasonic, /gimbal/pan_deg.

Turns (as teleop_panel): turn toward the target heading (the gyro's yaw, unwrapped, so any angle works), slowing
within SLOW_DEG; stop when the slide predicted from the turn rate now (rate x a time learned after every turn, like
explore_map's coast) carries it to the target; the turned angle is read SETTLE_S after the stop. The learned time is
kept in state_file (ws/state/motion_node.json), so the next launch starts from it, not from LEAD_S[0]. It needs no
per-battery value: base_node holds the turn rate with the gyro whatever the battery, and the slide is per deg/s.

Drives: /cmd_vel at the car's calibrated speed (car_nav.json forward_mps / strafe_mps: base_node then gives the wheels
the very duties the car's tools use) until /odom has the distance (its velocity: the start loss and slopes counted,
the floor part on a slope); the heading held by the gyro at the start's + aim_deg (wz = HOLD_GAIN x error, at most
HOLD_MAX_DPS). It stops
early, as explore_map's Car.slide does, when
  - the ultrasonic (turned the way the car goes: pan 0 / +90 / -90; not backing) has an echo nearer to the body than
    the way still to go + sonic_gap_m. The first look is taken standing: with too little room it does not set off;
  - it is asked to watch (sonic_gap_m >= 0) and /ultrasonic has been silent for SONIC_STALE_S (NO_SONIC): it does not
    set off then either. In the laps recorded on 12/14 the longest silence was 0.70 s;
  - asked to watch, it does not set off either until gimbal_node says (/joint_states) that the ultrasonic faces the way
    (NO_GIMBAL after PAN_WAIT_S), and it stops if the gimbal is turned away under way. In those laps it faced it in all 54 moves;
  - /odom has been silent for ODOM_STALE_S: the distance is counted from it;
  - from the floor it tilts onto a slope (|pitch| past ramp_track.SLOPE_DEG for SLOPE_STOP_S), unless onto_slope;
  - onto_slope with rise_by_m: the nose has not risen RISE_DEG within rise_by_m;
  - its roll goes ROLL_STOP_DEG from the start's (a wheel over an edge);
  - until_level: the car stands level on the floor again (ramp_track LEVEL_DEG for LEVEL_S), done: from the floor
    once it has gone up and down a slope (RampTrack.over: over a ramp), from a slope as soon as it is level (off it).
    distance_m is then only the most it may go, so the ultrasonic stops it at sonic_gap_m from the body itself;
  - the IMU goes silent, it takes far longer than it should, or the goal is cancelled.
The ramp phase (floor, up, top, down) follows ramp_track.RampTrack on the pitch.

One move at a time: a goal sent while another runs is rejected.

    ros2 action send_goal /turn car_interfaces/action/Turn "{angle_deg: 90}" --feedback
    ros2 action send_goal /drive car_interfaces/action/Drive "{way: forward, distance_m: 0.3, sonic_gap_m: 0.04}" --feedback
"""
from __future__ import annotations

import json
import math
import os
import threading
import time

import rclpy
from car_interfaces.action import Drive, Turn
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import Imu, JointState, Range
from std_msgs.msg import Float64

from car_bringup.car_server import car_nav, tool
from car_bringup.spin import spin, stopping

ramp = tool("ramp_track")           # RampTrack, SLOPE_DEG, LEVEL_DEG, LEVEL_S
from sonic_mount import SONIC_ARM_M, SONIC_PIVOT_M  # noqa: E402  (Code/Server/sonic_mount.py: car_nav.json "sonic")

TICK_S = 0.05
TOL_DEG = 1.0
SLOW_DEG = 20.0
MIN_DPS = 15.0
TURN_DPS = 40.0
SETTLE_S = 0.8
LEAD_S = (0.06, 0.0, 0.4)
HOLD_GAIN = 1.5                     # 1/s
HOLD_MAX_DPS = 15.0
IMU_STALE_S = 0.3
ODOM_STALE_S = 1.0
SONIC_STALE_S = 1.0
NO_SONIC = "no ultrasonic"            # how the why of a drive stopped for a silent /ultrasonic begins (lap_node looks for it)
NO_GIMBAL = "no gimbal"              # ... because the ultrasonic does not face the way
PAN_OFF_DEG = 2.0
PAN_STALE_S = 1.0                    # /joint_states comes 10 times a second; its longest silence in the 12/14 laps was 0.45 s
PAN_WAIT_S = 2.0
SONIC_PAN_S = 0.6                   # echoes count from this long after the gimbal was told to turn (it is there, and so is their median)
# tools/explore_map.py and route_common.py (kept equal; their imports are too heavy here)
SLOPE_STOP_S = 0.1
RISE_DEG = 2.0
ROLL_STOP_DEG = 6.0
WAYS = {"forward": (1.0, 0.0, 0.0), "back": (-1.0, 0.0, None), "left": (0.0, 1.0, 90.0), "right": (0.0, -1.0, -90.0)}


def euler(q) -> tuple[float, float, float]:
    """(roll, pitch, yaw) deg, REP 103 (pitch + = nose down)."""
    roll = math.atan2(2.0 * (q.w * q.x + q.y * q.z), 1.0 - 2.0 * (q.x * q.x + q.y * q.y))
    pitch = math.asin(max(-1.0, min(1.0, 2.0 * (q.w * q.y - q.z * q.x))))
    yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
    return math.degrees(roll), math.degrees(pitch), math.degrees(yaw)


class MotionNode(Node):
    def __init__(self) -> None:
        super().__init__("motion_node")
        motion = car_nav()["motion"]
        length, width = car_nav()["body_m"]
        self.forward_mps = float(self.declare_parameter("forward_mps", float(motion["forward_mps"])).value)
        self.strafe_mps = float(self.declare_parameter("strafe_mps", float(motion.get("strafe_mps", 0.6 * self.forward_mps))).value)
        self.turn_dps = float(self.declare_parameter("turn_dps", TURN_DPS).value)
        # from the ultrasonic's face to the side of the body it looks out of
        self.face = {"forward": length / 2 - SONIC_PIVOT_M - SONIC_ARM_M, "left": width / 2 - SONIC_ARM_M,
                     "right": width / 2 - SONIC_ARM_M}
        self.state_file = str(self.declare_parameter("state_file", "/ws/state/motion_node.json").value)
        self.lead = self._load_lead()
        self.lock = threading.Lock()
        self.busy = False
        self.pan = None                     # deg: the ultrasonic's commanded pan (/joint_states sonic_pan_joint)
        self.pan_t = 0.0                    # time.monotonic() of it
        self.pan_turned = 0.0               # s (ROS time) it last changed

        self.yaw = None                     # deg, unwrapped
        self.raw_yaw = None
        self.gz = 0.0                       # deg/s
        self.roll = self.pitch = 0.0        # deg
        self.imu_t = 0.0
        self.imu_n = 0
        self.dist = 0.0                     # m on the floor, summed from /odom's velocity
        self.odom_t = None
        self.sonic = None                   # (m, stamp s)
        self.sonic_t = 0.0                  # time.monotonic() of the last /ultrasonic
        self.odom_seen = 0.0                # ... of the last /odom

        sensors = MutuallyExclusiveCallbackGroup()
        self.create_subscription(Imu, "imu/data", self._on_imu, 50, callback_group=sensors)
        self.create_subscription(Odometry, "odom", self._on_odom, 20, callback_group=sensors)
        self.create_subscription(Range, "ultrasonic", self._on_sonic, 10, callback_group=sensors)
        self.create_subscription(JointState, "joint_states", self._on_joints, 10, callback_group=sensors)
        self.cmd = self.create_publisher(Twist, "cmd_vel", 5)
        self.pan_pub = self.create_publisher(Float64, "gimbal/pan_deg", 2)
        moves = ReentrantCallbackGroup()
        ActionServer(self, Turn, "turn", self._turn, goal_callback=self._accept, cancel_callback=self._cancel,
                     callback_group=moves)
        ActionServer(self, Drive, "drive", self._drive, goal_callback=self._accept, cancel_callback=self._cancel,
                     callback_group=moves)
        self.get_logger().info(f"moves ready: /turn, /drive (forward {self.forward_mps:.3f} m/s, sideways "
                               f"{self.strafe_mps:.3f} m/s); the wheels move only with armed:=true")

    # ---------------------------------------------------------------- what it learned
    def _load_lead(self) -> float:
        try:
            with open(self.state_file) as f:
                lead = float(json.load(f)["turn_slide_lead_s"])
            if LEAD_S[1] <= lead <= LEAD_S[2]:
                self.get_logger().info(f"slide lead {lead:.3f} s, learned before ({self.state_file})")
                return lead
        except FileNotFoundError:
            pass
        except (OSError, ValueError, KeyError, TypeError) as e:
            self.get_logger().warn(f"{self.state_file} unreadable ({e}): slide lead from the default")
        return LEAD_S[0]

    def _save_lead(self) -> None:
        try:
            os.makedirs(os.path.dirname(self.state_file) or ".", exist_ok=True)
            tmp = self.state_file + ".tmp"
            with open(tmp, "w") as f:
                json.dump({"turn_slide_lead_s": round(self.lead, 4), "saved": time.strftime("%Y-%m-%d %H:%M:%S")}, f)
            os.replace(tmp, self.state_file)
        except OSError as e:
            self.get_logger().warn(f"slide lead not saved ({e})")

    # ---------------------------------------------------------------- sensors
    def _now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_imu(self, m: Imu) -> None:
        self.roll, self.pitch, yaw = euler(m.orientation)
        if self.raw_yaw is None:
            self.yaw = yaw
        else:
            self.yaw += (yaw - self.raw_yaw + 180.0) % 360.0 - 180.0
        self.raw_yaw = yaw
        self.gz = math.degrees(m.angular_velocity.z)
        self.imu_t = time.monotonic()
        self.imu_n += 1

    def _on_odom(self, m: Odometry) -> None:
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        if self.odom_t is not None and 0.0 < t - self.odom_t < 0.5:
            self.dist += math.hypot(m.twist.twist.linear.x, m.twist.twist.linear.y) * (t - self.odom_t)
        self.odom_t = t
        self.odom_seen = time.monotonic()

    def _on_joints(self, m: JointState) -> None:
        for name, pos in zip(m.name, m.position):
            if name == "sonic_pan_joint":
                if self.pan is None or abs(self.pan - math.degrees(pos)) > PAN_OFF_DEG:
                    self.pan_turned = self._now()
                self.pan, self.pan_t = math.degrees(pos), time.monotonic()

    def _faces(self, pan: float) -> bool:
        """The ultrasonic is turned to `pan`, as far as gimbal_node knows (a servo without power does not tell)."""
        return self.pan is not None and abs(self.pan - pan) <= PAN_OFF_DEG and time.monotonic() - self.pan_t < PAN_STALE_S

    def _on_sonic(self, m: Range) -> None:
        self.sonic = (m.range, m.header.stamp.sec + m.header.stamp.nanosec * 1e-9)
        self.sonic_t = time.monotonic()

    # ---------------------------------------------------------------- actions
    def _accept(self, _goal) -> GoalResponse:
        with self.lock:
            if self.busy or self.yaw is None:
                self.get_logger().warn("move rejected: " + ("another move runs" if self.busy else "no IMU yet"))
                return GoalResponse.REJECT
            self.busy = True
        return GoalResponse.ACCEPT

    def _cancel(self, _goal) -> CancelResponse:
        return CancelResponse.ACCEPT

    def send(self, vx: float = 0.0, vy: float = 0.0, wz_dps: float = 0.0) -> None:
        t = Twist()
        t.linear.x, t.linear.y, t.angular.z = float(vx), float(vy), math.radians(wz_dps)
        self.cmd.publish(t)

    def stop(self) -> None:
        if not rclpy.ok():                  # Ctrl+C: nothing can be sent any more; base_node stops the wheels itself
            return
        try:
            for _ in range(3):
                self.send()
        except RuntimeError:                # the same, a moment before ok() says so
            if not stopping():
                raise

    def imu_ok(self) -> bool:
        return time.monotonic() - self.imu_t < IMU_STALE_S

    def keep(self, target: float) -> float:
        return max(-HOLD_MAX_DPS, min(HOLD_MAX_DPS, HOLD_GAIN * (target - self.yaw)))

    def _turn(self, goal):
        try:
            return self._run_turn(goal)
        finally:
            self.stop()
            self.busy = False

    def _run_turn(self, goal):
        g, result, fb = goal.request, Turn.Result(), Turn.Feedback()
        top = g.max_dps if g.max_dps > 0 else self.turn_dps
        start = self.yaw
        target = start + g.angle_deg
        t0, limit = time.monotonic(), 2.0 * abs(g.angle_deg) / max(MIN_DPS, 0.5 * top) + 3.0
        err_at_stop, rate_at_stop, why = None, 0.0, ""
        while True:
            if goal.is_cancel_requested:
                self.stop()
                goal.canceled()
                result.turned_deg, result.why = self.yaw - start, "cancelled"
                return result
            if not self.imu_ok():
                why = "the IMU is silent"
                break
            if time.monotonic() - t0 > limit:
                why = f"not there after {limit:.0f} s (are the wheels armed?)"
                break
            err = target - self.yaw
            toward = self.gz * math.copysign(1.0, err)
            # stopped for either reason, how far it then slides is learned (slowed down near the target, it is
            # mostly within TOL_DEG before the predicted slide says stop)
            if abs(err) <= TOL_DEG or abs(err) <= max(toward, 0.0) * self.lead:
                err_at_stop, rate_at_stop = err, toward
                break
            rate = top if abs(err) > SLOW_DEG else MIN_DPS + (top - MIN_DPS) * abs(err) / SLOW_DEG
            self.send(wz_dps=math.copysign(rate, err))
            fb.turned_deg = self.yaw - start
            goal.publish_feedback(fb)
            time.sleep(TICK_S)
        self.stop()
        time.sleep(SETTLE_S)
        if err_at_stop is not None and rate_at_stop > 5.0 and abs(err_at_stop) < 10.0:
            slid = abs(err_at_stop) + (self.yaw - target) * math.copysign(1.0, err_at_stop)
            self.lead = min(max(0.5 * self.lead + 0.5 * slid / rate_at_stop, LEAD_S[1]), LEAD_S[2])
            self._save_lead()
        result.turned_deg, result.why = self.yaw - start, why
        self.get_logger().info(f"turn {g.angle_deg:+.1f} deg: turned {result.turned_deg:+.1f}"
                               + (f" ({why})" if why else "") + f"; slide lead now {self.lead:.2f} s")
        goal.abort() if why else goal.succeed()
        return result

    def _drive(self, goal):
        try:
            return self._run_drive(goal)
        finally:
            self.stop()
            self.busy = False

    def _run_drive(self, goal):
        g, result, fb = goal.request, Drive.Result(), Drive.Feedback()
        if g.way not in WAYS:
            goal.abort()
            result.why = f"no such way '{g.way}' (forward, back, left, right)"
            return result
        ux, uy, pan = WAYS[g.way]
        speed = g.speed_mps if g.speed_mps > 0 else (self.forward_mps if ux else self.strafe_mps)
        driving = g.way in ("forward", "back")
        sign = -1.0 if g.way == "back" else 1.0
        watch = g.sonic_gap_m >= 0.0 and pan is not None
        asked_t = self._now()
        if watch and not self._faces(pan):
            asked = time.monotonic()
            self.pan_pub.publish(Float64(data=pan))     # the ultrasonic must face the way before the car goes
            while not self._faces(pan) and time.monotonic() - asked < PAN_WAIT_S:
                time.sleep(TICK_S)
            if not self._faces(pan):
                goal.abort()
                result.why = f"{NO_GIMBAL}: the ultrasonic does not face the way ({g.way}); is gimbal_node running?"
                self.get_logger().warn(result.why)
                return result
        # an echo from standing here, facing the way, before the wheels turn: with too little room it does not set off
        # (12/26: they were left out for the first 0.25-0.6 s of the drive, 5-12 cm)
        counts_from = max(asked_t, self.pan_turned + SONIC_PAN_S)
        asked = time.monotonic()
        while watch and (self.sonic is None or self.sonic[1] <= counts_from) and time.monotonic() - asked < SONIC_PAN_S + SONIC_STALE_S:
            if goal.is_cancel_requested:
                goal.canceled()
                result.why = "cancelled"
                return result
            time.sleep(0.01)
        start_yaw, dist0 = self.yaw, self.dist
        heading = start_yaw + g.aim_deg
        up0 = -self.pitch                               # ramp_track's pitch: + = nose up
        roll0 = self.roll
        from_floor = abs(up0) <= ramp.LEVEL_DEG
        track = ramp.RampTrack(speed, sign)
        risen, level_since, last_n = 0, None, -1
        t0 = time.monotonic()
        limit = 2.0 * (g.distance_m + 0.05) / speed + 2.0
        why, done = "", 0.0
        while True:
            done = self.dist - dist0
            if goal.is_cancel_requested:
                self.stop()
                goal.canceled()
                result.moved_m, result.why = done, "cancelled"
                return result
            if done >= g.distance_m:
                break
            if not self.imu_ok():
                why = "the IMU is silent"
                break
            if time.monotonic() - self.odom_seen > ODOM_STALE_S:
                why = "/odom is silent"
                break
            if watch and time.monotonic() - self.sonic_t > SONIC_STALE_S:
                why = f"{NO_SONIC}: /ultrasonic silent for {SONIC_STALE_S:.0f} s (ultrasonic_node, the car board's power?)"
                break
            if watch and abs(self.pan - pan) > PAN_OFF_DEG:
                why = f"{NO_GIMBAL}: the gimbal was turned away from the way ({g.way})"
                break
            t = time.monotonic() - t0
            if t > limit:
                why = f"only {done * 100:.0f} cm after {limit:.0f} s (are the wheels armed?)"
                break
            up = -self.pitch
            if self.imu_n != last_n:
                last_n = self.imu_n
                track.add(t, up)
                if driving:
                    if risen < 3:                       # three samples in a row: a jolt is not a slope
                        risen = risen + 1 if up - up0 > RISE_DEG else 0
                    if not g.onto_slope and from_floor and track.tilted(SLOPE_STOP_S):
                        why = f"a slope: pitch {up:+.1f} deg"
                        break
                if abs(self.roll - roll0) > ROLL_STOP_DEG:
                    why = f"roll {self.roll - roll0:+.1f} deg off the start's (a wheel over an edge?)"
                    break
                level_since = (level_since or t) if abs(up) < ramp.LEVEL_DEG else None
                if g.until_level and (track.over if from_floor else
                                      level_since is not None and t - level_since >= ramp.LEVEL_S):
                    break
            if g.onto_slope and g.rise_by_m > 0.0 and done >= g.rise_by_m and risen < 3:
                why = f"the nose did not rise within {g.rise_by_m * 100:.0f} cm"
                break
            if watch:
                rng, began = self.sonic
                if began > counts_from and math.isfinite(rng):
                    gap = rng - self.face[g.way]
                    left = 0.0 if g.until_level else g.distance_m - done
                    if gap < left + g.sonic_gap_m:
                        why = (f"ultrasonic: something {gap * 100:.0f} cm from the body"
                               + ("" if g.until_level else f", the move had {left * 100:.0f} cm left"))
                        break
            self.send(vx=ux * speed, vy=uy * speed, wz_dps=self.keep(heading))
            fb.moved_m, fb.pitch_deg, fb.phase = done, up, track.phase
            goal.publish_feedback(fb)
            time.sleep(TICK_S)
        self.stop()
        time.sleep(0.2)
        result.moved_m = min(self.dist - dist0, g.distance_m) if not why else self.dist - dist0
        result.turned_deg, result.why = self.yaw - start_yaw, why
        result.phase, result.went_up, result.went_down = track.phase, track.went_up, track.went_down
        ups = [smp[3] for smp in track.samples]
        slope = (f"pitch {min(ups):+.1f} .. {max(ups):+.1f} deg, phase {track.phase}" if ups else "no IMU samples")
        self.get_logger().info(f"{g.way} {g.distance_m * 100:.1f} cm: moved {result.moved_m * 100:.1f} cm, heading "
                               f"{result.turned_deg:+.1f} deg, {slope}" + (f" ({why})" if why else ""))
        goal.abort() if why else goal.succeed()
        return result


def main() -> None:
    rclpy.init()
    node = MotionNode()
    executor = MultiThreadedExecutor(num_threads=2)   # one for the move under way, one for the sensors and the action requests (4 took a third of a core standing, 12/14)
    executor.add_node(node)
    try:
        spin(node, executor)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.stop()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
