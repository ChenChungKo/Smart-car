"""Laps over the ramp as a ROS action: /lap (car_interfaces/action/Lap).

tools/ramp_lap.py's Lap with its way round and its checks unchanged: the stored map (route_follow_debug/lap_map),
body_plan.py's planner for the car's outline, one leg driven, where the car is, the way found again; in front of the
ramp it aligns itself on the ramp's centre line, then drives up, over and down. Only the hardware goes through ROS
instead of the car's own drivers:
  turns, moves         /turn, /drive (motion_node: the same stops as the tool's Car)
  where it is          /odometry/filtered, the Kalman filter of odometry, the gyro and the tags the gimbal and both CSI
                       cameras see (tag_localizer). After a move the car stands SETTLE_S and takes the filter's pose
                       if it is sure enough (POSE_SIGMA_M, YAW_SIGMA_DEG). If it is not, the walls' echoes give what
                       they can (as the tool does), and else the gimbal looks round (LOOK_PANS) so the filter gets
                       tags. What an echo measures goes to the filter too (/echo_pose), as one measurement among the tags'. A pose further than the tool's JUMP_M / JUMP_DEG from where the move should have ended is
                       not believed: the lap stops. But after a sideways move, which can go off diagonally unseen by the
                       odometry (odom_node), the filter is asked only once tag_localizer has confirmed where it ended
                       (/pose_unconfirmed), and a pose the move can have led to is believed: the gimbal looks round, and if the
                       filter still says so the way is planned again from there (RosLap.slipped). So it is where it had to back to see
                       tags again (RosLap.look). Both together MAX_LOST times a lap.
  the ultrasonic       /ultrasonic, turned with /gimbal/pan_deg
  the ramp's foot      the front camera's picture (camera/front/image_raw), ahead.edge_behind as the tool does
  the battery          /battery (the tool's MIN_BATTERY_V)
Not as the tool (yet): nothing is added to the map on the way (where the tool looks round to map more when it finds
no way, this only looks for tags); the drive speed is not learned from the tags; no buzzer.

    ros2 action send_goal /lap car_interfaces/action/Lap "{laps: 1, dry_run: true}"      # plans only, nothing moves
    ros2 action send_goal /lap car_interfaces/action/Lap "{laps: 3}" --feedback         # armed:=true, car at the ramp

rviz: /lap/plan (nav_msgs/Path) the way it means to go, /lap/goal (PoseStamped) where to, /lap/trail where it stood,
/lap/ramp (MarkerArray) the ramp as this node is told it (ramp_line_m, ramp_feet_m, ramp_width_m: given by hand, not
seen) and the straight drive over it.
Each run writes console.log and trail.json in ws/log/lap/<time>/ (the container's /ws/log/lap), and a lap that drives
also bag/, a rosbag of what the car measured and decided (bag_recorder.py; no pictures; parameter record_bag).
"""
from __future__ import annotations

import json
import math
import threading
import time
from pathlib import Path

import rclpy
from car_interfaces.action import Drive, Lap, Turn
from geometry_msgs.msg import Point, PoseStamped, PoseWithCovarianceStamped
from nav_msgs.msg import Odometry, Path as PathMsg
from rclpy.action import ActionClient, ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import BatteryState, Image, Range
from std_msgs.msg import Bool, Float64
from visualization_msgs.msg import Marker, MarkerArray

from car_bringup.bag_recorder import BagRecorder
from car_bringup.car_server import CAR_DIR, car_nav, tool
from car_bringup.motion_node import NO_GIMBAL, NO_SONIC
from car_bringup.spin import spin, stopping
import camera_schedule               # Code/Server/camera_schedule.py

rl = tool("ramp_lap")                # puts Code/Server/tools on sys.path itself (this node's own process)
import explore_map as em             # noqa: E402
from body_plan import legs_text      # noqa: E402
import ramp_test as rt               # noqa: E402
import stop_map as sm                # noqa: E402
from ramp_track import AXLE_M        # noqa: E402
from route_common import SONIC_ARM_M, SONIC_PIVOT_M  # noqa: E402

SETTLE_S = 1.0                       # standing after a move before the filter is asked (tags: 2 pictures a second)
POSE_SIGMA_M, YAW_SIGMA_DEG = 0.035, 3.0      # the filter is believed when its 1 sigma is within these: the tool's
                                              # THERE_M (12/11: standing in front of the ramp it stays 2.7-3.1 cm)
FILTER_STALE_S = 1.0
MOTION_SILENT_S = 3.0                # a move without feedback this long: motion_node has ended (it pauses < 1 s itself)
LOOK_PANS = (-90.0, -45.0, 0.0, 45.0, 90.0)   # the tool's look
ALIGN_STRAFES = 4                    # strafes onto the line at most (12/14: a strafe plus the echo is good to ~1.5 cm, the
                                     # line wants 1 cm: two were not always enough)
NEAR_TAG_M = (0.12, 0.60)            # glance: wall tags this near the gimbal camera (gimbal 1 sigma 2.4 cm within 0.5 m;
                                     # nearer than 12 cm a 10 cm tag fills the picture)
TAG_FACE_DEG = 60.0                  # ... seen this far off face-on at most (aruco_localizer max_view_deg 65)
HALF_VIEW_DEG = 45.0                 # the gimbal camera's picture to each side (its calibration: 45.4-45.9; 12/26: a tag 28 deg off was seen)
GLANCE_PANS = 2
LOOK_AGAIN = object()                # align: the filter and the echo disagree; look round for nearer tags and start again
CONFIRM_S = 1.5                      # after SETTLE_S, for tag_localizer to confirm where a sideways move ended (0.5-1 s after it, 12/26)
SLIP_SEEN_M = 0.02                   # a sideways move no more short of what was asked than this, by a wall's echo, did not slip (12/26: those that
                                     # did fell 3-15 cm short; 14 in laps that did not: 0.4 cm, sd 0.8)
SIDE_OFF = (0.01, 0.15)              # ... then ahead or back it is off by 1 sigma of 1 cm and this much of the way (12/26: 3.7 cm in 14.3 at most)
MAX_LOST = 3                         # a lap: moves whose end was elsewhere (beyond ramp_lap's JUMP_M), or not known until it had backed some of the way
ECHO_SIGMA_M = 0.011                 # an echo square on a wall under 0.5 m off (wall_fix: sd 1.1 cm against the tags)
NOT_MEASURED_M = 100.0               # 1 sigma of an axis no wall gave
SLIP_REACH, SLIP_MORE_M = 1.25, 0.03 # ... no farther from where they began than this times the move and this much more (12/26: 14.7 cm of 12 asked)
NEARER_M = 0.002                     # a correction may bring a body already nearer a wall than ALIGN_GAP_M this much nearer
LOOK_DWELL_S = 1.5                   # at each: the gimbal settles (0.6 s), then pictures at 2 a second
SIDES_S = 2.0                        # choose_cameras: for the side cameras to be through, after SETTLE_S
SONIC_WINDOW_S = 0.6                 # echoes gathered for one reading (/ultrasonic comes 10 times a second)
OVER_M = 1.30                        # the drive over the ramp: at most this far (ramp_lap)
OVER_SONIC_M = 0.12                  # ... the ultrasonic stopping it this near (ramp_test.drive's sonic_stop)
UP = math.pi / 2


class Cancelled(rl.Trouble):
    pass


def yaw_of(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class RosRig:
    """What Lap, ramp_test.right_wall_x and Lap.exit_y ask of the tool's Rig: the gimbal's pan and the ultrasonic."""

    def __init__(self, node: "LapNode"):
        self.node = node
        self.pan_deg = None

    def point(self, pan: float) -> None:
        self.pan_deg = float(pan)
        self.node.pan_pub.publish(Float64(data=float(pan)))

    def sonic(self) -> list[float]:
        """The echoes (cm) that come within SONIC_WINDOW_S from now."""
        return self.node.echoes_for(SONIC_WINDOW_S)


class RosCar:
    """What Lap and the alignment ask of the tool's Car, through /turn and /drive."""

    def __init__(self, node: "LapNode"):
        self.node = node
        self.body_half = (sm.BODY[0] / 2.0, sm.BODY[1] / 2.0)

    def turn(self, angle: float) -> float:
        """By `angle` rad (+ = left); returns what the gyro measured (rad). Less than the tool's HEADING_OK_DEG: none."""
        if abs(math.degrees(angle)) < em.HEADING_OK_DEG:
            return 0.0
        r = self.node.call(self.node.turn_client, Turn.Goal(angle_deg=math.degrees(angle)), f"turn {math.degrees(angle):+.0f} deg")
        if r.why:
            raise rl.Trouble(f"turn: {r.why}")
        return math.radians(r.turned_deg)

    def slide(self, way: str, d: float, half, rise_by: float | None = None) -> tuple[float, float, str | None]:
        """As the tool's Car.slide: (m moved, heading change rad, why it stopped early). The ultrasonic stops it SONIC_EXTRA_M
        before the move's end, from the body's side as `half` has it (the alignment takes the right side in)."""
        gap = -1.0
        if way != "back":
            i = 0 if way == "forward" else 1
            gap = em.SONIC_EXTRA_M - (self.body_half[i] - half[i])
        goal = Drive.Goal(way=way, distance_m=float(d), sonic_gap_m=float(gap))
        if rise_by is not None:
            goal.onto_slope, goal.rise_by_m = True, float(rise_by)
        r = self.node.call(self.node.drive_client, goal, f"{way} {d * 100:.0f} cm")
        if r.why.startswith((NO_SONIC, NO_GIMBAL)):               # not a thing in the way to look at again: it cannot watch any more
            raise rl.Trouble(f"{way}: {r.why}")
        return r.moved_m, math.radians(r.turned_deg), (r.why or None)

    def over(self, aim: float):
        """Up, over and down the ramp, the heading `aim` rad left of the start's held; Drive.Result."""
        face = self.body_half[0] - SONIC_PIVOT_M - SONIC_ARM_M
        goal = Drive.Goal(way="forward", distance_m=OVER_M, sonic_gap_m=OVER_SONIC_M - face, onto_slope=True,
                          until_level=True, aim_deg=math.degrees(aim))
        return self.node.call(self.node.drive_client, goal, "over the ramp")

    def learn(self, asked: float, measured: float) -> str:
        if asked < 0.10:
            return ""
        return f"the filter measured {measured * 100:.1f} cm of {asked * 100:.1f} (odometry's speed is left as it is)"

    def stop(self) -> None:
        self.node.stop_wheels()


def cpu_state() -> str:
    """The CPU's clock now (lowest core) and temperature, from /sys (the container sees the Pi's)."""
    try:
        mhz = min(int(Path(f"/sys/devices/system/cpu/cpu{k}/cpufreq/scaling_cur_freq").read_text()) for k in range(4)) // 1000
        top = int(Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq").read_text()) // 1000
        temp = int(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000.0
        return f"CPU {mhz}/{top} MHz, {temp:.0f} C"
    except (OSError, ValueError):
        return "CPU clock unknown"


class RosLive:
    """Lap's live window hooks -> rviz topics and the action's feedback."""

    def __init__(self, node: "LapNode"):
        self.node = node

    def map(self, *_args) -> None:
        pass                         # the map: arena_map with map:=<lap_map>/map.yaml

    def put(self, pose=None, trail=None, goal=None, path=None, **_more) -> None:
        n = self.node
        if trail is not None:
            n.trail_pub.publish(n.path_msg(trail))
        if path is not None:
            n.plan_pub.publish(n.path_msg(([pose] if pose is not None and path else []) + list(path)))
        if goal is not None:
            n.goal_pub.publish(n.pose_msg(goal))
        if pose is not None:
            n.feedback(pose=pose)

    def doing(self, text: str, why: str | None = None) -> None:
        self.node.feedback(doing=text)


class RosLap(rl.Lap):
    """ramp_lap.Lap; what it measures through ROS (module text)."""

    def __init__(self, node: "LapNode", mapper, root: Path, ramp: dict, say):
        self.node = node
        self.sideways = None         # (pose it began at, m) of a sideways move until the filter has said where it ended
        self.lost = 0                # MAX_LOST
        super().__init__(RosRig(node), RosCar(node), mapper, None, root, ramp, say, RosLive(node))

    def slide(self, way: str, d: float, go_on: bool = False) -> None:
        a, self.sideways = self.pose, None
        super().slide(way, d, go_on)
        went = math.hypot(self.pose[0] - a[0], self.pose[1] - a[1])
        if way in ("left", "right") and went > 0.0:
            self.sideways = (a, went)

    # ------------------------------------------------------------------ where it is
    def filter_pose(self, what: str) -> bool:
        """The filter's pose if it is sure enough; True if taken."""
        if not self.node.confirmed(CONFIRM_S):
            self.say(f"  {what}: the tags have not said yet where the sideways move ended")
            return False
        got = self.node.filtered()
        if got is None:
            self.say(f"  {what}: the Kalman filter has nothing (is tag_localizer / ekf running?)")
            return False
        x, y, yaw, sxy, syaw = got
        if sxy > POSE_SIGMA_M or math.degrees(syaw) > YAW_SIGMA_DEG:
            self.say(f"  {what}: the filter is not sure (1 sigma {sxy * 100:.1f} cm, {math.degrees(syaw):.1f} deg)")
            return False
        if self.pose is not None and self.far((x, y, yaw)):
            if self.slipped((x, y, yaw), what):
                return True
            raise rl.Trouble(f"{what}: the filter puts it at ({x * 100:.0f},{y * 100:.0f}) {math.degrees(yaw):+.0f} deg, the "
                             f"move should have ended at ({self.pose[0] * 100:.0f},{self.pose[1] * 100:.0f}) "
                             f"{math.degrees(self.pose[2]):+.0f}")
        if self.pose is None:
            self.pose = (x, y, yaw)
        self.take((x, y, yaw), what, f"Kalman filter, 1 sigma {sxy * 100:.1f} cm {math.degrees(syaw):.1f} deg")
        self.sideways = None
        return True

    def slipped(self, q, what: str) -> bool:
        """The filter's pose `q` is far from where the last move should have ended. True if that was a sideways move that
        can have led there, and the filter, once the gimbal has looked round, still has it there: self.pose is then
        that, and the way is planned from it (the planner keeps the body clear of the map as from anywhere)."""
        if self.sideways is None:
            return False
        a, went = self.sideways
        self.sideways = None
        off = math.hypot(q[0] - a[0], q[1] - a[1])
        if off > SLIP_REACH * went + SLIP_MORE_M or abs(math.degrees(em.wrap(q[2] - self.pose[2]))) > rl.JUMP_DEG:
            return False
        self.count_lost(what)
        c, s = math.cos(a[2]), math.sin(a[2])
        ahead, left = (q[0] - a[0]) * c + (q[1] - a[1]) * s, -(q[0] - a[0]) * s + (q[1] - a[1]) * c
        self.say(f"  {what}: it SLIPPED ({self.lost} this lap): {left * 100:+.1f} cm left, {ahead * 100:+.1f} ahead, asked {went * 100:.1f}; looks round")
        self.moves.clear()                           # the way it came is not the way back
        self.pose = tuple(float(v) for v in q)
        self.look(what + ", after the slip")         # far from there again: Trouble
        return True

    def count_lost(self, what: str) -> None:
        self.lost += 1
        if self.lost > MAX_LOST:
            raise rl.Trouble(f"{what}: more than {MAX_LOST} moves of this lap ended where they should not, or not known where")

    def echoes(self, what: str) -> set:
        """The tool's; the axes it has are told to the filter (after a sideways move by echoes_sideways, once it knows both)."""
        axes = super().echoes(what)
        if self.sideways is None:
            self.node.heard(self.pose, axes)
        return axes

    def where(self, what: str) -> None:
        """After a move: the filter; else the gimbal turned to the nearest wall tags the map says it can see from here;
        else the walls' echoes (the tool's way, one axis dead reckoned for a few moves); else the gimbal looks round."""
        self.doing("停下來定位：等卡爾曼濾波器收到標籤")
        self.node.settle()
        if self.filter_pose(what):
            self.unsure = 0
            return
        if self.glance(what):
            self.unsure = 0
            return
        axes = self.echoes(what) if self.sideways is None else self.echoes_sideways(what)
        if 1 not in axes and 0 in axes and self.ramp_foot():
            axes.add(1)
        if axes == {0, 1}:
            self.unsure = 0
            return
        if axes and self.unsure < rl.MAX_UNSURE:
            self.unsure += 1
            return
        self.look(what)
        self.unsure = 0

    def echoes_sideways(self, what: str) -> set:
        """echoes() after a sideways move: a diagonal one falls short sideways, so where a wall's echo has it as far
        sideways as asked the other axis can be dead reckoned as usual (SIDE_OFF); else none can. The filter is told."""
        (x0, y0, yaw), went = self.sideways
        end = self.pose
        try:
            axes = self.echoes(what)
        except rl.Trouble as exc:                    # an axis ECHO_JUMP_M off
            self.say(f"  {exc}")
            self.pose = end
            return set()
        side = 0 if abs(math.sin(yaw)) > abs(math.cos(yaw)) else 1       # the axis it went along
        square = max(abs(math.sin(yaw)), abs(math.cos(yaw))) >= math.cos(math.radians(rl.FACE_DEG))
        off = SIDE_OFF[0] + SIDE_OFF[1] * went
        short = went - abs(self.pose[side] - (x0, y0)[side])
        if axes != {0, 1}:
            if not (square and side in axes and short <= SLIP_SEEN_M and off <= POSE_SIGMA_M):
                self.say(f"  the echo does not show that it went as asked ({short * 100:+.1f} cm short)" if side in axes else "  no echo to tell by")
                self.pose = end
                return set()
            self.say(f"  it went as far sideways as asked, by the echo ({short * 100:+.1f} cm short): no slip")
        sigma = [0.01, 0.01] if axes == {0, 1} else [0.01, off] if side == 0 else [off, 0.01]
        self.node.measured(self.pose, *sigma)
        self.sideways = None
        return axes

    def tag_pans(self, pose) -> list[float]:
        """The LOOK_PANS from which the gimbal camera, at `pose`, sees a wall tag within NEAR_TAG_M (face on enough,
        whole in its picture), the nearest tag's first, from the pan
        that has it nearest the middle. arena_map.json's tags; nothing about this arena."""
        x, y, yaw = pose
        cx, cy = x + self.node.gimbal_fwd * math.cos(yaw), y + self.node.gimbal_fwd * math.sin(yaw)
        best: dict[float, tuple] = {}
        for t in self.node.tags:
            tx, ty = float(t["center_m"][0]), float(t["center_m"][1])
            d = math.hypot(tx - cx, ty - cy)
            if not NEAR_TAG_M[0] <= d <= NEAR_TAG_M[1]:
                continue
            if abs(em.wrap(math.atan2(cy - ty, cx - tx) - math.radians(float(t["facing_deg"])))) > math.radians(TAG_FACE_DEG):
                continue
            bearing = math.atan2(ty - cy, tx - cx)
            for pan in LOOK_PANS:
                off = abs(em.wrap(bearing - yaw - math.radians(pan)))
                if off + math.atan(self.node.tag_m / 2.0 / d) <= math.radians(HALF_VIEW_DEG):
                    best[pan] = min(best.get(pan, (d, off)), (d, off))
        return [pan for pan, _d in sorted(best.items(), key=lambda kv: kv[1])]

    def glance(self, what: str) -> bool:
        """The filter not sure after a move: the gimbal turned to (at most GLANCE_PANS of) the pans tag_pans gives for
        the pose the move should have ended at, then the filter again. 12/14: in the strip behind the ramp the gimbal
        ahead faces a wall too near for any tag, and the echoes' pose (2 cm off) sent it planning again three times
        (10 s each); a tag 18-20 cm off at pan +30..+90 put it within 1.5 cm."""
        if self.node.chooser is not None and self.pose is not None:
            return self.glance_chosen(what)
        pans = self.tag_pans(self.pose)[:GLANCE_PANS] if self.pose is not None else []
        if not pans:
            return False
        self.doing("停下來定位：雲台轉向最近的標籤")
        doubt = self.node.doubt[0]
        for pan in pans:
            self.rig.point(pan)
            self.node.sleep(LOOK_DWELL_S)
            if doubt and self.node.confirmed(LOOK_DWELL_S / 2.0):
                break
        self.rig.point(0.0)
        self.node.sleep(SETTLE_S)
        return self.filter_pose(f"{what}, glanced at pan {', '.join(f'{p:+.0f}' for p in pans)}")

    def glance_chosen(self, what: str) -> bool:
        """glance() with the pans camera_schedule.py picks (choose_cameras): the one that promises the most for its time from
        here, then again from what is known then; what a pan did not show is learned."""
        plan, pans = self.node.chooser, []
        used = [a for a in plan.choices if a.pan_deg == 0.0]     # ahead it has looked all along
        while len(pans) < GLANCE_PANS:
            e = self.node.estimate(self.pose)
            a = plan.choose(e, POSE_SIGMA_M, math.radians(YAW_SIGMA_DEG), pans[-1] if pans else 0.0, used)
            if a is None:
                break
            self.doing("停下來定位：雲台轉向最值得看的方向")
            used.append(a)
            pans.append(a.pan_deg)
            turned = self.node.now_s()
            self.rig.point(a.pan_deg)
            sure = self.node.known_within(LOOK_DWELL_S + (LOOK_DWELL_S / 2.0 if self.node.doubt[0] else 0.0), turned)
            plan.learn(a, e, self.node.gimbal_fix > turned)
            if sure:
                break
        if not pans:
            return False
        self.rig.point(0.0)
        self.node.sleep(SETTLE_S)
        return self.filter_pose(f"{what}, glanced at pan {', '.join(f'{p:+.0f}' for p in pans)}, chosen")

    def look(self, what: str, far_gate: float | None = None) -> None:
        """The gimbal turned through LOOK_PANS so the filter gets tags; then its pose. Not sure even then: back the way it
        came, a step at a time (retreat), looking round again, until it knows; the way is then planned again from there."""
        if self.look_round(what):
            return
        while self.retreat():
            if self.look_round(what + ", back where it came from"):
                self.count_lost(what)
                self.say(f"  where the move ended could not be told ({self.lost} this lap): planned again from here")
                return
        raise rl.Trouble(f"{what}: the filter is not sure where it is, even after looking round")

    def look_round(self, what: str) -> bool:
        self.doing("停下來定位：雲台轉 5 個角度找牆上的標籤")
        for pan in LOOK_PANS:
            self.rig.point(pan)
            self.node.sleep(LOOK_DWELL_S)
        self.rig.point(0.0)
        self.node.sleep(SETTLE_S)
        if not self.filter_pose(what + ", looked round"):
            return False
        self.unsure = 0
        return True

    def find_way(self, goal, t0: float, looked: bool):
        """The tool's, with how fast the Pi ran meanwhile (12/11: the same plan took 13-16 s in the lab, 4-5 s on the
        bench: the CPU slowed (heat, the supply) or busy?)."""
        out = super().find_way(goal, t0, looked)
        self.say(f"  ({cpu_state()} after planning)")
        return out

    def sweep(self, what: str) -> None:
        """The tool looks round to add to its map; here the map stays as stored (phase 3): only where it is."""
        self.look(what)
        self.swept = self.pose

    def ramp_foot(self) -> bool:
        """As the tool's: y from the ramp's foot in the front camera's picture."""
        from ahead import edge_behind
        from scene_capture import steady_pair
        if self.ramp is None or abs(math.degrees(em.wrap(self.pose[2] - UP))) > rl.FACE_DEG or self.pose[1] > self.ramp["feet"][0]:
            return False
        line, half, foot_y = self.ramp["line"], self.ramp["width"] / 2.0, self.ramp["feet"][0]
        try:
            img = steady_pair(self.node.front_after)[0]
        finally:
            self.node.front_off()
        y = edge_behind(self.fcam, img, self.pose, line - half + 0.01, line + half - 0.025, foot_y)
        if y is None:
            return False
        if abs(y - self.pose[1]) > rl.ECHO_JUMP_M:
            raise rl.Trouble(f"the ramp's foot puts it at y = {y * 100:.1f}, it should be at {self.pose[1] * 100:.1f} cm")
        self.pose = (self.pose[0], y, self.pose[2])
        self.at(f"the ramp's foot {(foot_y - y - self.half[0]) * 100:.1f} cm before the nose")
        return True

    # ------------------------------------------------------------------ the ramp
    def room(self, to, now) -> bool:
        """A correction from pose `now` to pose `to` keeps the body ALIGN_GAP_M from every wall, or, where it already
        stands nearer than that, brings it no nearer (put down close behind it, a slide along the back wall is fine)."""
        from wall_fix import wall_gap
        return wall_gap(to, self.arena, self.half) >= min(rt.ALIGN_GAP_M, wall_gap(now, self.arena, self.half) - NEARER_M)

    def align(self) -> float | None:
        """ramp_test.align through ROS: where it is from the filter (looking round if it must), the heading turned square
        if more than ALIGN_TURN_DEG off, then the echo off the right wall alone brings it onto the line. Returns the
        heading still off (rad, + = left of +90 deg) once on it, else None.

        Where the filter and the right wall's echo disagree, the gimbal looks round once (the filter then has the
        nearest tags, which weigh most) and it starts again; only a second disagreement stops it. 12/14: put down in
        front of the ramp, the gimbal ahead saw only tags 1.5 m off and the CSI cameras none near: the filter was 5 cm
        off the echo."""
        self.rig.point(0.0)
        self.pose = None
        self.node.settle()
        if not self.filter_pose("in front of the ramp"):
            self.look("in front of the ramp")
        out = self._align(looked=False)
        if out is not LOOK_AGAIN:
            return out
        self.say("  looking round for nearer tags, then again")
        self.pose = None
        self.look("in front of the ramp")
        out = self._align(looked=True)
        return None if out is LOOK_AGAIN else out

    def _align(self, looked: bool):
        x, y, yaw = self.pose
        line = self.ramp["line"]
        side, off = x - line, em.wrap(yaw - UP)
        self.say(f"  {side * 100:+.1f} cm right of the line, heading {math.degrees(off):+.1f} deg off")
        if abs(side) > rt.ALIGN_MAX_M or abs(math.degrees(off)) > rt.ALIGN_MAX_DEG:
            if not looked:
                return LOOK_AGAIN
            self.say("  too far off to correct here: not put in front of the ramp?")
            return None
        if abs(math.degrees(off)) > rt.ALIGN_TURN_DEG:
            if not self.room((x, y, UP), (x, y, yaw)):
                self.say("  no room to turn")
                return None
            turned = self.car.turn(-off)
            off += turned
            self.say(f"  turned {math.degrees(turned):+.1f} deg, {math.degrees(off):+.1f} off now")
            if abs(math.degrees(off)) > rt.ALIGN_TURN_DEG:
                self.say("  the turn did not bring it straight")
                return None
        done = 0.0
        for n in range(ALIGN_STRAFES + 1):
            at = rt.right_wall_x(self.rig, UP + off, self.arena)
            if at is None or abs(at - x) > rt.ALIGN_ECHO_M:
                self.say(f"  the right wall's echo puts it at {'nothing' if at is None else format(at * 100, '.1f') + ' cm'}, "
                         f"not {x * 100:.1f}")
                return LOOK_AGAIN if not looked and at is not None else None      # (n > 0: the strafe slipped?)
            as_asked = n > 0 and abs(at - x) <= SLIP_SEEN_M
            x, side = at, at - line
            self.stands_at(x, y, UP + off)
            if as_asked:                             # the strafe did not slip: the filter may know where it ended
                self.node.measured(self.pose, 0.01, SIDE_OFF[0] + SIDE_OFF[1] * abs(done))
            else:
                self.node.heard(self.pose, {0})
            self.say(f"  right wall: x={x * 100:.1f} cm, {side * 100:+.1f} cm right of the line, heading {math.degrees(off):+.1f} deg off")
            if abs(side) <= rt.ALIGN_M:
                return off
            if n == ALIGN_STRAFES:
                break
            if not self.room((line, y, UP + off), (x, y, UP + off)):
                self.say("  the correction would bring it too near a wall")
                return None
            way = "left" if side > 0 else "right"
            self.rig.point(90.0 if way == "left" else -90.0)
            less = em.SONIC_EXTRA_M - rt.ALIGN_GAP_M if way == "right" else 0.0
            done, dyaw, why = self.car.slide(way, abs(side), (self.half[0], self.half[1] - less))
            self.say(f"  strafed {way} {done * 100:.1f} cm (asked {abs(side) * 100:.1f})" + (f"; STOPPED: {why}" if why else ""))
            x += -done if way == "left" else done
            off += dyaw
        self.say(f"  not on the line after {ALIGN_STRAFES} strafes")
        return None

    def round_goal(self):
        return (self.ramp["line"] - rl.ENTRY_SHORT_M, self.entry_y(), UP)

    def plan_ahead(self):
        """With no way round kept from before (an earlier lap or a dry run): the way round searched on a thread from
        where the drive over the ramp should end (the last lap's landing, else the ramp's far foot), while it aligns
        and drives over. (thread, box) or None. 12/14: searched after the drive, 10-13 s standing behind the ramp."""
        old = self.node.ahead
        if old is not None and old[0].is_alive():
            old[0].join()                            # one search on the planner at a time
        if self.node.way_round is not None:
            return None
        land = self.node.landing or (self.ramp["line"], self.ramp["feet"][1] + AXLE_M, UP)
        goal, box = self.round_goal(), {}

        def work() -> None:
            t0 = time.monotonic()
            box["p"], box["s"] = self.body.plan(land, goal), time.monotonic() - t0

        th = threading.Thread(target=work, daemon=True, name="plan_ahead")
        self.node.ahead = (th, box)
        th.start()
        self.say(f"  meanwhile the way round is planned from where it should land: ({land[0] * 100:.0f},{land[1] * 100:.0f})")
        return th, box

    def way_ahead(self, ahead):
        """The way round to try first after the drive over: kept from before, or the one planned ahead (waited for)."""
        if self.node.way_round is not None:
            self.say(f"  the way round from before: {len(self.node.way_round)} legs")
            return self.node.way_round
        if ahead is None:
            return None
        th, box = ahead
        t0 = time.monotonic()
        th.join()
        p = box.get("p")
        self.say(f"  the way round planned ahead: {legs_text(p) if p else 'none'} [{box.get('s', 0.0):.1f} s, "
                 f"waited {time.monotonic() - t0:.1f} s for it]")
        return [(k, q) for (k, _a), q in zip(p["legs"], p["poses"])] if p and p["legs"] else None

    def run(self) -> None:
        """One lap: aligned in front of the ramp, over it, the way round back to its front (the tool's Lap.run). The way
        round is planned ahead while it aligns and drives over (plan_ahead), or kept from the lap before."""
        self.doing("找出自己的位置，對準坡道中心線")
        self.show(goal=None, path=[])
        self.moves.clear()
        self.lost = 0
        ahead = self.plan_ahead()
        rest = self.align()
        if rest is None:
            raise rl.Trouble("not aligned")
        self.rig.point(0.0)
        self.node.sleep(1.0)
        self.doing("開過坡道")
        self.show(path=[[self.ramp["line"], (self.ramp["feet"][1] or self.arena[1] - 2 * self.half[0]) + AXLE_M, UP]])
        r = self.car.over(-rest)
        self.say(f"  ramp: {r.moved_m * 100:.0f} cm, phase {r.phase}, up {r.went_up}, down {r.went_down}"
                 + (f"; stopped: {r.why}" if r.why else ""))
        if not (r.went_up and r.went_down) or (r.why and not r.why.startswith("ultrasonic")):
            raise rl.Trouble("it is not over the ramp" + (f" ({r.why})" if r.why else ""))
        self.pose = (self.ramp["line"], self.exit_y(), UP + rest + math.radians(r.turned_deg))
        self.node.heard(self.pose, {1})              # the wall ahead gave its y
        self.unsure = self.stops = 0
        way = self.way_ahead(ahead)                  # before where(): the planner is not used by two at once
        self.where("over the ramp")
        self.node.landing = self.pose
        self.go_to(self.round_goal(), way=way)
        if self.first_way:
            self.node.way_round = self.first_way     # next lap: tried first (follow / rejoin), searched only if neither holds
        self.rig.point(0.0)
        self.before_foot()

    def laps(self, count: int, _beep=None) -> int:
        for k in range(1, count + 1):
            v = self.node.battery_v()
            self.say(f"\nlap {k} of {count}, battery {v} V")
            if v is None or v < em.MIN_BATTERY_V:
                raise rl.Trouble("no battery reading (is the battery in, S1 on?)" if v is None else
                                 f"the battery is low: {v} V, a lap needs {em.MIN_BATTERY_V} V")
            t0 = time.monotonic()
            self.node.lap_no = k
            self.doing(f"第 {k} 圈開始")
            self.run()
            self.say(f"lap {k} done in {time.monotonic() - t0:.0f} s")
        self.say("all laps done")
        return count


class LapNode(Node):
    def __init__(self) -> None:
        super().__init__("lap_node")
        default_map = str(CAR_DIR / "route_follow_debug" / "lap_map")
        self.map_dir = Path(str(self.declare_parameter("map_dir", default_map).value))
        line = float(self.declare_parameter("ramp_line_m", 1.27).value)
        feet = [float(v) for v in self.declare_parameter("ramp_feet_m", [0.365, 1.11]).value]
        width = float(self.declare_parameter("ramp_width_m", rl.RAMP_WIDTH_M).value)
        self.log_dir = Path(str(self.declare_parameter("log_dir", "/ws/log/lap").value))
        self.record_bag = bool(self.declare_parameter("record_bag", True).value)
        self.ramp = dict(line=line, width=width, feet=feet)
        # sides:=choose: side_cameras is waited for, and the pans of a glance are chosen by camera_schedule.py
        choose = bool(self.declare_parameter("choose_cameras", False).value)
        self.chooser = camera_schedule.load(cameras=("gimbal",)) if choose else None
        self.sides_look = False      # the side cameras are not through with this stand
        self.gimbal_fix = 0.0        # stamp (s, ROS time) of the gimbal camera's last picture that gave a place
        arena_json = json.loads((CAR_DIR / "arena_map.json").read_text(encoding="utf-8"))
        self.arena = tuple(float(v) for v in arena_json["arena_size_m"])
        self.tags, self.tag_m = arena_json["tags"], float(arena_json["tag_size_m"])
        self.way_round = None        # the way round from behind the ramp ([(kind, pose after it)]): a dry run's or a lap's
        self.landing = None          # where the last drive over the ramp ended
        self.ahead = None            # (thread, box) of the way round being planned ahead
        self.gimbal_fwd = float(car_nav().get("gimbal_tags", {}).get("pivot_x_m", 0.09))   # the pan axis ahead of the centre
        sm.init()
        self.mapper = rl.load_map(self.map_dir, self.arena)

        self.lock = threading.Lock()
        self.busy = False
        self.goal = None
        self.lap_no = 0
        self.fb = Lap.Feedback()
        self.odom = None             # (msg, monotonic)
        self.doubt = (False, 0.0)    # (a sideways move's end not confirmed by the tags, monotonic of that word)
        self.echoes: list = []       # (monotonic of the echo, cm)
        self.front = None            # (msg, monotonic)
        self.battery = None          # (V, monotonic)
        self.bridge = None

        sensors = MutuallyExclusiveCallbackGroup()
        self.create_subscription(Odometry, "odometry/filtered", self._on_odom, 10, callback_group=sensors)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(Bool, "pose_unconfirmed", self._on_doubt, latched, callback_group=sensors)
        if choose:
            self.create_subscription(Bool, "side_cameras/looking", lambda m: setattr(self, "sides_look", m.data), latched,
                                     callback_group=sensors)
            self.create_subscription(PoseWithCovarianceStamped, "tag_pose/gimbal", self._on_gimbal_fix, 5, callback_group=sensors)
        self.create_subscription(Range, "ultrasonic", self._on_sonic, 20, callback_group=sensors)
        self.sensors = sensors
        self.front_sub = None        # only while the ramp's foot is looked for: 1280 x 960 pictures are costly to take in
        self.create_subscription(BatteryState, "battery", self._on_battery, 2, callback_group=sensors)
        self.pan_pub = self.create_publisher(Float64, "gimbal/pan_deg", 2)
        from geometry_msgs.msg import Twist
        self.cmd_pub = self.create_publisher(Twist, "cmd_vel", 5)
        self.plan_pub = self.create_publisher(PathMsg, "lap/plan", 2)
        self.trail_pub = self.create_publisher(PathMsg, "lap/trail", 2)
        self.goal_pub = self.create_publisher(PoseStamped, "lap/goal", 2)
        self.ramp_pub = self.create_publisher(MarkerArray, "lap/ramp", latched)
        self.measured_pub = self.create_publisher(PoseWithCovarianceStamped, "pose_measured", 2)
        self.echo_pub = self.create_publisher(PoseWithCovarianceStamped, "echo_pose", 2)
        self.ramp_pub.publish(self.ramp_markers())
        laps = ReentrantCallbackGroup()
        self.turn_client = ActionClient(self, Turn, "turn", callback_group=laps)
        self.drive_client = ActionClient(self, Drive, "drive", callback_group=laps)
        ActionServer(self, Lap, "lap", self._execute, goal_callback=self._accept,
                     cancel_callback=lambda _g: CancelResponse.ACCEPT, callback_group=laps)
        self.get_logger().info(f"/lap ready: map {self.map_dir}, ramp line x {line * 100:.1f} cm, feet y "
                               f"{feet[0] * 100:.1f} .. {feet[1] * 100:.1f} cm")

    # ------------------------------------------------------------------ sensors
    def _on_odom(self, m: Odometry) -> None:
        self.odom = (m, time.monotonic())

    def _on_doubt(self, m: Bool) -> None:
        self.doubt = (bool(m.data), time.monotonic())

    def confirmed(self, wait_s: float) -> bool:
        """Do the tags stand behind the filter's pose since the last sideways move? Waits up to wait_s for it, and 0.2 s
        more for the filter to have started again."""
        end = time.monotonic() + wait_s
        while self.doubt[0]:
            if time.monotonic() > end:
                return False
            self.sleep(0.05)
        self.sleep(max(0.2 - (time.monotonic() - self.doubt[1]), 0.0))
        return True

    def _on_gimbal_fix(self, m: PoseWithCovarianceStamped) -> None:
        self.gimbal_fix = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9

    def now_s(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def settle(self) -> None:
        """Standing after a move: SETTLE_S, and until the side cameras are through (choose_cameras)."""
        self.sleep(SETTLE_S)
        end = time.monotonic() + SIDES_S
        while self.sides_look and time.monotonic() < end:
            self.sleep(0.05)

    def estimate(self, pose) -> "camera_schedule.Estimate":
        """`pose` with the filter's error, and more after a sideways move the tags have not confirmed."""
        got = self.filtered()
        sxy, syaw = got[3:] if got is not None else (0.10, math.radians(5.0))
        return camera_schedule.Estimate(*pose, math.hypot(sxy, 0.08) if self.doubt[0] else max(sxy, 1e-3), max(syaw, 1e-3))

    def known_within(self, wait_s: float, after: float) -> bool:
        """Waits, at most wait_s, for a place from the gimbal camera's pictures of after `after` that leaves the filter sure."""
        end = time.monotonic() + wait_s
        while time.monotonic() < end:
            got = self.filtered()
            if (self.gimbal_fix > after and not self.doubt[0] and got is not None and got[3] <= POSE_SIGMA_M
                    and math.degrees(got[4]) <= YAW_SIGMA_DEG):
                return True
            self.sleep(0.05)
        return False

    def measured(self, pose, sx: float, sy: float) -> None:
        """Where the car stands, measured without the tags (1 sigma m): the filter starts again from it (tag_localizer)."""
        self.measured_pub.publish(self.pose_cov(pose, sx, sy))
        self.sleep(0.1)
        self.confirmed(1.0)

    def heard(self, pose, axes) -> None:
        """The axes (0 x, 1 y) of `pose` that a wall's echo has just measured, for the filter to weigh with the tags (ekf_params)."""
        if axes:
            self.echo_pub.publish(self.pose_cov(pose, *(ECHO_SIGMA_M if i in axes else NOT_MEASURED_M for i in (0, 1))))
            self.sleep(0.2)                          # taken in: it works 20 times a second

    def pose_cov(self, pose, sx: float, sy: float) -> PoseWithCovarianceStamped:
        m = PoseWithCovarianceStamped()
        q = self.pose_msg(pose)
        m.header, m.pose.pose = q.header, q.pose
        cov = [0.0] * 36
        cov[0], cov[7], cov[35] = sx ** 2, sy ** 2, math.radians(2.0) ** 2
        m.pose.covariance = cov
        return m

    def _on_sonic(self, m: Range) -> None:
        if math.isfinite(m.range):
            now = time.monotonic()
            age = max(self.now_s() - m.header.stamp.sec - m.header.stamp.nanosec * 1e-9, 0.0)
            self.echoes.append((now - age, m.range * 100.0))      # when the echo came, not the message
            self.echoes = [e for e in self.echoes if now - e[0] < 5.0]

    def _on_front(self, m: Image) -> None:
        self.front = (m, time.monotonic())

    def _on_battery(self, m: BatteryState) -> None:
        """No battery, or no reading (then the voltage is NaN, which no comparison catches): None."""
        volts = float(m.voltage) if m.present and math.isfinite(m.voltage) else None
        self.battery = (volts, time.monotonic())

    def filtered(self):
        """(x, y, yaw, 1 sigma m (the larger axis), 1 sigma yaw rad) from the filter, or None if it is silent."""
        if self.odom is None or time.monotonic() - self.odom[1] > FILTER_STALE_S:
            return None
        m = self.odom[0]
        p, c = m.pose.pose, m.pose.covariance
        return (p.position.x, p.position.y, yaw_of(p.orientation), math.sqrt(max(c[0], c[7], 0.0)), math.sqrt(max(c[35], 0.0)))

    def echoes_for(self, seconds: float) -> list[float]:
        t0 = time.monotonic()
        self.sleep(seconds)
        return [cm for t, cm in self.echoes if t >= t0]

    def front_after(self, after: float):
        """The front camera's first picture received after `after` (time.monotonic), as scene_capture.csi_fresh."""
        if self.front_sub is None:
            self.front = None
            # Reliable: a 3.7 MB picture is ~60 UDP fragments, and best effort drops the whole picture for one lost
            # fragment (12/11: 5 pictures in 10 s best effort, 43 reliable).
            reliable = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE)
            self.front_sub = self.create_subscription(Image, "camera/front/image_raw", self._on_front, reliable,
                                                      callback_group=self.sensors)
        end = time.monotonic() + 3.0
        while time.monotonic() < end:
            self.check()
            if self.front is not None and self.front[1] > after:
                if self.bridge is None:
                    from cv_bridge import CvBridge
                    self.bridge = CvBridge()
                return self.bridge.imgmsg_to_cv2(self.front[0], "bgr8")
            time.sleep(0.02)
        raise rl.Trouble("the front camera gives no pictures (csi:=front?)")

    def front_off(self) -> None:
        if self.front_sub is not None:
            self.destroy_subscription(self.front_sub)
            self.front_sub, self.front = None, None

    def battery_v(self):
        if self.battery is None or self.battery[0] is None or time.monotonic() - self.battery[1] > 5.0:
            return None
        return round(self.battery[0], 2)

    # ------------------------------------------------------------------ helpers for the lap
    def check(self) -> None:
        if self.goal is not None and self.goal.is_cancel_requested:
            raise Cancelled("cancelled")

    def sleep(self, seconds: float) -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.check()
            time.sleep(min(0.05, max(end - time.monotonic(), 0.0)))

    def call(self, client: ActionClient, goal, what: str):
        """Send a move to motion_node and wait for it; a cancel of the lap cancels it. motion_node sends feedback 20
        times a second during a move: silent for MOTION_SILENT_S, it is taken as gone and the lap ends (base_node stops
        the wheels 0.5 s after the last command)."""
        self.check()
        if not client.wait_for_server(timeout_sec=3.0):
            raise rl.Trouble(f"{what}: motion_node does not answer")
        heard = [time.monotonic()]

        def alive(_feedback) -> None:
            heard[0] = time.monotonic()

        def still_there() -> None:
            if time.monotonic() - heard[0] > MOTION_SILENT_S:
                raise rl.Trouble(f"{what}: motion_node silent for {MOTION_SILENT_S:.0f} s (has it ended?)")
            time.sleep(0.02)

        sent = client.send_goal_async(goal, feedback_callback=alive)
        while not sent.done():
            still_there()
        handle = sent.result()
        if not handle.accepted:
            raise rl.Trouble(f"{what}: motion_node refused it (another move running?)")
        done = handle.get_result_async()
        while not done.done():
            if self.goal is not None and self.goal.is_cancel_requested:
                handle.cancel_goal_async()
                heard[0] = time.monotonic()
                while not done.done():
                    still_there()
                raise Cancelled("cancelled")
            still_there()
        return done.result().result

    def stop_wheels(self) -> None:
        from geometry_msgs.msg import Twist
        if not rclpy.ok():                  # Ctrl+C: nothing can be sent any more; base_node stops the wheels itself
            return
        try:
            for _ in range(3):
                self.cmd_pub.publish(Twist())
        except RuntimeError:                # the same, a moment before ok() says so
            if not stopping():
                raise

    def feedback(self, pose=None, doing: str | None = None) -> None:
        if self.goal is None:
            return
        if pose is not None:
            self.fb.x_m, self.fb.y_m, self.fb.heading_deg = float(pose[0]), float(pose[1]), math.degrees(float(pose[2]))
        if doing is not None:
            self.fb.doing = doing
        self.fb.lap = self.lap_no
        self.goal.publish_feedback(self.fb)

    def pose_msg(self, q) -> PoseStamped:
        m = PoseStamped()
        m.header.frame_id = "map"
        m.header.stamp = self.get_clock().now().to_msg()
        m.pose.position.x, m.pose.position.y = float(q[0]), float(q[1])
        yaw = float(q[2]) if len(q) > 2 else 0.0
        m.pose.orientation.z, m.pose.orientation.w = math.sin(yaw / 2.0), math.cos(yaw / 2.0)
        return m

    def path_msg(self, poses) -> PathMsg:
        m = PathMsg()
        m.header.frame_id = "map"
        m.header.stamp = self.get_clock().now().to_msg()
        m.poses = [self.pose_msg(q) for q in poses if q is not None]
        return m

    # ------------------------------------------------------------------ the action
    def _accept(self, _goal) -> GoalResponse:
        with self.lock:
            if self.busy:
                self.get_logger().warn("lap rejected: one is running")
                return GoalResponse.REJECT
            self.busy = True
        return GoalResponse.ACCEPT

    def _execute(self, goal):
        try:
            return self._run_goal(goal)
        finally:
            self.goal = None
            self.busy = False

    def _run_goal(self, goal):
        result = Lap.Result()
        self.goal, self.lap_no, self.fb = goal, 0, Lap.Feedback()
        root = self.log_dir / time.strftime("%Y%m%d-%H%M%S")
        try:
            root.mkdir(parents=True, exist_ok=True)
            log = open(root / "console.log", "w", encoding="utf-8", buffering=1)
        except OSError as exc:
            result.why = f"no log can be written: {exc}"
            self.get_logger().error(result.why)
            goal.abort()
            return result

        def say(line: str) -> None:
            if line.strip():
                self.get_logger().info(line.strip())
            log.write(line + "\n")

        lap, rec = None, None
        try:
            g = goal.request
            say(f"/lap: {g.laps} laps" + (", dry run" if g.dry_run else "") + f"; log {root}")
            if g.dry_run:
                self._dry_run(say)
                goal.succeed()
                return result
            self.ramp_pub.publish(self.ramp_markers())             # a dry run's line over the ramp away
            if self.record_bag:
                rec = BagRecorder(root / "bag", say)
                rec.start()
            lap = RosLap(self, self.mapper, root, dict(self.ramp, feet=list(self.ramp["feet"])), say)
            result.laps_done = lap.laps(max(int(g.laps), 1))
            goal.succeed()
        except Cancelled:
            say("cancelled")
            result.laps_done, result.why = max(self.lap_no - 1, 0), "cancelled"
            goal.canceled()
        except rl.Trouble as exc:
            say(f"STOPS HERE: {exc}")
            result.laps_done, result.why = max(self.lap_no - 1, 0), str(exc)
            goal.abort()
        except Exception as exc:  # noqa: BLE001  (the lap must end with the wheels stopped, whatever went wrong)
            say(f"STOPS HERE, error: {exc!r}")
            self.get_logger().error(f"lap failed: {exc!r}")
            result.laps_done, result.why = max(self.lap_no - 1, 0), f"error: {exc!r}"
            goal.abort()
        finally:
            self.stop_wheels()
            if rclpy.ok():                                          # not after Ctrl+C: the log and the bag still get closed
                self.pan_pub.publish(Float64(data=0.0))
            if rec is not None:
                time.sleep(1.0)                                     # the car standing still, in the bag too
                rec.stop()
            if lap is not None and lap.trail:
                (root / "trail.json").write_text(json.dumps([list(q) for q in lap.trail if q is not None]) + "\n", encoding="utf-8")
            log.close()
        return result

    def ramp_markers(self, over: bool = False) -> MarkerArray:
        """The ramp as given by hand (its outline, dashed: assumed, not seen), from the start. With `over` (the dry run,
        whose plan starts behind the ramp) also the drive over it: from the aligned stand in front of it (the tool's
        ENTRY_GAP_M before the near foot) straight up to behind it (AXLE_M past the far foot), where the way round
        starts. Without, that line is taken away: in a lap the plan itself shows the drive over when it comes."""
        r, out = self.ramp, MarkerArray()
        line, half, (near, far) = r["line"], r["width"] / 2.0, r["feet"]

        def marker(i: int, kind: int, rgba) -> Marker:
            m = Marker()
            m.header.frame_id, m.ns, m.id, m.type, m.action = "map", "lap_ramp", i, kind, Marker.ADD
            m.pose.orientation.w = 1.0
            m.color.r, m.color.g, m.color.b, m.color.a = rgba
            return m

        def pt(x: float, y: float, z: float = 0.02) -> Point:
            return Point(x=x, y=y, z=z)

        dashes = marker(0, Marker.LINE_LIST, (1.0, 0.85, 0.0, 1.0))
        dashes.scale.x = 0.006
        corners = [(line - half, near), (line + half, near), (line + half, far), (line - half, far), (line - half, near)]
        for (x0, y0), (x1, y1) in zip(corners, corners[1:]):
            n = max(int(math.hypot(x1 - x0, y1 - y0) / 0.04), 1)          # 2 cm dash, 2 cm gap
            for k in range(n):
                a, b = k / n, (k + 0.5) / n
                dashes.points += [pt(x0 + (x1 - x0) * a, y0 + (y1 - y0) * a), pt(x0 + (x1 - x0) * b, y0 + (y1 - y0) * b)]
        out.markers.append(dashes)

        drive = marker(1, Marker.LINE_STRIP, (1.0, 0.85, 0.0, 1.0))
        if over:
            drive.scale.x = 0.01                                            # as wide as the plan's line
            drive.points = [pt(line, near - rl.ENTRY_GAP_M - sm.BODY[0] / 2.0, 0.03), pt(line, far + AXLE_M, 0.03)]
        else:
            drive.action = Marker.DELETE
        out.markers.append(drive)

        return out

    def _dry_run(self, say) -> None:
        """The tool without --arm: the way round from behind the ramp to its front, if every move were exact."""
        r = self.ramp
        t0 = time.monotonic()
        body = rl.body_planner(self.mapper, r)
        a = (r["line"], r["feet"][1] + AXLE_M, UP)
        p = body.plan(a, (r["line"] - rl.ENTRY_SHORT_M, r["feet"][0] - rl.ENTRY_GAP_M - sm.BODY[0] / 2.0, UP))
        if p is None:
            raise rl.Trouble(f"no way round on the map (room behind the ramp {body.at(*a) * 100:.1f} cm)")
        say(f"from behind the ramp to its front: {rl.legs_text(p)}; room per leg "
            + ", ".join(f"{q * 100:.1f}" for q in p["rooms"]) + f" cm; {p['nodes']} nodes, {time.monotonic() - t0:.1f} s")
        say(f"the ramp as given by hand (not seen): line x {r['line'] * 100:.1f} cm, feet y {r['feet'][0] * 100:.1f} .. "
            f"{r['feet'][1] * 100:.1f} cm, {r['width'] * 100:.0f} cm wide; over it: straight up, to the level again")
        self.way_round = [(k, q) for (k, _a), q in zip(p["legs"], p["poses"])] if p["legs"] else None   # the laps' first try
        self.ramp_pub.publish(self.ramp_markers(over=True))
        self.plan_pub.publish(self.path_msg([a, *p["poses"]]))
        self.goal_pub.publish(self.pose_msg(p["poses"][-1] if p["poses"] else a))


def main() -> None:
    rclpy.init()
    node = LapNode()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        spin(node, executor)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.stop_wheels()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
