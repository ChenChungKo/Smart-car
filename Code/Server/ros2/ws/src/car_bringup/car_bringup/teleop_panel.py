"""A small Tk window to drive the car by hand through ROS: turn by an angle, drive a distance, or hold an arrow key.

Turns close the loop on the heading (/imu/data yaw), the way the car's own tools turn: it turns until the heading is
within TOL_DEG of the target, slowing down near it, so a turn ends where it was asked whatever the battery. The car
slides on after the stop is decided (the loop, base_node and the wheels: about 2 deg at 35 deg/s): the turn stops
when the slide predicted from the turn rate now (/imu/data angular_velocity.z x a learned time, learned after every
turn like tools/explore_map.py's coast) would carry it to the target. A turn by an angle counts from the last turn's
target when the car is still within 5 deg of it, so presses add up to a clean 15, 30, 45 ... . Distances
use /odom (dead reckoning: a few cm off per drive). Driving straight (a distance or an arrow key held) keeps the
heading it started with: wz = HOLD_GAIN x the heading error, at most HOLD_MAX_DPS. It only publishes /cmd_vel; the car moves only when the launch
was started with armed:=true, and base_node stops the wheels 0.5 s after the last command.

Keys: Up/Down hold to drive forward/back; Left/Right turn 15 deg, with Shift 90 deg; Space stops.
A key held down counts once (X repeats it as release + press pairs, which come together; a finger's do not). Holding
Up/Down ends when the window loses the keyboard (the release would go to another window) and after HOLD_LIMIT_S
(a remote desktop that drops never sends the release): press again to go on.
Headings are relative to the heading when the window opened (or when 'here = 0' was pressed), + = left.

Every move stops when /imu/data is silent for IMU_STALE_S, a distance also when /odom is silent for ODOM_STALE_S.
The stop button and Space stop the panel's own move and cancel every /lap, /turn, /drive and Nav2 action running:
those keep sending /cmd_vel, so a single zero would not stop them.

    ros2 run car_bringup teleop_panel
"""
from __future__ import annotations

import math
import threading
import time
import tkinter as tk

import rclpy
from action_msgs.srv import CancelGoal
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import BatteryState, Imu, Range

TICK_MS = 50
TOL_DEG = 1.0            # a turn ends this close to its target
SLOW_DEG = 20.0          # within this, the turn slows down ...
MIN_DPS = 15.0           # ... but not below this (slower, the wheels stall)
TURN_TIMEOUT_S = 12.0
SETTLE_S = 0.8           # after a turn, the heading is read this much later to learn the slide
LEAD_S = (0.06, 0.0, 0.4)   # slide = rate x this: start, limits
KEEP_TARGET_DEG = 5.0
HOLD_GAIN = 1.5          # 1/s
HOLD_MAX_DPS = 15.0
DRIVE_TIMEOUT_S = 10.0
HOLD_LIMIT_S = 6.0       # an arrow key held: at most this long at a time (0.6 m at the usual 0.10 m/s)
KEY_REPEAT_MS = 60       # a release followed by a press within this is the keyboard's repeat
IMU_STALE_S = 0.3        # as motion_node
ODOM_STALE_S = 1.0
# what the stop button cancels: everything that sends /cmd_vel (lap first: it would only start its next move)
ACTIONS = ("lap", "drive", "turn", "navigate_to_pose", "navigate_through_poses", "follow_waypoints", "follow_path",
           "spin", "backup", "drive_on_heading")
FONT = ("Droid Sans Fallback", 12)


def wrap(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


def yaw_deg(q) -> float:
    return math.degrees(math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z)))


class PanelNode(Node):
    def __init__(self) -> None:
        super().__init__("teleop_panel")
        self.yaw = None                  # deg, unwrapped: goes on past 180, so a turn keeps the way it was asked
        self.gz = 0.0                    # turn rate, deg/s
        self.imu_t = self.odom_t = 0.0   # time.monotonic() of the last one
        self.odom = None
        self.sonic = None
        self.volts = None
        self.pub = self.create_publisher(Twist, "cmd_vel", 5)
        self.create_subscription(Imu, "imu/data", self._on_imu, 20)
        self.create_subscription(Odometry, "odom", self._on_odom, 10)
        self.create_subscription(Range, "ultrasonic", lambda m: setattr(self, "sonic", m.range), 5)
        self.create_subscription(BatteryState, "battery", lambda m: setattr(self, "volts", m.voltage if m.present
                                                                             else None), 2)
        self.cancels = {a: self.create_client(CancelGoal, f"{a}/_action/cancel_goal") for a in ACTIONS}

    def _on_imu(self, m: Imu) -> None:
        yaw = yaw_deg(m.orientation)
        self.yaw = yaw if self.yaw is None else self.yaw + wrap(yaw - self.yaw)
        self.gz = math.degrees(m.angular_velocity.z)
        self.imu_t = time.monotonic()

    def _on_odom(self, m: Odometry) -> None:
        self.odom = (m.pose.pose.position.x, m.pose.pose.position.y)
        self.odom_t = time.monotonic()

    def imu_ok(self) -> bool:
        return time.monotonic() - self.imu_t < IMU_STALE_S

    def odom_ok(self) -> bool:
        return self.odom is not None and time.monotonic() - self.odom_t < ODOM_STALE_S

    def cancel_all(self) -> None:
        """Cancel every goal of the actions that drive the car (an empty goal id and time 0: all of them)."""
        for client in self.cancels.values():
            if client.service_is_ready():
                client.call_async(CancelGoal.Request())

    def send(self, vx: float = 0.0, wz: float = 0.0) -> None:
        if not rclpy.ok():                # Ctrl+C: base_node stops the wheels 0.5 s after the last command
            return
        t = Twist()
        t.linear.x, t.angular.z = float(vx), float(wz)
        self.pub.publish(t)


class Panel:
    def __init__(self, node: PanelNode) -> None:
        self.n = node
        self.ref = None                  # heading taken as 0
        self.mode = None                 # None | ("hold", dir, heading, t) | ("turn", target, t) | ("drive", start, metres, dir, t, heading)
        self.down = {}                   # key -> the pending "really released" (after id), None while it is down
        self.why = ""                    # why the last move was stopped by itself
        self.lead = LEAD_S[0]            # s: the car slides on rate x this after a turn stops (learned)
        self.last_target = None
        self.root = root = tk.Tk()
        root.title("ROS 遙控")
        root.option_add("*Font", FONT)
        self.status = tk.StringVar(value="等待 IMU …")
        self.info = tk.StringVar(value="")
        tk.Label(root, textvariable=self.status, font=(FONT[0], 16)).grid(row=0, column=0, columnspan=5, pady=4)
        tk.Label(root, textvariable=self.info).grid(row=1, column=0, columnspan=5)

        row = 2
        for label, sign in (("左轉", 1), ("右轉", -1)):
            tk.Label(root, text=label).grid(row=row, column=0, sticky="e")
            for c, a in enumerate((5, 15, 45, 90)):
                tk.Button(root, text=f"{a}°", width=5, command=lambda a=a, s=sign: self.turn_by(s * a)).grid(
                    row=row, column=c + 1, padx=2, pady=2)
            row += 1
        tk.Label(root, text="面向").grid(row=row, column=0, sticky="e")
        for c, h in enumerate((0, 90, 180, -90)):
            tk.Button(root, text=f"{h}°", width=5, command=lambda h=h: self.turn_to(h)).grid(row=row, column=c + 1,
                                                                                         padx=2, pady=2)
        row += 1
        for label, sign in (("前進", 1), ("後退", -1)):
            tk.Label(root, text=label).grid(row=row, column=0, sticky="e")
            for c, cm in enumerate((5, 10, 20, 50)):
                tk.Button(root, text=f"{cm} cm", width=5, command=lambda cm=cm, s=sign: self.drive(s, cm / 100.0)).grid(
                    row=row, column=c + 1, padx=2, pady=2)
            row += 1

        self.speed = tk.DoubleVar(value=0.10)
        self.turn_max = tk.DoubleVar(value=40.0)
        tk.Label(root, text="直行 m/s").grid(row=row, column=0, sticky="e")
        tk.Scale(root, variable=self.speed, from_=0.05, to=0.20, resolution=0.01, orient="horizontal",
                 length=260).grid(row=row, column=1, columnspan=4)
        row += 1
        tk.Label(root, text="轉速 °/s").grid(row=row, column=0, sticky="e")
        tk.Scale(root, variable=self.turn_max, from_=MIN_DPS, to=60, resolution=5, orient="horizontal",
                 length=260).grid(row=row, column=1, columnspan=4)
        row += 1
        tk.Button(root, text="停 (空白鍵)", bg="#d33", fg="white", command=self.stop_all).grid(row=row, column=0,
                                                                                        columnspan=3, sticky="we",
                                                                                        padx=2, pady=4)
        tk.Button(root, text="現在方向 = 0°", command=self.zero).grid(row=row, column=3, columnspan=2, sticky="we",
                                                                    padx=2, pady=4)
        row += 1
        tk.Label(root, text="↑↓ 按住前進/後退　←→ 轉 15°（Shift 90°）", fg="#555").grid(row=row, column=0,
                                                                                columnspan=5, pady=2)

        for key, pressed, released in (("Up", lambda e: self.hold(1), lambda: self.release(1)),
                                       ("Down", lambda e: self.hold(-1), lambda: self.release(-1)),
                                       ("Left", lambda e: self.turn_by(90 if e.state & 1 else 15), None),     # 1: Shift
                                       ("Right", lambda e: self.turn_by(-90 if e.state & 1 else -15), None)):
            root.bind(f"<KeyPress-{key}>", lambda e, k=key, f=pressed: self._press(k, f, e))
            root.bind(f"<KeyRelease-{key}>", lambda e, k=key, f=released: self._release(k, f))
        root.bind("<FocusOut>", lambda e: self._focus_lost())
        root.bind("<space>", lambda e: self.stop_all())
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(TICK_MS, self.tick)

    # ---------------------------------------------------------------- keys
    def _press(self, key: str, act, event) -> None:
        if key in self.down:                          # held: the repeat's press
            if self.down[key] is not None:
                self.root.after_cancel(self.down[key])
                self.down[key] = None
            return
        self.down[key] = None
        act(event)

    def _release(self, key: str, act) -> None:
        def really() -> None:
            self.down.pop(key, None)
            if act is not None:
                act()
        if self.down.get(key, 0) is None:             # down, and no release pending
            self.down[key] = self.root.after(KEY_REPEAT_MS, really)

    def _focus_lost(self) -> None:
        """The keys' releases go to another window now."""
        for pending in self.down.values():
            if pending is not None:
                self.root.after_cancel(pending)
        self.down.clear()
        if self.mode and self.mode[0] == "hold":
            self.stop("視窗失去焦點")

    # ---------------------------------------------------------------- commands
    def heading(self) -> float | None:
        """Degrees turned from the heading taken as 0, + = left, past 180 too; None while the IMU is silent."""
        if self.n.yaw is None or not self.n.imu_ok():
            return None
        if self.ref is None:
            self.ref = self.n.yaw
        return self.n.yaw - self.ref

    def zero(self) -> None:
        if self.n.yaw is not None:
            self.ref = self.n.yaw

    def turn_by(self, deg: float) -> None:
        h = self.heading()
        if h is None:
            return
        if self.mode and self.mode[0] == "turn":
            base = self.mode[1]                       # presses during a turn add up
        elif self.last_target is not None and abs(h - self.last_target) < KEEP_TARGET_DEG:
            base = self.last_target                   # still where the last turn put it: count from its target
        else:
            base = h
        self.mode = ("turn", base + deg, self.now())

    def turn_to(self, deg: float) -> None:
        h = self.heading()
        if h is not None:
            self.mode = ("turn", h + wrap(deg - h), self.now())      # the shorter way round

    def drive(self, way: int, metres: float) -> None:
        h = self.heading()
        if self.n.odom_ok() and h is not None:
            self.mode = ("drive", self.n.odom, metres, way, self.now(), h)

    def hold(self, way: int) -> None:
        h = self.heading()
        if h is not None:
            self.mode = ("hold", way, h, self.now())

    def release(self, way: int) -> None:
        if self.mode and self.mode[:2] == ("hold", way):
            self.stop()

    def _learn_slide(self, target: float, err_at_stop: float, rate: float) -> None:
        """How long the car went on at the stop's rate, halfway toward it from the last turns."""
        h = self.heading()
        if h is None or self.mode is not None or abs(err_at_stop) > 10.0:
            return                                    # a new command came, or the turn timed out
        slid = abs(err_at_stop) + (h - target) * math.copysign(1.0, err_at_stop)
        self.lead = min(max(0.5 * self.lead + 0.5 * slid / rate, LEAD_S[1]), LEAD_S[2])

    def stop(self, why: str = "") -> None:
        """End the panel's own move."""
        if why or (self.mode and self.mode[0] != "turn"):
            self.last_target = None                   # moved: count the next turn from where it is
        self.mode = None
        self.why = why
        self.n.send()

    def stop_all(self) -> None:
        """The stop button and Space: whatever drives the car."""
        self.stop()
        self.n.cancel_all()

    def close(self) -> None:
        self.n.send()
        self.root.destroy()

    def now(self) -> float:
        return self.n.get_clock().now().nanoseconds * 1e-9

    @staticmethod
    def keep(target: float, h: float) -> float:
        """Turn rate (rad/s) that brings a straight drive back to its heading."""
        return math.radians(max(-HOLD_MAX_DPS, min(HOLD_MAX_DPS, HOLD_GAIN * wrap(target - h))))

    # ---------------------------------------------------------------- loop
    def tick(self) -> None:
        if not rclpy.ok():
            self.root.destroy()
            return
        h = self.heading()
        if self.mode is not None and h is None:
            self.stop("IMU 沒有資料，已停")
        elif self.mode is not None and self.mode[0] == "drive" and not self.n.odom_ok():
            self.stop("里程計沒有資料，已停")
        m = self.mode
        if m is None:
            pass
        elif m[0] == "hold":
            if self.now() - m[3] > HOLD_LIMIT_S:
                self.stop(f"按住滿 {HOLD_LIMIT_S:.0f} 秒，已停；放開再按")
            else:
                self.n.send(vx=m[1] * self.speed.get(), wz=self.keep(m[2], h))
        elif m[0] == "turn":
            err = m[1] - h
            toward = self.n.gz * math.copysign(1.0, err)          # deg/s toward the target
            slide = max(toward, 0.0) * self.lead
            if abs(err) <= max(TOL_DEG, slide) or self.now() - m[2] > TURN_TIMEOUT_S:
                self.stop()
                self.last_target = m[1]
                if toward > 5.0:
                    self.root.after(int(SETTLE_S * 1000), lambda t=m[1], e=err, r=toward: self._learn_slide(t, e, r))
            else:
                top = self.turn_max.get()
                rate = top if abs(err) > SLOW_DEG else MIN_DPS + (top - MIN_DPS) * abs(err) / SLOW_DEG
                self.n.send(wz=math.copysign(math.radians(rate), err))
        elif m[0] == "drive":
            (x0, y0), metres, way, t0, h0 = m[1], m[2], m[3], m[4], m[5]
            done = math.hypot(self.n.odom[0] - x0, self.n.odom[1] - y0)
            if done >= metres or self.now() - t0 > DRIVE_TIMEOUT_S:
                self.stop()
            else:
                self.n.send(vx=way * self.speed.get(), wz=self.keep(h0, h))

        if h is not None:
            what = {None: self.why or "停", "hold": "按住移動", "turn": "轉向", "drive": "直行"}[m[0] if m else None]
            target = f" → {wrap(m[1]):+.0f}°" if m and m[0] == "turn" else ""
            self.status.set(f"航向 {wrap(h):+6.1f}°{target}　{what}")
        elif self.n.yaw is not None:
            self.status.set(self.why or "IMU 沒有資料")
        o, s, v = self.n.odom, self.n.sonic, self.n.volts
        self.info.set("odom " + (f"({o[0]:+.2f}, {o[1]:+.2f}) m" if o else "—")
                      + "　超音波 " + (f"{s:.2f} m" if s is not None and math.isfinite(s) else "—")
                      + "　電池 " + (f"{v:.2f} V" if v else "—"))
        self.root.after(TICK_MS, self.tick)


def main() -> None:
    rclpy.init()
    node = PanelNode()
    spin = threading.Thread(target=lambda: _spin(node), daemon=True)
    spin.start()
    try:
        Panel(node).root.mainloop()
    except KeyboardInterrupt:
        pass
    finally:
        node.send()
        rclpy.try_shutdown()                          # ends the spin thread first
        spin.join(timeout=2.0)
        node.destroy_node()


def _spin(node: Node) -> None:
    try:
        rclpy.spin(node)
    except ExternalShutdownException:
        pass


if __name__ == "__main__":
    main()
