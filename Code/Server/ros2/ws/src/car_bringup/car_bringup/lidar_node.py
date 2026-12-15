"""The LSLIDAR N10 on a serial port -> /scan (sensor_msgs/LaserScan), one scan per turn (~10 Hz).

The N10 (Leishen's protocol V1.1.1) talks at 230400 baud in 58-byte packets
    A5 5A 3A | speed (2) | start angle x100 (2) | 16 x (distance mm hi, lo, intensity) | end angle x100 (2) | sum
where speed is the time of 1/24 turn in us (4166 = 10 Hz) and the last byte is the sum of the other 57 bytes & 0xFF.
It streams as soon as it has power.

The motor: a 188-byte command A5 5A 55, zeros, [184] [185], FA FB. 01 01 starts it; 03 00 stops it and the data
(as Leishen's ROS 2 driver sends; the protocol document's 01 00 did nothing on our unit). The node starts the motor
when it opens the port and stops it when it closes, and ~/motor (std_srvs/SetBool) turns it on and off in between.
Whenever the data (re)starts - the port opened, the motor turned on, data back after a gap - the turns of the first
`settle_time` s are dropped: right after a start the N10 sends ~0.12 s of made-up packets (angles in even 12 deg
steps), then spins up for ~1.5 s (speed 4000-9400 us, packets spanning up to 340 deg). After that a turn is published
only if the speed stayed within `speed_tolerance` through it, no packet spans more than MAX_SPAN and its packets
cover at least 90% of a circle; a gap in the data drops the turn it fell in.

The lidar's angles grow clockwise seen from above, 0 at the triangle on its top; ROS angles grow anticlockwise, so
angle = -lidar angle, and the laser frame's x is the triangle. Each turn is binned into `bins` equal steps
(slam_toolbox wants the same number of readings in every scan), the nearest point per bin; distance 0 = no echo
-> +inf (REP 117).

Echoes off the car itself are dropped: with body_length/body_width (the car's outline, centred on base_link) and the
lidar's mount on base_link (mount_x, mount_y, mount_yaw_deg), a point that falls inside the outline (+ body_margin) is
the car, not the world; those directions read +inf (nothing seen), so the car is never mapped as an obstacle.
"""
from __future__ import annotations

import math
import threading
import time

import rclpy
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from std_srvs.srv import SetBool

PACKET = 58
POINTS = 16
GAP = 0.3          # s without packets: the turn under way is incomplete
MAX_SPAN = 30.0    # deg; a packet spans ~12 at 10 Hz


def parse(buf: bytearray):
    """Pull whole, checked packets off the front of buf. Yields (start_deg, span_deg, speed_us, [(mm, intensity)] * 16)."""
    i = 0
    n = len(buf)
    while i + PACKET <= n:
        if buf[i] != 0xA5 or buf[i + 1] != 0x5A or buf[i + 2] != PACKET:
            i += 1
            continue
        p = buf[i:i + PACKET]
        if sum(p[:PACKET - 1]) & 0xFF != p[PACKET - 1]:
            i += 1
            continue
        a0 = (p[5] * 256 + p[6]) / 100.0
        a1 = (p[55] * 256 + p[56]) / 100.0
        pts = [(p[7 + 3 * k] * 256 + p[8 + 3 * k], p[9 + 3 * k]) for k in range(POINTS)]
        yield a0, (a1 - a0) % 360.0, p[3] * 256 + p[4], pts
        i += PACKET
    del buf[:i]


def motor_command(on: bool) -> bytes:
    d = bytearray(188)
    d[0:3] = b"\xA5\x5A\x55"
    d[184], d[185] = (0x01, 0x01) if on else (0x03, 0x00)
    d[186:188] = b"\xFA\xFB"
    return bytes(d)


class LidarNode(Node):
    def __init__(self) -> None:
        super().__init__("lidar_node")
        self.port = self.declare_parameter(
            "port", "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5CF0021745-if00").value   # ttyACM0/1 can change
        self.baud = int(self.declare_parameter("baud", 230400).value)
        self.frame = self.declare_parameter("frame_id", "laser").value
        self.bins = int(self.declare_parameter("bins", 480).value)          # 0.75 deg; the lidar gives ~450 a turn
        self.range_min = float(self.declare_parameter("range_min", 0.03).value)
        self.range_max = float(self.declare_parameter("range_max", 12.0).value)
        self.speed_tol = float(self.declare_parameter("speed_tolerance", 0.05).value)
        self.settle = float(self.declare_parameter("settle_time", 2.0).value)
        self.mount = (float(self.declare_parameter("mount_x", 0.0).value),
                      float(self.declare_parameter("mount_y", 0.0).value),
                      math.radians(float(self.declare_parameter("mount_yaw_deg", 0.0).value)))
        margin = float(self.declare_parameter("body_margin", 0.015).value)
        half_l = float(self.declare_parameter("body_length", 0.0).value) / 2
        half_w = float(self.declare_parameter("body_width", 0.0).value) / 2
        self.body = (half_l + margin, half_w + margin) if half_l > 0 and half_w > 0 else None
        self.dropped = 0                         # car echoes in the last turn
        self.pub = self.create_publisher(LaserScan, "scan", 10)
        self.motor_on = True                     # what we want; the read thread sends it
        self.motor_sent = None                   # what the lidar was last told on this port
        self.create_service(SetBool, "~/motor", self._on_motor)
        self.halt = threading.Event()
        self.turns = 0
        self.thread = threading.Thread(target=self._read_loop, daemon=True, name="lidar")
        self.thread.start()

    def _on_motor(self, req, res):
        self.motor_on = bool(req.data)
        res.success = True
        res.message = "motor on" if self.motor_on else "motor off"
        return res

    def _new_turn(self):
        return [math.inf] * self.bins, [0.0] * self.bins

    def _read_loop(self) -> None:
        """Open the port and read; if it fails or drops (unplugged, or a second program on the same port:
        "device reports readiness to read but returned no data"), say so once and try again every second."""
        import serial
        said = None
        while not self.halt.is_set():
            try:
                with serial.Serial(self.port, self.baud, timeout=0.2) as ser:
                    ser.reset_input_buffer()
                    self.get_logger().info(f"reading {self.port} at {self.baud}")
                    said = None
                    self.motor_sent = None
                    try:
                        self._read_port(ser)
                    finally:
                        self._send_motor(ser, False, say=False)   # leaving: stop the motor (rosout may be gone)
                    return
            except (serial.SerialException, OSError) as e:
                if said != str(e):
                    self.get_logger().error(f"{self.port}: {e} (is another program reading it?) - retrying each second")
                    said = str(e)
                self.halt.wait(1.0)

    def _send_motor(self, ser, on: bool, say: bool = True) -> None:
        ser.write(motor_command(on))
        ser.flush()
        self.motor_sent = on
        if say:
            self.get_logger().info("motor on" if on else "motor off")

    def _read_port(self, ser) -> None:
        buf = bytearray()
        ranges, inten = self._new_turn()
        step = 2 * math.pi / self.bins
        last_deg = None
        turn_start = None
        speeds = None                    # (min, max) speed through the turn under way
        cover = 0.0                      # degrees its packets span
        bad = False                      # a packet in it spans too much
        settle_until = time.monotonic() + self.settle
        last_data = time.monotonic()
        said_silent = False
        dropped = 0
        unsteady = 0                     # turns dropped while the speed changed
        while not self.halt.is_set():
            if self.motor_sent != self.motor_on:
                self._send_motor(ser, self.motor_on)
                last_data = time.monotonic()
                settle_until = last_data + self.settle
            chunk = ser.read(ser.in_waiting or 1)   # what has come (a 1024-byte read waits ~60 ms: turn times jitter)
            now = time.monotonic()
            if not chunk:
                if now - last_data > 2.0 and not said_silent and self.motor_sent:
                    self.get_logger().warn(f"no packets for 2 s on {self.port} (power? baud {self.baud}?)")
                    said_silent = True
                continue
            buf += chunk
            if now - last_data > GAP:          # data stopped and came back: what we had is not a whole turn
                last_deg = turn_start = speeds = None
                cover = 0.0
                bad = False
                settle_until = now + self.settle
            got = False
            for a0, span, speed, pts in parse(buf):
                got = True
                for k, (mm, it) in enumerate(pts):
                    deg = (a0 + span * k / (POINTS - 1)) % 360.0
                    if last_deg is not None and deg < last_deg - 180.0:     # wrapped: one turn done
                        if turn_start is not None:
                            if (now >= settle_until and not bad and cover >= 324.0
                                    and speeds[1] <= speeds[0] * (1 + self.speed_tol)):
                                self._publish(ranges, inten, turn_start, now)
                                if unsteady:
                                    self.get_logger().info(f"spinning steadily; dropped {unsteady} turns before")
                                    unsteady = 0
                            else:
                                unsteady += 1
                        ranges, inten = self._new_turn()
                        turn_start, self.dropped, dropped = now, dropped, 0
                        speeds = None
                        cover = 0.0
                        bad = False
                    last_deg = deg
                    if mm == 0xFFFF or mm == 0:
                        continue
                    r = mm / 1000.0
                    if r < self.range_min or r > self.range_max:
                        continue
                    ang = math.remainder(-math.radians(deg), 2 * math.pi)     # anticlockwise, [-pi, pi]
                    if self.body is not None and self._on_car(r, ang):
                        dropped += 1
                        continue
                    b = int((ang + math.pi) / step) % self.bins
                    if r < ranges[b]:
                        ranges[b], inten[b] = r, float(it)
                speeds = (speed, speed) if speeds is None else (min(speeds[0], speed), max(speeds[1], speed))
                cover += span * POINTS / (POINTS - 1)
                bad = bad or span > MAX_SPAN
            if got:
                last_data = now
                if said_silent:
                    self.get_logger().info("packets again")
                    said_silent = False

    def _on_car(self, r: float, ang: float) -> bool:
        mx, my, myaw = self.mount
        x = mx + r * math.cos(ang + myaw)
        y = my + r * math.sin(ang + myaw)
        return abs(x) <= self.body[0] and abs(y) <= self.body[1]

    def _publish(self, ranges, inten, t0: float, t1: float) -> None:
        msg = LaserScan()
        # the turn's middle, in ROS time: the scan is taken over t0..t1 (monotonic), published at t1
        age = (t1 - t0) / 2.0
        msg.header.stamp = (self.get_clock().now() - Duration(seconds=age)).to_msg()
        msg.header.frame_id = self.frame
        step = 2 * math.pi / self.bins
        msg.angle_min = -math.pi + step / 2
        msg.angle_increment = step
        msg.angle_max = msg.angle_min + step * (self.bins - 1)
        msg.scan_time = t1 - t0
        msg.time_increment = 0.0
        msg.range_min, msg.range_max = self.range_min, self.range_max
        msg.ranges, msg.intensities = ranges, inten
        self.pub.publish(msg)
        self.turns += 1
        if self.turns == 20:
            seen = sum(1 for r in ranges if math.isfinite(r))
            self.get_logger().info(f"scanning: {1.0 / max(msg.scan_time, 1e-3):.1f} Hz, {seen}/{self.bins} bins with an echo"
                                   + (f", {self.dropped} echoes off the car dropped" if self.body else ""))

    def destroy_node(self) -> bool:
        self.halt.set()
        self.thread.join(timeout=1.0)            # let it stop the motor before the process ends
        return super().destroy_node()


def main() -> None:
    rclpy.init()
    node = LidarNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
