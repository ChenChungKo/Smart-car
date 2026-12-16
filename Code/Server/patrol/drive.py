"""From a path to wheel commands, and the one safety rule."""
from __future__ import annotations

import math

import numpy as np

from pose_kalman import wrap
from patrol.world import FREE, OCCUPIED, RES_M

LOOKAHEAD_M = 0.08
SPIN_ONLY_DEG = 35.0          # further than this off the path's heading the car only turns
TURN_GAIN, MAX_TURN = 2.0, math.radians(45.0)
MIN_SPEED = 0.09              # m/s: below this the wheels may not turn
STOP_S, STOP_EXTRA_M = 0.4, 0.03   # the body must be on seen-free floor this far ahead: speed x STOP_S + STOP_EXTRA_M
BODY_SLACK_M = 0.01           # the walls and the floor not seen yet: judged with the body this much larger
# Things on the map: the body may come no nearer than this. The map is off by the pose (~1-3 cm) and the foot line
# (~2 cm); with 1 cm the car touched blocks twice in a run (2026-11-14). The planner keeps --margin (6 cm), more than this.
CLEAR_M = 0.03
WALL_SIGMAS = 2.0
APPROACH_M = 0.005     # nearer to a wall by less than this within the stopping distance is not moving towards it (heading trim)
PWM_LIMIT = 2000
SPIN_AT_M = 0.015             # a turn on the spot waits until the car is this close to where the path turns
# Standing, a heading this close is left alone: the slowest turn the wheels make is ~15 deg/s and the gyro and the loop
# lag ~0.15 s, so a turn on the spot overshoots ~2 deg; asked for 1 deg it turned back and forth (110 reversals in a run).
HEADING_OK = math.radians(3.0)


class Follower:
    def __init__(self, speed: float):
        self.speed = speed

    def command(self, pose, path, goal):
        """(vx, vy, omega) in the body frame towards a point a little further along the path, and what it aimed at."""
        x, y, yaw = pose
        d = np.hypot(np.array([q[0] for q in path]) - x, np.array([q[1] for q in path]) - y)
        # where the path turns on the spot it has several poses at one place: the one the car's heading has reached
        near = np.flatnonzero(d <= d.min() + 1e-6)
        i = k = int(near[np.argmin([abs(wrap(path[n][2] - yaw)) for n in near])])
        along = 0.0
        while k < len(path) - 1 and along < LOOKAHEAD_M:
            along += math.hypot(path[k + 1][0] - path[k][0], path[k + 1][1] - path[k][1])
            k += 1
        tx, ty, tyaw = path[k]
        end = path[-1]
        if math.hypot(end[0] - goal.x, end[1] - goal.y) > RES_M:
            end = (end[0], end[1], end[2])      # the path ends elsewhere within the goal's tolerance: that end is the target
        else:
            end = (goal.x, goal.y, goal.yaw if goal.yaw is not None else end[2])   # the goal itself, off the 2 cm grid
        if k == len(path) - 1:
            tx, ty, tyaw = end
        err = wrap(tyaw - yaw)
        om = max(-MAX_TURN, min(MAX_TURN, TURN_GAIN * err))
        ex, ey = tx - x, ty - y
        dist = math.hypot(ex, ey)
        to_goal = math.hypot(end[0] - x, end[1] - y)
        scale = max(0.0, 1.0 - abs(math.degrees(err)) / SPIN_ONLY_DEG)
        speed = 0.0
        if scale > 0.0 and dist > 0.008:
            speed = max(MIN_SPEED, min(self.speed * scale, 2.0 * to_goal))
        wx, wy = (speed * ex / dist, speed * ey / dist) if speed > 0.0 else (0.0, 0.0)
        if speed == 0.0 and abs(err) < HEADING_OK:
            om = 0.0
        spin_at = None
        if scale == 0.0:
            # A turn on the spot: made where the plan makes its next turn (the map allowed it there), not here, and to
            # the heading the plan turns to there, not to one further on (that would skip the plan's own turns and
            # drive the car sideways or backwards, where the camera does not look).
            j = i
            while j < len(path) - 1 and abs(wrap(path[j + 1][2] - path[j][2])) < 1e-3:
                j += 1
            m = j
            while m < len(path) - 1 and math.hypot(path[m + 1][0] - path[j][0], path[m + 1][1] - path[j][1]) < 1e-6:
                m += 1
            spin_at, tyaw = path[j][:2], path[m][2]
            err = wrap(tyaw - yaw)
            om = max(-MAX_TURN, min(MAX_TURN, TURN_GAIN * err))
            if abs(err) < HEADING_OK:
                om = 0.0
            ex, ey = spin_at[0] - x, spin_at[1] - y
            gap = math.hypot(ex, ey)
            if gap > SPIN_AT_M:
                speed = max(MIN_SPEED, min(self.speed, 2.0 * gap))
                wx, wy, om = speed * ex / gap, speed * ey / gap, 0.0
        c, s = math.cos(yaw), math.sin(yaw)
        info = dict(path_index=i, target=[tx, ty, tyaw], off_path_m=float(d[i]), heading_err_deg=math.degrees(err), to_end_m=float(to_goal),
                    spin_at=None if spin_at is None else [float(spin_at[0]), float(spin_at[1])])
        return (c * wx + s * wy, -s * wx + c * wy, om), info


class Safety:
    """The body, where it will be within its stopping distance, must stand on floor that was seen free."""

    def __init__(self, half_l: float, half_w: float, arena_m):
        a = np.arange(-half_l - BODY_SLACK_M, half_l + BODY_SLACK_M + 1e-6, RES_M * 0.8)
        b = np.arange(-half_w - BODY_SLACK_M, half_w + BODY_SLACK_M + 1e-6, RES_M * 0.8)
        A, B = np.meshgrid(a, b, indexing="ij")
        self.body = np.column_stack([A.ravel(), B.ravel()])
        # the body itself: a cell any of these falls in has its centre within a cell's half of the body, which is the
        # planner's "body + 1 cm" on its 2 cm grid; floor not seen yet is judged with these, so the two agree
        self.core = (np.abs(self.body[:, 0]) <= half_l) & (np.abs(self.body[:, 1]) <= half_w)
        self.half = (half_l, half_w)
        self.arena = arena_m

    def cells(self, x, y, yaw):
        c, s = math.cos(yaw), math.sin(yaw)
        px, py = x + c * self.body[:, 0] - s * self.body[:, 1], y + s * self.body[:, 0] + c * self.body[:, 1]
        return np.rint(px / RES_M).astype(int), np.rint(py / RES_M).astype(int), px, py

    def gaps(self, pts: np.ndarray, x: float, y: float, yaw: float) -> np.ndarray:
        """Distance (m) from each point to the body's rectangle at (x, y, yaw); 0 inside."""
        c, s = math.cos(yaw), math.sin(yaw)
        dx, dy = pts[:, 0] - x, pts[:, 1] - y
        u, v = np.abs(c * dx + s * dy) - self.half[0], np.abs(-s * dx + c * dy) - self.half[1]
        return np.hypot(np.maximum(u, 0.0), np.maximum(v, 0.0))

    def check(self, log: np.ndarray, pose, cmd, unsure=(0.0, 0.0), reach_m=None):
        """(ok, detail). detail says what stands in the way and where, for the log.

        Things on the map: a move that takes the body nearer than CLEAR_M to one, and nearer than it is now, is refused
        (moving away from or along something already that close is not). unsure = 1 sigma of x and y. What the map holds
        was seen from the car, so it is where the map says relative to the car however unsure the pose; the walls are
        not. A move that takes the body nearer a wall than WALL_SIGMAS times that sigma (along the wall's normal) is
        refused likewise. Floor not seen yet may not come under the body. reach_m: how far the car is going (to the end
        of its path); it stops there, so no further is checked."""
        x, y, yaw = pose
        vx, vy, om = cmd
        c, s = math.cos(yaw), math.sin(yaw)
        wx, wy = c * vx - s * vy, s * vx + c * vy
        speed = math.hypot(wx, wy)
        if speed < 1e-4 and abs(om) < 1e-3:
            return True, dict(checked_m=0.0)
        ahead = speed * STOP_S + (STOP_EXTRA_M if speed > 1e-4 else 0.0)
        if reach_m is not None:
            ahead = min(ahead, reach_m + BODY_SLACK_M)
        nx, ny = log.shape
        i0, j0, hx, hy = self.cells(x, y, yaw)
        here = np.zeros((nx, ny), bool)
        ok0 = (i0 >= 0) & (i0 < nx) & (j0 >= 0) & (j0 < ny)
        here[i0[ok0], j0[ok0]] = True
        ux, uy = (wx / speed, wy / speed) if speed > 1e-4 else (0.0, 0.0)
        W, H = self.arena
        gap_now = (hx.min(), W - hx.max(), hy.min(), H - hy.max())
        # occupied cells within reach of the body over this move
        r = math.hypot(*self.half) + ahead + CLEAR_M + RES_M
        lo_i, hi_i = max(int((x - r) / RES_M), 0), min(int((x + r) / RES_M) + 1, nx)
        lo_j, hi_j = max(int((y - r) / RES_M), 0), min(int((y + r) / RES_M) + 1, ny)
        occ = np.argwhere(log[lo_i:hi_i, lo_j:hi_j] > OCCUPIED)
        occ = (occ + [lo_i, lo_j]) * RES_M
        d_now = self.gaps(occ, x, y, yaw) if len(occ) else np.zeros(0)
        keep = d_now > 0.0                           # under the body already: the map is wrong there, not the move
        occ, d_now = occ[keep], d_now[keep]
        for part in (0.5, 1.0):
            fx, fy, fyaw = x + ux * ahead * part, y + uy * ahead * part, yaw + om * STOP_S * part
            i, j, px, py = self.cells(fx, fy, fyaw)
            gap = (px.min(), W - px.max(), py.min(), H - py.max())
            for n, name in enumerate(("left", "right", "bottom", "top")):
                need = WALL_SIGMAS * unsure[n // 2]
                if gap[n] < gap_now[n] - APPROACH_M and gap[n] < need:
                    return False, dict(kind="wall", wall=name, gap_m=float(gap[n]), unsure_m=float(unsure[n // 2]), checked_m=ahead,
                                       note="this wall may be nearer than the pose says")
            i, j = np.clip(i, 0, nx - 1), np.clip(j, 0, ny - 1)
            new = ~here[i, j]                     # where the body already stands is not in question
            wall = new & ((i == 0) | (i == nx - 1) | (j == 0) | (j == ny - 1))
            if wall.any():
                n = int(np.flatnonzero(wall)[0])
                return False, dict(kind="wall", at=[float(px[n]), float(py[n])], checked_m=ahead, points=int(wall.sum()))
            if len(occ):
                d = self.gaps(occ, fx, fy, fyaw)
                bad = (d < CLEAR_M) & (d < d_now - 1e-3)
                if bad.any():
                    n = int(np.argmin(np.where(bad, d, 9.0)))
                    return False, dict(kind="occupied", at=[float(occ[n, 0]), float(occ[n, 1])], gap_m=float(d[n]), checked_m=ahead, points=int(bad.sum()))
            v = log[i, j]
            bad = new & self.core & (v >= FREE) & (v <= OCCUPIED)
            if bad.any():
                n = int(np.flatnonzero(bad)[0])
                return False, dict(kind="unseen", at=[float(px[n]), float(py[n])], log_odds=float(v[n]), checked_m=ahead, points=int(bad.sum()))
        return True, dict(checked_m=ahead)


class Wheels:
    def __init__(self, car, i2c_lock):
        self.car, self.i2c = car, i2c_lock
        self.vf, self.vs = float(car.motion["forward_mps"]), float(car.strafe_mps)
        self.fwd, self.side, self.turn = (np.array(car._pwm(k), float) for k in ("forward", "strafe_left", "left"))
        self.w_nom = math.radians(float(car.motion["turn_left_dps"]))
        curve = car.motion.get("turn_curve_pwm_dps")     # measured with the gyro: below about 500 the car does not turn at all
        self.curve = None if not curve else (np.array([c[1] for c in curve], float), np.array([c[0] for c in curve], float))
        self.pwm = [0, 0, 0, 0]

    def mix(self, vx: float, vy: float, om: float) -> list:
        """Wheel duties. Turning on the spot uses the measured curve (rate -> duty); added to a move, the turn is linear."""
        if self.curve is not None and abs(vx) < 1e-4 and abs(vy) < 1e-4:
            rate = abs(math.degrees(om))
            if rate < 0.5:
                return [0, 0, 0, 0]
            duty = float(np.interp(rate, self.curve[0], self.curve[1]))
            if rate < self.curve[0][1]:
                duty = float(self.curve[1][1])            # the slowest turn the wheels can make
            return [int(v) for v in np.sign(self.turn) * duty * (1 if om > 0 else -1)]
        w = (vx / self.vf) * self.fwd + (vy / self.vs) * self.side + (om / self.w_nom) * self.turn
        peak = float(np.abs(w).max())
        if peak > PWM_LIMIT:
            w *= PWM_LIMIT / peak
        return [int(v) for v in w]

    def send(self, vx: float, vy: float, om: float) -> list:
        pwm = self.mix(vx, vy, om)
        self.pwm = pwm
        if self.car.motor is not None:
            with self.i2c:
                if max(abs(v) for v in pwm) < 1:
                    self.car.stop()
                else:
                    self.car.drive(tuple(pwm))
        return pwm

    def stop(self) -> None:
        self.pwm = [0, 0, 0, 0]
        with self.i2c:
            self.car.stop()
