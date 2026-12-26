"""What the IMU's pitch says about one straight drive: on the floor, going up, on a level top, going down, on the floor
again; and the height profile of the way, from the pitch and the speed along the surface.

Layout A's ramp (2026-12-07, tools/ramp_test.py): 17 deg wedges, a 7.5 cm platform; up a wedge the car covers 0.84 of
the flat floor's speed, down one 1.19. From the IMU alone over the whole ramp: top 7.8 cm (7.5 true), 95 cm long (97).
The pitch is the IMU module's own (Gy95t rpy_deg): against gravity, as the ramp is (not against the floor where the
drive starts: that leans up to 2.5 deg, which summed over a metre put the platform 1.7 cm too high).
"""
from __future__ import annotations

import math

SLOPE_DEG = 5.0      # |pitch| past this is a slope: the flat floor leans the car 2.5 deg at most
CLIMB_DEG = 10.0     # past this the car is surely on a wedge, going up or down it
LEVEL_DEG = 3.0      # |pitch| within this ...
LEVEL_S = 0.3        # ... for this long is level again (all four wheels on one level)
AXLE_M = 0.07        # the axles ahead of / behind the car's centre: up the wedge the pitch went 0 -> 17 deg over about 14 cm
                     # (front wheels on the wedge to rear wheels on it; not measured with a ruler)
UP_SCALE = 25.3 / 30.0
DOWN_SCALE = 35.8 / 30.0     # (these two: one 30 cm drive each, 12/07; still RampTrack's, whose speed most tools give it without the battery's scale)
SLOPE_LOSS_MPS = 0.32        # speed lost per sine of the climb (won going down), whatever the battery and the speed. All 21 recorded drives over
                             # the ramp (12/07..26, 7.0-8.0 V), by the way driven and the ramp's height: a few % too far (ROS laps +2.7 cm in 105,
                             # rms 4.2; the two scales above on the battery's speed: +9.8, 10.2)


def slope_speed(speed_mps: float, climb_deg: float) -> float:
    """The speed (>= 0) along a slope climbed at climb_deg (< 0: going down it) by a car whose wheels are given speed_mps on the floor."""
    if abs(climb_deg) <= LEVEL_DEG:                  # the floor itself leans, and the pitch is off by, 1-2 deg
        return speed_mps
    return max(speed_mps - SLOPE_LOSS_MPS * math.sin(math.radians(climb_deg)), 0.0)


class RampTrack:
    """Feed it every IMU sample of a straight drive (add); `phase` is floor, up, top, down; `over` once it has gone up
    and down again and stands level; `samples` the way: (t, x m along the drive, z m up, pitch deg)."""

    def __init__(self, speed_mps: float, sign: float = 1.0):
        self.v, self.sign = speed_mps, sign          # sign -1: driving backward
        self.t = None
        self.x = self.z = 0.0
        self.phase = "floor"
        self.went_up = self.went_down = False
        self.level_since = None
        self.tilted_since = None
        self.samples: list[tuple[float, float, float, float]] = []

    def add(self, t: float, pitch_deg: float) -> None:
        p = pitch_deg
        climb = self.sign * p                        # > 0: this drive goes uphill (forward nose up, back nose down)
        if self.t is not None:
            scale = UP_SCALE if climb > SLOPE_DEG else DOWN_SCALE if climb < -SLOPE_DEG else 1.0
            ds = self.v * scale * (t - self.t)
            self.x += ds * math.cos(math.radians(p))
            self.z += ds * math.sin(math.radians(climb))
        self.t = t
        self.samples.append((t, self.x, self.z, pitch_deg))
        self.tilted_since = (self.tilted_since or t) if abs(p) > SLOPE_DEG else None
        self.level_since = (self.level_since or t) if abs(p) < LEVEL_DEG else None
        level = self.level_since is not None and t - self.level_since >= LEVEL_S
        if climb > CLIMB_DEG:
            self.phase, self.went_up = "up", True
        elif climb < -CLIMB_DEG:
            self.phase, self.went_down = "down", True
        elif level and self.phase == "up":
            self.phase = "top"
        elif level and self.phase == "down":
            self.phase = "floor"

    def tilted(self, for_s: float = 0.0) -> bool:
        """On a slope (|pitch| past SLOPE_DEG) for at least `for_s`."""
        return self.tilted_since is not None and self.t - self.tilted_since >= for_s

    @property
    def over(self) -> bool:
        return self.went_up and self.went_down and self.phase == "floor"

    @property
    def sloped(self) -> bool:
        """Was it on a slope at all."""
        return any(abs(s[3]) > SLOPE_DEG for s in self.samples)

    def wheel_way(self, above_m: float = 0.01) -> list[tuple[float, float]]:
        """Where the wheels stood above the floor: (m along the car's own forward from the drive's start, m up), front
        and rear axle, from the centre's height and the pitch (the centre is self.sign * x along)."""
        out = []
        for _t, x, z, p in self.samples:
            lift = AXLE_M * math.sin(math.radians(p))
            for at, h in ((self.sign * x + AXLE_M, z + lift), (self.sign * x - AXLE_M, z - lift)):
                if h > above_m:
                    out.append((at, h))
        return out

    def text(self) -> str:
        if not self.samples:
            return "no IMU samples"
        ps = [s[3] for s in self.samples]
        return (f"pitch {min(ps):+.1f} .. {max(ps):+.1f} deg, highest {max(s[2] for s in self.samples) * 100:.1f} cm, "
                f"{self.x * 100:.0f} cm along (from the IMU), phase {self.phase}")
