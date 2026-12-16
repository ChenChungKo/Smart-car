"""Where the ultrasonic is on the car, from car_nav.json "sonic" (one place for every program, ROS too).

The sensor sits on the gimbal: its face is SONIC_ARM_M ahead of the pan axis, and the pan axis SONIC_PIVOT_M ahead
of the car's centre on its centre line. Facing a way at pan p (deg, + = left) the face is at
(SONIC_PIVOT_M + SONIC_ARM_M cos p, SONIC_ARM_M sin p) in the car's frame (x forward, y left).
"""
from __future__ import annotations

import json
from pathlib import Path

_SONIC = json.loads((Path(__file__).resolve().parent / "car_nav.json").read_text(encoding="utf-8"))["sonic"]
SONIC_PIVOT_M = float(_SONIC["pivot_x_m"])
SONIC_ARM_M = float(_SONIC["arm_m"])
