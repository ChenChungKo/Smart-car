"""The Pi's own supply while the car runs: under-voltage and throttling flags, the 5 V input, into the run's events.

The motors and the Pi share the battery; under load the 5 V rail sags (4.78 V measured 2026-11-14 at 76 % charge) and with a
weaker battery the Pi has gone down mid-run. These records say whether a run ended that way.
"""
from __future__ import annotations

import re
import subprocess
import threading

FLAGS = {0: "under-voltage now", 1: "frequency capped now", 2: "throttled now", 16: "under-voltage since boot",
         17: "frequency capped since boot", 18: "throttled since boot"}


def _read(args: list) -> str:
    try:
        return subprocess.run(["vcgencmd", *args], capture_output=True, text=True, timeout=1.0).stdout.strip()
    except Exception:  # noqa: BLE001  no vcgencmd: nothing to watch
        return ""


class PowerWatch(threading.Thread):
    def __init__(self, recorder, every_s: float = 1.0):
        super().__init__(daemon=True)
        self.rec, self.every = recorder, every_s
        self.halt = threading.Event()
        self.flags, self.lowest_5v = None, None

    def run(self) -> None:
        while not self.halt.wait(self.every):
            m = re.search(r"0x([0-9a-fA-F]+)", _read(["get_throttled"]))
            v = re.search(r"=([0-9.]+)V", _read(["pmic_read_adc", "EXT5V_V"]))
            volts = float(v.group(1)) if v else None
            if volts is not None and (self.lowest_5v is None or volts < self.lowest_5v):
                self.lowest_5v = volts
            flags = int(m.group(1), 16) if m else None
            if flags is not None and flags != self.flags:
                self.flags = flags
                self.rec.event("power", throttled=hex(flags), meaning=[t for b, t in FLAGS.items() if flags >> b & 1],
                               ext5v=volts, lowest_5v=self.lowest_5v)
