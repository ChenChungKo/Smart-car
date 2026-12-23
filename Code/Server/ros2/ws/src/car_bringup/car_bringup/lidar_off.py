"""Stops the N10's motor when the launch ends: Leishen's driver leaves it spinning (lidar_launch.py starts this with it).

It waits without touching the port (held open, a replugged board would come back under another name) until it is told
to end (Ctrl+C, SIGTERM), then writes the stop command to the port itself: the driver is ending at the same moment,
so its /lidar/motor_control may no longer be heard. Not if the launch is killed (kill -9) or the Pi loses power.

    ros2 run car_bringup lidar_off <port>          waits, stops the motor on Ctrl+C
"""
from __future__ import annotations

import signal
import sys
import threading
import time

BAUD = 230400
TRY_S = 3.0          # launch kills what has not ended 5 s after Ctrl+C
AGAIN_S = 0.4        # sent once more this much later: the driver may still have been using the port


def motor_command(on: bool) -> bytes:
    d = bytearray(188)
    d[0:3] = b"\xA5\x5A\x55"
    d[184], d[185] = (0x01, 0x01) if on else (0x03, 0x00)
    d[186:188] = b"\xFA\xFB"
    return bytes(d)


def stop_motor(port: str, baud: int = BAUD) -> str:
    """Writes the stop command twice; "" or why it could not."""
    import serial
    why, sent, end = "", 0, time.monotonic() + TRY_S
    while sent < 2 and time.monotonic() < end:
        try:
            with serial.Serial(port, baud, timeout=0.2, write_timeout=1.0) as ser:
                ser.write(motor_command(False))
                ser.flush()
            sent += 1
        except (serial.SerialException, OSError) as exc:
            why = str(exc)
        time.sleep(AGAIN_S)
    return "" if sent else why or "timed out"


def main() -> None:
    port = sys.argv[1]
    told = threading.Event()
    for s in (signal.SIGINT, signal.SIGTERM):        # Ctrl+C arrives twice (the terminal and launch): both only set it
        signal.signal(s, lambda *_: told.set())
    told.wait()
    why = stop_motor(port)
    print(f"lidar motor NOT stopped ({port}: {why})" if why else "lidar motor stopped", flush=True)


if __name__ == "__main__":
    main()
