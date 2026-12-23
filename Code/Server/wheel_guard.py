"""Who has the wheels, and what stops them when that program is gone.

The motor board (PCA9685) keeps the last duty it was given: a program that is killed, crashes or hangs while the car drives
leaves the wheels turning, and two programs that both have the wheels undo each other's stop. motor.Ordinary_Car, which every
program of the car drives through, uses this module for both:

  one at a time   take() before the first duty. The one that has them holds a lock on a file in memory (STATE), which the
                  kernel gives back however that program ends; everybody else gets WheelsBusy with its name. ROS 2's
                  base_node takes them armed or not: while ROS runs the car is ROS's.
  a guard         a small process of its own (this file with --guard, started by the first program that needs it). While the
                  wheels are marked as turning it looks LOOKS a second: the program is gone, or one that beat()s has not for
                  SILENT_S, or its own stop did not get through to the board (stop_failed) -> it writes the stop itself, again
                  and again until the board has taken it. It ends by itself when nobody has had the wheels for IDLE_S.

STATE and the locks work between the Pi and ROS 2's container (run.sh: --ipc=host, one kernel). ros2/run.sh starts the guard on
the Pi, so it also outlives the whole container. What nothing here can help with: the Pi itself hanging or losing power.

    python3 wheel_guard.py            # who has the wheels, are they marked as turning, is there a guard
"""
from __future__ import annotations

import fcntl
import mmap
import os
import struct
import subprocess
import sys
import time
from pathlib import Path

STATE = Path(os.environ.get("CAR_WHEELS_STATE", "/dev/shm/car_wheels"))
LOG = Path("/tmp/car_wheel_guard.log")
SIZE = 256
BEAT, TURNING, STOPS, LOOKED, OWED = 0, 8, 16, 24, 32     # doubles: when it last said it is alive (0: it does not), 1 = turning, how
NAME, NAME_BYTES = 64, 96       # often the guard has stopped them, when the guard last looked, 1 = a stop failed; who has the wheels
OWNER, GUARD = 0, 1                              # the bytes that are locked
SILENT_S = 0.6            # base_node beats 20 times a second; its longest gap in the recorded laps (12/14) was 0.39 s
LOOKS = 20
AGAIN_S = 0.5             # a program that hangs may wake up in the middle of its own write
IDLE_S = 60.0
BOARD, FIRST_REGISTER, CHANNELS, FULL = 0x40, 0x06, 8, 4095      # as motor.py stops: both sides of all four wheels full on


class WheelsBusy(RuntimeError):
    pass


class _State:
    """The file. Its locks belong to the process and go when it closes the file: one _State in a process, never closed."""

    def __init__(self):
        try:
            self.fd = os.open(STATE, os.O_RDWR | os.O_CLOEXEC)
        except FileNotFoundError:
            new = STATE.with_name(f"{STATE.name}.{os.getpid()}")          # whole before it is there; the Pi's user and the
            fd = os.open(new, os.O_RDWR | os.O_CREAT | os.O_EXCL)         # container's root both write it
            os.ftruncate(fd, SIZE)
            os.fchmod(fd, 0o666)
            os.close(fd)
            try:
                os.link(new, STATE)
            except FileExistsError:
                pass
            os.unlink(new)
            self.fd = os.open(STATE, os.O_RDWR | os.O_CLOEXEC)
        self.map = mmap.mmap(self.fd, SIZE)

    def get(self, at: int) -> float:
        return struct.unpack_from("d", self.map, at)[0]

    def put(self, at: int, value: float) -> None:
        struct.pack_into("d", self.map, at, value)

    def lock(self, byte: int) -> bool:
        try:
            fcntl.lockf(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB, 1, byte)
            return True
        except OSError:
            return False

    def unlock(self, byte: int) -> None:
        fcntl.lockf(self.fd, fcntl.LOCK_UN, 1, byte)

    def locked(self, byte: int) -> bool:
        """By another process. Only asks, takes nothing."""
        ask = struct.pack("hhqqi0q", fcntl.F_WRLCK, os.SEEK_SET, byte, 1, 0)
        return struct.unpack("hhqqi0q", fcntl.fcntl(self.fd, fcntl.F_GETLK, ask))[0] != fcntl.F_UNLCK

    @property
    def name(self) -> str:
        return self.map[NAME:NAME + NAME_BYTES].rstrip(b"\0").decode(errors="replace")

    @name.setter
    def name(self, text: str) -> None:
        self.map[NAME:NAME + NAME_BYTES] = text.encode()[:NAME_BYTES].ljust(NAME_BYTES, b"\0")


_state: _State | None = None
_mine = 0                                        # how many times this process has taken the wheels
_checked = 0.0                                   # when it last looked whether there is a guard


def _open() -> _State:
    global _state
    if _state is None:
        _state = _State()
    return _state


# ---- the program that drives ----------------------------------------------------------------------------------
def owner() -> str:
    """The other program that has the wheels, "" if none has."""
    s = _open()
    return (s.name or "another program") if s.locked(OWNER) else ""


def refuse(who: str = "") -> None:
    """End this program with a message if another one has the car: before it opens the cameras and the IMU."""
    who = who or owner()
    if who:
        raise SystemExit(f"{who} 正在使用車子：請先結束它，再開始這支程式。")


def take(name: str = "") -> None:
    """The wheels are this program's until it ends (or release()); WheelsBusy if they are another's."""
    global _mine
    s = _open()
    if not _mine:
        if not s.lock(OWNER):
            raise WheelsBusy(f"the wheels are in use by {s.name or 'another program'}: end it first (車輪正被它使用，請先結束它)")
        if s.get(TURNING):                       # the last one ended while driving, and no guard has seen it
            try:
                stop_board()
                s.put(TURNING, 0.0)
            except OSError as exc:               # stays marked: the guard goes on trying
                s.put(OWED, 1.0)
                print(f"WARNING: the last program ended while driving, and the motor board does not answer: {exc!r}", flush=True)
        s.put(BEAT, 0.0)
        s.name = name or Path(sys.argv[0]).name or "python"
    _mine += 1
    if not guarded():
        start_guard()
        until = time.monotonic() + 3.0
        while not guarded() and time.monotonic() < until:
            time.sleep(0.02)
        if not guarded():
            print("WARNING: no wheel guard: if this program is killed while driving, the wheels go on turning", flush=True)


def release() -> None:
    global _mine
    if _mine:
        _mine -= 1
        if not _mine:
            _open().unlock(OWNER)


def turning(on: bool) -> None:
    """True before the wheels are given a duty, False after they have been stopped (not when the stop failed)."""
    if on:
        _keep_guard()
    _open().put(OWED, 0.0)
    _open().put(TURNING, 1.0 if on else 0.0)


def stop_failed() -> None:
    """The stop did not get through to the board: the guard goes on trying, whatever this program does with the error. A new duty
    (turning(True)) or a stop that works takes it back."""
    _open().put(OWED, 1.0)
    if not guarded():
        start_guard()


def marked() -> bool:
    """Are the wheels marked as turning? After a stop: it did not get through to the board."""
    return bool(_open().get(TURNING))


def beat() -> None:
    """A program that calls this at least every SILENT_S / 2 while it drives is also stopped when it hangs."""
    _keep_guard()
    _open().put(BEAT, time.monotonic())


def stops() -> int:
    """How often the guard has stopped the wheels: when it changes, the board no longer has the duty it was last given."""
    return int(_open().get(STOPS))


def guarded() -> bool:
    return _open().locked(GUARD)


def _keep_guard() -> None:
    """Another one if the last is gone, without waiting for it."""
    global _checked
    now = time.monotonic()
    if now - _checked > 1.0:
        _checked = now
        if not guarded():
            start_guard()


def start_guard() -> None:
    try:
        subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--guard"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, start_new_session=True)       # its own session: Ctrl+C is not for it
    except OSError as exc:
        print(f"no wheel guard: {exc}", flush=True)


# ---- the guard ------------------------------------------------------------------------------------------------
def stop_board() -> None:
    """All four wheels stopped, as motor.Ordinary_Car.set_motor_model(0, 0, 0, 0), without touching the board's mode (the gimbal's
    servos are on the same board). The I2C bus can fail in bursts (2026-12-23: a few of up to 12 s, about every sixth access, then
    60000 without one; the cause is not known): every write is tried again by itself, since all 32 in a row would hardly ever get
    through a burst. OSError if one of them does not in 50 ms."""
    import smbus
    bus = smbus.SMBus(1)
    try:
        for channel in range(CHANNELS):
            for k, value in enumerate((0, 0, FULL & 0xFF, FULL >> 8)):
                give_up = time.monotonic() + 0.05
                while True:
                    try:
                        bus.write_byte_data(BOARD, FIRST_REGISTER + 4 * channel + k, value)
                        break
                    except OSError:
                        if time.monotonic() > give_up:
                            raise
                        time.sleep(0.001)
    finally:
        bus.close()


def _say(text: str) -> None:
    try:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + text + "\n")
    except OSError:
        pass


def guard() -> None:
    s = _open()
    if not s.lock(GUARD):
        return                                   # there is one
    seen, tried, stopped, failed = time.monotonic(), 0.0, 0.0, 0.0       # failed: since when the stop does not get through
    while True:
        now = time.monotonic()
        s.put(LOOKED, now)
        there, beat_t = s.locked(OWNER), s.get(BEAT)
        if there:
            seen = now
        silent, owed = there and beat_t > 0.0 and now - beat_t > SILENT_S, bool(s.get(OWED))
        if not s.get(TURNING) or (there and not silent and not owed):
            failed = 0.0
        elif now - tried > (1.0 if failed and now - failed > 10.0 else AGAIN_S if silent and not owed and not failed else 0.0):
            tried = now                          # (a board that has not answered for 10 s has no power: once a second will do)
            why = "ended while driving" if not there else "could not stop them" if owed else f"has not answered for {now - beat_t:.1f} s"
            try:
                stop_board()
            except OSError as exc:
                if not failed:
                    failed = now
                    _say(f"{s.name} {why}; the stop failed, trying on: {exc!r}")
            else:
                if failed or now - stopped > 5.0:
                    _say(f"{s.name} {why}: wheels stopped")
                failed, stopped = 0.0, now
                if s.get(OWED) or not s.locked(OWNER):       # not driven on, not taken by another meanwhile
                    s.put(TURNING, 0.0)
                    s.put(OWED, 0.0)
                s.put(STOPS, s.get(STOPS) + 1.0)
        if now - seen > IDLE_S and not s.get(TURNING):
            return
        time.sleep(1.0 / LOOKS)


if __name__ == "__main__":
    if "--guard" in sys.argv[1:]:
        guard()
    else:
        st = _open()
        print(f"the wheels: {owner() or 'nobody has them'}; marked as {'turning' if st.get(TURNING) else 'stopped'}; "
              f"guard: {'yes' if guarded() else 'no'}; stops by the guard since the start of the Pi: {stops()}")
