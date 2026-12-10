"""The latest frame of a camera in shared memory (/dev/shm), from one process to another.

The CSI cameras need Raspberry Pi's libcamera and picamera2, which the Pi has and the ROS container (Ubuntu) does not:
tools/csi_bridge.py on the Pi grabs them (aruco_localizer.CsiGrabber, as the car's tools do) and writes here; the
container's csi_camera_node reads (run.sh gives it the Pi's /dev/shm with --ipc=host).

/dev/shm/car_csi_<name>: a 64-byte header (magic, sequence, capture time, height, width, channels) and the BGR pixels.
The sequence is odd while a frame is written and even when it is whole (a seqlock): a reader that sees it change while
copying drops that copy. The capture time is time.monotonic(), the same clock in the container (one kernel).
A writer always starts a new file (written beside, then renamed over): a reader still mapping the old one is never cut
short (that would crash it), and it maps the new one when it sees the file change.
"""
from __future__ import annotations

import mmap
import os
import struct
import time
from pathlib import Path

import numpy as np

MAGIC = b"CARCSI01"
HEAD = struct.Struct("<8sQdIII")     # magic, sequence, monotonic stamp, height, width, channels
HEAD_BYTES = 64


def path_of(name: str) -> Path:
    return Path("/dev/shm") / f"car_csi_{name}"


class ShmFrameWriter:
    def __init__(self, name: str, height: int, width: int, channels: int = 3):
        self.shape = (height, width, channels)
        size = HEAD_BYTES + height * width * channels
        self.path = path_of(name)
        fresh = self.path.with_name(self.path.name + f".{os.getpid()}")
        fd = os.open(fresh, os.O_CREAT | os.O_TRUNC | os.O_RDWR, 0o666)
        try:
            os.ftruncate(fd, size)
            self.mm = mmap.mmap(fd, size)
        finally:
            os.close(fd)
        os.chmod(fresh, 0o666)
        self.pixels = np.frombuffer(self.mm, np.uint8, count=size - HEAD_BYTES, offset=HEAD_BYTES).reshape(self.shape)
        self.seq = 0
        self._head(0.0)
        os.replace(fresh, self.path)

    def _head(self, stamp: float) -> None:
        self.mm[:HEAD.size] = HEAD.pack(MAGIC, self.seq, stamp, *self.shape)

    def write(self, frame: np.ndarray, stamp: float) -> None:
        if frame.shape != self.shape:
            raise ValueError(f"frame {frame.shape}, shared memory {self.shape}")
        self.seq += 1                    # odd: being written
        self._head(stamp)
        self.pixels[:] = frame
        self.seq += 1                    # even: whole
        self._head(stamp)

    def close(self) -> None:
        self.pixels = None
        self.mm.close()


class ShmFrameReader:
    """latest() -> (frame copy, monotonic stamp) or (None, 0.0) when there is no whole new frame."""

    def __init__(self, name: str):
        self.path = path_of(name)
        self.mm = None
        self.inode = None
        self.last_seq = None

    def _open(self) -> bool:
        try:
            inode = os.stat(self.path).st_ino
        except OSError:
            self.close()
            return False
        if self.mm is not None and inode == self.inode:
            return True
        self.close()                     # none yet, or a new writer
        try:
            fd = os.open(self.path, os.O_RDONLY)
        except OSError:
            return False
        try:
            st = os.fstat(fd)
            if st.st_size < HEAD_BYTES:
                return False
            self.mm, self.inode = mmap.mmap(fd, st.st_size, prot=mmap.PROT_READ), st.st_ino
        finally:
            os.close(fd)
        self.last_seq = None
        return True

    def age(self) -> float | None:
        """Seconds since the last frame was written (None: no shared memory yet)."""
        if not self._open():
            return None
        magic, _seq, stamp, *_ = HEAD.unpack(self.mm[:HEAD.size])
        return time.monotonic() - stamp if magic == MAGIC and stamp > 0 else None

    def latest(self):
        if not self._open():
            return None, 0.0
        magic, seq, stamp, h, w, c = HEAD.unpack(self.mm[:HEAD.size])
        if magic != MAGIC or seq == 0 or seq % 2 or seq == self.last_seq or HEAD_BYTES + h * w * c > len(self.mm):
            return None, 0.0
        frame = np.frombuffer(self.mm, np.uint8, count=h * w * c, offset=HEAD_BYTES).reshape(h, w, c).copy()
        if HEAD.unpack(self.mm[:HEAD.size])[1] != seq:
            return None, 0.0             # written over while copying
        self.last_seq = seq
        return frame, stamp

    def close(self) -> None:
        if self.mm is not None:
            try:
                self.mm.close()
            except BufferError:          # a frame view still alive: let the mapping go with it
                pass
            self.mm = self.inode = None
