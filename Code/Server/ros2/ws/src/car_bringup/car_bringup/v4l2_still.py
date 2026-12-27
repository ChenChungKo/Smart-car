"""One USB camera switched on for a picture or two and off again: open, 640 x 480 YUYV, stream, read, close.

OpenCV takes 0.9 s to its first picture and 0.1 s to close (it starts the camera more than once); straight through V4L2
the first picture is there after 0.25 s (2026-12-26). And the driver's word on every picture is seen: one with USB data
missing comes marked (uvcvideo nodrop=1 hands it on; OpenCV does not tell), so a torn picture is known without comparing.
"""
from __future__ import annotations

import ctypes as C
import fcntl
import mmap
import os
import select

import cv2
import numpy as np

WIDTH, HEIGHT = 640, 480                       # the size of the calibration pictures
_SIZE = WIDTH * HEIGHT * 2
_CAPTURE, _MMAP, _ERROR = 1, 1, 0x40           # V4L2_BUF_TYPE_VIDEO_CAPTURE, V4L2_MEMORY_MMAP, V4L2_BUF_FLAG_ERROR


class _Pix(C.Structure):
    _fields_ = [(n, C.c_uint32) for n in ("width", "height", "pixelformat", "field", "bytesperline", "sizeimage",
                                          "colorspace", "priv", "flags", "enc", "quantization", "xfer")]


class _FormatUnion(C.Union):
    _fields_ = [("pix", _Pix), ("raw", C.c_uint8 * 200), ("align", C.c_uint64)]


class _Format(C.Structure):
    _fields_ = [("type", C.c_uint32), ("fmt", _FormatUnion)]


class _Request(C.Structure):
    _fields_ = [("count", C.c_uint32), ("type", C.c_uint32), ("memory", C.c_uint32), ("capabilities", C.c_uint32),
                ("flags", C.c_uint8), ("reserved", C.c_uint8 * 3)]


class _Buffer(C.Structure):
    _fields_ = [("index", C.c_uint32), ("type", C.c_uint32), ("bytesused", C.c_uint32), ("flags", C.c_uint32),
                ("field", C.c_uint32), ("sec", C.c_long), ("usec", C.c_long), ("timecode", C.c_uint8 * 16),
                ("sequence", C.c_uint32), ("memory", C.c_uint32), ("offset", C.c_ulong), ("length", C.c_uint32),
                ("reserved2", C.c_uint32), ("request_fd", C.c_uint32)]


def _code(direction: int, number: int, size: int) -> int:
    return direction << 30 | size << 16 | ord("V") << 8 | number


_S_FMT, _REQBUFS = _code(3, 5, C.sizeof(_Format)), _code(3, 8, C.sizeof(_Request))
_QUERYBUF, _QBUF, _DQBUF = (_code(3, n, C.sizeof(_Buffer)) for n in (9, 15, 17))
_STREAMON, _STREAMOFF = _code(1, 18, 4), _code(1, 19, 4)


class Still:
    """with Still(index) as cam: picture, taken_at, whole = cam.read()"""

    def __init__(self, index: int, buffers: int = 3):
        self.fd = os.open(f"/dev/video{index}", os.O_RDWR | os.O_NONBLOCK)
        self.maps: list[mmap.mmap] = []
        try:
            f = _Format(type=_CAPTURE)
            f.fmt.pix = _Pix(width=WIDTH, height=HEIGHT, pixelformat=int.from_bytes(b"YUYV", "little"), field=1)
            fcntl.ioctl(self.fd, _S_FMT, f)
            if (f.fmt.pix.width, f.fmt.pix.height, f.fmt.pix.sizeimage) != (WIDTH, HEIGHT, _SIZE):
                raise OSError(f"/dev/video{index} gives {f.fmt.pix.width} x {f.fmt.pix.height}, not {WIDTH} x {HEIGHT} YUYV")
            r = _Request(count=buffers, type=_CAPTURE, memory=_MMAP)
            fcntl.ioctl(self.fd, _REQBUFS, r)
            for i in range(r.count):
                b = _Buffer(index=i, type=_CAPTURE, memory=_MMAP)
                fcntl.ioctl(self.fd, _QUERYBUF, b)
                self.maps.append(mmap.mmap(self.fd, b.length, offset=b.offset))
                fcntl.ioctl(self.fd, _QBUF, b)
            fcntl.ioctl(self.fd, _STREAMON, C.c_int(_CAPTURE))
        except BaseException:
            self.close()
            raise

    def read(self, timeout_s: float = 0.5) -> tuple[np.ndarray | None, float, bool]:
        """The next picture (bgr8), when it was begun (time.monotonic), and whether all of it came. None: no picture in time."""
        if not select.select([self.fd], [], [], timeout_s)[0]:
            return None, 0.0, False
        b = _Buffer(type=_CAPTURE, memory=_MMAP)
        fcntl.ioctl(self.fd, _DQBUF, b)
        whole, begun = b.bytesused == _SIZE and not b.flags & _ERROR, b.sec + b.usec * 1e-6      # (_QBUF clears them)
        picture = cv2.cvtColor(np.frombuffer(self.maps[b.index], np.uint8, _SIZE).reshape(HEIGHT, WIDTH, 2),
                               cv2.COLOR_YUV2BGR_YUYV) if whole else None
        fcntl.ioctl(self.fd, _QBUF, b)
        return picture, begun, whole

    def close(self) -> None:
        if self.fd < 0:
            return
        fd, self.fd = self.fd, -1
        try:
            fcntl.ioctl(fd, _STREAMOFF, C.c_int(_CAPTURE))
        except OSError:
            pass                                # never got as far as streaming, or unplugged
        for m in self.maps:
            try:
                m.close()
            except BufferError:
                pass
        os.close(fd)

    def __enter__(self) -> "Still":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


class _Control(C.Structure):
    _fields_ = [("id", C.c_uint32), ("value", C.c_int32)]


def wake(index: int) -> None:
    """Have the camera out of the USB sleep it goes into 2 s after its last use, without starting it: waking takes 0.2 s
    here, but 0.75 s of the first picture's time when the camera is asleep then. (Reads its brightness setting.)"""
    fd = os.open(f"/dev/video{index}", os.O_RDWR | os.O_NONBLOCK)
    try:
        fcntl.ioctl(fd, _code(3, 27, C.sizeof(_Control)), _Control(id=0x00980900))
    finally:
        os.close(fd)
