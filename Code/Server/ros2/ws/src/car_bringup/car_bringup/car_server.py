"""Where the car's own code lives, and its settings.

The nodes reuse the modules in Code/Server (imu.py, motor.py, servo.py, ...) instead of copies, so the car behaves the
same with and without ROS. run.sh mounts Code/Server at /car; outside the container set CAR_SERVER_DIR.
Importing this module puts that folder on sys.path and makes it the working directory (params.json, gimbal_home.json
and camera_hardware.json are read relative to it).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path


def _find() -> Path:
    for candidate in (os.environ.get("CAR_SERVER_DIR"), "/car",
                      str(Path(__file__).resolve().parents[5]) if len(Path(__file__).resolve().parents) > 5 else None):
        if candidate and (Path(candidate) / "car_nav.json").is_file():
            return Path(candidate)
    raise RuntimeError("Code/Server not found: set CAR_SERVER_DIR (run.sh mounts it at /car)")


CAR_DIR = _find()
if str(CAR_DIR) not in sys.path:
    sys.path.insert(0, str(CAR_DIR))
os.chdir(CAR_DIR)


def car_nav() -> dict:
    """car_nav.json: the body, the sensor mounts, the motion calibration."""
    return json.loads((CAR_DIR / "car_nav.json").read_text(encoding="utf-8"))


def camera_hardware() -> dict:
    return json.loads((CAR_DIR / "camera_hardware.json").read_text(encoding="utf-8"))


def tool(name: str):
    """A module of Code/Server/tools by its file (that folder is not put on sys.path: its names would shadow others)."""
    import importlib.util
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, CAR_DIR / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module
