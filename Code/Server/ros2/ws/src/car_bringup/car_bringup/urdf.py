"""The car's URDF, made from car_nav.json so the sensor frames are the calibrated mounts (re-solve a mount, and ROS
follows).

Frames (REP 103/105: x forward, y left, z up; base_footprint on the floor under the car's centre):
  base_footprint -> base_link (the same point; tilt=True leaves this joint out: imu_node turns base_link by the
                   car's roll and pitch, and base_link is the URDF's root) -> body visual
  imu_link            the GY-95T, ~2.6 cm ahead of centre, ~11.5 cm up (project notes); imu_node already turns its
                      data into the car's axes, so no rotation here
  front/rear/left/right_camera_link   camera_mounts x, y, z, yaw, pitch (pitch_deg + = looking down)
  gimbal_pan_link     the pan axis (gimbal_tags pivot_x_m, pivot_y_m, z_m), turned yaw0_deg; gimbal_pan_joint is the
                      real turn (commanded pan x scale_left/right, gimbal_node publishes it)
  gimbal_tilt_link    at the lens (radius_m from the axis, phase_deg off the look direction); gimbal_tilt_joint
  gimbal_camera_link  pitch_deg (+ = down), roll_deg: the same pose as gimbal_mount.car_T_camera()
  sonic_pan_link      the ultrasonic's own pan axis (sonic.pivot_x_m); sonic_pan_joint is the commanded pan, as the
  sonic_link          car's tools place the sensor (tools/sense_snapshot.py): arm_m ahead of that axis
  <name>_camera_optical   for images (z forward, x right, y down)
car_nav.json body_m is the car's outline over the wheels (the planners keep it off things; the ramp, 25 cm wide, leaves
4 cm each side of the 17 cm): the wheels are drawn inside it, the body between them. The body's height, the wheels'
size and place along the car and the ultrasonic's height (SONIC_Z) are drawings; the rest is measured.
"""
from __future__ import annotations

import math

from car_bringup.car_server import car_nav

IMU_XYZ = (0.026, 0.0, 0.115)
WHEEL_R, WHEEL_W = 0.03, 0.025         # not measured yet
WHEEL_GAP = 0.005                     # between a wheel and the body
BODY_Z = (0.03, 0.08)                 # bottom and top of the drawn body, m
SONIC_Z = 0.09                        # m above the floor: not measured


def _origin(xyz, rpy=(0.0, 0.0, 0.0)) -> str:
    return (f'<origin xyz="{xyz[0]:.4f} {xyz[1]:.4f} {xyz[2]:.4f}" '
            f'rpy="{rpy[0]:.5f} {rpy[1]:.5f} {rpy[2]:.5f}"/>')


def _fixed(name: str, parent: str, xyz, rpy=(0.0, 0.0, 0.0)) -> str:
    return (f'<joint name="{name}_joint" type="fixed"><parent link="{parent}"/><child link="{name}"/>'
            f'{_origin(xyz, rpy)}</joint>')


def _box_link(name: str, size, xyz=(0.0, 0.0, 0.0), rgba="0.2 0.2 0.2 1") -> str:
    return (f'<link name="{name}"><visual>{_origin(xyz)}<geometry><box size="{size[0]} {size[1]} {size[2]}"/>'
            f'</geometry><material name="{name}_m"><color rgba="{rgba}"/></material></visual></link>')


def _camera(name: str, parent: str, xyz, yaw_deg: float, pitch_deg: float) -> list[str]:
    link = f"{name}_camera_link"
    return [_box_link(link, (0.01, 0.025, 0.025), rgba="0.1 0.4 0.9 1"),
            _fixed(link, parent, xyz, (0.0, math.radians(pitch_deg), math.radians(yaw_deg))),
            f'<link name="{name}_camera_optical"/>',
            _fixed(f"{name}_camera_optical", link, (0.0, 0.0, 0.0), (-math.pi / 2, 0.0, -math.pi / 2))]


def build(tilt: bool = False) -> str:
    cfg = car_nav()
    length, width = cfg["body_m"]
    parts = ['<?xml version="1.0"?>', '<robot name="freenove_4wd">', '<link name="base_link"/>']
    if not tilt:
        parts += ['<link name="base_footprint"/>', _fixed("base_link", "base_footprint", (0, 0, 0)).replace(
            '<joint name="base_link_joint"', '<joint name="base_joint"')]
    parts += [_box_link("body", (length, width - 2 * (WHEEL_W + WHEEL_GAP), BODY_Z[1] - BODY_Z[0]), rgba="0.85 0.3 0.3 1"),
             _fixed("body", "base_link", (0.0, 0.0, (BODY_Z[0] + BODY_Z[1]) / 2))]
    for name, x, y in (("wheel_lf", 1, 1), ("wheel_lr", -1, 1), ("wheel_rf", 1, -1), ("wheel_rr", -1, -1)):
        parts.append(f'<link name="{name}"><visual><origin rpy="{math.pi / 2} 0 0"/><geometry>'
                     f'<cylinder radius="{WHEEL_R}" length="{WHEEL_W}"/></geometry>'
                     f'<material name="{name}_m"><color rgba="0.1 0.1 0.1 1"/></material></visual></link>')
        parts.append(_fixed(name, "base_link", (x * (length / 2 - 0.05), y * (width / 2 - WHEEL_W / 2), WHEEL_R)))

    parts += [_box_link("imu_link", (0.02, 0.015, 0.005), rgba="0.1 0.7 0.2 1"), _fixed("imu_link", "base_link", IMU_XYZ)]

    for name, mount in cfg["camera_mounts"].items():
        parts += _camera(name, "base_link", (mount["x_m"], mount["y_m"], mount["z_m"]),
                         float(mount.get("yaw_deg", 0.0)), float(mount.get("pitch_deg", 0.0)))

    g = cfg.get("gimbal_tags") or {}
    if "radius_m" not in g:                     # not solved yet: the older hand-measured values
        old = cfg["gimbal_camera"]
        g = dict(pivot_x_m=old["pivot_x_m"], pivot_y_m=0.0, z_m=old["z_m"], radius_m=old["radius_m"], phase_deg=0.0,
                 yaw0_deg=0.0, pitch_deg=old.get("pitch_deg", 0.0), roll_deg=0.0)
    radius, phase = float(g["radius_m"]), math.radians(float(g["phase_deg"]))
    parts += ['<link name="gimbal_pan_link"/>',
              '<joint name="gimbal_pan_joint" type="revolute"><parent link="base_link"/><child link="gimbal_pan_link"/>'
              + _origin((float(g["pivot_x_m"]), float(g["pivot_y_m"]), float(g["z_m"])),
                        (0.0, 0.0, math.radians(float(g["yaw0_deg"]))))
              + f'<axis xyz="0 0 1"/><limit lower="{-math.pi / 2}" upper="{math.pi / 2}" effort="1" velocity="3"/></joint>',
              '<link name="gimbal_tilt_link"/>',
              '<joint name="gimbal_tilt_joint" type="revolute"><parent link="gimbal_pan_link"/>'
              '<child link="gimbal_tilt_link"/>' + _origin((radius * math.cos(phase), radius * math.sin(phase), 0.0))
              + f'<axis xyz="0 1 0"/><limit lower="{-math.pi / 4}" upper="{math.pi / 4}" effort="1" velocity="3"/></joint>']
    link = "gimbal_camera_link"
    parts += [_box_link(link, (0.01, 0.025, 0.025), rgba="0.1 0.4 0.9 1"),
              _fixed(link, "gimbal_tilt_link", (0.0, 0.0, 0.0),
                     (math.radians(float(g.get("roll_deg", 0.0))), math.radians(float(g["pitch_deg"])), 0.0)),
              '<link name="gimbal_camera_optical"/>',
              _fixed("gimbal_camera_optical", link, (0.0, 0.0, 0.0), (-math.pi / 2, 0.0, -math.pi / 2))]

    sonic = cfg["sonic"]
    parts += ['<link name="sonic_pan_link"/>',
              '<joint name="sonic_pan_joint" type="revolute"><parent link="base_link"/><child link="sonic_pan_link"/>'
              + _origin((float(sonic["pivot_x_m"]), 0.0, SONIC_Z))
              + f'<axis xyz="0 0 1"/><limit lower="{-math.pi / 2}" upper="{math.pi / 2}" effort="1" velocity="3"/></joint>',
              _box_link("sonic_link", (0.015, 0.045, 0.02), rgba="0.2 0.5 0.9 1"),
              _fixed("sonic_link", "sonic_pan_link", (float(sonic["arm_m"]), 0.0, 0.0))]
    parts.append("</robot>")
    return "\n".join(parts)


def main() -> None:
    print(build())


if __name__ == "__main__":
    main()
