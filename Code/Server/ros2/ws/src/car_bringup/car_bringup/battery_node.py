"""The 2S battery's voltage -> /battery (sensor_msgs/BatteryState), once a second.

Read with adc.py (ADS7830 at 0x48, channel 2) like the car's tools; the battery window (tools/battery_monitor.py) can
keep running, both only read the chip. No battery (a bench supply straight into the Pi): present = false, and the
voltage is NaN when the chip does not answer (so look at `present`: NaN < limit is false).
"""
from __future__ import annotations

import math

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import BatteryState

import car_bringup.car_server  # noqa: F401  (puts Code/Server on the path)

from car_bringup.spin import spin


class BatteryNode(Node):
    def __init__(self) -> None:
        super().__init__("battery_node")
        from adc import ADC, NO_BATTERY_V           # Code/Server/adc.py
        self.no_battery = NO_BATTERY_V
        self.adc = None
        try:
            self.adc = ADC()
            self.scale = 3 if self.adc.pcb_version == 1 else 2
        except Exception as exc:  # noqa: BLE001
            self.get_logger().warn(f"no ADC: {exc}")
        self.pub = self.create_publisher(BatteryState, "battery", 2)
        self.create_timer(1.0, self._tick)

    def _tick(self) -> None:
        msg = BatteryState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.power_supply_technology = BatteryState.POWER_SUPPLY_TECHNOLOGY_LION
        msg.percentage = math.nan
        msg.current = msg.charge = msg.capacity = msg.design_capacity = math.nan
        volts = None
        if self.adc is not None:
            try:
                volts = self.adc.read_adc(2) * self.scale
            except OSError:
                volts = None
        msg.present = volts is not None and volts >= self.no_battery
        msg.voltage = float(volts) if volts is not None else math.nan
        self.pub.publish(msg)


def main() -> None:
    rclpy.init()
    node = BatteryNode()
    try:
        spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
