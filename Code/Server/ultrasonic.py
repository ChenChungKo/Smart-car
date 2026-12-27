from gpiozero import DistanceSensor, PWMSoftwareFallback, DistanceSensorNoEcho
import warnings
import time

SILENT_S = 1.0          # no echo for this long: no reading. In the laps of 12/14 the value never stood still longer than 0.21 s in a move

class _EchoTimed(DistanceSensor):
    """gpiozero's sensor, remembering when the last echo came: once its queue is full, `distance` keeps answering
    the last readings for good when no echoes come any more."""
    echo_t = 0.0                        # time.monotonic() of the last echo (0: none yet)
    echoes = 0                          # how many came since it was opened

    def _read(self):
        value = super()._read()
        if value is not None:
            self.echo_t = time.monotonic()
            self.echoes += 1
        return value


class Ultrasonic:
    def __init__(self, trigger_pin: int = 27, echo_pin: int = 22, max_distance: float = 3.0, queue_len: int = 9):
        # gpiozero reports the median of the last `queue_len` echoes, sampled in the background: 9 spans
        # most of a second, so a reading lags a turn of the gimbal (or the car closing in) by ~0.4 s.
        # Initialize the Ultrasonic class and set up the distance sensor.
        warnings.filterwarnings("ignore", category = DistanceSensorNoEcho)
        warnings.filterwarnings("ignore", category = PWMSoftwareFallback)  # Ignore PWM software fallback warnings
        self.trigger_pin = trigger_pin  # Set the trigger pin number
        self.echo_pin = echo_pin        # Set the echo pin number
        self.max_distance = max_distance  # Set the maximum distance
        self.queue_len = queue_len
        self._open()

    def _open(self):
        self.sensor = _EchoTimed(echo=self.echo_pin, trigger=self.trigger_pin, max_distance=self.max_distance,
                                 queue_len=self.queue_len)  # Initialize the distance sensor

    def ready(self) -> bool:
        """Enough echoes since it was opened: get_distance answers at once instead of waiting for them."""
        return self.sensor is not None and self.sensor.echoes >= self.queue_len

    def reopen(self) -> str:
        """Closed and opened again (gpiozero sends no ping while the echo pin stays high, so it cannot get out of that by
        itself). What the echo pin did just before, while it was still pinging: "high" all the time (the sensor or its
        driver is stuck), "low" (no answer: no power, or a wire), "pulses" (it answers, the driver misses it)."""
        end, seen = time.monotonic() + 0.4, set()       # a ping every 0.06-0.17 s; an echo from 10 cm is 0.6 ms long
        while time.monotonic() < end:
            seen.add(bool(self.sensor.pin.state))
            time.sleep(0.0002)
        self.close()
        self._open()
        return "pulses" if len(seen) == 2 else "high" if True in seen else "low"

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def get_distance(self) -> float:
        """
        Get the distance measurement from the ultrasonic sensor.

        Returns:
        float: The distance measurement in centimeters, rounded to one decimal place. None: echoes came, and come no more.
        """
        if self.sensor is not None and self.sensor.echo_t and self.silent():
            return None
        try:
            distance = self.sensor.distance * 100  # Get the distance in centimeters
            return round(float(distance), 1)  # Return the distance rounded to one decimal place
        except RuntimeWarning as e:
            print(f"Warning: {e}")
            return None

    def echo_age(self) -> float:
        """Seconds since the last echo."""
        sensor = self.sensor
        return time.monotonic() - sensor.echo_t if sensor is not None else float("inf")

    def silent(self) -> bool:
        """No echo for SILENT_S (or none yet): it does not see what is ahead."""
        return self.echo_age() > SILENT_S

    def close(self):
        # gpiozero 2.x DistanceSensor.close() closes the trigger pin before its
        # sampling queue. The queue can then call _read() once more and access
        # a trigger that has already been cleared. Stop and join it first.
        sensor = self.sensor
        if sensor is None:
            return
        queue = getattr(sensor, "_queue", None)
        if queue is not None:
            queue.stop()
            sensor._queue = None
        sensor.close()
        self.sensor = None

if __name__ == '__main__':
    # Initialize the Ultrasonic instance with default pin numbers and max distance
    with Ultrasonic() as ultrasonic:
        try:
            while True:
                distance = ultrasonic.get_distance()  # Get the distance measurement in centimeters
                if distance is not None:
                    print(f"Ultrasonic distance: {distance}cm")  # Print the distance measurement
                time.sleep(0.5)  # Wait for 0.5 seconds
        except KeyboardInterrupt:  # Handle keyboard interrupt (Ctrl+C)
            print("\nEnd of program")  # Print an end message