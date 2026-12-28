# SPDX-License-Identifier: MulanPSL-2.0
"""One explicitly enabled commissioning command; no queues of physical actions."""
from dataclasses import dataclass
import math

from pgi_hand.protocol import write_position_once, read_before_deadline

AXIS_NAME = "pgi_opening"
MAX_OPENING_WIDTH_M = 0.080


class MotionRejected(RuntimeError):
    """The request was not dispatched."""


class MotionUnknown(RuntimeError):
    """Dispatch was committed; transmission may have started, so never retry or release."""


@dataclass(frozen=True)
class PGISettings:
    """Expected register values, serial line and measured fingertip endpoints."""
    force_setpoint_percent: int = 20
    speed_setpoint_percent: int = 1
    min_opening_width_m: float = 0.0
    max_opening_width_m: float = MAX_OPENING_WIDTH_M
    baudrate: int = 115200
    slave_id: int = 1

    def __post_init__(self):
        for name, minimum, maximum in (("force_setpoint_percent", 20, 100),
                                       ("speed_setpoint_percent", 1, 100), ("slave_id", 1, 247)):
            value = getattr(self, name)
            if type(value) is not int or not minimum <= value <= maximum:
                raise ValueError(f"{name} requires an integer from {minimum} to {maximum}")
        if type(self.baudrate) is not int or self.baudrate not in (9600, 19200, 38400, 57600, 115200):
            raise ValueError("Unsupported PGI baudrate")
        low, high = self.min_opening_width_m, self.max_opening_width_m
        if (type(low) not in (int, float) or type(high) not in (int, float)
                or not 0 <= low < high <= MAX_OPENING_WIDTH_M
                or high < math.nextafter(low + 0.001, 0.0)):
            raise ValueError("PGI endpoints must span at least 1 mm within 0 to 0.080 m")

    @classmethod
    def from_config(cls, config):
        values = config.get("gripper", {})
        if not isinstance(values, dict) or values.keys() - vars(DEFAULTS).keys():
            raise ValueError("Invalid gripper settings")
        return cls(**values)

    def check_setpoints(self, registers):
        for name in ("force_setpoint_percent", "speed_setpoint_percent"):
            value, expected = registers[name], getattr(self, name)
            if type(value) is not int or value != expected:
                raise MotionRejected(f"{name} must be {expected}; observed {value!r}")


DEFAULTS = PGISettings()


def target_from_request(targets):
    """Require one known normalized axis at an exactly representable device tick."""
    if len(targets) != 1 or targets[0].name != AXIS_NAME:
        raise MotionRejected("Exactly one target named pgi_opening is required; duplicates are rejected")
    value = targets[0].value
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise MotionRejected("Target must be finite and within [0,1]; it is never clamped")
    return _exact_position(value * 1000)


def _exact_position(ticks):
    # Allow floating-point conversion noise without rounding an unreachable target.
    raw = round(ticks)
    if not math.isclose(ticks, raw, rel_tol=0, abs_tol=1e-9):
        raise MotionRejected("Target must match a whole PGI position tick")
    return raw


def target_from_width(width_m, settings=DEFAULTS):
    low, high = settings.min_opening_width_m, settings.max_opening_width_m
    if type(width_m) not in (int, float) or not low <= width_m <= high:
        raise MotionRejected(f"PGI opening width must be within {low} to {high} m")
    return _exact_position((width_m - low) / (high - low) * 1000)


def opening_width_m(position_raw, settings=DEFAULTS):
    if type(position_raw) is not int or not 0 <= position_raw <= 1000:
        raise MotionRejected("PGI position must be an integer within 0 to 1000")
    low, high = settings.min_opening_width_m, settings.max_opening_width_m
    return high if position_raw == 1000 else low + position_raw / 1000 * (high - low)


def _check_ready(feedback, settings):
    for name, expected in (("initialization_raw", 1), ("io_mode_raw", 0)):
        actual = feedback[name]
        if type(actual) is not int or actual != expected:
            raise MotionRejected(f"{name} must be {expected}; observed {actual!r}")
    settings.check_setpoints(feedback["configuration"])


def check_closing(feedback, step_raw, settings=DEFAULTS, *, max_travel_raw=20):
    """Require empty stopped jaws and a closing distance within the caller's travel limit."""
    if type(step_raw) is not int or not 1 <= step_raw <= max_travel_raw:
        raise MotionRejected(f"step_raw must be an integer between 1 and {max_travel_raw}")
    _check_ready(feedback, settings)
    if type(feedback["grip_status_raw"]) is not int or feedback["grip_status_raw"] != 1:
        raise MotionRejected("Closing requires stopped status 1 without contact")
    configuration = feedback["configuration"]
    current, target = feedback["position_raw"], configuration["target_position_raw"]
    if any(type(value) is not int or not 0 <= value <= 1000 for value in (current, target)):
        raise MotionRejected("Current and configured target position must both be within 0..1000")
    if current != target:
        raise MotionRejected("Current position does not equal the configured target")
    if current < step_raw:
        raise MotionRejected("This step would move the target below zero; no clamping is performed")


def check_opening(feedback, requested_raw, settings=DEFAULTS, *, max_travel_raw=20):
    """Require an explicit opening from a stopped, direction-consistent state.

    State 2 can stop before a closing target is reached. That target/actual
    difference is allowed only when the old target is not above actual.
    These checks cannot establish that the box has been supported on a table.
    """
    _check_ready(feedback, settings)
    current, old_target = feedback["position_raw"], feedback["configuration"]["target_position_raw"]
    if any(type(value) is not int or not 0 <= value <= 1000
           for value in (current, old_target, requested_raw)):
        raise MotionRejected("Actual, previous target and requested position must be within 0..1000")
    if not 1 <= requested_raw - current <= max_travel_raw:
        raise MotionRejected(f"Opening must increase actual position by 1..{max_travel_raw} raw units")
    status = feedback["grip_status_raw"]
    if type(status) is not int or status not in (1, 2):
        raise MotionRejected("Opening requires stopped status 1 or 2; moving, dropped or unknown is rejected")
    if status == 1 and old_target != current:
        raise MotionRejected("Status 1 opening requires matching actual and previous target")
    if status == 2 and old_target > current:
        raise MotionRejected("Status 2 opening requires previous target <= actual position")


class GuardedPort:
    """Check cancellation at the actual FC06 write boundary, after helper preparation."""

    def __init__(self, port, before_write):
        self._port = port
        self._before_write = before_write

    def __getattr__(self, name):
        return getattr(self._port, name)

    @property
    def write_timeout(self):
        return self._port.write_timeout

    @write_timeout.setter
    def write_timeout(self, value):
        self._port.write_timeout = value

    @property
    def timeout(self):
        return self._port.timeout

    @timeout.setter
    def timeout(self, value):
        self._port.timeout = value

    def write(self, request):
        """Allow only the helper's single position-write function and register."""
        if len(request) != 8 or request[1:4] != b"\x06\x01\x03":
            raise MotionRejected("Only one FC06 position-register write is supported")
        self._before_write()
        return self._port.write(request)


def execute_command(port, target_raw, deadline, config, before_write):
    """Freshly preflight, send once, and read back the target; do not wait for a grasp."""
    def read(address):
        return read_before_deadline(port, config["slave_id"], address,
                                    config["timeout_s"], deadline)

    values = {address: read(address) for address in
              (0x0200, 0x0201, 0x0202, 0x0402, 0x0101, 0x0103, 0x0104)}
    feedback = {"initialization_raw": values[0x0200], "grip_status_raw": values[0x0201],
                "position_raw": values[0x0202], "io_mode_raw": values[0x0402],
                "configuration": {"force_setpoint_percent": values[0x0101],
                                  "target_position_raw": values[0x0103],
                                  "speed_setpoint_percent": values[0x0104]}}
    delta = target_raw - values[0x0202]
    if delta < 0:
        check_closing(feedback, -delta)
    elif delta > 0:
        if not config["enable_opening"]:
            raise MotionRejected("Opening is disabled; configure enable_opening=true explicitly")
        check_opening(feedback, target_raw)
    else:
        raise MotionRejected("No-op position requests are rejected")
    guarded = GuardedPort(port, before_write)
    write_position_once(guarded, config["slave_id"], target_raw, config["timeout_s"])
    if read(0x0103) != target_raw:
        raise MotionUnknown("Target readback differs after FC06; outcome unknown, do not retry")
