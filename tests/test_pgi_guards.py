# SPDX-License-Identifier: MulanPSL-2.0
"""Reject incompatible gripper feedback without opening a physical serial port."""
from types import SimpleNamespace

import pytest

from pgi_hand.motion import (GuardedPort, MotionRejected, PGISettings, check_closing, check_opening,
                             opening_width_m, target_from_request, target_from_width)


def test_pgi_widths_and_device_resolution():
    for raw, width in ((0, 0.0), (500, 0.040), (1000, 0.080)):
        assert opening_width_m(raw) == width
        assert target_from_width(width) == raw
    for raw in range(1001):
        assert target_from_width(opening_width_m(raw)) == raw


def test_minimum_span_accepts_decimal_endpoints():
    settings = PGISettings(min_opening_width_m=.008, max_opening_width_m=.009)
    assert target_from_width(.0085, settings) == 500
    with pytest.raises(ValueError):
        PGISettings(min_opening_width_m=.008, max_opening_width_m=.008999)


def test_measured_fingertip_range_round_trips_all_ticks():
    settings = PGISettings(min_opening_width_m=0.005, max_opening_width_m=0.075)
    for raw in range(1001):
        width = opening_width_m(raw, settings)
        assert width == pytest.approx(0.005 + raw * 0.00007)
        assert target_from_width(width, settings) == raw
    for width in (0.00499, 0.005035, 0.07501):
        with pytest.raises(MotionRejected):
            target_from_width(width, settings)


def test_invalid_widths_and_positions_are_not_rounded_or_clamped():
    for width in (False, -1e-15, 0.080000000000001, 0.04004, float("nan"), float("inf")):
        with pytest.raises(MotionRejected):
            target_from_width(width)
    for raw in (-1, 1001, 2.5, True):
        with pytest.raises(MotionRejected):
            opening_width_m(raw)


def test_legacy_axis_still_uses_normalized_positions():
    axis = SimpleNamespace(name="pgi_opening", value=0.5)
    assert target_from_request([axis]) == 500
    axis.value = 0.5001
    with pytest.raises(MotionRejected):
        target_from_request([axis])


def feedback(status=1, position=500, target=500):
    return {"initialization_raw": 1, "io_mode_raw": 0, "grip_status_raw": status,
            "position_raw": position,
            "configuration": {"force_setpoint_percent": 20, "speed_setpoint_percent": 1,
                              "target_position_raw": target}}


def test_closing_requires_idle_matching_target_and_bounded_step():
    check_closing(feedback(), 20)
    for state, step in ((feedback(status=2), 10), (feedback(status=3), 10),
                        (feedback(target=480), 10), (feedback(), 21)):
        with pytest.raises(MotionRejected):
            check_closing(state, step)


def test_opening_from_contact_uses_actual_position_and_rejects_dropped_state():
    check_opening(feedback(status=2, target=480), 520)
    for state, target in ((feedback(status=3), 510), (feedback(status=0), 510),
                          (feedback(status=2, target=501), 510), (feedback(), 521)):
        with pytest.raises(MotionRejected):
            check_opening(state, target)


def test_long_travel_preserves_direction_contact_and_endpoint_checks():
    check_closing(feedback(position=1000, target=1000), 700, max_travel_raw=1000)
    check_opening(feedback(status=2, position=452, target=300), 1000, max_travel_raw=1000)
    for state in (feedback(status=2), feedback(status=3), feedback(target=490)):
        with pytest.raises(MotionRejected):
            check_closing(state, 400, max_travel_raw=1000)
    for state, target in ((feedback(status=3), 1000), (feedback(), 300), (feedback(), 1001)):
        with pytest.raises(MotionRejected):
            check_opening(state, target, max_travel_raw=1000)
    with pytest.raises(MotionRejected):
        check_closing(feedback(), 501, max_travel_raw=1000)


def test_cancel_gate_runs_at_actual_write_boundary():
    writes = []

    def canceled():
        raise MotionRejected("Canceled before write")

    guarded = GuardedPort(SimpleNamespace(write=writes.append), canceled)
    with pytest.raises(MotionRejected, match="Canceled"):
        guarded.write(bytes.fromhex("0106010301f40000"))
    with pytest.raises(MotionRejected, match="Only one FC06"):
        guarded.write(bytes.fromhex("0106010000010000"))
    assert writes == []
