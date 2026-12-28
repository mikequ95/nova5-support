# SPDX-License-Identifier: MulanPSL-2.0
"""Capture windows must tolerate noisy speed estimates but reject real motion."""
import numpy as np
import pytest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from handeye.capture import CaptureStability, Stationarity, require_capture_idle, stationary_snapshot


def observation(index, **updates):
    result = {
        "sequence": index + 1, "received_at": 100.0 + index * 0.1,
        "controller_timestamp": 100000 + index * 100,
        "flange_pose_mm_deg": [100, 0, 500, 180, 0, 0],
        "state": {"capture_idle": True, "stationary": False, "ready": False,
                  "mode": 5, "error": False, "source": "feedback",
                  "stationarity_details": {"max_tcp_speed_component": 0.71,
                                           "max_joint_speed_deg_s": 0.11}},
    }
    result.update(updates)
    return result


def window():
    return CaptureStability(observation(0), require_capture_idle)


def stop_sample(i, *, spike=False, mode=5):
    return observation(i, received_at=i / 64, state={
        "mode": mode, "enabled": mode == 5, "error": False, "capture_idle": True,
        "stationary": not spike, "tcp_linear_mm_s": [.14 if spike else .01, 0, 0],
        "joint_position_deg": [0.] * 6, "joint_speed_deg_s": [.02] * 6,
    })


@pytest.mark.parametrize("values", [
    None, [], {"unknown": .1}, {"min_samples": True}, {"min_samples": 10.5},
    {"min_samples": 9}, {"min_samples": 2049}, {"min_duration_s": .9}, {"min_duration_s": 2},
    {"max_gap_s": 0}, {"pose_max_gap_s": .11}, {"rotation_limit_deg": float("inf")},
    {"linear_speed_limit_mm_s": float("nan")}, {"joint_speed_limit_deg_s": "0.02"},
    {"joint_peak_deg_s": .1}, {"angular_speed_limit_raw": .11}, {"joint_position_limit_deg": .171},
    {"joint_position_limit_deg": 0}, {"joint_position_limit_deg": float("nan")},
    {"stop_joint_position_limit_deg": .171}, {"stop_joint_position_limit_deg": 0},
    {"linear_peak_mm_s": .4}, {"joint_excursion_s": .02}, {"linear_excursion_s": .1},
])
def test_invalid_stationarity(values):
    with pytest.raises(ValueError):
        Stationarity.from_robot({"stationarity": values})


def test_longer_stop_window_requires_duration_and_samples():
    limits = Stationarity(min_duration_s=1.5, min_samples=100)
    first = stop_sample(0)
    stop = CaptureStability.for_stop(first, tcp_offset=np.eye(4), limits=limits)
    stop.add(stop_sample(i) for i in range(1, 97))
    assert not stop.covers(1.5)
    stop.add(stop_sample(i) for i in range(97, 100))
    assert stop.covers(1.5)
    assert not stop.covers(1.6)


@pytest.mark.parametrize("limits,reason", [
    (Stationarity(pose_max_gap_s=.01), "interrupted"),
    (Stationarity(stop_joint_position_limit_deg=.0001), "joint positions"),
    (Stationarity(pose_position_limit_mm=.001), "TCP moved"),
])
def test_stricter_limits_do_not_change_other_windows(limits, reason):
    row = stop_sample(1, spike=True)
    row["state"]["joint_speed_deg_s"][0] = .07
    row["state"]["joint_position_deg"][0] = .0005
    row["flange_pose_mm_deg"][2] += .003
    strict = CaptureStability.for_stop(stop_sample(0), tcp_offset=np.eye(4), limits=limits)
    ordinary = CaptureStability.for_stop(stop_sample(0), tcp_offset=np.eye(4))
    with pytest.raises(ValueError, match=reason):
        strict.add([row])
    ordinary.add([row])


def test_normal_joint_limit_uses_the_first_sample_and_is_independent_of_stop():
    limits = Stationarity(stop_joint_position_limit_deg=.01)
    options = dict(pose_stability=True, tcp_offset=np.eye(4), normal_motion=True)
    rows = [stop_sample(i) for i in range(65)]
    rows[12]["state"]["joint_position_deg"][2] = .17
    arrival = CaptureStability(rows[0], require_capture_idle, limits=limits, **options)
    arrival.add(rows[1:])
    assert arrival.covers(1)
    with pytest.raises(ValueError, match="joint positions"):
        CaptureStability.for_stop(rows[0], tcp_offset=np.eye(4), limits=limits).add(rows[1:])
    assert limits.joint_position_limit_deg == .17
    rows[13]["state"]["joint_position_deg"][2] = .171
    with pytest.raises(ValueError, match="joint positions"):
        CaptureStability(rows[0], require_capture_idle, limits=limits, **options).add(rows[1:])


def test_normal_motion_uses_pose_until_a_quiet_final_sample():
    rows = [stop_sample(i, spike=i % 2 == 1) for i in range(65)]
    for row in rows[1::2]:
        row["state"]["tcp_linear_mm_s"][0] = .24
    options = dict(pose_stability=True, tcp_offset=np.eye(4))
    stop = CaptureStability.for_stop(rows[0], tcp_offset=np.eye(4))
    stop.add(rows[1:])
    assert stop.covers(1)

    arrival = CaptureStability(rows[0], require_capture_idle, normal_motion=True, **options)
    arrival.add(rows[1:])
    assert arrival.covers(1)
    noisy = [stop_sample(i, spike=True) for i in range(65, 129)]
    for row in noisy:
        row["state"]["tcp_linear_mm_s"][0] = .48
        row["state"]["joint_speed_deg_s"][2] = .12
    arrival.add(noisy)
    stop.add(noisy)
    assert stop.covers(2)
    assert not arrival.covers(2)
    arrival.add([stop_sample(129, spike=True)])
    assert arrival.covers(2)

    drift = stop_sample(130, spike=True)
    drift["flange_pose_mm_deg"][0] += .011
    with pytest.raises(ValueError, match="TCP moved"):
        arrival.add([drift])


def test_normal_motion_rejects_false_quiet_flag():
    bad = stop_sample(0, spike=True)
    bad["state"]["joint_speed_deg_s"][1] = .12
    bad["state"]["stationary"] = True
    with pytest.raises(ValueError, match="conflicts"):
        CaptureStability(bad, require_capture_idle, pose_stability=True, tcp_offset=np.eye(4), normal_motion=True)


@pytest.mark.parametrize("field", ["joint_speed_deg_s", "tcp_linear_mm_s"])
@pytest.mark.parametrize("value", [float("nan"), float("inf")])
@pytest.mark.parametrize("normal", [False, True])
def test_motion_rejects_invalid_speed_even_between_quiet_packets(field, value, normal):
    window = CaptureStability(stop_sample(0), require_capture_idle, pose_stability=True,
                              tcp_offset=np.eye(4), normal_motion=normal)
    bad = stop_sample(1, spike=True)
    bad["state"][field][0] = value
    with pytest.raises(ValueError, match="invalid"):
        window.add([bad, stop_sample(2)])


def test_stop_covers_later_device_check_with_new_feedback():
    rows = [stop_sample(i, spike=i in (0, 64, 68)) for i in range(70)]
    clock = SimpleNamespace(now=0)
    clock.monotonic = lambda: clock.now
    clock.sleep = lambda _: setattr(clock, "now", clock.now + 1 / 64)

    def read_after(sequence):
        return rows[sequence:int(clock.now * 64) + 1]

    stop = CaptureStability.for_stop(rows[0], tcp_offset=np.eye(4))
    assert stop.wait_for_stop(read_after, clock, 2, 1) is rows[64]
    clock.now = 68 / 64
    assert stop.wait_for_stop(read_after, clock, 2, clock.now) is rows[68]
    assert stop.wait_for_stop(read_after, clock, 2, clock.now) is rows[69]
    assert stop.samples == 70


@pytest.mark.parametrize("sign", [-1, 1])
def test_stop_checks_each_joint_from_start_even_if_it_returns(sign):
    rows = [stop_sample(i, spike=True) for i in range(66)]
    for i, row in enumerate(rows):
        row["state"].update(joint_position_deg=[sign * .17 * i / 64] * 6,
                            joint_speed_deg_s=[], tcp_linear_mm_s=[])
    stop = CaptureStability.for_stop(rows[0], tcp_offset=np.eye(4))
    stop.add(rows[1:65])
    assert stop.covers(1)
    with pytest.raises(ValueError, match="unstable joint"):
        stop.add([rows[65], stop_sample(66)])


def test_normal_motion_keeps_its_own_joint_tolerance():
    normal = CaptureStability(stop_sample(0), require_capture_idle, pose_stability=True,
                              tcp_offset=np.eye(4), normal_motion=True,
                              limits=Stationarity(joint_position_limit_deg=.001))
    shifted = stop_sample(1)
    shifted["state"]["joint_position_deg"][0] = .003
    with pytest.raises(ValueError, match="unstable joint"):
        normal.add([shifted])


def test_stop_cannot_confirm_without_fresh_feedback():
    clock = SimpleNamespace(now=0.)
    clock.monotonic = lambda: clock.now
    clock.sleep = lambda dt: setattr(clock, "now", clock.now + dt)
    stop = CaptureStability.for_stop(stop_sample(0), tcp_offset=np.eye(4))
    with pytest.raises(ValueError, match="stale"):
        stop.wait_for_stop(lambda _: [], clock, 2, 1)


def test_stop_rejects_recovery_after_deadline():
    stop = CaptureStability.for_stop(stop_sample(0), tcp_offset=np.eye(4))
    clock = SimpleNamespace(monotonic=Mock(side_effect=[0, 0, 2, 2]))
    with pytest.raises(ValueError, match="deadline"):
        stop.wait_for_stop(lambda _: [stop_sample(i) for i in range(1, 129)], clock, 2, 1)


@pytest.mark.parametrize("mode,offset", [(4, np.eye(4)), (5, None)])
def test_strict_stop_rejects_one_spike(mode, offset):
    stop = CaptureStability.for_stop(stop_sample(0, mode=mode), tcp_offset=offset)
    with pytest.raises(ValueError, match="stationary"):
        stop.add([stop_sample(1, mode=mode, spike=True)])


def test_stop_cannot_switch_mode_or_restart_after_missing_feedback():
    stop = CaptureStability.for_stop(stop_sample(0), tcp_offset=np.eye(4))
    with pytest.raises(ValueError, match="mode"):
        stop.add([stop_sample(1, mode=4)])
    with pytest.raises(ValueError, match="missing"):
        stop.add([stop_sample(2)])


def test_stable_pose_with_noisy_speed_passes_only_after_full_window():
    stable = window()
    samples = [observation(i, flange_pose_mm_deg=[100 + .002 * (i % 2), 0, 500, 180, 0, 0])
               for i in range(1, 12)]
    for sample in samples[:9]:
        stable.add([sample])
    assert not stable.covers(100.9)
    stable.add(samples[9:])
    stable.check_fresh(101.11)
    assert stable.covers(101.05)
    assert not stable.covers(101.2)  # No feedback after this frame yet.
    assert stable.report()["max_translation_from_start_mm"] == pytest.approx(.002)
    assert stable.report()["feedback_samples"] == 12
    assert all(not s["state"]["ready"] and not s["state"]["stationary"] for s in samples)


@pytest.mark.parametrize("changed_pose", [[101, 0, 500, 180, 0, 0], [100, 0, 500, 180.2, 0, 0]])
def test_mid_window_motion_cannot_be_hidden_by_returning_to_start(changed_pose):
    stable = window()
    samples = [observation(i) for i in range(1, 12)]
    samples[4]["flange_pose_mm_deg"] = changed_pose
    with pytest.raises(ValueError, match="moved during capture"):
        stable.add(samples)


@pytest.mark.parametrize("mode,flag,message", [(6, "drag_status", "drag mode"),
                                            (8, "jog_status", "jog"),
                                            (10, "pause_cmd_flag", "Paused"),
                                            (7, "run_queued_cmd", "queue"),
                                            (9, "error_status", "alarm")])
def test_transient_controller_activity_between_idle_endpoints_is_rejected(mode, flag, message):
    samples = [observation(i) for i in range(1, 12)]
    state = samples[4]["state"]
    state.update(capture_idle=False, mode=mode, error=mode == 9)
    state["stationarity_details"][flag] = 1
    with pytest.raises(ValueError, match=message):
        window().add(samples)


@pytest.mark.parametrize("update", [{"sequence": 1}, {"sequence": 3},
                                    {"controller_timestamp": 100000},
                                    {"controller_timestamp": 99999},
                                    {"received_at": 100.0}])
def test_missing_duplicate_or_frozen_feedback_rejected(update):
    with pytest.raises(ValueError, match="repeated, missing or has an unchanged timestamp"):
        window().add([observation(1, **update)])


def test_gap_and_old_feedback_refused():
    with pytest.raises(ValueError, match="interrupted"):
        window().add([observation(1, received_at=100.3)])
    with pytest.raises(ValueError, match="stale"):
        window().check_fresh(100.3)


def test_equivalent_euler_wrap_is_not_motion():
    stable = CaptureStability(observation(0, flange_pose_mm_deg=[100, 0, 500, 0, 0, 180]),
                              require_capture_idle)
    stable.add([observation(1, flange_pose_mm_deg=[100, 0, 500, 0, 0, -180])])
    assert stable.max_rotation_deg < 1e-10


def test_capture_deadline_prevents_starting_another_device_read():
    camera = SimpleNamespace(backend="orbbec", read=Mock())
    robot = Mock()
    with patch("handeye.capture.time.monotonic", return_value=10), \
            pytest.raises(TimeoutError, match="deadline"):
        stationary_snapshot(camera, robot, deadline=10)
    robot.capture_feedback.assert_not_called()
    camera.read.assert_not_called()


def test_capture_deadline_includes_feedback_wait():
    camera = SimpleNamespace(backend="orbbec", read=Mock())
    robot = Mock()
    robot.capture_feedback.return_value = [observation(0)]
    with patch("handeye.capture.time.monotonic", side_effect=[9, 10]), \
            pytest.raises(TimeoutError, match="deadline"):
        stationary_snapshot(camera, robot, deadline=10)
    robot.capture_feedback.assert_called_once()
    camera.read.assert_not_called()
