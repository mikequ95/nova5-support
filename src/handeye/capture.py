# SPDX-License-Identifier: MulanPSL-2.0
"""Continuous feedback checks for image capture and motion verification."""
from __future__ import annotations

from dataclasses import dataclass, fields
from datetime import datetime, timezone
import json
import math
import time

from .geometry import pose_to_transform, validate_transform
from .workflow import pose_distance


@dataclass(frozen=True)
class Stationarity:
    """Per-controller limits. Overrides can require more evidence or tighter tolerances."""

    min_duration_s: float = 1.0
    min_samples: int = 10
    max_gap_s: float = 0.25
    position_limit_mm: float = 0.2
    rotation_limit_deg: float = 0.1
    pose_max_gap_s: float = 0.1
    pose_position_limit_mm: float = 0.01
    joint_position_limit_deg: float = 0.17
    joint_speed_limit_deg_s: float = 0.05
    linear_speed_limit_mm_s: float = 0.1
    angular_speed_limit_raw: float = 0.1
    stop_joint_position_limit_deg: float = 0.17

    def joints_quiet(self, rates):
        return len(rates) == 6 and all(abs(v) <= self.joint_speed_limit_deg_s for v in rates)

    @classmethod
    def from_robot(cls, robot):
        values = robot.get("stationarity", {})
        if not isinstance(values, dict) or values.keys() - {field.name for field in fields(cls)}:
            raise ValueError("Expected known settings in robot.stationarity")
        return cls(**values)

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if field.name == "min_samples":
                valid = type(value) is int and field.default <= value <= 2048
            elif field.name == "min_duration_s":
                # The stop deadline is two seconds, including feedback latency.
                valid = type(value) in (int, float) and field.default <= value < 2
            else:
                valid = type(value) in (int, float) and 0 < value <= field.default
            if not valid:
                raise ValueError(f"Invalid robot.stationarity.{field.name}")


DEFAULT_STATIONARITY = Stationarity()


class CaptureStability:
    """Check every feedback packet against the first actual flange pose.

    Instantaneous velocity estimates can fluctuate on an idle controller. For
    image acquisition, require idle flags and bounded pose excursion instead.
    Ordinary motion checks continuous poses and waits for quiet feedback.
    Stop verification uses measured positions throughout the interval.
    """

    min_duration_s = DEFAULT_STATIONARITY.min_duration_s
    max_gap_s = DEFAULT_STATIONARITY.max_gap_s

    def __init__(self, first, check_idle, *, pose_stability=False, tcp_offset=None, normal_motion=False,
                 limits=DEFAULT_STATIONARITY, verify_pose=True):
        self._verify_pose = verify_pose
        self._check_idle = check_idle
        self._limits = limits
        self.min_duration_s = limits.min_duration_s
        self.min_samples = limits.min_samples
        self.max_gap_s = limits.max_gap_s
        self.position_limit_mm = limits.position_limit_mm
        self.rotation_limit_deg = limits.rotation_limit_deg
        self._pose_stability = pose_stability
        self._stop = pose_stability and not normal_motion
        self._normal_motion = pose_stability and normal_motion
        if pose_stability:
            self.position_limit_mm = min(self.position_limit_mm, limits.pose_position_limit_mm)
            self.max_gap_s = min(self.max_gap_s, limits.pose_max_gap_s)
            if tcp_offset is None:
                raise ValueError("Motion stability requires the configured TCP offset")
            self._tool = validate_transform(tcp_offset)[:, 3]
            self._joint_anchor = tuple(first["state"].get("joint_position_deg", ()))
        self.first = first
        self.last = None
        self.anchor = pose_to_transform(first["flange_pose_mm_deg"])
        if pose_stability:
            self._tcp_anchor = self.anchor @ self._tool
        self.last_transform = self.anchor
        self.samples = 0
        self.largest_gap_s = 0.0
        self.max_translation_mm = 0.0
        self.max_rotation_deg = 0.0
        self.add([first])

    @classmethod
    def for_stop(cls, first, *, tcp_offset=None, limits=DEFAULT_STATIONARITY):
        mode = first["state"]["mode"]
        bounded = mode == 5 and tcp_offset is not None

        def check(state):
            if (mode not in (4, 5) or state["mode"] != mode or state["enabled"] != (mode == 5)
                    or state["error"] or not state["capture_idle"]):
                raise ValueError("Arm mode changed or feedback is not idle during stop verification")
            if not bounded and state["stationary"] is not True:
                raise ValueError("Arm stop is not confirmed by stationary feedback")

        return cls(first, check, pose_stability=bounded, tcp_offset=tcp_offset, limits=limits)

    def wait_for_stop(self, read_after, clock, deadline, through):
        """Keep the original pose anchors and require a new sample after each device check."""
        previous = self.last["sequence"]
        if self.samples == 1:
            self.check_fresh(clock.monotonic())
        while clock.monotonic() < deadline:
            self.add(read_after(self.last["sequence"]))
            now = clock.monotonic()
            if now >= deadline:
                break
            self.check_fresh(now)
            if self.last["sequence"] > previous and self.covers(through):
                return self.last
            clock.sleep(.02)
        raise ValueError("Arm stop was not confirmed before the deadline")

    def add(self, observations):
        for observation in observations:
            sequence = observation["sequence"]
            received_at = observation["received_at"]
            controller_timestamp = observation["controller_timestamp"]
            if (type(sequence) is not int or sequence < 0
                    or not isinstance(received_at, (int, float)) or not math.isfinite(received_at)
                    or type(controller_timestamp) is not int or controller_timestamp < 0):
                raise ValueError("Invalid capture feedback sequence or timestamp; check robot feedback")
            if self.last is not None:
                gap = received_at - self.last["received_at"]
                if (sequence != self.last["sequence"] + 1 or gap <= 0
                        or controller_timestamp <= self.last["controller_timestamp"]):
                    raise ValueError("Capture feedback is repeated, missing or has an unchanged timestamp; check the feedback connection and retry")
                if gap > self.max_gap_s:
                    raise ValueError(f"Feedback interrupted for {gap:.3f} s during capture; check the connection and retry")
                self.largest_gap_s = max(self.largest_gap_s, gap)
            self._check_idle(observation["state"])
            transform = pose_to_transform(observation["flange_pose_mm_deg"])
            moved, rotated = pose_distance(self.anchor, transform)
            if self._pose_stability:
                self._check_motion(observation, transform)
            if self._verify_pose and (moved > self.position_limit_mm or rotated > self.rotation_limit_deg):
                raise ValueError(
                    "Robot moved during capture: actual pose was unstable; "
                    f"offset from start {moved:.3f} mm / {rotated:.3f} deg; stop and retry"
                )
            self.max_translation_mm = max(self.max_translation_mm, moved)
            self.max_rotation_deg = max(self.max_rotation_deg, rotated)
            self.last_transform = transform
            self.last = observation
            self.samples += 1

    def _check_motion(self, row, transform):
        limits = self._limits
        state = row["state"]
        if state["mode"] != 5 or not state["enabled"] or state["error"] or not state["capture_idle"]:
            raise ValueError("Motion requires enabled idle feedback")
        joints = state.get("joint_position_deg", ())
        joint_limit = limits.stop_joint_position_limit_deg if self._stop else limits.joint_position_limit_deg
        if len(joints) != 6 or any(not math.isfinite(q) or abs(q - q0) > joint_limit
                                   for q, q0 in zip(joints, self._joint_anchor)):
            raise ValueError("Missing or unstable joint positions during motion check")
        drift = math.dist(transform @ self._tool, self._tcp_anchor)
        if not math.isfinite(drift) or drift > self.position_limit_mm:
            raise ValueError("Configured TCP moved during motion check")

        linear = tuple(map(abs, state.get("tcp_linear_mm_s", ())))
        rates = tuple(map(abs, state.get("joint_speed_deg_s", ())))
        if (linear or not self._stop) and (len(linear) != 3 or not all(map(math.isfinite, linear))):
            raise ValueError("Missing or invalid TCP speed for motion")
        if (rates or not self._stop) and (len(rates) != 6 or not all(map(math.isfinite, rates))):
            raise ValueError("Missing or invalid joint speed for motion")
        if self._stop:
            return
        if state["stationary"] and not limits.joints_quiet(rates):
            raise ValueError("Stationary flag conflicts with measured speeds")

    def quiet(self):
        state = self.last["state"]
        if self._normal_motion:
            return self._limits.joints_quiet(state["joint_speed_deg_s"])
        return state["stationary"] is True

    def check_fresh(self, now):
        age = now - self.last["received_at"]
        if not math.isfinite(age) or age < 0 or age > self.max_gap_s:
            raise ValueError("Capture feedback is stale; check the robot feedback connection and retry")

    def covers(self, frame_received_at):
        return ((not self._normal_motion or self.quiet())
                and self.last["received_at"] >= frame_received_at
                and self.last["received_at"] - self.first["received_at"] >= self.min_duration_s
                and self.samples >= self.min_samples)

    def report(self):
        return {
            "duration_s": self.last["received_at"] - self.first["received_at"],
            "feedback_samples": self.samples,
            "largest_feedback_gap_s": self.largest_gap_s,
            "max_translation_from_start_mm": self.max_translation_mm,
            "max_rotation_from_start_deg": self.max_rotation_deg,
            "position_limit_mm": self.position_limit_mm,
            "rotation_limit_deg": self.rotation_limit_deg,
        }


def _utc():
    return datetime.now(timezone.utc).isoformat()


def motion_idle(state):
    """Use the same measured joint speeds for arrival and stop confirmation."""
    rates = state.get("joint_speed_deg_s", ())
    return (state["capture_idle"] and not state["error"] and state["mode"] in (4, 5)
            and state["enabled"] == (state["mode"] == 5) and len(rates) == 6
            and all(math.isfinite(rate) and abs(rate) < .5 for rate in rates))


def require_capture_idle(state):
    if state.get("capture_idle") is True:
        return state
    details = state.get("stationarity_details", {})
    mode = state.get("mode")
    if mode == 6 or details.get("drag_status"):
        reason = "Drag mode is active; exit drag mode and remain still for at least 1 second before retrying"
    elif details.get("jog_status") or mode == 8:
        reason = "Jog or single motion is active; release the jog button and wait until motion finishes before capture"
    elif details.get("pause_cmd_flag") or mode == 10:
        reason = "Paused state is active; finish the current task in the official software and return to idle before capture"
    elif state.get("error"):
        reason = "Controller reports an alarm or collision; inspect it in the official software first"
    elif details.get("running_status") or mode == 7:
        reason = "A program or motion queue is running; wait for completion and rest before capture"
    else:
        reason = "Capture idle conditions are not met; ensure the arm is idle and stationary for at least 1 second"
    diagnostic = {"mode": mode, **details}
    raise ValueError(f"{reason}. State: {json.dumps(diagnostic, ensure_ascii=False)}")


def stationary_snapshot(camera, robot, *, deadline=None, verify_pose=True):
    """Pair an RGB frame with stationary flange feedback using host timestamps."""
    if camera.backend != "orbbec":
        raise ValueError("Robot-paired capture currently requires Orbbec backend; OpenCV is for intrinsics only")

    def check_deadline():
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("Stationary RGB capture exceeded its deadline")

    check_deadline()
    first = robot.capture_feedback()[0]
    check_deadline()
    stability = CaptureStability(first, require_capture_idle, verify_pose=verify_pose)
    stability.check_fresh(time.monotonic())
    started = time.time()
    # Official Orbbec pipeline may queue ten frames. Read beyond the queue and
    # spend at least one second acquiring while the robot remains stationary.
    count = 0
    until = time.monotonic() + stability.min_duration_s
    while count < 15 or time.monotonic() < until:
        check_deadline()
        frame, stamp = camera.read()
        check_deadline()
        frame_received_at = time.monotonic()
        count += 1
        stability.add(robot.capture_feedback(after_sequence=stability.last["sequence"]))
        check_deadline()
        stability.check_fresh(time.monotonic())
    # Include a feedback packet received after the final RGB frame, even if the
    # most recent callback was just before that frame. Never reuse a frozen pose.
    feedback_deadline = frame_received_at + stability.max_gap_s
    while not stability.covers(frame_received_at):
        check_deadline()
        if time.monotonic() >= feedback_deadline:
            raise ValueError("Feedback did not cover the complete capture interval; check the connection and remain still before retrying")
        time.sleep(0.005)
        stability.add(robot.capture_feedback(after_sequence=stability.last["sequence"]))
        check_deadline()
        stability.check_fresh(time.monotonic())
    after = stability.last_transform
    moved, rotated = pose_distance(stability.anchor, after)
    return frame, {"T_base_flange": after.tolist(), "captured_at": _utc(),
                   "host_frame_received_at": stamp, "capture_started_at": started,
                   "camera_timestamp_diagnostics": dict(camera.last_frame_metadata),
                   "robot_pose_source": "feedback",
                   "capture_stability": stability.report(),
                   "capture_pose_difference_mm": moved, "capture_pose_difference_deg": rotated}
