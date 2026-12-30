# SPDX-License-Identifier: MulanPSL-2.0
"""Pure endpoint and stage checks for the demonstrated Nova5 grasp."""
from dataclasses import dataclass
import math

import numpy as np

from .geometry import validate_transform
from .test_motion import table_z
from .workflow import check_motion_endpoints, motion_speed_mm_s, pose_distance, tcp_transform

DOWNWARD_TOLERANCE_DEG = 0.1
MIN_CLEARANCE_MM = 200
_MAX_TRAVEL_MM = {
    "Object hover observation": 600, "Grasp alignment": 100,
    "Wrist transition": 100, "Grasp centering": 15,
    "Pregrasp descent": 140, "Grasp descent": 65, "Lift object": 50,
    "Place object": 50, "Postplace retreat": 50,
    "Grasp clearance retreat": 140, "Return alignment": 100,
    "Return home": 600,
}


@dataclass(frozen=True)
class GraspHeights:
    """TCP clearances above the table and relative travel in millimetres."""

    observation_height_mm: float = 200
    pregrasp_height_mm: float = 75
    grasp_height_mm: float = 35
    lift_distance_mm: float = 30
    retreat_margin_mm: float = 2

    def __post_init__(self):
        if any(type(v) not in (int, float) or not math.isfinite(v) for v in vars(self).values()):
            raise ValueError("Grasp heights must be finite numbers")
        if (not 25 <= self.grasp_height_mm < self.pregrasp_height_mm < self.observation_height_mm
                or self.observation_height_mm < MIN_CLEARANCE_MM
                or self.lift_distance_mm <= 0 or self.retreat_margin_mm < 0):
            raise ValueError("Invalid grasp height order, clearance, lift or retreat margin")
        # Reject impossible return legs before the first approach.
        for stage, travel in (
            ("Pregrasp descent", self.observation_height_mm - self.pregrasp_height_mm),
            ("Postplace retreat", self.pregrasp_height_mm - self.grasp_height_mm),
            ("Lift object", self.lift_distance_mm),
            ("Grasp clearance retreat", self.retreat_height_mm - self.pregrasp_height_mm),
        ):
            if travel > _MAX_TRAVEL_MM[stage]:
                raise ValueError(f"{stage} exceeds the planned travel bound")

    @property
    def lift_height_mm(self):
        return self.grasp_height_mm + self.lift_distance_mm

    @property
    def retreat_height_mm(self):
        return self.observation_height_mm + self.retreat_margin_mm

    def bounds(self, purpose):
        """Minimum start and allowed target heights around the planned waypoints."""
        pre = self.pregrasp_height_mm
        contact = self.grasp_height_mm
        low = max(25, contact - 10)
        lifted = self.lift_height_mm
        hover = self.observation_height_mm
        return {
            "Pregrasp descent": (hover - 1, pre - 5, pre + 5),
            "Grasp descent": (pre - 5, low, contact),
            "Lift object": (low, lifted - 15, lifted + 20),
            "Place object": (lifted - 15, low, contact),
            "Postplace retreat": (low, pre - 5, pre + 5),
            "Grasp clearance retreat": (pre - 5, hover - 1, self.retreat_height_mm + 3),
        }.get(purpose)


def _is_downward(tool):
    """Allow small feedback tilt from base -Z, independently of wrist yaw."""
    axis = tool[:3, 2]
    tilt_deg = np.degrees(np.arctan2(np.linalg.norm(axis[:2]), -axis[2]))
    return tilt_deg <= DOWNWARD_TOLERANCE_DEG


def require_grasp_motion(config, **flanges):
    """Use the arm's configured speed range and endpoint checks."""
    motion_speed_mm_s(config["motion"].get("speed_mm_s"))
    check_motion_endpoints(config, **flanges)


def require_stage(config, plane, purpose, expected_flange, target_flange, *, heights=GraspHeights()):
    """Preserve the task's distance, orientation and table-clearance bounds."""
    expected = validate_transform(expected_flange)
    target = validate_transform(target_flange)
    require_grasp_motion(config, start=expected, target=target)
    distance, angle = pose_distance(expected, target)
    max_distance = _MAX_TRAVEL_MM.get(purpose)
    if max_distance is None:
        raise ValueError("Unsupported motion purpose")
    alignment = purpose in ("Grasp alignment", "Wrist transition", "Return alignment")
    if distance > max_distance or angle > (70 if alignment else .1):
        raise ValueError("Motion exceeds the planned distance or rotation bound")
    tcp = tcp_transform(config)
    start_tcp, target_tcp = expected @ tcp, target @ tcp
    if alignment:
        if np.linalg.norm(start_tcp[:3, 3] - target_tcp[:3, 3]) > .2:
            raise ValueError("Alignment must preserve TCP position")
        if purpose == "Grasp alignment" and not _is_downward(target_tcp):
            raise ValueError("Grasp alignment must end vertically downward")
    bounds = heights.bounds(purpose)
    if bounds is not None:
        if (np.linalg.norm(start_tcp[:2, 3] - target_tcp[:2, 3]) > .2
                or not _is_downward(target_tcp)):
            raise ValueError("Grasp moves must be vertical with the gripper downward")
        start_height = start_tcp[2, 3] - table_z(plane, *start_tcp[:2, 3])
        end_height = target_tcp[2, 3] - table_z(plane, *target_tcp[:2, 3])
        min_start, min_end, max_end = bounds
        if start_height < min_start - .5 or not min_end - .5 <= end_height <= max_end + .5:
            raise ValueError("Grasp height outside planned clearance bounds")
        if (purpose in ("Lift object", "Postplace retreat", "Grasp clearance retreat")
                and end_height <= start_height):
            raise ValueError("Retreat must move upward")
        if purpose in ("Pregrasp descent", "Grasp descent", "Place object") and end_height >= start_height:
            raise ValueError("Descent must move downward")
    elif any(t[2, 3] - table_z(plane, *t[:2, 3]) < MIN_CLEARANCE_MM - 1 for t in (start_tcp, target_tcp)):
        raise ValueError(f"Start or target TCP clearance is below {MIN_CLEARANCE_MM - 1} mm")
