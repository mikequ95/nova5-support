# SPDX-License-Identifier: MulanPSL-2.0
"""Configuration, provenance and click-target validation; no hardware imports."""
from __future__ import annotations

import hashlib
import json
import os
import stat
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.spatial.transform import Rotation

from .geometry import (intersect_pixel_plane, pose_to_transform, target_flange,
                       transform_to_pose, validate_transform)


def read_json(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # The deployment rejects group-writable files, including on shared workstations.
    stream = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def trusted_json(path):
    """Use one open file for the permission check, data and digest."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(fd)
        if (not stat.S_ISREG(info.st_mode) or info.st_uid not in (0, os.geteuid())
                or info.st_mode & 0o022):
            raise ValueError("Use a trusted JSON file without group or other writes")
        data = stream.read()
    return json.loads(data), hashlib.sha256(data).hexdigest()


def load_config(path):
    return _config_at(Path(path).resolve(), read_json(path))


def _config_at(path, config):
    config["_root"] = str(path.parent)
    config["_path"] = str(path)
    sdk = config["robot"].get("sdk_path")
    if sdk:
        config["robot"]["sdk_path"] = str((path.parent / sdk).resolve())
    return config


def resolve(config, path):
    return (Path(config["_root"]) / path).resolve()


def board_spec(board):
    return {key: board[key] for key in ("inner_corners", "square_size_mm", "top_left_black")}


def require_board(config):
    if config["board"].get("print_size_verified") is not True:
        raise ValueError("Measure the printed board, set square_size_mm and print_size_verified=true first")


def tcp_transform(config):
    pose = config["tcp"].get("flange_to_tcp_mm_deg")
    if pose is None:
        raise ValueError("TCP is unknown. Set tcp.flange_to_tcp_mm_deg to six measured mm/degree values")
    return pose_to_transform(pose)


def load_intrinsics(config):
    return _intrinsics(config, read_json(resolve(config, config["files"]["intrinsics"])))


def _intrinsics(config, data):
    if board_spec(data["board"]) != board_spec(config["board"]):
        raise ValueError("Printed board geometry changed; recalibrate")
    if data["image_size"] != [config["camera"]["width"], config["camera"]["height"]]:
        raise ValueError("Camera resolution does not match intrinsics")
    rms = float(data["rms"])
    if not np.isfinite(rms) or rms > config["validation"]["intrinsics_max_rms_px"]:
        raise ValueError("Intrinsics reprojection error exceeds configured limit")
    return data


def load_handeye(config):
    return _handeye(config, read_json(resolve(config, config["files"]["handeye"])),
                    digest(resolve(config, config["files"]["intrinsics"])))


def _handeye(config, data, intrinsics_hash):
    if data.get("intrinsics_sha256") != intrinsics_hash:
        raise ValueError("Hand-eye result belongs to different intrinsics; recalibrate")
    validate_transform(np.asarray(data["T_flange_camera"]))
    if data.get("quality_passed") is not True:
        raise ValueError("Hand-eye quality gates did not pass")
    for metric, limit in (("board_position_rms_mm", "handeye_translation_rms_mm"),
                          ("board_rotation_rms_deg", "handeye_rotation_rms_deg")):
        value = float(data["metrics"][metric])
        threshold = float(config["validation"][limit])
        if not np.isfinite(value) or not np.isfinite(threshold) or threshold <= 0 or value > threshold:
            raise ValueError(f"Hand-eye {metric} exceeds current quality limit")
    if not data.get("views") or any(not np.isfinite(v["reprojection_rms_px"]) or
            v["reprojection_rms_px"] > config["validation"]["board_max_rms_px"] for v in data["views"]):
        raise ValueError("Hand-eye chessboard reprojection error exceeds current limit")
    return data


def load_plane(config):
    return _plane(config, read_json(resolve(config, config["files"]["plane"])),
                  digest(resolve(config, config["files"]["handeye"])))


def _plane(config, data, handeye_hash):
    if data.get("handeye_sha256") != handeye_hash:
        raise ValueError("Work plane belongs to a different hand-eye calibration")
    return validate_plane(config, data)


def validate_plane(config, data):
    """Check the base-frame table geometry independently of image projection."""
    n = np.asarray(data["normal"], dtype=float)
    if n.shape != (3,) or not np.all(np.isfinite(n)) or not np.isclose(np.linalg.norm(n), 1):
        raise ValueError("Work plane must have a finite unit normal")
    if not np.isfinite(data["offset_mm"]):
        raise ValueError("Invalid work plane offset")
    error = data["quality"]["reprojection_rms_px"]
    limit = config["validation"]["board_max_rms_px"]
    if error < 0:
        raise ValueError("Plane reprojection RMS cannot be negative")
    if (type(limit) not in (int, float) or not np.isfinite(limit) or limit <= 0
            or not np.isfinite(error) or error > limit):
        raise ValueError("Plane reprojection error exceeds current limit")
    return data


def load_setup(path):
    """Validate the calibration chain using the same bytes as its signature."""
    path = Path(path)
    raw, config_hash = trusted_json(path)
    config = _config_at(path.resolve(), raw)
    limits = config["validation"]
    for key in ("intrinsics_max_rms_px", "board_max_rms_px",
                "handeye_translation_rms_mm", "handeye_rotation_rms_deg"):
        if type(limits[key]) not in (int, float) or not np.isfinite(limits[key]) or limits[key] <= 0:
            raise ValueError("Calibration RMS limits must be finite and positive")
    data, hashes = {}, {}
    for name in ("intrinsics", "handeye", "plane"):
        data[name], hashes[name] = trusted_json(path.parent / config["files"][name])
    intrinsic = _intrinsics(config, data["intrinsics"])
    handeye = _handeye(config, data["handeye"], hashes["intrinsics"])
    plane = _plane(config, data["plane"], hashes["handeye"])
    identity = config_hash, _signature(config, hashes)
    if identity != (trusted_json(path)[1], setup_signature(config)):
        raise ValueError("Calibration changed during validation")
    return config, intrinsic, handeye, plane, identity


def setup_signature(config):
    """Bind physical validation to this exact camera, TCP and calibration set."""
    return _signature(config, {k: trusted_json(Path(config["_root"]) / config["files"][k])[1]
                               for k in ("intrinsics", "handeye", "plane")})


def _signature(config, hashes):
    setup = {"files": hashes,
             "tcp": tcp_transform(config).tolist(), "board": board_spec(config["board"]),
             "camera": config["camera"]}
    return hashlib.sha256(json.dumps(setup, sort_keys=True, allow_nan=False).encode()).hexdigest()


def check_validation(report, signature, config):
    """Check the operator's record without treating a matching hash as a measurement."""
    if not isinstance(report, dict) or report.get("setup_sha256") != signature:
        raise ValueError("Independent validation is stale or belongs to another setup")
    count = report.get("points")
    error, tolerance = report.get("max_error_mm"), report.get("tolerance_mm")
    note = report.get("operator_note")
    if (type(count) is not int or count < 3
            or any(type(v) not in (int, float) or not np.isfinite(v) for v in (error, tolerance))
            or tolerance <= 0 or not 0 <= error <= tolerance
            or not isinstance(note, str) or not note.strip()):
        raise ValueError("Independent validation needs at least three points, an error within tolerance and a note")
    recorded = {key: report[key] for key in WORKSPACE_KEYS if key in report}
    if recorded != workspace_record(config):
        raise ValueError("Independent validation does not match the configured workspace")


def check_camera_identity(camera, intrinsics):
    if camera.identity != intrinsics.get("camera_identity"):
        raise ValueError("Camera identity/profile differs from calibration; do not reuse these intrinsics")


def pose_distance(a, b):
    a, b = np.asarray(a), np.asarray(b)
    translation = float(np.linalg.norm(a[:3, 3] - b[:3, 3]))
    angle = float(np.rad2deg(Rotation.from_matrix(a[:3, :3].T @ b[:3, :3]).magnitude()))
    return translation, angle


MAX_MOVE_TIMEOUT_S = 300
ARRIVAL_LIMITS = {"position_tolerance_mm": 1.0, "orientation_tolerance_deg": 1.0}


def motion_speed_mm_s(value):
    if type(value) not in (int, float) or not 1 <= value <= 50 or value != int(value):
        raise ValueError("speed_mm_s must be a whole number from 1 to 50")
    return int(value)


def within_arrival_tolerance(actual, target, position_mm, rotation_deg):
    distance, angle = pose_distance(actual, target)
    # Converting an exact boundary rotation through matrices can round it down.
    return distance <= position_mm and round(angle, 12) <= rotation_deg


WORKSPACE_KEYS = ("workspace_min_mm", "workspace_max_mm", "tcp_workspace_min_mm", "tcp_workspace_max_mm")


def workspace_bounds(config, *, tcp=False, error_message="Set finite XYZ workspace_min_mm < workspace_max_mm"):
    """A separate TCP box overrides the legacy shared bounds only for the tool."""
    motion = config["motion"]
    separate = tcp and any(key in motion for key in WORKSPACE_KEYS[2:])
    keys = WORKSPACE_KEYS[2:] if separate else WORKSPACE_KEYS[:2]
    values = [motion.get(key) for key in keys]
    if any(not isinstance(v, list) or len(v) != 3 or
           any(type(x) not in (int, float) for x in v) for v in values):
        raise ValueError(error_message)
    low, high = np.asarray(values, dtype=float)
    if not np.all(np.isfinite([low, high])) or not np.all(low < high):
        raise ValueError(error_message)
    return low, high


def workspace_record(config):
    workspace_bounds(config)
    workspace_bounds(config, tcp=True)
    motion = config["motion"]
    return {key: motion[key] for key in WORKSPACE_KEYS if key in motion}


def check_motion_endpoints(config, **flanges):
    """Check motion permission and both flange and TCP workspace bounds."""
    if config["motion"].get("enabled") is not True:
        raise ValueError("Set motion.enabled=true after verifying the installation")
    flange_bounds = workspace_bounds(config)
    tcp_bounds = workspace_bounds(config, tcp=True)
    tcp = tcp_transform(config)
    for label, transform in flanges.items():
        flange = validate_transform(transform)
        for point_name, point, (low, high) in (("flange", flange[:3, 3], flange_bounds),
                                               ("TCP", (flange @ tcp)[:3, 3], tcp_bounds)):
            outside = np.flatnonzero((point < low) | (point > high))
            if outside.size:
                axis = int(outside[0])
                raise ValueError(
                    f"{label} {point_name} {'XYZ'[axis]}={point[axis]:.3f} mm "
                    f"outside workspace [{low[axis]:.3f}, {high[axis]:.3f}] mm")


def plan_click(pixel, z_mm, T_base_flange, config, intrinsics, handeye, plane, orientation=None,
               *, height_mm=None):
    """Intersect the clicked surface; use absolute Z or vertical height above it."""
    T_base_flange = np.asarray(T_base_flange, dtype=float)
    validate_transform(T_base_flange)
    if (z_mm is None) == (height_mm is None):
        raise ValueError("Specify exactly one of base Z and height above surface")
    if height_mm is not None:
        if not np.isfinite(height_mm) or height_mm <= 0:
            raise ValueError("Height above surface must be finite and positive")
    elif not np.isfinite(z_mm):
        raise ValueError("Target base Z must be finite")
    u, v = pixel
    width, height = intrinsics["image_size"]
    if not (np.isfinite(u) and np.isfinite(v) and 0 <= u < width and 0 <= v < height):
        raise ValueError("Pixel is outside the original calibrated image")
    T_flange_tcp = tcp_transform(config)
    T_base_camera = T_base_flange @ np.asarray(handeye["T_flange_camera"])
    point = intersect_pixel_plane(pixel, intrinsics["K"], intrinsics["dist"],
                                  T_base_camera, plane["normal"], plane["offset_mm"])
    if height_mm is not None:
        z_mm = float(point[2] + height_mm)
    T_current_tcp = T_base_flange @ T_flange_tcp
    target = T_current_tcp.copy()
    if orientation is not None:
        target[:3, :3] = np.asarray(orientation)
    target[:3, 3] = [point[0], point[1], z_mm]
    validate_transform(target)
    if z_mm <= point[2]:
        raise ValueError("Target TCP must hover above the clicked surface in base Z")
    flange = target_flange(target, T_flange_tcp)
    return {"pixel": [float(u), float(v)], "surface_point_mm": point.tolist(),
            "height_above_surface_mm": float(z_mm - point[2]),
            "tcp_pose_mm_deg": transform_to_pose(target),
            "flange_pose_mm_deg": transform_to_pose(flange),
            "T_base_tcp": target.tolist(), "T_base_flange": flange.tolist()}


def require_motion(config, current_flange, plan, *, signature=None):
    """Check fixed-orientation linear moves against measured bounds."""
    if config["motion"].get("enabled") is not True:
        raise ValueError("motion.enabled must be explicitly set true after validation")
    if config["robot"].get("compatibility_verified") is not True:
        raise ValueError("Verify SDK/controller compatibility before enabling motion")
    if config["tcp"].get("measured_and_verified") is not True:
        raise ValueError("TCP must be physically verified before motion")
    if config["validation"].get("independent_validation_passed") is not True:
        raise ValueError("Independent physical calibration validation is required")
    require_board(config)
    motion = config["motion"]
    if motion["workspace_min_mm"] is None or motion["workspace_max_mm"] is None:
        raise ValueError("Set measured workspace bounds before motion")
    workspace_bounds(config, error_message="Invalid workspace bounds")
    report, _ = trusted_json(Path(config["_root"]) / "calibrations/validation.json")
    current_signature = setup_signature(config)
    if signature is not None and signature != current_signature:
        raise ValueError("Calibration changed since the selected image")
    check_validation(report, current_signature, config)
    target = np.asarray(plan["T_base_flange"])
    current = np.asarray(current_flange)
    distance, angle = pose_distance(current, target)
    max_step = float(motion["max_step_mm"])
    if not np.isfinite(max_step) or max_step <= 0 or distance > max_step:
        raise ValueError(f"Move distance {distance:.2f} mm exceeds max_step_mm")
    if angle > 0.1:
        raise ValueError("Tool orientation changed. Reacquire the image.")
    check_motion_endpoints(config, current=current, target=target)
    if not np.allclose(target @ tcp_transform(config), plan["T_base_tcp"], atol=1e-6, rtol=0):
        raise ValueError("TCP and compensated flange targets disagree")
    if type(motion["speed_mm_s"]) is not int or not 1 <= motion["speed_mm_s"] <= 20:
        raise ValueError("speed_mm_s must be an integer from 1 to 20")
    if not np.isfinite(motion["timeout_s"]) or motion["timeout_s"] <= 0:
        raise ValueError("timeout_s must be finite and positive")
