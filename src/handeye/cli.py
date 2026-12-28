# SPDX-License-Identifier: MulanPSL-2.0
"""Small command-line workflow. Camera UI uses unscaled, frozen RGB frames."""
from __future__ import annotations

from contextlib import ExitStack
import importlib.util
import json
from pathlib import Path
import queue
import threading
import time

from .commands import main

if __name__ == "__main__":
    raise SystemExit(main())

import cv2
import numpy as np

from .calibration import calibrate_intrinsics, detect_corners, solve_board_pose, solve_handeye
from .camera import Camera
from .capture import _utc
# Keep the deprecated imports for standalone camera, skill and field tools.
from .capture import require_capture_idle as _require_capture_idle
from .capture import stationary_snapshot as _stationary_snapshot
from .geometry import pose_to_transform, target_flange, transform_to_pose
from .workflow import (board_spec, check_camera_identity, check_validation, digest, load_config,
                       load_handeye, load_intrinsics, load_plane, load_setup, plan_click,
                       pose_distance, read_json, require_board, require_motion,
                       resolve, save_json, tcp_transform, trusted_json, workspace_record)


def _print(value):
    print(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), flush=True)


def _robot(config, *, feedback_only=True):
    from .robot import DobotRobot
    if not feedback_only and config["robot"].get("pose_stability"):
        return DobotRobot(config["robot"], tcp_offset=tcp_transform(config))
    return DobotRobot(config["robot"], feedback_only=feedback_only)


def _save_image(path, frame):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), frame):
        raise RuntimeError(f"Cannot save {path}")


def _same_size(frame, intrinsics):
    if [frame.shape[1], frame.shape[0]] != intrinsics["image_size"]:
        raise ValueError("Image dimensions do not match intrinsic calibration")


def capture(args, config):
    require_board(config)
    folder = resolve(config, args.session)
    folder.mkdir(parents=True, exist_ok=True)
    manifest_path = folder / "samples.json"
    intrinsic = load_intrinsics(config) if args.command == "capture-handeye" else None
    with ExitStack() as stack:
        camera = stack.enter_context(Camera(config["camera"]))
        robot = stack.enter_context(_robot(config)) if intrinsic is not None else None
        if intrinsic:
            check_camera_identity(camera, intrinsic)
        manifest = {"kind": args.command, "board": board_spec(config["board"]),
                    "camera_identity": camera.identity, "samples": []}
        if manifest_path.exists():
            previous = read_json(manifest_path)
            for key in ("kind", "board", "camera_identity"):
                if previous[key] != manifest[key]:
                    raise ValueError(f"Cannot mix {key} in existing capture folder")
            manifest = previous
        title = "RGB capture: S save | Q quit"
        cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
        print("Press S to save and Q to quit. Keep the board fixed during hand-eye capture; stop jogging, exit drag mode and remain still for at least 1 second before S.")
        if robot:
            print("Robot poses are read only from the feedback port. Use the official software to adjust poses; capture does not require TCP/IP control mode.")
        try:
            while True:
                frame, stamp = camera.read()
                preview = frame.copy()
                try:
                    corners = detect_corners(frame, config["board"])
                    cv2.drawChessboardCorners(preview, tuple(config["board"]["inner_corners"]), corners, True)
                    status = f"Board found. Saved {len(manifest['samples'])}"
                except ValueError:
                    status = "Board not found"
                cv2.putText(preview, status, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 0, 255), 2)
                cv2.imshow(title, preview)
                key = cv2.waitKey(20) & 0xFF
                if key in (ord("q"), 27) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if key == ord("s"):
                    try:
                        if robot:
                            frame, record = _stationary_snapshot(camera, robot)
                        else:
                            frame, stamp = camera.read()
                            record = {"captured_at": _utc(), "host_frame_received_at": stamp}
                        detect_corners(frame, config["board"])
                        filename = f"{len(manifest['samples']):04d}.png"
                        if (folder / filename).exists():
                            raise ValueError("Untracked image exists; use a new session folder")
                        _save_image(folder / filename, frame)
                        record["image"] = filename
                        manifest["samples"].append(record)
                        save_json(manifest_path, manifest)
                        print(f"Saved {filename}", flush=True)
                    except (ValueError, RuntimeError) as exc:
                        print(f"Capture refused: {exc}", flush=True)
        finally:
            cv2.destroyAllWindows()


def calibrate(args, config):
    require_board(config)
    folder = resolve(config, args.session)
    manifest = read_json(folder / "samples.json")
    expected = "capture-intrinsics" if args.command == "calibrate-intrinsics" else "capture-handeye"
    if manifest["kind"] != expected or manifest["board"] != board_spec(config["board"]):
        raise ValueError("Session kind/board geometry mismatch; recapture after changing measured size")
    samples = [{**s, "image": str((folder / s["image"]).resolve())} for s in manifest["samples"]]
    if args.command == "calibrate-intrinsics":
        result = calibrate_intrinsics([s["image"] for s in samples], config["board"],
                                      max_rms_px=config["validation"]["intrinsics_max_rms_px"])
        result["camera_identity"] = manifest["camera_identity"]
        key = "intrinsics"
    else:
        intrinsic = load_intrinsics(config)
        if manifest["camera_identity"] != intrinsic["camera_identity"]:
            raise ValueError("Hand-eye session uses a different camera/profile")
        result = solve_handeye(samples, config["board"], intrinsic,
                               max_board_position_rms_mm=config["validation"]["handeye_translation_rms_mm"],
                               max_board_rotation_rms_deg=config["validation"]["handeye_rotation_rms_deg"],
                               max_board_rms_px=config["validation"]["board_max_rms_px"])
        result["intrinsics_sha256"] = digest(resolve(config, config["files"]["intrinsics"]))
        result["quality_passed"] = True  # solver rejects configured thresholds
        key = "handeye"
    result["created_at"] = _utc()
    result["source_session"] = str(folder)
    out = resolve(config, config["files"][key])
    save_json(out, result)
    _print({"saved": str(out), "quality": result.get("metrics", {"rms_px": result.get("rms")})})


def plane_capture(args, config):
    require_board(config)
    intrinsic, handeye = load_intrinsics(config), load_handeye(config)
    offset = args.surface_offset_mm
    if not np.isfinite(offset) or offset < 0:
        raise ValueError("surface-offset-mm must be the nonnegative board-face height above the clicked plane")
    with Camera(config["camera"]) as camera, _robot(config) as robot:
        check_camera_identity(camera, intrinsic)
        input("Keep the board on the work plane and arm stationary; press Enter to capture: ")
        frame, sample = _stationary_snapshot(camera, robot)
    _same_size(frame, intrinsic)
    T_camera_board, quality = solve_board_pose(frame, intrinsic["K"], intrinsic["dist"], config["board"],
                                              max_rms_px=config["validation"]["board_max_rms_px"])
    T_base_board = np.asarray(sample["T_base_flange"]) @ np.asarray(handeye["T_flange_camera"]) @ T_camera_board
    normal = T_base_board[:3, 2].copy()
    if normal[2] < 0:
        normal *= -1
    if normal[2] < 0.95:
        raise ValueError("First version expects a near-horizontal tabletop in base coordinates")
    point = T_base_board[:3, 3] - offset * normal
    output = resolve(config, config["files"]["plane"])
    picture = output.with_suffix(".png")
    _save_image(picture, frame)
    result = {"normal": normal.tolist(), "offset_mm": float(-normal @ point),
              "surface_offset_mm": offset, "T_base_board": T_base_board.tolist(),
              "handeye_sha256": digest(resolve(config, config["files"]["handeye"])),
              "image": str(picture), "sample": sample, "quality": quality, "created_at": _utc()}
    save_json(output, result)
    _print({"saved": str(output), "normal": result["normal"], "offset_mm": result["offset_mm"]})


def click(args, config=None):
    if args.execute:
        config, intrinsic, handeye, plane, identity = load_setup(args.config)
    else:
        if config is None:
            config = load_config(args.config)
        intrinsic, handeye, plane = load_intrinsics(config), load_handeye(config), load_plane(config)
    require_board(config)
    T_flange_tcp = tcp_transform(config)
    results = queue.Queue()
    cancel = threading.Event()
    worker = None
    pending_pixel = None
    plan = None
    snapshot = None
    snapshot_monotonic = 0
    orientation = None
    frame = None
    test_mode = getattr(args, "test_motion", False)
    anchor = None
    needs_refresh = True
    title = "Click RGB | R fresh snapshot | M execute | ESC stop/quit"

    def select(event, x, y, flags, param):
        nonlocal pending_pixel
        if event == cv2.EVENT_LBUTTONDOWN and worker is None and not needs_refresh:
            pending_pixel = (x, y)

    def check_session():
        if load_setup(args.config)[-1] != identity:
            raise ValueError("Calibration/configuration changed. Restart the click session")
        if time.monotonic() - snapshot_monotonic > config["motion"]["max_snapshot_age_s"]:
            raise ValueError("Snapshot expired before motion submission; press R")

    def move(robot, target):
        try:
            current = robot.wait_enabled_still(cancel_event=cancel)
            start = np.asarray(snapshot["T_base_flange"])
            distance, angle = pose_distance(current, start)
            if distance > .2 or angle > .1:
                raise ValueError("Arm moved while confirming; press R")
            if test_mode:
                from .test_motion import require_test_motion, SPEED_MM_S, TIMEOUT_S
                require_test_motion(config, current, target, anchor, plane, execute=args.execute)
                travel_mm, _ = pose_distance(current, np.asarray(target["T_base_flange"]))
                speed = SPEED_MM_S
                timeout_s = max(TIMEOUT_S, 2 * travel_mm / speed + 10)
            else:
                require_motion(config, current, target, signature=identity[1])
                speed = config["motion"]["speed_mm_s"]
                timeout_s = config["motion"]["timeout_s"]
            robot.verify_feedback_pose()
            check_session()
            robot.move_flange(target["flange_pose_mm_deg"], speed, timeout_s=timeout_s,
                              cancel_event=cancel, pose_stability=True, expected_start=transform_to_pose(start))
            if test_mode:
                from .test_motion import table_z
                actual_tcp = pose_to_transform(robot.read_flange_pose()) @ T_flange_tcp
                achieved = {"controller_tcp_mm_deg": transform_to_pose(actual_tcp),
                            "height_above_calibrated_table_mm":
                                float(actual_tcp[2, 3] - table_z(plane, *actual_tcp[:2, 3])),
                            "note": "Controller feedback only; check physical alignment with the clicked point."}
                _print(achieved)
                save_json(resolve(config, f"logs/test-result-{time.time_ns()}.json"),
                          {"created_at": _utc(), "target": target, **achieved})
            results.put((True, "Motion complete. Press R for a new snapshot."))
        except Exception as exc:
            results.put((False, f"Motion stopped/failed: {exc}"))

    with Camera(config["camera"]) as camera, _robot(config, feedback_only=not args.execute) as robot:
        check_camera_identity(camera, intrinsic)
        if test_mode and args.execute:
            robot.verify_feedback_pose()
        cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(title, select)
        message = "PREVIEW ONLY" if not args.execute else "Execution requested; M checks all motion gates"
        request_refresh = True
        try:
            while True:
                if worker is not None and not worker.is_alive():
                    worker.join()
                    worker = None
                    _, message = results.get_nowait()
                    needs_refresh = True
                    plan = None
                    print(message, flush=True)
                if request_refresh and worker is None:
                    frame, snapshot = _stationary_snapshot(camera, robot)
                    _same_size(frame, intrinsic)
                    snapshot_monotonic = time.monotonic()
                    if anchor is None:
                        anchor = np.asarray(snapshot["T_base_flange"])
                    orientation = (np.asarray(snapshot["T_base_flange"]) @ T_flange_tcp)[:3, :3]
                    plan = None
                    pending_pixel = None
                    needs_refresh = False
                    request_refresh = False
                    message = "Frozen RGB: click a point on the calibrated surface"
                if pending_pixel is not None:
                    try:
                        plan = plan_click(pending_pixel, args.z_mm, snapshot["T_base_flange"], config,
                                          intrinsic, handeye, plane, orientation,
                                          height_mm=getattr(args, "height_mm", None))
                        _print(plan)
                        message = "Target preview. M moves only with --execute. R reacquires."
                    except (ValueError, RuntimeError) as exc:
                        plan = None
                        message = f"Rejected: {exc}"
                    pending_pixel = None
                preview = frame.copy()
                if test_mode and anchor is not None:
                    from .test_motion import table_z
                    start = (anchor @ T_flange_tcp)[:3, 3]
                    ground = np.array([start[0], start[1], table_z(plane, *start[:2]), 1.0])
                    camera_point = np.linalg.inv(np.asarray(snapshot["T_base_flange"]) @
                                                np.asarray(handeye["T_flange_camera"])) @ ground
                    if camera_point[2] > 0:
                        projected, _ = cv2.projectPoints(camera_point[:3].reshape(1, 3), np.zeros(3),
                                                        np.zeros(3), np.asarray(intrinsic["K"]),
                                                        np.asarray(intrinsic["dist"]))
                        uv = tuple(int(round(v)) for v in projected.reshape(2))
                        if 0 <= uv[0] < preview.shape[1] and 0 <= uv[1] < preview.shape[0]:
                            cv2.drawMarker(preview, uv, (0, 255, 0), cv2.MARKER_CROSS, 24, 2)
                            cv2.putText(preview, "START TCP", (uv[0]+8, uv[1]-8),
                                        cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 255, 0), 1)
                if plan:
                    cv2.drawMarker(preview, tuple(int(v) for v in plan["pixel"]), (0, 0, 255), cv2.MARKER_CROSS, 24, 2)
                    xyz = plan["tcp_pose_mm_deg"][:3]
                    cv2.putText(preview, f"TCP mm: {xyz[0]:.1f} {xyz[1]:.1f} {xyz[2]:.1f}",
                                (12, 56), cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 0, 255), 2)
                cv2.putText(preview, "MOVING - ESC cancels" if worker else message[:105],
                            (12, 28), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 255), 2)
                cv2.imshow(title, preview)
                key = cv2.waitKey(30) & 0xFF
                if key in (27, ord("q")) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                    cancel.set()
                    break
                if key == ord("r") and worker is None:
                    request_refresh = True
                if key == ord("m") and worker is None and plan is not None and not needs_refresh:
                    try:
                        if not args.execute:
                            raise ValueError("Preview only; restart the click test with --execute"
                                             if test_mode else
                                             "Preview only; restart with --execute after physical validation")
                        max_age = config["motion"]["max_snapshot_age_s"]
                        if not np.isfinite(max_age) or max_age <= 0 or time.monotonic() - snapshot_monotonic > max_age:
                            raise ValueError("Snapshot expired; press R")
                        current = pose_to_transform(robot.read_flange_pose())
                        distance, angle = pose_distance(current, np.asarray(snapshot["T_base_flange"]))
                        if distance > .2 or angle > .1:
                            raise ValueError("Arm moved since image; press R")
                        if test_mode:
                            from .test_motion import require_test_motion
                            require_test_motion(config, current, plan, anchor, plane, execute=args.execute)
                        else:
                            require_motion(config, current, plan, signature=identity[1])
                            if not robot.status()["ready"]:
                                raise ValueError("Robot must already be enabled, stationary and error-free")
                        check_session()
                        log = {"created_at": _utc(), "target": plan, "snapshot": snapshot,
                               "test_motion": test_mode, "session_anchor": anchor.tolist(),
                               "configuration_sha256": identity[0]}
                        for name in ("intrinsics", "handeye", "plane"):
                            path = Path(config["_root"]) / config["files"][name]
                            log[name + "_sha256"] = trusted_json(path)[1]
                        save_json(resolve(config, f"logs/target-{time.time_ns()}.json"), log)
                        cancel.clear()
                        worker = threading.Thread(target=move, args=(robot, plan), daemon=False)
                        worker.start()
                        needs_refresh = True
                    except (ValueError, RuntimeError) as exc:
                        message = f"Move refused: {exc}"
                        print(message, flush=True)
        finally:
            cancel.set()
            if worker is not None:
                # Do not close the SDK while its movement thread is sending Stop.
                worker.join()
            cv2.destroyAllWindows()


def _run(args, parser):
    try:
        if args.command == "tcp-target":
            _print({"flange_pose_mm_deg": transform_to_pose(target_flange(pose_to_transform(args.tcp_pose),
                                                                                      pose_to_transform(args.offset)))})
            return
        if args.command == "click":
            return click(args)
        if args.command == "record-validation":
            config, *_, identity = load_setup(args.config)
            report = {"created_at": _utc(), "setup_sha256": identity[1],
                      **workspace_record(config),
                      "max_error_mm": args.max_error_mm, "tolerance_mm": args.tolerance_mm,
                      "points": args.points, "operator_note": args.note,
                      "source": "Operator-provided physical measurements; not an automatic accuracy assessment"}
            check_validation(report, identity[1], config)
            path = Path(config["_root"]) / "calibrations/validation.json"
            updated, config_hash = trusted_json(args.config)
            if config_hash != identity[0] or load_setup(args.config)[-1] != identity:
                raise ValueError("Configuration changed while recording validation")
            save_json(path, report)
            updated["validation"]["independent_validation_passed"] = True
            save_json(config["_path"], updated)
            _print({"recorded": str(path), "motion_enabled": updated["motion"]["enabled"]})
            return
        config = load_config(args.config)
        if args.command == "doctor":
            _print({"config": config["_path"], "dependencies": {m: importlib.util.find_spec(m) is not None
                     for m in ("numpy", "scipy", "cv2", "pyorbbecsdk")},
                    "official_sdk_found": ((Path(config["robot"]["sdk_path"]) / "dobot_sdk/__init__.py").is_file()
                        if config["robot"].get("sdk_path") else importlib.util.find_spec("dobot_sdk") is not None),
                    "board_print_measured": config["board"]["print_size_verified"],
                    "tcp_known": config["tcp"]["flange_to_tcp_mm_deg"] is not None,
                    "motion_enabled": config["motion"]["enabled"],
                    "calibration_files": {k: resolve(config, v).is_file() for k, v in config["files"].items()},
                    "note": "Offline check only. No device was opened."})
        elif args.command == "robot-status":
            with _robot(config, feedback_only=not args.dashboard) as robot:
                _print({"status": robot.status(), "flange_pose_mm_deg": robot.read_flange_pose()})
        elif args.command.startswith("capture-") and args.command != "capture-plane":
            capture(args, config)
        elif args.command.startswith("calibrate-"):
            calibrate(args, config)
        elif args.command == "capture-plane":
            plane_capture(args, config)
        elif args.command == "project":
            require_board(config)
            _print(plan_click(args.pixel, args.z_mm, pose_to_transform(args.flange_pose), config,
                              load_intrinsics(config), load_handeye(config), load_plane(config)))
    except (ValueError, RuntimeError, OSError, KeyError, ImportError) as exc:
        parser.exit(2, f"Error: {exc}\n")
