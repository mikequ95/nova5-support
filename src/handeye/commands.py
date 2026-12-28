# SPDX-License-Identifier: MulanPSL-2.0
"""Parse arguments before loading the optional calibration stack."""
import argparse


def main(argv=None):
    parser = argparse.ArgumentParser(description="RGB checkerboard hand-eye calibration and software TCP compensation; lengths in mm and angles in deg")
    parser.add_argument("--config", default="config.json")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor", help="Check dependencies and incomplete parameters offline; do not connect to devices")
    cmd = sub.add_parser("robot-status", help="Read state, zero tool coordinates and actual pose from real-time feedback")
    cmd.add_argument("--dashboard", action="store_true",
                     help="Also inspect the command interface (requires TCP/IP control mode); do not change settings or move")
    for name, default in (("capture-intrinsics", "sessions/intrinsics"), ("calibrate-intrinsics", "sessions/intrinsics"),
                          ("capture-handeye", "sessions/handeye"), ("calibrate-handeye", "sessions/handeye")):
        cmd = sub.add_parser(name)
        cmd.add_argument("--session", default=default, help="Sample directory relative to the configuration file")
    cmd = sub.add_parser("capture-plane", help="Capture the work plane using the board-to-surface normal offset")
    cmd.add_argument("--surface-offset-mm", type=float, required=True,
                     help="Distance from the clicked surface to the board surface along its normal; zero for the board itself")
    cmd = sub.add_parser("click", help="Freeze the RGB frame and click; preview targets by default")
    cmd.add_argument("--z-mm", type=float, required=True, help="Absolute target TCP Z in the robot base frame, in mm")
    cmd.add_argument("--execute", action="store_true", help="Allow execution with M after configuration and runtime checks")
    cmd = sub.add_parser("project", help="Calculate pixel-to-TCP/flange targets offline without device connections")
    cmd.add_argument("--pixel", type=float, nargs=2, required=True)
    cmd.add_argument("--flange-pose", type=float, nargs=6, required=True)
    cmd.add_argument("--z-mm", type=float, required=True)
    cmd = sub.add_parser("tcp-target", help="Calculate the target TCP-to-flange conversion without device connections")
    cmd.add_argument("--tcp-pose", type=float, nargs=6, required=True)
    cmd.add_argument("--offset", type=float, nargs=6, required=True,
                     help="Flange-to-TCP XYZ (mm) and fixed XYZ Euler angles (deg)")
    cmd = sub.add_parser("record-validation", help="Record completed independent physical validation without commanding motion")
    cmd.add_argument("--max-error-mm", type=float, required=True)
    cmd.add_argument("--tolerance-mm", type=float, required=True)
    cmd.add_argument("--points", type=int, required=True)
    cmd.add_argument("--note", required=True, help="Measurement method, locations and result notes")
    args = parser.parse_args(argv)
    try:
        from .cli import _run
    except ModuleNotFoundError as exc:
        if exc.name not in {"cv2", "numpy", "scipy"}:
            raise
        parser.error(f"Missing {exc.name}. Install nova5-support[calibration] "
                     "with pip install '.[calibration]' from the source directory.")
    return _run(args, parser)
