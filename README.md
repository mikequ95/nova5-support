# Nova5 support

`handeye` calibrates the wrist camera and computes tool poses. `pgi_hand` provides PGI protocol and motion helpers. Supply calibration and device settings for each installation. Stop the deployment before using the calibration CLI to access a device that a primitive owns.

## Upgrading

Version 0.3.0 adds [configurable tabletop grasp heights](#tabletop-grasp). Existing calls to `require_stage` use the default heights. Pregrasp and grasp descents now reject targets at or above the starting height.

The Python packages, console commands and optional dependencies are unchanged from 0.2.0. A plain install supports `--help`. Select the extras needed for each device or calculation.

The original Nova5 deployment pins `nova5-support==0.1.0`. Keep that deployment on `v0.1.0` and its documented core revision. For a new arm and gripper application use `.[robot,pgi]`. Use `.[robot,legacy]` to include all former base dependencies. The `legacy` extra does not change the package version.

## PGI opening width

For the PGI-140-80-W-S with the Nova5 fingertips, `pgi_hand.motion.opening_width_m` maps positions 0 to 1000 linearly to a clear gap of 0 to 0.080 m. The measured gap at 500 was 0.040 m. Zero is the nominal closed gap. Verify the range and midpoint for your installation before enabling motion, especially after changing fingertips.

`target_from_width` rejects unrepresentable positions. Pass the same `PGISettings` to both conversions and the opening and closing checks. The measured endpoints define 1000 equal steps, each 0.00008 m by default. The driver accepts spans of at least 0.001 m within 0 to 0.080 m. Verify both endpoints and linearity for the installed fingers. The checks compare force and speed register values with the configured percentages and never change them. The original `target_from_request` still accepts normalized joint values for the 0.1 deployment.

The opening and closing checks limit travel to 20 ticks by default for commissioning. An application that owns the devices can set `max_travel_raw` to allow one absolute movement within the measured endpoints. The checks still require valid direction, stopped feedback and matching settings. The caller must monitor the actual position and contact after dispatch.

## Install

Use Linux and Python 3.11 or 3.12. Use Python 3.12 for the Robonix Nova5 deployment because the wrist and skill packages require it. On Python 3.11 the camera SDK adds Open3D and can select different NumPy and OpenCV versions. Resolve each environment independently.

Build from a clean source checkout. The pinned `uv_build` backend reads the two packages from `src/` and ignores old `build/lib` output. Both pip and uv can install the project. For offline installations, cache the backend and the selected dependencies first.

Camera capture requires a graphical desktop, OpenGL/GLib/libusb libraries and USB permissions. Building `evdev` from source requires GCC or Clang, Linux input headers and headers matching the selected Python. If that Python requests an unavailable Clang, use `CC=gcc CXX=g++` for the install command when GCC is available. Bundled Python headers must come from that interpreter, not a different system Python version.

From the repository root, install a single extra for one device or combine the extras for a calibration station.

| Extra         | Use                                                                           |
| ------------- | ----------------------------------------------------------------------------- |
| `robot`       | Dobot V4, pose transforms and stationary checks with NumPy and SciPy          |
| `pgi`         | PGI protocol and motion with PySerial 3.5                                     |
| `calibration` | Pixel projection, offline `nova5-calibrate` and the pick skill with OpenCV    |
| `camera`      | Calibration dependencies and the Orbbec RGB SDK                               |
| `report`      | `nova5-checkerboard` PDF generation with ReportLab                            |
| `legacy`      | The base dependencies of 0.1.0, including calibration, serial and PDF support |
| `test`        | Legacy dependencies, pytest and the build backend for offline tests           |

Arm-only Python code needs `.[robot]`. The `robot-status` command also loads OpenCV. To check its dependencies without connecting to the controller, run the following in a fresh virtual environment.

```bash
python -m pip install '.[robot,calibration]'
nova5-calibrate --config config.example.json doctor
```

Confirm that `official_sdk_found` and `dependencies.cv2` are both `true`. Redact the local configuration path before sharing the output.

For a full calibration and test environment, run these commands.

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install '.[camera,robot,test]'
```

`camera` installs `pyorbbecsdk2==2.1.3` (import `pyorbbecsdk`). Follow the [Orbbec USB permission instructions](https://github.com/orbbec/pyorbbecsdk/tree/v2-main). Select `robot` explicitly in uv to resolve the [pinned Dobot V4 SDK](https://github.com/Dobot-Arm/TCP-IP-Python-V4/tree/55ec1ec82201aaf2e6d54aa47b6272bbaa14c815). Verify controller and firmware compatibility before motion.

This package includes the [MulanPSL-2.0 license](LICENSE). The external Dobot SDK (MIT) and Orbbec Python SDK (Apache-2.0) install separately. The support distributions contain neither SDK. Retain upstream notices when redistributing dependencies.

## Tabletop grasp

Install the `robot` or `calibration` extra. Pass the same `handeye.grasp.GraspHeights` instance to `require_stage(..., heights=plan)` for planning and execution. Heights are TCP clearances in millimetres above the measured table at the target position.

The defaults are 200 mm for observation, 75 mm for pregrasp and 35 mm for grasp and placement. The 30 mm lift puts the TCP at 65 mm. After placement, a 2 mm margin above the observation height gives 202 mm of clearance. The plan checks the height order and stage travel limits when constructed.

## Motion feedback

Each controller reads optional `robot.stationarity` overrides from its installation JSON. Omitted fields use the defaults in [Stationarity](src/handeye/capture.py). For example, `{"min_duration_s": 1.2, "min_samples": 15, "linear_speed_limit_mm_s": 0.08}` requires longer observation and tighter linear speed checks. Changes take effect on the next connection.

Use at least 1 second and less than the 2-second stop deadline, and 10 to 2048 samples. All other limits must be positive and no higher than their defaults. With pose checks enabled, the smaller of each general and pose-specific gap or translation limit applies. Independent camera capture keeps its own timing.

For ordinary `move_flange` calls, the controller must be enabled and idle. The adapter waits up to three seconds for measured joint speeds below 0.5 deg/s per axis. From 0.25 seconds after dispatch, three consecutive checks must confirm the command ID, idle state, joint speeds and target pose. The motion deadline defaults to 100 seconds.

Explicit `move_flange(..., pose_stability=True)` calls from calibration tools additionally use the continuous windows below. The installation setting `robot.pose_stability` enables pose checks for those windows and stop confirmation. It defaults to false and grants no motion permission.

Pass the measured flange-to-TCP transform as `tcp_offset` to `DobotRobot`. Each window needs at least ten consecutive samples spanning at least one second. The controller must be enabled and idle with zero target speeds and gaps of at most 100 ms. Both the flange and the configured TCP must stay within 0.01 mm of their starting positions. Flange rotation must stay within 0.1 degrees.

For these continuous pose windows, each joint must stay within `joint_position_limit_deg` (default 0.17 degrees) of its starting angle. Joint and Tool0 linear speeds must be finite. The raw TCP angular limit is 0.1. The last sample must meet the joint speed limit. With continuous pose checks, Tool0 linear speed has no independent cutoff. The adapter checks the full history through the final submission guard. Arrival requires a new window at the commanded pose.

With pose checks enabled on an enabled arm, `CaptureStability.for_stop` compares every joint angle to its first value. A change greater than `stop_joint_position_limit_deg` (default 0.17 degrees) invalidates the window even if the joint returns. Measured speeds have no threshold in this check. Slow motion within the pose tolerances can go undetected. Validate stopping behavior on the installation before use.

Disabled arms and installations with pose checks off require every sample to meet the instantaneous limits. A mode change invalidates the window. Quiet feedback cannot establish whether the controller discarded a queued command. The adapter never retries a move.

## Calibrate

Create `config.json` once, then set the robot IP, camera serial/profile and measured TCP offset. Keep `robot.sdk_path` null to use the installed SDK. The 174 mm TCP template includes the measured 165 mm gripper assembly (with its black top plate) and the 9 mm white adapter plate. Verify the total from the robot flange. All data paths resolve relative to the configuration file. The CLI default is `./config.json`.

Run calibration as the deployment user. The CLI saves configuration and calibration JSON with owner-only access (`0600`). The deployment rejects group- or world-writable files. Check ownership and contents before restricting permissions on older files.

Use base-frame XYZ in millimetres. `motion.workspace_min_mm` and `motion.workspace_max_mm` bound the flange and, by default, the TCP. To set a different TCP box, provide both `motion.tcp_workspace_min_mm` and `motion.tcp_workspace_max_mm`. Check the mounted tool through its range of orientations. Changing either box invalidates the previous measurement report.

The example workspace `[220, -90, -90]` to `[630, 0, 620]` mm covers recorded endpoints of the demonstrated pick-and-return task with a provisional margin. Verify path clearance separately for each installation. Motion remains disabled in the template.

```bash
test -e config.json || install -m 600 config.example.json config.json
nova5-checkerboard --output boards/checkerboard.pdf
nova5-calibrate --config config.json doctor
```

Print at actual size, measure the squares, and set `square_size_mm` and `print_size_verified`. The template uses 9 x 6 inner corners and 25 mm squares. Fix the robot base and camera mount before collecting data.

Capture appends to an existing session. For a new calibration, choose a fresh `--session` directory for each stage and use that same directory for its capture and solve commands. Paths are relative to the configuration file. Press S to save and Q to quit.

1. For intrinsics, capture at least 10 distinct views. Vary distance, position and tilt so the angle between board normals spans at least 10°. The board may move.

   ```bash
   nova5-calibrate --config config.json capture-intrinsics
   nova5-calibrate --config config.json calibrate-intrinsics
   ```

1. For hand-eye calibration, fix the board on the work surface and keep the base and wrist mount fixed. Collect at least 8 image and flange pose pairs with the entire board visible. Vary the rotation axes and include a rotation of at least 15° relative to the first pose. The solver also checks rotation diversity. Exit drag/jog mode and remain stationary for at least one second before S. Capture checks image and feedback timing using host receipt timestamps.

   ```bash
   nova5-calibrate --config config.json capture-handeye
   nova5-calibrate --config config.json calibrate-handeye
   ```

1. Keep the board on the work plane and the arm stationary. Set a nonzero offset if the board face is above the target surface along the board normal.

   ```bash
   nova5-calibrate --config config.json capture-plane --surface-offset-mm 0
   ```

Outputs are `calibrations/intrinsics.json`, `handeye.json` and `plane.json`. Keep quality limits unchanged and resolve rejected data before proceeding. Recalibrate when the camera/profile, wrist mount or work plane changes. Coordinates use mm, degrees, User0/Tool0 and software TCP compensation.

`project` and `tcp-target` calculate targets offline. `robot-status` reads feedback. `click` previews targets. Execution requires `--execute`, M confirmation and all motion checks. The template keeps motion disabled and sets `motion.speed_mm_s` to 5. Ordinary click execution accepts integers from 1 to 20 mm/s. The tabletop grasp checks accept integer speeds from 1 to 50 mm/s. The application sets its motion timeout.

For the box task, set the measured workspace bounds and agree on a tolerance before measuring. Check at least three points across the grasp area that were excluded from the calibration fit. Keep the individual results. Use `record-validation` to enter their count, worst error including uncertainty, tolerance and a note identifying the measurements. Repeat after changes to the installation, calibration, TCP or workspace.

`record-validation` checks the supplied summary, writes `calibrations/validation.json` and updates the installation JSON. It does not enable motion. Record results before initializing the cooperating packages or restart them together afterwards. Ordinary click execution requires a matching report with both workspace bounds. For the Robonix Nova5 box skill, keep the measurements in the site acceptance record. Keep these files owned by the runtime user or root without group or other write access.

## Verify without hardware

Use a fresh Python 3.12 virtual environment and the uv CLI. Run these checks from the repository root without starting the deployment.

```bash
python -m pip install '.[test]'
nova5-calibrate --help
nova5-checkerboard --help
python -m pytest -q
uv build --out-dir dist
nova5-calibrate tcp-target --tcp-pose 100 200 300 180 0 0 --offset 0 0 174 0 0 0
```

Tests use fake devices. They cover geometry, calibration, file permissions, stationary capture, camera failures, robot state checks and bounded Modbus exchanges. Check both installed commands outside the checkout in a separate environment with only the wheel installed.

Build release artifacts in a clean checkout and an empty output directory. Verify that the source archive includes the example configuration and tests. The wheel should contain only the two Python packages and distribution metadata, including the license. Keep calibration files, local configuration, photos and generated reports outside the package directories. Record hashes of the actual release artifacts after validation.
