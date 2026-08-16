# AgiBot trajectory tools

This repository contains two related tools for Cartesian robot-hand paths:

| Part | Entry point | Purpose |
| --- | --- | --- |
| Path creator | `main.py` | Design, preview, check, save, and export a desired 3D trajectory. |
| Executed-path visualiser | `path_animation/animate_robot_path.py` | Animate the desired and actual hand positions recorded in a robot CSV log. |

The usual workflow is to design a path in the creator, adapt or run its exported output through the robot controller, record both desired and actual positions, and inspect that log with either visualisation option.

## Screenshots

### Path creator

![Trajectory Studio showing a designed path, the AgiBot model, curve controls, and motion graphs](docs/screenshots/path-creator.png)

Trajectory Studio provides the 3D design viewport, curve and timing controls, playback, safety warnings, and motion graphs in one window.

### Executed-path visualiser

![Executed-path visualiser comparing desired and actual robot-hand paths](docs/screenshots/executed-path-visualiser.png)

The standalone visualiser animates the logged desired and actual positions and displays the current Cartesian tracking error.

## Requirements

- Python 3.10 or newer
- A graphical desktop session for interactive windows
- macOS is the currently documented platform; the Python code is not intentionally macOS-specific

Run all commands from the repository root: the directory containing `main.py`.

Create one virtual environment that can be used by either part:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
```

Install only the dependencies for the part you want to use:

```bash
# Part 1: path creator
python3 -m pip install -r requirements.txt

# Part 2: executed-path visualiser
python3 -m pip install -r requirements-visualiser.txt
```

It is safe to install both requirement files into the same virtual environment.

## Part 1: path creator

### What it does

Trajectory Studio is a desktop editor for constructing sampled 3D Cartesian hand trajectories. It provides:

- Parametric curves and editable Bézier or spline control points
- Duration, sample-count, timing-profile, and hand-orientation settings
- A 3D preview beside the supplied AgiBot model and optional arm-reach envelopes
- Playback plus position, speed, acceleration, curvature, and log-error graphs
- Advisory speed, acceleration, Cartesian-workspace, reach, and robot-mesh warnings
- Project saving and CSV or Python export
- Desired-versus-actual log overlays for comparing a recorded execution in the same scene

All Cartesian positions and distances are treated as metres, time as seconds, speed as metres per second, and acceleration as metres per second squared. Robot paths, imported logs, workspace assets, and the model are expected to use the URDF `base_link` coordinate frame.

### Start the creator

```bash
source .venv/bin/activate
python3 main.py
```

### Create and preview a path

1. Open the **Design** tab and select a curve.
2. Edit its parameters or control points. For Bézier paths, optionally enable **viewport point widgets** and drag the control points in 3D.
3. Set the duration, number of samples, timing profile, and orientation mode.
4. Use **Safety** to set advisory speed, acceleration, and Cartesian workspace limits.
5. Use **Display** to show the static robot, warning regions, workspace box, control polygon, or an arm-reach envelope.
6. Open **Playback** and press **Play**, or use the timeline and step buttons to inspect individual samples.
7. Check the graphs, **Summary** tab, and warning panel before saving or exporting.

Changing the timing profile alters velocity and acceleration along the curve without changing its geometry.

Available curve types are cubic Bézier, multi-point spline, circle, ellipse, sine wave, spiral, helix, figure eight, Lissajous, and restricted custom X/Y/Z expressions of normalised time `t`.

Custom expressions may use `t`, `x0`, `y0`, `z0`, `pi`, basic arithmetic, and `sin`, `cos`, `tan`, `sqrt`, `abs`, `exp`, or `log`. Expressions are parsed and validated rather than passed to unrestricted `eval`.

### Playback shortcuts

| Key | Action |
| --- | --- |
| Space | Play or pause |
| Left / Right | Previous or next sample |
| R | Restart |
| Home / End | First or final sample |

Playback speed can be set from 0.25× to 4×, and playback can loop.

### Save and export

Use **File → Save Project** to preserve an editable, versioned `.trajectory.json` project. A project stores the curve parameters, control points, duration, sample count, timing, orientation, warning limits, workspace, and display options.

Use **File → Export** for runnable or tabular output:

| Export | Contents | Typical use |
| --- | --- | --- |
| Detailed CSV | Time, curve parameter, XYZ position, XYZ velocity, speed, XYZ acceleration, acceleration magnitude, and curvature | Analysis or conversion into another control format |
| Minimal CSV | `time_s,x,y,z` | Simple desired-position input |
| Standalone Python | Curve formulas, or exact samples for spline paths | Reproduce the designed trajectory without the GUI project |
| AgiBot Bézier script | One cubic Bézier command using relative or absolute coordinates | Adapt for the AgiBot controller repository |

The AgiBot export is enabled only for a four-point cubic Bézier curve. Relative coordinates based on the robot's current right-hand position are the default. Generated AgiBot scripts require the operator to type `FOLLOW CURVE` before sending a command; keep that confirmation in place and verify the imports and controller API against the exact controller repository used on the robot. For `RobomaestroFinal`, prefer the JSON workflow below.

### Use with the RobomaestroFinal arm controller

The path creator is designed to supply curves to [`RobomaestroFinal/arm_controller_fast`](https://github.com/Seb-project/RobomaestroFinal/tree/main/arm_controller_fast). The creator can run on a development computer; the controller instructions and hardware example run on the A2 X86 through the repository's normal Remote SSH workflow.

1. Design and preview the curve here. Coordinates must use the robot URDF's `base_link` frame in metres: +X forward, +Y robot-left, and +Z upward.
2. For direct controller compatibility, select **Linear**, **Ease in**, **Ease out**, or **Ease in-out** timing. The controller does not currently accept the creator's `smoothstep` or `quintic_smoothstep` JSON names.
3. Choose **File → Save Project** and save the resulting `.trajectory.json` file.
4. Copy that JSON into the controller checkout, normally under `arm_controller_fast/examples/`:

   ```bash
   cp path/to/my-path.trajectory.json \
     path/to/RobomaestroFinal/arm_controller_fast/examples/
   ```

5. Open [`arm_controller_fast/examples/follow_json_curve.py`](https://github.com/Seb-project/RobomaestroFinal/blob/main/arm_controller_fast/examples/follow_json_curve.py) and point it at the copied file:

   ```python
   CURVE_JSON = None
   CURVE_JSON_FILE = PROJECT_ROOT / "examples" / "my-path.trajectory.json"

   ARM_SIDE = "right"
   CURVE_SOURCE_SIDE = "right"
   ```

   `ARM_SIDE` selects the arm to command. `CURVE_SOURCE_SIDE` identifies the side for which the path was authored. For example, selecting the left arm with a right-authored curve reflects the path across the robot's XZ centre plane. Set `CURVE_SOURCE_SIDE = None` when the JSON already contains coordinates for the selected arm.

6. On the robot, follow the setup, action-selection, safety, and execution instructions in the [`arm_controller_fast` README](https://github.com/Seb-project/RobomaestroFinal/blob/main/arm_controller_fast/README.md). From that folder, the JSON example is started with:

   ```bash
   python3 examples/follow_json_curve.py
   ```

The controller reconstructs the curve, plans and validates the complete approach and outward joint trajectory before sending the first command, and may lengthen the requested duration to satisfy joint velocity, acceleration, and jerk limits. Review its printed plan and retain its typed confirmation step.

Use a built-in curve for this direct copy-over workflow. The controller's trust-gated **Custom Python** format is separate from the creator's restricted custom-expression editor and should not be treated as automatically interchangeable.

After execution, `arm_controller_fast` writes a timestamped CSV under its `logs/` directory. Copy that log back to this repository and either import it into Trajectory Studio or open it with the executed-path visualiser described in [Part 2](#part-2-executed-path-visualiser).

### Overlay an execution log in the creator

Choose **File → Import Robot Log** and select a CSV in the format described under [Part 2](#part-2-executed-path-visualiser). The editor adds:

- Desired and actual 3D paths
- Moving desired and actual points with an error connector
- Current, mean, RMSE, and maximum Cartesian error
- An error-over-time graph

The design timeline is mapped from 0–100% onto the complete timestamp range in the imported log. This lets the editor show the entire recording even when its timestamps or duration differ from the open design.

## Part 2: executed-path visualiser

### What it does

The standalone Matplotlib visualiser focuses only on a recorded execution. It animates the desired and actual 3D paths, marks their current positions, draws the current error vector, and reports elapsed time and Euclidean position error.

Use this part when you want a simple log-only view or need to save the comparison as a GIF or MP4. Use **File → Import Robot Log** in the path creator instead when you want the log overlaid with its robot model, reach envelopes, and metric plots.

### Start the visualiser

Pass the log path as the first argument:

```bash
source .venv/bin/activate
python3 path_animation/animate_robot_path.py path/to/robot_log.csv
```

Running it without a path opens the bundled default sample log:

```bash
python3 path_animation/animate_robot_path.py
```

Relative CSV paths are checked first from the current directory and then from `path_animation/`, so bundled sample filenames work from the repository root.

### CSV log format

The following position columns are required:

| Column | Meaning |
| --- | --- |
| `desired_x`, `desired_y`, `desired_z` | Desired Cartesian hand position in metres |
| `actual_x`, `actual_y`, `actual_z` | Measured Cartesian hand position in metres |

Include `time_s` in seconds when possible. If it is absent, `planned_time_s` is used; if both are absent, the visualiser assumes 30 samples per second. Missing or non-increasing timestamps are repaired using the median positive timestep. Rows with an invalid required position are ignored, and unrelated logger columns are allowed.

The creator's own CSV exports contain a planned path only and therefore are not, by themselves, execution logs. The visualiser expects the robot-side logger output containing both `desired_*` and `actual_*` coordinates.

### Playback and output options

Show all available options:

```bash
python3 path_animation/animate_robot_path.py --help
```

Common examples:

```bash
# Play twice as fast
python3 path_animation/animate_robot_path.py robot_log.csv --speed 2

# Show every fifth row for a large log
python3 path_animation/animate_robot_path.py robot_log.csv --frame-step 5

# Show only the most recent 100 samples
python3 path_animation/animate_robot_path.py robot_log.csv --trail-length 100

# Save instead of opening a window
python3 path_animation/animate_robot_path.py robot_log.csv --save robot_path.gif
python3 path_animation/animate_robot_path.py robot_log.csv --save robot_path.mp4
```

GIF export uses Pillow, which is included in `requirements-visualiser.txt`. MP4 export also requires `ffmpeg` to be installed and available on the command line. On macOS, it can optionally be installed with `brew install ffmpeg`.

The constants at the top of `path_animation/animate_robot_path.py` still define defaults for repeat use. Command-line values override them, so editing the script is no longer necessary for normal runs.

## Safety limitations

All warnings are advisory and test sampled target points against approximate visual surfaces or numeric limits. The tools do not model swept volume, the moving arm, self-collision, environmental collision, joint limits, singularities, controller behaviour, or inverse-kinematics feasibility. A path without a warning can still be unreachable or unsafe.

Clear the physical workspace, use the robot's normal safety procedure, review generated code, and begin testing at an appropriately reduced speed.

## Repository layout

```text
main.py                 Path creator entry point
config.py               Shared creator defaults
curves/                 Curve definitions and expression validation
simulation/             Sampling, timing, playback, metrics, and warnings
ui/                     Qt window, controls, graphs, and PyVista viewport
widgets/                Reusable curve-editing widgets
robot/                  Robot model, log import, workspace, and exporters
path_animation/         Standalone executed-path visualiser and sample logs
urdf/                    AgiBot URDF files
meshes/                  Robot visual meshes
workspace_exports/      Arm-reach envelope meshes and metadata
tests/                   Non-interactive tests
```

## Tests

Install the development dependencies, then run the test suite and syntax check:

```bash
python3 -m pip install -r requirements-dev.txt
python3 -m pytest
python3 -m compileall -q main.py config.py curves simulation robot ui widgets path_animation tests
```

The automated tests do not open a Qt or Matplotlib window.

## Troubleshooting

- Run commands from the repository root and confirm `which python3` points inside `.venv`.
- If a Qt plugin error mentions mixed bindings, remove other Qt bindings from the environment and reinstall `PySide6`, `pyvista`, and `pyvistaqt` together.
- On macOS, use `pyvistaqt` 0.11.4 or newer. Earlier releases can hang with some PySide6, Qt, and VTK combinations.
- If the creator viewport is blank, update macOS and the Python packages, then disable viewport point widgets. Numeric editing still works.
- Interactive windows require a graphical desktop session. Tests and compilation checks can run in a remote or headless shell.
- MP4 export requires the external `ffmpeg` executable; GIF export does not.
