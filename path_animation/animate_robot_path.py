"""Animate desired and actual 3D robot-hand paths from a CSV log.

Run ``python path_animation/animate_robot_path.py --help`` for command-line
usage. The constants below remain useful as defaults for regular users.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np
import pandas as pd

# ============================================================================
# USER SETTINGS
# ============================================================================

CSV_FILENAME = "20260805_184739_935478_right_arm_path.csv"

# Animation playback settings
PLAYBACK_SPEED = 1.0       # 1.0 = real time, 2.0 = twice as fast
FRAME_STEP = 1             # Show every row. Increase to 2, 3, etc. for large logs.
MIN_FRAME_INTERVAL_MS = 10 # Prevent extremely small animation intervals

# Display settings
SHOW_FULL_DESIRED_PATH = True
SHOW_TRAILING_PATH_ONLY = False
TRAIL_LENGTH = 100         # Used only when SHOW_TRAILING_PATH_ONLY = True
SHOW_ERROR_CONNECTOR = True
SHOW_ERROR_TEXT = True

# Optional export. Leave as None to show the interactive plot.
# Examples:
# SAVE_ANIMATION = "robot_path.gif"
# SAVE_ANIMATION = "robot_path.mp4"
SAVE_ANIMATION = None

# Export quality
GIF_FPS = 30
MP4_FPS = 30
MP4_DPI = 150

# ============================================================================
# SCRIPT CONSTANTS
# ============================================================================

REQUIRED_COLUMNS = [
    "desired_x", "desired_y", "desired_z",
    "actual_x", "actual_y", "actual_z",
]
SCRIPT_DIRECTORY = Path(__file__).resolve().parent


def positive_float(value: str) -> float:
    """Parse a positive command-line floating-point value."""

    number = float(value)
    if not np.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("value must be a positive number")
    return number


def positive_int(value: str) -> int:
    """Parse a positive command-line integer value."""

    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("value must be a positive integer") from exc
    if number <= 0:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return number


def parse_arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Return validated command-line options."""

    parser = argparse.ArgumentParser(
        description="Animate desired versus actual Cartesian positions from a robot CSV log."
    )
    parser.add_argument(
        "csv",
        nargs="?",
        default=CSV_FILENAME,
        help=(
            "CSV log to visualise. Relative paths are checked from the current "
            "directory and then from path_animation/."
        ),
    )
    parser.add_argument(
        "--speed",
        type=positive_float,
        default=PLAYBACK_SPEED,
        metavar="MULTIPLIER",
        help=f"playback-speed multiplier (default: {PLAYBACK_SPEED:g})",
    )
    parser.add_argument(
        "--frame-step",
        type=positive_int,
        default=FRAME_STEP,
        metavar="ROWS",
        help=f"show every Nth log row (default: {FRAME_STEP})",
    )
    parser.add_argument(
        "--trail-length",
        type=positive_int,
        default=TRAIL_LENGTH if SHOW_TRAILING_PATH_ONLY else None,
        metavar="ROWS",
        help="show only the latest N rows instead of the full travelled path",
    )
    parser.add_argument(
        "--save",
        default=SAVE_ANIMATION,
        metavar="OUTPUT",
        help="save a .gif or .mp4 instead of opening an interactive window",
    )
    parser.add_argument(
        "--hide-full-desired",
        action="store_true",
        help="do not draw the faint full desired path",
    )
    parser.add_argument(
        "--hide-error-connector",
        action="store_true",
        help="hide the line between the current desired and actual positions",
    )
    parser.add_argument(
        "--hide-error-text",
        action="store_true",
        help="hide the time, error, and frame text",
    )
    return parser.parse_args(argv)


def resolve_csv_path(filename: str | Path) -> Path:
    """Resolve a CSV path from the working directory or script directory."""

    path = Path(filename).expanduser()
    if path.is_absolute() or path.exists():
        return path
    script_relative_path = SCRIPT_DIRECTORY / path
    if script_relative_path.exists():
        return script_relative_path
    return path


def set_axes_equal(ax, x, y, z, padding_fraction=0.08):
    """Set equal physical scale on all three axes."""
    x_min, x_max = np.nanmin(x), np.nanmax(x)
    y_min, y_max = np.nanmin(y), np.nanmax(y)
    z_min, z_max = np.nanmin(z), np.nanmax(z)

    x_mid = (x_min + x_max) / 2
    y_mid = (y_min + y_max) / 2
    z_mid = (z_min + z_max) / 2

    radius = max(x_max - x_min, y_max - y_min, z_max - z_min) / 2

    # Avoid a zero-sized plot for stationary or nearly stationary data.
    if not np.isfinite(radius) or radius == 0:
        radius = 0.05

    radius *= 1 + padding_fraction

    ax.set_xlim(x_mid - radius, x_mid + radius)
    ax.set_ylim(y_mid - radius, y_mid + radius)
    ax.set_zlim(z_mid - radius, z_mid + radius)

    try:
        ax.set_box_aspect((1, 1, 1))
    except AttributeError:
        pass


def load_log(csv_path: Path) -> tuple[pd.DataFrame, np.ndarray, float]:
    """Load the CSV and validate the position columns."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Could not find CSV file:\n{csv_path.resolve()}\n\n"
            "Pass the CSV path as the first command-line argument, or place "
            "the file beside this script."
        )

    data = pd.read_csv(csv_path)

    missing = [column for column in REQUIRED_COLUMNS if column not in data.columns]
    if missing:
        raise ValueError(
            "The CSV is missing required columns:\n  - "
            + "\n  - ".join(missing)
        )

    # Convert required values to numbers and discard unusable rows.
    for column in REQUIRED_COLUMNS:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    data = data.dropna(subset=REQUIRED_COLUMNS).reset_index(drop=True)

    if data.empty:
        raise ValueError("No valid desired/actual position rows were found.")

    # Prefer measured time, then planned time, otherwise derive time from rows.
    if "time_s" in data.columns:
        time_values = pd.to_numeric(data["time_s"], errors="coerce").to_numpy()
    elif "planned_time_s" in data.columns:
        time_values = pd.to_numeric(
            data["planned_time_s"], errors="coerce"
        ).to_numpy()
    else:
        time_values = np.arange(len(data), dtype=float) / 30.0

    # Repair missing/non-monotonic timestamps using the median positive timestep.
    positive_steps = np.diff(time_values)
    positive_steps = positive_steps[
        np.isfinite(positive_steps) & (positive_steps > 0)
    ]
    default_dt = float(np.median(positive_steps)) if positive_steps.size else 1 / 30

    repaired_time = np.zeros(len(data), dtype=float)
    if len(data):
        repaired_time[0] = (
            float(time_values[0]) if np.isfinite(time_values[0]) else 0.0
        )

    for i in range(1, len(data)):
        candidate = time_values[i]
        if np.isfinite(candidate) and candidate > repaired_time[i - 1]:
            repaired_time[i] = candidate
        else:
            repaired_time[i] = repaired_time[i - 1] + default_dt

    # Start the animation clock at zero.
    repaired_time -= repaired_time[0]

    return data, repaired_time, default_dt


def main(argv: Sequence[str] | None = None) -> int:
    """Load the selected log and display or save its path animation."""

    options = parse_arguments(argv)
    csv_path = resolve_csv_path(options.csv)
    data, times, default_dt = load_log(csv_path)

    desired = data[["desired_x", "desired_y", "desired_z"]].to_numpy(dtype=float)
    actual = data[["actual_x", "actual_y", "actual_z"]].to_numpy(dtype=float)
    errors = np.linalg.norm(actual - desired, axis=1)

    frame_step = int(options.frame_step)
    frame_indices = np.arange(0, len(data), frame_step)
    if frame_indices[-1] != len(data) - 1:
        frame_indices = np.append(frame_indices, len(data) - 1)

    all_positions = np.vstack((desired, actual))

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")
    fig.canvas.manager.set_window_title("Desired vs actual robot-hand path")

    ax.set_title(f"Robot-hand path tracking\n{csv_path.name}")
    ax.set_xlabel("X position")
    ax.set_ylabel("Y position")
    ax.set_zlabel("Z position")
    ax.grid(True)

    set_axes_equal(
        ax,
        all_positions[:, 0],
        all_positions[:, 1],
        all_positions[:, 2],
    )

    if SHOW_FULL_DESIRED_PATH and not options.hide_full_desired:
        ax.plot(
            desired[:, 0],
            desired[:, 1],
            desired[:, 2],
            linestyle="--",
            linewidth=1.2,
            alpha=0.35,
            label="Full desired path",
        )

    desired_line, = ax.plot(
        [], [], [],
        linewidth=2.5,
        label="Desired path",
    )
    actual_line, = ax.plot(
        [], [], [],
        linewidth=2.5,
        label="Actual path",
    )

    desired_point, = ax.plot(
        [], [], [],
        marker="o",
        markersize=8,
        linestyle="None",
        label="Desired position",
    )
    actual_point, = ax.plot(
        [], [], [],
        marker="o",
        markersize=8,
        linestyle="None",
        label="Actual position",
    )

    error_connector, = ax.plot(
        [], [], [],
        linestyle=":",
        linewidth=2,
        label="Current error",
    )

    info_text = ax.text2D(
        0.02,
        0.96,
        "",
        transform=ax.transAxes,
        va="top",
        family="monospace",
        bbox={"boxstyle": "round", "alpha": 0.8},
    )

    ax.legend(loc="upper right")

    def initialise():
        desired_line.set_data([], [])
        desired_line.set_3d_properties([])
        actual_line.set_data([], [])
        actual_line.set_3d_properties([])
        desired_point.set_data([], [])
        desired_point.set_3d_properties([])
        actual_point.set_data([], [])
        actual_point.set_3d_properties([])
        error_connector.set_data([], [])
        error_connector.set_3d_properties([])
        info_text.set_text("")
        return (
            desired_line,
            actual_line,
            desired_point,
            actual_point,
            error_connector,
            info_text,
        )

    def update(frame_number):
        i = int(frame_indices[frame_number])

        if options.trail_length is not None:
            start = max(0, i - int(options.trail_length) + 1)
        else:
            start = 0

        desired_segment = desired[start:i + 1]
        actual_segment = actual[start:i + 1]

        desired_line.set_data(
            desired_segment[:, 0],
            desired_segment[:, 1],
        )
        desired_line.set_3d_properties(desired_segment[:, 2])

        actual_line.set_data(
            actual_segment[:, 0],
            actual_segment[:, 1],
        )
        actual_line.set_3d_properties(actual_segment[:, 2])

        desired_point.set_data([desired[i, 0]], [desired[i, 1]])
        desired_point.set_3d_properties([desired[i, 2]])

        actual_point.set_data([actual[i, 0]], [actual[i, 1]])
        actual_point.set_3d_properties([actual[i, 2]])

        if SHOW_ERROR_CONNECTOR and not options.hide_error_connector:
            error_connector.set_data(
                [desired[i, 0], actual[i, 0]],
                [desired[i, 1], actual[i, 1]],
            )
            error_connector.set_3d_properties(
                [desired[i, 2], actual[i, 2]]
            )
        else:
            error_connector.set_data([], [])
            error_connector.set_3d_properties([])

        if SHOW_ERROR_TEXT and not options.hide_error_text:
            info_text.set_text(
                f"Time:  {times[i]:8.3f} s\n"
                f"Error: {errors[i]:8.5f}\n"
                f"Frame: {i + 1:4d}/{len(data)}"
            )

        return (
            desired_line,
            actual_line,
            desired_point,
            actual_point,
            error_connector,
            info_text,
        )

    # Use the median log timestep for natural-looking playback.
    interval_ms = max(
        MIN_FRAME_INTERVAL_MS,
        1000 * default_dt * frame_step / float(options.speed),
    )

    animation = FuncAnimation(
        fig,
        update,
        frames=len(frame_indices),
        init_func=initialise,
        interval=interval_ms,
        blit=False,  # 3D Matplotlib animations are more reliable without blitting.
        repeat=True,
    )

    plt.tight_layout()

    if options.save:
        output_path = Path(options.save).expanduser()

        if output_path.suffix.lower() == ".gif":
            animation.save(output_path, writer="pillow", fps=GIF_FPS)
        elif output_path.suffix.lower() == ".mp4":
            animation.save(output_path, writer="ffmpeg", fps=MP4_FPS, dpi=MP4_DPI)
        else:
            raise ValueError(
                "--save output must end in .gif or .mp4."
            )

        print(f"Saved animation to: {output_path.resolve()}")
    else:
        plt.show()
    return 0


if __name__ == "__main__":
    try:
        exit_code = main()
    except (FileNotFoundError, OSError, ValueError, pd.errors.ParserError) as exc:
        print(f"\nError: {exc}\n", file=sys.stderr)
        exit_code = 1
    raise SystemExit(exit_code)
