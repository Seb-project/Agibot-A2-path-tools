"""Application-wide defaults for Trajectory Studio."""

from __future__ import annotations

from pathlib import Path

APP_NAME = "AgiBot Trajectory Studio"
PROJECT_VERSION = 1
PROJECT_SUFFIX = ".trajectory.json"

DEFAULT_START = (0.45, -0.15, 0.95)
DEFAULT_DURATION_S = 5.0
DEFAULT_SAMPLE_COUNT = 301
DEFAULT_ORIENTATION_MODE = "palm_down_at_end"
ORIENTATION_MODES = ("free", "maintain", "palm_down", "palm_down_at_end")
PLAYBACK_FPS = 60

DEFAULT_MAX_SPEED_M_S = 0.25
DEFAULT_MAX_ACCELERATION_M_S2 = 1.0
# Broad axis-aligned fallback enclosing all four exported arm workspace meshes.
# The reach-envelope checks remain the more precise source of workspace warnings.
DEFAULT_WORKSPACE = {
    "x_min": -0.552892,
    "x_max": 0.502495,
    "y_min": -0.712013,
    "y_max": 0.712182,
    "z_min": -0.172163,
    "z_max": 0.852865,
}

PROJECT_FILTER = "Trajectory Studio project (*.trajectory.json *.json)"
CSV_FILTER = "CSV files (*.csv)"
PYTHON_FILTER = "Python files (*.py)"

SETTINGS_ORGANIZATION = "TrajectoryStudio"
SETTINGS_APPLICATION = "TrajectoryStudio"


def ensure_suffix(path: str | Path, suffix: str) -> Path:
    """Return *path* with *suffix* appended if it is not already present."""

    result = Path(path)
    if not str(result).lower().endswith(suffix.lower()):
        result = Path(f"{result}{suffix}")
    return result
