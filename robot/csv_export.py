"""CSV export helpers for sampled Cartesian trajectories.

This module deliberately has no Qt dependencies.  The user interface is
responsible for choosing a filename; :func:`export_csv` only validates and
writes the trajectory data.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Tuple, Union

import numpy as np


Pathish = Union[str, PathLike]

DETAILED_CSV_COLUMNS: Tuple[str, ...] = (
    "index",
    "time_s",
    "t",
    "x",
    "y",
    "z",
    "vx",
    "vy",
    "vz",
    "speed",
    "ax",
    "ay",
    "az",
    "acceleration",
    "curvature",
)
MINIMAL_CSV_COLUMNS: Tuple[str, ...] = ("time_s", "x", "y", "z")

# Short aliases are useful to callers and preserve the names used in the UI
# specification.
CSV_COLUMNS = DETAILED_CSV_COLUMNS
MINIMAL_COLUMNS = MINIMAL_CSV_COLUMNS


class TrajectoryExportError(ValueError):
    """Raised when an object cannot be represented as trajectory samples."""


@dataclass(frozen=True)
class TrajectoryArrays:
    """Validated arrays used by the file exporters.

    The public dataclass is also a small adapter for callers that have samples
    but do not need the full simulation model.
    """

    time_s: np.ndarray
    t: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray
    speed: np.ndarray
    acceleration_magnitude: np.ndarray
    curvature: np.ndarray

    @property
    def sample_count(self) -> int:
        """Number of samples in the trajectory."""

        return int(self.position.shape[0])


def _value_from(source: Any, names: Sequence[str]) -> Any:
    if isinstance(source, Mapping):
        for name in names:
            if name in source:
                return source[name]
        return None

    for name in names:
        if hasattr(source, name):
            return getattr(source, name)
    return None


def _as_vector(value: Any, name: str, sample_count: int) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.ndim != 1 or array.shape[0] != sample_count:
        raise TrajectoryExportError(
            "%s must have shape (%d,), got %s"
            % (name, sample_count, tuple(array.shape))
        )
    if not np.all(np.isfinite(array)):
        raise TrajectoryExportError("%s contains NaN or infinite values" % name)
    return array


def _as_xyz(value: Any, name: str, sample_count: int) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.shape != (sample_count, 3):
        raise TrajectoryExportError(
            "%s must have shape (%d, 3), got %s"
            % (name, sample_count, tuple(array.shape))
        )
    if not np.all(np.isfinite(array)):
        raise TrajectoryExportError("%s contains NaN or infinite values" % name)
    return array


def _differentiate(values: np.ndarray, time_s: np.ndarray) -> np.ndarray:
    if values.shape[0] == 1:
        return np.zeros_like(values, dtype=float)
    edge_order = 2 if values.shape[0] >= 3 else 1
    return np.asarray(
        np.gradient(values, time_s, axis=0, edge_order=edge_order), dtype=float
    )


def _derived_curvature(velocity: np.ndarray, acceleration: np.ndarray) -> np.ndarray:
    numerator = np.linalg.norm(np.cross(velocity, acceleration), axis=1)
    speed = np.linalg.norm(velocity, axis=1)
    denominator = speed**3
    curvature = np.zeros_like(speed)
    np.divide(numerator, denominator, out=curvature, where=denominator > 1e-15)
    curvature[~np.isfinite(curvature)] = 0.0
    return curvature


def trajectory_arrays(trajectory: Any) -> TrajectoryArrays:
    """Coerce a trajectory model or mapping into validated NumPy arrays.

    The native simulation field names are supported along with common plural
    aliases.  Velocity, acceleration and derived magnitudes are calculated
    when the source only supplies time and position samples.
    """

    position_value = _value_from(
        trajectory, ("position", "positions", "points", "xyz")
    )
    if position_value is None:
        raise TrajectoryExportError(
            "trajectory is missing an (N, 3) position/positions array"
        )

    position = np.asarray(position_value, dtype=float)
    if position.ndim != 2 or position.shape[1:] != (3,):
        raise TrajectoryExportError(
            "position must have shape (N, 3), got %s" % (tuple(position.shape),)
        )
    sample_count = int(position.shape[0])
    if sample_count == 0:
        raise TrajectoryExportError("trajectory contains no samples")
    if not np.all(np.isfinite(position)):
        raise TrajectoryExportError("position contains NaN or infinite values")

    time_value = _value_from(trajectory, ("time_s", "time", "times"))
    if time_value is None:
        duration_value = _value_from(trajectory, ("duration_s", "duration"))
        if duration_value is None:
            time_s = np.arange(sample_count, dtype=float)
        else:
            duration = float(duration_value)
            if not np.isfinite(duration) or duration < 0.0:
                raise TrajectoryExportError("duration must be a finite non-negative value")
            time_s = np.linspace(0.0, duration, sample_count, dtype=float)
    else:
        time_s = _as_vector(time_value, "time_s", sample_count)

    if sample_count > 1 and np.any(np.diff(time_s) <= 0.0):
        raise TrajectoryExportError("time_s must be strictly increasing")

    t_value = _value_from(
        trajectory, ("t", "normalized_time", "progress", "parameter")
    )
    if t_value is None:
        elapsed = time_s - time_s[0]
        span = float(elapsed[-1]) if sample_count > 1 else 0.0
        t = elapsed / span if span > 0.0 else np.zeros(sample_count, dtype=float)
    else:
        t = _as_vector(t_value, "t", sample_count)

    velocity_value = _value_from(trajectory, ("velocity", "velocities"))
    if velocity_value is None:
        velocity = _differentiate(position, time_s)
    else:
        velocity = _as_xyz(velocity_value, "velocity", sample_count)

    acceleration_value = _value_from(
        trajectory, ("acceleration", "accelerations")
    )
    # A one-dimensional ``acceleration`` member is conventionally the
    # magnitude.  Only accept it as the vector when it is genuinely (N, 3).
    if acceleration_value is None or np.asarray(acceleration_value).ndim == 1:
        acceleration = _differentiate(velocity, time_s)
    else:
        acceleration = _as_xyz(
            acceleration_value, "acceleration", sample_count
        )

    speed_value = _value_from(trajectory, ("speed", "speeds"))
    speed = (
        np.linalg.norm(velocity, axis=1)
        if speed_value is None
        else _as_vector(speed_value, "speed", sample_count)
    )

    acceleration_magnitude_value = _value_from(
        trajectory,
        (
            "acceleration_magnitude",
            "acceleration_magnitudes",
            "acceleration_norm",
            "acceleration_mag",
        ),
    )
    if acceleration_magnitude_value is None and acceleration_value is not None:
        candidate = np.asarray(acceleration_value)
        if candidate.ndim == 1:
            acceleration_magnitude_value = acceleration_value
    acceleration_magnitude = (
        np.linalg.norm(acceleration, axis=1)
        if acceleration_magnitude_value is None
        else _as_vector(
            acceleration_magnitude_value, "acceleration_magnitude", sample_count
        )
    )

    curvature_value = _value_from(trajectory, ("curvature", "curvatures"))
    curvature = (
        _derived_curvature(velocity, acceleration)
        if curvature_value is None
        else _as_vector(curvature_value, "curvature", sample_count)
    )

    # Validate calculated arrays too.  This catches overflow or a malformed
    # time axis before unsafe data is written to disk.
    for name, array in (
        ("velocity", velocity),
        ("acceleration", acceleration),
        ("speed", speed),
        ("acceleration_magnitude", acceleration_magnitude),
        ("curvature", curvature),
    ):
        if not np.all(np.isfinite(array)):
            raise TrajectoryExportError("%s contains NaN or infinite values" % name)

    return TrajectoryArrays(
        time_s=np.asarray(time_s, dtype=float),
        t=np.asarray(t, dtype=float),
        position=np.asarray(position, dtype=float),
        velocity=np.asarray(velocity, dtype=float),
        acceleration=np.asarray(acceleration, dtype=float),
        speed=np.asarray(speed, dtype=float),
        acceleration_magnitude=np.asarray(acceleration_magnitude, dtype=float),
        curvature=np.asarray(curvature, dtype=float),
    )


def _is_pathish(value: Any) -> bool:
    return isinstance(value, (str, PathLike))


def _normalise_export_arguments(
    trajectory: Any, path: Pathish
) -> Tuple[Any, Path]:
    # Supporting both orders is inexpensive and makes this utility pleasant in
    # scripts: export_csv(data, path) and export_csv(path, data) both work.
    if _is_pathish(trajectory) and not _is_pathish(path):
        trajectory, path = path, trajectory
    if not _is_pathish(path):
        raise TypeError("path must be a string or path-like object")
    return trajectory, Path(path).expanduser()


def _format_number(value: float, precision: int) -> str:
    return format(float(value), ".%dg" % precision)


def export_csv(
    trajectory: Any,
    path: Pathish,
    detailed: bool = True,
    *,
    minimal: Optional[bool] = None,
    precision: int = 15,
) -> Path:
    """Write trajectory samples to ``path`` and return the resulting path.

    Args:
        trajectory: A simulation trajectory, mapping, or compatible object.
        path: Destination filename.  For convenience, the first two arguments
            may also be supplied in the opposite order.
        detailed: Write all kinematic columns when true.  False writes only
            ``time_s,x,y,z``.
        minimal: Optional inverse spelling of ``detailed``.
        precision: Significant digits used for floating-point values.
    """

    if minimal is not None:
        detailed = not bool(minimal)
    if not isinstance(precision, int) or precision < 1 or precision > 17:
        raise ValueError("precision must be an integer between 1 and 17")

    trajectory, destination = _normalise_export_arguments(trajectory, path)
    arrays = trajectory_arrays(trajectory)
    columns = DETAILED_CSV_COLUMNS if detailed else MINIMAL_CSV_COLUMNS

    try:
        with destination.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(columns)
            for index in range(arrays.sample_count):
                p = arrays.position[index]
                if detailed:
                    v = arrays.velocity[index]
                    a = arrays.acceleration[index]
                    row = (
                        index,
                        arrays.time_s[index],
                        arrays.t[index],
                        p[0],
                        p[1],
                        p[2],
                        v[0],
                        v[1],
                        v[2],
                        arrays.speed[index],
                        a[0],
                        a[1],
                        a[2],
                        arrays.acceleration_magnitude[index],
                        arrays.curvature[index],
                    )
                    writer.writerow(
                        [row[0]]
                        + [_format_number(value, precision) for value in row[1:]]
                    )
                else:
                    writer.writerow(
                        [_format_number(value, precision) for value in (
                            arrays.time_s[index], p[0], p[1], p[2]
                        )]
                    )
    except OSError as exc:
        raise OSError("Could not write trajectory CSV %s: %s" % (destination, exc)) from exc

    return destination


def export_trajectory_csv(
    trajectory: Any,
    path: Pathish,
    detailed: bool = True,
    **kwargs: Any,
) -> Path:
    """Compatibility wrapper around :func:`export_csv`."""

    return export_csv(trajectory, path, detailed=detailed, **kwargs)


write_csv = export_csv


__all__ = [
    "CSV_COLUMNS",
    "DETAILED_CSV_COLUMNS",
    "MINIMAL_COLUMNS",
    "MINIMAL_CSV_COLUMNS",
    "TrajectoryArrays",
    "TrajectoryExportError",
    "export_csv",
    "export_trajectory_csv",
    "trajectory_arrays",
    "write_csv",
]
