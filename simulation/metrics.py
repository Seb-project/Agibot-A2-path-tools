"""Numerical trajectory metrics.

The functions in this module deliberately know nothing about curves or Qt.  They
operate on sampled arrays and use *real timestamps* when differentiating.  This
makes them useful for both generated trajectories and imported robot logs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray


FloatArray = NDArray[np.float64]


def _finite_array(values: ArrayLike) -> FloatArray:
    """Return a float array with isolated non-finite samples interpolated.

    Interactive editors can briefly produce incomplete values while a field is
    being edited.  Propagating one NaN through two numerical derivatives makes
    every downstream plot far less useful, so invalid samples are filled from
    their nearest finite neighbours.  Entirely invalid channels become zero.
    """

    array = np.asarray(values, dtype=float)
    if array.size == 0 or np.all(np.isfinite(array)):
        return array.copy()

    original_shape = array.shape
    if array.ndim == 0:
        return np.asarray(0.0 if not np.isfinite(array) else array, dtype=float)

    flattened = array.reshape(array.shape[0], -1).copy()
    sample_index = np.arange(array.shape[0], dtype=float)
    for column in range(flattened.shape[1]):
        channel = flattened[:, column]
        valid = np.isfinite(channel)
        if valid.any():
            channel[~valid] = np.interp(
                sample_index[~valid], sample_index[valid], channel[valid]
            )
        else:
            channel.fill(0.0)
    return flattened.reshape(original_shape)


def _points(values: ArrayLike, name: str = "position") -> FloatArray:
    points = _finite_array(values)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"{name} must have shape (N, 3), got {points.shape}")
    return points


def _stable_vector_norm(values: FloatArray, name: str) -> FloatArray:
    """Return row-wise Euclidean norms without overflowing intermediate squares."""

    if values.ndim != 2:
        raise ValueError(f"{name} must contain a sample axis")
    if len(values) == 0:
        return np.empty(0, dtype=float)
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must contain only finite values")

    scale = np.max(np.abs(values), axis=1)
    result = np.zeros(len(values), dtype=float)
    nonzero = scale > 0.0
    with np.errstate(over="ignore", invalid="ignore"):
        normalised = values[nonzero] / scale[nonzero, None]
        result[nonzero] = scale[nonzero] * np.sqrt(
            np.sum(np.square(normalised), axis=1)
        )
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} magnitude exceeds floating-point range")
    return result


def _timestamps(time_s: ArrayLike | float, sample_count: int) -> FloatArray:
    """Normalise scalar spacing or timestamp input to an ``(N,)`` array."""

    if np.isscalar(time_s):
        spacing = float(time_s)
        if not np.isfinite(spacing) or spacing <= 0.0:
            raise ValueError("time spacing must be a finite value greater than zero")
        return np.arange(sample_count, dtype=float) * spacing

    time = np.asarray(time_s, dtype=float).reshape(-1)
    if len(time) != sample_count:
        raise ValueError(
            f"time_s must contain {sample_count} samples, got {len(time)}"
        )
    if sample_count == 0:
        return time.copy()
    if not np.all(np.isfinite(time)):
        time = _finite_array(time)
    return time


def numerical_derivative(values: ArrayLike, time_s: ArrayLike | float) -> FloatArray:
    """Differentiate sampled values with respect to real time.

    ``numpy.gradient`` with a second-order edge rule is used where possible.
    Duplicate timestamps are first collapsed by averaging their samples; this
    avoids divisions by zero while retaining a useful derivative for imperfect
    imported logs.  Results are interpolated back onto the original timestamps.
    One-sample or constant-time input has a zero derivative.
    """

    samples = _finite_array(values)
    if samples.ndim == 0:
        raise ValueError("values must contain a sample axis")

    count = samples.shape[0]
    time = _timestamps(time_s, count)
    if count < 2:
        return np.zeros_like(samples, dtype=float)

    flat = samples.reshape(count, -1)
    unique_time, inverse, counts = np.unique(
        time, return_inverse=True, return_counts=True
    )
    if len(unique_time) < 2:
        return np.zeros_like(samples, dtype=float)

    # Average samples sharing a timestamp.  np.add.at also handles timestamps
    # that arrive slightly out of order in a log.
    unique_values = np.zeros((len(unique_time), flat.shape[1]), dtype=float)
    np.add.at(unique_values, inverse, flat)
    unique_values /= counts[:, None]

    edge_order = 2 if len(unique_time) >= 3 else 1
    derivative_unique = np.gradient(
        unique_values, unique_time, axis=0, edge_order=edge_order
    )
    derivative_unique = np.nan_to_num(
        derivative_unique, nan=0.0, posinf=0.0, neginf=0.0
    )

    derivative = np.empty_like(flat, dtype=float)
    for column in range(flat.shape[1]):
        derivative[:, column] = np.interp(
            time, unique_time, derivative_unique[:, column]
        )
    return derivative.reshape(samples.shape)


def calculate_velocity(position: ArrayLike, time_s: ArrayLike | float) -> FloatArray:
    """Return Cartesian velocity in units per second."""

    return numerical_derivative(_points(position), time_s)


def calculate_acceleration(
    velocity: ArrayLike, time_s: ArrayLike | float
) -> FloatArray:
    """Return Cartesian acceleration in units per second squared."""

    return numerical_derivative(_points(velocity, "velocity"), time_s)


def calculate_speed(velocity: ArrayLike) -> FloatArray:
    """Return the Euclidean velocity magnitude for every sample."""

    return _stable_vector_norm(_points(velocity, "velocity"), "velocity")


def calculate_acceleration_magnitude(acceleration: ArrayLike) -> FloatArray:
    """Return the Euclidean acceleration magnitude for every sample."""

    return _stable_vector_norm(
        _points(acceleration, "acceleration"), "acceleration"
    )


def calculate_curvature(
    velocity_or_position: ArrayLike,
    acceleration_or_time: ArrayLike | float,
    *,
    epsilon: float = 1e-12,
) -> FloatArray:
    """Calculate 3-D curvature while safely handling stationary samples.

    The conventional ``(velocity, acceleration)`` form is accepted.  For
    convenience, ``(position, time_s)`` is also accepted when the second value
    is scalar or one-dimensional.
    """

    first = _points(velocity_or_position, "velocity_or_position")
    second = np.asarray(acceleration_or_time)
    if np.isscalar(acceleration_or_time) or second.ndim == 1:
        velocity = calculate_velocity(first, acceleration_or_time)
        acceleration = calculate_acceleration(velocity, acceleration_or_time)
    else:
        velocity = first
        acceleration = _points(acceleration_or_time, "acceleration")
        if len(acceleration) != len(velocity):
            raise ValueError("velocity and acceleration must have the same length")

    speed = calculate_speed(velocity)
    numerator = np.linalg.norm(np.cross(velocity, acceleration), axis=1)
    denominator = speed**3
    curvature = np.zeros_like(speed)
    threshold = max(float(epsilon), np.finfo(float).eps)
    np.divide(
        numerator,
        denominator,
        out=curvature,
        where=denominator > threshold,
    )
    return np.nan_to_num(curvature, nan=0.0, posinf=0.0, neginf=0.0)


def calculate_path_curvature(
    position: ArrayLike, *, epsilon: float = 0.0
) -> FloatArray:
    """Return parameterisation-independent curvature from neighbouring points.

    This is the three-point (Menger) curvature.  It is particularly useful for
    sampled paths with ease-in/ease-out timing: velocity approaches zero at the
    endpoints, where the temporal ``|v x a| / |v|^3`` expression is numerically
    ill-conditioned even though the geometric curvature remains well-defined.
    """

    points = _points(position)
    count = len(points)
    result = np.zeros(count, dtype=float)
    if count < 3:
        return result

    previous = points[1:-1] - points[:-2]
    following = points[2:] - points[1:-1]
    chord = points[2:] - points[:-2]
    numerator = 2.0 * np.linalg.norm(np.cross(previous, following), axis=1)
    previous_length = np.linalg.norm(previous, axis=1)
    following_length = np.linalg.norm(following, axis=1)
    chord_length = np.linalg.norm(chord, axis=1)
    denominator = previous_length * following_length * chord_length
    threshold = max(float(epsilon), np.finfo(float).tiny)
    path_scale = float(np.linalg.norm(np.ptp(points, axis=0)))
    # Curvature divides a cross product by three segment lengths.  The cube
    # root of machine epsilon is a practical scale below which cancellation in
    # those products outweighs the value of retaining the raw estimate.
    stable_length = max(path_scale, np.finfo(float).tiny) * np.cbrt(
        np.finfo(float).eps
    )
    stable = (
        (denominator > threshold)
        & (previous_length > stable_length)
        & (following_length > stable_length)
        & (chord_length > stable_length)
    )
    np.divide(
        numerator,
        denominator,
        out=result[1:-1],
        where=stable,
    )
    result = np.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)
    stable_indices = np.flatnonzero(stable) + 1
    if stable_indices.size:
        # Fill only non-degenerate but very short triplets from their nearest
        # stable neighbour.  Exact repeated/stationary points remain zero.
        short_indices = np.flatnonzero((denominator > threshold) & ~stable) + 1
        if short_indices.size:
            result[short_indices] = np.interp(
                short_indices, stable_indices, result[stable_indices]
            )
        # Endpoints use the closest available one-sided three-point estimate.
        result[0] = result[stable_indices[0]]
        result[-1] = result[stable_indices[-1]]
    return result


def cumulative_path_length(position: ArrayLike) -> FloatArray:
    """Return cumulative Cartesian arc length, starting at zero."""

    points = _points(position)
    if len(points) == 0:
        return np.empty(0, dtype=float)
    if len(points) == 1:
        return np.zeros(1, dtype=float)
    with np.errstate(over="ignore", invalid="ignore"):
        displacement = np.diff(points, axis=0)
    if not np.all(np.isfinite(displacement)):
        raise ValueError("position displacement exceeds floating-point range")
    segment_lengths = _stable_vector_norm(displacement, "position displacement")
    return np.concatenate(([0.0], np.cumsum(segment_lengths)))


def path_length(position: ArrayLike) -> float:
    """Return total Cartesian arc length."""

    cumulative = cumulative_path_length(position)
    return float(cumulative[-1]) if cumulative.size else 0.0


def compute_kinematics(
    position: ArrayLike, time_s: ArrayLike | float
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray]:
    """Return velocity, acceleration, speed, acceleration magnitude, curvature."""

    velocity = calculate_velocity(position, time_s)
    acceleration = calculate_acceleration(velocity, time_s)
    speed = calculate_speed(velocity)
    acceleration_magnitude = calculate_acceleration_magnitude(acceleration)
    curvature = calculate_curvature(velocity, acceleration)
    return velocity, acceleration, speed, acceleration_magnitude, curvature


@dataclass(frozen=True)
class ErrorMetrics(Mapping[str, Any]):
    """Point-wise and aggregate Cartesian tracking errors."""

    instantaneous_error: FloatArray
    mean_error: float
    rmse: float
    max_error: float

    @property
    def maximum_error(self) -> float:
        return self.max_error

    @property
    def sample_count(self) -> int:
        return int(len(self.instantaneous_error))

    def as_dict(self) -> dict[str, Any]:
        return {
            "instantaneous_error": self.instantaneous_error,
            "mean_error": self.mean_error,
            "rmse": self.rmse,
            "max_error": self.max_error,
            "maximum_error": self.max_error,
            "sample_count": self.sample_count,
        }

    def __getitem__(self, key: str) -> Any:
        return self.as_dict()[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self.as_dict())

    def __len__(self) -> int:
        return len(self.as_dict())


def _interpolate_points(
    points: FloatArray, source_time: FloatArray, target_time: FloatArray
) -> FloatArray:
    if len(points) == 0:
        if len(target_time) == 0:
            return np.empty((0, 3), dtype=float)
        raise ValueError("cannot interpolate an empty position series")
    order = np.argsort(source_time, kind="stable")
    source_time = source_time[order]
    points = points[order]
    unique_time, unique_indices = np.unique(source_time, return_index=True)
    points = points[unique_indices]
    if len(unique_time) == 1:
        return np.repeat(points[:1], len(target_time), axis=0)
    return np.column_stack(
        [
            np.interp(target_time, unique_time, points[:, axis])
            for axis in range(3)
        ]
    )


def calculate_error_metrics(
    desired_position: ArrayLike,
    actual_position: ArrayLike,
    *,
    desired_time_s: ArrayLike | None = None,
    actual_time_s: ArrayLike | None = None,
) -> ErrorMetrics:
    """Calculate Cartesian tracking error and aggregate statistics.

    If both time arrays are provided, actual samples are interpolated onto the
    desired timeline.  Otherwise the two position arrays must have equal shape.
    RMSE is the root mean square of the per-sample Euclidean error.
    """

    desired = _points(desired_position, "desired_position")
    actual = _points(actual_position, "actual_position")

    if desired_time_s is not None or actual_time_s is not None:
        if desired_time_s is None or actual_time_s is None:
            raise ValueError("both desired_time_s and actual_time_s are required")
        desired_time = _timestamps(desired_time_s, len(desired))
        actual_time = _timestamps(actual_time_s, len(actual))
        actual = _interpolate_points(actual, actual_time, desired_time)
    elif desired.shape != actual.shape:
        raise ValueError(
            "desired_position and actual_position must have matching shapes "
            "unless timestamps are supplied"
        )

    with np.errstate(over="ignore", invalid="ignore"):
        difference = actual - desired
    if not np.all(np.isfinite(difference)):
        raise ValueError("desired/actual coordinate difference overflowed")
    errors = _stable_vector_norm(difference, "position error")
    if len(errors) == 0:
        return ErrorMetrics(errors, 0.0, 0.0, 0.0)
    maximum = float(np.max(errors))
    if maximum == 0.0:
        mean = rmse = 0.0
    else:
        normalised = errors / maximum
        mean = maximum * float(np.mean(normalised))
        rmse = maximum * float(np.sqrt(np.mean(np.square(normalised))))
    return ErrorMetrics(
        instantaneous_error=errors,
        mean_error=mean,
        rmse=rmse,
        max_error=maximum,
    )


@dataclass(frozen=True)
class SafetyLimits:
    """Optional preview limits.  ``None`` disables an individual limit."""

    max_speed: float | None = None
    max_acceleration: float | None = None
    workspace_min: tuple[float, float, float] | None = None
    workspace_max: tuple[float, float, float] | None = None

    def __post_init__(self) -> None:
        for name in ("max_speed", "max_acceleration"):
            value = getattr(self, name)
            if value is not None and (not np.isfinite(value) or value < 0.0):
                raise ValueError(f"{name} must be finite and non-negative")
        if (self.workspace_min is None) != (self.workspace_max is None):
            raise ValueError("workspace_min and workspace_max must be set together")
        if self.workspace_min is not None and self.workspace_max is not None:
            minimum = np.asarray(self.workspace_min, dtype=float)
            maximum = np.asarray(self.workspace_max, dtype=float)
            if minimum.shape != (3,) or maximum.shape != (3,):
                raise ValueError("workspace limits must each contain X, Y and Z")
            if not np.all(np.isfinite(minimum)) or not np.all(np.isfinite(maximum)):
                raise ValueError("workspace limits must be finite")
            if np.any(minimum > maximum):
                raise ValueError("workspace minimum must not exceed maximum")


@dataclass(frozen=True)
class TrajectoryWarning:
    """A non-blocking trajectory limit violation."""

    code: str
    message: str
    sample_indices: tuple[int, ...] = ()
    observed: float | None = None
    limit: float | None = None


def workspace_violation_mask(
    position: ArrayLike,
    workspace_min: Sequence[float],
    workspace_max: Sequence[float],
) -> NDArray[np.bool_]:
    """Return a mask selecting points outside an axis-aligned workspace."""

    points = _points(position)
    minimum = np.asarray(workspace_min, dtype=float)
    maximum = np.asarray(workspace_max, dtype=float)
    if minimum.shape != (3,) or maximum.shape != (3,):
        raise ValueError("workspace limits must each contain X, Y and Z")
    if np.any(minimum > maximum):
        raise ValueError("workspace minimum must not exceed maximum")
    return np.any((points < minimum) | (points > maximum), axis=1)


def check_trajectory_limits(
    trajectory: Any,
    limits: SafetyLimits | None = None,
    *,
    max_speed: float | None = None,
    max_acceleration: float | None = None,
    workspace_min: Sequence[float] | None = None,
    workspace_max: Sequence[float] | None = None,
) -> list[TrajectoryWarning]:
    """Return warnings for speed, acceleration and workspace violations.

    ``trajectory`` is intentionally duck-typed so imported-log models can use
    the same checker as :class:`simulation.trajectory.TrajectoryData`.
    """

    if limits is None:
        limits = SafetyLimits(
            max_speed=max_speed,
            max_acceleration=max_acceleration,
            workspace_min=None if workspace_min is None else tuple(workspace_min),
            workspace_max=None if workspace_max is None else tuple(workspace_max),
        )
    warnings: list[TrajectoryWarning] = []

    speed = np.asarray(trajectory.speed, dtype=float)
    if limits.max_speed is not None and speed.size:
        indices = np.flatnonzero(speed > limits.max_speed)
        if indices.size:
            observed = float(np.nanmax(speed))
            warnings.append(
                TrajectoryWarning(
                    "max_speed",
                    f"Maximum speed {observed:.6g} exceeds limit "
                    f"{limits.max_speed:.6g}.",
                    tuple(map(int, indices)),
                    observed,
                    float(limits.max_speed),
                )
            )

    magnitude = np.asarray(trajectory.acceleration_magnitude, dtype=float)
    if limits.max_acceleration is not None and magnitude.size:
        indices = np.flatnonzero(magnitude > limits.max_acceleration)
        if indices.size:
            observed = float(np.nanmax(magnitude))
            warnings.append(
                TrajectoryWarning(
                    "max_acceleration",
                    f"Maximum acceleration {observed:.6g} exceeds limit "
                    f"{limits.max_acceleration:.6g}.",
                    tuple(map(int, indices)),
                    observed,
                    float(limits.max_acceleration),
                )
            )

    if limits.workspace_min is not None and limits.workspace_max is not None:
        planned_position = getattr(trajectory, "planned_position", None)
        if planned_position is None:
            planned_position = getattr(trajectory, "geometric_position", None)
        workspace_position = (
            trajectory.position if planned_position is None else planned_position
        )
        outside = workspace_violation_mask(
            workspace_position, limits.workspace_min, limits.workspace_max
        )
        indices = np.flatnonzero(outside)
        if indices.size:
            warnings.append(
                TrajectoryWarning(
                    "workspace",
                    f"{len(indices)} trajectory sample(s) lie outside the workspace.",
                    tuple(map(int, indices)),
                )
            )
    return warnings


def summarize_trajectory(trajectory: Any) -> dict[str, Any]:
    """Return summary values required by the metrics panel."""

    position = _points(trajectory.position)
    speed = np.asarray(trajectory.speed, dtype=float)
    acceleration = np.asarray(trajectory.acceleration_magnitude, dtype=float)
    planned_curvature = getattr(trajectory, "planned_curvature", None)
    curvature_values = np.asarray(
        trajectory.curvature if planned_curvature is None else planned_curvature,
        dtype=float,
    )
    time = np.asarray(trajectory.time_s, dtype=float)
    planned_cumulative = getattr(
        trajectory, "planned_cumulative_path_length", None
    )
    cumulative = np.asarray(
        trajectory.cumulative_path_length
        if planned_cumulative is None
        else planned_cumulative,
        dtype=float,
    )
    total_path_length = getattr(trajectory, "total_path_length", None)
    maximum_curvature = getattr(trajectory, "max_curvature", None)
    return {
        "total_path_length": (
            float(total_path_length)
            if total_path_length is not None
            else (float(cumulative[-1]) if cumulative.size else 0.0)
        ),
        "max_speed": float(np.max(speed)) if speed.size else 0.0,
        "mean_speed": float(np.mean(speed)) if speed.size else 0.0,
        "max_acceleration": float(np.max(acceleration)) if acceleration.size else 0.0,
        "max_curvature": (
            float(maximum_curvature)
            if maximum_curvature is not None
            else (float(np.max(curvature_values)) if curvature_values.size else 0.0)
        ),
        "start_position": position[0].copy() if len(position) else np.zeros(3),
        "end_position": position[-1].copy() if len(position) else np.zeros(3),
        "duration": float(time[-1] - time[0]) if len(time) > 1 else 0.0,
        "sample_count": int(len(position)),
    }


# Friendly aliases used by older code and by callers that prefer ``compute``.
differentiate = numerical_derivative
velocity = calculate_velocity
acceleration = calculate_acceleration
speed = calculate_speed
acceleration_magnitude = calculate_acceleration_magnitude
curvature = calculate_curvature
calculate_path_length = path_length
compute_velocity = calculate_velocity
compute_acceleration = calculate_acceleration
compute_speed = calculate_speed
compute_curvature = calculate_curvature
compute_path_curvature = calculate_path_curvature
compute_path_length = path_length
compute_error_metrics = calculate_error_metrics
error_metrics = calculate_error_metrics
check_limits = check_trajectory_limits


__all__ = [
    "ErrorMetrics",
    "SafetyLimits",
    "TrajectoryWarning",
    "acceleration",
    "acceleration_magnitude",
    "calculate_acceleration",
    "calculate_acceleration_magnitude",
    "calculate_curvature",
    "calculate_error_metrics",
    "calculate_path_length",
    "calculate_path_curvature",
    "calculate_speed",
    "calculate_velocity",
    "check_limits",
    "check_trajectory_limits",
    "compute_acceleration",
    "compute_curvature",
    "compute_kinematics",
    "compute_error_metrics",
    "compute_path_length",
    "compute_path_curvature",
    "compute_speed",
    "compute_velocity",
    "cumulative_path_length",
    "curvature",
    "differentiate",
    "error_metrics",
    "numerical_derivative",
    "path_length",
    "speed",
    "summarize_trajectory",
    "velocity",
    "workspace_violation_mask",
]
