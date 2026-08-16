"""Trajectory generation with geometry and timing kept as separate concerns."""

from __future__ import annotations

from dataclasses import dataclass, fields
from enum import Enum
from typing import Any, Callable, Iterable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .metrics import (
    calculate_path_curvature,
    compute_kinematics,
    cumulative_path_length,
)


FloatArray = NDArray[np.float64]
TimingFunction = Callable[[FloatArray], FloatArray]

# Keep the displayed/planned geometry smooth even when a user intentionally
# chooses a very small number of time samples for an export.  Timed kinematics
# still use exactly ``sample_count`` samples.
MIN_PLANNED_SAMPLE_COUNT = 500


class TimingProfile(str, Enum):
    """Built-in mappings from normalised clock time to curve progress."""

    LINEAR = "linear"
    SMOOTHSTEP = "smoothstep"
    QUINTIC_SMOOTHSTEP = "quintic_smoothstep"
    EASE_IN = "ease_in"
    EASE_OUT = "ease_out"
    EASE_IN_OUT = "ease_in_out"

    @property
    def label(self) -> str:
        return {
            self.LINEAR: "Linear",
            self.SMOOTHSTEP: "Smoothstep",
            self.QUINTIC_SMOOTHSTEP: "Quintic smoothstep",
            self.EASE_IN: "Ease in",
            self.EASE_OUT: "Ease out",
            self.EASE_IN_OUT: "Ease in-out",
        }[self]

    @classmethod
    def from_value(cls, value: "TimingProfile | str") -> "TimingProfile":
        if isinstance(value, cls):
            return value
        key = str(value).strip().lower().replace("-", "_").replace(" ", "_")
        aliases = {
            "quintic": cls.QUINTIC_SMOOTHSTEP,
            "smootherstep": cls.QUINTIC_SMOOTHSTEP,
            "quintic_smooth_step": cls.QUINTIC_SMOOTHSTEP,
            "easein": cls.EASE_IN,
            "easeout": cls.EASE_OUT,
            "easeinout": cls.EASE_IN_OUT,
        }
        if key in aliases:
            return aliases[key]
        try:
            return cls(key)
        except ValueError as exc:
            choices = ", ".join(profile.value for profile in cls)
            raise ValueError(
                f"unknown timing profile {value!r}; choose one of: {choices}"
            ) from exc


def _linear(u: FloatArray) -> FloatArray:
    return u


def _smoothstep(u: FloatArray) -> FloatArray:
    return u * u * (3.0 - 2.0 * u)


def _quintic_smoothstep(u: FloatArray) -> FloatArray:
    return u**3 * (u * (6.0 * u - 15.0) + 10.0)


def _ease_in(u: FloatArray) -> FloatArray:
    return u * u


def _ease_out(u: FloatArray) -> FloatArray:
    return 1.0 - (1.0 - u) ** 2


def _ease_in_out(u: FloatArray) -> FloatArray:
    return np.where(u < 0.5, 2.0 * u**2, 1.0 - 2.0 * (1.0 - u) ** 2)


TIMING_PROFILES: dict[TimingProfile, TimingFunction] = {
    TimingProfile.LINEAR: _linear,
    TimingProfile.SMOOTHSTEP: _smoothstep,
    TimingProfile.QUINTIC_SMOOTHSTEP: _quintic_smoothstep,
    TimingProfile.EASE_IN: _ease_in,
    TimingProfile.EASE_OUT: _ease_out,
    TimingProfile.EASE_IN_OUT: _ease_in_out,
}


def available_timing_profiles() -> tuple[str, ...]:
    """Return stable, serialisable timing profile identifiers."""

    return tuple(profile.value for profile in TimingProfile)


def apply_timing_profile(
    normalized_time: ArrayLike,
    profile: TimingProfile | str | TimingFunction = TimingProfile.LINEAR,
) -> FloatArray:
    """Map normalised wall-clock time to normalised geometric progress.

    Inputs are clipped to ``[0, 1]``.  A callable may be supplied by library
    consumers, but its result must be finite, shape-preserving, endpoint-safe,
    and monotonically non-decreasing.
    """

    clock = np.asarray(normalized_time, dtype=float)
    if not np.all(np.isfinite(clock)):
        raise ValueError("normalized_time must contain only finite values")
    clock = np.clip(clock, 0.0, 1.0)

    if callable(profile) and not isinstance(profile, (str, TimingProfile)):
        progress = np.asarray(profile(clock.copy()), dtype=float)
    else:
        profile_key = TimingProfile.from_value(profile)
        progress = np.asarray(TIMING_PROFILES[profile_key](clock), dtype=float)

    if progress.shape != clock.shape:
        raise ValueError(
            "timing profile must return the same shape as normalized_time"
        )
    if not np.all(np.isfinite(progress)):
        raise ValueError("timing profile returned a non-finite value")
    progress = np.clip(progress, 0.0, 1.0)
    if progress.ndim and np.any(np.diff(progress.reshape(-1)) < -1e-12):
        raise ValueError("timing profile must be monotonically non-decreasing")
    return progress


def timing_profile_derivatives(
    normalized_time: ArrayLike,
    profile: TimingProfile | str = TimingProfile.LINEAR,
    *,
    duration_s: float = 1.0,
) -> tuple[FloatArray, FloatArray]:
    """Return geometric progress rate and acceleration with respect to seconds."""

    duration = float(duration_s)
    if not np.isfinite(duration) or duration <= 0.0:
        raise ValueError("duration_s must be finite and greater than zero")
    u = np.clip(np.asarray(normalized_time, dtype=float), 0.0, 1.0)
    key = TimingProfile.from_value(profile)

    if key is TimingProfile.LINEAR:
        first = np.ones_like(u)
        second = np.zeros_like(u)
    elif key is TimingProfile.SMOOTHSTEP:
        first = 6.0 * u * (1.0 - u)
        second = 6.0 - 12.0 * u
    elif key is TimingProfile.QUINTIC_SMOOTHSTEP:
        first = 30.0 * u**2 * (1.0 - u) ** 2
        second = 60.0 * u * (1.0 - u) * (1.0 - 2.0 * u)
    elif key is TimingProfile.EASE_IN:
        first = 2.0 * u
        second = np.full_like(u, 2.0)
    elif key is TimingProfile.EASE_OUT:
        first = 2.0 * (1.0 - u)
        second = np.full_like(u, -2.0)
    else:
        first = np.where(u < 0.5, 4.0 * u, 4.0 * (1.0 - u))
        # Acceleration has a deliberate finite jump at the midpoint.
        second = np.where(u < 0.5, 4.0, -4.0)

    return first / duration, second / duration**2


@dataclass(frozen=True)
class TrajectorySample:
    """All trajectory values at one playback frame."""

    index: int
    time_s: float
    t: float
    position: FloatArray
    velocity: FloatArray
    acceleration: FloatArray
    speed: float
    acceleration_magnitude: float
    curvature: float
    cumulative_path_length: float

    @property
    def time(self) -> float:
        return self.time_s

    @property
    def path_length(self) -> float:
        return self.cumulative_path_length


@dataclass
class TrajectoryData:
    """Shared sampled trajectory model used by the UI and exporters.

    ``t`` is curve progress after applying the timing profile.  The separate
    ``normalized_time`` field is the uniformly advancing playback clock.
    ``planned_*`` fields sample the geometric curve independently of timing;
    they drive the full-path preview and profile-invariant geometric metrics.
    """

    t: FloatArray
    time_s: FloatArray
    position: FloatArray
    velocity: FloatArray
    acceleration: FloatArray
    speed: FloatArray
    acceleration_magnitude: FloatArray
    curvature: FloatArray
    cumulative_path_length: FloatArray
    normalized_time: FloatArray | None = None
    timing_profile: str = TimingProfile.LINEAR.value
    planned_t: FloatArray | None = None
    planned_position: FloatArray | None = None
    planned_curvature: FloatArray | None = None
    planned_cumulative_path_length: FloatArray | None = None

    def __post_init__(self) -> None:
        vector_names = ("position", "velocity", "acceleration")
        scalar_names = (
            "t",
            "time_s",
            "speed",
            "acceleration_magnitude",
            "curvature",
            "cumulative_path_length",
        )

        for name in scalar_names:
            value = np.asarray(getattr(self, name), dtype=float).reshape(-1)
            setattr(self, name, value)
        sample_count = len(self.time_s)

        for name in vector_names:
            value = np.asarray(getattr(self, name), dtype=float)
            if value.shape != (sample_count, 3):
                raise ValueError(
                    f"{name} must have shape ({sample_count}, 3), got {value.shape}"
                )
            setattr(self, name, value)

        for name in scalar_names:
            value = getattr(self, name)
            if len(value) != sample_count:
                raise ValueError(
                    f"{name} must contain {sample_count} samples, got {len(value)}"
                )
            if not np.all(np.isfinite(value)):
                raise ValueError(f"{name} must contain only finite values")
        for name in vector_names:
            if not np.all(np.isfinite(getattr(self, name))):
                raise ValueError(f"{name} must contain only finite values")

        if self.normalized_time is None:
            if sample_count < 2 or self.duration <= 0.0:
                clock = np.zeros(sample_count, dtype=float)
            else:
                clock = (self.time_s - self.time_s[0]) / self.duration
            self.normalized_time = clock
        else:
            clock = np.asarray(self.normalized_time, dtype=float).reshape(-1)
            if len(clock) != sample_count:
                raise ValueError(
                    "normalized_time must contain the same number of samples"
                )
            if not np.all(np.isfinite(clock)):
                raise ValueError("normalized_time must contain only finite values")
            self.normalized_time = clock

        if sample_count > 1 and np.any(np.diff(self.time_s) < 0.0):
            raise ValueError("time_s must be monotonically non-decreasing")
        try:
            self.timing_profile = TimingProfile.from_value(self.timing_profile).value
        except ValueError:
            # A custom callable profile has no stable enum value; its descriptive
            # name remains useful in project metadata.
            self.timing_profile = str(self.timing_profile)

        uses_timed_geometry = self.planned_position is None
        if uses_timed_geometry:
            planned_position = self.position.copy()
        else:
            planned_position = np.asarray(self.planned_position, dtype=float)
        if planned_position.ndim != 2 or planned_position.shape[1:] != (3,):
            raise ValueError(
                "planned_position must have shape (N, 3), "
                f"got {planned_position.shape}"
            )
        if not np.all(np.isfinite(planned_position)):
            raise ValueError("planned_position must contain only finite values")
        self.planned_position = planned_position
        planned_count = len(planned_position)

        if self.planned_t is None:
            if uses_timed_geometry:
                planned_t = self.t.copy()
            else:
                planned_t = np.linspace(0.0, 1.0, planned_count, dtype=float)
        else:
            planned_t = np.asarray(self.planned_t, dtype=float).reshape(-1)
        if len(planned_t) != planned_count:
            raise ValueError(
                "planned_t must contain the same number of samples as "
                "planned_position"
            )
        if not np.all(np.isfinite(planned_t)):
            raise ValueError("planned_t must contain only finite values")
        if planned_count > 1 and np.any(np.diff(planned_t) < 0.0):
            raise ValueError("planned_t must be monotonically non-decreasing")
        if np.any(planned_t < -1e-12) or np.any(planned_t > 1.0 + 1e-12):
            raise ValueError("planned_t values must lie between 0 and 1")
        self.planned_t = np.clip(planned_t, 0.0, 1.0)

        if self.planned_curvature is None:
            planned_curvature = (
                self.curvature.copy()
                if uses_timed_geometry
                else calculate_path_curvature(planned_position)
            )
        else:
            planned_curvature = np.asarray(
                self.planned_curvature, dtype=float
            ).reshape(-1)
        if len(planned_curvature) != planned_count:
            raise ValueError(
                "planned_curvature must contain the same number of samples as "
                "planned_position"
            )
        if not np.all(np.isfinite(planned_curvature)):
            raise ValueError("planned_curvature must contain only finite values")
        self.planned_curvature = planned_curvature

        if self.planned_cumulative_path_length is None:
            planned_distance = (
                self.cumulative_path_length.copy()
                if uses_timed_geometry
                else cumulative_path_length(planned_position)
            )
        else:
            planned_distance = np.asarray(
                self.planned_cumulative_path_length, dtype=float
            ).reshape(-1)
        if len(planned_distance) != planned_count:
            raise ValueError(
                "planned_cumulative_path_length must contain the same number of "
                "samples as planned_position"
            )
        if not np.all(np.isfinite(planned_distance)):
            raise ValueError(
                "planned_cumulative_path_length must contain only finite values"
            )
        if planned_count > 1 and np.any(np.diff(planned_distance) < -1e-12):
            raise ValueError(
                "planned_cumulative_path_length must be monotonically non-decreasing"
            )
        self.planned_cumulative_path_length = planned_distance

    def __len__(self) -> int:
        return self.sample_count

    def __getitem__(self, index: int) -> TrajectorySample:
        return self.sample(index)

    @property
    def sample_count(self) -> int:
        return int(len(self.time_s))

    @property
    def duration(self) -> float:
        return (
            float(self.time_s[-1] - self.time_s[0])
            if self.sample_count > 1
            else 0.0
        )

    @property
    def duration_s(self) -> float:
        return self.duration

    @property
    def time(self) -> FloatArray:
        return self.time_s

    @property
    def times(self) -> FloatArray:
        return self.time_s

    @property
    def positions(self) -> FloatArray:
        return self.position

    @property
    def planned_positions(self) -> FloatArray:
        """Uniformly parameterised positions for drawing the complete path."""

        return self.planned_position

    @property
    def geometric_t(self) -> FloatArray:
        """Alias for timing-independent planned curve parameters."""

        return self.planned_t

    @property
    def geometric_position(self) -> FloatArray:
        """Alias for timing-independent planned curve positions."""

        return self.planned_position

    @property
    def geometric_curvature(self) -> FloatArray:
        """Alias for curvature calculated on the planned geometric trace."""

        return self.planned_curvature

    @property
    def geometric_cumulative_path_length(self) -> FloatArray:
        """Alias for cumulative length along the planned geometric trace."""

        return self.planned_cumulative_path_length

    @property
    def velocities(self) -> FloatArray:
        return self.velocity

    @property
    def accelerations(self) -> FloatArray:
        return self.acceleration

    @property
    def acceleration_magnitudes(self) -> FloatArray:
        return self.acceleration_magnitude

    @property
    def progress(self) -> FloatArray:
        return self.t

    @property
    def parameter(self) -> FloatArray:
        return self.t

    @property
    def total_path_length(self) -> float:
        return (
            float(self.planned_cumulative_path_length[-1])
            if self.planned_cumulative_path_length.size
            else 0.0
        )

    @property
    def path_length(self) -> float:
        return self.total_path_length

    @property
    def total_length(self) -> float:
        return self.total_path_length

    @property
    def max_speed(self) -> float:
        return float(np.max(self.speed)) if self.speed.size else 0.0

    @property
    def mean_speed(self) -> float:
        return float(np.mean(self.speed)) if self.speed.size else 0.0

    @property
    def max_acceleration(self) -> float:
        return (
            float(np.max(self.acceleration_magnitude))
            if self.acceleration_magnitude.size
            else 0.0
        )

    @property
    def max_curvature(self) -> float:
        return (
            float(np.max(self.planned_curvature))
            if self.planned_curvature.size
            else 0.0
        )

    @property
    def start_position(self) -> FloatArray:
        return self.position[0].copy() if self.sample_count else np.zeros(3)

    @property
    def end_position(self) -> FloatArray:
        return self.position[-1].copy() if self.sample_count else np.zeros(3)

    def sample(self, index: int) -> TrajectorySample:
        if not self.sample_count:
            raise IndexError("cannot sample an empty trajectory")
        resolved = int(index)
        if resolved < 0:
            resolved += self.sample_count
        if resolved < 0 or resolved >= self.sample_count:
            raise IndexError("trajectory sample index out of range")
        return TrajectorySample(
            index=resolved,
            time_s=float(self.time_s[resolved]),
            t=float(self.t[resolved]),
            position=self.position[resolved].copy(),
            velocity=self.velocity[resolved].copy(),
            acceleration=self.acceleration[resolved].copy(),
            speed=float(self.speed[resolved]),
            acceleration_magnitude=float(self.acceleration_magnitude[resolved]),
            curvature=float(self.curvature[resolved]),
            cumulative_path_length=float(self.cumulative_path_length[resolved]),
        )

    def nearest_index(self, time_s: float) -> int:
        if not self.sample_count:
            raise IndexError("cannot seek an empty trajectory")
        target = float(np.clip(time_s, self.time_s[0], self.time_s[-1]))
        right = int(np.searchsorted(self.time_s, target, side="left"))
        if right <= 0:
            return 0
        if right >= self.sample_count:
            return self.sample_count - 1
        left = right - 1
        if target - self.time_s[left] <= self.time_s[right] - target:
            return left
        return right

    def sample_at_time(self, time_s: float) -> TrajectorySample:
        """Linearly interpolate all fields at a playback time."""

        if not self.sample_count:
            raise IndexError("cannot sample an empty trajectory")
        target = float(np.clip(time_s, self.time_s[0], self.time_s[-1]))
        index = self.nearest_index(target)

        def scalar(values: FloatArray) -> float:
            return float(np.interp(target, self.time_s, values))

        def vector(values: FloatArray) -> FloatArray:
            return np.asarray(
                [np.interp(target, self.time_s, values[:, axis]) for axis in range(3)],
                dtype=float,
            )

        return TrajectorySample(
            index=index,
            time_s=target,
            t=scalar(self.t),
            position=vector(self.position),
            velocity=vector(self.velocity),
            acceleration=vector(self.acceleration),
            speed=scalar(self.speed),
            acceleration_magnitude=scalar(self.acceleration_magnitude),
            curvature=scalar(self.curvature),
            cumulative_path_length=scalar(self.cumulative_path_length),
        )

    def as_dict(self, *, copy: bool = True) -> dict[str, Any]:
        """Return public fields in a format suitable for exporters."""

        result: dict[str, Any] = {}
        for item in fields(self):
            value = getattr(self, item.name)
            result[item.name] = value.copy() if copy and isinstance(value, np.ndarray) else value
        return result


def _evaluate_curve(curve: Any, progress: FloatArray) -> FloatArray:
    evaluator = getattr(curve, "evaluate", None)
    if evaluator is None:
        if not callable(curve):
            raise TypeError("curve must be callable or provide evaluate(t)")
        evaluator = curve

    try:
        raw_position = evaluator(progress)
    except Exception as vector_error:
        # Supporting scalar-only callables costs little and makes the simulation
        # model friendly to simple user-defined functions outside the GUI.
        try:
            raw_position = [evaluator(float(value)) for value in progress]
        except Exception:
            raise vector_error

    position = np.asarray(raw_position, dtype=float)
    if position.shape == (3, len(progress)) and position.shape != (len(progress), 3):
        position = position.T
    if position.shape == (3,) and len(progress) == 1:
        position = position.reshape(1, 3)
    if position.shape != (len(progress), 3):
        raise ValueError(
            "curve.evaluate(t) must return an array shaped "
            f"({len(progress)}, 3), got {position.shape}"
        )
    if not np.all(np.isfinite(position)):
        raise ValueError("curve returned a non-finite position")
    return position


def sample_geometry(curve: Any, parameter: ArrayLike) -> FloatArray:
    """Evaluate curve geometry without applying any timing policy."""

    values = np.asarray(parameter, dtype=float).reshape(-1)
    if not np.all(np.isfinite(values)):
        raise ValueError("curve parameter must contain only finite values")
    return _evaluate_curve(curve, np.clip(values, 0.0, 1.0))


def generate_trajectory(
    curve: Any,
    duration_s: float = 5.0,
    sample_count: int = 300,
    timing_profile: TimingProfile | str | TimingFunction = TimingProfile.LINEAR,
    **aliases: Any,
) -> TrajectoryData:
    """Sample a curve over real time and calculate all trajectory metrics.

    ``duration`` and ``num_samples``/``samples`` are accepted as compatibility
    keyword aliases.  Geometry receives profiled progress, while timestamps stay
    uniformly spaced; changing the timing profile therefore changes kinematics,
    not the underlying curve definition.
    """

    if "duration" in aliases:
        duration_s = aliases.pop("duration")
    if "num_samples" in aliases:
        sample_count = aliases.pop("num_samples")
    if "samples" in aliases:
        sample_count = aliases.pop("samples")
    if "profile" in aliases:
        timing_profile = aliases.pop("profile")
    if aliases:
        unknown = ", ".join(sorted(aliases))
        raise TypeError(f"unexpected trajectory option(s): {unknown}")

    duration = float(duration_s)
    if not np.isfinite(duration) or duration <= 0.0:
        raise ValueError("duration_s must be finite and greater than zero")
    if isinstance(sample_count, bool) or int(sample_count) != sample_count:
        raise ValueError("sample_count must be an integer")
    count = int(sample_count)
    if count < 2:
        raise ValueError("sample_count must be at least 2")

    planned_count = max(count, MIN_PLANNED_SAMPLE_COUNT)
    planned_t = np.linspace(0.0, 1.0, planned_count, dtype=float)
    planned_position = _evaluate_curve(curve, planned_t)
    planned_curvature = calculate_path_curvature(planned_position)
    planned_distance = cumulative_path_length(planned_position)

    time_s = np.linspace(0.0, duration, count, dtype=float)
    normalized_time = time_s / duration
    progress = apply_timing_profile(normalized_time, timing_profile)
    position = _evaluate_curve(curve, progress)
    velocity, acceleration, speed, acceleration_mag, _ = compute_kinematics(
        position, time_s
    )
    # Map timing-independent geometric values onto the timed samples.  This
    # avoids artificial curvature spikes near zero-speed profile endpoints and
    # keeps total length invariant when only the timing profile changes.
    curvature = np.interp(progress, planned_t, planned_curvature)
    distance = np.interp(progress, planned_t, planned_distance)

    if isinstance(timing_profile, (str, TimingProfile)):
        profile_name = TimingProfile.from_value(timing_profile).value
    else:
        profile_name = getattr(timing_profile, "__name__", "custom")

    return TrajectoryData(
        t=progress,
        time_s=time_s,
        position=position,
        velocity=velocity,
        acceleration=acceleration,
        speed=speed,
        acceleration_magnitude=acceleration_mag,
        curvature=curvature,
        cumulative_path_length=distance,
        normalized_time=normalized_time,
        timing_profile=profile_name,
        planned_t=planned_t,
        planned_position=planned_position,
        planned_curvature=planned_curvature,
        planned_cumulative_path_length=planned_distance,
    )


class TrajectoryGenerator:
    """Small configurable facade useful for UI models and project loading."""

    def __init__(
        self,
        duration_s: float = 5.0,
        sample_count: int = 300,
        timing_profile: TimingProfile | str = TimingProfile.LINEAR,
    ) -> None:
        self.duration_s = duration_s
        self.sample_count = sample_count
        self.timing_profile = timing_profile

    def generate(self, curve: Any, **overrides: Any) -> TrajectoryData:
        return generate_trajectory(
            curve,
            duration_s=overrides.pop("duration_s", self.duration_s),
            sample_count=overrides.pop("sample_count", self.sample_count),
            timing_profile=overrides.pop("timing_profile", self.timing_profile),
            **overrides,
        )

    __call__ = generate


# Compatibility names kept intentionally simple for clients of the old scaffold.
Trajectory = TrajectoryData
create_trajectory = generate_trajectory
build_trajectory = generate_trajectory
timing_profile = apply_timing_profile


__all__ = [
    "MIN_PLANNED_SAMPLE_COUNT",
    "TIMING_PROFILES",
    "TimingFunction",
    "TimingProfile",
    "Trajectory",
    "TrajectoryData",
    "TrajectoryGenerator",
    "TrajectorySample",
    "apply_timing_profile",
    "available_timing_profiles",
    "build_trajectory",
    "create_trajectory",
    "generate_trajectory",
    "sample_geometry",
    "timing_profile",
    "timing_profile_derivatives",
]
