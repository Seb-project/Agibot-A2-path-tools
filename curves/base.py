"""Shared interfaces and validation helpers for geometric curves.

Curves describe geometry only.  They consume a normalised parameter in the
closed interval ``[0, 1]``; duration, sampling and motion profiles belong to
the simulation layer.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

import numpy as np
from numpy.typing import NDArray


FloatArray = NDArray[np.float64]

# The application's neutral starting pose.  Keeping it here avoids a dependency
# from the geometry package back to the GUI configuration module.
DEFAULT_START = (0.45, -0.15, 0.95)


class CurveParameterError(ValueError):
    """Raised when curve parameters cannot describe a valid curve."""


def parameter_array(t: float | Sequence[float] | NDArray[np.floating[Any]]) -> FloatArray:
    """Return *t* as a finite one-dimensional float array in ``[0, 1]``.

    Scalar inputs intentionally become a one-element array so every curve has
    the same, predictable ``(N, 3)`` result shape.
    """

    values = np.asarray(t, dtype=float)
    if values.ndim == 0:
        values = values.reshape(1)
    elif values.ndim != 1:
        raise CurveParameterError("t must be a scalar or one-dimensional array")
    if not np.all(np.isfinite(values)):
        raise CurveParameterError("t must contain only finite values")
    tolerance = 1e-12
    if np.any(values < -tolerance) or np.any(values > 1.0 + tolerance):
        raise CurveParameterError("t values must lie between 0 and 1")
    return np.clip(values.astype(float, copy=False), 0.0, 1.0)


def curve_parameter(
    t: float | Sequence[float] | NDArray[np.floating[Any]], reverse: bool
) -> FloatArray:
    """Validate a curve parameter and optionally reverse its direction."""

    values = parameter_array(t)
    return 1.0 - values if reverse else values


def point3(value: object, name: str = "point") -> FloatArray:
    """Validate and copy a three-dimensional point."""

    try:
        result = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise CurveParameterError(f"{name} must contain three numbers") from exc
    if result.shape != (3,):
        raise CurveParameterError(f"{name} must have exactly three coordinates")
    if not np.all(np.isfinite(result)):
        raise CurveParameterError(f"{name} must contain only finite values")
    return result.astype(float, copy=True)


def control_point_array(
    value: object, *, minimum: int = 2, exact: int | None = None
) -> FloatArray:
    """Validate an ``(N, 3)`` array of control points."""

    try:
        result = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise CurveParameterError("control_points must be an array of 3D points") from exc
    expected = f"exactly {exact}" if exact is not None else f"at least {minimum}"
    if result.ndim != 2 or result.shape[1:] != (3,):
        raise CurveParameterError("control_points must have shape (N, 3)")
    if exact is not None and len(result) != exact:
        raise CurveParameterError(f"control_points must contain {expected} points")
    if exact is None and len(result) < minimum:
        raise CurveParameterError(f"control_points must contain {expected} points")
    if not np.all(np.isfinite(result)):
        raise CurveParameterError("control_points must contain only finite values")
    return result.astype(float, copy=True)


def finite_float(value: object, name: str) -> float:
    """Validate a finite real-valued parameter."""

    if isinstance(value, (bool, np.bool_)):
        raise CurveParameterError(f"{name} must be a number")
    try:
        result = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise CurveParameterError(f"{name} must be a number") from exc
    if not np.isfinite(result):
        raise CurveParameterError(f"{name} must be finite")
    return result


def positive_float(value: object, name: str, *, allow_zero: bool = False) -> float:
    """Validate a finite positive (or non-negative) parameter."""

    result = finite_float(value, name)
    valid = result >= 0.0 if allow_zero else result > 0.0
    if not valid:
        qualifier = "non-negative" if allow_zero else "greater than zero"
        raise CurveParameterError(f"{name} must be {qualifier}")
    return result


def boolean(value: object, name: str) -> bool:
    """Validate a boolean without treating arbitrary non-empty strings as true."""

    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, str):
        normalised = value.strip().lower()
        if normalised in {"true", "yes", "1", "on"}:
            return True
        if normalised in {"false", "no", "0", "off"}:
            return False
    if isinstance(value, (int, np.integer)) and value in (0, 1):
        return bool(value)
    raise CurveParameterError(f"{name} must be a boolean")


def axis_name(value: object, name: str = "axis") -> str:
    """Normalise an axis such as ``'x'``, ``'Z axis'`` or ``'-y'``."""

    if not isinstance(value, str):
        raise CurveParameterError(f"{name} must be x, y or z")
    normalised = value.strip().lower().replace("_", " ")
    normalised = normalised.removesuffix(" axis").strip()
    if normalised.startswith("+"):
        normalised = normalised[1:]
    if normalised not in {"x", "y", "z", "-x", "-y", "-z"}:
        raise CurveParameterError(f"{name} must be x, y or z (optionally signed)")
    return normalised


def axis_vector(axis: str) -> FloatArray:
    """Return the unit vector for a validated, optionally signed axis name."""

    normalised = axis_name(axis)
    sign = -1.0 if normalised.startswith("-") else 1.0
    coordinate = normalised[-1]
    vector = np.zeros(3, dtype=float)
    vector[{"x": 0, "y": 1, "z": 2}[coordinate]] = sign
    return vector


def plane_basis(axis: str, angle: float = 0.0) -> tuple[FloatArray, FloatArray]:
    """Return a stable orthonormal basis for the plane normal to *axis*.

    The second vector follows the right-hand rule.  ``angle`` rotates both
    vectors about the selected normal and is expressed in radians.
    """

    normal = axis_vector(axis)
    coordinate = axis_name(axis)[-1]
    first = {
        "x": np.array([0.0, 1.0, 0.0]),
        "y": np.array([1.0, 0.0, 0.0]),
        "z": np.array([1.0, 0.0, 0.0]),
    }[coordinate]
    # Cross product makes the basis orientation follow a negative normal too.
    second = np.cross(normal, first)
    theta = finite_float(angle, "angle")
    cosine, sine = np.cos(theta), np.sin(theta)
    rotated_first = cosine * first + sine * second
    rotated_second = -sine * first + cosine * second
    return rotated_first, rotated_second


def json_point(value: FloatArray) -> list[float]:
    """Convert a point to independent, JSON-serialisable Python floats."""

    return [float(component) for component in value]


def reject_unknown(values: Mapping[str, object], allowed: set[str]) -> None:
    """Raise a useful error for misspelled or unsupported parameter names."""

    unknown = sorted((set(values) - allowed), key=str)
    if unknown:
        joined = ", ".join(map(str, unknown))
        raise CurveParameterError(f"unknown curve parameter(s): {joined}")


class BaseCurve(ABC):
    """Abstract interface implemented by every geometric curve."""

    name: ClassVar[str] = "Curve"

    @abstractmethod
    def evaluate(
        self, t: float | Sequence[float] | NDArray[np.floating[Any]]
    ) -> FloatArray:
        """Evaluate the curve and return positions with shape ``(N, 3)``."""

    @abstractmethod
    def parameters(self) -> dict[str, object]:
        """Return an independent, JSON-serialisable parameter dictionary."""

    @abstractmethod
    def update_parameters(self, values: Mapping[str, object]) -> None:
        """Atomically validate and apply a partial parameter dictionary."""

    def __call__(
        self, t: float | Sequence[float] | NDArray[np.floating[Any]]
    ) -> FloatArray:
        """Alias for :meth:`evaluate`."""

        return self.evaluate(t)

    def sample(self, sample_count: int = 200) -> FloatArray:
        """Return evenly parameterised samples, useful for previews."""

        if isinstance(sample_count, bool):
            raise CurveParameterError("sample_count must be an integer")
        try:
            count = int(sample_count)
        except (TypeError, ValueError, OverflowError) as exc:
            raise CurveParameterError("sample_count must be an integer") from exc
        if count != sample_count:
            raise CurveParameterError("sample_count must be an integer")
        if count < 2:
            raise CurveParameterError("sample_count must be at least 2")
        return self.evaluate(np.linspace(0.0, 1.0, count))
