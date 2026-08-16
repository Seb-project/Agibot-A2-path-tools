"""Smooth interpolation through an editable sequence of 3D points."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np
from numpy.typing import NDArray

try:  # SciPy is a project dependency; this fallback keeps geometry importable.
    from scipy.interpolate import CubicSpline as _CubicSpline
except ImportError:  # pragma: no cover - exercised only in incomplete installs
    _CubicSpline = None  # type: ignore[assignment]

from .base import (
    DEFAULT_START,
    BaseCurve,
    FloatArray,
    boolean,
    control_point_array,
    curve_parameter,
    json_point,
    point3,
    reject_unknown,
)


def default_spline_control_points() -> FloatArray:
    """Return a gentle, immediately visible four-point robot path."""

    start = np.asarray(DEFAULT_START, dtype=float)
    return np.vstack(
        (
            start,
            start + np.array([0.02, -0.03, 0.02]),
            start + np.array([-0.01, -0.07, 0.03]),
            start + np.array([0.0, -0.10, 0.0]),
        )
    )


@dataclass
class SplineCurve(BaseCurve):
    """A chord-length-parameterised cubic spline through two or more points.

    Repeated adjacent points are safely collapsed for interpolation while the
    user's original editable point array is retained.
    """

    control_points: FloatArray = field(default_factory=default_spline_control_points)
    closed: bool = False
    reverse: bool = False

    name: ClassVar[str] = "Multi-point spline"

    def __post_init__(self) -> None:
        self.control_points = control_point_array(self.control_points, minimum=2)
        self.closed = boolean(self.closed, "closed")
        self.reverse = boolean(self.reverse, "reverse")

    @property
    def points(self) -> FloatArray:
        """Control points as a defensive copy."""

        return self.control_points.copy()

    @points.setter
    def points(self, value: object) -> None:
        self.control_points = control_point_array(value, minimum=2)

    @property
    def start(self) -> FloatArray:
        """First interpolation point."""

        return self.control_points[0].copy()

    def set_control_points(self, points: object) -> None:
        """Replace the interpolation points."""

        self.control_points = control_point_array(points, minimum=2)

    @staticmethod
    def _without_adjacent_duplicates(points: FloatArray) -> FloatArray:
        if len(points) < 2:
            return points.copy()
        keep = np.concatenate(([True], np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-12))
        return points[keep]

    @staticmethod
    def _linear_interpolation(knots: FloatArray, points: FloatArray, t: FloatArray) -> FloatArray:
        return np.column_stack(
            [np.interp(t, knots, points[:, dimension]) for dimension in range(3)]
        )

    def evaluate(
        self,
        t: float | Sequence[float] | NDArray[np.floating[Any]],
    ) -> FloatArray:
        u = curve_parameter(t, self.reverse)
        if u.size == 0:
            return np.empty((0, 3), dtype=float)

        points = self._without_adjacent_duplicates(self.control_points)
        if self.closed and len(points) > 1 and np.linalg.norm(points[-1] - points[0]) <= 1e-12:
            points = points[:-1]
        if len(points) == 1:
            return np.repeat(points, len(u), axis=0)

        if self.closed:
            cyclic_points = np.vstack((points, points[0]))
            distances = np.linalg.norm(np.diff(cyclic_points, axis=0), axis=1)
            # A repeated non-adjacent point can create a zero closing segment.
            keep_segment = distances > 1e-12
            if not np.all(keep_segment):
                retained = [cyclic_points[0]]
                for index, keep in enumerate(keep_segment):
                    if keep:
                        retained.append(cyclic_points[index + 1])
                cyclic_points = np.asarray(retained, dtype=float)
                distances = np.linalg.norm(np.diff(cyclic_points, axis=0), axis=1)
            if len(cyclic_points) < 3 or np.sum(distances) <= 1e-12:
                return np.repeat(cyclic_points[:1], len(u), axis=0)
            knots = np.concatenate(([0.0], np.cumsum(distances)))
            knots /= knots[-1]
            if _CubicSpline is not None and len(cyclic_points) >= 4:
                spline = _CubicSpline(knots, cyclic_points, axis=0, bc_type="periodic")
                return np.asarray(spline(u), dtype=float)
            return self._linear_interpolation(knots, cyclic_points, u)

        distances = np.linalg.norm(np.diff(points, axis=0), axis=1)
        knots = np.concatenate(([0.0], np.cumsum(distances)))
        if knots[-1] <= 1e-12:
            return np.repeat(points[:1], len(u), axis=0)
        knots /= knots[-1]
        if _CubicSpline is not None and len(points) >= 3:
            spline = _CubicSpline(knots, points, axis=0, bc_type="natural")
            return np.asarray(spline(u), dtype=float)
        return self._linear_interpolation(knots, points, u)

    def parameters(self) -> dict[str, object]:
        return {
            "control_points": [json_point(point) for point in self.control_points],
            "closed": self.closed,
            "reverse": self.reverse,
        }

    def update_parameters(self, values: Mapping[str, object]) -> None:
        allowed = {
            "control_points",
            "points",
            "start",
            "start_position",
            "closed",
            "reverse",
        }
        reject_unknown(values, allowed)
        points = self.control_points.copy()
        closed = self.closed
        reverse = self.reverse
        if "control_points" in values or "points" in values:
            raw_points = values.get("control_points", values.get("points"))
            points = control_point_array(raw_points, minimum=2)
        start_value = values.get("start", values.get("start_position"))
        if start_value is not None:
            new_start = point3(start_value, "start")
            points = points + (new_start - points[0])
        if "closed" in values:
            closed = boolean(values["closed"], "closed")
        if "reverse" in values:
            reverse = boolean(values["reverse"], "reverse")

        self.control_points = points
        self.closed = closed
        self.reverse = reverse


MultiPointSplineCurve = SplineCurve


__all__ = ["MultiPointSplineCurve", "SplineCurve", "default_spline_control_points"]
