"""Cubic Bézier curve geometry."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from math import comb
from typing import Any, ClassVar

import numpy as np
from numpy.typing import NDArray

from .base import (
    DEFAULT_START,
    BaseCurve,
    FloatArray,
    boolean,
    control_point_array,
    curve_parameter,
    finite_float,
    json_point,
    point3,
    positive_float,
    reject_unknown,
)


RIGHT_DISTANCE_M = 0.05
CONTROL_HEIGHT_M = 0.02


def default_bezier_control_points(
    start: object = DEFAULT_START,
    right_distance: float = RIGHT_DISTANCE_M,
    control_height: float = CONTROL_HEIGHT_M,
) -> FloatArray:
    """Build the four control points for the specified default robot motion."""

    origin = point3(start, "start")
    distance = positive_float(right_distance, "right_distance")
    height = finite_float(control_height, "control_height")
    return np.vstack(
        (
            origin,
            origin + np.array([0.0, -distance / 3.0, height]),
            origin + np.array([0.0, -2.0 * distance / 3.0, height]),
            origin + np.array([0.0, -distance, 0.0]),
        )
    )


@dataclass
class CubicBezierCurve(BaseCurve):
    """A Bézier curve with a cubic default and four or more editable points."""

    control_points: FloatArray = field(default_factory=default_bezier_control_points)
    reverse: bool = False

    name: ClassVar[str] = "Cubic Bézier"

    def __post_init__(self) -> None:
        self.control_points = control_point_array(self.control_points, minimum=4)
        self.reverse = boolean(self.reverse, "reverse")

    @property
    def p0(self) -> FloatArray:
        """First control point (returned as a defensive copy)."""

        return self.control_points[0].copy()

    @p0.setter
    def p0(self, value: object) -> None:
        self._set_point(0, value)

    @property
    def p1(self) -> FloatArray:
        """Second control point (returned as a defensive copy)."""

        return self.control_points[1].copy()

    @p1.setter
    def p1(self, value: object) -> None:
        self._set_point(1, value)

    @property
    def p2(self) -> FloatArray:
        """Third control point (returned as a defensive copy)."""

        return self.control_points[2].copy()

    @p2.setter
    def p2(self, value: object) -> None:
        self._set_point(2, value)

    @property
    def p3(self) -> FloatArray:
        """Fourth control point (returned as a defensive copy)."""

        return self.control_points[3].copy()

    @p3.setter
    def p3(self, value: object) -> None:
        self._set_point(3, value)

    @property
    def start(self) -> FloatArray:
        """Curve start point."""

        return self.p0

    def _set_point(self, index: int, value: object) -> None:
        updated = self.control_points.copy()
        updated[index] = point3(value, f"p{index}")
        self.control_points = updated

    def set_control_points(self, points: object) -> None:
        """Replace the control polygon after validating its shape."""

        self.control_points = control_point_array(points, minimum=4)

    def evaluate(
        self,
        t: float | Sequence[float] | NDArray[np.floating[Any]],
    ) -> FloatArray:
        """Evaluate the Bernstein-polynomial equation for the current degree."""

        u = curve_parameter(t, self.reverse)[:, np.newaxis]
        one_minus_u = 1.0 - u
        degree = len(self.control_points) - 1
        result = np.zeros((len(u), 3), dtype=float)
        for index, point in enumerate(self.control_points):
            weight = (
                comb(degree, index)
                * one_minus_u ** (degree - index)
                * u**index
            )
            result += weight * point
        return result

    def parameters(self) -> dict[str, object]:
        return {
            "control_points": [json_point(point) for point in self.control_points],
            "reverse": self.reverse,
        }

    def update_parameters(self, values: Mapping[str, object]) -> None:
        """Update control points atomically.

        Besides ``control_points``, ``p0`` through ``p3`` are accepted for
        numeric editors.  ``start`` translates the complete curve, while the
        optional ``right_distance``/``control_height`` pair regenerates the
        documented default geometry.
        """

        allowed = {
            "control_points",
            "points",
            "p0",
            "p1",
            "p2",
            "p3",
            "start",
            "start_position",
            "right_distance",
            "distance",
            "control_height",
            "height",
            "reverse",
        }
        reject_unknown(values, allowed)
        points = self.control_points.copy()
        reverse = self.reverse

        if "control_points" in values or "points" in values:
            raw_points = values.get("control_points", values.get("points"))
            points = control_point_array(raw_points, minimum=4)

        for index in range(4):
            key = f"p{index}"
            if key in values:
                points[index] = point3(values[key], key)

        start_value = values.get("start", values.get("start_position"))
        distance_value = values.get("right_distance", values.get("distance"))
        height_value = values.get("control_height", values.get("height"))
        if distance_value is not None or height_value is not None:
            start = point3(start_value, "start") if start_value is not None else points[0]
            distance = (
                positive_float(distance_value, "right_distance")
                if distance_value is not None
                else RIGHT_DISTANCE_M
            )
            height = (
                finite_float(height_value, "control_height")
                if height_value is not None
                else CONTROL_HEIGHT_M
            )
            points = default_bezier_control_points(start, distance, height)
        elif start_value is not None:
            new_start = point3(start_value, "start")
            points = points + (new_start - points[0])

        if "reverse" in values:
            reverse = boolean(values["reverse"], "reverse")

        self.control_points = points
        self.reverse = reverse


# Concise backwards-compatible name used by exporters and older projects.
BezierCurve = CubicBezierCurve


__all__ = [
    "BezierCurve",
    "CONTROL_HEIGHT_M",
    "CubicBezierCurve",
    "RIGHT_DISTANCE_M",
    "default_bezier_control_points",
]
