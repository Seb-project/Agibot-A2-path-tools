"""Circular path geometry."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np
from numpy.typing import NDArray

from .base import (
    DEFAULT_START,
    BaseCurve,
    FloatArray,
    axis_name,
    boolean,
    curve_parameter,
    finite_float,
    json_point,
    plane_basis,
    point3,
    positive_float,
    reject_unknown,
)


@dataclass
class CircleCurve(BaseCurve):
    """A circular path whose first point is explicitly anchored at ``start``."""

    start: FloatArray = field(default_factory=lambda: np.asarray(DEFAULT_START, dtype=float))
    radius: float = 0.05
    axis: str = "z"
    turns: float = 1.0
    start_angle: float = 0.0
    reverse: bool = False

    name: ClassVar[str] = "Circle"

    def __post_init__(self) -> None:
        self.start = point3(self.start, "start")
        self.radius = positive_float(self.radius, "radius")
        self.axis = axis_name(self.axis)
        self.turns = positive_float(self.turns, "turns")
        self.start_angle = finite_float(self.start_angle, "start_angle")
        self.reverse = boolean(self.reverse, "reverse")

    @property
    def center(self) -> FloatArray:
        """Circle centre derived from the anchored start point."""

        radial, _ = plane_basis(self.axis, self.start_angle)
        return self.start - self.radius * radial

    def evaluate(
        self,
        t: float | Sequence[float] | NDArray[np.floating[Any]],
    ) -> FloatArray:
        u = curve_parameter(t, self.reverse)
        radial, tangent = plane_basis(self.axis, self.start_angle)
        theta = 2.0 * np.pi * self.turns * u
        return (
            self.start
            + self.radius * (np.cos(theta) - 1.0)[:, None] * radial
            + self.radius * np.sin(theta)[:, None] * tangent
        )

    def parameters(self) -> dict[str, object]:
        return {
            "start": json_point(self.start),
            "radius": float(self.radius),
            "axis": self.axis,
            "turns": float(self.turns),
            "start_angle": float(self.start_angle),
            "reverse": self.reverse,
        }

    def update_parameters(self, values: Mapping[str, object]) -> None:
        allowed = {
            "start",
            "start_position",
            "center",
            "radius",
            "axis",
            "turns",
            "loops",
            "start_angle",
            "phase",
            "reverse",
        }
        reject_unknown(values, allowed)
        start = self.start.copy()
        radius = self.radius
        axis = self.axis
        turns = self.turns
        start_angle = self.start_angle
        reverse = self.reverse

        if "radius" in values:
            radius = positive_float(values["radius"], "radius")
        if "axis" in values:
            axis = axis_name(values["axis"])
        if "turns" in values or "loops" in values:
            turns = positive_float(values.get("turns", values.get("loops")), "turns")
        if "start_angle" in values or "phase" in values:
            start_angle = finite_float(
                values.get("start_angle", values.get("phase")), "start_angle"
            )
        start_value = values.get("start", values.get("start_position"))
        if start_value is not None:
            start = point3(start_value, "start")
        if "center" in values:
            center = point3(values["center"], "center")
            radial, _ = plane_basis(axis, start_angle)
            start = center + radius * radial
        if "reverse" in values:
            reverse = boolean(values["reverse"], "reverse")

        self.start = start
        self.radius = radius
        self.axis = axis
        self.turns = turns
        self.start_angle = start_angle
        self.reverse = reverse


__all__ = ["CircleCurve"]
