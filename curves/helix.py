"""Three-dimensional helical path geometry."""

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
    axis_vector,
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
class HelixCurve(BaseCurve):
    """A helix anchored at its first point and extending along ``axis``."""

    start: FloatArray = field(default_factory=lambda: np.asarray(DEFAULT_START, dtype=float))
    radius: float = 0.03
    height: float = 0.10
    turns: float = 3.0
    axis: str = "z"
    start_angle: float = 0.0
    reverse: bool = False

    name: ClassVar[str] = "Helix"

    def __post_init__(self) -> None:
        self.start = point3(self.start, "start")
        self.radius = positive_float(self.radius, "radius", allow_zero=True)
        self.height = finite_float(self.height, "height")
        self.turns = positive_float(self.turns, "turns")
        self.axis = axis_name(self.axis)
        self.start_angle = finite_float(self.start_angle, "start_angle")
        self.reverse = boolean(self.reverse, "reverse")

    @property
    def centerline_start(self) -> FloatArray:
        """Point on the helix centreline beside ``start``."""

        radial, _ = plane_basis(self.axis, self.start_angle)
        return self.start - self.radius * radial

    def evaluate(
        self,
        t: float | Sequence[float] | NDArray[np.floating[Any]],
    ) -> FloatArray:
        u = curve_parameter(t, self.reverse)
        longitudinal = axis_vector(self.axis)
        radial, tangent = plane_basis(self.axis, self.start_angle)
        theta = 2.0 * np.pi * self.turns * u
        return (
            self.start
            + self.radius * (np.cos(theta) - 1.0)[:, None] * radial
            + self.radius * np.sin(theta)[:, None] * tangent
            + (self.height * u)[:, None] * longitudinal
        )

    def parameters(self) -> dict[str, object]:
        return {
            "start": json_point(self.start),
            "radius": float(self.radius),
            "height": float(self.height),
            "turns": float(self.turns),
            "axis": self.axis,
            "start_angle": float(self.start_angle),
            "reverse": self.reverse,
        }

    def update_parameters(self, values: Mapping[str, object]) -> None:
        allowed = {
            "start",
            "start_position",
            "radius",
            "height",
            "distance",
            "turns",
            "loops",
            "axis",
            "start_angle",
            "phase",
            "reverse",
        }
        reject_unknown(values, allowed)
        start = self.start.copy()
        radius = self.radius
        height = self.height
        turns = self.turns
        axis = self.axis
        start_angle = self.start_angle
        reverse = self.reverse

        start_value = values.get("start", values.get("start_position"))
        if start_value is not None:
            start = point3(start_value, "start")
        if "radius" in values:
            radius = positive_float(values["radius"], "radius", allow_zero=True)
        if "height" in values or "distance" in values:
            height = finite_float(values.get("height", values.get("distance")), "height")
        if "turns" in values or "loops" in values:
            turns = positive_float(values.get("turns", values.get("loops")), "turns")
        if "axis" in values:
            axis = axis_name(values["axis"])
        if "start_angle" in values or "phase" in values:
            start_angle = finite_float(
                values.get("start_angle", values.get("phase")), "start_angle"
            )
        if "reverse" in values:
            reverse = boolean(values["reverse"], "reverse")

        self.start = start
        self.radius = radius
        self.height = height
        self.turns = turns
        self.axis = axis
        self.start_angle = start_angle
        self.reverse = reverse


__all__ = ["HelixCurve"]
