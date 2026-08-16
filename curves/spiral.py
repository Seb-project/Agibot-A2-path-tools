"""Planar spiral path geometry."""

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
class SpiralCurve(BaseCurve):
    """An Archimedean spiral growing from ``initial_radius`` to ``radius``."""

    start: FloatArray = field(default_factory=lambda: np.asarray(DEFAULT_START, dtype=float))
    radius: float = 0.06
    turns: float = 2.0
    axis: str = "z"
    initial_radius: float = 0.0
    start_angle: float = 0.0
    reverse: bool = False

    name: ClassVar[str] = "Spiral"

    def __post_init__(self) -> None:
        self.start = point3(self.start, "start")
        self.radius = positive_float(self.radius, "radius", allow_zero=True)
        self.turns = positive_float(self.turns, "turns")
        self.axis = axis_name(self.axis)
        self.initial_radius = positive_float(
            self.initial_radius, "initial_radius", allow_zero=True
        )
        self.start_angle = finite_float(self.start_angle, "start_angle")
        self.reverse = boolean(self.reverse, "reverse")

    def evaluate(
        self,
        t: float | Sequence[float] | NDArray[np.floating[Any]],
    ) -> FloatArray:
        u = curve_parameter(t, self.reverse)
        first, second = plane_basis(self.axis, self.start_angle)
        radial_distance = self.initial_radius + (self.radius - self.initial_radius) * u
        theta = 2.0 * np.pi * self.turns * u
        first_offset = radial_distance * np.cos(theta) - self.initial_radius
        second_offset = radial_distance * np.sin(theta)
        return self.start + first_offset[:, None] * first + second_offset[:, None] * second

    def parameters(self) -> dict[str, object]:
        return {
            "start": json_point(self.start),
            "radius": float(self.radius),
            "turns": float(self.turns),
            "axis": self.axis,
            "initial_radius": float(self.initial_radius),
            "start_angle": float(self.start_angle),
            "reverse": self.reverse,
        }

    def update_parameters(self, values: Mapping[str, object]) -> None:
        allowed = {
            "start",
            "start_position",
            "radius",
            "final_radius",
            "turns",
            "loops",
            "axis",
            "initial_radius",
            "start_radius",
            "start_angle",
            "phase",
            "reverse",
        }
        reject_unknown(values, allowed)
        start = self.start.copy()
        radius = self.radius
        turns = self.turns
        axis = self.axis
        initial_radius = self.initial_radius
        start_angle = self.start_angle
        reverse = self.reverse

        start_value = values.get("start", values.get("start_position"))
        if start_value is not None:
            start = point3(start_value, "start")
        if "radius" in values or "final_radius" in values:
            radius = positive_float(
                values.get("radius", values.get("final_radius")), "radius", allow_zero=True
            )
        if "turns" in values or "loops" in values:
            turns = positive_float(values.get("turns", values.get("loops")), "turns")
        if "axis" in values:
            axis = axis_name(values["axis"])
        if "initial_radius" in values or "start_radius" in values:
            initial_radius = positive_float(
                values.get("initial_radius", values.get("start_radius")),
                "initial_radius",
                allow_zero=True,
            )
        if "start_angle" in values or "phase" in values:
            start_angle = finite_float(
                values.get("start_angle", values.get("phase")), "start_angle"
            )
        if "reverse" in values:
            reverse = boolean(values["reverse"], "reverse")

        self.start = start
        self.radius = radius
        self.turns = turns
        self.axis = axis
        self.initial_radius = initial_radius
        self.start_angle = start_angle
        self.reverse = reverse


__all__ = ["SpiralCurve"]
