"""Figure-eight path geometry."""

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
class FigureEightCurve(BaseCurve):
    """A planar Gerono figure eight with configurable full extents."""

    start: FloatArray = field(default_factory=lambda: np.asarray(DEFAULT_START, dtype=float))
    width: float = 0.10
    height: float = 0.06
    loops: float = 1.0
    axis: str = "z"
    start_angle: float = 0.0
    reverse: bool = False

    name: ClassVar[str] = "Figure eight"

    def __post_init__(self) -> None:
        self.start = point3(self.start, "start")
        self.width = positive_float(self.width, "width")
        self.height = positive_float(self.height, "height")
        self.loops = positive_float(self.loops, "loops")
        self.axis = axis_name(self.axis)
        self.start_angle = finite_float(self.start_angle, "start_angle")
        self.reverse = boolean(self.reverse, "reverse")

    def evaluate(
        self,
        t: float | Sequence[float] | NDArray[np.floating[Any]],
    ) -> FloatArray:
        u = curve_parameter(t, self.reverse)
        first, second = plane_basis(self.axis, self.start_angle)
        theta = 2.0 * np.pi * self.loops * u
        first_offset = 0.5 * self.width * np.sin(theta)
        second_offset = 0.5 * self.height * np.sin(2.0 * theta)
        return self.start + first_offset[:, None] * first + second_offset[:, None] * second

    def parameters(self) -> dict[str, object]:
        return {
            "start": json_point(self.start),
            "width": float(self.width),
            "height": float(self.height),
            "loops": float(self.loops),
            "axis": self.axis,
            "start_angle": float(self.start_angle),
            "reverse": self.reverse,
        }

    def update_parameters(self, values: Mapping[str, object]) -> None:
        allowed = {
            "start",
            "start_position",
            "width",
            "height",
            "amplitude_x",
            "amplitude_y",
            "loops",
            "turns",
            "axis",
            "start_angle",
            "phase",
            "reverse",
        }
        reject_unknown(values, allowed)
        start = self.start.copy()
        width = self.width
        height = self.height
        loops = self.loops
        axis = self.axis
        start_angle = self.start_angle
        reverse = self.reverse

        start_value = values.get("start", values.get("start_position"))
        if start_value is not None:
            start = point3(start_value, "start")
        if "width" in values:
            width = positive_float(values["width"], "width")
        elif "amplitude_x" in values:
            width = 2.0 * positive_float(values["amplitude_x"], "amplitude_x")
        if "height" in values:
            height = positive_float(values["height"], "height")
        elif "amplitude_y" in values:
            height = 2.0 * positive_float(values["amplitude_y"], "amplitude_y")
        if "loops" in values or "turns" in values:
            loops = positive_float(values.get("loops", values.get("turns")), "loops")
        if "axis" in values:
            axis = axis_name(values["axis"])
        if "start_angle" in values or "phase" in values:
            start_angle = finite_float(
                values.get("start_angle", values.get("phase")), "start_angle"
            )
        if "reverse" in values:
            reverse = boolean(values["reverse"], "reverse")

        self.start = start
        self.width = width
        self.height = height
        self.loops = loops
        self.axis = axis
        self.start_angle = start_angle
        self.reverse = reverse


Figure8Curve = FigureEightCurve


__all__ = ["Figure8Curve", "FigureEightCurve"]
