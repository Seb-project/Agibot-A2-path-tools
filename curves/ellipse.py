"""Elliptical path geometry."""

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
class EllipseCurve(BaseCurve):
    """An ellipse with full ``width`` and ``height``, anchored at ``start``."""

    start: FloatArray = field(default_factory=lambda: np.asarray(DEFAULT_START, dtype=float))
    width: float = 0.10
    height: float = 0.05
    axis: str = "z"
    turns: float = 1.0
    start_angle: float = 0.0
    reverse: bool = False

    name: ClassVar[str] = "Ellipse"

    def __post_init__(self) -> None:
        self.start = point3(self.start, "start")
        self.width = positive_float(self.width, "width")
        self.height = positive_float(self.height, "height")
        self.axis = axis_name(self.axis)
        self.turns = positive_float(self.turns, "turns")
        self.start_angle = finite_float(self.start_angle, "start_angle")
        self.reverse = boolean(self.reverse, "reverse")

    @property
    def radius_x(self) -> float:
        """Semi-axis corresponding to ``width``."""

        return self.width / 2.0

    @property
    def radius_y(self) -> float:
        """Semi-axis corresponding to ``height``."""

        return self.height / 2.0

    @property
    def center(self) -> FloatArray:
        """Ellipse centre derived from its anchored first point."""

        first, _ = plane_basis(self.axis, self.start_angle)
        return self.start - self.radius_x * first

    def evaluate(
        self,
        t: float | Sequence[float] | NDArray[np.floating[Any]],
    ) -> FloatArray:
        u = curve_parameter(t, self.reverse)
        first, second = plane_basis(self.axis, self.start_angle)
        theta = 2.0 * np.pi * self.turns * u
        return (
            self.start
            + self.radius_x * (np.cos(theta) - 1.0)[:, None] * first
            + self.radius_y * np.sin(theta)[:, None] * second
        )

    def parameters(self) -> dict[str, object]:
        return {
            "start": json_point(self.start),
            "width": float(self.width),
            "height": float(self.height),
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
            "width",
            "height",
            "radius_x",
            "radius_y",
            "major_radius",
            "minor_radius",
            "axis",
            "turns",
            "loops",
            "start_angle",
            "phase",
            "reverse",
        }
        reject_unknown(values, allowed)
        start = self.start.copy()
        width = self.width
        height = self.height
        axis = self.axis
        turns = self.turns
        start_angle = self.start_angle
        reverse = self.reverse

        if "width" in values:
            width = positive_float(values["width"], "width")
        elif "radius_x" in values or "major_radius" in values:
            radius = values.get("radius_x", values.get("major_radius"))
            width = 2.0 * positive_float(radius, "radius_x")
        if "height" in values:
            height = positive_float(values["height"], "height")
        elif "radius_y" in values or "minor_radius" in values:
            radius = values.get("radius_y", values.get("minor_radius"))
            height = 2.0 * positive_float(radius, "radius_y")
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
            first, _ = plane_basis(axis, start_angle)
            start = center + (width / 2.0) * first
        if "reverse" in values:
            reverse = boolean(values["reverse"], "reverse")

        self.start = start
        self.width = width
        self.height = height
        self.axis = axis
        self.turns = turns
        self.start_angle = start_angle
        self.reverse = reverse


__all__ = ["EllipseCurve"]
