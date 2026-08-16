"""Lissajous path geometry."""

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
class LissajousCurve(BaseCurve):
    """A planar Lissajous curve anchored at its initial sampled point."""

    start: FloatArray = field(default_factory=lambda: np.asarray(DEFAULT_START, dtype=float))
    width: float = 0.10
    height: float = 0.06
    frequency_x: float = 3.0
    frequency_y: float = 2.0
    phase: float = np.pi / 2.0
    loops: float = 1.0
    axis: str = "z"
    start_angle: float = 0.0
    reverse: bool = False

    name: ClassVar[str] = "Lissajous"

    def __post_init__(self) -> None:
        self.start = point3(self.start, "start")
        self.width = positive_float(self.width, "width")
        self.height = positive_float(self.height, "height")
        self.frequency_x = positive_float(self.frequency_x, "frequency_x")
        self.frequency_y = positive_float(self.frequency_y, "frequency_y")
        self.phase = finite_float(self.phase, "phase")
        self.loops = positive_float(self.loops, "loops")
        self.axis = axis_name(self.axis)
        self.start_angle = finite_float(self.start_angle, "start_angle")
        self.reverse = boolean(self.reverse, "reverse")

    @property
    def amplitude_x(self) -> float:
        """Amplitude along the first plane axis."""

        return self.width / 2.0

    @property
    def amplitude_y(self) -> float:
        """Amplitude along the second plane axis."""

        return self.height / 2.0

    def evaluate(
        self,
        t: float | Sequence[float] | NDArray[np.floating[Any]],
    ) -> FloatArray:
        u = curve_parameter(t, self.reverse)
        first, second = plane_basis(self.axis, self.start_angle)
        theta = 2.0 * np.pi * self.loops * u
        first_offset = self.amplitude_x * (
            np.sin(self.frequency_x * theta + self.phase) - np.sin(self.phase)
        )
        second_offset = self.amplitude_y * np.sin(self.frequency_y * theta)
        return self.start + first_offset[:, None] * first + second_offset[:, None] * second

    def parameters(self) -> dict[str, object]:
        return {
            "start": json_point(self.start),
            "width": float(self.width),
            "height": float(self.height),
            "frequency_x": float(self.frequency_x),
            "frequency_y": float(self.frequency_y),
            "phase": float(self.phase),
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
            "amplitude",
            "amplitude_x",
            "amplitude_y",
            "frequency",
            "frequency_x",
            "frequency_y",
            "phase",
            "phase_shift",
            "loops",
            "turns",
            "axis",
            "start_angle",
            "rotation",
            "reverse",
        }
        reject_unknown(values, allowed)
        start = self.start.copy()
        width = self.width
        height = self.height
        frequency_x = self.frequency_x
        frequency_y = self.frequency_y
        phase = self.phase
        loops = self.loops
        axis = self.axis
        start_angle = self.start_angle
        reverse = self.reverse

        start_value = values.get("start", values.get("start_position"))
        if start_value is not None:
            start = point3(start_value, "start")
        if "amplitude" in values:
            amplitude = positive_float(values["amplitude"], "amplitude")
            width = height = 2.0 * amplitude
        if "width" in values:
            width = positive_float(values["width"], "width")
        elif "amplitude_x" in values:
            width = 2.0 * positive_float(values["amplitude_x"], "amplitude_x")
        if "height" in values:
            height = positive_float(values["height"], "height")
        elif "amplitude_y" in values:
            height = 2.0 * positive_float(values["amplitude_y"], "amplitude_y")
        if "frequency" in values:
            frequency_x = frequency_y = positive_float(values["frequency"], "frequency")
        if "frequency_x" in values:
            frequency_x = positive_float(values["frequency_x"], "frequency_x")
        if "frequency_y" in values:
            frequency_y = positive_float(values["frequency_y"], "frequency_y")
        if "phase" in values or "phase_shift" in values:
            phase = finite_float(values.get("phase", values.get("phase_shift")), "phase")
        if "loops" in values or "turns" in values:
            loops = positive_float(values.get("loops", values.get("turns")), "loops")
        if "axis" in values:
            axis = axis_name(values["axis"])
        if "start_angle" in values or "rotation" in values:
            start_angle = finite_float(
                values.get("start_angle", values.get("rotation")), "start_angle"
            )
        if "reverse" in values:
            reverse = boolean(values["reverse"], "reverse")

        self.start = start
        self.width = width
        self.height = height
        self.frequency_x = frequency_x
        self.frequency_y = frequency_y
        self.phase = phase
        self.loops = loops
        self.axis = axis
        self.start_angle = start_angle
        self.reverse = reverse


__all__ = ["LissajousCurve"]
