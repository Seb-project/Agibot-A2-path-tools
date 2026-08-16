"""Sinusoidal travelling path."""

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
    CurveParameterError,
    axis_name,
    axis_vector,
    boolean,
    curve_parameter,
    finite_float,
    json_point,
    point3,
    positive_float,
    reject_unknown,
)


@dataclass
class SineWaveCurve(BaseCurve):
    """A sine wave progressing ``distance`` along one Cartesian axis."""

    start: FloatArray = field(default_factory=lambda: np.asarray(DEFAULT_START, dtype=float))
    distance: float = 0.10
    amplitude: float = 0.02
    frequency: float = 2.0
    axis: str = "y"
    wave_axis: str = "z"
    phase: float = 0.0
    reverse: bool = False

    name: ClassVar[str] = "Sine wave"

    def __post_init__(self) -> None:
        self.start = point3(self.start, "start")
        self.distance = finite_float(self.distance, "distance")
        self.amplitude = finite_float(self.amplitude, "amplitude")
        self.frequency = positive_float(self.frequency, "frequency", allow_zero=True)
        self.axis = axis_name(self.axis)
        self.wave_axis = axis_name(self.wave_axis, "wave_axis")
        self.phase = finite_float(self.phase, "phase")
        self.reverse = boolean(self.reverse, "reverse")
        self._validate_axes(self.axis, self.wave_axis)

    @staticmethod
    def _validate_axes(axis: str, wave_axis: str) -> None:
        if axis[-1] == wave_axis[-1]:
            raise CurveParameterError("wave_axis must be perpendicular to axis")

    def evaluate(
        self,
        t: float | Sequence[float] | NDArray[np.floating[Any]],
    ) -> FloatArray:
        u = curve_parameter(t, self.reverse)
        travel = axis_vector(self.axis)
        transverse = axis_vector(self.wave_axis)
        angle = 2.0 * np.pi * self.frequency * u + self.phase
        offset = self.amplitude * (np.sin(angle) - np.sin(self.phase))
        return self.start + (self.distance * u)[:, None] * travel + offset[:, None] * transverse

    def parameters(self) -> dict[str, object]:
        return {
            "start": json_point(self.start),
            "distance": float(self.distance),
            "amplitude": float(self.amplitude),
            "frequency": float(self.frequency),
            "axis": self.axis,
            "wave_axis": self.wave_axis,
            "phase": float(self.phase),
            "reverse": self.reverse,
        }

    def update_parameters(self, values: Mapping[str, object]) -> None:
        allowed = {
            "start",
            "start_position",
            "distance",
            "width",
            "amplitude",
            "height",
            "frequency",
            "loops",
            "axis",
            "travel_axis",
            "wave_axis",
            "amplitude_axis",
            "phase",
            "reverse",
        }
        reject_unknown(values, allowed)
        start = self.start.copy()
        distance = self.distance
        amplitude = self.amplitude
        frequency = self.frequency
        axis = self.axis
        wave_axis = self.wave_axis
        phase = self.phase
        reverse = self.reverse

        start_value = values.get("start", values.get("start_position"))
        if start_value is not None:
            start = point3(start_value, "start")
        if "distance" in values or "width" in values:
            distance = finite_float(values.get("distance", values.get("width")), "distance")
        if "amplitude" in values or "height" in values:
            amplitude = finite_float(values.get("amplitude", values.get("height")), "amplitude")
        if "frequency" in values or "loops" in values:
            frequency = positive_float(
                values.get("frequency", values.get("loops")), "frequency", allow_zero=True
            )
        if "axis" in values or "travel_axis" in values:
            axis = axis_name(values.get("axis", values.get("travel_axis")))
        if "wave_axis" in values or "amplitude_axis" in values:
            wave_axis = axis_name(
                values.get("wave_axis", values.get("amplitude_axis")), "wave_axis"
            )
        self._validate_axes(axis, wave_axis)
        if "phase" in values:
            phase = finite_float(values["phase"], "phase")
        if "reverse" in values:
            reverse = boolean(values["reverse"], "reverse")

        self.start = start
        self.distance = distance
        self.amplitude = amplitude
        self.frequency = frequency
        self.axis = axis
        self.wave_axis = wave_axis
        self.phase = phase
        self.reverse = reverse


WaveCurve = SineWaveCurve


__all__ = ["SineWaveCurve", "WaveCurve"]
