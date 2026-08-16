"""Geometry library and factory for Trajectory Studio."""

from __future__ import annotations

import copy
import unicodedata
from collections import OrderedDict
from collections.abc import Mapping

from .base import BaseCurve, CurveParameterError, DEFAULT_START
from .bezier import (
    CONTROL_HEIGHT_M,
    RIGHT_DISTANCE_M,
    BezierCurve,
    CubicBezierCurve,
    default_bezier_control_points,
)
from .circle import CircleCurve
from .custom import (
    CustomCurve,
    CustomExpressionCurve,
    ExpressionError,
    SafeExpression,
    SafeExpressionEvaluator,
    validate_expression,
)
from .ellipse import EllipseCurve
from .figure8 import Figure8Curve, FigureEightCurve
from .helix import HelixCurve
from .lissajous import LissajousCurve
from .spiral import SpiralCurve
from .spline import MultiPointSplineCurve, SplineCurve
from .wave import SineWaveCurve, WaveCurve


CURVE_TYPES: OrderedDict[str, type[BaseCurve]] = OrderedDict(
    (
        (CubicBezierCurve.name, CubicBezierCurve),
        (SplineCurve.name, SplineCurve),
        (CircleCurve.name, CircleCurve),
        (EllipseCurve.name, EllipseCurve),
        (SineWaveCurve.name, SineWaveCurve),
        (SpiralCurve.name, SpiralCurve),
        (HelixCurve.name, HelixCurve),
        (FigureEightCurve.name, FigureEightCurve),
        (LissajousCurve.name, LissajousCurve),
        (CustomCurve.name, CustomCurve),
    )
)
"""Ordered display-name-to-class mapping used by the curve selector."""


def _normalise_name(name: str) -> str:
    ascii_name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii")
    return "".join(character for character in ascii_name.lower() if character.isalnum())


_CURVE_ALIASES: dict[str, type[BaseCurve]] = {
    _normalise_name(display_name): curve_class
    for display_name, curve_class in CURVE_TYPES.items()
}
_CURVE_ALIASES.update(
    {
        "bezier": CubicBezierCurve,
        "beziercurve": CubicBezierCurve,
        "cubicbeziercurve": CubicBezierCurve,
        "spline": SplineCurve,
        "splinecurve": SplineCurve,
        "multipointsplinecurve": SplineCurve,
        "circlecurve": CircleCurve,
        "ellipsecurve": EllipseCurve,
        "wave": SineWaveCurve,
        "wavecurve": SineWaveCurve,
        "sine": SineWaveCurve,
        "sinewavecurve": SineWaveCurve,
        "spiralcurve": SpiralCurve,
        "helixcurve": HelixCurve,
        "figure8": FigureEightCurve,
        "figure8curve": FigureEightCurve,
        "figureeightcurve": FigureEightCurve,
        "lissajouscurve": LissajousCurve,
        "custom": CustomCurve,
        "customcurve": CustomCurve,
        "customexpression": CustomCurve,
        "customexpressioncurve": CustomCurve,
    }
)


def create_curve(
    name: str, parameters: Mapping[str, object] | None = None
) -> BaseCurve:
    """Create a curve from a display name or common class-name alias.

    Parameters are applied through the same validated update route used by the
    UI, ensuring loaded projects cannot create partially updated curve objects.
    """

    if not isinstance(name, str) or not name.strip():
        raise CurveParameterError("curve name must be a non-empty string")
    curve_class = _CURVE_ALIASES.get(_normalise_name(name))
    if curve_class is None:
        choices = ", ".join(CURVE_TYPES)
        raise CurveParameterError(f"unknown curve type '{name}'; choose one of: {choices}")
    curve = curve_class()
    if parameters is not None:
        if not isinstance(parameters, Mapping):
            raise CurveParameterError("curve parameters must be a mapping")
        curve.update_parameters(parameters)
    return curve


def curve_defaults() -> dict[str, dict[str, object]]:
    """Return fresh JSON-safe defaults for every registered curve type."""

    return {
        display_name: copy.deepcopy(curve_class().parameters())
        for display_name, curve_class in CURVE_TYPES.items()
    }


CURVE_DEFAULTS = curve_defaults()
"""JSON-serialisable default parameter mapping (call ``curve_defaults`` for a copy)."""

# Alternate registry names make the public API friendly to older project files.
CURVE_REGISTRY = CURVE_TYPES
DEFAULT_CURVE_PARAMETERS = CURVE_DEFAULTS


__all__ = [
    "BaseCurve",
    "BezierCurve",
    "CONTROL_HEIGHT_M",
    "CURVE_DEFAULTS",
    "CURVE_REGISTRY",
    "CURVE_TYPES",
    "CircleCurve",
    "CubicBezierCurve",
    "CurveParameterError",
    "CustomCurve",
    "CustomExpressionCurve",
    "DEFAULT_CURVE_PARAMETERS",
    "DEFAULT_START",
    "EllipseCurve",
    "ExpressionError",
    "Figure8Curve",
    "FigureEightCurve",
    "HelixCurve",
    "LissajousCurve",
    "MultiPointSplineCurve",
    "RIGHT_DISTANCE_M",
    "SafeExpression",
    "SafeExpressionEvaluator",
    "SineWaveCurve",
    "SpiralCurve",
    "SplineCurve",
    "WaveCurve",
    "create_curve",
    "curve_defaults",
    "default_bezier_control_points",
    "validate_expression",
]
