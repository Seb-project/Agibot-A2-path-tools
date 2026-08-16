"""Non-GUI tests for geometric curve implementations."""

from __future__ import annotations

import numpy as np
import pytest

from curves import (
    CURVE_TYPES,
    CircleCurve,
    CubicBezierCurve,
    CurveParameterError,
    CustomCurve,
    EllipseCurve,
    ExpressionError,
    FigureEightCurve,
    HelixCurve,
    LissajousCurve,
    SpiralCurve,
    SplineCurve,
    create_curve,
)


def test_cubic_bezier_endpoints() -> None:
    curve = CubicBezierCurve()
    points = curve.evaluate(np.array([0.0, 1.0]))
    np.testing.assert_allclose(points[0], curve.control_points[0])
    np.testing.assert_allclose(points[-1], curve.control_points[-1])


def test_bezier_supports_additional_control_points() -> None:
    points = np.vstack(
        (CubicBezierCurve().control_points, np.array([[0.45, -0.22, 0.98]]))
    )
    curve = CubicBezierCurve(points)
    evaluated = curve.evaluate(np.linspace(0.0, 1.0, 17))
    assert evaluated.shape == (17, 3)
    np.testing.assert_allclose(evaluated[0], points[0])
    np.testing.assert_allclose(evaluated[-1], points[-1])
    with pytest.raises(CurveParameterError, match="at least 4"):
        curve.set_control_points(points[:3])


@pytest.mark.parametrize("curve_name", tuple(CURVE_TYPES))
def test_every_curve_output_shape_and_finiteness(curve_name: str) -> None:
    curve = create_curve(curve_name)
    points = curve.evaluate(np.linspace(0.0, 1.0, 37))
    assert points.shape == (37, 3)
    assert np.all(np.isfinite(points))


def test_default_bezier_matches_documented_robot_motion() -> None:
    points = CubicBezierCurve().control_points
    start = np.array([0.45, -0.15, 0.95])
    expected = np.vstack(
        (
            start,
            start + [0.0, -0.05 / 3.0, 0.02],
            start + [0.0, -2.0 * 0.05 / 3.0, 0.02],
            start + [0.0, -0.05, 0.0],
        )
    )
    np.testing.assert_allclose(points, expected)


def test_custom_expression_evaluates_allowed_math() -> None:
    curve = CustomCurve(
        start=np.array([1.0, 2.0, 3.0]),
        x_expression="x0 + t",
        y_expression="y0 - 2 * t",
        z_expression="z0 + sin(2 * pi * t)",
    )
    points = curve.evaluate(np.array([0.0, 0.25, 1.0]))
    np.testing.assert_allclose(points[:, 0], [1.0, 1.25, 2.0])
    np.testing.assert_allclose(points[:, 1], [2.0, 1.5, 0.0])
    np.testing.assert_allclose(points[:, 2], [3.0, 4.0, 3.0], atol=1e-12)


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os').system('echo unsafe')",
        "t.__class__",
        "[value for value in (1, 2)]",
        "open('/tmp/file')",
    ],
)
def test_custom_expression_rejects_unsafe_syntax(expression: str) -> None:
    with pytest.raises(ExpressionError):
        CustomCurve(x_expression=expression)


@pytest.mark.parametrize(
    "curve_class",
    (CircleCurve, EllipseCurve, SpiralCurve, HelixCurve, FigureEightCurve, LissajousCurve),
)
def test_analytic_curves_do_not_accept_a_no_op_closed_parameter(
    curve_class: type,
) -> None:
    curve = curve_class()
    assert not hasattr(curve, "closed")
    with pytest.raises(CurveParameterError, match="unknown curve parameter"):
        curve.update_parameters({"closed": False})


def test_spline_retains_functional_closed_parameter() -> None:
    curve = SplineCurve(closed=True)
    endpoints = curve.evaluate(np.array([0.0, 1.0]))
    assert curve.parameters()["closed"] is True
    np.testing.assert_allclose(endpoints[0], endpoints[-1], atol=1e-12)
