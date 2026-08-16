"""Generate standalone, GUI-independent Python trajectory files."""

from __future__ import annotations

import ast
import keyword
import math
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from curves import (
    CircleCurve,
    CubicBezierCurve,
    EllipseCurve,
    FigureEightCurve,
    HelixCurve,
    LissajousCurve,
    SineWaveCurve,
    SpiralCurve,
)
from curves.base import axis_vector, plane_basis
from curves.custom import ExpressionError, SafeExpression

from .csv_export import (
    Pathish,
    TrajectoryExportError,
    _normalise_export_arguments,
    trajectory_arrays,
)


class ExpressionValidationError(ValueError):
    """Raised when a custom trajectory expression is not in the safe subset."""


_GENERATED_MODULE_NAMES = frozenset(
    {
        "AMPLITUDE",
        "AXIS",
        "CLOSED",
        "COEFFICIENTS",
        "CONTROL_POINTS",
        "CURVE_TYPE",
        "DISTANCE",
        "DEGREE",
        "DURATION_S",
        "FIRST",
        "FREQUENCY",
        "FREQUENCY_X",
        "FREQUENCY_Y",
        "HEIGHT",
        "INITIAL_RADIUS",
        "LOOPS",
        "LONGITUDINAL",
        "NORMALIZED_TIME",
        "PHASE",
        "POSITIONS",
        "RADIAL",
        "RADIUS",
        "REVERSE",
        "SAMPLE_COUNT",
        "SECOND",
        "START",
        "START_ANGLE",
        "START_POSITION",
        "T",
        "TANGENT",
        "TIME_S",
        "TRANSVERSE",
        "TRAVEL",
        "TRAVEL_AXIS",
        "TURNS",
        "WAVE_AXIS",
        "WIDTH",
        "X_EXPRESSION",
        "Y_EXPRESSION",
        "Z_EXPRESSION",
        "ValueError",
        "float",
        "np",
        "path_at_time",
        "range",
    }
)


def _safe_expression(expression: str) -> SafeExpression:
    """Compile with the exact validator used by the interactive curve editor."""

    try:
        return SafeExpression(expression)
    except ExpressionError as exc:
        raise ExpressionValidationError(str(exc)) from exc


class _FloatLiteralTransformer(ast.NodeTransformer):
    """Give generated expressions the editor's floating-point semantics.

    ``SafeExpression`` converts constants to floats before arithmetic.  Rendering
    validated integer literals unchanged would instead let standalone files
    construct arbitrarily large Python integers with nested powers.  Converting
    numeric literals here keeps preview and export consistent and resource-safe.
    """

    def visit_Constant(self, node: ast.Constant) -> ast.AST:
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            return node
        return ast.copy_location(ast.Constant(value=float(node.value)), node)


def validate_custom_expression(expression: str) -> str:
    """Validate one expression and return canonical, safe Python source.

    Attribute access, indexing, comprehensions, imports and arbitrary function
    calls are rejected.  Re-rendering the parsed tree also prevents source-code
    injection when the expression is embedded in a generated file.
    """

    _safe_expression(expression)
    tree = ast.parse(expression.strip(), mode="eval")
    transformed = _FloatLiteralTransformer().visit(tree)
    ast.fix_missing_locations(transformed)
    return ast.unparse(transformed.body)


def _normalise_expressions(
    expressions: Union[Mapping[str, str], Sequence[str]]
) -> Dict[str, str]:
    if isinstance(expressions, Mapping):
        result: Dict[str, str] = {}
        for axis in "xyz":
            value = expressions.get(axis)
            if value is None:
                value = expressions.get("%s_expression" % axis)
            if value is None:
                raise ExpressionValidationError(
                    "custom expressions are missing the %s expression" % axis.upper()
                )
            if not isinstance(value, str):
                raise ExpressionValidationError(
                    "the %s expression must be a string" % axis.upper()
                )
            result[axis] = value
        return result

    if isinstance(expressions, (str, bytes)):
        raise ExpressionValidationError(
            "custom expressions must contain exactly X, Y and Z expressions"
        )
    try:
        values = list(expressions)
    except TypeError as exc:
        raise ExpressionValidationError(
            "custom expressions must be a mapping or a sequence"
        ) from exc
    if len(values) != 3:
        raise ExpressionValidationError(
            "custom expressions must contain exactly X, Y and Z expressions"
        )
    result = {}
    for axis, value in zip("xyz", values):
        if not isinstance(value, str):
            raise ExpressionValidationError(
                "the %s expression must be a string" % axis.upper()
            )
        result[axis] = value
    return result


def validate_custom_expressions(
    expressions: Union[Mapping[str, str], Sequence[str]]
) -> Dict[str, str]:
    """Validate X/Y/Z expressions and return their canonical source."""

    values = _normalise_expressions(expressions)
    return {
        axis: validate_custom_expression(values[axis]) for axis in "xyz"
    }


def evaluate_custom_expression(
    expression: str,
    t: Any,
    start_position: Sequence[float] = (0.0, 0.0, 0.0),
) -> np.ndarray:
    """Safely evaluate one allowed expression without using ``eval``."""

    start = _validate_start_position(start_position)
    t_array = np.asarray(t, dtype=float)
    if not np.all(np.isfinite(t_array)):
        raise ValueError("t contains NaN or infinite values")
    program = _safe_expression(expression)
    names: Dict[str, Any] = {
        "t": t_array,
        "x0": start[0],
        "y0": start[1],
        "z0": start[2],
    }
    try:
        value = np.asarray(program.evaluate(names), dtype=float)
    except ExpressionError as exc:
        raise ValueError(str(exc)) from exc
    try:
        value = np.broadcast_to(value, t_array.shape)
    except ValueError as exc:
        raise ValueError(
            "expression result cannot be broadcast to the shape of t"
        ) from exc
    if not np.all(np.isfinite(value)):
        raise ValueError("expression produced NaN or infinite values")
    return value


def evaluate_custom_expressions(
    expressions: Union[Mapping[str, str], Sequence[str]],
    t: Any,
    start_position: Sequence[float] = (0.0, 0.0, 0.0),
) -> np.ndarray:
    """Safely evaluate X/Y/Z expressions and return an array ending in 3."""

    values = _normalise_expressions(expressions)
    coordinates = [
        evaluate_custom_expression(values[axis], t, start_position) for axis in "xyz"
    ]
    return np.stack(coordinates, axis=-1)


def _validate_start_position(start_position: Sequence[float]) -> np.ndarray:
    start = np.asarray(start_position, dtype=float)
    if start.shape != (3,):
        raise ValueError("start_position must contain exactly three coordinates")
    if not np.all(np.isfinite(start)):
        raise ValueError("start_position contains NaN or infinite values")
    return start


def _validate_generation_settings(
    duration_s: float, sample_count: int, function_name: str
) -> Tuple[float, int, str]:
    duration = float(duration_s)
    if not math.isfinite(duration) or duration <= 0.0:
        raise ValueError("duration_s must be a finite value greater than zero")
    if isinstance(sample_count, bool) or int(sample_count) != sample_count:
        raise ValueError("sample_count must be an integer")
    count = int(sample_count)
    if count < 2:
        raise ValueError("sample_count must be at least 2")
    if not isinstance(function_name, str) or not function_name.isidentifier():
        raise ValueError("function_name must be a valid Python identifier")
    if keyword.iskeyword(function_name):
        raise ValueError("function_name cannot be a Python keyword")
    if function_name in _GENERATED_MODULE_NAMES:
        raise ValueError(
            "function_name conflicts with a name used by the generated module"
        )
    return duration, count, function_name


def _number(value: float) -> str:
    number = float(value)
    if number == 0.0:
        return "0.0"
    return repr(number)


def _vector_literal(values: Sequence[float]) -> str:
    return "[" + ", ".join(_number(value) for value in values) + "]"


def _array_literal(array: np.ndarray, indent: str = "    ") -> str:
    values = np.asarray(array, dtype=float)
    if values.ndim == 1:
        return "[" + ", ".join(_number(value) for value in values) + "]"
    if values.ndim == 2:
        rows = [indent + _vector_literal(row) for row in values]
        return "[\n" + ",\n".join(rows) + "\n]"
    raise ValueError("only one- and two-dimensional arrays can be rendered")


def _sampling_arrays(
    duration_s: float,
    sample_count: int,
    progress_samples: Optional[Any] = None,
    time_samples: Optional[Any] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return curve progress, real time and normalised clock sample arrays."""

    if progress_samples is None:
        progress = np.linspace(0.0, 1.0, sample_count, dtype=float)
    else:
        progress = np.asarray(progress_samples, dtype=float)
        if progress.shape != (sample_count,):
            raise ValueError(
                "progress_samples must have shape (%d,)" % sample_count
            )
        if not np.all(np.isfinite(progress)):
            raise ValueError("progress_samples contain NaN or infinite values")
        if np.any((progress < -1e-12) | (progress > 1.0 + 1e-12)):
            raise ValueError("progress_samples must stay between 0 and 1")
        progress = np.clip(progress, 0.0, 1.0)

    if time_samples is None:
        raw_time_s = np.linspace(0.0, duration_s, sample_count, dtype=float)
    else:
        raw_time_s = np.asarray(time_samples, dtype=float)
        if raw_time_s.shape != (sample_count,):
            raise ValueError("time_samples must have shape (%d,)" % sample_count)
        if not np.all(np.isfinite(raw_time_s)):
            raise ValueError("time_samples contain NaN or infinite values")
        if sample_count > 1 and np.any(np.diff(raw_time_s) <= 0.0):
            raise ValueError("time_samples must be strictly increasing")

    elapsed = raw_time_s - raw_time_s[0]
    span = float(elapsed[-1]) if sample_count > 1 else 0.0
    if time_samples is not None and not math.isclose(
        span, duration_s, rel_tol=1e-9, abs_tol=0.0
    ):
        raise ValueError(
            "duration_s must match the span of time_samples "
            "(%s seconds)" % _number(span)
        )
    normalized_time = (
        elapsed / span if span > 0.0 else np.zeros(sample_count, dtype=float)
    )
    return progress, elapsed, normalized_time


def _module_header(description: str) -> str:
    return (
        "#!/usr/bin/env python3\n"
        '"""%s\n\nGenerated by Trajectory Studio.\n"""\n\n'
        "from __future__ import annotations\n\n"
        "import numpy as np\n\n" % description
    )


def generate_sampled_python(
    trajectory: Any,
    *,
    function_name: str = "path",
) -> str:
    """Return standalone source containing samples and interpolation helpers."""

    arrays = trajectory_arrays(trajectory)
    _, _, function_name = _validate_generation_settings(
        max(float(arrays.time_s[-1] - arrays.time_s[0]), 1.0),
        max(arrays.sample_count, 2),
        function_name,
    )
    progress = np.asarray(arrays.t, dtype=float)
    if np.any((progress < -1e-12) | (progress > 1.0 + 1e-12)):
        raise TrajectoryExportError("t values must stay between 0 and 1")
    if arrays.sample_count > 1 and np.any(np.diff(progress) < -1e-12):
        raise TrajectoryExportError("t values must be monotonically non-decreasing")
    progress = np.clip(progress, 0.0, 1.0)
    elapsed = arrays.time_s - arrays.time_s[0]

    source = _module_header("Standalone sampled Cartesian trajectory.")
    source += "T = np.array(%s, dtype=float)\n" % _array_literal(progress)
    source += "TIME_S = np.array(%s, dtype=float)\n" % _array_literal(elapsed)
    duration = float(elapsed[-1]) if arrays.sample_count > 1 else 0.0
    normalized_time = (
        elapsed / duration
        if duration > 0.0
        else np.zeros(arrays.sample_count, dtype=float)
    )
    source += "NORMALIZED_TIME = np.array(%s, dtype=float)\n" % _array_literal(
        normalized_time
    )
    source += "DURATION_S = %s\n" % _number(duration)
    source += "SAMPLE_COUNT = %d\n" % arrays.sample_count
    source += "POSITIONS = np.array(%s, dtype=float)\n\n" % _array_literal(
        arrays.position
    )
    source += (
        "def %s(t):\n"
        '    """Interpolate the sampled path at normalised time 0 <= t <= 1."""\n'
        "    t_array = np.asarray(t, dtype=float)\n"
        "    if not np.all(np.isfinite(t_array)):\n"
        "        raise ValueError(\"t must contain only finite values\")\n"
        "    if np.any((t_array < 0.0) | (t_array > 1.0)):\n"
        "        raise ValueError(\"t must be between 0 and 1\")\n"
        "    flat_t = t_array.reshape(-1)\n"
        "    result = np.column_stack([\n"
        "        np.interp(flat_t, T, POSITIONS[:, axis])\n"
        "        for axis in range(3)\n"
        "    ])\n"
        "    if t_array.ndim == 0:\n"
        "        return result[0]\n"
        "    return result.reshape(t_array.shape + (3,))\n\n"
        "def path_at_time(time_s):\n"
        '    """Interpolate the sampled path at elapsed time in seconds."""\n'
        "    time_array = np.asarray(time_s, dtype=float)\n"
        "    if not np.all(np.isfinite(time_array)):\n"
        "        raise ValueError(\"time_s must contain only finite values\")\n"
        "    if np.any((time_array < TIME_S[0]) | (time_array > TIME_S[-1])):\n"
        "        raise ValueError(\"time_s is outside the sampled duration\")\n"
        "    flat_time = time_array.reshape(-1)\n"
        "    result = np.column_stack([\n"
        "        np.interp(flat_time, TIME_S, POSITIONS[:, axis])\n"
        "        for axis in range(3)\n"
        "    ])\n"
        "    if time_array.ndim == 0:\n"
        "        return result[0]\n"
        "    return result.reshape(time_array.shape + (3,))\n"
    ) % function_name
    compile(source, "<sampled trajectory export>", "exec")
    return source


_ANALYTIC_CURVE_TYPES = (
    CircleCurve,
    EllipseCurve,
    SineWaveCurve,
    SpiralCurve,
    HelixCurve,
    FigureEightCurve,
    LissajousCurve,
)


def _analytic_definition(curve: Any) -> Tuple[str, Sequence[str], str]:
    """Return readable constants and a trusted NumPy formula for a built-in curve."""

    start = np.asarray(curve.start, dtype=float)
    common = [
        "START = np.array(%s, dtype=float)" % _vector_literal(start),
        "REVERSE = %r" % bool(curve.reverse),
    ]

    if isinstance(curve, CircleCurve):
        first, second = plane_basis(curve.axis, curve.start_angle)
        constants = common + [
            "RADIUS = %s" % _number(curve.radius),
            "TURNS = %s" % _number(curve.turns),
            "AXIS = %r" % curve.axis,
            "START_ANGLE = %s" % _number(curve.start_angle),
            "FIRST = np.array(%s, dtype=float)" % _vector_literal(first),
            "SECOND = np.array(%s, dtype=float)" % _vector_literal(second),
        ]
        body = (
            "    theta = 2.0 * np.pi * TURNS * u\n"
            "    first_offset = RADIUS * (np.cos(theta) - 1.0)\n"
            "    second_offset = RADIUS * np.sin(theta)\n"
            "    return START + first_offset[..., None] * FIRST + second_offset[..., None] * SECOND\n"
        )
        return "circular", constants, body

    if isinstance(curve, EllipseCurve):
        first, second = plane_basis(curve.axis, curve.start_angle)
        constants = common + [
            "WIDTH = %s" % _number(curve.width),
            "HEIGHT = %s" % _number(curve.height),
            "TURNS = %s" % _number(curve.turns),
            "AXIS = %r" % curve.axis,
            "START_ANGLE = %s" % _number(curve.start_angle),
            "FIRST = np.array(%s, dtype=float)" % _vector_literal(first),
            "SECOND = np.array(%s, dtype=float)" % _vector_literal(second),
        ]
        body = (
            "    theta = 2.0 * np.pi * TURNS * u\n"
            "    first_offset = 0.5 * WIDTH * (np.cos(theta) - 1.0)\n"
            "    second_offset = 0.5 * HEIGHT * np.sin(theta)\n"
            "    return START + first_offset[..., None] * FIRST + second_offset[..., None] * SECOND\n"
        )
        return "elliptical", constants, body

    if isinstance(curve, SineWaveCurve):
        travel = axis_vector(curve.axis)
        transverse = axis_vector(curve.wave_axis)
        constants = common + [
            "DISTANCE = %s" % _number(curve.distance),
            "AMPLITUDE = %s" % _number(curve.amplitude),
            "FREQUENCY = %s" % _number(curve.frequency),
            "PHASE = %s" % _number(curve.phase),
            "TRAVEL_AXIS = %r" % curve.axis,
            "WAVE_AXIS = %r" % curve.wave_axis,
            "TRAVEL = np.array(%s, dtype=float)" % _vector_literal(travel),
            "TRANSVERSE = np.array(%s, dtype=float)" % _vector_literal(transverse),
        ]
        body = (
            "    angle = 2.0 * np.pi * FREQUENCY * u + PHASE\n"
            "    offset = AMPLITUDE * (np.sin(angle) - np.sin(PHASE))\n"
            "    return START + (DISTANCE * u)[..., None] * TRAVEL + offset[..., None] * TRANSVERSE\n"
        )
        return "sinusoidal", constants, body

    if isinstance(curve, SpiralCurve):
        first, second = plane_basis(curve.axis, curve.start_angle)
        constants = common + [
            "RADIUS = %s" % _number(curve.radius),
            "INITIAL_RADIUS = %s" % _number(curve.initial_radius),
            "TURNS = %s" % _number(curve.turns),
            "AXIS = %r" % curve.axis,
            "START_ANGLE = %s" % _number(curve.start_angle),
            "FIRST = np.array(%s, dtype=float)" % _vector_literal(first),
            "SECOND = np.array(%s, dtype=float)" % _vector_literal(second),
        ]
        body = (
            "    radial_distance = INITIAL_RADIUS + (RADIUS - INITIAL_RADIUS) * u\n"
            "    theta = 2.0 * np.pi * TURNS * u\n"
            "    first_offset = radial_distance * np.cos(theta) - INITIAL_RADIUS\n"
            "    second_offset = radial_distance * np.sin(theta)\n"
            "    return START + first_offset[..., None] * FIRST + second_offset[..., None] * SECOND\n"
        )
        return "Archimedean spiral", constants, body

    if isinstance(curve, HelixCurve):
        longitudinal = axis_vector(curve.axis)
        radial, tangent = plane_basis(curve.axis, curve.start_angle)
        constants = common + [
            "RADIUS = %s" % _number(curve.radius),
            "HEIGHT = %s" % _number(curve.height),
            "TURNS = %s" % _number(curve.turns),
            "AXIS = %r" % curve.axis,
            "START_ANGLE = %s" % _number(curve.start_angle),
            "LONGITUDINAL = np.array(%s, dtype=float)" % _vector_literal(longitudinal),
            "RADIAL = np.array(%s, dtype=float)" % _vector_literal(radial),
            "TANGENT = np.array(%s, dtype=float)" % _vector_literal(tangent),
        ]
        body = (
            "    theta = 2.0 * np.pi * TURNS * u\n"
            "    radial_offset = RADIUS * (np.cos(theta) - 1.0)\n"
            "    tangent_offset = RADIUS * np.sin(theta)\n"
            "    return (START + radial_offset[..., None] * RADIAL\n"
            "            + tangent_offset[..., None] * TANGENT\n"
            "            + (HEIGHT * u)[..., None] * LONGITUDINAL)\n"
        )
        return "helical", constants, body

    if isinstance(curve, FigureEightCurve):
        first, second = plane_basis(curve.axis, curve.start_angle)
        constants = common + [
            "WIDTH = %s" % _number(curve.width),
            "HEIGHT = %s" % _number(curve.height),
            "LOOPS = %s" % _number(curve.loops),
            "AXIS = %r" % curve.axis,
            "START_ANGLE = %s" % _number(curve.start_angle),
            "FIRST = np.array(%s, dtype=float)" % _vector_literal(first),
            "SECOND = np.array(%s, dtype=float)" % _vector_literal(second),
        ]
        body = (
            "    theta = 2.0 * np.pi * LOOPS * u\n"
            "    first_offset = 0.5 * WIDTH * np.sin(theta)\n"
            "    second_offset = 0.5 * HEIGHT * np.sin(2.0 * theta)\n"
            "    return START + first_offset[..., None] * FIRST + second_offset[..., None] * SECOND\n"
        )
        return "figure-eight", constants, body

    if isinstance(curve, LissajousCurve):
        first, second = plane_basis(curve.axis, curve.start_angle)
        constants = common + [
            "WIDTH = %s" % _number(curve.width),
            "HEIGHT = %s" % _number(curve.height),
            "FREQUENCY_X = %s" % _number(curve.frequency_x),
            "FREQUENCY_Y = %s" % _number(curve.frequency_y),
            "PHASE = %s" % _number(curve.phase),
            "LOOPS = %s" % _number(curve.loops),
            "AXIS = %r" % curve.axis,
            "START_ANGLE = %s" % _number(curve.start_angle),
            "FIRST = np.array(%s, dtype=float)" % _vector_literal(first),
            "SECOND = np.array(%s, dtype=float)" % _vector_literal(second),
        ]
        body = (
            "    theta = 2.0 * np.pi * LOOPS * u\n"
            "    first_offset = 0.5 * WIDTH * (np.sin(FREQUENCY_X * theta + PHASE) - np.sin(PHASE))\n"
            "    second_offset = 0.5 * HEIGHT * np.sin(FREQUENCY_Y * theta)\n"
            "    return START + first_offset[..., None] * FIRST + second_offset[..., None] * SECOND\n"
        )
        return "Lissajous", constants, body

    raise TypeError("curve is not a supported built-in analytic curve")


def generate_analytic_python(
    curve: Any,
    *,
    duration_s: float = 5.0,
    sample_count: int = 200,
    function_name: str = "path",
    progress_samples: Optional[Any] = None,
    time_samples: Optional[Any] = None,
) -> str:
    """Return readable standalone source for a built-in analytic curve."""

    if not isinstance(curve, _ANALYTIC_CURVE_TYPES):
        raise TypeError("curve is not a supported built-in analytic curve")
    duration, count, function_name = _validate_generation_settings(
        duration_s, sample_count, function_name
    )
    progress, time_s, normalized_time = _sampling_arrays(
        duration, count, progress_samples, time_samples
    )
    description, constants, formula = _analytic_definition(curve)

    source = _module_header("Standalone %s Cartesian trajectory." % description)
    source += "CURVE_TYPE = %r\n" % type(curve).__name__
    source += "\n".join(constants) + "\n"
    source += "DURATION_S = %s\n" % _number(duration)
    source += "SAMPLE_COUNT = %d\n\n" % count
    source += (
        "def %s(t):\n"
        '    """Evaluate the path for scalar or array-like normalised time."""\n'
        "    t = np.asarray(t, dtype=float)\n"
        "    if not np.all(np.isfinite(t)):\n"
        "        raise ValueError(\"t must contain only finite values\")\n"
        "    if np.any((t < 0.0) | (t > 1.0)):\n"
        "        raise ValueError(\"t must be between 0 and 1\")\n"
        "    u = 1.0 - t if REVERSE else t\n"
        "%s\n"
        "T = np.array(%s, dtype=float)\n"
        "TIME_S = np.array(%s, dtype=float)\n"
        "NORMALIZED_TIME = np.array(%s, dtype=float)\n"
        "POSITIONS = %s(T)\n\n"
        "def path_at_time(time_s):\n"
        '    """Evaluate the timed trajectory at elapsed time in seconds."""\n'
        "    time_array = np.asarray(time_s, dtype=float)\n"
        "    if not np.all(np.isfinite(time_array)):\n"
        "        raise ValueError(\"time_s must contain only finite values\")\n"
        "    if np.any((time_array < TIME_S[0]) | (time_array > TIME_S[-1])):\n"
        "        raise ValueError(\"time_s is outside the sampled duration\")\n"
        "    flat_time = time_array.reshape(-1)\n"
        "    progress = np.interp(flat_time, TIME_S, T)\n"
        "    result = %s(progress)\n"
        "    if time_array.ndim == 0:\n"
        "        return result[0]\n"
        "    return result.reshape(time_array.shape + (3,))\n"
    ) % (
        function_name,
        formula,
        _array_literal(progress),
        _array_literal(time_s),
        _array_literal(normalized_time),
        function_name,
        function_name,
    )
    compile(source, "<analytic trajectory export>", "exec")
    return source


def generate_custom_expression_python(
    expressions: Union[Mapping[str, str], Sequence[str]],
    *,
    start_position: Sequence[float] = (0.0, 0.0, 0.0),
    duration_s: float = 5.0,
    sample_count: int = 200,
    function_name: str = "path",
    reverse: bool = False,
    progress_samples: Optional[Any] = None,
    time_samples: Optional[Any] = None,
) -> str:
    """Return standalone source for safe, readable custom expressions.

    The expressions are parsed against a restrictive AST grammar and then
    embedded as ordinary arithmetic.  The generated file contains no ``eval``.
    """

    canonical = validate_custom_expressions(expressions)
    start = _validate_start_position(start_position)
    duration, count, function_name = _validate_generation_settings(
        duration_s, sample_count, function_name
    )
    progress, time_s, normalized_time = _sampling_arrays(
        duration, count, progress_samples, time_samples
    )
    # Validate with the same evaluator used by the editor before embedding the
    # expressions.  This turns divide-by-zero and domain failures into an export
    # error instead of creating a standalone module that fails while importing.
    evaluation_progress = 1.0 - progress if reverse else progress
    evaluate_custom_expressions(canonical, evaluation_progress, start)

    source = _module_header("Standalone custom-expression Cartesian trajectory.")
    source += "X_EXPRESSION = %r\n" % canonical["x"]
    source += "Y_EXPRESSION = %r\n" % canonical["y"]
    source += "Z_EXPRESSION = %r\n" % canonical["z"]
    source += "START_POSITION = np.array(%s, dtype=float)\n" % _vector_literal(start)
    source += "DURATION_S = %s\n" % _number(duration)
    source += "SAMPLE_COUNT = %d\n\n" % count
    source += "REVERSE = %r\n\n" % bool(reverse)
    source += (
        "def %s(t, start_position=START_POSITION):\n"
        '    """Evaluate the path for scalar or array-like normalised time."""\n'
        "    t = np.asarray(t, dtype=float)\n"
        "    if not np.all(np.isfinite(t)):\n"
        "        raise ValueError(\"t must contain only finite values\")\n"
        "    if np.any((t < 0.0) | (t > 1.0)):\n"
        "        raise ValueError(\"t must be between 0 and 1\")\n"
        "    if REVERSE:\n"
        "        t = 1.0 - t\n"
        "    start = np.asarray(start_position, dtype=float)\n"
        "    if start.shape != (3,) or not np.all(np.isfinite(start)):\n"
        "        raise ValueError(\"start_position must be three finite values\")\n"
        "    x0, y0, z0 = start\n"
        "    sin, cos, tan = np.sin, np.cos, np.tan\n"
        "    sqrt, exp, log, abs = np.sqrt, np.exp, np.log, np.abs\n"
        "    pi = np.pi\n"
        "    with np.errstate(all=\"ignore\"):\n"
        "        x = np.asarray(%s, dtype=float)\n"
        "        y = np.asarray(%s, dtype=float)\n"
        "        z = np.asarray(%s, dtype=float)\n"
        "    try:\n"
        "        x = np.broadcast_to(x, t.shape)\n"
        "        y = np.broadcast_to(y, t.shape)\n"
        "        z = np.broadcast_to(z, t.shape)\n"
        "    except ValueError as exc:\n"
        "        raise ValueError(\"an expression result has the wrong shape\") from exc\n"
        "    result = np.stack((x, y, z), axis=-1)\n"
        "    if not np.all(np.isfinite(result)):\n"
        "        raise ValueError(\"an expression produced NaN or infinity\")\n"
        "    return result\n\n"
        "T = np.array(%s, dtype=float)\n"
        "TIME_S = np.array(%s, dtype=float)\n"
        "NORMALIZED_TIME = np.array(%s, dtype=float)\n"
        "POSITIONS = %s(T)\n\n"
        "def path_at_time(time_s):\n"
        '    """Evaluate the timed trajectory at elapsed time in seconds."""\n'
        "    time_array = np.asarray(time_s, dtype=float)\n"
        "    if not np.all(np.isfinite(time_array)):\n"
        "        raise ValueError(\"time_s must contain only finite values\")\n"
        "    if np.any((time_array < TIME_S[0]) | (time_array > TIME_S[-1])):\n"
        "        raise ValueError(\"time_s is outside the sampled duration\")\n"
        "    flat_time = time_array.reshape(-1)\n"
        "    progress = np.interp(flat_time, TIME_S, T)\n"
        "    result = %s(progress)\n"
        "    if time_array.ndim == 0:\n"
        "        return result[0]\n"
        "    return result.reshape(time_array.shape + (3,))\n"
    ) % (
        function_name,
        canonical["x"],
        canonical["y"],
        canonical["z"],
        _array_literal(progress),
        _array_literal(time_s),
        _array_literal(normalized_time),
        function_name,
        function_name,
    )
    compile(source, "<custom trajectory export>", "exec")
    return source


def generate_bezier_python(
    control_points: Any,
    *,
    duration_s: float = 5.0,
    sample_count: int = 200,
    function_name: str = "path",
    reverse: bool = False,
    progress_samples: Optional[Any] = None,
    time_samples: Optional[Any] = None,
) -> str:
    """Return readable standalone source for a four-or-more-point Bézier."""

    points = np.asarray(control_points, dtype=float)
    if points.ndim != 2 or points.shape[1:] != (3,) or len(points) < 4:
        raise ValueError("control_points must have shape (N, 3) with at least 4 points")
    if not np.all(np.isfinite(points)):
        raise ValueError("control_points contain NaN or infinite values")
    duration, count, function_name = _validate_generation_settings(
        duration_s, sample_count, function_name
    )
    progress, time_s, normalized_time = _sampling_arrays(
        duration, count, progress_samples, time_samples
    )

    degree = len(points) - 1
    coefficients = np.array([math.comb(degree, index) for index in range(degree + 1)])
    description = "cubic Bezier" if degree == 3 else "Bezier"
    source = _module_header(f"Standalone {description} Cartesian trajectory.")
    source += "CONTROL_POINTS = np.array(%s, dtype=float)\n" % _array_literal(points)
    source += "DEGREE = %d\n" % degree
    source += "COEFFICIENTS = np.array(%s, dtype=float)\n" % _array_literal(coefficients)
    source += "DURATION_S = %s\n" % _number(duration)
    source += "SAMPLE_COUNT = %d\n\n" % count
    source += "REVERSE = %r\n\n" % bool(reverse)
    source += (
        "def %s(t):\n"
        '    """Evaluate the Bezier path for 0 <= t <= 1."""\n'
        "    t = np.asarray(t, dtype=float)\n"
        "    if not np.all(np.isfinite(t)):\n"
        "        raise ValueError(\"t must contain only finite values\")\n"
        "    if np.any((t < 0.0) | (t > 1.0)):\n"
        "        raise ValueError(\"t must be between 0 and 1\")\n"
        "    if REVERSE:\n"
        "        t = 1.0 - t\n"
        "    original_shape = t.shape\n"
        "    flat_t = t.reshape(-1, 1)\n"
        "    powers = np.arange(DEGREE + 1, dtype=float)\n"
        "    weights = (\n"
        "        COEFFICIENTS\n"
        "        * (1.0 - flat_t) ** (DEGREE - powers)\n"
        "        * flat_t ** powers\n"
        "    )\n"
        "    result = weights @ CONTROL_POINTS\n"
        "    if t.ndim == 0:\n"
        "        return result[0]\n"
        "    return result.reshape(original_shape + (3,))\n\n"
        "T = np.array(%s, dtype=float)\n"
        "TIME_S = np.array(%s, dtype=float)\n"
        "NORMALIZED_TIME = np.array(%s, dtype=float)\n"
        "POSITIONS = %s(T)\n\n"
        "def path_at_time(time_s):\n"
        '    """Evaluate the timed trajectory at elapsed time in seconds."""\n'
        "    time_array = np.asarray(time_s, dtype=float)\n"
        "    if not np.all(np.isfinite(time_array)):\n"
        "        raise ValueError(\"time_s must contain only finite values\")\n"
        "    if np.any((time_array < TIME_S[0]) | (time_array > TIME_S[-1])):\n"
        "        raise ValueError(\"time_s is outside the sampled duration\")\n"
        "    flat_time = time_array.reshape(-1)\n"
        "    progress = np.interp(flat_time, TIME_S, T)\n"
        "    result = %s(progress)\n"
        "    if time_array.ndim == 0:\n"
        "        return result[0]\n"
        "    return result.reshape(time_array.shape + (3,))\n"
    ) % (
        function_name,
        _array_literal(progress),
        _array_literal(time_s),
        _array_literal(normalized_time),
        function_name,
        function_name,
    )
    compile(source, "<Bezier trajectory export>", "exec")
    return source


def _curve_parameters(curve: Any) -> Mapping[str, Any]:
    parameters = getattr(curve, "parameters", None)
    if callable(parameters):
        result = parameters()
        return result if isinstance(result, Mapping) else {}
    return {}


def _custom_curve_definition(
    curve: Any, parameters: Optional[Mapping[str, Any]] = None
) -> Optional[Tuple[Tuple[str, str, str], Any, bool]]:
    """Return the expression definition selected by the readable exporter."""

    values = _curve_parameters(curve) if parameters is None else parameters
    reverse = bool(getattr(curve, "reverse", values.get("reverse", False)))
    x_expression = getattr(curve, "x_expression", None)
    y_expression = getattr(curve, "y_expression", None)
    z_expression = getattr(curve, "z_expression", None)
    if x_expression is None:
        x_expression = values.get("x_expression")
        y_expression = values.get("y_expression")
        z_expression = values.get("z_expression")
    if not all(
        value is not None
        for value in (x_expression, y_expression, z_expression)
    ):
        return None
    start = getattr(curve, "start", values.get("start", (0.0, 0.0, 0.0)))
    return (
        (str(x_expression), str(y_expression), str(z_expression)),
        start,
        reverse,
    )


def _positions_match(candidate: Any, expected: np.ndarray) -> bool:
    """Return whether readable source would reproduce the previewed samples."""

    try:
        values = np.asarray(candidate, dtype=float)
    except (TypeError, ValueError, OverflowError):
        return False
    return bool(
        values.shape == expected.shape
        and np.all(np.isfinite(values))
        and np.allclose(values, expected, rtol=1e-12, atol=1e-14)
    )


def _readable_curve_positions(curve: Any, progress: np.ndarray) -> Optional[np.ndarray]:
    """Evaluate the same definition chosen by :func:`_source_for_curve`."""

    parameters = _curve_parameters(curve)
    custom = _custom_curve_definition(curve, parameters)
    if custom is not None:
        expressions, start, reverse = custom
        evaluation_progress = 1.0 - progress if reverse else progress
        return evaluate_custom_expressions(expressions, evaluation_progress, start)
    if isinstance(curve, CubicBezierCurve):
        return np.asarray(CubicBezierCurve.evaluate(curve, progress), dtype=float)
    for curve_type in _ANALYTIC_CURVE_TYPES:
        if isinstance(curve, curve_type):
            return np.asarray(curve_type.evaluate(curve, progress), dtype=float)
    return None


def _source_for_curve(
    curve: Any,
    *,
    duration_s: float,
    sample_count: int,
    function_name: str,
    progress_samples: Optional[Any] = None,
    time_samples: Optional[Any] = None,
) -> Optional[str]:
    parameters = _curve_parameters(curve)
    reverse = bool(getattr(curve, "reverse", parameters.get("reverse", False)))
    custom = _custom_curve_definition(curve, parameters)
    if custom is not None:
        expressions, start, reverse = custom
        return generate_custom_expression_python(
            expressions,
            start_position=start,
            duration_s=duration_s,
            sample_count=sample_count,
            function_name=function_name,
            reverse=reverse,
            progress_samples=progress_samples,
            time_samples=time_samples,
        )

    if isinstance(curve, CubicBezierCurve):
        return generate_bezier_python(
            curve.control_points,
            duration_s=duration_s,
            sample_count=sample_count,
            function_name=function_name,
            reverse=reverse,
            progress_samples=progress_samples,
            time_samples=time_samples,
        )
    if isinstance(curve, _ANALYTIC_CURVE_TYPES):
        return generate_analytic_python(
            curve,
            duration_s=duration_s,
            sample_count=sample_count,
            function_name=function_name,
            progress_samples=progress_samples,
            time_samples=time_samples,
        )
    return None


def generate_python_source(
    trajectory: Any = None,
    *,
    curve: Any = None,
    custom_expressions: Optional[Union[Mapping[str, str], Sequence[str]]] = None,
    start_position: Sequence[float] = (0.0, 0.0, 0.0),
    duration_s: Optional[float] = None,
    sample_count: Optional[int] = None,
    function_name: str = "path",
    reverse: bool = False,
) -> str:
    """Generate the most readable standalone source available.

    Custom expressions, cubic Bézier curves, and built-in analytic curves
    retain readable formulas. Splines use exact sampled trajectory data.
    """

    arrays = trajectory_arrays(trajectory) if trajectory is not None else None
    if duration_s is None:
        duration_s = (
            float(arrays.time_s[-1] - arrays.time_s[0]) if arrays is not None else 5.0
        )
    if arrays is not None:
        supplied_duration = float(duration_s)
        sampled_span = float(arrays.time_s[-1] - arrays.time_s[0])
        if not math.isfinite(supplied_duration) or not math.isclose(
            supplied_duration, sampled_span, rel_tol=1e-9, abs_tol=0.0
        ):
            raise ValueError(
                "duration_s must match the trajectory time span "
                "(%s seconds)" % _number(sampled_span)
            )
    if sample_count is None:
        sample_count = arrays.sample_count if arrays is not None else 200

    if custom_expressions is not None:
        custom_source = generate_custom_expression_python(
            custom_expressions,
            start_position=start_position,
            duration_s=duration_s,
            sample_count=sample_count,
            function_name=function_name,
            reverse=reverse,
            progress_samples=None if arrays is None else arrays.t,
            time_samples=None if arrays is None else arrays.time_s,
        )
        if arrays is None:
            return custom_source
        evaluation_progress = 1.0 - arrays.t if bool(reverse) else arrays.t
        candidate = evaluate_custom_expressions(
            custom_expressions, evaluation_progress, start_position
        )
        if _positions_match(candidate, arrays.position):
            return custom_source
        return generate_sampled_python(trajectory, function_name=function_name)

    if curve is not None:
        curve_source = _source_for_curve(
            curve,
            duration_s=duration_s,
            sample_count=sample_count,
            function_name=function_name,
            progress_samples=None if arrays is None else arrays.t,
            time_samples=None if arrays is None else arrays.time_s,
        )
        if curve_source is not None:
            if arrays is None:
                return curve_source
            try:
                candidate = _readable_curve_positions(curve, arrays.t)
            except (ArithmeticError, TypeError, ValueError, OverflowError):
                candidate = None
            if candidate is not None and _positions_match(
                candidate, arrays.position
            ):
                return curve_source
            return generate_sampled_python(trajectory, function_name=function_name)

    if trajectory is None:
        raise TrajectoryExportError(
            "a trajectory is required when the curve has no readable exporter"
        )
    return generate_sampled_python(trajectory, function_name=function_name)


def export_python(
    trajectory: Any,
    path: Pathish,
    *,
    curve: Any = None,
    custom_expressions: Optional[Union[Mapping[str, str], Sequence[str]]] = None,
    start_position: Sequence[float] = (0.0, 0.0, 0.0),
    duration_s: Optional[float] = None,
    sample_count: Optional[int] = None,
    function_name: str = "path",
    reverse: bool = False,
) -> Path:
    """Write a standalone trajectory module and return its path.

    ``trajectory`` and ``path`` may be supplied in either positional order.
    """

    trajectory, destination = _normalise_export_arguments(trajectory, path)
    source = generate_python_source(
        trajectory,
        curve=curve,
        custom_expressions=custom_expressions,
        start_position=start_position,
        duration_s=duration_s,
        sample_count=sample_count,
        function_name=function_name,
        reverse=reverse,
    )
    try:
        destination.write_text(source, encoding="utf-8")
    except OSError as exc:
        raise OSError(
            "Could not write Python trajectory %s: %s" % (destination, exc)
        ) from exc
    return destination


def export_python_file(
    trajectory: Any, path: Pathish, **kwargs: Any
) -> Path:
    """Compatibility wrapper around :func:`export_python`."""

    return export_python(trajectory, path, **kwargs)


write_python_export = export_python


__all__ = [
    "ExpressionValidationError",
    "evaluate_custom_expression",
    "evaluate_custom_expressions",
    "export_python",
    "export_python_file",
    "generate_analytic_python",
    "generate_bezier_python",
    "generate_custom_expression_python",
    "generate_python_source",
    "generate_sampled_python",
    "validate_custom_expression",
    "validate_custom_expressions",
    "write_python_export",
]
