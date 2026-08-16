"""Restricted mathematical expressions for user-authored trajectories.

The evaluator deliberately walks Python's abstract syntax tree itself.  It
never passes user text to :func:`eval` or :func:`exec`.
"""

from __future__ import annotations

import ast
import operator
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np
from numpy.typing import NDArray

from .base import (
    DEFAULT_START,
    BaseCurve,
    CurveParameterError,
    FloatArray,
    boolean,
    curve_parameter,
    json_point,
    point3,
    reject_unknown,
)


class ExpressionError(CurveParameterError):
    """Raised when a custom expression is unsafe or cannot be evaluated."""


_FUNCTIONS: dict[str, Callable[[Any], Any]] = {
    "sin": np.sin,
    "cos": np.cos,
    "tan": np.tan,
    "sqrt": np.sqrt,
    "abs": np.abs,
    "exp": np.exp,
    "log": np.log,
}
_BINARY_OPERATORS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv,
}
_UNARY_OPERATORS: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_VARIABLE_NAMES = frozenset({"t", "x0", "y0", "z0", "pi"})
_MAX_EXPRESSION_LENGTH = 500
_MAX_AST_NODES = 128
_MAX_AST_DEPTH = 32


@dataclass(frozen=True)
class SafeExpression:
    """A parsed expression limited to arithmetic and approved NumPy functions."""

    source: str
    _body: ast.expr = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.source, str) or not self.source.strip():
            raise ExpressionError("expression must be a non-empty string")
        if len(self.source) > _MAX_EXPRESSION_LENGTH:
            raise ExpressionError(
                f"expression is too long (maximum {_MAX_EXPRESSION_LENGTH} characters)"
            )
        try:
            tree = ast.parse(self.source, mode="eval")
        except SyntaxError as exc:
            detail = exc.msg or "invalid syntax"
            raise ExpressionError(f"invalid expression syntax: {detail}") from exc
        if sum(1 for _ in ast.walk(tree)) > _MAX_AST_NODES:
            raise ExpressionError("expression is too complex")
        self._validate_node(tree.body, depth=0)
        object.__setattr__(self, "_body", tree.body)

    @classmethod
    def _validate_node(cls, node: ast.AST, depth: int) -> None:
        if depth > _MAX_AST_DEPTH:
            raise ExpressionError("expression is nested too deeply")
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise ExpressionError("only numeric constants are allowed")
            try:
                numeric_value = float(node.value)
            except OverflowError as exc:
                raise ExpressionError("numeric constant is too large") from exc
            if not np.isfinite(numeric_value):
                raise ExpressionError("numeric constants must be finite")
            return
        if isinstance(node, ast.Name):
            if node.id not in _VARIABLE_NAMES:
                allowed = ", ".join(sorted(_VARIABLE_NAMES))
                raise ExpressionError(f"name '{node.id}' is not allowed; use {allowed}")
            return
        if isinstance(node, ast.BinOp):
            if type(node.op) not in _BINARY_OPERATORS:
                raise ExpressionError(f"operator '{type(node.op).__name__}' is not allowed")
            cls._validate_node(node.left, depth + 1)
            cls._validate_node(node.right, depth + 1)
            return
        if isinstance(node, ast.UnaryOp):
            if type(node.op) not in _UNARY_OPERATORS:
                raise ExpressionError(f"operator '{type(node.op).__name__}' is not allowed")
            cls._validate_node(node.operand, depth + 1)
            return
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _FUNCTIONS:
                allowed = ", ".join(sorted(_FUNCTIONS))
                raise ExpressionError(f"only these functions are allowed: {allowed}")
            if len(node.args) != 1 or node.keywords:
                raise ExpressionError(f"{node.func.id}() requires exactly one argument")
            cls._validate_node(node.args[0], depth + 1)
            return
        raise ExpressionError(f"syntax '{type(node).__name__}' is not allowed")

    @classmethod
    def _calculate(cls, node: ast.AST, variables: Mapping[str, Any]) -> Any:
        if isinstance(node, ast.Constant):
            return float(node.value)
        if isinstance(node, ast.Name):
            return variables[node.id]
        if isinstance(node, ast.BinOp):
            left = cls._calculate(node.left, variables)
            right = cls._calculate(node.right, variables)
            operation = _BINARY_OPERATORS[type(node.op)]
            return operation(left, right)
        if isinstance(node, ast.UnaryOp):
            operation = _UNARY_OPERATORS[type(node.op)]
            return operation(cls._calculate(node.operand, variables))
        if isinstance(node, ast.Call):
            function = _FUNCTIONS[node.func.id]  # type: ignore[union-attr]
            return function(cls._calculate(node.args[0], variables))
        # Construction validates every branch; this protects against accidental
        # mutation or a future validator change.
        raise ExpressionError(f"unsupported syntax '{type(node).__name__}'")

    def evaluate(self, variables: Mapping[str, Any]) -> Any:
        """Evaluate against an explicitly supplied variable dictionary."""

        context = dict(variables)
        context["pi"] = float(np.pi)
        missing = {"t", "x0", "y0", "z0"} - context.keys()
        if missing:
            raise ExpressionError(f"missing expression variable(s): {', '.join(sorted(missing))}")
        try:
            with np.errstate(all="ignore"):
                return self._calculate(self._body, context)
        except (ArithmeticError, FloatingPointError, OverflowError, TypeError, ValueError) as exc:
            raise ExpressionError(f"could not evaluate expression: {exc}") from exc


def validate_expression(expression: str) -> SafeExpression:
    """Parse and validate one custom expression without evaluating it."""

    return SafeExpression(expression)


def _expression_result(value: object, sample_count: int, label: str) -> FloatArray:
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ExpressionError(f"{label} expression did not produce numeric values") from exc
    if array.ndim == 0:
        result = np.full(sample_count, float(array), dtype=float)
    else:
        try:
            result = np.asarray(np.broadcast_to(array, (sample_count,)), dtype=float)
        except ValueError as exc:
            raise ExpressionError(
                f"{label} expression must produce one value per t sample"
            ) from exc
    if not np.all(np.isfinite(result)):
        raise ExpressionError(f"{label} expression produced a non-finite value")
    return result.copy()


@dataclass
class CustomCurve(BaseCurve):
    """A trajectory defined by safe X, Y and Z expressions of normalised ``t``."""

    start: FloatArray = field(default_factory=lambda: np.asarray(DEFAULT_START, dtype=float))
    x_expression: str = "x0"
    y_expression: str = "y0 - 0.10 * t"
    z_expression: str = "z0 + 0.03 * sin(4 * pi * t)"
    reverse: bool = False
    _programs: tuple[SafeExpression, SafeExpression, SafeExpression] = field(
        init=False, repr=False, compare=False
    )

    name: ClassVar[str] = "Custom Python expression"

    def __post_init__(self) -> None:
        self.start = point3(self.start, "start")
        self.reverse = boolean(self.reverse, "reverse")
        self._programs = self._compile(
            self.x_expression, self.y_expression, self.z_expression
        )

    @staticmethod
    def _compile(
        x_expression: object, y_expression: object, z_expression: object
    ) -> tuple[SafeExpression, SafeExpression, SafeExpression]:
        sources = (x_expression, y_expression, z_expression)
        labels = ("X", "Y", "Z")
        programs: list[SafeExpression] = []
        for label, source in zip(labels, sources):
            if not isinstance(source, str):
                raise ExpressionError(f"{label} expression must be a string")
            try:
                programs.append(SafeExpression(source))
            except ExpressionError as exc:
                raise ExpressionError(f"Invalid {label} expression: {exc}") from exc
        return programs[0], programs[1], programs[2]

    @property
    def x_expr(self) -> str:
        """Short alias for :attr:`x_expression`."""

        return self.x_expression

    @property
    def y_expr(self) -> str:
        """Short alias for :attr:`y_expression`."""

        return self.y_expression

    @property
    def z_expr(self) -> str:
        """Short alias for :attr:`z_expression`."""

        return self.z_expression

    def evaluate(
        self,
        t: float | Sequence[float] | NDArray[np.floating[Any]],
    ) -> FloatArray:
        u = curve_parameter(t, self.reverse)
        context: dict[str, Any] = {
            "t": u,
            "x0": float(self.start[0]),
            "y0": float(self.start[1]),
            "z0": float(self.start[2]),
        }
        coordinates = []
        for label, program in zip(("X", "Y", "Z"), self._programs):
            coordinates.append(_expression_result(program.evaluate(context), len(u), label))
        return np.column_stack(coordinates)

    def parameters(self) -> dict[str, object]:
        return {
            "start": json_point(self.start),
            "x_expression": self.x_expression,
            "y_expression": self.y_expression,
            "z_expression": self.z_expression,
            "reverse": self.reverse,
        }

    def update_parameters(self, values: Mapping[str, object]) -> None:
        allowed = {
            "start",
            "start_position",
            "x_expression",
            "y_expression",
            "z_expression",
            "expression_x",
            "expression_y",
            "expression_z",
            "x_expr",
            "y_expr",
            "z_expr",
            "x",
            "y",
            "z",
            "expressions",
            "reverse",
        }
        reject_unknown(values, allowed)
        start = self.start.copy()
        x_expression: object = self.x_expression
        y_expression: object = self.y_expression
        z_expression: object = self.z_expression
        reverse = self.reverse

        start_value = values.get("start", values.get("start_position"))
        if start_value is not None:
            start = point3(start_value, "start")
        expressions = values.get("expressions")
        if expressions is not None:
            if not isinstance(expressions, Mapping):
                raise ExpressionError("expressions must map x, y and z to strings")
            unexpected = set(expressions) - {"x", "y", "z"}
            if unexpected:
                raise ExpressionError(
                    f"unknown expression coordinate(s): {', '.join(sorted(map(str, unexpected)))}"
                )
            x_expression = expressions.get("x", x_expression)
            y_expression = expressions.get("y", y_expression)
            z_expression = expressions.get("z", z_expression)

        for coordinate in ("x", "y", "z"):
            current = {
                "x": x_expression,
                "y": y_expression,
                "z": z_expression,
            }[coordinate]
            for key in (
                f"{coordinate}_expression",
                f"expression_{coordinate}",
                f"{coordinate}_expr",
                coordinate,
            ):
                if key in values:
                    current = values[key]
                    break
            if coordinate == "x":
                x_expression = current
            elif coordinate == "y":
                y_expression = current
            else:
                z_expression = current

        if "reverse" in values:
            reverse = boolean(values["reverse"], "reverse")
        programs = self._compile(x_expression, y_expression, z_expression)

        self.start = start
        self.x_expression = str(x_expression)
        self.y_expression = str(y_expression)
        self.z_expression = str(z_expression)
        self.reverse = reverse
        self._programs = programs


CustomExpressionCurve = CustomCurve
SafeExpressionEvaluator = SafeExpression


__all__ = [
    "CustomCurve",
    "CustomExpressionCurve",
    "ExpressionError",
    "SafeExpression",
    "SafeExpressionEvaluator",
    "validate_expression",
]
