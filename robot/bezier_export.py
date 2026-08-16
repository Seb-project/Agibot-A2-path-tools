"""Export a cubic Bézier path as a guarded AgiBot A2 control script."""

from __future__ import annotations

from enum import Enum
import math
from os import PathLike
from pathlib import Path
from typing import Any, Optional, Sequence, Union

import numpy as np


Pathish = Union[str, PathLike]


class CoordinateMode(str, Enum):
    """Coordinate interpretation for exported Bézier control points."""

    RELATIVE = "relative"
    ABSOLUTE = "absolute"


class OrientationMode(str, Enum):
    """Hand-orientation policy supported by the AgiBot path follower."""

    FREE = "free"
    MAINTAIN = "maintain"
    PALM_DOWN = "palm_down"
    PALM_DOWN_AT_END = "palm_down_at_end"


def _coordinate_mode(
    coordinate_mode: Union[str, CoordinateMode], relative: Optional[bool]
) -> CoordinateMode:
    if relative is not None:
        return CoordinateMode.RELATIVE if relative else CoordinateMode.ABSOLUTE
    if isinstance(coordinate_mode, CoordinateMode):
        return coordinate_mode
    try:
        return CoordinateMode(str(coordinate_mode).strip().lower())
    except ValueError as exc:
        raise ValueError(
            "coordinate_mode must be 'relative' or 'absolute'"
        ) from exc


def _orientation_mode(value: Union[str, OrientationMode]) -> OrientationMode:
    if isinstance(value, OrientationMode):
        return value
    try:
        return OrientationMode(str(value).strip().lower())
    except ValueError as exc:
        choices = ", ".join(mode.value for mode in OrientationMode)
        raise ValueError(
            "orientation_mode must be one of: %s" % choices
        ) from exc


def _control_points(value: Any) -> np.ndarray:
    # Accept either the array directly or the project's CubicBezierCurve.
    if hasattr(value, "control_points"):
        value = getattr(value, "control_points")
    points = np.asarray(value, dtype=float)
    if points.shape != (4, 3):
        raise ValueError("control_points must have shape (4, 3)")
    if not np.all(np.isfinite(points)):
        raise ValueError("control_points contain NaN or infinite values")
    return points


def format_decimal(value: float, precision: int = 12) -> str:
    """Format a finite number compactly without meaningless trailing zeroes."""

    number = float(value)
    if not math.isfinite(number):
        raise ValueError("coordinates must be finite")
    if not isinstance(precision, int) or precision < 1 or precision > 17:
        raise ValueError("precision must be an integer between 1 and 17")
    if number == 0.0:
        return "0.0"
    # Positional notation keeps generated robot coordinates easy to audit.
    text = np.format_float_positional(
        number, precision=precision, unique=False, fractional=True, trim="-"
    )
    if text in ("-0", "+0", "0"):
        # A display precision is never allowed to turn a real displacement or
        # duration into zero.  ``repr`` is compact and round-trips exactly.
        return repr(number)
    if "." not in text:
        text += ".0"
    return text


def _absolute_tuple(point: np.ndarray, precision: int) -> str:
    return "(" + ", ".join(format_decimal(v, precision) for v in point) + ")"


def _offset(axis: str, value: float, precision: int) -> str:
    rounded = float(format_decimal(value, precision))
    if rounded < 0.0:
        return "%s - %s" % (axis, format_decimal(abs(rounded), precision))
    return "%s + %s" % (axis, format_decimal(rounded, precision))


def _relative_tuple(point: np.ndarray, precision: int) -> str:
    return "(" + ", ".join(
        _offset(axis, value, precision) for axis, value in zip("xyz", point)
    ) + ")"


def generate_agibot_bezier_script(
    control_points: Any,
    duration_s: float = 5.0,
    coordinate_mode: Union[str, CoordinateMode] = CoordinateMode.RELATIVE,
    *,
    relative: Optional[bool] = None,
    relative_origin: Optional[Sequence[float]] = None,
    orientation_mode: Union[str, OrientationMode] = OrientationMode.PALM_DOWN_AT_END,
    precision: int = 12,
    reverse: Optional[bool] = None,
) -> str:
    """Return a complete AgiBot A2 script for one cubic Bézier path.

    Relative mode is the safe default.  In that mode the first supplied point
    is treated as the design-time origin unless ``relative_origin`` is given,
    and each generated control point is offset from the robot's live hand pose.
    A curve object's ``reverse`` setting is honoured; the keyword can override
    it when a plain control-point array is supplied.
    The required typed confirmation is always present and cannot be disabled.
    """

    curve_reverse = bool(getattr(control_points, "reverse", False))
    points = _control_points(control_points)
    reverse_path = curve_reverse if reverse is None else bool(reverse)
    if reverse_path:
        points = points[::-1].copy()
    duration = float(duration_s)
    if not math.isfinite(duration) or duration <= 0.0:
        raise ValueError("duration_s must be a finite value greater than zero")
    mode = _coordinate_mode(coordinate_mode, relative)
    orientation = _orientation_mode(orientation_mode)

    if relative_origin is None:
        origin = points[0]
    else:
        origin = np.asarray(relative_origin, dtype=float)
        if origin.shape != (3,) or not np.all(np.isfinite(origin)):
            raise ValueError("relative_origin must contain three finite coordinates")

    lines = [
        "#!/usr/bin/env python3",
        '"""AgiBot A2 cubic Bezier motion exported by Trajectory Studio.',
        "",
        "This script previews Cartesian intent only; it does not prove collision,",
        "joint-limit, singularity, inverse-kinematics, or self-collision safety.",
        '"""',
        "",
        "from pathlib import Path",
        "import sys",
        "",
        "PROJECT_ROOT = Path(__file__).resolve().parents[1]",
        "sys.path.insert(0, str(PROJECT_ROOT))",
        "",
        "from controller import CartesianArmController",
        "from model.trajectory import BezierPath",
        "from robot import A2",
        "",
        "MOVE_DURATION_S = %s" % format_decimal(duration, precision),
        'ORIENTATION_MODE = "%s"' % orientation.value,
        "",
        "",
        "def main() -> int:",
        "    robot = A2()",
        "    confirmation = input(",
        "        'Clear the complete path, then type \"FOLLOW CURVE\": '",
        "    ).strip()",
        "    if confirmation != \"FOLLOW CURVE\":",
        "        print(\"[CANCELLED] No robot command was sent.\")",
        "        return 0",
        "",
        "    with robot:",
        "        arm = CartesianArmController(robot.right_arm)",
        "        x, y, z = arm.current_pose().position",
    ]

    if mode is CoordinateMode.RELATIVE:
        exported_points = points - origin
        lines.extend(
            [
                "        # Offsets are applied to the live hand pose.",
                *[
                    "        p%d = %s" % (index, _relative_tuple(point, precision))
                    for index, point in enumerate(exported_points)
                ],
                "        path = BezierPath(p0, p1, p2, p3)",
            ]
        )
    else:
        lines.extend(
            [
                "        # Absolute Cartesian coordinates.",
                "        path = BezierPath(",
                *[
                    "            %s," % _absolute_tuple(point, precision)
                    for point in points
                ],
                "        )",
            ]
        )

    lines.extend(
        [
            "        result = arm.follow(",
            "            path,",
            "            duration_s=MOVE_DURATION_S,",
            "            orientation_mode=ORIENTATION_MODE,",
            "        )",
            "",
            "    print(result.message)",
            '    print(f"Log: {arm.last_log_path.resolve()}")',
            "    return 0 if result.success else 1",
            "",
            "",
            'if __name__ == "__main__":',
            "    raise SystemExit(main())",
            "",
        ]
    )
    source = "\n".join(lines)
    compile(source, "<AgiBot Bezier export>", "exec")
    return source


def generate_bezier_script(
    control_points: Any,
    duration_s: float = 5.0,
    relative: Optional[bool] = None,
    **kwargs: Any,
) -> str:
    """Compatibility spelling for :func:`generate_agibot_bezier_script`.

    Omitting ``relative`` preserves the underlying relative-coordinate default
    while still allowing an explicit ``coordinate_mode="absolute"`` keyword to
    take effect.  When both spellings are supplied, the legacy boolean remains
    the explicit override.
    """

    return generate_agibot_bezier_script(
        control_points, duration_s, relative=relative, **kwargs
    )


def _is_pathish(value: Any) -> bool:
    return isinstance(value, (str, PathLike))


def export_agibot_bezier(
    control_points: Any,
    path: Pathish,
    duration_s: float = 5.0,
    coordinate_mode: Union[str, CoordinateMode] = CoordinateMode.RELATIVE,
    **kwargs: Any,
) -> Path:
    """Write a guarded AgiBot Bézier script and return its destination.

    ``control_points`` and ``path`` may be supplied in either positional order.
    """

    if _is_pathish(control_points) and not _is_pathish(path):
        control_points, path = path, control_points
    if not _is_pathish(path):
        raise TypeError("path must be a string or path-like object")
    destination = Path(path).expanduser()
    source = generate_agibot_bezier_script(
        control_points,
        duration_s,
        coordinate_mode,
        **kwargs,
    )
    try:
        destination.write_text(source, encoding="utf-8")
    except OSError as exc:
        raise OSError(
            "Could not write AgiBot Bezier script %s: %s" % (destination, exc)
        ) from exc
    return destination


def export_bezier_script(
    control_points: Any,
    path: Pathish,
    duration_s: float = 5.0,
    relative: Optional[bool] = None,
    **kwargs: Any,
) -> Path:
    """Compatibility wrapper using a boolean ``relative`` option."""

    return export_agibot_bezier(
        control_points,
        path,
        duration_s,
        relative=relative,
        **kwargs,
    )


export_bezier = export_agibot_bezier


__all__ = [
    "CoordinateMode",
    "OrientationMode",
    "export_agibot_bezier",
    "export_bezier",
    "export_bezier_script",
    "format_decimal",
    "generate_agibot_bezier_script",
    "generate_bezier_script",
]
