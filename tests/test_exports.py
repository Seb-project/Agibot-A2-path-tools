"""Tests for CSV, Python, AgiBot, and robot-log I/O."""

from __future__ import annotations

import csv
from pathlib import Path
import runpy

import numpy as np
import pytest

from curves import (
    CircleCurve,
    CubicBezierCurve,
    CustomCurve,
    EllipseCurve,
    FigureEightCurve,
    HelixCurve,
    LissajousCurve,
    SineWaveCurve,
    SpiralCurve,
    SplineCurve,
)
from robot import (
    DETAILED_CSV_COLUMNS,
    ExpressionValidationError,
    LogImportError,
    export_bezier_script,
    export_csv,
    export_python,
    generate_agibot_bezier_script,
    generate_bezier_python,
    generate_python_source,
    generate_sampled_python,
    load_robot_log,
    validate_custom_expression,
)
from robot.bezier_export import format_decimal
from simulation import generate_trajectory


@pytest.fixture()
def trajectory():
    return generate_trajectory(CubicBezierCurve(), duration_s=5.0, sample_count=31)


def assert_standalone_matches(source_path: Path, trajectory) -> dict[str, object]:
    """Execute an exported module and compare both exported access paths."""

    namespace = runpy.run_path(str(source_path))
    np.testing.assert_allclose(namespace["POSITIONS"], trajectory.position, atol=1e-14)
    np.testing.assert_allclose(
        namespace["path_at_time"](trajectory.time_s), trajectory.position, atol=1e-14
    )
    assert np.asarray(namespace["path"](0.5)).shape == (3,)
    return namespace


def test_csv_export_headers(tmp_path: Path, trajectory) -> None:
    detailed = export_csv(trajectory, tmp_path / "detailed.csv")
    minimal = export_csv(trajectory, tmp_path / "minimal.csv", detailed=False)
    assert detailed.read_text(encoding="utf-8").splitlines()[0].split(",") == list(DETAILED_CSV_COLUMNS)
    assert minimal.read_text(encoding="utf-8").splitlines()[0] == "time_s,x,y,z"


def test_relative_bezier_export_values_and_confirmation(tmp_path: Path) -> None:
    curve = CubicBezierCurve()
    output = export_bezier_script(curve, tmp_path / "follow.py", duration_s=5.0, relative=True)
    source = output.read_text(encoding="utf-8")
    assert 'type "FOLLOW CURVE"' in source
    assert 'confirmation != "FOLLOW CURVE"' in source
    assert "p0 = (x + 0.0, y + 0.0, z + 0.0)" in source
    assert "p3 = (x + 0.0, y - 0.05, z + 0.0)" in source
    assert 'ORIENTATION_MODE = "palm_down_at_end"' in source
    assert "orientation_mode=ORIENTATION_MODE" in source
    compile(source, str(output), "exec")


def test_bezier_export_accepts_and_validates_orientation_mode() -> None:
    curve = CubicBezierCurve()
    source = generate_agibot_bezier_script(curve, orientation_mode="maintain")
    assert 'ORIENTATION_MODE = "maintain"' in source
    with pytest.raises(ValueError, match="orientation_mode must be one of"):
        generate_agibot_bezier_script(curve, orientation_mode="sideways")


def test_relative_bezier_export_honors_reverse_curve(tmp_path: Path) -> None:
    curve = CubicBezierCurve(reverse=True)
    output = export_bezier_script(curve, tmp_path / "reverse.py", relative=True)
    source = output.read_text(encoding="utf-8")
    # Reversed export begins at the preview's P3 and ends at its P0.
    assert "p0 = (x + 0.0, y + 0.0, z + 0.0)" in source
    assert "p3 = (x + 0.0, y + 0.05, z + 0.0)" in source


def test_bezier_wrapper_honors_explicit_absolute_coordinate_mode(tmp_path: Path) -> None:
    points = np.array(
        [[1.0, 2.0, 3.0], [1.1, 2.2, 3.3], [1.2, 2.4, 3.6], [1.3, 2.6, 3.9]]
    )
    output = export_bezier_script(
        points, tmp_path / "absolute.py", coordinate_mode="absolute"
    )
    source = output.read_text(encoding="utf-8")
    assert "p0 = (x" not in source
    for point in ("(1.0, 2.0, 3.0)", "(1.1, 2.2, 3.3)", "(1.3, 2.6, 3.9)"):
        assert point in source


def test_bezier_export_never_rounds_nonzero_motion_values_to_zero() -> None:
    points = np.zeros((4, 3), dtype=float)
    points[1, 0] = 0.04
    points[2, 1] = -0.04
    source = generate_agibot_bezier_script(
        points, duration_s=0.04, precision=1
    )
    assert "MOVE_DURATION_S = 0.04" in source
    assert "p1 = (x + 0.04," in source
    assert "p2 = (x + 0.0, y - 0.04," in source
    assert format_decimal(4e-13, precision=1) == "4e-13"


@pytest.mark.parametrize(
    "reserved_name",
    ["np", "float", "range", "ValueError", "T", "POSITIONS", "path_at_time"],
)
def test_python_export_rejects_generated_module_name_collisions(
    reserved_name: str,
) -> None:
    with pytest.raises(ValueError, match="conflicts with a name"):
        generate_bezier_python(
            CubicBezierCurve().control_points, function_name=reserved_name
        )


def test_python_export_allows_ordinary_custom_function_name() -> None:
    namespace: dict[str, object] = {}
    exec(
        generate_bezier_python(
            CubicBezierCurve().control_points,
            sample_count=5,
            function_name="trajectory_fn",
        ),
        namespace,
    )
    assert np.asarray(namespace["trajectory_fn"](0.5)).shape == (3,)


def test_standalone_bezier_export_executes_and_matches_timing(
    tmp_path: Path,
) -> None:
    curve = CubicBezierCurve(reverse=True)
    trajectory = generate_trajectory(
        curve, duration_s=3.25, sample_count=37, timing_profile="quintic_smoothstep"
    )
    output = export_python(trajectory, tmp_path / "trajectory.py", curve=curve)
    source = output.read_text(encoding="utf-8")
    assert "PySide6" not in source
    assert "Standalone cubic Bezier" in source
    assert_standalone_matches(output, trajectory)


def test_standalone_bezier_export_supports_additional_points(tmp_path: Path) -> None:
    points = np.vstack(
        (CubicBezierCurve().control_points, np.array([[0.45, -0.22, 0.98]]))
    )
    curve = CubicBezierCurve(points)
    trajectory = generate_trajectory(curve, duration_s=2.5, sample_count=29)
    output = export_python(trajectory, tmp_path / "higher_degree_bezier.py", curve=curve)
    source = output.read_text(encoding="utf-8")
    assert "DEGREE = 4" in source
    assert_standalone_matches(output, trajectory)


def test_stale_readable_curve_and_custom_definitions_fall_back_to_samples() -> None:
    bezier = CubicBezierCurve()
    bezier_trajectory = generate_trajectory(
        bezier, duration_s=2.0, sample_count=21, timing_profile="smoothstep"
    )
    bezier.p3 = bezier.p3 + np.array([1.0, 0.0, 0.0])
    bezier_source = generate_python_source(bezier_trajectory, curve=bezier)
    assert "Standalone sampled Cartesian trajectory" in bezier_source
    bezier_namespace: dict[str, object] = {}
    exec(bezier_source, bezier_namespace)
    np.testing.assert_allclose(
        bezier_namespace["POSITIONS"], bezier_trajectory.position, atol=1e-14
    )

    custom = CustomCurve(y_expression="y0 - 0.05 * t")
    custom_trajectory = generate_trajectory(
        custom, duration_s=2.0, sample_count=21, timing_profile="smoothstep"
    )
    custom.update_parameters({"y_expression": "y0 - 0.50 * t"})
    custom_source = generate_python_source(custom_trajectory, curve=custom)
    assert "Standalone sampled Cartesian trajectory" in custom_source
    custom_namespace: dict[str, object] = {}
    exec(custom_source, custom_namespace)
    np.testing.assert_allclose(
        custom_namespace["POSITIONS"], custom_trajectory.position, atol=1e-14
    )


def test_custom_expression_export_uses_editor_validator_and_executes(
    tmp_path: Path,
) -> None:
    expression = "x0 + 0.03 * t ** (1 + 1)"
    curve = CustomCurve(
        start=np.array([0.2, -0.1, 0.4]),
        x_expression=expression,
        y_expression="y0 - 0.05 * t",
        z_expression="z0 + 0.01 * sin(2 * pi * t)",
        reverse=True,
    )
    trajectory = generate_trajectory(
        curve, duration_s=2.5, sample_count=41, timing_profile="smoothstep"
    )
    output = export_python(trajectory, tmp_path / "custom.py", curve=curve)
    source = output.read_text(encoding="utf-8")
    assert "X_EXPRESSION" in source
    assert "eval(" not in source
    assert_standalone_matches(output, trajectory)

    assert "t ** (1.0 + 1.0)" in validate_custom_expression(expression)
    with pytest.raises(ExpressionValidationError):
        validate_custom_expression("__import__('os').system('echo unsafe')")


def test_sampled_path_uses_geometric_progress_for_non_linear_timing() -> None:
    trajectory = generate_trajectory(
        SplineCurve(), duration_s=4.0, sample_count=41, timing_profile="smoothstep"
    )
    namespace: dict[str, object] = {}
    exec(generate_sampled_python(trajectory), namespace)
    np.testing.assert_allclose(
        namespace["path"](trajectory.t), trajectory.position, atol=1e-14
    )
    np.testing.assert_allclose(
        namespace["path_at_time"](trajectory.time_s),
        trajectory.position,
        atol=1e-14,
    )


def test_python_exports_normalize_time_to_elapsed_and_validate_duration() -> None:
    curve = CubicBezierCurve()
    progress = np.array([0.0, 0.4, 1.0])
    absolute_time = np.array([10.0, 12.0, 15.0])
    source = generate_bezier_python(
        curve.control_points,
        duration_s=5.0,
        sample_count=3,
        progress_samples=progress,
        time_samples=absolute_time,
    )
    namespace: dict[str, object] = {}
    exec(source, namespace)
    np.testing.assert_allclose(namespace["TIME_S"], [0.0, 2.0, 5.0])
    np.testing.assert_allclose(
        namespace["path_at_time"]([0.0, 2.0, 5.0]),
        namespace["POSITIONS"],
        atol=1e-14,
    )

    sampled_source = generate_sampled_python(
        {
            "time_s": absolute_time,
            "t": progress,
            "position": curve.evaluate(progress),
        }
    )
    sampled_namespace: dict[str, object] = {}
    exec(sampled_source, sampled_namespace)
    np.testing.assert_allclose(sampled_namespace["TIME_S"], [0.0, 2.0, 5.0])

    with pytest.raises(ValueError, match="duration_s must match"):
        generate_bezier_python(
            curve.control_points,
            duration_s=4.0,
            sample_count=3,
            progress_samples=progress,
            time_samples=absolute_time,
        )
    with pytest.raises(ValueError, match="duration_s must match"):
        generate_python_source(
            {
                "time_s": absolute_time,
                "t": progress,
                "position": curve.evaluate(progress),
            },
            duration_s=4.0,
        )


def test_four_point_spline_uses_sampled_export_and_preserves_geometry(
    tmp_path: Path,
) -> None:
    """A four-point spline must never be mistaken for a cubic Bézier."""

    curve = SplineCurve()
    trajectory = generate_trajectory(
        curve, duration_s=4.0, sample_count=47, timing_profile="ease_in_out"
    )
    output = export_python(trajectory, tmp_path / "spline.py", curve=curve)
    source = output.read_text(encoding="utf-8")
    assert "Standalone sampled Cartesian trajectory" in source
    assert "Standalone cubic Bezier" not in source
    assert_standalone_matches(output, trajectory)


@pytest.mark.parametrize(
    "curve",
    [
        CircleCurve(radius=0.031, axis="-y", turns=1.25, start_angle=0.2, reverse=True),
        EllipseCurve(width=0.12, height=0.037, axis="x", turns=1.5, start_angle=-0.3),
        SineWaveCurve(
            distance=-0.08,
            amplitude=0.017,
            frequency=2.25,
            axis="-y",
            wave_axis="x",
            phase=0.4,
            reverse=True,
        ),
        SpiralCurve(
            radius=0.07,
            initial_radius=0.01,
            turns=1.75,
            axis="-x",
            start_angle=0.15,
        ),
        HelixCurve(
            radius=0.025,
            height=-0.09,
            turns=2.4,
            axis="-z",
            start_angle=-0.25,
            reverse=True,
        ),
        FigureEightCurve(
            width=0.13,
            height=0.045,
            loops=1.5,
            axis="-y",
            start_angle=0.35,
        ),
        LissajousCurve(
            width=0.11,
            height=0.052,
            frequency_x=4.0,
            frequency_y=3.0,
            phase=0.7,
            loops=1.25,
            axis="-x",
            start_angle=-0.2,
            reverse=True,
        ),
    ],
    ids=lambda curve: type(curve).__name__,
)
def test_analytic_curve_exports_are_readable_and_exact(tmp_path: Path, curve) -> None:
    trajectory = generate_trajectory(
        curve, duration_s=3.1, sample_count=43, timing_profile="quintic_smoothstep"
    )
    output = export_python(trajectory, tmp_path / "analytic.py", curve=curve)
    source = output.read_text(encoding="utf-8")
    assert f"CURVE_TYPE = '{type(curve).__name__}'" in source
    assert "Standalone sampled Cartesian trajectory" not in source
    assert_standalone_matches(output, trajectory)


def test_robot_log_error_calculations_and_invalid_rows(tmp_path: Path) -> None:
    log_path = tmp_path / "robot_log.csv"
    with log_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["planned_time_s", "desired_x", "desired_y", "desired_z", "actual_x", "actual_y", "actual_z"]
        )
        writer.writerow([0.0, 0.0, 0.0, 0.0, 0.003, 0.004, 0.0])
        writer.writerow(["bad", "row", "is", "skipped", "", "", ""])
        writer.writerow([1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.012])
    log = load_robot_log(log_path)
    np.testing.assert_allclose(log.error_m, [0.005, 0.012])
    assert log.mean_error == pytest.approx(0.0085)
    assert log.rmse == pytest.approx(np.sqrt((0.005**2 + 0.012**2) / 2.0))
    assert log.max_error == pytest.approx(0.012)
    assert log.skipped_rows == 1
    assert log.time_column == "planned_time_s"


def test_robot_log_prefers_time_s_and_rejects_unsupported_headers(
    tmp_path: Path,
) -> None:
    valid = tmp_path / "both_times.csv"
    with valid.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "time_s",
                "planned_time_s",
                "desired_x",
                "desired_y",
                "desired_z",
                "actual_x",
                "actual_y",
                "actual_z",
            ]
        )
        writer.writerow([0.25, 99.0, 0.0, 0.0, 0.0, 0.001, 0.0, 0.0])
    log = load_robot_log(valid)
    assert log.time_column == "time_s"
    np.testing.assert_allclose(log.time_s, [0.25])

    unsupported = tmp_path / "unsupported.csv"
    unsupported.write_text(
        "time_s,desired_x,desired_y,desired_z,actual_x,actual_y\n"
        "0,0,0,0,0,0\n",
        encoding="utf-8",
    )
    with pytest.raises(LogImportError, match="missing required column.*actual_z"):
        load_robot_log(unsupported)
