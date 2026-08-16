"""Tests for timing separation and numerical trajectory metrics."""

from __future__ import annotations

import numpy as np
import pytest

from curves import CircleCurve, CubicBezierCurve
from simulation import (
    MIN_PLANNED_SAMPLE_COUNT,
    SafetyLimits,
    TimingProfile,
    TrajectoryData,
    apply_timing_profile,
    calculate_error_metrics,
    check_trajectory_limits,
    generate_trajectory,
    summarize_trajectory,
    workspace_violation_mask,
)


@pytest.mark.parametrize("profile", list(TimingProfile))
def test_timing_profile_endpoints(profile: TimingProfile) -> None:
    result = apply_timing_profile(np.array([0.0, 0.25, 0.75, 1.0]), profile)
    assert result[0] == pytest.approx(0.0)
    assert result[-1] == pytest.approx(1.0)
    assert np.all(np.diff(result) >= 0.0)


def test_trajectory_derivative_shapes_and_finite_curvature() -> None:
    trajectory = generate_trajectory(
        CubicBezierCurve(), duration_s=4.25, sample_count=257, timing_profile="quintic_smoothstep"
    )
    assert trajectory.position.shape == (257, 3)
    assert trajectory.velocity.shape == (257, 3)
    assert trajectory.acceleration.shape == (257, 3)
    assert trajectory.speed.shape == (257,)
    assert trajectory.acceleration_magnitude.shape == (257,)
    assert trajectory.curvature.shape == (257,)
    assert np.all(np.isfinite(trajectory.velocity))
    assert np.all(np.isfinite(trajectory.acceleration))
    assert np.all(np.isfinite(trajectory.curvature))


def test_timing_changes_kinematics_but_not_geometric_trace() -> None:
    curve = CubicBezierCurve()
    linear = generate_trajectory(curve, 5.0, 401, "linear")
    smooth = generate_trajectory(curve, 5.0, 401, "quintic_smoothstep")
    # The samples use different parameter spacing, but both trajectories trace
    # the same curve and retain identical endpoints and arc length.
    np.testing.assert_allclose(linear.position[[0, -1]], smooth.position[[0, -1]])
    assert linear.path_length == pytest.approx(smooth.path_length, rel=2e-4)
    assert not np.allclose(linear.speed, smooth.speed)


def test_planned_geometry_and_metrics_are_timing_profile_invariant() -> None:
    curve = CircleCurve(radius=0.05)
    linear = generate_trajectory(curve, 5.0, 5, "linear")
    eased = generate_trajectory(curve, 5.0, 5, "quintic_smoothstep")

    assert linear.planned_position.shape == (MIN_PLANNED_SAMPLE_COUNT, 3)
    np.testing.assert_allclose(linear.planned_t, eased.planned_t, atol=0.0)
    np.testing.assert_allclose(linear.planned_position, eased.planned_position, atol=0.0)
    np.testing.assert_allclose(linear.geometric_position, linear.planned_position)
    assert not np.allclose(linear.position, eased.position)

    expected_circumference = 2.0 * np.pi * curve.radius
    assert linear.path_length == pytest.approx(expected_circumference, rel=1e-5)
    assert eased.path_length == pytest.approx(linear.path_length, rel=1e-14)
    assert linear.cumulative_path_length[-1] == pytest.approx(linear.path_length)
    assert eased.cumulative_path_length[-1] == pytest.approx(eased.path_length)
    assert linear.max_curvature == pytest.approx(1.0 / curve.radius, rel=1e-5)
    assert eased.max_curvature == pytest.approx(linear.max_curvature, rel=1e-14)

    linear_summary = summarize_trajectory(linear)
    eased_summary = summarize_trajectory(eased)
    assert eased_summary["total_path_length"] == pytest.approx(
        linear_summary["total_path_length"], rel=1e-14
    )
    assert eased_summary["max_curvature"] == pytest.approx(
        linear_summary["max_curvature"], rel=1e-14
    )


def test_workspace_warning_checks_uniform_planned_geometry() -> None:
    trajectory = generate_trajectory(CircleCurve(radius=0.05), 5.0, 3, "linear")
    minimum = (0.34, -0.16, 0.94)
    maximum = (0.46, -0.14, 0.96)

    assert not np.any(workspace_violation_mask(trajectory.position, minimum, maximum))
    warnings = check_trajectory_limits(
        trajectory,
        SafetyLimits(workspace_min=minimum, workspace_max=maximum),
    )
    workspace_warning = next(warning for warning in warnings if warning.code == "workspace")
    assert workspace_warning.sample_indices
    assert max(workspace_warning.sample_indices) < len(trajectory.planned_position)
    assert max(workspace_warning.sample_indices) >= trajectory.sample_count


def test_error_metrics_remain_accurate_for_large_finite_coordinates() -> None:
    desired = np.zeros((2, 3), dtype=float)
    actual = np.array([[1e200, 0.0, 0.0], [2e200, 0.0, 0.0]])
    metrics = calculate_error_metrics(desired, actual)

    np.testing.assert_allclose(metrics.instantaneous_error, [1e200, 2e200])
    assert np.all(np.isfinite(metrics.instantaneous_error))
    assert metrics.mean_error == pytest.approx(1.5e200)
    assert metrics.rmse == pytest.approx(np.sqrt(2.5) * 1e200)
    assert metrics.max_error == pytest.approx(2e200)


def test_error_metrics_reject_empty_interpolation_source() -> None:
    with pytest.raises(ValueError, match="empty position series"):
        calculate_error_metrics(
            np.zeros((2, 3)),
            np.empty((0, 3)),
            desired_time_s=np.array([0.0, 1.0]),
            actual_time_s=np.empty(0),
        )


def test_trajectory_data_backfills_planned_fields_for_legacy_construction() -> None:
    t = np.array([0.0, 0.5, 1.0])
    time_s = np.array([0.0, 1.0, 2.0])
    position = np.column_stack((t, np.zeros_like(t), np.zeros_like(t)))
    vectors = np.zeros((3, 3))
    curvature = np.array([2.0, 3.0, 4.0])
    distance = np.array([0.0, 0.5, 1.0])

    # Positional arguments intentionally match the public constructor that
    # existed before planned/geometric fields were appended.
    trajectory = TrajectoryData(
        t,
        time_s,
        position,
        vectors,
        vectors,
        np.zeros(3),
        np.zeros(3),
        curvature,
        distance,
        t,
        "linear",
    )

    np.testing.assert_allclose(trajectory.planned_t, t)
    np.testing.assert_allclose(trajectory.planned_position, position)
    np.testing.assert_allclose(trajectory.planned_curvature, curvature)
    np.testing.assert_allclose(
        trajectory.planned_cumulative_path_length, distance
    )
    assert trajectory.total_path_length == pytest.approx(1.0)
    assert trajectory.max_curvature == pytest.approx(4.0)
