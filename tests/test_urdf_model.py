"""Tests for the static URDF visual model loader."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from robot.urdf_model import load_urdf_visuals
from robot.workspace_model import load_workspace_surfaces, points_inside_surfaces


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_supplied_robot_urdf_resolves_all_mesh_visuals() -> None:
    visuals = load_urdf_visuals(
        PROJECT_ROOT / "urdf" / "model.urdf",
        PROJECT_ROOT / "meshes",
    )

    assert len(visuals) == 33
    assert {visual.link_name for visual in visuals} >= {
        "base_link",
        "left_hip_pitch",
        "right_hip_pitch",
        "left_arm_link07",
        "right_arm_link07",
        "head_link2",
    }
    assert all(visual.mesh_path.is_file() for visual in visuals)
    assert all(np.all(np.isfinite(visual.link_transform)) for visual in visuals)
    assert all(np.all(np.isfinite(visual.transform)) for visual in visuals)


def test_zero_pose_is_expressed_in_base_link_coordinates() -> None:
    visuals = load_urdf_visuals(
        PROJECT_ROOT / "urdf" / "model.urdf",
        PROJECT_ROOT / "meshes",
    )
    by_link = {visual.link_name: visual for visual in visuals}

    np.testing.assert_allclose(
        by_link["base_link"].link_transform, np.eye(4), atol=1e-12
    )
    np.testing.assert_allclose(
        by_link["left_arm_link07"].transform[:3, 3],
        (-0.02779002, 0.7005, 0.34209998),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        by_link["right_arm_link07"].transform[:3, 3],
        (-0.02778998, -0.7005, 0.34210002),
        atol=1e-6,
    )
    assert np.linalg.det(by_link["right_arm_link07"].transform[:3, :3]) < 0.0


def test_workspace_surfaces_load_and_classify_reach_points() -> None:
    surfaces = load_workspace_surfaces(PROJECT_ROOT / "workspace_exports")

    assert set(surfaces) == {"palm_down", "palm_free"}
    assert all(set(arms) == {"left", "right"} for arms in surfaces.values())
    points = np.array(
        [
            [0.224, -0.251, 0.093],
            [0.224, 0.251, 0.093],
            [2.0, 2.0, 2.0],
        ]
    )
    inside = points_inside_surfaces(points, surfaces["palm_down"].values())
    np.testing.assert_array_equal(inside, [True, True, False])
