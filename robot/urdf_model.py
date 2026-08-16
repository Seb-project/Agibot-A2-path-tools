"""Small, dependency-light URDF visual loader for the static robot preview."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


@dataclass(frozen=True)
class RobotVisual:
    """One mesh visual expressed in the URDF root-link coordinate frame."""

    link_name: str
    mesh_path: Path
    link_transform: np.ndarray
    transform: np.ndarray
    color: tuple[float, float, float, float]


def _vector(text: str | None, default: tuple[float, float, float]) -> np.ndarray:
    """Parse a finite three-component URDF vector."""

    if text is None:
        return np.asarray(default, dtype=float)
    try:
        values = np.asarray([float(value) for value in text.split()], dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"invalid URDF vector {text!r}") from exc
    if values.shape != (3,) or not np.all(np.isfinite(values)):
        raise ValueError(f"invalid URDF vector {text!r}")
    return values


def _origin_matrix(element: ET.Element) -> np.ndarray:
    """Return the standard URDF xyz + fixed-axis roll/pitch/yaw transform."""

    origin = element.find("origin")
    xyz = _vector(None if origin is None else origin.get("xyz"), (0.0, 0.0, 0.0))
    roll, pitch, yaw = _vector(
        None if origin is None else origin.get("rpy"), (0.0, 0.0, 0.0)
    )
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    rotation_x = np.array(((1.0, 0.0, 0.0), (0.0, cr, -sr), (0.0, sr, cr)))
    rotation_y = np.array(((cp, 0.0, sp), (0.0, 1.0, 0.0), (-sp, 0.0, cp)))
    rotation_z = np.array(((cy, -sy, 0.0), (sy, cy, 0.0), (0.0, 0.0, 1.0)))
    result = np.eye(4, dtype=float)
    result[:3, :3] = rotation_z @ rotation_y @ rotation_x
    result[:3, 3] = xyz
    return result


def _axis_rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    """Return a homogeneous axis-angle rotation matrix."""

    length = float(np.linalg.norm(axis))
    if not np.isfinite(length) or length <= 1e-12:
        raise ValueError("URDF joint axis must be non-zero")
    x, y, z = axis / length
    cosine, sine = np.cos(angle), np.sin(angle)
    complement = 1.0 - cosine
    result = np.eye(4, dtype=float)
    result[:3, :3] = np.array(
        (
            (
                cosine + x * x * complement,
                x * y * complement - z * sine,
                x * z * complement + y * sine,
            ),
            (
                y * x * complement + z * sine,
                cosine + y * y * complement,
                y * z * complement - x * sine,
            ),
            (
                z * x * complement - y * sine,
                z * y * complement + x * sine,
                cosine + z * z * complement,
            ),
        )
    )
    return result


def _joint_motion(joint: ET.Element, position: float) -> np.ndarray:
    """Return a joint's variable transform for a static position."""

    joint_type = joint.get("type", "fixed")
    if joint_type == "fixed":
        return np.eye(4, dtype=float)
    if not np.isfinite(position):
        raise ValueError(f"joint {joint.get('name', '')!r} position must be finite")
    axis_element = joint.find("axis")
    axis = _vector(
        None if axis_element is None else axis_element.get("xyz"), (1.0, 0.0, 0.0)
    )
    if joint_type in {"revolute", "continuous"}:
        return _axis_rotation(axis, position)
    if joint_type == "prismatic":
        length = float(np.linalg.norm(axis))
        if length <= 1e-12:
            raise ValueError("URDF joint axis must be non-zero")
        result = np.eye(4, dtype=float)
        result[:3, 3] = axis / length * position
        return result
    raise ValueError(f"unsupported URDF joint type {joint_type!r}")


def _mesh_path(filename: str, mesh_directory: Path) -> Path:
    """Resolve the repository's flattened mesh folder from a package URI."""

    candidate = mesh_directory / Path(filename).name
    if not candidate.is_file():
        raise FileNotFoundError(f"URDF mesh not found: {candidate}")
    return candidate


def load_urdf_visuals(
    urdf_path: str | Path,
    mesh_directory: str | Path,
    joint_positions: Mapping[str, float] | None = None,
) -> tuple[RobotVisual, ...]:
    """Load mesh visuals and resolve their transforms into the root-link frame.

    Joint positions default to zero. Primitive visuals in the URDF are reference
    sites rather than robot surfaces, so only visuals backed by mesh files are
    returned.
    """

    urdf_path = Path(urdf_path)
    mesh_directory = Path(mesh_directory)
    positions = {} if joint_positions is None else dict(joint_positions)
    root = ET.parse(urdf_path).getroot()
    links = {link.get("name", ""): link for link in root.findall("link")}
    if "" in links:
        raise ValueError("every URDF link must have a name")

    parent_joints: dict[str, ET.Element] = {}
    for joint in root.findall("joint"):
        parent = joint.find("parent")
        child = joint.find("child")
        parent_name = None if parent is None else parent.get("link")
        child_name = None if child is None else child.get("link")
        if parent_name not in links or child_name not in links:
            raise ValueError(f"joint {joint.get('name', '')!r} references an unknown link")
        if child_name in parent_joints:
            raise ValueError(f"link {child_name!r} has more than one parent joint")
        parent_joints[child_name] = joint

    world_transforms: dict[str, np.ndarray] = {}
    resolving: set[str] = set()

    def world_transform(link_name: str) -> np.ndarray:
        cached = world_transforms.get(link_name)
        if cached is not None:
            return cached
        if link_name in resolving:
            raise ValueError("URDF joint graph contains a cycle")
        resolving.add(link_name)
        joint = parent_joints.get(link_name)
        if joint is None:
            transform = np.eye(4, dtype=float)
        else:
            parent_element = joint.find("parent")
            assert parent_element is not None
            parent_name = parent_element.get("link", "")
            joint_name = joint.get("name", "")
            try:
                position = float(positions.get(joint_name, 0.0))
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"joint {joint_name!r} position must be numeric") from exc
            transform = (
                world_transform(parent_name)
                @ _origin_matrix(joint)
                @ _joint_motion(joint, position)
            )
        resolving.remove(link_name)
        world_transforms[link_name] = transform
        return transform

    visuals: list[RobotVisual] = []
    default_color = (0.68, 0.74, 0.80, 1.0)
    for link_name, link in links.items():
        link_transform = world_transform(link_name)
        for visual in link.findall("visual"):
            mesh = visual.find("geometry/mesh")
            if mesh is None:
                continue
            filename = mesh.get("filename")
            if not filename:
                raise ValueError(f"mesh visual on link {link_name!r} has no filename")
            scale = _vector(mesh.get("scale"), (1.0, 1.0, 1.0))
            scale_matrix = np.eye(4, dtype=float)
            scale_matrix[:3, :3] = np.diag(scale)
            color_element = visual.find("material/color")
            color = default_color
            if color_element is not None and color_element.get("rgba"):
                try:
                    values = tuple(
                        float(value)
                        for value in color_element.get("rgba", "").split()
                    )
                except (TypeError, ValueError, OverflowError) as exc:
                    raise ValueError(f"invalid material color on link {link_name!r}") from exc
                if len(values) != 4 or not np.all(np.isfinite(values)):
                    raise ValueError(f"invalid material color on link {link_name!r}")
                color = values
            visuals.append(
                RobotVisual(
                    link_name=link_name,
                    mesh_path=_mesh_path(filename, mesh_directory),
                    link_transform=link_transform.copy(),
                    transform=link_transform @ _origin_matrix(visual) @ scale_matrix,
                    color=color,
                )
            )
    if not visuals:
        raise ValueError(f"URDF contains no mesh visuals: {urdf_path}")
    return tuple(visuals)
