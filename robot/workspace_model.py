"""Reach-envelope loading and point-in-surface checks for the 3D preview."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
import warnings

import numpy as np
import pyvista as pv


WORKSPACE_MODES = ("none", "palm_down", "palm_free")
WORKSPACE_FILES = {
    "palm_down": {
        "left": "left_flat_wrist.obj",
        "right": "right_flat_wrist.obj",
    },
    "palm_free": {
        "left": "left_free_wrist.obj",
        "right": "right_free_wrist.obj",
    },
}


def load_workspace_surfaces(
    directory: str | Path,
) -> dict[str, dict[str, pv.PolyData]]:
    """Load the four supplied base-link-frame arm reach envelopes."""

    directory = Path(directory)
    result: dict[str, dict[str, pv.PolyData]] = {}
    for mode, arm_files in WORKSPACE_FILES.items():
        result[mode] = {}
        for arm, filename in arm_files.items():
            path = directory / filename
            if not path.is_file():
                raise FileNotFoundError(f"workspace mesh not found: {path}")
            mesh = pv.read(path)
            if not isinstance(mesh, pv.PolyData):
                mesh = mesh.extract_surface()
            if mesh.n_points == 0 or mesh.n_cells == 0:
                raise ValueError(f"workspace mesh is empty: {path}")
            result[mode][arm] = mesh
    return result


def points_inside_surfaces(
    points: object,
    surfaces: Iterable[pv.PolyData],
    *,
    tolerance: float = 1e-5,
) -> np.ndarray:
    """Return whether each XYZ point is enclosed by at least one surface.

    An axis-aligned bounds pass avoids running VTK containment against robot
    links that are nowhere near the path. Surface checking is disabled because
    the supplied robot STL links and the two flat-wrist envelopes contain small
    boundary defects even though they remain usable visual volumes.
    """

    values = np.asarray(points, dtype=float)
    if values.ndim != 2 or values.shape[1:] != (3,):
        raise ValueError("points must have shape (N, 3)")
    if not np.all(np.isfinite(values)):
        raise ValueError("points must be finite")
    inside = np.zeros(len(values), dtype=bool)
    if not len(values):
        return inside

    padding = max(float(tolerance), 0.0)
    for surface in surfaces:
        bounds = surface.bounds
        candidates = np.flatnonzero(
            ~inside
            & (values[:, 0] >= bounds[0] - padding)
            & (values[:, 0] <= bounds[1] + padding)
            & (values[:, 1] >= bounds[2] - padding)
            & (values[:, 1] <= bounds[3] + padding)
            & (values[:, 2] >= bounds[4] - padding)
            & (values[:, 2] <= bounds[5] + padding)
        )
        if not len(candidates):
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            selected = pv.PolyData(values[candidates]).select_enclosed_points(
                surface,
                tolerance=padding,
                check_surface=False,
            )
        selected_values = np.asarray(selected["SelectedPoints"], dtype=bool)
        inside[candidates[selected_values]] = True
    return inside
