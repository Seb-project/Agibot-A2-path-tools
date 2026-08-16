"""Embedded PyVista viewport for trajectory preview and robot-log overlays."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from xml.etree.ElementTree import ParseError

import numpy as np
import pyvista as pv
from pyvistaqt import QtInteractor
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from robot.urdf_model import RobotVisual, load_urdf_visuals
from robot.workspace_model import (
    WORKSPACE_MODES,
    load_workspace_surfaces,
    points_inside_surfaces,
)
from widgets.draggable_points import indexed_point_callback


class TrajectoryViewport(QWidget):
    """Interactive 3D renderer with efficient named-actor replacement."""

    control_point_moved = Signal(int, object)
    MAX_RENDER_POINTS = 5_000
    MAX_COMPLETED_POINTS = 2_500
    ROBOT_COLOR = "#929aa3"

    COLORS = {
        "planned": "#6c8197",
        "completed": "#2e78b7",
        "hand": "#e5a33d",
        "start": "#4c9a68",
        "end": "#a85959",
        "velocity": "#4c9a68",
        "acceleration": "#b06baa",
        "control": "#8d6fa8",
        "outside": "#c95050",
        "desired": "#4d83be",
        "actual": "#d17a3d",
        "error": "#bd4e4e",
    }

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.plotter = QtInteractor(self)
        self.plotter.set_background("#20252b", top="#303842")
        self.plotter.enable_anti_aliasing("msaa")
        self.plotter.add_axes(line_width=2, labels_off=False)
        self._trajectory: Any | None = None
        self._control_points: np.ndarray | None = None
        self._workspace: Mapping[str, Any] = {}
        self._display: Mapping[str, Any] = {}
        self._log: Any | None = None
        self._log_time_s: float | None = None
        self._sample: Any | None = None
        self._frame = 0
        self._point_widgets_enabled = False
        self._widget_callback: Callable[[int, np.ndarray], None] | None = None
        self._dynamic_meshes: dict[str, pv.DataSet] = {}
        self._dynamic_actors: dict[str, Any] = {}
        self._robot_actors: list[Any] = []
        self._robot_collision_meshes: list[pv.PolyData] = []
        self.robot_model_error: str | None = None
        self._workspace_envelope_meshes: dict[str, dict[str, pv.PolyData]] = {}
        self._workspace_envelope_actors: dict[str, list[Any]] = {}
        self.workspace_envelope_error: str | None = None
        self.path_safety_warnings: tuple[tuple[str, str], ...] = ()
        self._shut_down = False

        self._load_robot_model()
        self._load_workspace_envelopes()

        viewport_layer = QWidget()
        layer_layout = QGridLayout(viewport_layer)
        layer_layout.setContentsMargins(0, 0, 0, 0)
        layer_layout.addWidget(self.plotter.interactor, 0, 0)

        view_panel = QFrame(viewport_layer)
        view_panel.setObjectName("cameraControls")
        view_buttons = QHBoxLayout(view_panel)
        view_buttons.setContentsMargins(7, 7, 7, 7)
        view_buttons.setSpacing(5)
        for label, callback, tooltip in (
            ("Iso", self.plotter.view_isometric, "Isometric view"),
            ("Front", self.plotter.view_xz, "Front view"),
            ("Side", self.plotter.view_yz, "Side view"),
            ("Top", self.plotter.view_xy, "Top view"),
            ("Reset", self._reset_camera, "Fit the complete scene in view"),
        ):
            button = QPushButton(label)
            button.setObjectName("cameraButton")
            button.setToolTip(tooltip)
            button.setMaximumWidth(72)
            # Qt emits a checked boolean from clicked(). PyVista's camera
            # methods accept a render boolean in that position, so passing the
            # signal through directly could reset the camera without drawing it.
            button.clicked.connect(
                lambda _checked=False, action=callback: self._apply_camera_view(action)
            )
            view_buttons.addWidget(button)
        layer_layout.addWidget(
            view_panel,
            0,
            0,
            alignment=Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop,
        )

        self.path_warning_panel = QFrame(viewport_layer)
        self.path_warning_panel.setObjectName("pathWarnings")
        self.path_warning_panel.setMaximumWidth(460)
        warning_layout = QVBoxLayout(self.path_warning_panel)
        warning_layout.setContentsMargins(10, 8, 10, 8)
        warning_layout.setSpacing(3)
        self.path_warning_label = QLabel()
        self.path_warning_label.setWordWrap(True)
        warning_layout.addWidget(self.path_warning_label)
        self.path_warning_panel.hide()
        layer_layout.addWidget(
            self.path_warning_panel,
            0,
            0,
            alignment=Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignBottom,
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(viewport_layer, 1)

    def _apply_camera_view(self, action: Callable[..., Any]) -> None:
        """Apply a camera preset and always render the updated view."""

        action()
        self.plotter.render()

    def _reset_camera(self) -> None:
        """Fit all visible actors and refresh the renderer clipping range."""

        self.plotter.reset_camera(render=False)
        renderer = getattr(self.plotter, "renderer", None)
        if renderer is not None:
            renderer.ResetCameraClippingRange()

    def set_trajectory(
        self,
        trajectory: Any,
        control_points: object | None = None,
        workspace: Mapping[str, Any] | None = None,
        display: Mapping[str, Any] | None = None,
        reset_camera: bool = False,
        initial_frame: int = 0,
    ) -> None:
        """Draw a complete trajectory and reset its animated actors."""

        previous_sample = self._sample if self._trajectory is trajectory else None
        self._trajectory = trajectory
        self._sample = previous_sample
        self._control_points = None if control_points is None else np.asarray(control_points, dtype=float)
        if workspace is not None:
            self._workspace = dict(workspace)
        if display is not None:
            self._display = dict(display)
        self._set_robot_visibility(bool(self._display.get("show_robot", True)))
        self._set_workspace_envelope_mode(
            str(self._display.get("workspace_mode", "none"))
        )

        positions, _geometric_t, _uses_planned = self._path_data(trajectory)
        self._remove_trajectory_actors()
        if len(positions) >= 2:
            rendered_positions = self._decimate_points(positions, self.MAX_RENDER_POINTS)
            self.plotter.add_mesh(
                pv.lines_from_points(rendered_positions),
                name="planned_path",
                color=self.COLORS["planned"],
                line_width=3,
                render_lines_as_tubes=True,
                render=False,
            )
        marker_size = self._marker_size(positions)
        if len(positions):
            self.plotter.add_mesh(
                pv.Sphere(radius=marker_size * 1.15, center=positions[0]),
                name="start_marker",
                color=self.COLORS["start"],
                render=False,
            )
            self.plotter.add_mesh(
                pv.Sphere(radius=marker_size * 1.15, center=positions[-1]),
                name="end_marker",
                color=self.COLORS["end"],
                render=False,
            )
            completed_mesh = pv.lines_from_points(positions[:2])
            completed_actor = self._add_dynamic_mesh(
                "completed_path",
                completed_mesh,
                color=self.COLORS["completed"],
                line_width=6,
                render_lines_as_tubes=True,
            )
            completed_actor.SetVisibility(False)
            hand_actor = self._add_dynamic_mesh(
                "hand_marker",
                pv.Sphere(radius=marker_size * 1.4),
                color=self.COLORS["hand"],
                smooth_shading=True,
            )
            hand_actor.position = tuple(positions[0])

            span = self._scene_span(positions)
            if self._display.get("show_velocity", True):
                actor = self._add_dynamic_mesh(
                    "velocity_arrow",
                    pv.Arrow(direction=(1.0, 0.0, 0.0), scale=span * 0.13),
                    color=self.COLORS["velocity"],
                )
                actor.SetVisibility(False)
            if self._display.get("show_acceleration", False):
                actor = self._add_dynamic_mesh(
                    "acceleration_arrow",
                    pv.Arrow(direction=(1.0, 0.0, 0.0), scale=span * 0.11),
                    color=self.COLORS["acceleration"],
                )
                actor.SetVisibility(False)
            if self._display.get("show_frame", False):
                for axis, direction, color in (
                    ("x", (1.0, 0.0, 0.0), "#d65f5f"),
                    ("y", (0.0, 1.0, 0.0), "#56a36c"),
                    ("z", (0.0, 0.0, 1.0), "#4f7fc9"),
                ):
                    actor = self._add_dynamic_mesh(
                        f"frame_{axis}",
                        pv.Arrow(direction=direction, scale=span * 0.08),
                        color=color,
                    )
                    actor.position = tuple(positions[0])
        self._draw_workspace()
        self._draw_outside_segments()
        self._draw_control_points()
        self._update_grid()
        self._update_path_safety_warnings(positions)
        if previous_sample is None:
            self.set_frame(initial_frame, render=False)
        else:
            self.set_sample(previous_sample, render=False)
        if reset_camera:
            self.plotter.reset_camera()
        self.plotter.render()

    def set_display_options(self, display: Mapping[str, Any]) -> None:
        self._display = dict(display)
        self._set_robot_visibility(bool(self._display.get("show_robot", True)))
        self._set_workspace_envelope_mode(
            str(self._display.get("workspace_mode", "none"))
        )
        if self._trajectory is not None:
            self.set_trajectory(
                self._trajectory,
                self._control_points,
                self._workspace,
                self._display,
                reset_camera=False,
                initial_frame=self._frame,
            )

    def set_workspace(self, workspace: Mapping[str, Any]) -> None:
        self._workspace = dict(workspace)
        if self._trajectory is not None:
            self.set_trajectory(
                self._trajectory,
                self._control_points,
                self._workspace,
                self._display,
                reset_camera=False,
                initial_frame=self._frame,
            )

    def set_frame(self, frame: int, *, render: bool = True) -> None:
        """Render one discrete trajectory sample by frame index."""

        if self._trajectory is None:
            return
        positions = np.asarray(self._trajectory.position, dtype=float)
        if not len(positions):
            return
        resolved = int(np.clip(frame, 0, len(positions) - 1))
        sampler = getattr(self._trajectory, "sample", None)
        if callable(sampler):
            sample = sampler(resolved)
        else:
            velocity = np.asarray(getattr(self._trajectory, "velocity", np.zeros_like(positions)), dtype=float)
            acceleration = np.asarray(
                getattr(self._trajectory, "acceleration", np.zeros_like(positions)), dtype=float
            )
            times = np.asarray(getattr(self._trajectory, "time_s", np.arange(len(positions))), dtype=float)
            parameters = np.asarray(
                getattr(self._trajectory, "t", np.linspace(0.0, 1.0, len(positions))), dtype=float
            )
            sample = SimpleNamespace(
                index=resolved,
                time_s=float(times[resolved]),
                t=float(parameters[resolved]),
                position=positions[resolved],
                velocity=velocity[resolved],
                acceleration=acceleration[resolved],
            )
        self.set_sample(sample, render=render)

    def set_sample(
        self,
        sample: Any,
        *,
        log_time_s: float | None = None,
        render: bool = True,
    ) -> np.ndarray | None:
        """Render a continuous sample and return the displayed hand position."""

        if self._trajectory is None:
            return None
        positions, geometric_t, uses_planned = self._path_data(self._trajectory)
        if not len(positions):
            return None
        self._sample = sample
        self._frame = int(
            np.clip(int(getattr(sample, "index", self._frame)), 0, len(self._trajectory.position) - 1)
        )
        point = self._sample_point(sample, positions, geometric_t, uses_planned)
        completed_points = self._completed_points(sample, point, positions, geometric_t)
        completed_actor = self._dynamic_actors.get("completed_path")
        if len(completed_points) >= 2:
            completed_points = self._decimate_points(completed_points, self.MAX_COMPLETED_POINTS)
            self._copy_dynamic_mesh("completed_path", pv.lines_from_points(completed_points))
            if completed_actor is not None:
                completed_actor.SetVisibility(True)
        elif completed_actor is not None:
            completed_actor.SetVisibility(False)
        hand_actor = self._dynamic_actors.get("hand_marker")
        if hand_actor is not None:
            hand_actor.position = tuple(point)
        scale = self._scene_span(positions)
        if self._display.get("show_velocity", True):
            self._update_vector("velocity_arrow", point, sample.velocity, scale * 0.13)
        if self._display.get("show_acceleration", False):
            self._update_vector("acceleration_arrow", point, sample.acceleration, scale * 0.11)
        if self._display.get("show_frame", False):
            for axis in ("x", "y", "z"):
                actor = self._dynamic_actors.get(f"frame_{axis}")
                if actor is not None:
                    actor.position = tuple(point)
        if log_time_s is not None:
            self._log_time_s = float(log_time_s)
        self._draw_log_frame()
        if render:
            self.plotter.render()
        return point.copy()

    def set_log(self, log: Any | None) -> None:
        """Overlay or clear imported desired/actual paths."""

        self._log = log
        self._log_time_s = None
        self._remove_named("log_desired", "log_actual", "log_desired_point", "log_actual_point", "log_error")
        if log is None:
            self.plotter.render()
            return
        desired = self._log_array(log, "desired", "desired_position", "desired_positions")
        actual = self._log_array(log, "actual", "actual_position", "actual_positions")
        log_times = np.asarray(getattr(log, "time_s", []), dtype=float)
        if log_times.size:
            self._log_time_s = float(log_times[0])
        if len(desired) >= 2:
            self.plotter.add_mesh(
                pv.lines_from_points(self._decimate_points(desired, self.MAX_RENDER_POINTS)),
                name="log_desired", color=self.COLORS["desired"], line_width=3, render=False
            )
        if len(actual) >= 2:
            self.plotter.add_mesh(
                pv.lines_from_points(self._decimate_points(actual, self.MAX_RENDER_POINTS)),
                name="log_actual", color=self.COLORS["actual"], line_width=3, render=False
            )
        if len(desired) and len(actual):
            size = self._marker_size(np.vstack((desired, actual)))
            desired_actor = self._add_dynamic_mesh(
                "log_desired_point", pv.Sphere(radius=size), color=self.COLORS["desired"]
            )
            actual_actor = self._add_dynamic_mesh(
                "log_actual_point", pv.Sphere(radius=size), color=self.COLORS["actual"]
            )
            desired_actor.position = tuple(desired[0])
            actual_actor.position = tuple(actual[0])
            self._add_dynamic_mesh(
                "log_error", pv.Line(desired[0], actual[0]), color=self.COLORS["error"], line_width=3
            )
        self._draw_log_frame()
        self.plotter.render()

    def set_log_time(self, time_s: float, *, render: bool = True) -> None:
        """Move imported-log markers independently of trajectory timestamps."""

        self._log_time_s = float(time_s)
        self._draw_log_frame()
        if render:
            self.plotter.render()

    def enable_control_point_widgets(self, enabled: bool) -> None:
        """Enable stable VTK point widgets when requested and supported."""

        self._point_widgets_enabled = bool(enabled)
        try:
            self.plotter.clear_sphere_widgets()
        except (AttributeError, RuntimeError):
            pass
        if not enabled or self._control_points is None:
            return
        for index, point in enumerate(self._control_points):
            callback = indexed_point_callback(index, self._on_widget_point)
            try:
                self.plotter.add_sphere_widget(
                    callback,
                    center=point,
                    radius=max(self._marker_size(self._control_points) * 1.8, 0.001),
                    color=self.COLORS["control"],
                    selected_color=self.COLORS["hand"],
                    test_callback=False,
                    interaction_event="end",
                )
            except (AttributeError, RuntimeError, TypeError):
                self._point_widgets_enabled = False
                try:
                    self.plotter.clear_sphere_widgets()
                except (AttributeError, RuntimeError):
                    pass
                break

    def close(self) -> bool:
        self.shutdown()
        return super().close()

    def shutdown(self) -> None:
        """Release VTK widgets, actors, and datasets before Qt teardown."""

        if self._shut_down:
            return
        self._shut_down = True
        try:
            self.plotter.clear_sphere_widgets()
        except (AttributeError, RuntimeError):
            pass
        try:
            self.plotter.clear()
        except (AttributeError, RuntimeError):
            pass
        self._dynamic_actors.clear()
        self._dynamic_meshes.clear()
        self._robot_actors.clear()
        self._robot_collision_meshes.clear()
        self._workspace_envelope_actors.clear()
        self._workspace_envelope_meshes.clear()
        self.plotter.close()

    def _load_robot_model(self) -> None:
        """Load the supplied URDF once as a static base-link-frame reference."""

        project_root = Path(__file__).resolve().parents[1]
        urdf_path = project_root / "urdf" / "model.urdf"
        mesh_directory = project_root / "meshes"
        mesh_cache: dict[Path, pv.DataSet] = {}
        try:
            visuals = load_urdf_visuals(urdf_path, mesh_directory)
            for index, visual in enumerate(visuals):
                source = mesh_cache.get(visual.mesh_path)
                if source is None:
                    source = pv.read(visual.mesh_path)
                    mesh_cache[visual.mesh_path] = source
                transformed = source.transform(visual.transform, inplace=False)
                actor = self.plotter.add_mesh(
                    transformed,
                    name=f"robot_{index}_{visual.link_name}",
                    color=self.ROBOT_COLOR,
                    opacity=1.0,
                    ambient=0.22,
                    diffuse=0.78,
                    specular=0.16,
                    specular_power=18.0,
                    pickable=False,
                    render=False,
                )
                self._robot_actors.append(actor)
                self._robot_collision_meshes.append(transformed)
            self._add_proxy_hands(visuals)
        except (
            ParseError,
            FileNotFoundError,
            OSError,
            RuntimeError,
            TypeError,
            ValueError,
        ) as exc:
            self.robot_model_error = str(exc)
            for actor in self._robot_actors:
                try:
                    self.plotter.remove_actor(actor, reset_camera=False, render=False)
                except (KeyError, ValueError, RuntimeError):
                    pass
            self._robot_actors.clear()
            self._robot_collision_meshes.clear()

    def _add_proxy_hands(self, visuals: Iterable[RobotVisual]) -> None:
        """Add conservative hand envelopes when the supplied hand STLs are absent."""

        visual_items = tuple(visuals)
        mesh_links = {visual.link_name for visual in visual_items}
        transforms = {visual.link_name: visual.link_transform for visual in visual_items}
        for side, local_direction in (("left", -1.0), ("right", 1.0)):
            end_link = f"{side}_arm_end"
            if end_link in mesh_links:
                continue
            wrist_transform = transforms.get(f"{side}_arm_link07")
            if wrist_transform is None:
                continue
            # The URDF references a hand mesh that is not present in the asset
            # bundle. This rounded envelope approximates a 16 x 9 x 5 cm hand,
            # overlapping the wrist slightly so it is useful for clearance.
            hand = pv.ParametricEllipsoid(0.09, 0.045, 0.025)
            hand.translate((local_direction * 0.075, 0.0, 0.0), inplace=True)
            hand.transform(wrist_transform, inplace=True)
            actor = self.plotter.add_mesh(
                hand,
                name=f"robot_{side}_hand_proxy",
                color=self.ROBOT_COLOR,
                opacity=1.0,
                smooth_shading=True,
                ambient=0.22,
                diffuse=0.78,
                specular=0.16,
                specular_power=18.0,
                pickable=False,
                render=False,
            )
            self._robot_actors.append(actor)
            self._robot_collision_meshes.append(hand)

    def _load_workspace_envelopes(self) -> None:
        """Load and add the four reach envelopes, initially hidden."""

        project_root = Path(__file__).resolve().parents[1]
        colors = {"palm_down": "#4d9fe6", "palm_free": "#9b87e8"}
        try:
            self._workspace_envelope_meshes = load_workspace_surfaces(
                project_root / "workspace_exports"
            )
            for mode, arm_meshes in self._workspace_envelope_meshes.items():
                self._workspace_envelope_actors[mode] = []
                for arm, mesh in arm_meshes.items():
                    actor = self.plotter.add_mesh(
                        mesh,
                        name=f"workspace_envelope_{mode}_{arm}",
                        color=colors[mode],
                        opacity=0.16,
                        show_edges=True,
                        edge_color=colors[mode],
                        line_width=1.0,
                        pickable=False,
                        render=False,
                    )
                    actor.SetVisibility(False)
                    self._workspace_envelope_actors[mode].append(actor)
        except (FileNotFoundError, OSError, RuntimeError, TypeError, ValueError) as exc:
            self.workspace_envelope_error = str(exc)
            for actors in self._workspace_envelope_actors.values():
                for actor in actors:
                    try:
                        self.plotter.remove_actor(
                            actor, reset_camera=False, render=False
                        )
                    except (KeyError, ValueError, RuntimeError):
                        pass
            self._workspace_envelope_actors.clear()
            self._workspace_envelope_meshes.clear()

    def _set_workspace_envelope_mode(self, mode: str) -> None:
        """Show both arm envelopes for the selected wrist-orientation mode."""

        resolved = mode if mode in WORKSPACE_MODES else "none"
        for actor_mode, actors in self._workspace_envelope_actors.items():
            visible = actor_mode == resolved
            for actor in actors:
                actor.SetVisibility(visible)

    def _update_path_safety_warnings(self, positions: np.ndarray) -> None:
        """Classify the path against robot surfaces and the selected reach volume."""

        self._remove_named("robot_collision_points", "reach_outside_path")
        if not len(positions):
            self.path_safety_warnings = ()
            self.path_warning_panel.hide()
            return

        warning_items: list[tuple[str, str]] = []
        collision = points_inside_surfaces(positions, self._robot_collision_meshes)
        collision_count = int(np.count_nonzero(collision))
        if collision_count:
            warning_items.append(
                (
                    "robot_collision",
                    f"{collision_count} sampled path point(s) intersect the robot model.",
                )
            )
            self.plotter.add_mesh(
                pv.PolyData(positions[collision]),
                name="robot_collision_points",
                color="#ef4444",
                point_size=15,
                render_points_as_spheres=True,
                pickable=False,
                render=False,
            )

        mode = str(self._display.get("workspace_mode", "none"))
        if mode not in WORKSPACE_MODES:
            mode = "none"
        if mode != "none":
            arm_meshes = self._workspace_envelope_meshes.get(mode, {})
            if arm_meshes:
                outside = ~points_inside_surfaces(positions, arm_meshes.values())
                outside_count = int(np.count_nonzero(outside))
                if outside_count:
                    label = "Palm down" if mode == "palm_down" else "Palm free"
                    warning_items.append(
                        (
                            "arm_workspace",
                            f"{outside_count} sampled path point(s) lie outside the "
                            f"{label} arm workspaces.",
                        )
                    )
                    self._draw_masked_segments(
                        "reach_outside_path",
                        positions,
                        outside,
                        color="#f59e0b",
                        line_width=8,
                    )
            elif self.workspace_envelope_error:
                warning_items.append(
                    (
                        "arm_workspace_unavailable",
                        "Workspace envelopes unavailable: "
                        f"{self.workspace_envelope_error}",
                    )
                )

        self.path_safety_warnings = tuple(warning_items)
        messages = [message for _code, message in warning_items]
        if messages:
            self.path_warning_label.setText("PATH WARNING\n⚠ " + "\n⚠ ".join(messages))
            self.path_warning_panel.setStyleSheet(
                "QFrame#pathWarnings { background: rgba(69, 26, 18, 225); "
                "border: 1px solid #f59e0b; border-radius: 8px; } "
                "QFrame#pathWarnings QLabel { color: #fde68a; font-weight: 600; }"
            )
        else:
            workspace_text = (
                " Workspace envelope checking is off."
                if mode == "none"
                else " All sampled points are inside the selected arm workspaces."
            )
            self.path_warning_label.setText(
                "PATH CHECK\n✓ No sampled points intersect the robot model."
                + workspace_text
            )
            self.path_warning_panel.setStyleSheet(
                "QFrame#pathWarnings { background: rgba(17, 55, 42, 220); "
                "border: 1px solid #4c9a68; border-radius: 8px; } "
                "QFrame#pathWarnings QLabel { color: #bbf7d0; font-weight: 600; }"
            )
        self.path_warning_panel.show()

    def _draw_masked_segments(
        self,
        name: str,
        positions: np.ndarray,
        mask: np.ndarray,
        *,
        color: str,
        line_width: float,
    ) -> None:
        """Highlight line segments adjacent to any true mask sample."""

        if len(positions) < 2:
            return
        segment_indexes = np.flatnonzero(mask[:-1] | mask[1:])
        if not len(segment_indexes):
            return
        if len(segment_indexes) > self.MAX_RENDER_POINTS:
            sample = np.linspace(
                0, len(segment_indexes) - 1, self.MAX_RENDER_POINTS, dtype=int
            )
            segment_indexes = segment_indexes[sample]
        points: list[np.ndarray] = []
        for index in segment_indexes:
            points.extend((positions[index], positions[index + 1]))
        mesh = pv.PolyData(np.asarray(points))
        mesh.lines = np.asarray(
            [[2, 2 * index, 2 * index + 1] for index in range(len(segment_indexes))]
        )
        self.plotter.add_mesh(
            mesh,
            name=name,
            color=color,
            line_width=line_width,
            render_lines_as_tubes=True,
            pickable=False,
            render=False,
        )

    def _set_robot_visibility(self, visible: bool) -> None:
        """Show or hide all links without re-reading the large STL files."""

        for actor in self._robot_actors:
            actor.SetVisibility(visible)

    def _on_widget_point(self, index: int, point: np.ndarray) -> None:
        if self._control_points is not None and 0 <= index < len(self._control_points):
            self._control_points[index] = point
            self.control_point_moved.emit(index, point)

    def _draw_control_points(self) -> None:
        self._remove_named("control_points", "control_polygon")
        if (
            self._control_points is None
            or not len(self._control_points)
            or not self._display.get("show_control_points", True)
        ):
            self.enable_control_point_widgets(False)
            return
        points = self._control_points
        self.plotter.add_mesh(
            pv.PolyData(points),
            name="control_points",
            color=self.COLORS["control"],
            point_size=13,
            render_points_as_spheres=True,
            render=False,
        )
        if len(points) >= 2:
            self.plotter.add_mesh(
                pv.lines_from_points(points),
                name="control_polygon",
                color=self.COLORS["control"],
                line_width=2,
                opacity=0.7,
                render=False,
            )
        self.enable_control_point_widgets(bool(self._display.get("drag_control_points", False)))

    def _draw_workspace(self) -> None:
        self._remove_named("workspace")
        if not self._display.get("show_workspace", True) or not self._workspace.get("workspace_enabled", True):
            return
        try:
            bounds = (
                float(self._workspace["x_min"]),
                float(self._workspace["x_max"]),
                float(self._workspace["y_min"]),
                float(self._workspace["y_max"]),
                float(self._workspace["z_min"]),
                float(self._workspace["z_max"]),
            )
        except (KeyError, TypeError, ValueError):
            return
        if bounds[0] > bounds[1] or bounds[2] > bounds[3] or bounds[4] > bounds[5]:
            return
        self.plotter.add_mesh(
            pv.Box(bounds=bounds),
            name="workspace",
            color="#8aa0b4",
            opacity=0.08,
            style="surface",
            show_edges=True,
            edge_color="#718495",
            render=False,
        )

    def _draw_outside_segments(self) -> None:
        self._remove_named("outside_path")
        if (
            self._trajectory is None
            or not self._display.get("show_outside", True)
            or not self._workspace.get("workspace_enabled", True)
        ):
            return
        positions, _geometric_t, _uses_planned = self._path_data(self._trajectory)
        try:
            if (
                float(self._workspace["x_min"]) > float(self._workspace["x_max"])
                or float(self._workspace["y_min"]) > float(self._workspace["y_max"])
                or float(self._workspace["z_min"]) > float(self._workspace["z_max"])
            ):
                return
            outside = (
                (positions[:, 0] < float(self._workspace["x_min"]))
                | (positions[:, 0] > float(self._workspace["x_max"]))
                | (positions[:, 1] < float(self._workspace["y_min"]))
                | (positions[:, 1] > float(self._workspace["y_max"]))
                | (positions[:, 2] < float(self._workspace["z_min"]))
                | (positions[:, 2] > float(self._workspace["z_max"]))
            )
        except (KeyError, TypeError, ValueError):
            return
        segment_indexes = np.flatnonzero(outside[:-1] | outside[1:])
        if not len(segment_indexes):
            return
        if len(segment_indexes) > self.MAX_RENDER_POINTS:
            sample = np.linspace(0, len(segment_indexes) - 1, self.MAX_RENDER_POINTS, dtype=int)
            segment_indexes = segment_indexes[sample]
        points: list[np.ndarray] = []
        for index in segment_indexes:
            points.extend((positions[index], positions[index + 1]))
        mesh = pv.PolyData(np.asarray(points))
        mesh.lines = np.asarray([[2, 2 * i, 2 * i + 1] for i in range(len(segment_indexes))])
        self.plotter.add_mesh(
            mesh,
            name="outside_path",
            color=self.COLORS["outside"],
            line_width=7,
            render_lines_as_tubes=True,
            render=False,
        )

    def _update_grid(self) -> None:
        try:
            self.plotter.remove_bounds_axes()
        except (AttributeError, RuntimeError):
            pass
        if self._display.get("show_grid", True):
            self.plotter.show_grid(
                xtitle="X (m)",
                ytitle="Y (m)",
                ztitle="Z (m)",
                grid="back",
                color="#9da4aa",
                font_size=10,
            )

    def _draw_log_frame(self) -> None:
        if self._log is None:
            return
        desired = self._log_array(self._log, "desired", "desired_position", "desired_positions")
        actual = self._log_array(self._log, "actual", "actual_position", "actual_positions")
        if not len(desired) or not len(actual):
            return
        log_times = np.asarray(getattr(self._log, "time_s", np.arange(len(desired))), dtype=float)
        if not log_times.size:
            return
        current_time = float(log_times[0]) if self._log_time_s is None else self._log_time_s
        index = int(np.argmin(np.abs(log_times - current_time)))
        index = min(index, len(desired) - 1, len(actual) - 1)
        desired_actor = self._dynamic_actors.get("log_desired_point")
        actual_actor = self._dynamic_actors.get("log_actual_point")
        if desired_actor is not None:
            desired_actor.position = tuple(desired[index])
        if actual_actor is not None:
            actual_actor.position = tuple(actual[index])
        self._copy_dynamic_mesh("log_error", pv.Line(desired[index], actual[index]))

    def _update_vector(self, name: str, start: np.ndarray, vector: object, base_scale: float) -> None:
        direction = np.asarray(vector, dtype=float)
        magnitude = float(np.linalg.norm(direction))
        actor = self._dynamic_actors.get(name)
        if actor is None:
            return
        if not np.isfinite(magnitude) or magnitude <= 1e-12:
            actor.SetVisibility(False)
            return
        arrow = pv.Arrow(start=start, direction=direction / magnitude, scale=base_scale)
        self._copy_dynamic_mesh(name, arrow)
        actor.SetVisibility(True)

    def _add_dynamic_mesh(self, name: str, mesh: pv.DataSet, **style: Any) -> Any:
        actor = self.plotter.add_mesh(mesh, name=name, render=False, **style)
        self._dynamic_meshes[name] = mesh
        self._dynamic_actors[name] = actor
        return actor

    def _copy_dynamic_mesh(self, name: str, mesh: pv.DataSet) -> None:
        target = self._dynamic_meshes.get(name)
        if target is not None:
            target.copy_from(mesh)

    @staticmethod
    def _path_data(trajectory: Any) -> tuple[np.ndarray, np.ndarray, bool]:
        """Return full-path positions, geometric parameters, and source kind."""

        planned: np.ndarray | None = None
        for name in ("planned_position", "geometric_position", "planned_positions"):
            raw = getattr(trajectory, name, None)
            if raw is None:
                continue
            candidate = np.asarray(raw, dtype=float)
            if candidate.ndim == 2 and candidate.shape[1:] == (3,) and len(candidate):
                planned = candidate
                break

        uses_planned = planned is not None
        positions = (
            planned
            if planned is not None
            else np.asarray(getattr(trajectory, "position", []), dtype=float)
        )
        if positions.ndim != 2 or positions.shape[1:] != (3,):
            return np.empty((0, 3), dtype=float), np.empty(0, dtype=float), False

        parameter_names = (
            ("geometric_t", "planned_t") if uses_planned else ("t", "normalized_time")
        )
        parameters: np.ndarray | None = None
        for name in parameter_names:
            raw = getattr(trajectory, name, None)
            if raw is None:
                continue
            candidate = np.asarray(raw, dtype=float).reshape(-1)
            if (
                len(candidate) == len(positions)
                and np.all(np.isfinite(candidate))
                and (len(candidate) < 2 or np.all(np.diff(candidate) >= 0.0))
            ):
                parameters = candidate
                break
        if parameters is None:
            parameters = np.linspace(0.0, 1.0, len(positions), dtype=float)
        return positions, parameters, uses_planned

    @staticmethod
    def _sample_point(
        sample: Any,
        positions: np.ndarray,
        geometric_t: np.ndarray,
        uses_planned: bool,
    ) -> np.ndarray:
        """Resolve the exact geometric point for a continuous playback sample."""

        if uses_planned and len(positions) and len(geometric_t) == len(positions):
            parameter = float(np.clip(getattr(sample, "t", geometric_t[0]), geometric_t[0], geometric_t[-1]))
            return np.asarray(
                [np.interp(parameter, geometric_t, positions[:, axis]) for axis in range(3)],
                dtype=float,
            )
        return np.asarray(sample.position, dtype=float)

    @staticmethod
    def _completed_points(
        sample: Any,
        point: np.ndarray,
        positions: np.ndarray,
        geometric_t: np.ndarray,
    ) -> np.ndarray:
        """Build the timing-profile-aware completed portion of the full path."""

        if not len(positions):
            return np.empty((0, 3), dtype=float)
        if len(geometric_t) != len(positions):
            return np.asarray([point], dtype=float)
        parameter = float(np.clip(getattr(sample, "t", geometric_t[0]), geometric_t[0], geometric_t[-1]))
        right = int(np.searchsorted(geometric_t, parameter, side="right"))
        completed = positions[:right].copy()
        if not len(completed):
            completed = np.asarray([point], dtype=float)
        elif np.linalg.norm(completed[-1] - point) > 1e-12:
            completed = np.vstack((completed, point))
        return completed

    @staticmethod
    def _decimate_points(points: np.ndarray, limit: int) -> np.ndarray:
        if len(points) <= limit:
            return points
        indices = np.linspace(0, len(points) - 1, limit, dtype=int)
        return points[np.unique(indices)]

    @staticmethod
    def _log_array(log: Any, *names: str) -> np.ndarray:
        for name in names:
            value = getattr(log, name, None)
            if value is not None:
                return np.asarray(value, dtype=float)
        return np.empty((0, 3), dtype=float)

    @staticmethod
    def _scene_span(positions: np.ndarray) -> float:
        if not len(positions):
            return 0.1
        span = float(np.max(np.ptp(positions, axis=0)))
        return max(span, 0.05)

    @classmethod
    def _marker_size(cls, positions: np.ndarray) -> float:
        return cls._scene_span(positions) * 0.018

    def _remove_named(self, *names: str) -> None:
        for name in names:
            self._dynamic_meshes.pop(name, None)
            self._dynamic_actors.pop(name, None)
            try:
                self.plotter.remove_actor(name, reset_camera=False, render=False)
            except (KeyError, ValueError, RuntimeError):
                pass

    def _remove_trajectory_actors(self) -> None:
        self._remove_named(
            "planned_path",
            "completed_path",
            "hand_marker",
            "start_marker",
            "end_marker",
            "velocity_arrow",
            "acceleration_arrow",
            "frame_x",
            "frame_y",
            "frame_z",
            "workspace",
            "outside_path",
            "control_points",
            "control_polygon",
        )


ViewportWidget = TrajectoryViewport
