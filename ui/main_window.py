"""Main application window connecting geometry, simulation, rendering, and I/O."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import QByteArray, QSettings, QTimer, Qt
from PySide6.QtGui import QAction, QCloseEvent, QKeySequence
from PySide6.QtWidgets import (
    QFileDialog,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QSplitter,
    QStyle,
    QToolBar,
    QWidget,
)

from config import (
    APP_NAME,
    CSV_FILTER,
    DEFAULT_DURATION_S,
    DEFAULT_ORIENTATION_MODE,
    DEFAULT_SAMPLE_COUNT,
    ORIENTATION_MODES,
    PROJECT_FILTER,
    PROJECT_SUFFIX,
    PROJECT_VERSION,
    PYTHON_FILTER,
    SETTINGS_APPLICATION,
    SETTINGS_ORGANIZATION,
    ensure_suffix,
)
from curves import CURVE_TYPES, CubicBezierCurve, create_curve
from robot import export_bezier_script, export_csv, export_python, load_robot_log
from simulation import (
    PlaybackController,
    SafetyLimits,
    TrajectoryWarning,
    check_trajectory_limits,
    generate_trajectory,
    summarize_trajectory,
)
from ui.control_panel import ControlPanel
from ui.graphs import TrajectoryGraphs
from ui.viewport import TrajectoryViewport


def _json_value(value: Any) -> Any:
    """Recursively convert NumPy and tuple values to JSON-native values."""

    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return value


class MainWindow(QMainWindow):
    """Trajectory Studio's resizable desktop shell and application controller."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"{APP_NAME}[*]")
        self.setMinimumSize(1000, 700)
        self.resize(1440, 940)

        self.project_path: Path | None = None
        self.curve_name = next(iter(CURVE_TYPES))
        self.curve = create_curve(self.curve_name)
        self.trajectory: Any | None = None
        self.robot_log: Any | None = None
        self.warnings: list[Any] = []
        self._current_frame = 0
        self._loading_project = False
        self._pending_control_point_move: tuple[int, np.ndarray] | None = None
        self._control_point_update_timer = QTimer(self)
        self._control_point_update_timer.setSingleShot(True)
        self._control_point_update_timer.timeout.connect(self._apply_viewport_point_move)

        self.viewport = TrajectoryViewport()
        self.controls = ControlPanel()
        if self.viewport.robot_model_error:
            robot_toggle = self.controls.display_checks["show_robot"]
            robot_toggle.setChecked(False)
            robot_toggle.setEnabled(False)
            robot_toggle.setToolTip(self.viewport.robot_model_error)
        if self.viewport.workspace_envelope_error:
            self.controls.workspace_mode_combo.setEnabled(False)
            self.controls.workspace_mode_combo.setToolTip(
                self.viewport.workspace_envelope_error
            )
        self.graphs = TrajectoryGraphs()
        self.playback = PlaybackController(parent=self)

        self._build_layout()
        self._create_actions()
        self._create_menus()
        self._create_toolbar()
        self._create_status_bar()
        self._connect_signals()

        self.controls.set_curve_types(tuple(CURVE_TYPES), self.curve_name)
        self._sync_curve_controls()
        self._refresh_trajectory(reset_camera=True, mark_dirty=False)
        self.setWindowModified(False)
        self._restore_window_state()

    def _build_layout(self) -> None:
        top = QSplitter(Qt.Orientation.Horizontal)
        top.addWidget(self.viewport)
        top.addWidget(self.controls)
        top.setStretchFactor(0, 1)
        top.setStretchFactor(1, 0)
        top.setSizes([1040, 360])

        root = QSplitter(Qt.Orientation.Vertical)
        root.addWidget(top)
        root.addWidget(self.graphs)
        root.setStretchFactor(0, 3)
        root.setStretchFactor(1, 1)
        root.setSizes([650, 250])
        self.setCentralWidget(root)
        self._root_splitter = root
        self._top_splitter = top

    def _create_actions(self) -> None:
        style = self.style()
        self.new_action = QAction(style.standardIcon(QStyle.StandardPixmap.SP_FileIcon), "New Project", self)
        self.new_action.setShortcut(QKeySequence.StandardKey.New)
        self.new_action.triggered.connect(self.new_project)
        self.open_action = QAction(style.standardIcon(QStyle.StandardPixmap.SP_DialogOpenButton), "Open Project…", self)
        self.open_action.setShortcut(QKeySequence.StandardKey.Open)
        self.open_action.triggered.connect(self.open_project)
        self.save_action = QAction(style.standardIcon(QStyle.StandardPixmap.SP_DialogSaveButton), "Save Project", self)
        self.save_action.setShortcut(QKeySequence.StandardKey.Save)
        self.save_action.triggered.connect(self.save_project)
        self.save_as_action = QAction("Save Project As…", self)
        self.save_as_action.setShortcut(QKeySequence.StandardKey.SaveAs)
        self.save_as_action.triggered.connect(self.save_project_as)
        self.import_log_action = QAction("Import Robot Log…", self)
        self.import_log_action.triggered.connect(self.import_robot_log)
        self.clear_log_action = QAction("Clear Robot Log", self)
        self.clear_log_action.setEnabled(False)
        self.clear_log_action.triggered.connect(self.clear_robot_log)
        self.quit_action = QAction("Quit", self)
        self.quit_action.setShortcut(QKeySequence.StandardKey.Quit)
        self.quit_action.triggered.connect(self.close)

        self.export_csv_action = QAction("Detailed CSV…", self)
        self.export_csv_action.triggered.connect(lambda: self.export_csv_file(detailed=True))
        self.export_minimal_csv_action = QAction("Minimal CSV…", self)
        self.export_minimal_csv_action.triggered.connect(lambda: self.export_csv_file(detailed=False))
        self.export_python_action = QAction("Standalone Python…", self)
        self.export_python_action.triggered.connect(self.export_python_file)
        self.export_bezier_action = QAction("AgiBot Bézier Script…", self)
        self.export_bezier_action.triggered.connect(self.export_bezier_file)

        self.play_action = QAction(style.standardIcon(QStyle.StandardPixmap.SP_MediaPlay), "Play / Pause", self)
        self.play_action.setShortcut(QKeySequence(Qt.Key.Key_Space))
        self.play_action.triggered.connect(self._toggle_playback)
        self.restart_action = QAction(style.standardIcon(QStyle.StandardPixmap.SP_MediaSkipBackward), "Restart", self)
        self.restart_action.setShortcut(QKeySequence(Qt.Key.Key_R))
        self.restart_action.triggered.connect(self.playback.restart)
        self.step_back_action = QAction("Previous frame", self)
        self.step_back_action.setShortcut(QKeySequence(Qt.Key.Key_Left))
        self.step_back_action.triggered.connect(lambda: self.playback.step(-1))
        self.step_forward_action = QAction("Next frame", self)
        self.step_forward_action.setShortcut(QKeySequence(Qt.Key.Key_Right))
        self.step_forward_action.triggered.connect(lambda: self.playback.step(1))
        self.first_frame_action = QAction("First frame", self)
        self.first_frame_action.setShortcut(QKeySequence(Qt.Key.Key_Home))
        self.first_frame_action.triggered.connect(lambda: self.playback.seek(0))
        self.last_frame_action = QAction("Final frame", self)
        self.last_frame_action.setShortcut(QKeySequence(Qt.Key.Key_End))
        self.last_frame_action.triggered.connect(self._seek_last)

        self.about_action = QAction(f"About {APP_NAME}", self)
        self.about_action.triggered.connect(self.show_about)
        self.safety_action = QAction("Safety Limitations", self)
        self.safety_action.triggered.connect(self.show_safety)

    def _create_menus(self) -> None:
        file_menu = self.menuBar().addMenu("&File")
        file_menu.addActions([self.new_action, self.open_action, self.save_action, self.save_as_action])
        file_menu.addSeparator()
        file_menu.addActions([self.import_log_action, self.clear_log_action])
        export_menu = file_menu.addMenu("Export")
        export_menu.addActions(
            [self.export_csv_action, self.export_minimal_csv_action, self.export_python_action, self.export_bezier_action]
        )
        file_menu.addSeparator()
        file_menu.addAction(self.quit_action)

        playback_menu = self.menuBar().addMenu("&Playback")
        playback_menu.addActions(
            [
                self.play_action,
                self.restart_action,
                self.step_back_action,
                self.step_forward_action,
                self.first_frame_action,
                self.last_frame_action,
            ]
        )
        help_menu = self.menuBar().addMenu("&Help")
        help_menu.addActions([self.safety_action, self.about_action])

    def _create_toolbar(self) -> None:
        toolbar = QToolBar("Main", self)
        toolbar.setObjectName("main_toolbar")
        toolbar.setMovable(True)
        toolbar.addActions([self.new_action, self.open_action, self.save_action])
        toolbar.addSeparator()
        toolbar.addActions([self.play_action, self.restart_action])
        toolbar.addSeparator()
        toolbar.addAction(self.export_csv_action)
        self.addToolBar(toolbar)

    def _create_status_bar(self) -> None:
        self.state_status = QLabel("Stopped")
        self.time_status = QLabel("t = 0.000 s")
        self.position_status = QLabel("position = (—, —, —)")
        self.speed_status = QLabel("speed = —")
        self.acceleration_status = QLabel("accel = —")
        self.curvature_status = QLabel("curvature = —")
        self.error_status = QLabel("")
        for widget in (
            self.state_status,
            self.time_status,
            self.position_status,
            self.speed_status,
            self.acceleration_status,
            self.curvature_status,
            self.error_status,
        ):
            self.statusBar().addPermanentWidget(widget)
        if self.viewport.robot_model_error:
            self.statusBar().showMessage(
                f"Robot model could not be loaded: {self.viewport.robot_model_error}",
                12_000,
            )
        elif self.viewport.workspace_envelope_error:
            self.statusBar().showMessage(
                "Arm workspace envelopes could not be loaded: "
                f"{self.viewport.workspace_envelope_error}",
                12_000,
            )
        else:
            self.statusBar().showMessage(
                "Robot and reach warnings test sampled target points only — swept-volume, "
                "IK, joint-limit and singularity checks are not modelled.",
                12_000,
            )

    def _connect_signals(self) -> None:
        self.controls.curve_changed.connect(self._on_curve_changed)
        self.controls.curve_parameters_changed.connect(self._on_curve_parameters_changed)
        self.controls.control_points_changed.connect(self._on_control_points_changed)
        self.controls.trajectory_settings_changed.connect(self._on_trajectory_settings_changed)
        self.controls.safety_settings_changed.connect(self._on_safety_changed)
        self.controls.display_settings_changed.connect(self._on_display_changed)
        self.controls.play_requested.connect(self.playback.play)
        self.controls.pause_requested.connect(self.playback.pause)
        self.controls.stop_requested.connect(self.playback.stop)
        self.controls.restart_requested.connect(self.playback.restart)
        self.controls.step_requested.connect(self.playback.step)
        self.controls.seek_requested.connect(self.playback.seek)
        self.controls.playback_speed_changed.connect(self.playback.set_speed)
        self.controls.loop_changed.connect(self.playback.set_loop)
        self.viewport.control_point_moved.connect(self._on_viewport_point_moved)
        self.playback.frame_changed.connect(self._on_frame_changed)
        self.playback.sample_changed.connect(self._on_playback_sample)
        self.playback.state_changed.connect(self._on_playback_state_changed)

    def _sync_curve_controls(self) -> None:
        parameters = self.curve.parameters()
        points = parameters.get("control_points", parameters.get("points"))
        self.controls.set_curve_parameters(parameters, points)
        self._sync_bezier_export_availability()

    def _sync_bezier_export_availability(self) -> None:
        """Robot Bézier export supports one cubic (four-point) segment."""

        points = getattr(self.curve, "control_points", ())
        self.export_bezier_action.setEnabled(
            isinstance(self.curve, CubicBezierCurve) and len(points) == 4
        )

    def _on_curve_changed(self, name: str) -> None:
        try:
            curve = create_curve(name)
        except (KeyError, TypeError, ValueError) as exc:
            self._show_error("Curve could not be created", exc)
            return
        self.curve_name = name
        self.curve = curve
        self.controls.set_curve_error(None)
        self._sync_curve_controls()
        self._refresh_trajectory(reset_camera=True)

    def _on_curve_parameters_changed(self, values: dict[str, Any]) -> None:
        previous_parameters = self.curve.parameters()
        try:
            self.curve.update_parameters(values)
            self.controls.set_curve_error(None)
        except (TypeError, ValueError) as exc:
            self.controls.set_curve_error(str(exc))
            return
        if not self._refresh_trajectory():
            # Expression syntax can be valid while its sampled result is not
            # (for example sqrt(-t)). Keep the last valid model/trajectory.
            self.curve.update_parameters(previous_parameters)

    def _on_control_points_changed(self, points: object) -> None:
        if self._loading_project:
            return
        previous_parameters = self.curve.parameters()
        try:
            self.curve.update_parameters({"control_points": np.asarray(points, dtype=float)})
            self.controls.set_curve_error(None)
        except (TypeError, ValueError) as exc:
            self.controls.set_curve_error(str(exc))
            return
        if not self._refresh_trajectory():
            self.curve.update_parameters(previous_parameters)

    def _on_viewport_point_moved(self, index: int, point: object) -> None:
        # Defer rebuilding the VTK point widgets until their callback returns;
        # removing a widget from inside its own VTK callback is unstable on
        # some macOS/VTK combinations. Repeated drag events are coalesced.
        self._pending_control_point_move = (index, np.asarray(point, dtype=float).copy())
        self._control_point_update_timer.start(0)

    def _apply_viewport_point_move(self) -> None:
        if self._pending_control_point_move is None:
            return
        index, point = self._pending_control_point_move
        self._pending_control_point_move = None
        parameters = self.curve.parameters()
        raw_points = parameters.get("control_points", parameters.get("points"))
        if raw_points is None:
            return
        points = np.asarray(raw_points, dtype=float)
        if 0 <= index < len(points):
            points[index] = point
            self.controls.control_point_editor.update_point(index, point)

    def _on_trajectory_settings_changed(self, _duration: float, _samples: int, _profile: str) -> None:
        self._refresh_trajectory()

    def _on_safety_changed(self, settings: dict[str, Any]) -> None:
        self._update_metrics_and_warnings()
        self.viewport.set_workspace(settings)
        self._mark_dirty()

    def _on_display_changed(self, settings: dict[str, Any]) -> None:
        self.viewport.set_display_options(settings)
        self._update_metrics_and_warnings()
        self._mark_dirty()

    def _refresh_trajectory(self, *, reset_camera: bool = False, mark_dirty: bool = True) -> bool:
        settings = self.controls.trajectory_settings()
        try:
            trajectory = generate_trajectory(
                self.curve,
                duration_s=float(settings["duration_s"]),
                sample_count=int(settings["sample_count"]),
                timing_profile=str(settings["timing_profile"]),
            )
        except (TypeError, ValueError, FloatingPointError) as exc:
            self.controls.set_curve_error(str(exc))
            return False
        self.trajectory = trajectory
        self._sync_bezier_export_availability()
        self.controls.set_timeline_range(trajectory.sample_count)
        self.graphs.set_trajectory(trajectory)
        parameters = self.curve.parameters()
        points = parameters.get("control_points", parameters.get("points"))
        self.viewport.set_trajectory(
            trajectory,
            control_points=points,
            workspace=self.controls.safety_settings(),
            display=self.controls.display_settings(),
            reset_camera=reset_camera,
        )
        self.playback.set_trajectory(trajectory)
        self._update_metrics_and_warnings()
        if mark_dirty:
            self._mark_dirty()
        return True

    def _update_metrics_and_warnings(self) -> None:
        if self.trajectory is None:
            return
        summary = summarize_trajectory(self.trajectory)
        if "total_path_length" in summary:
            summary["path_length"] = summary["total_path_length"]
        self.controls.set_summary(summary)
        safety = self.controls.safety_settings()
        self.graphs.set_limits(
            max_speed=(
                float(safety["max_speed"])
                if safety["kinematic_limits_enabled"]
                else None
            ),
            max_acceleration=(
                float(safety["max_acceleration"])
                if safety["kinematic_limits_enabled"]
                else None
            ),
        )
        try:
            limits = SafetyLimits(
                max_speed=float(safety["max_speed"]) if safety["kinematic_limits_enabled"] else None,
                max_acceleration=(
                    float(safety["max_acceleration"]) if safety["kinematic_limits_enabled"] else None
                ),
                workspace_min=(
                    (float(safety["x_min"]), float(safety["y_min"]), float(safety["z_min"]))
                    if safety["workspace_enabled"]
                    else None
                ),
                workspace_max=(
                    (float(safety["x_max"]), float(safety["y_max"]), float(safety["z_max"]))
                    if safety["workspace_enabled"]
                    else None
                ),
            )
            warnings = check_trajectory_limits(self.trajectory, limits)
        except ValueError as exc:
            warning = TrajectoryWarning("invalid_limits", f"Invalid warning limit: {exc}")
            warnings = [warning]
        warnings.extend(
            TrajectoryWarning(code, message)
            for code, message in self.viewport.path_safety_warnings
        )
        self.warnings = warnings
        messages = [warning.message for warning in self.warnings]
        self.controls.set_warnings(messages)

    def _on_frame_changed(self, frame: int) -> None:
        if self.trajectory is None or self.trajectory.sample_count == 0:
            return
        frame = int(np.clip(frame, 0, self.trajectory.sample_count - 1))
        self._current_frame = frame
        self.controls.set_playback_frame(frame)

    def _on_playback_sample(self, sample: Any) -> None:
        """Render and report every continuous QTimer playback sample."""

        if self.trajectory is None:
            return
        mapped_log_time = self._mapped_log_time(float(sample.time_s))
        displayed_position = self.viewport.set_sample(sample, log_time_s=mapped_log_time)
        if displayed_position is None:
            displayed_position = np.asarray(sample.position, dtype=float)
        self.graphs.set_time(sample.time_s)
        self.controls.set_playback_time(sample.time_s, self.trajectory.duration_s)
        self.time_status.setText(f"t = {sample.time_s:.3f} s")
        self.position_status.setText(
            "position = ("
            + ", ".join(f"{value:.4f}" for value in displayed_position)
            + ") m"
        )
        self.speed_status.setText(f"speed = {sample.speed:.4g} m/s")
        self.acceleration_status.setText(f"accel = {sample.acceleration_magnitude:.4g} m/s²")
        self.curvature_status.setText(f"curvature = {sample.curvature:.4g} 1/m")
        if mapped_log_time is not None:
            self.graphs.set_log_time(mapped_log_time)
        self._update_log_error_status(mapped_log_time)

    def _on_playback_state_changed(self, state: object) -> None:
        text = getattr(state, "value", str(state)).replace("_", " ").title()
        self.state_status.setText(text)

    def _toggle_playback(self) -> None:
        toggle = getattr(self.playback, "toggle", None)
        if callable(toggle):
            toggle()
        elif "play" in self.state_status.text().lower():
            self.playback.pause()
        else:
            self.playback.play()

    def _seek_last(self) -> None:
        if self.trajectory is not None:
            self.playback.seek(self.trajectory.sample_count - 1)

    def _project_document(self) -> dict[str, Any]:
        parameters = _json_value(self.curve.parameters())
        safety = self.controls.safety_settings()
        control_points = parameters.get("control_points", parameters.get("points"))
        configured_start = parameters.get("start", parameters.get("start_position"))
        if configured_start is None and control_points:
            configured_start = control_points[0]
        if configured_start is None and self.trajectory is not None:
            configured_start = _json_value(self.trajectory.start_position)
        return {
            "version": PROJECT_VERSION,
            "curve_type": self.curve_name,
            "curve_parameters": parameters,
            "control_points": control_points,
            "start_position": _json_value(configured_start),
            "timing_profile": self.controls.trajectory_settings()["timing_profile"],
            "duration_s": self.controls.trajectory_settings()["duration_s"],
            "sample_count": self.controls.trajectory_settings()["sample_count"],
            "orientation_mode": self.controls.trajectory_settings()["orientation_mode"],
            "workspace_limits": {
                key: safety[key]
                for key in ("workspace_enabled", "x_min", "x_max", "y_min", "y_max", "z_min", "z_max")
            },
            "safety_limits": {
                key: safety[key]
                for key in ("kinematic_limits_enabled", "max_speed", "max_acceleration")
            },
            "display_options": self.controls.display_settings(),
        }

    def new_project(self) -> None:
        if not self._confirm_discard_changes():
            return
        self._loading_project = True
        try:
            self.curve_name = next(iter(CURVE_TYPES))
            self.curve = create_curve(self.curve_name)
            self.controls.set_curve_types(tuple(CURVE_TYPES), self.curve_name)
            self.controls.set_trajectory_settings(
                DEFAULT_DURATION_S,
                DEFAULT_SAMPLE_COUNT,
                "linear",
                DEFAULT_ORIENTATION_MODE,
            )
            self.controls.set_safety_settings({})
            self.controls.set_display_settings({
                "show_robot": True,
                "show_velocity": True,
                "show_acceleration": False,
                "show_frame": False,
                "show_workspace": True,
                "show_outside": True,
                "show_control_points": True,
                "show_grid": True,
                "drag_control_points": False,
                "workspace_mode": "none",
            })
            self.project_path = None
            self._sync_curve_controls()
            self.clear_robot_log()
            self._refresh_trajectory(reset_camera=True, mark_dirty=False)
            self.setWindowModified(False)
        finally:
            self._loading_project = False

    def open_project(self) -> None:
        if not self._confirm_discard_changes():
            return
        filename, _ = QFileDialog.getOpenFileName(self, "Open trajectory project", "", PROJECT_FILTER)
        if not filename:
            return
        try:
            document = json.loads(Path(filename).read_text(encoding="utf-8"))
            self._load_project_document(document)
        except (OSError, json.JSONDecodeError, TypeError, ValueError, KeyError) as exc:
            self._show_error("Project could not be opened", exc)
            return
        self.project_path = Path(filename)
        self.setWindowModified(False)
        self.statusBar().showMessage(f"Opened {self.project_path.name}", 5000)

    def _load_project_document(self, document: dict[str, Any]) -> None:
        if not isinstance(document, dict):
            raise ValueError("project root must be a JSON object")
        version = int(document.get("version", 0))
        if version != PROJECT_VERSION:
            raise ValueError(f"unsupported project version {version}; expected {PROJECT_VERSION}")
        requested_name = str(document["curve_type"])
        curve = create_curve(requested_name)
        name = next(
            (
                display_name
                for display_name, curve_class in CURVE_TYPES.items()
                if isinstance(curve, curve_class)
            ),
            requested_name,
        )
        parameters = dict(document.get("curve_parameters", {}))
        if document.get("control_points") is not None:
            parameters["control_points"] = document["control_points"]
        origin_keys = {"start", "start_position", "control_points", "points", "p0"}
        if document.get("start_position") is not None and not (origin_keys & parameters.keys()):
            parameters["start"] = document["start_position"]
        curve.update_parameters(parameters)

        try:
            duration_s = float(document.get("duration_s", DEFAULT_DURATION_S))
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("duration_s must be numeric") from exc
        if not np.isfinite(duration_s):
            raise ValueError("duration_s must be finite")
        if not self.controls.MIN_DURATION_S <= duration_s <= self.controls.MAX_DURATION_S:
            raise ValueError(
                f"duration_s must be between {self.controls.MIN_DURATION_S:g} and "
                f"{self.controls.MAX_DURATION_S:g} seconds"
            )

        raw_sample_count = document.get("sample_count", DEFAULT_SAMPLE_COUNT)
        if isinstance(raw_sample_count, bool):
            raise ValueError("sample_count must be an integer")
        try:
            numeric_sample_count = float(raw_sample_count)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("sample_count must be an integer") from exc
        if not np.isfinite(numeric_sample_count) or not numeric_sample_count.is_integer():
            raise ValueError("sample_count must be an integer")
        sample_count = int(numeric_sample_count)
        if not self.controls.MIN_SAMPLE_COUNT <= sample_count <= self.controls.MAX_SAMPLE_COUNT:
            raise ValueError(
                f"sample_count must be between {self.controls.MIN_SAMPLE_COUNT} and "
                f"{self.controls.MAX_SAMPLE_COUNT}"
            )
        timing_profile = str(document.get("timing_profile", "linear"))
        orientation_mode = str(
            document.get("orientation_mode", DEFAULT_ORIENTATION_MODE)
        )
        if orientation_mode not in ORIENTATION_MODES:
            choices = ", ".join(ORIENTATION_MODES)
            raise ValueError(
                f"orientation_mode must be one of: {choices}"
            )
        # Validate geometry and expressions before changing any live widgets,
        # so a malformed project cannot partially replace the open project.
        generate_trajectory(curve, duration_s, sample_count, timing_profile)

        workspace_values = document.get("workspace_limits", {})
        safety_values = document.get("safety_limits", {})
        display_values = document.get("display_options", {})
        if not isinstance(workspace_values, dict) or not isinstance(safety_values, dict):
            raise ValueError("workspace_limits and safety_limits must be JSON objects")
        if not isinstance(display_values, dict):
            raise ValueError("display_options must be a JSON object")

        safety: dict[str, Any] = {}
        safety.update(workspace_values)
        safety.update(safety_values)
        for key in (
            "max_speed",
            "max_acceleration",
            "x_min",
            "x_max",
            "y_min",
            "y_max",
            "z_min",
            "z_max",
        ):
            if key in safety:
                try:
                    number = float(safety[key])
                except (TypeError, ValueError, OverflowError) as exc:
                    raise ValueError(f"{key} must be numeric") from exc
                if not np.isfinite(number):
                    raise ValueError(f"{key} must be finite")
                safety[key] = number

        self._loading_project = True
        try:
            self.curve_name = name
            self.curve = curve
            self.controls.set_curve_types(tuple(CURVE_TYPES), name)
            self.controls.set_trajectory_settings(
                duration_s,
                sample_count,
                timing_profile,
                orientation_mode,
            )
            self.controls.set_safety_settings(safety)
            self.controls.set_display_settings(display_values)
            self._sync_curve_controls()
            self.clear_robot_log()
            self._refresh_trajectory(reset_camera=True, mark_dirty=False)
        finally:
            self._loading_project = False

    def save_project(self) -> bool:
        if self.project_path is None:
            return self.save_project_as()
        return self._write_project(self.project_path)

    def save_project_as(self) -> bool:
        filename, _ = QFileDialog.getSaveFileName(self, "Save trajectory project", "trajectory.trajectory.json", PROJECT_FILTER)
        if not filename:
            return False
        path = ensure_suffix(filename, PROJECT_SUFFIX) if not filename.lower().endswith(".json") else Path(filename)
        if self._write_project(path):
            self.project_path = path
            return True
        return False

    def _write_project(self, path: Path) -> bool:
        try:
            path.write_text(json.dumps(self._project_document(), indent=2) + "\n", encoding="utf-8")
        except (OSError, TypeError, ValueError) as exc:
            self._show_error("Project could not be saved", exc)
            return False
        self.setWindowModified(False)
        self.statusBar().showMessage(f"Saved {path.name}", 5000)
        return True

    def export_csv_file(self, *, detailed: bool) -> None:
        if self.trajectory is None or not self._confirm_warning_export():
            return
        default = "trajectory.csv" if detailed else "trajectory_minimal.csv"
        filename, _ = QFileDialog.getSaveFileName(self, "Export trajectory CSV", default, CSV_FILTER)
        if not filename:
            return
        path = ensure_suffix(filename, ".csv")
        try:
            export_csv(self.trajectory, path, detailed=detailed)
        except (OSError, TypeError, ValueError) as exc:
            self._show_error("CSV could not be exported", exc)
            return
        self.statusBar().showMessage(f"Exported {path.name}", 5000)

    def export_python_file(self) -> None:
        if self.trajectory is None or not self._confirm_warning_export():
            return
        filename, _ = QFileDialog.getSaveFileName(self, "Export standalone Python", "trajectory.py", PYTHON_FILTER)
        if not filename:
            return
        path = ensure_suffix(filename, ".py")
        try:
            export_python(self.trajectory, path, curve=self.curve)
        except (OSError, TypeError, ValueError) as exc:
            self._show_error("Python file could not be exported", exc)
            return
        self.statusBar().showMessage(f"Exported {path.name}", 5000)

    def export_bezier_file(self) -> None:
        if not isinstance(self.curve, CubicBezierCurve):
            QMessageBox.information(self, "Bézier export", "Select a single cubic Bézier curve first.")
            return
        if not self._confirm_warning_export():
            return
        label, accepted = QInputDialog.getItem(
            self,
            "AgiBot coordinate mode",
            "Coordinates in generated script:",
            ["Relative to current hand position (recommended)", "Absolute coordinates"],
            0,
            False,
        )
        if not accepted:
            return
        relative = label.startswith("Relative")
        filename, _ = QFileDialog.getSaveFileName(self, "Export AgiBot Bézier script", "follow_bezier.py", PYTHON_FILTER)
        if not filename:
            return
        path = ensure_suffix(filename, ".py")
        try:
            export_bezier_script(
                self.curve,
                path,
                duration_s=float(self.controls.trajectory_settings()["duration_s"]),
                relative=relative,
                orientation_mode=str(
                    self.controls.trajectory_settings()["orientation_mode"]
                ),
            )
        except (OSError, TypeError, ValueError) as exc:
            self._show_error("AgiBot script could not be exported", exc)
            return
        self.statusBar().showMessage(f"Exported {path.name}", 5000)

    def import_robot_log(self) -> None:
        filename, _ = QFileDialog.getOpenFileName(self, "Import robot log", "", CSV_FILTER)
        if not filename:
            return
        try:
            # Playback is time-based, so normalize imperfect row ordering at the
            # UI boundary while the lower-level importer keeps its conservative
            # preserve-order default for library callers.
            log = load_robot_log(filename, sort_by_time=True)
        except (OSError, TypeError, ValueError) as exc:
            self._show_error("Robot log could not be imported", exc)
            return
        self.robot_log = log
        self.viewport.set_log(log)
        errors = self._log_errors(log)
        self.graphs.set_log_error(log.time_s, errors)
        self.clear_log_action.setEnabled(True)
        if len(errors):
            maximum_fallback = float(np.max(errors))
            if maximum_fallback > 0.0:
                normalized = errors / maximum_fallback
                mean_fallback = maximum_fallback * float(np.mean(normalized))
                rmse_fallback = maximum_fallback * float(
                    np.sqrt(np.mean(np.square(normalized)))
                )
            else:
                mean_fallback = rmse_fallback = 0.0
        else:
            mean_fallback = rmse_fallback = maximum_fallback = 0.0
        mean_error = float(getattr(log, "mean_error", mean_fallback))
        rmse = float(getattr(log, "rmse", rmse_fallback))
        maximum = float(getattr(log, "max_error", maximum_fallback))
        self.controls.set_log_summary({"mean_error": mean_error, "rmse": rmse, "max_error": maximum})
        skipped = int(getattr(log, "skipped_rows", 0))
        QMessageBox.information(
            self,
            "Robot log imported",
            f"Loaded {len(errors)} valid rows" + (f"; skipped {skipped} invalid rows" if skipped else "") +
            f".\n\nMean error: {mean_error:.6g} m\nRMSE: {rmse:.6g} m\nMaximum error: {maximum:.6g} m",
        )
        current_sample = self.playback.current_sample
        if current_sample is not None:
            self._on_playback_sample(current_sample)

    def clear_robot_log(self) -> None:
        self.robot_log = None
        self.viewport.set_log(None)
        self.graphs.clear_log()
        self.clear_log_action.setEnabled(False)
        self.error_status.setText("")
        self.controls.set_log_summary(None)

    @staticmethod
    def _log_errors(log: Any) -> np.ndarray:
        for name in ("position_error", "error", "errors", "instantaneous_error"):
            value = getattr(log, name, None)
            if value is not None:
                return np.asarray(value, dtype=float)
        desired = TrajectoryViewport._log_array(log, "desired", "desired_position", "desired_positions")
        actual = TrajectoryViewport._log_array(log, "actual", "actual_position", "actual_positions")
        return np.linalg.norm(actual - desired, axis=1)

    def _mapped_log_time(self, trajectory_time_s: float) -> float | None:
        """Map normalized design playback across the imported log's time span."""

        if self.robot_log is None or self.trajectory is None:
            return None
        log_times = np.asarray(self.robot_log.time_s, dtype=float)
        trajectory_times = np.asarray(self.trajectory.time_s, dtype=float)
        if not len(log_times) or not len(trajectory_times):
            return None
        start = float(trajectory_times[0])
        end = float(trajectory_times[-1])
        if end <= start:
            progress = 0.0
        else:
            progress = float(np.clip((trajectory_time_s - start) / (end - start), 0.0, 1.0))
        log_start = float(np.min(log_times))
        log_end = float(np.max(log_times))
        return log_start + progress * (log_end - log_start)

    def _update_log_error_status(self, log_time_s: float | None) -> None:
        if self.robot_log is None or log_time_s is None:
            self.error_status.setText("")
            self.controls.set_log_current_error(None)
            return
        times = np.asarray(self.robot_log.time_s, dtype=float)
        errors = self._log_errors(self.robot_log)
        if not len(times) or not len(errors):
            self.error_status.setText("")
            self.controls.set_log_current_error(None)
            return
        index = min(int(np.argmin(np.abs(times - log_time_s))), len(errors) - 1)
        self.error_status.setText(f"log error = {errors[index]:.4g} m")
        self.controls.set_log_current_error(float(errors[index]))

    def _confirm_warning_export(self) -> bool:
        if not self.warnings:
            return True
        details = "\n".join(f"• {warning.message}" for warning in self.warnings)
        answer = QMessageBox.warning(
            self,
            "Trajectory limit warning",
            "The trajectory exceeds one or more configured preview limits:\n\n"
            f"{details}\n\nWarnings do not prove whether a path is safe. Export anyway?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        return answer == QMessageBox.StandardButton.Yes

    def _confirm_discard_changes(self) -> bool:
        if not self.isWindowModified():
            return True
        answer = QMessageBox.question(
            self,
            "Unsaved trajectory project",
            "Save changes to the current project?",
            QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Save,
        )
        if answer == QMessageBox.StandardButton.Cancel:
            return False
        if answer == QMessageBox.StandardButton.Save:
            return self.save_project()
        return True

    def _mark_dirty(self) -> None:
        if not self._loading_project:
            self.setWindowModified(True)

    def _show_error(self, title: str, error: Exception) -> None:
        QMessageBox.critical(self, title, str(error))

    def show_about(self) -> None:
        QMessageBox.about(
            self,
            f"About {APP_NAME}",
            "Trajectory Studio designs, samples, animates, charts, and exports 3D Cartesian hand paths.\n\n"
            "Built with PySide6, PyVista, PyQtGraph, NumPy, and SciPy.",
        )

    def show_safety(self) -> None:
        QMessageBox.warning(
            self,
            "Cartesian preview limitations",
            "Robot-mesh and reach-envelope warnings test sampled target points against "
            "approximate visual surfaces. They do not test the swept hand/arm volume, "
            "self-collision, environment collision, joint limits, singularities, or "
            "inverse-kinematics feasibility. A path without a warning may still be unsafe "
            "or unreachable. Clear the complete physical workspace before running exported "
            "code, review it for your exact controller version, and retain the typed "
            "confirmation prompt.",
        )

    def _restore_window_state(self) -> None:
        settings = QSettings(SETTINGS_ORGANIZATION, SETTINGS_APPLICATION)
        geometry = settings.value("window_geometry")
        state = settings.value("window_state")
        if isinstance(geometry, QByteArray):
            self.restoreGeometry(geometry)
        if isinstance(state, QByteArray):
            self.restoreState(state)

    def closeEvent(self, event: QCloseEvent) -> None:
        if not self._confirm_discard_changes():
            event.ignore()
            return
        settings = QSettings(SETTINGS_ORGANIZATION, SETTINGS_APPLICATION)
        settings.setValue("window_geometry", self.saveGeometry())
        settings.setValue("window_state", self.saveState())
        self.playback.stop()
        self.viewport.shutdown()
        event.accept()
