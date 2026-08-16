"""Right-hand controls for curve design, playback, and safety settings."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from config import (
    DEFAULT_DURATION_S,
    DEFAULT_MAX_ACCELERATION_M_S2,
    DEFAULT_MAX_SPEED_M_S,
    DEFAULT_ORIENTATION_MODE,
    DEFAULT_SAMPLE_COUNT,
    DEFAULT_WORKSPACE,
    ORIENTATION_MODES,
)
from widgets import ControlPointEditor, ParameterEditor


class ControlPanel(QWidget):
    """Control surface whose signals are consumed by :class:`MainWindow`."""

    MIN_DURATION_S = 0.05
    MAX_DURATION_S = 86_400.0
    MIN_SAMPLE_COUNT = 3
    MAX_SAMPLE_COUNT = 100_000

    curve_changed = Signal(str)
    curve_parameters_changed = Signal(dict)
    control_points_changed = Signal(object)
    trajectory_settings_changed = Signal(float, int, str)
    safety_settings_changed = Signal(dict)
    display_settings_changed = Signal(dict)
    play_requested = Signal()
    pause_requested = Signal()
    stop_requested = Signal()
    restart_requested = Signal()
    step_requested = Signal(int)
    seek_requested = Signal(int)
    playback_speed_changed = Signal(float)
    loop_changed = Signal(bool)

    TIMING_PROFILES = (
        ("Linear", "linear"),
        ("Smoothstep", "smoothstep"),
        ("Quintic smoothstep", "quintic_smoothstep"),
        ("Ease in", "ease_in"),
        ("Ease out", "ease_out"),
        ("Ease in-out", "ease_in_out"),
    )

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumWidth(330)
        self.setMaximumWidth(500)
        self._loading = False

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_design_tab(), "Design")
        self.tabs.addTab(self._build_playback_tab(), "Playback")
        self.tabs.addTab(self._build_safety_tab(), "Safety")
        self.tabs.addTab(self._build_display_tab(), "Display")
        self.tabs.addTab(self._build_summary_tab(), "Summary")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(self.tabs)

    def _scroll_tab(self, body: QWidget) -> QScrollArea:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setWidget(body)
        return scroll

    def _build_design_tab(self) -> QWidget:
        body = QWidget()
        layout = QVBoxLayout(body)

        form = QFormLayout()
        self.curve_combo = QComboBox()
        self.curve_combo.currentTextChanged.connect(self._on_curve_changed)
        form.addRow("Curve", self.curve_combo)

        self.duration_spin = QDoubleSpinBox()
        self.duration_spin.setRange(self.MIN_DURATION_S, self.MAX_DURATION_S)
        self.duration_spin.setDecimals(3)
        self.duration_spin.setValue(DEFAULT_DURATION_S)
        self.duration_spin.setSuffix(" s")
        self.duration_spin.valueChanged.connect(self._emit_trajectory_settings)
        form.addRow("Duration", self.duration_spin)

        self.samples_spin = QSpinBox()
        self.samples_spin.setRange(self.MIN_SAMPLE_COUNT, self.MAX_SAMPLE_COUNT)
        self.samples_spin.setValue(DEFAULT_SAMPLE_COUNT)
        self.samples_spin.valueChanged.connect(self._emit_trajectory_settings)
        form.addRow("Samples", self.samples_spin)

        self.orientation_combo = QComboBox()
        orientation_labels = {
            "free": "Free",
            "maintain": "Maintain",
            "palm_down": "Palm down",
            "palm_down_at_end": "Palm down at end",
        }
        for mode in ORIENTATION_MODES:
            self.orientation_combo.addItem(orientation_labels[mode], mode)
        self.orientation_combo.setCurrentIndex(
            self.orientation_combo.findData(DEFAULT_ORIENTATION_MODE)
        )
        self.orientation_combo.setToolTip(
            "How the hand orientation is controlled while the Cartesian path is followed."
        )
        self.orientation_combo.currentIndexChanged.connect(self._emit_trajectory_settings)
        form.addRow("Orientation", self.orientation_combo)

        self.timing_combo = QComboBox()
        for label, value in self.TIMING_PROFILES:
            self.timing_combo.addItem(label, value)
        self.timing_combo.currentIndexChanged.connect(self._emit_trajectory_settings)
        form.addRow("Timing profile", self.timing_combo)
        layout.addLayout(form)

        parameter_group = QGroupBox("Curve parameters")
        parameter_layout = QVBoxLayout(parameter_group)
        self.parameter_editor = ParameterEditor()
        self.parameter_editor.parameters_changed.connect(self._on_parameter_values)
        parameter_layout.addWidget(self.parameter_editor)
        layout.addWidget(parameter_group)

        self.control_point_group = QGroupBox("Bézier control points")
        control_layout = QVBoxLayout(self.control_point_group)
        self.control_point_editor = ControlPointEditor()
        self.control_point_editor.setMinimumHeight(150)
        self.control_point_editor.points_changed.connect(self.control_points_changed)
        control_layout.addWidget(self.control_point_editor)
        self.drag_points_check = QCheckBox("Enable viewport point widgets")
        self.drag_points_check.setToolTip("Numeric editing remains available when VTK point widgets are unsupported.")
        self.drag_points_check.toggled.connect(self._emit_display_settings)
        control_layout.addWidget(self.drag_points_check)
        layout.addWidget(self.control_point_group)

        self.curve_error_label = QLabel()
        self.curve_error_label.setWordWrap(True)
        self.curve_error_label.setStyleSheet("color: #c94f4f;")
        self.curve_error_label.hide()
        layout.addWidget(self.curve_error_label)
        layout.addStretch(1)
        return self._scroll_tab(body)

    def _build_playback_tab(self) -> QWidget:
        body = QWidget()
        layout = QVBoxLayout(body)
        buttons = QGridLayout()
        self.restart_button = QPushButton("⏮ Restart")
        self.step_back_button = QPushButton("◀ Step")
        self.play_button = QPushButton("▶ Play")
        self.pause_button = QPushButton("⏸ Pause")
        self.step_forward_button = QPushButton("Step ▶")
        self.stop_button = QPushButton("⏹ Stop")
        buttons.addWidget(self.restart_button, 0, 0)
        buttons.addWidget(self.play_button, 0, 1)
        buttons.addWidget(self.pause_button, 0, 2)
        buttons.addWidget(self.step_back_button, 1, 0)
        buttons.addWidget(self.stop_button, 1, 1)
        buttons.addWidget(self.step_forward_button, 1, 2)
        self.restart_button.clicked.connect(self.restart_requested)
        self.play_button.clicked.connect(self.play_requested)
        self.pause_button.clicked.connect(self.pause_requested)
        self.stop_button.clicked.connect(self.stop_requested)
        self.step_back_button.clicked.connect(lambda: self.step_requested.emit(-1))
        self.step_forward_button.clicked.connect(lambda: self.step_requested.emit(1))
        layout.addLayout(buttons)

        self.timeline = QSlider(Qt.Orientation.Horizontal)
        self.timeline.setRange(0, DEFAULT_SAMPLE_COUNT - 1)
        # ``valueChanged`` covers handle drags, groove clicks, and keyboard
        # navigation. Programmatic updates use the signal-blocked helpers below.
        self.timeline.valueChanged.connect(self.seek_requested)
        layout.addWidget(self.timeline)

        form = QFormLayout()
        self.time_label = QLabel("0.000 / 5.000 s")
        form.addRow("Time", self.time_label)
        self.playback_speed_combo = QComboBox()
        for speed in (0.25, 0.5, 1.0, 2.0, 4.0):
            self.playback_speed_combo.addItem(f"{speed:g}×", speed)
        self.playback_speed_combo.setCurrentIndex(2)
        self.playback_speed_combo.currentIndexChanged.connect(
            lambda: self.playback_speed_changed.emit(float(self.playback_speed_combo.currentData()))
        )
        form.addRow("Playback speed", self.playback_speed_combo)
        self.loop_check = QCheckBox("Loop at end")
        self.loop_check.toggled.connect(self.loop_changed)
        form.addRow("", self.loop_check)
        layout.addLayout(form)
        layout.addStretch(1)
        return body

    def _build_safety_tab(self) -> QWidget:
        body = QWidget()
        layout = QVBoxLayout(body)

        self.kinematic_limits_group = QGroupBox("Kinematic warning limits")
        self.kinematic_limits_group.setCheckable(True)
        self.kinematic_limits_group.setChecked(True)
        limits_form = QFormLayout(self.kinematic_limits_group)
        self.max_speed_spin = self._limit_spin(DEFAULT_MAX_SPEED_M_S, " m/s")
        self.max_acceleration_spin = self._limit_spin(DEFAULT_MAX_ACCELERATION_M_S2, " m/s²")
        limits_form.addRow("Maximum speed", self.max_speed_spin)
        limits_form.addRow("Maximum acceleration", self.max_acceleration_spin)
        layout.addWidget(self.kinematic_limits_group)

        self.workspace_group = QGroupBox("Cartesian workspace")
        self.workspace_group.setCheckable(True)
        self.workspace_group.setChecked(True)
        workspace_form = QGridLayout(self.workspace_group)
        workspace_form.addWidget(QLabel("Axis"), 0, 0)
        workspace_form.addWidget(QLabel("Minimum"), 0, 1)
        workspace_form.addWidget(QLabel("Maximum"), 0, 2)
        self.workspace_spins: dict[str, QDoubleSpinBox] = {}
        for row, axis in enumerate(("x", "y", "z"), start=1):
            workspace_form.addWidget(QLabel(axis.upper()), row, 0)
            for column, bound in enumerate(("min", "max"), start=1):
                name = f"{axis}_{bound}"
                box = self._limit_spin(DEFAULT_WORKSPACE[name], " m", -1_000.0, 1_000.0)
                self.workspace_spins[name] = box
                workspace_form.addWidget(box, row, column)
        layout.addWidget(self.workspace_group)

        safety_note = QLabel(
            "Warnings are advisory and test sampled target points only. They do not model "
            "the swept hand/arm volume, self-collision, environment collision, joint limits, "
            "singularities, or inverse-kinematics feasibility."
        )
        safety_note.setWordWrap(True)
        safety_note.setStyleSheet("color: #aa6f00;")
        layout.addWidget(safety_note)
        layout.addStretch(1)

        self.kinematic_limits_group.toggled.connect(self._emit_safety_settings)
        self.workspace_group.toggled.connect(self._emit_safety_settings)
        for box in (self.max_speed_spin, self.max_acceleration_spin, *self.workspace_spins.values()):
            box.valueChanged.connect(self._emit_safety_settings)
        return self._scroll_tab(body)

    def _build_display_tab(self) -> QWidget:
        body = QWidget()
        layout = QVBoxLayout(body)
        self.display_checks: dict[str, QCheckBox] = {}
        defaults = {
            "show_robot": True,
            "show_velocity": True,
            "show_acceleration": False,
            "show_frame": False,
            "show_workspace": True,
            "show_outside": True,
            "show_control_points": True,
            "show_grid": True,
        }
        labels = {
            "show_robot": "Static robot model",
            "show_velocity": "Velocity arrow",
            "show_acceleration": "Acceleration arrow",
            "show_frame": "Local XYZ frame",
            "show_workspace": "Workspace box",
            "show_outside": "Out-of-workspace path",
            "show_control_points": "Bézier control polygon",
            "show_grid": "Grid and labelled axes",
        }
        for key, checked in defaults.items():
            checkbox = QCheckBox(labels[key])
            checkbox.setChecked(checked)
            checkbox.toggled.connect(self._emit_display_settings)
            self.display_checks[key] = checkbox
            layout.addWidget(checkbox)

        workspace_form = QFormLayout()
        self.workspace_mode_combo = QComboBox()
        self.workspace_mode_combo.addItem("None", "none")
        self.workspace_mode_combo.addItem("Palm down", "palm_down")
        self.workspace_mode_combo.addItem("Palm free", "palm_free")
        self.workspace_mode_combo.setToolTip(
            "Show the approximate left- and right-arm reach envelopes."
        )
        self.workspace_mode_combo.currentIndexChanged.connect(
            self._emit_display_settings
        )
        workspace_form.addRow("Arm workspace", self.workspace_mode_combo)
        layout.addLayout(workspace_form)
        layout.addStretch(1)
        return body

    def _build_summary_tab(self) -> QWidget:
        body = QWidget()
        layout = QVBoxLayout(body)
        form = QFormLayout()
        keys = (
            ("path_length", "Total path length"),
            ("max_speed", "Maximum speed"),
            ("mean_speed", "Mean speed"),
            ("max_acceleration", "Maximum acceleration"),
            ("max_curvature", "Maximum curvature"),
            ("start_position", "Start position"),
            ("end_position", "End position"),
            ("duration", "Duration"),
            ("sample_count", "Sample count"),
        )
        self.summary_labels: dict[str, QLabel] = {}
        for key, label in keys:
            value_label = QLabel("—")
            value_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            value_label.setWordWrap(True)
            self.summary_labels[key] = value_label
            form.addRow(label, value_label)
        layout.addLayout(form)
        self.warning_label = QLabel("No limit warnings")
        self.warning_label.setWordWrap(True)
        layout.addWidget(self.warning_label)

        self.log_summary_group = QGroupBox("Imported robot log")
        log_form = QFormLayout(self.log_summary_group)
        self.log_summary_labels: dict[str, QLabel] = {}
        for key, label in (
            ("instantaneous_error", "Current error"),
            ("mean_error", "Mean error"),
            ("rmse", "RMSE"),
            ("max_error", "Maximum error"),
        ):
            value_label = QLabel("—")
            self.log_summary_labels[key] = value_label
            log_form.addRow(label, value_label)
        self.log_summary_group.hide()
        layout.addWidget(self.log_summary_group)
        layout.addStretch(1)
        return self._scroll_tab(body)

    def _limit_spin(
        self,
        value: float,
        suffix: str,
        minimum: float = 0.0,
        maximum: float = 100_000.0,
    ) -> QDoubleSpinBox:
        box = QDoubleSpinBox()
        box.setRange(minimum, maximum)
        box.setDecimals(5)
        box.setSingleStep(0.01)
        box.setValue(value)
        box.setSuffix(suffix)
        return box

    def set_curve_types(self, names: Sequence[str], selected: str | None = None) -> None:
        self._loading = True
        try:
            self.curve_combo.clear()
            self.curve_combo.addItems(list(names))
            if selected is not None:
                index = self.curve_combo.findText(selected)
                if index >= 0:
                    self.curve_combo.setCurrentIndex(index)
        finally:
            self._loading = False

    def set_curve_parameters(self, parameters: Mapping[str, Any], control_points: object | None = None) -> None:
        self._loading = True
        try:
            self.parameter_editor.set_parameters(parameters)
            if control_points is not None:
                self.control_point_editor.set_points(control_points)
            curve_name = self.curve_combo.currentText().lower()
            is_bezier = "bézier" in curve_name or "bezier" in curve_name
            has_points = control_points is not None
            self.control_point_group.setTitle("Bézier control points" if is_bezier else "Spline points")
            self.control_point_group.setVisible(has_points)
            self.drag_points_check.setVisible(is_bezier)
            self.control_point_editor.set_minimum_count(4 if is_bezier else 2)
        finally:
            self._loading = False

    def set_curve_error(self, message: str | None) -> None:
        self.curve_error_label.setText(message or "")
        self.curve_error_label.setVisible(bool(message))

    def trajectory_settings(self) -> dict[str, Any]:
        return {
            "duration_s": self.duration_spin.value(),
            "sample_count": self.samples_spin.value(),
            "orientation_mode": str(self.orientation_combo.currentData()),
            "timing_profile": str(self.timing_combo.currentData()),
        }

    def set_trajectory_settings(
        self,
        duration_s: float,
        sample_count: int,
        timing_profile: str,
        orientation_mode: str = DEFAULT_ORIENTATION_MODE,
    ) -> None:
        self._loading = True
        try:
            self.duration_spin.setValue(duration_s)
            self.samples_spin.setValue(sample_count)
            orientation_index = self.orientation_combo.findData(orientation_mode)
            if orientation_index >= 0:
                self.orientation_combo.setCurrentIndex(orientation_index)
            index = self.timing_combo.findData(timing_profile)
            if index >= 0:
                self.timing_combo.setCurrentIndex(index)
        finally:
            self._loading = False
        self.set_timeline_range(sample_count)

    def safety_settings(self) -> dict[str, Any]:
        values: dict[str, Any] = {
            "kinematic_limits_enabled": self.kinematic_limits_group.isChecked(),
            "workspace_enabled": self.workspace_group.isChecked(),
            "max_speed": self.max_speed_spin.value(),
            "max_acceleration": self.max_acceleration_spin.value(),
        }
        values.update({name: box.value() for name, box in self.workspace_spins.items()})
        return values

    def set_safety_settings(self, values: Mapping[str, Any]) -> None:
        if not isinstance(values, Mapping):
            raise TypeError("safety settings must be a mapping")
        self._loading = True
        try:
            self.kinematic_limits_group.setChecked(bool(values.get("kinematic_limits_enabled", True)))
            self.workspace_group.setChecked(bool(values.get("workspace_enabled", True)))
            self.max_speed_spin.setValue(float(values.get("max_speed", DEFAULT_MAX_SPEED_M_S)))
            self.max_acceleration_spin.setValue(float(values.get("max_acceleration", DEFAULT_MAX_ACCELERATION_M_S2)))
            for name, box in self.workspace_spins.items():
                box.setValue(float(values.get(name, DEFAULT_WORKSPACE[name])))
        finally:
            self._loading = False

    def display_settings(self) -> dict[str, Any]:
        result = {key: box.isChecked() for key, box in self.display_checks.items()}
        result["drag_control_points"] = self.drag_points_check.isChecked()
        result["workspace_mode"] = str(self.workspace_mode_combo.currentData())
        return result

    def set_display_settings(self, values: Mapping[str, Any]) -> None:
        if not isinstance(values, Mapping):
            raise TypeError("display settings must be a mapping")
        self._loading = True
        try:
            for key, checkbox in self.display_checks.items():
                if key in values:
                    checkbox.setChecked(bool(values[key]))
            self.drag_points_check.setChecked(bool(values.get("drag_control_points", False)))
            mode_index = self.workspace_mode_combo.findData(
                str(values.get("workspace_mode", "none"))
            )
            self.workspace_mode_combo.setCurrentIndex(max(0, mode_index))
        finally:
            self._loading = False

    def set_timeline_range(self, sample_count: int) -> None:
        """Set the frame-slider range without requesting an accidental seek."""

        previously_blocked = self.timeline.blockSignals(True)
        try:
            self.timeline.setRange(0, max(0, int(sample_count) - 1))
        finally:
            self.timeline.blockSignals(previously_blocked)

    def set_playback_frame(
        self,
        frame: int,
        time_s: float | None = None,
        duration_s: float | None = None,
    ) -> None:
        """Update the discrete frame slider without feeding a seek back."""

        previously_blocked = self.timeline.blockSignals(True)
        try:
            self.timeline.setValue(frame)
        finally:
            self.timeline.blockSignals(previously_blocked)
        # Keep the former three-argument API available for embedding code. The
        # main window uses ``set_playback_time`` for continuous timer updates.
        if time_s is not None and duration_s is not None:
            self.set_playback_time(time_s, duration_s)

    def set_playback_time(self, time_s: float, duration_s: float) -> None:
        """Update the continuously advancing playback-time readout."""

        self.time_label.setText(f"{time_s:.3f} / {duration_s:.3f} s")

    def set_summary(self, summary: Mapping[str, Any]) -> None:
        units = {
            "path_length": " m",
            "max_speed": " m/s",
            "mean_speed": " m/s",
            "max_acceleration": " m/s²",
            "max_curvature": " 1/m",
            "duration": " s",
        }
        for key, label in self.summary_labels.items():
            value = summary.get(key)
            if key in {"start_position", "end_position"} and value is not None:
                label.setText("(" + ", ".join(f"{float(item):.4f}" for item in value) + ") m")
            elif key == "sample_count" and value is not None:
                label.setText(str(int(value)))
            elif value is not None:
                label.setText(f"{float(value):.5g}{units.get(key, '')}")
            else:
                label.setText("—")

    def set_warnings(self, warnings: Sequence[str]) -> None:
        if warnings:
            self.warning_label.setText("⚠ " + "\n⚠ ".join(warnings))
            self.warning_label.setStyleSheet("color: #c55400; font-weight: 600;")
            self.tabs.setTabText(4, f"Summary ({len(warnings)})")
        else:
            self.warning_label.setText("No configured limits exceeded")
            self.warning_label.setStyleSheet("color: #3c8c58;")
            self.tabs.setTabText(4, "Summary")

    def set_log_summary(self, values: Mapping[str, Any] | None) -> None:
        """Show aggregate imported-log errors, or hide them when cleared."""

        self.log_summary_group.setVisible(values is not None)
        if values is None:
            return
        for key in ("mean_error", "rmse", "max_error"):
            self.log_summary_labels[key].setText(f"{float(values.get(key, 0.0)):.6g} m")
        self.log_summary_labels["instantaneous_error"].setText("—")

    def set_log_current_error(self, error_m: float | None) -> None:
        self.log_summary_labels["instantaneous_error"].setText(
            "—" if error_m is None else f"{float(error_m):.6g} m"
        )

    def _on_curve_changed(self, name: str) -> None:
        if not self._loading and name:
            self.curve_changed.emit(name)

    def _on_parameter_values(self, values: dict[str, Any]) -> None:
        if not self._loading:
            self.curve_parameters_changed.emit(values)

    def _emit_trajectory_settings(self, *_args: object) -> None:
        if not self._loading:
            values = self.trajectory_settings()
            self.trajectory_settings_changed.emit(
                float(values["duration_s"]), int(values["sample_count"]), str(values["timing_profile"])
            )

    def _emit_safety_settings(self, *_args: object) -> None:
        if not self._loading:
            self.safety_settings_changed.emit(self.safety_settings())

    def _emit_display_settings(self, *_args: object) -> None:
        if not self._loading:
            self.display_settings_changed.emit(self.display_settings())
