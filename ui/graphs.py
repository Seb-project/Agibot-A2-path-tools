"""Separate PyQtGraph charts for trajectory and imported robot-log data."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QTabWidget, QVBoxLayout, QWidget


@dataclass
class _PlotPage:
    widget: QWidget
    plot: pg.PlotWidget
    curves: list[pg.PlotDataItem]
    cursor: pg.InfiniteLine
    limit_line: pg.InfiniteLine | None = None
    risk_key: QLabel | None = None


class TrajectoryGraphs(QWidget):
    """Individual metric tabs with synchronized animation-time cursors."""

    COMPONENT_COLORS = ("#fb7185", "#4ade80", "#60a5fa")
    LIMIT_COLORS = ("#34d399", "#fbbf24", "#fb7185")

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._times = np.array([], dtype=float)
        self._limited_data: dict[str, np.ndarray] = {}
        self._limits: dict[str, float | None] = {"speed": None, "acceleration": None}

        self.tabs = QTabWidget()
        self.tabs.setObjectName("graphTabs")
        self.pages: dict[str, _PlotPage] = {}
        self.pages["position"] = self._vector_page("Position", "Position (m)")
        self.pages["velocity"] = self._vector_page("Velocity", "Velocity (m/s)")
        self.pages["speed"] = self._limited_page("Speed", "Speed (m/s)", "Speed limit")
        self.pages["acceleration"] = self._limited_page(
            "Acceleration", "Acceleration (m/s²)", "Acceleration limit"
        )
        self.pages["curvature"] = self._scalar_page(
            "Curvature", "Curvature (1/m)", "#c084fc"
        )
        self.pages["error"] = self._scalar_page(
            "Robot tracking error", "Position error (m)", "#fb923c", tab_label="Log error"
        )
        self.tabs.setTabVisible(self.tabs.indexOf(self.pages["error"].widget), False)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.tabs)

    def _base_plot(self, title: str, y_label: str) -> tuple[pg.PlotWidget, pg.InfiniteLine]:
        plot = pg.PlotWidget()
        plot.setBackground("#111827")
        plot.showGrid(x=True, y=True, alpha=0.16)
        plot.setLabel("bottom", "Time", units="s", color="#94a3b8")
        plot.setLabel("left", y_label, color="#94a3b8")
        plot.setTitle(title, color="#e5e7eb", size="11pt")
        plot.setClipToView(True)
        for axis_name in ("bottom", "left"):
            axis = plot.getAxis(axis_name)
            axis.setPen(pg.mkPen("#475569"))
            axis.setTextPen(pg.mkPen("#94a3b8"))
        cursor = pg.InfiniteLine(
            pos=0.0, angle=90, movable=False, pen=pg.mkPen("#e2e8f0", width=1)
        )
        plot.addItem(cursor)
        return plot, cursor

    def _vector_page(self, title: str, y_label: str) -> _PlotPage:
        plot, cursor = self._base_plot(title, y_label)
        plot.addLegend(offset=(10, 10), brush=pg.mkBrush(17, 24, 39, 210))
        curves = [
            plot.plot([], [], name=axis, pen=pg.mkPen(color, width=2.2))
            for axis, color in zip(("X", "Y", "Z"), self.COMPONENT_COLORS)
        ]
        self.tabs.addTab(plot, title)
        return _PlotPage(plot, plot, curves, cursor)

    def _scalar_page(
        self, title: str, y_label: str, color: str, *, tab_label: str | None = None
    ) -> _PlotPage:
        plot, cursor = self._base_plot(title, y_label)
        curve = plot.plot([], [], pen=pg.mkPen(color, width=2.4))
        self.tabs.addTab(plot, tab_label or title)
        return _PlotPage(plot, plot, [curve], cursor)

    def _limited_page(self, title: str, y_label: str, limit_label: str) -> _PlotPage:
        container = QWidget()
        container_layout = QVBoxLayout(container)
        container_layout.setContentsMargins(0, 0, 0, 0)
        container_layout.setSpacing(0)

        key_frame = QFrame()
        key_frame.setObjectName("graphRiskKey")
        key_layout = QHBoxLayout(key_frame)
        key_layout.setContentsMargins(10, 5, 10, 5)
        risk_key = QLabel()
        key_layout.addWidget(risk_key)
        key_layout.addStretch(1)
        container_layout.addWidget(key_frame)

        plot, cursor = self._base_plot(title, y_label)
        curves = [
            plot.plot([], [], pen=pg.mkPen(color, width=2.6), connect="finite")
            for color in self.LIMIT_COLORS
        ]
        limit_line = pg.InfiniteLine(
            angle=0,
            movable=False,
            pen=pg.mkPen("#cbd5e1", width=1, style=Qt.PenStyle.DashLine),
            label=limit_label,
            labelOpts={"color": "#e2e8f0", "position": 0.92},
        )
        plot.addItem(limit_line)
        container_layout.addWidget(plot, 1)
        self.tabs.addTab(container, title)
        return _PlotPage(container, plot, curves, cursor, limit_line, risk_key)

    def set_trajectory(self, trajectory: Any) -> None:
        """Replace plot data from a trajectory-like dataclass."""

        self._times = np.asarray(
            getattr(trajectory, "time_s", getattr(trajectory, "time", [])), dtype=float
        )
        position = np.asarray(trajectory.position, dtype=float)
        velocity = np.asarray(trajectory.velocity, dtype=float)
        self._set_vector("position", self._times, position)
        self._set_vector("velocity", self._times, velocity)
        self._limited_data["speed"] = np.asarray(trajectory.speed, dtype=float)
        acceleration = getattr(
            trajectory,
            "acceleration_magnitude",
            getattr(trajectory, "acceleration_mag", None),
        )
        if acceleration is None:
            acceleration = np.linalg.norm(np.asarray(trajectory.acceleration, dtype=float), axis=1)
        self._limited_data["acceleration"] = np.asarray(acceleration, dtype=float)
        self._set_limited("speed")
        self._set_limited("acceleration")
        self.pages["curvature"].curves[0].setData(
            self._times, np.asarray(trajectory.curvature, dtype=float)
        )
        if self._times.size:
            for name, page in self.pages.items():
                if name != "error":
                    page.cursor.setValue(float(self._times[0]))
        for page in self.pages.values():
            page.plot.enableAutoRange()

    def set_limits(
        self, *, max_speed: float | None, max_acceleration: float | None
    ) -> None:
        """Set warning thresholds used for Speed and Acceleration colors."""

        self._limits["speed"] = self._valid_limit(max_speed)
        self._limits["acceleration"] = self._valid_limit(max_acceleration)
        self._set_limited("speed")
        self._set_limited("acceleration")
        self.pages["speed"].plot.enableAutoRange()
        self.pages["acceleration"].plot.enableAutoRange()

    @staticmethod
    def _valid_limit(value: float | None) -> float | None:
        if value is None:
            return None
        number = float(value)
        return number if np.isfinite(number) and number > 0.0 else None

    def _set_limited(self, name: str) -> None:
        page = self.pages[name]
        values = self._limited_data.get(name)
        limit = self._limits[name]
        if values is None or values.size != self._times.size:
            for curve in page.curves:
                curve.setData([], [])
            return
        if limit is None or values.size < 2:
            page.curves[0].setPen(pg.mkPen("#60a5fa", width=2.6))
            page.curves[0].setData(self._times, values)
            page.curves[1].setData([], [])
            page.curves[2].setData([], [])
            if page.limit_line is not None:
                page.limit_line.setVisible(False)
            if page.risk_key is not None:
                page.risk_key.setText(
                    '<span style="color:#60a5fa">●</span> No active warning limit'
                )
            return

        page.curves[0].setPen(pg.mkPen(self.LIMIT_COLORS[0], width=2.6))
        ratios = np.maximum(values[:-1], values[1:]) / limit
        bands = np.where(ratios >= 0.9, 2, np.where(ratios >= 0.7, 1, 0))
        for band, curve in enumerate(page.curves):
            indices = np.flatnonzero(bands == band)
            if indices.size == 0:
                curve.setData([], [])
                continue
            x = np.column_stack(
                (self._times[indices], self._times[indices + 1], np.full(indices.size, np.nan))
            ).ravel()
            y = np.column_stack(
                (values[indices], values[indices + 1], np.full(indices.size, np.nan))
            ).ravel()
            curve.setData(x, y, connect="finite")
        if page.limit_line is not None:
            page.limit_line.setValue(limit)
            page.limit_line.setVisible(True)
        if page.risk_key is not None:
            page.risk_key.setText(
                '<span style="color:#34d399">●</span> Safe &lt;70%&nbsp;&nbsp; '
                '<span style="color:#fbbf24">●</span> Near limit 70–90%&nbsp;&nbsp; '
                '<span style="color:#fb7185">●</span> Critical ≥90%'
            )

    def set_log_error(self, time_s: object | None, error: object | None) -> None:
        page = self.pages["error"]
        visible = time_s is not None and error is not None
        self.tabs.setTabVisible(self.tabs.indexOf(page.widget), visible)
        if visible:
            times = np.asarray(time_s, dtype=float)
            page.curves[0].setData(times, np.asarray(error, dtype=float))
            if times.size:
                page.cursor.setValue(float(times[0]))
            page.plot.enableAutoRange()
        else:
            page.curves[0].setData([], [])

    def clear_log(self) -> None:
        self.set_log_error(None, None)

    def set_time(self, time_s: float) -> None:
        for name, page in self.pages.items():
            if name != "error":
                page.cursor.setValue(float(time_s))

    def set_log_time(self, time_s: float) -> None:
        self.pages["error"].cursor.setValue(float(time_s))

    def _set_vector(self, name: str, times: np.ndarray, values: np.ndarray) -> None:
        for component, curve in enumerate(self.pages[name].curves):
            curve.setData(times, values[:, component])


# Backwards-friendly name for embedding code.
GraphsWidget = TrajectoryGraphs
