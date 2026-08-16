"""Numeric editor for Bézier control points."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QHeaderView,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)


class ControlPointEditor(QWidget):
    """Editable P0..Pn by X/Y/Z table."""

    points_changed = Signal(object)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["X", "Y", "Z"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectItems)
        self.table.itemChanged.connect(self._on_item_changed)
        self.add_button = QPushButton("Add point")
        self.remove_button = QPushButton("Remove selected")
        self.add_button.setToolTip("Append a new control point to the curve.")
        self.remove_button.setToolTip("Remove the selected control point.")
        self.add_button.clicked.connect(self._add_point)
        self.remove_button.clicked.connect(self._remove_point)
        button_layout = QHBoxLayout()
        button_layout.addWidget(self.add_button)
        button_layout.addWidget(self.remove_button)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.table)
        layout.addLayout(button_layout)
        self._loading = False
        self._minimum_count = 2
        self._update_button_states()

    def set_fixed_count(self, fixed: bool) -> None:
        """Hide row controls for fixed-degree curves such as cubic Bézier."""

        self.add_button.setVisible(not fixed)
        self.remove_button.setVisible(not fixed)

    def set_minimum_count(self, minimum: int) -> None:
        """Keep point controls visible while enforcing a valid minimum count."""

        self._minimum_count = max(2, int(minimum))
        self.add_button.setVisible(True)
        self.remove_button.setVisible(True)
        self._update_button_states()

    def set_points(self, points: object) -> None:
        values = np.asarray(points, dtype=float)
        if values.ndim != 2 or values.shape[1] != 3:
            return
        self._loading = True
        self.table.setRowCount(len(values))
        self.table.setVerticalHeaderLabels([f"P{index}" for index in range(len(values))])
        for row, point in enumerate(values):
            for column, value in enumerate(point):
                item = QTableWidgetItem(f"{value:.6f}")
                item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.table.setItem(row, column, item)
        self._loading = False
        self._update_button_states()

    def points(self) -> np.ndarray:
        result = np.zeros((self.table.rowCount(), 3), dtype=float)
        for row in range(self.table.rowCount()):
            for column in range(3):
                item = self.table.item(row, column)
                result[row, column] = float(item.text()) if item else 0.0
        return result

    def update_point(self, index: int, point: object) -> None:
        values = np.asarray(point, dtype=float)
        if not 0 <= index < self.table.rowCount() or values.shape != (3,):
            return
        self._loading = True
        for column, value in enumerate(values):
            self.table.item(index, column).setText(f"{value:.6f}")
        self._loading = False
        self.points_changed.emit(self.points())

    def _add_point(self) -> None:
        if self.table.rowCount():
            try:
                points = self.points()
                point = points[-1].copy()
                if len(points) >= 2:
                    point += points[-1] - points[-2]
            except ValueError:
                return
        else:
            point = np.zeros(3, dtype=float)
        self._loading = True
        try:
            row = self.table.rowCount()
            self.table.insertRow(row)
            for column, value in enumerate(point):
                self.table.setItem(row, column, QTableWidgetItem(f"{value:.6f}"))
            self.table.setVerticalHeaderLabels([f"P{index}" for index in range(self.table.rowCount())])
        finally:
            self._loading = False
        self._update_button_states()
        self.points_changed.emit(self.points())

    def _remove_point(self) -> None:
        if self.table.rowCount() <= self._minimum_count:
            return
        row = self.table.currentRow()
        if row < 0:
            row = self.table.rowCount() - 1
        self._loading = True
        try:
            self.table.removeRow(row)
            self.table.setVerticalHeaderLabels([f"P{index}" for index in range(self.table.rowCount())])
        finally:
            self._loading = False
        self._update_button_states()
        self.points_changed.emit(self.points())

    def _update_button_states(self) -> None:
        self.remove_button.setEnabled(self.table.rowCount() > self._minimum_count)

    def _on_item_changed(self, item: QTableWidgetItem) -> None:
        if self._loading:
            return
        self._loading = True
        valid = True
        points = np.zeros((self.table.rowCount(), 3), dtype=float)
        try:
            for row in range(self.table.rowCount()):
                for column in range(3):
                    cell = self.table.item(row, column)
                    try:
                        value = float(cell.text()) if cell else 0.0
                        if not np.isfinite(value):
                            raise ValueError("coordinate must be finite")
                    except ValueError:
                        valid = False
                        if cell:
                            cell.setBackground(Qt.GlobalColor.red)
                    else:
                        points[row, column] = value
                        if cell:
                            cell.setBackground(Qt.GlobalColor.transparent)
        finally:
            self._loading = False
        if valid:
            self.points_changed.emit(points)
