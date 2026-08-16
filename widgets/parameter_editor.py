"""Dynamic, type-aware editor for curve parameters."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QSpinBox,
    QWidget,
)


def _label(name: str) -> str:
    replacements = {"x0": "X start", "y0": "Y start", "z0": "Z start"}
    return replacements.get(name, name.replace("_", " ").strip().title())


class VectorEditor(QWidget):
    """Compact editor for a three-component numeric vector."""

    changed = Signal()

    def __init__(self, value: list[float] | tuple[float, ...], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        self.boxes: list[QDoubleSpinBox] = []
        for axis, component in zip(("X", "Y", "Z"), value):
            box = QDoubleSpinBox()
            box.setRange(-1_000_000.0, 1_000_000.0)
            box.setDecimals(6)
            box.setSingleStep(0.01)
            box.setValue(float(component))
            box.setPrefix(f"{axis}: ")
            box.valueChanged.connect(self.changed)
            layout.addWidget(box)
            self.boxes.append(box)

    def value(self) -> list[float]:
        return [box.value() for box in self.boxes]


class ParameterEditor(QWidget):
    """Create suitable Qt editors for a JSON-friendly parameter mapping."""

    parameters_changed = Signal(dict)

    _SKIP_KEYS = {"control_points", "points"}
    _AXIS_KEYS = {"axis", "plane", "direction_axis", "wave_axis"}
    _MULTILINE_KEYS = {"x_expression", "y_expression", "z_expression", "expression_x", "expression_y", "expression_z"}

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._layout = QFormLayout(self)
        self._layout.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self._editors: dict[str, QWidget] = {}
        self._loading = False

    def clear(self) -> None:
        while self._layout.rowCount():
            self._layout.removeRow(0)
        self._editors.clear()

    def set_parameters(self, parameters: Mapping[str, Any]) -> None:
        """Rebuild the form from *parameters* without emitting a change."""

        self._loading = True
        self.clear()
        for name, value in parameters.items():
            if name in self._SKIP_KEYS or value is None:
                continue
            editor = self._make_editor(name, value)
            if editor is not None:
                self._editors[name] = editor
                self._layout.addRow(_label(name), editor)
        self._loading = False

    def values(self) -> dict[str, Any]:
        """Return the edited values using their original scalar types."""

        result: dict[str, Any] = {}
        for name, editor in self._editors.items():
            if isinstance(editor, QCheckBox):
                result[name] = editor.isChecked()
            elif isinstance(editor, QSpinBox):
                result[name] = editor.value()
            elif isinstance(editor, QDoubleSpinBox):
                result[name] = editor.value()
            elif isinstance(editor, QComboBox):
                result[name] = editor.currentData() or editor.currentText()
            elif isinstance(editor, QPlainTextEdit):
                result[name] = editor.toPlainText().strip()
            elif isinstance(editor, QLineEdit):
                result[name] = editor.text().strip()
            elif isinstance(editor, VectorEditor):
                result[name] = editor.value()
        return result

    def _make_editor(self, name: str, value: Any) -> QWidget | None:
        if isinstance(value, bool):
            editor = QCheckBox()
            editor.setChecked(value)
            editor.toggled.connect(self._emit_change)
            return editor
        if isinstance(value, int):
            editor = QSpinBox()
            editor.setRange(1 if name in {"turns", "loops", "degree"} else -1_000_000, 1_000_000)
            editor.setValue(value)
            editor.valueChanged.connect(self._emit_change)
            return editor
        if isinstance(value, float):
            editor = QDoubleSpinBox()
            editor.setRange(-1_000_000.0, 1_000_000.0)
            editor.setDecimals(6)
            editor.setSingleStep(0.01)
            editor.setValue(value)
            editor.valueChanged.connect(self._emit_change)
            return editor
        if name in self._AXIS_KEYS and isinstance(value, str):
            editor = QComboBox()
            choices = (
                ("xy", "xz", "yz")
                if name == "plane"
                else ("x", "y", "z", "-x", "-y", "-z")
            )
            for choice in choices:
                editor.addItem(choice.upper(), choice)
            index = editor.findData(value.lower())
            editor.setCurrentIndex(max(index, 0))
            editor.currentIndexChanged.connect(self._emit_change)
            return editor
        if isinstance(value, str) and name in self._MULTILINE_KEYS:
            editor = QPlainTextEdit(value)
            editor.setMaximumHeight(58)
            editor.textChanged.connect(self._emit_change)
            return editor
        if isinstance(value, str):
            editor = QLineEdit(value)
            editor.editingFinished.connect(self._emit_change)
            return editor
        if isinstance(value, (list, tuple)) and len(value) == 3 and all(isinstance(item, (int, float)) for item in value):
            editor = VectorEditor(value)
            editor.changed.connect(self._emit_change)
            return editor
        return None

    def _emit_change(self, *_args: object) -> None:
        if not self._loading:
            self.parameters_changed.emit(self.values())
