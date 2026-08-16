"""Application stylesheet for Trajectory Studio's dark, modern interface."""

from pathlib import Path

APP_STYLE = """
QMainWindow, QDialog {
    background: #0f172a;
    color: #e5e7eb;
}
QWidget {
    color: #e5e7eb;
    font-size: 13px;
}
QToolTip {
    background: #1e293b;
    color: #f8fafc;
    border: 1px solid #475569;
    border-radius: 6px;
    padding: 5px;
}
QMenuBar, QMenu, QToolBar, QStatusBar {
    background: #111827;
    color: #cbd5e1;
}
QMenuBar::item {
    padding: 6px 10px;
    border-radius: 6px;
}
QMenuBar::item:selected, QMenu::item:selected {
    background: #334155;
    color: #ffffff;
}
QMenu::item {
    padding: 7px 26px 7px 12px;
}
QToolBar {
    border: 0;
    border-bottom: 1px solid #263449;
    spacing: 5px;
    padding: 5px;
}
QToolBar QToolButton {
    padding: 6px;
    border-radius: 7px;
}
QToolBar QToolButton:hover {
    background: #334155;
}
QStatusBar {
    border-top: 1px solid #263449;
}
QStatusBar QLabel {
    color: #94a3b8;
    padding: 0 6px;
}
QTabWidget::pane {
    border: 1px solid #263449;
    border-radius: 10px;
    background: #111827;
    top: -1px;
}
QTabBar::tab {
    background: transparent;
    color: #94a3b8;
    padding: 9px 11px;
    margin: 2px;
    border-radius: 7px;
}
QTabBar::tab:hover {
    color: #e2e8f0;
    background: #1e293b;
}
QTabBar::tab:selected {
    color: #ffffff;
    background: #2563eb;
}
QScrollArea, QScrollArea > QWidget > QWidget {
    background: #111827;
    border: 0;
}
QGroupBox {
    background: #162033;
    border: 1px solid #2b3a50;
    border-radius: 10px;
    margin-top: 13px;
    padding: 12px 8px 8px 8px;
    font-weight: 600;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 5px;
    color: #cbd5e1;
}
QPushButton, QToolButton {
    background: #263449;
    color: #e5e7eb;
    border: 1px solid #37465d;
    border-radius: 8px;
    padding: 7px 11px;
    min-height: 18px;
}
QPushButton:hover, QToolButton:hover {
    background: #33445d;
    border-color: #4d6380;
}
QPushButton:pressed, QToolButton:pressed {
    background: #1d4ed8;
}
QPushButton:disabled, QToolButton:disabled {
    color: #64748b;
    background: #1e293b;
}
QComboBox, QSpinBox, QDoubleSpinBox {
    background: #0f172a;
    color: #f1f5f9;
    border: 1px solid #334155;
    border-radius: 8px;
    padding: 6px 9px;
    min-height: 20px;
    selection-background-color: #2563eb;
}
QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover {
    border-color: #64748b;
}
QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {
    border-color: #3b82f6;
}
QComboBox::drop-down {
    width: 28px;
    border: 0;
}
QComboBox::down-arrow {
    image: url(__DROPDOWN_ARROW__);
    width: 12px;
    height: 8px;
}
QComboBox QAbstractItemView {
    background: #172033;
    color: #e5e7eb;
    border: 1px solid #334155;
    selection-background-color: #2563eb;
    padding: 4px;
}
QCheckBox {
    spacing: 8px;
    padding: 3px;
}
QCheckBox::indicator {
    width: 16px;
    height: 16px;
    border-radius: 5px;
    border: 1px solid #475569;
    background: #0f172a;
}
QCheckBox::indicator:checked {
    background: #2563eb;
    border-color: #60a5fa;
}
QSlider::groove:horizontal {
    height: 6px;
    background: #263449;
    border-radius: 3px;
}
QSlider::sub-page:horizontal {
    background: #3b82f6;
    border-radius: 3px;
}
QSlider::handle:horizontal {
    width: 17px;
    margin: -6px 0;
    background: #dbeafe;
    border: 2px solid #3b82f6;
    border-radius: 9px;
}
QSplitter::handle {
    background: #263449;
}
QSplitter::handle:hover {
    background: #3b82f6;
}
QFrame#cameraControls {
    background: rgba(15, 23, 42, 218);
    border: 1px solid rgba(100, 116, 139, 150);
    border-radius: 10px;
    margin: 10px;
}
QPushButton#cameraButton {
    background: rgba(51, 65, 85, 225);
    border-radius: 7px;
    padding: 5px 9px;
    min-height: 18px;
}
QPushButton#cameraButton:hover {
    background: #2563eb;
    border-color: #60a5fa;
}
QFrame#graphSelector {
    background: #111827;
    border-top: 1px solid #263449;
    border-bottom: 1px solid #263449;
}
QFrame#graphSelector QLabel {
    color: #94a3b8;
    font-weight: 600;
    padding-right: 4px;
}
QFrame#graphRiskKey {
    background: #111827;
    border-bottom: 1px solid #263449;
}
QFrame#graphRiskKey QLabel {
    color: #94a3b8;
}
QToolButton#metricToggle {
    background: #1e293b;
    color: #94a3b8;
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 4px 10px;
    min-height: 16px;
}
QToolButton#metricToggle:hover {
    color: #e2e8f0;
    border-color: #64748b;
}
QToolButton#metricToggle:checked {
    background: #1d4ed8;
    color: #ffffff;
    border-color: #60a5fa;
}
QScrollBar:vertical {
    background: transparent;
    width: 10px;
    margin: 2px;
}
QScrollBar::handle:vertical {
    background: #475569;
    min-height: 28px;
    border-radius: 5px;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0;
}
""".replace(
    "__DROPDOWN_ARROW__",
    (Path(__file__).resolve().parents[1] / "assets" / "chevron-down.svg").as_posix(),
)
