#!/usr/bin/env python3
"""Trajectory Studio desktop application entry point."""

from __future__ import annotations

import sys

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QMessageBox

from config import APP_NAME


def main() -> int:
    """Create the Qt application and show its main window."""

    QApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts)
    application = QApplication(sys.argv)
    application.setApplicationDisplayName(APP_NAME)
    application.setOrganizationName("TrajectoryStudio")
    application.setStyle("Fusion")
    from ui.theme import APP_STYLE

    application.setStyleSheet(APP_STYLE)
    try:
        from ui.main_window import MainWindow

        window = MainWindow()
        window.show()
    except ImportError as exc:
        QMessageBox.critical(
            None,
            f"{APP_NAME} could not start",
            "A required package could not be imported. Activate the project virtual "
            f"environment and install requirements.txt.\n\n{exc}",
        )
        return 1
    except Exception as exc:  # Startup errors must be visible when launched from Finder.
        QMessageBox.critical(None, f"{APP_NAME} could not start", str(exc))
        return 1
    return int(application.exec())


if __name__ == "__main__":
    raise SystemExit(main())
