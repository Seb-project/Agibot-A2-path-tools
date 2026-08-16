"""Qt user interface package.

The main window is loaded lazily so light widgets can be imported without
initialising VTK until the 3D viewport is actually needed.
"""

from typing import Any

__all__ = ["MainWindow"]


def __getattr__(name: str) -> Any:
    if name == "MainWindow":
        from .main_window import MainWindow

        return MainWindow
    raise AttributeError(name)
