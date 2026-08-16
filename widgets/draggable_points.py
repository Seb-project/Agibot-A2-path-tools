"""Helpers for optional viewport control-point manipulation.

The actual VTK point widgets are owned by :mod:`ui.viewport`; this compatibility
module keeps the coordinate callback logic independent and testable.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def indexed_point_callback(index: int, callback: Callable[[int, np.ndarray], None]) -> Callable[[object], None]:
    """Adapt a PyVista point-widget callback to include a control-point index."""

    def on_point_changed(point: object) -> None:
        callback(index, np.asarray(point, dtype=float))

    return on_point_changed
