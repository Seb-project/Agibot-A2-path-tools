"""Responsive QTimer-based trajectory playback.

The controller owns state only; rendering, sliders and keyboard shortcuts stay
in the UI layer.  Importing this module remains safe in numerical/headless test
environments where PySide6 is not installed.
"""

from __future__ import annotations

from enum import Enum
from time import perf_counter
from typing import Any, Callable

import numpy as np

from .trajectory import TrajectoryData, TrajectorySample


try:  # pragma: no branch - only one branch is active per environment
    from PySide6.QtCore import QObject, QTimer, Qt, Signal

    QT_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised only without the optional GUI
    QT_AVAILABLE = False

    class _BoundSignal:
        def __init__(self) -> None:
            self._callbacks: list[Callable[..., Any]] = []

        def connect(self, callback: Callable[..., Any]) -> None:
            if callback not in self._callbacks:
                self._callbacks.append(callback)

        def disconnect(self, callback: Callable[..., Any] | None = None) -> None:
            if callback is None:
                self._callbacks.clear()
            elif callback in self._callbacks:
                self._callbacks.remove(callback)

        def emit(self, *args: Any) -> None:
            for callback in tuple(self._callbacks):
                callback(*args)

    class Signal:  # type: ignore[no-redef]
        def __init__(self, *_types: type[Any]) -> None:
            self._name = ""

        def __set_name__(self, owner: type[Any], name: str) -> None:
            self._name = f"__signal_{name}"

        def __get__(self, instance: Any, owner: type[Any]) -> Any:
            if instance is None:
                return self
            signal = instance.__dict__.get(self._name)
            if signal is None:
                signal = _BoundSignal()
                instance.__dict__[self._name] = signal
            return signal

    class QObject:  # type: ignore[no-redef]
        def __init__(self, parent: Any = None) -> None:
            self._parent = parent

    class QTimer:  # type: ignore[no-redef]
        def __init__(self, parent: Any = None) -> None:
            self.timeout = _BoundSignal()
            self._active = False
            self._interval = 16

        def setInterval(self, milliseconds: int) -> None:
            self._interval = milliseconds

        def setTimerType(self, _timer_type: Any) -> None:
            pass

        def start(self) -> None:
            self._active = True

        def stop(self) -> None:
            self._active = False

        def isActive(self) -> bool:
            return self._active

    class _TimerType:
        PreciseTimer = None

    class Qt:  # type: ignore[no-redef]
        TimerType = _TimerType


class PlaybackState(str, Enum):
    STOPPED = "stopped"
    PLAYING = "playing"
    PAUSED = "paused"


class PlaybackController(QObject):
    """Maintain current frame and advance it asynchronously with ``QTimer``."""

    trajectory_changed = Signal(object)
    state_changed = Signal(object)
    playback_state_changed = Signal(object)
    frame_changed = Signal(int)
    index_changed = Signal(int)
    time_changed = Signal(float)
    sample_changed = Signal(object)
    position_changed = Signal(object)
    playback_speed_changed = Signal(float)
    loop_changed = Signal(bool)
    finished = Signal()

    def __init__(
        self,
        trajectory: TrajectoryData | None = None,
        *,
        fps: float = 60.0,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._trajectory: TrajectoryData | None = None
        self._state = PlaybackState.STOPPED
        self._current_frame = 0
        self._current_time = 0.0
        self._playback_speed = 1.0
        self._loop = False
        self._fps = 60.0
        self._last_tick: float | None = None

        self._timer = QTimer(self)
        try:
            self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        except (AttributeError, TypeError):
            pass
        self._timer.timeout.connect(self._on_timeout)
        self.set_fps(fps)
        if trajectory is not None:
            self.set_trajectory(trajectory)

    @property
    def trajectory(self) -> TrajectoryData | None:
        return self._trajectory

    @property
    def state(self) -> PlaybackState:
        return self._state

    @property
    def is_playing(self) -> bool:
        return self._state is PlaybackState.PLAYING

    @property
    def is_paused(self) -> bool:
        return self._state is PlaybackState.PAUSED

    @property
    def current_frame(self) -> int:
        return self._current_frame

    @property
    def current_index(self) -> int:
        return self._current_frame

    @property
    def current_time(self) -> float:
        return self._current_time

    @property
    def current_time_s(self) -> float:
        return self._current_time

    @property
    def current_sample(self) -> TrajectorySample | None:
        if self._trajectory is None or not len(self._trajectory):
            return None
        return self._trajectory.sample_at_time(self._current_time)

    @property
    def current_position(self) -> np.ndarray | None:
        sample = self.current_sample
        return None if sample is None else sample.position

    @property
    def frame_count(self) -> int:
        return 0 if self._trajectory is None else len(self._trajectory)

    @property
    def playback_speed(self) -> float:
        return self._playback_speed

    @property
    def rate(self) -> float:
        return self._playback_speed

    @property
    def loop(self) -> bool:
        return self._loop

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def timer(self) -> QTimer:
        """Expose the timer for diagnostics; UI code should use controller methods."""

        return self._timer

    def set_trajectory(self, trajectory: TrajectoryData | None) -> None:
        if trajectory is not None and not isinstance(trajectory, TrajectoryData):
            raise TypeError("trajectory must be a TrajectoryData instance or None")
        self._timer.stop()
        self._state = PlaybackState.STOPPED
        self._last_tick = None
        self._trajectory = trajectory
        self._current_frame = 0
        self._current_time = (
            float(trajectory.time_s[0]) if trajectory is not None and len(trajectory) else 0.0
        )
        self.trajectory_changed.emit(trajectory)
        self._emit_state()
        self._emit_current(force_frame=True)

    def set_fps(self, fps: float) -> None:
        value = float(fps)
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError("fps must be finite and greater than zero")
        self._fps = value
        self._timer.setInterval(max(1, int(round(1000.0 / value))))

    def set_speed(self, multiplier: float) -> None:
        value = float(multiplier)
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError("playback speed must be finite and greater than zero")
        if value != self._playback_speed:
            self._playback_speed = value
            self.playback_speed_changed.emit(value)

    set_playback_speed = set_speed

    def set_loop(self, enabled: bool) -> None:
        value = bool(enabled)
        if value != self._loop:
            self._loop = value
            self.loop_changed.emit(value)

    def play(self) -> None:
        if self._trajectory is None or not len(self._trajectory):
            return
        end_time = float(self._trajectory.time_s[-1])
        if self._current_time >= end_time and end_time > self._trajectory.time_s[0]:
            self._set_time(float(self._trajectory.time_s[0]), force_frame=True)
        self._last_tick = perf_counter()
        self._timer.start()
        self._set_state(PlaybackState.PLAYING)

    def pause(self) -> None:
        if self._state is not PlaybackState.PLAYING:
            return
        self._timer.stop()
        self._last_tick = None
        self._set_state(PlaybackState.PAUSED)

    def toggle_play_pause(self) -> None:
        if self.is_playing:
            self.pause()
        else:
            self.play()

    toggle = toggle_play_pause

    def stop(self) -> None:
        """Stop playback and return to the first frame."""

        self._timer.stop()
        self._last_tick = None
        self._set_state(PlaybackState.STOPPED)
        if self._trajectory is not None and len(self._trajectory):
            self._set_time(float(self._trajectory.time_s[0]), force_frame=True)
        else:
            self._current_frame = 0
            self._current_time = 0.0

    def reset(self) -> None:
        """Return to the first frame without changing paused/stopped state."""

        if self._trajectory is not None and len(self._trajectory):
            self._set_time(float(self._trajectory.time_s[0]), force_frame=True)

    def restart(self) -> None:
        """Return to the first frame and begin playback."""

        self.reset()
        self.play()

    def seek_frame(self, index: int) -> int:
        if self._trajectory is None or not len(self._trajectory):
            self._current_frame = 0
            self._current_time = 0.0
            return 0
        frame = int(np.clip(int(index), 0, len(self._trajectory) - 1))
        self._set_time(float(self._trajectory.time_s[frame]), force_frame=True)
        return frame

    seek_to_frame = seek_frame

    def seek(self, frame: int) -> int:
        """Compatibility alias for frame-based timeline sliders."""

        return self.seek_frame(frame)

    def seek_time(self, time_s: float) -> float:
        if self._trajectory is None or not len(self._trajectory):
            self._current_frame = 0
            self._current_time = 0.0
            return 0.0
        self._set_time(float(time_s))
        return self._current_time

    seek_to_time = seek_time

    def seek_normalized(self, progress: float) -> float:
        if self._trajectory is None or not len(self._trajectory):
            return 0.0
        value = float(np.clip(progress, 0.0, 1.0))
        start = float(self._trajectory.time_s[0])
        return self.seek_time(start + value * self._trajectory.duration)

    def step_forward(self, frames: int = 1) -> int:
        self.pause()
        return self.seek_frame(self._current_frame + max(1, int(frames)))

    next_frame = step_forward

    def step_backward(self, frames: int = 1) -> int:
        self.pause()
        return self.seek_frame(self._current_frame - max(1, int(frames)))

    previous_frame = step_backward

    def step(self, delta: int) -> int:
        """Move by a signed number of frames and pause active playback."""

        amount = int(delta)
        if amount == 0:
            self.pause()
            return self.seek_frame(self._current_frame)
        if amount > 0:
            return self.step_forward(amount)
        return self.step_backward(-amount)

    def advance(self, elapsed_s: float) -> None:
        """Advance deterministically; useful for tests and external clocks."""

        elapsed = float(elapsed_s)
        if not np.isfinite(elapsed) or elapsed < 0.0:
            raise ValueError("elapsed_s must be finite and non-negative")
        if self._state is PlaybackState.PLAYING:
            self._advance(elapsed * self._playback_speed)

    def _on_timeout(self) -> None:
        if self._state is not PlaybackState.PLAYING:
            return
        now = perf_counter()
        if self._last_tick is None:
            self._last_tick = now
            return
        elapsed = max(0.0, now - self._last_tick)
        self._last_tick = now
        self._advance(elapsed * self._playback_speed)

    def _advance(self, trajectory_seconds: float) -> None:
        trajectory = self._trajectory
        if trajectory is None or not len(trajectory):
            self.stop()
            return
        start = float(trajectory.time_s[0])
        end = float(trajectory.time_s[-1])
        duration = end - start
        candidate = self._current_time + trajectory_seconds

        if duration <= 0.0:
            self._set_time(end, force_frame=True)
            self._finish()
        elif candidate >= end:
            if self._loop:
                wrapped = start + ((candidate - start) % duration)
                self._set_time(wrapped, force_frame=True)
            else:
                self._set_time(end, force_frame=True)
                self._finish()
        else:
            self._set_time(candidate)

    def _finish(self) -> None:
        self._timer.stop()
        self._last_tick = None
        self._set_state(PlaybackState.STOPPED)
        self.finished.emit()

    def _set_state(self, state: PlaybackState) -> None:
        if state is self._state:
            return
        self._state = state
        self._emit_state()

    def _emit_state(self) -> None:
        self.state_changed.emit(self._state)
        self.playback_state_changed.emit(self._state)

    def _set_time(self, time_s: float, *, force_frame: bool = False) -> None:
        trajectory = self._trajectory
        if trajectory is None or not len(trajectory):
            return
        start = float(trajectory.time_s[0])
        end = float(trajectory.time_s[-1])
        target = float(np.clip(time_s, start, end))
        new_frame = trajectory.nearest_index(target)
        frame_changed = force_frame or new_frame != self._current_frame
        self._current_time = target
        self._current_frame = new_frame
        self._emit_current(force_frame=frame_changed)

    def _emit_current(self, *, force_frame: bool = False) -> None:
        self.time_changed.emit(float(self._current_time))
        trajectory = self._trajectory
        if trajectory is None or not len(trajectory):
            return
        if force_frame:
            self.frame_changed.emit(int(self._current_frame))
            self.index_changed.emit(int(self._current_frame))
        sample = trajectory.sample_at_time(self._current_time)
        self.sample_changed.emit(sample)
        self.position_changed.emit(sample.position.copy())


__all__ = ["PlaybackController", "PlaybackState", "QT_AVAILABLE"]
