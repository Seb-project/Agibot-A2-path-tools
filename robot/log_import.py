"""Robust, dependency-light import of desired/actual Cartesian robot logs."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
import math
from os import PathLike
from pathlib import Path
from typing import Any, Dict, Iterator, Mapping, Optional, Sequence, Tuple, Union

import numpy as np


Pathish = Union[str, PathLike]

POSITION_COLUMNS: Tuple[str, ...] = (
    "desired_x",
    "desired_y",
    "desired_z",
    "actual_x",
    "actual_y",
    "actual_z",
)
TIME_COLUMNS: Tuple[str, ...] = ("time_s", "planned_time_s")
REQUIRED_POSITION_COLUMNS = POSITION_COLUMNS


class LogImportError(ValueError):
    """Raised when a selected CSV is not a supported robot tracking log."""


@dataclass(frozen=True)
class ErrorMetrics(Mapping[str, float]):
    """Aggregate Euclidean position-error metrics, in metres."""

    mean_error: float
    rmse: float
    max_error: float
    instantaneous_error: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=float), repr=False, compare=False
    )

    @property
    def error(self) -> np.ndarray:
        return self.instantaneous_error

    @property
    def errors(self) -> np.ndarray:
        return self.instantaneous_error

    @property
    def position_error(self) -> np.ndarray:
        return self.instantaneous_error

    @property
    def mean_error_m(self) -> float:
        return self.mean_error

    @property
    def rmse_m(self) -> float:
        return self.rmse

    @property
    def max_error_m(self) -> float:
        return self.max_error

    @property
    def maximum_error(self) -> float:
        return self.max_error

    def __getitem__(self, key: str) -> float:
        aliases = {
            "mean": self.mean_error,
            "mean_error": self.mean_error,
            "mean_error_m": self.mean_error,
            "rmse": self.rmse,
            "rmse_m": self.rmse,
            "max": self.max_error,
            "max_error": self.max_error,
            "max_error_m": self.max_error,
            "maximum_error": self.max_error,
        }
        try:
            return aliases[key]
        except KeyError as exc:
            raise KeyError(key) from exc

    def __iter__(self) -> Iterator[str]:
        return iter(("mean_error", "rmse", "max_error"))

    def __len__(self) -> int:
        return 3

    def as_dict(self) -> Dict[str, float]:
        """Return the three canonical metrics as a plain dictionary."""

        return {key: self[key] for key in self}


@dataclass(frozen=True)
class RobotLog:
    """Validated desired/actual Cartesian samples loaded from one CSV file."""

    time_s: np.ndarray
    desired: np.ndarray
    actual: np.ndarray
    error_vector: np.ndarray
    error_m: np.ndarray
    metrics: ErrorMetrics
    source_path: Optional[Path] = None
    time_column: str = "time_s"
    total_rows: int = 0
    skipped_rows: int = 0
    warnings: Tuple[str, ...] = ()

    @property
    def sample_count(self) -> int:
        return int(self.time_s.shape[0])

    @property
    def time(self) -> np.ndarray:
        return self.time_s

    @property
    def times(self) -> np.ndarray:
        return self.time_s

    @property
    def desired_position(self) -> np.ndarray:
        return self.desired

    @property
    def desired_positions(self) -> np.ndarray:
        return self.desired

    @property
    def actual_position(self) -> np.ndarray:
        return self.actual

    @property
    def actual_positions(self) -> np.ndarray:
        return self.actual

    @property
    def desired_path(self) -> np.ndarray:
        return self.desired

    @property
    def actual_path(self) -> np.ndarray:
        return self.actual

    @property
    def error(self) -> np.ndarray:
        return self.error_m

    @property
    def position_error(self) -> np.ndarray:
        return self.error_m

    @property
    def errors(self) -> np.ndarray:
        return self.error_m

    @property
    def instantaneous_errors(self) -> np.ndarray:
        return self.error_m

    @property
    def mean_error(self) -> float:
        return self.metrics.mean_error

    @property
    def mean_error_m(self) -> float:
        return self.metrics.mean_error

    @property
    def rmse(self) -> float:
        return self.metrics.rmse

    @property
    def rmse_m(self) -> float:
        return self.metrics.rmse

    @property
    def max_error(self) -> float:
        return self.metrics.max_error

    @property
    def max_error_m(self) -> float:
        return self.metrics.max_error

    @property
    def maximum_error(self) -> float:
        return self.metrics.max_error

    @property
    def duration(self) -> float:
        if self.sample_count < 2:
            return 0.0
        return float(self.time_s[-1] - self.time_s[0])

    def instantaneous_error(self, index: int) -> float:
        """Return Euclidean position error at one sample index."""

        return float(self.error_m[index])

    error_at = instantaneous_error


def _positions(value: Any, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.ndim != 2 or array.shape[1:] != (3,):
        raise ValueError("%s must have shape (N, 3)" % name)
    if array.shape[0] == 0:
        raise ValueError("%s contains no samples" % name)
    if not np.all(np.isfinite(array)):
        raise ValueError("%s contains NaN or infinite values" % name)
    return array


def position_errors(desired: Any, actual: Any) -> np.ndarray:
    """Return per-sample Euclidean error between desired and actual points."""

    desired_array = _positions(desired, "desired")
    actual_array = _positions(actual, "actual")
    if desired_array.shape != actual_array.shape:
        raise ValueError("desired and actual positions must have matching shapes")
    with np.errstate(over="ignore", invalid="ignore"):
        difference = actual_array - desired_array
    if not np.all(np.isfinite(difference)):
        raise ValueError("desired/actual coordinate difference overflowed")
    scale = np.max(np.abs(difference), axis=1)
    errors = np.zeros(difference.shape[0], dtype=float)
    nonzero = scale > 0.0
    scaled = difference[nonzero] / scale[nonzero, None]
    errors[nonzero] = scale[nonzero] * np.sqrt(
        np.sum(np.square(scaled), axis=1)
    )
    return errors


def calculate_error_metrics(desired: Any, actual: Optional[Any] = None) -> ErrorMetrics:
    """Calculate mean error, RMSE and maximum error.

    Pass desired and actual ``(N, 3)`` arrays, or pass a single one-dimensional
    array of already-calculated non-negative error magnitudes.
    """

    if actual is None:
        errors = np.asarray(desired, dtype=float)
        if errors.ndim != 1 or errors.size == 0:
            raise ValueError("errors must be a non-empty one-dimensional array")
        if not np.all(np.isfinite(errors)) or np.any(errors < 0.0):
            raise ValueError("errors must contain finite non-negative values")
    else:
        errors = position_errors(desired, actual)

    scale = float(np.max(errors))
    if scale == 0.0:
        mean_error = 0.0
        rmse = 0.0
    else:
        normalised = errors / scale
        mean_error = scale * float(np.mean(normalised))
        rmse = scale * float(np.sqrt(np.mean(np.square(normalised))))
    return ErrorMetrics(
        mean_error=mean_error,
        rmse=rmse,
        max_error=scale,
        instantaneous_error=np.asarray(errors, dtype=float).copy(),
    )


compute_error_metrics = calculate_error_metrics


def _normalise_header(fieldname: Optional[str]) -> str:
    return "" if fieldname is None else fieldname.strip().casefold()


def _header_map(fieldnames: Sequence[Optional[str]]) -> Dict[str, str]:
    result: Dict[str, str] = {}
    for original in fieldnames:
        normalised = _normalise_header(original)
        if not normalised:
            continue
        if normalised in result:
            raise LogImportError(
                "CSV contains duplicate column %r" % normalised
            )
        # ``original`` cannot be None here because normalised would be empty.
        result[normalised] = str(original)
    return result


def _finite_float(raw: Any) -> float:
    if raw is None:
        raise ValueError("missing value")
    text = str(raw).strip()
    if not text:
        raise ValueError("empty value")
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("non-finite value")
    return value


def load_robot_log(
    path: Pathish,
    *,
    normalize_time: bool = False,
    sort_by_time: bool = False,
) -> RobotLog:
    """Load and validate a desired-versus-actual Cartesian CSV log.

    Rows containing a missing, non-numeric, NaN or infinite required value are
    skipped.  A clear :class:`LogImportError` is raised for unsupported headers
    or when no usable rows remain.  ``time_s`` is preferred; when absent,
    ``planned_time_s`` is used as specified by the AgiBot log format.
    """

    source = Path(path).expanduser()
    if not source.exists():
        raise FileNotFoundError("Robot log CSV does not exist: %s" % source)
    if not source.is_file():
        raise LogImportError("Robot log path is not a file: %s" % source)

    try:
        stream = source.open("r", encoding="utf-8-sig", newline="")
    except OSError as exc:
        raise OSError("Could not open robot log %s: %s" % (source, exc)) from exc

    with stream:
        try:
            reader = csv.DictReader(stream)
            if reader.fieldnames is None:
                raise LogImportError("CSV is empty or has no header row")
            headers = _header_map(reader.fieldnames)

            missing = [name for name in POSITION_COLUMNS if name not in headers]
            if missing:
                raise LogImportError(
                    "Unsupported robot log: missing required column%s: %s"
                    % ("s" if len(missing) != 1 else "", ", ".join(missing))
                )
            time_column = next(
                (name for name in TIME_COLUMNS if name in headers), None
            )
            if time_column is None:
                raise LogImportError(
                    "Unsupported robot log: expected time_s or planned_time_s column"
                )

            parsed_time = []
            parsed_desired = []
            parsed_actual = []
            total_rows = 0
            skipped_rows = 0
            for row in reader:
                total_rows += 1
                try:
                    values = {
                        name: _finite_float(row.get(headers[name]))
                        for name in POSITION_COLUMNS
                    }
                    timestamp = _finite_float(row.get(headers[time_column]))
                    desired_row = np.asarray(
                        [values["desired_x"], values["desired_y"], values["desired_z"]],
                        dtype=float,
                    )
                    actual_row = np.asarray(
                        [values["actual_x"], values["actual_y"], values["actual_z"]],
                        dtype=float,
                    )
                    with np.errstate(over="ignore", invalid="ignore"):
                        difference = actual_row - desired_row
                    if not np.all(np.isfinite(difference)):
                        raise ValueError("position difference overflowed")
                except (TypeError, ValueError, OverflowError):
                    skipped_rows += 1
                    continue

                parsed_time.append(timestamp)
                parsed_desired.append(desired_row)
                parsed_actual.append(actual_row)
        except csv.Error as exc:
            raise LogImportError("Could not parse CSV: %s" % exc) from exc

    if not parsed_time:
        if total_rows == 0:
            raise LogImportError("Robot log contains a header but no data rows")
        raise LogImportError(
            "Robot log contains no valid numeric desired/actual position rows "
            "(%d row%s skipped)"
            % (skipped_rows, "" if skipped_rows == 1 else "s")
        )

    time_s = np.asarray(parsed_time, dtype=float)
    desired = np.asarray(parsed_desired, dtype=float)
    actual = np.asarray(parsed_actual, dtype=float)
    warnings = []

    if sort_by_time:
        order = np.argsort(time_s, kind="stable")
        if not np.array_equal(order, np.arange(time_s.size)):
            warnings.append("Samples were sorted by timestamp.")
        time_s = time_s[order]
        desired = desired[order]
        actual = actual[order]
    elif time_s.size > 1 and np.any(np.diff(time_s) < 0.0):
        warnings.append(
            "Timestamps are not monotonic; sample order was preserved."
        )

    if normalize_time:
        time_s = time_s - time_s[0]
    if skipped_rows:
        warnings.append(
            "Skipped %d invalid numeric row%s."
            % (skipped_rows, "" if skipped_rows == 1 else "s")
        )

    # The vector points from desired to actual; its norm is the connector
    # length displayed by the viewport and error graph.
    error_vector = actual - desired
    error_m = position_errors(desired, actual)
    metrics = calculate_error_metrics(error_m)

    return RobotLog(
        time_s=time_s,
        desired=desired,
        actual=actual,
        error_vector=error_vector,
        error_m=error_m,
        metrics=metrics,
        source_path=source,
        time_column=time_column,
        total_rows=total_rows,
        skipped_rows=skipped_rows,
        warnings=tuple(warnings),
    )


def load_log(path: Pathish, **kwargs: Any) -> RobotLog:
    """Compatibility wrapper around :func:`load_robot_log`."""

    return load_robot_log(path, **kwargs)


import_robot_log = load_robot_log


__all__ = [
    "ErrorMetrics",
    "LogImportError",
    "POSITION_COLUMNS",
    "REQUIRED_POSITION_COLUMNS",
    "RobotLog",
    "TIME_COLUMNS",
    "calculate_error_metrics",
    "compute_error_metrics",
    "import_robot_log",
    "load_log",
    "load_robot_log",
    "position_errors",
]
