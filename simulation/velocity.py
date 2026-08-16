"""Backward-compatible imports for the former velocity helper module.

New code should import these functions from :mod:`simulation.metrics`.
"""

from .metrics import (
    acceleration,
    acceleration_magnitude,
    calculate_acceleration,
    calculate_acceleration_magnitude,
    calculate_speed,
    calculate_velocity,
    compute_acceleration,
    compute_path_length,
    compute_speed,
    compute_velocity,
    differentiate,
    numerical_derivative,
    speed,
    velocity,
)

__all__ = [
    "acceleration",
    "acceleration_magnitude",
    "calculate_acceleration",
    "calculate_acceleration_magnitude",
    "calculate_speed",
    "calculate_velocity",
    "compute_acceleration",
    "compute_path_length",
    "compute_speed",
    "compute_velocity",
    "differentiate",
    "numerical_derivative",
    "speed",
    "velocity",
]
