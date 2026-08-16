from __future__ import annotations

from pathlib import Path

import numpy as np

from path_animation.animate_robot_path import (
    SCRIPT_DIRECTORY,
    load_log,
    parse_arguments,
    resolve_csv_path,
)


def test_default_csv_resolves_beside_visualiser() -> None:
    options = parse_arguments([])

    assert resolve_csv_path(options.csv) == SCRIPT_DIRECTORY / options.csv


def test_command_line_overrides_animation_defaults() -> None:
    options = parse_arguments(
        [
            "run.csv",
            "--speed",
            "2",
            "--frame-step",
            "5",
            "--trail-length",
            "20",
            "--save",
            "run.gif",
        ]
    )

    assert options.csv == "run.csv"
    assert options.speed == 2.0
    assert options.frame_step == 5
    assert options.trail_length == 20
    assert options.save == "run.gif"


def test_load_log_repairs_time_and_skips_invalid_positions(tmp_path: Path) -> None:
    csv_path = tmp_path / "log.csv"
    csv_path.write_text(
        "time_s,desired_x,desired_y,desired_z,actual_x,actual_y,actual_z\n"
        "1.0,0,0,0,0,0,0\n"
        "1.0,1,0,0,1,0,0\n"
        "3.0,2,0,0,2,0,0\n"
        ",bad,0,0,3,0,0\n",
        encoding="utf-8",
    )

    data, times, default_dt = load_log(csv_path)

    assert len(data) == 3
    assert np.allclose(times, [0.0, 2.0, 4.0])
    assert default_dt == 2.0
