import dataclasses
import os

import pytest

from mouse_seizure import config


def test_scoring_is_rodent_scale() -> None:
    assert config.SCORING.as_dict() == {
        "toleranceStart": 0.5,
        "toleranceEnd": 0.5,
        "minOverlap": 0.0,
        "maxEventDuration": 60.0,
        "minDurationBetweenEvents": 0.5,
    }


def test_scoring_is_frozen() -> None:
    with pytest.raises(dataclasses.FrozenInstanceError):
        config.SCORING.toleranceStart = 30.0  # type: ignore[misc]


def test_project_root_independent_of_cwd(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    assert (config.project_root() / "pyproject.toml").is_file()
    assert os.getcwd() == str(tmp_path)


def test_window_sizes() -> None:
    assert (config.WINDOW_N, config.STEP_N) == (800, 200)
