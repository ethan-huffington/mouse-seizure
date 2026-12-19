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


def test_unet_defaults_are_v1_recipe() -> None:
    u = config.UNET
    assert (u.widths, u.kernel, u.segment_n, u.batch_size, u.steps) == (
        (16, 32, 64, 128),
        9,
        8000,
        16,
        2500,
    )
    assert (u.max_lr, u.weight_decay, u.bce_weight, u.positive_fraction) == (
        2e-3,
        1e-4,
        0.5,
        0.5,
    )
    assert config.TRACE_BIN_N == 40
    assert u.as_dict()["widths"] == "16,32,64,128"


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"kernel": 8}, "kernel"),
        ({"widths": (16, 16)}, "widths"),
        ({"widths": ()}, "widths"),
        ({"piece_n": 8200}, "piece_n"),
        ({"margin_n": 4096}, "margin_n"),
        ({"margin_n": 1000}, "margin_n"),
        ({"segment_s": 20.01}, "segment"),
        ({"positive_fraction": 1.5}, "positive_fraction"),
        ({"bce_weight": 0.0}, "bce_weight"),
        ({"steps": 0}, "steps"),
    ],
)
def test_unet_params_validation(kwargs: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        config.UNetParams(**kwargs)
