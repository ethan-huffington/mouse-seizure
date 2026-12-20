import optuna
import pytest
import torch
from conftest import synthetic_recording

from mouse_seizure import config, loao, prepare, search, unet_search

CPU = torch.device("cpu")
TINY_BASE = config.UNetParams(
    widths=(4, 8),
    kernel=3,
    segment_s=2.0,
    batch_size=4,
    steps=3,
    piece_n=512,
    margin_n=128,
    predict_batch=8,
    log_every=1,
)
TINY_SPACE = (
    config.SearchDim("widths", "categorical", choices=("4,8", "4,8,16")),
    config.SearchDim("kernel", "categorical", choices=(3, 5)),
    config.SearchDim("steps", "int", 2, 4),
    config.SearchDim("max_lr", "float", 1e-3, 1e-2, log=True),
    config.SearchDim("bce_weight", "float", 0.2, 1.0),
    config.SearchDim("positive_fraction", "float", 0.25, 0.75),
    config.SearchDim("segment_s", "categorical", choices=(2.0, 4.0)),
)


@pytest.fixture
def tiny(monkeypatch):
    monkeypatch.setattr(config, "UNET_SEARCH_BASE", TINY_BASE)
    monkeypatch.setattr(config, "UNET_SPACE", TINY_SPACE)
    monkeypatch.setattr(config, "BATCH_SIGNAL_S", 8.0)


@pytest.fixture
def animals(tmp_dirs, write_mat, tiny):
    for k, i in enumerate((1, 2, 3, 4, 5, 6, 8, 9)):
        x, m = synthetic_recording(30, 1000, [(10.0, 14.0)], seed=k)
        write_mat(tmp_dirs["RAW_DIR"] / f"Day1_M{i}.mat", x, m, 1000.0)
    manifest = prepare.prepare_all()
    by_animal: dict[str, list] = {}
    for r in prepare.load_recordings("train", manifest):
        by_animal.setdefault(r.animal_id, []).append(r)
    folds = loao.grouped_folds(sorted(by_animal), 2)
    return manifest, folds, by_animal


def test_to_params_defaults_and_settings(tiny) -> None:
    assert unet_search.to_params(None) == TINY_BASE
    p = unet_search.to_params(
        {
            "widths": "4,8,16",
            "kernel": 5,
            "steps": 3,
            "max_lr": 0.005,
            "bce_weight": 0.7,
            "positive_fraction": 0.3,
            "segment_s": 4.0,
        }
    )
    assert (p.widths, p.kernel, p.steps, p.segment_s, p.batch_size) == (
        (4, 8, 16),
        5,
        3,
        4.0,
        2,
    )
    assert (p.piece_n, p.margin_n) == (TINY_BASE.piece_n, TINY_BASE.margin_n)


def test_real_space_and_base_are_valid() -> None:
    base = config.UNET_SEARCH_BASE
    assert (base.piece_n, base.margin_n) == (16384, 2048)
    assert unet_search.to_params(None).batch_size == 16  # v1's recipe: 320 s / 20 s
    # Every corner of the real space is a valid UNetParams (margins, divisibility).
    for widths in config.UNET_SPACE[0].choices:
        for kernel in config.UNET_SPACE[1].choices:
            for segment in config.UNET_SPACE[6].choices:
                unet_search.to_params(
                    {
                        "widths": widths,
                        "kernel": kernel,
                        "steps": 1000,
                        "max_lr": 1e-3,
                        "bce_weight": 0.5,
                        "positive_fraction": 0.5,
                        "segment_s": segment,
                    }
                )
    d = unet_search.definition()
    assert d.budget.max_hours == 14.0 and d.budget.chunk_hours == 6.0
    assert d.setting_names == (
        "widths",
        "kernel",
        "steps",
        "max_lr",
        "bce_weight",
        "positive_fraction",
        "segment_s",
    )


def test_evaluate_scores_all_animals_and_never_trains_on_held_out(animals) -> None:
    _, folds, by_animal = animals
    owner = {r.recording_id: a for a, recs in by_animal.items() for r in recs}
    calls = []

    def report(i, auprc, seconds, lr, extra=None):
        calls.append((i, sorted(auprc), lr, extra))
        return False

    auprc = unet_search.evaluate(TINY_BASE, folds, by_animal, report, device=CPU)
    assert sorted(auprc) == sorted(by_animal)
    assert all(0 <= v <= 1 for v in auprc.values())
    assert [len(c[1]) for c in calls] == [2, 4, 6, 8]
    for (i, _, lr, extra), fold in zip(calls, folds, strict=True):
        assert lr is None
        trained = extra[f"training_recordings_{i}"].split(",")
        assert {owner[r] for r in trained} == set(fold.training_animals)  # SC-006
        assert extra[f"train_seconds_{i}"] > 0


def test_evaluate_prunes_when_told(animals) -> None:
    _, folds, by_animal = animals
    with pytest.raises(optuna.TrialPruned):
        unet_search.evaluate(
            TINY_BASE, folds, by_animal, lambda *a, **k: True, device=CPU
        )


def _search(manifest, folds, by_animal, limit: int) -> optuna.Study:
    d = unet_search.definition()
    study = search.open_search(manifest, folds, definition=d)

    def evaluate_fn(params, report):
        return unet_search.evaluate(params, folds, by_animal, report, device=CPU)

    search.run_chunk(study, evaluate_fn, limit=limit, definition=d)
    return study


def test_search_chunk_defaults_first_deterministic_and_resumable(
    animals, monkeypatch, tmp_path
) -> None:
    manifest, folds, by_animal = animals
    d = unet_search.definition()
    study = _search(manifest, folds, by_animal, limit=2)
    trials = study.get_trials()
    assert trials[0].user_attrs["role"] == "defaults"
    assert [search.status(t) for t in trials] == ["complete", "complete"]
    assert "learning_rate_resolved" not in trials[0].user_attrs
    assert "training_recordings_3" in trials[1].user_attrs

    table = search.configurations_table(study, d)
    assert table["widths"][0] == "4,8"
    assert table["batch_size"].to_list()[0] == 4
    assert table["kernel"].dtype == table["batch_size"].dtype

    # Resuming continues the same study toward the same budget.
    again = search.open_search(manifest, folds, definition=d)
    assert search.budget(again, d).configurations_used == 2

    # A fresh search with the same seed proposes and scores the same configurations.
    monkeypatch.setattr(config, "OPTUNA_DIR", tmp_path / "second")
    other = _search(manifest, folds, by_animal, limit=2)
    assert [t.params for t in other.get_trials()] == [t.params for t in trials]
    assert [t.value for t in other.get_trials()] == [t.value for t in trials]
