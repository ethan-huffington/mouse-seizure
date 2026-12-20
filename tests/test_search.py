import dataclasses
from datetime import UTC, datetime, timedelta

import numpy as np
import optuna
import polars as pl
import pytest
from optuna.trial import TrialState
from test_screening import _table

from mouse_seizure import catboost_model, config, loao, search

TRAIN_IDS = [f"train_M{i}" for i in (1, 2, 3, 4, 5, 6, 8, 9)]
FOLDS = loao.grouped_folds(TRAIN_IDS, 2)
MANIFEST = {"cache_key": "test-cache"}

optuna.logging.set_verbosity(optuna.logging.WARNING)


@pytest.fixture
def optuna_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "OPTUNA_DIR", tmp_path / "optuna")
    return tmp_path / "optuna"


def _stub(values):
    """An ``evaluate_fn`` that gives every animal the next value in ``values``."""
    calls = iter(values)

    def evaluate_fn(params, report):
        v = next(calls)
        if isinstance(v, Exception):
            raise v
        auprc = {}
        for i, fold in enumerate(FOLDS):
            for a in fold.held_out:
                auprc[a] = v
            if report(i, dict(auprc), 1.0, 0.1):
                raise optuna.TrialPruned()
        return auprc

    return evaluate_fn


def _frozen(number, state, hours=0.0, value=None, **user_attrs):
    start = datetime(2026, 12, 11, 0, 0, tzinfo=UTC)
    finished = state != TrialState.RUNNING
    return optuna.trial.FrozenTrial(
        number=number,
        state=state,
        value=value,
        datetime_start=start,
        datetime_complete=start + timedelta(hours=hours) if finished else None,
        params={},
        distributions={},
        user_attrs={"role": "search", **user_attrs},
        system_attrs={},
        intermediate_values={},
        trial_id=number,
    )


def _memory_study(trials) -> optuna.Study:
    study = optuna.create_study(direction="maximize")
    for t in trials:
        study.add_trial(t)
    return study


# --- space -------------------------------------------------------------------


def test_space_matches_config_and_suggest_is_in_bounds() -> None:
    assert search.space_dict() == {d.name: d.as_dict() for d in config.STAGE1_SPACE}
    params = {
        "depth": 7,
        "learning_rate": 0.1,
        "iterations": 400,
        "l2_leaf_reg": 3.0,
        "random_strength": 1.0,
        "subsample": 0.8,
        "auto_class_weights": "SqrtBalanced",
    }
    assert search.suggest(optuna.trial.FixedTrial(params)) == params


def test_params_of_maps_none_weighting_and_defaults() -> None:
    t = _frozen(1, TrialState.COMPLETE, value=0.5)
    t.params = {"depth": 5, "auto_class_weights": "None"}
    assert search.params_of(t) == {"depth": 5, "auto_class_weights": None}
    assert (
        search.params_of(_frozen(0, TrialState.COMPLETE, value=0.5, role="defaults"))
        is None
    )


# --- opening -------------------------------------------------------------------


def test_open_creates_study_with_attributes_and_defaults_first(optuna_dir) -> None:
    study = search.open_search(MANIFEST, FOLDS)
    attrs = study.user_attrs
    for key in (
        "fingerprint",
        "fingerprint_items",
        "folds",
        "space",
        "budget",
        "pruning",
        "created_utc",
    ):
        assert key in attrs
    assert attrs["folds"] == [list(f.held_out) for f in FOLDS]
    waiting = study.get_trials(states=(TrialState.WAITING,))
    assert len(waiting) == 1
    assert waiting[0].params == {}
    assert waiting[0].user_attrs["role"] == "defaults"
    # Reopening adds nothing.
    again = search.open_search(MANIFEST, FOLDS)
    assert len(again.get_trials()) == 1


def test_fingerprint_mismatch_is_refused(optuna_dir, monkeypatch) -> None:
    search.open_search(MANIFEST, FOLDS)
    monkeypatch.setattr(
        config, "STAGE1", dataclasses.replace(config.STAGE1, max_configurations=39)
    )
    with pytest.raises(ValueError, match="stage1"):
        search.open_search(MANIFEST, FOLDS)


def test_fingerprint_names_cache_change(optuna_dir) -> None:
    search.open_search(MANIFEST, FOLDS)
    with pytest.raises(ValueError, match="cache_key"):
        search.open_search({"cache_key": "other"}, FOLDS)


# --- evaluate (real fits, tiny settings) ---------------------------------------


def _tables_by_animal() -> dict[str, list[pl.DataFrame]]:
    return {a: [_table(a, seed=k)] for k, a in enumerate(TRAIN_IDS)}


def test_evaluate_scores_every_animal_and_reports_running_means() -> None:
    seen = []

    def report(i, auprc, seconds, lr):
        seen.append((i, len(auprc), np.mean(list(auprc.values())), seconds, lr))
        return False

    auprc = search.evaluate(
        {"iterations": 20, "depth": 3}, FOLDS, _tables_by_animal(), report
    )
    assert sorted(auprc) == sorted(TRAIN_IDS)
    assert all(np.isfinite(v) and 0 <= v <= 1 for v in auprc.values())
    assert [s[:2] for s in seen] == [(0, 2), (1, 4), (2, 6), (3, 8)]
    assert seen[-1][2] == pytest.approx(np.mean(list(auprc.values())))
    assert all(s[3] > 0 and s[4] > 0 for s in seen)


def test_evaluate_prunes_when_report_says_so() -> None:
    calls = []

    def report(i, auprc, seconds, lr):
        calls.append(i)
        return i == 1

    with pytest.raises(optuna.TrialPruned):
        search.evaluate(
            {"iterations": 10, "depth": 2}, FOLDS, _tables_by_animal(), report
        )
    assert calls == [0, 1]


def test_evaluate_never_trains_on_held_out_animals(monkeypatch) -> None:
    real = catboost_model.make_fit_fold

    def spying(params=None):
        inner = real(params)

        def fit_fold(fold, training_tables):
            for a in fold.held_out:
                assert a not in training_tables
                for tables in training_tables.values():
                    for t in tables:
                        assert a not in t["animal_id"].unique().to_list()
            return inner(fold, training_tables)

        return fit_fold

    monkeypatch.setattr(catboost_model, "make_fit_fold", spying)
    search.evaluate(
        {"iterations": 5, "depth": 2}, FOLDS, _tables_by_animal(), lambda *a: False
    )


# --- run_chunk: pruning, budget, resume, failure, determinism -------------------


def test_pruning_spares_startup_and_stops_poor_configuration(optuna_dir) -> None:
    study = search.open_search(MANIFEST, FOLDS)
    values = [0.8, 0.81, 0.79, 0.8, 0.82, 0.2, 0.2]
    search.run_chunk(study, _stub(values), limit=7)
    states = [t.state for t in study.get_trials()]
    assert states[:5] == [TrialState.COMPLETE] * 5
    assert states[5] == TrialState.PRUNED
    pruned = study.get_trials()[5]
    assert sum(k.startswith("auprc_") for k in pruned.user_attrs) == 4
    assert all(t.number != 5 for t in search.top(study, 7))


def test_budget_counts_complete_pruned_failed_not_interrupted() -> None:
    study = _memory_study(
        [
            _frozen(0, TrialState.COMPLETE, 1.0, 0.7, role="defaults"),
            _frozen(1, TrialState.PRUNED, 0.5),
            _frozen(2, TrialState.FAIL, 0.25, fail_reason="ValueError: x"),
            _frozen(3, TrialState.FAIL, 2.0, fold_seconds=[1800.0]),  # Ctrl-C
        ]
    )
    b = search.budget(study)
    assert b.configurations_used == 3
    assert (b.n_complete, b.n_pruned, b.n_failed, b.n_interrupted) == (1, 1, 1, 1)
    assert b.hours_used == pytest.approx(1.0 + 0.5 + 0.25 + 0.5)
    assert b.may_start


def test_budget_time_cap() -> None:
    study = _memory_study([_frozen(0, TrialState.COMPLETE, 12.5, 0.7)])
    b = search.budget(study)
    assert not b.may_start and b.reason == "time_cap"


def test_run_chunk_stops_at_cap_and_chunk_limit(optuna_dir, monkeypatch) -> None:
    monkeypatch.setattr(
        config, "STAGE1", dataclasses.replace(config.STAGE1, max_configurations=3)
    )
    study = search.open_search(MANIFEST, FOLDS)
    res = search.run_chunk(study, _stub([0.5] * 10))
    assert res.stopped == "cap" and len(res.ran) == 3
    assert search.run_chunk(study, _stub([0.5])).ran == []

    monkeypatch.setattr(config, "OPTUNA_DIR", optuna_dir.parent / "second")
    study2 = search.open_search(MANIFEST, FOLDS)
    ticks = iter([0.0, 0.0, 9 * 3600.0])
    res2 = search.run_chunk(study2, _stub([0.5] * 10), clock=lambda: next(ticks))
    assert res2.stopped == "chunk_limit" and len(res2.ran) == 1


def test_resume_marks_interrupted_and_reenqueues_defaults(optuna_dir) -> None:
    study = search.open_search(MANIFEST, FOLDS)
    running = study.ask()  # the defaults configuration, then the process "dies"
    assert running.user_attrs["role"] == "defaults"
    del study

    study = search.open_search(MANIFEST, FOLDS)
    first = study.get_trials()[0]
    assert first.state == TrialState.FAIL
    assert first.user_attrs["interrupted"] is True
    assert search.status(first) == "interrupted"
    assert search.budget(study).configurations_used == 0
    waiting = study.get_trials(states=(TrialState.WAITING,))
    assert [t.user_attrs["role"] for t in waiting] == ["defaults"]

    search.run_chunk(study, _stub([0.6, 0.5]), limit=2)
    complete = study.get_trials(states=(TrialState.COMPLETE,))
    assert complete[0].user_attrs["role"] == "defaults"
    assert search.budget(study).configurations_used == 2


def test_resumed_chunk_does_not_replay_random_draws(optuna_dir) -> None:
    study = search.open_search(MANIFEST, FOLDS)
    search.run_chunk(study, _stub([0.6, 0.5]), limit=2)  # defaults + one random draw
    del study

    study = search.open_search(MANIFEST, FOLDS)
    search.run_chunk(study, _stub([0.4]), limit=1)
    first, resumed = study.get_trials()[1], study.get_trials()[2]
    assert resumed.params != first.params


def test_failure_is_recorded_and_search_continues(optuna_dir) -> None:
    study = search.open_search(MANIFEST, FOLDS)
    search.run_chunk(study, _stub([0.6, RuntimeError("boom"), 0.5]), limit=3)
    states = [t.state for t in study.get_trials()]
    assert states == [TrialState.COMPLETE, TrialState.FAIL, TrialState.COMPLETE]
    failed = study.get_trials()[1]
    assert failed.user_attrs["fail_reason"] == "RuntimeError: boom"
    assert search.status(failed) == "failed"
    assert search.budget(study).configurations_used == 3


def test_uninterrupted_search_is_deterministic(optuna_dir, monkeypatch) -> None:
    def proposals(directory):
        monkeypatch.setattr(config, "OPTUNA_DIR", directory)
        study = search.open_search(MANIFEST, FOLDS)
        search.run_chunk(study, _stub([0.5 + 0.01 * i for i in range(8)]), limit=8)
        return [t.params for t in study.get_trials()]

    assert proposals(optuna_dir / "a") == proposals(optuna_dir / "b")


def test_on_end_called_for_every_configuration(optuna_dir) -> None:
    study = search.open_search(MANIFEST, FOLDS)
    ended = []
    search.run_chunk(study, _stub([0.6, 0.5]), limit=2, on_end=ended.append)
    assert [t.number for t in ended] == [0, 1]


# --- tables, top ----------------------------------------------------------------


def test_configurations_table_and_top() -> None:
    auprc = {f"auprc_{a}": 0.5 for a in TRAIN_IDS}
    study = _memory_study(
        [
            _frozen(
                0,
                TrialState.COMPLETE,
                1.0,
                0.70,
                role="defaults",
                learning_rate_resolved=[0.1, 0.12],
                **auprc,
            ),
            _frozen(1, TrialState.COMPLETE, 1.0, 0.75, **auprc),
            _frozen(2, TrialState.COMPLETE, 1.0, 0.75, **auprc),
            _frozen(3, TrialState.PRUNED, 0.5),
            _frozen(4, TrialState.FAIL, 0.1, fail_reason="ValueError: x"),
            _frozen(5, TrialState.FAIL, 0.1, fold_seconds=[60.0]),
        ]
    )
    study.set_user_attr("folds", [list(f.held_out) for f in FOLDS])
    table = search.configurations_table(study)
    assert table["status"].to_list() == [
        "complete",
        "complete",
        "complete",
        "pruned",
        "failed",
        "interrupted",
    ]
    assert table["rank"].to_list() == [3, 1, 2, None, None, None]
    assert table.filter(pl.col("configuration") == 0)["learning_rate"][
        0
    ] == pytest.approx(0.11)
    assert table.filter(pl.col("configuration") == 0)["depth"][0] == 6
    for col in [
        "configuration",
        "role",
        "status",
        "score",
        "rank",
        "seconds",
        "fail_reason",
        *[f"auprc_{a}" for a in TRAIN_IDS],
        *search.SETTING_NAMES,
    ]:
        assert col in table.columns
    assert [t.number for t in search.top(study, 3)] == [1, 2, 0]
    assert [t.number for t in search.top(study, 5)] == [1, 2, 0]


# --- final-run selection (US2) --------------------------------------------------


def test_top_with_fewer_complete_than_requested() -> None:
    study = _memory_study(
        [
            _frozen(0, TrialState.COMPLETE, 1.0, 0.7),
            _frozen(1, TrialState.COMPLETE, 1.0, 0.6),
            _frozen(2, TrialState.PRUNED, 0.5),
        ]
    )
    assert [t.number for t in search.top(study, 3)] == [0, 1]


def test_finals_ready(monkeypatch) -> None:
    monkeypatch.setattr(
        config, "STAGE1", dataclasses.replace(config.STAGE1, max_configurations=2)
    )
    open_ = _memory_study([_frozen(0, TrialState.COMPLETE, 1.0, 0.7)])
    ok, why = search.finals_ready(open_)
    assert not ok and "can still start" in why
    nothing = _memory_study(
        [_frozen(0, TrialState.PRUNED, 1.0), _frozen(1, TrialState.PRUNED, 1.0)]
    )
    ok, why = search.finals_ready(nothing)
    assert not ok and "no configuration completed" in why
    done = _memory_study(
        [_frozen(0, TrialState.COMPLETE, 1.0, 0.7), _frozen(1, TrialState.PRUNED, 1.0)]
    )
    assert search.finals_ready(done) == (True, "")
