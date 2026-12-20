"""Stage-1 searches: CatBoost (003 spec US1; research R1-R8) and the U-Net (006).

Each configuration is a set of model settings, scored by the mean of the 8 training
animals' out-of-fold AUPRCs over 4 folds that hold out fixed pairs of animals. Optuna
proposes configurations (TPE, seeded) and stops poor ones early (median pruning after 2
folds). This module adds what Optuna lacks:
- the budget across chunks (40 configurations or 12 h)
- resuming after an interruption
- a fingerprint that stops one search from mixing code or settings versions

What is model-specific (budget, space, driver script, how settings reach the model) is a
``SearchDefinition`` (006 research R1). Every function takes ``definition``; omitted, it
is CatBoost's, rebuilt from ``config`` at call time.

Optuna calls a configuration a *trial*. In this project the word means nothing else.
"""

import hashlib
import json
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime

import numpy as np
import optuna
import polars as pl
from optuna.trial import FrozenTrial, TrialState
from sklearn.metrics import average_precision_score

from mouse_seizure import catboost_model, config
from mouse_seizure.loao import GroupFold

SETTING_NAMES = tuple(d.name for d in config.STAGE1_SPACE)
"""CatBoost's searched settings."""

DEFAULT_SETTINGS = {
    "depth": 6,
    "iterations": 1000,
    "l2_leaf_reg": 3.0,
    "random_strength": 1.0,
    "subsample": 0.8,
    "auto_class_weights": "None",
}
"""CatBoost 1.2.10's CPU defaults for the searched settings, as feature 002 used them.
The learning rate is chosen by CatBoost and read back per fold (research R5)."""

Report = Callable[..., bool]
"""``report(fold_index, auprc_so_far, fold_seconds, learning_rate, extra=None) -> prune?``

``learning_rate`` is CatBoost's resolved rate, or ``None`` for models without one;
``extra`` holds further per-fold records, stored as configuration attributes (006)."""
EvaluateFn = Callable[[object, Report], dict[str, float]]
"""``evaluate(model_settings, report)``; model settings are ``params_of``'s result."""


# --- the definition ------------------------------------------------------------


@dataclass(frozen=True)
class SearchDefinition:
    """What one stage-1 search needs beyond the generic machinery (006 data-model)."""

    budget: config.Stage1Params
    space: tuple[config.SearchDim, ...]
    script: str
    """Driver script, relative to the project root; hashed with ``src/``."""
    settings: Callable[[], dict]
    """Fingerprint items besides code and data."""
    to_model: Callable[[dict | None], object]
    """Suggested settings (``None`` for the defaults) -> what ``evaluate`` receives."""
    defaults_used: Callable[[FrozenTrial], dict]
    """The searched settings reported for the defaults configuration."""
    feature: str
    """MLflow ``feature`` tag of the search's runs."""
    extra_columns: dict[str, Callable[[dict], object]] = field(default_factory=dict)
    """Derived columns for the configurations table and configuration runs."""

    @property
    def setting_names(self) -> tuple[str, ...]:
        return tuple(d.name for d in self.space)


def catboost_definition() -> SearchDefinition:
    """Feature 003's search, from ``config`` as it is now (tests may patch it)."""
    return SearchDefinition(
        budget=config.STAGE1,
        space=config.STAGE1_SPACE,
        script="experiments/catboost_search.py",
        settings=config.stage1_settings,
        to_model=lambda s: None if s is None else _to_catboost(s),
        defaults_used=_catboost_defaults_used,
        feature="003-catboost-stage1-search",
    )


def _d(definition: SearchDefinition | None) -> SearchDefinition:
    return definition or catboost_definition()


# --- the space -----------------------------------------------------------------


def space_dict(definition: SearchDefinition | None = None) -> dict:
    """The search space as recorded with the study."""
    return {d.name: d.as_dict() for d in _d(definition).space}


def suggest(trial: optuna.Trial, definition: SearchDefinition | None = None) -> dict:
    """Sample one configuration's settings."""
    out = {}
    for d in _d(definition).space:
        if d.kind == "int":
            out[d.name] = trial.suggest_int(d.name, int(d.low), int(d.high), log=d.log)
        elif d.kind == "float":
            out[d.name] = trial.suggest_float(d.name, d.low, d.high, log=d.log)
        else:
            out[d.name] = trial.suggest_categorical(d.name, list(d.choices))
    return out


def _to_catboost(settings: dict) -> dict:
    out = dict(settings)
    if out.get("auto_class_weights") == "None":
        out["auto_class_weights"] = None
    return out


def params_of(trial: FrozenTrial, definition: SearchDefinition | None = None):
    """Model settings for a configuration (CatBoost: ``None`` for the defaults)."""
    d = _d(definition)
    if trial.user_attrs.get("role") == "defaults":
        return d.to_model(None)
    return d.to_model(dict(trial.params))


# --- fingerprint and opening ------------------------------------------------------


def _code_hash(definition: SearchDefinition | None = None) -> str:
    files = sorted((config.ROOT / "src" / "mouse_seizure").rglob("*.py"))
    files.append(config.ROOT / _d(definition).script)
    h = hashlib.sha256()
    for f in files:
        if f.is_file():
            h.update(str(f.relative_to(config.ROOT)).encode())
            h.update(f.read_bytes())
    return h.hexdigest()


def fingerprint(
    manifest: dict, definition: SearchDefinition | None = None
) -> tuple[str, dict]:
    """Hash of everything that decides the search's results, and the items hashed (R7).

    "Code" is the content of the code that decides results, not the git commit, so a
    commit that only touches docs does not block resuming.
    """
    d = _d(definition)
    items = {
        "code": _code_hash(d),
        "cache_key": manifest["cache_key"],
        **d.settings(),
    }
    items = json.loads(json.dumps(items, sort_keys=True, default=str))  # as stored
    digest = hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()
    return digest, items


def _storage_url(b: config.Stage1Params) -> str:
    config.OPTUNA_DIR.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{config.OPTUNA_DIR / (b.study_name + '.db')}"


def _sampler(b: config.Stage1Params, n_trials: int = 0) -> optuna.samplers.BaseSampler:
    """TPE seeded by the search's seed plus the configurations already in the study, so a
    resumed chunk continues deterministically instead of replaying earlier random draws
    (006 research R8)."""
    return optuna.samplers.TPESampler(seed=b.sampler_seed + n_trials)


def _pruner(b: config.Stage1Params) -> optuna.pruners.BasePruner:
    return optuna.pruners.MedianPruner(
        n_startup_trials=b.prune_n_startup,
        n_warmup_steps=b.prune_at_fold - 1,
    )


def open_search(
    manifest: dict,
    folds: list[GroupFold],
    *,
    create: bool = True,
    definition: SearchDefinition | None = None,
) -> optuna.Study:
    """Create the study, or load it and check it may be resumed.

    On load: refuse if the fingerprint changed (naming what changed), mark configurations
    left running by a dead process as interrupted, and re-enqueue the defaults if they
    never finished. On creation: record the study attributes and enqueue the defaults.
    With ``create=False`` the study is opened read-only: it must exist, the fingerprint
    is still checked, and nothing is changed (used by the final runs).
    """
    d = _d(definition)
    b = d.budget
    url = _storage_url(b)
    name = b.study_name
    digest, items = fingerprint(manifest, d)

    if name in optuna.get_all_study_names(storage=url):
        study = optuna.load_study(
            study_name=name, storage=url, sampler=_sampler(b), pruner=_pruner(b)
        )
        if study.user_attrs.get("fingerprint") != digest:
            stored = study.user_attrs.get("fingerprint_items", {})
            changed = sorted(
                k for k in set(items) | set(stored) if items.get(k) != stored.get(k)
            )
            raise ValueError(
                f"search {name!r} was started with different {', '.join(changed)}; "
                "it cannot be resumed. Start a new search (move or delete "
                f"{config.OPTUNA_DIR / (name + '.db')})."
            )
        study.sampler = _sampler(b, len(study.trials))
        if create:
            _mark_interrupted(study)
            _ensure_defaults(study)
        return study

    if not create:
        raise FileNotFoundError(f"no search {name!r} in {config.OPTUNA_DIR}")
    study = optuna.create_study(
        study_name=name,
        storage=url,
        direction="maximize",
        sampler=_sampler(b),
        pruner=_pruner(b),
    )
    s = b
    for key, value in {
        "fingerprint": digest,
        "fingerprint_items": items,
        "folds": [list(f.held_out) for f in folds],
        "space": space_dict(d),
        "budget": {
            "max_configurations": s.max_configurations,
            "max_hours": s.max_hours,
            "chunk_hours": s.chunk_hours,
        },
        "pruning": {"n_startup": s.prune_n_startup, "at_fold": s.prune_at_fold},
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }.items():
        study.set_user_attr(key, value)
    _ensure_defaults(study)
    return study


def _mark_interrupted(study: optuna.Study) -> list[int]:
    """Configurations still RUNNING belong to a dead process: mark them interrupted.

    Safe because only one process ever runs the search (research R7). Optuna has no
    public call for this, so the study's storage is used directly.
    """
    marked = []
    for t in study.get_trials(deepcopy=False, states=(TrialState.RUNNING,)):
        study._storage.set_trial_user_attr(t._trial_id, "interrupted", True)
        study._storage.set_trial_state_values(t._trial_id, TrialState.FAIL)
        marked.append(t.number)
    return marked


def _ensure_defaults(study: optuna.Study) -> None:
    """Enqueue the defaults unless they finished (counted) or are already waiting."""
    for t in study.get_trials(deepcopy=False):
        if t.user_attrs.get("role") == "defaults" and status(t) in (
            "complete",
            "pruned",
            "failed",
            "waiting",
            "running",
        ):
            return
    study.enqueue_trial({}, user_attrs={"role": "defaults"})


# --- states and budget ---------------------------------------------------------


def status(t: FrozenTrial) -> str:
    """``complete``, ``pruned``, ``failed``, ``interrupted``, ``running`` or ``waiting``."""
    if t.state == TrialState.COMPLETE:
        return "complete"
    if t.state == TrialState.PRUNED:
        return "pruned"
    if t.state == TrialState.FAIL:
        return "failed" if "fail_reason" in t.user_attrs else "interrupted"
    if t.state == TrialState.RUNNING:
        return "running"
    return "waiting"


def _seconds(t: FrozenTrial) -> float:
    s = status(t)
    if s == "interrupted":
        return float(sum(t.user_attrs.get("fold_seconds", [])))
    if (
        s in ("complete", "pruned", "failed")
        and t.datetime_complete
        and t.datetime_start
    ):
        return (t.datetime_complete - t.datetime_start).total_seconds()
    return 0.0


@dataclass(frozen=True)
class Budget:
    configurations_used: int
    hours_used: float
    n_complete: int
    n_pruned: int
    n_failed: int
    n_interrupted: int
    may_start: bool
    reason: str | None
    """``cap`` or ``time_cap`` when no further configuration may start."""


def budget(study: optuna.Study, definition: SearchDefinition | None = None) -> Budget:
    """What the search has used, from the study alone (data-model Configuration rules)."""
    cap = _d(definition).budget
    trials = study.get_trials(deepcopy=False)
    counts = {s: 0 for s in ("complete", "pruned", "failed", "interrupted")}
    for t in trials:
        s = status(t)
        if s in counts:
            counts[s] += 1
    used = counts["complete"] + counts["pruned"] + counts["failed"]
    hours = sum(_seconds(t) for t in trials) / 3600
    reason = None
    if used >= cap.max_configurations:
        reason = "cap"
    elif hours >= cap.max_hours:
        reason = "time_cap"
    return Budget(
        configurations_used=used,
        hours_used=hours,
        n_complete=counts["complete"],
        n_pruned=counts["pruned"],
        n_failed=counts["failed"],
        n_interrupted=counts["interrupted"],
        may_start=reason is None,
        reason=reason,
    )


def finals_ready(
    study: optuna.Study, definition: SearchDefinition | None = None
) -> tuple[bool, str]:
    """True once no configuration may start and at least one completed (research R10)."""
    cap = _d(definition).budget
    b = budget(study, definition)
    if b.may_start:
        return False, (
            f"the search can still start configurations "
            f"({b.configurations_used}/{cap.max_configurations} used, "
            f"{b.hours_used:.1f}/{cap.max_hours:g} h)"
        )
    if b.n_complete == 0:
        return False, "the budget is spent and no configuration completed"
    return True, ""


# --- evaluating one configuration ------------------------------------------------


def evaluate(
    params: dict | None,
    folds: list[GroupFold],
    tables_by_animal: dict[str, list[pl.DataFrame]],
    report: Report,
) -> dict[str, float]:
    """Per-animal out-of-fold AUPRC for one configuration over the grouped folds.

    Each fold screens and fits on its 6 training animals only, then scores each held-out
    animal on its own concatenated windows, as feature 001's ``animal_metrics`` does
    (research R3). After each fold ``report`` is called; if it returns true, the
    configuration is pruned.
    """
    fit_fold = catboost_model.make_fit_fold(params)
    auprc: dict[str, float] = {}
    for i, fold in enumerate(folds):
        t0 = time.monotonic()
        fit = fit_fold(fold, {a: tables_by_animal[a] for a in fold.training_animals})
        for animal in fold.held_out:
            tables = tables_by_animal[animal]
            y = np.concatenate([t["label"].to_numpy() for t in tables])
            p = np.concatenate([fit.predict(t) for t in tables])
            value = float(average_precision_score(y, p)) if y.any() else math.nan
            if not math.isfinite(value):
                raise ValueError(f"{animal}: AUPRC undefined (no seizure windows)")
            auprc[animal] = value
        if report(
            i, dict(auprc), time.monotonic() - t0, float(fit.params["learning_rate"])
        ):
            raise optuna.TrialPruned()
    return auprc


def _objective(
    evaluate_fn: EvaluateFn, definition: SearchDefinition | None = None
) -> Callable[[optuna.Trial], float]:
    d = _d(definition)

    def objective(trial: optuna.Trial) -> float:
        if trial.user_attrs.get("role") == "defaults":
            params = d.to_model(None)
        else:
            trial.set_user_attr("role", "search")
            params = d.to_model(suggest(trial, d))
        fold_seconds: list[float] = []
        rates: list[float] = []

        def report(
            i: int,
            auprc: dict[str, float],
            seconds: float,
            lr: float | None,
            extra: dict | None = None,
        ) -> bool:
            for animal, value in auprc.items():
                trial.set_user_attr(f"auprc_{animal}", value)
            fold_seconds.append(seconds)
            trial.set_user_attr("fold_seconds", fold_seconds)
            if lr is not None:
                rates.append(lr)
                trial.set_user_attr("learning_rate_resolved", rates)
            for key, value in (extra or {}).items():
                trial.set_user_attr(key, value)
            trial.report(float(np.mean(list(auprc.values()))), i)
            return i == d.budget.prune_at_fold - 1 and trial.should_prune()

        try:
            auprc = evaluate_fn(params, report)
        except optuna.TrialPruned:
            raise
        except Exception as e:
            trial.set_user_attr("fail_reason", f"{type(e).__name__}: {e}"[:500])
            raise
        return float(np.mean(list(auprc.values())))

    return objective


# --- the loop --------------------------------------------------------------------


@dataclass(frozen=True)
class ChunkResult:
    stopped: str
    """``cap``, ``time_cap``, ``chunk_limit`` or ``limit``."""
    ran: list[int]


def run_chunk(
    study: optuna.Study,
    evaluate_fn: EvaluateFn,
    *,
    on_end: Callable[[FrozenTrial], None] | None = None,
    clock: Callable[[], float] = time.monotonic,
    limit: int | None = None,
    definition: SearchDefinition | None = None,
) -> ChunkResult:
    """Run configurations one at a time until a budget or the chunk limit stops it.

    A configuration that has started always finishes, so a cap is exceeded by at most
    one configuration's duration. ``limit`` (most configurations in this chunk) is for
    tests and smoke runs.
    """
    d = _d(definition)
    start = clock()
    ran: list[int] = []
    objective = _objective(evaluate_fn, d)
    while True:
        b = budget(study, d)
        if not b.may_start:
            return ChunkResult(b.reason or "cap", ran)
        if (clock() - start) / 3600 >= d.budget.chunk_hours:
            return ChunkResult("chunk_limit", ran)
        if limit is not None and len(ran) >= limit:
            return ChunkResult("limit", ran)
        study.optimize(objective, n_trials=1, catch=(Exception,), gc_after_trial=True)
        last = study.get_trials(deepcopy=False)[-1]
        ran.append(last.number)
        if on_end is not None:
            on_end(study.get_trials()[-1])


# --- reporting ---------------------------------------------------------------------


def top(study: optuna.Study, n: int) -> list[FrozenTrial]:
    """The best ``n`` complete configurations; ties go to the lower number."""
    complete = [t for t in study.get_trials() if status(t) == "complete"]
    return sorted(complete, key=lambda t: (-t.value, t.number))[:n]


def settings_used(t: FrozenTrial, definition: SearchDefinition | None = None) -> dict:
    """The searched settings a configuration ran with; defaults filled in for config 0.

    Derived columns of the definition (``extra_columns``) follow the searched settings.
    """
    d = _d(definition)
    if t.user_attrs.get("role") == "defaults":
        used = d.defaults_used(t)
    else:
        used = {name: t.params.get(name) for name in d.setting_names}
    for name, derive in d.extra_columns.items():
        used[name] = derive(used)
    return used


def _catboost_defaults_used(t: FrozenTrial) -> dict:
    """CatBoost's defaults, with the learning rate it resolved per fold (research R5)."""
    rates = t.user_attrs.get("learning_rate_resolved", [])
    overrides = {k: v for k, v in config.CATBOOST.items() if k in DEFAULT_SETTINGS}
    return {
        **DEFAULT_SETTINGS,
        **overrides,
        "learning_rate": float(np.mean(rates)) if rates else None,
    }


def _column_type(dim: config.SearchDim) -> pl.DataType:
    if dim.kind == "int":
        return pl.Int64
    if dim.kind == "float":
        return pl.Float64
    if all(isinstance(c, int) and not isinstance(c, bool) for c in dim.choices):
        return pl.Int64
    if all(isinstance(c, float) for c in dim.choices):
        return pl.Float64
    return pl.String


def configurations_table(
    study: optuna.Study, definition: SearchDefinition | None = None
) -> pl.DataFrame:
    """One row per configuration (data-model "Configurations table")."""
    d = _d(definition)
    names = (*d.setting_names, *d.extra_columns)
    animals = sorted(a for pair in study.user_attrs.get("folds", []) for a in pair)
    ranked = {t.number: i + 1 for i, t in enumerate(top(study, len(study.trials)))}
    rows = []
    for t in study.get_trials():
        s = status(t)
        if s in ("waiting", "running"):
            continue
        used = settings_used(t, d)
        rows.append(
            {
                "configuration": t.number,
                "role": t.user_attrs.get("role", "search"),
                "status": s,
                "score": t.value if s == "complete" else None,
                "rank": ranked.get(t.number),
                **{f"auprc_{a}": t.user_attrs.get(f"auprc_{a}") for a in animals},
                **{name: used.get(name) for name in names},
                "seconds": _seconds(t),
                "fail_reason": t.user_attrs.get("fail_reason"),
            }
        )
    schema = {
        "configuration": pl.Int64,
        "role": pl.String,
        "status": pl.String,
        "score": pl.Float64,
        "rank": pl.Int64,
        **{f"auprc_{a}": pl.Float64 for a in animals},
        **{dim.name: _column_type(dim) for dim in d.space},
        **{name: pl.Int64 for name in d.extra_columns},
        "seconds": pl.Float64,
        "fail_reason": pl.String,
    }
    return pl.DataFrame(rows, schema=schema)
