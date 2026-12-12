# Contract: library interfaces (new and changed)

The signatures here are indicative. The names and the role of each argument are binding.

## config (additions)

- `OPTUNA_DIR`: `artifacts/optuna`.
- `STAGE1`: a frozen dataclass:

  | field | value |
  |---|---|
  | `study_name` | `"catboost-stage1"` |
  | `experiment` | `"catboost-stage1"` |
  | `group_size` | 2 |
  | `max_configurations` | 40 |
  | `max_hours` | 12.0 |
  | `chunk_hours` | 8.0 |
  | `prune_n_startup` | 5 |
  | `prune_at_fold` | 2 |
  | `sampler_seed` | 0 |
  | `n_final` | 3 |

- `STAGE1_SPACE`: the search space from [research.md](../research.md) R4. Each entry has a
  name, kind (`int`, `float` or `categorical`), bounds or choices, and whether it is
  log-scaled.

## loao (changed)

- `Fold` gains read-only properties `held_out -> tuple[str, ...]` (`(evaluation_animal,)`)
  and `name -> str` (`evaluation_animal`). Nothing else changes.
- New `GroupFold(held_out: tuple[str, ...], training_animals: tuple[str, ...])`, frozen,
  with `name = "+".join(held_out)`.
- `grouped_folds(animal_ids: list[str], size: int) -> list[GroupFold]`: sorted animals,
  cut into consecutive groups of `size`. It rejects test-split animals and an animal
  count not divisible by `size`.

## screening (changed)

- `screen_fold(fold: Fold | GroupFold, training_tables) -> Screening`. The leakage check
  uses `fold.held_out`. Messages and the `evaluation_animal` column use `fold.name`.
  Results for an ordinary `Fold` are unchanged.

## catboost_model (changed)

- `fit(X, y, params: dict | None = None) -> CatBoostClassifier`: overlays `params` on
  `config.CATBOOST`.
- `make_fit_fold(params: dict | None = None) -> FitFold`: like feature 002's `fit_fold`,
  with those settings. `FoldFit.params` also carries `learning_rate` as used.
- `fit_fold = make_fit_fold()`: feature 002's behaviour, unchanged.

## search (new)

- `space_dict() -> dict`: the search space as recorded with the study.
- `suggest(trial) -> dict`: samples one configuration's settings from `STAGE1_SPACE`.
- `fingerprint(manifest: dict) -> tuple[str, dict]`: the hash and its items (research
  R7).
- `open_search(manifest: dict, folds: list[GroupFold], *, create: bool = True) ->
  optuna.Study`: creates or loads the study. On load it verifies the fingerprint and
  raises `ValueError` naming the mismatched items. It marks stale `RUNNING`
  configurations as interrupted and re-enqueues the defaults configuration if it never
  finished. On creation it records the study attributes (data-model Search) and enqueues
  the defaults configuration. With `create=False` it only loads and verifies: nothing is
  marked or enqueued, and a missing study is an error. The final-runs command uses this.
- `evaluate(params: dict | None, folds: list[GroupFold], tables_by_animal,
  report: Callable[[int, dict, float, float], bool]) -> dict[str, float]`:
  - Fits and scores one configuration over the grouped folds. `params=None` means the
    defaults. Each fold screens its own training animals; screenings are not cached
    (research R12).
  - Returns per-animal AUPRC. A non-finite AUPRC raises `ValueError`.
  - After each fold it calls `report(fold_index, auprc_so_far, fold_seconds,
    learning_rate)`. If that returns true, it stops and raises `optuna.TrialPruned`.
- `budget(study) -> Budget`: configurations used, hours used, interrupted count, and
  whether another configuration may start (cap, time cap). Pure, computed from the
  study.
- `run_chunk(study, evaluate_fn, *, on_end: Callable[[FrozenTrial], None] | None = None,
  clock=time.monotonic, limit: int | None = None) -> ChunkResult`:
  - The search loop. Before each configuration it checks `budget(study)` and the chunk
    limit (`STAGE1.chunk_hours` since the call began, measured with `clock`).
  - It runs one configuration through `study.optimize(..., n_trials=1)`, catching
    `Exception` as a recorded failure (research R8). It calls `on_end` with each finished
    configuration, which is the hook used for MLflow logging.
  - It returns why it stopped: `cap`, `time_cap` or `chunk_limit`.
  - `evaluate_fn(params, report)` is injected, so tests can drive the loop without
    fitting models. `limit` caps the configurations run in this call (tests).
- `status(trial) -> str`: `complete`, `pruned`, `failed` (a recorded exception),
  `interrupted` (stopped mid-configuration), `running` or `waiting`.
- `settings_used(trial) -> dict`: the searched settings a configuration ran with. For
  the defaults configuration, the CatBoost defaults plus the mean resolved learning rate.
- `configurations_table(study) -> pl.DataFrame`: data-model Configurations table.
- `top(study, n: int) -> list[FrozenTrial]`: the best `n` complete configurations (ties to
  the lower number).
- `params_of(trial) -> dict | None`: the CatBoost settings for a configuration, `None`
  for the defaults.
- `finals_ready(study) -> tuple[bool, str]`: true only when no further configuration may
  start and at least one completed. Otherwise false, with the reason (research R10).

## catboost_report (new)

Shared by `experiments/catboost_loao.py` and `experiments/catboost_finals.py`, moved out
of the former so both log the same settings and extras.

- `selection_stability(result) -> pl.DataFrame`
- `run_settings(manifest, result, params: dict | None = None) -> dict`: feature 002's
  settings when `params` is `None`; otherwise adds `catboost.<setting>` for each tuned
  setting.
- `print_folds(result) -> None`
- `log_extras(result, stability) -> tuple[dict, dict]`: artifacts and metrics.

## tracking (additions)

- `create_search_run(params: dict, *, study_name: str) -> str`: the parent search run
  (tags `run_kind=search`, `study_name`).
- `log_configuration(trial, parent_run_id: str) -> None`: one nested run per
  configuration (data-model; research R9).
- `log_search_summary(study, run_id: str) -> None`: updates the search run's metrics and
  artifacts.
- `log_cv` is unchanged. The final-runs command passes the extra tags and params through
  `settings` and a new optional `tags` argument.
