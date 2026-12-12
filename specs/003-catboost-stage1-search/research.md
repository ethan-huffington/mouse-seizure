# Research: CatBoost stage-1 search

Decisions behind [plan.md](plan.md). Each has a decision, its rationale and the
alternatives considered. Measurements were taken on 2026-12-11 on the development laptop
(Apple M4, 10 cores, 16 GB).

## R1. Search library and storage

**Decision.**
- Optuna 5.1.0, added with `uv add optuna`. The constitution lists it as a project
  dependency; it is not installed yet.
- The study is persisted in SQLite at `artifacts/optuna/catboost-stage1.db`, study name
  `catboost-stage1`. `artifacts/` is gitignored, and the hygiene rule forbids committing
  Optuna SQLite files.
- Sampler: `TPESampler(seed=0)` (FR-011). Pruner: `MedianPruner` (R6).

**Measured.** Tested in a throwaway environment (`uv run --with optuna`). A study
persisted to SQLite reloads with its trials, user attributes and study attributes intact.
An enqueued trial with no searched parameters runs and completes. Median pruning stops a
below-median trial at the configured step.

**Alternatives.** A hand-written random search would be reproducible without a library,
but Principle VII prefers a library, and TPE needs fewer configurations than random
search for the same result.

## R2. Search folds: 4 fixed pairs

**Decision.** The search holds out fixed pairs of animals, taken in sorted order (owner's
decision on the fold scheme, spec FR-001):

| fold | held out | trains on |
|---|---|---|
| 1 | `train_M1`, `train_M2` | the other 6 |
| 2 | `train_M3`, `train_M4` | the other 6 |
| 3 | `train_M5`, `train_M6` | the other 6 |
| 4 | `train_M8`, `train_M9` | the other 6 |

- The pairs and their order are recorded with the search and never change within it.
- The fold order is also fixed. Pruning compares configurations at the same fold (R6),
  so every configuration must meet the folds in the same order.

**Rationale.** Sorted pairing is fixed before any result is seen, so it cannot be tuned
to the outcome. Per-animal seizure prevalence (feature 002) by pair:

| pair | prevalences | mean |
|---|---|---|
| M1, M2 | 0.052, 0.013 | 0.033 |
| M3, M4 | 0.064, 0.040 | 0.052 |
| M5, M6 | 0.032, 0.038 | 0.035 |
| M8, M9 | 0.038, 0.029 | 0.033 |

Fold 2 holds out the highest- and third-highest-prevalence animals, so its training set
is somewhat poorer in seizures. The score is a mean of per-animal AUPRCs, each compared
within its own animal, so prevalence differences between pairs do not bias the
comparison between configurations. Every configuration meets the same folds.

**Alternatives.** Pairs balanced by prevalence or event count would need choosing from
the data. A seeded random pairing is no better than sorted, and harder to read.

## R3. The objective

**Decision.**
- Per-animal AUPRC uses `sklearn.metrics.average_precision_score` on that animal's
  windows, concatenated across its recordings. This is exactly how feature 001's
  `animal_metrics` computes AUPRC, so the search's numbers and the final runs' numbers
  are the same quantity.
- A configuration's score is the mean of the 8 per-animal AUPRCs (FR-002).
- The value reported to the pruner after each fold is the running mean over the animals
  scored so far: 2, 4, 6, then 8.
- Each animal's AUPRC is stored on the configuration, so per-animal results are visible
  for every configuration, including pruned ones (FR-016).

**Alternatives.** Pooled AUPRC over all 8 animals' windows would let the animals with the
most seizures dominate. That breaks Principle I.

## R4. Search space

**Decision.**

| setting | range | scale | CatBoost default |
|---|---|---|---|
| `depth` | 4–10 | integer | 6 |
| `learning_rate` | 0.02–0.3 | log | chosen automatically from data size and number of trees |
| `iterations` (number of trees) | 200–1500 | integer, log | 1000 |
| `l2_leaf_reg` | 1–30 | log | 3 |
| `random_strength` | 0.1–10 | log | 1 |
| `subsample` | 0.5–1.0 | linear | 0.8 |
| `auto_class_weights` | none, `Balanced`, `SqrtBalanced` | categorical | none |

Every other setting stays fixed at `config.CATBOOST`: seed 0, all threads, no files
written.

**Finding: minimum leaf size has no effect.** `min_data_in_leaf` is accepted without
error, but with CatBoost's default symmetric trees it leaves predictions bit-identical
(tested: `min_data_in_leaf=500` against the default). It only applies to the `Depthwise`
and `Lossguide` tree types, which are much slower on CPU. Spec FR-006 was amended to
search `subsample` instead. Its effect was confirmed: `subsample=0.5` changes the
predictions under the default MVS bootstrap. `bagging_temperature` was rejected, because
it only applies to the Bayesian bootstrap, which is not the CPU default.

**Ranges.**
- `iterations` stops at 1500, and `learning_rate` is searched with it. The two trade off
  against each other. Capping the number of trees bounds the cost of one configuration at
  roughly 1.5 times the defaults for the same depth.
- `depth` 10 roughly doubles fit time compared with depth 6 (2^depth leaves, but
  histogram work scales closer to linearly with depth).

**Alternatives.** Adding `grow_policy` would make `min_data_in_leaf` meaningful, but
Depthwise and Lossguide trees cost several times more per fit. `border_count` (feature
quantisation) mostly trades speed for resolution; at 254 by default it is not a lever
worth a dimension.

## R5. The defaults configuration (FR-007)

**Decision.**
- Before the search starts, a configuration is enqueued that searches nothing, tagged
  `role = defaults`.
- It runs `config.CATBOOST` unchanged: feature 002's exact settings, including the
  automatic learning rate.
- The learning rate CatBoost actually chose is read back from the fitted model in each
  fold and stored on the configuration.
- It is evaluated on the same 4 folds as every other configuration, so the search summary
  can report "defaults vs best" on equal terms (SC-003).

**Rationale.** The automatic learning rate is not a point in the searched range, so it
cannot be enqueued as ordinary parameters. TPE handles a trial with no parameters: it
contributes its score to the median used for pruning and nothing to the parameter model.
This was confirmed in R1's test.

## R6. Pruning (FR-005)

**Decision.**
- `MedianPruner(n_startup_trials=5, n_warmup_steps=1)`. The pruner is asked only once,
  after fold 2 (step index 1), as the spec states. Folds 3 and 4 run to completion.
- The first 5 configurations, including the defaults, are never pruned. That puts 5
  complete histories behind the first median.
- A pruned configuration keeps the per-animal AUPRC of the folds it ran. Its score is
  not defined, so it is never a candidate for best.

**Alternatives.** Pruning after fold 3 as well would save more time, but the spec fixes
the point at 2 of 4 folds. Successive halving (Hyperband) needs many more configurations
than 40 to pay off.

## R7. Budget, chunks and resuming (FR-008, FR-009, FR-010)

**Decision.**
- **Loop.** The search script runs configurations one at a time. Before each one it
  checks three limits and stops if any is reached:
  - the configuration cap (40)
  - the total time cap (12 h)
  - the chunk limit (8 h since this invocation started)
  A configuration that starts before a limit runs to completion, so a cap is exceeded by
  at most one configuration's duration (spec edge case).
- **What counts toward the cap:** complete, pruned and failed configurations. An
  *interrupted* configuration does not count (spec US1 scenario 4).
- **What counts toward the time cap:** the wall time of every complete, pruned and failed
  configuration, plus the time an interrupted configuration ran before the interruption.
  The last is known from the per-fold progress stored on the configuration as each fold
  finishes.
- **Interrupted, defined.** Either the configuration is still `RUNNING` when the study is
  next opened (the process was killed or lost power), or it is `FAIL` with no recorded
  failure reason. Ctrl-C makes Optuna mark the running trial `FAIL` and re-raise, and a
  genuine failure always records a reason (R8). On resume, `RUNNING` configurations are
  marked `FAIL` with `interrupted = true`. This is safe because only one process ever
  runs the search.
- **Fingerprint.** When the study is created, a fingerprint is stored as a study
  attribute. Resuming recomputes it and refuses on any difference, naming what changed.
  It covers:
  - a content hash of `src/mouse_seizure/**/*.py` and `experiments/catboost_search.py`
  - `FEATURES_VERSION` and the prepared cache key
  - the search space, the folds, the pruning and budget settings
  - the screening and CatBoost fixed settings

  "Code version" in FR-010 is read as the content of the code that decides results, not
  the git commit. A commit that only touches docs or specs must not block resuming a
  12-hour search.
- **Seed.** `TPESampler(seed=0)` reproduces the sequence of configurations in an
  uninterrupted search. After a resume, a new sampler starts from the same seed but a
  different history, so later configurations can differ from an uninterrupted search.
  The spec accepts this (Assumptions). Every configuration's settings are recorded
  regardless.

**Alternatives.**
- Optuna's heartbeat (`RDBStorage(heartbeat_interval=...)` with `fail_stale_trials`)
  detects dead trials automatically. It is marked experimental in 5.1, and in testing it
  did not cover trials created outside `optimize`. Single-process ownership makes the
  plain rule above both sufficient and simpler.
- `study.optimize(timeout=...)` checks time only per call. It cannot enforce a total cap
  across chunks.

## R8. Failures

**Decision.**
- Any exception inside a configuration (other than pruning or an interruption) is caught.
  The exception type and message are stored as `fail_reason`, the configuration is marked
  `FAIL`, and the search continues. It counts toward the cap.
- If no configuration completes, the summary says so, no best is reported, and the
  final-runs command refuses to start.
- A missing per-animal AUPRC cannot occur on this data: every training animal has
  seizures. If it did, it would raise, and the configuration would fail rather than be
  scored on fewer animals (spec edge case).

## R9. Tracking layout (FR-016 to FR-018)

**Decision.**
- **Experiment.** One MLflow experiment, `catboost-stage1`, holds the search and the
  final runs. The `run_kind` tag tells them apart.
- **Search run** (`run_kind = search`).
  - It is created with the study, and its run ID is stored as a study attribute. Each
    chunk reopens it.
  - Params: the search space, the folds, the budget, pruning settings and the fingerprint.
  - At the end of every chunk it is updated with the summary:
    - metrics: configurations used, hours used, best score, defaults' score, completed,
      pruned and failed counts
    - artifacts: `configurations.parquet` and `search_space.json`
- **Configuration runs** (`run_kind = search_config`), nested under the search run.
  - One per configuration, logged when it ends.
  - Params: its settings (or `role = defaults` and the resolved learning rates).
  - Tags: status.
  - Metrics: each animal's AUPRC, the score (if complete), wall time.
  - Interrupted configurations are logged with status `interrupted` when the next chunk
    starts.
- **Final runs.** Each is feature 002's layout from `tracking.log_cv`, with tag `feature =
  003-catboost-stage1-search`. It also records `search_run_id`, `configuration` (the
  Optuna trial number) and `auprc_rank` (1–3), and its params include every CatBoost
  setting actually used. `load_traces(parent_id)` works unchanged.

**Rationale.** The constitution asks for one run per Optuna trial. Nesting them under one
search run keeps the MLflow UI readable, and puts the search's summary and its
configurations in one place.

## R10. Final runs (FR-012 to FR-015)

**Decision.**
- The final-runs command opens the study and checks that the budget is spent. It refuses
  if the search could still change the top 3, unless the study is marked finished with
  fewer than 40 configurations because the time cap was reached.
- It ranks completed configurations by score. Ties go to the lower configuration number.
- It runs full 8-fold LOAO for each of the top 3 with `catboost_model.make_fit_fold`
  (R11), through feature 002's loop, event formation, scoring and logging.
- It skips a configuration that already has a final run with the same fingerprint, so an
  interrupted final-runs command resumes without redoing finished runs.
- Each run's summary is printed beside feature 002's untuned run (`b2ed33ac`), labelled
  "selected maximum" (FR-014).

**Cost.** A default-settings 8-fold run took 24 min in feature 002. Tuned configurations
may be deeper or have more trees, so each final run is estimated at 25–60 min, and
75 min–3 h for all three.

## R11. Code changes to existing modules

**Decision.**
- **`loao`.** `Fold` gains two read-only properties: `held_out` (a tuple of animals) and
  `name`. For an ordinary fold they are `(evaluation_animal,)` and `evaluation_animal`.
  A new frozen `GroupFold(held_out, training_animals)` carries a pair, with `name` like
  `train_M1+train_M2`. `grouped_folds(animal_ids, size)` builds the sorted pairs. The
  8-fold `run` loop is unchanged.
- **`screening`.** `screen_fold` uses `fold.held_out` for its leakage check and `fold.name`
  in messages and in the `evaluation_animal` column. It accepts either kind of fold.
- **`catboost_model`.**
  - `fit(X, y, params=None)` overlays `params` on `config.CATBOOST`.
  - `make_fit_fold(params=None) -> FitFold` returns a fold callable with those settings.
  - `fit_fold = make_fit_fold()` keeps feature 002's behaviour.
  - The fold's resolved learning rate is added to `FoldFit.params`.
- **New module `search`.** It holds the search space, the per-configuration evaluation on
  grouped folds, the budget and resume logic, the fingerprint and the configurations
  table.
- Feature 002's regression check (`catboost_loao.py`) must still reproduce run
  `b2ed33ac` exactly.

**Alternatives.** Running the search through `loao.run` with grouped folds would also
form and score events, which the search does not need (Principle III). It would add
about 10 s per configuration, and the loop is built around one evaluation animal per
fold.

## R12. Runtime and memory

**Estimate.**
- Feature 002 measured about 3 min per fold for defaults on 7 animals (6 M rows × 29).
- With 6 training animals, a default configuration should take about 4 × 2.6 ≈ 10.5 min
  over the 4 folds.
- Across the search space, a configuration costs about 0.3 to 3 times that.
- With pruning, the 40-configuration search is estimated at 7–11 h, inside the 12 h cap.
  The 8 h chunk limit means it runs in 2 chunks.

**Memory.**
- All 40 feature tables held in memory: about 1 GB.
- One fold's training frame (6 animals): about 0.6 GB as float32, plus CatBoost's
  quantised copy.
- Frames are built per fold and released, not cached across configurations. 16 GB is
  ample for one fold at a time, but not for 4 cached frames plus CatBoost.
- Screening results depend only on the fold, not the settings, but they are recomputed
  per configuration rather than cached. In the real-data smoke test a whole fold with
  30-iteration trees (screening, fit, scoring) took about 13 s, so caching would save
  minutes in a search of hours, at the cost of state shared between configurations.

## R13. The explanatory page (FR-020)

**Decision.**
- `docs/search-strategy.html` and `docs/style.css` already exist, together with
  `experiments/make_search_schematic.py`, which generates the schematic figure.
- That script is renamed `experiments/make_search_figures.py`. When the study exists, it
  also generates a search-history figure: score per configuration in order, pruned and
  failed configurations marked, defaults and top 3 highlighted. It writes it between its
  own markers in the page.
- After the final runs, a results section is added to the page: defaults vs best score,
  the top-3 table, and the final runs' summaries with run IDs (Principle VIII).
  Numbers in the text are copied from the run records and cite them.

## R14. Outcomes

Measured on 2026-12-11/12. Search fingerprint `299acf8dc0ba…`, search run
`308279c56bb2402193c6cedc52b613a9`. All runs were logged from an uncommitted tree
(`git_dirty=true`); the fingerprint identifies the code by content.

**Search.**
- 3 chunks: the first was interrupted deliberately during configuration 1, about 0.8 h
  in, to test resuming. The second stopped at the 8 h chunk limit (8.33 h, 23
  configurations). The third stopped at the 12 h time cap (1.54 h, 4 configurations).
- 29 configurations: 25 complete, 3 pruned, 0 failed, 1 interrupted. 28 count toward the
  budget. Budget hours used: 12.11 (SC-001: within 12 h plus one configuration, 15.8 min).
- Minutes per complete configuration (fold time): median 23.5, range 5.2–54.4. Pruned:
  3.1–5.4. The R12 estimate of about 10.5 min for the defaults was low: configuration 0
  took 23.6 min.
- **The Mac slept.** `caffeinate -i` blocks only idle sleep. Overnight the machine entered
  "Maintenance Sleep" 8 times, 13–17 min each (`pmset -g log`). The budget counts wall
  time, so about 1.8 h of the 12 h was sleep: fold time totals 10.25 h. Folds also ran at
  7–9 min overnight against 3–4 min with the machine awake, consistent with reduced-power
  dark wake. The search probably lost 4–5 configurations. Given the plateau below, the
  effect on the selection is small. Long runs now use `caffeinate -s`.
- Defaults (configuration 0): 0.7487. Best: 0.7611. Gain: +0.0124 (SC-003).
- The top is a plateau: 9 configurations lie within 0.001 of the best, 13 within 0.002.

**Top 3** (all `SqrtBalanced`):

| rank | configuration | score | depth | learning rate | iterations | l2 | random strength | subsample |
|---|---|---|---|---|---|---|---|---|
| 1 | 26 | 0.76112 | 8 | 0.0519 | 1132 | 1.57 | 0.162 | 0.774 |
| 2 | 25 | 0.76102 | 8 | 0.0482 | 1148 | 1.71 | 0.208 | 0.848 |
| 3 | 27 | 0.76100 | 9 | 0.0423 | 1183 | 1.98 | 0.111 | 0.769 |

**Final runs** (8-fold LOAO, selected maxima, threshold 0.5; 102 min for all three, about
4 min per fold with the machine awake):

| run | parent run | AUPRC | event sensitivity | FA/h | event F1 |
|---|---|---|---|---|---|
| 002 defaults | `b2ed33ac18634e498775ec43d2f7f880` | 0.747 | 0.927 | 5.52 | 0.842 |
| rank 1 (26) | `5620feb8bdf040a9bf4deaf5ef61b02a` | 0.761 | 0.971 | 12.35 | 0.764 |
| rank 2 (25) | `13c71b626be541b8957c24ae188f0be3` | 0.760 | 0.971 | 12.41 | 0.763 |
| rank 3 (27) | `31821f0a76774303a8ec052ea1d23613` | 0.760 | 0.970 | 12.21 | 0.765 |

- AUPRC above prevalence in every fold of every run (SC-008). Rank 1 beats the defaults'
  AUPRC in all 8 animals (+0.004 to +0.031).
- At threshold 0.5, false alarms more than double and event F1 falls, in every animal. The
  class weights shift probabilities upward, so 0.5 is too low for these models. This is the
  caveat stage 2 was planned for (FR-015a): event-level comparisons with the defaults wait
  for stage 2's thresholds. Stage 2's threshold range must reach well above 0.5.
- Rerunning `catboost_finals.py` skipped all three runs.
- Refitting rank 1 without logging reproduced all 6,927,376 probabilities and every per-animal metric exactly (SC-005).
