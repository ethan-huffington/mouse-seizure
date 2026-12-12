# Automated spike-wave discharge detection in mouse EEG — v2

Detecting absence seizures (spike-wave discharges) in continuous single-channel mouse EEG,
comparing a feature pipeline (CatBoost) with a dense 1-D U-Net through one evaluation
harness.

**Status:** v2 rebuild in progress. The completed v1, with its results and write-up, is at
git tag [`v1-complete`](../../tree/v1-complete).

v2 re-evaluates the official test split, which v1 had already used once.

Project rules: [.specify/memory/constitution.md](.specify/memory/constitution.md).
Feature specs: `specs/`.

## Running

```bash
uv run pytest
caffeinate -s uv run python experiments/prepare_data.py   # prepare and cache all recordings
caffeinate -s uv run python experiments/skeleton_loao.py  # 8-fold LOAO, logged to MLflow
caffeinate -s uv run python experiments/compute_features.py  # build or reuse feature tables
caffeinate -s uv run python experiments/catboost_loao.py     # screening + CatBoost LOAO
caffeinate -s uv run python experiments/catboost_search.py   # stage-1 search; rerun to resume
caffeinate -s uv run python experiments/catboost_finals.py   # top 3: full LOAO each
uv run python experiments/make_search_figures.py             # figures in docs/search-strategy.html
uv run mlflow ui --backend-store-uri sqlite:///artifacts/mlflow/mlflow.db
```

Terms are defined in [docs/glossary.md](docs/glossary.md).

## Feature model

Each 2 s window gets 29 candidate features in five families: morphology (10), rhythmicity
(5), spectral (8), wavelet (4) and complexity (2). The definitions are in
`src/mouse_seizure/features.py`. Inside each LOAO fold, the training animals alone decide
which candidates are used:

- In each training animal, a matched sample pairs every event's middle window with a
  non-seizure window 10–60 s away.
- tsfresh's relevance test is run on that sample (Mann–Whitney U, Benjamini–Yekutieli FDR
  at 0.05).
- A candidate is kept if it passes in at least 4 of the 7 training animals.
- Three random-walk drift probes run as controls. None should pass.

CatBoost is then trained with library defaults, unweighted, with a fixed seed, on the kept
features.

**Caveat.** The candidate list was chosen with the help of v1's ablations, which used these
same 8 training animals. The LOAO numbers are therefore mildly optimistic. The test split
is unaffected.

## Stage-1 search

CatBoost's settings are tuned against AUPRC before any post-processing is tuned
(constitution Principle III). The reasons, and the risk of splitting the two, are
explained in [docs/search-strategy.html](docs/search-strategy.html).

- **Folds.** 4 grouped folds, each holding out a fixed pair of training animals and
  training on the other 6. Screening runs inside each fold, as in LOAO.
- **Score.** The mean of the 8 per-animal AUPRCs, each animal scored once, in the fold that
  held it out.
- **Budget.** 40 configurations or 12 h, in chunks of at most 8 h. Configuration 0 is
  CatBoost's defaults. Optuna's TPE sampler (seeded) proposes the rest, and poor ones are
  pruned after 2 folds. The search resumes where it stopped, and refuses to resume if the
  code or settings changed.
- **Final runs.** The top 3 configurations each get a full 8-fold LOAO run, logged with
  traces. Stage 2 chooses among them on event-level results.

**Caveat.** The settings were chosen on the same 8 animals that LOAO then scores, so each
final run is a *selected maximum*: optimistic by construction, and labelled as such. Only
the test split gives an unselected number.

## Scoring

Events are scored with [`timescoring`](https://github.com/esl-epfl/timescoring), the SzCORE
reference implementation. Its defaults are set for human clinical seizures. Applied to
rodent SWDs lasting a few seconds, they inflate every number without raising an error.
Every parameter is therefore overridden in one frozen object, `config.SCORING`. No
function accepts scoring parameters, and a test asserts the values.

| parameter | rodent scale (used) | timescoring default |
|---|---|---|
| `toleranceStart` | 0.5 s | 30 s |
| `toleranceEnd` | 0.5 s | 60 s |
| `minOverlap` | 0 | 0 |
| `maxEventDuration` | 60 s | 300 s |
| `minDurationBetweenEvents` | 0.5 s | 90 s |
