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
caffeinate -s uv run python experiments/catboost_finals.py --configuration 21  # one named configuration
caffeinate -s uv run python experiments/catboost_stage2.py   # stage-2 search; --force recomputes, --rescore rebuilds score tables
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
  traces. Configuration 21, the best one without class weights, got one too
  (`--configuration 21`), so stage 2 can compare class weighting. Stage 2 chooses among
  them on event-level results.

**Caveat.** The settings were chosen on the same 8 animals that LOAO then scores, so each
final run is a *selected maximum*: optimistic by construction, and labelled as such. Only
the test split gives an unselected number.

## Stage-2 search

Stage 2 fits nothing: it searches how each candidate's saved out-of-fold traces become
events (constitution Principle III). Details and results are in
[docs/search-strategy.html](docs/search-strategy.html); which metric decides what at each
phase is in [docs/metrics.html](docs/metrics.html).

- **Candidates.** Configurations 26, 25 and 27 (the top 3 by AUPRC), configuration 21 (the
  best unweighted one) and feature 002's untuned model.
- **Grid.** 12,720 post-processing settings, fixed in advance: onset threshold 0.10–0.99,
  a continuation threshold up to 0.3 lower (hysteresis), median smoothing of 0–4 s, merge
  gap 0.5–6 s and minimum duration 0.5–6 s. Widened once, after the first run's choices
  sat at the edges of a 2,820-setting grid.
- **Bridge cap.** Every setting is scored, but a fold may only choose one that bridges
  gaps of at most 2 s (the larger of the merge gap and half the smoothing width). The
  scorer credits one detection spanning several annotated seizures with all of them, so
  event F1 otherwise rewards merging seizures together.
- **Nested selection.** Every setting is scored once per animal. Each fold chooses the
  allowed setting with the best mean event F1 over its 7 training animals and scores the
  evaluation animal with it, so the event-level numbers are honest. The choice over all 8
  animals is the frozen setting carried to the test split.
- **Choice.** Configuration 26 goes forward unless another candidate has a higher mean
  nested event F1 with a paired signed-rank p < 0.05 (rule fixed before the results).

**Result** (summary run `57893aad8b034010b75610bd9bc8b35b`; selected maxima, means over 8
animals). No candidate beat configuration 26 (closest p = 0.55), so **configuration 26 goes
forward**, with onset 0.50, continuation 0.20, 4 s smoothing, 2 s merge gap and 4 s minimum
duration: event sensitivity 0.901, 3.7 false alarms per hour, event F1 0.858. Tuned
post-processing raised its event F1 from 0.764 (p = 0.008) and cut its false alarms from
12.4 per hour. Under tuned post-processing all five candidates land at event F1
0.858–0.860: the model effect is nil (−0.001, p = 0.74), and stage-1 tuning improved AUPRC
but not events. Each animal's seizure count is still off by about 5 per hour (of 23.5) for
every candidate. The continuation threshold sits at the edge of its range in most folds.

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
