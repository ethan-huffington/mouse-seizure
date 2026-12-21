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
caffeinate -s uv run python experiments/unet_loao.py --seed 0  # U-Net LOAO (about 55 min on the M4 GPU)
uv run python experiments/unet_compare.py                    # U-Net vs CatBoost, seed 1 vs seed 0
uv run python experiments/check_unet.py catboost             # also: leakage RUN, traces RUN, search, reproduce RUN ANIMAL
caffeinate -s uv run python experiments/unet_search.py       # U-Net stage-1 search, one chunk (≤ 6 h); rerun to resume
uv run python experiments/unet_finals.py --dry-run           # finals cost estimate against the 24 h U-Net budget
caffeinate -s uv run python experiments/unet_finals.py       # U-Net top 3: full LOAO each
caffeinate -s uv run python experiments/unet_stage2.py       # U-Net stage-2 search (about 2 h); --force, --rescore as for CatBoost
uv run python experiments/check_stage2.py catboost           # CatBoost stage 2 re-scores identically; also: nested SUMMARY_RUN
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

## U-Net baseline

A dense 1-D residual U-Net reads the 400 Hz signal and outputs one seizure probability per
sample (v1's recipe, written anew, untuned): widths 16/32/64/128, kernel 9, half Dice and
half cross-entropy, AdamW with a one-cycle schedule, 2,500 steps of 16 × 20 s segments per
fold, half of them drawn to contain a seizure. Same 8-fold LOAO, scoring and provisional
event formation as CatBoost.

- **Trace.** Per-sample probabilities are averaged into 0.1 s bins, one per event-grid bin.
  Event formation now takes the trace's row width (`trace_window_s`, logged on the run),
  so a 0.1 s bin is not spread over 2 s. CatBoost's logged events and metrics re-score
  identically (run `b2ed33ac`).
- **Cost.** About 5.6 min training per fold, 54 min per 8-fold run on the M4 GPU.
- **Reuse.** All 40 out-of-fold traces reload from the parent run ID for the U-Net's
  stage-2 search. No weights are stored.

**Result** (runs `ff8b2e5409c64218b0f61e025f4722ef` seed 0, `4346694f207c4de78f5061fd52e43893`
seed 1; comparison run `354680b41818498c9864e5b59652d411`; means over 8 animals, paired
signed-rank tests; with 8 animals p = 0.008 is the smallest possible).

| | event sens | FA/h | event F1 | sample F1 | κ | \|count error\| /h |
|---|---|---|---|---|---|---|
| U-Net, seed 0 | 0.983 | 15.3 | 0.743 | 0.747 | 0.737 | 15.6 |
| CatBoost untuned (002) | 0.927 | 5.5 | 0.842 | 0.718 | 0.709 | 4.8 |
| CatBoost configuration 26 | 0.971 | 12.4 | 0.764 | 0.749 | 0.739 | 12.0 |

At the provisional setting the U-Net finds more seizures than untuned CatBoost (p = 0.008)
but makes about three times the false alarms and over-counts seizures by 15.6 per hour, so
its event F1 is lower (−0.099, p = 0.008). Sample F1 and κ are inside the noise. Against
configuration 26 every metric is inside the noise. The U-Net's 0.1 s trace gets no
smoothing at this setting, while CatBoost's 2 s windows smooth theirs, so these numbers
favour CatBoost; the fair comparison is after the U-Net's own stage-2 search. Seed 1
differs from seed 0 by at most 0.007 in mean F1 and κ (every metric p ≥ 0.25). Every
fold's AUPRC on bins beats prevalence (0.58–0.93; not comparable with CatBoost's AUPRC on
windows). v1's recipe was itself chosen on these animals, so "untuned" is mildly
optimistic.

## U-Net stage-1 search

The U-Net's training settings are tuned against AUPRC on 0.1 s bins, the same way as
CatBoost's stage 1: the same 4 fixed animal pairs, the same score, seeded TPE, median
pruning after 2 folds, and resume with a fingerprint check.

- **Space.** Widths (8–64, 16–128, 24–192, or a 5-level 16–256), kernel 5–15, 1,000–4,000
  steps, peak learning rate 5e-4–5e-3, cross-entropy share of the loss 0.2–1.0, seizure-draw
  share 0.25–0.75, and segments of 10, 20 or 40 s. The batch always holds 320 s of signal.
  Configuration 0 is the untuned recipe.
- **Budget.** 40 configurations or 14 h, in chunks of at most 6 h, so that feature 005,
  the search and the finals fit in the constitution's 24 h for the U-Net. Before the
  finals start, their cost is estimated from the search times, and they refuse to start
  if the total would pass 24 h.
- **Prediction.** Pieces of 16,384 samples with 2,048 samples of overlap on each side,
  more than any searched network's receptive field (checked in tests). Piece boundaries
  therefore do not change the trace.

**Search** (run `7dd6cf7a47ad44b094524703a4a2c180`). 28 configurations in 14.9 h: 18
complete, 10 pruned, none failed. The best score is 0.870 (configuration 27), against
0.774 for the untuned recipe.
- **What scored best.** The two top configurations are near-identical: the 5-level network
  with kernel 15, 10 s segments, a seizure share of about a third, about 1e-3 learning
  rate and 2,700–3,600 steps. Its receptive field is about 3.4 s each side, against 1 s
  for the untuned recipe. Every other configuration scored 0.831 or less.
- **Wasted budget.** Configurations 7–9 repeat 1–3 exactly, because a resumed chunk
  restarts the seeded sampler's random start-up draws. That cost about 1.6 h of the
  budget. Details are in research R8 of `specs/006-unet-stage1-search/research.md`.

**Finals** (full 8-fold LOAO, provisional event formation, selected maxima, means over 8
animals).

| | event sens | FA/h | event F1 | sample F1 | κ | \|count error\| /h | AUPRC (bins) |
|---|---|---|---|---|---|---|---|
| untuned U-Net (005, seed 0) | 0.983 | 15.3 | 0.743 | 0.747 | 0.737 | 15.6 | 0.780 |
| configuration 27, `eb9be498…` | 0.968 | 8.5 | 0.818 | 0.786 | 0.778 | 8.4 | 0.877 |
| configuration 6, `21141b73…` | 0.969 | 7.7 | 0.830 | 0.784 | 0.776 | 7.4 | 0.879 |
| configuration 18, `8dd383f8…` | 0.982 | 12.8 | 0.777 | 0.758 | 0.748 | 12.5 | 0.835 |

Paired signed-rank tests below are over the 8 animals; they were computed for this
summary and not logged.
- **Against the untuned U-Net.** The search gains hold in full LOAO. For configuration 27,
  AUPRC rises by 0.097 and event F1 by 0.075, and false alarms fall by 6.8 per hour (all
  p = 0.008). Event sensitivity falls by 0.016 (p = 0.047).
- **Configurations 27 and 6.** They are indistinguishable (every metric p ≥ 0.05).
- **Against untuned CatBoost (002).** Configuration 27 has higher event sensitivity
  (+0.041), sample F1 (+0.068) and κ (+0.069), all p = 0.008, but makes 3.0 more false
  alarms per hour (p = 0.016). Its event F1 is inside the noise (−0.024, p = 0.31).
- **Against CatBoost configuration 26.** Configuration 27 leads on event F1 (+0.054) and
  makes 3.8 fewer false alarms per hour (both p = 0.016).
- **Caveats.** These comparisons all use the provisional setting, which favours CatBoost's
  smoother 2 s trace. The deciding comparison comes after each model's own stage 2.
- **Every fold beats prevalence.** AUPRC on bins ranges from 0.66 to 0.96 across the three
  finals.
- **Checks pass.** No configuration or final trained on its held-out animals, all 40
  traces of each final reload from its run ID, and a retrained fold reproduces its trace.
- **Compute.** The U-Net total is now 22.9 of its 24 h.

## U-Net stage-2 search

The U-Net gets CatBoost's stage 2 unchanged: the same 12,720 settings, the same 2 s bridge
cap, the same nested selection and the same kind of rule. Events are formed from each
trace at its own row width, read from the run (0.1 s for the U-Net, 2 s for CatBoost), and
CatBoost's stage 2 re-scores identically after that change. Results are in the MLflow
experiment `unet-stage2` and in [docs/search-strategy.html](docs/search-strategy.html).

- **Candidates.** Configurations 27, 6 and 18 (feature 006's finals) and feature 005's
  untuned U-Net (seed 0).
- **Choice.** Configuration 27 (rank 1 by AUPRC) goes forward unless another candidate has
  a higher mean nested event F1 with a paired signed-rank p < 0.05 (rule fixed before the
  results).

**Result** (summary run `202624107f12418692eec3a87967f4a1`; 123 min; selected maxima,
means over 8 animals).

| candidate | provisional sens · FA/h · F1 | nested sens · FA/h · F1 | nested \|count error\| /h | frozen onset/cont · smooth · gap · min | p vs c27 |
|---|---|---|---|---|---|
| **c27 (chosen)**, `9ad7620c…` | 0.968 · 8.5 · 0.818 | **0.884 · 3.4 · 0.856** | 4.6 | 0.60/0.30 · 4 s · 1 s · 4 s | – |
| c6, `b1f36341…` | 0.969 · 7.7 · 0.830 | 0.888 · 3.5 · 0.858 | 4.5 | 0.50/0.30 · 4 s · 0.5 s · 4 s | 0.95 |
| c18, `0be382b1…` | 0.982 · 12.8 · 0.777 | 0.907 · 3.5 · 0.869 | 3.7 | 0.85/0.55 · 1 s · 2 s · 3 s | 0.38 |
| untuned, `b42d9f74…` | 0.983 · 15.3 · 0.743 | 0.885 · 3.4 · 0.858 | 4.3 | 0.85/0.55 · 4 s · 2 s · 2 s | 0.64 |

- **Configuration 27 goes forward.** No candidate qualified. Configuration 18 has the
  highest mean (p = 0.38); the top-3 order differs from the AUPRC order, within the noise.
- **Post-processing.** For configuration 27, tuned post-processing cuts false alarms from
  8.5 to 3.4 per hour and sensitivity from 0.97 to 0.88 (both p = 0.008); its event F1
  gain, +0.038, is inside the noise (p = 0.20). For the untuned U-Net the gain is +0.116
  (p = 0.039).
- **Model effect.** Under tuned post-processing, configuration 27 and the untuned U-Net
  are equal (event F1 −0.003, p = 0.64; false alarms −0.07 per hour, p = 1.0). The search's
  +0.075 at threshold 0.5 was closed by the threshold, as for CatBoost.
- **Edges.** Every fold is bound by the bridge cap. The continuation threshold is at its
  largest drop in 23 of 32 folds, and the minimum duration at 0.5 s in 4.
- **Checks pass.** Each score table reproduces its source run at the provisional setting,
  and no fold's choice depends on its evaluation animal (32 folds).

**U-Net against CatBoost** (reporting only: both frozen pipelines go to the test split).
The chosen pipelines, configuration 27 and CatBoost configuration 26, scored nested and
paired over the 8 animals. AUPRC is left out, because the two models compute it on
different rows.

| | event sens | FA/h | event F1 | event precision | \|count error\| /h | sample F1 | κ |
|---|---|---|---|---|---|---|---|
| U-Net c27 | 0.884 | 3.4 | 0.856 | 0.854 | 4.6 | 0.785 | 0.776 |
| CatBoost c26 | 0.901 | 3.7 | 0.858 | 0.838 | 5.0 | 0.773 | 0.764 |
| p | 0.95 | 0.74 | 0.95 | 0.64 | 0.46 | 0.46 | 0.46 |

Every difference is inside the noise. The U-Net's lead at threshold 0.5 (+0.054 event F1)
came from the threshold.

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
