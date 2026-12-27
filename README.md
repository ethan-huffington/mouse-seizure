# Automated seizure detection in mouse EEG

This project builds and evaluates detectors for absence seizures in continuous mouse EEG.
In the EEG these seizures appear as **spike-wave discharges (SWDs)**: rhythmic bursts a few
seconds long that recur dozens of times an hour. Labs studying epilepsy usually count them
by hand, which is slow and depends on who does the counting.

The project compares two approaches through one evaluation harness:
- a gradient-boosted model (CatBoost) on hand-built signal features;
- a 1-D U-Net that reads the raw signal.

The question was which one counts seizures reliably in **mice it has never seen**. All
tuning was done on 8 training animals. The two final pipelines were then frozen,
pre-registered and evaluated once on 10 held-out test animals.

## Headline findings

- **The U-Net generalises; the feature model does not.** On the 10 test animals the U-Net
  found 95.8 % of seizures at 4.4 false alarms per hour. CatBoost found 90.6 % at 23.9 false
  alarms per hour. The test animals average about 31 seizures per hour. In development the
  two had been statistically tied.
- **Post-processing mattered more than model tuning.** How the model's probability trace
  becomes discrete events (smoothing, thresholds, merging) moved event-level accuracy more
  than hyperparameter search did. On the test animals, the tuned models were no better
  than the untuned ones at event level.
- **CatBoost's false alarms rose more than sixfold on unseen animals**, while its sensitivity held.
  Nine of the 10 test animals had more false alarms than the worst training animal. The
  runs do not establish the cause, so none is claimed.

![Per test animal: event sensitivity and false alarms per hour for CatBoost against the U-Net](docs/figures/test-per-animal.svg)

*Each line is one test animal, from its CatBoost value to its U-Net value. Bars are means.
A paired signed-rank test across the 10 animals gives p = 0.016 for sensitivity and
p = 0.002 for false alarms per hour.*

## The data

Each recording is one continuous session of single-channel EEG from one mouse. One
annotator marked where each discharge starts and ends.

| | animals | recordings | signal | annotated events |
|---|---|---|---|---|
| Training split | 8 | 40 | 962 h | 22,570 |
| Test split | 10 | 10 | 61.5 h | 1,882 |

Windows cut from one recording are strongly correlated, so **the animal is the unit of
independence**. Data are only ever split by animal, and every mean and standard deviation
is taken over animals. The data are not included in this repository.

## How it works

**1. Signal.** Every recording is resampled to 400 Hz, band-pass filtered at 1–100 Hz and
z-scored.

**2. Two ways to a probability trace.** Each model turns a recording into a seizure
probability over time.

- **CatBoost** scores 2 s windows, one every 0.5 s. Each window gets 29 candidate features
  covering waveform shape, rhythm, spectrum, wavelets and complexity. Inside each
  cross-validation fold, a statistical screen on the training animals alone decides which
  features are kept.
- **The U-Net**, a 1-D residual encoder–decoder, reads the raw signal and outputs a
  probability for every sample. Those probabilities are averaged into 0.1 s bins.

**3. From trace to events.** A trace is not a seizure count. Four steps turn it into
events:
- a median filter smooths the trace;
- hysteresis thresholds start an event at a high threshold and end it at a lower one;
- events separated by short gaps are merged;
- events that are too short are dropped.

The parameters of these steps (the *post-processing setting*) turned out to decide
event-level performance.

**4. Scoring at rodent scale.** Events are scored with
[`timescoring`](https://github.com/esl-epfl/timescoring), the SzCORE reference
implementation. Its defaults are built for human seizures lasting minutes. Applied to
seizures of a few seconds, they would credit almost any detection and inflate every
number. Every scoring parameter is therefore overridden in one frozen configuration (for
example, 0.5 s onset tolerance instead of 30 s), and a test pins the values.

**5. Tuning without peeking.** All choices were made on the 8 training animals, using
leave-one-animal-out (LOAO) cross-validation. Tuning ran in two stages:
- **Stage 1** tuned each model's own settings with Optuna (TPE sampler), scored by
  precision–recall AUC on held-out animals.
- **Stage 2** searched 12,720 post-processing settings with *nested* selection. Each fold
  picks its setting using only its training animals, so the held-out animal's score stays
  honest.

The search could exploit a quirk of the scorer, which credits one long detection with
every seizure it spans. To block that, chosen settings may not bridge gaps longer than 2 s.

**6. One look at the test split.** Before the test run, every frozen choice (models,
settings, seeds and the comparisons to report) was written to a hashed pre-registration
file and committed ([`716dc2b`](../../blob/716dc2b/specs/008-test-split-evaluation/preregistration.json)).
The evaluation script enforces this:
- it refuses to run if the live code's choices differ from the file;
- it refuses to run a second time.

A rehearsal ran the same refit, predict and score path on one training fold. It
reproduced the logged cross-validation output bit for bit.

## Results

Test numbers are means ± SD over the 10 test animals. Development numbers are nested LOAO
means over the 8 training animals. Because the pipelines were chosen on those same
animals, the development numbers are optimistic by construction.

| pipeline | split | event sensitivity | false alarms / h | event F1 |
|---|---|---|---|---|
| **U-Net** (tuned) | test | **0.958 ± 0.025** | **4.4 ± 1.5** | **0.909 ± 0.035** |
| | development | 0.884 | 3.4 | 0.856 |
| **CatBoost** (tuned) | test | 0.906 ± 0.085 | 23.9 ± 10.1 | 0.680 ± 0.145 |
| | development | 0.901 | 3.7 | 0.858 |
| U-Net, untuned | test | 0.974 ± 0.023 | 4.0 ± 1.3 | 0.925 ± 0.025 |
| CatBoost, untuned | test | 0.896 ± 0.072 | 19.8 ± 9.6 | 0.709 ± 0.133 |

- **U-Net against CatBoost.** On the test animals the U-Net leads on every reported metric
  (paired signed-rank tests across the 10 animals, all p ≤ 0.016). In development the two
  were tied (event F1 0.856 against 0.858, p = 0.95).
- **Tuning.** In development, tuned and untuned models reached the same event F1 once each
  had its own post-processing (differences −0.001 and −0.003, both p > 0.6). On the test
  animals the untuned models were slightly better.
- **Post-processing.** Replacing the default setting with the tuned one cut false alarms
  on the test animals:
  - for the U-Net, from 12.0 to 4.4 per hour;
  - for CatBoost, from 69.5 to 23.9 per hour.

  Both cost a little sensitivity (all p ≤ 0.004).
- **Seed spread.** Refitting with seeds 0–2 moves the U-Net's event F1 within 0.898–0.929.

## Limitations

- **The test split had been used before.** This is a from-scratch second version of the
  project; the first is at tag [`v1-complete`](../../tree/v1-complete). v1 had already
  evaluated the same test split once. The pre-registration guards against choices made
  after seeing the test results, but this is not a first look at those animals.
- **One annotator.** Every label comes from one person, so agreement metrics such as
  Cohen's κ measure agreement with that annotator, not with ground truth.
- **Cropped test annotations.** Eight of the ten test files stop after 100 seizures. Seizure
  burden (total seizure time) is therefore reported only in development.
- **Benchmark comparison is loose.** A published model on this split reports sample-level
  F1 0.90 (AugUNet1D, arXiv:2601.00459). This project's tuned U-Net reaches 0.745, and its
  untuned U-Net 0.867. The scoring may differ from the paper's, so the numbers are not
  directly comparable.

## Engineering

- **Traceable numbers.** Every number above comes from a run logged to a local MLflow
  store, which is not in the repository. A generator script writes the figure from those
  runs and rewrites it identically on a rerun.
- **Guardrails as code.** Searches refuse to resume if their code or settings changed. The
  scoring parameters cannot be overridden by any function. Tests check that no fold ever
  trains on its held-out animal.
- **Tests.** 347 tests (pytest) cover signal processing, event formation, scoring, the
  search machinery and the evaluation safeguards.
- **Compute.** The U-Net took about 24 GPU-hours in total, on an Apple M4.

```
src/mouse_seizure/   library: preprocessing, features, models, events, scoring, searches, tracking
experiments/         one script per step of the study (data preparation to final evaluation)
tests/               pytest suite
docs/                glossary and the README figure
```

## Reproducing

The project uses [uv](https://docs.astral.sh/uv/) and Python 3.13. Put the raw `.mat`
recordings in `data/raw/`, then run the steps in order. Long runs are wrapped in
`caffeinate` to keep the Mac awake.

```bash
uv run pytest

# data and features
caffeinate -s uv run python experiments/prepare_data.py       # prepare and cache every recording
caffeinate -s uv run python experiments/compute_features.py   # CatBoost feature tables

# CatBoost: baseline, stage-1 search, finals, stage-2 search
caffeinate -s uv run python experiments/catboost_loao.py
caffeinate -s uv run python experiments/catboost_search.py    # resumable; rerun to continue
caffeinate -s uv run python experiments/catboost_finals.py
caffeinate -s uv run python experiments/catboost_stage2.py

# U-Net: baseline, stage-1 search, finals, stage-2 search
caffeinate -s uv run python experiments/unet_loao.py --seed 0
caffeinate -s uv run python experiments/unet_search.py        # resumable; rerun to continue
caffeinate -s uv run python experiments/unet_finals.py
caffeinate -s uv run python experiments/unet_stage2.py

# test split: pre-register, rehearse, run once
uv run python experiments/final_evaluation.py preregister
caffeinate -s uv run python experiments/final_evaluation.py rehearse
caffeinate -s uv run python experiments/final_evaluation.py run
uv run python experiments/final_evaluation.py show

uv run python experiments/make_writeup.py                     # regenerate the README figure
uv run mlflow ui --backend-store-uri sqlite:///artifacts/mlflow/mlflow.db
```

## Glossary

- **Spike-wave discharge (SWD)**: the EEG signature of an absence seizure, a rhythmic
  spike-and-wave burst lasting a few seconds.
- **Event sensitivity**: the share of annotated seizures that the detector finds.
- **False alarms per hour**: detected events that match no annotated seizure, per hour of
  recording.
- **Event F1**: the harmonic mean of event sensitivity and event precision.
- **LOAO**: leave-one-animal-out cross-validation. Each fold trains on 7 training animals
  and scores the 8th.
- **Post-processing setting**: the smoothing, thresholds, merge gap and minimum duration
  that turn a probability trace into events.

More terms are defined in [docs/glossary.md](docs/glossary.md).
