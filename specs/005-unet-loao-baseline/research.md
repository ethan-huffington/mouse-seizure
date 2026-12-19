# Research: U-Net LOAO baseline

Decisions for [plan.md](plan.md). Measurements were taken on the development laptop
(Apple M4, 16 GB) on 2026-12-19.

## R1. How a per-sample trace enters event formation (FR-007)

**Decision.** The U-Net's trace is a table in the existing trace layout (`recording_id`,
`animal_id`, `start_s`, `probability`, `label`), with one row per 0.1 s bin instead of one
per 2 s window. `events.trace_on_grid` and `events.form_events` gain a `window_s`
argument, the width each row covers, defaulting to `config.WINDOW_S` (2 s). With
`window_s = 0.1`, each row covers exactly one grid bin, so `trace_on_grid` is the identity
on the U-Net's bins, and everything after it (smoothing, hysteresis, merge gap, minimum
duration) is unchanged. `loao.run` passes its own `window_s` (default 2 s) to
`form_events`. The width is logged on the parent run as `trace_window_s` (FR-014), so the
U-Net's stage-2 search can read it from the source run.

**Rationale.** It is the smallest change that keeps one event-formation path. With the
default unchanged, every CatBoost call is untouched, and the skeleton and 002 regression
runs must stay identical (SC-006).

**Alternatives.** (a) Turn the U-Net output into 2 s windows at 0.5 s step: it throws away
the per-sample resolution that is the point of the U-Net. (b) A separate event-formation
function for dense traces: two code paths for one rule, against Principle VII and the
"identical harness" requirement.

## R2. From samples to bins (FR-006)

**Decision.** A bin is 40 samples (0.1 s at 400 Hz). Its probability is the mean of its
samples' probabilities; its label is 1 where more than 20 of its samples are annotated
(strict majority, as `windows.window_labels`). A recording has `ceil(n_samples / 40)`
bins; the last, partial in 8 of the 40 recordings, averages the samples it has. Bin `k`
starts at `k × 0.1` s.

The event grid keeps its rule, `round(duration_s × 10)` bins. For a recording ending in
half a bin, that can be one bin fewer than the trace; `trace_on_grid` already clips rows
that start at or beyond the grid's end, as it does for CatBoost windows.

**Measured.** In every training recording, `n_samples = duration_s × 400` exactly.

## R3. Predicting a whole recording (edge case: seams)

**Decision.** Predict in pieces of 8,192 samples (20.48 s, divisible by 16 for the four
pooling stages), stepping 6,144 samples, and keep each piece's central 6,144 samples
(1,024-sample margins, 2.56 s). The recording is zero-padded by one margin at each end and
to a whole number of steps. Pieces are batched (32 per forward pass).

**Rationale.** The model's receptive field is about 2.5 s wide (two kernel-9 convolutions
at each of five resolutions, down and up), so a half-width of about 1.25 s. With a 2.56 s
margin, every kept sample sees only real signal (or the recording's own padding), so the
piecewise output equals a single pass over the whole recording up to float rounding. A
test checks this on a synthetic signal. v1 used non-overlapping pieces, which leaves a
seam every 20 s where the convolutions see zero padding.

**Measured.** About 2 ms per piece on the GPU; one hour of signal in under a second, so
prediction is negligible against training.

## R4. Training (FR-002, FR-003, FR-005)

**Decision.**
- **Model.** Residual blocks (conv–batch norm–GELU–conv–batch norm, plus a 1×1 skip when
  widths differ, then GELU) at widths 16, 32, 64, 128 with max-pool halving; a bottleneck
  block at 256; transposed-convolution upsampling with skip concatenation; a 1×1 head.
  1.94 million parameters.
- **Loss.** 0.5 × binary cross-entropy + 0.5 × soft Dice (per segment, smoothing 1,
  averaged over the batch).
- **Optimiser.** AdamW, weight decay 10⁻⁴, one-cycle schedule to a peak of 2 × 10⁻³ over
  2,500 steps.
- **Batches.** 16 segments of 8,000 samples (20 s). With probability 0.5 a segment is
  placed to contain an annotated event: pick a recording uniformly among those with
  events, then one of its events uniformly, then place the event's onset uniformly within
  the segment (clipped to the recording). Otherwise pick a recording uniformly and start
  the segment uniformly at random. A recording shorter than a segment is refused (none
  is, at 22.5 h minimum).
- **Determinism.** One `numpy.random.Generator` for the draws and `torch.manual_seed` for
  the weights, both from the run's seed and the fold's index, so folds are independent
  but reproducible.
- **Training record.** Loss and learning rate every 25 steps, logged per fold.
- **Divergence.** A non-finite loss stops the run with the fold and step (edge case).

**Measured.** 130 ms per step at this size: 2,500 steps ≈ 5.4 min per fold, ≈ 45 min for
8 folds, plus sampling overhead. Two 60-step runs with the same seed gave identical
outputs on the GPU (max difference 0.0), and on the CPU.

**Alternatives.** Early stopping on an inner validation animal: needs its own budget and
rules, and is the search's job (FR-003). Weighted cross-entropy in place of the seizure
draw: v1's recipe is the stated default.

## R5. Where the model runs, and tests

**Decision.** The GPU (PyTorch MPS) when available, else the CPU; the device is logged.
Tests use the CPU and a tiny model (widths 4, 8) on synthetic signals, so the suite stays
fast and needs no GPU.

## R6. Reusing the LOAO loop (FR-004, FR-008)

**Decision.** `loao.run` is reused unchanged except for `window_s`. Its "tables" are the
per-recording bin tables (`recording_id`, `animal_id`, `start_s`, `label`). The U-Net's
`fit_fold` receives only the training animals' tables, as every model does, and looks up
each table's recording (signal and mask memory maps) by `recording_id` from the prepared
recordings. Its `predict` predicts the table's recording and returns bin probabilities.
Exclusions, metrics, per-animal pooling and the result layout come from the loop as they
do for CatBoost.

**Leakage check (SC-002).** `fit_fold` records the recording IDs its sampler could draw
from; the check confirms none belongs to the evaluation animal or the test split.

## R7. Comparisons (FR-010, FR-011)

**Decision.** A separate command, after both seeds have run, reads the logged per-animal
metrics of the U-Net (seed 0 and seed 1), feature 002's run `b2ed33ac…` and
configuration 26's run `5620feb8…`, and tests each pair with `stage2.paired_test`
(Wilcoxon signed-rank, `zero_method="wilcox"`, matched by animal). Pairs: U-Net against
untuned CatBoost; U-Net against configuration 26; seed 1 against seed 0. Metrics: event
sensitivity, false alarms per hour, event F1, sample F1, sample precision, sample recall,
burden error, absolute burden error, Cohen's κ. It logs one comparison run with the table
and every source run ID. Nothing is retrained.

**Rationale.** Comparisons from logged numbers keep every reported number traceable
(Principle VIII) and let the comparison be rerun cheaply.

## R8. Tracking

**Decision.** A new experiment `unet-loao`, feature tag `005-unet-loao-baseline`. Parent
params: every training value, the seed, the device, `trace_window_s = 0.1`. Child
artifacts: `trace.parquet`, `events.parquet` (from the loop) and `training_record.parquet`.
Model weights are not saved (FR-015): the traces are what later features need, and phase 6
trains on all 8 animals anyway. A rerun with an existing parent of the same settings,
seed and code fingerprint is skipped unless `--force`.

## R9. The CatBoost regression (SC-006)

**Decision.** Re-score feature 002's logged traces with the changed `form_events` (default
width) and compare events and per-animal event metrics with the logged ones. A unit test
also checks that `trace_on_grid(..., window_s=2.0)` equals the old output.

## R10. The stage-1 study's fingerprint

Changing `events.py` and adding `unet.py` changes the code hash in the CatBoost stage-1
study's fingerprint (003 research R7), so `catboost_search.py` and `catboost_finals.py`
will refuse to reopen that study afterwards. Both are finished (feature 004 already
changed `src/` after its last final run), and feature 004's `--rescore` path does not open
the study. Accepted; noted here so the refusal is not a surprise.
