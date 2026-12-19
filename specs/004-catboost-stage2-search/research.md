# Research: CatBoost stage-2 search

Decisions behind [plan.md](plan.md). Measurements were taken on 2026-12-18 on the
development laptop (Apple M4, 10 cores, 16 GB), on the real traces of run `5620feb8…`
(configuration 26) unless stated.

## R1. Where post-processing lives, and how it reproduces the old event formation

**Decision.**
- `events.py` stays the one home of event formation (Principle VII: ours to write). It
  gains a frozen `PostProcessing` setting (onset threshold, continuation threshold,
  smoothing seconds, merge gap, minimum duration) and a `PROVISIONAL` constant built from
  `config.THRESHOLD`, `config.MERGE_GAP_S` and `config.MIN_DURATION_S`, with no smoothing
  and equal thresholds.
- `form_events(start_s, probability, duration_s, setting=PROVISIONAL)`. The pipeline is:
  1. Average window probabilities onto the 10 Hz grid (`trace_on_grid`, unchanged).
  2. Smooth (skipped when `smooth_s = 0`).
  3. Hysteresis: keep each run of bins at or above the continuation threshold that
     contains at least one bin at or above the onset threshold.
  4. Merge gaps no longer than the merge gap, then drop events shorter than the minimum
     duration (`grid_to_events`, now taking both values from the setting).
- With the provisional setting, step 2 is skipped and step 3 reduces to `trace >= 0.5`,
  because every run of bins at or above a threshold contains a bin at or above it. The
  output is therefore identical to feature 001's, which SC-002 checks on all five
  candidates.

**Rationale.** One function, one default, and the default is the old behaviour: no
caller of `form_events` (feature 001's skeleton, `loao.run`, the 003 figure generator)
changes, and their regression runs stay identical.

**Alternatives considered.** A separate `postprocess.py` module, as v1 had. Rejected:
two event-formation paths would invite drift between the scored pipeline and the
searched one.

## R2. Smoothing method

**Decision.** A median filter on the 10 Hz grid trace (`scipy.ndimage.median_filter`,
`mode="nearest"`), width `round(smooth_s × 10)` bins forced odd: 1 s → 11 bins, 2 s →
21 bins. `smooth_s = 0` means no filter.

**Rationale.**
- The grid trace is already a moving average: each bin averages the up to 4 windows
  that cover it. A second moving average would mostly repeat that.
- A median filter removes isolated spikes and dips shorter than half its width while
  keeping edges sharp, which is what fragmentation and blip false alarms need (the
  failure modes shown on the explainer page).
- v1 used the same filter, so v1 and v2 results stay comparable (reference only; no code
  is copied).
- Cost: 0.43 s for all 40 recordings at 2 s width, done once per width per candidate.

**Alternatives considered.** A moving average (redundant with the grid average);
exponential smoothing (shifts events in time, which costs onset/offset accuracy under
0.5 s tolerances).

## R3. Hysteresis implementation

**Decision.** Run-length hysteresis: find runs of `trace >= continuation` from the
differences of the padded boolean array, take each run's maximum with
`np.maximum.reduceat`, keep runs whose maximum reaches the onset threshold.

**Rationale.** Labelling connected regions (`scipy.ndimage.label` plus
`ndimage.maximum`, v1's approach) gave identical masks on all 40 recordings but cost
about 1.1 s per setting over the 35 M grid bins. The run-length version costs 0.10 s.
A test asserts the two agree on synthetic traces.

## R4. The setting grid (FR-003, FR-004, FR-007, FR-008)

**Decision.** A full grid, fixed before any result is seen, the same for all candidates
and folds:

| parameter | values | count |
|---|---|---|
| onset threshold | 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.93, 0.95, 0.97, 0.99 | 12 |
| continuation drop (onset − continuation) | 0.0, 0.1, 0.2, 0.3, with continuation ≥ 0.10 | 4 (47 valid pairs) |
| smoothing | none, 1 s, 2 s | 3 |
| merge gap | 0.5, 1, 2, 3 s | 4 |
| minimum duration | 0.5, 1, 1.5, 2, 3 s | 5 |

That is 47 × 3 × 4 × 5 = **2,820 settings**. Continuation thresholds are rounded to 2
decimals. The provisional setting (0.50 / 0.50 / none / 0.5 s / 1 s) is in the grid.

**Rationale.**
- **Thresholds.** The tuned models' median seizure-window probability is 0.94 and their
  99.9th-percentile non-seizure probability is 0.978. The untuned model's are 0.77 and
  0.93. The tuned model needs about 0.8 to flag as many windows as the untuned model does
  at 0.5. The grid is denser above 0.8 for that reason, and reaches 0.99 (FR-004).
- **Durations and gaps**, from the 22,570 annotated training events: the shortest lasts
  0.9 s, 1% are under 1.6 s, 5% under 2.3 s, and the median is 5.6 s. 1% of gaps between
  consecutive events are under 0.6 s and 4.2% under 2 s. A 3 s minimum duration or merge
  gap therefore already costs some real events, which makes 3 s a sensible upper edge.
- **Merge gaps below 0.5 s** are not offered: the scorer itself treats predicted events
  closer than 0.5 s as one (`minDurationBetweenEvents`), so they would change nothing.
- **Fixed, not adaptive** (FR-007). An adaptive sampler would choose new settings from
  scores that include the evaluation animal. The full grid costs under an hour (R6), so
  nothing is gained by adapting.

**Alternatives considered.** Optuna's TPE (adaptive: leaks, see above); Optuna's grid or
QMC samplers (non-adaptive, but a study object adds nothing over `itertools.product`
when every setting is evaluated anyway).

## R4a. The widened grid (amendment, 2026-12-18; FR-004a)

**Why.** In the first full run (summary `62ada3fd…`, superseded), all 40 fold choices used
the largest merge gap and minimum duration (3 s), the untuned model chose the lowest onset
(0.30) in 8 of 8 folds and configuration 21 in 7, and 28 of 40 chose the largest smoothing
(2 s). The optimum lay outside the grid.

**Decision.** One grid replaces the first:

| parameter | values | count |
|---|---|---|
| onset threshold | 0.10, 0.15, 0.20, 0.25, then as R4 | 16 |
| continuation drop | as R4, continuation ≥ 0.10 | 4 (53 valid pairs) |
| smoothing | none, 1, 2, 3, 4 s | 5 |
| merge gap | 0.5, 1, 2, 3, 4, 6 s | 6 |
| minimum duration | 0.5, 1, 1.5, 2, 3, 4, 5, 6 s | 8 |

53 × 5 × 6 × 8 = **12,720 settings**, about 3 h for all five candidates in series.

**Caveat.** The range was widened after seeing results on the same 8 animals. Selection
within it stays nested per fold, so the leak is limited to the choice of range; the test
split remains the unselected estimate. The median annotated event lasts 5.6 s, so long
minimum durations discard real seizures; event sensitivity is reported beside every
choice.

## R4b. The bridge cap (amendment, 2026-12-19; FR-004b)

**Why.** In the widened run (summary `e6888d1e…`, superseded), all 40 fold choices and all
5 frozen settings used the 6 s maximum merge gap. The scorer (`timescoring`, rodent-scale
parameters) counts a reference event as detected when any detection overlaps it, so one
detection spanning three annotated events scores three hits and no false alarm, exactly as
three separate detections do. Merging therefore costs event F1 nothing and removes
fragment false alarms; only the 60 s maximum event duration limits it. The chosen
pipelines undercounted seizures by 2.6 events/h per animal, against 23.5 annotated.
Widening the merge gap again would chase the same artefact.

**Decision.** A setting bridges `max(merge_gap_s, smooth_s / 2)`: the merge gap joins
events directly, and a median filter of width w fills dips shorter than w / 2. A fold may
choose only settings that bridge at most `config.STAGE2.bridge_cap_s` = 2 s, which keeps
6,360 of the 12,720 settings (merge gaps 0.5, 1 and 2 s; every smoothing value, since 4 s
bridges exactly 2 s). The cap is applied before selection in every fold, so the nested
estimate stays honest for the capped pipeline. A parameter held at its largest value by
the cap is reported as **bound**, separately from grid edges.

The 2 s value comes from the annotation, not from scores: 4.2% of the 22,530 annotated
inter-event gaps in the training split are under 2 s, against 15.4% under 6 s. Caps of 1 s
and 2 s gave the same nested results for every candidate in a read-only check, because
4 s smoothing already bridges 2 s.

**Reuse.** The grid is unchanged, so the widened run's score tables (which depend only on
the traces and the grid) are reused, not rescored; each is still checked against its
source run (SC-002). A summary run is identified by a selection hash over the grid hash
and the cap. The seizure-count error (burden error) is added to every comparison and to
the 2 × 2 table, because it is the metric that sees merging, both signed and absolute.

**What the cap does and does not do.** In the read-only check, c26's mean signed count
error went from −2.6 events/h uncapped to −0.2 capped: the systematic undercount goes.
Its mean absolute count error went from 4.6 to 5.0 events/h: each animal's count is
about as wrong either way, by roughly 20% of the 23.5 annotated events/h, now from false
alarms and misses rather than merging. The signed mean alone would overstate the cap's
benefit, so both are reported. The cap's case is that event F1 and sensitivity are not
inflated by merged credit and the pooled count is unbiased, not that per-animal counts
improve.

**Alternatives.** Widening the merge gap further: rejected, it exploits the scorer.
Shrinking the grid to merge gaps of 2 s or less and rescoring: same choices, but it
discards the evidence for the cap and costs about 70 minutes. Adding a count-error
penalty to the objective: rejected, it needs a constitution amendment (Principle V makes
event F1 the stage-2 ranking metric).

## R5. Event F1 per animal, and the score table

**Decision.** For each candidate, setting and recording, form events and score them with
`scoring.score_recording`. Sum each animal's counts over its recordings (as
`scoring.animal_metrics` does) and compute from the sums: event F1 = 2·TP / (2·TP + FP +
FN), event sensitivity, false alarms per hour and event precision, with the same
formulas as `animal_metrics`.

The **score table** has one row per (setting, animal): the counts and those four
metrics. That is 2,820 × 8 = 22,560 rows per candidate.

**Rationale.**
- A setting's score on an animal does not depend on the fold: the traces are already
  out-of-fold, and post-processing has nothing to fit. Scoring each setting once per
  animal and reusing the table for every fold is exact, and 8 times cheaper than
  rescoring per fold.
- Same counts and same formulas mean the provisional setting's rows reproduce the
  candidate run's logged event metrics exactly (SC-002).
- A setting that predicts no events gets TP = FP = 0 and event F1 = 0, not undefined,
  because every training animal has annotated events (spec edge case).

## R6. Runtime (SC-003)

**Measured.** One setting on all 40 recordings, with cached grid traces and smoothed
traces: 0.24 s (hysteresis 0.10 s, event scoring most of the rest).

**Estimate.** 2,820 × 0.24 s ≈ 11 min per candidate, about 1 h for all five in series,
plus about 5 min to load traces. SC-003 asks for under 2 h, so candidates run in
series. Running them in parallel processes would cut the wall time to about 15 min, but
it is not needed and is not planned.

**Caching.** Per candidate: each recording's grid trace once, and its two smoothed
versions once. Per (smoothing, onset, continuation): the hysteresis runs once, reused
for the 20 (merge gap, minimum duration) pairs.

## R7. Nested selection, tie-break and the frozen setting (FR-010, FR-012)

**Decision.**
- **Fold *k*:** compute each setting's mean event F1 over the 7 training animals of fold
  *k*, from the score table. Choose the maximum.
- **Tie-break:** the lowest setting index. The grid is ordered by onset, then drop, then
  smoothing, merge gap and minimum duration, all ascending, so ties go to the lowest
  threshold and the simplest post-processing. The number of tied settings is recorded.
- **Evaluation:** rerun event formation on the evaluation animal's recordings with the
  chosen setting, and compute every metric with `scoring.animal_metrics` (labels and
  probabilities from the trace). The event metrics must equal that animal's row in the
  score table; a test checks it.
- **Frozen setting:** the same choice over all 8 animals.
- **Range edges (FR-011):** a chosen setting is flagged when a parameter sits at an
  outer edge: onset 0.30 or 0.99, drop 0.3, smoothing 2 s, merge gap 3 s, minimum
  duration 0.5 or 3 s. Drop 0, no smoothing and a 0.5 s merge gap are "off" values, not
  edges.

**Rationale.** Exact ties are likely: the counts are integers, and neighbouring
thresholds often produce the same events. A deterministic rule keeps reruns identical
(FR-020).

## R8. The paired test (FR-015)

**Decision.** `scipy.stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")`
on the 8 per-animal values, matched by animal. Report the mean of each side, the mean
difference, the number of non-zero differences, the statistic and p. When every
difference is zero, p is recorded as 1.0 without calling scipy (it warns on that case).
"Inside the noise" means p ≥ 0.05.

**Measured.** With 8 animals all differing in one direction, p = 0.0078, the smallest
possible two-sided value. With 4 non-zero differences, p ≥ 0.125.

**Rationale.** Principle VIII asks for a paired test and its p-value. The signed-rank
test assumes no distribution, and n = 8 is too small to check one. Dropping zero
differences ("wilcox") is the standard treatment; near-identical candidates will
produce zeros, and the number of non-zero differences is reported so a reader can see
it. Multiple comparisons are not corrected; each p-value is reported as it is (spec
Assumptions).

## R9. The selection rule and the three outcomes (FR-013, FR-017)

**Decision.**
- **Selection**: the reference is configuration 26. Every other candidate is tested
  against it on nested event F1 (R8). A candidate **qualifies** if its mean is higher and
  p < 0.05. If none qualifies, configuration 26 goes forward; otherwise the qualifying
  candidate with the highest mean does.
- **Top-3 outcome** (explainer page), over the four tuned candidates (26, 25, 27, 21):
  - *Orders agree*: the order by mean nested event F1 equals the order by search AUPRC
    (26 > 25 > 27 > 21).
  - *Orders differ, within noise*: the orders differ and no tuned candidate qualifies.
  - *Orders differ clearly*: a tuned candidate qualifies and replaces configuration 26.
- If the untuned model qualifies, that is reported separately: tuning hurt at event
  level.

**Rationale.** The outcome follows mechanically from the same test the selection uses,
so the page's three outcomes cannot be bent after the results are seen.

## R10. The comparisons (FR-016, FR-017)

**Decision.** All on the 8 per-animal values, each with R8's test, on event sensitivity,
false alarms per hour and event F1:

1. **Post-processing effect**, for each of the five candidates: nested stage-2 against
   provisional.
2. **Model effect**: the chosen pipeline against the untuned model, under the
   provisional setting and under nested stage-2 settings ("what tuning got us").
3. **Class weighting**: configuration 26 against configuration 21, under nested stage-2
   settings.
4. **The 2 × 2 table**: {untuned, chosen} × {provisional, nested} means, built from 1
   and 2.

FR-016 (as amended) reports the two effects separately, each with its test, and does not
reduce them to one word: the post-processing effect for every candidate (item 1) and the
model effect under nested settings (item 2). The first run's one-word verdict rule
depended on which model's post-processing effect was used (R14), so it was dropped.

If the untuned model is chosen, "the chosen pipeline" in 2 is configuration 26 instead,
so the model comparison still has two sides.

## R11. Configuration 21's final run (FR-001a)

**Decision.**
- `experiments/catboost_finals.py` gains `--configuration N` (repeatable). It runs the
  named configurations instead of the top 3, through the same code path. The extra
  records are: role `added`, its true AUPRC rank (16 of 25 completed), and the reason
  "best unweighted configuration; added for its class weighting (004 FR-001a)".
- **It runs first**, before any `src/` change. The stage-1 search's fingerprint hashes
  `src/mouse_seizure/**/*.py` and `experiments/catboost_search.py`, and reading the
  study with changed code is refused (003 FR-010). Editing `catboost_finals.py` does not
  change the fingerprint.
- After it, the stage-2 search reads all five candidates by run ID from `config`, not
  from the study, so later `src/` changes do not block it.

**Measured.** 003's final runs took 32–36 min each with the machine awake. Configuration
21 has 931 trees of depth 9, so about the same. Long runs use `caffeinate -s`
(003 research R14).

## R12. Tracking (FR-018, FR-019)

**Decision.** A new MLflow experiment `catboost-stage2`.

- **One parent run per candidate**, in the `log_cv` layout (`cv_parent` with 8 `cv_fold`
  children), tagged `stage = 2`, `candidate`, `source_run_id`. The children carry the
  chosen setting, its inner mean event F1, the tie count, edge flags and the
  post-processed events. They carry no trace: probabilities are unchanged, and the trace
  stays in the source run. `log_cv` therefore learns to skip the trace when a result has
  none.
- **Artifacts:** `score_table.parquet`, `fold_choices.parquet`, `frozen_setting.json`,
  `setting_grid.json`.
- **One summary run** (`run_kind = stage2_summary`) with the selection, the comparisons,
  the 2 × 2 table, the rankings, the outcome and the chosen pipeline.

**Rationale.** The constitution's "one run per Optuna trial" applies to searches that fit
models. Here a setting takes 0.24 s and there are 14,100 of them across five candidates;
a run each would bury the store. The score table holds every setting's per-animal
result, which satisfies Principle VIII.

## R13. The explanatory page (FR-022)

**Decision.**
- `docs/search-strategy.html` gains a stage-2 section: how the nested selection works,
  why the grid is fixed, the results with run IDs, the 2 × 2 table, the class-weighting
  comparison, and which top-3 outcome occurred.
- **Figure** (markers `figure:stage2-threshold`), generated by
  `experiments/make_search_figures.py` from the logged score tables: mean event F1 over
  the 8 animals against the onset threshold, one line per candidate. At each threshold
  the line takes the best value over the other parameters, and is labelled as such. The
  provisional 0.5 is marked. It shows the tuned models' best thresholds sitting higher
  than the untuned model's.
- `docs/metrics.html` gets its status updated.
- New glossary terms: post-processing setting, candidate, hysteresis (onset and
  continuation thresholds), nested selection, frozen setting, chosen pipeline.

## R14. Outcomes (measured 2026-12-18 and 2026-12-19)

The search ran three times. Only the last counts; the first two are kept in MLflow, tagged
`superseded_by = 57893aad8b034010b75610bd9bc8b35b` with a reason.

| run | grid | choice | summary | runtime | why superseded |
|---|---|---|---|---|---|
| 1 | 2,820 settings | unrestricted | `62ada3fd26f94978929071bf542549ad` | 42.4 min | every fold at a grid edge (R4a) |
| 2 | 12,720 settings | unrestricted | `e6888d1e7da94725b317aa69bda5225b` | 141.2 min | every fold at the 6 s merge gap, a scorer artefact (R4b) |
| 3 | 12,720 settings | bridge ≤ 2 s | `57893aad8b034010b75610bd9bc8b35b` | 0.3 min (run 2's score tables reused) | – |

**Configuration 21's final run** (FR-001a): `319b16db92054f5e8a98788eef7808ca`, 30 min.
AUPRC 0.758, above prevalence in all 8 folds; at threshold 0.5, event sensitivity 0.923,
5.4 false alarms per hour, event F1 0.841, which is close to the untuned model and unlike the
class-weighted ones.

**Regressions** (T008): the skeleton rerun `aa4b3a3b5fb84ed4881b5ee6ba48ba49` and the
feature 002 rerun `7d60f7dd504d4b0e8ded4bd22d9b73da` are identical to `12fedec2…` and
`b2ed33ac…` in params, metrics and every trace probability.

**Runtime** (SC-003): building the five 12,720-setting score tables took 141.2 min in
series (26–30 min each), under the 4 h limit. The capped choice reused them.

**Provisional check** (SC-002): passed for all five in every run, including on the reused
score tables. Float32 trace storage does not change any event at threshold 0.5.

**Results** (run 3; selected maxima; means over 8 animals; frozen setting as
onset/continuation · smoothing · merge gap · minimum duration):

| candidate | stage-2 run | frozen setting | provisional F1 | nested F1 | nested sens | nested FA/h | nested \|count error\| |
|---|---|---|---|---|---|---|---|
| c26 | `40043f761e1244669cbc51cedd39aff8` | 0.50/0.20 · 4 s · 2 s · 4 s | 0.764 | 0.858 | 0.901 | 3.73 | 4.96 |
| c25 | `cd57244c10fb4bd9840347da2491e681` | 0.50/0.20 · 4 s · 2 s · 4 s | 0.763 | 0.858 | 0.898 | 3.68 | 5.06 |
| c27 | `0190eed8cd0b477c85a6ef805874cae1` | 0.50/0.20 · 4 s · 2 s · 4 s | 0.765 | 0.859 | 0.900 | 3.68 | 4.93 |
| c21 | `ba033bbb401c4e938a3d668643648732` | 0.30/0.10 · 4 s · 2 s · 4 s | 0.840 | 0.858 | 0.889 | 3.35 | 5.17 |
| untuned | `dfa9ee32a3514fae8bf2c70a0aec4ebd` | 0.30/0.10 · 4 s · 2 s · 4 s | 0.842 | 0.860 | 0.889 | 3.31 | 4.95 |

**Edges and bounds** (SC-007): merge gap and smoothing are bound by the cap in all 40
folds (merge gap 0.5 s in 2 folds, where 4 s smoothing already bridges 2 s). Continuation
sits at its edge (drop 0.3) in 8 of 8 folds for c26, c25 and c27, and 3 of 8 for c21 and
the untuned model. Minimum duration is 3 or 4 s, inside its range. In run 2, every fold
chose the 6 s merge gap, and the SqrtBalanced models also chose the largest smoothing and
drop.

**Selection** (FR-013): p against c26 on nested event F1: c25 0.55, c27 1.00, c21 0.74,
untuned 0.74. None qualifies; c26 is the chosen pipeline, with setting 4053.

**Top-3 outcome**: `orders_differ_within_noise`. Nested F1 ranks the tuned models 27, 21,
26, 25, against 26, 25, 27, 21 by AUPRC, over a spread of 0.001.

**Effects** (FR-016): post-processing raises c26's event F1 by +0.095 (p = 0.0078) and the
untuned model's by +0.018 (p = 0.25). The model effect under nested settings is −0.001
(p = 0.74) on event F1, +0.42 false alarms per hour (p = 0.0078) and +0.012 sensitivity
(p = 0.15). Class weights (c26 against c21): −0.00004 event F1 (p = 0.74), +0.38 false
alarms per hour (p = 0.0078).

**Seizure counts** (R4b): mean signed count error per animal −0.18 events/h for c26 (−2.60
uncapped), mean absolute 4.96 (4.59 uncapped), against 23.5 annotated. Per-animal errors
run from −8.3 to +7.1. Post-processing cut c26's absolute error from 11.98 (p = 0.0078);
the untuned model's did not change (4.80 to 4.95, p = 0.95).

**Checks**: SC-001 (leakage) passed on all 40 fold choices of run 3, which also all bridge
at most 2 s. SC-004 (reproducibility) passed: c26's score table, rebuilt from its traces, equals the one logged in run 2 and reused in run 3; its fold choices, nested metrics and frozen setting, and the selection and all 60 comparisons, rebuilt identically.
