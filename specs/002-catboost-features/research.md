# Research: CatBoost feature pipeline

Phase 0 output for [plan.md](plan.md). Each entry gives the decision, its rationale and the
alternatives considered. There are no open NEEDS CLARIFICATION items.

## R1. The candidate feature set (FR-002, FR-003)

**Decision.** 29 features in five families. Each is computed on the z-scored 2 s window
(800 samples at 400 Hz) and documented in `features.py`'s registry.

**Morphology (10).** This was v1's strongest group: removing it cost 0.033 F1, p = 0.001.

| # | name | definition |
|---|---|---|
| 1 | `log_var` | log of the variance |
| 2 | `log_line_length` | log of the mean absolute first difference |
| 3 | `kurtosis` | excess kurtosis |
| 4 | `skewness` | skewness (spike-wave asymmetry) |
| 5 | `hjorth_mobility` | SD(x′) / SD(x) |
| 6 | `hjorth_complexity` | mobility(x′) / mobility(x) |
| 7 | `log_peak_to_peak` | log of (max − min) |
| 8 | `log_max_slope` | log of max \|x′\| × fs (spike sharpness) |
| 9 | `spike_count` | upward crossings of \|x\| above 3 (z units) |
| 10 | `zero_crossing_rate` | sign changes per second |

**Rhythmicity (5).** v1's second-strongest group: removing it cost 0.018 F1, p = 0.001.

| # | name | definition |
|---|---|---|
| 11 | `autocorr_peak` | highest normalised autocorrelation at lags for 3–12 Hz (as v1) |
| 12 | `autocorr_freq` | frequency of that peak, Hz |
| 13 | `autocorr_second_peak` | autocorrelation at twice that lag (regularity of the train) |
| 14 | `spectral_peak_freq` | frequency of maximum power in 1–40 Hz |
| 15 | `log_peak_prominence` | log of (peak power / median power in 1–40 Hz) |

**Spectral (8).** Kept compact: v1 found it redundant with wavelet.

| # | name | definition |
|---|---|---|
| 16–20 | `rel_delta`, `rel_fundamental`, `rel_beta`, `rel_harmonic`, `rel_high` | relative power in v1's bands: 1–4, 4–9, 9–14, 14–30 and 30–100 Hz |
| 21 | `harmonic_ratio` | `rel_harmonic` / `rel_fundamental` (as v1) |
| 22 | `spectral_entropy` | normalised Shannon entropy of the 1–100 Hz power spectrum |
| 23 | `spectral_edge_95` | frequency below which 95% of 1–100 Hz power lies |

**Wavelet (4).** Uses db4 at 5 levels. Only the detail levels covering the SWD spike and
fundamental content are kept: L3 ≈ 25–50 Hz, L4 ≈ 12.5–25 Hz, L5 ≈ 6–12.5 Hz.

| # | name | definition |
|---|---|---|
| 24–26 | `wavelet_rel_l3`, `wavelet_rel_l4`, `wavelet_rel_l5` | relative detail energy at each level |
| 27 | `wavelet_entropy` | normalised entropy across the detail levels (as v1) |

**Complexity (2).** New in v2.

| # | name | definition |
|---|---|---|
| 28 | `permutation_entropy` | normalised permutation entropy, order 3, delay 2 samples (5 ms) |
| 29 | `log_teager_energy` | log of the mean Teager–Kaiser energy x[n]² − x[n−1]·x[n+1] (a spike detector) |

**Rationale.** The set stays under the owner's cap of 30. It weights the two families v1
showed to matter, and keeps one compact representative of the redundant spectral and
wavelet pair. Artifact indicators are excluded: v1 measured them as dead weight
(+0.005 F1 when removed).

**Spectral estimate.** Spectral features use one rfft of the Hann-tapered window
(0.5 Hz resolution). v1 used Welch with 512-sample segments. A single taper on a 2 s
window gives finer resolution at lower cost, and AUPRC will show whether this matters.

**Fallbacks.** These keep every value finite (FR-004):
- Every log adds ε = 1e-12.
- Ratios with a zero denominator use ε.
- Kurtosis, skewness and Hjorth are 0 when the variance is 0.
- Autocorrelation features are 0 on a flat window.

**Alternatives.**
- tsfresh automatic extraction: hundreds of generic features, very slow on 6.9 M windows,
  and over the cap.
- v1's 21 or 22 unchanged: screening would have little to decide.

## R2. tsfresh compatibility and API

**Finding.** tsfresh 0.21.2 (2026-05-31) requires Python ≥ 3.9. It installed into an
overlay with the project's pins (pandas 3.0.5, numpy 2.5.2, numba 0.68.1) and imported
cleanly.

**Decision.** Use
`tsfresh.feature_selection.relevance.calculate_relevance_table(X, y, fdr_level=0.05, n_jobs=0)`.
For a binary target with real-valued features it runs the Mann–Whitney U test per
feature, then applies Benjamini–Yekutieli false-discovery-rate control. `n_jobs=0` keeps
it in-process: per-animal samples are small, and this avoids multiprocessing
nondeterminism.

**Measured.** 600 k rows × 30 features took 6.4 s. Per-animal matched samples are about
5.5 k rows, so a fold screens in well under a second.

## R3. Screening sample: locally matched (FR-007, US2 scenario 4)

**Pilot (2026-12-11).** On the real cached windows of all 8 training animals, using
feature 001's 4 descriptors plus random-walk "drift" probes, which have no relation to
the label by construction. Votes are out of 8 animals.

| How each animal is sampled | n per animal | real descriptors | drift probes | probes reaching ≥ 4 votes |
|---|---|---|---|---|
| All windows | 865,922 | 8, 8, 8, 8 | 5 (one probe) | yes |
| Global: one window per event, plus non-seizure windows ≥ 10 s from any event, from anywhere | ~5,537 | 8, 8, 8, 7 | 1, 4, 5, 6, 2 | 3 of 5 |
| **Local matched**: one window per event, plus one non-seizure window 10–60 s from that event | ~5,523 | 8, 8, 8, 8 | 0, 0, 0, 0, 0 | **0 of 5** |

A white-noise probe never passed under any sampling.

**Cause.** Seizures cluster in time within a recording. Any slowly varying quantity (state,
electrode drift, time of day) correlates with the label by chance within an animal. Large
samples then make that correlation "significant". Matching each event to a nearby
non-seizure window holds the slow state constant.

**Decision.** For each training animal of a fold:
- **Positives.** One window per run of positive windows, the middle window of the run.
  This is one per event.
- **Negatives.** For each run, one non-seizure window chosen at random from those
  starting 10–60 s before the run's first window or 10–60 s after its last window.
  Runs with no eligible window contribute no pair.
- **Seed.** The random generator is seeded from a hash of the recording ID and
  `SCREENING.seed`, so the sample is identical on every run (SC-004).

**Vote.** A feature is selected if tsfresh calls it relevant in at least 4 of the 7
training animals (the owner's rule).

**Controls.** Three drift probes are added to every animal's sample. They are never
selectable. Their votes are logged, and any probe reaching 4 is flagged
(`screen_probe_failures` > 0) as a finding.

**Alternatives.** Global sampling or pooled tests: both shown above to admit noise.

## R4. Constant features (edge case)

**Decision.** Before testing an animal, drop features with zero variance in its sample;
they count as not relevant for that animal. A feature constant in every training animal
of a fold is recorded with reason `constant`. If no feature is selected, raise an error
naming the fold (US2 scenario 3).

## R5. CatBoost settings (FR-010, FR-011)

**Decision.**
`CatBoostClassifier(random_seed=0, thread_count=-1, verbose=0, allow_writing_files=False)`.
Everything else is the library default: 1000 iterations, depth 6, Logloss, automatic
learning rate, no class weights. `allow_writing_files=False` stops CatBoost writing
`catboost_info/` into the working directory.

**Measured.** 600 k × 29 trained in 18.9 s on 10 cores. Two fits with the same seed gave
bit-identical probabilities.

**Importances.** `get_feature_importance()` (PredictionValuesChange, the default) per fold
(FR-012).

**Thread count.** The thread count used is logged. Results are reproducible on the same
machine. Bit-identical results across machines with different core counts are not
claimed.

## R6. A model-agnostic LOAO loop (Principle VII)

**Decision.** `loao.run(recordings, tables, fit_fold)`:
- `tables` maps each recording ID to its per-window table (window tables for the
  baseline, feature tables for CatBoost).
- `fit_fold(fold, training_tables)` returns a `FoldFit` with a `predict(table)` method
  and `artifacts: dict[str, pl.DataFrame]`. The artifacts hold per-fold extras such as
  the screening table and importances.
- The training-split check stays first.

Feature 001's baseline becomes a `fit_fold` adapter in `skeleton_loao.py`. Its metrics
must reproduce run `12fedec2` exactly (regression check).

**Rationale.** VII allows a swappable seam once two backends work. One loop guarantees
that both models use identical event formation and scoring.

## R7. Feature cache (FR-005)

**Decision.**
- Files: `data/interim/feature_tables/<recording_id>.parquet` plus a `.key` file.
- Key: SHA-256 of `CACHE_FORMAT_VERSION`, the recording's prepared key, the window
  settings, and a `FEATURES_VERSION` integer bumped on any definition change.
- Columns: feature 001's `recording_id`, `animal_id`, `start_s` and `label` (copied from
  the window table, so alignment holds by construction, SC-001), followed by the 29
  features as float32.
- The directory is new because `data/interim/features/` holds v1's cache.

## R8. Reusable traces (FR-017, SC-006)

**Decision.** Child runs keep feature 001's `trace.parquet`, now with an added `animal_id`
column. `tracking.load_traces(parent_run_id)` reads every child's trace into one table
with 40 recordings, using MLflow alone. Stage 2 calls only this function.

## R9. Experiment naming

**Decision.**
- `open_experiment(name)` takes the experiment name, and `log_cv` takes a `feature` tag.
- The feature 001 skeleton keeps `e2e-skeleton`. This feature logs to `catboost-features`.
- The feature tag is `002-catboost-features`.
- Parent artifacts gain `candidate_features.json` (the registry) and
  `selection_stability.parquet`.
- Child artifacts gain `screening.parquet` and `importances.parquet`.

## R10. Outcomes

Measured on 2026-12-11 on a 10-core machine. Parent run
`b2ed33ac18634e498775ec43d2f7f880` (experiment `catboost-features`, commit `bb70c69` plus
uncommitted 002 changes).

**Feature computation.** 40 recordings, 6,927,376 windows × 29 features, built in 256 s.
A cached rerun takes 4 s. Every value is finite and every table aligns with its window
table (SC-001, SC-002).

**LOAO wall time.** 1,443 s (24 min) for 8 folds, including screening (about 1 s per
fold) and 1,000-tree CatBoost fits (SC-002).

**Screening.**
- All 29 candidates are selected in every fold (`n_selected` 29/29/29), so selection
  stability is 8/8 for every candidate.
- Drift probes: 0 votes in every fold and every animal. `probe_failures_total = 0`.
- Matched pairs per training animal: 1,088–4,568.
- At these sample sizes, the Mann–Whitney test detects even small differences. On a
  candidate list already curated from v1, screening therefore removes nothing. It still
  guards against drift artefacts, as the probes show. Pruning would need an effect-size
  floor, which is a design change for a later feature.

**Results** (mean ± SD over 8 animals, fixed threshold 0.5, provisional):

| metric | CatBoost (this run) | LR scaffolding (`12fedec2`) |
|---|---|---|
| event sensitivity | 0.927 ± 0.058 | 0.975 ± 0.049 |
| false alarms per hour | 5.52 ± 4.39 | 135.88 ± 50.80 |
| event F1 | 0.842 ± 0.080 | 0.269 ± 0.125 |
| Cohen's κ | 0.709 ± 0.094 | — |
| AUPRC | 0.747 ± 0.129 | 0.36 |

- AUPRC beats prevalence in 8/8 folds (SC-005).
- Lowest per-animal sensitivity: `train_M4` (0.840). Highest false-alarm rate: `train_M3`
  (12.41 per hour).
- The highest importances in the `train_M1` fold were `log_max_slope`,
  `permutation_entropy`, `log_line_length` and `hjorth_mobility`.

**Traceability.** `load_traces(parent)` returns 40 recordings and 8 animals (SC-006).
Every child holds `trace`, `events`, `screening` and `importances` (SC-007).

**Regression.** Skeleton run `8afb5311` matches `12fedec2` on all 55 metrics and every
param.

**Reproducibility.** Rerun `0cf753f8e8a74ea6becdff15a0a6b947` (1,456 s) is identical to the
parent run in every parent metric and param, all 6.9 M trace probabilities, and every
child's params, metrics, screening table, importances and events (SC-004).
