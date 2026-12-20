# Research: U-Net stage-1 search

Decisions behind [plan.md](plan.md). Measured on 2026-12-19 on the development laptop
(Apple M4, 16 GB, PyTorch MPS).

## R1. Reusing feature 003's search machinery

**Decision.** `search.py` gains a `SearchDefinition`: the budget (`Stage1Params`), the space,
the driver script (part of the code hash), the extra fingerprint settings, how suggested
values become model settings, how the defaults configuration's settings are reported, and
the MLflow feature tag. Every search function takes an optional `definition`; omitted, it
is CatBoost's, built from `config` at call time, so feature 003's behaviour and tests are
unchanged. The U-Net supplies its own definition and evaluation (`unet_search.py`).
`tracking`'s stage-1 functions take the definition too (experiment, feature tag).

**Rationale.** Optuna setup, fingerprint, budget, chunking, interruption handling,
pruning bookkeeping and the configurations table are model-agnostic in substance; only
their constants were CatBoost's. Copying ~300 lines would let the two searches drift
(Principle VII).

**Alternatives.** A copy in `unet_search.py` (rejected above). A generic class hierarchy
(more machinery than two searches need).

**Consequence.** `search.py` changes, so the CatBoost stage-1 study's code hash changes; it
was already unopenable after feature 005 (005 research R10).

## R2. Folds and objective

**Decision.** Feature 003's 4 fixed pairs (`train_M1+M2`, `M3+M4`, `M5+M6`, `M8+M9`), in that
order. Per fold: train one U-Net on the 6 training animals' recordings, predict each
held-out recording, bin to 0.1 s, and score each held-out animal by AUPRC on its
concatenated bins (as `scoring.animal_metrics` does). Score = mean of the 8 animals.

**Fold seed.** `unet.fold_seed` generalises to group folds: the index of the first held-out
animal among the fold's sorted animals, plus `seed × 1000` (seed 0). For single-animal
folds the value is unchanged, so feature 005's runs stay reproducible.

## R3. Search space

| setting | kind | range / choices | v1 recipe |
|---|---|---|---|
| `widths` | categorical | `8,16,32,64`, `16,32,64,128`, `24,48,96,192`, `16,32,64,128,256` | `16,32,64,128` |
| `kernel` | categorical | 5, 7, 9, 11, 15 | 9 |
| `steps` | int, log | 1,000–4,000 | 2,500 |
| `max_lr` | float, log | 5 × 10⁻⁴–5 × 10⁻³ | 2 × 10⁻³ |
| `bce_weight` | float | 0.2–1.0 | 0.5 |
| `positive_fraction` | float | 0.25–0.75 | 0.5 |
| `segment_s` | categorical | 10, 20, 40 | 20 |

- **Batch signal fixed.** `batch_size = 320 / segment_s` (32, 16, 8), so every batch holds
  320 s of signal and segment length changes context, not compute. v1's recipe (20 s × 16)
  is one point of the space.
- **Fixed, not searched:** weight decay 10⁻⁴, Dice smoothing 1, the one-cycle schedule
  shape, the optimiser.
- `bce_weight = 1` is pure cross-entropy; 0.2 is mostly Dice.

**Measured step times** (ms per training step, batch 16 × 20 s):

| widths | k = 5 | k = 9 | k = 15 | parameters at k = 9 |
|---|---|---|---|---|
| 8,16,32,64 | 49 | 56 | 67 | 0.49 M |
| 16,32,64,128 | 105 | 129 | 167 | 1.94 M |
| 24,48,96,192 | 185 | 249 | 351 | 4.37 M |
| 16,32,64,128,256 | 165 | 226 | 319 | 7.78 M |
| 32,64,128,256 (excluded) | 278 | 393 | 569 | 7.77 M |

A 40 s segment at batch 16 took 254 ms against 129 ms at 20 s: time scales with signal per
batch, hence the fixed 320 s.

**Alternatives.** Searching batch size independently (adds cost variance for little
information). Including 32-channel bases (3–4× cost).

## R4. Prediction pieces

**Decision.** All search and final runs predict with `piece_n = 16384`, `margin_n = 2048`
(5.12 s margin). `UNetParams` gains `receptive_half_n`, an upper bound on how far an input
sample can influence an output, and refuses a margin smaller than it.

Bound: with `L` levels and kernel `k`, the receptive field spans
`2(k−1)(2(2^L − 1) + 2^L) + (2^L − 1) + 1` samples; half of it, plus `2^L` for pooling
alignment, bounds the reach on either side. v1's recipe: 393 samples. Largest in the space
(`L = 5`, `k = 15`): 1,365 samples, above the 1,024 margin of feature 005. A test perturbs
one input sample and checks no output beyond the bound changes.

## R5. Budget (FR-007, SC-009)

**Decision.** 40 configurations or 14 h of search time; chunks of at most 6 h; median
pruning after fold 2 with 5 startup configurations (feature 003).

**Estimate.** With TPE's early uniform draws, a mean step of about 170 ms and a mean of
about 2,200 steps give about 6 min of training per fold, plus about 2.5 min to predict the
two held-out animals (about 240 h of signal), so about 35 min per complete configuration
and about 18 min per pruned one: about 25–30 configurations in 14 h.

**U-Net total.** Feature 005: 108 min of logged runs plus about 25 min of smoke tests and
the reproduction check, about 2.2 h. Search: at most 14 h plus one configuration. Finals:
each about `2 × training + prediction` of its configuration's search time (8 folds instead
of 4; prediction covers all 40 recordings either way), estimated as
`2 × search_seconds − prediction_share`; the finals command refuses if the estimate
would take the total past 24 h (FR-007a). The total is tracked from MLflow (wall time of
every U-Net run) plus an `UNET_UNLOGGED_HOURS = 0.4` constant for feature 005's unlogged
smoke and reproduction runs.

## R6. Finals

**Decision.** `experiments/unet_finals.py`: opens the study read-only, takes the top 3
complete configurations, and for each runs `loao.run` with `unet.make_fit_fold(params,
seed=0)` and `window_s = TRACE_BIN_S`, logging to experiment `unet-stage1` with feature
005's run settings plus `configuration`, `auprc_rank`, `search_score`,
`search_fingerprint`, tags `search_run_id` and `selected_maximum = true`. A finished final
with the same configuration and fingerprint is skipped. `run_settings` moves from
`experiments/unet_loao.py` to `unet.run_settings(manifest, seed, params)`; for
`config.UNET` it returns exactly the same dictionary, so feature 005's settings hash is
unchanged.

## R7. Failures

Out-of-memory and non-finite loss raise inside the evaluation; feature 003's objective
records them as failed with the reason and the search continues. Each configuration's
model is created inside its evaluation and dropped after it; `torch.mps.empty_cache()` is
called between configurations.

## R8. Repeated configurations after a resume (found during the run)

`search._sampler` builds `TPESampler(seed=sampler_seed)` afresh in every chunk. TPE draws
its first 10 configurations at random, so a chunk that resumes before configuration 10
replays the random draws from the start of the seed's sequence. Chunk 2 therefore re-ran
configurations 1–3 as 7–9 (identical settings and scores, since training is deterministic;
8 was pruned at fold 2). About 1.6 h of the 14 h budget went to repeats. From
configuration 10 onward TPE proposes from the history, so chunk 3 is unaffected. Feature
003 has one such repeat (configuration 2 = configuration 1).

The repeats do not bias the ranking: they tie with their originals, and none is near the
top 3 (the repeated pair scores 0.825, below eight other configurations after chunk 2).
They do enter the median-pruning reference twice.

Fix, applied after 006's finals and checks, because any edit to `src/` changes the study
fingerprint: `open_search` now reseeds the sampler with `sampler_seed + len(study.trials)`
when it loads a study, so each resume continues deterministically without replaying
earlier draws (test `test_resumed_chunk_does_not_replay_random_draws`). As with any later
edit to `src/`, the finished CatBoost and U-Net studies no longer match their stored
fingerprints. `check_unet.py search` and both finals scripts therefore refuse to reopen
them. Their results and traces stay readable from the logged runs.
