# Research: Final write-up pages

Decisions behind [plan.md](plan.md). Written on 2026-12-21.

## R1. What is generated and what is hand-written

**Decision.** Any block holding a number computed from data is generated between markers
`<!-- block:NAME -->` … `<!-- /block:NAME -->`. That covers:
- the data facts, the headline tiles and the findings;
- every results table;
- every figure.

Prose outside the markers carries no computed numbers. Configuration constants it may
state (400 Hz, 2 s windows, 0.1 s trace bins) are not computed, and every run ID cited
outside a block is still checked.

**Rationale.** SC-002 (every number matches a logged run) then holds by construction, and
`--check` proves it by regenerating.

**Alternatives.**
- Hand-typed numbers with a separate audit script were rejected: they drift.
- A template engine was rejected as a new dependency (Principle VII).

## R2. Sources (all read-only)

| block | source |
|---|---|
| data facts | prepared-data manifest, through `prepare.dataset_totals` (train, test) |
| headline tiles, per-animal figure, side-by-side, seed spread, compute | 008 summary `26b2f652…`: `results.parquet`, `development.parquet`, `seed_spread_*.parquet`, `compute.json`; pipeline run IDs from its children |
| test comparisons | 008 `comparisons.parquet` |
| development comparisons and 2 × 2 (model, post-processing, family; burden) | 004 summary `57893aad…` and 007 summary `20262410…`: `two_by_two.parquet`, `comparisons.parquet`, `cross_model.parquet` |
| development burden per pipeline | stage-2 runs `40043f76…` (c26) and `9ad7620c…` (c27): `summary.parquet` |
| frozen settings | stage-2 runs' `frozen_setting.json` (through `final.recipe_record`) |
| scoring table | `config.SCORING` and `timescoring` defaults (as in the README) |
| benchmark, v1 | `config.FINAL_BENCHMARK`, `config.V1_TEST` (cited constants, labelled as such) |
| test excerpt | refit runs' `trace.parquet` (c26 seed 0, c27 seed 0); pipeline runs' `events.parquet`; signal and annotated events from the prepared cache |
| event-formation excerpt | c27 source run `eb9be498…`: the child for `train_M1`, `trace.parquet`; signal and annotations from the cache |

The run IDs are found by name and tag from the 008 summary and `config.FINAL_RECIPES`;
none is hard-coded beyond what config already holds.

## R3. Excerpt rules (fixed before first generation)

- **Test excerpt** (FR-015).
  - Sort the 10 test animals by CatBoost c26 (frozen, seed 0) false alarms per hour and
    take the 5th, the lower median. With the logged values that is `test_M8`
    (21.4 per hour).
  - In its recording, take the first span [60k, 60k + 60) s that holds at least one
    annotated event and at least one CatBoost c26 predicted event that timescoring counts
    as a false alarm.
  - If no span qualifies, stop.
- **Event-formation excerpt** (FR-008). Take the U-Net c27 out-of-fold trace of
  `train_M1` (the rehearsal fold, fixed in 008) and the first recording in ID order. Take
  the first span [60k, 60k + 60) s that holds at least one annotated event and in which
  the provisional and frozen settings give different numbers of predicted events. If no
  span qualifies, stop.

Both figures are labelled illustrative, and the rule is printed in the caption.

## R4. False alarms in the excerpt

timescoring's `EventScoring` marks a predicted event as a false positive when its span
holds no true-positive mask (its own post-processed `hyp.events`). The new function
`scoring.false_alarm_events(ref, pred, duration_s)` runs the same `EventScoring` with
`config.SCORING` and returns those events. The excerpt's false alarms are therefore the
ones the score counted. The same function is tested so that its count equals
`score_recording(...).fp`.

## R5. Deterministic SVG

- **Numbers.** Coordinates are rounded to 0.1 px through one formatting helper; labels use
  fixed decimals.
- **Inputs.** Inputs are sorted by animal and time, and no timestamps are written.
- **Signals.** The signal is drawn as a min/max envelope over at most 720 columns
  (24,000 samples → 1,440 points), so pages stay small and rendering is stable.
- **Theme.** Colours are CSS variables (`var(--signal)` for the U-Net, `var(--ember)` for
  CatBoost, `var(--ink-3)` for the annotation), so a dark theme opt-in works.
- **Captions.** The run IDs read are printed in each figure's caption.

## R6. Navigation and style

- **Navigation bar.** A `<nav class="nav">` at the top of `.wrap` on all five pages, with
  the current page marked `aria-current="page"`.
- **Stylesheet additions.** `.nav`, `.tiles` / `.tile` (headline numbers), `.finding`
  (finding cards with their evidence line) and `.noise` (inside-the-noise tag).
- **Existing pages.** Nothing else in the existing pages changes (SC-007).

## R7. Page checks (pytest, no MLflow)

- **Links.** Every `href`/`src` that is not `http(s):`, `mailto:` or a bare `#` must
  resolve to a file in the repository, and an `#id` fragment must exist on the target
  page.
- **Stylesheet.** Every page links `style.css`.
- **Navigation.** The navigation bar lists all five pages.
- **Placeholders.** No block holds the placeholder text `pending`, and every marker
  opened is closed.
- **Forbidden words.** `\btrials?\b` and `\bepochs?\b` do not appear (case-insensitive)
  in the visible text.
- **Test-split burden.** No test-split table holds a burden column.

Planted faults (SC-004) are applied to temporary copies.

## R8. Run-ID check (`--check`)

Run IDs are found with `\b[0-9a-f]{32}\b` and in code-formatted 8-character prefixes
(`` `[0-9a-f]{8}…` `` or `[0-9a-f]{8}` inside `<code>`). Each must match exactly one run
across all experiments.

## R9. What the findings say (fixed from the logged values, before writing)

1. **Family.** On the test split, U-Net c27 vs CatBoost c26 (frozen, seed 0): every
   metric favours the U-Net, all p ≤ 0.016. In development (007 `cross_model`) the two
   were tied, event F1 p = 0.95.
2. **Model tuning.** At event level under each model's frozen setting, tuning bought
   nothing:
   - development: U-Net event F1 −0.003 (p = 0.64); CatBoost (004 two-by-two) inside the
     noise;
   - test: the untuned model is slightly better in both families (U-Net event F1 −0.015,
     p = 0.049; CatBoost −0.029, p = 0.002).
3. **Post-processing.** On the test split, the frozen setting cuts false alarms in both
   families (U-Net 12.0 → 4.4 per hour, CatBoost 69.5 → 23.9 per hour, p = 0.002) at a
   cost in sensitivity.
4. **The shift.** CatBoost false alarms rose from 3.7 to 23.9 per hour between development
   and test, with sensitivity unchanged; the cause is not established.

All values are generated from the runs, not from this list. Wording that depends on a
p-value (for example "inside the noise") is chosen by the generator from the logged
`p` against α = 0.05.
