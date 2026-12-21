# Tasks: Final write-up pages

**Input**: [plan.md](plan.md), [spec.md](spec.md), [research.md](research.md),
[data-model.md](data-model.md), [contracts/](contracts/)

**Tests**: requested by the spec (FR-024, SC-004), so they come before the code they test.

## Phase 1: Setup

- [X] T001 Add the navigation bar and new components (`.nav`, `.tiles`/`.tile`, `.finding`, `.noise`) to docs/style.css (research R6).
- [X] T002 Add the new terms to docs/glossary.md: pipeline, frozen pipeline, test animal, provisional setting, pre-registration, rehearsal, illustrative excerpt (FR-022).

## Phase 2: Foundational

- [X] T003 [P] Write tests for `replace_block`, `block_names`, `fmt`, `p_text`, `lower_median_animal`, `envelope`, both excerpt-start rules, `cited_run_ids` and `check_page` (including the four planted faults) in tests/test_writeup.py (contracts/library.md; data-model.md Block, Excerpt and Cited run).
- [X] T004 [P] Write a test that `scoring.false_alarm_events` returns as many events as `score_recording(...).fp` on synthetic events, in tests/test_writeup.py (research R4).
- [X] T005 Implement `scoring.false_alarm_events` in src/mouse_seizure/scoring.py.
- [X] T006 Implement the pure functions in src/mouse_seizure/writeup.py (markers, formatting, excerpt rules, envelope, page checks, cited IDs) until T003 passes.
- [X] T007 Implement `load_sources` and `resolve_run_id` in src/mouse_seizure/writeup.py (research R2); stop with the missing run named (FR-017).
- [X] T008 Write experiments/make_writeup.py with the default mode and `--check` (contracts/cli.md).

## Phase 3: User Story 1 - The answer on one page (P1)

**Independent test**: open docs/index.html alone; check the result, the findings, the
re-evaluation statement and the links.

- [X] T009 [US1] Write docs/index.html: masthead, headline, findings, the per-animal figure slot, the statement that v2 re-evaluates the split, how v2 was built (001–008) and the pages; with markers for `facts`, `headline`, `findings` and `fig-per-animal` (FR-004–FR-006).
- [X] T010 [US1] Build the `facts`, `headline` and `findings` blocks in src/mouse_seizure/writeup.py (research R9; the wording follows the p-values).

## Phase 4: User Story 2 - Every number, with its evidence (P1)

**Independent test**: each number on docs/results.html is found in its cited run; development is labelled selected maxima; burden appears in development only.

- [X] T011 [US2] Write docs/results.html: sections for side by side, development burden, test comparisons, development comparisons, post-processing, seed spread, excerpt and context, with markers (FR-009–FR-012).
- [X] T012 [US2] Build the `side-by-side`, `burden`, `comparisons-test`, `comparisons-dev`, `seed-spread` and `context` blocks in src/mouse_seizure/writeup.py.

## Phase 5: User Story 3 - How a recording becomes a seizure count (P2)

**Independent test**: read docs/pipeline.html alone; each step is in order, with its values.

- [X] T013 [US3] Write docs/pipeline.html: data, signal chain, CatBoost windows and features, U-Net trace bins, trace, event formation, scoring, LOAO and the two stages, and the safeguards; with markers for `fig-event-formation`, `scoring-table` and `frozen-settings` (FR-007).
- [X] T014 [US3] Build the `scoring-table` and `frozen-settings` blocks, and the `fig-event-formation` figure, in src/mouse_seizure/writeup.py (FR-008; research R3).

## Phase 6: User Story 4 - Pictures of the result (P2)

**Independent test**: regenerate twice and confirm the pages are byte-identical; plotted values match results.parquet.

- [X] T015 [US4] Build the figures `fig-per-animal`, `fig-dev-test`, `fig-postprocessing` and `fig-test-excerpt` in src/mouse_seizure/writeup.py (FR-014, FR-015; research R3, R5). Check the excerpt's re-formed events against the logged `events.parquet`.
- [X] T016 [US4] Run `uv run python experiments/make_writeup.py` twice; the second run reports every page unchanged (SC-003).

## Phase 7: User Story 5 - The pages stay correct (P3)

- [X] T017 [US5] Add the navigation bar and status line to docs/metrics.html and docs/search-strategy.html; confirm with `git diff` that nothing else changed (FR-003, SC-007).
- [X] T018 [US5] Run `uv run python experiments/make_writeup.py --check`: exit 0, all cited run IDs resolve (SC-002).
- [X] T019 [US5] Render each page in a headless browser and inspect it (layout, figures, light theme).

## Phase 8: Polish

- [X] T020 Update README.md: status complete, a link to docs/index.html, and the `make_writeup.py` commands (FR-025).
- [X] T021 Read every page against FR-018–FR-022 and SC-005/SC-006: metric jobs, κ wording, no cross-family AUPRC, no test burden, no asserted cause, glossary terms.
- [X] T022 Run `ruff check --fix && ruff format` and `uv run pytest`.

## Dependencies

- T001, T002 → pages (T009, T011, T013).
- T003, T004 → T005, T006 → T007 → T008 → T010, T012, T014, T015.
- T009 + T010, T011 + T012, T013 + T014, T015 → T016 → T018, T019 → T021 → T022.
- T017 is independent of the generator.

## Parallel opportunities

- T003 ∥ T004. The three page drafts (T009, T011, T013) do not depend on each other.

## Implementation strategy

- **MVP:** US1 + US2 (index and results, with their tables).
- **Then:** pipeline (US3), figures (US4), checks (US5).
- **No owner checkpoint:** nothing new is computed.
