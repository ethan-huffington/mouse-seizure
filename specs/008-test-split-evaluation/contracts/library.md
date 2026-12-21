# Contract: `mouse_seizure.final`

All functions take what they need as arguments; nothing reads the test split unless the
caller passes test recordings.

| function | contract |
|---|---|
| `FinalFold(training_animals)` | a fold with `held_out = ()` and `name = "final"`; accepted by `screen_fold` and both fold fitters |
| `definition(manifest) -> dict` | rebuilds the frozen definition (data-model "Definition") from logged runs and `config`; deterministic; no test data read (only the manifest's recording IDs) |
| `with_hash(defn) -> dict` / `verify_hash(doc) -> bool` | canonical-JSON SHA-256 under key `hash` |
| `write_preregistration(path, defn)` | writes canonical JSON (sorted keys, indent 1, trailing newline) |
| `check_preregistration(path, live) -> list[str]` | problems, empty when: file tracked, identical to `HEAD`, hash verifies, equal to `live`; differences are listed by key path |
| `completed_run(experiment) -> str \| None` | the run tagged `complete = true`, if any |
| `refit(recipe, seed, recordings, tables, fold, *, dev_seed=False) -> FoldFit` | fits through the existing fold fitter; `dev_seed` uses the development seed rule (rehearsal) instead of the final rule |
| `predict(fit, recordings, tables) -> dict[str, pl.DataFrame]` | trace per recording: `recording_id, animal_id, start_s, label, probability` (float32) |
| `score(traces, recordings, setting, window_s) -> (per_animal, events)` | forms events, scores per animal; one row per animal |
| `test_metrics(per_animal) -> pl.DataFrame` | drops burden columns (research R5) |
| `compare(name, a_label, a, b_label, b, metrics) -> pl.DataFrame` | comparison rows (data-model "Comparison row") |
| `seed_spread(per_animal_by_seed) -> pl.DataFrame` | research R7 |
| `rehearse(recipe, recordings, tables, fold_name) -> dict` | data-model "Rehearsal result"; refuses test-split recordings |

Changed: `unet.fold_seed(seed, fold)` returns `seed × 1000 + len(animals)` when the fold
has no held-out animal; unchanged otherwise.
