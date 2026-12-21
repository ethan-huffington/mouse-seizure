# Contract: `mouse_seizure.writeup` and `scoring.false_alarm_events`

## Pure functions (tested without MLflow or data)

| function | contract |
|---|---|
| `replace_block(html, name, content) -> str` | Replaces exactly the text between `<!-- block:name -->` and `<!-- /block:name -->`. Raises `KeyError` if the marker is missing or not unique. |
| `block_names(html) -> list[str]` | Block names in page order. Raises `ValueError` if a marker is opened and not closed. |
| `fmt(x, digits) -> str` | Fixed-decimal formatting; a NaN prints as an en dash. |
| `p_text(p, alpha) -> str` | `"p = 0.002"`, plus an inside-the-noise tag when p ≥ α. |
| `split_excerpt_start(events_ref, false_alarms, duration_s) -> float` | The first `60k` with at least one annotated event and one false alarm overlapping [60k, 60k + 60). Raises `ValueError` if no span qualifies. |
| `formation_excerpt_start(events_ref, n_provisional, n_frozen, duration_s) -> float` | The first `60k` with at least one annotated event where the provisional and frozen counts differ. The counts are callables `(start, stop) -> int`. Raises `ValueError` if no span qualifies. |
| `lower_median_animal(values: dict[str, float]) -> str` | The animal at sorted position ⌈n/2⌉ (1-based), ties broken by animal ID. |
| `envelope(signal, n_cols) -> (lo, hi)` | Per-column min and max over equal splits. |
| `svg_*` builders | Return an SVG string. Deterministic for equal inputs. |
| `check_page(path, root) -> list[str]` | The problems on a page: broken local link, missing stylesheet, missing navigation, placeholder block, unclosed marker, forbidden word, burden in a test-split block. An empty list means pass. |
| `cited_run_ids(html) -> set[str]` | Full IDs and 8-character code-formatted prefixes. |

## Loaders (read MLflow or the cache; used by the script)

| function | contract |
|---|---|
| `load_sources() -> Sources` | Reads every artifact in research R2. Raises with the run's name if any is missing. |
| `resolve_run_id(text) -> str` | Exactly one run across all experiments, or raises. |

## `scoring.false_alarm_events(ref_events, pred_events, duration_s) -> np.ndarray`

The predicted events (as timescoring post-processes them) that timescoring counts as
false positives, under `config.SCORING`. Its length equals `score_recording(...).fp`.
