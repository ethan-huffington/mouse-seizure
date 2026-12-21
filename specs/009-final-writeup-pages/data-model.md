# Data model: Final write-up pages

## Page

| field | meaning |
|---|---|
| `path` | `docs/<name>.html`. One of `index`, `pipeline`, `results`, `metrics` or `search-strategy`. |
| `title` | The `<title>` and `<h1>`. |
| `nav` | The shared navigation bar, with the current page marked `aria-current="page"`. |
| `blocks` | The names of the generated blocks the page holds (see Block). |

**Rules**
- Each page links `style.css`.
- Each `block:` marker that is opened is also closed.
- A block's name is unique across the five pages.

## Block

A generated block sits between `<!-- block:NAME -->` and `<!-- /block:NAME -->`. The
content is everything between the two markers, and generation replaces exactly that.

| name | page | content |
|---|---|---|
| `facts` | index | The data facts as a `<dl class="facts">`. |
| `headline` | index | Tiles for U-Net c27 and CatBoost c26, each with test event sensitivity and false alarms per hour (mean ± SD, n = 10), the development values (selected maxima) and the family p-values. |
| `findings` | index | Four finding cards, each with its evidence line (test, p, n). |
| `fig-per-animal` | index | Figure (a): paired per-test-animal plot. |
| `fig-event-formation` | pipeline | Figure (e): the step-by-step training excerpt. |
| `scoring-table` | pipeline | The rodent-scale scoring values beside the timescoring defaults. |
| `frozen-settings` | pipeline | Each test-split pipeline's post-processing setting. |
| `side-by-side` | results | Every test-split pipeline evaluation: test mean ± SD and development mean. |
| `fig-dev-test` | results | Figure (b). |
| `burden` | results | Development burden error (signed and absolute) for the chosen and untuned pipelines. |
| `comparisons-test` | results | Every 008 comparison row. |
| `comparisons-dev` | results | The development comparisons from 004 and 007 (family, model, post-processing; event-level and burden). |
| `fig-postprocessing` | results | Figure (c). |
| `seed-spread` | results | The seed spread of both chosen pipelines. |
| `fig-test-excerpt` | results | Figure (d). |
| `context` | results | The benchmark (cited), v1's results (context) and compute. |

**Rules**
- A block's content depends only on the logged runs, the manifest and config. Generating
  it twice gives identical bytes.
- Every block that reads a run names that run's ID in its caption or footnote.

## Excerpt

| field | meaning |
|---|---|
| `recording_id`, `animal_id` | The recording the excerpt comes from. |
| `start_s` | A multiple of 60; the excerpt spans [start_s, start_s + 60). |
| `rule` | The sentence printed in the caption (research R3). |

**Rule:** the excerpt is the first span that satisfies its rule. If no span qualifies,
generation fails.

## Cited run

| field | meaning |
|---|---|
| `text` | A run ID as cited: the full 32 hex characters, or an 8-character prefix in code formatting. |
| `run_id` | The single run it resolves to. If it resolves to none, or to more than one, the check fails. |
