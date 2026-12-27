"""Generate the write-up's figures and page blocks from the logged runs (feature 009).

    uv run python experiments/make_writeup.py           # write docs/figures/ and docs/*.html blocks
    uv run python experiments/make_writeup.py --check   # change nothing; exit 1 on any problem

The default mode loads every source, builds every figure and block, and writes only if all
of them were built. The README's figure lives in ``docs/figures/``. The HTML pages are kept
locally and are skipped when absent. ``--check`` builds in memory, reports any file that
would change, resolves every run ID cited on the pages present and runs the page checks.
"""

import argparse
import sys

from mlflow.tracking import MlflowClient

from mouse_seizure import config, tracking, writeup


def all_run_ids() -> list[str]:
    tracking.open_experiment(config.FINAL_EXPERIMENT)
    client = MlflowClient()
    out = []
    for exp in client.search_experiments():
        token = None
        while True:
            page = client.search_runs(
                [exp.experiment_id], max_results=5000, page_token=token
            )
            out += [r.info.run_id for r in page]
            token = page.token
            if not token:
                break
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--check", action="store_true", help="change nothing; report problems"
    )
    args = ap.parse_args()

    paths = {name: writeup.DOCS / f"{name}.html" for name in writeup.PAGES}
    paths = {name: p for name, p in paths.items() if p.exists()}
    pages = {name: p.read_text() for name, p in paths.items()}
    try:
        src = writeup.load_sources()
        figures = writeup.build_figures(src)
        new = writeup.apply_blocks(pages, writeup.build_blocks(src)) if pages else {}
    except (FileNotFoundError, KeyError, ValueError) as e:
        print(f"stopped, nothing written: {e}", file=sys.stderr)
        return 1

    problems = 0
    for fname, text in figures.items():
        path = writeup.FIGURES / fname
        changed = not path.exists() or path.read_text() != text
        if args.check:
            print(f"figures/{fname}: {'would change' if changed else 'unchanged'}")
            problems += changed
        else:
            if changed:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text)
            print(f"figures/{fname}: {'changed' if changed else 'unchanged'}")

    for name in paths:
        changed = new[name] != pages[name]
        n = len(writeup.block_names(new[name]))
        if args.check:
            if changed:
                print(f"{name}.html: would change ({n} blocks)")
                problems += 1
            else:
                print(f"{name}.html: unchanged ({n} blocks)")
        else:
            if changed:
                paths[name].write_text(new[name])
            print(f"{name}.html: {'changed' if changed else 'unchanged'} ({n} blocks)")

    if args.check:
        runs = all_run_ids()
        cited = set()
        for name in paths:
            cited |= writeup.cited_run_ids(new[name])
            for p in writeup.check_page(paths[name], config.ROOT):
                print(f"{name}.html: {p}")
                problems += 1
        unresolved = []
        for text in sorted(cited):
            try:
                writeup.resolve_run_id(text, runs)
            except KeyError as e:
                unresolved.append(str(e))
        for u in unresolved:
            print(u)
        problems += len(unresolved)
        print(f"{len(cited)} cited run IDs, {len(unresolved)} unresolved")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
