"""Generate every block of the final write-up pages from the logged runs (feature 009).

    uv run python experiments/make_writeup.py           # write the blocks into docs/*.html
    uv run python experiments/make_writeup.py --check   # change nothing; exit 1 on any problem

The default mode loads every source, builds every block and writes the pages only if all
of them were built. ``--check`` builds in memory, reports any page that would change,
resolves every run ID cited on the five pages and runs the page checks (contracts/cli.md).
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
    pages = {name: p.read_text() for name, p in paths.items()}
    try:
        src = writeup.load_sources()
        blocks = writeup.build_blocks(src)
        new = writeup.apply_blocks(pages, blocks)
    except (FileNotFoundError, KeyError, ValueError) as e:
        print(f"stopped, nothing written: {e}", file=sys.stderr)
        return 1

    problems = 0
    for name in writeup.PAGES:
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
        for name in writeup.PAGES:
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
