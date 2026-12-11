"""Prepare and validate all recordings (spec US1; contracts/cli.md).

Exit codes: 0 = totals match, 1 = a training total mismatches, 2 = a file cannot be read.
"""

import sys
import time

from mouse_seizure import prepare
from mouse_seizure.windows import window_table

EXPECTED_TRAIN = {"recordings": 40, "animals": 8, "events": 22_570, "hours": 962.2}
HOURS_TOLERANCE = 0.1


def _print_totals(split: str, totals: dict) -> None:
    print(
        f"\n[{split}] recordings={totals['recordings']} animals={totals['animals']} "
        f"hours={totals['hours']:.2f} events={totals['events']} "
        f"truncated_dropped={totals['truncated_dropped']} excluded={totals['excluded']}"
    )


def _mismatches(totals: dict) -> list[str]:
    bad = []
    for name, want in EXPECTED_TRAIN.items():
        got = totals[name]
        ok = abs(got - want) <= HOURS_TOLERANCE if name == "hours" else got == want
        if not ok:
            bad.append(f"{name}: expected {want}, got {got}")
    return bad


def main() -> int:
    t0 = time.perf_counter()
    try:
        manifest = prepare.prepare_all(log=lambda line: print(line, flush=True))
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    print("\nwindow tables")
    for split in ("train", "test"):
        for rec in prepare.load_recordings(split, manifest):
            _, status = window_table(rec)
            print(f"{status:>6}  {rec.recording_id}", flush=True)
            if rec.excluded:
                print(
                    f"        excluded: shorter than one window ({rec.n_samples} samples)"
                )

    for split in ("train", "test"):
        _print_totals(split, prepare.dataset_totals(manifest, split))
    print(f"\nwall time {time.perf_counter() - t0:.0f} s")

    bad = _mismatches(prepare.dataset_totals(manifest, "train"))
    if bad:
        print("\nTRAINING TOTALS MISMATCH:\n  " + "\n  ".join(bad), file=sys.stderr)
        return 1
    print("training totals match SC-001")
    return 0


if __name__ == "__main__":
    sys.exit(main())
