"""Build or reuse the feature table of every training recording (002 US1; contracts/cli.md).

Exit codes: 0 = every table aligns with its window table and is finite; 1 = a check failed.
"""

import sys
import time

import numpy as np

from mouse_seizure import prepare
from mouse_seizure.features import FEATURE_NAMES, feature_table
from mouse_seizure.windows import window_table

BASE = ["recording_id", "animal_id", "start_s", "label"]


def main() -> int:
    t0 = time.perf_counter()
    manifest = prepare.prepare_all()
    failures, n_windows = [], 0
    recordings = prepare.load_recordings("train", manifest)
    for rec in recordings:
        table, status = feature_table(rec)
        print(f"{status:>6}  {rec.recording_id}  {table.height} windows", flush=True)
        n_windows += table.height
        if not table.select(BASE).equals(window_table(rec)[0].select(BASE)):
            failures.append(f"{rec.recording_id}: not aligned with its window table")
        values = table.select(FEATURE_NAMES).to_numpy()
        bad = [
            FEATURE_NAMES[j] for j in np.flatnonzero(~np.isfinite(values).all(axis=0))
        ]
        if bad:
            failures.append(
                f"{rec.recording_id}: non-finite values in {', '.join(bad)}"
            )

    print(
        f"\nrecordings={len(recordings)} windows={n_windows} "
        f"features={len(FEATURE_NAMES)}  wall time {time.perf_counter() - t0:.0f} s"
    )
    if failures:
        print("CHECK FAILED:\n  " + "\n  ".join(failures), file=sys.stderr)
        return 1
    print("all tables aligned and finite")
    return 0


if __name__ == "__main__":
    sys.exit(main())
