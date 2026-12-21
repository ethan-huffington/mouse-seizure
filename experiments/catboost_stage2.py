"""The CatBoost stage-2 search: post-processing chosen inside LOAO (004; contracts/cli.md).

Runs ``stage2_cli.main`` with feature 004's definition (``config.CANDIDATES``, experiment
``catboost-stage2``). Flags: ``--force`` recomputes even if a summary exists; ``--rescore``
scores every setting again instead of reusing a logged score table. See
``mouse_seizure.stage2_cli`` for what it does and its exit codes.
"""

import sys

from mouse_seizure import stage2, stage2_cli

if __name__ == "__main__":
    sys.exit(stage2_cli.main(stage2.catboost_definition()))
