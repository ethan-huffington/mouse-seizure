"""The U-Net stage-2 search: post-processing chosen inside LOAO (007; contracts/cli.md).

Runs ``stage2_cli.main`` with feature 007's definition: the four U-Net candidates
(``config.UNET_CANDIDATES``) read at their 0.1 s trace width, feature 004's grid and
bridge cap, configuration 27 as the reference, results in experiment ``unet-stage2``, and
the chosen pipeline compared with CatBoost's (reporting only). Flags: ``--force``,
``--rescore``. See ``mouse_seizure.stage2_cli`` for what it does and its exit codes.
"""

import sys

from mouse_seizure import stage2, stage2_cli

if __name__ == "__main__":
    sys.exit(stage2_cli.main(stage2.unet_definition()))
