"""The single settings module. No stage sets a parameter at a call site.

Every value is fixed by the constitution (Principle VI) or carried over from v1, where it
was measured against the annotations. See specs/001-e2e-skeleton/research.md.
"""

from dataclasses import asdict, dataclass
from pathlib import Path


def project_root() -> Path:
    """The directory holding ``pyproject.toml``, found from this file, not the cwd."""
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    raise RuntimeError(f"pyproject.toml not found above {__file__}")


ROOT = project_root()
RAW_DIR = ROOT / "data" / "raw"
"""Zenodo ``.mat`` files, downloaded in v1."""
PREPARED_DIR = ROOT / "data" / "interim" / "prepared"
"""Prepared-recording cache: signal and mask ``.npy`` plus ``manifest.json``."""
WINDOWS_DIR = ROOT / "data" / "interim" / "windows"
"""Window-table cache: one Parquet per recording."""
MLFLOW_DIR = ROOT / "artifacts" / "mlflow"
"""MLflow SQLite store and artifact root (constitution 1.0.1, Tracking)."""

CACHE_FORMAT_VERSION = 1
"""Bump to invalidate every cache when the on-disk format changes."""

# --- Signal chain (Principle VI) -------------------------------------------

TARGET_FS = 400
"""Common rate, Hz. The test split's native rate; training decimates 1000 -> 400 (2/5)."""
BANDPASS = (1.0, 100.0)
"""Band-pass corners, Hz. No notch filter."""
FILTER_ORDER = 4
"""Butterworth order, applied forwards and backwards (zero phase)."""

# --- Windows (v1, research R10) ---------------------------------------------

WINDOW_S = 2.0
"""Window length, s."""
STEP_S = 0.5
"""Step between window starts, s."""
WINDOW_N = round(WINDOW_S * TARGET_FS)
"""Samples per window (800)."""
STEP_N = round(STEP_S * TARGET_FS)
"""Samples per step (200)."""
DESCRIPTORS = ("log_var", "log_line_length", "kurtosis", "rel_power_4_10")
"""Baseline descriptors (research R4). Scaffolding only; FR-009 caps them at five."""
REL_POWER_BAND = (4.0, 10.0)
"""Numerator band of ``rel_power_4_10``, Hz."""
REL_POWER_TOTAL = (1.0, 40.0)
"""Denominator band of ``rel_power_4_10``, Hz."""

# --- Baseline classifier (research R3) --------------------------------------

BASELINE = {"C": 1.0, "class_weight": "balanced", "max_iter": 1000, "random_state": 0}
"""Untuned logistic regression. ``balanced`` keeps the fixed 0.5 threshold reachable."""

# --- Event formation (v1, research R5) --------------------------------------

THRESHOLD = 0.5
"""Trace threshold."""
MERGE_GAP_S = 0.5
"""Runs separated by at most this are merged. 0.86% of annotated pairs are closer."""
MIN_DURATION_S = 1.0
"""Runs shorter than this (after merging) are dropped. Discards 0.02% of true events."""
TRACE_FS = 10
"""Grid for event formation and scoring, Hz. Matches timescoring's internal 10 Hz."""


# --- Scoring (Principle IV) --------------------------------------------------


@dataclass(frozen=True)
class ScoringParams:
    """Rodent-scale overrides for every ``timescoring`` default.

    The defaults (30 s / 60 s tolerances, 90 s merge, 300 s max event) are human-scale
    and inflate every number silently on rodent data.
    """

    toleranceStart: float = 0.5
    toleranceEnd: float = 0.5
    minOverlap: float = 0.0
    maxEventDuration: float = 60.0
    minDurationBetweenEvents: float = 0.5

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


SCORING = ScoringParams()
"""The only scoring parameter set. Nothing accepts scoring parameters as an argument."""


def signal_settings() -> dict:
    """Settings that determine the prepared cache."""
    return {
        "target_fs": TARGET_FS,
        "bandpass": list(BANDPASS),
        "filter_order": FILTER_ORDER,
        "notch": "none",
    }


def window_settings() -> dict:
    """Settings that determine the window-table cache."""
    return {
        "window_s": WINDOW_S,
        "step_s": STEP_S,
        "label_rule": "majority",
        "descriptors": list(DESCRIPTORS),
        "rel_power_band": list(REL_POWER_BAND),
        "rel_power_total": list(REL_POWER_TOTAL),
    }


# --- Feature model (feature 002) ---------------------------------------------

FEATURE_TABLES_DIR = ROOT / "data" / "interim" / "feature_tables"
"""Feature-table cache, one Parquet per training recording. Not ``features/``: v1's cache."""
FEATURES_VERSION = 1
"""Bump whenever any feature definition in ``features.py`` changes."""

CATBOOST = {
    "random_seed": 0,
    "thread_count": -1,
    "verbose": 0,
    "allow_writing_files": False,
}
"""Library defaults, unweighted (owner's decision, 002 FR-010), with a fixed seed."""


@dataclass(frozen=True)
class ScreeningParams:
    """Per-animal tsfresh screening with a vote (002 research R3)."""

    fdr_level: float = 0.05
    min_votes: int = 4
    match_window_s: tuple[float, float] = (10.0, 60.0)
    n_probes: int = 3
    seed: int = 0

    def as_dict(self) -> dict:
        return asdict(self)


SCREENING = ScreeningParams()
"""Locally matched samples, at least 4 of 7 training animals, 3 drift-probe controls."""


def features_settings() -> dict:
    """Settings that determine the feature-table cache."""
    return {"features_version": FEATURES_VERSION, **window_settings()}


# --- Stage-1 search (feature 003) --------------------------------------------

OPTUNA_DIR = ROOT / "artifacts" / "optuna"
"""Optuna SQLite studies (gitignored; never committed)."""


@dataclass(frozen=True)
class Stage1Params:
    """The CatBoost stage-1 search (003 spec FR-001 to FR-012; research R2, R6, R7)."""

    study_name: str = "catboost-stage1"
    experiment: str = "catboost-stage1"
    group_size: int = 2
    """Animals held out together per search fold (owner's decision: 4 folds of 2)."""
    max_configurations: int = 40
    max_hours: float = 12.0
    chunk_hours: float = 8.0
    prune_n_startup: int = 5
    prune_at_fold: int = 2
    sampler_seed: int = 0
    n_final: int = 3
    """Top configurations that get a full 8-fold LOAO run (owner's decision, FR-012)."""

    def as_dict(self) -> dict:
        return asdict(self)


STAGE1 = Stage1Params()


@dataclass(frozen=True)
class SearchDim:
    """One searched CatBoost setting."""

    name: str
    kind: str
    """``int``, ``float`` or ``categorical``."""
    low: float | None = None
    high: float | None = None
    log: bool = False
    choices: tuple = ()

    def as_dict(self) -> dict:
        return asdict(self)


STAGE1_SPACE: tuple[SearchDim, ...] = (
    SearchDim("depth", "int", 4, 10),
    SearchDim("learning_rate", "float", 0.02, 0.3, log=True),
    SearchDim("iterations", "int", 200, 1500, log=True),
    SearchDim("l2_leaf_reg", "float", 1.0, 30.0, log=True),
    SearchDim("random_strength", "float", 0.1, 10.0, log=True),
    SearchDim("subsample", "float", 0.5, 1.0),
    SearchDim(
        "auto_class_weights",
        "categorical",
        choices=("None", "Balanced", "SqrtBalanced"),
    ),
)
"""003 research R4. ``min_data_in_leaf`` is absent: CatBoost ignores it for its default
symmetric trees. ``"None"`` in ``auto_class_weights`` means unweighted."""


def stage1_settings() -> dict:
    """Everything except code and data that the search fingerprint covers (research R7)."""
    return {
        "stage1": STAGE1.as_dict(),
        "space": [d.as_dict() for d in STAGE1_SPACE],
        "screening": SCREENING.as_dict(),
        "catboost": dict(CATBOOST),
        "features_version": FEATURES_VERSION,
    }
