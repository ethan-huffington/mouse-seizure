"""The single settings module. No stage sets a parameter at a call site.

Every value is fixed by the constitution (Principle VI) or carried over from v1, where it
was measured against the annotations. See specs/001-e2e-skeleton/research.md.
"""

from dataclasses import asdict, dataclass, replace
from itertools import pairwise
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


# --- 004: CatBoost stage-2 search ---------------------------------------------------


@dataclass(frozen=True)
class Stage2Params:
    """The stage-2 search over post-processing settings (004 research R4, R8, R9).

    The grid is the same for every candidate and fold and never adapts to scores (FR-007).
    Thresholds are denser above 0.8 because the tuned models' seizure windows sit near
    0.94. Widened on 2026-12-18 (FR-004a, research R4a) after the first run's choices sat
    at the edges of the onset, smoothing, merge-gap and minimum-duration ranges.
    """

    experiment: str = "catboost-stage2"
    onsets: tuple[float, ...] = (
        0.10,
        0.15,
        0.20,
        0.25,
        0.30,
        0.40,
        0.50,
        0.60,
        0.70,
        0.80,
        0.85,
        0.90,
        0.93,
        0.95,
        0.97,
        0.99,
    )
    drops: tuple[float, ...] = (0.0, 0.1, 0.2, 0.3)
    """Onset minus continuation threshold; 0 is a single threshold."""
    min_continuation: float = 0.10
    """(onset, drop) pairs whose continuation falls below this are skipped."""
    smooth_s: tuple[float, ...] = (0.0, 1.0, 2.0, 3.0, 4.0)
    merge_gap_s: tuple[float, ...] = (0.5, 1.0, 2.0, 3.0, 4.0, 6.0)
    """Not below 0.5 s: the scorer already treats closer events as one."""
    min_duration_s: tuple[float, ...] = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0)
    bridge_cap_s: float = 2.0
    """Longest gap a selectable setting may bridge (FR-004b, research R4b). A setting
    bridges ``max(merge_gap_s, smooth_s / 2)``: the merge gap joins events directly, and a
    median filter of width w fills dips shorter than w / 2. Every setting is scored; one
    that bridges more is never chosen, because the scorer credits one detection spanning
    several annotated events with all of them, so event F1 rewards merging that
    undercounts seizures. 4.2% of annotated inter-event gaps are shorter than 2 s."""
    alpha: float = 0.05
    """Significance level of the selection rule and of "inside the noise" (FR-013)."""
    reference: str = "c26"
    """The candidate every other is tested against (owner's decision, 2026-12-18)."""

    def as_dict(self) -> dict:
        return asdict(self)


STAGE2 = Stage2Params()


@dataclass(frozen=True)
class Candidate:
    """A model whose out-of-fold traces enter stage 2 (004 data-model "Candidate")."""

    name: str
    run_id: str
    """Its 8-fold LOAO parent run, which holds the traces."""
    configuration: int | None
    """Stage-1 configuration number; None for feature 002's untuned run."""
    search_auprc: float
    """Stage-1 search score (the untuned model's is the defaults configuration's)."""
    auprc_rank: int | None
    """Rank among the 25 completed stage-1 configurations."""
    class_weights: str
    model: str = "catboost"
    """Model family, ``"catboost"`` or ``"unet"``: decides the trace width when the run does
    not record one (007 research R1)."""


CANDIDATES: tuple[Candidate, ...] = (
    Candidate("c26", "5620feb8bdf040a9bf4deaf5ef61b02a", 26, 0.7611, 1, "SqrtBalanced"),
    Candidate("c25", "13c71b626be541b8957c24ae188f0be3", 25, 0.7610, 2, "SqrtBalanced"),
    Candidate("c27", "31821f0a76774303a8ec052ea1d23613", 27, 0.7610, 3, "SqrtBalanced"),
    Candidate("c21", "319b16db92054f5e8a98788eef7808ca", 21, 0.7584, 16, "None"),
    Candidate(
        "untuned", "b2ed33ac18634e498775ec43d2f7f880", None, 0.7487, None, "None"
    ),
)
"""The five stage-2 candidates (owner's decisions, 2026-12-18): 003's top 3 by AUPRC,
configuration 21 (the best unweighted one, added for its class weighting, FR-001a) and
feature 002's untuned run (to measure what tuning got us). Order: tuned candidates by
AUPRC, then untuned."""


# --- 005: U-Net LOAO baseline -------------------------------------------------------

UNET_EXPERIMENT = "unet-loao"
"""MLflow experiment for U-Net LOAO runs and their comparisons."""
TRACE_BIN_S = 0.1
"""Width of one U-Net trace row, s: one event-grid bin (``1 / TRACE_FS``)."""
TRACE_BIN_N = round(TARGET_FS * TRACE_BIN_S)
"""Samples per U-Net trace row (40)."""


@dataclass(frozen=True)
class UNetParams:
    """The U-Net and its training (005 data-model "UNetParams").

    The defaults are v1's recipe, fixed before any v2 run (005 FR-002); the U-Net's
    stage-1 search will vary them.
    """

    widths: tuple[int, ...] = (16, 32, 64, 128)
    """Encoder channel widths, one per level; the bottleneck is twice the last."""
    kernel: int = 9
    """Convolution kernel, samples."""
    segment_s: float = 20.0
    """Training segment length, s."""
    positive_fraction: float = 0.5
    """Share of segments drawn to contain an annotated event."""
    batch_size: int = 16
    steps: int = 2500
    """Training steps per fold. No early stopping (005 FR-003)."""
    max_lr: float = 2e-3
    """Peak of the one-cycle learning-rate schedule."""
    weight_decay: float = 1e-4
    """AdamW weight decay."""
    bce_weight: float = 0.5
    """Loss = bce_weight × cross-entropy + (1 − bce_weight) × soft Dice."""
    dice_smooth: float = 1.0
    piece_n: int = 8192
    """Prediction piece, samples (005 research R3)."""
    margin_n: int = 1024
    """Samples discarded at each side of a prediction piece."""
    predict_batch: int = 32
    """Pieces per forward pass at prediction."""
    log_every: int = 25
    """Steps between training-record rows."""

    def __post_init__(self) -> None:
        w = self.widths
        if not w or any(b <= a for a, b in pairwise(w)) or w[0] < 1:
            raise ValueError(f"widths must be positive and increasing, got {w}")
        if self.kernel < 1 or self.kernel % 2 == 0:
            raise ValueError(f"kernel must be odd, got {self.kernel}")
        if not 0 <= self.positive_fraction <= 1:
            raise ValueError(
                f"positive_fraction must be in [0, 1], got {self.positive_fraction}"
            )
        if not 0 < self.bce_weight <= 1:
            raise ValueError(f"bce_weight must be in (0, 1], got {self.bce_weight}")
        unit = 2 ** len(w)
        if self.piece_n % unit:
            raise ValueError(f"piece_n must be divisible by {unit}, got {self.piece_n}")
        if not 0 <= 2 * self.margin_n < self.piece_n or self.margin_n % unit:
            raise ValueError(
                f"margin_n must be a multiple of {unit} with 0 <= 2 × margin_n < "
                f"piece_n, got {self.margin_n}"
            )
        if self.margin_n < self.receptive_half_n:
            raise ValueError(
                f"margin_n ({self.margin_n}) is below the receptive half-width "
                f"({self.receptive_half_n} samples) of widths {w}, kernel {self.kernel}"
            )
        if self.segment_n % unit:
            raise ValueError(
                f"segment samples ({self.segment_n}) must be divisible by {unit}"
            )
        for name in ("batch_size", "steps", "predict_batch", "log_every"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1, got {getattr(self, name)}")

    @property
    def segment_n(self) -> int:
        return round(self.segment_s * TARGET_FS)

    @property
    def receptive_half_n(self) -> int:
        """Upper bound on how far, in samples, an input can influence an output (006 R4).

        Two kernel-``k`` convolutions per level at strides 1 … 2^L (encoder, bottleneck,
        decoder) and one pooling per encoder level give a receptive field of
        ``2(k−1)(2(2^L − 1) + 2^L) + 2^L`` samples; half of it plus ``2^L`` for pooling
        alignment bounds the reach on either side.
        """
        levels = 2 ** len(self.widths)
        span = 2 * (self.kernel - 1) * (2 * (levels - 1) + levels) + levels
        return span // 2 + 1 + levels

    def as_dict(self) -> dict[str, str | int | float]:
        """Logged parameters, tuples joined as strings."""
        return {
            k: ",".join(map(str, v)) if isinstance(v, tuple) else v
            for k, v in asdict(self).items()
        }


UNET = UNetParams()


# --- 006: U-Net stage-1 search -------------------------------------------------------

UNET_STAGE1 = Stage1Params(
    study_name="unet-stage1",
    experiment="unet-stage1",
    group_size=2,
    max_configurations=40,
    max_hours=14.0,
    chunk_hours=6.0,
    prune_n_startup=5,
    prune_at_fold=2,
    sampler_seed=0,
    n_final=3,
)
"""The U-Net search's budget (006 FR-007): 40 configurations or 14 h, chunks of at most
6 h, so the U-Net stays within the constitution's 24 h with the finals."""

UNET_SPACE: tuple[SearchDim, ...] = (
    SearchDim(
        "widths",
        "categorical",
        choices=("8,16,32,64", "16,32,64,128", "24,48,96,192", "16,32,64,128,256"),
    ),
    SearchDim("kernel", "categorical", choices=(5, 7, 9, 11, 15)),
    SearchDim("steps", "int", 1000, 4000, log=True),
    SearchDim("max_lr", "float", 5e-4, 5e-3, log=True),
    SearchDim("bce_weight", "float", 0.2, 1.0),
    SearchDim("positive_fraction", "float", 0.25, 0.75),
    SearchDim("segment_s", "categorical", choices=(10.0, 20.0, 40.0)),
)
"""006 research R3. 32-channel bases are excluded for cost (3–4× v1's step time)."""

BATCH_SIGNAL_S = 320.0
"""Signal per training batch, s: ``batch_size = BATCH_SIGNAL_S / segment_s`` (006 R3), so
segment length changes context, not compute. v1's recipe: 16 × 20 s."""

UNET_SEARCH_BASE = UNetParams(piece_n=16384, margin_n=2048)
"""What every searched configuration and final starts from: v1's recipe with prediction
pieces wide enough for the deepest, widest-kernel model in the space (006 R4)."""

UNET_UNLOGGED_HOURS = 0.4
"""GPU time of feature 005 not in any MLflow run (smoke tests, the reproduction check)."""


# --- 007: U-Net stage-2 search ------------------------------------------------------

UNET_STAGE2 = replace(STAGE2, experiment="unet-stage2", reference="c27")
"""Feature 004's grid, bridge cap and alpha unchanged (FR-004, FR-005), so the grid and
selection hashes equal CatBoost's; configuration 27, the 006 AUPRC rank 1, is the
reference (FR-010)."""

UNET_CANDIDATES: tuple[Candidate, ...] = (
    Candidate("c27", "eb9be498261b4180b8c3b707b46a39d7", 27, 0.8697, 1, "n/a", "unet"),
    Candidate("c6", "21141b73326d4623b489776e0bf345b6", 6, 0.8693, 2, "n/a", "unet"),
    Candidate("c18", "8dd383f82d6149a29d11bb550fa31e6a", 18, 0.8312, 3, "n/a", "unet"),
    Candidate(
        "untuned", "ff8b2e5409c64218b0f61e025f4722ef", None, 0.7741, None, "n/a", "unet"
    ),
)
"""The four U-Net stage-2 candidates (007 FR-001): 006's three final runs by search AUPRC
(rank among 18 completed configurations) and feature 005's untuned run, seed 0, whose
search score is 006's configuration 0."""

CATBOOST_STAGE2_SUMMARY = "57893aad8b034010b75610bd9bc8b35b"
"""Feature 004's stage-2 summary run: CatBoost's chosen pipeline (c26), the other side of
007's cross-model comparison (FR-015)."""


# --- 008: test-split evaluation -----------------------------------------------------


@dataclass(frozen=True)
class FinalRecipe:
    """One frozen model recipe to refit on all 8 training animals (008 data-model Recipe)."""

    name: str
    family: str
    """``catboost`` or ``unet``."""
    source_run_id: str
    """The development LOAO run whose logged params are refit."""
    stage2_run_id: str
    """The stage-2 candidate run: frozen setting, fold choices, nested results."""
    tuned: bool
    """A chosen model: also evaluated at the provisional setting and at extra seeds."""
    seeds: tuple[int, ...]


FINAL_RECIPES: tuple[FinalRecipe, ...] = (
    FinalRecipe(
        "catboost-c26",
        "catboost",
        "5620feb8bdf040a9bf4deaf5ef61b02a",
        "40043f761e1244669cbc51cedd39aff8",
        True,
        (0, 1, 2),
    ),
    FinalRecipe(
        "catboost-untuned",
        "catboost",
        "b2ed33ac18634e498775ec43d2f7f880",
        "dfa9ee32a3514fae8bf2c70a0aec4ebd",
        False,
        (0,),
    ),
    FinalRecipe(
        "unet-c27",
        "unet",
        "eb9be498261b4180b8c3b707b46a39d7",
        "9ad7620c40074c9899151e0ecfa91e65",
        True,
        (0, 1, 2),
    ),
    FinalRecipe(
        "unet-untuned",
        "unet",
        "ff8b2e5409c64218b0f61e025f4722ef",
        "b42d9f747d3c49f2a12bff4761b34ee3",
        False,
        (0,),
    ),
)
"""The chosen pipelines of 004 (c26) and 007 (c27), and each family's untuned model
(008 FR-001, FR-002). Seed 0 is every pipeline's result; seeds 1 and 2 are spread."""

FINAL_EXPERIMENT = "test-split"
FINAL_REHEARSAL_FOLD = "train_M1"
"""The training fold the rehearsal reproduces (008 research R4; 006 used it too)."""
FINAL_ALPHA = 0.05

FINAL_BENCHMARK = {
    "source": "arXiv:2601.00459, as cited by v1; published, not computed here",
    "AugUNet1D": {"sample_f1": 0.90, "sample_precision": 0.91, "sample_recall": 0.90},
    "Twin Peaks": {"sample_precision": 0.67, "sample_recall": 0.81},
}
"""Published sample-level numbers on this test split (008 research R9)."""

V1_TEST = {
    "source": "v1 README (tag v1-complete); v1's pipelines and scoring",
    "feature pipeline": {"event_f1": 0.622, "false_alarms_per_hour": 36.3},
    "U-Net": {"event_f1": 0.912, "false_alarms_per_hour": 5.4},
}
"""v1's single evaluation of this split, shown as context (Principle II)."""


# --- 009: final write-up pages -------------------------------------------------------

WRITEUP_STAGE2_SUMMARIES = {
    "catboost": "57893aad8b034010b75610bd9bc8b35b",
    "unet": "202624107f12418692eec3a87967f4a1",
}
"""The stage-2 summary runs of 004 (CatBoost) and 007 (U-Net, with the cross-model
comparison): development 2 × 2 tables and comparisons."""

FINAL_REHEARSAL_UNET_HOURS = 0.415
"""U-Net time of the 008 rehearsal (18.2 + 6.7 min), measured in
artifacts/logs/final_rehearsal.log and recorded in 008 research R8; not an MLflow run."""
