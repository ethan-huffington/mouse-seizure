"""Dense 1-D residual U-Net: one seizure probability per sample (feature 005).

v1's recipe, written anew (005 FR-002, research R4). The model reads the prepared 400 Hz
signal (band-passed and z-scored per recording) and needs no windows or features. Its
trace is the per-sample probability averaged into 0.1 s bins, one row per event-grid bin
(research R2), so it enters the shared event formation with ``window_s = TRACE_BIN_S``.

``make_fit_fold`` plugs the model into ``loao.run`` like any other model: each fold it
receives only the training animals' bin tables and looks up their recordings.
"""

import hashlib
import json
import math
import time

import numpy as np
import polars as pl
import torch
from torch import nn
from torch.nn import functional as F

from mouse_seizure import config, prepare
from mouse_seizure.config import UNetParams
from mouse_seizure.loao import CVResult, FitFold, Fold, FoldFit, GroupFold
from mouse_seizure.stage2 import paired_test

# --- model -------------------------------------------------------------------------


class ResidualBlock(nn.Module):
    """Convolution, batch norm, GELU, convolution, batch norm; plus a skip; then GELU."""

    def __init__(self, channels_in: int, channels_out: int, kernel: int) -> None:
        super().__init__()
        pad = kernel // 2
        self.body = nn.Sequential(
            nn.Conv1d(channels_in, channels_out, kernel, padding=pad),
            nn.BatchNorm1d(channels_out),
            nn.GELU(),
            nn.Conv1d(channels_out, channels_out, kernel, padding=pad),
            nn.BatchNorm1d(channels_out),
        )
        self.skip = (
            nn.Identity()
            if channels_in == channels_out
            else nn.Conv1d(channels_in, channels_out, 1)
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.body(x) + self.skip(x))


class UNet1D(nn.Module):
    """Encoder–decoder with skip connections; logits of the same length as the input.

    Each encoder level is a residual block followed by halving (max pool); the bottleneck
    doubles the last width; each decoder level upsamples (transposed convolution),
    concatenates the matching encoder output and applies a residual block. The input
    length must be divisible by ``2 ** len(widths)``.
    """

    def __init__(self, widths: tuple[int, ...], kernel: int) -> None:
        super().__init__()
        self.unit = 2 ** len(widths)
        self.downs = nn.ModuleList()
        channels = 1
        for width in widths:
            self.downs.append(ResidualBlock(channels, width, kernel))
            channels = width
        self.pool = nn.MaxPool1d(2)
        self.bottom = ResidualBlock(channels, channels * 2, kernel)
        channels *= 2
        self.ups = nn.ModuleList()
        self.up_blocks = nn.ModuleList()
        for width in reversed(widths):
            self.ups.append(nn.ConvTranspose1d(channels, width, 2, stride=2))
            self.up_blocks.append(ResidualBlock(width * 2, width, kernel))
            channels = width
        self.head = nn.Conv1d(channels, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] % self.unit:
            raise ValueError(
                f"input length {x.shape[-1]} is not divisible by {self.unit}"
            )
        skips = []
        for block in self.downs:
            x = block(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottom(x)
        for up, block, skip in zip(
            self.ups, self.up_blocks, reversed(skips), strict=True
        ):
            x = block(torch.cat([up(x), skip], dim=1))
        return self.head(x).squeeze(1)


def n_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def dice_bce_loss(
    logits: torch.Tensor, target: torch.Tensor, bce_weight: float, smooth: float
) -> torch.Tensor:
    """``bce_weight`` × cross-entropy + (1 − ``bce_weight``) × soft Dice.

    Dice is computed per segment and averaged. Cross-entropy alone is dominated by the
    ~96% non-seizure samples; Dice rewards overlap with the rare positive class.
    """
    bce = F.binary_cross_entropy_with_logits(logits, target)
    probs = torch.sigmoid(logits)
    intersection = (probs * target).sum(dim=1)
    total = probs.sum(dim=1) + target.sum(dim=1)
    dice = 1.0 - ((2 * intersection + smooth) / (total + smooth)).mean()
    return bce_weight * bce + (1 - bce_weight) * dice


# --- training ----------------------------------------------------------------------


class SegmentSampler:
    """Fixed-length segments from training recordings (research R4).

    Each segment is drawn with probability ``positive_fraction`` to contain an annotated
    event: a recording with events is chosen uniformly, then one of its events, and the
    event's onset is placed uniformly within the segment (clipped to the recording).
    Otherwise a recording is chosen uniformly and the segment starts uniformly at random.
    """

    def __init__(
        self,
        recordings: list,
        segment_n: int,
        positive_fraction: float,
        rng: np.random.Generator,
    ) -> None:
        for r in recordings:
            if r.split != "train":
                raise ValueError(
                    f"only training recordings may be sampled: {r.recording_id}"
                )
            if r.n_samples < segment_n:
                raise ValueError(
                    f"{r.recording_id} is shorter than one segment ({segment_n} samples)"
                )
        if not recordings:
            raise ValueError("no recordings to sample from")
        self.recordings = list(recordings)
        self.recording_ids = [r.recording_id for r in self.recordings]
        self.segment_n = segment_n
        self.positive_fraction = positive_fraction
        self.rng = rng
        self.onsets = [
            np.round(
                np.asarray(r.events, dtype=np.float64).reshape(-1, 2)[:, 0]
                * config.TARGET_FS
            ).astype(np.int64)
            for r in self.recordings
        ]
        self.with_events = [i for i, o in enumerate(self.onsets) if len(o)]

    def _start(self) -> tuple[int, int]:
        rng = self.rng
        if self.with_events and rng.random() < self.positive_fraction:
            i = self.with_events[rng.integers(len(self.with_events))]
            onset = self.onsets[i][rng.integers(len(self.onsets[i]))]
            limit = self.recordings[i].n_samples - self.segment_n
            start = int(np.clip(onset - rng.integers(self.segment_n), 0, limit))
        else:
            i = int(rng.integers(len(self.recordings)))
            limit = self.recordings[i].n_samples - self.segment_n
            start = int(rng.integers(limit + 1))
        return i, start

    def draw(self, batch: int) -> tuple[np.ndarray, np.ndarray]:
        """``(x, y)``, both float32 ``(batch, segment_n)``: signal and annotation mask."""
        x = np.empty((batch, self.segment_n), dtype=np.float32)
        y = np.empty((batch, self.segment_n), dtype=np.float32)
        for b in range(batch):
            i, start = self._start()
            rec = self.recordings[i]
            x[b] = rec.signal[start : start + self.segment_n]
            y[b] = rec.mask[start : start + self.segment_n]
        return x, y


def train(
    model: UNet1D, sampler: SegmentSampler, params: UNetParams, device: torch.device
) -> pl.DataFrame:
    """``params.steps`` AdamW steps on a one-cycle schedule; returns the training record.

    The loss is summed on the device and read every ``log_every`` steps, so the GPU is
    not stalled each step. Raises ``FloatingPointError`` if a logged loss is not finite.
    """
    model.train()
    opt = torch.optim.AdamW(
        model.parameters(), lr=params.max_lr, weight_decay=params.weight_decay
    )
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=params.max_lr, total_steps=params.steps
    )
    rows, total, since = [], torch.zeros((), device=device), 0
    for step in range(1, params.steps + 1):
        x, y = sampler.draw(params.batch_size)
        xb = torch.from_numpy(x).unsqueeze(1).to(device)
        yb = torch.from_numpy(y).to(device)
        loss = dice_bce_loss(model(xb), yb, params.bce_weight, params.dice_smooth)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        lr = sched.get_last_lr()[0]
        sched.step()
        total += loss.detach()
        since += 1
        if step % params.log_every == 0 or step == params.steps:
            mean = total.item() / since
            if not math.isfinite(mean):
                raise FloatingPointError(
                    f"non-finite training loss in steps {step - since + 1}–{step}"
                )
            rows.append({"step": step, "loss": mean, "lr": lr})
            total, since = torch.zeros((), device=device), 0
    return pl.DataFrame(
        rows, schema={"step": pl.Int64, "loss": pl.Float64, "lr": pl.Float64}
    )


# --- prediction and bins -----------------------------------------------------------


@torch.no_grad()
def predict_samples(
    model: UNet1D, signal: np.ndarray, params: UNetParams, device: torch.device
) -> np.ndarray:
    """Probability per sample of a whole recording, by overlapping pieces (research R3).

    Pieces of ``piece_n`` samples step by ``piece_n − 2 × margin_n``; only each piece's
    centre is kept. The recording is zero-padded by one margin at the start and to whole
    steps at the end. Away from the recording's ends this equals one pass over the whole
    signal, because the margin exceeds the model's receptive half-width.
    """
    model.eval()
    n, m = len(signal), params.margin_n
    step = params.piece_n - 2 * m
    n_pieces = max(1, -(-n // step))
    padded = np.zeros(n_pieces * step + 2 * m, dtype=np.float32)
    padded[m : m + n] = signal
    out = np.empty(n_pieces * step, dtype=np.float32)
    for first in range(0, n_pieces, params.predict_batch):
        last = min(first + params.predict_batch, n_pieces)
        block = np.stack(
            [padded[j * step : j * step + params.piece_n] for j in range(first, last)]
        )
        logits = model(torch.from_numpy(block).unsqueeze(1).to(device))
        p = torch.sigmoid(logits).cpu().numpy()
        out[first * step : last * step] = p[:, m : m + step].reshape(-1)
    return out[:n]


def bin_mean(values: np.ndarray, bin_n: int) -> np.ndarray:
    """Mean of consecutive ``bin_n``-value bins; a partial last bin averages what it has."""
    values = np.asarray(values, dtype=np.float64)
    edges = np.arange(0, len(values), bin_n)
    sums = np.add.reduceat(values, edges)
    sizes = np.diff(np.append(edges, len(values)))
    return sums / sizes


def bin_table(rec) -> pl.DataFrame:
    """One row per 0.1 s bin of a recording (data-model "Bin table").

    A bin's label is 1 when more than half of its samples are annotated.
    """
    n_bins = -(-rec.n_samples // config.TRACE_BIN_N)
    seizure = bin_mean(np.asarray(rec.mask), config.TRACE_BIN_N)
    return pl.DataFrame(
        {
            "recording_id": pl.Series([rec.recording_id] * n_bins, dtype=pl.String),
            "animal_id": pl.Series([rec.animal_id] * n_bins, dtype=pl.String),
            "start_s": np.arange(n_bins) * config.TRACE_BIN_S,
            "label": pl.Series(seizure > 0.5, dtype=pl.Int8),
        }
    )


def pick_device() -> torch.device:
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


# --- the LOAO fold -----------------------------------------------------------------


def fold_seed(seed: int, fold: Fold | GroupFold) -> int:
    """``seed × 1000`` + the first held-out animal's index among the fold's sorted animals.

    For a single-animal fold that is the evaluation animal (feature 005); group folds
    (006 research R2) use their first held-out animal. A fold that holds out no animal
    (008's refit on all training animals) uses the number of animals, an index no
    development fold has (008 research R1).
    """
    animals = sorted({*fold.held_out, *fold.training_animals})
    if not fold.held_out:
        return seed * 1000 + len(animals)
    return seed * 1000 + animals.index(fold.held_out[0])


def make_fit_fold(
    recordings: list,
    *,
    seed: int,
    params: UNetParams = config.UNET,
    device: torch.device | None = None,
) -> FitFold:
    """A ``loao.run`` fold callable that trains a fresh U-Net per fold.

    The callable sees only the training animals' bin tables; it trains on the recordings
    those tables name. Its ``predict`` takes a bin table and returns one mean probability
    per row.
    """
    by_id = {r.recording_id: r for r in recordings}
    device = device or pick_device()

    def fit_fold(fold: Fold, training_tables: dict[str, list[pl.DataFrame]]) -> FoldFit:
        ids = sorted(
            t["recording_id"][0] for group in training_tables.values() for t in group
        )
        s = fold_seed(seed, fold)
        torch.manual_seed(s)
        model = UNet1D(params.widths, params.kernel).to(device)
        sampler = SegmentSampler(
            [by_id[i] for i in ids],
            params.segment_n,
            params.positive_fraction,
            np.random.default_rng(s),
        )
        t0 = time.perf_counter()
        record = train(model, sampler, params, device)
        # ``predict`` adds its time here; loao.run keeps this dict and logs it after the
        # fold's predictions, so the child run carries the total.
        metrics = {
            "final_loss": float(record["loss"][-1]),
            "train_seconds": time.perf_counter() - t0,
            "predict_seconds": 0.0,
            "n_parameters": float(n_parameters(model)),
        }

        def predict(table: pl.DataFrame) -> np.ndarray:
            t = time.perf_counter()
            rec = by_id[table["recording_id"][0]]
            samples = predict_samples(model, np.asarray(rec.signal), params, device)
            p = bin_mean(samples, config.TRACE_BIN_N)
            if len(p) != table.height:
                raise ValueError(
                    f"{rec.recording_id}: {len(p)} bins predicted, table has "
                    f"{table.height} rows"
                )
            metrics["predict_seconds"] += time.perf_counter() - t
            return p

        return FoldFit(
            predict=predict,
            artifacts={"training_record": record},
            params={
                "training_recordings": ",".join(sampler.recording_ids),
                "fold_seed": str(s),
                "device": device.type,
            },
            metrics=metrics,
            model=model,
        )

    return fit_fold


# --- run records ------------------------------------------------------------------


def run_settings(manifest: dict, seed: int, params: UNetParams = config.UNET) -> dict:
    """Every setting that decides a LOAO run's results, and its hash (005 run-record.md).

    For ``config.UNET`` the result is exactly feature 005's, so its settings hash holds.
    """
    totals = prepare.dataset_totals(manifest, "train")
    settings = {
        "model": "unet",
        **{f"unet_{k}": v for k, v in params.as_dict().items()},
        "seed": seed,
        "trace_window_s": config.TRACE_BIN_S,
        "target_fs": config.TARGET_FS,
        "bandpass_low": config.BANDPASS[0],
        "bandpass_high": config.BANDPASS[1],
        "filter_order": config.FILTER_ORDER,
        "notch": "none",
        "label_rule": "majority",
        "threshold": config.THRESHOLD,
        "merge_gap_s": config.MERGE_GAP_S,
        "min_duration_s": config.MIN_DURATION_S,
        "trace_fs": config.TRACE_FS,
        **{f"scoring.{k}": v for k, v in config.SCORING.as_dict().items()},
        "cache_key": manifest["cache_key"],
        "n_animals": totals["animals"],
        "n_recordings": totals["recordings"],
        "train_hours": round(totals["hours"], 3),
    }
    digest = hashlib.sha256(
        json.dumps(settings, sort_keys=True, default=str).encode()
    ).hexdigest()
    return {**settings, "settings_hash": digest}


def print_folds(result: CVResult) -> None:
    """One line per fold: training time, loss, headline metrics, AUPRC vs prevalence."""
    print(
        "\nevaluation_animal  train_min  final_loss  sens    FA/h    event_F1  "
        "sample_F1  AUPRC   prevalence"
    )
    for row in result.per_animal.iter_rows(named=True):
        animal = row["evaluation_animal"]
        fm = result.fold_metrics[animal]
        flag = (
            "" if row["auprc_beats_prevalence"] else "  <- AUPRC <= prevalence (SC-004)"
        )
        print(
            f"{animal:<18} {fm['train_seconds'] / 60:>9.1f}  {fm['final_loss']:>10.4f}"
            f"  {row['event_sensitivity']:.3f}  {row['false_alarms_per_hour']:>6.2f}"
            f"  {row['event_f1']:>8.3f}  {row['sample_f1']:>9.3f}  {row['auprc']:.3f}"
            f"  {row['prevalence']:>10.4f}{flag}"
        )


# --- comparisons -------------------------------------------------------------------


def compare_per_animal(
    a: pl.DataFrame, b: pl.DataFrame, metrics: tuple[str, ...]
) -> pl.DataFrame:
    """Paired Wilcoxon test per metric on two per-animal tables, matched by animal.

    Columns: data-model "Comparison row" except ``comparison`` and the run IDs, which
    the caller adds.
    """
    rows = []
    for metric in metrics:
        va = dict(zip(a["evaluation_animal"], a[metric], strict=True))
        vb = dict(zip(b["evaluation_animal"], b[metric], strict=True))
        test = paired_test(va, vb)
        rows.append(
            {
                "metric": metric,
                **test,
                "max_abs_animal_diff": max(abs(va[k] - vb[k]) for k in va),
            }
        )
    return pl.DataFrame(rows)
