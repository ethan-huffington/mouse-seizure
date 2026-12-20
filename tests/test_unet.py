from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import torch
from conftest import synthetic_recording

from mouse_seizure import config, loao, prepare, unet

CPU = torch.device("cpu")
TINY = config.UNetParams(
    widths=(4, 8),
    kernel=3,
    segment_s=2.0,
    batch_size=4,
    steps=6,
    piece_n=256,
    margin_n=64,
    predict_batch=8,
    log_every=2,
)
TRAIN_IDS = [f"train_M{i}" for i in (1, 2, 3, 4, 5, 6, 8, 9)]


def _fake_recording(
    n: int, events_s: list[tuple[float, float]], **kw
) -> SimpleNamespace:
    mask = np.zeros(n, dtype=np.uint8)
    for on, off in events_s:
        mask[round(on * 400) : round(off * 400)] = 1
    rng = np.random.default_rng(kw.pop("seed", 0))
    return SimpleNamespace(
        recording_id=kw.pop("recording_id", "Day1_M1"),
        animal_id=kw.pop("animal_id", "train_M1"),
        split=kw.pop("split", "train"),
        n_samples=n,
        duration_s=n / 400,
        signal=rng.normal(size=n).astype(np.float32),
        mask=mask,
        events=np.array(events_s, dtype=np.float64).reshape(-1, 2),
    )


# --- model and loss ----------------------------------------------------------------


def test_default_model_size_and_shape() -> None:
    model = unet.UNet1D(config.UNET.widths, config.UNET.kernel)
    assert unet.n_parameters(model) == 1_944_513
    assert model(torch.zeros(2, 1, 1024)).shape == (2, 1024)


def test_length_must_divide_by_pooling() -> None:
    model = unet.UNet1D((4, 8), 3)
    with pytest.raises(ValueError, match="divisible by 4"):
        model(torch.zeros(1, 1, 30))


def test_dice_bce_loss_by_hand() -> None:
    logits = torch.tensor([[0.0, 2.0, -1.0, 1.0]])
    target = torch.tensor([[0.0, 1.0, 0.0, 1.0]])
    p = torch.sigmoid(logits)
    bce = -(target * p.log() + (1 - target) * (1 - p).log()).mean()
    dice = 1 - (2 * (p * target).sum() + 1) / (p.sum() + target.sum() + 1)
    got = unet.dice_bce_loss(logits, target, 0.5, 1.0)
    assert got.item() == pytest.approx((0.5 * bce + 0.5 * dice).item(), rel=1e-6)


def test_dice_bce_loss_near_zero_when_confident_and_right() -> None:
    target = torch.tensor([[0.0, 1.0, 1.0, 0.0]])
    logits = (target * 2 - 1) * 30
    assert unet.dice_bce_loss(logits, target, 0.5, 1.0).item() < 1e-6


# --- prediction and bins -----------------------------------------------------------


@pytest.mark.parametrize("n", [3000, 4096, 777])
def test_piecewise_prediction_equals_one_pass_away_from_the_ends(n: int) -> None:
    torch.manual_seed(0)
    model = unet.UNet1D(TINY.widths, TINY.kernel).eval()
    signal = np.random.default_rng(1).normal(size=n).astype(np.float32)
    got = unet.predict_samples(model, signal, TINY, CPU)
    assert got.shape == (n,) and got.dtype == np.float32
    padded = np.zeros(-(-n // 4) * 4, dtype=np.float32)
    padded[:n] = signal
    with torch.no_grad():
        whole = torch.sigmoid(model(torch.from_numpy(padded)[None, None]))[
            0, :n
        ].numpy()
    m = TINY.margin_n
    assert np.allclose(got[m:-m], whole[m:-m], atol=1e-5)


def test_bin_mean_with_partial_last_bin() -> None:
    v = np.arange(10, dtype=np.float32)
    assert np.allclose(unet.bin_mean(v, 4), [1.5, 5.5, 8.5])
    assert np.allclose(unet.bin_mean(v, 5), [2.0, 7.0])


def test_bin_table_rows_and_majority_labels() -> None:
    rec = _fake_recording(1000, [])  # 25 bins of 40 samples
    rec.mask[40:61] = 1  # bin 1: 21 of 40 annotated -> 1
    rec.mask[80:100] = 1  # bin 2: 20 of 40 -> 0 (strict majority)
    t = unet.bin_table(rec)
    assert t.columns == ["recording_id", "animal_id", "start_s", "label"]
    assert t.height == 25
    assert t["label"].to_list()[:4] == [0, 1, 0, 0]
    assert t["start_s"][3] == pytest.approx(0.3)

    partial = _fake_recording(1030, [])  # 25 full bins + 30 samples
    partial.mask[1010:] = 1  # 20 of the last 30 -> 1
    t = unet.bin_table(partial)
    assert t.height == 26
    assert t["label"][-1] == 1


# --- sampler -----------------------------------------------------------------------


def test_sampler_refuses_test_split_and_short_recordings() -> None:
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="training recordings"):
        unet.SegmentSampler([_fake_recording(4000, [], split="test")], 800, 0.5, rng)
    with pytest.raises(ValueError, match="shorter"):
        unet.SegmentSampler([_fake_recording(500, [])], 800, 0.5, rng)


def test_sampler_positive_draws_contain_events() -> None:
    rec = _fake_recording(400 * 600, [(100.0, 105.0), (400.0, 402.0)])
    sampler = unet.SegmentSampler([rec], 800, 1.0, np.random.default_rng(0))
    _, y = sampler.draw(200)
    assert (y.max(axis=1) == 1).all()


def test_sampler_half_positive_and_seeded() -> None:
    rec = _fake_recording(400 * 3600, [(1000.0, 1004.0)])
    a = unet.SegmentSampler([rec], 800, 0.5, np.random.default_rng(3))
    _, y = a.draw(2000)
    share = (y.max(axis=1) == 1).mean()
    assert 0.45 < share < 0.55
    b = unet.SegmentSampler([rec], 800, 0.5, np.random.default_rng(3))
    c = unet.SegmentSampler([rec], 800, 0.5, np.random.default_rng(3))
    assert np.array_equal(b.draw(8)[0], c.draw(8)[0])


def test_train_record_and_divergence() -> None:
    torch.manual_seed(0)
    rec = _fake_recording(400 * 60, [(20.0, 26.0)])
    sampler = unet.SegmentSampler([rec], TINY.segment_n, 0.5, np.random.default_rng(0))
    record = unet.train(unet.UNet1D(TINY.widths, TINY.kernel), sampler, TINY, CPU)
    assert record["step"].to_list() == [2, 4, 6]
    assert record["loss"].is_finite().all()

    rec.signal[:] = np.nan
    with pytest.raises(FloatingPointError, match="steps 1–2"):
        unet.train(unet.UNet1D(TINY.widths, TINY.kernel), sampler, TINY, CPU)


# --- the LOAO fold -----------------------------------------------------------------


@pytest.fixture
def animals(tmp_dirs, write_mat):
    for k, i in enumerate((1, 2, 3, 4, 5, 6, 8, 9)):
        x, m = synthetic_recording(30, 1000, [(10.0, 14.0)], seed=k)
        write_mat(tmp_dirs["RAW_DIR"] / f"Day1_M{i}.mat", x, m, 1000.0)
    prepare.prepare_all()
    return prepare.load_recordings("train")


def _run(recs, seed: int) -> loao.CVResult:
    tables = {r.recording_id: unet.bin_table(r) for r in recs}
    fit = unet.make_fit_fold(recs, seed=seed, params=TINY, device=CPU)
    return loao.run(recs, tables, fit, window_s=config.TRACE_BIN_S)


def test_unet_loao_end_to_end(animals) -> None:
    a = _run(animals, seed=0)
    assert sorted(a.traces) == TRAIN_IDS
    for animal, trace in a.traces.items():
        assert trace.height == 300  # 30 s in 0.1 s bins
        assert trace["animal_id"].unique().to_list() == [animal]
        assert trace["probability"].is_between(0, 1).all()
    for fold in a.folds:
        p = a.fold_params[fold.evaluation_animal]
        drawn = p["training_recordings"].split(",")
        assert len(drawn) == 7
        assert all(f"_{fold.evaluation_animal[6:]}" not in r for r in drawn)  # SC-002
        assert a.fold_artifacts[fold.evaluation_animal]["training_record"].height == 3
        assert a.fold_metrics[fold.evaluation_animal]["predict_seconds"] > 0

    b = _run(animals, seed=0)
    for animal in TRAIN_IDS:  # SC-003
        assert a.traces[animal].equals(b.traces[animal])
    c = _run(animals, seed=1)
    assert not a.traces["train_M1"].equals(c.traces["train_M1"])


def test_fold_seed_depends_on_seed_and_animal() -> None:
    folds = loao.folds(TRAIN_IDS)
    seeds = {unet.fold_seed(s, f) for s in (0, 1) for f in folds}
    assert len(seeds) == 16
    assert unet.fold_seed(1, folds[2]) == 1002


# --- comparisons -------------------------------------------------------------------


def test_compare_per_animal_matches_by_animal() -> None:
    a = pl.DataFrame({"evaluation_animal": ["x", "y", "z"], "m": [1.0, 2.0, 3.0]})
    b = pl.DataFrame({"evaluation_animal": ["z", "x", "y"], "m": [2.0, 0.5, 2.5]})
    t = unet.compare_per_animal(a, b, ("m",))
    row = t.row(0, named=True)
    assert row["metric"] == "m"
    assert row["mean_diff"] == pytest.approx((0.5 - 0.5 + 1.0) / 3)
    assert row["max_abs_animal_diff"] == pytest.approx(1.0)
    assert 0 <= row["p"] <= 1
    with pytest.raises(ValueError, match="same animals"):
        unet.compare_per_animal(a, b.head(2), ("m",))


@pytest.mark.parametrize(
    ("widths", "kernel"), [((4, 8), 3), ((4, 8, 16), 5), ((4,), 9)]
)
def test_receptive_bound_holds(widths: tuple[int, ...], kernel: int) -> None:
    # 006 research R4: perturbing one input sample changes no output beyond the bound.
    params = config.UNetParams(
        widths=widths, kernel=kernel, segment_s=2.0, piece_n=512, margin_n=128
    )
    torch.manual_seed(0)
    model = unet.UNet1D(widths, kernel).eval()
    x = torch.randn(1, 1, 512)
    reach = 0
    for j in (200, 201, 203, 255):
        y = x.clone()
        y[0, 0, j] += 10.0
        with torch.no_grad():
            changed = (model(y) - model(x)).abs()[0] > 1e-6
        idx = torch.nonzero(changed).flatten()
        reach = max(reach, int((idx - j).abs().max()))
    assert reach <= params.receptive_half_n
    assert reach >= params.receptive_half_n // 3  # the bound is not wildly loose


def test_margin_below_receptive_reach_is_refused() -> None:
    with pytest.raises(ValueError, match="receptive"):
        config.UNetParams(widths=(16, 32, 64, 128, 256), kernel=15)
