"""Data pipeline semantics + end-to-end training on a synthetic swm-format HDF5 file.

Frames and actions are value-encoded by their global row index so that window /
frameskip / reshape off-by-ones show up as wrong numbers, not just wrong shapes.
"""

from __future__ import annotations

import math
import pickle

import h5py
import numpy as np
import pytest
import torch
from hydra import compose, initialize

from wm.data.hdf5 import HDF5TrajectoryDataset, collate_batch, resolve_dataset_path
from wm.data.transforms import IMAGENET_MEAN, IMAGENET_STD, ColumnNormalizer, ImageTransform
from wm.engine.checkpoint import load_checkpoint, load_model_weights
from wm.engine.trainer import build_scheduler, train, warmup_cosine_factor

EP_LEN = [30, 12, 25]  # the 12-step episode is shorter than span = 4 * 5 and must be skipped
NAN_ROWS = [29, 45]  # 29: last step of episode 0 (swm end padding); 45: inside episode 2
H = W = 28
FS, T = 5, 4


@pytest.fixture(scope="module")
def h5_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("data") / "toy.h5"
    n = sum(EP_LEN)
    idx = np.arange(n)
    pixels = np.broadcast_to((idx % 200).astype(np.uint8)[:, None, None, None], (n, H, W, 3))
    action = np.stack([idx, idx + 0.5], axis=1).astype(np.float32)
    action[NAN_ROWS] = np.nan
    proprio = np.stack([idx * 2.0, -idx * 1.0, idx % 7], axis=1).astype(np.float32)
    with h5py.File(path, "w", libver="latest") as f:
        f["pixels"], f["action"], f["proprio"] = pixels, action, proprio
        f["ep_len"] = np.array(EP_LEN, dtype=np.int32)
        f["ep_offset"] = np.concatenate([[0], np.cumsum(EP_LEN)[:-1]]).astype(np.int64)
    return path


def _ds(path, **kw):
    return HDF5TrajectoryDataset(str(path), num_steps=T, frameskip=FS, img_size=H, **kw)


def _decode_frame(x: torch.Tensor) -> torch.Tensor:
    """Invert ImageNet normalization of a [C, H, W] frame back to its uint8 value."""
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return ((x * std + mean) * 255).round()


def test_window_indexing_never_crosses_episodes(h5_path):
    ds = _ds(h5_path)
    span = T * FS
    assert len(ds) == (30 - span + 1) + (25 - span + 1)  # episode 1 (len 12) skipped
    assert set(ds.clip_ep.tolist()) == {0, 2}
    assert ds.action_dim == 10 and ds.raw_action_dim == 2


@pytest.mark.parametrize("idx", [0, 3, 10, 11, 15])
def test_window_values(h5_path, idx):
    ds = _ds(h5_path, proprio_key="proprio")
    item = ds[idx]
    ep = int(ds.clip_ep[idx])
    g0 = int(ds.ep_offset[ep] + ds.clip_start[idx])

    # Observations: raw rows g0, g0+5, g0+10, g0+15.
    assert item["obs"].shape == (T, 3, H, W)
    frames = torch.stack([_decode_frame(f)[0, 0, 0] for f in item["obs"]])
    assert frames.tolist() == [float((g0 + FS * t) % 200) for t in range(T)]

    # Actions: row t = normalized raw actions [g0+5t, g0+5t+5) flattened; last row dropped.
    norm = ds.normalizers["action"]
    assert item["action"].shape == (T - 1, FS * 2)
    for t in range(T - 1):
        raw = range(g0 + FS * t, g0 + FS * (t + 1))
        rows = torch.tensor([[math.nan] * 2 if r in NAN_ROWS else [r, r + 0.5] for r in raw])
        expected = torch.nan_to_num(norm(rows), nan=0.0).reshape(-1)
        torch.testing.assert_close(item["action"][t], expected)

    # Proprio: subsampled like obs, normalized.
    p = torch.tensor([[2.0 * r, -1.0 * r, r % 7] for r in range(g0, g0 + T * FS, FS)])
    torch.testing.assert_close(item["proprio"], ds.normalizers["proprio"](p))


def test_nan_actions_zeroed_after_normalization(h5_path):
    ds = _ds(h5_path)
    # Episode 2 starts at raw row 42; its first window groups rows 42..46 into action[0],
    # so NaN row 45 is action[0, 6:8].
    idx = int(np.flatnonzero((ds.clip_ep == 2) & (ds.clip_start == 0))[0])
    a = ds[idx]["action"]
    assert (a[0, 6:8] == 0).all() and torch.isfinite(a).all()
    assert (a[0, :6] != 0).all()  # neighbours keep their normalized values
    # NaN at the very end of episode 0 only ever lands in the dropped last action row.
    last = int(np.flatnonzero((ds.clip_ep == 0) & (ds.clip_start == 10))[0])
    assert torch.isfinite(ds[last]["action"]).all()


def test_column_normalizer_matches_lewm():
    col = np.array([[1.0, 2.0], [3.0, np.nan], [5.0, 6.0], [7.0, 10.0]], dtype=np.float32)
    n = ColumnNormalizer.fit(col)
    valid = torch.tensor([[1.0, 2.0], [5.0, 6.0], [7.0, 10.0]])
    torch.testing.assert_close(n.mean, valid.mean(0, keepdim=True))
    torch.testing.assert_close(n.std, valid.std(0, keepdim=True))  # unbiased, NaN row excluded


def test_image_transform_resizes_shorter_side():
    frames = torch.randint(0, 255, (2, 3, 64, 96), dtype=torch.uint8)
    out = ImageTransform(32)(frames)
    assert out.shape == (2, 3, 32, 48) and out.dtype == torch.float32
    same = ImageTransform(64)(frames)  # no resize: pure normalization
    expected = (frames.float() / 255 - torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)) / torch.tensor(
        IMAGENET_STD
    ).view(1, 3, 1, 1)
    torch.testing.assert_close(same, expected)


def test_defer_normalize_matches_eager(h5_path):
    from wm.engine.trainer import prepare_batch

    eager, lazy = _ds(h5_path), _ds(h5_path, defer_normalize=True)
    idx = [0, 5, len(eager) - 1]
    a = collate_batch([eager[i] for i in idx])
    b = collate_batch([lazy[i] for i in idx])
    assert b.obs.dtype == torch.uint8 and a.obs.dtype == torch.float32
    b = prepare_batch(b, torch.device("cpu"), lazy.image_transform)
    torch.testing.assert_close(b.obs, a.obs, rtol=0, atol=1e-6)
    torch.testing.assert_close(b.action, a.action)
    # frames that need resizing fall back to the eager float path
    resized = HDF5TrajectoryDataset(str(h5_path), num_steps=T, frameskip=FS, img_size=14,
                                    defer_normalize=True)[0]["obs"]
    assert resized.dtype == torch.float32 and resized.shape[-1] == 14


def test_dataset_pickles_without_open_handle(h5_path):
    ds = _ds(h5_path)
    ds[0]  # opens the file lazily
    assert ds._h5 is not None
    clone = pickle.loads(pickle.dumps(ds))  # what DataLoader workers receive
    assert clone._h5 is None
    torch.testing.assert_close(clone[3]["action"], ds[3]["action"])


def test_collate_and_name_resolution(h5_path, monkeypatch):
    ds = _ds(h5_path)
    batch = collate_batch([ds[0], ds[1]])
    assert batch.obs.shape == (2, T, 3, H, W) and batch.action.shape == (2, T - 1, 10)
    monkeypatch.setenv("STABLEWM_HOME", str(h5_path.parent))
    assert resolve_dataset_path("toy") == h5_path
    with pytest.raises(FileNotFoundError):
        resolve_dataset_path("missing")


def test_warmup_cosine_matches_spt_formula():
    """spt LinearWarmupCosineAnnealingLR(warmup_start_lr=0, eta_min=0) closed form."""
    total, warmup = 1000, 10
    assert warmup_cosine_factor(0, warmup, total) == 0.0
    assert warmup_cosine_factor(5, warmup, total) == 0.5
    assert warmup_cosine_factor(warmup, warmup, total) == 1.0
    mid = warmup + (total - warmup) // 2
    assert math.isclose(warmup_cosine_factor(mid, warmup, total), 0.5, abs_tol=1e-3)
    assert math.isclose(warmup_cosine_factor(total, warmup, total), 0.0, abs_tol=1e-12)

    opt = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=5e-5)
    sched, w = build_scheduler(opt, type("C", (), {"name": "linear_warmup_cosine",
                                                   "warmup_frac": 0.01})(), total)
    assert w == 10
    lrs = []
    for _ in range(total):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step(), sched.step()
    assert lrs[0] == 0.0 and math.isclose(max(lrs), 5e-5) and lrs.index(max(lrs)) == 10


def _tiny_cfg(h5_path, overrides=()):
    with initialize(version_base=None, config_path="../configs"):
        return compose("config", overrides=[
            f"data.dataset.path={h5_path}", f"data.img_size={H}",
            "model.net.predictor.depth=1", "model.net.predictor.heads=2",
            "model.net.predictor.mlp_dim=64", "model.net.projector.hidden_dim=32",
            "model.net.pred_proj.hidden_dim=32", "regularizer.num_proj=64",
            "train.batch_size=4", "train.num_workers=0", "train.device=cpu",
            "train.log_every=1", *overrides,
        ])


@pytest.mark.parametrize("precision", ["fp32", "bf16"])
def test_train_end_to_end(h5_path, tmp_path, precision):
    cfg = _tiny_cfg(h5_path, [f"train.precision={precision}", "train.max_epochs=2",
                              "train.max_steps=5", "train.limit_val_batches=1"])
    metrics = train(cfg, out_dir=tmp_path)

    assert math.isfinite(metrics["train/loss"]) and math.isfinite(metrics["val/loss"])
    assert {"train/pred_loss", "train/sigreg_loss", "lr", "grad_norm"} <= set(metrics)
    lines = (tmp_path / "metrics.jsonl").read_text().splitlines()
    assert len(lines) == 5 + 2  # 5 train steps (log_every=1) + 2 validations (2 epochs)

    state = load_checkpoint(tmp_path / "checkpoint.pt")
    assert state["step"] == 5 and state["epoch"] == 2

    # Inference loading: rebuilt from the saved cfg alone, weights_only=True, strict.
    model = load_model_weights(tmp_path / "checkpoint.pt")
    for k, v in model.state_dict().items():
        torch.testing.assert_close(v, state["model"][k], rtol=0, atol=0)
    assert (tmp_path / "checkpoints" / "epoch_1.pt").exists()


def test_train_resume(h5_path, tmp_path):
    train(_tiny_cfg(h5_path, ["train.max_epochs=1"]), out_dir=tmp_path / "a")
    first = load_checkpoint(tmp_path / "a" / "checkpoint.pt")
    resume = f"train.resume={tmp_path / 'a' / 'checkpoint.pt'}"
    train(_tiny_cfg(h5_path, ["train.max_epochs=2", resume]), out_dir=tmp_path / "b")
    second = load_checkpoint(tmp_path / "b" / "checkpoint.pt")
    assert second["epoch"] == 2 and second["step"] == 2 * first["step"]


def test_train_rejects_action_dim_mismatch(h5_path, tmp_path):
    with pytest.raises(ValueError, match="action dim"):
        train(_tiny_cfg(h5_path, ["data.action_dim=6"]), out_dir=tmp_path)
