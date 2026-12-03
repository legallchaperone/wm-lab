"""Offline trajectory windows from a stable-worldmodel style HDF5 file.

File layout (stable_worldmodel `HDF5Writer`, as used by le-wm datasets such as
`pusht_expert_train.h5`): one flat dataset per column, concatenated over episodes,
plus `ep_len` [E] and `ep_offset` [E]. Pixels are stored uint8 [N, H, W, C].

Window semantics follow `stable_worldmodel.data.Dataset` (v0.1.1):
    span = num_steps * frameskip raw steps, never crossing an episode boundary;
    observation-like columns are subsampled with stride `frameskip` -> [T, ...];
    actions keep every raw step and are grouped -> [T, frameskip * A].
le-wm feeds T actions but only uses the first T - 1 (the last transition leaves the
window), so this dataset returns action [T - 1, frameskip * A] to match `Batch`.
NaN actions (episode-end padding) are zeroed after normalization, as in le-wm.
"""

from __future__ import annotations

import os
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401  (registers compression filters used by swm datasets)
import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset

from wm.data.transforms import ColumnNormalizer, ImageTransform
from wm.types import Batch


def resolve_dataset_path(name_or_path: str | os.PathLike, root: str | None = None) -> Path:
    """Accept an explicit .h5 path, or a dataset name looked up under `root`
    (default `$STABLEWM_HOME`, else `~/.stable-wm`) in `<root>/<name>.h5` (le-wm README)
    or `<root>/datasets/<name>.h5` (stable_worldmodel >= 0.1)."""
    p = Path(os.path.expanduser(str(name_or_path)))
    if p.suffix in (".h5", ".hdf5"):
        if not p.exists():
            raise FileNotFoundError(p)
        return p
    base = Path(os.path.expanduser(root or os.getenv("STABLEWM_HOME", "~/.stable-wm")))
    candidates = [base / f"{p}.h5", base / "datasets" / f"{p}.h5"]
    for c in candidates:
        if c.exists():
            return c
    tried = [str(c) for c in candidates]
    raise FileNotFoundError(f"dataset '{name_or_path}' not found; tried {tried}")


class HDF5TrajectoryDataset(Dataset):
    """Fixed-length trajectory windows -> dict(obs [T, C, H, W], action [T - 1, A'], proprio?).

    `obs` is normalized float32, or raw uint8 with `defer_normalize` (see below).

    Args:
        path: .h5 file or dataset name (see `resolve_dataset_path`).
        num_steps: T, observations per window (le-wm: history_size + num_preds).
        frameskip: raw env steps between consecutive observations.
        img_size: shorter side of the resized frames.
        obs_key / action_key: column names.
        proprio_key: optional low-dim state column returned as `proprio` (normalized).
        root: dataset root used when `path` is a name.
        defer_normalize: when frames need no resize, return them as raw uint8 and let the
            consumer apply `image_transform.normalize` on device (the trainer does). Cuts
            worker->main IPC 4x; at 224px x T=4 x B=128 the float32 path caps the loader
            well below GPU speed.
    """

    def __init__(
        self,
        path: str,
        num_steps: int,
        frameskip: int = 1,
        img_size: int = 224,
        obs_key: str = "pixels",
        action_key: str = "action",
        proprio_key: str | None = None,
        root: str | None = None,
        defer_normalize: bool = False,
    ):
        super().__init__()
        self.path = resolve_dataset_path(path, root)
        self.num_steps = num_steps
        self.frameskip = frameskip
        self.span = num_steps * frameskip
        self.obs_key, self.action_key, self.proprio_key = obs_key, action_key, proprio_key
        self.image_transform = ImageTransform(img_size)
        self.defer_normalize = defer_normalize
        self._h5: h5py.File | None = None

        with h5py.File(self.path, "r") as f:
            self.ep_len = f["ep_len"][:].astype(np.int64)
            self.ep_offset = f["ep_offset"][:].astype(np.int64)
            # Low-dim columns are small: keep them in RAM (le-wm keys_to_cache).
            self._cache = {self.action_key: f[self.action_key][:]}
            if proprio_key is not None:
                self._cache[proprio_key] = f[proprio_key][:]
            for k, v in self._cache.items():
                if v.ndim == 1:
                    self._cache[k] = v[:, None]

        self.normalizers = {k: ColumnNormalizer.fit(v) for k, v in self._cache.items()}

        # Every window start inside episodes at least `span` long.
        eps, starts = [], []
        for ep, length in enumerate(self.ep_len):
            n = int(length) - self.span + 1
            if n > 0:
                eps.append(np.full(n, ep, dtype=np.int64))
                starts.append(np.arange(n, dtype=np.int64))
        if not eps:
            raise ValueError(f"no episode in {self.path} has >= {self.span} steps")
        self.clip_ep = np.concatenate(eps)
        self.clip_start = np.concatenate(starts)

    @property
    def raw_action_dim(self) -> int:
        return self._cache[self.action_key].shape[1]

    @property
    def action_dim(self) -> int:
        """Action dim seen by the model: frameskip * raw action dim."""
        return self.frameskip * self.raw_action_dim

    def __len__(self) -> int:
        return len(self.clip_ep)

    def __getstate__(self) -> dict:  # h5py handles are not picklable; reopen per worker
        state = self.__dict__.copy()
        state["_h5"] = None
        return state

    def _file(self) -> h5py.File:
        if self._h5 is None:
            self._h5 = h5py.File(self.path, "r", rdcc_nbytes=256 * 1024 * 1024)
        return self._h5

    def _lowdim(self, key: str, g0: int, g1: int, stride: int) -> Tensor:
        x = torch.from_numpy(self._cache[key][g0:g1:stride].copy())
        return self.normalizers[key](x)

    def __getitem__(self, idx: int) -> dict[str, Tensor]:
        g0 = int(self.ep_offset[self.clip_ep[idx]] + self.clip_start[idx])
        g1 = g0 + self.span

        # One read per frame: h5py's strided hyperslab `[g0:g1:frameskip]` is ~70x slower
        # (38 ms vs 0.5 ms per window on PushT) and starves the GPU.
        col = self._file()[self.obs_key]
        frames = torch.from_numpy(np.stack([col[g] for g in range(g0, g1, self.frameskip)]))
        if frames.ndim == 4 and frames.shape[-1] in (1, 3):
            frames = frames.permute(0, 3, 1, 2)  # [T, H, W, C] -> [T, C, H, W]
        if self.defer_normalize and not self.image_transform.needs_resize(frames):
            out = {"obs": frames}  # uint8; normalized on device by the consumer
        else:
            out = {"obs": self.image_transform(frames)}

        action = self._lowdim(self.action_key, g0, g1, 1)  # [span, A], normalized
        action = action.reshape(self.num_steps, -1)[:-1]  # [T - 1, frameskip * A]
        out["action"] = torch.nan_to_num(action, nan=0.0)

        if self.proprio_key is not None:
            out["proprio"] = self._lowdim(self.proprio_key, g0, g1, self.frameskip)
        return out


def collate_batch(items: list[dict[str, Tensor]]) -> Batch:
    stack = lambda k: torch.stack([it[k] for it in items])  # noqa: E731
    return Batch(
        obs=stack("obs"),
        action=stack("action"),
        proprio=stack("proprio") if "proprio" in items[0] else None,
    )
