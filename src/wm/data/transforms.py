"""Observation / low-dim column transforms.

Reproduces le-wm `utils.py` preprocessing (built on stable_pretraining):
    pixels: uint8 -> float [0, 1] -> ImageNet mean/std -> resize shorter side to img_size
            (bilinear, antialiased), i.e. `ToImage(**ImageNet)` followed by `Resize(img_size)`.
    other columns: z-score with whole-column mean / unbiased std, NaN rows excluded.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class ImageTransform:
    """uint8 frames [T, C, H, W] -> normalized float32 [T, C, h, w] (shorter side = size)."""

    def __init__(self, size: int, mean=IMAGENET_MEAN, std=IMAGENET_STD):
        self.size = size
        self.mean = torch.tensor(mean, dtype=torch.float32).view(1, -1, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(1, -1, 1, 1)

    def needs_resize(self, frames: Tensor) -> bool:
        return min(frames.shape[-2:]) != self.size

    def normalize(self, frames: Tensor) -> Tensor:
        """uint8 [..., C, H, W] -> float32 ImageNet-normalized, on `frames`' device.

        Lets data workers ship raw uint8 (4x less IPC) and normalize on the GPU; the
        math is identical to the first half of `__call__`.
        """
        if frames.dtype != torch.uint8:
            raise TypeError(f"expected uint8 frames, got {frames.dtype}")
        shape = (1,) * (frames.ndim - 3) + (-1, 1, 1)
        mean = self.mean.view(shape).to(frames.device)
        std = self.std.view(shape).to(frames.device)
        return (frames.to(torch.float32).div_(255.0) - mean) / std

    def __call__(self, frames: Tensor) -> Tensor:
        x = self.normalize(frames)
        h, w = x.shape[-2:]
        short, long = min(h, w), max(h, w)
        if short != self.size:
            new_long = int(self.size * long / short)  # torchvision v2.Resize(int) rounding
            new_hw = (self.size, new_long) if h <= w else (new_long, self.size)
            x = F.interpolate(x, size=new_hw, mode="bilinear", align_corners=False, antialias=True)
        return x


class ColumnNormalizer:
    """z-score a low-dim column [N, D] with stats computed on the full dataset column.

    Matches le-wm `get_column_normalizer`: rows containing any NaN are excluded from the
    statistics and std is the unbiased (N - 1) estimate. NaNs in the input are preserved.
    """

    def __init__(self, mean: Tensor, std: Tensor):
        self.mean = mean
        self.std = std

    @classmethod
    def fit(cls, column: np.ndarray, unbiased: bool = True) -> ColumnNormalizer:
        """`unbiased=False` gives sklearn StandardScaler stats (le-wm eval-time actions)."""
        data = torch.from_numpy(np.asarray(column)).reshape(len(column), -1)
        data = data[~torch.isnan(data).any(dim=1)]
        std = data.std(0, keepdim=True, correction=1 if unbiased else 0)
        return cls(data.mean(0, keepdim=True).clone(), std.clone())

    def __call__(self, x: Tensor) -> Tensor:
        return ((x - self.mean) / self.std).float()
