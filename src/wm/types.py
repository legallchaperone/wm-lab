"""Typed tensor contracts shared across data, models, objectives and planners.

Conventions:
    obs:     [B, T, C, H, W]      float, already normalized (no dtype casts inside models);
                                  data loaders may carry raw uint8 until the trainer's
                                  `prepare_batch` normalizes on device
    action:  [B, T - 1, A]        action[:, t] transitions obs[:, t] -> obs[:, t + 1]
    proprio: [B, T, P] optional   proprioceptive state aligned with obs
    z:       [B, T, *latent_shape] latent states, e.g. [B, T, D] or [B, T, N, D]
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import Tensor


@dataclass
class Batch:
    """A batch of trajectory windows."""

    obs: Tensor  # [B, T, C, H, W]
    action: Tensor  # [B, T - 1, A]
    proprio: Tensor | None = None  # [B, T, P]

    def __post_init__(self) -> None:
        if self.obs.ndim != 5:
            raise ValueError(f"obs must be [B, T, C, H, W], got {tuple(self.obs.shape)}")
        b, t = self.obs.shape[:2]
        if self.action.ndim != 3 or tuple(self.action.shape[:2]) != (b, t - 1):
            raise ValueError(
                f"action {tuple(self.action.shape)} does not match obs {tuple(self.obs.shape)}: "
                "expected [B, T - 1, A]"
            )
        if self.proprio is not None and (
            self.proprio.ndim != 3 or tuple(self.proprio.shape[:2]) != (b, t)
        ):
            raise ValueError(
                f"proprio {tuple(self.proprio.shape)} does not match obs "
                f"{tuple(self.obs.shape)}: expected [B, T, P]"
            )

    @property
    def batch_size(self) -> int:
        return self.obs.size(0)

    @property
    def seq_len(self) -> int:
        return self.obs.size(1)

    def to(self, device: torch.device | str, non_blocking: bool = False) -> Batch:
        def move(x: Tensor | None) -> Tensor | None:
            return None if x is None else x.to(device, non_blocking=non_blocking)

        return Batch(obs=move(self.obs), action=move(self.action), proprio=move(self.proprio))

    def pin_memory(self) -> Batch:
        """Called by DataLoader(pin_memory=True) worker threads."""
        pin = lambda x: None if x is None else x.pin_memory()  # noqa: E731
        return Batch(obs=pin(self.obs), action=pin(self.action), proprio=pin(self.proprio))


@dataclass
class LossOutput:
    """Result of an objective or regularizer.

    `loss` is the scalar to backprop (already weighted); `metrics` holds detached
    scalars for logging.
    """

    loss: Tensor
    metrics: dict[str, Tensor] = field(default_factory=dict)
