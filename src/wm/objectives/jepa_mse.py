"""JEPA-style latent MSE objective (teacher-forced one-step prediction).

Matches le-wm `train.py::lejepa_forward` pred_loss (MIT License, Copyright (c) 2026 Lucas Maes).
"""

from __future__ import annotations

from torch import Tensor, nn

from wm.models.world_model import WorldModel
from wm.types import Batch, LossOutput


class JEPAMSE(nn.Module):
    """MSE between predicted and encoded next latents.

    For a window of T states, z[:, :-1] and the T - 1 actions predict z[:, 1:].

    Args:
        detach_target: stop gradients through the target latents. le-wm does NOT
            detach (collapse is prevented by SIGReg instead), so the default is False.
    """

    def __init__(self, detach_target: bool = False):
        super().__init__()
        self.detach_target = detach_target

    def forward(self, model: WorldModel, z: Tensor, batch: Batch) -> LossOutput:
        """
        Args:
            model: world model providing `predict`.
            z:     [B, T, *latent_shape] latents of batch.obs (encoded once by the trainer
                   and shared with the regularizers).
            batch: provides action [B, T - 1, A].
        """
        t = z.size(1)
        if t < 2:
            raise ValueError(f"need at least 2 states per window, got T={t}")
        if t - 1 > model.history_size:
            raise ValueError(
                f"window T={t} needs a context of {t - 1} states, but the model's "
                f"history_size is {model.history_size}; use T = history_size + 1"
            )

        target = z[:, 1:]
        if self.detach_target:
            target = target.detach()

        pred = model.predict(z[:, :-1], batch.action)  # [B, T - 1, *latent_shape]
        loss = (pred - target).pow(2).mean()
        return LossOutput(loss=loss, metrics={"pred_loss": loss.detach()})
