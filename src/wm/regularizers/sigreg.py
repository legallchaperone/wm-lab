"""SIGReg regularizer.

`SIGReg` is copied verbatim from le-wm `module.py` (MIT License, Copyright (c) 2026
Lucas Maes); `SIGRegRegularizer` adapts it to the wm-lab regularizer interface.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from wm.types import LossOutput


class SIGReg(torch.nn.Module):
    """Sketch Isotropic Gaussian Regularizer (single-GPU!)"""

    def __init__(self, knots=17, num_proj=1024):
        super().__init__()
        self.num_proj = num_proj
        t = torch.linspace(0, 3, knots, dtype=torch.float32)
        dt = 3 / (knots - 1)
        weights = torch.full((knots,), 2 * dt, dtype=torch.float32)
        weights[[0, -1]] = dt
        window = torch.exp(-t.square() / 2.0)
        self.register_buffer("t", t)
        self.register_buffer("phi", window)
        self.register_buffer("weights", weights * window)

    def forward(self, proj):
        """
        proj: (T, B, D)
        """
        # sample random projections
        A = torch.randn(proj.size(-1), self.num_proj, device=proj.device)
        A = A.div_(A.norm(p=2, dim=0))
        # compute the epps-pulley statistic
        x_t = (proj @ A).unsqueeze(-1) * self.t
        err = (x_t.cos().mean(-3) - self.phi).square() + x_t.sin().mean(-3).square()
        statistic = (err @ self.weights) * proj.size(-2)
        return statistic.mean() # average over projections and time


class SIGRegRegularizer(nn.Module):
    """Pushes each timestep's latents toward an isotropic Gaussian across the batch.

    Statistics are computed over the batch dimension per timestep, then averaged
    over time and random projections. The statistic is scaled by the batch size B,
    so `weight` may need retuning when B changes.

    Args:
        weight: multiplier applied to the statistic (le-wm lambda, 0.09 for PushT).
        knots, num_proj: passed to `SIGReg`.
    """

    def __init__(self, weight: float = 0.09, knots: int = 17, num_proj: int = 1024):
        super().__init__()
        self.weight = weight
        self.sigreg = SIGReg(knots=knots, num_proj=num_proj)

    def forward(self, z: Tensor) -> LossOutput:
        """z: [B, T, D] latents -> LossOutput(weight * statistic)."""
        if z.ndim != 3:
            raise ValueError(
                f"SIGRegRegularizer expects z [B, T, D], got {tuple(z.shape)}; "
                "patch latents [B, T, N, D] need an explicit reduction choice"
            )
        stat = self.sigreg(z.transpose(0, 1))  # [T, B, D]
        return LossOutput(loss=self.weight * stat, metrics={"sigreg_loss": stat.detach()})
