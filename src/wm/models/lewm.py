"""LeWM: JEPA world model with a global latent, adaLN action conditioning and SIGReg.

Adapted from le-wm `jepa.py` (MIT License, Copyright (c) 2026 Lucas Maes).
"""

from __future__ import annotations

from einops import rearrange
from torch import Tensor, nn

from wm.models.world_model import WorldModel


def _per_frame(module: nn.Module, x: Tensor) -> Tensor:
    """Apply `module` to [(B T), D] (needed for BatchNorm1d heads), return [B, T, D]."""
    b = x.size(0)
    y = module(rearrange(x, "b t d -> (b t) d"))
    return rearrange(y, "(b t) d -> b t d", b=b)


class LeWM(WorldModel):
    """LeWM with latent z: [B, T, D].

    Components:
        encoder:        obs [B, T, C, H, W] -> [B, T, D_enc]
        projector:      [(B T), D_enc] -> [(B T), D]   (defines the latent space z)
        action_encoder: action [B, T, A] -> [B, T, D]
        predictor:      (z [B, T, D], act_emb [B, T, D]) -> [B, T, D_hid], causal
        pred_proj:      [(B T), D_hid] -> [(B T), D]

    Note: the heads use BatchNorm1d, so call `.eval()` before planning; otherwise
    CEM candidates leak into each other through batch statistics.
    """

    def __init__(
        self,
        encoder: nn.Module,
        action_encoder: nn.Module,
        predictor: nn.Module,
        projector: nn.Module | None = None,
        pred_proj: nn.Module | None = None,
        history_size: int = 3,
    ):
        super().__init__(history_size=history_size)
        self.encoder = encoder
        self.action_encoder = action_encoder
        self.predictor = predictor
        self.projector = projector if projector is not None else nn.Identity()
        self.pred_proj = pred_proj if pred_proj is not None else nn.Identity()

    def encode(self, obs: Tensor) -> Tensor:
        return _per_frame(self.projector, self.encoder(obs))

    def predict(self, z: Tensor, action: Tensor) -> Tensor:
        if z.shape[:2] != action.shape[:2]:
            raise ValueError(
                f"z {tuple(z.shape)} and action {tuple(action.shape)} must share [B, T]"
            )
        act_emb = self.action_encoder(action)
        return _per_frame(self.pred_proj, self.predictor(z, act_emb))
