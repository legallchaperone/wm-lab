"""Abstract WorldModel interface: encode / predict / rollout.

Planners, objectives and eval depend only on this interface. Concrete models
(e.g. `wm.models.lewm.LeWM`) implement `encode` and `predict`; `rollout` is
shared because it only slices and concatenates along the time axis.

World models own forward primitives only: no loss logic, no planning logic, no
knowledge of CEM sample dimensions (planners flatten [B, S] themselves).

Latent contract: z is [B, T, *latent_shape], e.g. [B, T, D] for a global
embedding or [B, T, N, D] for patch tokens.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
from torch import Tensor, nn


class WorldModel(nn.Module, ABC):
    """Base class for latent world models.

    Args:
        history_size: max number of past states the predictor conditions on.
    """

    def __init__(self, history_size: int):
        super().__init__()
        self.history_size = history_size

    @abstractmethod
    def encode(self, obs: Tensor) -> Tensor:
        """obs [B, T, C, H, W] -> z [B, T, *latent_shape]."""

    @abstractmethod
    def predict(self, z: Tensor, action: Tensor) -> Tensor:
        """One-step causal prediction.

        Args:
            z:      [B, T, *latent_shape]
            action: [B, T, A], action[:, t] is applied at state z[:, t]
        Returns:
            z_next: [B, T, *latent_shape], z_next[:, t] predicts z[:, t + 1]
        """

    def rollout(self, obs: Tensor, action: Tensor) -> Tensor:
        """Autoregressive open-loop rollout in latent space.

        Args:
            obs:    [B, H, C, H, W] observed history (H >= 1)
            action: [B, H + K - 1, A] the H - 1 history transitions followed by
                    K future actions (K >= 1)
        Returns:
            z: [B, H + K, *latent_shape], z[:, :H] encoded, z[:, H:] predicted.

        Differentiable w.r.t. `action` (no `no_grad` here, for gradient-based planners).
        """
        return self.rollout_latent(self.encode(obs), action)

    def rollout_latent(self, z: Tensor, action: Tensor) -> Tensor:
        """`rollout` from already-encoded history z [B, H, *latent_shape].

        Lets planners encode the observation once and expand it over candidates
        instead of re-running the encoder for every sample.
        """
        h = z.size(1)
        k = action.size(1) - h + 1
        if action.size(0) != z.size(0) or k < 1:
            raise ValueError(
                f"action {tuple(action.shape)} incompatible with history {tuple(z.shape)}: "
                "expected [B, H + K - 1, A] with K >= 1"
            )

        for _ in range(k):
            n = z.size(1)  # states so far; action[:, n - 1] produces state n
            s = max(0, n - self.history_size)
            z_next = self.predict(z[:, s:n], action[:, s:n])[:, -1:]
            z = torch.cat([z, z_next], dim=1)
        return z
