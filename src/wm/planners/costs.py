"""Planning cost functions."""

from __future__ import annotations

from torch import Tensor


def latent_goal_mse(z: Tensor, z_goal: Tensor) -> Tensor:
    """Squared error between the last predicted latent and the goal latent.

    Matches le-wm `JEPA.criterion`: only the final step counts, summed over latent dims.

    Args:
        z:      [N, T, *latent_shape] rollout (encoded history + predictions)
        z_goal: [N, *latent_shape] goal latent
    Returns:
        cost: [N]
    """
    diff = (z[:, -1] - z_goal).pow(2)
    return diff.flatten(1).sum(dim=1)
