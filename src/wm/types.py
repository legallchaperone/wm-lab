"""Typed tensor contracts: `Batch` and `LossOutput` dataclasses.

Conventions:
    obs:    [B, T, C, H, W]
    action: [B, T - 1, A], action[:, t] transitions obs[:, t] -> obs[:, t + 1]

TODO: define Batch, LossOutput."""
