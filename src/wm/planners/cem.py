"""Cross-Entropy Method planner.

Reproduces stable_worldmodel 0.1.1 `CEMSolver` (the solver le-wm's PushT eval uses):
    mean = 0, std = var_scale; each iteration samples `num_samples` Gaussian action
    sequences (candidate 0 is forced to the current mean), scores them, and refits
    mean / std (unbiased) to the `topk` lowest-cost candidates. No clipping.
    The returned plan is the final mean.

Only the model's `encode` / `rollout_latent` are used: observation and goal are
encoded once, and the [B, S] candidate dims are flattened by the planner.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from einops import rearrange, repeat
from torch import Tensor

from wm.models.world_model import WorldModel
from wm.planners.costs import latent_goal_mse


class CEMPlanner:
    """
    Args:
        model: world model (put in eval mode by the caller).
        action_dim: dim of one planned step (= action_block * raw action dim).
        horizon: planned steps.
        num_samples / n_steps / topk / var_scale: CEM hyper-parameters.
        batch_size: envs planned jointly (each with `num_samples` candidates);
            None plans all envs at once. Only affects memory, not results' distribution.
        seed: seed of the (CPU) sampling generator.
        cost_fn: (z [N, T, ...], z_goal [N, ...]) -> [N].
    """

    def __init__(
        self,
        model: WorldModel,
        action_dim: int,
        horizon: int = 5,
        num_samples: int = 300,
        n_steps: int = 30,
        topk: int = 30,
        var_scale: float = 1.0,
        batch_size: int | None = None,
        seed: int = 0,
        cost_fn: Callable[[Tensor, Tensor], Tensor] = latent_goal_mse,
    ):
        if topk > num_samples:
            raise ValueError(f"topk={topk} > num_samples={num_samples}")
        self.model = model
        self.action_dim = action_dim
        self.horizon = horizon
        self.num_samples = num_samples
        self.n_steps = n_steps
        self.topk = topk
        self.var_scale = var_scale
        self.batch_size = batch_size
        self.cost_fn = cost_fn
        # CPU generator: reproducible across cuda / mps / cpu.
        self.gen = torch.Generator().manual_seed(seed)

    @torch.no_grad()
    def plan(self, obs: Tensor, goal: Tensor, history_action: Tensor | None = None) -> Tensor:
        """
        Args:
            obs:  [B, H, C, H, W] normalized observation history (H >= 1)
            goal: [B, C, H, W] normalized goal frame
            history_action: [B, H - 1, A] actions between the history frames (H > 1 only)
        Returns:
            plan: [B, horizon, A] in the model's (normalized) action space, on CPU.
        """
        z0 = self.model.encode(obs)  # [B, H, ...]
        z_goal = self.model.encode(goal.unsqueeze(1))[:, 0]  # [B, ...]
        b = z0.size(0)
        bs = self.batch_size or b
        plans = [
            self._solve(z0[i : i + bs], z_goal[i : i + bs],
                        None if history_action is None else history_action[i : i + bs])
            for i in range(0, b, bs)
        ]
        return torch.cat(plans)

    def _solve(self, z0: Tensor, z_goal: Tensor, hist_act: Tensor | None) -> Tensor:
        b, s, device = z0.size(0), self.num_samples, z0.device
        shape = (b, self.horizon, self.action_dim)
        mean = torch.zeros(shape, device=device)
        std = torch.full(shape, float(self.var_scale), device=device)

        z = repeat(z0, "b ... -> (b s) ...", s=s)
        zg = repeat(z_goal, "b ... -> (b s) ...", s=s)
        hist = None if hist_act is None else repeat(hist_act, "b t a -> (b s) t a", s=s)

        for _ in range(self.n_steps):
            noise = torch.randn((b, s, *shape[1:]), generator=self.gen).to(device)
            cand = noise * std.unsqueeze(1) + mean.unsqueeze(1)  # [B, S, T, A]
            cand[:, 0] = mean
            act = rearrange(cand, "b s t a -> (b s) t a")
            if hist is not None:
                act = torch.cat([hist, act], dim=1)
            cost = self.cost_fn(self.model.rollout_latent(z, act), zg).view(b, s)
            idx = cost.topk(self.topk, dim=1, largest=False).indices  # [B, K]
            elites = cand[torch.arange(b, device=device)[:, None], idx]  # [B, K, T, A]
            mean, std = elites.mean(dim=1), elites.std(dim=1)
        return mean.cpu()
