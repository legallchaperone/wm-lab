"""Planning / closed-loop eval: no simulator needed (a fake env stands in for PushT)."""

from __future__ import annotations

import numpy as np
import torch
from conftest import ACTION_DIM, IMG
from torch import nn

from wm.compat.lewm import _vit_v4_to_v5, convert_lewm_state_dict
from wm.data.transforms import ColumnNormalizer, ImageTransform
from wm.eval.closed_loop import EvalEpisodes, evaluate_closed_loop, sample_eval_starts
from wm.models.world_model import WorldModel
from wm.planners.cem import CEMPlanner
from wm.planners.costs import latent_goal_mse


def _lewm_sample(ep_len, goal_offset, num_eval, seed):
    """le-wm eval.py, verbatim logic, on per-row episode_idx / step_idx columns."""
    episode_idx = np.concatenate([np.full(n, e) for e, n in enumerate(ep_len)])
    step_idx = np.concatenate([np.arange(n) for n in ep_len])
    ep_indices = np.unique(episode_idx)
    lengths = np.array([np.max(step_idx[episode_idx == e]) + 1 for e in ep_indices])
    max_start = dict(zip(ep_indices, lengths - goal_offset - 1, strict=True))
    max_start_per_row = np.array([max_start[e] for e in episode_idx])
    valid = np.nonzero(step_idx <= max_start_per_row)[0]
    g = np.random.default_rng(seed)
    pick = g.choice(len(valid) - 1, size=num_eval, replace=False)
    return np.sort(valid[pick])


def test_sample_eval_starts_matches_lewm():
    ep_len = np.array([40, 10, 26, 80, 27, 3, 55])
    ep_offset = np.concatenate([[0], np.cumsum(ep_len)[:-1]])
    for seed in (0, 42):
        ours = sample_eval_starts(ep_len, ep_offset, 25, 20, seed)
        np.testing.assert_array_equal(ours, _lewm_sample(ep_len, 25, 20, seed))


class PointModel(WorldModel):
    """z = obs mean over pixels per channel pair; predict: z + W a (exactly controllable)."""

    def __init__(self, a_dim=ACTION_DIM, d=4):
        super().__init__(history_size=3)
        self.proj = nn.Linear(3, d, bias=False)
        self.act = nn.Linear(a_dim, d, bias=False)

    def encode(self, obs):
        return self.proj(obs.mean(dim=(-1, -2)))

    def predict(self, z, action):
        return z + self.act(action)


def test_rollout_latent_matches_rollout(model):
    model.eval()
    obs = torch.randn(2, 2, 3, IMG, IMG)
    act = torch.randn(2, 4, ACTION_DIM)
    torch.testing.assert_close(model.rollout(obs, act),
                               model.rollout_latent(model.encode(obs), act))


def test_cem_reduces_cost():
    torch.manual_seed(0)
    m = PointModel().eval()
    obs = torch.randn(3, 1, 3, 8, 8) + torch.randn(3, 1, 3, 1, 1)
    goal = torch.randn(3, 3, 8, 8) + 3 * torch.randn(3, 3, 1, 1)
    z0, zg = m.encode(obs), m.encode(goal.unsqueeze(1))[:, 0]
    zero = latent_goal_mse(m.rollout_latent(z0, torch.zeros(3, 5, ACTION_DIM)), zg)
    planner = CEMPlanner(m, ACTION_DIM, horizon=5, num_samples=200, n_steps=10, topk=20,
                         batch_size=2, seed=0)
    plan = planner.plan(obs, goal)
    assert plan.shape == (3, 5, ACTION_DIM)
    cost = latent_goal_mse(m.rollout_latent(z0, plan), zg)
    assert (cost < 0.05 * zero).all(), (cost, zero)


class FakeEnvs:
    """Records the raw actions it is stepped with; never succeeds."""

    def __init__(self, n):
        self.num_envs, self.actions = n, []

    def reset(self, states, goal_states, seeds=None):
        pass

    def render(self):
        return np.zeros((self.num_envs, IMG, IMG, 3), np.uint8)

    def step(self, actions, active):
        self.actions.append(actions.copy())
        return np.zeros(self.num_envs, dtype=bool)


class FixedPlanner:
    def __init__(self, plan):
        self.plan_, self.horizon, self.calls = plan, plan.shape[1], 0

    def plan(self, obs, goal):
        self.calls += 1
        return self.plan_.clone()


def test_closed_loop_action_ordering_and_denorm():
    n, horizon, block, raw = 2, 5, 5, 2
    plan = torch.arange(n * horizon * block * raw, dtype=torch.float32).view(n, horizon, -1)
    norm = ColumnNormalizer(torch.tensor([[1.0, -1.0]]), torch.tensor([[2.0, 3.0]]))
    envs, planner = FakeEnvs(n), FixedPlanner(plan)
    frames = np.zeros((n, IMG, IMG, 3), np.uint8)
    eps = EvalEpisodes(np.arange(n), np.arange(n), np.zeros(n), np.zeros((n, 7)),
                       np.zeros((n, 7)), frames, frames)
    res = evaluate_closed_loop(planner, envs, eps, norm, ImageTransform(IMG), eval_budget=50,
                               action_block=block, receding_horizon=3, device="cpu")
    assert res["success_rate"] == 0.0
    acts = np.stack(envs.actions, axis=1)  # [N, 50, 2]
    expected = plan[:, :3].reshape(n, 15, raw).numpy() * [2.0, 3.0] + [1.0, -1.0]
    np.testing.assert_allclose(acts[:, :15], expected)
    np.testing.assert_allclose(acts[:, 15:30], expected)  # replanned (same fixed plan)
    assert planner.calls == 4  # ceil(50 / 15)


def test_vit_v4_keys_renamed():
    assert _vit_v4_to_v5("encoder.layer.3.attention.attention.query.weight") == \
        "layers.3.attention.q_proj.weight"
    assert _vit_v4_to_v5("encoder.layer.0.output.dense.bias") == "layers.0.mlp.fc2.bias"
    assert _vit_v4_to_v5("encoder.layer.0.attention.output.dense.bias") == \
        "layers.0.attention.o_proj.bias"
    assert _vit_v4_to_v5("encoder.layer.1.layernorm_before.weight") == \
        "layers.1.layernorm_before.weight"
    assert _vit_v4_to_v5("embeddings.cls_token") == "embeddings.cls_token"
    sd = {"encoder.encoder.layer.0.intermediate.dense.weight": torch.zeros(1),
          "predictor.x": torch.zeros(1)}
    assert set(convert_lewm_state_dict(sd)) == {"encoder.vit.layers.0.mlp.fc1.weight",
                                                 "predictor.x"}
