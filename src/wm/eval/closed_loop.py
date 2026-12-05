"""Closed-loop goal-reaching eval from dataset states (le-wm `eval.py`).

Protocol (le-wm config/eval/pusht.yaml, executed by stable_worldmodel 0.1.1 `World`):
    1. Sample `num_eval` dataset rows uniformly among those with at least
       `goal_offset` steps left in their episode (seeded numpy choice, sorted).
    2. Each env starts at the row's `state`; the goal is the state / frame
       `goal_offset` steps later. The first observation is the dataset frame, later
       ones are env renders.
    3. MPC: plan `horizon` action blocks with CEM from the current frame, execute the
       first `receding_horizon` blocks (`action_block` raw actions each), replan.
    4. An episode succeeds if the env reports `terminated` within `eval_budget` raw
       steps; finished envs stop stepping.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from wm.data.transforms import ColumnNormalizer, ImageTransform
from wm.envs.pusht import PushTEnvs
from wm.planners.cem import CEMPlanner

log = logging.getLogger(__name__)


@dataclass
class EvalEpisodes:
    """Per-episode start / goal taken from the dataset."""

    rows: np.ndarray  # [N] global start rows
    episode: np.ndarray  # [N]
    start_step: np.ndarray  # [N]
    state: np.ndarray  # [N, S] start state
    goal_state: np.ndarray  # [N, S]
    pixels: np.ndarray  # [N, H, W, 3] uint8 start frame
    goal_pixels: np.ndarray  # [N, H, W, 3] uint8 goal frame
    seeds: np.ndarray | None = None  # [N] dataset `seed` column, if present


def sample_eval_starts(
    ep_len: np.ndarray, ep_offset: np.ndarray, goal_offset: int, num_eval: int, seed: int
) -> np.ndarray:
    """Global start rows, chosen exactly as le-wm `eval.py` does.

    A row is valid if `step_idx <= ep_len - goal_offset - 1`. le-wm draws from
    `len(valid) - 1` candidates (so the last valid row is never picked) and sorts.
    """
    valid = np.concatenate([
        off + np.arange(max(int(n) - goal_offset, 0), dtype=np.int64)
        for n, off in zip(ep_len, ep_offset, strict=True)
    ])
    order = np.argsort(valid, kind="stable")  # rows in file order (as le-wm's mask)
    valid = valid[order]
    if len(valid) - 1 < num_eval:
        raise ValueError(f"only {len(valid)} valid start rows for num_eval={num_eval}")
    g = np.random.default_rng(seed)
    pick = g.choice(len(valid) - 1, size=num_eval, replace=False)
    return np.sort(valid[pick])


def load_eval_episodes(
    path, goal_offset: int, num_eval: int, seed: int,
    pixels_key: str = "pixels", state_key: str = "state",
) -> EvalEpisodes:
    import h5py
    import hdf5plugin  # noqa: F401

    with h5py.File(path, "r") as f:
        ep_len = f["ep_len"][:].astype(np.int64)
        ep_offset = f["ep_offset"][:].astype(np.int64)
        rows = sample_eval_starts(ep_len, ep_offset, goal_offset, num_eval, seed)
        goal_rows = rows + goal_offset
        episode = np.searchsorted(ep_offset, rows, side="right") - 1
        pix = f[pixels_key]
        state = f[state_key]
        return EvalEpisodes(
            rows=rows,
            episode=episode,
            start_step=rows - ep_offset[episode],
            state=np.stack([state[r] for r in rows]),
            goal_state=np.stack([state[r] for r in goal_rows]),
            pixels=np.stack([pix[r] for r in rows]),
            goal_pixels=np.stack([pix[r] for r in goal_rows]),
            seeds=np.stack([f["seed"][r] for r in rows]) if "seed" in f else None,
        )


def fit_action_normalizer(path, action_key: str = "action") -> ColumnNormalizer:
    """le-wm eval fits sklearn StandardScaler on the action column (population std)."""
    import h5py
    import hdf5plugin  # noqa: F401

    with h5py.File(path, "r") as f:
        return ColumnNormalizer.fit(f[action_key][:], unbiased=False)


def _frames_to_input(frames: np.ndarray, transform: ImageTransform, device) -> Tensor:
    """uint8 [N, H, W, 3] -> normalized [N, 3, h, w] on device."""
    x = torch.from_numpy(np.ascontiguousarray(frames)).permute(0, 3, 1, 2).to(device)
    return transform(x)


@torch.no_grad()
def evaluate_closed_loop(
    planner: CEMPlanner,
    envs: PushTEnvs,
    episodes: EvalEpisodes,
    action_norm: ColumnNormalizer,
    transform: ImageTransform,
    eval_budget: int,
    action_block: int,
    receding_horizon: int,
    device: torch.device,
    record_frames: bool = False,
) -> dict:
    n = envs.num_envs
    if planner.horizon * action_block > eval_budget:
        raise ValueError("planner.horizon * action_block must be <= eval_budget")
    if receding_horizon > planner.horizon:
        raise ValueError("receding_horizon must be <= planner.horizon")

    envs.reset(episodes.state, episodes.goal_state, episodes.seeds)
    # Sanity check of simulator version / geometry: the env placed at the dataset state
    # should render (almost) the dataset frame. A large gap makes the success rate moot.
    render_gap = np.abs(envs.render().astype(np.float32) - episodes.pixels).mean(axis=(1, 2, 3))
    log.info(f"env render vs dataset frame after reset: mean |diff| {render_gap.mean():.2f} "
             f"(max {render_gap.max():.2f}) / 255")
    goal = _frames_to_input(episodes.goal_pixels, transform, device)
    frames = episodes.pixels  # first observation is the dataset frame (as swm.World)
    success = np.zeros(n, dtype=bool)
    queue: np.ndarray | None = None  # [N, steps_left, raw_A] raw env actions
    video = [frames] if record_frames else None
    mean = action_norm.mean.numpy().reshape(-1)
    std = action_norm.std.numpy().reshape(-1)

    for t in range(eval_budget):
        if queue is None or queue.shape[1] == 0:
            obs = _frames_to_input(frames, transform, device).unsqueeze(1)  # [N, 1, C, H, W]
            plan = planner.plan(obs, goal)  # [N, horizon, block * A] normalized
            plan = plan[:, :receding_horizon].reshape(n, receding_horizon * action_block, -1)
            queue = plan.numpy() * std + mean
            log.info(f"step {t}: replanned, success so far {success.mean() * 100:.1f}%")
        action, queue = queue[:, 0], queue[:, 1:]
        success |= envs.step(action, active=~success)
        frames = envs.render()
        if video is not None:
            video.append(frames)
        if success.all():
            break

    out = {
        "success_rate": float(success.mean() * 100.0),
        "episode_successes": success.tolist(),
        "start_rows": episodes.rows.tolist(),
        "episodes": episodes.episode.tolist(),
        "start_steps": episodes.start_step.tolist(),
        "reset_render_gap": render_gap.tolist(),
    }
    if video is not None:
        out["frames"] = np.stack(video, axis=1)  # [N, T, H, W, 3]
    return out
