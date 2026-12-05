"""PushT environment for closed-loop eval (wraps stable_worldmodel's `swm/PushT-v1`).

The simulator itself (pymunk physics, rendering, success test) comes from
stable-worldmodel, pinned to 0.1.1: le-wm's eval was written against it, and later
releases change the block geometry (default scale 40 -> 30) and the success test.
Install with `uv sync --extra eval`.

Mirrors what le-wm gets from `swm.World` in dataset-driven eval:
    reset -> `_set_state(state)` / `_set_goal_state(goal_state)` on the unwrapped env,
    pixels = env render (uint8 [H, W, 3]), success = env `terminated` (block within
    20 px / pi/9 of the goal pose).
"""

from __future__ import annotations

import warnings
from importlib import metadata

import numpy as np

SWM_VERSION = "0.1.1"


def _make(env_id: str, max_episode_steps: int, resolution: int):
    try:
        import gymnasium as gym
        import stable_worldmodel  # noqa: F401  (registers swm/* env ids)
    except ImportError as e:
        raise ImportError(
            "PushT eval needs stable-worldmodel; install with `uv sync --extra eval`"
        ) from e
    version = metadata.version("stable-worldmodel")
    if version != SWM_VERSION:
        warnings.warn(
            f"stable-worldmodel {version} installed; le-wm results assume {SWM_VERSION} "
            "(PushT geometry and success test differ across versions)",
            stacklevel=2,
        )
    return gym.make(env_id, max_episode_steps=max_episode_steps, render_mode="rgb_array",
                    resolution=resolution)


class PushTEnvs:
    """A list of independent PushT envs stepped in lockstep (CPU physics is cheap).

    Args:
        num_envs: number of parallel episodes.
        max_episode_steps: TimeLimit (le-wm uses 2 * eval_budget, never reached).
        resolution: rendered frame size (le-wm: 224).
    """

    def __init__(self, num_envs: int, max_episode_steps: int, resolution: int = 224,
                 env_id: str = "swm/PushT-v1"):
        self.envs = [_make(env_id, max_episode_steps, resolution) for _ in range(num_envs)]

    @property
    def num_envs(self) -> int:
        return len(self.envs)

    def reset(self, states: np.ndarray, goal_states: np.ndarray,
              seeds: np.ndarray | None = None) -> None:
        """Place every env at a dataset state with a dataset goal state ([N, 7] each).

        `seeds` ([N]) is the dataset `seed` column when it has one (swm.World does the same).
        """
        for i, env in enumerate(self.envs):
            env.reset(seed=None if seeds is None else int(np.asarray(seeds[i]).reshape(-1)[0]))
            env.unwrapped._set_state(np.asarray(states[i]).copy())
            env.unwrapped._set_goal_state(np.asarray(goal_states[i]).copy())

    def render(self) -> np.ndarray:
        """uint8 [N, H, W, 3]."""
        return np.stack([env.render() for env in self.envs])

    def step(self, actions: np.ndarray, active: np.ndarray) -> np.ndarray:
        """Step envs where `active` ([N] bool) with raw actions [N, 2]; returns terminated [N]."""
        terminated = np.zeros(self.num_envs, dtype=bool)
        for i, env in enumerate(self.envs):
            if active[i]:
                _, _, term, _, _ = env.step(actions[i])
                terminated[i] = bool(term)
        return terminated

    def close(self) -> None:
        for env in self.envs:
            env.close()
