"""PushT closed-loop planning eval (Hydra), following le-wm `eval.py`.

    uv sync --extra eval
    uv run python scripts/eval.py ckpt_path=runs/lewm_pusht/checkpoint.pt
    uv run python scripts/eval.py ckpt_path=~/.stable-wm/hf_pusht/weights.pt  # le-wm release

Writes `results.json` to the Hydra run dir.
"""

import json
import logging
import time
from pathlib import Path

import hydra
import numpy as np
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from wm.data.hdf5 import resolve_dataset_path
from wm.data.transforms import ImageTransform
from wm.engine.checkpoint import load_model_weights
from wm.engine.utils import get_device, seed_everything
from wm.envs.pusht import PushTEnvs
from wm.eval.closed_loop import evaluate_closed_loop, fit_action_normalizer, load_eval_episodes

log = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path="../configs", config_name="eval")
def main(cfg: DictConfig) -> None:
    out_dir = Path(HydraConfig.get().runtime.output_dir)
    if cfg.env.history_size != 1:
        raise NotImplementedError("only env.history_size=1 (le-wm default) is supported")
    seed_everything(cfg.seed)
    device = get_device(cfg.device)

    model = load_model_weights(Path(cfg.ckpt_path).expanduser(), cfg.model)
    model = model.to(device).eval().requires_grad_(False)

    data_path = resolve_dataset_path(cfg.data.dataset.path)
    episodes = load_eval_episodes(data_path, cfg.goal_offset_steps, cfg.num_eval, cfg.seed,
                                  pixels_key=cfg.data.dataset.obs_key, state_key=cfg.state_key)
    action_norm = fit_action_normalizer(data_path, cfg.data.dataset.action_key)
    raw_a = action_norm.mean.numel()

    pc = OmegaConf.to_container(cfg.planner, resolve=True)
    action_block, receding = pc.pop("action_block"), pc.pop("receding_horizon")
    planner = instantiate(pc, model=model, action_dim=action_block * raw_a)

    envs = PushTEnvs(cfg.num_eval, max_episode_steps=2 * cfg.eval_budget,
                     resolution=cfg.env.resolution, env_id=cfg.env.name)
    log.info(f"evaluating {cfg.ckpt_path} on {cfg.num_eval} episodes from {data_path}")
    t0 = time.time()
    res = evaluate_closed_loop(
        planner, envs, episodes, action_norm, ImageTransform(cfg.data.img_size),
        eval_budget=cfg.eval_budget, action_block=action_block, receding_horizon=receding,
        device=device, record_frames=cfg.save_video,
    )
    envs.close()
    res["eval_time_s"] = time.time() - t0
    if "frames" in res:
        np.savez_compressed(out_dir / "frames.npz", frames=res.pop("frames"),
                            goal=episodes.goal_pixels)
    res["config"] = OmegaConf.to_container(cfg, resolve=True)
    (out_dir / "results.json").write_text(json.dumps(res, indent=2))
    log.info(f"success rate: {res['success_rate']:.1f}% ({res['eval_time_s']:.0f}s) -> {out_dir}")


if __name__ == "__main__":
    main()
