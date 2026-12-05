"""Checkpoint save / load utilities.

A checkpoint is a plain dict saved with `torch.save`:
    model, optimizer, scheduler: state_dicts
    epoch: number of completed epochs; step: number of optimizer steps
    cfg: the resolved config (plain container), so the model can be rebuilt with
         `hydra.utils.instantiate(cfg["model"]["net"])`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any | None = None,
    *,
    epoch: int,
    step: int,
    cfg: dict | None = None,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "epoch": epoch,
        "step": step,
        "cfg": cfg,
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    tmp.replace(path)  # atomic: never leave a half-written checkpoint behind
    return path


def load_checkpoint(
    path: str | Path,
    model: nn.Module | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any | None = None,
    map_location: str | torch.device = "cpu",
) -> dict:
    """Load a checkpoint and restore whichever of model / optimizer / scheduler is given."""
    state = torch.load(path, map_location=map_location, weights_only=False)
    if model is not None:
        model.load_state_dict(state["model"])
    if optimizer is not None and state.get("optimizer") is not None:
        optimizer.load_state_dict(state["optimizer"])
    if scheduler is not None and state.get("scheduler") is not None:
        scheduler.load_state_dict(state["scheduler"])
    return state


def load_model_weights(path: str | Path, model_cfg=None, map_location="cpu") -> nn.Module:
    """Build a world model and load weights for inference.

    Accepts either a wm-lab training checkpoint (`{"model": ..., "cfg": ...}`; the model
    is rebuilt from its saved config, `model_cfg` is only a fallback) or a raw le-wm
    `JEPA` state_dict (HF `weights.pt` / `<name>_weight.ckpt`), which is converted
    with `convert_lewm_state_dict` and loaded into `model_cfg.net`. Loads strictly.
    """
    from hydra.utils import instantiate

    from wm.compat.lewm import convert_lewm_state_dict, is_lewm_state_dict

    state = torch.load(path, map_location=map_location, weights_only=True)
    if "model" in state and isinstance(state["model"], dict):
        saved = (state.get("cfg") or {}).get("model")
        if saved is None and model_cfg is None:
            raise ValueError(f"{path} has no saved cfg; pass model_cfg")
        net_cfg = saved["net"] if saved is not None else model_cfg.net
        sd = state["model"]
    else:
        sd = state.get("state_dict", state)
        if not is_lewm_state_dict(sd):
            raise ValueError(f"{path}: neither a wm-lab checkpoint nor a le-wm state_dict")
        if model_cfg is None:
            raise ValueError("a le-wm state_dict needs model_cfg to build the model")
        net_cfg = model_cfg.net
        sd = convert_lewm_state_dict(sd)
    model = instantiate(net_cfg)
    model.load_state_dict(sd, strict=True)
    return model
