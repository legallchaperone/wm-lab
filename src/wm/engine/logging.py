"""WandB / console logging helpers."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import torch

log = logging.getLogger("wm")


def _to_float(v) -> float:
    return v.item() if isinstance(v, torch.Tensor) else float(v)


class MetricLogger:
    """Writes scalar metrics to the console, a JSONL file in `out_dir`, and optionally WandB."""

    def __init__(
        self, out_dir: str | Path, wandb_cfg: dict | None = None, run_cfg: dict | None = None
    ):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._jsonl = (self.out_dir / "metrics.jsonl").open("a")
        self._wandb = None
        wandb_cfg = dict(wandb_cfg or {})
        if wandb_cfg.pop("enabled", False):
            import wandb

            self._wandb = wandb.init(dir=str(self.out_dir), config=run_cfg, **wandb_cfg)

    def log(self, metrics: dict, step: int, console: bool = True) -> None:
        scalars = {k: _to_float(v) for k, v in metrics.items()}
        self._jsonl.write(json.dumps({"step": step, **scalars}) + "\n")
        self._jsonl.flush()
        if self._wandb is not None:
            self._wandb.log(scalars, step=step)
        if console:
            msg = " ".join(f"{k}={v:.4g}" for k, v in scalars.items())
            log.info(f"step {step} | {msg}")

    def close(self) -> None:
        self._jsonl.close()
        if self._wandb is not None:
            self._wandb.finish()
