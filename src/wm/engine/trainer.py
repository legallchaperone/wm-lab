"""Training loop: bf16 autocast, grad clipping, warmup-cosine LR, checkpointing, WandB.

Reproduces le-wm `train.py` (stable_pretraining 0.1.8 + Lightning) in plain PyTorch:
    - 90/10 `random_split` over windows and a shuffled train loader sharing one seeded
      generator; drop_last on train.
    - per batch: encode once, loss = pred_loss + lambda * SIGReg(z over all T steps).
    - AdamW over all model parameters, grad-norm clipping, then the LR scheduler steps
      once per optimizer step (spt uses manual optimization, so le-wm's
      `interval: epoch` has no effect on stepping).
    - LinearWarmupCosineAnnealingLR with spt defaults: warmup over 1% of the total
      steps starting from lr=0, cosine down to 0 at the last step.
    - validation every epoch with the model in eval mode.
"""

from __future__ import annotations

import logging
import math
import time
from pathlib import Path

import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader, random_split

from wm.data.hdf5 import collate_batch
from wm.engine.checkpoint import load_checkpoint, save_checkpoint
from wm.engine.logging import MetricLogger
from wm.engine.utils import count_params, get_device, seed_everything
from wm.types import Batch

log = logging.getLogger("wm")


def warmup_cosine_factor(step: int, warmup_steps: int, max_steps: int) -> float:
    """LR multiplier after `step` scheduler steps (spt LinearWarmupCosineAnnealingLR with
    warmup_start_lr=0, eta_min=0). Step 0 -> 0, step warmup_steps -> 1, max_steps -> 0."""
    if step < warmup_steps:
        return step / warmup_steps
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))


def build_scheduler(optimizer: torch.optim.Optimizer, sched_cfg, total_steps: int):
    if sched_cfg.name != "linear_warmup_cosine":
        raise ValueError(f"unknown scheduler '{sched_cfg.name}'")
    warmup = max(1, int(sched_cfg.warmup_frac * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: warmup_cosine_factor(s, warmup, total_steps)
    )
    return sched, warmup


def build_dataloaders(cfg: DictConfig, device: torch.device):
    dataset = instantiate(cfg.data.dataset)
    gen = torch.Generator().manual_seed(cfg.seed)
    tc = cfg.train
    train_set, val_set = random_split(dataset, [tc.train_split, 1 - tc.train_split], generator=gen)

    workers = tc.num_workers
    kw = dict(
        batch_size=tc.batch_size,
        num_workers=workers,
        collate_fn=collate_batch,
        pin_memory=device.type == "cuda",
        persistent_workers=workers > 0,
        prefetch_factor=tc.prefetch_factor if workers > 0 else None,
    )
    train_loader = DataLoader(train_set, shuffle=True, drop_last=True, generator=gen, **kw)
    val_loader = DataLoader(val_set, shuffle=False, drop_last=False, **kw)
    return dataset, train_loader, val_loader


def prepare_batch(batch: Batch, device: torch.device, image_transform) -> Batch:
    """Move to device and finish image normalization deferred by the dataset (uint8 obs)."""
    batch = batch.to(device, non_blocking=True)
    if batch.obs.dtype == torch.uint8:
        batch.obs = image_transform.normalize(batch.obs)
    return batch


def compute_losses(model, objective, regularizer, batch: Batch) -> tuple[torch.Tensor, dict]:
    z = model.encode(batch.obs)  # [B, T, D], shared by objective and regularizer
    pred = objective(model, z, batch)
    reg = regularizer(z)
    loss = pred.loss + reg.loss
    return loss, {"loss": loss.detach(), **pred.metrics, **reg.metrics}


@torch.no_grad()
def evaluate(model, objective, regularizer, loader, device, autocast, max_batches=None,
             image_transform=None) -> dict:
    model.eval()
    totals, n = {}, 0
    for i, batch in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        batch = prepare_batch(batch, device, image_transform)
        with autocast():
            _, metrics = compute_losses(model, objective, regularizer, batch)
        for k, v in metrics.items():
            totals[k] = totals.get(k, 0.0) + v.float().item()
        n += 1
    model.train()
    return {f"val/{k}": v / max(n, 1) for k, v in totals.items()}


def _check_consistency(cfg: DictConfig, dataset, model) -> None:
    if dataset.action_dim != cfg.data.action_dim:
        raise ValueError(
            f"dataset action dim is {dataset.action_dim} (frameskip {dataset.frameskip} x raw "
            f"{dataset.raw_action_dim}) but data.action_dim={cfg.data.action_dim}"
        )
    if dataset.num_steps != model.history_size + 1:
        raise ValueError(
            f"window length data.num_steps={dataset.num_steps} must equal "
            f"model.history_size + 1 = {model.history_size + 1}"
        )


def train(cfg: DictConfig, out_dir: str | Path | None = None) -> dict:
    """Train a world model from a composed config. Returns the last logged metrics."""
    out_dir = Path(out_dir or cfg.get("out_dir") or ".")
    tc = cfg.train
    seed_everything(cfg.seed)
    device = get_device(tc.device)

    dataset, train_loader, val_loader = build_dataloaders(cfg, device)
    model = instantiate(cfg.model.net).to(device)
    objective = instantiate(cfg.objective).to(device)
    regularizer = instantiate(cfg.regularizer).to(device)
    _check_consistency(cfg, dataset, model)

    optimizer = instantiate(tc.optimizer)(model.parameters())
    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * tc.max_epochs
    if tc.max_steps is not None:
        total_steps = min(total_steps, tc.max_steps)
    scheduler, warmup = build_scheduler(optimizer, tc.scheduler, total_steps)

    use_bf16 = tc.precision == "bf16"
    autocast = lambda: torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16)  # noqa: E731
    grad_clip = tc.grad_clip if tc.grad_clip is not None else float("inf")

    run_cfg = OmegaConf.to_container(cfg, resolve=True)
    start_epoch, step = 0, 0
    if tc.resume:
        state = load_checkpoint(tc.resume, model, optimizer, scheduler, map_location=device)
        start_epoch, step = state["epoch"], state["step"]
        log.info(f"resumed from {tc.resume} at epoch {start_epoch}, step {step}")

    logger = MetricLogger(out_dir, OmegaConf.to_container(cfg.wandb, resolve=True), run_cfg)
    log.info(
        f"data: {dataset.path} | {len(dataset)} windows "
        f"({len(train_loader.dataset)} train / {len(val_loader.dataset)} val) | "
        f"model: {count_params(model) / 1e6:.2f}M params | device: {device} | "
        f"steps: {steps_per_epoch}/epoch, {total_steps} total, warmup {warmup}, "
        f"peak lr {tc.optimizer.lr}"
    )

    metrics: dict = {}  # last logged train metrics + last validation metrics
    model.train()
    t0, start_step = time.time(), step
    for epoch in range(start_epoch, tc.max_epochs):
        for batch in train_loader:
            if step >= total_steps:
                break
            batch = prepare_batch(batch, device, dataset.image_transform)
            with autocast():
                loss, step_metrics = compute_losses(model, objective, regularizer, batch)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at step {step}: {step_metrics}")

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            lr = optimizer.param_groups[0]["lr"]
            optimizer.step()
            scheduler.step()
            step += 1

            if step % tc.log_every == 0 or step == 1:
                metrics = {f"train/{k}": v for k, v in step_metrics.items()}
                metrics.update(lr=lr, grad_norm=grad_norm, epoch=epoch,
                               steps_per_sec=(step - start_step) / (time.time() - t0))
                logger.log(metrics, step)

        val = evaluate(model, objective, regularizer, val_loader, device, autocast,
                       max_batches=tc.limit_val_batches, image_transform=dataset.image_transform)
        logger.log(val, step)
        metrics.update(val)

        done = epoch + 1 == tc.max_epochs or step >= total_steps
        if (epoch + 1) % tc.ckpt_every_epochs == 0 or done:
            kw = dict(epoch=epoch + 1, step=step, cfg=run_cfg)
            save_checkpoint(out_dir / "checkpoints" / f"epoch_{epoch + 1}.pt",
                            model, optimizer, scheduler, **kw)
            save_checkpoint(out_dir / "checkpoint.pt", model, optimizer, scheduler, **kw)
        if done:
            break

    logger.close()
    return metrics
