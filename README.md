# wm-lab

A minimal, modular **World Model from scratch** research repository built in pure PyTorch.

Designed for fast, clean ablations across encoders, dynamics predictors, training objectives, regularizers, and planners.

## Design Philosophy

- **Zero heavy framework lock-in**: Plain PyTorch modules and a transparent training loop (`bf16`, gradient clipping, checkpointing, WandB).
- **Strict separation of concerns**:
  - `WorldModel` only owns forward primitives (`encode`, `predict`, `rollout`) — no loss logic inside.
  - `objectives/` (dynamics loss) and `regularizers/` (anti-collapse / representation shaping) are decoupled for orthogonal ablations.
  - `planners/` interact with models solely through `encode` and `rollout`.
- **Explicit tensor contracts**: All trajectories follow `[B, T, ...]` conventions via typed `@dataclass` containers (`Batch`, `LossOutput`). Uses einops.

## Repository Structure

```text
wm-lab/
├── configs/                  # Composable Hydra configs (data/, model/, objective/, regularizer/, planner/)
├── experiments/              # Experiment-specific overrides and launch scripts
├── src/wm/
│   ├── types.py              # Batch & LossOutput contracts
│   ├── data/                 # Offline trajectory datasets & transforms
│   ├── envs/                 # Environment wrappers (for closed-loop eval)
│   ├── models/
│   │   ├── world_model.py    # Canonical interface: encode / predict / rollout
│   │   ├── encoders/         # Visual / state encoders (e.g., ViT)
│   │   ├── action_encoders/  # Action encoders (e.g., MLP)
│   │   └── predictors/       # Dynamics models (e.g., ARTransformer)
│   ├── objectives/           # Main prediction objectives (e.g., latent MSE)
│   ├── regularizers/         # Anti-collapse & geometry regularizers (e.g., SIGReg)
│   ├── planners/             # MPC planners & cost functions (e.g., CEM)
│   ├── engine/               # Minimal PyTorch trainer & utilities
│   └── eval/                 # Open-loop rollout error, probing, closed-loop eval
├── scripts/
│   ├── train.py              # Training entrypoint
│   └── eval.py               # Evaluation / planning entrypoint
└── tests/
    └── test_smoke.py         # Fast CPU smoke test (shapes, forward/backward)
```

## Quick Start

### 1. Environment Setup

Requires Python 3.11+ and [`uv`](https://docs.astral.sh/uv/).

```bash
git clone <your-repo-url>
cd wm-lab
uv sync --extra dev
```

### 2. Run Smoke Test

Verify shapes, forward pass, loss, and gradient flow on CPU in a few seconds:

```bash
uv run pytest tests/test_smoke.py
```

### 3. Train

```bash
# Default LeWM-style baseline
uv run python scripts/train.py \
    data=pusht \
    model=lewm_vit \
    objective=jepa_mse \
    regularizer=sigreg
```

Override any hyperparameter via Hydra CLI:

```bash
uv run python scripts/train.py \
    model=lewm_vit \
    regularizer=sigreg \
    regularizer.weight=0.09 \
    train.lr=5e-5 \
    train.batch_size=128
```

### 4. Evaluate / Plan

```bash
uv run python scripts/eval.py \
    ckpt_path=outputs/latest/checkpoint.pt \
    planner=cem
```

## Tensor Conventions

To prevent off-by-one bugs in sequence modeling, all modules adhere to:

- `obs`: `[B, T, C, H, W]`
- `action`: `[B, T - 1, A]`, where `action[:, t]` transitions `obs[:, t]` → `obs[:, t + 1]`.

## Development

Format and lint with `ruff`:

```bash
uv run ruff check .
uv run ruff format .
```

## Roadmap

- [ ] Milestone 1: Minimal LeWM decomposition (`ViT` + `ARPredictor` + `MSE` + `SIGReg`) passing CPU smoke test & parity check
- [ ] Milestone 2: Single-GPU training on offline trajectories with WandB logging (loss, grad norm, latent effective rank)
- [ ] Milestone 3: Open-loop rollout evaluation, latent linear probing, and CEM planning
