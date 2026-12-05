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
    ├── test_smoke.py         # Fast CPU smoke test (shapes, forward/backward)
    ├── test_train.py         # Data semantics on a synthetic .h5 + end-to-end training
    └── test_parity.py        # Bit-exact parity with le-wm (needs LEWM_PATH)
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

### 3. Data

Training reads le-wm's HDF5 datasets (download from the
[le-wm HuggingFace collection](https://huggingface.co/collections/quentinll/lewm), then
`tar --zstd -xvf archive.tar.zst`). A dataset name such as `pusht_expert_train` is looked up as
`$STABLEWM_HOME/<name>.h5` or `$STABLEWM_HOME/datasets/<name>.h5` (`STABLEWM_HOME` defaults to
`~/.stable-wm`); or pass a file directly with `data.dataset.path=/path/to/file.h5`.

### 4. Train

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

### 5. Evaluate / Plan (PushT closed-loop, le-wm protocol)

Needs the PushT simulator (`stable-worldmodel==0.1.1`, as le-wm) and the dataset's
`state` column; 50 episodes, goal 25 steps ahead, 50-step budget, CEM 300x30.

```bash
uv sync --extra eval
uv run python scripts/eval.py ckpt_path=outputs/latest/checkpoint.pt     # wm-lab checkpoint
# data.name picks the .h5 under $STABLEWM_HOME, e.g. the rechunked molab copy:
uv run python scripts/eval.py ckpt_path=... data.name=pusht_expert_train_f1
# released le-wm weights (HF quentinll/lewm-pusht weights.pt) load directly too:
uv run python scripts/eval.py ckpt_path=~/.stable-wm/hf_pusht/weights.pt
```

Results (success rate, per-episode outcomes) go to `results.json` in the run dir.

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
