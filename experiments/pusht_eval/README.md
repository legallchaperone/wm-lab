# PushT closed-loop eval: released le-wm weights

- Checkpoint: HF `quentinll/lewm-pusht` `weights.pt`
- Dataset: `pusht_expert_train.h5` (HF `quentinll/lewm-pusht`)
- Command: `scripts/eval.py ckpt_path=<weights.pt> [planner.seed=S]`
- Episodes: 50, sampled with seed 42
- Goal offset: 25 steps; eval budget: 50 steps
- CEM: 300 samples, 30 iterations, top-k 30, var_scale 1.0, horizon 5, action_block 5, receding_horizon 5
- Env: `swm/PushT-v1`, stable-worldmodel 0.1.1, resolution 224
- Hardware: Colab L4

| run | planner.seed | success rate | eval time | reset render gap (mean abs, /255) |
|---|---|---|---|---|
| lewm_release_seed42 | 42 | 94.0% | 110 s | 0.46 |
| lewm_release_cem1 | 1 | 90.0% | 110 s | |
| lewm_release_cem2 | 2 | 96.0% | 110 s | |

Mean ± std (n=3): 93.3 ± 3.1

Paper (arXiv 2603.19312, Table 5), PushT success rate: LeWM 96.0 ± 2.83, DINO-WM 92.0 ± 1.63, PLDM 78.0 ± 5.0
