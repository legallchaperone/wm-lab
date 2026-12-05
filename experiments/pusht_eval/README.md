# PushT closed-loop eval: released le-wm weights

Released LeWM checkpoint (HF `quentinll/lewm-pusht` weights.pt) through `scripts/eval.py`
(le-wm protocol: 50 episodes sampled with seed 42, goal 25 steps ahead, 50-step budget,
CEM 300 samples x 30 iters, top 30, horizon 5, receding 5). Colab L4, ~110 s per run.
Env render vs dataset frame after reset: mean |diff| 0.46 / 255 (simulator matches the data).

| run | CEM seed | success |
|---|---|---|
| lewm_release_seed42 | 42 | 94.0% |
| lewm_release_cem1 | 1 | 90.0% |
| lewm_release_cem2 | 2 | 96.0% |
| **mean ± std** | | **93.3 ± 3.1** |

Paper (Table 5, 3 training seeds, same protocol): LeWM 96.0 ± 2.83, DINO-WM 92.0, PLDM 78.0.
Our spread is over CEM seeds of one checkpoint, not training seeds.
