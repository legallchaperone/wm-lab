"""Load le-wm (https://github.com/lucas-maes/le-wm) weights into `wm.models.lewm.LeWM`.

Key differences handled:
    - le-wm's `JEPA.encoder` is a raw HF `ViTModel`; wm-lab wraps it in
      `HFViTEncoder.vit`, so `encoder.*` -> `encoder.vit.*`.
    - le-wm trains through `stable_pretraining.Module(model=..., sigreg=...)`, so
      Lightning checkpoints are expected to prefix model weights with `model.` and to
      contain deterministic SIGReg buffers (`sigreg.*`), which are dropped.
      (Inferred from le-wm `train.py`; print the keys of a real checkpoint to confirm.)
"""

from __future__ import annotations

from collections.abc import Mapping

from torch import Tensor


def convert_lewm_state_dict(state_dict: Mapping[str, Tensor]) -> dict[str, Tensor]:
    """Map a le-wm `JEPA` (or Lightning-wrapped) state_dict to `LeWM` keys."""
    out: dict[str, Tensor] = {}
    for key, value in state_dict.items():
        if key.startswith("sigreg."):
            continue
        if key.startswith("model."):
            key = key[len("model.") :]
        if key.startswith("encoder."):
            key = "encoder.vit." + key[len("encoder.") :]
        out[key] = value
    return out
