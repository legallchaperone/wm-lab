"""Load le-wm (https://github.com/lucas-maes/le-wm) weights into `wm.models.lewm.LeWM`.

Key differences handled:
    - le-wm's `JEPA.encoder` is a raw HF `ViTModel`; wm-lab wraps it in
      `HFViTEncoder.vit`, so `encoder.*` -> `encoder.vit.*`.
    - le-wm trains through `stable_pretraining.Module(model=..., sigreg=...)`, so
      Lightning checkpoints are expected to prefix model weights with `model.` and to
      contain deterministic SIGReg buffers (`sigreg.*`), which are dropped.
      (Inferred from le-wm `train.py`; print the keys of a real checkpoint to confirm.)
    - Released le-wm weights (e.g. HF `quentinll/lewm-pusht` weights.pt) were saved with
      transformers 4.x ViT names (`encoder.layer.N.attention.attention.query`, ...);
      transformers >= 5 renamed them (`layers.N.attention.q_proj`, ...). Old names are
      rewritten when the installed transformers uses the new layout.
"""

from __future__ import annotations

import re
from collections.abc import Mapping

from torch import Tensor

# transformers 4.x ViTLayer submodule -> transformers 5.x name
_HF_VIT_V5 = {
    "attention.attention.query": "attention.q_proj",
    "attention.attention.key": "attention.k_proj",
    "attention.attention.value": "attention.v_proj",
    "attention.output.dense": "attention.o_proj",
    "intermediate.dense": "mlp.fc1",
    "output.dense": "mlp.fc2",
}
_HF_VIT_V4_LAYER = re.compile(r"^encoder\.layer\.(\d+)\.(.+)$")


def _hf_vit_uses_v5_names() -> bool:
    from transformers import ViTConfig, ViTModel

    cfg = ViTConfig(hidden_size=8, num_hidden_layers=1, num_attention_heads=1,
                    intermediate_size=8, image_size=8, patch_size=4)
    return any(k.startswith("layers.") for k in ViTModel(cfg, add_pooling_layer=False).state_dict())


def _vit_v4_to_v5(key: str) -> str:
    """ViTModel key (relative to the ViT) from transformers 4.x to 5.x naming."""
    m = _HF_VIT_V4_LAYER.match(key)
    if m is None:
        return key
    idx, rest = m.groups()
    for old, new in _HF_VIT_V5.items():
        if rest.startswith(old + "."):
            rest = new + rest[len(old):]
            break
    return f"layers.{idx}.{rest}"


def is_lewm_state_dict(state_dict: Mapping[str, Tensor]) -> bool:
    """True for a raw le-wm `JEPA` state_dict (e.g. HF `quentinll/lewm-pusht` weights.pt)."""
    return any(k.startswith(("encoder.embeddings.", "model.encoder.")) for k in state_dict)


def convert_lewm_state_dict(state_dict: Mapping[str, Tensor]) -> dict[str, Tensor]:
    """Map a le-wm `JEPA` (or Lightning-wrapped) state_dict to `LeWM` keys."""
    out: dict[str, Tensor] = {}
    v4_vit = any(k.startswith(("encoder.encoder.layer.", "model.encoder.encoder.layer."))
                 for k in state_dict)
    rename_vit = v4_vit and _hf_vit_uses_v5_names()
    for key, value in state_dict.items():
        if key.startswith("sigreg."):
            continue
        if key.startswith("model."):
            key = key[len("model.") :]
        if key.startswith("encoder."):
            vit_key = key[len("encoder.") :]
            if rename_vit:
                vit_key = _vit_v4_to_v5(vit_key)
            key = "encoder.vit." + vit_key
        out[key] = value
    return out
