"""Shared fixtures: a small LeWM that runs on CPU in seconds."""

from __future__ import annotations

import pytest
import torch

from wm.models.action_encoders.mlp import Embedder
from wm.models.encoders.vit import HFViTEncoder
from wm.models.heads import MLP
from wm.models.lewm import LeWM
from wm.models.predictors.ar_transformer import ARPredictor
from wm.types import Batch

# LeWM architecture with a shallow predictor, small heads and small images
# (ViT position embeddings are interpolated, so 56x56 works with image_size=224).
D = 192
ACTION_DIM = 10  # PushT: 2-D action x frameskip 5
HISTORY = 3
IMG = 56
PREDICTOR_KWARGS = dict(
    num_frames=HISTORY, depth=2, heads=4, mlp_dim=256,
    input_dim=D, hidden_dim=D, output_dim=D, dim_head=64, dropout=0.0,
)
HEAD_HIDDEN = 256


def make_head(cls=MLP):
    return cls(D, HEAD_HIDDEN, D, norm_fn=torch.nn.BatchNorm1d)


def make_lewm() -> LeWM:
    return LeWM(
        encoder=HFViTEncoder("tiny", image_size=224, patch_size=14),
        action_encoder=Embedder(input_dim=ACTION_DIM, emb_dim=D),
        predictor=ARPredictor(**PREDICTOR_KWARGS),
        projector=make_head(),
        pred_proj=make_head(),
        history_size=HISTORY,
    )


def make_batch(b: int = 4, t: int = HISTORY + 1) -> Batch:
    return Batch(obs=torch.randn(b, t, 3, IMG, IMG), action=torch.randn(b, t - 1, ACTION_DIM))


@pytest.fixture
def model() -> LeWM:
    torch.manual_seed(0)
    return make_lewm()


@pytest.fixture
def batch() -> Batch:
    torch.manual_seed(1)
    return make_batch()
