"""Numerical parity with the reference le-wm implementation.

Requires a local clone of le-wm (only its `jepa.py` / `module.py` are imported, which
depend on torch + einops). Point to it with:

    LEWM_PATH=/path/to/le-wm uv run pytest tests/test_parity.py

Skipped when LEWM_PATH is unset.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import pytest
import torch
from conftest import ACTION_DIM, HISTORY, IMG, PREDICTOR_KWARGS, make_batch, make_head, make_lewm

from wm.compat.lewm import convert_lewm_state_dict
from wm.objectives.jepa_mse import JEPAMSE
from wm.regularizers.sigreg import SIGRegRegularizer

LEWM_PATH = os.environ.get("LEWM_PATH")
pytestmark = pytest.mark.skipif(not LEWM_PATH, reason="set LEWM_PATH to a le-wm clone")


def _load(name: str):
    path = Path(LEWM_PATH) / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"lewm_ref_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def ref_modules():
    return _load("jepa"), _load("module")


@pytest.fixture
def pair(ref_modules):
    """(le-wm JEPA, wm-lab LeWM) sharing identical weights."""
    lj, lm = ref_modules
    from transformers import ViTConfig, ViTModel

    torch.manual_seed(0)
    vit = ViTModel(
        ViTConfig(image_size=224, patch_size=14, hidden_size=192, num_hidden_layers=12,
                  num_attention_heads=3, intermediate_size=768),
        add_pooling_layer=False, use_mask_token=False,
    )
    ref = lj.JEPA(
        encoder=vit,
        predictor=lm.ARPredictor(**PREDICTOR_KWARGS),
        action_encoder=lm.Embedder(input_dim=ACTION_DIM, emb_dim=192),
        projector=make_head(lm.MLP),
        pred_proj=make_head(lm.MLP),
    )
    mine = make_lewm()
    mine.load_state_dict(convert_lewm_state_dict(ref.state_dict()), strict=True)
    return ref, mine


def _lewm_inputs(b=8):
    torch.manual_seed(1)
    batch = make_batch(b=b)
    act_full = torch.cat([batch.action, torch.randn(b, 1, ACTION_DIM)], dim=1)  # le-wm: len T
    return batch, act_full


@pytest.mark.parametrize("train", [True, False])
def test_encode_predict(pair, train):
    ref, mine = pair
    ref.train(train), mine.train(train)
    batch, act_full = _lewm_inputs()
    out = ref.encode({"pixels": batch.obs.clone(), "action": act_full})
    r_pred = ref.predict(out["emb"][:, :HISTORY], out["act_emb"][:, :HISTORY])

    z = mine.encode(batch.obs)
    torch.testing.assert_close(z, out["emb"], rtol=0, atol=0)
    torch.testing.assert_close(mine.predict(z[:, :-1], batch.action), r_pred, rtol=0, atol=0)


@pytest.mark.parametrize("h,n_actions", [(3, 7), (1, 5), (2, 2)])
def test_rollout(pair, h, n_actions):
    ref, mine = pair
    ref.eval(), mine.eval()
    obs, act = torch.randn(2, h, 3, IMG, IMG), torch.randn(2, n_actions, ACTION_DIM)
    r = ref.rollout({"pixels": obs.unsqueeze(1)}, act.unsqueeze(1), history_size=HISTORY)
    torch.testing.assert_close(mine.rollout(obs, act), r["predicted_emb"][:, 0], rtol=0, atol=0)


def test_training_loss_and_grads(pair, ref_modules):
    """Matches le-wm train.py::lejepa_forward: pred_loss + lambda * SIGReg."""
    _, lm = ref_modules
    ref, mine = pair
    ref.train(), mine.train()
    batch, act_full = _lewm_inputs()
    lam = 0.09

    out = ref.encode({"pixels": batch.obs.clone(), "action": act_full})
    emb = out["emb"]
    r_pred = ref.predict(emb[:, :HISTORY], out["act_emb"][:, :HISTORY])
    ref_pred = (r_pred - emb[:, 1:]).pow(2).mean()
    torch.manual_seed(123)
    ref_loss = ref_pred + lam * lm.SIGReg()(emb.transpose(0, 1))
    ref_loss.backward()

    z = mine.encode(batch.obs)
    pred = JEPAMSE()(mine, z, batch)
    torch.manual_seed(123)
    sig = SIGRegRegularizer(weight=lam)(z)
    loss = pred.loss + sig.loss
    loss.backward()

    torch.testing.assert_close(loss, ref_loss, rtol=0, atol=0)
    ref_grads = convert_lewm_state_dict({n: p.grad for n, p in ref.named_parameters()})
    for name, p in mine.named_parameters():
        torch.testing.assert_close(p.grad, ref_grads[name], rtol=1e-4, atol=1e-6, msg=name)


def test_convert_lightning_checkpoint_keys():
    sd = {"model.encoder.a": torch.zeros(1), "model.predictor.b": torch.zeros(1),
          "sigreg.t": torch.zeros(1)}
    assert set(convert_lewm_state_dict(sd)) == {"encoder.vit.a", "predictor.b"}


def test_planning_cost_matches_get_cost(pair):
    """CEM cost (encode once + rollout_latent + latent_goal_mse) == le-wm JEPA.get_cost."""
    from einops import rearrange, repeat

    from wm.planners.costs import latent_goal_mse

    ref, mine = pair
    ref.eval()
    mine.eval()
    b, s, horizon = 1, 6, 5  # le-wm's criterion only broadcasts with solver batch_size=1
    torch.manual_seed(7)
    pixels = torch.randn(b, 1, 3, IMG, IMG)
    goal = torch.randn(b, 3, IMG, IMG)
    cand = torch.randn(b, s, horizon, ACTION_DIM)
    info = {
        "pixels": repeat(pixels, "b ... -> b s ...", s=s),
        "goal": repeat(goal, "b ... -> b s 1 ...", s=s),
        "action": torch.zeros(b, s, 1, ACTION_DIM),
    }
    with torch.no_grad():
        ref_cost = ref.get_cost(info, cand)
        z = repeat(mine.encode(pixels), "b ... -> (b s) ...", s=s)
        zg = repeat(mine.encode(goal.unsqueeze(1))[:, 0], "b ... -> (b s) ...", s=s)
        act = rearrange(cand, "b s t a -> (b s) t a")
        cost = latent_goal_mse(mine.rollout_latent(z, act), zg).view(b, s)
    torch.testing.assert_close(cost, ref_cost, rtol=1e-5, atol=1e-5)
