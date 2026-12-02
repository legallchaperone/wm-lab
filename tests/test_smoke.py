"""Fast CPU smoke test: shapes, forward/backward, gradient flow."""

from __future__ import annotations

import pytest
import torch
from conftest import ACTION_DIM, HISTORY, IMG, D, make_batch
from hydra import compose, initialize
from hydra.utils import instantiate
from torch import nn

from wm.models.world_model import WorldModel
from wm.objectives.jepa_mse import JEPAMSE
from wm.regularizers.sigreg import SIGRegRegularizer
from wm.types import Batch, LossOutput


def test_encode_predict_shapes(model, batch):
    z = model.encode(batch.obs)
    assert z.shape == (4, HISTORY + 1, D)
    assert model.predict(z[:, :-1], batch.action).shape == (4, HISTORY, D)


@pytest.mark.parametrize("h,n_actions", [(3, 7), (1, 5), (2, 2)])
def test_rollout_shape(model, h, n_actions):
    model.eval()
    z = model.rollout(torch.randn(2, h, 3, IMG, IMG), torch.randn(2, n_actions, ACTION_DIM))
    assert z.shape == (2, n_actions + 1, D)  # H encoded + K = n_actions - H + 1 predicted


def test_rollout_first_states_are_encodings(model):
    model.eval()
    obs = torch.randn(2, 2, 3, IMG, IMG)
    z = model.rollout(obs, torch.randn(2, 4, ACTION_DIM))
    torch.testing.assert_close(z[:, :2], model.encode(obs))


def test_eval_rollout_has_no_cross_sample_leakage(model):
    """In eval mode BatchNorm uses running stats, so samples must not affect each other."""
    model.eval()
    obs, act = torch.randn(3, 1, 3, IMG, IMG), torch.randn(3, 4, ACTION_DIM)
    joint = model.rollout(obs, act)
    single = model.rollout(obs[:1], act[:1])
    torch.testing.assert_close(joint[:1], single)


def test_loss_backward_reaches_all_params(model, batch):
    model.train()
    z = model.encode(batch.obs)
    outs = [JEPAMSE()(model, z, batch), SIGRegRegularizer(weight=0.09)(z)]
    assert all(isinstance(o, LossOutput) for o in outs)
    loss = sum(o.loss for o in outs)
    assert loss.ndim == 0 and torch.isfinite(loss)
    assert set().union(*(o.metrics for o in outs)) == {"pred_loss", "sigreg_loss"}
    assert all(not v.requires_grad for o in outs for v in o.metrics.values())

    loss.backward()
    missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert not missing, f"no gradient for: {missing}"


def test_rollout_is_differentiable_wrt_actions(model):
    model.eval()
    for blk in model.predictor.transformer.layers:  # adaLN-zero init ignores actions at init
        nn.init.normal_(blk.adaLN_modulation[-1].weight, std=0.02)
    act = torch.randn(2, 4, ACTION_DIM, requires_grad=True)
    model.rollout(torch.randn(2, 1, 3, IMG, IMG), act)[:, -1].sum().backward()
    assert act.grad is not None and act.grad.abs().sum() > 0


def test_objective_rejects_window_longer_than_history(model):
    b = make_batch(t=HISTORY + 2)
    with pytest.raises(ValueError, match="history_size"):
        JEPAMSE()(model, model.encode(b.obs), b)


def test_batch_validation():
    obs = torch.randn(2, 4, 3, 8, 8)
    Batch(obs, torch.randn(2, 3, 2), proprio=torch.randn(2, 4, 5))
    with pytest.raises(ValueError, match="T - 1"):
        Batch(obs, torch.randn(2, 4, 2))  # le-wm layout (same length as obs)
    with pytest.raises(ValueError, match="proprio"):
        Batch(obs, torch.randn(2, 3, 2), proprio=torch.randn(2, 3, 5))


def test_world_model_is_abstract():
    with pytest.raises(TypeError):
        WorldModel(history_size=3)


def test_base_rollout_supports_patch_latents():
    """The shared rollout must work for [B, T, N, D] latents (e.g. DINO-WM)."""

    class PatchToy(WorldModel):
        def __init__(self):
            super().__init__(history_size=3)
            self.lin = nn.Linear(8 + 2, 8)

        def encode(self, obs):
            return obs.flatten(2)[..., : 16 * 8].reshape(*obs.shape[:2], 16, 8)

        def predict(self, z, action):
            a = action[:, :, None].expand(-1, -1, z.size(2), -1)
            return self.lin(torch.cat([z, a], dim=-1))

    z = PatchToy().rollout(torch.randn(2, 3, 3, 8, 8), torch.randn(2, 6, 2))
    assert z.shape == (2, 7, 16, 8)


def test_loss_configs_instantiate():
    with initialize(version_base=None, config_path="../configs"):
        cfg = compose("config")
    assert isinstance(instantiate(cfg.objective), JEPAMSE)
    reg = instantiate(cfg.regularizer)
    assert isinstance(reg, SIGRegRegularizer) and reg.weight == 0.09
