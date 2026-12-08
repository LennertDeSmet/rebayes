"""Tests for rebayes.core.conduit.Conduit."""

from __future__ import annotations

import torch

from rebayes.core.conduit import Conduit
from rebayes.core.quantities import KL
from rebayes.core.strategies import Analytic
from rebayes.families import Gaussian, Relay


def _make_conduit() -> Conduit:
    vi_model = Relay()
    vi_model.add("x", Gaussian(dim=2))

    prior = Relay()
    prior.add("x", Gaussian(dim=2))

    loss = KL(vi_model, prior, Analytic())
    return Conduit(loss, lr=1e-3, space="nat")


def test_conduit_instantiation():
    conduit = _make_conduit()
    assert conduit is not None
    assert conduit.loss is not None


def test_conduit_forward_finite():
    conduit = _make_conduit()
    result = conduit.forward(batch=None)
    assert torch.isfinite(result)


def test_conduit_training_step_finite():
    conduit = _make_conduit()
    loss = conduit.training_step(batch=None, batch_idx=0)
    assert torch.isfinite(loss)


def test_conduit_evaluate_metrics_without_metric():
    conduit = _make_conduit()
    assert conduit.evaluate_metrics(batch=None, batch_idx=0) == {}


def test_conduit_evaluate_metrics_named():
    conduit = _make_conduit()
    conduit.metric = torch.nn.ModuleDict({"kl": conduit.loss})

    values = conduit.evaluate_metrics(batch=None, batch_idx=0)

    assert set(values) == {"kl"}
    assert torch.isfinite(values["kl"])


def test_conduit_evaluate_metrics_unnamed_is_keyed_metric():
    conduit = _make_conduit()
    conduit.metric = conduit.loss

    values = conduit.evaluate_metrics(batch=None, batch_idx=0)

    assert set(values) == {"metric"}


def test_conduit_configure_optimizers():
    conduit = _make_conduit()
    opt = conduit.configure_optimizers()
    assert opt is not None
