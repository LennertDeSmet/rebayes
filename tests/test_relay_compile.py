"""Tests for rebayes.families.relay: building, compiling, and sampling."""

from __future__ import annotations

import torch

from rebayes.families import Gaussian, Relay
from rebayes.families.gaussian import ConditionalGaussian


def _simple_cpf(cond: torch.Tensor) -> torch.Tensor:
    params = torch.zeros(*cond.shape[:-1], 4)
    params[..., :2] = cond
    return params


def test_three_node_chain_sample_shape():
    torch.manual_seed(0)
    model = Relay()
    model.add("a", Gaussian(dim=2))
    model.add("b", Gaussian(dim=2))
    model.add("c", ConditionalGaussian(dim=2, cpf=_simple_cpf), parents=["a"])

    samples = model.sample(5)
    assert samples.shape == (5, 6)  # 3 × dim=2


def test_three_node_chain_sample_as_dict():
    torch.manual_seed(0)
    model = Relay()
    model.add("a", Gaussian(dim=2))
    model.add("b", Gaussian(dim=2))
    model.add("c", ConditionalGaussian(dim=2, cpf=_simple_cpf), parents=["a"])

    sample_dict = model.sample(5, as_dict=True)
    assert isinstance(sample_dict, dict)
    assert set(sample_dict.keys()) == {"a", "b", "c"}
    for v in sample_dict.values():
        assert v.shape[0] == 5


def test_relay_log_likelihood_finite():
    torch.manual_seed(0)
    model = Relay()
    model.add("a", Gaussian(dim=2))
    model.add("b", Gaussian(dim=2))

    samples = model.sample(5)
    ll = model.log_likelihood(samples)
    assert torch.isfinite(ll).all()
