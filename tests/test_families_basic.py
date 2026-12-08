"""Basic happy-path tests for all distribution families."""

from __future__ import annotations

import torch

from rebayes.families import Bernoulli, Beta, Categorical, Gaussian, Uniform
from rebayes.families._helpers import _concat_last_dim
from rebayes.families.base import PF


def test_bernoulli_sample_and_ll():
    torch.manual_seed(0)
    fam = Bernoulli(dim=2)
    samples = fam.sample(5)
    assert samples.shape[-1] == 2
    ll = fam.log_likelihood(samples)
    assert torch.isfinite(ll).all()


def test_gaussian_sample_and_ll():
    torch.manual_seed(0)
    fam = Gaussian(dim=2)
    samples = fam.sample(5)
    assert samples.shape[-1] == 2
    ll = fam.log_likelihood(samples)
    assert torch.isfinite(ll).all()


def test_categorical_sample_and_ll():
    torch.manual_seed(0)
    fam = Categorical(dim=3, num_categories=4)
    samples = fam.sample(5)
    assert samples.shape[-1] == 3
    ll = fam.log_likelihood(samples)
    assert torch.isfinite(ll).all()


def test_plain_categorical_accepts_two_categories():
    fam = Categorical(dim=3, num_categories=2, pf=torch.tensor([[0.25, 0.75]] * 3))
    samples = fam.sample(5)
    assert samples.shape == (5, 3)
    expected = torch.log(torch.tensor([0.25, 0.75, 0.75])).sum()
    ll = fam.log_likelihood(torch.tensor([0, 1, 1]))
    assert torch.allclose(ll, expected)


def test_beta_sample_shape():
    torch.manual_seed(0)
    fam = Beta(dim=2)
    samples = fam.sample(5)
    assert samples.shape[-1] == 2
    # Beta samples must be in (0, 1)
    assert (samples > 0).all() and (samples < 1).all()


def test_uniform_sample_shape():
    torch.manual_seed(0)
    fam = Uniform(dim=2)
    samples = fam.sample(5)
    assert samples.shape[-1] == 2


def test_uniform_get_params_accepts_kwargs():
    """_get_params accepts keyword arguments."""
    fam = Uniform(dim=1)
    result = fam._get_params(data=None)
    assert result is not None


# ---------------------------------------------------------------------------
# PF protocol tests
# ---------------------------------------------------------------------------


def test_pf_subclass_receives_dict_with_parent_names():
    """PF subclass gets inputs dict keyed by parent names."""
    received: dict = {}

    class RecordPF(PF):
        def forward(self, inputs):
            received.update(inputs)
            return torch.zeros(inputs["x"].shape[:-1].numel() or 1, 3)

    fam = Categorical(dim=1, num_categories=3, pf=RecordPF(), parents=["x"])
    cond = [torch.randn(1, 2)]
    fam.sample(1, cond)
    assert "x" in received
    assert "data" not in received


def test_pf_subclass_receives_data_when_threaded():
    """PF subclass gets 'data' key when data is passed."""
    received: dict = {}

    class RecordPF(PF):
        def forward(self, inputs):
            received.update(inputs)
            return torch.zeros(1, 3)

    fam = Categorical(dim=1, num_categories=3, pf=RecordPF(), parents=["x"])
    cond = [torch.randn(1, 2)]
    data = torch.zeros(1, 2)
    fam.sample(1, cond, data=data)
    assert "x" in received
    assert "data" in received


def test_raw_module_condition_mode_drops_data_silently():
    """nn.Module in condition mode silently ignores data — no error."""
    import torch.nn as nn

    fam = Categorical(dim=1, num_categories=3, pf=nn.Linear(2, 3), parents=["x"])
    cond = [torch.randn(1, 2)]
    data = torch.zeros(1, 2)
    samples = fam.sample(1, cond, data=data)
    assert samples.shape[-1] == 1


def test_raw_module_data_mode():
    """nn.Module with no parents routes data directly to module."""
    import torch.nn as nn

    fam = Gaussian(dim=1, pf=nn.Linear(2, 2))
    data = torch.randn(1, 2)
    samples = fam.sample(1, data)
    assert samples.shape[-1] == 1


def test_data_categorical_accepts_two_categories():
    import torch.nn as nn

    torch.manual_seed(0)
    fam = Categorical(dim=3, num_categories=2, pf=nn.Linear(2, 6))
    data = torch.randn(4, 2)
    samples = fam.sample(5, data)
    assert samples.shape == (5, 4, 3)
    assert fam.log_likelihood(samples, data).shape == (5, 4)


def test_cpt_rejects_data():
    """CPT-parametrised Bernoulli raises ValueError when data is passed."""
    import pytest

    fam = Bernoulli(dim=1, pf=torch.rand(2, 2), parents=[0, 1])
    cond = [torch.tensor([0]), torch.tensor([0])]
    with pytest.raises((ValueError, TypeError)):
        fam.sample(1, cond, data=torch.zeros(1))


def test_concat_last_dim_shape_mismatch_error():
    """_concat_last_dim raises informative ValueError when batch prefixes differ."""
    import pytest

    t1 = torch.randn(2, 3)  # batch prefix (2,)
    t2 = torch.randn(4, 3)  # batch prefix (4,) — mismatch
    with pytest.raises(ValueError, match="batch"):
        _concat_last_dim([t1, t2])


def test_fixed_bernoulli_prior_exactly_zero_and_one():
    """Non-trainable priors keep exact 0/1 — no silent 1e-7 leak."""
    fam = Bernoulli(dim=2, pf=torch.tensor([0.0, 1.0]), trainable=False)
    samples = fam.sample(100)
    assert torch.all(samples[..., 0] == 0)
    assert torch.all(samples[..., 1] == 1)
    log_p = fam.log_likelihood(torch.tensor([[0.0, 1.0]]))
    assert log_p.sum().item() == 0.0
    log_p = fam.log_likelihood(torch.tensor([[1.0, 1.0]]))
    assert torch.isneginf(log_p.sum())


def test_trainable_bernoulli_prior_stays_finite():
    """Trainable init clamps boundary probabilities to keep logits finite."""
    fam = Bernoulli(dim=2, pf=torch.tensor([0.0, 1.0]), trainable=True)
    assert torch.all(torch.isfinite(fam.pf))
