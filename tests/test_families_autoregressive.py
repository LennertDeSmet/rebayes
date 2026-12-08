"""Tests for the autoregressive variant of the Categorical family."""

from __future__ import annotations

import importlib.util
import inspect
import math

import pytest
import torch
from torch import nn

from rebayes.core.algebras import DomainError
from rebayes.families import Categorical
from rebayes.families.categorical import CategoricalPDF, DataCategorical


class PreviousStepNet(nn.Module):
    """Look up step t's logits by its position and the value at step t - 1."""

    def __init__(self, num_steps: int, num_categories: int) -> None:
        super().__init__()
        self.table = nn.Parameter(
            torch.randn(num_steps, num_categories + 1, num_categories)
        )

    def forward(self, steps: torch.Tensor, data: torch.Tensor) -> torch.Tensor:
        mask = self.table.shape[1] - 1
        start = torch.full_like(steps[..., :1, :], mask)
        previous = torch.cat([start, steps[..., :-1, :]], dim=-2)

        position = torch.arange(steps.shape[-2]).view(-1, 1)
        position = position.expand_as(previous)
        return self.table[position, previous]


class SuccessorNet(nn.Module):
    """Favour (previous value + 1) mod C and record every input."""

    def __init__(self, num_categories: int) -> None:
        super().__init__()
        self.num_categories = num_categories
        self.calls: list[torch.Tensor] = []

    def forward(self, steps: torch.Tensor, data: torch.Tensor) -> torch.Tensor:
        self.calls.append(steps.clone())

        start = torch.full_like(steps[..., :1, :], self.num_categories)
        previous = torch.cat([start, steps[..., :-1, :]], dim=-2)

        successor = (previous + 1) % self.num_categories
        successor = nn.functional.one_hot(successor, self.num_categories)
        return 50.0 * successor.float()


class ConstantNet(nn.Module):
    """Returns the same per-category values for every step."""

    def __init__(self, values: list[float]) -> None:
        super().__init__()
        self.values = torch.tensor(values)

    def forward(self, steps: torch.Tensor, data: torch.Tensor) -> torch.Tensor:
        return self.values.expand(*steps.shape, len(self.values))


def _data(batch: int = 5) -> torch.Tensor:
    return torch.zeros(batch, 1)


def test_num_steps_builds_the_autoregressive_variant():
    from rebayes.families import AutoregressiveCategorical

    family = Categorical(dim=2, num_categories=3, num_steps=4, pf=PreviousStepNet(4, 3))

    assert isinstance(family, AutoregressiveCategorical)
    assert isinstance(family, CategoricalPDF)
    assert family.dim == 8
    assert family.step_dim == 2
    assert family.num_steps == 4
    assert family.num_categories == 3


def test_factory_without_num_steps_returns_plain_variants():
    from rebayes.families import AutoregressiveCategorical

    plain = Categorical(dim=2, num_categories=3)
    data = Categorical(dim=2, num_categories=3, pf=nn.Linear(1, 6))

    assert type(plain) is Categorical
    assert type(data) is DataCategorical
    assert not isinstance(data, AutoregressiveCategorical)


def test_num_steps_requires_a_network_and_no_parents():
    with pytest.raises(ValueError, match="num_steps"):
        Categorical(dim=2, num_categories=3, num_steps=4)
    with pytest.raises(ValueError, match="num_steps"):
        Categorical(dim=2, num_categories=3, num_steps=4, pf=torch.full((2, 3), 1 / 3))
    with pytest.raises(ValueError, match="num_steps"):
        Categorical(
            dim=2,
            num_categories=3,
            num_steps=4,
            pf=PreviousStepNet(4, 3),
            parents=["x"],
        )


def test_autoregressive_api_has_no_block_size():
    from rebayes.families import AutoregressiveCategorical

    variant = inspect.signature(AutoregressiveCategorical).parameters
    factory = inspect.signature(Categorical.__new__).parameters

    assert "num_steps" in variant
    assert "num_steps" in factory
    assert "block_size" not in variant
    assert "block_size" not in factory
    assert importlib.util.find_spec("rebayes.families.autoregressive") is None


def test_sampling_and_log_likelihood_go_through_categorical_pdf(monkeypatch):
    torch.manual_seed(0)
    dist_calls = []
    likelihood_calls = []
    get_dist = CategoricalPDF._get_dist
    log_likelihood_fn = CategoricalPDF._log_likelihood_fn

    def spy_get_dist(self, params):
        dist_calls.append(params.shape)
        return get_dist(self, params)

    def spy_log_likelihood_fn(self, x, params):
        likelihood_calls.append(params.shape)
        return log_likelihood_fn(self, x, params)

    monkeypatch.setattr(CategoricalPDF, "_get_dist", spy_get_dist)
    monkeypatch.setattr(CategoricalPDF, "_log_likelihood_fn", spy_log_likelihood_fn)

    family = Categorical(dim=2, num_categories=3, num_steps=4, pf=PreviousStepNet(4, 3))
    samples = family.sample(6, data=_data(5))
    family.log_likelihood(samples, data=_data(5))

    assert len(dist_calls) == 4
    assert len(likelihood_calls) == 1


def test_sampling_is_sequential_and_conditioned_on_previous_steps():
    net = SuccessorNet(num_categories=3)
    family = Categorical(dim=2, num_categories=3, num_steps=4, pf=net)

    samples = family.sample(6, data=_data(5))

    assert samples.shape == (6, 5, 8)
    assert samples.dtype == torch.long
    expected = torch.tensor([1, 1, 2, 2, 0, 0, 1, 1])
    assert torch.equal(samples, expected.expand(6, 5, 8))

    assert len(net.calls) == 4
    for t, steps in enumerate(net.calls):
        assert steps.shape == (6, 5, 4, 2)
        assert (steps[..., t:, :] == 3).all()
        assert (steps[..., :t, :] < 3).all()


def test_log_likelihood_is_the_sum_of_per_step_log_probs():
    torch.manual_seed(0)
    net = PreviousStepNet(num_steps=3, num_categories=4)
    family = Categorical(dim=2, num_categories=4, num_steps=3, pf=net)
    x = torch.randint(0, 4, (2, 5, 6))

    log_likelihood = family.log_likelihood(x.float(), data=_data(5))

    steps = x.view(2, 5, 3, 2)
    log_probs = torch.log_softmax(net.table, dim=-1)
    reference = torch.zeros(2, 5)
    for t in range(3):
        for j in range(2):
            previous = steps[..., t - 1, j] if t > 0 else torch.full((2, 5), 4)
            reference += log_probs[t, previous, steps[..., t, j]]

    assert log_likelihood.shape == (2, 5)
    assert torch.allclose(log_likelihood, reference, atol=1e-5)

    log_likelihood.sum().backward()
    assert net.table.grad.abs().sum() > 0


def test_generate_samples_the_full_sequence():
    family = Categorical(dim=2, num_categories=3, num_steps=4, pf=PreviousStepNet(4, 3))

    generated = family.generate(3, _data(2))

    assert generated.shape == (3, 2, 8)


def test_prob_parameters_are_checked_against_the_simplex():
    valid = Categorical(
        dim=2,
        num_categories=3,
        num_steps=2,
        pf=ConstantNet([1 / 3] * 3),
        parametrisation="prob",
    )
    invalid = Categorical(
        dim=2,
        num_categories=3,
        num_steps=2,
        pf=ConstantNet([1.0] * 3),
        parametrisation="prob",
    )
    x = torch.zeros(5, 4)

    log_likelihood = valid.log_likelihood(x, data=_data(5))
    assert torch.allclose(
        log_likelihood, torch.full((5,), 4 * math.log(1 / 3)), atol=1e-5
    )

    with pytest.raises(DomainError):
        invalid.log_likelihood(x, data=_data(5))
    with pytest.raises(DomainError):
        invalid.sample(2, data=_data(5))


def test_binary_steps_are_accepted():
    family = Categorical(
        dim=1, num_categories=2, num_steps=3, pf=ConstantNet([0.0, 0.0])
    )

    samples = family.sample(4, data=_data(5))
    log_likelihood = family.log_likelihood(samples, data=_data(5))

    assert samples.shape == (4, 5, 3)
    assert int(samples.max()) <= 1
    assert torch.allclose(
        log_likelihood, torch.full((4, 5), 3 * math.log(0.5)), atol=1e-5
    )
