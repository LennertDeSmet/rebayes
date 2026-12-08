"""Tests for the Analytic deterministic short-circuit.

Deterministic (Constraint) nodes are computed from their parents'
enumerated configurations instead of being enumerated themselves.
"""

from __future__ import annotations

import pytest
import torch

from rebayes.core.algebras import ArgmaxProduct, SumProduct
from rebayes.core.quantities import Aggregation, Evaluation, RelayQuantity
from rebayes.core.strategies import Analytic
from rebayes.families import PF, Bernoulli, Constraint, Delta, Relay
from rebayes.formal import Booleans


def exactly_one(x):
    total = x.sum(dim=-1, keepdim=True)
    return Booleans.symbol(total == 1)


def passthrough(c):
    return c


def build_chain() -> Relay:
    with Relay() as model:
        Bernoulli("x", dim=2)
        Constraint("c", exactly_one, dim=1, parents=["x"])
        Constraint("solved", passthrough, dim=1, parents=["c"])
    return model


def marginal(model, observed, strategy, bimonoid=SumProduct):
    query = RelayQuantity(model)
    if observed:
        query = Evaluation(query, observed)
    query = Aggregation(query, variables=..., bimonoid=bimonoid, strategy=strategy)
    return query


class RecordingAnalytic(Analytic):
    """Records which variables get enumerated."""

    def get_configurations(self, quantity, variables):
        self.recorded = list(variables)
        return super().get_configurations(quantity, variables)


class TestDeterministicShortCircuit:
    def test_only_free_variables_enumerated(self):
        model = build_chain()
        strategy = RecordingAnalytic()
        log_p = marginal(model, {"solved": 1.0}, strategy)()
        assert strategy.recorded == ["x"]
        assert torch.isclose(log_p.sum().exp(), torch.tensor(0.5), atol=1e-6)

    def test_argmax_through_deterministic_chain(self):
        model = build_chain()
        strategy = RecordingAnalytic()
        solution = marginal(model, {"solved": 1.0}, strategy, bimonoid=ArgmaxProduct)()
        assert strategy.recorded == ["x"]
        assert solution["x"].sum().item() == 1.0

    def test_marginal_of_everything_is_one(self):
        model = build_chain()
        log_p = marginal(model, {}, Analytic())()
        assert torch.isclose(log_p.sum().exp(), torch.tensor(1.0), atol=1e-6)

    def test_evaluation_observed_parents_are_available(self):
        # `x` is observed by the inner Evaluation; the constraints are
        # computed from that observation, so nothing is enumerated at all.
        model = build_chain()
        strategy = RecordingAnalytic()
        strategy.recorded = None
        log_p = marginal(model, {"x": torch.tensor([1.0, 0.0])}, strategy)()
        assert strategy.recorded is None
        assert torch.isclose(log_p.sum().exp(), torch.tensor(0.25), atol=1e-6)

    def test_unavailable_parents_raise(self):
        # Aggregating only `c` with its parent `x` neither given, observed,
        # nor aggregated: the conservative split enumerates `c`, and scoring it
        # is then a conditional without its condition.
        model = build_chain()
        strategy = RecordingAnalytic()
        query = RelayQuantity(model)
        query = Aggregation(
            query, variables=["c"], bimonoid=SumProduct, strategy=strategy
        )
        with pytest.raises(ValueError, match="needs its condition"):
            query()
        assert strategy.recorded == ["c"]


class Copy(PF):
    def forward(self, inputs):
        return inputs["x"]


class Copy2(PF):
    def forward(self, inputs):
        return inputs["d"] * 20.0 - 10.0


def build_delta_chain() -> Relay:
    with Relay() as model:
        Bernoulli("x", dim=1)
        Delta("d", dim=1, pf=Copy(), parents=["x"])
        Bernoulli("y", dim=1, pf=Copy2(), parents=["d"])
    return model


class TestConditionalDelta:
    def test_conditional_delta_is_deterministic(self):
        model = build_delta_chain()
        assert model._nodes["d"].deterministic is True

    def test_plain_and_data_deltas_are_not(self):
        assert Delta(dim=1).deterministic is False
        assert Delta(dim=1, pf=Copy()).deterministic is False

    def test_absent_delta_is_filled_from_parents(self):
        model = build_delta_chain()
        x = torch.ones(1, 1)
        y = torch.ones(1, 1)
        with_delta = model.log_likelihood({"x": x, "d": x, "y": y}, variables=["y"])
        without_delta = model.log_likelihood({"x": x, "y": y}, variables=["y"])
        assert torch.allclose(with_delta, without_delta)
