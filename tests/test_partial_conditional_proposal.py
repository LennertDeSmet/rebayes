"""A partial aggregation over a *conditional* node divides by that conditional.

The variables being aggregated may have parents that are not themselves
aggregated — a proposal head conditioned on pinned structurals is the standard
case. The importance weight then has to be `1/(N q(v | pa(v)))`; reading the
density off the aggregated subset alone drops the factor entirely and silently
weights by `1/N`.
"""

from __future__ import annotations

import math

import pytest
import torch

from rebayes.core.algebras import SumProduct
from rebayes.core.quantities import Aggregation, Evaluation, RelayQuantity
from rebayes.core.strategies import MC, SNIS
from rebayes.families import Bernoulli, Delta, Relay

P_B_GIVEN_PIN = 0.9


def pinned_chain() -> Relay:
    """`b` conditioned on a pinned `a`, the shape of a proposal head."""
    model = Relay()
    model.add("a", Delta(dim=1, pf=torch.tensor([1.0]), trainable=False))
    model.add(
        "b", Bernoulli(dim=1, pf=torch.tensor([[0.1], [P_B_GIVEN_PIN]]), parents=["a"])
    )
    return model


def aggregate_b(model: Relay, strategy) -> Aggregation:
    """Aggregate `b`, binding the pinned parent the quantity needs to score it."""
    query = RelayQuantity(model)
    query = Evaluation(query, {"a": torch.tensor([1.0])})
    return Aggregation(query, variables=["b"], bimonoid=SumProduct, strategy=strategy)


def test_partial_mc_normalises_over_a_conditional_node():
    # q(b|a) is both the quantity and the proposal, so every term is exactly 1
    # and the estimate is log 1 for any draw. Dropping the factor gives
    # log E[q(b|a)], which is log 0.82 here.
    model = pinned_chain()
    torch.manual_seed(0)
    log_total = aggregate_b(model, MC(256, model))()

    assert float(log_total.reshape(-1)[0]) == pytest.approx(0.0, abs=1e-5)
    dropped = math.log(P_B_GIVEN_PIN**2 + (1 - P_B_GIVEN_PIN) ** 2)
    assert float(log_total.reshape(-1)[0]) != pytest.approx(dropped, abs=1e-2)


def test_partial_snis_weights_are_uniform_when_the_target_is_the_proposal():
    # w = target/q = 1 for every sample, so the self-normalised aggregation is
    # the plain log-mean-exp of the values.
    model = pinned_chain()
    target = Evaluation(RelayQuantity(model), {"a": torch.tensor([1.0])})
    torch.manual_seed(0)
    log_total = aggregate_b(model, SNIS(256, proposal=model, target=target))()

    torch.manual_seed(0)
    drawn = model.sample(256, as_dict=True)
    values = model.log_likelihood(
        {name: value.unsqueeze(-2) for name, value in drawn.items()}, variables=["b"]
    )
    expected = torch.logsumexp(values.reshape(-1), dim=0) - math.log(256)

    assert float(log_total.reshape(-1)[0]) == pytest.approx(float(expected), abs=1e-5)
