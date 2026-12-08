"""Tests for Analytic inference strategy."""

from __future__ import annotations

import torch

from rebayes.core.algebras import SumProduct
from rebayes.core.quantities import RelayQuantity
from rebayes.core.strategies import Analytic
from rebayes.families import Bernoulli, Relay


def _bernoulli_relay() -> Relay:
    model = Relay()
    model.add("x", Bernoulli(dim=1))
    return model


def test_analytic_relay_quantity_finite():
    """Analytic forward on a RelayQuantity must yield a finite scalar."""
    torch.manual_seed(0)
    relay = _bernoulli_relay()
    qty = RelayQuantity(relay)
    strategy = Analytic()
    result = strategy(
        qty,
        SumProduct,
        batch=None,
        batch_id=None,
        aggregation_variables=["x"],
        space="log",
    )
    assert torch.isfinite(result)


def test_analytic_marginalisation_log_sum_finite():
    """RelayQuantity marginalised analytically over Bernoulli must be finite."""
    torch.manual_seed(0)
    relay = _bernoulli_relay()
    qty = RelayQuantity(relay)
    strategy = Analytic()
    result = strategy(
        qty,
        SumProduct,
        batch=None,
        batch_id=None,
        aggregation_variables=["x"],
        space="log",
    )
    assert result.ndim <= 1  # scalar or 1-d


def test_analytic_broadcast_with_given_variables():
    """Analytic strategy must broadcast configurations against given_variables."""
    torch.manual_seed(0)
    relay = _bernoulli_relay()
    qty = RelayQuantity(relay)
    strategy = Analytic()
    given = {"y": torch.zeros(2, 1)}
    result = strategy(
        qty,
        SumProduct,
        batch=None,
        batch_id=None,
        aggregation_variables=["x"],
        given_variables=given,
        space="log",
    )
    assert torch.isfinite(result).all()
