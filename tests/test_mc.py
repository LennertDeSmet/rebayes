"""Tests for MC inference strategy."""

from __future__ import annotations

import torch

from rebayes.core.algebras import SumProduct
from rebayes.core.quantities import KL, Evaluation, RelayQuantity
from rebayes.core.strategies import MC, Analytic
from rebayes.families import Gaussian, Relay


def _make_vi_setup():
    """Minimal VI setup from examples/vi.py."""
    vi_model = Relay()
    vi_model.add("x", Gaussian(dim=2))

    prior = Relay()
    prior.add("x", Gaussian(dim=2))

    mc = MC(num_samples=10, proposal=vi_model)
    kld = KL(vi_model, prior, Analytic())
    return vi_model, prior, mc, kld


def test_mc_kl_finite_gradient():
    """KL computed under MC must be finite and have a gradient."""
    torch.manual_seed(0)
    vi_model, prior, mc, kld = _make_vi_setup()
    loss = kld(batch=None, space="nat")
    assert torch.isfinite(loss)
    loss.backward()


def test_mc_gradient_estimator_rloo():
    """RLOO gradient estimator must run without exception and return a tensor."""
    torch.manual_seed(0)
    vi_model = Relay()
    vi_model.add("x", Gaussian(dim=2))
    mc = MC(num_samples=10, proposal=vi_model, gradient_estimator="rloo")

    qty = RelayQuantity(vi_model)
    result = mc(qty, SumProduct, batch=None, batch_id=None, space="log")
    assert isinstance(result, torch.Tensor)


def test_mc_gradient_estimator_reinforce():
    """REINFORCE gradient estimator must run without exception and return a tensor."""
    torch.manual_seed(0)
    vi_model = Relay()
    vi_model.add("x", Gaussian(dim=2))
    mc = MC(num_samples=10, proposal=vi_model, gradient_estimator="reinforce")

    qty = RelayQuantity(vi_model)
    result = mc(qty, SumProduct, batch=None, batch_id=None, space="log")
    assert isinstance(result, torch.Tensor)


def test_mc_partial_expectation_passes_aggregation_variables():
    """MC forwards aggregation_variables to _partial_expectation_forward."""
    torch.manual_seed(0)
    vi_model = Relay()
    vi_model.add("x", Gaussian(dim=2))
    mc = MC(num_samples=5, proposal=vi_model)

    qty = RelayQuantity(vi_model)
    # Should not raise KeyError / AttributeError from missing aggregation_variables
    result = mc(
        qty,
        SumProduct,
        batch=None,
        batch_id=None,
        aggregation_variables=["x"],
        proposal=vi_model,
        space="log",
    )
    assert torch.isfinite(result)


def test_mc_rloo_expectation_of_evaluation():
    """RLOO re-evaluates an Evaluation on the sample dict MC already passed to it."""
    from rebayes.core.quantities import Expectation
    from rebayes.families import Bernoulli, Constraint
    from rebayes.formal import Booleans

    def exactly_one(x):
        total = x.sum(dim=-1, keepdim=True)
        return Booleans.symbol(total == 1)

    torch.manual_seed(0)
    with Relay() as proposal:
        Bernoulli("x", dim=2)
    with Relay() as model:
        Bernoulli("x", dim=2, trainable=False)
        Constraint("c", exactly_one, dim=1, parents=["x"])
    likelihood = model.relax(0.1).factor("c")
    mc = MC(num_samples=8, proposal=proposal, gradient_estimator="rloo")

    query = RelayQuantity(likelihood)
    query = Evaluation(query, {"c": 1.0})
    query = Expectation(proposal, query, mc)
    assert torch.isfinite(query(space="nat"))
