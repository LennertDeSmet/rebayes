"""Tests for ELBO/NELBO and Constraint relaxation."""

from __future__ import annotations

import pytest
import torch

from rebayes.core.quantities import (
    ELBO,
    KL,
    NELBO,
    Evaluation,
    Expectation,
)
from rebayes.core.strategies import MC, Analytic
from rebayes.families import Bernoulli, Constraint, Relay
from rebayes.formal import Booleans


def exactly_one(x):
    total = x.sum(dim=-1, keepdim=True)
    return Booleans.symbol(total == 1)


def build_model(relaxation: float | None) -> Relay:
    with Relay() as model:
        Bernoulli("x", dim=2, trainable=False)
        Constraint("c", exactly_one, dim=1, parents=["x"])
    return model if relaxation is None else model.relax(relaxation)


def build_proposal() -> Relay:
    with Relay() as proposal:
        Bernoulli("x", dim=2)
    return proposal


class TestELBO:
    def test_direct_matches_decomposition(self):
        model = build_model(relaxation=0.1)
        proposal = build_proposal()
        mc = MC(num_samples=256, proposal=proposal, gradient_estimator="rloo")

        torch.manual_seed(7)
        direct = ELBO(proposal, model, {"c": 1.0}, mc, kl_strategy=Analytic())()

        prior = model.factor("x")
        likelihood = model.factor("c")
        ll = likelihood.quantity("log")
        ll = Evaluation(ll, {"c": 1.0})
        expected_ll = Expectation(proposal, ll, mc)
        kl = KL(proposal, prior, Analytic())

        torch.manual_seed(7)
        decomposed = expected_ll(space="nat") - kl(space="nat")
        assert torch.isclose(direct, decomposed)

    def test_soft_likelihood_matches_hand_computed_elbo(self):
        # ELBO = E_q[log p(y=1 | x)] - KL(q || p(x)), not E_q[p(y=1 | x)] - KL.
        with Relay() as model:
            Bernoulli("x", dim=1, pf=torch.tensor([0.3]), trainable=False)
            Bernoulli(
                "y",
                dim=1,
                pf=torch.tensor([[0.2], [0.9]]),
                parents=["x"],
                trainable=False,
            )
        with Relay() as proposal:
            Bernoulli("x", dim=1, pf=torch.tensor([0.6]), trainable=False)
        mc = MC(num_samples=20000, proposal=proposal)

        torch.manual_seed(7)
        elbo = ELBO(proposal, model, {"y": 1.0}, mc, kl_strategy=Analytic())()

        q = torch.tensor([0.4, 0.6])
        prior = torch.tensor([0.7, 0.3])
        likelihood = torch.tensor([0.2, 0.9])
        expected_ll = (q * likelihood.log()).sum()
        kl = (q * (q / prior).log()).sum()
        assert torch.isclose(elbo, expected_ll - kl, atol=0.03)

    def test_nelbo_is_negative_elbo(self):
        model = build_model(relaxation=0.1)
        proposal = build_proposal()
        mc = MC(num_samples=64, proposal=proposal, gradient_estimator="rloo")

        torch.manual_seed(7)
        elbo = ELBO(proposal, model, {"c": 1.0}, mc, kl_strategy=Analytic())()
        torch.manual_seed(7)
        nelbo = NELBO(proposal, model, {"c": 1.0}, mc, kl_strategy=Analytic())()
        assert torch.isclose(nelbo, -elbo)

    def test_relaxation_controls_violation_penalty(self):
        # A hard constraint assigns a violating sample likelihood exactly zero,
        # so E_q[log L] is -inf and the NELBO is +inf.
        proposal = build_proposal()
        mc = MC(num_samples=256, proposal=proposal, gradient_estimator="rloo")

        torch.manual_seed(7)
        relaxed = NELBO(
            proposal, build_model(0.1), {"c": 1.0}, mc, kl_strategy=Analytic()
        )()
        torch.manual_seed(7)
        hard = NELBO(
            proposal, build_model(None), {"c": 1.0}, mc, kl_strategy=Analytic()
        )()
        assert torch.isfinite(relaxed)
        # +inf, and specifically not nan: the value/gradient splice in
        # MC._splice must not turn an infinite expectation into nan.
        assert not torch.isnan(hard)
        assert hard.item() == float("inf")
        assert relaxed.item() < hard.item()

    def test_gradients_reach_proposal(self):
        model = build_model(relaxation=0.1)
        proposal = build_proposal()
        mc = MC(num_samples=64, proposal=proposal, gradient_estimator="rloo")

        torch.manual_seed(7)
        loss = NELBO(proposal, model, {"c": 1.0}, mc, kl_strategy=Analytic())()
        loss.backward()
        grads = [p.grad for p in proposal.parameters()]
        assert grads and all(g is not None for g in grads)

    def test_empty_observed_raises(self):
        model = build_model(relaxation=0.1)
        proposal = build_proposal()
        mc = MC(num_samples=8, proposal=proposal)
        with pytest.raises(ValueError):
            ELBO(proposal, model, {}, mc)

    def test_unmodelled_latent_raises(self):
        # A non-deterministic, non-observed node not covered by the proposal.
        with Relay() as model:
            Bernoulli("x", dim=2, trainable=False)
            Bernoulli("y", dim=1, trainable=False)
            Constraint("c", exactly_one, dim=1, parents=["x"])
        model = model.relax(0.1)
        proposal = build_proposal()
        mc = MC(num_samples=8, proposal=proposal)
        with pytest.raises(ValueError):
            ELBO(proposal, model, {"c": 1.0}, mc)


class TestDeterministicCompletion:
    def test_partial_dict_evaluates_downstream_constraint(self):
        # `c` absent from the dict: its value is completed from `x`, so the
        # downstream factor is evaluated instead of silently skipped.
        with Relay() as model:
            Bernoulli("x", dim=2, trainable=False)
            Constraint("c", exactly_one, dim=1, parents=["x"])
            Constraint("solved", lambda c: c, dim=1, parents=["c"])
        # x=[1,1] violates `c`, so P(solved=1 | c=0) collapses to the 1e-10
        # floor (log ≈ -23). A silent skip would give just the x prior,
        # 2·log(0.5) ≈ -1.39.
        log_p = model.log_likelihood(
            {"x": torch.tensor([1.0, 1.0]), "solved": torch.tensor([1.0])}
        )
        assert log_p.sum().item() < -20.0
