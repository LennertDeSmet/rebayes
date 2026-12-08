"""Tests for query pipelines and the Conditional quantity.

Marginal and argmax queries are the Evaluation → Aggregation(variables=...)
pipeline; Conditional is the one genuine composition (Bayes' rule).
"""

from __future__ import annotations

import inspect
import math

import pytest
import torch

from rebayes.core.algebras import ArgmaxProduct, MaxProduct, SumProduct
from rebayes.core.quantities import (
    Aggregation,
    Conditional,
    Evaluation,
    RelayQuantity,
)
from rebayes.core.strategies import MC, Analytic
from rebayes.families import Bernoulli, Condition, Relay


def build_independent() -> Relay:
    model = Relay()
    model.add("x", Bernoulli(dim=1, pf=torch.tensor([0.8]), trainable=False))
    model.add("y", Bernoulli(dim=1, pf=torch.tensor([0.4]), trainable=False))
    return model


def build_dependent() -> Relay:
    # P(z=1 | x=0) = 0.3, P(z=1 | x=1) = 0.9  →  P(z=1) = 0.2·0.3 + 0.8·0.9
    cpt = torch.tensor([[0.3], [0.9]])
    model = Relay()
    model.add("x", Bernoulli(dim=1, pf=torch.tensor([0.8]), trainable=False))
    model.add("z", Bernoulli(dim=1, pf=cpt, parents=["x"]))
    return model


P_Z1 = 0.2 * 0.3 + 0.8 * 0.9


def build_fork() -> Relay:
    model = Relay()
    model.add("x", Bernoulli(dim=1, pf=torch.tensor([0.8]), trainable=False))
    model.add("y", Bernoulli(dim=1, pf=torch.tensor([[0.3], [0.6]]), parents=["x"]))
    model.add("z", Bernoulli(dim=1, pf=torch.tensor([[0.3], [0.9]]), parents=["x"]))
    return model


def build_slotted() -> Relay:
    # a is an open Condition slot; P(b=1 | a=1) = 0.7, P(z=1 | b) = 0.2, 0.6
    model = Relay()
    model.add("a", Condition(dim=1))
    model.add("b", Bernoulli(dim=1, pf=torch.tensor([[0.3], [0.7]]), parents=["a"]))
    model.add("y", Bernoulli(dim=1, pf=torch.tensor([[0.5], [0.4]]), parents=["b"]))
    model.add("z", Bernoulli(dim=1, pf=torch.tensor([[0.2], [0.6]]), parents=["b"]))
    return model


def marginal(model, observed, strategy, bimonoid=SumProduct):
    query = RelayQuantity(model)
    query = Evaluation(query, observed)
    query = Aggregation(query, variables=..., bimonoid=bimonoid, strategy=strategy)
    return query


class TestMarginalPipeline:
    def test_marginal_analytic(self):
        model = build_dependent()
        log_p = marginal(model, {"z": 1.0}, Analytic())()
        assert torch.isclose(log_p.sum(), torch.tensor(math.log(P_Z1)), atol=1e-6)

    def test_ellipsis_matches_explicit_rest(self):
        model = build_dependent()
        log_p_free = marginal(model, {"z": 1.0}, Analytic())()

        query = RelayQuantity(model)
        query = Evaluation(query, {"z": 1.0})
        query = Aggregation(
            query, variables=["x"], bimonoid=SumProduct, strategy=Analytic()
        )
        log_p_explicit = query()
        assert torch.isclose(log_p_free.sum(), log_p_explicit.sum())

    def test_fully_observed_is_plain_evaluation(self):
        model = build_independent()
        query = RelayQuantity(model)
        query = Evaluation(query, {"x": 1.0, "y": 0.0})
        log_p = query()
        expected = math.log(0.8) + math.log(0.6)
        assert torch.isclose(log_p.sum(), torch.tensor(expected))

    def test_marginal_mc(self):
        torch.manual_seed(42)
        model = build_dependent()
        strategy = MC(num_samples=20_000, proposal=model)
        log_p = marginal(model, {"z": 1.0}, strategy)()
        assert torch.isclose(log_p.sum().exp(), torch.tensor(P_Z1), atol=0.05)


class TestArgmaxPipeline:
    def test_argmax_given_observation(self):
        model = build_dependent()
        solution = marginal(model, {"z": 1.0}, Analytic(), bimonoid=ArgmaxProduct)()
        assert solution["x"].sum().item() == 1.0

    def test_argmax_of_joint(self):
        model = build_independent()
        query = RelayQuantity(model)
        query = Aggregation(
            query, variables=..., bimonoid=ArgmaxProduct, strategy=Analytic()
        )
        solution = query()
        assert solution["x"].sum().item() == 1.0
        assert solution["y"].sum().item() == 0.0


class TestConditional:
    def test_numerator_and_denominator_are_built_once(self):
        model = build_dependent()
        conditional = Conditional(RelayQuantity(model), {"z": 1.0}, Analytic())

        assert "value" not in inspect.signature(Conditional).parameters
        assert isinstance(conditional.inner, Evaluation)
        assert isinstance(conditional.denominator, Aggregation)
        assert conditional.denominator.quantity is conditional.inner

        numerator = conditional.inner
        denominator = conditional.denominator
        Evaluation(conditional, {"x": 1.0})()
        assert conditional.inner is numerator
        assert conditional.denominator is denominator

    def test_rest_is_every_modelled_variable_left_free(self):
        model = build_slotted()

        conditional = Conditional(RelayQuantity(model), {"z": 1.0}, Analytic())
        assert sorted(conditional.rest) == ["b", "y"]

        query = RelayQuantity(model)
        query = Evaluation(query, {"y": 1.0})
        conditional = Conditional(query, {"z": 1.0}, Analytic())
        assert conditional.rest == ["b"]

    def test_outer_bindings_of_rest_are_stripped_and_slots_pass_through(self):
        model = build_slotted()
        query = RelayQuantity(model)
        query = Conditional(query, {"z": 1.0}, Analytic())
        query = Aggregation(
            query, variables=["y"], bimonoid=SumProduct, strategy=Analytic()
        )
        query = Evaluation(query, {"b": 1.0})
        query = Evaluation(query, {"a": 1.0})

        joint = 0.7 * 0.6
        expected = joint / (0.3 * 0.2 + joint)
        log_p = query().reshape(-1)
        assert torch.allclose(log_p.exp(), torch.tensor(expected), atol=1e-6)

    def test_division_follows_the_space(self):
        model = build_dependent()
        query = RelayQuantity(model)
        query = Conditional(query, {"z": 1.0}, Analytic())
        query = Evaluation(query, {"x": 1.0})

        expected = torch.tensor(0.8 * 0.9 / P_Z1)
        p = query(space="nat").reshape(-1)
        log_p = query(space="log").reshape(-1)
        assert torch.allclose(p, expected, atol=1e-6)
        assert torch.allclose(log_p, expected.log(), atol=1e-6)

    def test_bimonoid_without_inverse_raises(self):
        model = build_dependent()
        with pytest.raises(ValueError, match="inverse"):
            Conditional(RelayQuantity(model), {"z": 1.0}, Analytic(), ArgmaxProduct)

    def test_bimonoid_whose_times_is_not_invertible_raises(self):
        from rebayes.core.algebras import Bimonoid, NonNegativeReals
        from rebayes.core.algebras.monoid import Monoid, SumMonoid
        from rebayes.core.algebras.operation import Product

        times = Monoid(Product(), torch.tensor(1.0), domain=NonNegativeReals)
        algebra = Bimonoid(
            "Opaque", NonNegativeReals, SumMonoid, times, distributive=True
        )

        model = build_dependent()
        with pytest.raises(ValueError, match="inverse"):
            Conditional(RelayQuantity(model), {"z": 1.0}, Analytic(), algebra)

    def test_division_goes_through_the_bimonoid(self):
        from rebayes.core.algebras import Bimonoid

        calls = []

        class Recording(Bimonoid):
            def oslash(self, a, b, space="log"):
                calls.append(space)
                return super().oslash(a, b, space)

        algebra = Recording(
            "Recording",
            SumProduct.domain,
            SumProduct.plus,
            SumProduct.times,
            distributive=True,
        )

        model = build_dependent()
        query = RelayQuantity(model)
        query = Conditional(query, {"z": 1.0}, Analytic(), algebra)
        query = Evaluation(query, {"x": 1.0})

        p = query(space="nat").reshape(-1)
        log_p = query(space="log").reshape(-1)

        expected = torch.tensor(0.8 * 0.9 / P_Z1)
        assert calls == ["nat", "log"]
        assert torch.allclose(p, expected, atol=1e-6)
        assert torch.allclose(log_p, expected.log(), atol=1e-6)

    def test_zero_probability_condition_gives_zero_not_nan(self):
        model = Relay()
        model.add("x", Bernoulli(dim=1, pf=torch.tensor([0.8]), trainable=False))
        model.add("z", Bernoulli(dim=1, pf=torch.tensor([[0.0], [0.0]]), parents=["x"]))

        query = RelayQuantity(model)
        query = Conditional(query, {"z": 1.0}, Analytic())
        query = Evaluation(query, {"x": 1.0})

        p = query(space="nat").reshape(-1)
        log_p = query(space="log").reshape(-1)

        assert torch.equal(p, torch.zeros(1))
        assert torch.equal(log_p, torch.full((1,), -float("inf")))

    def test_empty_condition_raises(self):
        model = build_dependent()
        with pytest.raises(ValueError):
            Conditional(RelayQuantity(model), {}, Analytic(), SumProduct)

    def test_posterior_analytic(self):
        model = build_dependent()
        query = RelayQuantity(model)
        query = Conditional(query, {"z": 1.0}, Analytic())
        query = Evaluation(query, {"x": 1.0})

        expected = 0.8 * 0.9 / P_Z1
        log_p = query().reshape(-1)
        assert torch.allclose(log_p.exp(), torch.tensor(expected), atol=1e-6)

    def test_independent_condition_is_marginal(self):
        model = build_independent()
        query = RelayQuantity(model)
        query = Conditional(query, {"y": 0.0}, Analytic())
        query = Evaluation(query, {"x": 1.0})

        log_p = query().reshape(-1)
        assert torch.allclose(log_p.exp(), torch.tensor(0.8), atol=1e-6)

    def test_sum_over_open_variables_is_one(self):
        model = build_fork()
        query = RelayQuantity(model)
        query = Conditional(query, {"z": 1.0}, Analytic())
        query = Aggregation(
            query, variables=..., bimonoid=SumProduct, strategy=Analytic()
        )

        log_mass = query().reshape(-1)
        assert torch.allclose(log_mass, torch.zeros_like(log_mass), atol=1e-6)

    def test_max_over_open_variables_is_one_under_max_product(self):
        model = build_fork()
        query = RelayQuantity(model)
        query = Conditional(query, {"z": 1.0}, Analytic(), MaxProduct)
        query = Aggregation(
            query, variables=..., bimonoid=MaxProduct, strategy=Analytic()
        )

        log_max = query().reshape(-1)
        assert torch.allclose(log_max, torch.zeros_like(log_max), atol=1e-6)
