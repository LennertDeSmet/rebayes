"""Tests for FunctionPF and the Constraint node factory."""

from __future__ import annotations

import math
import warnings

import pytest
import torch

from rebayes.core.algebras import SumProduct
from rebayes.core.quantities import (
    Aggregation,
    Conditional,
    Evaluation,
    RelayQuantity,
)
from rebayes.core.strategies import Analytic
from rebayes.families import Bernoulli, Constraint, FunctionPF, Relay
from rebayes.formal import Booleans


def satisfaction(model) -> torch.Tensor:
    query = RelayQuantity(model)
    query = Evaluation(query, {"c": 1.0})
    query = Aggregation(query, variables=..., bimonoid=SumProduct, strategy=Analytic())
    return query()


def exactly_one(x):
    total = x.sum(dim=-1, keepdim=True)
    return Booleans.symbol(total == 1)


def exactly_one_formal(x):
    total = x.sum(dim=-1, keepdim=True)
    constraint = torch.eq(total, 1)
    constraint = constraint.long()
    return Booleans.symbol(constraint)


def build_model(fn=exactly_one) -> Relay:
    with Relay() as model:
        Bernoulli("x", dim=2)
        Constraint("c", fn, dim=1, parents=["x"])
    return model


class TestFunctionPF:
    def test_binds_by_parameter_name(self):
        pf = FunctionPF(exactly_one)
        out = pf({"x": torch.tensor([[1.0, 0.0]]), "data": None})
        assert out.tensor.shape == (1, 1)
        assert out.tensor.item() == 1

    def test_missing_input_raises(self):
        def both(rows, columns):
            return rows & columns

        pf = FunctionPF(both)
        with pytest.raises(ValueError):
            pf({"rows": torch.tensor([1]), "boxes": torch.tensor([1])})

    def test_single_unmatched_parameter_takes_concatenated_parents(self):
        # A single parameter whose name matches no parent receives all
        # parents concatenated, positionally.
        pf = FunctionPF(exactly_one)
        out = pf({"parent_0": torch.tensor([[1.0, 0.0]])})
        assert out.tensor.item() == 1

    def test_plain_callable_as_bernoulli_pf(self):
        model = Relay()
        model.add("x", Bernoulli(dim=2))
        model.add(
            "c",
            Bernoulli(dim=1, pf=exactly_one, parametrisation="prob", parents=["x"]),
        )
        log_p = satisfaction(model)
        assert torch.isclose(log_p.sum().exp(), torch.tensor(0.5), atol=1e-6)


class TestConstraint:
    def test_marked_deterministic(self):
        node = Constraint(pf=exactly_one, dim=1, parents=["x"])
        assert node.deterministic is True

    def test_registers_with_active_relay(self):
        model = build_model()
        assert "c" in model.get_variables()

    def test_satisfaction_probability(self):
        model = build_model()
        log_p = satisfaction(model)
        assert torch.isclose(log_p.sum().exp(), torch.tensor(0.5), atol=1e-6)

    def test_conditional_on_satisfying_assignment(self):
        model = build_model()
        posterior = RelayQuantity(model)
        posterior = Conditional(posterior, {"x": torch.tensor([1.0, 0.0])}, Analytic())
        posterior = Evaluation(posterior, {"c": 1.0})
        assert torch.isclose(posterior().sum().exp(), torch.tensor(1.0), atol=1e-5)

    def test_conditional_on_violating_assignment(self):
        model = build_model()
        posterior = RelayQuantity(model)
        posterior = Conditional(posterior, {"x": torch.tensor([1.0, 1.0])}, Analytic())
        posterior = Evaluation(posterior, {"c": 1.0})
        assert posterior().sum().exp().item() < 1e-9

    def test_formal_tensor_output_unwrapped(self):
        model = build_model(fn=exactly_one_formal)
        log_p = satisfaction(model)
        assert torch.isclose(log_p.sum().exp(), torch.tensor(0.5), atol=1e-6)

    def test_pf_output_unwrapped_to_float_tensor(self):
        node = Constraint(pf=exactly_one, dim=1, parents=["x"])
        out = node._call_cpf({"x": torch.tensor([[1.0, 0.0], [1.0, 1.0]])})
        assert type(out) is torch.Tensor
        assert out.dtype == torch.float32
        assert torch.equal(out, torch.tensor([[1.0], [0.0]]))

    def test_missing_arguments_raise(self):
        with pytest.raises(TypeError):
            Constraint(pf=exactly_one, dim=1)


class TestConstraintScoringGradient:
    def test_masked_entries_leave_the_gradient_finite(self):
        node = Constraint(pf=exactly_one, dim=4, parents=["x"])
        x = torch.tensor([[1.0, 0.0, 1.0, 0.5]])
        log_params = torch.tensor([[0.0, -1.0, -1.0, 0.0]], requires_grad=True)
        log_p = node._log_likelihood_fn(x, log_params)
        log_p.sum().backward()
        assert torch.isfinite(log_p).all()
        assert torch.isfinite(log_params.grad).all()


def kleene_system(name: str = "Kleene"):
    """A fresh 3-valued Kleene system: carrier {0, ½, 1}, max / min / 1−x."""
    from rebayes.core.algebras import ComplementedBimonoid, DiscreteSet, Negate
    from rebayes.core.algebras.monoid import MaxMonoid, MinMonoid
    from rebayes.formal import FOLTensor, FormalSystem

    algebra = ComplementedBimonoid(
        name,
        DiscreteSet({0.0, 0.5, 1.0}),
        MaxMonoid,
        MinMonoid,
        Negate(),
        distributive=True,
    )
    return FormalSystem(name, algebra, FOLTensor)


def kleene_mean(system, symbolic: bool = True):
    """A constraint PF on ``x`` whose value is the mean of its two bits."""

    def mean(x):
        degree = x.mean(dim=-1, keepdim=True)
        return system.symbol(degree) if symbolic else degree

    return mean


def kleene_probe(seen: list):
    """A Bernoulli PF on ``k`` that records the value it receives."""

    def probe(k):
        seen.append(k)
        tensor = getattr(k, "tensor", k)
        return torch.full((*tensor.shape[:-1], 1), 0.5)

    return probe


def build_kleene(system, probe=None) -> Relay:
    with Relay() as model:
        Bernoulli("x", dim=2, trainable=False)
        Constraint("k", kleene_mean(system), dim=1, parents=["x"], system=system)
        if probe is not None:
            Bernoulli("p", dim=1, pf=probe, parametrisation="prob", parents=["k"])
    return model


BITS = torch.tensor([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]])


class TestFiniteCarrierConstraint:
    @pytest.mark.parametrize("symbolic", [True, False])
    def test_carrier_value_becomes_one_hot_on_its_index(self, symbolic):
        system = kleene_system()
        node = Constraint(
            pf=kleene_mean(system, symbolic), dim=1, parents=["x"], system=system
        )
        assert node.deterministic is True
        assert node.num_categories == 3
        params = node._get_params([BITS])
        assert torch.equal(params.exp().reshape(3, 3), torch.eye(3))

    def test_child_reads_the_computed_index_as_its_carrier_value(self):
        system = kleene_system()
        seen: list = []
        model = build_kleene(system, kleene_probe(seen))
        model.log_likelihood({"x": BITS, "p": torch.ones(3, 1)})
        received = seen[-1]
        assert received.algebra is system.algebra
        assert type(received) is system.symbol_cls
        assert torch.equal(received.tensor.reshape(3), torch.tensor([0.0, 0.5, 1.0]))

    def test_supplied_index_reaches_children_as_its_carrier_value(self):
        system = kleene_system()
        seen: list = []
        model = build_kleene(system, kleene_probe(seen))
        model.log_likelihood(
            {"k": torch.tensor([[0.0], [1.0], [2.0]]), "p": torch.ones(3, 1)},
            variables=["p"],
        )
        received = seen[-1]
        assert received.algebra is system.algebra
        assert torch.equal(received.tensor.reshape(3), torch.tensor([0.0, 0.5, 1.0]))

    def test_supplied_index_scores_zero_on_match_and_minus_inf_otherwise(self):
        model = build_kleene(kleene_system())
        log_p = model.log_likelihood(
            {"x": BITS, "k": torch.tensor([[0.0], [2.0], [2.0]])}, variables=["k"]
        )
        assert torch.equal(log_p.reshape(3), torch.tensor([0.0, -math.inf, 0.0]))

    def test_sampling_reports_the_computed_index(self):
        torch.manual_seed(0)
        system = kleene_system()
        seen: list = []
        samples = build_kleene(system, kleene_probe(seen)).sample(32, as_dict=True)
        index = samples["x"].sum(dim=-1)
        assert set(index.tolist()) == {0.0, 1.0, 2.0}
        assert torch.equal(samples["k"].reshape(32).float(), index)
        carrier = samples["x"].mean(dim=-1)
        assert torch.equal(seen[-1].tensor.reshape(32), carrier)

    def test_relaxed_relay_keeps_it_exact_and_warns(self):
        system = kleene_system("KleeneRelaxed")
        relaxed = build_kleene(system).relax(0.1)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            log_p = relaxed.log_likelihood(
                {"x": BITS, "k": torch.tensor([[0.0], [2.0], [2.0]])},
                variables=["k"],
            )
        messages = [str(w.message) for w in caught if w.category is UserWarning]
        assert any("KleeneRelaxed" in message for message in messages)
        assert torch.equal(log_p.reshape(3), torch.tensor([0.0, -math.inf, 0.0]))
        samples = relaxed.sample(8, as_dict=True)
        assert torch.equal(samples["k"].reshape(8).float(), samples["x"].sum(dim=-1))

    def test_non_finite_system_raises_pointing_to_delta(self):
        from rebayes.formal import Fuzzy

        with pytest.raises(TypeError, match="Delta"):
            Constraint(pf=exactly_one, dim=1, parents=["x"], system=Fuzzy)


def all_on(x):
    on = Booleans.symbol(x, name="k")
    return on.forall("k")


def grid_of(x):
    return Booleans.symbol(x.unflatten(-1, (2, 2)), name="r c")


def rows_full(grid):
    full = Booleans.symbol(grid)
    return full.forall("c")


def build_named(relax: float | None = None) -> Relay:
    with Relay() as model:
        Bernoulli("x", dim=4, trainable=False)
        Constraint("all", all_on, dim=1, parents=["x"])
        Constraint("grid", grid_of, dim=4, parents=["x"])
        Constraint("rows", rows_full, dim=2, parents=["grid"])
    if relax is not None:
        return model.relax(relax)
    return model


BOARDS = torch.tensor(
    [[1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 0.0, 1.0], [0.0, 0.0, 0.0, 0.0]]
)


class TestNamedConstraintOutputs:
    def test_fully_quantified_output_gets_a_trailing_singleton(self):
        node = Constraint(pf=all_on, dim=1, parents=["x"])
        out = node._call_cpf({"x": BOARDS})
        assert torch.equal(out, torch.tensor([[1.0], [0.0], [0.0]]))

    def test_named_output_flattens_to_one_axis(self):
        node = Constraint(pf=grid_of, dim=4, parents=["x"])
        out = node._call_cpf({"x": BOARDS})
        assert torch.equal(out, BOARDS)

    def test_sampling_quantifies_each_sample_separately(self):
        torch.manual_seed(0)
        samples = build_named().sample(16, as_dict=True)
        rows = samples["x"].unflatten(-1, (2, 2))
        rows = rows.prod(dim=-1)
        assert samples["all"].shape == (16, 1)
        assert torch.equal(samples["all"], samples["x"].prod(dim=-1, keepdim=True))
        assert torch.equal(samples["rows"], rows)

    def test_child_inherits_the_names_of_a_computed_parent(self):
        log_p = build_named().log_likelihood(
            {"x": BOARDS, "rows": torch.tensor([[1.0, 1.0], [1.0, 0.0], [0.0, 0.0]])},
            variables=["rows"],
        )
        assert torch.equal(log_p.reshape(3), torch.zeros(3))

    def test_relaxed_quantifier_counts_violations(self):
        log_p = build_named(0.1).log_likelihood(
            {"x": BOARDS, "all": torch.ones(3, 1)}, variables=["all"]
        )
        expected = torch.tensor([0.0, 1.0, 4.0]) * math.log(0.1)
        assert torch.allclose(log_p.reshape(3), expected)

    def test_analytic_marginal_of_a_quantified_constraint(self):
        query = RelayQuantity(build_named())
        query = Evaluation(query, {"all": 1.0})
        query = Aggregation(
            query, variables=..., bimonoid=SumProduct, strategy=Analytic()
        )
        assert torch.isclose(query().exp(), torch.tensor(1 / 16), atol=1e-7)
