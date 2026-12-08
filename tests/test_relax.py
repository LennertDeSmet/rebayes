"""Tests for ``Relay.relax`` — the relaxation endofunctor.

``model.relax(eps)`` maps a Relay to a relaxed view: same graph, same
modules, same parameters; every Constraint's Boolean logic is floored at
ε and soft truth degrees propagate through the constraint graph.
"""

from __future__ import annotations

import functools
import math

import pytest
import torch

from rebayes.core.strategies import Analytic
from rebayes.families import Bernoulli, Constraint, Relay
from rebayes.formal import Booleans, FOLTensor, Fuzzy

EPS = 0.1


def first_on(x):
    return Booleans.symbol(x[..., :1] == 1)


def second_on(x):
    return Booleans.symbol(x[..., 1:] == 1)


def any_constraint(c1, c2):
    return Booleans.symbol(c1) | Booleans.symbol(c2)


def all_constraints(c1, c2):
    return Booleans.symbol(c1) & Booleans.symbol(c2)


def build_model(solved=any_constraint) -> Relay:
    with Relay() as model:
        Bernoulli("x", dim=2, trainable=False)
        Constraint("c1", first_on, dim=1, parents=["x"])
        Constraint("c2", second_on, dim=1, parents=["x"])
        Constraint("solved", solved, dim=1, parents=["c1", "c2"])
    return model


def log_conditional(model, x_value: list[float]) -> float:
    """log P(solved=1 | x) via the partial-evaluation dict path."""
    log_joint = model.log_likelihood(
        {"x": torch.tensor(x_value), "solved": torch.tensor([1.0])}
    )
    log_prior = model.log_likelihood({"x": torch.tensor(x_value)})
    return (log_joint.sum() - log_prior.sum()).item()


class TestEndofunctor:
    def test_non_constraint_nodes_shared(self):
        model = build_model()
        relaxed = model.relax(EPS)
        assert relaxed._nodes["x"] is model._nodes["x"]

    def test_constraint_nodes_shared(self):
        model = build_model()
        relaxed = model.relax(EPS)
        assert relaxed._nodes["c1"] is model._nodes["c1"]
        assert relaxed.relaxation == EPS
        assert model.relaxation is None

    def test_parameters_shared(self):
        with Relay() as model:
            Bernoulli("x", dim=2)
            Constraint("c", first_on, dim=1, parents=["x"])
        relaxed = model.relax(EPS)
        params = list(model.parameters())
        relaxed_params = list(relaxed.parameters())
        assert params and all(any(p is q for q in relaxed_params) for p in params)

    def test_relaxed_stays_deterministic(self):
        model = build_model()
        relaxed = model.relax(EPS)
        assert relaxed._nodes["c1"].deterministic is True
        assert relaxed._nodes["solved"].deterministic is True

    def test_relaxation_is_uniform_across_nodes(self):
        # There is no per-node ε: relax() is determined by its argument
        # alone, so every constraint in the view carries the same floor.
        with Relay() as model:
            Bernoulli("x", dim=2, trainable=False)
            Constraint("c1", first_on, dim=1, parents=["x"])
            Constraint("c2", second_on, dim=1, parents=["x"])
        relaxed = model.relax(EPS)
        assert relaxed.relaxation == EPS
        assert relaxed._nodes["c1"] is model._nodes["c1"]
        assert relaxed._nodes["c2"] is model._nodes["c2"]

    def test_constraint_takes_no_relaxation_argument(self):
        # A per-node ε fails loudly rather than being ignored.
        with pytest.raises(TypeError):
            Constraint(first_on, dim=1, parents=["x"], relaxation=0.3)

    def test_relax_overwrites(self):
        model = build_model()
        twice = model.relax(0.3).relax(EPS)
        assert twice.relaxation == EPS
        assert twice._nodes["solved"] is model._nodes["solved"]

    def test_exact_operand_floor_is_parent_order_independent(self):
        # With one relay-level ε, an exact operand entering relaxed logic
        # is floored at that ε whatever its siblings are.
        def combine(c1, raw):
            return Booleans.symbol(c1) & Booleans.symbol(raw)

        def build(parents):
            with Relay() as model:
                Bernoulli("x", dim=2, trainable=False)
                Bernoulli("raw", dim=1, trainable=False)
                Constraint("c1", first_on, dim=1, parents=["x"])
                Constraint("solved", combine, dim=1, parents=parents)
            return model.relax(EPS)

        x = {
            "x": torch.tensor([0.0, 0.0]),
            "raw": torch.tensor([0.0]),
            "solved": torch.tensor([1.0]),
        }
        forward = build(["c1", "raw"]).log_likelihood(x).sum()
        reversed_ = build(["raw", "c1"]).log_likelihood(x).sum()
        assert torch.isclose(forward, reversed_)

    def test_relax_commutes_with_factor(self):
        model = build_model()
        x = {
            "x": torch.tensor([0.0, 0.0]),
            "solved": torch.tensor([1.0]),
        }
        via_relax = model.relax(EPS).factor(["c1", "c2", "solved"])
        via_factor = model.factor(["c1", "c2", "solved"]).relax(EPS)
        assert torch.isclose(
            via_relax.log_likelihood(x).sum(), via_factor.log_likelihood(x).sum()
        )

    def test_invalid_epsilon_raises(self):
        model = build_model()
        with pytest.raises(ValueError):
            model.relax(0.0)
        with pytest.raises(ValueError):
            model.relax(1.0)


class TestSoftPropagation:
    def test_satisfied_scores_identically(self):
        # The floor is asymmetric: satisfied configurations keep exactly
        # the same likelihood in the relaxed view.
        model = build_model()
        relaxed = model.relax(EPS)
        exact = log_conditional(model, [1.0, 0.0])
        soft = log_conditional(relaxed, [1.0, 0.0])
        assert math.isclose(exact, 0.0, abs_tol=1e-6)
        assert math.isclose(soft, 0.0, abs_tol=1e-6)

    def test_disjunction_grades_violations(self):
        # solved = c1 ∨ c2. x=[0,0] violates both: the soft join
        # (bounded sum) gives min(ε + ε, 1) = 2ε — graded, not the
        # all-or-nothing numerical floor.
        relaxed = build_model().relax(EPS)
        soft = log_conditional(relaxed, [0.0, 0.0])
        assert math.isclose(soft, math.log(2 * EPS), rel_tol=1e-5)

    def test_disjunction_one_satisfied_is_exact(self):
        # x=[1,0]: c1 = 1, so the join saturates at 1 regardless of c2.
        relaxed = build_model().relax(EPS)
        soft = log_conditional(relaxed, [1.0, 0.0])
        assert math.isclose(soft, 0.0, abs_tol=1e-6)

    def test_conjunction_multiplies_floors(self):
        # solved = c1 ∧ c2. x=[0,0] violates both: product meet gives ε².
        relaxed = build_model(solved=all_constraints).relax(EPS)
        soft = log_conditional(relaxed, [0.0, 0.0])
        assert math.isclose(soft, 2 * math.log(EPS), rel_tol=1e-5)

    def test_completed_nodes_contribute_no_likelihood(self):
        # Intermediate soft values are deterministic completions (Delta at
        # the computed value): the joint must be exactly
        # log P(x) + log P(solved=1 | soft parents), with no spurious
        # log(1 - ε) terms from the intermediates themselves.
        relaxed = build_model().relax(EPS)
        log_joint = relaxed.log_likelihood(
            {"x": torch.tensor([0.0, 0.0]), "solved": torch.tensor([1.0])}
        )
        expected = 2 * math.log(0.5) + math.log(2 * EPS)
        assert math.isclose(log_joint.sum().item(), expected, rel_tol=1e-5)

    def test_analytic_marginal_stays_short_circuited(self):
        # Relaxed constraints keep the deterministic marker, so the
        # Analytic strategy still computes them from their parents:
        # P(solved=1) = Σ_x P(x) · soft(x), enumerating only x.
        from rebayes.core.algebras import SumProduct
        from rebayes.core.quantities import Aggregation, Evaluation, RelayQuantity

        relaxed = build_model().relax(EPS)
        query = RelayQuantity(relaxed)
        query = Evaluation(query, {"solved": 1.0})
        query = Aggregation(
            query, variables=..., bimonoid=SumProduct, strategy=Analytic()
        )
        # x ∈ {00, 01, 10, 11} uniform: soft = 2ε, 1, 1, 1.
        expected = 0.25 * (2 * EPS + 3.0)
        assert torch.isclose(query().sum().exp(), torch.tensor(expected), atol=1e-6)

    def test_split_matches_inline(self):
        # Refactoring invariance: writing (c1 ∧ c2) ∨ c1 as one Constraint
        # or as separate nodes gives the same soft value. The conjunction's
        # ε² dips below ε, so this fails if the entry floor clamps instead
        # of lifting only exact zeros.
        def inline(x):
            both = first_on(x) & second_on(x)
            return both | first_on(x)

        with Relay() as split_model:
            Bernoulli("x", dim=2, trainable=False)
            Constraint(
                "both", lambda x: (first_on(x) & second_on(x)), dim=1, parents=["x"]
            )
            Constraint("first", first_on, dim=1, parents=["x"])
            Constraint(
                "solved",
                lambda both, first: (Booleans.symbol(both) | Booleans.symbol(first)),
                dim=1,
                parents=["both", "first"],
            )
        with Relay() as inline_model:
            Bernoulli("x", dim=2, trainable=False)
            Constraint("solved", inline, dim=1, parents=["x"])

        soft_split = log_conditional(split_model.relax(EPS), [0.0, 0.0])
        soft_inline = log_conditional(inline_model.relax(EPS), [0.0, 0.0])
        assert math.isclose(soft_inline, math.log(EPS**2 + EPS), rel_tol=1e-5)
        assert math.isclose(soft_split, soft_inline, rel_tol=1e-6)

    def test_fuzzy_constraint_output_raises_pointing_to_delta(self):
        # A fuzzy truth degree is not a hard constraint: Delta is its home.
        def fuzzy_degree(x):
            return Fuzzy.symbol(x.mean(dim=-1, keepdim=True))

        with Relay() as model:
            Bernoulli("x", dim=2, trainable=False)
            Constraint("f", fuzzy_degree, dim=1, parents=["x"])
        x = {"x": torch.tensor([1.0, 0.0]), "f": torch.tensor([1.0])}
        with pytest.raises(TypeError, match="Delta"):
            model.log_likelihood(x)
        with pytest.raises(TypeError, match="Delta"):
            model.relax(EPS).log_likelihood(x)

    def test_long_conjunction_stays_graded(self):
        # 50 violated conjuncts at ε=0.1: log P(solved=1 | x) must be
        # exactly 50·log ε ≈ -115. In a natural-space carrier the product
        # ε^50 = 1e-50 underflows float32 to exact zero — the log carrier
        # has no such budget.
        def all_on(x):
            x = Booleans.symbol(x, name="k")
            return x.forall("k")

        with Relay() as model:
            Bernoulli("x", dim=50, trainable=False)
            Constraint("solved", all_on, dim=1, parents=["x"])
        relaxed = model.relax(EPS)
        soft = log_conditional(relaxed, [0.0] * 50)
        assert math.isclose(soft, 50 * math.log(EPS), rel_tol=1e-6)


def relaxation_probe(seen: list):
    """A Bernoulli PF on ``x`` that records the ambient relaxation it runs under."""

    def probe(x):
        seen.append(Booleans.symbol(torch.zeros(1, dtype=torch.bool)).relaxation)
        return torch.full((*x.shape[:-1], 1), 0.5)

    return probe


def symbol_probe(seen: list):
    """A Bernoulli PF on ``c1`` that records the value it receives."""

    def probe(c1):
        seen.append(c1)
        tensor = getattr(c1, "tensor", c1)
        return torch.full((*tensor.shape[:-1], 1), 0.5)

    return probe


def build_probed(probe, parent: str) -> Relay:
    with Relay() as model:
        Bernoulli("x", dim=2, trainable=False)
        Constraint("c1", first_on, dim=1, parents=["x"])
        Bernoulli("p", dim=1, pf=probe, parametrisation="prob", parents=[parent])
    return model


def run_dict_log_likelihood(relay):
    relay.log_likelihood({"x": torch.tensor([0.0, 1.0]), "p": torch.tensor([1.0])})


def run_flat_log_likelihood(relay):
    relay.log_likelihood(torch.tensor([[0.0, 1.0, 0.0, 1.0]]))


def run_sample(relay):
    relay.sample(3)


def run_propagate(relay):
    relay.propagate({"x": torch.tensor([[0.0, 1.0]])})


def run_analytic(relay):
    from rebayes.core.algebras import SumProduct
    from rebayes.core.quantities import Aggregation, Evaluation, RelayQuantity

    query = RelayQuantity(relay)
    query = Evaluation(query, {"p": 1.0})
    query = Aggregation(query, variables=..., bimonoid=SumProduct, strategy=Analytic())
    query()


class TestRelayOwnsRelaxation:
    @pytest.mark.parametrize(
        "run",
        [
            run_dict_log_likelihood,
            run_flat_log_likelihood,
            run_sample,
            run_propagate,
            run_analytic,
        ],
    )
    def test_every_pf_call_runs_under_the_relays_relaxation(self, run):
        seen: list = []
        relaxed = build_probed(relaxation_probe(seen), "x").relax(EPS)
        run(relaxed)
        assert seen and all(relaxation == EPS for relaxation in seen)

    def test_symbol_output_records_system_and_space(self):
        model = build_model()
        x = {"x": torch.tensor([0.0, 1.0]), "solved": torch.tensor([1.0])}
        model.log_likelihood(x)
        node = model._nodes["c1"]
        assert node.output_system is Booleans
        assert node.output_system.symbol_cls is FOLTensor
        assert node.output_space == "nat"
        relaxed = model.relax(EPS)
        relaxed.log_likelihood(x)
        assert node.output_space == "log"

    def test_relay_values_stay_plain_tensors(self):
        torch.manual_seed(0)
        samples = build_model().relax(EPS).sample(4, as_dict=True)
        assert all(type(value) is torch.Tensor for value in samples.values())

    @pytest.mark.parametrize("relaxation, value", [(None, 0.0), (EPS, math.log(EPS))])
    def test_computed_parent_reaches_any_child_as_a_symbol(self, relaxation, value):
        seen: list = []
        model = build_probed(symbol_probe(seen), "c1")
        if relaxation is not None:
            model = model.relax(relaxation)
        model.log_likelihood({"x": torch.tensor([0.0, 1.0]), "p": torch.tensor([1.0])})
        received = seen[-1]
        assert isinstance(received, FOLTensor)
        assert received.algebra is Booleans.algebra
        assert received.relaxation == relaxation
        assert torch.allclose(received.tensor.float(), torch.tensor([value]))

    def test_sampled_parent_reaches_its_child_as_a_log_symbol(self):
        torch.manual_seed(0)
        seen: list = []
        relaxed = build_probed(symbol_probe(seen), "c1").relax(EPS)
        relaxed.sample(8)
        assert seen and all(isinstance(value, FOLTensor) for value in seen)
        log_eps = torch.tensor(math.log(EPS))
        for value in seen:
            assert value.relaxation == EPS
            is_log = torch.isclose(value.tensor, torch.tensor(0.0))
            is_log = is_log | torch.isclose(value.tensor, log_eps)
            assert is_log.all()

    @pytest.mark.parametrize("relaxation, value", [(None, 0.0), (EPS, math.log(EPS))])
    def test_child_reads_the_computed_value_over_a_supplied_one(
        self, relaxation, value
    ):
        seen: list = []
        model = build_probed(symbol_probe(seen), "c1")
        if relaxation is not None:
            model = model.relax(relaxation)
        model.log_likelihood(
            {
                "x": torch.tensor([0.0, 1.0]),
                "c1": torch.tensor([1.0]),
                "p": torch.tensor([1.0]),
            }
        )
        received = getattr(seen[-1], "tensor", seen[-1])
        assert torch.allclose(received.float(), torch.tensor([value]))

    def test_supplied_parent_is_wrapped_from_nat(self):
        seen: list = []
        relaxed = build_probed(symbol_probe(seen), "c1").relax(EPS)
        run_dict_log_likelihood(relaxed)
        relaxed.log_likelihood(
            {"c1": torch.tensor([0.0]), "p": torch.tensor([1.0])}, variables=["p"]
        )
        received = seen[-1]
        assert isinstance(received, FOLTensor)
        assert received.relaxation == EPS
        assert torch.allclose(received.tensor, torch.tensor([math.log(EPS)]))

    def test_supplied_parent_is_validated(self):
        from rebayes.core.algebras import DomainError

        seen: list = []
        model = build_probed(symbol_probe(seen), "c1")
        run_dict_log_likelihood(model)
        with pytest.raises(DomainError):
            model.log_likelihood(
                {"c1": torch.tensor([0.5]), "p": torch.tensor([1.0])}, variables=["p"]
            )

    @pytest.mark.parametrize("recorded", [False, True])
    def test_child_constraint_reads_supplied_relaxed_parents_as_nat(self, recorded):
        # c1, c2 are supplied without their parent x, so solved reads them.
        relaxed = build_model().relax(EPS)
        if recorded:
            relaxed.sample(2)
        log_p = relaxed.log_likelihood(
            {
                "c1": torch.tensor([0.0]),
                "c2": torch.tensor([0.0]),
                "solved": torch.tensor([1.0]),
            },
            variables=["solved"],
        )
        assert math.isclose(log_p.sum().item(), math.log(2 * EPS), rel_tol=1e-5)

    def test_relaxed_sampling_reports_the_surrogate_in_nat(self):
        torch.manual_seed(0)
        relaxed = build_model().relax(EPS)
        samples = relaxed.sample(64, as_dict=True)
        x = samples["x"]
        c1 = torch.where(x[..., :1] == 1, torch.tensor(1.0), torch.tensor(EPS))
        c2 = torch.where(x[..., 1:] == 1, torch.tensor(1.0), torch.tensor(EPS))
        solved = torch.clamp(c1 + c2, max=1.0)
        assert (x == 0).all(dim=-1).any()
        assert torch.allclose(samples["c1"], c1)
        assert torch.allclose(samples["c2"], c2)
        assert torch.allclose(samples["solved"], solved, atol=1e-6)

    def test_exact_sampling_yields_hard_truth(self):
        torch.manual_seed(0)
        samples = build_model().sample(64, as_dict=True)
        assert torch.equal(samples["c1"], samples["x"][..., :1])
        assert torch.equal(samples["c2"], samples["x"][..., 1:])

    @pytest.mark.parametrize("as_dict", [False, True])
    def test_rescoring_relaxed_samples_scores_only_the_roots(self, as_dict):
        # Surrogates of 1.0 are hard observations at log p = 0; ε-degrees
        # are soft and contribute 0. What remains is log P(x).
        torch.manual_seed(0)
        relaxed = build_model().relax(EPS)
        samples = relaxed.sample(16, as_dict=as_dict)
        log_p = relaxed.log_likelihood(samples)
        assert torch.isfinite(log_p).all()
        assert torch.allclose(
            log_p.reshape(16, -1).sum(-1), torch.full((16,), 2 * math.log(0.5))
        )

    def test_supplied_constraint_value_is_scored_entry_wise(self):
        relaxed = build_model().relax(EPS)
        log_p = relaxed.log_likelihood(
            {"x": torch.zeros(3, 2), "c1": torch.tensor([[1.0], [0.0], [0.5]])},
            variables=["c1"],
        )
        expected = torch.tensor([math.log(EPS), math.log(1 - EPS), 0.0])
        assert torch.allclose(log_p.reshape(3), expected)

    def test_exact_model_unaffected_by_its_relaxed_view(self):
        model = build_model()
        relaxed = model.relax(EPS)
        assert math.isclose(
            log_conditional(relaxed, [0.0, 0.0]), math.log(2 * EPS), rel_tol=1e-5
        )
        assert log_conditional(model, [0.0, 0.0]) == -math.inf
        assert math.isclose(
            log_conditional(relaxed, [0.0, 0.0]), math.log(2 * EPS), rel_tol=1e-5
        )


def counting(pf, calls: dict, name: str):
    """Wrap a constraint PF so each call increments ``calls[name]``."""

    @functools.wraps(pf)
    def counted(*args, **kwargs):
        calls[name] += 1
        return pf(*args, **kwargs)

    return counted


def build_counted(calls: dict) -> Relay:
    with Relay() as model:
        Bernoulli("x", dim=2, trainable=False)
        Constraint("c1", counting(first_on, calls, "c1"), dim=1, parents=["x"])
        Constraint("c2", counting(second_on, calls, "c2"), dim=1, parents=["x"])
        Constraint(
            "solved",
            counting(any_constraint, calls, "solved"),
            dim=1,
            parents=["c1", "c2"],
        )
    return model


def every_node_supplied(relay):
    relay.log_likelihood(
        {
            "x": torch.tensor([0.0, 1.0]),
            "c1": torch.tensor([0.0]),
            "c2": torch.tensor([1.0]),
            "solved": torch.tensor([1.0]),
        }
    )


def intermediates_completed(relay):
    relay.log_likelihood({"x": torch.tensor([0.0, 1.0]), "solved": torch.tensor([1.0])})


def only_solved_scored(relay):
    relay.log_likelihood(
        {"x": torch.tensor([0.0, 1.0]), "solved": torch.tensor([1.0])},
        variables=["solved"],
    )


def flat_input(relay):
    relay.log_likelihood(torch.tensor([[0.0, 1.0, 0.0, 1.0, 1.0]]))


class TestOnePfCallPerNode:
    @pytest.mark.parametrize("relaxation", [None, EPS])
    @pytest.mark.parametrize(
        "run",
        [every_node_supplied, intermediates_completed, only_solved_scored, flat_input],
    )
    def test_log_likelihood_calls_each_constraint_pf_once(self, run, relaxation):
        calls = {"c1": 0, "c2": 0, "solved": 0}
        model = build_counted(calls)
        if relaxation is not None:
            model = model.relax(relaxation)
        run(model)
        assert calls == {"c1": 1, "c2": 1, "solved": 1}


def first_on_plain(x):
    return (x[..., :1] == 1).float()


def build_declared(system, pf, probe) -> Relay:
    with Relay() as model:
        Bernoulli("x", dim=2, trainable=False)
        Constraint("c1", pf, dim=1, parents=["x"], system=system)
        Bernoulli("p", dim=1, pf=probe, parametrisation="prob", parents=["c1"])
    return model


def delta_probe(seen: list):
    """A Bernoulli PF on ``d`` that records the value it receives."""

    def probe(d):
        seen.append(d)
        tensor = getattr(d, "tensor", d)
        return torch.full((*tensor.shape[:-1], 1), 0.5)

    return probe


def build_delta(pf, probe) -> Relay:
    from rebayes.families import Delta

    with Relay() as model:
        Bernoulli("x", dim=2, trainable=False)
        Delta("d", dim=1, pf=pf, parents=["x"])
        Bernoulli("p", dim=1, pf=probe, parametrisation="prob", parents=["d"])
    return model


class TestDeclaredSystem:
    @pytest.mark.parametrize("relaxation, value", [(None, 0.0), (EPS, math.log(EPS))])
    def test_supplied_value_is_wrapped_before_the_pf_ever_ran(self, relaxation, value):
        seen: list = []
        model = build_probed(symbol_probe(seen), "c1")
        assert model._nodes["c1"].output_system is Booleans
        if relaxation is not None:
            model = model.relax(relaxation)
        model.log_likelihood(
            {"c1": torch.tensor([0.0]), "p": torch.tensor([1.0])}, variables=["p"]
        )
        received = seen[-1]
        assert isinstance(received, FOLTensor)
        assert received.relaxation == relaxation
        assert torch.allclose(received.tensor.float(), torch.tensor([value]))

    def test_pf_may_build_intermediates_in_another_system(self):
        def half_on(x):
            degree = Fuzzy.symbol(x, name="k")
            degree = degree.exists("k")
            degree = degree.tensor.unsqueeze(-1)
            return Booleans.symbol(degree >= 0.5)

        with Relay() as model:
            Bernoulli("x", dim=2, trainable=False)
            Constraint("solved", half_on, dim=1, parents=["x"])
        assert log_conditional(model, [1.0, 0.0]) == 0.0
        assert log_conditional(model, [0.0, 0.0]) == -math.inf
        assert model._nodes["solved"].output_system is Booleans
        relaxed = model.relax(EPS)
        soft = log_conditional(relaxed, [0.0, 0.0])
        assert math.isclose(soft, math.log(EPS), rel_tol=1e-6)

    @pytest.mark.parametrize(
        "relaxable, pf, relaxation, value",
        [
            (True, first_on, EPS, math.log(EPS)),
            (False, first_on_plain, None, 0.0),
        ],
    )
    def test_declared_system_sharing_booleans_algebra_is_used(
        self, relaxable, pf, relaxation, value
    ):
        from rebayes.formal import BooleanAlgebra, FormalSystem

        system = FormalSystem("Declared", BooleanAlgebra, FOLTensor, relaxable)
        seen: list = []
        model = build_declared(system, pf, symbol_probe(seen))
        model.relax(EPS).log_likelihood(
            {"x": torch.tensor([0.0, 1.0]), "p": torch.tensor([1.0])}
        )
        received = seen[-1]
        assert model._nodes["c1"].output_system is system
        assert type(received) is FOLTensor
        assert received.relaxation == relaxation
        assert torch.allclose(received.tensor.float(), torch.tensor([value]))

    @pytest.mark.parametrize("symbolic, space", [(True, "log"), (False, "nat")])
    def test_output_space_describes_the_storage_space(self, symbolic, space):
        def first(x):
            return first_on(x) if symbolic else first_on_plain(x)

        model = build_delta(first, delta_probe([]))
        model.relax(EPS).log_likelihood(
            {"x": torch.tensor([0.0, 1.0]), "p": torch.tensor([1.0])}
        )
        assert model._nodes["d"].output_space == space

    def test_undeclared_deterministic_node_is_not_wrapped(self):
        seen: list = []
        model = build_delta(first_on, delta_probe(seen))
        model.log_likelihood({"x": torch.tensor([0.0, 1.0]), "p": torch.tensor([1.0])})
        assert model._nodes["d"].output_system is None
        assert seen and all(type(value) is torch.Tensor for value in seen)
