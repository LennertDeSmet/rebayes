"""Tests for the FOL systems and singletons (strict API)."""

from __future__ import annotations

import math

import pytest
import torch

from rebayes.core.algebras import DomainError
from rebayes.formal import (
    Booleans,
    FOLTensor,
    Fuzzy,
    FuzzyGodel,
    FuzzyLukasiewicz,
    relaxation_scope,
)


def t(*vals):
    return torch.tensor(vals, dtype=torch.float32)


def tl(*vals):
    return torch.tensor(vals, dtype=torch.long)


def bt(*vals, name=None):
    if name is None:
        return Booleans.symbol(tl(*vals))
    return Booleans.symbol(tl(*vals), name=name)


def ft(*vals):
    return Fuzzy.symbol(t(*vals))


class TestBooleansConnectives:
    def test_and(self):
        result = bt(1, 0, 1) & bt(1, 1, 0)
        assert torch.equal(result.tensor, tl(1, 0, 0))

    def test_or(self):
        result = bt(1, 0, 0) | bt(0, 0, 1)
        assert torch.equal(result.tensor, tl(1, 0, 1))

    def test_not(self):
        result = ~bt(1, 0, 1)
        assert torch.equal(result.tensor, tl(0, 1, 0))

    def test_implies(self):
        # a -> b == ~a | b
        result = bt(1, 0) >> bt(1, 1)
        assert torch.equal(result.tensor, tl(1, 1))

    def test_raw_tensor_raises(self):
        with pytest.raises(TypeError):
            tl(1, 0) & bt(1, 1)

    def test_out_of_domain_raises_at_term(self):
        with pytest.raises(DomainError):
            Booleans.symbol(t(0.5))

    def test_cross_system_raises(self):
        with pytest.raises(TypeError):
            bt(1, 0) & ft(1.0, 0.0)


class TestFuzzyConnectives:
    def test_and(self):
        result = ft(0.5, 0.8) & ft(0.5, 0.5)
        assert torch.allclose(result.tensor, t(0.25, 0.4))

    def test_or(self):
        # 0.5 + 0.5 - 0.5*0.5 = 0.75
        result = ft(0.5) | ft(0.5)
        assert torch.allclose(result.tensor, t(0.75))

    def test_not(self):
        result = ~ft(0.3)
        assert torch.allclose(result.tensor, t(0.7))


class TestBooleansQuantifiers:
    def test_forall(self):
        x = torch.tensor([[1, 1, 1], [1, 0, 1]], dtype=torch.long)
        x = Booleans.symbol(x, name="row col")
        result = x.forall("col")
        assert torch.equal(result.tensor, tl(1, 0))

    def test_exists(self):
        x = torch.tensor([[0, 0, 0], [0, 1, 0]], dtype=torch.long)
        x = Booleans.symbol(x, name="row col")
        result = x.exists("col")
        assert torch.equal(result.tensor, tl(0, 1))

    def test_forall_scalar_reduce(self):
        result = bt(1, 1, 1, name="col").forall("col")
        assert result.tensor.item() == 1


class TestPredicates:
    def test_booleans_eq(self):
        result = Booleans.symbol(tl(1, 2, 3) == 2)
        assert result.tensor.dtype == torch.float32
        assert torch.equal(result.tensor, t(0, 1, 0))

    def test_fuzzy_lt(self):
        result = Fuzzy.symbol(t(0.2, 0.8) < 0.5)
        assert result.tensor.dtype == torch.float32
        assert torch.allclose(result.tensor, t(1.0, 0.0))

    def test_booleans_ne(self):
        result = Booleans.symbol(tl(1, 2) != 1)
        assert torch.equal(result.tensor, t(0, 1))

    def test_booleans_le(self):
        result = Booleans.symbol(tl(1, 2, 3) <= 2)
        assert torch.equal(result.tensor, t(1, 1, 0))


class TestNaryConnectives:
    def test_conjunction_of_three(self):
        result = FOLTensor.conjunction([bt(1, 1, 0), bt(1, 0, 1), bt(1, 1, 1)])
        assert torch.equal(result.tensor, tl(1, 0, 0))

    def test_disjunction_of_three(self):
        result = FOLTensor.disjunction([bt(1, 0, 0), bt(0, 0, 1), bt(0, 0, 0)])
        assert torch.equal(result.tensor, tl(1, 0, 1))

    def test_conjunction_broadcasts(self):
        result = FOLTensor.conjunction([bt(1, 0, 1), bt(1)])
        assert torch.equal(result.tensor, tl(1, 0, 1))

    def test_empty_raises(self):
        with pytest.raises(ValueError):
            FOLTensor.conjunction([])


class TestSingletons:
    def test_lukasiewicz(self):
        a = t(0.3, 0.8)
        b = t(0.5, 0.5)
        result = FuzzyLukasiewicz.symbol(a) & FuzzyLukasiewicz.symbol(b)
        expected = torch.clamp(a + b - 1, 0, 1)
        assert torch.allclose(result.tensor, expected)

    def test_godel(self):
        result = FuzzyGodel.symbol(t(0.3, 0.8)) & FuzzyGodel.symbol(t(0.5, 0.5))
        assert torch.allclose(result.tensor, t(0.3, 0.5))


class TestNamedReduce:
    def test_forall_over_the_only_name_gives_a_scalar(self):
        result = bt(1, 1, 0, name="k").forall("k")
        assert result.tensor.shape == ()
        assert result.names == ()
        assert result.tensor.item() == 0

    def test_forall_keeps_the_batch_axis(self):
        x = Booleans.symbol(torch.ones(2, 3, dtype=torch.long), name="k")
        result = x.forall("k")
        assert result.tensor.shape == (2,)
        assert torch.equal(result.tensor, torch.ones(2, dtype=torch.long))

    def test_exists_over_the_only_name_gives_a_scalar(self):
        result = bt(0, 0, 1, name="k").exists("k")
        assert result.tensor.shape == ()
        assert result.tensor.item() == 1

    def test_unknown_name_raises(self):
        x = Booleans.symbol(torch.ones(2, 3, dtype=torch.long), name="k")
        with pytest.raises(ValueError):
            x.forall("a")


class TestRelaxation:
    """Relaxation switches the carrier to log space."""

    def test_term_floor_is_asymmetric(self):
        # Violated (0) is floored to log ε; satisfied (1) is exactly log 1.
        with relaxation_scope(1e-6):
            result = Booleans.symbol(tl(0, 1))
        assert torch.allclose(result.tensor, t(math.log(1e-6), 0.0))
        assert result.relaxation == 1e-6

    def test_predicate_floor(self):
        with relaxation_scope(1e-6):
            result = Booleans.symbol(tl(1, 2) == 2)
        assert torch.allclose(result.tensor, t(math.log(1e-6), 0.0))

    def test_relaxed_values_survive_boolean_ops(self):
        # Relaxed logic runs in log space: conjunction is a sum of logs and
        # the {0, 1} carrier dtype must not be restored.
        with relaxation_scope(0.1):
            a = Booleans.symbol(tl(0, 1))
            b = Booleans.symbol(tl(1, 1))
            result = a & b
        assert result.tensor.dtype == torch.float32
        assert torch.allclose(result.tensor, t(math.log(0.1), 0.0))
        assert result.relaxation == 0.1

    def test_relaxation_propagates_through_forall(self):
        with relaxation_scope(0.1):
            x = Booleans.symbol(tl(1, 0, 1), name="k")
            result = x.forall("k")
        assert result.relaxation == 0.1
        assert torch.allclose(result.tensor, torch.tensor(math.log(0.1)))

    def test_mixed_exact_and_relaxed_raises(self):
        # A model has one relaxation or none: an exact operand (built
        # outside any scope) meeting a relaxed one is an error, not
        # something to align.
        exact = Booleans.symbol(tl(1, 1))
        with relaxation_scope(0.1):
            relaxed = Booleans.symbol(tl(0, 1))
        with pytest.raises(ValueError, match="relaxed and unrelaxed"):
            exact & relaxed

    def test_relaxed_term_accepts_soft_values(self):
        # Raw natural-space degrees in the unit interval enter the log
        # carrier via log.
        with relaxation_scope(1e-6):
            result = Booleans.symbol(t(0.5, 1.0))
        assert torch.allclose(result.tensor, t(math.log(0.5), 0.0))

    def test_term_is_idempotent_on_formal_tensors(self):
        # A wrapped log degree re-enters unchanged — this is how upstream
        # constraint outputs cross node boundaries without losing grading.
        with relaxation_scope(0.1):
            wrapped = Booleans.symbol(tl(0, 1))
            again = Booleans.symbol(wrapped)
        assert again is wrapped

    def test_floor_lifts_only_hard_zeros(self):
        # log ε floors *atomic* violations. A composite degree below ε
        # (e.g. a conjunction's ε²) enters via log unchanged — clamping it
        # would make soft values depend on how a formula is split.
        with relaxation_scope(0.1):
            result = Booleans.symbol(t(0.0, 0.02, 1.0))
        assert torch.allclose(result.tensor, t(math.log(0.1), math.log(0.02), 0.0))

    def test_domain_checked_before_floor(self):
        # Validation precedes the conversion: an out-of-carrier value
        # raises rather than being clamped inside.
        with relaxation_scope(1e-6):
            with pytest.raises(DomainError):
                Booleans.symbol(t(-1.0))

    def test_negation_refloors(self):
        # ¬(satisfied) is an atomic violation: log 0 = -inf would poison
        # downstream sums, so the floor re-applies.
        with relaxation_scope(0.1):
            result = ~Booleans.symbol(tl(1, 0))
        assert torch.allclose(result.tensor, t(math.log(0.1), math.log(0.9)))

    def test_long_conjunction_never_underflows(self):
        # 300 violated conjuncts at ε=1e-2: the log carrier scores
        # 300·log ε ≈ -1381 exactly — a natural-space float32 product
        # would have underflowed to zero at 23 conjuncts.
        with relaxation_scope(1e-2):
            x = Booleans.symbol(torch.zeros(300, dtype=torch.long), name="k")
            result = x.forall("k")
        assert torch.allclose(result.tensor, torch.tensor(300 * math.log(1e-2)))

    def test_differently_relaxed_operands_raise(self):
        # ε is a property of the model, not of a node: two relaxations
        # meeting is an error, not something to reconcile with max().
        with relaxation_scope(0.1):
            a = Booleans.symbol(tl(0, 1))
        with relaxation_scope(0.3):
            b = Booleans.symbol(tl(1, 1))
        with pytest.raises(ValueError, match="relaxed differently"):
            a & b


class TestRelaxationScope:
    """The ambient scope is the only source of ε."""

    def test_scope_floors_predicates_and_terms(self):
        with relaxation_scope(0.1):
            pred = Booleans.symbol(tl(1, 2) == 2)
            term = Booleans.symbol(tl(0, 1))
        assert torch.allclose(pred.tensor, t(math.log(0.1), 0.0))
        assert pred.relaxation == 0.1
        assert torch.allclose(term.tensor, t(math.log(0.1), 0.0))
        assert term.relaxation == 0.1

    def test_entry_point_takes_no_relaxation_argument(self):
        # A per-node ε is a TypeError, not a silently ignored kwarg.
        with pytest.raises(TypeError):
            Booleans.symbol(tl(0, 1), relaxation=0.3)

    def test_nested_scope_is_innermost(self):
        # The scope is a plain ContextVar stack: the innermost wins and the
        # outer value is restored on exit.
        with relaxation_scope(0.1):
            with relaxation_scope(0.3):
                inner = Booleans.symbol(tl(1) == 2)
            outer = Booleans.symbol(tl(1) == 2)
        assert torch.allclose(inner.tensor, t(math.log(0.3)))
        assert torch.allclose(outer.tensor, t(math.log(0.1)))

    def test_scope_is_exited(self):
        with relaxation_scope(0.1):
            pass
        result = Booleans.symbol(tl(1) == 2)
        assert result.relaxation is None
        assert result.tensor.item() == 0

    def test_fuzzy_ignores_scope(self):
        with relaxation_scope(0.1):
            result = Fuzzy.symbol(t(0.0, 0.7))
        assert result.relaxation is None
        assert torch.allclose(result.tensor, t(0.0, 0.7))


class TestExactUnderRelaxationWarning:
    def test_hard_system_warns_once_and_keeps_values(self):
        import warnings

        from rebayes.formal import BooleanAlgebra, FormalSystem

        hard = FormalSystem("Hard", BooleanAlgebra, FOLTensor)
        x = tl(1, 0)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with relaxation_scope(0.1):
                first = hard.symbol(x)
                second = hard.symbol(x)
        user_warnings = [w for w in caught if issubclass(w.category, UserWarning)]
        assert len(user_warnings) == 1
        assert "Hard" in str(user_warnings[0].message)
        assert torch.equal(first.tensor, x)
        assert torch.equal(second.tensor, x)

    def test_hard_system_outside_scope_does_not_warn(self):
        import warnings

        from rebayes.formal import BooleanAlgebra, FormalSystem

        hard = FormalSystem("Hard", BooleanAlgebra, FOLTensor)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            hard.symbol(tl(1, 0))

    def test_relaxable_and_fuzzy_systems_do_not_warn(self):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with relaxation_scope(0.1):
                Booleans.symbol(t(0.0, 1.0))
                Fuzzy.symbol(t(0.0, 0.7))
                FuzzyLukasiewicz.symbol(t(0.0, 0.7))
                FuzzyGodel.symbol(t(0.0, 0.7))


class TestSymbolsCarryNoSystem:
    def test_symbols_and_their_operations_carry_no_system(self):
        from rebayes.formal import FormalSystem

        x = bt(1, 0, name="k")
        y = bt(1, 1, name="k")
        derived = [
            x,
            ~x,
            x & y,
            x | y,
            x >> y,
            FOLTensor.conjunction([x, y]),
            FOLTensor.disjunction([x, y]),
            x.forall("k"),
            x.rearrange("k -> k"),
        ]
        assert not any(hasattr(symbol, "system") for symbol in derived)
        assert not hasattr(FormalSystem, "of")
        with pytest.raises(TypeError):
            FOLTensor(tl(1), Booleans.algebra, system=Booleans)
