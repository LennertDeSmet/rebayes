"""Tests for SymbolTensor and FOLTensor."""

from __future__ import annotations

import pytest
import torch

from rebayes.core.algebras import DomainError
from rebayes.formal import Booleans, Fuzzy
from rebayes.formal.symbol import FOLTensor


def tl(*vals):
    return torch.tensor(vals, dtype=torch.long)


def tf(*vals):
    return torch.tensor(vals, dtype=torch.float32)


class TestSymbolWrapping:
    def test_symbol_creates_foltensor(self):
        ft = Booleans.symbol(tl(1, 0))
        assert isinstance(ft, FOLTensor)
        assert torch.equal(ft.tensor, tl(1, 0))

    def test_symbol_out_of_domain_raises(self):
        with pytest.raises(DomainError):
            Booleans.symbol(tf(0.5))

    def test_repr(self):
        ft = Booleans.symbol(tl(1, 0))
        assert "Boolean" in repr(ft)


class TestFOLTensorOperators:
    def test_and_operator(self):
        a = Booleans.symbol(tl(1, 0))
        b = Booleans.symbol(tl(1, 1))
        result = a & b
        assert isinstance(result, FOLTensor)
        assert torch.equal(result.tensor, tl(1, 0))

    def test_or_operator(self):
        a = Booleans.symbol(tl(1, 0))
        b = Booleans.symbol(tl(0, 1))
        result = a | b
        assert isinstance(result, FOLTensor)
        assert torch.equal(result.tensor, tl(1, 1))

    def test_invert_operator(self):
        a = Booleans.symbol(tl(1, 0))
        result = ~a
        assert isinstance(result, FOLTensor)
        assert torch.equal(result.tensor, tl(0, 1))

    def test_chaining(self):
        a = Booleans.symbol(tl(1, 0, 1))
        b = Booleans.symbol(tl(1, 1, 0))
        c = Booleans.symbol(tl(0, 1, 1))
        result = a & b & c
        assert isinstance(result, FOLTensor)
        assert torch.equal(result.tensor, tl(0, 0, 0))

    def test_cross_algebra_raises(self):
        a = Booleans.symbol(tl(1, 0))
        b = Fuzzy.symbol(tf(1.0, 0.0))
        with pytest.raises(TypeError, match="across algebras"):
            _ = a & b

    def test_rshift_implies(self):
        a = Booleans.symbol(tl(1, 0))
        b = Booleans.symbol(tl(0, 1))
        result = a >> b
        # a -> b == ~a | b: [~1|0, ~0|1] = [0|0, 1|1] = [0, 1]
        assert torch.equal(result.tensor, tl(0, 1))


class TestEqualityIsNotAnOperator:
    def test_eq_raises(self):
        a = Booleans.symbol(tl(1, 0))
        with pytest.raises(TypeError):
            a == a

    def test_ne_raises(self):
        a = Booleans.symbol(tl(1, 0))
        with pytest.raises(TypeError):
            a != Booleans.symbol(tl(1, 0))

    def test_symbols_are_hashable(self):
        a = Booleans.symbol(tl(1, 0))
        assert hash(a) == hash(a)


class TestFOLTensorWithRawTensor:
    def test_and_with_raw_tensor_raises(self):
        # Strict API: logical operators require both operands wrapped.
        a = Booleans.symbol(tl(1, 0))
        with pytest.raises(TypeError):
            a & tl(0, 1)

    def test_and_with_wrapped_tensor(self):
        a = Booleans.symbol(tl(1, 0))
        result = a & Booleans.symbol(tl(0, 1))
        assert isinstance(result, FOLTensor)
        assert torch.equal(result.tensor, tl(0, 0))


class TestAutoUnwrapInFamilies:
    """A PF returning a symbol should be auto-unwrapped by the family."""

    def test_bernoulli_conditional_unwraps_foltensor(self):
        from rebayes.families import Bernoulli
        from rebayes.families.base import PF as BasePF

        class BoolPF(BasePF):
            def forward(self, inputs):
                # Return prob=1.0 as a Booleans FOLTensor
                batch = inputs[next(iter(inputs))].shape[:-1]
                val = torch.ones(batch + (1,))
                return Booleans.symbol(val)

        fam = Bernoulli(dim=1, pf=BoolPF(), parents=["x"], parametrisation="prob")
        cond = [torch.zeros(1, 1)]
        x = torch.ones(1, 1)
        ll = fam.log_likelihood(x, cond)
        assert torch.isfinite(ll).all()


class TestSymbolValue:
    def test_unrelaxed_value_in_nat_and_log(self):
        x = tf(0.25, 1.0)
        symbol = Fuzzy.symbol(x)
        assert torch.equal(symbol.value("nat"), x)
        assert torch.allclose(symbol.value("log"), x.log())

    def test_relaxed_value_in_log_and_nat(self):
        from rebayes.formal import relaxation_scope

        with relaxation_scope(1e-6):
            symbol = Booleans.symbol(tf(0.25, 1.0))
        assert torch.equal(symbol.value("log"), symbol.tensor)
        assert torch.allclose(symbol.value("nat"), symbol.tensor.exp())
        assert torch.allclose(symbol.value("nat"), tf(0.25, 1.0))

    def test_value_rejects_unknown_space(self):
        symbol = Fuzzy.symbol(tf(0.25, 1.0))
        with pytest.raises(ValueError):
            symbol.value("foo")


class TestSymbolSpace:
    def test_exact_log_symbol_stays_in_log(self):
        symbol = Booleans.symbol(tf(0.0, -float("inf")), space="log")
        negated = ~symbol
        assert symbol.space == "log"
        assert symbol.relaxation is None
        assert torch.equal(negated.value("nat"), tf(0.0, 1.0))

    def test_fuzzy_log_and_nat_agree(self):
        a = tf(0.3, 0.9)
        b = tf(0.5, 0.2)
        in_nat = Fuzzy.symbol(a) & ~Fuzzy.symbol(b)
        a_log = Fuzzy.symbol(a.log(), space="log")
        b_log = Fuzzy.symbol(b.log(), space="log")
        in_log = a_log & ~b_log
        assert in_log.space == "log"
        assert torch.allclose(in_log.value("nat"), in_nat.value("nat"))

    def test_mixed_spaces_meet_in_log(self):
        a = tf(0.3, 0.9)
        b = tf(0.5, 0.2)
        mixed = Fuzzy.symbol(a) | Fuzzy.symbol(b.log(), space="log")
        expected = Fuzzy.symbol(a) | Fuzzy.symbol(b)
        assert mixed.space == "log"
        assert torch.allclose(mixed.value("nat"), expected.value("nat"))

    def test_relaxed_symbol_must_be_in_log(self):
        with pytest.raises(ValueError):
            FOLTensor(tf(1.0), Booleans.algebra, "nat", 1e-6)


def godel(x, name=None):
    from rebayes.formal import FuzzyGodel

    return FuzzyGodel.symbol(x, name=name)


class TestNamedSymbols:
    def test_name_covers_the_trailing_axes(self):
        x = torch.rand(2, 3, 4)
        symbol = godel(x, name="h f")
        assert symbol.names == ("h", "f")
        assert torch.equal(symbol.tensor, x)

    def test_unnamed_symbol_is_all_batch(self):
        assert Booleans.symbol(tl(1, 0)).names is None

    def test_clashing_names_raise(self):
        with pytest.raises(ValueError):
            godel(torch.rand(3, 3), name="h h")

    def test_more_names_than_axes_raise(self):
        with pytest.raises(ValueError):
            godel(torch.rand(3), name="h f")

    def test_same_tensor_under_two_names_broadcasts_and_shares(self):
        x = torch.rand(2, 3, 4)
        first = godel(x, name="h1 f")
        second = godel(x, name="h2 f")

        both = first & second

        expected = torch.minimum(x[:, :, :, None], x.permute(0, 2, 1)[:, None, :, :])
        assert both.names == ("h1", "f", "h2")
        assert torch.equal(both.tensor, expected)

    def test_symbol_passes_a_named_symbol_through(self):
        named = godel(torch.rand(2, 3), name="k")
        assert Booleans.symbol(Booleans.symbol(tl(1, 0), name="k")).names == ("k",)
        assert godel(named) is named
        assert godel(named, name="k") is named

    def test_symbol_names_an_unnamed_symbol(self):
        x = torch.rand(2, 3)
        named = godel(godel(x), name="k")
        assert named.names == ("k",)
        assert torch.equal(named.tensor, x)

    def test_symbol_refuses_to_rename(self):
        with pytest.raises(ValueError, match="rearrange"):
            godel(godel(torch.rand(3), name="k"), name="j")

    def test_repr_shows_names(self):
        assert "names=" in repr(godel(torch.rand(3), name="k"))

    def test_eq_raises_on_named_symbols(self):
        a = godel(torch.rand(3), name="k")
        with pytest.raises(TypeError, match="not an operator"):
            a == a


class TestNamedOperators:
    def test_operands_align_by_name(self):
        x = torch.tensor([[0.0, 1.0, 0.0], [1.0, 1.0, 0.0]])
        y = torch.tensor([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
        a = Booleans.symbol(x, name="r c")
        b = Booleans.symbol(y, name="c r")
        y = y.T

        assert (a & b).names == ("r", "c")
        assert torch.equal((a & b).tensor, x * y)
        assert torch.equal((a | b).tensor, torch.clamp(x + y, max=1))
        assert torch.equal((a >> b).tensor, torch.clamp(1 - x + y, max=1))
        assert torch.equal(a.apply(a.algebra.negate).tensor, 1 - x)
        assert (~b).names == ("c", "r")

    def test_names_in_one_operand_broadcast(self):
        x = torch.rand(2, 3)
        y = torch.rand(2, 4)
        a = godel(x, name="r")
        b = godel(y, name="c")

        out = a | b

        assert out.names == ("r", "c")
        assert torch.equal(out.tensor, torch.maximum(x[:, :, None], y[:, None, :]))

    def test_unnamed_operand_broadcasts_over_batch(self):
        x = torch.rand(2, 3)
        batch = torch.rand(2)
        out = godel(x, name="k") & godel(batch)
        assert out.names == ("k",)
        assert torch.equal(out.tensor, torch.minimum(x, batch[:, None]))

    def test_nary_connectives_align_by_name(self):
        x = torch.rand(2, 3)
        a = godel(x, name="r c")
        b = godel(x.T, name="c r")
        c = godel(x[0], name="c")

        out = FOLTensor.conjunction([a, b, c])
        disjoined = FOLTensor.disjunction([a, b, c])

        assert out.names == ("r", "c")
        assert torch.equal(out.tensor, torch.minimum(x, x[0]))
        assert torch.equal(disjoined.tensor, torch.maximum(x, x[0]))

    def test_relaxed_negation_keeps_names(self):
        from rebayes.formal import relaxation_scope

        with relaxation_scope(1e-6):
            x = Booleans.symbol(tf(0.0, 1.0), name="k")
        assert (~x).names == ("k",)


class TestNamedReduction:
    def test_forall_reduces_only_the_named_axis(self):
        x = torch.rand(2, 3, 4)
        out = godel(x, name="h f").forall("h")
        assert out.names == ("f",)
        assert torch.equal(out.tensor, x.amin(1))

    def test_exists_over_every_name_keeps_the_batch_axis(self):
        x = torch.rand(2, 3, 4)
        out = godel(x, name="h f").exists("f h")
        assert out.names == ()
        assert torch.equal(out.tensor, x.amax((1, 2)))

    def test_reduce_takes_names_and_an_operation(self):
        x = torch.rand(2, 3, 4)
        symbol = godel(x, name="h f")
        out = symbol.reduce("f", symbol.algebra.oplus)
        assert out.names == ("h",)
        assert torch.equal(out.tensor, x.amax(2))

    def test_relaxed_forall_keeps_relaxation_in_log(self):
        from rebayes.formal import relaxation_scope

        with relaxation_scope(0.1):
            x = Booleans.symbol(
                torch.tensor([[1.0, 0.0, 0.0], [1.0, 1.0, 1.0]]), name="k"
            )
        out = x.forall("k")
        assert out.relaxation == 0.1
        assert out.space == "log"
        assert torch.allclose(
            out.tensor, torch.tensor([2 * torch.log(torch.tensor(0.1)), 0.0])
        )

    def test_unknown_name_raises(self):
        with pytest.raises(ValueError):
            godel(torch.rand(2, 3), name="k").forall("j")

    def test_unnamed_symbol_cannot_be_quantified(self):
        with pytest.raises(ValueError, match="name"):
            godel(torch.rand(2, 3)).forall("k")

    def test_einops_patterns_are_no_longer_accepted(self):
        x = godel(torch.rand(2, 3), name="k")
        with pytest.raises(ValueError):
            x.forall("... k -> ...")
        with pytest.raises(ValueError):
            x.exists("k -> 1")


class TestNamedRearrange:
    def test_permutes_named_axes_behind_the_batch(self):
        x = torch.rand(2, 3, 4)
        out = godel(x, name="h f").rearrange("h f -> f h")
        assert out.names == ("f", "h")
        assert torch.equal(out.tensor, x.transpose(1, 2))

    def test_merged_axis_is_named_by_its_group(self):
        x = torch.rand(5, 2, 3, 4)
        out = godel(x, name="house1 house2 feeder")
        out = out.rearrange("house1 house2 feeder -> (house1 house2) feeder")
        assert out.names == ("(house1 house2)", "feeder")
        assert torch.equal(out.tensor, x.reshape(5, 6, 4))

    def test_merged_axis_splits_back(self):
        x = torch.rand(5, 2, 3, 4)
        merged = godel(x, name="house1 house2 feeder")
        merged = merged.rearrange("house1 house2 feeder -> (house1 house2) feeder")

        split = merged.rearrange(
            "(house1 house2) feeder -> house1 house2 feeder", house1=2
        )

        assert split.names == ("house1", "house2", "feeder")
        assert torch.equal(split.tensor, x)

    def test_merged_axis_can_be_quantified(self):
        x = torch.rand(5, 2, 3, 4)
        merged = godel(x, name="a b f")
        merged = merged.rearrange("a b f -> (a b) f")
        out = merged.forall("(a b)")
        assert out.names == ("f",)
        assert torch.equal(out.tensor, x.amin((1, 2)))

    def test_rearrange_keeps_space_and_relaxation(self):
        from rebayes.formal import relaxation_scope

        with relaxation_scope(0.1):
            x = Booleans.symbol(torch.ones(2, 3), name="r c")
        out = x.rearrange("r c -> c r")
        assert out.relaxation == 0.1
        assert out.space == "log"

    def test_pattern_must_start_from_the_symbols_names(self):
        x = godel(torch.rand(2, 3), name="r c")
        with pytest.raises(ValueError):
            x.rearrange("c r -> r c")
        with pytest.raises(ValueError):
            x.rearrange("... r c -> ... c r")

    def test_unnamed_symbol_cannot_be_rearranged(self):
        with pytest.raises(ValueError):
            godel(torch.rand(2, 3)).rearrange("r -> r")

    def test_unit_tokens_are_not_axis_names(self):
        x = godel(torch.rand(2, 3), name="h f")
        for pattern in ("h f -> h f ()", "h f -> h f 1"):
            with pytest.raises(ValueError):
                x.rearrange(pattern)
