"""Tests for domains and algebras."""

from __future__ import annotations

import pytest
import torch

from rebayes.core.algebras import (
    BooleanAlgebra,
    Bools,
    DomainError,
    GodelAlgebra,
    LukasiewiczAlgebra,
    ProductAlgebra,
    UnitInterval,
)


def t(*vals):
    return torch.tensor(vals, dtype=torch.float32)


def ti(*vals):
    return torch.tensor(vals, dtype=torch.long)


# ---------------------------------------------------------------------------
# Domain tests
# ---------------------------------------------------------------------------


class TestDomains:
    def test_discrete_set_valid(self):
        Bools.check(torch.tensor([0, 1, 0, 1], dtype=torch.float32), space="nat")

    def test_discrete_set_invalid(self):
        with pytest.raises(DomainError):
            Bools.check(t(0.5), space="nat")

    def test_interval_valid(self):
        UnitInterval.check(t(0.0, 0.5, 1.0), space="nat")

    def test_interval_invalid_high(self):
        with pytest.raises(DomainError):
            UnitInterval.check(t(1.5), space="nat")

    def test_interval_invalid_low(self):
        with pytest.raises(DomainError):
            UnitInterval.check(t(-0.1), space="nat")

    def test_domain_error_message_contains_offending_values(self):
        with pytest.raises(DomainError, match="Offending values"):
            Bools.check(t(0.5), space="nat")

    def test_domains_default_to_log_space(self):
        Bools.check(t(-float("inf"), 0.0))
        UnitInterval.check(torch.log(t(0.2, 1.0)))
        with pytest.raises(DomainError):
            UnitInterval.check(t(0.5))

    def test_domain_error_lists_values_outside_the_checked_space(self):
        with pytest.raises(DomainError, match=r"Offending values: \[1\.0\]"):
            Bools.check(t(0.0, 1.0, -float("inf")), space="log")


# ---------------------------------------------------------------------------
# BooleanAlgebra tests
# ---------------------------------------------------------------------------


def _pair(a, b):
    return torch.stack([a, b])


class TestBooleanAlgebra:
    alg = BooleanAlgebra

    def test_otimes(self):
        a = torch.tensor([1, 0, 1], dtype=torch.long)
        b = torch.tensor([1, 1, 0], dtype=torch.long)
        expected = torch.tensor([1, 0, 0], dtype=torch.long)
        assert torch.equal(self.alg.otimes(_pair(a, b), space="nat"), expected)

    def test_oplus(self):
        a = torch.tensor([1, 0, 0], dtype=torch.long)
        b = torch.tensor([0, 0, 1], dtype=torch.long)
        expected = torch.tensor([1, 0, 1], dtype=torch.long)
        assert torch.equal(self.alg.oplus(_pair(a, b), space="nat"), expected)

    def test_negate(self):
        a = torch.tensor([1, 0, 1], dtype=torch.long)
        expected = torch.tensor([0, 1, 0], dtype=torch.long)
        assert torch.equal(self.alg.negate(a, space="nat"), expected)

    def test_identity_otimes(self):
        # x ∧ 1 == x
        x = torch.tensor([1, 0, 1], dtype=torch.long)
        top = torch.ones_like(x)
        assert torch.equal(self.alg.otimes(_pair(x, top), space="nat"), x)

    def test_identity_oplus(self):
        # x ∨ 0 == x
        x = torch.tensor([1, 0, 1], dtype=torch.long)
        bot = torch.zeros_like(x)
        assert torch.equal(self.alg.oplus(_pair(x, bot), space="nat"), x)

    def test_domain_check_raises(self):
        with pytest.raises(DomainError):
            self.alg.check(t(0.5), "nat")


# ---------------------------------------------------------------------------
# ProductAlgebra tests
# ---------------------------------------------------------------------------


class TestProductAlgebra:
    alg = ProductAlgebra

    def test_otimes(self):
        a = t(0.5, 0.8)
        b = t(0.5, 0.5)
        expected = t(0.25, 0.4)
        assert torch.allclose(self.alg.otimes(_pair(a, b), space="nat"), expected)

    def test_oplus(self):
        # a + b - a*b
        a = t(0.5, 0.0)
        b = t(0.5, 0.8)
        expected = t(0.75, 0.8)
        assert torch.allclose(self.alg.oplus(_pair(a, b), space="nat"), expected)

    def test_negate(self):
        a = t(0.3, 0.7)
        assert torch.allclose(self.alg.negate(a, space="nat"), t(0.7, 0.3))

    def test_identity_otimes(self):
        x = t(0.3, 0.7)
        top = torch.ones_like(x)
        assert torch.allclose(self.alg.otimes(_pair(x, top), space="nat"), x)

    def test_identity_oplus(self):
        x = t(0.3, 0.7)
        bot = torch.zeros_like(x)
        assert torch.allclose(self.alg.oplus(_pair(x, bot), space="nat"), x)

    def test_domain_check_raises(self):
        with pytest.raises(DomainError):
            self.alg.check(t(1.5), "nat")


# ---------------------------------------------------------------------------
# LukasiewiczAlgebra tests
# ---------------------------------------------------------------------------


class TestLukasiewiczAlgebra:
    alg = LukasiewiczAlgebra

    def test_otimes(self):
        a = t(0.3, 0.8)
        b = t(0.5, 0.5)
        # clamp(a+b-1, 0, 1)
        expected = torch.clamp(a + b - 1, 0, 1)
        assert torch.allclose(self.alg.otimes(_pair(a, b), space="nat"), expected)

    def test_oplus(self):
        a = t(0.3, 0.8)
        b = t(0.5, 0.5)
        expected = torch.clamp(a + b, 0, 1)
        assert torch.allclose(self.alg.oplus(_pair(a, b), space="nat"), expected)

    def test_negate(self):
        assert torch.allclose(self.alg.negate(t(0.3), space="nat"), t(0.7))

    def test_identity_otimes(self):
        x = t(0.4)
        top = torch.ones_like(x)
        assert torch.allclose(self.alg.otimes(_pair(x, top), space="nat"), x)

    def test_identity_oplus(self):
        x = t(0.4)
        bot = torch.zeros_like(x)
        assert torch.allclose(self.alg.oplus(_pair(x, bot), space="nat"), x)


# ---------------------------------------------------------------------------
# GodelAlgebra tests
# ---------------------------------------------------------------------------


class TestGodelAlgebra:
    alg = GodelAlgebra

    def test_otimes(self):
        a = t(0.3, 0.8)
        b = t(0.5, 0.5)
        assert torch.allclose(self.alg.otimes(_pair(a, b), space="nat"), t(0.3, 0.5))

    def test_oplus(self):
        a = t(0.3, 0.8)
        b = t(0.5, 0.5)
        assert torch.allclose(self.alg.oplus(_pair(a, b), space="nat"), t(0.5, 0.8))

    def test_negate(self):
        assert torch.allclose(self.alg.negate(t(0.3), space="nat"), t(0.7))

    def test_identity_otimes(self):
        x = t(0.4)
        top = torch.ones_like(x)
        assert torch.allclose(self.alg.otimes(_pair(x, top), space="nat"), x)

    def test_identity_oplus(self):
        x = t(0.4)
        bot = torch.zeros_like(x)
        assert torch.allclose(self.alg.oplus(_pair(x, bot), space="nat"), x)


# ---------------------------------------------------------------------------
# Hierarchy + log-space tests
# ---------------------------------------------------------------------------

LOGIC_ALGEBRAS = (BooleanAlgebra, ProductAlgebra, LukasiewiczAlgebra, GodelAlgebra)


class TestHierarchy:
    """All four shipped logic algebras are complemented bimonoids."""

    def test_instance(self):
        from rebayes.core.algebras import Algebra, Bimonoid, ComplementedBimonoid

        for alg in LOGIC_ALGEBRAS:
            assert isinstance(alg, ComplementedBimonoid)
            assert isinstance(alg, Bimonoid)
            assert isinstance(alg, Algebra)

    def test_zero_is_bottom_and_one_is_top(self):
        for alg in LOGIC_ALGEBRAS:
            assert alg.zero(space="nat") == 0.0
            assert alg.one(space="nat") == 1.0
            assert alg.zero(space="log") == -float("inf")
            assert alg.one(space="log") == 0.0


class TestLogSpace:
    """Operations honour ``space="log"``: log-prob inputs → log-prob outputs."""

    def test_product_otimes_log(self):
        # log(0.5) + log(0.5) = log(0.25)
        alg = ProductAlgebra
        a = torch.log(t(0.5, 0.8))
        b = torch.log(t(0.5, 0.5))
        out = alg.otimes(_pair(a, b), space="log")
        assert torch.allclose(out, torch.log(t(0.25, 0.4)), atol=1e-5)

    def test_product_negate_log(self):
        # log(1 - exp(log(0.3))) = log(0.7)
        alg = ProductAlgebra
        out = alg.negate(torch.log(t(0.3)), space="log")
        assert torch.allclose(out, torch.log(t(0.7)), atol=1e-5)

    def test_negate_defaults_to_log_space(self):
        out = ProductAlgebra.negate(torch.log(t(0.3)))
        assert torch.allclose(out, torch.log(t(0.7)), atol=1e-5)

    def test_godel_otimes_log(self):
        # log-space min == min(log-space inputs)
        alg = GodelAlgebra
        a = torch.log(t(0.3, 0.8))
        b = torch.log(t(0.5, 0.5))
        out = alg.otimes(_pair(a, b), space="log")
        assert torch.allclose(out, torch.log(t(0.3, 0.5)), atol=1e-5)

    def test_godel_oplus_log(self):
        alg = GodelAlgebra
        a = torch.log(t(0.3, 0.8))
        b = torch.log(t(0.5, 0.5))
        out = alg.oplus(_pair(a, b), space="log")
        assert torch.allclose(out, torch.log(t(0.5, 0.8)), atol=1e-5)

    def test_product_oplus_log(self):
        # ProbabilisticOr in log space.
        alg = ProductAlgebra
        a = torch.log(t(0.5, 0.0001))
        b = torch.log(t(0.5, 0.8))
        out = alg.oplus(_pair(a, b), space="log")
        expected = torch.log(t(0.75, 0.8 + 0.0001 - 0.8 * 0.0001))
        assert torch.allclose(out, expected, atol=1e-4)
