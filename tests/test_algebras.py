"""Tests for rebayes.core.algebras: SumProduct, MaxProduct, ArgmaxProduct."""

from __future__ import annotations

import pytest
import torch

from rebayes.core.algebras import ArgmaxProduct, MaxProduct, SumProduct


def test_sum_product_oplus_log():
    # log-sum-exp of [-1, -2] should equal torch.logsumexp
    x = torch.tensor([-1.0, -2.0])
    expected = torch.logsumexp(x, dim=0)
    got = SumProduct.oplus(x, dim=0, space="log")
    assert torch.allclose(got, expected)


def test_max_product_oplus_keepdim_shape():
    x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    got = MaxProduct.oplus(x, dim=0, keepdim=True, space="nat")
    assert got.shape == (1, 2)


def test_max_product_oplus_no_keepdim():
    x = torch.tensor([[1.0, 3.0], [2.0, 1.0]])
    got = MaxProduct.oplus(x, dim=0, keepdim=False, space="nat")
    assert got.shape == (2,)
    assert torch.allclose(got, torch.tensor([2.0, 3.0]))


def test_argmax_product_keeps_the_winning_weight():
    x = torch.tensor([[1.0, 5.0], [3.0, 2.0]])
    got = ArgmaxProduct.oplus(ArgmaxProduct.lift(x), dim=0, space="nat")
    assert got.weight.shape == (1, 2)
    assert torch.allclose(got.weight, torch.tensor([[3.0, 5.0]]))


def test_argmax_product_selects_the_witness():
    x = torch.tensor([[1.0, 5.0], [3.0, 2.0]])
    v = torch.tensor([[[0.0], [0.0]], [[1.0], [1.0]]])
    got = ArgmaxProduct.oplus(ArgmaxProduct.lift(x, {"v": v}), dim=0, space="nat")
    assert torch.allclose(got["v"], torch.tensor([[1.0], [0.0]]))


def test_zero_and_one_are_the_identities_of_the_weight_bimonoid():
    assert SumProduct.zero(space="nat") == 0.0
    assert SumProduct.zero(space="log") == -float("inf")
    assert SumProduct.one(space="nat") == 1.0
    assert SumProduct.one(space="log") == 0.0
    assert MaxProduct.zero(space="nat") == 0.0
    assert MaxProduct.zero(space="log") == -float("inf")


def test_scale_annihilates_at_zero():
    # A zero weight kills an infinite value rather than producing a NaN.
    x = torch.tensor([float("inf"), 2.0])
    w = torch.tensor([0.0, 3.0])
    got = SumProduct.scale(x, w, space="nat")
    assert torch.allclose(got, torch.tensor([0.0, 6.0]))


def test_distributive_marks_the_semirings():
    from rebayes.core.algebras import (
        BooleanAlgebra,
        GodelAlgebra,
        LukasiewiczAlgebra,
        ProductAlgebra,
    )

    assert SumProduct.distributive is True
    assert MaxProduct.distributive is True
    assert BooleanAlgebra.distributive is True
    assert GodelAlgebra.distributive is True
    assert ProductAlgebra.distributive is False
    assert LukasiewiczAlgebra.distributive is False


def test_check_is_the_single_domain_check_on_algebra():
    from rebayes.core.algebras import (
        Algebra,
        Bimonoid,
        BooleanAlgebra,
        ComplementedBimonoid,
        DomainError,
    )

    assert "check" in Algebra.__dict__
    assert "check" not in Bimonoid.__dict__
    assert "check" not in ComplementedBimonoid.__dict__
    assert not hasattr(ComplementedBimonoid, "_check")
    SumProduct.check(torch.tensor([0.0, 2.0]), "nat")
    BooleanAlgebra.check(torch.tensor([0.0, -float("inf")]), "log")
    with pytest.raises(DomainError):
        SumProduct.check(torch.tensor([-1.0]), "nat")
    with pytest.raises(DomainError):
        BooleanAlgebra.check(torch.tensor([0.5]), "nat")
    with pytest.raises(ValueError):
        Algebra(name="bare").check(torch.tensor([0.0]), "nat")


def test_constructors_take_name_and_domain_first_and_require_them():
    import inspect

    from rebayes.core.algebras import Bimonoid, ComplementedBimonoid
    from rebayes.core.algebras.monoid import ProductMonoid, SumMonoid

    expected = {
        Bimonoid: ["self", "name", "domain", "plus", "times", "distributive"],
        ComplementedBimonoid: [
            "self",
            "name",
            "domain",
            "plus",
            "times",
            "negation",
            "distributive",
        ],
    }
    for cls, names in expected.items():
        parameters = inspect.signature(cls.__init__).parameters
        assert list(parameters) == names
        assert parameters["distributive"].kind is inspect.Parameter.KEYWORD_ONLY
        for name in names[1:-1]:
            assert parameters[name].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
            assert parameters[name].default is inspect.Parameter.empty
    with pytest.raises(TypeError):
        Bimonoid(plus=SumMonoid, times=ProductMonoid, distributive=True)


def test_positional_construction_reproduces_the_builtins():
    from rebayes.core.algebras import Bimonoid, BooleanAlgebra, ComplementedBimonoid
    from rebayes.core.algebras.domain import Bools, NonNegativeReals
    from rebayes.core.algebras.monoid import (
        BoundedSumMonoid,
        ProductMonoid,
        SumMonoid,
    )
    from rebayes.core.algebras.operation import Negate

    weights = Bimonoid(
        "SumProduct", NonNegativeReals, SumMonoid, ProductMonoid, distributive=True
    )
    logic = ComplementedBimonoid(
        "Boolean", Bools, BoundedSumMonoid, ProductMonoid, Negate(), distributive=True
    )
    x = torch.tensor([[0.5, 2.0], [3.0, 0.0]])
    b = torch.tensor([[0.0, 1.0], [1.0, 1.0]])
    assert repr(weights) == "SumProduct" and weights.domain is NonNegativeReals
    assert repr(logic) == "Boolean" and logic.domain is Bools
    assert torch.equal(weights.oplus(x, space="nat"), SumProduct.oplus(x, space="nat"))
    assert torch.equal(
        weights.otimes(x, space="nat"), SumProduct.otimes(x, space="nat")
    )
    assert torch.equal(
        logic.oplus(b, space="nat"), BooleanAlgebra.oplus(b, space="nat")
    )
    assert torch.equal(
        logic.negate(b, space="nat"), BooleanAlgebra.negate(b, space="nat")
    )


def test_builtins_keep_their_names_and_domains():
    from rebayes.core.algebras import (
        BooleanAlgebra,
        Free,
        GodelAlgebra,
        LukasiewiczAlgebra,
        ProductAlgebra,
    )
    from rebayes.core.algebras.domain import Bools, NonNegativeReals, UnitInterval

    expected = [
        (SumProduct, "SumProduct", NonNegativeReals),
        (MaxProduct, "MaxProduct", NonNegativeReals),
        (BooleanAlgebra, "Boolean", Bools),
        (ProductAlgebra, "Product", UnitInterval),
        (LukasiewiczAlgebra, "Lukasiewicz", UnitInterval),
        (GodelAlgebra, "Godel", UnitInterval),
        (ArgmaxProduct, "Free(MaxProduct, k=1)", NonNegativeReals),
        (Free(SumProduct), "Free(SumProduct, k=None)", NonNegativeReals),
    ]
    for algebra, name, domain in expected:
        assert algebra.name == name
        assert algebra.domain is domain


def test_every_space_default_in_the_algebra_layer_is_log():
    import importlib
    import inspect
    import pkgutil

    import rebayes.core.algebras as algebras

    defaults = {}
    for info in pkgutil.iter_modules(algebras.__path__):
        module = importlib.import_module(f"{algebras.__name__}.{info.name}")
        for owner in vars(module).values():
            if not inspect.isclass(owner) or owner.__module__ != module.__name__:
                continue
            for name, member in vars(owner).items():
                if not callable(member):
                    continue
                parameter = inspect.signature(member).parameters.get("space")
                if parameter is not None and parameter.default is not inspect._empty:
                    defaults[f"{owner.__name__}.{name}"] = parameter.default
    assert "Domain.contains" in defaults
    assert "ComplementedBimonoid.negate" in defaults
    assert {k: v for k, v in defaults.items() if v != "log"} == {}


def test_simplex_accepts_probability_rows_in_both_spaces():
    from rebayes.core.algebras import Simplex

    probs = torch.tensor([[0.5, 0.3, 0.2], [1.0, 0.0, 0.0]])
    log_probs = torch.log(probs)

    Simplex.check(probs, space="nat")
    Simplex.check(log_probs, space="log")
    assert Simplex.contains(probs, space="nat").all()
    assert Simplex.contains(log_probs, space="log").all()


def test_simplex_rejects_rows_off_the_simplex_in_both_spaces():
    from rebayes.core.algebras import DomainError, Simplex

    short_row = torch.tensor([[0.5, 0.3, 0.1]])
    negative_entry = torch.tensor([[-0.5, 1.5]])
    unnormalised_logs = torch.tensor([[0.0, 0.0]])

    with pytest.raises(DomainError):
        Simplex.check(short_row, space="nat")
    with pytest.raises(DomainError, match=r"Offending values: \[-0\.5, 1\.5\]"):
        Simplex.check(negative_entry, space="nat")
    with pytest.raises(DomainError):
        Simplex.check(unnormalised_logs, space="log")
    with pytest.raises(ValueError):
        Simplex.contains(short_row, space="bad")


def test_simplex_mask_flags_every_entry_of_a_bad_row():
    from rebayes.core.algebras import Simplex

    probs = torch.tensor([[0.5, 0.3, 0.2], [0.5, 0.3, 0.1]])
    expected = torch.tensor([[True, True, True], [False, False, False]])

    mask = Simplex.contains(probs, space="nat")

    assert mask.shape == probs.shape
    assert torch.equal(mask, expected)


def test_domain_check_names_the_parameter_in_its_error():
    from rebayes.core.algebras import DomainError, UnitInterval

    with pytest.raises(DomainError, match=r"^Parameter 'p' values in operation 'Op'"):
        UnitInterval.check(torch.tensor([2.0]), op="Op", space="nat", name="p")
    with pytest.raises(DomainError, match=r"^Tensor values in operation 'Op'"):
        UnitInterval.check(torch.tensor([2.0]), op="Op", space="nat")
    with pytest.raises(DomainError, match=r"Offending values: \[2\.0\]"):
        UnitInterval.check(torch.tensor([2.0, 0.5]), space="nat", name="p")


def test_positive_reals_is_open_at_zero_and_reals_reject_only_nan():
    from rebayes.core.algebras import PositiveReals, Reals

    positives = torch.tensor([1e-12, 1.0, float("inf")])
    reals = torch.tensor([-float("inf"), -1.0, 0.0, float("inf")])

    assert PositiveReals.contains(positives, space="nat").all()
    assert not PositiveReals.contains(torch.tensor([0.0]), space="nat").any()
    assert not PositiveReals.contains(torch.tensor([-1e-9]), space="nat").any()
    assert PositiveReals.contains(torch.log(positives), space="log").all()
    assert not PositiveReals.contains(torch.tensor([-float("inf")]), space="log").any()
    assert Reals.contains(reals, space="nat").all()
    assert not Reals.contains(torch.tensor([float("nan")]), space="nat").any()


def test_only_the_product_monoid_is_invertible():
    from rebayes.core.algebras import monoid
    from rebayes.core.algebras.monoid import Monoid

    monoids = [v for v in vars(monoid).values() if isinstance(v, Monoid)]
    assert len(monoids) == 7

    invertible = [m.name for m in monoids if m.invertible]
    assert invertible == ["ProductMonoid"]


def test_monoid_is_not_invertible_by_default():
    from rebayes.core.algebras.monoid import Monoid
    from rebayes.core.algebras.operation import Product

    assert Monoid(Product(), torch.tensor(1.0)).invertible is False
    assert Monoid(Product(), torch.tensor(1.0), invertible=True).invertible is True


def test_oslash_divides_in_both_spaces_and_broadcasts():
    a = torch.tensor([[0.2, 0.6], [0.3, 0.9]])
    b = torch.tensor([0.4, 0.3])
    expected = a / b

    for algebra in (SumProduct, MaxProduct):
        nat = algebra.oslash(a, b, space="nat")
        log = algebra.oslash(a.log(), b.log(), space="log")

        assert nat.shape == (2, 2)
        assert torch.allclose(nat, expected)
        assert torch.allclose(log, expected.log())


def test_zero_over_zero_is_the_zero_element_in_both_spaces():
    zero = torch.tensor([0.0, 0.0])
    b = torch.tensor([0.0, 2.0])

    for algebra in (SumProduct, MaxProduct):
        nat = algebra.oslash(zero, b, space="nat")
        log = algebra.oslash(zero.log(), b.log(), space="log")

        assert torch.equal(nat, torch.zeros(2))
        assert torch.equal(log, torch.full((2,), -float("inf")))


def test_oslash_without_an_invertible_times_raises():
    from rebayes.core.algebras import Bimonoid, NonNegativeReals
    from rebayes.core.algebras.monoid import Monoid, SumMonoid
    from rebayes.core.algebras.operation import Product

    times = Monoid(Product(), torch.tensor(1.0), domain=NonNegativeReals)
    algebra = Bimonoid("Opaque", NonNegativeReals, SumMonoid, times, distributive=True)

    with pytest.raises(ValueError, match="inverse"):
        algebra.oslash(torch.tensor([1.0]), torch.tensor([2.0]), space="nat")


def test_free_oslash_raises_because_a_span_has_no_inverse():
    from rebayes.core.algebras import Free

    algebra = Free(SumProduct, k=2)
    with pytest.raises(NotImplementedError):
        algebra.oslash(torch.tensor([1.0]), torch.tensor([2.0]), space="nat")
