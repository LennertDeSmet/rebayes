"""Tests for keepdim in rebayes.core.algebras.operation."""

from __future__ import annotations

import torch

from rebayes.core.algebras import MaxProduct, SumProduct


def test_max_keepdim_true_shape():
    """Max with keepdim=True preserves the reduced dimension."""
    x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    got = MaxProduct.oplus(x, dim=0, keepdim=True, space="nat")
    assert got.shape == (1, 2)


def test_max_keepdim_false_shape():
    x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    got = MaxProduct.oplus(x, dim=0, keepdim=False, space="nat")
    assert got.shape == (2,)


def test_max_values_correct():
    x = torch.tensor([[1.0, 5.0], [3.0, 2.0]])
    got = MaxProduct.oplus(x, dim=0, keepdim=False, space="nat")
    assert torch.allclose(got, torch.tensor([3.0, 5.0]))


def test_sum_product_oplus_log():
    x = torch.tensor([-1.0, -2.0])
    expected = torch.logsumexp(x, dim=0)
    got = SumProduct.oplus(x, dim=0, space="log")
    assert torch.allclose(got, expected)


def test_operation_without_its_methods_cannot_be_instantiated():
    import pytest

    from rebayes.core.algebras.operation import Operation

    class Incomplete(Operation):
        def op(self, tensors, dim=0, keepdim=False):
            return tensors

    with pytest.raises(TypeError):
        Incomplete()
    with pytest.raises(TypeError):
        Operation()


def test_product_inverts_to_the_reciprocal_in_nat_and_the_negation_in_log():
    from rebayes.core.algebras.operation import Product

    x = torch.tensor([0.5, 2.0, 4.0])

    nat = Product().invert(x, space="nat")
    log = Product().invert(x.log(), space="log")

    assert torch.allclose(nat, torch.tensor([2.0, 0.5, 0.25]))
    assert torch.allclose(log, -x.log())


def test_every_operation_but_product_has_no_inverse():
    import pytest

    from rebayes.core.algebras import operation

    others = [
        operation.Sum,
        operation.Max,
        operation.Min,
        operation.Negate,
        operation.BoundedSum,
        operation.ProbabilisticOr,
        operation.LukasiewiczAnd,
    ]
    library = {
        kind
        for kind in operation.Operation.__subclasses__()
        if kind.__module__ == operation.__name__
    }
    assert set(others) | {operation.Product} == library

    x = torch.tensor([0.5, 2.0])
    for kind in others:
        for space in ("nat", "log"):
            with pytest.raises(NotImplementedError):
                kind().invert(x, space=space)
