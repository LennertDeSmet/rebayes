"""Tests for the Evaluation quantity.

A fully-observed query has Evaluation as the outermost quantity, so its
forward receives no upstream ``given_variables``. It must behave as if the
upstream given were empty rather than crash.
"""

from __future__ import annotations

import torch

from rebayes.core.quantities import Evaluation, RelayQuantity
from rebayes.families import Bernoulli, Relay


def build_model() -> Relay:
    model = Relay()
    model.add("x", Bernoulli(dim=1, pf=torch.tensor([0.8]), trainable=False))
    model.add("y", Bernoulli(dim=1, pf=torch.tensor([0.4]), trainable=False))
    return model


EXPECTED = torch.log(torch.tensor(0.8)) + torch.log(torch.tensor(0.6))


class TestFullyObservedEvaluation:
    def test_no_upstream_given(self):
        model = build_model()
        query = RelayQuantity(model)
        query = Evaluation(
            query,
            variables=["x", "y"],
            value=lambda _b: [torch.tensor([1.0]), torch.tensor([0.0])],
        )
        log_p = query()
        assert torch.isclose(log_p.sum(), EXPECTED)

    def test_merges_with_upstream_given(self):
        model = build_model()
        query = RelayQuantity(model)
        inner = Evaluation(query, variables=["y"], value=lambda _b: torch.tensor([0.0]))
        outer = Evaluation(inner, variables=["x"], value=lambda _b: torch.tensor([1.0]))
        log_p = outer()
        assert torch.isclose(log_p.sum(), EXPECTED)

    def test_leaves_upstream_given_unchanged(self):
        model = build_model()
        query = RelayQuantity(model)
        query = Evaluation(query, variables=["y"], value=lambda _b: torch.tensor([0.0]))
        given = {"x": torch.tensor([[1.0]])}
        first = query(given_variables=given)
        second = query(given_variables=given)
        assert torch.isclose(first.sum(), EXPECTED)
        assert torch.isclose(second.sum(), EXPECTED)
        assert list(given) == ["x"]


class TestDictEvaluation:
    """The {name: value} form binds values directly."""

    def test_scalar_binding(self):
        model = build_model()
        query = RelayQuantity(model)
        query = Evaluation(query, {"x": 1.0, "y": 0.0})
        assert torch.isclose(query().sum(), EXPECTED)

    def test_tensor_registered_as_buffer(self):
        model = build_model()
        query = RelayQuantity(model)
        query = Evaluation(query, {"x": torch.tensor([1.0]), "y": 0.0})
        assert any("_buffer_" in key for key in query.state_dict())
        assert torch.isclose(query().sum(), EXPECTED)

    def test_callable_value(self):
        model = build_model()
        query = RelayQuantity(model)
        query = Evaluation(query, {"x": lambda _b: torch.tensor([1.0]), "y": 0.0})
        assert torch.isclose(query().sum(), EXPECTED)

    def test_unknown_variable_raises(self):
        import pytest

        model = build_model()
        query = RelayQuantity(model)
        with pytest.raises(ValueError):
            Evaluation(query, {"unknown": 1.0})

    def test_dict_and_value_raises(self):
        import pytest

        model = build_model()
        query = RelayQuantity(model)
        with pytest.raises(ValueError):
            Evaluation(query, {"x": 1.0}, value=lambda _b: torch.tensor([1.0]))
