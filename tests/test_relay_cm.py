"""Tests for the context-manager Relay construction API."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from rebayes.families import Bernoulli, Categorical, Gaussian, Relay
from rebayes.families.base import DistributionFamily

# ---------------------------------------------------------------------------
# Happy-path tests
# ---------------------------------------------------------------------------


def test_cm_basic_chain():
    """CM-built Relay has the same nodes/parents as an imperative build."""
    with Relay() as model:
        Bernoulli("x", dim=3)
        Bernoulli("y", dim=3, pf=nn.Linear(3, 3), parents=["x"])

    imperative = Relay()
    imperative.add("x", Bernoulli(dim=3))
    imperative.add("y", Bernoulli(dim=3, pf=nn.Linear(3, 3)), parents=["x"])

    assert model.get_variables() == imperative.get_variables()
    assert model._parents == imperative._parents


def test_cm_parent_family_reference():
    """parents=[family_ref] resolves to the same graph as parents=['name']."""
    with Relay() as m1:
        x = Bernoulli("x", dim=3)
        Bernoulli("y", dim=3, pf=nn.Linear(3, 3), parents=[x])

    with Relay() as m2:
        Bernoulli("x", dim=3)
        Bernoulli("y", dim=3, pf=nn.Linear(3, 3), parents=["x"])

    assert m1._parents == m2._parents


def test_cm_mixed_parent_kinds():
    """parents=[family_ref, 'str'] works."""
    with Relay() as model:
        a = Bernoulli("a", dim=2)
        Bernoulli("b", dim=2)
        Gaussian("c", dim=2, pf=nn.Linear(4, 4), parents=[a, "b"])

    assert model._parents["c"] == ["a", "b"]


def test_cm_factory_returns_family_with_name():
    """The factory return value is the family instance with .name set."""
    with Relay() as model:  # noqa: F841
        x = Bernoulli("x", dim=3)

    assert isinstance(x, DistributionFamily)
    assert x.name == "x"


def test_method_style_not_needed():
    """The global sample function is the API; no Relay.sample method needed."""
    model = Relay()
    model.add("x", Bernoulli(dim=3))
    assert "x" in model.get_variables()


def test_cm_data_mode_registration():
    """Factory with pf= and no parents registers as a data-mode family."""
    with Relay() as model:
        Gaussian("x", dim=2, pf=nn.Linear(3, 4))

    assert "x" in model.get_variables()
    assert model._parents["x"] == []


def test_cm_equivalence_end_to_end():
    """CM and imperative models have same variables, parents, and produce finite LL."""
    torch.manual_seed(0)
    with Relay() as cm_model:
        Bernoulli("x", dim=2)
        Bernoulli("y", dim=2)

    imp_model = Relay()
    imp_model.add("x", Bernoulli(dim=2))
    imp_model.add("y", Bernoulli(dim=2))

    assert cm_model.get_variables() == imp_model.get_variables()
    assert cm_model._parents == imp_model._parents

    torch.manual_seed(42)
    samples = cm_model.sample(5)
    ll = cm_model.log_likelihood(samples)
    assert torch.isfinite(ll).all()


def test_nested_contexts_innermost_wins():
    """Variable registered inside inner context goes to inner relay only."""
    with Relay() as outer:
        Bernoulli("a", dim=1)
        with Relay() as inner:
            Bernoulli("b", dim=1)

    assert "a" in outer.get_variables()
    assert "a" not in inner.get_variables()
    assert "b" in inner.get_variables()
    assert "b" not in outer.get_variables()


def test_context_cleanup_on_exception():
    """Exception inside `with` block pops the stack; subsequent call raises."""
    with pytest.raises(RuntimeError, match="intentional"):
        with Relay():
            raise RuntimeError("intentional")

    # Stack must be clean — next named factory call must raise no-context error
    with pytest.raises(RuntimeError, match="Relay"):
        Bernoulli("z", dim=1)


# ---------------------------------------------------------------------------
# Error cases
# ---------------------------------------------------------------------------


def test_named_family_outside_context_raises():
    """`Bernoulli('x', dim=3)` with no active Relay raises RuntimeError."""
    with pytest.raises(RuntimeError, match="Relay"):
        Bernoulli("x", dim=3)


def test_parents_without_pf_raises():
    """`Bernoulli('y', dim=3, parents=[x])` without pf= raises ValueError."""
    with Relay() as model:  # noqa: F841
        x = Bernoulli("x", dim=3)
        with pytest.raises(ValueError, match="pf"):
            Bernoulli("y", dim=3, parents=[x])


def test_unnamed_family_as_parent_raises():
    """Using an unnamed family instance as a parent raises ValueError."""
    unnamed = Bernoulli(dim=3)
    with Relay() as model:  # noqa: F841
        with pytest.raises(ValueError, match="unnamed"):
            Bernoulli("y", dim=3, pf=nn.Linear(3, 3), parents=[unnamed])


def test_invalid_parent_type_raises():
    """`parents=[3.14]` raises TypeError naming the offending type."""
    with Relay() as model:  # noqa: F841
        with pytest.raises(TypeError, match="float"):
            Bernoulli("y", dim=3, pf=nn.Linear(3, 3), parents=[3.14])


def test_duplicate_name_raises():
    """Registering two nodes with the same name raises ValueError."""
    with pytest.raises(ValueError):
        with Relay() as model:  # noqa: F841
            Bernoulli("x", dim=3)
            Bernoulli("x", dim=3)


# ---------------------------------------------------------------------------
# CPT and Categorical CM
# ---------------------------------------------------------------------------


def test_cm_cpt_tensor():
    """CPT-style Bernoulli (pf=Tensor) registers correctly."""
    cpt = torch.tensor([0.3, 0.7])
    with Relay() as model:
        x = Bernoulli("x", dim=1)
        Bernoulli("y", dim=1, pf=cpt, parents=[x])

    assert model._parents["y"] == ["x"]


def test_cm_categorical():
    """Categorical factory works with CM syntax."""
    with Relay() as model:
        Categorical("x", dim=1, num_categories=3)

    assert "x" in model.get_variables()
