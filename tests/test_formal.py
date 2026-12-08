"""Tests for the formal systems: their exports, symbols, connectives and quantifiers."""

from __future__ import annotations

import math
import re
from functools import reduce
from pathlib import Path

import pytest
import torch

import rebayes.formal as formal
from rebayes.families import Bernoulli, Constraint, Relay
from rebayes.formal import Booleans, Fuzzy, FuzzyGodel, relaxation_scope

EPS = 0.1
LOG_EPS = math.log(EPS)


def _bounded_sum(a, b):
    return torch.clamp(a + b, max=1)


def _negate(a):
    return 1 - a


# name -> (meet, join, negate) closed forms in natural space
SEMANTICS = {
    "Booleans": (torch.mul, _bounded_sum, _negate),
    "Fuzzy": (torch.mul, lambda a, b: a + b - a * b, _negate),
    "FuzzyLukasiewicz": (
        lambda a, b: torch.clamp(a + b - 1, min=0),
        _bounded_sum,
        _negate,
    ),
    "FuzzyGodel": (torch.minimum, torch.maximum, _negate),
}

SYSTEMS = list(SEMANTICS)


def _operands(name):
    if name == "Booleans":
        a = torch.tensor([[1, 0, 1], [1, 1, 0]])
        b = torch.tensor([[1, 1, 0], [0, 1, 0]])
        return a, b
    a = torch.tensor([[0.2, 0.9, 0.5], [1.0, 0.3, 0.6]])
    b = torch.tensor([[0.7, 0.4, 0.5], [0.0, 0.8, 0.9]])
    return a, b


def test_formal_system_importable():
    from rebayes.formal import FormalSystem

    assert FormalSystem is not None


def test_systems_are_formal_system_instances_and_exported():
    from rebayes.formal import FOLTensor, FormalSystem, SymbolTensor

    exported = {
        "FormalSystem",
        "SymbolTensor",
        "FOLTensor",
        "relaxation_scope",
        "Relaxation",
        "Static",
        "Anneal",
        "Jitter",
        *SYSTEMS,
    }
    assert exported <= set(formal.__all__)
    for name in SYSTEMS:
        assert isinstance(getattr(formal, name), FormalSystem)
    assert issubclass(FOLTensor, SymbolTensor)


def test_symbol_unrelaxed_validates_and_embeds_bools():
    from rebayes.core.algebras import DomainError

    out = Booleans.symbol(torch.tensor([True, False]))
    assert out.tensor.dtype == torch.float32
    assert torch.equal(out.tensor, torch.tensor([1.0, 0.0]))
    assert out.relaxation is None
    assert Booleans.symbol(out) is out
    with pytest.raises(DomainError):
        Booleans.symbol(torch.tensor([0.5]))


def test_symbol_in_relaxation_scope_goes_to_log_space_and_floors():
    with relaxation_scope(EPS):
        out = Booleans.symbol(torch.tensor([1.0, 0.0, 0.5]))
        logged = Booleans.symbol(torch.tensor([0.0, -2.0]), space="log")
        fuzzy = Fuzzy.symbol(torch.tensor([0.0, 1.0]))
    expected = torch.tensor([0.0, LOG_EPS, math.log(0.5)])
    assert torch.allclose(out.tensor, expected)
    assert out.relaxation == EPS
    assert torch.equal(logged.tensor, torch.tensor([0.0, -2.0]))
    assert logged.relaxation == EPS
    assert torch.equal(fuzzy.tensor, torch.tensor([0.0, 1.0]))
    assert fuzzy.relaxation is None


@pytest.mark.parametrize("name", SYSTEMS)
def test_connectives_and_quantifiers_match_their_semantics(name):
    from rebayes.formal import FOLTensor

    system = getattr(formal, name)
    meet, join, negate = SEMANTICS[name]
    a, b = _operands(name)
    x = system.symbol(a, name="r c")
    y = system.symbol(b, name="r c")

    assert torch.allclose((x & y).tensor, meet(a, b))
    assert torch.allclose((x | y).tensor, join(a, b))
    assert torch.allclose((~x).tensor, negate(a))
    assert torch.allclose((x >> y).tensor, join(negate(a), b))
    assert (x & y).tensor.dtype == a.dtype

    conjunction = FOLTensor.conjunction([x, y, x])
    disjunction = FOLTensor.disjunction([x, y, x])
    assert torch.allclose(conjunction.tensor, meet(meet(a, b), a))
    assert torch.allclose(disjunction.tensor, join(join(a, b), a))

    rows = x.forall("c")
    witnesses = x.exists("c")
    assert torch.allclose(rows.tensor, reduce(meet, a.unbind(-1)))
    assert torch.allclose(witnesses.tensor, reduce(join, a.unbind(-1)))


def test_quantifiers_reduce_named_axes_whatever_their_position():
    a = torch.tensor([[0.2, 0.9, 0.5], [1.0, 0.3, 0.6]])
    cube = torch.arange(12, dtype=torch.float32).reshape(2, 3, 2) / 11
    x = FuzzyGodel.symbol(a, name="r c")
    y = FuzzyGodel.symbol(cube, name="r c k")

    assert torch.equal(x.forall("r").tensor, a.amin(0))
    assert torch.equal(x.exists("r").tensor, a.amax(0))
    assert torch.equal(y.forall("c").tensor, cube.amin(1))
    assert torch.equal(y.exists("r c").tensor, cube.amax((0, 1)))


def test_relaxed_booleans_connectives_and_quantifiers():
    from rebayes.formal import FOLTensor

    with relaxation_scope(EPS):
        x = Booleans.symbol(torch.tensor([1.0, 0.0, 1.0]), name="c")
        y = Booleans.symbol(torch.tensor([0.0, 0.0, 1.0]), name="c")
    logged_x = torch.tensor([0.0, LOG_EPS, 0.0])
    logged_y = torch.tensor([LOG_EPS, LOG_EPS, 0.0])
    bounded = torch.log(torch.clamp(logged_x.exp() + logged_y.exp(), max=1))

    assert torch.allclose((x & y).tensor, logged_x + logged_y)
    assert torch.allclose((x | y).tensor, bounded)
    negated = torch.tensor([LOG_EPS, math.log(1 - EPS), LOG_EPS])
    assert torch.allclose((~x).tensor, negated)
    assert torch.allclose((x >> y).tensor, torch.tensor([math.log(2 * EPS), 0.0, 0.0]))
    conjunction = FOLTensor.conjunction([x, y, x])
    assert torch.allclose(conjunction.tensor, 2 * logged_x + logged_y)
    assert torch.allclose(x.forall("c").tensor, logged_x.sum())
    assert torch.allclose(x.exists("c").tensor, torch.tensor(0.0))
    for out in (x & y, ~x, conjunction, x.forall("c")):
        assert out.relaxation == EPS


def test_mixing_algebras_or_relaxations_raises():
    from rebayes.formal import FOLTensor

    exact = Booleans.symbol(torch.tensor([1, 0]))
    fuzzy = Fuzzy.symbol(torch.tensor([1.0, 0.0]))
    with relaxation_scope(EPS):
        relaxed = Booleans.symbol(torch.tensor([1.0, 0.0]))
        with relaxation_scope(0.2):
            other = Booleans.symbol(torch.tensor([1.0, 0.0]))

    with pytest.raises(TypeError):
        exact & fuzzy
    with pytest.raises(TypeError):
        exact | fuzzy
    with pytest.raises(TypeError):
        FOLTensor.conjunction([exact, fuzzy])
    with pytest.raises(TypeError):
        Booleans.symbol(fuzzy)
    with pytest.raises(TypeError):
        exact & torch.tensor([0, 1])
    with pytest.raises(ValueError):
        exact & relaxed
    with pytest.raises(ValueError):
        relaxed | other
    with pytest.raises(ValueError):
        FOLTensor.disjunction([relaxed, other])


def _first_on(x):
    return Booleans.symbol(x[..., :1] == 1)


def _second_on(x):
    return Booleans.symbol(x[..., 1:] == 1)


def _either(c1, c2):
    return Booleans.symbol(c1) | Booleans.symbol(c2)


def test_relaxed_constraint_chain_likelihood():
    with Relay() as model:
        Bernoulli("x", dim=2, trainable=False)
        Constraint("c1", _first_on, dim=1, parents=["x"])
        Constraint("c2", _second_on, dim=1, parents=["x"])
        Constraint("solved", _either, dim=1, parents=["c1", "c2"])

    def log_likelihood(relay, value):
        data = {"x": torch.tensor(value), "solved": torch.tensor([1.0])}
        return relay.log_likelihood(data).sum()

    prior = 2 * math.log(0.5)
    relaxed = model.relax(EPS)
    assert torch.isclose(log_likelihood(model, [1.0, 0.0]), torch.tensor(prior))
    assert log_likelihood(model, [0.0, 0.0]) < -1e3
    violated = torch.tensor(prior + math.log(2 * EPS))
    assert torch.isclose(log_likelihood(relaxed, [0.0, 0.0]), violated)


def test_families_call_no_private_system_method():
    families = Path(formal.__file__).parent.parent / "families"
    private = re.compile(r"\b(Booleans|Fuzzy\w*|system)\._\w")
    for path in families.glob("*.py"):
        assert not private.search(path.read_text()), path.name
