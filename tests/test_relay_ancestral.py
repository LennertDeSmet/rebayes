"""`Relay.log_likelihood` scores an ancestrally closed dict, or refuses.

A node absent from the dict is simply not in the product, which for a Bayesian
network is the marginal over what remains. A node *present* without its parents
is a conditional missing its condition, which has no closed form and raises.
"""

from __future__ import annotations

import math

import pytest
import torch

from rebayes.families import Bernoulli, Relay

# a -> b -> c, with P(a=1)=.8, P(b=1|a=1)=.9, P(c=1|b=1)=.7
P_A, P_B_GIVEN_A, P_C_GIVEN_B = 0.8, 0.9, 0.7


def build_chain() -> Relay:
    model = Relay()
    model.add("a", Bernoulli(dim=1, pf=torch.tensor([P_A]), trainable=False))
    model.add(
        "b", Bernoulli(dim=1, pf=torch.tensor([[0.3], [P_B_GIVEN_A]]), parents=["a"])
    )
    model.add(
        "c", Bernoulli(dim=1, pf=torch.tensor([[0.1], [P_C_GIVEN_B]]), parents=["b"])
    )
    return model


def ones(*names: str) -> dict[str, torch.Tensor]:
    return {name: torch.ones(1, 1) for name in names}


def test_the_whole_assignment_is_the_joint():
    log_p = build_chain().log_likelihood(ones("a", "b", "c"))
    expected = math.log(P_A * P_B_GIVEN_A * P_C_GIVEN_B)
    assert log_p.reshape(-1)[0] == pytest.approx(expected, abs=1e-5)


def test_a_closed_subset_is_the_marginal():
    # dropping the descendant `c` leaves exactly the factors of p(a, b)
    log_p = build_chain().log_likelihood(ones("a", "b"))
    assert log_p.reshape(-1)[0] == pytest.approx(math.log(P_A * P_B_GIVEN_A), abs=1e-5)


def test_a_missing_parent_raises():
    with pytest.raises(ValueError, match=r"'b' but not its parent\(s\) \['a'\]"):
        build_chain().log_likelihood(ones("b", "c"))


def test_a_leaf_without_its_parent_raises():
    with pytest.raises(ValueError, match="needs its condition"):
        build_chain().log_likelihood(ones("c"))


def test_named_variables_give_the_conditional_not_the_joint():
    log_p = build_chain().log_likelihood(ones("a", "b", "c"), variables=["c"])
    assert log_p.reshape(-1)[0] == pytest.approx(math.log(P_C_GIVEN_B), abs=1e-5)


def test_naming_a_variable_without_a_value_raises():
    with pytest.raises(ValueError, match="no value for it was given"):
        build_chain().log_likelihood(ones("a", "b"), variables=["c"])
