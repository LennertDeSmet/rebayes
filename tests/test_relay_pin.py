"""`Relay.pin` fills the open slots `factor` leaves, and refuses anything else.

A `Condition` placeholder is a variable the relay does not model, so pinning it
cannot move a normaliser. Everything else is either evidence or a mistake.
"""

from __future__ import annotations

import math

import pytest
import torch

from rebayes.families import Bernoulli, Condition, Delta, Relay

P_B_GIVEN_A = 0.9


def chain() -> Relay:
    model = Relay()
    model.add("a", Bernoulli(dim=1, pf=torch.tensor([0.5])))
    model.add(
        "b", Bernoulli(dim=1, pf=torch.tensor([[0.1], [P_B_GIVEN_A]]), parents=["a"])
    )
    return model


def open_slot() -> Relay:
    return chain().factor("b")


PIN = torch.tensor([1.0])


def test_pinning_an_open_slot_makes_it_a_delta():
    pinned = open_slot().pin({"a": PIN})

    assert isinstance(pinned._nodes["a"], Delta)
    assert isinstance(open_slot()._nodes["a"], Condition)
    assert pinned.get_variables() == ["a", "b"]


def test_a_pinned_relay_samples_the_pin_and_scores_the_conditional():
    pinned = open_slot().pin({"a": PIN})

    drawn = pinned.sample(8, as_dict=True)
    assert torch.equal(drawn["a"], PIN.expand(8, 1))

    log_p = pinned.log_likelihood({"b": torch.ones(4, 1), "a": PIN.expand(4, 1)})
    assert float(log_p.reshape(-1)[0]) == pytest.approx(math.log(P_B_GIVEN_A), abs=1e-6)


def test_an_unpinned_slot_stays_open():
    model = Relay()
    model.add("a", Condition(dim=1))
    model.add("c", Condition(dim=1))
    model.add("b", Bernoulli(dim=1, pf=torch.ones(4, 1) * 0.5, parents=["a", "c"]))

    pinned = model.pin({"a": PIN})

    assert isinstance(pinned._nodes["c"], Condition)


def test_pinning_a_modelled_variable_raises():
    with pytest.raises(ValueError, match="modelled by this relay, not an open slot"):
        open_slot().pin({"b": torch.ones(1)})


def test_pinning_an_unknown_variable_raises():
    with pytest.raises(KeyError, match="'z' not in relay"):
        open_slot().pin({"z": PIN})


def test_pinning_at_the_wrong_width_raises():
    with pytest.raises(ValueError, match="is 1 wide but the value given has 3"):
        open_slot().pin({"a": torch.zeros(3)})


def test_pinning_nothing_raises():
    with pytest.raises(ValueError, match="requires at least one value"):
        open_slot().pin({})


def test_sampling_an_open_slot_raises_and_names_it():
    with pytest.raises(ValueError, match=r"cannot sample: \['a'\] are open Conditions"):
        open_slot().sample(4)


def test_a_bare_condition_cannot_be_sampled():
    with pytest.raises(ValueError, match="carries no distribution to draw from"):
        Condition(dim=1).sample(4)
