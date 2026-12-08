import pytest
import torch

from rebayes.families import Gaussian, Relay
from rebayes.families.base import Condition
from rebayes.families.gaussian import ConditionalGaussian


def _identity_cpf(dim):
    def cpf(cond):
        # cond can be a single tensor or a list/dict; normalize to a tensor
        if isinstance(cond, dict):
            cond = next(iter(cond.values()))
        if isinstance(cond, list):
            cond = cond[0]
        params = torch.zeros((*cond.shape[:-1], 2 * dim), device=cond.device)
        params[..., :dim] = cond[..., :dim]
        return params

    return cpf


def _build_chain():
    """x (root) -> y -> z, all 2-dim Gaussian."""
    model = Relay()
    model.add("x", Gaussian(dim=2))
    model.add("y", ConditionalGaussian(dim=2, cpf=_identity_cpf(2)), parents=["x"])
    model.add("z", ConditionalGaussian(dim=2, cpf=_identity_cpf(2)), parents=["y"])
    return model


def test_factor_single_root_returns_isolated_variable():
    model = _build_chain()
    sub = model.factor("x")
    assert sub.get_variables() == ["x"]
    assert sub._nodes["x"] is model._nodes["x"]
    samples = sub.sample(4)
    assert samples.shape == (4, 2)


def test_factor_child_adds_direct_parent_as_condition():
    model = _build_chain()
    sub = model.factor("y")
    assert set(sub.get_variables()) == {"x", "y"}
    assert isinstance(sub._nodes["x"], Condition)
    assert sub._nodes["x"].dim == model._nodes["x"].dim
    # the conditional family is the original (shared module)
    assert sub._nodes["y"] is model._nodes["y"]
    assert sub._parents["y"] == ["x"]


def test_factor_middle_of_chain_only_direct_parent():
    """factor('y') in x -> y -> z must NOT include z, and must NOT condition
    transitively on any non-direct ancestor."""
    model = _build_chain()
    sub = model.factor("y")
    assert "z" not in sub.get_variables()
    # x is a Condition (direct parent), nothing else
    assert set(sub.get_variables()) == {"x", "y"}


def test_factor_multiple_variables_includes_all_as_full():
    model = _build_chain()
    sub = model.factor("x", "y")
    assert set(sub.get_variables()) == {"x", "y"}
    # x kept as the original Gaussian (not Condition), since it's selected
    assert sub._nodes["x"] is model._nodes["x"]
    assert sub._nodes["y"] is model._nodes["y"]


def test_factor_accepts_iterable():
    model = _build_chain()
    a = model.factor("x", "y")
    b = model.factor(["x", "y"])
    assert a.get_variables() == b.get_variables()


def test_factor_topological_order_preserved():
    model = _build_chain()
    sub = model.factor("z")
    # parent must precede child
    assert sub.sorted_names.index("y") < sub.sorted_names.index("z")


def test_factor_unknown_variable_raises():
    model = _build_chain()
    with pytest.raises(KeyError):
        model.factor("does_not_exist")


def test_factor_empty_raises():
    model = _build_chain()
    with pytest.raises(ValueError):
        model.factor()


def test_factor_parameter_sharing():
    """Optimising a parameter on the sub-relay updates the parent."""
    model = _build_chain()
    sub = model.factor("x")

    parent_param = next(iter(model._nodes["x"].parameters()))
    sub_param = next(iter(sub._nodes["x"].parameters()))
    # same Tensor object — aliased, not copied
    assert parent_param.data_ptr() == sub_param.data_ptr()

    optim = torch.optim.SGD(sub.parameters(), lr=1.0)
    before = parent_param.detach().clone()
    samples = sub.sample(8)
    loss = -sub.log_likelihood(samples).mean()
    optim.zero_grad()
    loss.backward()
    optim.step()
    assert not torch.allclose(parent_param, before)


def test_factor_log_likelihood_matches_original_factor():
    """The sub-relay for a child y conditioned on x should give the same
    log_likelihood as evaluating y's family directly on samples."""
    model = _build_chain()
    sub = model.factor("y")
    # Sample from the original joint, evaluate sub on the (x, y) slice
    joint_samples = model.sample(16, as_dict=True)
    sub_input = {"x": joint_samples["x"], "y": joint_samples["y"]}
    ll_sub = sub.log_likelihood(sub_input)
    ll_y = model._nodes["y"].log_likelihood(joint_samples["y"], [joint_samples["x"]])
    # Condition contributes 0, so sub's ll equals y's conditional ll exactly.
    assert torch.allclose(ll_sub, ll_y)


def test_factor_usable_in_relay_quantity():
    from rebayes.core.quantities.atomic import RelayQuantity

    model = _build_chain()
    likelihood = model.factor("y")
    quantity = RelayQuantity(likelihood)
    # `x` is an open Condition, so pin it to get a draw in likelihood's layout
    samples = likelihood.pin({"x": torch.zeros(2)}).sample(8)
    out = quantity(given_variables=samples)
    assert out.shape == (8,)
