import pytest
import torch

from rebayes.families import Gaussian, Relay
from rebayes.families.gaussian import ConditionalGaussian


def test_relay():
    print("Testing Relay API...")

    model = Relay()
    model.add("mu", Gaussian(dim=2))
    model.add("sigma", Gaussian(dim=2))

    def simple_cpf(cond):
        mu = cond
        # Flattened [mean_1, mean_2, log_sigma_1, log_sigma_2].
        params = torch.zeros((*mu.shape[:-1], 4))
        params[..., :2] = mu
        return params

    model.add("z", ConditionalGaussian(dim=2, cpf=simple_cpf), parents=["mu"])

    print("Model built successfully.")

    model._compile()
    print(f"Sorted names: {model.sorted_names}")

    print(f"Compiled model: {model._compiled_model}")

    num_samples = 5
    samples = model.sample(num_samples)
    print(f"Samples shape: {samples.shape}")
    assert samples.shape == (num_samples, 2 + 2 + 2)

    sample_dict = model.sample(num_samples, as_dict=True)
    assert isinstance(sample_dict, dict)
    assert set(sample_dict.keys()) == set(model.sorted_names)
    for name in model.sorted_names:
        assert sample_dict[name].shape[0] == num_samples
        assert sample_dict[name].shape[-1] == model._nodes[name].dim

    tikz_code = model.to_tikz()
    print("TikZ code generated:")
    print(tikz_code)
    assert "\\begin{tikzpicture}" in tikz_code
    assert "\\node[node] (mu)" in tikz_code
    assert "\\node[node] (sigma)" in tikz_code
    assert "\\node[node] (z)" in tikz_code
    assert "\\draw[arrow] (mu) -- (z);" in tikz_code
    assert "-- (sigma)" not in tikz_code
    assert "(sigma) --" not in tikz_code

    mermaid_code = model.to_mermaid()
    assert "graph TD" in mermaid_code
    assert "mu --> z" in mermaid_code
    assert "sigma" in mermaid_code

    dot_code = model.to_dot()
    assert "digraph Relay" in dot_code
    assert '"mu" -> "z";' in dot_code
    assert '"sigma";' in dot_code

    figure = model.plot(show=False)
    assert figure.get_axes()
    assert figure.get_size_inches().min() > 0

    print("Relay PASSED")


def _sum_cpf(cond):
    """Return Gaussian parameters (mean, log-sigma) driven by the parents."""
    params = torch.zeros((*cond.shape[:-1], 2))
    params[..., :1] = cond
    return params


def test_roots_are_hoisted_into_the_first_block():
    """A root declared after a conditional must not land in a later block.

    A node in a non-initial block draws a single sample and recovers the
    ambient sample dimension from its ``condition``. A root has no condition,
    so it would draw one sample and fail to concatenate against its
    conditioned siblings.
    """
    model = Relay()
    model.add("a", Gaussian(dim=1))
    model.add("b", ConditionalGaussian(dim=1, cpf=_sum_cpf), parents=["a"])
    model.add("c", Gaussian(dim=1))

    assert model._blocks[0] == ["a", "c"]
    assert model._blocks[1] == ["b"]

    samples = model.sample(7)
    assert samples.shape == (7, 3)


def test_declaration_order_does_not_change_the_compiled_layout():
    """The same graph compiles identically however its nodes are declared."""
    late = Relay()
    late.add("a", Gaussian(dim=1))
    late.add("b", ConditionalGaussian(dim=1, cpf=_sum_cpf), parents=["a"])
    late.add("c", Gaussian(dim=1))

    early = Relay()
    early.add("a", Gaussian(dim=1))
    early.add("c", Gaussian(dim=1))
    early.add("b", ConditionalGaussian(dim=1, cpf=_sum_cpf), parents=["a"])

    assert late._blocks == early._blocks
    assert late.sorted_names == early.sorted_names


def test_sorted_names_matches_the_flat_tensor_layout():
    """``dict_to_tensor`` walks ``sorted_names``; ``tensor_to_dict`` walks blocks."""
    model = Relay()
    model.add("a", Gaussian(dim=2))
    model.add("b", ConditionalGaussian(dim=1, cpf=_sum_cpf), parents=["a"])
    model.add("c", Gaussian(dim=3))

    assert model.sorted_names == [n for block in model._blocks for n in block]

    values = {}
    for i, name in enumerate(model.sorted_names):
        values[name] = torch.full((1, model._nodes[name].dim), float(i))

    restored = model.tensor_to_dict(model.dict_to_tensor(values))
    for name in model.sorted_names:
        assert torch.equal(restored[name], values[name])


def test_flattened_blocks_stay_topologically_ordered():
    """Hoisting roots must not place a node before one of its parents."""
    model = Relay()
    model.add("a", Gaussian(dim=1))
    model.add("b", ConditionalGaussian(dim=1, cpf=_sum_cpf), parents=["a"])
    model.add("c", Gaussian(dim=1))
    model.add("d", ConditionalGaussian(dim=1, cpf=_sum_cpf), parents=["b"])

    seen = set()
    for name in model.sorted_names:
        for parent in model._parents[name]:
            assert parent in seen, f"{name} precedes its parent {parent}"
        seen.add(name)


if __name__ == "__main__":
    test_relay()


def test_generate_refuses_conditional_nodes():
    model = Relay()
    model.add("a", Gaussian(dim=1))
    model.add("b", ConditionalGaussian(dim=1, cpf=_sum_cpf), parents=["a"])

    with pytest.raises(NotImplementedError, match="'b'.*Relay.sample"):
        model.generate(3)


def test_generate_without_conditional_nodes():
    model = Relay()
    model.add("a", Gaussian(dim=1))
    model.add("c", Gaussian(dim=2))

    samples = model.generate(5)
    assert samples.shape == (5, 3)
