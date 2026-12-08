import pytest
import torch
import torch.nn as nn

from rebayes.families.base import PF
from rebayes.families.bernoulli import (
    Bernoulli,
    ConditionalBernoulli,
    DataBernoulli,
)
from rebayes.families.beta import (
    Beta,
    ConditionalBeta,
    DataBeta,
)
from rebayes.families.categorical import (
    Categorical,
    ConditionalCategorical,
    DataCategorical,
)
from rebayes.families.gaussian import (
    ConditionalGaussian,
    DataGaussian,
    Gaussian,
)
from rebayes.families.higher_order.parallel_family import Parallel
from rebayes.families.higher_order.recursive_family import AutoRegressive


@pytest.fixture
def device():
    return torch.device("cpu")


def _get_dummy_mlp(input_dim, output_dim, output_activation=None):
    layers = [nn.Linear(input_dim, output_dim)]
    if output_activation:
        layers.append(output_activation)
    return nn.Sequential(*layers)


class _ListConcatMLP(PF):
    """Concatenate 'data' with one parent tensor and pass it through an MLP."""

    def __init__(self, data_dim: int, cond_dim: int, out_dim: int):
        super().__init__()
        self.mlp = nn.Linear(data_dim + cond_dim, out_dim)

    def forward(self, inputs):
        data = inputs["data"]
        cond_tensors = [v for k, v in inputs.items() if k != "data"]
        condition = cond_tensors[0] if cond_tensors else torch.zeros_like(data)
        x = torch.cat([data, condition], dim=-1)
        return self.mlp(x)


@pytest.mark.parametrize(
    "family_cls, kwargs, has_x, has_cond, has_data",
    [
        (Bernoulli, {"dim": 2}, False, False, False),
        (Categorical, {"dim": 2, "num_categories": 3}, False, False, False),
        (Gaussian, {"dim": 2}, False, False, False),
        (
            DataGaussian,
            {"dim": 2, "pf": _get_dummy_mlp(2, 4)},  # dim * 2 for mu, log_sigma
            False,
            False,
            True,
        ),
        (
            ConditionalBernoulli,
            {"dim": 1, "cpf": torch.tensor([0.2, 0.8])},
            False,
            True,
            False,
        ),
        (
            ConditionalCategorical,
            {
                "dim": 1,
                "num_categories": 3,
                "cpf": torch.tensor([[0.1, 0.9, 0.0], [0.0, 0.0, 1.0]]),
            },
            False,
            True,
            False,
        ),
        (
            ConditionalBernoulli,
            {"dim": 1, "cpf": _get_dummy_mlp(2, 1)},
            False,
            True,
            False,
        ),
        (
            ConditionalCategorical,
            {"dim": 1, "num_categories": 3, "cpf": _get_dummy_mlp(2, 3)},
            False,
            True,
            False,
        ),
        (
            ConditionalGaussian,
            {"dim": 1, "cpf": _get_dummy_mlp(2, 2)},
            False,
            True,
            False,
        ),
        (
            DataBernoulli,
            {"dim": 1, "pf": _get_dummy_mlp(2, 1, nn.LogSigmoid())},
            False,
            False,
            True,
        ),
        (
            DataCategorical,
            {"dim": 1, "num_categories": 3, "pf": _get_dummy_mlp(2, 3)},
            False,
            False,
            True,
        ),
        (Beta, {"dim": 1}, False, False, False),
        (
            DataBeta,
            {"dim": 1, "pf": _get_dummy_mlp(2, 2, nn.Softplus())},
            False,
            False,
            True,
        ),
        (
            ConditionalBeta,
            {"dim": 1, "cpf": _get_dummy_mlp(2, 2)},  # 2 for alpha, beta
            False,
            True,
            False,
        ),
        (
            Gaussian,
            {
                "dim": 1,
                "pf": _ListConcatMLP(data_dim=2, cond_dim=2, out_dim=2),
                "parents": ["x"],
            },
            False,
            True,
            True,
        ),
    ],
)
def test_family_initialization_and_device_move(
    family_cls, kwargs, has_x, has_cond, has_data
):
    dist = family_cls(**kwargs)
    assert dist.device.type == "cpu"

    # Without a GPU, only check that .to() returns self.
    if list(dist.parameters()) or list(dist.buffers()):
        res = dist.to(torch.device("cpu"))
        assert res == dist

    num_samples = 5

    if has_cond:
        pf_obj = kwargs.get("pf", kwargs.get("cpf", None))
        is_cpt = isinstance(pf_obj, torch.Tensor)

        if is_cpt:
            cpf = pf_obj
            if "num_categories" in kwargs:
                # Categorical: last dim is categories, not a parent
                num_parents = cpf.ndim - 1
            else:
                # Bernoulli: scalar prob per parent config
                num_parents = cpf.ndim

            if "parent_indices" not in kwargs:
                kwargs["parent_indices"] = list(range(num_parents))

            condition = [torch.tensor([0]) for _ in range(num_parents)]
        else:
            # The dummy MLPs take a 2-dim input.
            condition = [torch.randn(1, 2)]

    else:
        condition = None

    if has_data:
        data = torch.randn(1, 2)
    else:
        data = None

    if has_cond and has_data:
        samples = dist.sample(num_samples, condition, data=data)
        ll = dist.log_likelihood(samples, condition, data=data)
    elif has_data:
        samples = dist.sample(num_samples, data)
        ll = dist.log_likelihood(samples, data)
    elif has_cond:
        samples = dist.sample(num_samples=num_samples, condition=condition)
        ll = dist.log_likelihood(samples, condition)
    else:
        samples = dist.sample(num_samples)
        ll = dist.log_likelihood(samples)

    assert samples is not None
    if ll is not None:
        assert isinstance(ll, torch.Tensor)


def test_autoregressive_device_chaining():
    f1 = Gaussian(dim=1)
    f2 = Bernoulli(dim=1)

    joint = AutoRegressive(families=(f1, f2))
    check = joint.to(torch.device("cpu"))
    assert check == joint


def test_parallel_device_chaining():
    f1 = Gaussian(dim=1)
    f2 = Bernoulli(dim=1)

    par = Parallel(families=[f1, f2])
    check = par.to(torch.device("cpu"))
    assert check == par
