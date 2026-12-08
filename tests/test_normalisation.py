import torch

from rebayes.core.algebras import SumProduct
from rebayes.core.quantities import Aggregation, RelayQuantity
from rebayes.core.strategies import MC, Analytic
from rebayes.families import (
    Categorical,
    ConditionalCategorical,
    ConditionalGaussian,
    Gaussian,
    Relay,
)


def test_normalisation_continuous_mc():
    """Check that a continuous joint integrates to one under MC."""
    torch.manual_seed(0)
    x_dist = Gaussian(dim=1)

    class LinearCPF(torch.nn.Module):
        def forward(self, x):
            # Return [mu, log_sigma] -> [x, 0] for N(x, 1)
            return torch.cat([x, torch.zeros_like(x)], dim=-1)

    y_dist = ConditionalGaussian(dim=1, cpf=LinearCPF())

    model = Relay()
    model.add("x", x_dist)
    model.add("y", y_dist, parents=["x"])

    strategy = MC(num_samples=5000, proposal=model)
    task = Aggregation(
        RelayQuantity(model),
        variables=["x", "y"],
        bimonoid=SumProduct,
        strategy=strategy,
    )

    res_nat = task(space="nat")
    print(f"MC Continuous (nat): {res_nat.item()}")
    torch.testing.assert_close(
        res_nat.squeeze(), torch.tensor(1.0), atol=5e-3, rtol=5e-3
    )

    res_log = task(space="log")
    print(f"MC Continuous (log): {res_log.item()}")
    torch.testing.assert_close(
        res_log.squeeze(), torch.tensor(0.0), atol=5e-3, rtol=5e-3
    )


def test_normalisation_discrete_all():
    """Check that a discrete joint sums to one under Analytic and MC."""
    torch.manual_seed(0)
    # x ~ Cat(1/3, 1/3, 1/3)
    x_dist = Categorical(dim=1, num_categories=3)

    # y ~ Cat(C(x))
    cpt = torch.tensor(
        [
            [0.8, 0.1, 0.1],  # x=0
            [0.1, 0.8, 0.1],  # x=1
            [0.1, 0.1, 0.8],  # x=2
        ]
    )
    y_dist = ConditionalCategorical(dim=1, num_categories=3, cpf=cpt)

    model = Relay()
    model.add("x", x_dist)
    model.add("y", y_dist, parents=["x"])

    strategies = [Analytic(), MC(num_samples=5000, proposal=model)]

    for strategy in strategies:
        task = Aggregation(
            RelayQuantity(model),
            variables=["x", "y"],
            bimonoid=SumProduct,
            strategy=strategy,
        )

        res_nat = task(space="nat")
        print(
            f"Strategy {strategy.__class__.__name__} Discrete (nat): {res_nat.item()}"
        )

        atol = 1e-6 if isinstance(strategy, Analytic) else 5e-3
        torch.testing.assert_close(
            res_nat.squeeze(), torch.tensor(1.0), atol=atol, rtol=atol
        )

        res_log = task(space="log")
        print(
            f"Strategy {strategy.__class__.__name__} Discrete (log): {res_log.item()}"
        )

        torch.testing.assert_close(
            res_log.squeeze(), torch.tensor(0.0), atol=atol, rtol=atol
        )


def test_normalisation_two_step():
    """Check normalisation when aggregating variables one at a time."""
    torch.manual_seed(0)
    x_dist = Categorical(dim=1, num_categories=3)
    cpt = torch.tensor(
        [
            [0.8, 0.1, 0.1],  # x=0
            [0.1, 0.8, 0.1],  # x=1
            [0.1, 0.1, 0.8],  # x=2
        ]
    )
    y_dist = ConditionalCategorical(dim=1, num_categories=3, cpf=cpt)

    y_prop = Relay()
    y_prop.add("y", Categorical(dim=1, num_categories=3))

    model = Relay()
    model.add("x", x_dist)
    model.add("y", y_dist, parents=["x"])

    # CASE 1: Two-step Analytic
    q_y = Aggregation(
        RelayQuantity(model), variables=["x"], bimonoid=SumProduct, strategy=Analytic()
    )
    task = Aggregation(q_y, variables=["y"], bimonoid=SumProduct, strategy=Analytic())

    res = task(space="nat")
    print(f"Two-step Analytic Discrete (nat): {res.item()}")
    torch.testing.assert_close(res.squeeze(), torch.tensor(1.0))

    # The outer step needs a proposal over y alone, so its log_q is the marginal.
    q_y_mc = Aggregation(
        RelayQuantity(model),
        variables=["x"],
        bimonoid=SumProduct,
        strategy=MC(num_samples=100, proposal=model),
    )
    task_mc = Aggregation(
        q_y_mc,
        variables=["y"],
        bimonoid=SumProduct,
        strategy=MC(num_samples=100, proposal=y_prop),
    )

    res_mc = task_mc(space="nat")
    print(f"Two-step MC Discrete (nat): {res_mc.item()}")
    torch.testing.assert_close(
        res_mc.squeeze(), torch.tensor(1.0), atol=0.15, rtol=0.15
    )

    # CASE 2: Mixed MC -> Analytic
    # q_y(y) = \int P(x, y) dx using MC
    q_y_mc = RelayQuantity(model)
    q_y_mc = Aggregation(
        q_y_mc,
        variables=["x"],
        bimonoid=SumProduct,
        strategy=MC(num_samples=3000, proposal=model),
    )
    # Z = \sum_y q_y(y) using Analytic
    task_mixed = Aggregation(
        q_y_mc, variables=["y"], bimonoid=SumProduct, strategy=Analytic()
    )

    res_mixed = task_mixed(space="nat")
    print(f"Two-step Mixed (MC->Analytic) Discrete (nat): {res_mixed.item()}")
    torch.testing.assert_close(
        res_mixed.squeeze(), torch.tensor(1.0), atol=5e-2, rtol=5e-2
    )

    # CASE 3: Two-step MC
    task_mc = Aggregation(
        q_y_mc,
        variables=["y"],
        bimonoid=SumProduct,
        strategy=MC(num_samples=3000, proposal=y_prop),
    )

    res_2mc = task_mc(space="nat")
    print(f"Two-step MC Discrete (nat): {res_2mc.item()}")
    torch.testing.assert_close(
        res_2mc.squeeze(), torch.tensor(1.0), atol=5e-2, rtol=5e-2
    )


if __name__ == "__main__":
    test_normalisation_continuous_mc()
    test_normalisation_discrete_all()
    test_normalisation_two_step()
