from torch import Tensor

from examples.visudo.evaluate import get_accuracy_metric
from examples.visudo.pf import Constraints, IndependentCellsNet, Solved
from rebayes.core.algebras import MaxProduct, SumProduct
from rebayes.core.quantities import (
    KL,
    Aggregation,
    Evaluation,
    Expectation,
    RelayQuantity,
    TopK,
)
from rebayes.core.strategies import MC, Analytic
from rebayes.families import (
    Bernoulli,
    Categorical,
    Condition,
    Relay,
)


def build_setup(grid_size: int) -> dict:
    cell_q = Categorical(
        dim=grid_size**2,
        num_categories=grid_size,
        pf=IndependentCellsNet(grid_size),
        parametrisation="log_prob",
    )
    prior = Categorical(dim=grid_size**2, num_categories=grid_size, trainable=False)

    q = Relay()
    q.add("cells", cell_q)
    q.add(
        "constraints",
        Bernoulli(
            dim=4 * grid_size**2,
            pf=Constraints(grid_size),
            parametrisation="prob",
            parents=["cells"],
        ),
    )

    likelihood = Relay()
    likelihood.add("cells", Condition(dim=grid_size**2))
    likelihood.add(
        "constraints",
        Bernoulli(
            dim=4 * grid_size**2,
            pf=Constraints(grid_size),
            parametrisation="prob",
            parents=["cells"],
        ),
    )
    likelihood.add(
        "solved",
        Bernoulli(
            dim=1,
            pf=Solved(grid_size),
            parametrisation="log_prob",
            parents=["constraints"],
        ),
    )

    mc = MC(1000, q)
    analytic = Analytic()

    kld = KL(cell_q, prior, analytic)

    ll = likelihood.quantity("log")
    ll = Evaluation(ll, variables=["solved"], value=_obs_valid)
    ll = Expectation(q, ll, mc)

    nelbo = kld - ll

    joint_q = Relay()
    joint_q.add("cells", cell_q)
    joint_q.add(
        "constraints",
        Bernoulli(
            dim=4 * grid_size**2,
            pf=Constraints(grid_size),
            parametrisation="prob",
            parents=["cells"],
        ),
    )
    joint_q.add(
        "solved",
        Bernoulli(
            dim=1,
            pf=Solved(grid_size),
            parametrisation="log_prob",
            parents=["constraints"],
        ),
    )

    accuracy = RelayQuantity(joint_q)
    accuracy = Aggregation(
        accuracy, variables=["cells", "constraints"], bimonoid=SumProduct, strategy=mc
    )
    accuracy = TopK(accuracy, ["solved"], analytic, bimonoid=MaxProduct)
    accuracy = get_accuracy_metric(accuracy)

    return {"nelbo": nelbo, "accuracy": accuracy}


def _obs_valid(batch: list[Tensor]) -> Tensor:
    return batch[1].unsqueeze(-1)
