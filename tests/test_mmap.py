import torch
import torch.nn as nn

from rebayes.core.algebras import MaxProduct, SumProduct
from rebayes.core.quantities import Aggregation, RelayQuantity
from rebayes.core.strategies import MC, Analytic
from rebayes.families import Bernoulli, ConditionalBernoulli, Relay


def test_compositional_mmap():
    torch.manual_seed(0)

    model = Relay()
    model.add("x", Bernoulli(dim=3))
    model.add("y", ConditionalBernoulli(dim=3, cpf=nn.Linear(3, 3), parents=["x"]))

    proposal = Relay()
    proposal.add("x", Bernoulli(dim=3))
    proposal.add("y", ConditionalBernoulli(dim=3, cpf=nn.Linear(3, 3), parents=["x"]))

    mc = MC(num_samples=100, proposal=proposal)
    analytic = Analytic()

    task = RelayQuantity(model)
    task = Aggregation(task, variables=["x"], bimonoid=SumProduct, strategy=mc)
    task = Aggregation(task, variables=["y"], bimonoid=MaxProduct, strategy=analytic)

    torch.manual_seed(0)
    result_log = task(space="log")

    torch.manual_seed(0)
    result_nat = task(space="nat")

    print("Task result (log):", result_log)
    print("Task result (nat):", result_nat)

    torch.testing.assert_close(torch.exp(result_log), result_nat, atol=1e-4, rtol=1e-4)

    assert isinstance(result_log, torch.Tensor)
    assert result_log.shape == torch.Size([1])


if __name__ == "__main__":
    test_compositional_mmap()
