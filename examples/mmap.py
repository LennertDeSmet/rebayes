import torch.nn as nn

from rebayes.core.algebras import MaxProduct, SumProduct
from rebayes.core.quantities import Aggregation, RelayQuantity
from rebayes.core.strategies import MC, Analytic
from rebayes.families import Bernoulli, Relay

# Define your true model p(X, Y)
model = Relay()
model.add("x", Bernoulli(dim=3))
model.add("y", Bernoulli(dim=3, pf=nn.Linear(3, 3), parents=["x"]))

# Define your proposal model q(X, Y)
proposal = Relay()
proposal.add("x", Bernoulli(dim=3))
proposal.add("y", Bernoulli(dim=3, pf=nn.Linear(3, 3), parents=["x"]))

# Define your strategies
mc = MC(num_samples=100, proposal=proposal)
analytic = Analytic()

# Define the marginal maximum a posteriori (MMAP) task in a functional way
task = RelayQuantity(model)  # functor from Markov to CCC
task = Aggregation(task, variables=["x"], bimonoid=SumProduct, strategy=mc)
task = Aggregation(task, variables=["y"], bimonoid=MaxProduct, strategy=analytic)

## Test computation of max_y sum_x log p(x, y) or max_y sum_x p(x, y)
print("Task result (log space): ", task())
print("Task result (natural space): ", task(space="nat"))

# OR define MMAP in a more Pythonic way, and keep the arg of the max: the
# answer to an MMAP query is the y, which MaxProduct alone throws away.
task = model.quantity()  # functor from Markov to CCC
task = task.aggregate(["x"], bimonoid=SumProduct, strategy=mc)
task = task.top_k(["y"], strategy=analytic, k=3, bimonoid=MaxProduct)

## Test computation of argmax_y sum_x p(x, y), with the three best y
span = task()
print("Top-3 y: ", span.witness["y"].squeeze(1).tolist())
print("their max_x sum p(x, y) (log space): ", span.weight.squeeze(1).tolist())
