import torch.nn as nn

from rebayes.core.algebras import MaxProduct, SumProduct
from rebayes.core.quantities import Aggregation, RelayQuantity
from rebayes.core.strategies import MC, Analytic
from rebayes.families import Bernoulli, Relay

# Define your true model p(X, Y) using the context-manager API
with Relay() as model:
    x = Bernoulli("x", dim=3)
    y = Bernoulli("y", dim=3, pf=nn.Linear(3, 3), parents=[x])

# Define your proposal model q(X, Y)
with Relay() as proposal:
    x = Bernoulli("x", dim=3)
    y = Bernoulli("y", dim=3, pf=nn.Linear(3, 3), parents=[x])

# Define strategies and the MMAP task — identical to the imperative version
mc = MC(num_samples=100, proposal=proposal)
analytic = Analytic()

task = RelayQuantity(model)
task = Aggregation(task, variables=["x"], bimonoid=SumProduct, strategy=mc)
task = Aggregation(task, variables=["y"], bimonoid=MaxProduct, strategy=analytic)

print("Task result (log space): ", task())
print("Task result (natural space): ", task(space="nat"))
