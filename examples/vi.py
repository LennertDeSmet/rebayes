import torch

from rebayes.core.quantities import (
    KL,
    Evaluation,
    Expectation,
)
from rebayes.core.strategies import MC, Analytic
from rebayes.families import PF, Condition, Gaussian, Relay

# Define the variational approximation q(X)
vi_model = Relay()
vi_model.add("x", Gaussian(dim=3))


# Define the prior distribution p(X)
prior_g = Gaussian(dim=3)
prior = Relay()
prior.add("x", prior_g)


# Define the (neural) likelihood p(O | X)
## first the neural net that models the conditional
class Observation(PF):
    def __init__(self):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(3, 32),
            torch.nn.ReLU(),
            torch.nn.Linear(32, 2),
        )

    def forward(self, inputs: dict):
        x = inputs["x"]
        return self.net(x)


## followed by p(O | X) where O is conditionally Gaussian
likelihood = Gaussian(dim=1, pf=Observation(), parents=["x"])

ll = Relay()
ll.add("x", Condition(dim=3))
ll.add("o", likelihood)

# Set your inference strategies
mc = MC(num_samples=100, proposal=vi_model)
analytic = Analytic()

# Define your loss
## KL between q(X) and p(X) computed analytically
kld = KL(vi_model, prior, analytic)

## E_q[log p(O = 0.5 | X)] approximated with sampling
## Note the observation is a function from batch: Tensor -> observation: Tensor
## to allow for observations from incoming data (batch)
expected_ll = ll.quantity("log")
expected_ll = Evaluation(
    expected_ll, variables=["o"], value=lambda batch: torch.tensor([0.5])
)
expected_ll = Expectation(vi_model, expected_ll, mc)

nelbo = kld - expected_ll

print("test computation (kld): ", kld(space="nat"))
print("test computation (expected_ll): ", expected_ll(space="nat"))
print("Test computation (NELBO): ", nelbo(space="nat"))
