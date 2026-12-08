import torch
import torch.nn as nn
from torch.distributions import Bernoulli as TorchBernoulli
from torch.distributions import Normal, kl_divergence

from rebayes.core.quantities import KL
from rebayes.core.strategies import Analytic
from rebayes.families import (
    Bernoulli,
    DataBernoulli,
    DataGaussian,
    Gaussian,
    Relay,
)


class SimpleMLP(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.net = nn.Linear(in_dim, out_dim)

    def forward(self, x):
        return self.net(x)


def test_bernoulli_exact():
    """Manual formula check for Bernoulli KL."""
    dim = 2
    p_prob = torch.tensor([0.7, 0.8])
    q_prob = torch.tensor([0.3, 0.2])

    p = Bernoulli(dim, p_prob)
    q = Bernoulli(dim, q_prob)

    kl_obj = KL(p, q, Analytic())
    rebayes_kl = kl_obj(space="nat")

    # KL(p||q) = p * log(p/q) + (1-p) * log((1-p)/(1-q))
    expected_kl = p_prob * (torch.log(p_prob) - torch.log(q_prob)) + (1 - p_prob) * (
        torch.log(1 - p_prob) - torch.log(1 - q_prob)
    )

    # Bernoulli.dist() is Independent, so the KL sums over the last dimension.
    assert torch.allclose(rebayes_kl, expected_kl.sum(dim=-1).mean())


def test_data_bernoulli_vs_torch():
    """Compare DataBernoulli vs Relay(Bernoulli) KL with torch.distributions."""
    dim = 1
    batch_size = 4
    in_dim = 2

    pf = SimpleMLP(in_dim, dim)
    p_family = DataBernoulli(dim, pf)

    q_prob = torch.tensor([0.5])
    q_family = Bernoulli(dim, q_prob)
    q_relay = Relay()
    q_relay.add("b", q_family)

    batch = torch.randn(batch_size, in_dim)

    kl_obj = KL(p_family, q_relay, Analytic())
    rebayes_kl = kl_obj(batch=batch, space="nat")

    p_params = p_family._get_params(batch)
    p_dist = TorchBernoulli(probs=p_params.exp())
    q_dist = TorchBernoulli(probs=q_prob.expand(batch_size, dim))

    torch_kl = kl_divergence(p_dist, q_dist).sum(dim=-1).mean()

    assert torch.allclose(rebayes_kl, torch_kl)


def test_data_gaussian_vs_torch():
    """Compare DataGaussian vs Gaussian KL with torch.distributions."""
    dim = 1
    batch_size = 4
    in_dim = 2

    # DataGaussian pf outputs [mean, log_std]
    pf = SimpleMLP(in_dim, dim * 2)
    p_family = DataGaussian(dim, pf)

    q_family = Gaussian(dim)  # default mean 0, std 1

    batch = torch.randn(batch_size, in_dim)

    kl_obj = KL(p_family, q_family, Analytic())
    rebayes_kl = kl_obj(batch=batch, space="nat")

    p_params = p_family._get_params(batch)
    mu, log_std = p_params.chunk(2, dim=-1)
    p_dist = Normal(mu, torch.exp(log_std))

    q_dist = Normal(torch.zeros(batch_size, dim), torch.ones(batch_size, dim))

    # kl_divergence is per element; sum over dim.
    torch_kl = kl_divergence(p_dist, q_dist).sum(dim=-1).mean()

    assert torch.allclose(rebayes_kl, torch_kl)


def test_relay_vs_relay_log():
    """Verify Relay vs Relay KL in log space (space='log')."""
    dim = 2
    batch_size = 2
    in_dim = 3

    p_relay = Relay()
    pf1 = SimpleMLP(in_dim, dim)
    p_family = DataBernoulli(dim, pf1)
    p_relay.add("node1", p_family)

    q_relay = Relay()
    q_prob = torch.tensor([0.4, 0.6])
    q_relay.add("node1", Bernoulli(dim, q_prob))

    batch = torch.randn(batch_size, in_dim)

    kl_obj = KL(p_relay, q_relay, Analytic())
    rebayes_kl = kl_obj(batch=batch, space="log")

    # The log-space KL is mean(log(kl_per_batch_item + 1e-12)).
    p_params = p_family._get_params(batch)
    p_dist = TorchBernoulli(probs=p_params.exp())
    q_dist = TorchBernoulli(probs=q_prob.expand(batch_size, dim))

    torch_kl_nat_per_batch = kl_divergence(p_dist, q_dist).sum(dim=-1)
    expected_kl_log = torch.log(torch_kl_nat_per_batch + 1e-12).mean()

    assert torch.allclose(rebayes_kl, expected_kl_log)
