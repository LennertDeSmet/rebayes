import torch
import torch.nn as nn
from torch import Tensor

from rebayes.core.algebras import PositiveReals

from ._helpers import standardize_two_param_shape
from .base import (
    PDF,
    DistributionFamily,
)


class UniformPDF(PDF):
    def _standardize_params(self, parameters: Tensor) -> Tensor:
        return standardize_two_param_shape(parameters, self.dim)

    def _sample_fn(self, num_samples: int, params: Tensor) -> Tensor:
        low = params[..., 0]
        high = params[..., 1]

        sample_size = torch.Size([num_samples])
        dist = torch.distributions.Uniform(low, high)

        return dist.sample(sample_size)

    def _log_likelihood_fn(self, x: Tensor, params: Tensor) -> Tensor:
        low = params[..., 0]
        high = params[..., 1]

        dist = torch.distributions.Uniform(low, high)
        log_prob = dist.log_prob(x)

        return torch.sum(log_prob, dim=-1)

    def _get_dist(self, params: Tensor) -> torch.distributions.Distribution:
        low = params[..., 0]
        high = params[..., 1]

        dist = torch.distributions.Uniform(low, high)
        dist = torch.distributions.Independent(dist, 1)

        return dist


class Uniform(DistributionFamily, UniformPDF):
    def __init__(
        self,
        dim: int,
        pf: Tensor | None = None,
        trainable: bool = True,
    ):
        super().__init__(dim, trainable)
        self.pf = pf
        self._initialise()

    def _initialise(self):
        if self.pf is None:
            low = torch.zeros([self.dim])
            high = torch.ones([self.dim])

            params = torch.stack([low, high], dim=-1)
            self.pf = nn.Parameter(params)
        else:
            self.pf = self._standardize_params(self.pf)
            width = self.pf[..., 1] - self.pf[..., 0]

            PositiveReals.check(width, op="Uniform", space="nat", name="high - low")

        if not self.trainable:
            self.pf.requires_grad = False

    def _get_params(self, *args, **kwargs) -> Tensor:
        return self._standardize_params(self.pf)

    def generate(self, num_samples: int) -> Tensor:
        return self.sample(num_samples)

    def omni_compatible(self) -> bool:
        return True
