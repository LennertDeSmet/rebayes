import torch
from torch import Tensor
from torch.distributions import Distribution

from ..base import DistributionFamily


class HigherFamily(DistributionFamily):
    def __init__(
        self, families: list[DistributionFamily] | tuple[DistributionFamily, ...]
    ):
        super().__init__(dim=0)
        self.families = torch.nn.ModuleList(families)
        self.dim = sum([family.dim for family in self.families])

    def _get_params(self, *args, **kwargs) -> list[Tensor]:
        return [family._get_params(*args, **kwargs) for family in self.families]

    def forward(self, data: Tensor) -> Tensor:
        results = [family.forward(data) for family in self.families]
        return torch.cat(results, dim=-1)

    def omni_compatible(self) -> bool:
        return all(family.omni_compatible() for family in self.families)

    def generate(self, num_samples: int, **kwargs) -> Tensor:
        samples = [family.generate(num_samples, **kwargs) for family in self.families]
        return torch.cat(samples, dim=-1)

    def dist(self, *args, **kwargs) -> list[Distribution]:
        return [family.dist(*args, **kwargs) for family in self.families]
