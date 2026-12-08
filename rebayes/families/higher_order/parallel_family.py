import torch
from torch import Tensor

from .._helpers import align_block_members
from ..base import ConditionalFamily, DistributionFamily
from .higher_family import HigherFamily


class Parallel(HigherFamily):
    def __init__(self, families: list[DistributionFamily]):
        super().__init__(families)

    def _split_x(self, x: Tensor) -> list[Tensor]:
        splits = []
        current = 0
        for family in self.families:
            splits.append(x[..., current : current + family.dim])
            current += family.dim

        return splits

    def _parallel_sample_kwargs(
        self, family: DistributionFamily, kwargs: dict, id: int
    ):
        parallel_kwargs = dict()

        if "data" in kwargs:
            parallel_kwargs["data"] = kwargs["data"]

        if "condition" in kwargs and isinstance(family, ConditionalFamily):
            parallel_kwargs["condition"] = kwargs["condition"]

        return parallel_kwargs

    def _member_names(self) -> list[str]:
        """Node names of the block members, for legible shape errors."""
        names = []
        for id, family in enumerate(self.families):
            names.append(getattr(family, "node_name", f"family[{id}]"))

        return names

    def sample(self, num_samples: int, *args, **kwargs) -> Tensor:
        samples = []
        for id, family in enumerate(self.families):
            parallel_kwargs = self._parallel_sample_kwargs(family, kwargs, id)
            samples.append(family.sample(num_samples, **parallel_kwargs))

        samples = align_block_members(samples, self._member_names(), "Parallel.sample")
        return torch.cat(samples, dim=-1)

    def log_likelihood(self, x: Tensor, *args, **kwargs) -> Tensor:
        log_likelihood = 0.0
        splits = self._split_x(x)
        for id, family in enumerate(self.families):
            parallel_kwargs = self._parallel_sample_kwargs(family, kwargs, id)
            log_likelihood += family.log_likelihood(splits[id], **parallel_kwargs)

        return log_likelihood

    def generate(self, num_samples: int, *args, **kwargs) -> Tensor:
        samples = []
        for id, family in enumerate(self.families):
            parallel_kwargs = self._parallel_sample_kwargs(family, kwargs, id)
            samples.append(family.generate(num_samples, **parallel_kwargs))

        samples = align_block_members(
            samples, self._member_names(), "Parallel.generate"
        )
        return torch.cat(samples, dim=-1)
