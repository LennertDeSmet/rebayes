import torch
from torch import Tensor

from .._helpers import align_block_members
from ..base import ConditionalFamily
from .higher_family import HigherFamily


class RecursiveFamily(HigherFamily):
    def __init__(self, families: tuple[ConditionalFamily, ...]):
        super().__init__(families)

    def _split_x(self, x: Tensor) -> list[Tensor]:
        splits = []
        current = 0
        for family in self.families:
            splits.append(x[..., current : current + family.dim])
            current += family.dim

        return splits

    def sample(self, num_samples: int, *args, **kwargs) -> Tensor:
        samples = []
        for i, family in enumerate(self.families):
            sample_kwargs = self._recursive_sample(samples, kwargs)

            # Draw num_samples at the first step and one per sample afterwards.
            n = num_samples if i == 0 else 1

            sample = family.sample(n, **sample_kwargs)

            # A conditioned block drew a single sample, so drop its leading axis.
            if i > 0 and n == 1:
                sample = sample.squeeze(0)

            samples.append(sample)

        names = [f"block[{i}]" for i in range(len(samples))]
        samples = align_block_members(samples, names, "AutoRegressive.sample")

        return torch.cat(samples, dim=-1)

    def log_likelihood(self, x: Tensor, *args, **kwargs) -> Tensor:
        log_likelihood = 0.0
        splits = self._split_x(x)
        for id, family in enumerate(self.families):
            recursive_kwargs = self._recursive_kwargs(family, kwargs, id, x)
            log_likelihood += family.log_likelihood(splits[id], **recursive_kwargs)

        return log_likelihood


class AutoRegressive(RecursiveFamily):
    def _recursive_sample(self, samples: list[Tensor], kwargs: dict):
        sample_kwargs = dict()

        data = kwargs.get("data")

        if data is not None:
            if isinstance(data, list):
                sample_kwargs["data"] = data[: len(samples) + 1]
            else:
                sample_kwargs["data"] = data

        if len(samples) == 0:
            return sample_kwargs

        sample_kwargs["condition"] = samples
        return sample_kwargs

    def _recursive_kwargs(
        self, family: ConditionalFamily, kwargs: dict, id: int, x: Tensor
    ) -> dict:
        recursive_kwargs = dict()
        data = kwargs.get("data")

        if data is not None:
            if isinstance(data, list):
                recursive_kwargs["data"] = data[: id + 1]
            else:
                recursive_kwargs["data"] = data

        if id == 0:
            return recursive_kwargs

        current = 0
        prev_splits = []
        for i in range(id):
            prev_splits.append(x[..., current : current + self.families[i].dim])
            current += self.families[i].dim

        recursive_kwargs["condition"] = prev_splits
        return recursive_kwargs
