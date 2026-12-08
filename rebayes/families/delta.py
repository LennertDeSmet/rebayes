from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

from rebayes.core.algebras import Reals

from ._helpers import recursive_concat
from .base import (
    PDF,
    PF,
    ConditionalFamily,
    DataFamily,
    DistributionFamily,
    _apply_cm_registration,
    _normalise_parents,
    _unwrap_symbol,
)


class DeltaPDF(PDF):
    def _standardize_params(self, parameters: Tensor) -> Tensor:
        if parameters.dim() == 0:
            parameters = parameters.unsqueeze(0)

        return parameters

    def _sample_fn(self, num_samples: int, params: Tensor) -> Tensor:
        sample_shape = (num_samples,) + params.shape
        return params.expand(sample_shape).clone()

    def _log_likelihood_fn(self, x: Tensor, params: Tensor) -> Tensor:
        return torch.zeros(x.shape[:-1], device=x.device, dtype=x.dtype)

    def _get_dist(self, params: Tensor) -> torch.distributions.Distribution:
        dist = torch.distributions.Normal(loc=params, scale=torch.zeros_like(params))
        dist = torch.distributions.Independent(dist, 1)

        return dist


class _PlainDelta(DistributionFamily, DeltaPDF):
    def __init__(self, dim: int, value: Tensor | None = None, trainable: bool = False):
        assert dim >= 1
        super().__init__(dim, trainable)

        self.value = value
        self._initialise()

    def _initialise(self) -> None:
        if self.value is None:
            val = torch.zeros([self.dim])
            self.value = nn.Parameter(val)
        else:
            Reals.check(self.value, op="Delta", space="nat", name="value")
            self.value = nn.Parameter(self.value)

        if not self.trainable:
            self.value.requires_grad = False

    def _get_params(self, *args, **kwargs) -> Tensor:
        return self._standardize_params(self.value)

    def generate(self, num_samples: int) -> Tensor:
        return self.sample(num_samples)

    def omni_compatible(self) -> bool:
        return True


class _DataDelta(DataFamily, DeltaPDF):
    def __init__(self, dim: int, pf: nn.Module, trainable: bool = True):
        super().__init__(dim, pf=pf, trainable=trainable)

    def _get_params(self, *args, data: Tensor | None = None, **kwargs) -> Tensor:
        if data is None and args:
            data = args[0]

        if isinstance(self.pf, PF):
            inputs: dict = {}

            if data is not None:
                inputs["data"] = data

            val = _unwrap_symbol(self.pf(inputs))
        else:
            val = _unwrap_symbol(self.pf(data))

        Reals.check(val, op="Delta", space="nat", name="value")
        return self._standardize_params(val)

    def generate(self, num_samples: int, data: Tensor) -> Tensor:
        return self.sample(num_samples, data)

    def omni_compatible(self) -> bool:
        return False


class _ConditionalDelta(ConditionalFamily, DeltaPDF):
    def __init__(
        self,
        dim: int,
        cpf: nn.Module | Tensor,
        parents: list[int] | list[str] | None = None,
        trainable: bool = True,
    ):
        super().__init__(dim, cpf=cpf, parents=parents, trainable=trainable)
        self.deterministic = True

    def _get_params(self, condition: list[Tensor], *args, data=None, **kwargs):
        if self.parent_indices is not None:
            condition = [condition[i] for i in self.parent_indices]

        if self.is_cpt:
            raise NotImplementedError("CPT not supported for Delta")

        if isinstance(self.cpf, PF):
            inputs = self._build_inputs_dict(condition, data=data)
            val = self._call_cpf(inputs)
        else:
            val = _unwrap_symbol(self.cpf(recursive_concat(condition)))

        Reals.check(val, op="Delta", space="nat", name="value")
        return self._standardize_params(val)

    def generate(
        self,
        num_samples: int,
        condition: list[Tensor] | None = None,
        *,
        data=None,
    ) -> Tensor:
        return self.sample(num_samples, condition, data=data)

    def omni_compatible(self) -> bool:
        return False


class Delta(_PlainDelta):
    """Create a Delta distribution for deterministic variables."""

    def __new__(
        cls,
        *args,
        dim: int | None = None,
        pf: Tensor | nn.Module | None = None,
        parents: list | None = None,
        trainable: bool = True,
    ):
        name: str | None = None

        if args and isinstance(args[0], str):
            name = args[0]
            args = args[1:]

        if dim is None and args:
            dim, *args = args

        if pf is None and args:
            pf, *args = args

        if args:
            raise TypeError(
                f"Delta() got unexpected positional argument(s): {list(args)!r}. "
                "Pass parents/trainable as keyword arguments."
            )

        if dim is None:
            raise TypeError("Delta() missing required argument: 'dim'")

        parents = _normalise_parents(parents, "Delta", name)

        if parents is not None and pf is None:
            node_label = f"'{name}', " if name else ""
            raise ValueError(
                f"Delta({node_label}dim={dim}, parents={parents!r}) has parents "
                f"but no pf=. Pass `pf=...` or remove `parents=`."
            )

        if pf is not None and not isinstance(pf, Tensor) and parents is not None:
            instance = _ConditionalDelta(
                dim, cpf=pf, parents=parents, trainable=trainable
            )

            if name is not None:
                _apply_cm_registration(instance, name, parents, "Delta")
        elif pf is not None and not isinstance(pf, Tensor):
            instance = _DataDelta(dim, pf=pf, trainable=trainable)

            if name is not None:
                _apply_cm_registration(instance, name, parents, "Delta")
        else:
            instance = super().__new__(cls)

            if name is not None:
                object.__setattr__(instance, "_cm_pending", (name, parents))

        return instance

    def __init__(
        self,
        *args,
        dim: int | None = None,
        pf: Tensor | nn.Module | None = None,
        parents: list | None = None,
        trainable: bool = True,
    ):
        if type(self) is not Delta:
            return

        if args and isinstance(args[0], str):
            args = args[1:]

        if dim is None and args:
            dim, *args = args

        if pf is None and args:
            pf, *args = args

        pf_tensor = pf if isinstance(pf, Tensor) else None
        super().__init__(dim, value=pf_tensor, trainable=trainable)

        pending = self.__dict__.pop("_cm_pending", None)

        if pending is not None:
            _apply_cm_registration(self, pending[0], pending[1], "Delta")


# Public names for the conditional and data-dependent implementations
ConditionalDelta = _ConditionalDelta
DataDelta = _DataDelta
