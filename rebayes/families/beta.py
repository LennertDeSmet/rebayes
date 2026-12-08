from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from rebayes.core.algebras import PositiveReals

from ._helpers import recursive_concat, standardize_two_param_shape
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

_BETA_PARAMETRISATIONS = frozenset({"real", "positive"})


def _validate_beta_parametrisation(p: str) -> str:
    if p not in _BETA_PARAMETRISATIONS:
        raise ValueError(
            f"Unknown Beta parametrisation {p!r}. "
            f"Choose from {sorted(_BETA_PARAMETRISATIONS)}."
        )

    return p


class BetaPDF(PDF):
    def _standardize_params(self, parameters: Tensor) -> Tensor:
        return standardize_two_param_shape(parameters, self.dim)

    def _apply_parametrisation(self, parameters: Tensor) -> Tensor:
        """Map PF output to positive concentrations (alpha, beta).

        Parametrisation ``"real"`` applies a softplus.
        Parametrisation ``"positive"`` only checks that the output is positive.
        """
        p = getattr(self, "parametrisation", "real")

        if p == "real":
            return F.softplus(parameters)

        PositiveReals.check(
            parameters,
            op="Beta(parametrisation='positive')",
            space="nat",
            name="concentration",
        )
        return parameters

    def _sample_fn(self, num_samples: int, params: Tensor) -> Tensor:
        alpha = params[..., 0]
        beta = params[..., 1]

        sample_size = torch.Size([num_samples])
        dist = torch.distributions.Beta(alpha, beta)

        return dist.rsample(sample_size)

    def _log_likelihood_fn(self, x: Tensor, params: Tensor) -> Tensor:
        alpha = params[..., 0]
        beta = params[..., 1]

        dist = torch.distributions.Beta(alpha, beta)
        log_prob = dist.log_prob(x)

        return torch.sum(log_prob, dim=-1)

    def _get_dist(self, params: Tensor) -> torch.distributions.Distribution:
        alpha = params[..., 0]
        beta = params[..., 1]

        dist = torch.distributions.Beta(alpha, beta)
        dist = torch.distributions.Independent(dist, 1)

        return dist


class _PlainBeta(DistributionFamily, BetaPDF):
    def __init__(
        self,
        dim: int,
        pf: Tensor | None = None,
        trainable: bool = True,
        parametrisation: str = "real",
    ):
        super().__init__(dim, trainable)
        self.parametrisation = _validate_beta_parametrisation(parametrisation)
        self._initialise(pf)

    def _initialise(self, pf: Tensor | None) -> None:
        if pf is None:
            alpha = torch.ones([self.dim])
            beta = torch.ones([self.dim])
        else:
            pf = self._apply_parametrisation(pf)
            alpha = pf[..., 0]
            beta = pf[..., 1]

        pf = torch.stack([alpha, beta], dim=-1)

        if self.trainable:
            self.pf = nn.Parameter(pf)
        else:
            self.register_buffer("pf", pf)

    def _get_params(self, *args, **kwargs) -> Tensor:
        return self._standardize_params(self.pf)

    def generate(self, num_samples: int) -> Tensor:
        return self.sample(num_samples)

    def omni_compatible(self) -> bool:
        return True


class _DataBeta(DataFamily, BetaPDF):
    def __init__(
        self,
        dim: int,
        pf: nn.Module,
        trainable: bool = True,
        parametrisation: str = "real",
    ):
        assert dim >= 1
        super().__init__(dim, pf=pf, trainable=trainable)

        self.parametrisation = _validate_beta_parametrisation(parametrisation)

    def _get_params(self, *args, data: Tensor | None = None, **kwargs) -> Tensor:
        if data is None and args:
            data = args[0]

        if isinstance(self.pf, PF):
            inputs: dict = {}

            if data is not None:
                inputs["data"] = data

            params = _unwrap_symbol(self.pf(inputs))
        else:
            params = _unwrap_symbol(self.pf(data))

        params = self._apply_parametrisation(params)
        return self._standardize_params(params)

    def generate(self, num_samples: int, data: Tensor) -> Tensor:
        return self.sample(num_samples, data)

    def omni_compatible(self) -> bool:
        return False


class _ConditionalBeta(ConditionalFamily, BetaPDF):
    def __init__(
        self,
        dim: int,
        cpf: nn.Module | Tensor,
        parents: list[int] | list[str] | None = None,
        trainable: bool = True,
        parametrisation: str = "real",
    ):
        super().__init__(dim, cpf=cpf, parents=parents, trainable=trainable)
        self.parametrisation = _validate_beta_parametrisation(parametrisation)

    def _get_params(self, condition: list[Tensor], *args, data=None, **kwargs):
        if self.parent_indices is not None:
            condition = [condition[i] for i in self.parent_indices]

        if not isinstance(condition, list):
            condition = [condition]

        if self.is_cpt:
            if data is not None:
                raise ValueError(
                    f"CPT-parametrised {type(self).__name__} does not support "
                    "data input. Use a nn.Module or PF subclass instead."
                )

            idx_list = []
            for c in condition:
                c = c[0] if isinstance(c, list) else c
                idx_list.append(c.long().squeeze(-1))

            params = self.cpf[tuple(idx_list)]
        elif isinstance(self.cpf, PF):
            inputs = self._build_inputs_dict(condition, data=data)
            params = self._call_cpf(inputs)
        else:
            params = _unwrap_symbol(self.cpf(recursive_concat(condition)))

        params = self._apply_parametrisation(params)
        return self._standardize_params(params)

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


class Beta(_PlainBeta):
    """Beta distribution factory."""

    def __new__(
        cls,
        *args,
        dim: int | None = None,
        pf: Tensor | nn.Module | None = None,
        parents: list | None = None,
        trainable: bool = True,
        parametrisation: str = "real",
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
                f"Beta() got unexpected positional argument(s): {list(args)!r}. "
                "Pass parents/trainable as keyword arguments."
            )

        if dim is None:
            raise TypeError("Beta() missing required argument: 'dim'")

        parents = _normalise_parents(parents, "Beta", name)

        if parents is not None and pf is None:
            node_label = f"'{name}', " if name else ""
            raise ValueError(
                f"Beta({node_label}dim={dim}, parents={parents!r}) has parents "
                f"but no pf=. Pass `pf=...` or remove `parents=`."
            )

        if pf is not None and not isinstance(pf, Tensor) and parents is not None:
            instance = _ConditionalBeta(
                dim,
                cpf=pf,
                parents=parents,
                trainable=trainable,
                parametrisation=parametrisation,
            )

            if name is not None:
                _apply_cm_registration(instance, name, parents, "Beta")
        elif pf is not None and not isinstance(pf, Tensor):
            instance = _DataBeta(
                dim, pf=pf, trainable=trainable, parametrisation=parametrisation
            )

            if name is not None:
                _apply_cm_registration(instance, name, parents, "Beta")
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
        parametrisation: str = "real",
    ):
        if type(self) is not Beta:
            return

        if args and isinstance(args[0], str):
            args = args[1:]

        if dim is None and args:
            dim, *args = args

        if pf is None and args:
            pf, *args = args

        pf_tensor = pf if isinstance(pf, Tensor) else None
        super().__init__(
            dim, pf=pf_tensor, trainable=trainable, parametrisation=parametrisation
        )

        pending = self.__dict__.pop("_cm_pending", None)

        if pending is not None:
            _apply_cm_registration(self, pending[0], pending[1], "Beta")


# Public names for the conditional and data-dependent implementations
ConditionalBeta = _ConditionalBeta
DataBeta = _DataBeta
