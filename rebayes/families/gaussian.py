from __future__ import annotations

import numpy as np
import torch
from torch import Tensor
from torch.nn import Module

from rebayes.core.algebras import PositiveReals

from ._helpers import recursive_concat, standardize_trailing_shape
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

_GAUSSIAN_LOC_PARAMETRISATIONS = frozenset({"mean"})
_GAUSSIAN_SCALE_PARAMETRISATIONS = frozenset({"std", "log_std", "var", "log_var"})


def _validate_gaussian_parametrisation(p: tuple[str, str]) -> tuple[str, str]:
    loc, scale = p

    if loc not in _GAUSSIAN_LOC_PARAMETRISATIONS:
        raise ValueError(
            f"Unknown Gaussian loc parametrisation {loc!r}. "
            f"Choose from {sorted(_GAUSSIAN_LOC_PARAMETRISATIONS)}."
        )

    if scale not in _GAUSSIAN_SCALE_PARAMETRISATIONS:
        raise ValueError(
            f"Unknown Gaussian scale parametrisation {scale!r}. "
            f"Choose from {sorted(_GAUSSIAN_SCALE_PARAMETRISATIONS)}."
        )

    return (loc, scale)


class GaussianPDF(PDF):
    def _apply_parametrisation(self, parameters: Tensor) -> Tensor:
        """Convert PF output (..., dim, 2) from (loc, scale) to (mean, log_std)."""
        loc_p, scale_p = getattr(self, "parametrisation", ("mean", "log_std"))
        loc = parameters[..., 0]
        scale = parameters[..., 1]

        if scale_p == "log_std":
            log_std = scale
        elif scale_p == "std":
            PositiveReals.check(
                scale,
                op="Gaussian(parametrisation=('mean','std'))",
                space="nat",
                name="std",
            )
            log_std = torch.log(scale)
        elif scale_p == "var":
            PositiveReals.check(
                scale,
                op="Gaussian(parametrisation=('mean','var'))",
                space="nat",
                name="var",
            )
            log_std = 0.5 * torch.log(scale)
        else:  # log_var
            log_std = 0.5 * scale

        return torch.stack([loc, log_std], dim=-1)

    def _standardize_params(self, parameters: Tensor) -> Tensor:
        return standardize_trailing_shape(parameters, self.dim, 2)

    def _sample_fn(self, num_samples: int, params: Tensor) -> Tensor:
        mu = params[..., 0]
        log_sigma = params[..., 1]

        epsilon = torch.randn((num_samples, *mu.shape), device=params.device)
        return mu + torch.exp(log_sigma) * epsilon

    def _log_likelihood_fn(self, x: Tensor, params: Tensor) -> Tensor:
        x, params = self._standardize_input(x, params)
        mu = params[..., 0]
        log_sigma = params[..., 1]
        log_sigma = torch.clamp(log_sigma, min=-20, max=20)

        log_likelihood = -log_sigma - (x - mu) ** 2 / (2 * torch.exp(log_sigma) ** 2)
        log_likelihood -= 0.5 * np.log(2 * np.pi)
        log_likelihood = torch.sum(log_likelihood, dim=-1)

        return log_likelihood

    def _get_dist(self, params: Tensor) -> torch.distributions.Distribution:
        mu = params[..., 0]
        sigma = torch.exp(params[..., 1])

        dist = torch.distributions.Normal(mu, sigma)
        dist = torch.distributions.Independent(dist, 1)

        return dist


class _PlainGaussian(DistributionFamily, GaussianPDF):
    def __init__(
        self,
        dim: int,
        pf: Tensor | None = None,
        trainable: bool = True,
        parametrisation: tuple[str, str] = ("mean", "log_std"),
    ):
        assert pf.shape[-1] == 2 if isinstance(pf, Tensor) else True
        assert pf.shape[-2] == dim if isinstance(pf, Tensor) else True

        super().__init__(dim, trainable)
        self.parametrisation = _validate_gaussian_parametrisation(parametrisation)
        self.pf = pf
        self._initialise()

    def _initialise(self) -> None:
        if self.pf is None:
            mu = torch.zeros([self.dim])
            log_sigma = torch.zeros([self.dim])

            params = torch.stack([mu, log_sigma], dim=-1)
            self.pf = torch.nn.Parameter(params)

        if not self.trainable:
            self.pf.requires_grad = False

    def _get_params(self, *args, **kwargs) -> Tensor:
        return self._standardize_params(self.pf)

    def mu(self, *args) -> Tensor:
        params = self._get_params()
        return params[..., 0]

    def log_sigma(self, *args) -> Tensor:
        params = self._get_params()
        return params[..., 1]

    def generate(self, num_samples: int) -> Tensor:
        return self.sample(num_samples)

    def omni_compatible(self) -> bool:
        return True


class _DataGaussian(DataFamily, GaussianPDF):
    def __init__(
        self,
        dim: int,
        pf: Module,
        trainable: bool = True,
        parametrisation: tuple[str, str] = ("mean", "log_std"),
    ):
        super().__init__(dim, pf=pf, trainable=trainable)
        self.parametrisation = _validate_gaussian_parametrisation(parametrisation)
        self._initialise()

    def _initialise(self) -> None:
        if not self.trainable:
            for param in self.pf.parameters():
                param.requires_grad = False

    def _get_params(self, *args, data: Tensor | None = None, **kwargs) -> Tensor:
        if data is None and args:
            data = args[0]

        if isinstance(self.pf, PF):
            inputs: dict = {}

            if data is not None:
                inputs["data"] = data

            parameters = _unwrap_symbol(self.pf(inputs))
        else:
            parameters = _unwrap_symbol(self.pf(data))

        parameters = parameters.view(*parameters.shape[:-1], self.dim, 2)
        parameters = self._apply_parametrisation(parameters)

        return self._standardize_params(parameters)

    def forward(self, data: Tensor) -> Tensor:
        return self._get_params(data)

    def mu(self, data: Tensor):
        mu = self._get_params(data)
        mu = mu[..., 0]

        return mu

    def log_sigma(self, data: Tensor):
        log_sigma = self._get_params(data)
        log_sigma = log_sigma[..., 1]

        return log_sigma

    def generate(self, num_samples: int, data: Tensor) -> Tensor:
        return self.sample(num_samples, data)

    def omni_compatible(self) -> bool:
        return False


class _ConditionalGaussian(ConditionalFamily, GaussianPDF):
    def __init__(
        self,
        dim: int,
        cpf: Module | Tensor,
        parents: list[int] | list[str] | None = None,
        trainable: bool = True,
        parametrisation: tuple[str, str] = ("mean", "log_std"),
    ):
        super().__init__(dim, cpf=cpf, parents=parents, trainable=trainable)
        self.parametrisation = _validate_gaussian_parametrisation(parametrisation)
        self._initialise()

    def _initialise(self) -> None:
        if not self.trainable and not self.is_cpt:
            for param in self.cpf.parameters():
                param.requires_grad = False

    def _get_params(self, condition: list[Tensor], *args, data=None, **kwargs):
        if self.parent_indices is not None:
            condition = [condition[i] for i in self.parent_indices]

        if self.is_cpt:
            if data is not None:
                raise ValueError(
                    f"CPT-parametrised {type(self).__name__} does not support "
                    "data input. Use a nn.Module or PF subclass instead."
                )

            idx_list = []
            for c in condition:
                c = recursive_concat(c) if isinstance(c, list) else c
                idx_list.append(c.long().squeeze(-1))

            parameters = self.cpf[tuple(idx_list)]
            return self._standardize_params(parameters)
        elif isinstance(self.cpf, PF):
            inputs = self._build_inputs_dict(condition, data=data)
            parameters = self._call_cpf(inputs)
            parameters = parameters.view(*parameters.shape[:-1], self.dim, 2)
        else:
            cond_tensor = recursive_concat(condition)
            parameters = _unwrap_symbol(self.cpf(cond_tensor))
            parameters = parameters.view(*parameters.shape[:-1], self.dim, 2)

        parameters = self._apply_parametrisation(parameters)
        return self._standardize_params(parameters)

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


class Gaussian(_PlainGaussian):
    """Gaussian distribution factory."""

    def __new__(
        cls,
        *args,
        dim: int | None = None,
        pf: Tensor | Module | None = None,
        parents: list | None = None,
        trainable: bool = True,
        parametrisation: tuple[str, str] = ("mean", "log_std"),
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
                f"Gaussian() got unexpected positional argument(s): {list(args)!r}. "
                "Pass parents/trainable as keyword arguments."
            )

        if dim is None:
            raise TypeError("Gaussian() missing required argument: 'dim'")

        parents = _normalise_parents(parents, "Gaussian", name)

        if parents is not None and pf is None:
            node_label = f"'{name}', " if name else ""
            raise ValueError(
                f"Gaussian({node_label}dim={dim}, parents={parents!r}) has parents "
                f"but no pf=. Pass `pf=...` or remove `parents=`."
            )

        if pf is not None and not isinstance(pf, Tensor) and parents is not None:
            instance = _ConditionalGaussian(
                dim,
                cpf=pf,
                parents=parents,
                trainable=trainable,
                parametrisation=parametrisation,
            )

            if name is not None:
                _apply_cm_registration(instance, name, parents, "Gaussian")
        elif pf is not None and not isinstance(pf, Tensor):
            instance = _DataGaussian(
                dim, pf=pf, trainable=trainable, parametrisation=parametrisation
            )

            if name is not None:
                _apply_cm_registration(instance, name, parents, "Gaussian")
        else:
            instance = super().__new__(cls)

            if name is not None:
                object.__setattr__(instance, "_cm_pending", (name, parents))

        return instance

    def __init__(
        self,
        *args,
        dim: int | None = None,
        pf: Tensor | Module | None = None,
        parents: list | None = None,
        trainable: bool = True,
        parametrisation: tuple[str, str] = ("mean", "log_std"),
    ):
        if type(self) is not Gaussian:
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
            _apply_cm_registration(self, pending[0], pending[1], "Gaussian")


# Public names for the conditional and data-dependent implementations
ConditionalGaussian = _ConditionalGaussian
DataGaussian = _DataGaussian
