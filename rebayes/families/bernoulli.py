from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from rebayes.core.algebras import UnitInterval
from rebayes.core.utils import log1mexp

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

_BERNOULLI_PARAMETRISATIONS = frozenset({"prob", "log_prob", "logit"})


def _validate_bernoulli_parametrisation(p: str) -> str:
    if p not in _BERNOULLI_PARAMETRISATIONS:
        raise ValueError(
            f"Unknown Bernoulli parametrisation {p!r}. "
            f"Choose from {sorted(_BERNOULLI_PARAMETRISATIONS)}."
        )

    return p


class BernoulliPDF(PDF):
    @property
    def enumerable_domain(self) -> Tensor:
        return torch.tensor([0, 1], device=self.device)

    def _apply_parametrisation(self, parameters: Tensor) -> Tensor:
        """Convert PF output to log-probabilities."""
        p = getattr(self, "parametrisation", "logit")

        if p == "logit":
            return F.logsigmoid(parameters)
        elif p == "prob":
            UnitInterval.check(
                parameters, op="Bernoulli(parametrisation='prob')", space="nat"
            )
            parameters = (
                parameters.float() if not parameters.is_floating_point() else parameters
            )

            return torch.log(parameters)
        else:  # log_prob
            UnitInterval.check(
                parameters, op="Bernoulli(parametrisation='log_prob')", space="log"
            )
            return parameters

    def _standardize_params(self, parameters: Tensor) -> Tensor:
        """Reshape log-probability parameters to end in ``(dim,)``."""
        if parameters.dim() == 0:
            parameters = parameters.unsqueeze(0)

        if parameters.shape[-1] == self.dim:
            return parameters

        if self.dim == 1:
            return parameters.unsqueeze(-1)

        raise ValueError(
            f"Provided parameters have wrong dimensions. "
            f"Expected shape ending in ({self.dim},), "
            f"but got {parameters.shape}"
        )

    def _sample_fn(self, num_samples: int, params: Tensor) -> Tensor:
        sample_size = torch.Size([num_samples])
        dist = self._get_dist(params)

        return dist.sample(sample_size)

    def _log_likelihood_fn(self, x: Tensor, params: Tensor) -> Tensor:
        params = params.unsqueeze(-1)
        x, params = self._standardize_input(x, params)
        params = params.squeeze(-1)

        log_likelihood = torch.where(x == 1, params, log1mexp(params))
        log_likelihood = torch.sum(log_likelihood, dim=-1)

        return log_likelihood

    def _get_dist(self, params: Tensor) -> torch.distributions.Distribution:
        dist = torch.distributions.Bernoulli(probs=params.exp())
        dist = torch.distributions.Independent(dist, 1)

        return dist


class _PlainBernoulli(DistributionFamily, BernoulliPDF):
    def __init__(
        self,
        dim: int,
        pf: Tensor | None = None,
        trainable: bool = True,
        parametrisation: str = "logit",
    ):
        assert dim >= 1

        if pf is not None:
            UnitInterval.check(pf, op="Bernoulli", space="nat", name="pf")

        assert pf.shape == (dim,) if pf is not None else True

        super().__init__(dim, trainable)
        self.parametrisation = _validate_bernoulli_parametrisation(parametrisation)
        self._initialise(pf)

    def _initialise(self, pf: Tensor | None) -> None:
        # Logits stay valid under gradient updates. Log-probs can drift above 0.
        if pf is None:
            logits = torch.zeros([self.dim])
        elif self.trainable:
            # A trainable logit must stay finite, so 0 and 1 are nudged inwards.
            logits = torch.logit(pf.clamp(1e-7, 1.0 - 1e-7))
        else:
            # A fixed prior may be exactly 0 or 1. The infinite logit maps back exactly.
            logits = torch.logit(pf)

        if self.trainable:
            self.pf = nn.Parameter(logits)
        else:
            self.register_buffer("pf", logits)

    def _get_params(self, *args, **kwargs) -> Tensor:
        log_p = F.logsigmoid(self.pf)
        return self._standardize_params(log_p)

    @property
    def enumerable_domain(self) -> Tensor:
        return torch.tensor([0, 1], device=self.device)

    def generate(self, num_samples: int) -> Tensor:
        return self.sample(num_samples)

    def omni_compatible(self) -> bool:
        return True


class _DataBernoulli(DataFamily, BernoulliPDF):
    def __init__(
        self,
        dim: int,
        pf: nn.Module,
        trainable: bool = True,
        parametrisation: str = "logit",
    ):
        assert dim >= 1
        super().__init__(dim, pf=pf, trainable=trainable)

        self.parametrisation = _validate_bernoulli_parametrisation(parametrisation)

    def _get_params(self, *args, data: Tensor | None = None, **kwargs) -> Tensor:
        if data is None and args:
            data = args[0]

        if isinstance(self.pf, PF):
            inputs: dict = {}

            if data is not None:
                inputs["data"] = data

            p = _unwrap_symbol(self.pf(inputs))
        else:
            p = _unwrap_symbol(self.pf(data))

        return self._standardize_params(self._apply_parametrisation(p))

    @property
    def enumerable_domain(self) -> Tensor:
        return torch.tensor([0, 1], device=self.device)

    def generate(self, num_samples: int, data: Tensor) -> Tensor:
        return self.sample(num_samples, data)

    def omni_compatible(self) -> bool:
        return False


class _ConditionalBernoulli(ConditionalFamily, BernoulliPDF):
    def __init__(
        self,
        dim: int,
        cpf: nn.Module | Tensor,
        parents: list[int] | list[str] | None = None,
        trainable: bool = True,
        parametrisation: str = "logit",
    ):
        super().__init__(dim, cpf=cpf, parents=parents, trainable=trainable)
        self.parametrisation = _validate_bernoulli_parametrisation(parametrisation)

    @property
    def enumerable_domain(self) -> Tensor:
        return torch.tensor([0, 1], device=self.device)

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
                c = c[0] if isinstance(c, list) else c
                idx_list.append(c.long().squeeze(-1))

            probs = self.cpf[tuple(idx_list)]
            # A structural zero in a CPT is impossible and must score -inf.
            logits = torch.log(probs)

            batch_shape = idx_list[0].shape
            logits = logits.view(*batch_shape, self.dim)

            return self._standardize_params(logits)
        elif isinstance(self.cpf, PF):
            inputs = self._build_inputs_dict(condition, data=data)
            out = self._call_cpf(inputs)
        else:
            out = _unwrap_symbol(self.cpf(recursive_concat(condition)))

        if self.dim == 1 and out.dim() >= 2 and out.shape[-1] != self.dim:
            out = out.unsqueeze(-1)

        return self._standardize_params(self._apply_parametrisation(out))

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


class Bernoulli(_PlainBernoulli):
    """Bernoulli distribution factory.

    The arguments select the implementation:

    - ``Bernoulli(dim=3)``                          → plain Bernoulli
    - ``Bernoulli(dim=3, pf=some_nn_module)``       → data-dependent Bernoulli
    - ``Bernoulli(dim=1, pf=..., parents=[...])``   → conditional Bernoulli
    - ``Bernoulli(dim=1, pf=tensor, parents=[...])``→ CPT conditional Bernoulli
    """

    def __new__(
        cls,
        *args,
        dim: int | None = None,
        pf: Tensor | nn.Module | None = None,
        parents: list | None = None,
        trainable: bool = True,
        parametrisation: str = "logit",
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
                f"Bernoulli() got unexpected positional argument(s): {list(args)!r}. "
                "Pass parents/trainable as keyword arguments."
            )

        if dim is None:
            raise TypeError("Bernoulli() missing required argument: 'dim'")

        parents = _normalise_parents(parents, "Bernoulli", name)

        if parents is not None and pf is None:
            node_label = f"'{name}', " if name else ""
            raise ValueError(
                f"Bernoulli({node_label}dim={dim}, parents={parents!r}) has parents "
                f"but no pf=. A conditional distribution requires a parameterising "
                f"function. Pass `pf=...` or remove `parents=`."
            )

        if isinstance(pf, Tensor) and parents is not None:
            instance = _ConditionalBernoulli(
                dim,
                cpf=pf,
                parents=parents,
                trainable=trainable,
                parametrisation=parametrisation,
            )
        elif pf is not None and not isinstance(pf, Tensor) and parents is not None:
            instance = _ConditionalBernoulli(
                dim,
                cpf=pf,
                parents=parents,
                trainable=trainable,
                parametrisation=parametrisation,
            )
        elif pf is not None and not isinstance(pf, Tensor):
            instance = _DataBernoulli(
                dim, pf=pf, trainable=trainable, parametrisation=parametrisation
            )
        else:
            instance = super().__new__(cls)

            if name is not None:
                object.__setattr__(instance, "_cm_pending", (name, parents))

            return instance

        if name is not None:
            _apply_cm_registration(instance, name, parents, "Bernoulli")

        return instance

    def __init__(
        self,
        *args,
        dim: int | None = None,
        pf: Tensor | nn.Module | None = None,
        parents: list | None = None,
        trainable: bool = True,
        parametrisation: str = "logit",
    ):
        if type(self) is not Bernoulli:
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
            _apply_cm_registration(self, pending[0], pending[1], "Bernoulli")


ConditionalBernoulli = _ConditionalBernoulli
DataBernoulli = _DataBernoulli
