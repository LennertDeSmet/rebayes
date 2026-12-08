from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

from rebayes.core.algebras import Simplex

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

_CATEGORICAL_PARAMETRISATIONS = frozenset({"prob", "log_prob", "logit"})


def _validate_categorical_parametrisation(p: str) -> str:
    if p not in _CATEGORICAL_PARAMETRISATIONS:
        raise ValueError(
            f"Unknown Categorical parametrisation {p!r}. "
            f"Choose from {sorted(_CATEGORICAL_PARAMETRISATIONS)}."
        )

    return p


class CategoricalPDF(PDF):
    @property
    def enumerable_domain(self) -> Tensor:
        return torch.arange(self.num_categories, device=self.device)

    def _apply_parametrisation(self, parameters: Tensor) -> Tensor:
        """Convert PF output to logits."""
        p = getattr(self, "parametrisation", "logit")

        if p == "logit":
            return parameters
        elif p == "prob":
            Simplex.check(
                parameters, op="Categorical(parametrisation='prob')", space="nat"
            )
            parameters = (
                parameters.float() if not parameters.is_floating_point() else parameters
            )

            return torch.log(parameters)
        else:  # log_prob
            Simplex.check(
                parameters, op="Categorical(parametrisation='log_prob')", space="log"
            )
            return parameters

    def _standardize_params(self, parameters: Tensor) -> Tensor:
        return standardize_trailing_shape(parameters, self.dim, self.num_categories)

    def _sample_fn(self, num_samples: int, params: Tensor) -> Tensor:
        sample_size = torch.Size([num_samples])
        dist = self._get_dist(params)

        return dist.sample(sample_size)

    def _log_likelihood_fn(self, x: Tensor, params: Tensor) -> Tensor:
        x, params = self._standardize_input(x, params)
        log_p = torch.log_softmax(params, dim=-1)

        num_cats = params.shape[-1]
        log_likelihood = torch.nn.functional.one_hot(x.long(), num_cats)
        log_likelihood = log_likelihood.to(torch.bool)
        log_likelihood = torch.where(log_likelihood, log_p, torch.zeros_like(log_p))
        log_likelihood = torch.sum(log_likelihood, dim=[-2, -1])

        return log_likelihood

    def _get_dist(self, params: Tensor) -> torch.distributions.Distribution:
        dist = torch.distributions.Categorical(logits=params)
        dist = torch.distributions.Independent(dist, 1)

        return dist


class _PlainCategorical(DistributionFamily, CategoricalPDF):
    def __init__(
        self,
        dim: int,
        num_categories: int,
        pf: Tensor | None = None,
        trainable: bool = True,
        parametrisation: str = "logit",
    ):
        assert num_categories >= 2
        assert dim >= 1

        if pf is not None:
            Simplex.check(pf, op="Categorical", space="nat", name="pf")

        assert pf.shape == (dim, num_categories) if pf is not None else True

        super().__init__(dim, trainable)
        self.num_categories = num_categories
        self.parametrisation = _validate_categorical_parametrisation(parametrisation)
        self.pf = pf
        self._initialise()

    def _initialise(self) -> None:
        if self.pf is None:
            log_p = torch.zeros([self.dim, self.num_categories])
            self.pf = nn.Parameter(log_p)
        else:
            log_p = torch.where(self.pf == 0, -torch.inf, torch.log(self.pf))
            self.pf = nn.Parameter(log_p)

        if not self.trainable:
            self.pf.requires_grad = False

    @property
    def enumerable_domain(self) -> Tensor:
        return torch.arange(self.num_categories, device=self.device)

    def _get_params(self, *args, **kwargs) -> Tensor:
        return self._standardize_params(self.pf)

    def generate(self, num_samples: int) -> Tensor:
        return self.sample(num_samples)

    def omni_compatible(self) -> bool:
        return True


class _DataCategorical(DataFamily, CategoricalPDF):
    def __init__(
        self,
        dim: int,
        num_categories: int,
        pf: nn.Module,
        trainable: bool = True,
        parametrisation: str = "logit",
    ):
        assert num_categories >= 2
        assert dim >= 1

        super().__init__(dim, pf=pf, trainable=trainable)
        self.num_categories = num_categories
        self.parametrisation = _validate_categorical_parametrisation(parametrisation)

    def _get_params(self, *args, data: Tensor | None = None, **kwargs) -> Tensor:
        if data is None and args:
            data = args[0]

        if isinstance(self.pf, PF):
            inputs: dict = {}

            if data is not None:
                inputs["data"] = data

            log_p = _unwrap_symbol(self.pf(inputs))
        else:
            log_p = _unwrap_symbol(self.pf(data))

        return self._parametrise(log_p)

    def _parametrise(self, log_p: Tensor) -> Tensor:
        """Reshape flat PF output to logits per category, domain-checked."""
        log_p = log_p.view(*log_p.shape[:-1], self.dim, self.num_categories)
        log_p = self._apply_parametrisation(log_p)

        return self._standardize_params(log_p)

    @property
    def enumerable_domain(self) -> Tensor:
        return torch.arange(self.num_categories, device=self.device)

    def generate(self, num_samples: int, data: Tensor) -> Tensor:
        return self.sample(num_samples, data)

    def omni_compatible(self) -> bool:
        return False


class _AutoregressiveCategorical(_DataCategorical):
    """`num_steps` categorical steps of size `dim`, each conditioned on the previous.

    The net is called as `pf(steps, data)` (a `PF` gets `{"steps", "data"}`).
    `steps` is long `(*batch, num_steps, dim)`, with unsampled slots set to
    `num_categories`. It returns logits `(*batch, num_steps, dim, num_categories)`
    where step t depends only on steps before t.
    """

    def __init__(
        self,
        dim: int,
        num_categories: int,
        num_steps: int,
        pf: nn.Module,
        trainable: bool = True,
        parametrisation: str = "logit",
    ):
        assert num_steps >= 1
        super().__init__(
            dim * num_steps,
            num_categories,
            pf=pf,
            trainable=trainable,
            parametrisation=parametrisation,
        )

        self.step_dim = dim
        self.num_steps = num_steps

    def _get_params(self, *args, **kwargs) -> Tensor:
        raise NotImplementedError(
            "AutoregressiveCategorical has no step-free parameters; "
            "use sample() or log_likelihood()."
        )

    def _step_params(self, steps: Tensor, data=None) -> Tensor:
        if isinstance(self.pf, PF):
            inputs: dict = {"steps": steps}

            if data is not None:
                inputs["data"] = data

            log_p = _unwrap_symbol(self.pf(inputs))
        else:
            log_p = _unwrap_symbol(self.pf(steps, data))

        log_p = log_p.flatten(-3)
        return self._parametrise(log_p)

    def sample(self, num_samples: int, *args, data=None, **kwargs) -> Tensor:
        if data is None and args:
            data = args[0]

        batch = data.shape[:1] if isinstance(data, Tensor) else ()
        shape = (num_samples, *batch, self.num_steps, self.step_dim)

        steps = torch.full(
            shape, self.num_categories, dtype=torch.long, device=self.device
        )

        with torch.no_grad():
            for step in range(self.num_steps):
                params = self._step_params(steps, data=data)
                params = params.view(
                    *params.shape[:-2],
                    self.num_steps,
                    self.step_dim,
                    self.num_categories,
                )
                params = params[..., step, :, :]

                steps[..., step, :] = self._get_dist(params).sample()

        return steps.flatten(-2)

    def log_likelihood(self, x: Tensor, *args, data=None, **kwargs) -> Tensor:
        if data is None and args:
            data = args[0]

        steps = x.long().reshape(*x.shape[:-1], self.num_steps, self.step_dim)
        params = self._step_params(steps, data=data)

        return self._log_likelihood_fn(x, params)


class _ConditionalCategorical(ConditionalFamily, CategoricalPDF):
    def __init__(
        self,
        dim: int,
        num_categories: int,
        cpf: nn.Module | Tensor,
        parents: list[int] | list[str] | None = None,
        trainable: bool = True,
        parametrisation: str = "logit",
    ):
        assert num_categories > 1
        assert dim >= 1

        super().__init__(dim, cpf=cpf, parents=parents, trainable=trainable)
        self.num_categories = num_categories
        self.parametrisation = _validate_categorical_parametrisation(parametrisation)

    @property
    def enumerable_domain(self) -> Tensor:
        return torch.arange(self.num_categories, device=self.device)

    def _get_params(self, condition: list[Tensor], *args, data=None, **kwargs):
        if self.parent_indices is not None:
            condition = [condition[i] for i in self.parent_indices]

        if self.is_cpt:
            if data is not None:
                raise ValueError(
                    f"CPT-parametrised {type(self).__name__} does not support "
                    "data input. Use a nn.Module or PF subclass instead."
                )

            flat_cond = []
            for c in condition:
                c = c[0] if isinstance(c, list) else c
                flat_cond.append(c.long().squeeze(-1))

            batch_shape = flat_cond[0].shape

            log_p = self.cpf[tuple(flat_cond)]
            log_p = torch.log(log_p)
            log_p = log_p.view(*batch_shape, self.dim, self.num_categories)

            return self._standardize_params(log_p)
        elif isinstance(self.cpf, PF):
            log_p = self._build_inputs_dict(condition, data=data)
            log_p = self._call_cpf(log_p)
            log_p = log_p.view(*log_p.shape[:-1], self.dim, self.num_categories)
        else:
            log_p = _unwrap_symbol(self.cpf(recursive_concat(condition)))
            log_p = log_p.view(*log_p.shape[:-1], self.dim, self.num_categories)

        log_p = self._apply_parametrisation(log_p)
        return self._standardize_params(log_p)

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


class Categorical(_PlainCategorical):
    """Categorical distribution factory.

    Passing `num_steps` (with a network `pf`) builds the autoregressive variant.
    """

    def __new__(
        cls,
        *args,
        dim: int | None = None,
        num_categories: int | None = None,
        pf: Tensor | nn.Module | None = None,
        parents: list | None = None,
        trainable: bool = True,
        parametrisation: str = "logit",
        num_steps: int | None = None,
    ):
        name: str | None = None

        if args and isinstance(args[0], str):
            name = args[0]
            args = args[1:]

        if dim is None and args:
            dim, *args = args

        if num_categories is None and args:
            num_categories, *args = args

        if pf is None and args:
            pf, *args = args

        if args:
            raise TypeError(
                f"Categorical() got unexpected positional argument(s): {list(args)!r}. "
                "Pass parents/trainable as keyword arguments."
            )

        if dim is None:
            raise TypeError("Categorical() missing required argument: 'dim'")

        if num_categories is None:
            raise TypeError("Categorical() missing required argument: 'num_categories'")

        parents = _normalise_parents(parents, "Categorical", name)

        if parents is not None and pf is None:
            node_label = f"'{name}', " if name else ""
            raise ValueError(
                f"Categorical({node_label}dim={dim}, parents={parents!r}) has parents "
                f"but no pf=. Pass `pf=...` or remove `parents=`."
            )

        if num_steps is not None:
            if pf is None or isinstance(pf, Tensor) or parents is not None:
                raise ValueError("num_steps needs a network pf= and no parents=.")

            instance = _AutoregressiveCategorical(
                dim,
                num_categories,
                num_steps,
                pf,
                trainable=trainable,
                parametrisation=parametrisation,
            )

            if name is not None:
                _apply_cm_registration(instance, name, parents, "Categorical")
        elif isinstance(pf, Tensor) and parents is not None:
            instance = _ConditionalCategorical(
                dim,
                num_categories=num_categories,
                cpf=pf,
                parents=parents,
                trainable=trainable,
                parametrisation=parametrisation,
            )

            if name is not None:
                _apply_cm_registration(instance, name, parents, "Categorical")
        elif isinstance(pf, Tensor):
            instance = super().__new__(cls)

            if name is not None:
                object.__setattr__(instance, "_cm_pending", (name, parents))
        elif pf is not None and parents is not None:
            instance = _ConditionalCategorical(
                dim,
                num_categories=num_categories,
                cpf=pf,
                parents=parents,
                trainable=trainable,
                parametrisation=parametrisation,
            )

            if name is not None:
                _apply_cm_registration(instance, name, parents, "Categorical")
        elif pf is not None:
            instance = _DataCategorical(
                dim,
                num_categories=num_categories,
                pf=pf,
                trainable=trainable,
                parametrisation=parametrisation,
            )

            if name is not None:
                _apply_cm_registration(instance, name, parents, "Categorical")
        else:
            instance = super().__new__(cls)

            if name is not None:
                object.__setattr__(instance, "_cm_pending", (name, parents))

        return instance

    def __init__(
        self,
        *args,
        dim: int | None = None,
        num_categories: int | None = None,
        pf: Tensor | nn.Module | None = None,
        parents: list | None = None,
        trainable: bool = True,
        parametrisation: str = "logit",
    ):
        if type(self) is not Categorical:
            return

        if args and isinstance(args[0], str):
            args = args[1:]

        if dim is None and args:
            dim, *args = args

        if num_categories is None and args:
            num_categories, *args = args

        if pf is None and args:
            pf, *args = args

        super().__init__(
            dim,
            num_categories=num_categories,
            pf=pf if isinstance(pf, Tensor) else None,
            trainable=trainable,
            parametrisation=parametrisation,
        )
        pending = self.__dict__.pop("_cm_pending", None)

        if pending is not None:
            _apply_cm_registration(self, pending[0], pending[1], "Categorical")


# Public names for the conditional and data-dependent implementations
ConditionalCategorical = _ConditionalCategorical
DataCategorical = _DataCategorical
AutoregressiveCategorical = _AutoregressiveCategorical
