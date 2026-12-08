"""Deterministic constraint nodes over a formal system's finite carrier.

A {0, 1} carrier gives a conditional Bernoulli that outputs hard truth values,
or soft degrees in [ε, 1] under a relaxed ``Relay``. A larger carrier gives a
Categorical over the carrier indices. Strategies compute either node from its
parents instead of enumerating it.
"""

from __future__ import annotations

from typing import Any, Callable

import torch
from torch import Tensor
from torch.nn import Module

from rebayes.core.algebras import DiscreteSet
from rebayes.core.utils import log1mexp
from rebayes.families.base import (
    PF,
    _apply_cm_registration,
    _as_pf,
    _normalise_parents,
)
from rebayes.families.bernoulli import _ConditionalBernoulli
from rebayes.families.categorical import _ConditionalCategorical
from rebayes.formal import Booleans
from rebayes.formal.symbol import SymbolTensor
from rebayes.formal.system import FormalSystem

__all__ = ["Constraint"]


class _ConstraintPF(PF):
    """Runs a constraint PF and yields its truth value as a float tensor."""

    def __init__(self, inner: Module, system: FormalSystem):
        super().__init__()
        self.inner = inner
        self.system = system

    def forward(self, inputs: dict[str, Any]) -> Tensor | SymbolTensor:
        out = self.inner(inputs)

        if isinstance(out, SymbolTensor):
            if out.algebra is not self.system.algebra:
                raise TypeError(
                    f"Constraint declared over {self.system} but its PF returned a "
                    f"{out.algebra.name} symbol. A constraint needs a finite system "
                    "passed as `system=`; use `Delta` for a deterministic node over "
                    "a non-finite (e.g. fuzzy) system."
                )

            return type(out)(
                out.tensor.float(), out.algebra, out.space, out.relaxation, out.names
            )

        return out.float()


class _ConstraintBernoulli(_ConditionalBernoulli):
    """Bernoulli whose probability, and sample, is the constraint's truth value."""

    def _apply_parametrisation(self, parameters: Tensor) -> Tensor:
        self.parametrisation = "log_prob" if self.output_space == "log" else "prob"
        return super()._apply_parametrisation(parameters)

    def _sample_fn(self, num_samples: int, params: Tensor) -> Tensor:
        surrogate = params if self.output_space == "log" else params.exp()
        sample_shape = (num_samples,) + params.shape

        return surrogate.expand(sample_shape).clone()

    def _log_likelihood_fn(self, x: Tensor, params: Tensor) -> Tensor:
        """Score hard 0/1 entries as observations. Soft entries contribute nothing."""
        params = params.unsqueeze(-1)
        x, params = self._standardize_input(x, params)
        params = params.squeeze(-1)

        hard = (x == 0) | (x == 1)
        x = torch.where(hard, x, torch.zeros_like(x))
        observed_true = x == 1

        placeholder = torch.full_like(params, -1.0)

        false_params = torch.where(observed_true, placeholder, params)
        false_params = torch.where(hard, false_params, placeholder)
        true_params = torch.where(hard, params, placeholder)

        term = torch.where(observed_true, true_params, log1mexp(false_params))
        term = torch.where(hard, term, torch.zeros_like(term))
        return term.sum(dim=-1)


class _ConstraintCategorical(_ConditionalCategorical):
    """Deterministic Categorical whose values index the system's finite domain."""

    def __init__(self, dim: int, system: FormalSystem, cpf: Module, parents):
        carrier = system.algebra.domain.values
        super().__init__(
            dim,
            num_categories=len(carrier),
            cpf=cpf,
            parents=parents,
            trainable=False,
            parametrisation="logit",
        )

        self.register_buffer(
            "carrier",
            torch.tensor(carrier, dtype=torch.get_default_dtype()),
            persistent=False,
        )

        self.deterministic = True

    def _call_cpf(self, inputs: dict) -> Tensor:
        """Return one-hot logits (0 / -inf) on the carrier index of the PF output."""
        values = super()._call_cpf(inputs)

        distance = (values.unsqueeze(-1) - self.carrier).abs()
        index = distance.argmin(-1)

        one_hot = torch.nn.functional.one_hot(index, self.num_categories)
        logits = one_hot.float().log()

        return logits.flatten(-2)

    def _record_output(self, out: Any) -> None:
        """Keep the PF output in nat, the space the carrier lookup reads."""
        super()._record_output(out)
        self.output_space = "nat"

    def _sample_fn(self, num_samples: int, params: Tensor) -> Tensor:
        index = params.argmax(-1)
        sample_shape = (num_samples,) + index.shape

        return index.expand(sample_shape).clone()

    def _symbol_value(self, value: Tensor) -> Tensor:
        return self.carrier[value.long()]


def Constraint(
    *args,
    pf: Module | Callable[..., Tensor] | None = None,
    dim: int | None = None,
    parents: list | None = None,
    system: FormalSystem = Booleans,
):
    """Create a deterministic constraint node over a formal system's finite carrier.

    A {0, 1} carrier gives a non-trainable Bernoulli whose samples are truth
    degrees. A larger carrier gives a deterministic Categorical whose value is
    the sorted carrier index.

    Constraints are written exactly. ``Relay.relax(ε)`` relaxes relaxable
    systems such as Booleans. A constraint PF must not cast the dtype of its
    parent values.

    Args:
        *args: Optional leading name, then optionally ``pf`` and ``dim``.
        pf: Constraint function. A plain callable is bound by parameter name.
        dim: Output dimension of the constraint.
        parents: Parent variables the constraint reads.
        system: System of the output. Its ``relaxable`` flag decides relaxation.
    """
    name: str | None = None

    if args and isinstance(args[0], str):
        name, *args = args

    if pf is None and args:
        pf, *args = args

    if dim is None and args:
        dim, *args = args

    if args:
        raise TypeError(
            f"Constraint() got unexpected positional argument(s): {list(args)!r}."
        )

    if pf is None or dim is None or parents is None:
        raise TypeError("Constraint() requires pf=, dim= and parents=.")

    parents = _normalise_parents(parents, "Constraint", name)
    pf = _as_pf(pf)

    domain = system.algebra.domain

    if not isinstance(domain, DiscreteSet):
        raise TypeError(
            f"Constraint needs a finite system, but {system} has domain {domain!r}. "
            f"Use `Delta` for a deterministic node over {system}."
        )

    cpf = _ConstraintPF(pf, system)

    if domain.values == (0, 1):
        instance = _ConstraintBernoulli(
            dim,
            cpf=cpf,
            parents=parents,
            trainable=False,
            parametrisation="prob",
        )
        instance.deterministic = True
    else:
        instance = _ConstraintCategorical(dim, system, cpf=cpf, parents=parents)

    instance.output_system = system

    if name is not None:
        _apply_cm_registration(instance, name, parents, "Constraint")

    return instance
