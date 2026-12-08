from __future__ import annotations

import warnings
from contextvars import ContextVar

import torch
from torch import Tensor

from rebayes.core.algebras import Algebra, DiscreteSet, UnitInterval

from .relaxation import Relaxation, floor_violations
from .symbol import SymbolTensor, _split_names

RelaxationLike = float | Relaxation

_RELAXATION: ContextVar[RelaxationLike | None] = ContextVar(
    "rebayes_formal_relaxation", default=None
)


class relaxation_scope:
    """Set the ambient relaxation that relaxable systems such as ``Booleans`` read.

    ``FormalSystem.symbol`` reads ε from this scope. A ``Relay`` opens it around
    every PF call with the ε set by ``Relay.relax``.
    """

    def __init__(self, relaxation: RelaxationLike | None):
        self.relaxation = relaxation

    def __enter__(self) -> "relaxation_scope":
        self._token = _RELAXATION.set(self.relaxation)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        _RELAXATION.reset(self._token)


class FormalSystem:
    """A formal language: ``symbol_cls`` gives the syntax and ``algebra`` the semantics.

    Raw tensors enter the system through :meth:`symbol`. Distribution families
    unwrap a symbol returned by a PF back into a tensor.
    """

    def __init__(
        self,
        name: str,
        algebra: Algebra,
        symbol_cls: type[SymbolTensor],
        relaxable: bool = False,
    ) -> None:
        if not isinstance(algebra, symbol_cls.algebra_type):
            raise TypeError(
                f"{symbol_cls.__name__} needs a {symbol_cls.algebra_type.__name__}; "
                f"the algebra of {name!r} is a {type(algebra).__name__}."
            )

        self.name = name
        self.algebra = algebra
        self.symbol_cls = symbol_cls
        self.relaxable = relaxable
        self._warned_exact = False

    def __repr__(self) -> str:
        return self.name

    def _effective_relaxation(self) -> RelaxationLike | None:
        """Read this system's relaxation from the ambient scope."""
        if self.relaxable:
            return _RELAXATION.get()

        return None

    def symbol(
        self, x: Tensor | SymbolTensor, space: str = "nat", name: str | None = None
    ) -> SymbolTensor:
        """Wrap ``x`` in this system's symbol class.

        Raw tensors are checked against the algebra's domain in ``space``.
        Under an active :class:`relaxation_scope` the domain is the unit interval
        and the symbol moves to log space with violations floored.
        A boolean tensor becomes the algebra's ``one`` and ``zero``.

        Args:
            x: Raw tensor or an existing symbol.
            space: Space of ``x``, ``"nat"`` or ``"log"``.
            name: Names for the trailing axes. Leading axes stay anonymous batch axes.
        """
        names = None if name is None else _split_names(name)

        if isinstance(x, SymbolTensor):
            if x.algebra is not self.algebra:
                raise TypeError(
                    f"cannot re-enter a {x.algebra.name!r} symbol via "
                    f"{self.name}.symbol."
                )

            if names is None or names == x.names:
                return x

            if x.names is None:
                return self.symbol_cls(
                    x.tensor, x.algebra, x.space, x.relaxation, names
                )

            raise ValueError(
                f"symbol already has names {x.names}; use `.rearrange` to change them."
            )

        if (
            not self.relaxable
            and _RELAXATION.get() is not None
            and isinstance(self.algebra.domain, DiscreteSet)
            and not self._warned_exact
        ):
            self._warned_exact = True
            warnings.warn(
                f"{self.name} is not relaxable and stays exact under "
                "relaxation_scope; its symbols may yield -inf/NaN.",
                UserWarning,
                stacklevel=2,
            )

        if x.dtype == torch.bool:
            one = self.algebra.one(space)
            one = one.to(x.device)
            zero = self.algebra.zero(space)
            zero = zero.to(x.device)

            x = torch.where(x, one, zero)

        relaxation = self._effective_relaxation()

        if relaxation is None:
            self.algebra.check(x, space, op="symbol")
            return self.symbol_cls(x, self.algebra, space, names=names)

        UnitInterval.check(x, op="symbol", space=space)

        if space == "nat":
            x = x.float()
            x = x.clamp(0.0, 1.0)
            x = x.log()

        x = floor_violations(x, relaxation)
        return self.symbol_cls(x, self.algebra, "log", relaxation, names)
