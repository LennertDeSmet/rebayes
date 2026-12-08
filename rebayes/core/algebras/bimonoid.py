from typing import Any

import torch
from torch import Tensor

from rebayes.core.algebras.algebra import Algebra
from rebayes.core.algebras.domain import Domain, NonNegativeReals
from rebayes.core.algebras.monoid import (
    MaxMonoid,
    Monoid,
    ProductMonoid,
    SumMonoid,
)


def _align(weight: Tensor, carrier: Tensor) -> Tensor:
    """Give `weight` the shape of `carrier` by appending axes."""
    while weight.dim() < carrier.dim():
        weight = weight.unsqueeze(-1)

    return weight.expand_as(carrier)


class Bimonoid(Algebra):
    """Two annihilating monoids, ``oplus`` and ``otimes``, over the same domain.

    The domain is not enforced by the operations. Check it at a boundary.
    ``distributive`` marks whether ``otimes`` distributes over ``oplus``.
    """

    def __init__(
        self,
        name: str,
        domain: Domain,
        plus: Monoid,
        times: Monoid,
        *,
        distributive: bool,
    ):
        super().__init__(name=name, domain=domain)
        self.plus = plus
        self.times = times
        self.distributive = distributive

    def __repr__(self) -> str:
        return self.name

    def oplus(
        self, tensors: Any, dim: int = 0, space: str = "log", keepdim: bool = False
    ) -> Any:
        return self.plus.operation(tensors, dim, space, keepdim)

    def otimes(
        self, tensors: Any, dim: int = 0, space: str = "log", keepdim: bool = False
    ) -> Any:
        out = self.times.operation(tensors, dim, space, keepdim)

        if self.domain is not None and self.domain.bounded:
            return out

        # Enforce absorption: zero times an unbounded value would otherwise give NaN.
        zero = self.zero(space).to(out)
        absorbed = (tensors == zero).any(dim=dim, keepdim=keepdim)

        return torch.where(absorbed, zero, out)

    def zero(self, space: str = "log") -> Any:
        """Return the zero element of the bimonoid."""
        return self.plus.identity(space)

    def one(self, space: str = "log") -> Any:
        """Return the one element of the bimonoid."""
        return self.times.identity(space)

    def lift(
        self,
        values: Tensor,
        candidates: dict[str, Tensor] | None = None,
        distinct: bool = False,
    ) -> Any:
        """Annotate `values` with the candidates they were computed at.

        Args:
            values: the weights, with the aggregated axis first.
            candidates: the partial assignment behind each weight.
            distinct: caller's certificate that no two candidates coincide.
        """
        return values

    def scale(self, carrier: Any, weight: Tensor, space: str = "log") -> Any:
        """Act on `carrier` with a weight, broadcasting the weight over it."""
        weight = _align(weight, carrier)
        return self.otimes(torch.stack([carrier, weight], dim=0), dim=0, space=space)

    def oslash(self, a: Tensor, b: Tensor, space: str = "log") -> Tensor:
        """Divide `a` by `b`: multiply `a` by the inverse of `b`."""
        if not self.times.invertible:
            raise ValueError(
                f"{self.name} divides through the inverse of its times monoid, "
                "which is not invertible; use SumProduct or MaxProduct."
            )

        inverse = self.times.op.invert(b, space)
        a, inverse = torch.broadcast_tensors(a, inverse)
        return self.otimes(torch.stack([a, inverse], dim=0), dim=0, space=space)


SumProduct = Bimonoid(
    "SumProduct",
    NonNegativeReals,
    SumMonoid,
    ProductMonoid,
    distributive=True,
)
MaxProduct = Bimonoid(
    "MaxProduct",
    NonNegativeReals,
    MaxMonoid,
    ProductMonoid,
    distributive=True,
)
