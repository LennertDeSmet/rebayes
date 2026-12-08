from __future__ import annotations

from torch import Tensor

from rebayes.core.algebras.bimonoid import Bimonoid
from rebayes.core.algebras.domain import Bools, Domain, UnitInterval
from rebayes.core.algebras.monoid import (
    BoundedSumMonoid,
    LukasiewiczAndMonoid,
    MaxMonoid,
    MinMonoid,
    Monoid,
    ProbabilisticOrMonoid,
    ProductMonoid,
)
from rebayes.core.algebras.operation import Negate, Operation


class ComplementedBimonoid(Bimonoid):
    """A bimonoid with a negation, forming a De Morgan triple that gives a logic.

    `times` is the t-norm (∧), `plus` the t-conorm (∨) and `negate` the
    negation (¬). `zero` is bottom and `one` is top.
    """

    def __init__(
        self,
        name: str,
        domain: Domain,
        plus: Monoid,
        times: Monoid,
        negation: Operation,
        *,
        distributive: bool,
    ):
        super().__init__(name, domain, plus, times, distributive=distributive)
        self.negation = negation

    def negate(
        self,
        x: Tensor,
        space: str = "log",
        validate: bool = True,
    ) -> Tensor:
        if validate:
            self.check(x, space, op="not")

        out = self.negation.apply(x, space=space)
        return out.to(x.dtype)


BooleanAlgebra = ComplementedBimonoid(
    "Boolean",
    Bools,
    BoundedSumMonoid,
    ProductMonoid,
    Negate(),
    distributive=True,
)
ProductAlgebra = ComplementedBimonoid(
    "Product",
    UnitInterval,
    ProbabilisticOrMonoid,
    ProductMonoid,
    Negate(),
    distributive=False,
)
LukasiewiczAlgebra = ComplementedBimonoid(
    "Lukasiewicz",
    UnitInterval,
    BoundedSumMonoid,
    LukasiewiczAndMonoid,
    Negate(),
    distributive=False,
)
GodelAlgebra = ComplementedBimonoid(
    "Godel",
    UnitInterval,
    MaxMonoid,
    MinMonoid,
    Negate(),
    distributive=True,
)
