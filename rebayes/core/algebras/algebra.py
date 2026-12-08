from __future__ import annotations

from torch import Tensor

from rebayes.core.algebras.domain import Domain


class Algebra:
    """A named domain with named operations on it.

    Subclasses choose the operations: ``Monoid`` has one associative operation and
    ``Bimonoid`` the semiring ``oplus``/``otimes``. Shipped algebras are
    module-level instances such as ``BooleanAlgebra`` and ``SumProduct``.
    """

    name: str = "Algebra"
    domain: Domain | None = None

    def __init__(self, name: str | None = None, domain: Domain | None = None):
        if name is not None:
            self.name = name

        if domain is not None:
            self.domain = domain

    def check(self, values: Tensor, space: str, *, op: str | None = None) -> None:
        """Raise unless ``values`` lie in the domain.

        Raises:
            ValueError: If the algebra has no domain.
            DomainError: If some value lies outside the domain.
        """
        if self.domain is None:
            raise ValueError(f"Algebra {self.name!r} has no domain to check against")

        self.domain.check(values, op=op, space=space)
