import torch
from torch import Tensor

from rebayes.core.algebras.algebra import Algebra
from rebayes.core.algebras.domain import Domain, NonNegativeReals, UnitInterval
from rebayes.core.algebras.operation import (
    BoundedSum,
    LukasiewiczAnd,
    Max,
    Min,
    Operation,
    ProbabilisticOr,
    Product,
    Sum,
)


class Monoid(Algebra):
    """A single associative binary operation with an identity element."""

    def __init__(
        self,
        operation: Operation,
        identity: Tensor,
        name: str | None = None,
        domain: Domain | None = None,
        invertible: bool = False,
    ):
        super().__init__(name=name, domain=domain)
        self.op = operation
        self.unit = identity
        self.invertible = invertible

    def operation(
        self, tensors: Tensor, dim: int = 0, space: str = "log", keepdim: bool = False
    ) -> Tensor:
        """Apply the monoid operation to a list of tensors."""
        return self.op.apply(tensors, dim, space, keepdim)

    def identity(self, space: str = "log") -> Tensor:
        """Return the identity element of the monoid."""
        return torch.log(self.unit) if space == "log" else self.unit


# The carrier is the non-negative reals, so 0, not -inf, is the identity for max.
SumMonoid = Monoid(Sum(), torch.tensor(0.0), name="SumMonoid", domain=NonNegativeReals)
ProductMonoid = Monoid(
    Product(),
    torch.tensor(1.0),
    name="ProductMonoid",
    domain=NonNegativeReals,
    invertible=True,
)
MaxMonoid = Monoid(Max(), torch.tensor(0.0), name="MaxMonoid", domain=NonNegativeReals)

BoundedSumMonoid = Monoid(
    BoundedSum(), torch.tensor(0.0), name="BoundedSumMonoid", domain=UnitInterval
)
ProbabilisticOrMonoid = Monoid(
    ProbabilisticOr(),
    torch.tensor(0.0),
    name="ProbabilisticOrMonoid",
    domain=UnitInterval,
)
LukasiewiczAndMonoid = Monoid(
    LukasiewiczAnd(),
    torch.tensor(1.0),
    name="LukasiewiczAndMonoid",
    domain=UnitInterval,
)
MinMonoid = Monoid(Min(), torch.tensor(1.0), name="MinMonoid", domain=UnitInterval)
