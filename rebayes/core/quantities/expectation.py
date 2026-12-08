from types import EllipsisType
from typing import Any, Callable

from torch import Tensor

from rebayes.core.algebras import SumProduct
from rebayes.core.quantities.base import Aggregation
from rebayes.core.strategies import Strategy
from rebayes.families.base import DistributionFamily


class Expectation(Aggregation):
    """The expectation of a quantity over a distribution, computed by a strategy.

    ``variables`` selects which of the distribution's variables to aggregate over, as in
    :class:`~rebayes.core.quantities.base.Aggregation`. The default ``None`` aggregates
    all of them. A list gives a partial expectation, with the other variables arriving
    through ``given_variables``, as in a nested expectation.
    """

    def __init__(
        self,
        distribution: DistributionFamily,
        quantity: Callable[[Tensor], Tensor],
        strategy: Strategy,
        variables: list[str] | EllipsisType | None = None,
    ):
        super().__init__(quantity, SumProduct, strategy, variables=variables)
        self.distribution = distribution

    def forward(
        self,
        batch: Any = None,
        batch_id: int | None = None,
        space: str = "log",
        **kwargs: Any,
    ) -> Tensor:
        kwargs.update({"proposal": self.distribution})
        return super().forward(batch, batch_id, space, **kwargs)
