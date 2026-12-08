from typing import Any

from torch import Tensor

from rebayes.core.quantities.atomic import AtomicQuantity
from rebayes.families.base import DistributionFamily


class MLE(AtomicQuantity):
    """The negative mean log-likelihood of a distribution given data."""

    def __init__(
        self,
        distribution: DistributionFamily,
    ):
        super().__init__(distribution.log_likelihood)
        self.distribution = distribution

    def forward(
        self,
        batch: Any = None,
        batch_id: int | None = None,
        **kwargs: Any,
    ) -> Tensor:
        ll = super().forward(batch, batch_id, **kwargs)
        return -ll.mean()
