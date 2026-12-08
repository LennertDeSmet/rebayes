"""Composite query quantities: ``Conditional`` and ``TopK``.

``Conditional`` conditions a quantity on ``given`` and leaves the other variables open.
Marginal and argmax queries are an ``Evaluation`` followed by an ``Aggregation``;
``TopK`` is that aggregation over the ``Free`` bimonoid.
"""

from __future__ import annotations

from types import EllipsisType
from typing import TYPE_CHECKING, Any, Callable

from torch import Tensor

from rebayes.core.algebras import Bimonoid, Free, SumProduct
from rebayes.core.quantities.base import (
    Aggregation,
    Evaluation,
    Quantity,
    ValueLike,
)

if TYPE_CHECKING:
    from rebayes.core.strategies import Strategy


class Conditional(Quantity):
    """The open quantity Q(. | given): Q at `given` over its aggregate on the rest.

    Args:
        quantity: The quantity to condition.
        given: The condition, non-empty.
        strategy: How to aggregate the normaliser.
        bimonoid: Aggregation algebra. It needs a multiplicative inverse.

    Raises:
        ValueError: If `given` is empty or `bimonoid` has no multiplicative inverse.
    """

    def __init__(
        self,
        quantity: Quantity,
        given: dict[str, ValueLike],
        strategy: "Strategy",
        bimonoid: Bimonoid = SumProduct,
    ):
        super().__init__()

        if not given:
            raise ValueError(
                "Conditional requires a non-empty condition: without a given "
                "condition there is no output. For joint queries use "
                "Evaluation."
            )

        if isinstance(bimonoid, Free) or not bimonoid.times.invertible:
            raise ValueError(
                f"Conditional divides out the normaliser, but {bimonoid.name} has "
                "no multiplicative inverse; use SumProduct or MaxProduct."
            )

        from rebayes.core.quantities.utils import (
            get_evaluations,
            get_modelled_variables,
        )

        bound = set(given)
        for variables, _ in get_evaluations(quantity):
            bound.update(variables)

        modelled = get_modelled_variables(quantity)
        self.rest = list(dict.fromkeys(v for v in modelled if v not in bound))
        self.bimonoid = bimonoid

        self.inner = Evaluation(quantity, given)
        self.denominator = Aggregation(
            self.inner, bimonoid, strategy, variables=self.rest
        )

    def forward(
        self,
        batch: Any = None,
        batch_id: int | None = None,
        space: str = "log",
        **kwargs: Any,
    ) -> Tensor:
        numerator = self.inner(batch, batch_id, space=space, **kwargs)

        outer = kwargs.get("given_variables")
        if isinstance(outer, dict):
            kept = {k: v for k, v in outer.items() if k not in self.rest}
            kwargs = {**kwargs, "given_variables": kept or None}

        denominator = self.denominator(batch, batch_id, space=space, **kwargs)

        return self.bimonoid.oslash(numerator, denominator, space)


class TopK(Aggregation):
    """The `k` best assignments of `variables`, with the weight of each.

    An `Aggregation` over `Free(bimonoid, k)`, which returns a `Span` rather
    than a scalar. `bimonoid` says what "best" ranks by: `SumProduct` ranks an
    assignment by the mass it carries, `MaxProduct` by its best completion.
    `k=1` under `MaxProduct` is the argmax, keeping its weight.

    Args:
        quantity: The quantity to rank.
        variables: Names to rank over, or `...` for the unbound rest.
        strategy: How to reach the assignments. `Analytic` visits all of them;
            `MC` and `SNIS` visit a sampled subset, so the table is an estimate.
        k: Rows to keep. `None` keeps the whole support.
        bimonoid: The weight algebra, `SumProduct` by default.
    """

    def __init__(
        self,
        quantity: Callable[[Tensor], Tensor] | Quantity,
        variables: list[str] | EllipsisType | None,
        strategy: "Strategy",
        k: int | None = 1,
        bimonoid: Bimonoid = SumProduct,
    ):
        super().__init__(quantity, Free(bimonoid, k), strategy, variables)
