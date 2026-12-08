from typing import Callable

import einops as E
import torch
from torch import Tensor

from rebayes.core.algebras import Bimonoid
from rebayes.core.quantities import Quantity
from rebayes.core.quantities.utils import (
    get_dims,
    get_domain,
    get_evaluations,
    get_first_value,
    get_relay,
    get_variables,
)
from rebayes.core.strategies._shape import broadcast_configurations, broadcast_given
from rebayes.core.strategies.strategy import Strategy


class Analytic(Strategy):
    def get_configurations(
        self,
        quantity: Callable[[Tensor], Tensor],
        variables: list[str],
    ) -> Tensor:
        dims = get_dims(quantity)
        domains = get_domain(quantity)

        configurations = []
        for v in variables:
            configurations += [domains[v]] * dims[v]

        configurations = torch.meshgrid(*configurations, indexing="ij")
        configurations = torch.stack(configurations, dim=-1)
        configurations = configurations.to(torch.float32)
        configurations = E.rearrange(configurations, "... dim -> (...) 1 dim")

        out = {}
        idx = 0
        for v in variables:
            out[v] = configurations[..., idx : idx + dims[v]]
            idx += dims[v]

        return out

    def _num_configurations(self, configurations: dict[str, Tensor]) -> int:
        return get_first_value(configurations).shape[0]

    def _split_deterministic(
        self,
        quantity: Callable[[Tensor], Tensor],
        variables: list[str],
        given_variables: dict[str, Tensor] | None,
    ) -> tuple[list[str], list[tuple[str, object, list[str]]]]:
        """Split aggregation variables into enumerated and computed ones.

        A deterministic node, such as a ``Constraint``, is computed by the relay
        instead of enumerated once all its parents are given, observed, enumerated or
        already computed.
        """
        relay = get_relay(quantity)

        if relay is None:
            return list(variables), []

        def is_deterministic(v: str) -> bool:
            if v not in relay._nodes:
                return False

            node = relay._nodes[v]
            return bool(getattr(node, "deterministic", False))

        observed: set[str] = set()

        if isinstance(quantity, Quantity):
            for evaluation_variables, _ in get_evaluations(quantity):
                observed |= set(evaluation_variables)

        free = [v for v in variables if not is_deterministic(v)]
        pending = [v for v in variables if is_deterministic(v)]

        available = set(given_variables or {}) | set(free) | observed

        ordered: list[tuple[str, object, list[str]]] = []
        progress = True
        while pending and progress:
            progress = False
            for v in list(pending):
                parents = relay._parents[v]

                if all(p in available for p in parents):
                    ordered.append((v, relay._nodes[v], parents))
                    available.add(v)
                    pending.remove(v)
                    progress = True

        free = free + pending
        return free, ordered

    def forward(
        self,
        quantity: Callable[[Tensor], Tensor],
        bimonoid: Bimonoid,
        batch: Tensor | None,
        batch_id: int | None,
        aggregation_variables: list[str] | None = None,
        given_variables: dict[str, Tensor] | None = None,
        space: str = "log",
        **kwargs,
    ) -> Tensor:
        if aggregation_variables is not None:
            from rebayes.families import Relay

            assert isinstance(quantity, (Quantity, Relay))
            assert all(v in get_variables(quantity) for v in aggregation_variables)
        else:
            raise ValueError(
                "Analytic strategy not defined for non-quantities without domain."
            )

        if given_variables is not None:
            assert not any(v in given_variables.keys() for v in aggregation_variables)

        free_variables, deterministic = self._split_deterministic(
            quantity, aggregation_variables, given_variables
        )

        if not free_variables:
            # Every aggregated variable is computed, so there is one configuration.
            given_variables = given_variables or {}
            out = (
                quantity(batch, given_variables=given_variables, space=space, **kwargs)
                if isinstance(quantity, Quantity)
                else quantity(data=batch, x=given_variables, space=space, **kwargs)
            )
            out = bimonoid.lift(out.unsqueeze(0), {}, distinct=True)

            return bimonoid.oplus(out, dim=0, space=space)

        configurations = self.get_configurations(quantity, free_variables)

        if given_variables is not None:
            configurations = broadcast_configurations(
                configurations, given_variables, slice(None, -2)
            )
            given_variables = broadcast_given(
                given_variables, self._num_configurations(configurations)
            )
            given_variables = {**given_variables, **configurations}
        else:
            given_variables = configurations

        out = (
            quantity(batch, given_variables=given_variables, space=space, **kwargs)
            if isinstance(quantity, Quantity)
            else quantity(data=batch, x=given_variables, space=space, **kwargs)
        )

        out = bimonoid.lift(out, configurations, distinct=True)
        out = bimonoid.oplus(out, dim=0, space=space)

        return out
