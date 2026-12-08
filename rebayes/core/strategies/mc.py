from typing import Any, Callable

import torch
from torch import Tensor

from rebayes.core.algebras import Bimonoid
from rebayes.core.quantities import Quantity
from rebayes.core.quantities.utils import get_variables
from rebayes.core.strategies._shape import broadcast_configurations, broadcast_given
from rebayes.core.strategies.strategy import Strategy
from rebayes.core.strategies.utils import (
    indecater,
    indecater_plus,
    pathwise,
    reinforce,
    reject_span,
    rloo,
    weighted_expectation,
)
from rebayes.families.base import DistributionFamily


def _splice(gradient: Tensor, expectation: Tensor) -> Tensor:
    """Return the expectation's value with the gradient's gradient.

    ``gradient - gradient.detach()`` is only defined for finite expectations, so an
    infinite expectation without gradient is returned alone, elementwise.
    """
    valid = torch.isfinite(expectation) & torch.isfinite(gradient)
    gradient = torch.where(valid, gradient, torch.zeros_like(gradient))

    return gradient - gradient.detach() + expectation.detach()


class MC(Strategy):
    def __init__(
        self,
        num_samples: int = 100,
        proposal: DistributionFamily | None = None,
        gradient_estimator: str = "rloo",
    ):
        assert num_samples > 0
        assert gradient_estimator in [
            "rloo",
            "reinforce",
            "indecater",
            "indecater+",
            "pathwise",
        ]

        super().__init__()
        self.num_samples = num_samples
        self.gradient_estimator = gradient_estimator
        self.proposal = proposal

    def gradient(
        self,
        samples: Tensor,
        quantity: Callable[[Tensor], Tensor],
        log_p: Tensor,
        **kwargs,
    ) -> Tensor:
        if self.gradient_estimator == "rloo":
            return rloo(samples, quantity, log_p, **kwargs)
        elif self.gradient_estimator == "reinforce":
            return reinforce(samples, quantity, log_p, **kwargs)
        elif self.gradient_estimator == "indecater":
            return indecater(samples, quantity, log_p, **kwargs)
        elif self.gradient_estimator == "indecater+":
            return indecater_plus(samples, quantity, log_p, **kwargs)
        elif self.gradient_estimator == "pathwise":
            return pathwise(samples, quantity, log_p, **kwargs)
        else:
            raise ValueError(f"Unknown gradient: {self.gradient_estimator}")

    def _draw_and_prepare_samples(
        self,
        batch: Any,
        aggregation_variables: list[str] | None = None,
        given_variables: dict[str, Tensor] | None = None,
    ) -> tuple[dict[str, Tensor], dict[str, Tensor], dict[str, Tensor]]:
        """Draw from the proposal and shape the draw.

        Args:
            batch: The data mini-batch passed to the proposal's ``sample``.
            aggregation_variables: Variables to aggregate over, or ``None`` for all.
            given_variables: Variables kept fixed, broadcast to the sample dimension.

        Returns:
            The aggregated variables, the dictionary a quantity is evaluated at, and the
            whole draw. Only the whole draw is ancestrally closed, so the proposal's own
            density is read off it.
        """
        drawn = self.proposal.sample(self.num_samples, data=batch, as_dict=True)
        drawn = {
            name: value.unsqueeze(-2) if batch is None else value
            for name, value in drawn.items()
        }

        if aggregation_variables is None:
            return drawn, drawn, drawn

        drawn = broadcast_configurations(drawn, given_variables, slice(None, -2))
        samples = {name: drawn[name] for name in aggregation_variables}

        expanded_given = (
            broadcast_given(given_variables, self.num_samples)
            if given_variables is not None
            else {}
        )
        return samples, {**expanded_given, **samples}, drawn

    @staticmethod
    def _evaluate_quantity(
        quantity: Callable[[Tensor], Tensor],
        batch: Any,
        given_variables: dict[str, Tensor],
        space: str,
        **kwargs: Any,
    ) -> Tensor:
        """Evaluate a quantity or relay at the given variables."""
        if isinstance(quantity, Quantity):
            return quantity(
                batch, given_variables=given_variables, space=space, **kwargs
            )

        return quantity(data=batch, x=given_variables, space=space, **kwargs)

    def _global_forward(
        self,
        quantity: Quantity,
        bimonoid: Bimonoid,
        batch: Tensor | None,
        batch_id: int | None,
        space: str,
        **kwargs,
    ) -> Tensor:
        from rebayes.families.relay import Relay

        assert not isinstance(quantity, Relay)
        reject_span(bimonoid, "A global MC aggregation")

        samples = self.proposal.sample(self.num_samples, data=batch)
        samples = samples.unsqueeze(-2) if batch is None else samples

        log_q = self.proposal.log_likelihood(samples, data=batch)
        n = torch.ones_like(log_q) * self.num_samples

        expectation = quantity(batch, space=space, given_variables=samples, **kwargs)
        expectation = weighted_expectation(expectation, log_q, n, bimonoid, space)

        gradient = self.gradient(
            samples,
            quantity,
            log_q,
            batch=batch,
            bimonoid=bimonoid,
            proposal=self.proposal,
            num_samples=self.num_samples,
        )
        gradient = gradient / expectation if space == "log" else gradient

        out = _splice(gradient, expectation)
        out = out.mean()

        return out

    def _expectation_forward(
        self,
        quantity: Quantity,
        bimonoid: Bimonoid,
        batch: Tensor | None,
        batch_id: int | None,
        space: str,
        **kwargs,
    ) -> Tensor:
        reject_span(bimonoid, "An MC expectation")

        if space != "nat":
            raise ValueError("Only natural space is allowed for expectations")

        assert isinstance(quantity, Quantity)

        samples, given_variables, drawn = self._draw_and_prepare_samples(batch)
        log_q = self.proposal.log_likelihood(drawn, data=batch)

        n = torch.ones_like(log_q) * self.num_samples

        expectation = quantity(
            batch, space=space, given_variables=given_variables, **kwargs
        )
        expectation = bimonoid.oplus(expectation, dim=0, keepdim=True, space="nat") / n

        gradient = self.gradient(
            samples,
            quantity,
            log_q,
            batch=batch,
            bimonoid=bimonoid,
            proposal=self.proposal,
            num_samples=self.num_samples,
        )
        gradient = gradient / expectation if space == "log" else gradient

        out = _splice(gradient, expectation)
        out = out.mean()

        return out

    def _partial_expectation_forward(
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
        reject_span(bimonoid, "An MC expectation")

        if given_variables is not None:
            assert not any(v in given_variables.keys() for v in aggregation_variables)

        samples, given_variables, drawn = self._draw_and_prepare_samples(
            batch, aggregation_variables, given_variables
        )
        log_q = self.proposal.log_likelihood(
            drawn, variables=aggregation_variables, data=batch
        )

        n = torch.ones_like(log_q) * self.num_samples

        expectation = quantity(batch, space=space, given_variables=samples, **kwargs)
        expectation = bimonoid.oplus(expectation, dim=0, keepdim=True, space="nat") / n

        gradient = self.gradient(
            samples,
            quantity,
            log_q,
            batch=batch,
            bimonoid=bimonoid,
            proposal=self.proposal,
            num_samples=self.num_samples,
        )
        gradient = gradient / expectation if space == "log" else gradient

        out = _splice(gradient, expectation)
        out = out.mean()

        return out

    def _partial_forward(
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
        """Aggregate over a subset of variables.

        The result is not differentiable with respect to discrete variables.
        """
        if given_variables is not None:
            assert not any(v in given_variables.keys() for v in aggregation_variables)

        samples, given_variables, drawn = self._draw_and_prepare_samples(
            batch, aggregation_variables, given_variables
        )
        log_q = self.proposal.log_likelihood(
            drawn, variables=aggregation_variables, data=batch
        )

        n = torch.ones_like(log_q) * self.num_samples

        expectation = self._evaluate_quantity(
            quantity, batch, given_variables, space, **kwargs
        )
        expectation = bimonoid.lift(expectation, samples)
        expectation = weighted_expectation(expectation, log_q, n, bimonoid, space)

        return expectation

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
            assert isinstance(quantity, Quantity)
            assert all(v in get_variables(quantity) for v in aggregation_variables)

            if "proposal" in kwargs and (
                self.proposal is None or kwargs["proposal"] == self.proposal
            ):
                return self._partial_expectation_forward(
                    quantity,
                    bimonoid,
                    batch,
                    batch_id,
                    aggregation_variables=aggregation_variables,
                    given_variables=given_variables,
                    space=space,
                    **kwargs,
                )
            else:
                return self._partial_forward(
                    quantity,
                    bimonoid,
                    batch,
                    batch_id,
                    aggregation_variables,
                    given_variables,
                    space,
                    **kwargs,
                )

        assert given_variables is None

        if "proposal" in kwargs and (
            self.proposal is None or kwargs["proposal"] == self.proposal
        ):
            return self._expectation_forward(
                quantity, bimonoid, batch, batch_id, space, **kwargs
            )
        elif "proposal" not in kwargs and self.proposal is None:
            raise ValueError("A proposal needs to be given as Expectation or MC.")
        else:
            return self._global_forward(
                quantity, bimonoid, batch, batch_id, space, **kwargs
            )
