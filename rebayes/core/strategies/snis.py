"""Self-normalised importance sampling (SNIS) strategy.

With proposal q(x) and unnormalised target p(x, y), the weights are
``w_i = p(x_i, y) / q(x_i)`` and ``w~_i = w_i / sum_j w_j``. The estimate of
E_{p(x|y)}[f(x)] is ``sum_i w~_i f(x_i)``, and the effective sample size is
``1 / sum_i w~_i^2``.

SNIS is for evaluation and inference. It applies no gradient estimator.
"""

from __future__ import annotations

from typing import Any, Callable

import torch
from torch import Tensor

from rebayes.core.algebras import Bimonoid
from rebayes.core.quantities import Quantity
from rebayes.core.strategies.mc import MC
from rebayes.families.base import DistributionFamily

__all__ = ["SNIS"]


class SNIS(MC):
    """Self-normalised importance sampling, as the aggregation step of :class:`MC`.

    Args:
        num_samples: Number of importance samples drawn from the proposal.
        proposal: The proposal distribution q(x), such as a learned ``Relay``.
        target: Quantity giving log p(x, y), with observations bound by ``Evaluation``.
    """

    def __init__(
        self,
        num_samples: int,
        proposal: DistributionFamily,
        target: Quantity,
    ) -> None:
        if num_samples <= 0:
            raise ValueError(f"num_samples must be positive, got {num_samples!r}")

        # The gradient estimator is unused, so take a lightweight default.
        super().__init__(
            num_samples=num_samples,
            proposal=proposal,
            gradient_estimator="pathwise",
        )
        self.target = target

    def _compute_log_weights(
        self,
        batch: Any,
        samples: dict[str, Tensor],
        drawn: dict[str, Tensor],
        variables: list[str] | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Compute the unnormalised and self-normalised log importance weights.

        Args:
            batch: The data mini-batch passed to the target and proposal.
            samples: Proposal samples by variable name, each of shape (S, B, D).
            drawn: The whole draw, from which the proposal's own density is read.
            variables: Factors of the proposal to score. All by default.

        Returns:
            The log weights of shape (S, B) and the self-normalised log weights of
            shape (S, B), which satisfy ``logsumexp(log_w_tilde, dim=0) ≈ 0``.
        """
        log_target = self.target(batch, space="log", given_variables=samples)

        log_q = self.proposal.log_likelihood(drawn, variables=variables, data=batch)

        if log_q.ndim < log_target.ndim:
            log_q = log_q.expand_as(log_target)

        log_w = log_target - log_q

        if log_w.ndim > 2:
            log_w = log_w.sum(dim=tuple(range(2, log_w.ndim)))

        log_norm = torch.logsumexp(log_w, dim=0, keepdim=True)
        log_w_tilde = log_w - log_norm

        return log_w, log_w_tilde

    def compute_ess(self, batch: Any) -> Tensor:
        """Compute the effective sample size of a mini-batch.

        Args:
            batch: The data mini-batch.

        Returns:
            A scalar when ``batch is None``, else shape (B,), in [1, num_samples].
        """
        samples, _, drawn = self._draw_and_prepare_samples(batch)
        _, log_w_tilde = self._compute_log_weights(batch, samples, drawn)

        ess = -torch.logsumexp(2.0 * log_w_tilde, dim=0)
        ess = ess.exp()
        ess = torch.where(ess.isnan(), torch.zeros_like(ess), ess)

        # A batch of None carries a synthetic B=1 axis.
        if batch is None:
            ess = ess.squeeze(0)

        return ess

    @staticmethod
    def _snis_weighted_aggregation(
        values: Tensor,
        log_w_tilde: Tensor,
        bimonoid: Bimonoid,
        space: str,
    ) -> Tensor:
        """Aggregate quantity values with the self-normalised weights.

        Args:
            values: Quantity evaluations of shape (S, B, ...) in ``space``.
            log_w_tilde: Self-normalised log weights of shape (S, B).
            bimonoid: The aggregation algebra.
            space: ``"log"`` or ``"nat"``.

        Returns:
            The aggregate of shape (B, ...) or a scalar.
        """
        weight = log_w_tilde if space == "log" else log_w_tilde.exp()
        values = bimonoid.scale(values, weight, space)

        return bimonoid.oplus(values, dim=0, space=space)

    def _global_forward(
        self,
        quantity: Callable[[Tensor], Tensor],
        bimonoid: Bimonoid,
        batch: Any,
        batch_id: int | None,
        space: str,
        **kwargs: Any,
    ) -> Tensor:
        """SNIS aggregation over all proposal variables."""
        samples, given_variables, drawn = self._draw_and_prepare_samples(batch)
        _, log_w_tilde = self._compute_log_weights(batch, samples, drawn)

        values = quantity(batch, space=space, given_variables=given_variables, **kwargs)
        values = bimonoid.lift(values, samples)

        return self._snis_weighted_aggregation(values, log_w_tilde, bimonoid, space)

    def _partial_forward(
        self,
        quantity: Callable[[Tensor], Tensor],
        bimonoid: Bimonoid,
        batch: Any,
        batch_id: int | None,
        aggregation_variables: list[str] | None = None,
        given_variables: dict[str, Tensor] | None = None,
        space: str = "log",
        **kwargs: Any,
    ) -> Tensor:
        """SNIS aggregation over a subset of variables."""
        if given_variables is not None:
            assert not any(v in given_variables.keys() for v in aggregation_variables)

        samples, given_variables, drawn = self._draw_and_prepare_samples(
            batch, aggregation_variables, given_variables
        )
        _, log_w_tilde = self._compute_log_weights(
            batch, samples, drawn, aggregation_variables
        )

        values = self._evaluate_quantity(
            quantity, batch, given_variables, space, **kwargs
        )
        values = bimonoid.lift(values, samples)

        return self._snis_weighted_aggregation(values, log_w_tilde, bimonoid, space)
