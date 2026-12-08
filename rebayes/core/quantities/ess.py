"""Effective sample size (ESS) of an SNIS strategy, usable as a Conduit metric."""

from __future__ import annotations

from typing import Any

from torch import Tensor

from rebayes.core.quantities.base import Quantity

__all__ = ["EffectiveSampleSize"]


class EffectiveSampleSize(Quantity):
    """Compute the effective sample size of an SNIS estimate.

    The ESS is ``1 / sum_i w_i^2`` over the self-normalised importance weights ``w_i``.
    It ranges from 1, for very different proposal and target, to ``num_samples``,
    for a matching proposal.

    Args:
        snis: The SNIS strategy holding the proposal, target and sample count.
    """

    def __init__(self, snis: Any) -> None:
        super().__init__()
        self.snis = snis

    def forward(
        self,
        batch: Any = None,
        batch_id: int | None = None,
        space: str = "nat",
        **kwargs: Any,
    ) -> Tensor:
        """Evaluate the ESS of the mini-batch.

        Args:
            batch: The data mini-batch.
            batch_id: Unused.
            space: Ignored. The ESS is always natural.
            **kwargs: Unused.

        Returns:
            The per-element ESS, shape ``(B,)``.
        """
        return self.snis.compute_ess(batch)
