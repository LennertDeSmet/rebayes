from __future__ import annotations

from abc import abstractmethod
from typing import Any

import torch
import torch.distributions.kl as kl_lib
from torch import Tensor

from rebayes.core.quantities.atomic import AtomicQuantity
from rebayes.core.quantities.expectation import Expectation
from rebayes.core.strategies import Analytic, Strategy
from rebayes.families.base import DistributionFamily
from rebayes.families.higher_order import Parallel, RecursiveFamily


class Divergence(Expectation):
    """Base class of divergence measures between two distributions."""

    def __init__(
        self,
        distribution: DistributionFamily,
        distribution2: DistributionFamily,
        strategy: Strategy,
    ):
        assert isinstance(distribution2, DistributionFamily)
        super().__init__(distribution, AtomicQuantity(self.divergence), strategy)

        self.distribution2 = distribution2

    @abstractmethod
    def divergence(self, elements: Tensor, *args, **kwargs) -> Tensor:
        pass


class KL(Divergence):
    """Kullback-Leibler divergence between two distributions."""

    def __init__(
        self,
        distribution: DistributionFamily,
        distribution2: DistributionFamily,
        strategy: Strategy | None = None,
        free_bits: float = 0.0,
    ):
        super().__init__(distribution, distribution2, strategy)
        self.strategy = strategy
        self.free_bits = free_bits

    def _get_dist_safe(
        self, f: DistributionFamily, batch: Any, **kwargs: Any
    ) -> torch.distributions.Distribution:
        if batch is not None and "data" not in kwargs:
            kwargs = dict(kwargs)
            kwargs["data"] = batch

        return f.dist(**kwargs)

    def _broadcast_dists(self, d1, d2):
        """Broadcast d1 and d2 to the same batch shape."""
        try:
            batch_shape = torch.broadcast_shapes(d1.batch_shape, d2.batch_shape)
            d1 = d1.expand(batch_shape)
            d2 = d2.expand(batch_shape)
        except (RuntimeError, ValueError):
            pass  # kl_divergence raises the informative error for these shapes

        return d1, d2

    def tractable(self, batch: Any = None, **kwargs: Any) -> bool:
        p, q = self.distribution, self.distribution2

        if hasattr(p, "_compiled_model") and p._compiled_model is not None:
            p = p._compiled_model

        if hasattr(q, "_compiled_model") and q._compiled_model is not None:
            q = q._compiled_model

        if isinstance(p, (Parallel, RecursiveFamily)) and isinstance(
            q, (Parallel, RecursiveFamily)
        ):
            if type(p) is type(q) and len(p.families) == len(q.families):
                return all(
                    KL(f1, f2, self.strategy).tractable(batch, **kwargs)
                    for f1, f2 in zip(p.families, q.families)
                )

        if isinstance(p, DistributionFamily) and isinstance(q, DistributionFamily):
            try:
                d1 = self._get_dist_safe(p, batch, **kwargs)
                d2 = self._get_dist_safe(q, batch, **kwargs)

                d1, d2 = self._broadcast_dists(d1, d2)
                kl_lib.kl_divergence(d1, d2)

                return True
            except NotImplementedError:
                return False

        return False

    def divergence(self, elements: Tensor, *args, **kwargs) -> Tensor:
        given_variables = kwargs.get("given_variables")
        samples = given_variables if given_variables is not None else elements

        if "data" not in kwargs and elements is not None:
            kwargs["data"] = elements

        if "space" in kwargs:
            kwargs["space"] = "log"

        log_p = self.distribution(samples, *args, **kwargs)
        log_q = self.distribution2(samples, *args, **kwargs)

        return log_p - log_q

    def forward(
        self,
        batch: Any = None,
        batch_id: int | None = None,
        space: str = "log",
        **kwargs: Any,
    ) -> Tensor:
        if isinstance(self.strategy, Analytic):
            if not self.tractable(batch, **kwargs):
                raise ValueError(
                    "KL divergence is not tractable and strategy is Analytic"
                )

            return self.analytic_divergence(batch, batch_id, space, **kwargs)

        return super().forward(batch, batch_id, space=space, **kwargs)

    def analytic_divergence(
        self,
        batch: Any = None,
        batch_id: int | None = None,
        space: str = "log",
        **kwargs: Any,
    ) -> Tensor:
        kl = self._compute_analytic_kl(
            self.distribution,
            self.distribution2,
            batch,
            batch_id,
            **kwargs,
        )

        # The free-bits threshold is in nat space whatever space is requested.
        if self.free_bits > 0.0:
            kl = torch.clamp_min(kl, self.free_bits)

        if space == "log":
            kl = torch.log(kl + 1e-12)

        return kl.mean()

    def _compute_analytic_kl(self, p, q, batch, batch_id, **kwargs):
        if hasattr(p, "_compiled_model") and p._compiled_model is not None:
            p = p._compiled_model

        if hasattr(q, "_compiled_model") and q._compiled_model is not None:
            q = q._compiled_model

        if isinstance(p, (Parallel, RecursiveFamily)) and isinstance(
            q, (Parallel, RecursiveFamily)
        ):
            kl_sum = 0.0
            for f1, f2 in zip(p.families, q.families):
                kl_sum += self._compute_analytic_kl(f1, f2, batch, batch_id, **kwargs)

            return kl_sum

        d1 = self._get_dist_safe(p, batch, **kwargs)
        d2 = self._get_dist_safe(q, batch, **kwargs)

        d1, d2 = self._broadcast_dists(d1, d2)

        kl = kl_lib.kl_divergence(d1, d2)
        return kl
