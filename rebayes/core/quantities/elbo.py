"""Evidence lower bound quantities: ``ELBO`` and ``NELBO``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from torch import Tensor

from rebayes.core.quantities.base import Evaluation, Quantity, ValueLike
from rebayes.core.quantities.divergence import KL
from rebayes.core.quantities.expectation import Expectation

if TYPE_CHECKING:
    from rebayes.core.strategies import Strategy
    from rebayes.families.relay import Relay


class ELBO(Quantity):
    """Evidence lower bound E_q[log p(observed | latents)] - KL(q || p(latents)).

    The model is split into a prior over the proposal's variables and a likelihood over
    the rest, each of which must be observed or deterministic, such as a ``Constraint``.
    Train on ``model.relax(eps)`` to score k constraint violations as k·log ε instead
    of the dtype's log-tiny; evaluate with the exact model.

    Args:
        proposal: The variational distribution q over the latents.
        model: The generative model p over latents and observed variables.
        observed: Observed values keyed by variable name.
        strategy: Strategy for the expected log-likelihood. Its proposal must be q.
        kl_strategy: Strategy for the KL term. Defaults to ``strategy``.
    """

    def __init__(
        self,
        proposal: "Relay",
        model: "Relay",
        observed: dict[str, ValueLike],
        strategy: "Strategy",
        kl_strategy: "Strategy | None" = None,
    ):
        super().__init__()

        if not observed:
            raise ValueError("ELBO requires at least one observed variable.")

        model_vars = model.get_variables()
        latents = proposal.get_variables()

        unknown = [v for v in list(observed) + latents if v not in model_vars]

        if unknown:
            raise ValueError(
                f"Variables {unknown} are not in the model (has {model_vars})."
            )

        overlap = [v for v in latents if v in observed]

        if overlap:
            raise ValueError(
                f"Proposal variables {overlap} are observed; a proposal "
                "ranges over latent variables only."
            )

        likelihood_names = [v for v in model_vars if v not in latents]
        unmodelled = [
            v
            for v in likelihood_names
            if v not in observed
            and not getattr(model._nodes[v], "deterministic", False)
        ]

        if unmodelled:
            raise ValueError(
                f"Variables {unmodelled} are neither latent (in the "
                "proposal), observed, nor deterministic. Extend the proposal "
                "to cover them."
            )

        prior = model.factor(latents)
        likelihood = model.factor(likelihood_names)

        ll = likelihood.quantity("log")
        ll = Evaluation(ll, dict(observed))

        self.expected_ll = Expectation(proposal, ll, strategy)
        self.kl = KL(proposal, prior, kl_strategy or strategy)

    def forward(
        self,
        batch: Any = None,
        batch_id: int | None = None,
        space: str = "log",
        **kwargs: Any,
    ) -> Tensor:
        # Like MLE, the ELBO is an objective and ignores the requested space.
        expected_ll = self.expected_ll(batch, batch_id, space="nat", **kwargs)
        kl = self.kl(batch, batch_id, space="nat", **kwargs)

        return expected_ll - kl


class NELBO(ELBO):
    """Negative ELBO, a scalar loss to minimise.

    Use it directly as ``Conduit(NELBO(q, model, observed, strategy))``.
    """

    def forward(
        self,
        batch: Any = None,
        batch_id: int | None = None,
        space: str = "log",
        **kwargs: Any,
    ) -> Tensor:
        elbo = super().forward(batch, batch_id, space, **kwargs)
        return -elbo
