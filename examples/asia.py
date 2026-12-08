"""Asia / lung-cancer Bayes net example.

The Lauritzen & Spiegelhalter (1988) eight-node medical-diagnosis Bayes net.
Showcases two things together:

1. **Deterministic Boolean OR inside a Bayes net.** The `either` node is
   `tub ∨ lung` — written with `Booleans.symbol + |`.
2. **CPT-style conditionals with multiple parents.** `dysp` depends on both
   `either` and `bronc` via a 2×2 conditional probability table.

All eight nodes are dim=1 Bernoullis; the joint has 2⁸ = 256 configurations,
so `Analytic` enumerates exactly.

Run:
    uv run python examples/asia.py
"""

from __future__ import annotations

from itertools import product

import torch

from rebayes.core.algebras import SumProduct
from rebayes.core.quantities import (
    Aggregation,
    Conditional,
    Evaluation,
    Quantity,
    RelayQuantity,
)
from rebayes.core.strategies import Analytic
from rebayes.families import PF, Bernoulli, Relay
from rebayes.formal import Booleans


def _prior(p: float) -> torch.Tensor:
    return torch.tensor([p])


# CPTs — pf[parent_vals..., 0] = P(child = 1 | parents).
TUB_CPT = torch.tensor([[0.01], [0.05]])  # by asia
LUNG_CPT = torch.tensor([[0.01], [0.10]])  # by smoke
BRONC_CPT = torch.tensor([[0.30], [0.60]])  # by smoke
XRAY_CPT = torch.tensor([[0.05], [0.98]])  # by either
DYSP_CPT = torch.tensor(  # by (either, bronc)
    [[[0.10], [0.80]], [[0.70], [0.90]]]  # either=0  # either=1
)


# ---------------------------------------------------------------------------
# Boolean OR for `either`
# ---------------------------------------------------------------------------


class EitherPF(PF):
    """either = tub ∨ lung (deterministic disjunction)."""

    def forward(self, inputs):
        tub = Booleans.symbol(inputs["tub"].long())
        lung = Booleans.symbol(inputs["lung"].long())
        return (tub | lung).tensor.float()


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


def build_model() -> Relay:
    with Relay() as model:
        Bernoulli("asia", dim=1, pf=_prior(0.01), trainable=False)
        Bernoulli("smoke", dim=1, pf=_prior(0.5), trainable=False)
        Bernoulli("tub", dim=1, pf=TUB_CPT, parents=["asia"])
        Bernoulli("lung", dim=1, pf=LUNG_CPT, parents=["smoke"])
        Bernoulli("bronc", dim=1, pf=BRONC_CPT, parents=["smoke"])
        Bernoulli(
            "either",
            dim=1,
            pf=EitherPF(),
            parametrisation="prob",
            parents=["tub", "lung"],
        )
        Bernoulli("xray", dim=1, pf=XRAY_CPT, parents=["either"])
        Bernoulli("dysp", dim=1, pf=DYSP_CPT, parents=["either", "bronc"])
    return model


# ---------------------------------------------------------------------------
# Quantity helpers
# ---------------------------------------------------------------------------


def log_prob(
    model: Relay,
    observed: dict[str, float | torch.Tensor],
    strategy,
) -> torch.Tensor:
    rest = [v for v in model.get_variables() if v not in observed]
    keys = list(observed)

    query: Quantity = RelayQuantity(model)
    if observed:
        query = Evaluation(
            query,
            variables=keys,
            value=lambda _b: [
                (
                    observed[k]
                    if torch.is_tensor(observed[k])
                    else torch.tensor([observed[k]])
                )
                for k in keys
            ],
        )
    if rest:
        query = Aggregation(
            query,
            variables=rest,
            bimonoid=SumProduct,
            strategy=strategy,
        )
        return query()
    return query(given_variables={})


def marginal(model: Relay, var: str, value, strategy) -> torch.Tensor:
    return log_prob(model, {var: value}, strategy).exp()


def conditional(
    model: Relay,
    query: list[str],
    given: dict[str, float | torch.Tensor],
    strategy,
) -> dict[tuple, torch.Tensor]:
    domains = model.get_enumerable_domain()

    posterior: Quantity = RelayQuantity(model)
    posterior = Conditional(posterior, given, strategy)

    out: dict[tuple, torch.Tensor] = {}
    for combo in product(*[domains[v].tolist() for v in query]):
        probability = Evaluation(posterior, dict(zip(query, combo)))
        probability = Aggregation(
            probability, variables=..., bimonoid=SumProduct, strategy=strategy
        )
        out[combo] = probability().exp()
    return out


# ---------------------------------------------------------------------------
# Pretty-printing
# ---------------------------------------------------------------------------


def _check_marginal(
    model: Relay,
    var: str,
    expected: float,
    strategy,
    *,
    atol: float = 1e-5,
) -> None:
    p = marginal(model, var, 1.0, strategy)
    print(f"P({var}=1) = {p.item():.6f}   (expected {expected:.6f})")
    assert torch.isclose(
        p, torch.tensor(expected), atol=atol
    ), f"P({var}=1) = {p.item()} disagrees with expected {expected}"


def _conditional_p1(
    model: Relay,
    var: str,
    given: dict[str, float],
    strategy,
) -> torch.Tensor:
    return conditional(model, [var], given, strategy)[(1.0,)]


def _format_given(given: dict[str, float]) -> str:
    return ", ".join(f"{k}={int(v)}" for k, v in given.items())


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    torch.manual_seed(42)
    model = build_model()
    analytic = Analytic()

    print("=== Marginals (priors and simple derivations) ===")
    _check_marginal(model, "asia", 0.01, analytic)
    _check_marginal(model, "smoke", 0.5, analytic)
    _check_marginal(model, "lung", 0.5 * 0.10 + 0.5 * 0.01, analytic)  # 0.055
    _check_marginal(model, "tub", 0.01 * 0.05 + 0.99 * 0.01, analytic)  # 0.0104
    # P(either) = 1 - P(tub=0)·P(lung=0) since tub ⫫ lung
    either_marg = 1 - (1 - 0.0104) * (1 - 0.055)
    _check_marginal(model, "either", either_marg, analytic, atol=1e-4)

    print("\n=== Diagnostic posteriors (positive xray and dyspnea) ===")
    p_lung_prior = marginal(model, "lung", 1.0, analytic)
    p_lung_xray = _conditional_p1(model, "lung", {"xray": 1.0}, analytic)
    p_lung_xray_dysp = _conditional_p1(
        model,
        "lung",
        {"xray": 1.0, "dysp": 1.0},
        analytic,
    )
    print(f"P(lung=1)                          = {p_lung_prior.item():.4f}")
    print(f"P(lung=1 | xray=1)                 = {p_lung_xray.item():.4f}")
    print(f"P(lung=1 | xray=1, dysp=1)         = {p_lung_xray_dysp.item():.4f}")
    assert p_lung_xray > p_lung_prior, "xray evidence should raise P(lung)"
    assert p_lung_xray_dysp > p_lung_xray, "dysp on top of xray should raise it further"

    print("\n=== Explaining away ===")
    p_lung_xray_asia = _conditional_p1(
        model,
        "lung",
        {"xray": 1.0, "asia": 1.0},
        analytic,
    )
    print(f"P(lung=1 | xray=1)                 = {p_lung_xray.item():.4f}")
    print(f"P(lung=1 | xray=1, asia=1)         = {p_lung_xray_asia.item():.4f}")
    print("  (asia=1 raises P(tub), an alternative cause of a positive xray,")
    print("   so the lung-cancer posterior drops — classical explaining away.)")
    assert (
        p_lung_xray_asia < p_lung_xray
    ), "explaining away should lower P(lung) when asia=1 is added"

    print("\n=== Reverse causation: dyspnea evidence about smoking ===")
    p_smoke_dysp = _conditional_p1(model, "smoke", {"dysp": 1.0}, analytic)
    print("P(smoke=1)                         = 0.5")
    print(f"P(smoke=1 | dysp=1)                = {p_smoke_dysp.item():.4f}")
    assert p_smoke_dysp > 0.5, "dyspnea should raise P(smoke)"


if __name__ == "__main__":
    main()
