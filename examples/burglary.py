"""Burglary/Earthquake/Alarm example.

Two equivalent formulations of Pearl's classic Bayesian network:

1. Boolean logic — every causal factor is an explicit Bernoulli variable, and
   each downstream node is a ``Constraint``: a deterministic Boolean
   combination of its parents (relaxable via ``model.relax(eps)`` for
   training; the queries below use the exact model):

       alarm     = (burglary  AND burglary_cause) OR (earthquake AND earth_cause)
       john_call = (alarm     AND alarm_makes_john_call) OR john_other_reason
       mary_call = (alarm     AND alarm_makes_mary_call) OR mary_other_reason

2. CPTs — the cause variables are marginalised away and the conditional
   probabilities are tabulated directly. Same observable distribution.

Run:
    uv run python examples/burglary.py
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
from rebayes.core.strategies import MC, Analytic
from rebayes.families import PF, Bernoulli, Constraint, Relay
from rebayes.formal import Booleans

# ---------------------------------------------------------------------------
# Boolean-logic formulation
# ---------------------------------------------------------------------------


class AlarmPF(PF):
    """alarm = (burglary ∧ burglary-cause) ∨ (earthquake ∧ earth-cause).

    No dtype casts on the inputs: type handling is internal to the formal
    system, and under relaxation the parent values are soft floats that a
    ``.long()`` would silently re-harden.
    """

    def forward(self, inputs):
        b = Booleans.symbol(inputs["burglary"])
        e = Booleans.symbol(inputs["earthquake"])
        bc = Booleans.symbol(inputs["burglary-cause"])
        ec = Booleans.symbol(inputs["earth-cause"])
        return (b & bc) | (e & ec)


class JohnCallsPF(PF):
    """john-calls = (alarm ∧ alarm-john-call) ∨ john-other-reason."""

    def forward(self, inputs):
        a = Booleans.symbol(inputs["alarm"])
        amj = Booleans.symbol(inputs["alarm-john-call"])
        jor = Booleans.symbol(inputs["john-other-reason"])
        return (a & amj) | jor


class MaryCallsPF(PF):
    """mary-calls = (alarm ∧ alarm-mary-call) ∨ mary-other-reason."""

    def forward(self, inputs):
        a = Booleans.symbol(inputs["alarm"])
        amm = Booleans.symbol(inputs["alarm-mary-call"])
        mor = Booleans.symbol(inputs["mary-other-reason"])
        return (a & amm) | mor


def _prior(p: float) -> torch.Tensor:
    return torch.tensor([p])


def build_boolean_model() -> Relay:
    with Relay() as model:
        Bernoulli("burglary", dim=1, pf=_prior(0.001), trainable=False)
        Bernoulli("earthquake", dim=1, pf=_prior(0.002), trainable=False)
        Bernoulli("burglary-cause", dim=1, pf=_prior(0.94), trainable=False)
        Bernoulli("earth-cause", dim=1, pf=_prior(0.29), trainable=False)
        Bernoulli("alarm-john-call", dim=1, pf=_prior(0.90), trainable=False)
        Bernoulli("john-other-reason", dim=1, pf=_prior(0.05), trainable=False)
        Bernoulli("alarm-mary-call", dim=1, pf=_prior(0.70), trainable=False)
        Bernoulli("mary-other-reason", dim=1, pf=_prior(0.01), trainable=False)
        Constraint(
            "alarm",
            AlarmPF(),
            dim=1,
            parents=["burglary", "earthquake", "burglary-cause", "earth-cause"],
        )
        Constraint(
            "john-calls",
            JohnCallsPF(),
            dim=1,
            parents=["alarm", "alarm-john-call", "john-other-reason"],
        )
        Constraint(
            "mary-calls",
            MaryCallsPF(),
            dim=1,
            parents=["alarm", "alarm-mary-call", "mary-other-reason"],
        )
    return model


# ---------------------------------------------------------------------------
# CPT formulation — cause variables marginalised away
# ---------------------------------------------------------------------------
#
# Marginalising the four cause variables out of the Boolean model gives:
#
#   P(alarm=1 | burglary=b, earthquake=e) = 1 − (1 − 0.94·b)·(1 − 0.29·e)
#   P(john-calls=1 | alarm=a)             = 1 − (1 − 0.90·a)·(1 − 0.05)
#   P(mary-calls=1 | alarm=a)             = 1 − (1 − 0.70·a)·(1 − 0.01)
#
# Conditional Bernoulli with a Tensor pf and `parents=[...]` is a CPT: pf[i,j]
# is the probability P(child=1 | parent₁=i, parent₂=j).


def _alarm_cpt() -> torch.Tensor:
    cpt = torch.zeros(2, 2, 1)
    for b in (0, 1):
        for e in (0, 1):
            cpt[b, e, 0] = 1 - (1 - 0.94 * b) * (1 - 0.29 * e)
    return cpt


def _caller_cpt(p_alarm: float, p_other: float) -> torch.Tensor:
    cpt = torch.zeros(2, 1)
    for a in (0, 1):
        cpt[a, 0] = 1 - (1 - p_alarm * a) * (1 - p_other)
    return cpt


def build_cpt_model() -> Relay:
    with Relay() as model:
        Bernoulli("burglary", dim=1, pf=_prior(0.001), trainable=False)
        Bernoulli("earthquake", dim=1, pf=_prior(0.002), trainable=False)
        Bernoulli(
            "alarm",
            dim=1,
            pf=_alarm_cpt(),
            parents=["burglary", "earthquake"],
        )
        Bernoulli(
            "john-calls",
            dim=1,
            pf=_caller_cpt(0.90, 0.05),
            parents=["alarm"],
        )
        Bernoulli(
            "mary-calls",
            dim=1,
            pf=_caller_cpt(0.70, 0.01),
            parents=["alarm"],
        )
    return model


# ---------------------------------------------------------------------------
# Queries via the Quantity system
# ---------------------------------------------------------------------------
#
# Each query turns the relay into a `RelayQuantity`, fixes the observed
# variables with `Evaluation`, and aggregates the rest with `Aggregation`
# under either an `MC` or an `Analytic` strategy.

OBSERVABLE = ["burglary", "earthquake", "alarm", "john-calls", "mary-calls"]


def log_prob(
    model: Relay,
    observed: dict[str, float | torch.Tensor],
    strategy,
) -> torch.Tensor:
    """log P(observed) — fix observed and aggregate the rest with `strategy`."""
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
    # Fully observed: nothing is left to aggregate.
    return query(given_variables={})


def marginal(model: Relay, var: str, value, strategy) -> torch.Tensor:
    return log_prob(model, {var: value}, strategy).exp()


def conditional(
    model: Relay,
    query: list[str],
    given: dict[str, float | torch.Tensor],
    strategy,
) -> dict[tuple, torch.Tensor]:
    """Return P(query | given) as a dict keyed by query-value tuples."""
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
# Main: marginals (MC + Analytic) and two conditional queries.
# ---------------------------------------------------------------------------


def _print_marginals(bool_model: Relay, cpt_model: Relay, num_mc_samples: int) -> None:
    analytic = Analytic()
    print(
        f"Marginal P(node=1):  Analytic (exact)  vs  MC ({num_mc_samples:,} samples)\n"
    )
    print(
        f"  {'node':<12} {'B/Analytic':>12} {'C/Analytic':>12} "
        f"{'B/MC':>10} {'C/MC':>10}"
    )
    for node in OBSERVABLE:
        p_bool_a = marginal(bool_model, node, 1.0, analytic)
        p_cpt_a = marginal(cpt_model, node, 1.0, analytic)
        p_bool_m = marginal(
            bool_model, node, 1.0, MC(num_samples=num_mc_samples, proposal=bool_model)
        )
        p_cpt_m = marginal(
            cpt_model, node, 1.0, MC(num_samples=num_mc_samples, proposal=cpt_model)
        )
        print(
            f"  {node:<12} {p_bool_a.item():>12.6f} {p_cpt_a.item():>12.6f} "
            f"{p_bool_m.item():>10.4f} {p_cpt_m.item():>10.4f}"
        )
        assert torch.isclose(p_bool_a, p_cpt_a, atol=1e-5), (
            f"Boolean and CPT analytic marginals disagree at {node!r}: "
            f"{p_bool_a.item()} vs {p_cpt_a.item()}"
        )
    print("\n  (analytic columns must match within 1e-5 — checked via torch.isclose)")


def _print_conditional(
    bool_model: Relay,
    cpt_model: Relay,
    query: list[str],
    given: dict[str, float],
) -> None:
    analytic = Analytic()
    pretty_given = ", ".join(f"{k}={int(v)}" for k, v in given.items())
    pretty_query = ", ".join(query)
    print(f"\nP({pretty_query} | {pretty_given}):")

    bool_dist = conditional(bool_model, query, given, analytic)
    cpt_dist = conditional(cpt_model, query, given, analytic)
    for combo in bool_dist:
        assignment = ", ".join(f"{q}={int(v)}" for q, v in zip(query, combo))
        print(
            f"  P({assignment} | {pretty_given}) = "
            f"{bool_dist[combo].item():.6f}  (Boolean) "
            f"{cpt_dist[combo].item():.6f}  (CPT)"
        )
        assert torch.isclose(bool_dist[combo], cpt_dist[combo], atol=1e-5)


if __name__ == "__main__":
    torch.manual_seed(42)
    boolean_model = build_boolean_model()
    cpt_model = build_cpt_model()

    _print_marginals(boolean_model, cpt_model, num_mc_samples=50_000)

    # Conditional 1: probability that an earthquake occurred, given the alarm
    # is on and John calls. Should be roughly P(E|A) since John mostly only
    # calls when the alarm is on.
    _print_conditional(
        boolean_model,
        cpt_model,
        query=["earthquake"],
        given={"alarm": 1.0, "john-calls": 1.0},
    )

    # Conditional 2: joint over (burglary, alarm) when John calls but Mary
    # does not. Useful when Mary is more reliable than John.
    _print_conditional(
        boolean_model,
        cpt_model,
        query=["burglary", "alarm"],
        given={"john-calls": 1.0, "mary-calls": 0.0},
    )

    print("\nThe two formulations agree on every observable marginal and on every")
    print("conditional query — the cause variables only show up in the Boolean")
    print("model but are marginalised away by the Quantity system.")
