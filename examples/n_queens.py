"""N-Queens example.

Place N queens on an N×N board so no two attack each other. Each cell is a
binary axis of a single dim-N² Bernoulli. Every constraint group (rows,
columns, both diagonal directions) is its own ``Constraint`` node — a
deterministic Boolean function of the board — and ``solved`` is their
conjunction. The ``Analytic`` strategy computes deterministic nodes from
their parents' configurations instead of enumerating them, so the
enumeration space stays at 2^(N²) configurations of ``queens``.

Queries are the primitive pipeline: bind observations with ``Evaluation``,
aggregate the rest with ``Aggregation(variables=...)`` — ``SumProduct`` for
marginals, ``TopK`` for the best assignments and their weights.
``Conditional`` is the one composition (Bayes' rule) for posterior queries.

Run:
    uv run python examples/n_queens.py
"""

from __future__ import annotations

import einops as E
import torch

from rebayes.core.algebras import SumProduct
from rebayes.core.quantities import (
    Aggregation,
    Conditional,
    Evaluation,
    RelayQuantity,
    TopK,
)
from rebayes.core.strategies import MC, Analytic
from rebayes.families import PF, Bernoulli, Constraint, Relay
from rebayes.formal import Booleans, FOLTensor

N = 4

# Known counts of valid N-Queens placements (OEIS A000170). Used to assert the
# model's analytic marginal P(solved=1) is right for any chosen N.
NUM_SOLUTIONS: dict[int, int] = {
    1: 1,
    2: 0,
    3: 0,
    4: 2,
    5: 10,
    6: 4,
    7: 40,
    8: 92,
}

# Hard-coded valid placements for a few N — used to assert
# P(solved=1 | queens=valid_board) == 1.
KNOWN_VALID: dict[int, list[tuple[int, int]]] = {
    4: [(0, 1), (1, 3), (2, 0), (3, 2)],
    5: [(0, 0), (1, 2), (2, 4), (3, 1), (4, 3)],
}


# ---------------------------------------------------------------------------
# Constraint masks — each group of cells a constraint counts over.
# ---------------------------------------------------------------------------


def _line_masks(n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(n, n²) masks selecting the cells of each row / column."""
    rows = torch.zeros(n, n * n)
    cols = torch.zeros(n, n * n)
    for r in range(n):
        for c in range(n):
            rows[r, r * n + c] = 1.0
            cols[c, r * n + c] = 1.0
    return rows, cols


def _diag_masks(n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(2n-1, n²) masks selecting cells on each main / anti-diagonal."""
    main = torch.zeros(2 * n - 1, n * n)
    anti = torch.zeros(2 * n - 1, n * n)
    for r in range(n):
        for c in range(n):
            main[r - c + n - 1, r * n + c] = 1.0
            anti[r + c, r * n + c] = 1.0
    return main, anti


# ---------------------------------------------------------------------------
# Constraint PFs
# ---------------------------------------------------------------------------


class CountBound(PF):
    """Queens counted per group satisfy a bound: masks·queens == 1 or ≤ 1."""

    def __init__(self, masks: torch.Tensor, exactly: bool):
        super().__init__()
        self.register_buffer("masks", masks)
        self.exactly = exactly

    def forward(self, inputs):
        counts = E.einsum(inputs["queens"], self.masks, "... i, g i -> ... g")
        if self.exactly:
            return Booleans.symbol(counts == 1, name="group")
        return Booleans.symbol(counts <= 1, name="group")


class Solved(PF):
    """Conjunction of all constraint groups.

    Parent constraint values are truth degrees: enter each via
    ``Booleans.symbol`` and combine with formal operations only — no dtype
    casts and no raw tensor ops (``torch.cat``, ...). Under
    ``model.relax(eps)`` those values arrive as wrapped log degrees, which
    ``.symbol`` passes through unchanged.
    """

    def forward(self, inputs):
        oks = []
        for key in ("rows", "columns", "main", "anti"):
            ok = Booleans.symbol(inputs[key])
            ok = ok.forall("group")
            oks.append(ok)
        return FOLTensor.conjunction(oks)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


def build_model() -> Relay:
    """The (exact) N-Queens model.

    For training, ``model.relax(eps)`` returns a relaxed view — same graph
    and parameters, every Boolean operation floored at ε — so each violated
    row/column/diagonal contributes log ε instead of the implicit numerical
    floor, giving graded per-group credit (see vi_n_queens.py).
    """
    row_masks, col_masks = _line_masks(N)
    main_masks, anti_masks = _diag_masks(N)

    with Relay() as model:
        Bernoulli("queens", dim=N * N, trainable=False)
        Constraint(
            "rows", CountBound(row_masks, exactly=True), dim=N, parents=["queens"]
        )
        Constraint(
            "columns", CountBound(col_masks, exactly=True), dim=N, parents=["queens"]
        )
        Constraint(
            "main",
            CountBound(main_masks, exactly=False),
            dim=2 * N - 1,
            parents=["queens"],
        )
        Constraint(
            "anti",
            CountBound(anti_masks, exactly=False),
            dim=2 * N - 1,
            parents=["queens"],
        )
        Constraint(
            "solved", Solved(), dim=1, parents=["rows", "columns", "main", "anti"]
        )
    return model


# ---------------------------------------------------------------------------
# Pretty-printing
# ---------------------------------------------------------------------------


def _print_board(board: torch.Tensor, header: str) -> None:
    print(f"\n{header}")
    for row in board.view(N, N).tolist():
        print(" ".join("Q" if c > 0.5 else "." for c in row))


def _board_from_coords(coords: list[tuple[int, int]]) -> torch.Tensor:
    board = torch.zeros(N * N)
    for r, c in coords:
        board[r * N + c] = 1.0
    return board


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    torch.manual_seed(42)
    model = build_model()
    analytic = Analytic()
    num_mc = 200_000

    # 1. Marginal P(solved=1) — Analytic exact vs MC noisy. One Evaluation
    # binds the observation; `variables=...` aggregates whatever it left free.
    observed = RelayQuantity(model)
    observed = Evaluation(observed, {"solved": 1.0})

    query = Aggregation(observed, variables=..., bimonoid=SumProduct, strategy=analytic)
    p_analytic = query().exp()

    mc = MC(num_samples=num_mc, proposal=model)
    query = Aggregation(observed, variables=..., bimonoid=SumProduct, strategy=mc)
    p_mc = query().exp()

    expected = NUM_SOLUTIONS[N] / 2 ** (N * N)
    print(
        f"P(solved=1)  Analytic = {p_analytic.item():.6e}  "
        f"(expected {expected:.6e})"
    )
    print(
        f"P(solved=1)  MC       = {p_mc.item():.6e}  "
        f"({num_mc:,} samples — noisy on rare events)"
    )
    assert torch.isclose(
        p_analytic, torch.tensor(expected), atol=1e-7
    ), f"Analytic marginal {p_analytic.item()} != expected {expected} for N={N}"

    # 2. P(solved=1 | queens = known-valid board) — must be 1.
    if N in KNOWN_VALID:
        valid_board = _board_from_coords(KNOWN_VALID[N])
        posterior = RelayQuantity(model)
        posterior = Conditional(posterior, {"queens": valid_board}, analytic)
        posterior = Evaluation(posterior, {"solved": 1.0})
        p_valid = posterior().exp()
        print(f"\nP(solved=1 | known-valid board) = {p_valid.item():.4f}")
        assert torch.isclose(p_valid, torch.tensor(1.0), atol=1e-5)

    # 3. P(solved=1 | queens = all-zero board) — must be 0.
    posterior = RelayQuantity(model)
    posterior = Conditional(posterior, {"queens": torch.zeros(N * N)}, analytic)
    posterior = Evaluation(posterior, {"solved": 1.0})
    p_empty = posterior().exp()
    print(f"P(solved=1 | empty board)       = {p_empty.item():.4f}")
    assert p_empty.item() < 1e-9

    # 4. Find every valid board analytically: TopK over the conditional ranks
    # boards by their posterior given solved=1.
    posterior = RelayQuantity(model)
    posterior = Conditional(posterior, {"solved": 1.0}, analytic)
    query = TopK(posterior, ..., analytic, k=NUM_SOLUTIONS[N])
    solutions = query()
    shares = solutions.weight.exp()
    for rank in range(len(solutions)):
        _print_board(
            solutions.witness["queens"][rank],
            header=f"Solution {rank + 1} of {NUM_SOLUTIONS[N]}  "
            f"P(board | solved=1) = {shares[rank].item():.4f}",
        )
    # Every solution is equally likely and together they carry all the mass.
    assert torch.allclose(shares, torch.full_like(shares, 1 / NUM_SOLUTIONS[N]))
    assert torch.isclose(solutions.total().exp(), torch.tensor(1.0), atol=1e-9)


if __name__ == "__main__":
    main()
