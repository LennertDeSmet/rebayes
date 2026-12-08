"""Sudoku example.

Models a 9x9 Sudoku puzzle as a probabilistic model over 9^3 binary variables
(one per cell-value pair, einops layout ``(row col value)``). Every Sudoku
rule is a ``Constraint`` node parameterised by a single ``ExactlyOnce`` PF —
the einops pattern *is* the constraint. ``solved`` is the conjunction of all
rules, written with ``FOLTensor`` operators.

Exact queries in a 729-variable model stay tractable when the board is
given: the ``Analytic`` strategy computes the deterministic constraint
nodes from the observed cells instead of enumerating them.

Run:
    uv run python examples/sudoku.py
"""

from __future__ import annotations

import einops as E
import torch

from rebayes.core.quantities import Conditional, Evaluation, RelayQuantity
from rebayes.core.strategies import Analytic
from rebayes.families import PF, Bernoulli, Constraint, Relay
from rebayes.formal import Booleans, FOLTensor

# ---------------------------------------------------------------------------
# Constraint PFs
# ---------------------------------------------------------------------------


class ExactlyOnce(PF):
    """Cells summed along the reduced axes must equal one everywhere."""

    def __init__(self, pattern: str, **axes: int):
        super().__init__()
        self.pattern = pattern
        self.axes = axes

    def forward(self, inputs):
        counts = E.reduce(inputs["cells"], self.pattern, "sum", **self.axes)
        return Booleans.symbol(counts == 1, name="cell")


class Solved(PF):
    """The puzzle is solved iff all four constraint types are satisfied."""

    def forward(self, inputs):
        constraints = []
        for key in ("rows", "columns", "boxes", "exclusive"):
            constraint = Booleans.symbol(inputs[key])
            constraint = constraint.forall("cell")
            constraints.append(constraint)

        solved = FOLTensor.conjunction(constraints)
        return solved


# ---------------------------------------------------------------------------
# Model construction
# ---------------------------------------------------------------------------


def build_model() -> Relay:
    with Relay() as model:
        Bernoulli("cells", dim=9**3)
        Constraint(
            "rows",
            ExactlyOnce(
                "... (row col value) -> ... (row value)", row=9, col=9, value=9
            ),
            dim=9**2,
            parents=["cells"],
        )
        Constraint(
            "columns",
            ExactlyOnce(
                "... (row col value) -> ... (col value)", row=9, col=9, value=9
            ),
            dim=9**2,
            parents=["cells"],
        )
        Constraint(
            "boxes",
            ExactlyOnce(
                "... (box_row local_row box_col local_col value) "
                "-> ... (box_row box_col value)",
                box_row=3,
                local_row=3,
                box_col=3,
                local_col=3,
                value=9,
            ),
            dim=9**2,
            parents=["cells"],
        )
        Constraint(
            "exclusive",
            ExactlyOnce("... (row col value) -> ... (row col)", row=9, col=9, value=9),
            dim=9**2,
            parents=["cells"],
        )
        Constraint(
            "solved",
            Solved(),
            dim=1,
            parents=["rows", "columns", "boxes", "exclusive"],
        )
    return model


# ---------------------------------------------------------------------------
# A known-valid grid: value at (r, c) is (3r + ⌊r/3⌋ + c) mod 9.
# ---------------------------------------------------------------------------


def valid_grid() -> torch.Tensor:
    cells = torch.zeros(9, 9, 9)
    for r in range(9):
        for c in range(9):
            v = (3 * r + r // 3 + c) % 9
            cells[r, c, v] = 1.0
    return cells.reshape(9**3)


def broken_grid() -> torch.Tensor:
    cells = valid_grid()
    cells = cells.reshape(9, 9, 9)
    # Overwrite cell (0, 1) with the value of cell (0, 0) — a row duplicate.
    cells[0, 1] = cells[0, 0]
    return cells.reshape(9**3)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    torch.manual_seed(42)
    model = build_model()
    analytic = Analytic()

    samples = model.sample(2, as_dict=True)
    print(f"cells sample shape:  {samples['cells'].shape}")
    print(f"rows sample shape:   {samples['rows'].shape}")
    print(f"solved sample shape: {samples['solved'].shape}")
    solved_flags = samples["solved"].squeeze(-1)
    print(f"solved (are these random grids valid Sudokus?): {solved_flags}")

    # Exact conditional queries: with `cells` given, the constraint nodes are
    # deterministic and computed — no enumeration over 2^729 configurations.
    posterior = RelayQuantity(model)
    posterior = Conditional(posterior, {"cells": valid_grid()}, analytic)
    posterior = Evaluation(posterior, {"solved": 1.0})
    p_valid = posterior().exp()
    print(f"\nP(solved=1 | valid grid)  = {p_valid.item():.4f}")
    assert torch.isclose(p_valid, torch.tensor(1.0), atol=1e-5)

    posterior = RelayQuantity(model)
    posterior = Conditional(posterior, {"cells": broken_grid()}, analytic)
    posterior = Evaluation(posterior, {"solved": 1.0})
    p_broken = posterior().exp()
    print(f"P(solved=1 | broken grid) = {p_broken.item():.4f}")
    assert p_broken.item() < 1e-9


if __name__ == "__main__":
    main()
