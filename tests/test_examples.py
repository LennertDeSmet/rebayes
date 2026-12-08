"""The examples (n_queens, sudoku, burglary, asia) keep their exact answers."""

from __future__ import annotations

import importlib.util
import math
from itertools import product
from pathlib import Path

import pytest
import torch

from rebayes.core.algebras import SumProduct
from rebayes.core.quantities import (
    Aggregation,
    Conditional,
    Evaluation,
    RelayQuantity,
    TopK,
)
from rebayes.core.strategies import Analytic

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
EPS = 0.1


def load_example(name: str):
    spec = importlib.util.spec_from_file_location(
        f"example_{name}", EXAMPLES / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def n_queens():
    return load_example("n_queens")


@pytest.fixture(scope="module")
def sudoku():
    return load_example("sudoku")


@pytest.fixture(scope="module")
def burglary():
    return load_example("burglary")


@pytest.fixture(scope="module")
def asia():
    return load_example("asia")


def ratio_conditional(example, model, query, given) -> dict[tuple, torch.Tensor]:
    """Return P(query | given) as P(query, given) / P(given), one marginal each."""
    analytic = Analytic()
    log_given = example.log_prob(model, given, analytic)
    domains = model.get_enumerable_domain()

    out = {}
    for combo in product(*[domains[v].tolist() for v in query]):
        joint = {**dict(zip(query, combo)), **given}
        log_joint = example.log_prob(model, joint, analytic)
        out[combo] = (log_joint - log_given).exp()
    return out


def assert_conditional_matches_ratio(example, model, query, given) -> None:
    expected = ratio_conditional(example, model, query, given)

    actual = example.conditional(model, query, given, Analytic())

    assert actual.keys() == expected.keys()
    for combo in expected:
        assert torch.allclose(actual[combo], expected[combo], atol=1e-6), combo
    total = torch.stack([p.sum() for p in actual.values()]).sum()
    assert torch.isclose(total, torch.tensor(1.0), atol=1e-5)


def solved_given(model, name: str, value: torch.Tensor) -> torch.Tensor:
    posterior = RelayQuantity(model)
    posterior = Conditional(posterior, {name: value}, Analytic())
    posterior = Evaluation(posterior, {"solved": 1.0})
    posterior = Aggregation(
        posterior, variables=..., bimonoid=SumProduct, strategy=Analytic()
    )
    return posterior().exp()


class TestNQueens:
    def test_script_runs_to_its_own_asserts(self, n_queens):
        n_queens.main()

    def test_marginal_counts_the_solutions(self, n_queens):
        model = n_queens.build_model()

        query = RelayQuantity(model)
        query = Evaluation(query, {"solved": 1.0})
        query = Aggregation(
            query, variables=..., bimonoid=SumProduct, strategy=Analytic()
        )
        p_solved = query().exp()

        expected = n_queens.NUM_SOLUTIONS[n_queens.N] / 2 ** (n_queens.N**2)
        assert torch.isclose(p_solved, torch.tensor(expected), atol=1e-9)

    def test_valid_board_is_solved_and_empty_board_is_not(self, n_queens):
        model = n_queens.build_model()
        valid = n_queens._board_from_coords(n_queens.KNOWN_VALID[n_queens.N])
        empty = torch.zeros(n_queens.N**2)

        assert torch.isclose(
            solved_given(model, "queens", valid), torch.tensor(1.0), atol=1e-5
        )
        assert solved_given(model, "queens", empty).item() < 1e-9

    def test_samples_keep_one_solved_flag_per_sample(self, n_queens):
        torch.manual_seed(0)
        model = n_queens.build_model()

        samples = model.sample(3, as_dict=True)

        assert samples["solved"].shape == (3, 1)
        assert samples["rows"].shape == (3, n_queens.N)

    def test_relaxed_empty_board_scores_each_violated_line(self, n_queens):
        # The empty board violates every row and every column; diagonals hold.
        model = n_queens.build_model()
        relaxed = model.relax(EPS)
        board = torch.zeros(n_queens.N**2)

        log_joint = relaxed.log_likelihood(
            {"queens": board, "solved": torch.tensor([1.0])}
        )
        log_prior = relaxed.log_likelihood({"queens": board})
        soft = (log_joint.sum() - log_prior.sum()).item()

        assert math.isclose(soft, 2 * n_queens.N * math.log(EPS), rel_tol=1e-5)

    def test_topk_over_conditional_ranks_the_solutions_by_posterior(self, n_queens):
        model = n_queens.build_model()
        k = n_queens.NUM_SOLUTIONS[n_queens.N]

        observed = RelayQuantity(model)
        observed = Evaluation(observed, {"solved": 1.0})
        observed = TopK(observed, ..., Analytic(), k=k)
        expected = observed()

        posterior = RelayQuantity(model)
        posterior = Conditional(posterior, {"solved": 1.0}, Analytic())
        posterior = TopK(posterior, ..., Analytic(), k=k)
        solutions = posterior()

        boards = {tuple(b.flatten().tolist()) for b in solutions.witness["queens"]}
        expected_boards = {
            tuple(b.flatten().tolist()) for b in expected.witness["queens"]
        }
        assert len(solutions) == k
        assert boards == expected_boards
        shares = solutions.weight.exp()
        assert torch.allclose(shares, torch.full_like(shares, 1 / k), atol=1e-6)
        assert torch.isclose(solutions.total().exp(), torch.tensor(1.0), atol=1e-6)


class TestSudoku:
    def test_script_runs_to_its_own_asserts(self, sudoku):
        sudoku.main()

    def test_valid_grid_is_solved_and_broken_grid_is_not(self, sudoku):
        model = sudoku.build_model()

        assert torch.isclose(
            solved_given(model, "cells", sudoku.valid_grid()),
            torch.tensor(1.0),
            atol=1e-5,
        )
        assert solved_given(model, "cells", sudoku.broken_grid()).item() < 1e-9

    def test_samples_keep_one_solved_flag_per_sample(self, sudoku):
        torch.manual_seed(0)
        model = sudoku.build_model()

        samples = model.sample(2, as_dict=True)

        assert samples["solved"].shape == (2, 1)
        assert samples["rows"].shape == (2, 81)


class TestBurglary:
    @pytest.mark.parametrize(
        "query, given",
        [
            (["earthquake"], {"alarm": 1.0, "john-calls": 1.0}),
            (["burglary", "alarm"], {"john-calls": 1.0, "mary-calls": 0.0}),
        ],
    )
    @pytest.mark.parametrize("builder", ["build_boolean_model", "build_cpt_model"])
    def test_conditional_equals_ratio_of_marginals(
        self, burglary, builder, query, given
    ):
        model = getattr(burglary, builder)()

        assert_conditional_matches_ratio(burglary, model, query, given)

    def test_boolean_and_cpt_conditionals_agree(self, burglary):
        boolean_model = burglary.build_boolean_model()
        cpt_model = burglary.build_cpt_model()

        burglary._print_conditional(
            boolean_model,
            cpt_model,
            query=["earthquake"],
            given={"alarm": 1.0, "john-calls": 1.0},
        )
        burglary._print_conditional(
            boolean_model,
            cpt_model,
            query=["burglary", "alarm"],
            given={"john-calls": 1.0, "mary-calls": 0.0},
        )


class TestAsia:
    def test_script_runs_to_its_own_asserts(self, asia):
        asia.main()

    @pytest.mark.parametrize(
        "query, given",
        [
            (["lung"], {"xray": 1.0}),
            (["lung"], {"xray": 1.0, "asia": 1.0}),
            (["smoke", "tub"], {"dysp": 1.0}),
        ],
    )
    def test_conditional_equals_ratio_of_marginals(self, asia, query, given):
        model = asia.build_model()

        assert_conditional_matches_ratio(asia, model, query, given)
