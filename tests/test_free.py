"""Tests for `Free(K, k)` and its carrier `Span`."""

from __future__ import annotations

import math
import re
from pathlib import Path

import pytest
import torch

from rebayes.core.algebras import ArgmaxProduct, Free, MaxProduct, Span, SumProduct
from rebayes.core.quantities import Aggregation, Evaluation, RelayQuantity, TopK
from rebayes.core.strategies import MC, SNIS, Analytic, analytic
from rebayes.families import Bernoulli, Relay


def build_dependent() -> Relay:
    # P(z=1 | x=0) = 0.3, P(z=1 | x=1) = 0.9  →  P(z=1) = 0.2·0.3 + 0.8·0.9
    cpt = torch.tensor([[0.3], [0.9]])
    model = Relay()
    model.add("x", Bernoulli(dim=1, pf=torch.tensor([0.8]), trainable=False))
    model.add("z", Bernoulli(dim=1, pf=cpt, parents=["x"]))
    return model


def marginal(model, observed, bimonoid, strategy):
    query = RelayQuantity(model)
    query = Evaluation(query, observed)
    return Aggregation(query, variables=..., bimonoid=bimonoid, strategy=strategy)


def table(rows: list[tuple[float, float]], module: Free) -> Span:
    """A one-column span with one batch column, from (witness, weight) rows."""
    witness = torch.tensor([[[w]] for w, _ in rows])
    weight = torch.tensor([[p] for _, p in rows])
    return Span(weight, {"v": witness}, module)


class TestArgmaxIsFreeMaxProduct:
    def test_argmax_product_is_the_alias(self):
        assert isinstance(ArgmaxProduct, Free)
        assert ArgmaxProduct.algebra is MaxProduct
        assert ArgmaxProduct.k == 1

    def test_argmax_keeps_its_weight(self):
        model = build_dependent()
        span = marginal(model, {"z": 1.0}, ArgmaxProduct, Analytic())()
        assert span["x"].sum().item() == 1.0
        assert span.weight.shape == (1, 1)
        assert torch.isclose(span.total().exp(), torch.tensor(0.8 * 0.9), atol=1e-6)


class TestUntruncatedReproducesEnumeration:
    def test_full_posterior_vector(self):
        model = build_dependent()
        span = marginal(model, {"z": 1.0}, Free(SumProduct), Analytic())()
        assert len(span) == 2
        joint = torch.tensor([0.2 * 0.3, 0.8 * 0.9])
        assert torch.allclose(span.weight.reshape(-1).exp(), joint, atol=1e-6)

    def test_total_equals_the_plain_sum_product(self):
        model = build_dependent()
        span = marginal(model, {"z": 1.0}, Free(SumProduct), Analytic())()
        plain = marginal(model, {"z": 1.0}, SumProduct, Analytic())()
        assert torch.allclose(span.total(), plain, atol=1e-6)


class TestGrouping:
    ROWS = [(0.0, 0.20), (1.0, 0.10), (0.0, 0.30), (0.0, 0.05), (2.0, 0.05)]

    def test_sum_product_adds_equal_witnesses(self):
        module = Free(SumProduct, 2)
        span = module.oplus(table(self.ROWS, module), dim=0, space="nat")
        assert torch.allclose(span.weight.reshape(-1), torch.tensor([0.55, 0.10]))
        assert torch.allclose(span["v"].reshape(-1), torch.tensor([0.0, 1.0]))

    def test_max_product_maximises_over_equal_witnesses(self):
        module = Free(MaxProduct, 2)
        span = module.oplus(table(self.ROWS, module), dim=0, space="nat")
        assert torch.allclose(span.weight.reshape(-1), torch.tensor([0.30, 0.10]))
        assert torch.allclose(span["v"].reshape(-1), torch.tensor([0.0, 1.0]))

    def test_grouping_in_log_space_matches_natural_space(self):
        module = Free(SumProduct, 2)
        log_rows = [(w, math.log(p)) for w, p in self.ROWS]
        span = module.oplus(table(log_rows, module), dim=0, space="log")
        assert torch.allclose(
            span.weight.reshape(-1).exp(), torch.tensor([0.55, 0.10]), atol=1e-6
        )

    def test_order_independence(self):
        module = Free(SumProduct, 3)
        span = module.oplus(table(self.ROWS, module), dim=0, space="nat")
        shuffled = module.oplus(table(self.ROWS[::-1], module), dim=0, space="nat")
        assert torch.allclose(span.weight, shuffled.weight)
        assert torch.allclose(span["v"], shuffled["v"])

    def test_a_zero_row_is_the_identity(self):
        module = Free(SumProduct, 3)
        span = module.oplus(table(self.ROWS, module), dim=0, space="nat")
        padded = module.oplus(
            table([*self.ROWS, (7.0, 0.0)], module), dim=0, space="nat"
        )
        assert torch.allclose(span.weight, padded.weight)
        assert torch.allclose(span["v"], padded["v"])

    def test_wide_batched_witnesses_group_exactly(self):
        # A single packed int64 key would overflow at this width, so the row
        # spans several key words; check the grouping against a brute force.
        torch.manual_seed(0)
        pool = torch.randint(0, 12, (8, 18)).float()
        pick = torch.randint(0, 8, (100, 3))
        weight = torch.rand(100, 3).log()

        module = Free(SumProduct, 4)
        span = module.oplus(Span(weight, {"h": pool[pick]}, module), dim=0, space="log")
        for column in range(3):
            groups = {}
            for row in range(100):
                key = pick[row, column].item()
                groups[key] = torch.logaddexp(
                    groups.get(key, torch.tensor(-float("inf"))), weight[row, column]
                )
            best = sorted(groups.items(), key=lambda group: -group[1])[:4]
            assert torch.allclose(
                span.weight[:, column],
                torch.tensor([total for _, total in best]),
                atol=1e-5,
            )
            for rank, (key, _) in enumerate(best):
                assert torch.equal(span.witness["h"][rank, column], pool[key])

    def test_continuous_witnesses_are_not_grouped(self):
        module = Free(SumProduct, 2)
        rows = [(0.5, 0.2), (0.5, 0.3)]
        span = module.oplus(table(rows, module), dim=0, space="nat")
        assert torch.allclose(span.weight.reshape(-1), torch.tensor([0.3, 0.2]))


class TestUnits:
    def test_zero_is_the_empty_table(self):
        module = Free(SumProduct)
        assert len(module.zero()) == 0
        assert module.zero().total() == -float("inf")
        assert module.zero(space="nat").total(space="nat") == 0.0

    def test_one_is_the_empty_assignment_at_weight_one(self):
        module = Free(SumProduct)
        assert len(module.one()) == 1
        assert module.one().total() == 0.0
        assert module.one().witness == {}


class TestConvolution:
    def test_witnesses_merge_and_weights_multiply(self):
        module = Free(SumProduct)
        left = Span(
            torch.tensor([math.log(0.2), math.log(0.8)]),
            {"x": torch.tensor([[0.0], [1.0]])},
            module,
        )
        right = Span(
            torch.tensor([math.log(0.5)]), {"y": torch.tensor([[1.0]])}, module
        )
        span = module.otimes([left, right], space="log")
        assert torch.allclose(span.weight.exp(), torch.tensor([0.1, 0.4]), atol=1e-6)
        assert torch.allclose(span.witness["x"], torch.tensor([[0.0], [1.0]]))
        assert torch.allclose(span.witness["y"], torch.tensor([[1.0], [1.0]]))

    def test_one_is_the_identity(self):
        module = Free(SumProduct)
        span = Span(
            torch.tensor([math.log(0.2), math.log(0.8)]),
            {"x": torch.tensor([[0.0], [1.0]])},
            module,
        )
        got = module.otimes([span, module.one()], space="log")
        assert torch.allclose(got.weight, span.weight, atol=1e-6)
        assert torch.allclose(got.witness["x"], span.witness["x"])

    def test_shared_witnesses_raise(self):
        module = Free(SumProduct)
        span = Span(torch.tensor([0.0]), {"x": torch.tensor([[1.0]])}, module)
        with pytest.raises(ValueError, match="disjoint"):
            module.otimes([span, span])

    def test_a_single_span_is_not_a_product(self):
        module = Free(SumProduct)
        span = Span(torch.tensor([0.0]), {"x": torch.tensor([[1.0]])}, module)
        with pytest.raises(TypeError, match="disjoint"):
            module.otimes(span)


class TestSpanIsAReadOut:
    def test_composition_raises(self):
        model = build_dependent()
        query = marginal(model, {"z": 1.0}, ArgmaxProduct, Analytic())
        query = query + marginal(model, {"z": 1.0}, SumProduct, Analytic())
        with pytest.raises(TypeError, match="read-out"):
            query()

    def test_expectation_path_raises(self):
        model = build_dependent()
        query = marginal(model, {"z": 1.0}, Free(SumProduct, 2), MC(4, proposal=model))
        with pytest.raises(TypeError, match="read-out"):
            query(proposal=model)


class TestSNIS:
    def test_untruncated_total_matches_the_plain_aggregation(self):
        model = build_dependent()
        target = Evaluation(RelayQuantity(model), {"z": 1.0})
        strategy = SNIS(64, proposal=model, target=target)

        torch.manual_seed(0)
        span = Aggregation(
            target, variables=["x"], bimonoid=Free(SumProduct), strategy=strategy
        )()
        torch.manual_seed(0)
        plain = Aggregation(
            target, variables=["x"], bimonoid=SumProduct, strategy=strategy
        )()
        assert torch.allclose(span.total(), plain, atol=1e-5)

    def test_truncation_keeps_the_heaviest_row(self):
        model = build_dependent()
        target = Evaluation(RelayQuantity(model), {"z": 1.0})
        strategy = SNIS(64, proposal=model, target=target)

        torch.manual_seed(0)
        span = Aggregation(
            target, variables=["x"], bimonoid=Free(SumProduct, 1), strategy=strategy
        )()
        torch.manual_seed(0)
        plain = Aggregation(
            target, variables=["x"], bimonoid=SumProduct, strategy=strategy
        )()
        assert len(span) == 1
        assert torch.allclose(span["x"].reshape(-1), torch.tensor([1.0]))
        assert span.total().item() < plain.item()


class TestMonteCarlo:
    def test_top_k_from_sampling(self):
        torch.manual_seed(0)
        model = build_dependent()
        query = RelayQuantity(model)
        query = Evaluation(query, {"z": 1.0})
        query = Aggregation(
            query,
            variables=["x"],
            bimonoid=Free(SumProduct, 2),
            strategy=MC(num_samples=64, proposal=model),
        )
        span = query()
        assert len(span) == 2
        assert torch.allclose(span["x"].reshape(-1), torch.tensor([1.0, 0.0]))
        assert torch.isclose(
            span.total().exp(), torch.tensor(0.2 * 0.3 + 0.8 * 0.9), atol=0.05
        )


class TestTopK:
    def test_is_the_free_aggregation_spelled_out(self):
        model = build_dependent()
        query = Evaluation(RelayQuantity(model), {"z": 1.0})
        span = TopK(query, ["x"], Analytic(), k=2)()
        spelled = Aggregation(
            query, variables=["x"], bimonoid=Free(SumProduct, 2), strategy=Analytic()
        )()
        assert torch.allclose(span.weight, spelled.weight)
        assert torch.allclose(span.witness["x"], spelled.witness["x"])

    def test_ranks_by_mass_and_carries_the_weight(self):
        model = build_dependent()
        query = Evaluation(RelayQuantity(model), {"z": 1.0})
        span = TopK(query, ["x"], Analytic(), k=2)()
        assert torch.allclose(span.witness["x"].reshape(-1), torch.tensor([1.0, 0.0]))
        assert torch.allclose(
            span.weight.exp().reshape(-1), torch.tensor([0.72, 0.06]), atol=1e-6
        )

    def test_max_product_at_k_one_is_the_argmax(self):
        model = build_dependent()
        query = Evaluation(RelayQuantity(model), {"z": 1.0})
        span = TopK(query, ..., Analytic(), bimonoid=MaxProduct)()
        assert span["x"].sum().item() == 1.0
        assert torch.isclose(span.total().exp(), torch.tensor(0.72), atol=1e-6)

    def test_quantity_method_matches_the_class(self):
        model = build_dependent()
        query = Evaluation(RelayQuantity(model), {"z": 1.0})
        span = query.top_k(["x"], Analytic(), k=2)()
        assert torch.allclose(span.weight, TopK(query, ["x"], Analytic(), k=2)().weight)


def shown_lines(capsys) -> list[str]:
    """The lines printed by `Span.show`."""
    return capsys.readouterr().out.strip().splitlines()


def shown_witnesses(capsys) -> list[float]:
    """The first value of the `v=` field on each printed line, list or scalar."""
    lines = shown_lines(capsys)
    matches = [re.search(r"v=\[?(-?[\d.]+)", line) for line in lines]
    return [float(match.group(1)) for match in matches]


class TestNormaliseAndShow:
    rows = [(0.0, 0.1), (1.0, 0.5), (2.0, 0.2)]

    def log_span(self, algebra=SumProduct) -> Span:
        module = Free(algebra)
        span = table(self.rows, module)
        return Span(torch.log(span.weight), span.witness, module)

    def test_normalise_in_log_space_logsumexps_to_zero(self):
        span = self.log_span().normalise()
        assert isinstance(span, Span)
        assert torch.allclose(span.weight.logsumexp(dim=0), torch.zeros(1), atol=1e-6)
        assert torch.allclose(
            span.weight.exp().reshape(-1), torch.tensor([0.125, 0.625, 0.25])
        )

    def test_normalise_in_natural_space_sums_to_one(self):
        span = table(self.rows, Free(SumProduct)).normalise(space="nat")
        assert torch.allclose(span.weight.sum(dim=0), torch.ones(1), atol=1e-6)
        assert torch.allclose(
            span.weight.reshape(-1), torch.tensor([0.125, 0.625, 0.25])
        )

    def test_normalise_leaves_the_input_and_witnesses_untouched(self):
        span = self.log_span()
        before = span.weight.clone()
        normalised = span.normalise()
        assert normalised is not span
        assert torch.equal(span.weight, before)
        assert normalised.witness["v"] is span.witness["v"]
        assert normalised.module is span.module

    def test_normalise_sums_to_one_for_a_max_product_span(self):
        span = self.log_span(MaxProduct).normalise()
        assert torch.allclose(span.weight.logsumexp(dim=0), torch.zeros(1), atol=1e-6)

    def test_show_prints_the_k_best_rows_in_descending_weight(self, capsys):
        self.log_span().show(k=2)
        assert shown_witnesses(capsys) == [1.0, 2.0]

    def test_show_prints_every_row_when_k_exceeds_them(self, capsys):
        self.log_span().show(k=10)
        assert shown_witnesses(capsys) == [1.0, 2.0, 0.0]

    def test_show_prints_witness_lists_and_probabilities(self, capsys):
        self.log_span().normalise().show(k=3)
        assert shown_lines(capsys) == [
            "v=[1]  p=0.625",
            "v=[2]  p=0.250",
            "v=[0]  p=0.125",
        ]

    def test_show_does_not_normalise(self, capsys):
        self.log_span().show(k=3)
        assert shown_lines(capsys) == [
            "v=[1]  p=0.500",
            "v=[2]  p=0.200",
            "v=[0]  p=0.100",
        ]

    def test_show_in_natural_space_prints_weights_as_is(self, capsys):
        table(self.rows, Free(SumProduct)).show(k=1, space="nat")
        assert shown_lines(capsys) == ["v=[1]  p=0.500"]

    def test_show_flattens_witnesses_and_keeps_fractional_values(self, capsys):
        weight = torch.log(torch.tensor([[0.3]]))
        witness = {
            "a": torch.tensor([[[1.0, 3.0]]]),
            "b": torch.tensor([[[0.5]]]),
        }
        Span(weight, witness, Free(SumProduct)).show(k=1)
        assert shown_lines(capsys) == ["a=[1, 3]  b=[0.5]  p=0.300"]

    def test_show_prints_a_mixed_witness_as_floats(self, capsys):
        weight = torch.log(torch.tensor([[0.3]]))
        witness = {"a": torch.tensor([[[1.0, 0.5]]])}
        Span(weight, witness, Free(SumProduct)).show(k=1)
        assert shown_lines(capsys) == ["a=[1.0, 0.5]  p=0.300"]

    def test_show_refuses_a_span_with_several_batch_entries(self, capsys):
        weight = torch.log(torch.tensor([[0.3, 0.6]]))
        witness = {"v": torch.tensor([[[1.0], [2.0]]])}
        span = Span(weight, witness, Free(SumProduct))
        with pytest.raises(ValueError, match="batch"):
            span.show(k=1)
        assert shown_lines(capsys) == []

    def test_show_prints_nothing_for_an_empty_span(self, capsys):
        Free(SumProduct).zero().show()
        assert shown_lines(capsys) == []


def test_no_bimonoid_identity_comparison_in_the_strategies():
    strategies = Path(analytic.__file__).parent
    for name in ["analytic.py", "mc.py"]:
        assert "bimonoid ==" not in (strategies / name).read_text()
