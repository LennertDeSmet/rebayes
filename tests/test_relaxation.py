"""Tests for relaxations as objects: ``Static`` and ``Anneal``.

``relax(ε)`` with a float equals ``relax(Static(ε))`` exactly, and every
relaxation that does not vary across literals returns a Python float, asserted
on the type because a 0-dim tensor would pass every value check.
"""

from __future__ import annotations

import math

import pytest
import torch

from rebayes.families import Bernoulli, Constraint, Relay
from rebayes.formal import Anneal, Booleans, Jitter, Static, relaxation_scope
from rebayes.formal.relaxation import floor_violations

EPS = 1e-12


def first_on(x):
    return Booleans.symbol(x[..., :1] == 1)


def second_on(x):
    return Booleans.symbol(x[..., 1:] == 1)


def build_model() -> Relay:
    """A non-trivial constraint graph: two leaves feeding a disjunction."""
    with Relay() as model:
        Bernoulli("x", dim=2, trainable=False)
        Constraint("c1", first_on, dim=1, parents=["x"])
        Constraint("c2", second_on, dim=1, parents=["x"])
        Constraint(
            "solved",
            lambda c1, c2: (Booleans.symbol(c1) | Booleans.symbol(c2)),
            dim=1,
            parents=["c1", "c2"],
        )
    return model


def log_likelihood(model, x_value: list[float]) -> torch.Tensor:
    return model.log_likelihood(
        {"x": torch.tensor(x_value), "solved": torch.tensor([1.0])}
    ).sum()


class TestStatic:
    def test_log_floor_is_a_python_float(self):
        # The fast path is selected on type, so assert the type, not just
        # the value: a 0-dim tensor here would silently route every
        # existing configuration through the tensor branch.
        floor = Static(EPS).log_floor(torch.zeros(3))
        assert isinstance(floor, float)
        assert floor == math.log(EPS)

    def test_log_floor_ignores_the_tensor(self):
        assert Static(0.1).log_floor(torch.zeros(2, 3)) == Static(0.1).log_floor(
            torch.full((7,), -float("inf"))
        )

    def test_registers_no_parameters(self):
        # ε is a hyper-parameter: nothing to learn, nothing for an
        # optimiser to pick up.
        assert list(Static(EPS).parameters()) == []

    @pytest.mark.parametrize("bad", [0.0, 1.0, -1e-3, 2.0])
    def test_out_of_range_epsilon_raises(self, bad):
        with pytest.raises(ValueError, match=r"\(0, 1\)"):
            Static(bad)


class TestFloatAndObjectAgree:
    def test_relax_float_matches_relax_static(self):
        # The headline equivalence: the float spelling and the object
        # spelling are the same relaxation, bit for bit.
        for x in ([0.0, 0.0], [1.0, 0.0], [1.0, 1.0]):
            via_float = log_likelihood(build_model().relax(EPS), x)
            via_object = log_likelihood(build_model().relax(Static(EPS)), x)
            assert torch.equal(via_float, via_object)

    def test_scope_float_matches_scope_static(self):
        with relaxation_scope(0.1):
            via_float = Booleans.symbol(torch.tensor([0, 1])).tensor
        with relaxation_scope(Static(0.1)):
            via_object = Booleans.symbol(torch.tensor([0, 1])).tensor
        assert torch.equal(via_float, via_object)

    def test_predicates_agree_too(self):
        # `_predicate` floors at its own site, separate from `_floor`.
        with relaxation_scope(0.1):
            via_float = Booleans.symbol(torch.tensor([1, 2]) == 2).tensor
        with relaxation_scope(Static(0.1)):
            via_object = Booleans.symbol(torch.tensor([1, 2]) == 2).tensor
        assert torch.equal(via_float, via_object)

    def test_relax_accepts_an_object_without_range_validation(self):
        # The (0, 1) check belongs to the float spelling; an object has
        # already validated itself.
        relaxed = build_model().relax(Static(EPS))
        assert relaxed.relaxation.epsilon == EPS


class TestFloorInvariants:
    @pytest.mark.parametrize("relaxation", [0.1, Static(0.1)])
    def test_floor_never_touches_a_finite_entry(self, relaxation):
        # Only -inf (an atomic violation) is lifted. A graded composite
        # below ε keeps its grading — this is what makes a formula's soft
        # value independent of how it is split across Constraint nodes.
        x = torch.tensor([-float("inf"), math.log(0.02), 0.0, -50.0])
        out = floor_violations(x, relaxation)
        assert out[0].item() == pytest.approx(math.log(0.1))
        assert torch.equal(out[1:], x[1:])

    def test_floor_is_identity_without_a_relaxation(self):
        x = torch.tensor([-float("inf"), 0.0])
        assert torch.equal(floor_violations(x, None), x)


class TestNoGradientReachesEpsilon:
    def test_backward_through_a_relaxed_loss_leaves_epsilon_alone(self):
        # ε is a hyper-parameter. A backward pass through a relaxed
        # likelihood must reach the model's parameters and nothing in the
        # relaxation.
        with Relay() as model:
            Bernoulli("x", dim=2)  # trainable, so there is a grad path
            Constraint("c1", first_on, dim=1, parents=["x"])
            Constraint(
                "solved",
                lambda c1: Booleans.symbol(c1),
                dim=1,
                parents=["c1"],
            )
        relaxed = model.relax(Static(0.1))

        loss = -relaxed.log_likelihood(
            {"x": torch.tensor([0.0, 0.0]), "solved": torch.tensor([1.0])}
        ).sum()
        loss.backward()
        assert any(p.grad is not None for p in relaxed.parameters())

        relaxation = relaxed.relaxation
        assert isinstance(relaxation, Static)
        assert list(relaxation.parameters()) == []
        assert not any(getattr(b, "requires_grad", False) for b in relaxation.buffers())


class TestAnnealLinear:
    """scale="linear" — for quantities with no log semantics (a jitter ratio)."""

    def test_endpoints_and_linearity(self):
        ramp = Anneal(0.5, 0.05, scale="linear")
        assert ramp.value == pytest.approx(0.5)
        ramp.set_progress(0.5)
        assert ramp.value == pytest.approx(0.275)
        ramp.set_progress(1.0)
        assert ramp.value == pytest.approx(0.05)

    def test_reaches_lo_at_warmup_frac_and_holds(self):
        ramp = Anneal(1.0, 0.0, warmup_frac=0.5, scale="linear")
        ramp.set_progress(0.25)
        assert ramp.value == pytest.approx(0.5)
        ramp.set_progress(0.5)
        assert ramp.value == pytest.approx(0.0)
        ramp.set_progress(1.0)
        assert ramp.value == pytest.approx(0.0)

    def test_may_anneal_to_zero(self):
        # Legal on a linear scale (and meaningful: a jitter ratio of 0 is
        # no jitter), whereas a geometric schedule has no path to zero.
        assert Anneal(1.0, 0.0, scale="linear").lo == 0.0
        with pytest.raises(ValueError, match="scale='log'"):
            Anneal(1.0, 0.0)

    def test_progress_clamps(self):
        ramp = Anneal(1.0, 0.1, scale="linear")
        ramp.set_progress(-1.0)
        assert ramp.progress == 0.0
        ramp.set_progress(7.0)
        assert ramp.progress == 1.0

    def test_progress_is_not_checkpointed(self):
        # A plain attribute, not a buffer: the training loop re-pushes it
        # every epoch, so it has no business in a state_dict.
        ramp = Anneal(1.0, 0.1, scale="linear")
        ramp.set_progress(0.5)
        assert ramp.state_dict() == {}

    @pytest.mark.parametrize("bad", [0.0, -0.1, 1.5])
    def test_invalid_warmup_frac_raises(self, bad):
        with pytest.raises(ValueError, match="warmup_frac"):
            Anneal(1.0, 0.1, warmup_frac=bad)

    def test_invalid_scale_raises(self):
        with pytest.raises(ValueError, match="scale"):
            Anneal(1.0, 0.1, scale="quadratic")

    @pytest.mark.parametrize("kwargs", [{"hi": 1.5}, {"lo": -0.1}])
    def test_out_of_range_endpoint_raises(self, kwargs):
        args = {"hi": 0.5, "lo": 0.05, "scale": "linear", **kwargs}
        with pytest.raises(ValueError, match=r"\[0, 1\]"):
            Anneal(**args)


class TestAnneal:
    def test_log_floor_is_a_python_float(self):
        # Annealing alone must never reach a tensor code path.
        assert isinstance(Anneal(1e-2, 1e-12).log_floor(torch.zeros(3)), float)

    def test_endpoints(self):
        anneal = Anneal(1e-2, 1e-12)
        assert anneal.log_floor(torch.zeros(1)) == pytest.approx(math.log(1e-2))
        anneal.set_progress(1.0)
        assert anneal.log_floor(torch.zeros(1)) == pytest.approx(math.log(1e-12))

    def test_is_log_linear_not_linear(self):
        # Halfway through training the *log* is halfway, so ε is the
        # geometric mean of the endpoints — not the arithmetic one. This is
        # the whole reason "log" is the default scale: log ε *is* the
        # per-violation penalty, so this moves barrier height linearly.
        anneal = Anneal(1e-2, 1e-12)
        anneal.set_progress(0.5)
        assert anneal.epsilon == pytest.approx(math.sqrt(1e-2 * 1e-12))

    def test_linear_scale_would_barely_move_the_penalty(self):
        # The contrast that makes the default matter: annealed linearly,
        # ε sits near its loose end for most of training.
        linear = Anneal(1e-2, 1e-12, scale="linear")
        linear.set_progress(0.5)
        assert linear.value == pytest.approx(5e-3)
        assert linear.log_floor(torch.zeros(1)) == pytest.approx(math.log(5e-3))

    def test_value_and_log_floor_agree(self):
        # Two readings of one number: `.value` for a plain schedule,
        # `log_floor` for the same thing read as a truth floor.
        for scale in ("log", "linear"):
            anneal = Anneal(1e-2, 1e-8, scale=scale)
            anneal.set_progress(0.3)
            assert anneal.log_floor(torch.zeros(1)) == pytest.approx(
                math.log(anneal.value)
            )

    def test_held_flat_past_warmup_frac(self):
        anneal = Anneal(1e-2, 1e-12, warmup_frac=0.5)
        anneal.set_progress(0.5)
        at_warmup = anneal.log_floor(torch.zeros(1))
        anneal.set_progress(1.0)
        assert anneal.log_floor(torch.zeros(1)) == pytest.approx(at_warmup)
        assert at_warmup == pytest.approx(math.log(1e-12))

    def test_eval_pins_at_hi_regardless_of_progress(self):
        # One fixed, comparable validation objective for the whole run.
        anneal = Anneal(1e-2, 1e-12)
        anneal.set_progress(1.0)
        anneal.eval()
        assert anneal.log_floor(torch.zeros(1)) == pytest.approx(math.log(1e-2))
        anneal.train()
        assert anneal.log_floor(torch.zeros(1)) == pytest.approx(math.log(1e-12))

    @pytest.mark.parametrize("kwargs", [{"hi": 0.0}, {"lo": 0.0}])
    def test_zero_endpoint_raises_under_log_scale(self, kwargs):
        args = {"hi": 1e-2, "lo": 1e-12, **kwargs}
        with pytest.raises(ValueError, match="scale='log'"):
            Anneal(**args)


class TestRelaySchedules:
    def test_finds_the_schedule_through_the_compiled_graph(self):
        anneal = Anneal(1e-2, 1e-12)
        relaxed = build_model().relax(anneal)
        # One relaxation serves every constraint node, so the shared
        # schedule is yielded exactly once.
        assert relaxed.schedules() == [anneal]

    def test_exact_relay_has_no_schedules(self):
        assert build_model().schedules() == []
        assert build_model().relax(EPS).schedules() == []

    def test_driving_schedules_moves_the_likelihood(self):
        anneal = Anneal(1e-2, 1e-12)
        relaxed = build_model().relax(anneal)

        loose = log_likelihood(relaxed, [0.0, 0.0])
        for schedule in relaxed.schedules():
            schedule.set_progress(1.0)
        tight = log_likelihood(relaxed, [0.0, 0.0])

        # Both constraints violated: the disjunction scores log(2ε).
        assert loose.item() == pytest.approx(math.log(2 * 1e-2) + 2 * math.log(0.5))
        assert tight.item() == pytest.approx(math.log(2 * 1e-12) + 2 * math.log(0.5))

    def test_relaxation_property_reports_the_single_object(self):
        anneal = Anneal(1e-2, 1e-12)
        assert build_model().relax(anneal).relaxation is anneal
        assert build_model().relax(EPS).relaxation == EPS
        assert build_model().relaxation is None

    def test_factor_shares_the_relaxation(self):
        # `factor` shares underlying modules, so driving the parent relay's
        # schedules moves the ε the ELBO's likelihood factor actually uses.
        anneal = Anneal(1e-2, 1e-12)
        relaxed = build_model().relax(anneal)
        likelihood = relaxed.factor("solved")
        assert likelihood.relaxation is anneal
        assert likelihood.schedules() == relaxed.schedules()


class TestEvalPropagation:
    def test_eval_reaches_the_relaxation_through_the_relay(self):
        # Structural, not arranged: the relaxation is a registered
        # submodule of every constraint PF, so Lightning's .eval() on the
        # enclosing module reaches it.
        anneal = Anneal(1e-2, 1e-12)
        relaxed = build_model().relax(anneal)
        relaxed.eval()
        assert not anneal.training
        relaxed.train()
        assert anneal.training

    def test_eval_pins_the_likelihood_at_hi(self):
        anneal = Anneal(1e-2, 1e-12)
        relaxed = build_model().relax(anneal)
        for schedule in relaxed.schedules():
            schedule.set_progress(1.0)

        relaxed.eval()
        at_eval = log_likelihood(relaxed, [0.0, 0.0])
        assert at_eval.item() == pytest.approx(math.log(2 * 1e-2) + 2 * math.log(0.5))


class TestJitter:
    def test_log_floor_is_a_tensor_shaped_like_the_operand(self):
        # The one relaxation that leaves the scalar fast path — and the
        # reason the fast path is selected on type rather than on value.
        floor = Jitter(Static(EPS), ratio=0.5).log_floor(torch.zeros(4, 3))
        assert isinstance(floor, torch.Tensor)
        assert floor.shape == (4, 3)

    def test_draws_lie_within_the_ratio_band(self):
        centre = math.log(EPS)
        floor = Jitter(Static(EPS), ratio=0.5).log_floor(torch.zeros(10_000))
        assert floor.min().item() >= 1.5 * centre - 1e-3
        assert floor.max().item() <= 0.5 * centre + 1e-3

    def test_entries_are_independent(self):
        # The failure this catches is the whole feature quietly not
        # happening: resolving ε once per call gives a constant tensor
        # that satisfies every band and mean check above.
        floor = Jitter(Static(EPS), ratio=0.5).log_floor(torch.zeros(1000))
        assert floor.unique().numel() > 900

    def test_expected_floor_is_the_base(self):
        # Jitter is not barrier lowering: the expected penalty per
        # violation is exactly what `base` says it is. What it removes is
        # the exact degeneracy between equally-violating configurations.
        floor = Jitter(Static(EPS), ratio=0.5).log_floor(torch.zeros(200_000))
        assert floor.mean().item() == pytest.approx(math.log(EPS), rel=1e-2)

    def test_every_call_redraws(self):
        jitter = Jitter(Static(EPS), ratio=0.5)
        x = torch.zeros(64)
        assert not torch.equal(jitter.log_floor(x), jitter.log_floor(x))

    def test_ratio_zero_still_takes_the_tensor_path(self):
        # Degenerate but load bearing: it is how the jittered contracted
        # clause is checked against the uniform one.
        floor = Jitter(Static(EPS), ratio=0.0).log_floor(torch.zeros(8))
        assert isinstance(floor, torch.Tensor)
        assert torch.allclose(floor, torch.full((8,), math.log(EPS)))

    def test_is_deterministic_under_its_own_seed(self):
        x = torch.zeros(32)
        first = Jitter(Static(EPS), ratio=0.5, seed=7).log_floor(x)
        second = Jitter(Static(EPS), ratio=0.5, seed=7).log_floor(x)
        assert torch.equal(first, second)

    def test_does_not_perturb_the_global_stream(self):
        # ε is drawn from a dedicated generator, so how many literals a
        # model's constraints happen to have cannot change the model
        # samples it draws.
        torch.manual_seed(0)
        before = torch.rand(4)
        Jitter(Static(EPS), ratio=0.5).log_floor(torch.zeros(1000))
        after = torch.rand(4)

        torch.manual_seed(0)
        assert torch.equal(before, torch.rand(4))
        assert torch.equal(after, torch.rand(4))

    def test_centres_on_the_current_annealed_value(self):
        # Composition, not competition: jitter spreads around a moving
        # centre rather than overwriting the anneal.
        anneal = Anneal(1e-2, 1e-12)
        jitter = Jitter(anneal, ratio=0.1)
        loose = jitter.log_floor(torch.zeros(20_000)).mean().item()
        anneal.set_progress(1.0)
        tight = jitter.log_floor(torch.zeros(20_000)).mean().item()
        assert loose == pytest.approx(math.log(1e-2), rel=1e-2)
        assert tight == pytest.approx(math.log(1e-12), rel=1e-2)

    def test_carries_no_gradient(self):
        floor = Jitter(Static(EPS), ratio=0.5).log_floor(torch.zeros(8))
        assert not floor.requires_grad

    def test_registers_no_parameters(self):
        jitter = Jitter(Anneal(1e-2, 1e-12), ratio=Anneal(0.5, 0.05, scale="linear"))
        assert list(jitter.parameters()) == []

    def test_eval_defers_to_the_base_and_draws_nothing(self):
        jitter = Jitter(Static(EPS), ratio=0.5)
        jitter.eval()
        floor = jitter.log_floor(torch.zeros(8))
        assert isinstance(floor, float)
        assert floor == math.log(EPS)

    def test_eval_under_an_annealed_base_pins_at_hi(self):
        anneal = Anneal(1e-2, 1e-12)
        jitter = Jitter(anneal, ratio=0.5)
        anneal.set_progress(1.0)
        jitter.eval()
        assert jitter.log_floor(torch.zeros(8)) == pytest.approx(math.log(1e-2))

    def test_epsilon_reports_the_centre(self):
        # What `ScheduleProgress` logs, so a scheduled run leaves a trace.
        assert Jitter(Static(EPS), ratio=0.5).epsilon == EPS
        assert Jitter(1e-6, ratio=0.5).epsilon == 1e-6

    @pytest.mark.parametrize("bad", [-0.1, 1.5])
    def test_out_of_range_ratio_raises(self, bad):
        with pytest.raises(ValueError, match=r"ratio"):
            Jitter(Static(EPS), ratio=bad)

    def test_out_of_range_base_raises(self):
        with pytest.raises(ValueError, match=r"\(0, 1\)"):
            Jitter(0.0, ratio=0.5)


class TestTensorFloorInFOL:
    def test_floor_never_touches_a_finite_entry(self):
        # The same invariant as the scalar path: only -inf, an atomic
        # violation, is lifted. A graded composite keeps its grading.
        x = torch.tensor([-float("inf"), math.log(0.02), 0.0, -50.0])
        out = floor_violations(x, Jitter(Static(0.1), ratio=0.5))
        assert out[0].item() != -float("inf")
        assert torch.equal(out[1:], x[1:])

    def test_term_gives_each_violated_literal_its_own_floor(self):
        with relaxation_scope(Jitter(Static(EPS), ratio=0.5)):
            out = Booleans.symbol(torch.zeros(500)).tensor
        assert out.unique().numel() > 400

    def test_satisfied_literals_stay_at_exactly_zero(self):
        with relaxation_scope(Jitter(Static(EPS), ratio=0.5)):
            out = Booleans.symbol(torch.ones(64)).tensor
        assert torch.equal(out, torch.zeros(64))

    def test_predicates_take_the_tensor_branch_too(self):
        with relaxation_scope(Jitter(Static(EPS), ratio=0.5)):
            out = Booleans.symbol(torch.zeros(500) == torch.ones(500)).tensor
        assert out.unique().numel() > 400


class TestRelayJitter:
    def test_chained_and_nested_spellings_agree(self):
        anneal_a, anneal_b = Anneal(1e-2, 1e-12), Anneal(1e-2, 1e-12)
        torch.manual_seed(0)
        nested = build_model().relax(Jitter(anneal_a, ratio=0.5))
        torch.manual_seed(0)
        chained = build_model().relax(anneal_b).jitter(ratio=0.5)
        assert torch.equal(
            log_likelihood(nested, [0.0, 0.0]), log_likelihood(chained, [0.0, 0.0])
        )

    def test_jitter_on_an_exact_relay_raises(self):
        with pytest.raises(ValueError, match="relax"):
            build_model().jitter(ratio=0.5)

    def test_schedules_reaches_through_the_jitter(self):
        # Both schedules are found without the training loop knowing the
        # graph holds a composition rather than a bare Anneal.
        eps = Anneal(1e-2, 1e-12)
        ratio = Anneal(0.5, 0.05, scale="linear")
        relaxed = build_model().relax(Jitter(eps, ratio=ratio))
        assert set(map(id, relaxed.schedules())) == {id(eps), id(ratio)}

    def test_eval_reaches_the_jitter_through_the_relay(self):
        jitter = Jitter(Static(EPS), ratio=0.5)
        relaxed = build_model().relax(jitter)
        relaxed.eval()
        assert not jitter.training
        # Structural propagation is the whole point: two eval forwards must
        # agree exactly, or every checkpoint compares noisy numbers.
        assert torch.equal(
            log_likelihood(relaxed, [0.0, 0.0]), log_likelihood(relaxed, [0.0, 0.0])
        )

    def test_training_forwards_differ(self):
        relaxed = build_model().relax(Jitter(Static(EPS), ratio=0.5))
        relaxed.train()
        assert not torch.equal(
            log_likelihood(relaxed, [0.0, 0.0]), log_likelihood(relaxed, [0.0, 0.0])
        )


class TestNegation:
    def test_relaxed_log_symbol_floors_violations(self):
        with relaxation_scope(EPS):
            out = Booleans.symbol(torch.tensor([0.0, -float("inf")]), space="log")
        assert torch.allclose(out.tensor, torch.tensor([0.0, math.log(EPS)]))

    @pytest.mark.parametrize("relaxation", [EPS, Jitter(Static(EPS), ratio=0.5)])
    def test_exact_truth_negates_to_the_floor(self, relaxation):
        with relaxation_scope(relaxation):
            x = Booleans.symbol(torch.tensor([1.0, 0.5]))
        out = ~x
        spread = 1.5 if isinstance(relaxation, Jitter) else 1.0
        assert torch.isfinite(out.tensor).all()
        assert out.tensor[0].item() >= spread * math.log(EPS) - 1e-3

    def test_near_truth_keeps_its_grading_below_the_floor(self):
        x = torch.tensor([-1e-14, -1e-15])
        with relaxation_scope(EPS):
            out = ~Booleans.symbol(x, space="log")
        assert torch.allclose(out.tensor, torch.tensor([-1e-14, -1e-15]).abs().log())
        assert (out.tensor < math.log(EPS)).all()

    def test_negating_exact_truth_has_a_finite_gradient(self):
        logit = torch.tensor([20.0, 3.0], requires_grad=True)
        with relaxation_scope(EPS):
            x = Booleans.symbol(torch.sigmoid(logit))
        out = ~x
        out.tensor.sum().backward()
        assert torch.sigmoid(logit)[0].item() == 1.0
        assert torch.isfinite(logit.grad).all()

    def test_negating_near_truth_has_a_finite_gradient(self):
        x = torch.tensor([-1e-30, -1e-20, -1e-17, -1e-10, -1.0, -50.0])
        x.requires_grad_(True)
        with relaxation_scope(EPS):
            out = ~Booleans.symbol(x, space="log")
        out.tensor.sum().backward()
        assert torch.isfinite(x.grad).all()

    def test_negation_away_from_truth_is_exact(self):
        p = torch.tensor([0.0, 0.25, 0.5, 0.75])
        with relaxation_scope(EPS):
            x = Booleans.symbol(p)
        out = ~x
        assert torch.allclose(out.tensor[1:], (1 - p[1:]).log())
