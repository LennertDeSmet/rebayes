"""Tests for the explicit parametrisation= kwarg on all family variants."""

from __future__ import annotations

import math

import pytest
import torch
from torch import Tensor

from rebayes.families import Bernoulli, Beta, Categorical, Delta, Gaussian, Uniform
from rebayes.families.base import PF

# ---------------------------------------------------------------------------
# Helper PFs
# ---------------------------------------------------------------------------


class ConstBernoulliPF(PF):
    def __init__(self, value: Tensor):
        super().__init__()
        self.register_buffer("value", value)

    def forward(self, inputs):
        batch = inputs[next(iter(inputs))].shape[:-1]
        return self.value.expand(batch + self.value.shape)


class ConstCatPF(PF):
    def __init__(self, value: Tensor):
        super().__init__()
        self.register_buffer("value", value)

    def forward(self, inputs):
        batch = inputs[next(iter(inputs))].shape[:-1]
        return self.value.expand(batch + self.value.shape)


class ConstGaussianPF(PF):
    def __init__(self, value: Tensor):
        super().__init__()
        self.register_buffer("value", value)

    def forward(self, inputs):
        batch = inputs[next(iter(inputs))].shape[:-1]
        return self.value.expand(batch + self.value.shape)


class ConstBetaPF(PF):
    def __init__(self, value: Tensor):
        super().__init__()
        self.register_buffer("value", value)

    def forward(self, inputs):
        batch = inputs[next(iter(inputs))].shape[:-1]
        return self.value.expand(batch + self.value.shape)


# ---------------------------------------------------------------------------
# Bernoulli parametrisation tests
# ---------------------------------------------------------------------------


class TestBernoulliParametrisation:
    def _cond(self, parametrisation):
        """Conditional Bernoulli(dim=1) with a constant PF."""
        return Bernoulli(
            dim=1,
            pf=ConstBernoulliPF(torch.tensor([0.0])),
            parents=["x"],
            parametrisation=parametrisation,
        )

    def test_default_is_logit(self):
        fam = Bernoulli(dim=1, pf=ConstBernoulliPF(torch.tensor([0.0])), parents=["x"])
        assert fam.parametrisation == "logit"

    def test_invalid_parametrisation_raises(self):
        with pytest.raises(ValueError, match="Unknown Bernoulli parametrisation"):
            Bernoulli(
                dim=1,
                pf=ConstBernoulliPF(torch.tensor([0.0])),
                parents=["x"],
                parametrisation="bad",
            )

    def test_logit_parametrisation(self):
        """logit=0 → log-sigmoid(0) = -log(2) → prob = 0.5."""
        fam = self._cond("logit")
        cond = [torch.zeros(1, 1)]
        ll = fam.log_likelihood(torch.ones(1, 1, dtype=torch.float32), cond)
        expected = math.log(0.5)
        assert abs(ll.item() - expected) < 1e-4

    def test_prob_parametrisation(self):
        """prob=0.8 → log(0.8) ≈ -0.2231."""
        pf = ConstBernoulliPF(torch.tensor([0.8]))
        fam = Bernoulli(dim=1, pf=pf, parents=["x"], parametrisation="prob")
        cond = [torch.zeros(1, 1)]
        ll = fam.log_likelihood(torch.ones(1, 1, dtype=torch.float32), cond)
        expected = math.log(0.8)
        assert abs(ll.item() - expected) < 1e-4

    def test_log_prob_parametrisation(self):
        """log_prob=-0.5 → p(x=1) = exp(-0.5)."""
        pf = ConstBernoulliPF(torch.tensor([-0.5]))
        fam = Bernoulli(dim=1, pf=pf, parents=["x"], parametrisation="log_prob")
        cond = [torch.zeros(1, 1)]
        ll = fam.log_likelihood(torch.ones(1, 1, dtype=torch.float32), cond)
        assert abs(ll.item() - (-0.5)) < 1e-4

    def test_prob_out_of_domain_raises(self):
        """Prob > 1 should raise at param time."""
        pf = ConstBernoulliPF(torch.tensor([1.5]))
        fam = Bernoulli(dim=1, pf=pf, parents=["x"], parametrisation="prob")
        with pytest.raises((ValueError, Exception)):
            fam.log_likelihood(torch.ones(1, 1), [torch.zeros(1, 1)])

    def test_negative_prob_is_reported_in_natural_space(self):
        from rebayes.core.algebras import DomainError

        pf = ConstBernoulliPF(torch.tensor([-0.5]))
        fam = Bernoulli(dim=1, pf=pf, parents=["x"], parametrisation="prob")
        with pytest.raises(DomainError, match=r"Offending values: \[-0\.5\]"):
            fam.log_likelihood(torch.ones(1, 1), [torch.zeros(1, 1)])

    def test_log_prob_positive_raises(self):
        """log_prob > 0 should raise."""
        from rebayes.core.algebras import DomainError

        pf = ConstBernoulliPF(torch.tensor([0.5]))
        fam = Bernoulli(dim=1, pf=pf, parents=["x"], parametrisation="log_prob")
        with pytest.raises(
            DomainError, match=r"Bernoulli\(parametrisation='log_prob'\)"
        ):
            fam.log_likelihood(torch.ones(1, 1), [torch.zeros(1, 1)])

    def test_plain_accepts_parametrisation(self):
        fam = Bernoulli(dim=2, parametrisation="logit")
        assert fam.parametrisation == "logit"

    def test_all_variants_accept_parametrisation(self):
        """Plain, data, conditional all accept parametrisation= without error."""
        Bernoulli(dim=1, parametrisation="logit")
        Bernoulli(
            dim=1, pf=ConstBernoulliPF(torch.tensor([0.0])), parametrisation="logit"
        )
        Bernoulli(
            dim=1,
            pf=ConstBernoulliPF(torch.tensor([0.0])),
            parents=["x"],
            parametrisation="logit",
        )


# ---------------------------------------------------------------------------
# Categorical parametrisation tests
# ---------------------------------------------------------------------------


class TestCategoricalParametrisation:
    def test_default_is_logit(self):
        pf = ConstCatPF(torch.zeros(1, 3))
        fam = Categorical(dim=1, num_categories=3, pf=pf, parents=["x"])
        assert fam.parametrisation == "logit"

    def test_invalid_raises(self):
        pf = ConstCatPF(torch.zeros(1, 3))
        with pytest.raises(ValueError, match="Unknown Categorical"):
            Categorical(
                dim=1, num_categories=3, pf=pf, parents=["x"], parametrisation="bad"
            )

    def test_logit_passthrough(self):
        """Equal logits → uniform probs → ll = -log(3)."""
        pf = ConstCatPF(torch.zeros(1, 3))
        fam = Categorical(
            dim=1, num_categories=3, pf=pf, parents=["x"], parametrisation="logit"
        )
        cond = [torch.zeros(1, 1)]
        x = torch.zeros(1, 1, dtype=torch.long)
        ll = fam.log_likelihood(x, cond)
        assert abs(ll.item() - math.log(1 / 3)) < 1e-4

    def test_prob_parametrisation(self):
        """Probs [0.5, 0.3, 0.2] → ll(x=0) = log(0.5)."""
        pf = ConstCatPF(torch.tensor([[0.5, 0.3, 0.2]]))
        fam = Categorical(
            dim=1, num_categories=3, pf=pf, parents=["x"], parametrisation="prob"
        )
        cond = [torch.zeros(1, 1)]
        x = torch.zeros(1, 1, dtype=torch.long)
        ll = fam.log_likelihood(x, cond)
        assert abs(ll.item() - math.log(0.5)) < 1e-4

    def test_negative_prob_is_reported_in_natural_space(self):
        from rebayes.core.algebras import DomainError

        pf = ConstCatPF(torch.tensor([[-0.5, 1.5]]))
        fam = Categorical(
            dim=1, num_categories=2, pf=pf, parents=["x"], parametrisation="prob"
        )
        cond = [torch.zeros(1, 1)]
        x = torch.zeros(1, 1, dtype=torch.long)
        with pytest.raises(DomainError, match=r"Offending values: \[-0\.5, 1\.5\]"):
            fam.log_likelihood(x, cond)

    def test_log_prob_parametrisation(self):
        """log-probs that sum to 1."""
        raw_probs = torch.tensor([[0.5, 0.3, 0.2]])
        log_probs = torch.log(raw_probs)
        pf = ConstCatPF(log_probs)
        fam = Categorical(
            dim=1, num_categories=3, pf=pf, parents=["x"], parametrisation="log_prob"
        )
        cond = [torch.zeros(1, 1)]
        x = torch.zeros(1, 1, dtype=torch.long)
        ll = fam.log_likelihood(x, cond)
        assert abs(ll.item() - math.log(0.5)) < 1e-4

    def test_plain_accepts_parametrisation(self):
        fam = Categorical(dim=1, num_categories=3, parametrisation="logit")
        assert fam.parametrisation == "logit"

    def test_zero_probability_scores_minus_inf(self):
        """An impossible category scores -inf, not a dtype floor."""
        pf = ConstCatPF(torch.tensor([[0.0, 0.5, 0.5]]))
        fam = Categorical(
            dim=1, num_categories=3, pf=pf, parents=["x"], parametrisation="prob"
        )
        cond = [torch.zeros(1, 1)]
        impossible = fam.log_likelihood(torch.zeros(1, 1, dtype=torch.long), cond)
        possible = fam.log_likelihood(torch.ones(1, 1, dtype=torch.long), cond)
        assert impossible.item() == -float("inf")
        assert abs(possible.item() - math.log(0.5)) < 1e-4

    def test_zero_probability_does_not_poison_other_dimensions(self):
        """0 * -inf is nan; the one-hot must select, not multiply."""
        probs = torch.tensor([0.0, 0.5, 0.5, 0.2, 0.3, 0.5]).view(1, 6)
        pf = ConstCatPF(probs)
        fam = Categorical(
            dim=2, num_categories=3, pf=pf, parents=["x"], parametrisation="prob"
        )
        cond = [torch.zeros(1, 1)]
        x = torch.tensor([[1, 0]])
        ll = fam.log_likelihood(x, cond)
        assert not torch.isnan(ll).any()
        assert abs(ll.item() - math.log(0.5 * 0.2)) < 1e-4


# ---------------------------------------------------------------------------
# Gaussian parametrisation tests
# ---------------------------------------------------------------------------


class TestGaussianParametrisation:
    def test_default_is_mean_log_std(self):
        pf = ConstGaussianPF(torch.tensor([[0.0, 0.0]]))
        fam = Gaussian(dim=1, pf=pf, parents=["x"])
        assert fam.parametrisation == ("mean", "log_std")

    def test_invalid_scale_raises(self):
        pf = ConstGaussianPF(torch.tensor([[0.0, 0.0]]))
        with pytest.raises(ValueError, match="scale parametrisation"):
            Gaussian(dim=1, pf=pf, parents=["x"], parametrisation=("mean", "bad"))

    def test_log_std_passthrough(self):
        """mean=0, log_std=0 → std=1 → ll(x=0) = -0.5*log(2π)."""
        pf = ConstGaussianPF(torch.tensor([[0.0, 0.0]]))
        fam = Gaussian(dim=1, pf=pf, parents=["x"], parametrisation=("mean", "log_std"))
        cond = [torch.zeros(1, 1)]
        x = torch.zeros(1, 1)
        ll = fam.log_likelihood(x, cond)
        expected = -0.5 * math.log(2 * math.pi)
        assert abs(ll.item() - expected) < 1e-4

    def test_std_parametrisation(self):
        """mean=0, std=1 → same as log_std=0."""
        pf = ConstGaussianPF(torch.tensor([[0.0, 1.0]]))
        fam = Gaussian(dim=1, pf=pf, parents=["x"], parametrisation=("mean", "std"))
        cond = [torch.zeros(1, 1)]
        x = torch.zeros(1, 1)
        ll = fam.log_likelihood(x, cond)
        expected = -0.5 * math.log(2 * math.pi)
        assert abs(ll.item() - expected) < 1e-4

    def test_var_parametrisation(self):
        """mean=0, var=1 → log_std = 0.5*log(1) = 0 → same."""
        pf = ConstGaussianPF(torch.tensor([[0.0, 1.0]]))
        fam = Gaussian(dim=1, pf=pf, parents=["x"], parametrisation=("mean", "var"))
        cond = [torch.zeros(1, 1)]
        x = torch.zeros(1, 1)
        ll = fam.log_likelihood(x, cond)
        expected = -0.5 * math.log(2 * math.pi)
        assert abs(ll.item() - expected) < 1e-4

    def test_log_var_parametrisation(self):
        """mean=0, log_var=0 → var=1 → log_std=0."""
        pf = ConstGaussianPF(torch.tensor([[0.0, 0.0]]))
        fam = Gaussian(dim=1, pf=pf, parents=["x"], parametrisation=("mean", "log_var"))
        cond = [torch.zeros(1, 1)]
        x = torch.zeros(1, 1)
        ll = fam.log_likelihood(x, cond)
        expected = -0.5 * math.log(2 * math.pi)
        assert abs(ll.item() - expected) < 1e-4

    def test_std_non_positive_raises(self):
        from rebayes.core.algebras import DomainError

        pf = ConstGaussianPF(torch.tensor([[0.0, -1.0]]))
        fam = Gaussian(dim=1, pf=pf, parents=["x"], parametrisation=("mean", "std"))
        with pytest.raises(DomainError, match=r"^Parameter 'std'"):
            fam.log_likelihood(torch.zeros(1, 1), [torch.zeros(1, 1)])

    def test_zero_std_and_var_raise(self):
        from rebayes.core.algebras import DomainError

        for scale in ("std", "var"):
            pf = ConstGaussianPF(torch.tensor([[0.0, 0.0]]))
            fam = Gaussian(dim=1, pf=pf, parents=["x"], parametrisation=("mean", scale))
            with pytest.raises(DomainError, match=rf"^Parameter '{scale}'"):
                fam.log_likelihood(torch.zeros(1, 1), [torch.zeros(1, 1)])

    def test_plain_accepts_parametrisation(self):
        fam = Gaussian(dim=2, parametrisation=("mean", "log_std"))
        assert fam.parametrisation == ("mean", "log_std")

    def test_all_variants_accept_parametrisation(self):
        Gaussian(dim=1, parametrisation=("mean", "log_std"))
        Gaussian(
            dim=1,
            pf=ConstGaussianPF(torch.zeros(1, 2)),
            parametrisation=("mean", "log_std"),
        )
        Gaussian(
            dim=1,
            pf=ConstGaussianPF(torch.zeros(1, 2)),
            parents=["x"],
            parametrisation=("mean", "log_std"),
        )


# ---------------------------------------------------------------------------
# Beta parametrisation tests
# ---------------------------------------------------------------------------


class TestBetaParametrisation:
    def test_default_is_real(self):
        pf = ConstBetaPF(torch.tensor([[1.0, 1.0]]))
        fam = Beta(dim=1, pf=pf, parents=["x"])
        assert fam.parametrisation == "real"

    def test_invalid_parametrisation_raises(self):
        pf = ConstBetaPF(torch.tensor([[1.0, 1.0]]))
        with pytest.raises(ValueError, match="Unknown Beta parametrisation"):
            Beta(dim=1, pf=pf, parents=["x"], parametrisation="bad")

    def test_positive_passthrough(self):
        """concentration (1, 1) → Beta(1, 1) = Uniform → ll(x) = 0."""
        pf = ConstBetaPF(torch.tensor([[1.0, 1.0]]))
        fam = Beta(dim=1, pf=pf, parents=["x"], parametrisation="positive")
        ll = fam.log_likelihood(torch.full((1, 1), 0.5), [torch.zeros(1, 1)])
        assert abs(ll.item()) < 1e-5

    def test_real_maps_via_softplus_to_uniform(self):
        """real param v with softplus(v) = 1 → Beta(1, 1) = Uniform → ll(x) = 0."""
        v = math.log(math.e - 1.0)
        pf = ConstBetaPF(torch.tensor([[v, v]]))
        fam = Beta(dim=1, pf=pf, parents=["x"], parametrisation="real")
        ll = fam.log_likelihood(torch.full((1, 1), 0.5), [torch.zeros(1, 1)])
        assert abs(ll.item()) < 1e-5

    def test_positive_non_positive_raises(self):
        from rebayes.core.algebras import DomainError

        pf = ConstBetaPF(torch.tensor([[-1.0, 1.0]]))
        fam = Beta(dim=1, pf=pf, parents=["x"], parametrisation="positive")
        with pytest.raises(DomainError, match=r"^Parameter 'concentration'"):
            fam.log_likelihood(torch.full((1, 1), 0.5), [torch.zeros(1, 1)])

    def test_plain_accepts_parametrisation(self):
        fam = Beta(dim=2, parametrisation="real")
        assert fam.parametrisation == "real"

    def test_all_variants_accept_parametrisation(self):
        Beta(dim=1, parametrisation="real")
        Beta(dim=1, pf=ConstBetaPF(torch.ones(1, 2)), parametrisation="real")
        Beta(
            dim=1,
            pf=ConstBetaPF(torch.ones(1, 2)),
            parents=["x"],
            parametrisation="positive",
        )


# ---------------------------------------------------------------------------
# Domain checks on every family
# ---------------------------------------------------------------------------


class ConstDeltaPF(PF):
    def __init__(self, value: Tensor):
        super().__init__()
        self.register_buffer("value", value)

    def forward(self, inputs):
        batch = inputs[next(iter(inputs))].shape[:-1]
        return self.value.expand(batch + self.value.shape)


class TestFamilyDomains:
    def test_categorical_prob_rows_off_the_simplex_raise(self):
        from rebayes.core.algebras import DomainError

        pf = ConstCatPF(torch.tensor([[0.5, 0.3, 0.1]]))
        fam = Categorical(
            dim=1, num_categories=3, pf=pf, parents=["x"], parametrisation="prob"
        )
        x = torch.zeros(1, 1, dtype=torch.long)
        with pytest.raises(DomainError, match=r"Categorical\(parametrisation='prob'\)"):
            fam.log_likelihood(x, [torch.zeros(1, 1)])

    def test_categorical_log_prob_rows_off_the_simplex_raise(self):
        from rebayes.core.algebras import DomainError

        pf = ConstCatPF(torch.zeros(1, 3))
        fam = Categorical(
            dim=1, num_categories=3, pf=pf, parents=["x"], parametrisation="log_prob"
        )
        x = torch.zeros(1, 1, dtype=torch.long)
        with pytest.raises(
            DomainError, match=r"Categorical\(parametrisation='log_prob'\)"
        ):
            fam.log_likelihood(x, [torch.zeros(1, 1)])

    def test_plain_bernoulli_rejects_probability_outside_unit_interval(self):
        from rebayes.core.algebras import DomainError

        with pytest.raises(DomainError, match=r"^Parameter 'pf'"):
            Bernoulli(dim=1, pf=torch.tensor([1.5]), trainable=False)

    def test_plain_categorical_rejects_rows_off_the_simplex(self):
        from rebayes.core.algebras import DomainError

        with pytest.raises(DomainError, match=r"^Parameter 'pf'"):
            Categorical(dim=1, num_categories=3, pf=torch.tensor([[0.5, 0.3, 0.1]]))

    def test_uniform_rejects_non_positive_width(self):
        from rebayes.core.algebras import DomainError

        for bounds in ([[1.0, 0.0]], [[0.5, 0.5]]):
            with pytest.raises(DomainError, match=r"^Parameter 'high - low'"):
                Uniform(dim=1, pf=torch.tensor(bounds))

    def test_delta_rejects_nan_value_in_every_variant(self):
        from rebayes.core.algebras import DomainError

        nan = torch.tensor([float("nan")])
        with pytest.raises(DomainError, match=r"^Parameter 'value'"):
            Delta(dim=1, pf=nan)

        data_delta = Delta(dim=1, pf=ConstDeltaPF(nan))
        with pytest.raises(DomainError, match=r"^Parameter 'value'"):
            data_delta.sample(1, torch.zeros(1, 1))

        conditional_delta = Delta(dim=1, pf=ConstDeltaPF(nan), parents=["x"])
        with pytest.raises(DomainError, match=r"^Parameter 'value'"):
            conditional_delta.log_likelihood(torch.zeros(1, 1), [torch.zeros(1, 1)])

    def test_delta_accepts_infinite_value(self):
        value = torch.tensor([float("inf"), -float("inf")])
        fam = Delta(dim=2, pf=value)
        assert torch.equal(fam._get_params(), value)

    def test_no_family_wraps_a_domain_check_in_try(self):
        import ast
        from pathlib import Path

        import rebayes.families

        offenders = []
        root = Path(rebayes.families.__file__).parent
        for path in sorted(root.rglob("*.py")):
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                if not isinstance(node, ast.Try):
                    continue
                calls = [
                    call
                    for statement in node.body
                    for call in ast.walk(statement)
                    if isinstance(call, ast.Call)
                ]
                checks = [
                    call
                    for call in calls
                    if isinstance(call.func, ast.Attribute)
                    and call.func.attr == "check"
                ]
                handlers = [ast.unparse(h.type) for h in node.handlers if h.type]
                if checks or any("DomainError" in h for h in handlers):
                    offenders.append(f"{path.name}:{node.lineno}")
        assert offenders == []

    def test_valid_parameters_keep_their_log_space_internals(self):
        probs = torch.tensor([[0.2, 1.0, 0.0]])
        rows = torch.tensor([[0.0, 0.5, 0.5]])
        scale = torch.tensor([[[0.3, 4.0]]])
        concentration = torch.tensor([[2.0, 0.5]])

        bernoulli = Bernoulli(
            dim=3, pf=ConstBernoulliPF(probs), parents=["x"], parametrisation="prob"
        )
        assert torch.equal(bernoulli._apply_parametrisation(probs), torch.log(probs))
        bernoulli.parametrisation = "log_prob"
        log_probs = torch.log(probs)
        assert torch.equal(bernoulli._apply_parametrisation(log_probs), log_probs)

        categorical = Categorical(
            dim=1,
            num_categories=3,
            pf=ConstCatPF(rows),
            parents=["x"],
            parametrisation="prob",
        )
        assert torch.equal(categorical._apply_parametrisation(rows), torch.log(rows))
        categorical.parametrisation = "log_prob"
        log_rows = torch.log(rows)
        assert torch.equal(categorical._apply_parametrisation(log_rows), log_rows)

        gaussian = Gaussian(
            dim=1,
            pf=ConstGaussianPF(scale[0]),
            parents=["x"],
            parametrisation=("mean", "std"),
        )
        assert torch.equal(
            gaussian._apply_parametrisation(scale)[..., 1], torch.log(scale[..., 1])
        )
        gaussian.parametrisation = ("mean", "var")
        assert torch.equal(
            gaussian._apply_parametrisation(scale)[..., 1],
            0.5 * torch.log(scale[..., 1]),
        )

        beta = Beta(
            dim=1,
            pf=ConstBetaPF(concentration),
            parents=["x"],
            parametrisation="positive",
        )
        assert torch.equal(beta._apply_parametrisation(concentration), concentration)

        plain_bernoulli = Bernoulli(dim=3, pf=probs[0], trainable=False)
        assert torch.equal(plain_bernoulli.pf, torch.logit(probs[0]))

        plain_categorical = Categorical(dim=1, num_categories=3, pf=rows)
        expected = torch.where(rows == 0, -torch.inf, torch.log(rows))
        assert torch.equal(plain_categorical.pf, expected)

        bounds = torch.tensor([[-1.0, 2.0]])
        assert torch.equal(Uniform(dim=1, pf=bounds)._get_params(), bounds)
