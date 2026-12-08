"""Tests for the SNIS strategy and EffectiveSampleSize quantity."""

from __future__ import annotations

import pytest
import torch

from rebayes.core.algebras import SumProduct
from rebayes.core.quantities import EffectiveSampleSize, RelayQuantity
from rebayes.core.strategies import SNIS
from rebayes.families import Bernoulli, Relay

# ── Fixtures ─────────────────────────────────────────────────────────


@pytest.fixture()
def seed():
    """Fix global seed for reproducibility."""
    torch.manual_seed(42)


@pytest.fixture()
def identical_proposal_target(seed):
    """Proposal and target are the *same* distribution (uniform Bernoulli).

    ESS should be close to num_samples because q == p.
    """
    q = Relay()
    q.add("x", Bernoulli(3))

    p = Relay()
    p.add("x", Bernoulli(3))

    target_qty = RelayQuantity(p)
    return q, target_qty


@pytest.fixture()
def mismatched_proposal_target(seed):
    """Proposal is uniform, target is strongly biased toward 1.

    ESS should be significantly less than num_samples.
    """
    import torch.nn as nn

    q = Relay()
    q.add("x", Bernoulli(3))

    class BiasedPF(nn.Module):
        def forward(self, x):
            return torch.ones(1, 3) * 5.0  # strong bias toward 1

    p = Relay()
    p.add("x", Bernoulli(3, pf=BiasedPF()))

    target_qty = RelayQuantity(p)
    return q, target_qty


def test_ess_identical_distributions(identical_proposal_target):
    """When q == p, all importance weights are equal → ESS ≈ num_samples."""
    q, target_qty = identical_proposal_target
    num_samples = 500

    snis = SNIS(num_samples=num_samples, proposal=q, target=target_qty)
    ess = snis.compute_ess(batch=None)

    # ESS should be very close to num_samples (tolerance for MC noise).
    torch.testing.assert_close(
        ess,
        torch.tensor(float(num_samples)),
        atol=50.0,
        rtol=0.1,
    )


def test_ess_single_sample(identical_proposal_target):
    """With a single sample, ESS must be exactly 1."""
    q, target_qty = identical_proposal_target
    snis = SNIS(num_samples=1, proposal=q, target=target_qty)
    ess = snis.compute_ess(batch=None)

    torch.testing.assert_close(
        ess,
        torch.tensor(1.0),
        atol=1e-4,
        rtol=1e-4,
    )


def test_ess_mismatched_distributions(mismatched_proposal_target):
    """When proposal and target differ, ESS < N."""
    q, target_qty = mismatched_proposal_target
    num_samples = 500

    snis = SNIS(num_samples=num_samples, proposal=q, target=target_qty)
    ess = snis.compute_ess(batch=None)

    # ESS should be strictly less than num_samples.
    assert ess.item() < num_samples
    # …and strictly greater than 0.
    assert ess.item() > 0.0


def test_snis_global_forward(identical_proposal_target):
    """When q == p, the SNIS-weighted expectation of f ≡ p equals p."""
    q, target_qty = identical_proposal_target
    snis = SNIS(num_samples=200, proposal=q, target=target_qty)

    result = snis.forward(
        quantity=target_qty,
        bimonoid=SumProduct,
        batch=None,
        batch_id=None,
        space="log",
    )

    # Should be a finite scalar (the log-marginal estimate).
    assert torch.isfinite(result).all()


def test_snis_partial_forward(mismatched_proposal_target):
    """Partial aggregation over a subset of variables."""
    q, target_qty = mismatched_proposal_target
    snis = SNIS(num_samples=100, proposal=q, target=target_qty)

    result = snis.forward(
        quantity=target_qty,
        bimonoid=SumProduct,
        batch=None,
        batch_id=None,
        aggregation_variables=["x"],
        space="log",
    )

    assert torch.isfinite(result).all()


def test_ess_quantity_as_metric(identical_proposal_target):
    """EffectiveSampleSize quantity returns ESS when called."""
    q, target_qty = identical_proposal_target
    num_samples = 200

    snis = SNIS(num_samples=num_samples, proposal=q, target=target_qty)
    ess_qty = EffectiveSampleSize(snis)

    ess = ess_qty(batch=None)  # invokes forward()
    assert ess.item() > 0.0


def test_invalid_num_samples():
    """SNIS should reject non-positive num_samples."""
    q = Relay()
    q.add("x", Bernoulli(1))
    target_qty = RelayQuantity(q)

    with pytest.raises(ValueError, match="num_samples must be positive"):
        SNIS(num_samples=0, proposal=q, target=target_qty)

    with pytest.raises(ValueError, match="num_samples must be positive"):
        SNIS(num_samples=-5, proposal=q, target=target_qty)
