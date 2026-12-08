"""Tests for rebayes.core.utils: log1mexp."""

from __future__ import annotations

import pytest
import torch

from rebayes.core.utils import log1mexp


@pytest.mark.parametrize("x", [-10.0, -1.0, -0.1])
def test_log1mexp_finite(x: float):
    t = torch.tensor(x)
    got = log1mexp(t)
    assert torch.isfinite(got)
    assert got.item() <= 0.0  # log of value in (0,1)


def test_log1mexp_close_to_zero_for_large_neg():
    # For very negative x, log(1-exp(x)) ≈ log(1) = 0
    t = torch.tensor(-50.0)
    got = log1mexp(t)
    assert torch.isfinite(got)
    assert got.item() > -0.01


def test_log1mexp_boundaries():
    # -inf → log(1 - 0) = 0; 0 → log(1 - 1) = -inf (honest, no floor).
    assert log1mexp(torch.tensor(float("-inf"))).item() == 0.0
    assert torch.isneginf(log1mexp(torch.tensor(0.0)))


@pytest.mark.parametrize("x", [-1e-30, -1e-20, -1e-17, -1e-10, -1.0, -50.0, -200.0])
def test_log1mexp_gradient_matches_closed_form(x: float):
    t = torch.tensor(x, dtype=torch.float64, requires_grad=True)
    log1mexp(t).backward()
    expected = -1.0 / torch.expm1(-t.detach())
    assert torch.isfinite(t.grad)
    assert torch.allclose(t.grad, expected, rtol=1e-9)
