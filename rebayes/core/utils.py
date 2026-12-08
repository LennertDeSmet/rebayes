import math

import torch
from torch import Tensor


def log1mexp(x):
    """Return ``log(1 - exp(x))`` stably for ``x <= 0``.

    Uses Mächler's two-branch form: ``log(-expm1(x))`` near 0, ``log1p(-exp(x))``
    elsewhere.
    """
    x64 = x.to(torch.float64)
    near_zero = x64 > -math.log(2.0)

    # Each branch sees only its own inputs: `where` multiplies the unused branch's
    # gradient by zero, and an infinite one there would turn into NaN.
    upper = torch.where(near_zero, x64, -1.0)
    upper = torch.log(-torch.expm1(upper))

    lower = torch.where(near_zero, -1.0, x64)
    lower = torch.log1p(-torch.exp(lower))

    out = torch.where(near_zero, upper, lower)
    return out.to(x.dtype)


def _unitwise_norm(x: Tensor) -> Tensor:
    """Per-unit L2 norm: per-element for 1D, per-output-row for >=2D tensors."""
    if x.ndim <= 1:
        return x.abs()

    dims = list(range(1, x.ndim))
    return x.norm(p=2, dim=dims, keepdim=True)


def adaptive_gradient_clipping(
    parameters: torch.nn.Parameter | list[torch.nn.Parameter],
    clipping: float = 0.1,
    eps: float = 1e-3,
):
    """Clip gradients per output unit by their norm relative to the parameter norm.

    For unit i with norms ``||θ_i||`` and ``||g_i||``, a gradient larger than
    ``clipping · max(||θ_i||, eps)`` is rescaled to that bound (Brock et al., 2021).
    """
    if isinstance(parameters, torch.nn.Parameter):
        parameters = [parameters]

    for p in parameters:
        if p.grad is None:
            continue

        p_norm = _unitwise_norm(p.detach())
        g_norm = _unitwise_norm(p.grad.detach())

        max_norm = clipping * p_norm.clamp(min=eps)
        scale = max_norm / g_norm.clamp(min=1e-6)
        scale = torch.where(g_norm > max_norm, scale, torch.ones_like(scale))

        p.grad.detach().mul_(scale)
