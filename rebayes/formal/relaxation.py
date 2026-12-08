"""Relaxations: the truth degree a violated atomic proposition receives.

A bare float ε assigns the same degree to every literal; a ``Relaxation`` can vary
it per literal. Either resolves to a log floor that replaces ``-inf`` entries.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor
from torch.nn import Module

__all__ = [
    "Anneal",
    "Jitter",
    "Relaxation",
    "Static",
    "floor_violations",
    "log_floor_of",
]


class Relaxation(Module):
    """A map from ground literals to log truth relaxations."""

    def log_floor(self, x: Tensor) -> Tensor | float:
        """Return the log floor for ``x``'s violated (``-inf``) entries.

        Args:
            x: Tensor about to be floored. Only its shape, dtype and device may be read.

        Returns:
            A Python float, or a tensor broadcastable to ``x``.
        """
        raise NotImplementedError


class Static(Relaxation):
    """A constant floor, equal to passing the bare float.

    Args:
        epsilon: Violated-literal truth degree ε, in (0, 1).

    Raises:
        ValueError: If ``epsilon`` is outside (0, 1).
    """

    def __init__(self, epsilon: float):
        super().__init__()

        if not 0.0 < epsilon < 1.0:
            raise ValueError(f"relaxation must lie in (0, 1), got {epsilon!r}")

        self.epsilon = float(epsilon)
        self._log_epsilon = math.log(self.epsilon)

    def log_floor(self, x: Tensor) -> float:
        return self._log_epsilon

    def extra_repr(self) -> str:
        return f"epsilon={self.epsilon!r}"


class Anneal(Relaxation):
    """A value moving from ``hi`` to ``lo`` over the course of training.

    The scale ``"log"`` moves the value geometrically and ``"linear"`` moves it
    linearly. In evaluation mode the value stays at ``hi``.

    Args:
        hi: Value at ``p = 0``.
        lo: Value from ``p >= warmup_frac`` onward.
        warmup_frac: Fraction of training over which the move happens.
        scale: ``"log"`` for geometric movement, ``"linear"`` for linear movement.

    Raises:
        ValueError: If an endpoint is outside [0, 1], an endpoint is 0 under
            ``scale="log"``, ``warmup_frac`` is outside (0, 1], or ``scale`` is unknown.
    """

    def __init__(
        self,
        hi: float,
        lo: float,
        warmup_frac: float = 1.0,
        scale: str = "log",
    ):
        super().__init__()

        if scale not in ("log", "linear"):
            raise ValueError(f"scale must be 'log' or 'linear', got {scale!r}")

        if not 0.0 < warmup_frac <= 1.0:
            raise ValueError(f"warmup_frac must lie in (0, 1], got {warmup_frac!r}")

        for name, value in (("hi", hi), ("lo", lo)):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must lie in [0, 1], got {value!r}")

            if scale == "log" and value == 0.0:
                raise ValueError(
                    f"{name} must be > 0 under scale='log' (0 has no "
                    "logarithm); use scale='linear' to anneal to zero"
                )

        self.hi = float(hi)
        self.lo = float(lo)
        self.warmup_frac = float(warmup_frac)
        self.scale = scale

        # Interpolating in the schedule's own space avoids an exp/log round trip.
        if scale == "log":
            self._hi_t = math.log(self.hi)
            self._lo_t = math.log(self.lo)
        else:
            self._hi_t = self.hi
            self._lo_t = self.lo

        # Not a buffer: the training loop re-pushes progress every epoch.
        self._progress = 0.0

    def set_progress(self, progress: float) -> None:
        """Set the training progress, clamped to [0, 1]."""
        self._progress = min(max(float(progress), 0.0), 1.0)

    @property
    def progress(self) -> float:
        return self._progress

    def _interpolant(self) -> float:
        """The current value in the schedule's own space (log or linear)."""
        if not self.training:
            return self._hi_t

        fraction = min(self._progress / self.warmup_frac, 1.0)
        return self._hi_t + (self._lo_t - self._hi_t) * fraction

    @property
    def value(self) -> float:
        """The value currently in force, as an ordinary number in [0, 1]."""
        interpolant = self._interpolant()
        return math.exp(interpolant) if self.scale == "log" else interpolant

    def log_floor(self, x: Tensor) -> float:
        interpolant = self._interpolant()

        if self.scale == "log":
            return interpolant

        return math.log(interpolant) if interpolant > 0.0 else -math.inf

    @property
    def epsilon(self) -> float:
        """Alias of :attr:`value`, for reading this as a relaxation."""
        return self.value

    def extra_repr(self) -> str:
        return (
            f"hi={self.hi!r}, lo={self.lo!r}, "
            f"warmup_frac={self.warmup_frac!r}, scale={self.scale!r}, "
            f"progress={self._progress!r}"
        )


class Jitter(Relaxation):
    """Randomise the log floor of each literal on every forward pass.

    Each entry draws ``log ε ~ Uniform((1+r)·L, (1−r)·L)`` with
    ``L = base.log_floor(x)``, so the mean is ``L``.

    ``Jitter(Anneal(...))`` jitters around a moving centre. An ``Anneal`` ratio
    narrows the spread over training, for example
    ``Jitter(Static(1e-12), ratio=Anneal(0.5, 0.05, scale="linear"))``.

    Args:
        base: The centre of the draws, a float ε or another relaxation.
        ratio: Half-width ``r`` of the spread as a fraction of ``L``, in [0, 1].
        seed: Seed of this relaxation's own RNG. Defaults to the global seed.

    Raises:
        ValueError: If a float ``base`` is outside (0, 1) or ``ratio`` outside [0, 1].
    """

    def __init__(
        self,
        base: float | Relaxation,
        ratio: float | Relaxation,
        seed: int | None = None,
    ):
        super().__init__()

        if not isinstance(base, Relaxation) and not 0.0 < float(base) < 1.0:
            raise ValueError(f"base relaxation must lie in (0, 1), got {base!r}")

        if not isinstance(ratio, Relaxation) and not 0.0 <= float(ratio) <= 1.0:
            raise ValueError(f"ratio must lie in [0, 1], got {ratio!r}")

        self.base = base if isinstance(base, Relaxation) else float(base)
        self.ratio = ratio if isinstance(ratio, Relaxation) else float(ratio)
        self._seed = int(torch.initial_seed() if seed is None else seed)
        self._generators: dict[tuple[str, int], torch.Generator] = {}

    @property
    def ratio_value(self) -> float:
        """The half-width currently in force."""
        return float(getattr(self.ratio, "value", self.ratio))

    @property
    def epsilon(self) -> float:
        """The centre ε the draws spread around."""
        return float(getattr(self.base, "epsilon", self.base))

    def _generator(self, device: torch.device) -> torch.Generator:
        key = (device.type, -1 if device.index is None else device.index)
        generator = self._generators.get(key)

        if generator is None:
            generator = torch.Generator(device=device)
            # Distinct per device so multi-device runs stay reproducible.
            offset = 1000003 * (key[1] + 1) + (0 if key[0] == "cpu" else 7919)

            generator.manual_seed((self._seed + offset) % (2**63 - 1))
            self._generators[key] = generator

        return generator

    def _draw(self, x: Tensor) -> Tensor:
        dtype = x.dtype if x.is_floating_point() else torch.get_default_dtype()
        return torch.rand(
            x.shape, generator=self._generator(x.device), device=x.device, dtype=dtype
        )

    def log_floor(self, x: Tensor) -> Tensor | float:
        centre = log_floor_of(self.base, x)

        if not self.training:
            return centre

        ratio = self.ratio_value
        low = (1.0 + ratio) * centre
        high = (1.0 - ratio) * centre
        return low + (high - low) * self._draw(x)

    def extra_repr(self) -> str:
        return f"ratio={self.ratio!r}, seed={self._seed!r}"


def log_floor_of(relaxation: float | Relaxation, x: Tensor) -> Tensor | float:
    """Return the log floor of a relaxation object or bare float for ``x``."""
    if isinstance(relaxation, Relaxation):
        return relaxation.log_floor(x)

    return math.log(relaxation)


def floor_violations(x: Tensor, relaxation: float | Relaxation | None) -> Tensor:
    """Replace the ``-inf`` entries of log-space ``x`` by the relaxation's log floor."""
    if relaxation is None:
        return x

    log_eps = log_floor_of(relaxation, x)

    if isinstance(log_eps, Tensor):
        # `masked_fill` cannot give each entry its own floor.
        return torch.where(torch.isneginf(x), log_eps.to(x.dtype), x)

    # `masked_fill` takes a Python number only.
    return x.masked_fill(torch.isneginf(x), log_eps)
