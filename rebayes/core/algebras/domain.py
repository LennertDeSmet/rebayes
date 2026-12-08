from __future__ import annotations

import math

import torch
from torch import Tensor


class DomainError(ValueError):
    def __init__(
        self,
        values: Tensor,
        domain: "Domain",
        op: str | None = None,
        space: str = "log",
        name: str | None = None,
    ):
        subject = f"Parameter '{name}'" if name else "Tensor"
        where = f" in operation '{op}'" if op else ""

        offending = values[~domain.contains(values, space=space)]
        super().__init__(
            f"{subject} values{where} are outside the domain {domain!r}. "
            f"Offending values: {offending.tolist()}"
        )


class Domain:
    @property
    def bounded(self) -> bool:
        """Whether every value in the domain is finite."""
        return False

    def contains(self, x: Tensor, space: str = "log") -> Tensor:
        raise NotImplementedError

    def check(
        self,
        x: Tensor,
        op: str | None = None,
        space: str = "log",
        name: str | None = None,
    ) -> None:
        if not torch.all(self.contains(x, space=space)):
            raise DomainError(x, self, op, space, name)


class DiscreteSet(Domain):
    bounded = True

    def __init__(self, values: set):
        self._values = values

    @property
    def values(self) -> tuple:
        """The carrier in sorted order."""
        return tuple(sorted(self._values))

    def contains(self, x: Tensor, space: str = "log") -> Tensor:
        mask = torch.zeros_like(x, dtype=torch.bool)

        values = (
            self._values
            if space == "nat"
            else {torch.log(torch.tensor(v)) for v in self._values}
        )

        for v in values:
            mask = mask | (x == v)

        return mask

    def __repr__(self) -> str:
        return f"DiscreteSet({self._values!r})"


class Interval(Domain):
    def __init__(self, lo: float, hi: float, eps: float = 1e-6, closed: bool = True):
        self.lo = lo
        self.hi = hi
        self.eps = eps
        self.closed = closed

    @property
    def bounded(self) -> bool:
        return not (math.isinf(self.lo) or math.isinf(self.hi))

    def contains(self, x: Tensor, space: str = "log") -> Tensor:
        if space == "nat":
            lo, hi = self.lo, self.hi
        elif space == "log":
            lo = torch.log(torch.tensor(self.lo))
            hi = torch.log(torch.tensor(self.hi))
        else:
            raise ValueError(f"Unknown space: {space}")

        # An open end excludes its boundary value only when that value is finite.
        open_lo = not self.closed and not math.isinf(self.lo)
        open_hi = not self.closed and not math.isinf(self.hi)

        above = x > lo if open_lo else x >= lo - self.eps
        below = x < hi if open_hi else x <= hi + self.eps

        return above & below

    def __repr__(self) -> str:
        if not self.closed:
            return f"Interval({self.lo}, {self.hi}, open)"

        return f"Interval({self.lo}, {self.hi})"


class ProbabilitySimplex(Domain):
    bounded = True

    def __init__(self, eps: float = 1e-4):
        self.eps = eps

    def contains(self, x: Tensor, space: str = "log") -> Tensor:
        if space == "nat":
            entries = (x >= -self.eps) & (x <= 1 + self.eps)
            total = x.sum(dim=-1)

            rows = (total - 1).abs() <= self.eps
        elif space == "log":
            entries = x <= self.eps
            total = torch.logsumexp(x, dim=-1)

            rows = total.abs() <= self.eps
        else:
            raise ValueError(f"Unknown space: {space}")

        return entries & rows.unsqueeze(-1)

    def __repr__(self) -> str:
        return "Simplex()"


Bools = DiscreteSet({0, 1})
UnitInterval = Interval(0.0, 1.0)
NonNegativeReals = Interval(0.0, float("inf"))
Simplex = ProbabilitySimplex()
PositiveReals = Interval(0.0, float("inf"), closed=False)
Reals = Interval(float("-inf"), float("inf"))
