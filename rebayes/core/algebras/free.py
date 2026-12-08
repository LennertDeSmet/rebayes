"""`Free(K, k)`: the bimonoid whose carrier is a free `K`-semimodule.

`W` is the free commutative monoid of partial assignments, and the carrier is
`K[W]`, the finitely supported maps `W -> K`, held as a sparse table of
`(witness, weight)` rows called a `Span`. Truncating `W` to a point recovers
`K` itself, so `Free(MaxProduct, 1)` is an argmax that keeps its weight and
`Free(SumProduct, k)` is the k most probable configurations.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace

import torch
from torch import Tensor

from rebayes.core.algebras.bimonoid import Bimonoid, MaxProduct, SumProduct
from rebayes.core.algebras.operation import Max, Sum


@dataclass(frozen=True)
class Span:
    """An element of `K[W]`: a sparse table of (partial assignment, weight) rows.

    Args:
        weight: `(m, *batch)`, in the space the weights were computed in.
        witness: variable name -> `(m, *batch, dim)`, the assignment of a row.
        module: the `Free` bimonoid this span lives in.
        distinct: whether no two rows are known to share a witness.
    """

    weight: Tensor
    witness: dict[str, Tensor]
    module: "Free"
    distinct: bool = False

    def __getitem__(self, name: str) -> Tensor:
        """The witness of `name`, dropping the support axis when there is one row."""
        witness = self.witness[name]
        return witness.squeeze(0) if witness.shape[0] == 1 else witness

    def __len__(self) -> int:
        return self.weight.shape[0]

    def total(self, space: str = "log") -> Tensor:
        """The augmentation: drop the witnesses and combine every weight in `K`."""
        return self.module.algebra.oplus(self.weight, dim=0, space=space)

    def normalise(self, space: str = "log") -> Span:
        """Return the span with its weights scaled to sum to one over its rows.

        Args:
            space: the space `weight` is in, `"log"` or natural.
        """
        norm = SumProduct.oplus(self.weight, dim=0, space=space, keepdim=True)
        weight = self.weight - norm if space == "log" else self.weight / norm

        return replace(self, weight=weight)

    def show(self, k: int = 5, space: str = "log") -> None:
        """Print the `k` heaviest rows, one per line, as witnesses and a probability.

        Args:
            space: the space `weight` is stored in; `p` is always a probability.

        Raises:
            ValueError: if the rows carry more than one batch entry.
        """
        if self.weight.shape[1:].numel() > 1:
            raise ValueError(
                "Span.show prints one batch entry at a time; index the batch "
                "dimensions of the span down to one entry first."
            )

        weight, witness = _top(self.weight, self.witness, k)
        probability = weight.exp() if space == "log" else weight

        for row in range(len(weight)):
            fields = []
            for name, value in witness.items():
                values = value[row].flatten()
                if torch.equal(values, values.round()):
                    values = values.long()

                fields.append(f"{name}={values.tolist()}")

            fields.append(f"p={probability[row].item():.3f}")
            print("  ".join(fields))


def _movedim(span: Span, dim: int) -> Span:
    """Put the reduced axis of `span` on axis 0, where the support lives."""
    dim = dim % span.weight.dim()

    if dim == 0:
        return span

    witness = {n: w.movedim(dim, 0) for n, w in span.witness.items()}
    return Span(span.weight.movedim(dim, 0), witness, span.module, span.distinct)


def _top(
    weight: Tensor, witness: dict[str, Tensor], k: int
) -> tuple[Tensor, dict[str, Tensor]]:
    """Keep the `k` largest rows, gathering their witnesses along."""
    weight, index = torch.topk(weight, min(k, weight.shape[0]), dim=0)
    witness = {
        n: torch.gather(w, 0, index.unsqueeze(-1).expand(*index.shape, w.shape[-1]))
        for n, w in witness.items()
    }

    return weight, witness


def _is_integral(witness: dict[str, Tensor]) -> bool:
    """Whether every witness is whole-numbered, so rows can be compared exactly."""
    return all(torch.equal(w, w.round()) for w in witness.values())


def _pack(keys: Tensor) -> Tensor:
    """Pack the witness columns into the fewest int64 words that hold them exactly.

    A row of small integers is split over several words when it would overflow one.
    """
    keys = keys - keys.min()
    radix = max(int(keys.max()) + 1, 2)

    width = 63 // math.ceil(math.log2(radix))
    keys = torch.nn.functional.pad(keys, (0, -keys.shape[-1] % width))
    keys = keys.unflatten(-1, (-1, width))

    return (keys * radix ** torch.arange(width, device=keys.device)).sum(dim=-1)


def _group(weight: Tensor, witness: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
    """Assign each row a group id and mark one representative row per group.

    Rows are sorted lexicographically, by a stable sort per key word from the
    least significant.
    """
    keys = [w.round().long() for w in witness.values()]
    keys = torch.cat(keys, dim=-1) if keys else None
    keys = (
        _pack(keys)
        if keys is not None and keys.shape[-1]
        else torch.zeros((*weight.shape, 0), dtype=torch.long, device=weight.device)
    )

    order = torch.arange(weight.shape[0], device=weight.device)
    order = order.reshape(-1, *[1] * (weight.dim() - 1))
    order = order.expand_as(weight)

    for index in reversed(range(keys.shape[-1])):
        word = torch.gather(keys[..., index], 0, order)
        permutation = torch.sort(word, dim=0, stable=True).indices
        order = torch.gather(order, 0, permutation)

    keys = torch.gather(keys, 0, order.unsqueeze(-1).expand_as(keys))
    first = (keys[1:] != keys[:-1]).any(dim=-1)
    first = torch.cat([torch.ones_like(first[:1]), first], dim=0)
    group = first.long().cumsum(dim=0) - 1
    group = torch.zeros_like(group).scatter_(0, order, group)
    first = torch.zeros_like(first).scatter_(0, order, first)

    return group, first


class Free(Bimonoid):
    """The free `K`-semimodule on partial assignments, kept to its `k` largest rows.

    Args:
        algebra: the weight bimonoid `K`.
        k: rows to retain. `None` keeps the whole support.
    """

    def __init__(self, algebra: Bimonoid, k: int | None = None):
        super().__init__(
            f"Free({algebra}, k={k})",
            algebra.domain,
            algebra.plus,
            algebra.times,
            distributive=algebra.distributive,
        )
        self.algebra = algebra
        self.k = k

    def lift(
        self,
        values: Tensor,
        candidates: dict[str, Tensor] | None = None,
        distinct: bool = False,
    ) -> Span:
        witness = {}
        for name, candidate in (candidates or {}).items():
            while candidate.dim() - 1 < values.dim():
                candidate = candidate.unsqueeze(-2)

            witness[name] = candidate.expand(*values.shape, candidate.shape[-1])

        return Span(values, witness, self, distinct)

    def scale(self, carrier: Span, weight: Tensor, space: str = "log") -> Span:
        weight = self.algebra.scale(carrier.weight, weight, space)
        return Span(weight, carrier.witness, self, carrier.distinct)

    def oslash(self, a: Span, b: Tensor, space: str = "log") -> Span:
        raise NotImplementedError(
            "Free.oslash is undefined: a Span has no inverse."
        )

    def zero(self, space: str = "log") -> Span:
        """The empty table."""
        return Span(self.algebra.zero(space).new_empty(0), {}, self, distinct=True)

    def one(self, space: str = "log") -> Span:
        """The single row carrying the empty assignment at weight `1_K`."""
        return Span(self.algebra.one(space).reshape(1), {}, self, distinct=True)

    def oplus(
        self, tensors: Span, dim: int = 0, space: str = "log", keepdim: bool = False
    ) -> Span:
        """Sum the tensors along `dim`, then keep the `k` largest rows.

        A support axis always replaces the reduced axis, so `keepdim` is ignored.
        Rows are returned in descending weight and duplicates are removed.
        """
        span = _movedim(tensors, dim)
        weight, witness = span.weight, span.witness

        if not span.distinct and _is_integral(witness):
            group, first = _group(weight, witness)
            weight = torch.gather(self._combine(weight, group, space), 0, group)
            weight = torch.where(first, weight, self.algebra.zero(space).to(weight))

        weight, witness = self._truncate(weight, witness)
        return Span(weight, witness, self, distinct=True)

    def otimes(
        self,
        tensors: Sequence[Span],
        dim: int = 0,
        space: str = "log",
        keepdim: bool = False,
    ) -> Span:
        """Convolve the factors: one row per combination, witnesses merged.

        The sequence is the stacked axis, so `dim` and `keepdim` play no part.
        """
        if isinstance(tensors, Span):
            raise TypeError(
                "Free.otimes convolves a sequence of spans over disjoint "
                "variables; a single span is a sum, not a product."
            )

        distinct = all(span.distinct for span in tensors)
        span = tensors[0]
        for factor in tensors[1:]:
            span = self._convolve(span, factor, space)

        weight, witness = self._truncate(span.weight, span.witness)
        return Span(weight, witness, self, distinct)

    def _combine(self, weight: Tensor, group: Tensor, space: str) -> Tensor:
        """Combine the weights of each group with `K`'s sum, indexed by group id."""
        operation = self.algebra.plus.op
        zero = self.algebra.zero(space).to(weight)

        if isinstance(operation, Max):
            out = torch.full_like(weight, zero.item())
            return out.scatter_reduce(0, group, weight, reduce="amax")

        if not isinstance(operation, Sum):
            raise NotImplementedError(
                f"Free cannot combine equal witnesses under {operation}."
            )

        if space != "log":
            out = torch.zeros_like(weight)
            return out.scatter_reduce(0, group, weight, reduce="sum")

        shift = weight.amax(dim=0, keepdim=True)
        shift = torch.where(shift.isfinite(), shift, torch.zeros_like(shift))

        out = torch.zeros_like(weight)
        out = out.scatter_reduce(0, group, (weight - shift).exp(), reduce="sum")

        return out.log() + shift

    def _convolve(self, left: Span, right: Span, space: str) -> Span:
        shared = set(left.witness) & set(right.witness)

        if shared:
            raise ValueError(
                f"Free.otimes needs disjoint witnesses, but both factors "
                f"assign {sorted(shared)}."
            )

        batch = left.weight.shape[1:]
        pairs = (left.weight.shape[0], right.weight.shape[0], *batch)
        rows = (pairs[0] * pairs[1], *batch)

        weight = torch.stack(
            [
                left.weight.unsqueeze(1).expand(pairs),
                right.weight.unsqueeze(0).expand(pairs),
            ],
            dim=0,
        )
        weight = self.algebra.otimes(weight, dim=0, space=space)
        weight = weight.reshape(rows)

        witness = {}
        for name, w in left.witness.items():
            w = w.unsqueeze(1).expand(*pairs, w.shape[-1])
            witness[name] = w.reshape(*rows, w.shape[-1])

        for name, w in right.witness.items():
            w = w.unsqueeze(0).expand(*pairs, w.shape[-1])
            witness[name] = w.reshape(*rows, w.shape[-1])

        return Span(weight, witness, self)

    def _truncate(
        self, weight: Tensor, witness: dict[str, Tensor]
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Keep the `k` largest rows, gathering their witnesses along."""
        if self.k is None:
            return weight, witness

        return _top(weight, witness, self.k)


ArgmaxProduct = Free(MaxProduct, k=1)
