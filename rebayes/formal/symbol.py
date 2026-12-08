from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Self

import einops
import torch
from torch import Tensor

from rebayes.core.algebras import Algebra, ComplementedBimonoid

from .relaxation import Relaxation, floor_violations


class SymbolTensor:
    """A tensor holding one algebra value per variable assignment.

    Subclasses define a language's operators in terms of the algebra's operations.
    """

    algebra_type: type[Algebra] = Algebra

    def __init__(
        self,
        tensor: Tensor,
        algebra: Algebra,
        space: str = "nat",
        relaxation: float | Relaxation | None = None,
        names: tuple[str, ...] | None = None,
    ) -> None:
        if space not in ("nat", "log"):
            raise ValueError(f"space must be 'nat' or 'log', got {space!r}.")

        if relaxation is not None and space != "log":
            raise ValueError(
                "a relaxed symbol requires space='log' for numerical stability."
            )

        if names is not None:
            if len(set(names)) != len(names):
                raise ValueError(f"axis names must be distinct, got {names}.")

            if len(names) > tensor.dim():
                raise ValueError(
                    f"{len(names)} axis names {names} for a tensor of "
                    f"{tensor.dim()} axes."
                )

            names = tuple(names)

        self.tensor = tensor
        self.algebra = algebra
        self.space = space
        self.relaxation = relaxation
        self.names = names

    def __eq__(self, other: object) -> bool:
        raise TypeError(
            f"`==` is not an operator of {type(self).__name__}; compare `.tensor`, "
            "or build the predicate before `.symbol`."
        )

    def __ne__(self, other: object) -> bool:
        raise TypeError(
            f"`!=` is not an operator of {type(self).__name__}; compare `.tensor`, "
            "or build the predicate before `.symbol`."
        )

    # Defining __eq__ would otherwise make symbols unhashable.
    __hash__ = object.__hash__

    def __repr__(self) -> str:
        relaxed = (
            f", relaxation={self.relaxation!r}" if self.relaxation is not None else ""
        )
        names = f", names={self.names!r}" if self.names is not None else ""

        return (
            f"{type(self).__name__}({self.tensor!r}, "
            f"algebra={self.algebra.name!r}, space={self.space!r}{relaxed}{names})"
        )

    def value(self, space: str) -> Tensor:
        """Return the underlying tensor in ``space`` (``"nat"`` or ``"log"``)."""
        if space not in ("nat", "log"):
            raise ValueError(f"space must be 'nat' or 'log', got {space!r}.")

        if space == self.space:
            return self.tensor

        if space == "log":
            return self.tensor.log()

        return self.tensor.exp()

    def _resolve(
        self, name: str, operands: Sequence[SymbolTensor]
    ) -> tuple[list[Tensor], str, float | Relaxation | None, tuple[str, ...] | None]:
        """Unwrap the operands into one space, with one relaxation and aligned names.

        The common space is log if any operand is in log, else nat.
        Operands must share one relaxation, or none of them may be relaxed.
        """
        relaxation: float | Relaxation | None = None
        seen_relaxed: bool = False
        seen_unrelaxed: bool = False
        for x in operands:
            if not isinstance(x, SymbolTensor):
                raise TypeError(
                    f"{self.algebra.name}.{name} operates on symbols; wrap "
                    "raw tensors with a FormalSystem's .symbol(...) first."
                )

            if x.algebra is not self.algebra:
                raise TypeError(
                    f"cannot apply '{name}' across algebras "
                    f"{self.algebra.name!r} and {x.algebra.name!r}"
                )

            if x.relaxation is None:
                seen_unrelaxed = True
            else:
                seen_relaxed = True

                if relaxation is None:
                    relaxation = x.relaxation
                elif x.relaxation != relaxation:
                    raise ValueError(
                        f"{self.algebra.name}.{name} received operands relaxed "
                        f"differently ({relaxation!r} and {x.relaxation!r}). A "
                        "model has one relaxation; this can only arise from "
                        "nested relaxation_scope blocks."
                    )

            if seen_relaxed and seen_unrelaxed:
                raise ValueError(
                    f"{self.algebra.name}.{name} received both relaxed and "
                    "unrelaxed operands. A model has one relaxation or none."
                )

        space = "log" if any(x.space == "log" for x in operands) else "nat"
        raws = [x.value(space) for x in operands]
        raws, names = _align(raws, [x.names for x in operands])

        return raws, space, relaxation, names

    def apply(self, op: Callable[..., Tensor], *others: SymbolTensor) -> Self:
        """Apply the algebra operation ``op`` pointwise to ``self`` and ``others``."""
        name = getattr(op, "__name__", "apply")
        raws, space, relaxation, names = self._resolve(name, (self, *others))

        out = op(*raws, space=space, validate=False)
        return type(self)(out, self.algebra, space, relaxation, names)

    def reduce(self, names: str, op: Callable[..., Tensor]) -> Self:
        """Reduce the named axes (space-separated) with the reduction ``op``."""
        name = getattr(op, "__name__", "reduce")
        raws, space, relaxation, _ = self._resolve(name, (self,))

        raw = raws[0]

        if self.names is None:
            raise ValueError(
                "cannot reduce an unnamed symbol; name its axes with "
                "`.symbol(..., name=...)`."
            )

        reduced = _split_names(names)
        unknown = [axis for axis in reduced if axis not in self.names]

        if unknown:
            raise ValueError(
                f"cannot reduce {unknown}; the symbol's axes are {self.names}."
            )

        kept = tuple(axis for axis in self.names if axis not in reduced)
        source = _pattern(self.names, self.names)
        target = _pattern(self.names, kept) + " (" + _pattern(self.names, reduced) + ")"
        raw = einops.rearrange(raw, f"... {source} -> ... {target}")

        out = op(raw, dim=-1, space=space)
        return type(self)(out, self.algebra, space, relaxation, kept)

    def rearrange(self, pattern: str, **sizes: int) -> Self:
        """Merge, split or permute named axes with an einops pattern over names."""
        if self.names is None:
            raise ValueError(
                "cannot rearrange an unnamed symbol; name its axes with "
                "`.symbol(..., name=...)`."
            )

        if "->" not in pattern:
            raise ValueError(f"rearrange pattern needs '->', got {pattern!r}.")

        lhs, rhs = pattern.split("->")

        if _split_names(lhs) != self.names:
            raise ValueError(
                f"pattern must start from the symbol's names {self.names}, "
                f"got {lhs.strip()!r}."
            )

        for axis in _split_names(rhs):
            if axis.strip("() ") == "" or axis.strip("()").split()[0].isdigit():
                raise ValueError(
                    f"rearrange names axes only; {axis!r} is not an axis name."
                )

        out = einops.rearrange(self.tensor, f"... {lhs} -> ... {rhs}", **sizes)
        return type(self)(
            out, self.algebra, self.space, self.relaxation, _split_names(rhs)
        )


def _split_names(text: str) -> tuple[str, ...]:
    """Split axis names at the top level, keeping a parenthesised group as one."""
    names: list[str] = []
    group: list[str] | None = None
    for token in text.replace("(", " ( ").replace(")", " ) ").split():
        if token == "(":
            if group is not None:
                raise ValueError(f"nested parentheses in {text!r}.")

            group = []
        elif token == ")":
            if group is None:
                raise ValueError(f"unbalanced parentheses in {text!r}.")

            names.append("(" + " ".join(group) + ")")
            group = None
        elif group is None:
            names.append(token)
        else:
            group.append(token)

    if group is not None:
        raise ValueError(f"unbalanced parentheses in {text!r}.")

    return tuple(names)


def _pattern(union: Sequence[str], axes: Sequence[str]) -> str:
    """Write ``axes`` as einops identifiers by their index in ``union``."""
    return " ".join(f"a{union.index(axis)}" for axis in axes)


def _align(
    raws: list[Tensor], names: list[tuple[str, ...] | None]
) -> tuple[list[Tensor], tuple[str, ...] | None]:
    """Broadcast operands over the union of their axis names, matching by name."""
    if all(own is None for own in names):
        return raws, None

    own_names = [() if own is None else own for own in names]
    union: list[str] = []
    for own in own_names:
        union.extend(axis for axis in own if axis not in union)

    aligned = []
    for raw, own in zip(raws, own_names):
        source = _pattern(union, own)
        target = " ".join(
            f"a{i}" if axis in own else "1" for i, axis in enumerate(union)
        )

        aligned.append(einops.rearrange(raw, f"... {source} -> ... {target}"))

    return aligned, tuple(union)


class FOLTensor(SymbolTensor):
    """The symbols of first-order logic: ``& | ~ >>`` and the quantifiers."""

    algebra_type = ComplementedBimonoid

    def __and__(self, other: FOLTensor) -> FOLTensor:
        return type(self).conjunction([self, other])

    def __rand__(self, other: FOLTensor) -> FOLTensor:
        return type(self).conjunction([self, other])

    def __or__(self, other: FOLTensor) -> FOLTensor:
        return type(self).disjunction([self, other])

    def __ror__(self, other: FOLTensor) -> FOLTensor:
        return type(self).disjunction([self, other])

    def __invert__(self) -> FOLTensor:
        if self.relaxation is None:
            return self.apply(self.algebra.negate)

        # Exact truths skip the negation, whose infinite derivative there would meet
        # the floor's zero gradient and give NaN.
        satisfied = self.tensor == 0
        safe = self.tensor.masked_fill(satisfied, -1.0)
        safe = type(self)(safe, self.algebra, self.space, self.relaxation, self.names)

        out = safe.apply(self.algebra.negate)
        out = out.tensor.masked_fill(satisfied, -math.inf)
        out = floor_violations(out, self.relaxation)

        return type(self)(out, self.algebra, self.space, self.relaxation, self.names)

    def __rshift__(self, other: FOLTensor) -> FOLTensor:
        negated = ~self
        return negated | other

    @classmethod
    def conjunction(cls, xs: Sequence[FOLTensor]) -> FOLTensor:
        """Conjoin all of ``xs`` at once, broadcasting their shapes."""
        stacked, algebra, space, relaxation, names = cls._stack("conjunction", xs)
        out = algebra.otimes(stacked, dim=0, space=space)

        return cls(out, algebra, space, relaxation, names)

    @classmethod
    def disjunction(cls, xs: Sequence[FOLTensor]) -> FOLTensor:
        """Disjoin all of ``xs`` at once, broadcasting their shapes."""
        stacked, algebra, space, relaxation, names = cls._stack("disjunction", xs)
        out = algebra.oplus(stacked, dim=0, space=space)

        return cls(out, algebra, space, relaxation, names)

    @classmethod
    def _stack(
        cls, name: str, xs: Sequence[FOLTensor]
    ) -> tuple[Tensor, Algebra, str, float | Relaxation | None, tuple[str, ...] | None]:
        if len(xs) == 0:
            raise ValueError(f"{name} of no operands is undefined; pass at least one.")

        raws, space, relaxation, names = xs[0]._resolve(name, xs)
        raws = torch.broadcast_tensors(*raws)

        stacked = torch.stack(raws, dim=0)
        return stacked, xs[0].algebra, space, relaxation, names

    def forall(self, names: str) -> FOLTensor:
        """Conjoin over the named axes."""
        return self.reduce(names, self.algebra.otimes)

    def exists(self, names: str) -> FOLTensor:
        """Disjoin over the named axes."""
        return self.reduce(names, self.algebra.oplus)
