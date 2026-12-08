from abc import ABC, abstractmethod

import torch
from torch import Tensor

from rebayes.core.utils import log1mexp


class Operation(ABC):
    """Base class of the operations that apply to tensors."""

    def apply(
        self, tensors: Tensor, dim: int = 0, space: str = "log", keepdim: bool = False
    ) -> Tensor:
        """Apply the operation to a list of tensors in the given space."""
        try:
            if space == "log":
                return self.log_op(tensors, dim, keepdim)
            else:
                return self.op(tensors, dim, keepdim)
        except NotImplementedError:
            raise NotImplementedError(
                f"The chosen operation {self} is not implemented for the space {space}."
            )

    def invert(self, x: Tensor, space: str = "log") -> Tensor:
        """Return the inverse of `x` under the operation in the given space."""
        try:
            if space == "log":
                return self.log_inv(x)
            else:
                return self.inv(x)
        except NotImplementedError:
            raise NotImplementedError(
                f"The operation {self} has no inverse in the space {space}."
            )

    def inv(self, x: Tensor) -> Tensor:
        """Return the inverse of `x`."""
        raise NotImplementedError

    def log_inv(self, x: Tensor) -> Tensor:
        """Return the inverse of `x` in log space."""
        raise NotImplementedError

    @abstractmethod
    def op(self, tensors: Tensor, dim: int = 0, keepdim: bool = False) -> Tensor:
        """Apply the operation to a list of tensors."""
        pass

    @abstractmethod
    def log_op(self, tensors: Tensor, dim: int = 0, keepdim: bool = False) -> Tensor:
        """Apply the operation to a list of tensors in log space."""
        pass


class Sum(Operation):
    """The sum of a list of tensors, the addition of the probability semiring."""

    def op(self, tensors: Tensor, dim: int, keepdim: bool) -> Tensor:
        output = torch.sum(tensors, dim=dim, keepdim=keepdim)
        return output

    def log_op(self, tensors: Tensor, dim: int, keepdim: bool) -> Tensor:
        output = torch.logsumexp(tensors, dim=dim, keepdim=keepdim)
        return output


class Product(Operation):
    """The product of a list of tensors, a fuzzy t-norm and the Boolean conjunction."""

    def op(self, tensors: Tensor, dim: int, keepdim: bool) -> Tensor:
        output = torch.prod(tensors, dim=dim, keepdim=keepdim)
        return output

    def log_op(self, tensors: Tensor, dim: int, keepdim: bool = False) -> Tensor:
        output = torch.sum(tensors, dim=dim, keepdim=keepdim)
        return output

    def inv(self, x: Tensor) -> Tensor:
        return 1 / x

    def log_inv(self, x: Tensor) -> Tensor:
        return -x


class Max(Operation):
    """The maximum of a list of tensors."""

    def op(self, tensors: Tensor, dim: int, keepdim: bool = False) -> Tensor:
        return torch.max(tensors, dim=dim, keepdim=keepdim).values

    def log_op(self, tensors: Tensor, dim: int, keepdim: bool = False) -> Tensor:
        return torch.max(tensors, dim=dim, keepdim=keepdim).values


class Min(Operation):
    """The minimum of a list of tensors."""

    def op(self, tensors: Tensor, dim: int, keepdim: bool = False) -> Tensor:
        return torch.min(tensors, dim=dim, keepdim=keepdim).values

    def log_op(self, tensors: Tensor, dim: int, keepdim: bool = False) -> Tensor:
        return torch.min(tensors, dim=dim, keepdim=keepdim).values


class Negate(Operation):
    """Pointwise negation: ``1 - x`` in natural space, ``log1mexp(x)`` in log space.

    The ``dim`` and ``keepdim`` arguments are ignored.
    """

    def op(self, tensors: Tensor, dim: int = 0, keepdim: bool = False) -> Tensor:
        return 1.0 - tensors

    def log_op(self, tensors: Tensor, dim: int = 0, keepdim: bool = False) -> Tensor:
        return log1mexp(tensors)


class BoundedSum(Operation):
    """``clamp(sum, 0, 1)``, the Boolean OR and the Lukasiewicz t-conorm."""

    def op(self, tensors: Tensor, dim: int, keepdim: bool = False) -> Tensor:
        return torch.clamp(torch.sum(tensors, dim=dim, keepdim=keepdim), 0, 1)

    def log_op(self, tensors: Tensor, dim: int, keepdim: bool = False) -> Tensor:
        lse = torch.logsumexp(tensors, dim=dim, keepdim=keepdim)
        return torch.minimum(torch.zeros((), device=lse.device), lse)


class ProbabilisticOr(Operation):
    """``1 - prod(1 - x)``, the product t-conorm."""

    def op(self, tensors: Tensor, dim: int, keepdim: bool = False) -> Tensor:
        return 1.0 - torch.prod(1.0 - tensors, dim=dim, keepdim=keepdim)

    def log_op(self, tensors: Tensor, dim: int, keepdim: bool = False) -> Tensor:
        # log(1 - prod(1 - exp(x))) = log1mexp(sum(log1mexp(x)))
        return log1mexp(torch.sum(log1mexp(tensors), dim=dim, keepdim=keepdim))


class LukasiewiczAnd(Operation):
    """``clamp(sum(x) - (n-1), 0, 1)``, the Lukasiewicz t-norm."""

    def op(self, tensors: Tensor, dim: int, keepdim: bool = False) -> Tensor:
        n = tensors.shape[dim]
        s = torch.sum(tensors, dim=dim, keepdim=keepdim)

        return torch.clamp(s - (n - 1), 0.0, 1.0)

    def log_op(self, tensors: Tensor, dim: int, keepdim: bool = False) -> Tensor:
        n = tensors.shape[dim]
        s = torch.sum(torch.exp(tensors), dim=dim, keepdim=keepdim)

        out = torch.clamp(s - (n - 1), min=0.0, max=1.0)
        # The t-norm reaches 0 exactly, so log 0 = -inf is kept without a floor.
        return torch.log(out)
