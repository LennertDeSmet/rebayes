from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable

import torch
from torch import Tensor

from rebayes.core.quantities.base import Quantity

if TYPE_CHECKING:
    from rebayes.families.relay import Relay


class AtomicQuantity(Quantity):
    """Wrap a callable as a Quantity."""

    def __init__(self, fn: Callable[[Any], Tensor]):
        super().__init__()
        self.fn = fn

    def forward(
        self,
        batch: Any = None,
        batch_id: int | None = None,
        space: str = "log",
        **kwargs: Any,
    ) -> Tensor:
        return self.fn(batch, space=space, **kwargs)


class RelayQuantity(Quantity):
    """Wrap a Relay as a Quantity.

    Space ``"nat"`` returns p(x) in the caller's space, where a bare call defaults to
    ``"log"`` and so returns log p. Space ``"log"`` returns log p(x) in any space.
    """

    def __init__(self, relay: "Relay", space: str = "nat"):
        if space not in ("nat", "log"):
            raise ValueError(f"space must be 'nat' or 'log', got {space!r}.")

        super().__init__()
        self.relay = relay
        self.space = space

    def forward(
        self,
        batch: Tensor | None = None,
        batch_id: int | None = None,
        space: str = "log",
        **kwargs: Any,
    ) -> Tensor:
        if "given_variables" in kwargs:
            kwargs["x"] = kwargs.pop("given_variables")

        if self.space == "log":
            space = "log"

        return self.relay(data=batch, space=space, **kwargs)


class TensorQuantity(Quantity):
    def __init__(self, tensor: Tensor):
        assert isinstance(tensor, Tensor)

        super().__init__()
        self.tensor = tensor

    def forward(
        self,
        batch: Any = None,
        batch_id: int | None = None,
        space: str = "log",
        **kwargs: Any,
    ) -> Tensor:
        return self.tensor


class ScheduleQuantity(Quantity):
    """A mutable scalar Quantity held in a registered buffer.

    The buffer moves with the module across devices and is saved in the ``state_dict``.
    A Lightning callback can change it each epoch with :meth:`set`.

    Args:
        value: Initial scalar value.
        name: Identifier a scheduling callback uses to find this quantity.
    """

    value: Tensor

    def __init__(self, value: float, name: str) -> None:
        super().__init__()
        self.name_ = name
        self.register_buffer("value", torch.tensor(float(value)))

    def set(self, v: float) -> None:
        """Write ``v`` into the buffer in place."""
        self.value.fill_(float(v))

    def forward(
        self,
        batch: Any = None,
        batch_id: int | None = None,
        space: str = "log",
        **kwargs: Any,
    ) -> Tensor:
        return self.value
