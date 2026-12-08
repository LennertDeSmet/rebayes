from abc import abstractmethod
from typing import Callable

from torch import Tensor
from torch.nn import Module

from rebayes.core.algebras import Bimonoid


class Strategy(Module):
    def __init__(self):
        super().__init__()

    @abstractmethod
    def forward(
        self,
        quantity: Callable[[Tensor], Tensor],
        bimonoid: Bimonoid,
        batch: Tensor | None,
        batch_id: int | None,
        space: str,
        **kwargs,
    ) -> Tensor:
        pass
