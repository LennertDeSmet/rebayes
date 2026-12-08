from abc import abstractmethod
from types import EllipsisType
from typing import TYPE_CHECKING, Any, Callable, Union

import torch
from torch import Tensor
from torch.nn import Module

from rebayes.core.algebras import Bimonoid, Operation, Span

if TYPE_CHECKING:
    from rebayes.core.quantities.atomic import ScheduleQuantity
    from rebayes.core.quantities.composite import TopK
    from rebayes.core.strategies import Strategy
    from rebayes.families.relay import Relay

ValueLike = Union[float, int, Tensor, Callable[[Any], Tensor]]


class ObservedValues(Module):
    """Extract the observed values for ``Evaluation`` from a batch.

    Fixed tensors are registered as buffers so device moves propagate, and scalars
    become one-element tensors. Callables, including ``Module`` values, are evaluated
    on the batch at call time. ``Module`` callables are registered as submodules.

    Args:
        observed: Observed values keyed by variable name.
    """

    def __init__(self, observed: dict[str, ValueLike]):
        super().__init__()
        self.names = list(observed)
        self._getters: dict[str, Callable[[Any], Tensor]] = {}

        for index, (name, value) in enumerate(observed.items()):
            self._register(index, name, value)

    def _register(self, index: int, name: str, value: ValueLike) -> None:
        if isinstance(value, Module):
            self.add_module(f"_module_{index}", value)
            self._getters[name] = value

            return

        if callable(value):
            self._getters[name] = value
            return

        value = torch.as_tensor(value, dtype=torch.float32)

        if value.dim() == 0:
            value = value.unsqueeze(-1)

        self.register_buffer(f"_buffer_{index}", value)
        self._getters[name] = self._buffer_getter(index)

    def _buffer_getter(self, index: int) -> Callable[[Any], Tensor]:
        def getter(_batch: Any) -> Tensor:
            return getattr(self, f"_buffer_{index}")

        return getter

    def forward(self, batch: Any) -> list[Tensor]:
        return [self._getters[name](batch) for name in self.names]


class Quantity(Module):
    """Base class of the quantities, composable with ``+``, ``-``, ``*``."""

    def __init__(self, quantity: Callable[[Tensor], Tensor] | "Relay" | None = None):
        super().__init__()
        self.quantity = quantity

    @abstractmethod
    def forward(
        self,
        batch: Any = None,
        batch_id: int | None = None,
        space: str = "log",
        **kwargs: Any,
    ) -> Tensor:
        return torch.tensor(0.0)

    def aggregate(
        self, variables: list[str], bimonoid: Bimonoid, strategy: "Strategy"
    ) -> Tensor:
        return Aggregation(self, bimonoid, strategy, variables)

    def top_k(
        self,
        variables: list[str],
        strategy: "Strategy",
        k: int | None = 1,
        bimonoid: Bimonoid | None = None,
    ) -> "TopK":
        from rebayes.core.algebras import SumProduct
        from rebayes.core.quantities.composite import TopK

        return TopK(self, variables, strategy, k, bimonoid or SumProduct)

    def __add__(self, other: Union["Quantity", Tensor, float, int]) -> "Composition":
        return Composition(self, other, torch.add)

    def __sub__(self, other: Union["Quantity", Tensor, float, int]) -> "Composition":
        return Composition(self, other, torch.sub)

    def __mul__(self, other: Union[float, "ScheduleQuantity"]) -> "Composition":
        from rebayes.core.quantities.atomic import ScheduleQuantity, TensorQuantity

        assert isinstance(other, float) or isinstance(
            other, ScheduleQuantity
        ), "Can only multiply by a scalar or ScheduleQuantity"

        other = (
            TensorQuantity(torch.tensor(other)) if isinstance(other, float) else other
        )
        return Composition(self, other, torch.mul)

    def __neg__(self) -> "Composition":
        dummy = Quantity()
        return Composition(dummy, self, torch.sub)


class Evaluation(Quantity):
    """Evaluate a quantity at observed values.

    Each Evaluation binds its variables into ``given_variables`` before calling the
    inner quantity. Nest Evaluations to condition on several variables.

    Args:
        quantity: Inner quantity to evaluate, such as a RelayQuantity.
        variables: Names of the variables to bind, or a ``{name: value}`` dict.
            Scalars become one-element tensors, tensors become buffers and callables
            run on the batch.
        value: Callable that extracts the observation from a batch, for the list form.
    """

    def __init__(
        self,
        quantity: Quantity,
        variables: list[str] | dict[str, ValueLike],
        value: Callable[[Any], Tensor] | None = None,
    ):
        super().__init__()

        if isinstance(variables, dict):
            if value is not None:
                raise ValueError(
                    "Evaluation received both a {name: value} dict and a "
                    "value= callable; pass one or the other."
                )

            value = ObservedValues(variables)
            variables = list(variables)

        if value is None:
            raise ValueError(
                "Evaluation requires observed values: pass a {name: value} "
                "dict as `variables`, or a value= callable."
            )

        self.inner = quantity
        self.variables = variables
        self.value = value

        self.dims = None
        self._validate_variables()

    def _validate_variables(self) -> None:
        from rebayes.core.quantities.utils import get_relay

        try:
            relay = get_relay(self.inner)
            known = relay.get_variables()
        except AttributeError:
            # get_relay returns None unless there is exactly one relay.
            return

        unknown = [v for v in self.variables if v not in known]

        if unknown:
            raise ValueError(
                f"Evaluation binds variables {unknown} that are not in the "
                f"model (model has {known})."
            )

        self.dims = relay.get_dims()
        self.dims = {k: self.dims[k] for k in self.variables}

    def expand_like(self, one: Tensor, other: Tensor) -> Tensor:
        """Expand ``one`` to match the leading dimensions of ``other``."""
        while one.dim() < other.dim():
            one = one.unsqueeze(0)

        return one.expand(*other.shape[:-1], one.shape[-1])

    def as_batch_feature(self, x: Tensor, dim: int) -> Tensor:
        """Lift a raw given value to shape (..., batch, dim)."""
        if x.dim() >= 2:
            if x.shape[-1] != dim:
                raise ValueError(
                    f"value of shape {tuple(x.shape)} has no trailing dim axis "
                    f"of size {dim}"
                )

            return x

        if x.dim() == 1 and x.shape[-1] == dim:
            return x.unsqueeze(0)

        if dim == 1:
            return x.reshape(-1, 1)

        raise ValueError(
            f"value of shape {tuple(x.shape)} is ambiguous for dim {dim}; "
            f"pass an explicit trailing axis of size {dim}"
        )

    def forward(
        self,
        batch: Any = None,
        batch_id: int | None = None,
        space: str = "log",
        **kwargs: Any,
    ) -> Tensor:
        from rebayes.core.quantities.utils import get_first_value

        given = kwargs.pop("given_variables", None)

        value = self.value(batch)

        if isinstance(given, dict) or given is None:
            # Bind into a copy so the caller's dict is not mutated.
            given = dict() if given is None else dict(given)

            compatible = len(self.variables) == len(value) and isinstance(
                value, (list, tuple)
            )
            compatible |= len(self.variables) == 1 and isinstance(value, Tensor)

            already_given = any(var in given.keys() for var in self.variables)

            assert (
                compatible
            ), "Number of evaluated values does not match number of variables!"
            assert (
                not already_given
            ), "Some variables are already bound in given_variables!"

            value = [value] if isinstance(value, Tensor) else value

            reference = get_first_value(given) if given else None

            for i, var in enumerate(self.variables):
                obs = value[i]
                obs = (
                    self.as_batch_feature(obs, self.dims[var])
                    if self.dims is not None
                    else obs
                )
                obs = self.expand_like(obs, reference) if reference is not None else obs

                given[var] = obs
        elif isinstance(given, Tensor):
            obs = (
                self.as_batch_feature(value, self.dims[self.variables[0]])
                if self.dims is not None
                else value
            )
            obs = self.expand_like(obs, given)

            given = torch.cat([given, obs], dim=-1)
        else:
            raise ValueError("Given value is incompatible with Evaluation variables.")

        return self.inner(
            batch,
            batch_id=batch_id,
            space=space,
            given_variables=given,
            **kwargs,
        )


class Composition(Quantity):
    """Combine two quantities, or a quantity and a value, with an operator."""

    def __init__(
        self,
        left: Quantity,
        right: Quantity,
        operator: Operation,
    ):
        super().__init__()
        self.left = left
        self.right = right
        self.operator = operator

    def is_compatible(
        self, operator: Operation, left: Bimonoid, right: Bimonoid
    ) -> bool:
        # Not checked: every built-in strategy accepts any pair of bimonoids.
        return True

    def forward(
        self,
        batch: Any = None,
        batch_id: int | None = None,
        space: str = "log",
        **kwargs: Any,
    ) -> Tensor:
        left_value = self.left(batch, batch_id, space=space, **kwargs)
        right_value = self.right(batch, batch_id, space=space, **kwargs)

        if isinstance(left_value, Span) or isinstance(right_value, Span):
            raise TypeError(
                "A Span is a read-out, not a composable value: an Aggregation "
                "over a Free bimonoid terminates a chain and cannot be composed."
            )

        return self.operator(left_value, right_value)


class Aggregation(Quantity):
    """A Quantity that aggregates over a domain or distribution with a Strategy.

    ``variables`` selects what to aggregate over. A list of names aggregates exactly
    those. ``...`` aggregates every variable not bound by an ``Evaluation`` in the chain
    and not supplied through ``given_variables``. ``None`` defers to the strategy's
    global behaviour, as used by ``Expectation`` and ``KL``.
    """

    def __init__(
        self,
        quantity: Callable[[Tensor], Tensor] | Quantity,
        bimonoid: Bimonoid,
        strategy: "Strategy",
        variables: list[str] | EllipsisType | None = None,
    ):
        super().__init__()
        self.quantity = quantity
        self.bimonoid = bimonoid
        self.strategy = strategy
        self.variables = variables

    def _resolve_free(self, given: dict[str, Tensor] | None) -> list[str]:
        """Resolve ``variables=...`` to the unbound variables of the chain."""
        from rebayes.core.quantities.utils import get_evaluations, get_variables

        bound = set(given.keys()) if given else set()
        for evaluation_variables, _ in get_evaluations(self):
            bound |= set(evaluation_variables)

        variables: list[str] = []
        for v in get_variables(self):
            if v not in bound and v not in variables:
                variables.append(v)

        return variables

    def forward(
        self,
        batch: Any = None,
        batch_id: int | None = None,
        space: str = "log",
        **kwargs: Any,
    ) -> Tensor | Quantity:
        variables = self.variables

        if variables is Ellipsis:
            variables = self._resolve_free(kwargs.get("given_variables"))

        if variables is not None:
            kwargs.update({"aggregation_variables": variables})

        return self.strategy(
            quantity=self.quantity,
            bimonoid=self.bimonoid,
            batch=batch,
            batch_id=batch_id,
            space=space,
            **kwargs,
        )
