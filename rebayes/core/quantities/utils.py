from __future__ import annotations

from typing import Callable, TypeVar

from torch import Tensor

from rebayes.core.quantities import (
    Aggregation,
    Composition,
    Conditional,
    Evaluation,
    Quantity,
    RelayQuantity,
)

T = TypeVar("T")


def _walk_quantity(
    quantity: Quantity,
    leaf_fn: Callable[[RelayQuantity], T],
    reduce: Callable[[T, T], T],
) -> T:
    """Apply ``leaf_fn`` at the leaves of a quantity tree and merge with ``reduce``."""
    node = quantity

    if isinstance(node, Aggregation):
        return _walk_quantity(node.quantity, leaf_fn, reduce)

    if isinstance(node, Evaluation):
        return _walk_quantity(node.inner, leaf_fn, reduce)

    if isinstance(node, Conditional):
        return _walk_quantity(node.inner, leaf_fn, reduce)

    if isinstance(node, Composition):
        left = _walk_quantity(node.left, leaf_fn, reduce)
        right = _walk_quantity(node.right, leaf_fn, reduce)

        return reduce(left, right)

    if isinstance(node, RelayQuantity):
        return leaf_fn(node)

    raise ValueError(
        f"Quantity {node} is not a valid intermediate quantity or leaf Relay."
    )


def get_domain(quantity: Quantity) -> dict[str, Tensor]:
    assert isinstance(quantity, Quantity)
    return _walk_quantity(
        quantity,
        leaf_fn=lambda n: n.relay.get_enumerable_domain(),
        reduce=lambda a, b: {**a, **b},
    )


def get_dims(quantity: Quantity) -> dict[str, int]:
    assert isinstance(quantity, Quantity)
    return _walk_quantity(
        quantity,
        leaf_fn=lambda n: n.relay.get_dims(),
        reduce=lambda a, b: {**a, **b},
    )


def get_variables(quantity: Quantity) -> list[str]:
    assert isinstance(quantity, Quantity)
    return _walk_quantity(
        quantity,
        leaf_fn=lambda n: n.relay.get_variables(),
        reduce=lambda a, b: a + b,
    )


def get_modelled_variables(quantity: Quantity) -> list[str]:
    """List the variables a quantity's relays model, without open `Condition` slots."""
    from rebayes.families.base import Condition

    assert isinstance(quantity, Quantity)
    return _walk_quantity(
        quantity,
        leaf_fn=lambda n: [
            name
            for name, family in n.relay._nodes.items()
            if not isinstance(family, Condition)
        ],
        reduce=lambda a, b: a + b,
    )


def get_evaluations(
    quantity: Quantity,
) -> list[tuple[list[str], Callable]]:
    """Collect (variables, value) bindings from Evaluation nodes in the tree."""
    node = quantity
    out: list[tuple[list[str], Callable]] = []
    while True:
        if isinstance(node, Aggregation):
            node = node.quantity
            continue

        if isinstance(node, Evaluation):
            out.append((node.variables, node.value))
            node = node.inner
            continue

        if isinstance(node, Conditional):
            node = node.inner
            continue

        if isinstance(node, Composition):
            return out + get_evaluations(node.left) + get_evaluations(node.right)

        return out


def get_relay(quantity: Quantity):
    """Return the single Relay under `quantity`, or None if there is not exactly one."""
    from rebayes.families.relay import Relay

    if isinstance(quantity, Relay):
        return quantity

    relays = _walk_quantity(
        quantity,
        leaf_fn=lambda n: [n.relay],
        reduce=lambda a, b: a + b,
    )
    unique = {id(r): r for r in relays}

    if len(unique) == 1:
        return next(iter(unique.values()))

    return None


def get_first_value(d: dict) -> Tensor:
    return next(iter(d.values()))
