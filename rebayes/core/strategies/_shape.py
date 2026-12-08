from __future__ import annotations

from torch import Tensor

from rebayes.core.quantities.utils import get_first_value


def broadcast_configurations(
    configurations: dict[str, Tensor],
    given_variables: dict[str, Tensor] | None,
    given_shape_slice: slice,
) -> dict[str, Tensor]:
    """Return fresh configurations broadcast to the batch shape of the givens."""
    if given_variables is None:
        return configurations

    first = get_first_value(given_variables)
    given_shape = first.shape[given_shape_slice]

    given_length = [1] * len(given_shape)
    out: dict[str, Tensor] = {}
    for k, v in configurations.items():
        reshaped = v.view(*v.shape[0:1], *given_length, *v.shape[1:])
        out[k] = reshaped.expand(*v.shape[0:1], *given_shape, *v.shape[1:])

    return out


def broadcast_given(
    given_variables: dict[str, Tensor],
    leading_size: int,
) -> dict[str, Tensor]:
    """Return a fresh dict with each variable repeated ``leading_size`` times."""
    out: dict[str, Tensor] = {}
    for k, v in given_variables.items():
        expanded = v.unsqueeze(0)
        out[k] = expanded.expand(leading_size, *v.shape)

    return out
