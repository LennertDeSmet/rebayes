from __future__ import annotations

import torch
from torch import Tensor


def _concat_last_dim(tensors: list[Tensor]) -> Tensor:
    """Concatenate along the last dimension, naming the shapes on a mismatch."""
    if len(tensors) == 1:
        return tensors[0]

    shapes = [t.shape for t in tensors]
    batch_prefixes = [s[:-1] for s in shapes]

    if any(bp != batch_prefixes[0] for bp in batch_prefixes):
        raise ValueError(
            "Cannot concatenate condition tensors: batch/sample prefix dims "
            f"differ. Got shapes {shapes}. Consider subclassing PF directly "
            "and building the parameterising tensor by name from inputs."
        )

    return torch.cat(tensors, dim=-1)


def recursive_concat(condition: list | Tensor) -> Tensor:
    """Flatten a nested list of tensors and concatenate it along the last dimension."""
    if not isinstance(condition, list):
        return condition

    flat: list[Tensor] = []
    for c in condition:
        flat.append(recursive_concat(c) if isinstance(c, list) else c)

    return _concat_last_dim(flat)


def align_block_members(
    samples: list[Tensor], names: list[str] | None = None, op: str = "sample"
) -> list[Tensor]:
    """Broadcast a block's sample tensors to a common shape in their middle dimensions.

    Members are concatenated along the last axis, but a data-dependent member can
    carry a batch axis that an unconditional member lacks. Only the middle
    dimensions are broadcast. The sample axis and the last axis stay as they are.

    Args:
        samples: One tensor per block member, each shaped ``(N, *middle, d)``.
        names: Member names for the error message.
        op: Calling operation name for the error message.

    Returns:
        The members expanded to ``(N, *common_middle, d)``.

    Raises:
        ValueError: If the middle dimensions cannot be broadcast.
    """
    middles = [tuple(sample.shape[1:-1]) for sample in samples]

    try:
        target = torch.broadcast_shapes(*middles)
    except RuntimeError:
        if names is None:
            names = [f"family[{i}]" for i in range(len(samples))]

        leading = [tuple(sample.shape[:-1]) for sample in samples]
        detail = ", ".join(f"{n}: {s}" for n, s in zip(names, leading))

        raise ValueError(
            f"{op} produced block members with non-broadcastable leading "
            f"shapes ({detail}). Members of one block must share every "
            f"dimension but the last, up to broadcasting of the middle "
            f"(batch/strategy) axes."
        )

    aligned = []
    for sample, middle in zip(samples, middles):
        pad = len(target) - len(middle)
        view = sample.reshape(sample.shape[0], *([1] * pad), *middle, sample.shape[-1])
        view = view.expand(sample.shape[0], *target, sample.shape[-1])

        aligned.append(view)

    return aligned


def standardize_trailing_shape(parameters: Tensor, dim: int, param_size: int) -> Tensor:
    """Reshape parameters to end in the shape (dim, param_size)."""
    if parameters.dim() == 0:
        parameters = parameters.unsqueeze(0)

    K = dim * param_size

    if parameters.dim() >= 2 and parameters.shape[-2:] == (dim, param_size):
        return parameters

    if parameters.shape[-1] == K:
        return parameters.view(*parameters.shape[:-1], dim, param_size)

    raise ValueError(
        f"Expected parameters shape ending in ({dim}, {param_size}) or ({K},), "
        f"but got {parameters.shape}"
    )


def standardize_two_param_shape(parameters: Tensor, dim: int) -> Tensor:
    """Reshape parameters of a two-parameter family to end in the shape (dim, 2)."""
    if parameters.shape[-1] == 2:
        if parameters.dim() == 1:
            parameters = parameters.unsqueeze(0)
        elif parameters.shape[-2] != dim:
            parameters = parameters.unsqueeze(-2)
    elif parameters.shape[-1] == 2 * dim:
        parameters = parameters.view(*parameters.shape[:-1], dim, 2)

    return parameters
