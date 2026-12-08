import einops as E
import torch
from torch import Tensor

from rebayes.core.algebras import Bimonoid, Free
from rebayes.core.quantities import Quantity


def detach_samples(samples: Tensor | dict[str, Tensor]) -> Tensor | dict[str, Tensor]:
    if isinstance(samples, dict):
        detached = {k: v.detach() for k, v in samples.items()}
    else:
        detached = samples.detach()

    return detached


def reinforce(
    samples: Tensor | dict[str, Tensor],
    quantity: Quantity,
    log_p: Tensor,
    **kwargs,
):
    detached = detach_samples(samples)
    gradient = quantity(kwargs.get("batch"), space="nat", given_variables=detached)
    gradient = gradient * log_p
    gradient = gradient.mean()

    return gradient


def rloo(
    samples: Tensor | dict[str, Tensor],
    quantity: Quantity,
    log_p: Tensor,
    batch: Tensor | None = None,
    bimonoid: Bimonoid | None = None,
    **kwargs,
):
    detached = detach_samples(samples)
    expectant = quantity(batch, space="nat", given_variables=detached)

    n = expectant.shape[0]
    n = torch.ones_like(log_p) * n

    expectation = bimonoid.oplus(expectant, dim=0, keepdim=True, space="nat") / n

    gradient = expectant
    gradient = (gradient - expectation) * log_p
    gradient = bimonoid.oplus(gradient, dim=0, space="nat") / (n - 1)

    return gradient


def weighted_expectation(
    expectation: Tensor,
    log_q: Tensor,
    n: Tensor,
    bimonoid: Bimonoid,
    space: str,
) -> Tensor:
    """Importance-weight a family of values by 1/(n q) and combine it."""
    n_term = 1 / n if space == "nat" else -torch.log(n)
    q_term = (-log_q).exp() if space == "nat" else -log_q

    expectation = bimonoid.scale(expectation, n_term, space)
    expectation = bimonoid.scale(expectation, q_term, space)
    expectation = bimonoid.oplus(expectation, dim=0, space=space)

    return expectation


def reject_span(bimonoid: Bimonoid, path: str) -> None:
    """Refuse a `Free` bimonoid where a scalar carrier is required."""
    if isinstance(bimonoid, Free):
        raise TypeError(
            f"{path} needs a scalar carrier, but {bimonoid} builds a Span. "
            "A Span is a read-out, not a loss: aggregate it separately."
        )


def indecater_matrix(
    num_categories, dim, num_samples, batch_size, device=None
) -> tuple[Tensor, Tensor]:
    shape = [num_categories, dim, num_samples, batch_size, dim]
    matrix = torch.ones(shape, dtype=torch.int64, requires_grad=False, device=device)
    replacement = torch.zeros(
        shape, dtype=torch.int64, requires_grad=False, device=device
    )

    for i in range(dim):
        for j in range(num_categories):
            matrix[j, i, :, :, i] = 0
            replacement[j, i, :, :, i] = j

    return matrix, replacement


def indecater_samples(
    theta: Tensor, num_categories, dim, num_samples, batch_size
) -> Tensor:
    matrix, replacement = indecater_matrix(
        num_categories, dim, num_samples, batch_size, device=theta.device
    )
    enumerated = E.repeat(
        theta, "s b d2 -> c d1 s b d2", c=num_categories, d1=dim, s=num_samples
    )

    with_replacements = enumerated * matrix + replacement
    flattened = E.rearrange(with_replacements, "c d1 s b d2 -> (c d1 s) b d2")

    return flattened


def _locate_categorical(proposal):
    """Return (var_name, node, D, K) for the single CategoricalPDF in proposal."""
    from rebayes.families.categorical import CategoricalPDF
    from rebayes.families.relay import Relay

    if isinstance(proposal, Relay):
        cat_items = [
            (name, node)
            for name, node in proposal._nodes.items()
            if isinstance(node, CategoricalPDF)
        ]

        if len(cat_items) != 1:
            raise ValueError(
                f"indecater supports exactly one categorical variable; "
                f"found {[n for n, _ in cat_items]}"
            )

        cat_var, cat_node = cat_items[0]
    elif isinstance(proposal, CategoricalPDF):
        cat_var, cat_node = None, proposal
    else:
        raise TypeError("proposal must be a Relay or CategoricalPDF.")

    return cat_var, cat_node, cat_node.dim, cat_node.num_categories


def _build_ic_given(
    proposal, cat_var, ic_sample: Tensor, batch
) -> Tensor | dict[str, Tensor]:
    """Propagate ic_sample through relay to fill in downstream variables."""
    from rebayes.families.relay import Relay

    if isinstance(proposal, Relay):
        return proposal.propagate({cat_var: ic_sample}, data=batch)

    return ic_sample


def _draw_ic_samples_shared(
    proposal, cat_var: str, K: int, D: int, num_samples: int, batch
) -> tuple[Tensor, int]:
    """Draw N base samples shared across all D dimensions (standard IndeCateR)."""
    base = proposal.sample(num_samples, data=batch, as_dict=True)[cat_var]
    B = base.shape[-2]

    return indecater_samples(base, K, D, num_samples, B), B


def _draw_ic_samples_per_dim(
    proposal, cat_var: str, K: int, D: int, num_samples: int, batch
) -> tuple[Tensor, int]:
    """Draw N independent base samples per dimension (IndeCateR+).

    This costs D·N proposal evaluations instead of reusing one pool across dimensions.
    """
    big_base = proposal.sample(D * num_samples, data=batch, as_dict=True)[cat_var]
    B = big_base.shape[-2]

    big_base = big_base.view(D, num_samples, B, D)
    ic = big_base.unsqueeze(0).expand(K, D, num_samples, B, D).clone()

    k_range = torch.arange(K, device=ic.device)

    for d in range(D):
        ic[:, d, :, :, d] = k_range.view(K, 1, 1)

    return E.rearrange(ic, "c d1 s b d2 -> (c d1 s) b d2"), B


def _indecater_gradient(
    ic_given: Tensor | dict[str, Tensor],
    quantity: Quantity,
    batch,
    cat_node,
    K: int,
    D: int,
    num_samples: int,
) -> Tensor:
    """IndeCateR gradient formula (Proposition 4.1, De Smet et al., NeurIPS 2023)."""
    f_values = quantity(batch, space="nat", given_variables=ic_given)
    logits = cat_node._get_params(data=batch)

    p = torch.softmax(logits, dim=-1)
    nabla = E.rearrange(f_values, "(c d s) b -> b d c s", c=K, d=D, s=num_samples)
    nabla = nabla.mean(dim=-1)
    nabla = nabla * p
    nabla = nabla.sum(dim=[-2, -1])
    nabla = nabla / D

    return nabla


def indecater(
    samples: Tensor | dict[str, Tensor],
    quantity: Quantity,
    log_p: Tensor,
    batch: Tensor | None = None,
    bimonoid: Bimonoid | None = None,
    proposal=None,
    num_samples: int | None = None,
    **kwargs,
) -> Tensor:
    """IndeCateR gradient estimator (De Smet et al., NeurIPS 2023).

    It Rao-Blackwellises REINFORCE over independent categoricals: N shared base
    samples, then all K categories for each of the D dimensions, K·D·N evaluations.

    Args:
        samples: Base samples drawn by MC. Unused.
        quantity: The quantity whose expectation gradient is sought.
        log_p: Joint log-probability of ``samples``. Unused.
        batch: Data mini-batch passed to the proposal and quantity.
        bimonoid: Unused.
        proposal: A Relay with exactly one Categorical node, or a Categorical.
        num_samples: N base samples drawn once and shared across the D dimensions.

    Returns:
        The gradient estimate of shape (B,). MC wraps it in a straight-through form.
    """
    if proposal is None:
        raise ValueError("indecater requires proposal= (passed automatically by MC).")

    if num_samples is None:
        raise ValueError(
            "indecater requires num_samples= (passed automatically by MC)."
        )

    cat_var, cat_node, D, K = _locate_categorical(proposal)
    ic_sample, _ = _draw_ic_samples_shared(proposal, cat_var, K, D, num_samples, batch)

    ic_given = _build_ic_given(proposal, cat_var, ic_sample.detach(), batch)
    return _indecater_gradient(ic_given, quantity, batch, cat_node, K, D, num_samples)


def indecater_plus(
    samples: Tensor | dict[str, Tensor],
    quantity: Quantity,
    log_p: Tensor,
    batch: Tensor | None = None,
    bimonoid: Bimonoid | None = None,
    proposal=None,
    num_samples: int | None = None,
    **kwargs,
) -> Tensor:
    """IndeCateR+ gradient estimator, which samples each dimension independently.

    This decorrelates the gradient across dimensions at the cost of D·N proposal
    evaluations instead of N.

    Args:
        samples: Base samples drawn by MC. Unused.
        quantity: The quantity whose expectation gradient is sought.
        log_p: Joint log-probability of ``samples``. Unused.
        batch: Data mini-batch passed to the proposal and quantity.
        bimonoid: Unused.
        proposal: A Relay with exactly one Categorical node, or a Categorical.
        num_samples: N samples drawn per dimension.

    Returns:
        The gradient estimate of shape (B,). MC wraps it in a straight-through form.
    """
    if proposal is None:
        raise ValueError("indecater+ requires proposal= (passed automatically by MC).")

    if num_samples is None:
        raise ValueError(
            "indecater+ requires num_samples= (passed automatically by MC)."
        )

    cat_var, cat_node, D, K = _locate_categorical(proposal)
    ic_sample, _ = _draw_ic_samples_per_dim(proposal, cat_var, K, D, num_samples, batch)

    ic_given = _build_ic_given(proposal, cat_var, ic_sample.detach(), batch)
    return _indecater_gradient(ic_given, quantity, batch, cat_node, K, D, num_samples)


def pathwise(
    samples: Tensor,
    quantity: Quantity,
    log_p: Tensor,
    batch: Tensor | None = None,
    bimonoid: Bimonoid | None = None,
    **kwargs,
) -> Tensor:
    expectant = quantity(batch, space="nat", given_variables=samples)

    n = expectant.shape[0]
    n = torch.ones_like(log_p) * n

    return bimonoid.oplus(expectant, dim=0, space="nat") / n
