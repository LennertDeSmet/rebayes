"""Block members with compatible-but-unequal leading shapes broadcast instead
of raising.

A parallel block concatenates its members along the last axis, so they must
agree on every dimension but the last. A data-dependent family carries a
data-batch axis (sample ``(N, B, d)``) that an unconditional sibling lacks
(``(N, d)``); nesting strategies add further internal axes. These are
broadcast-compatible, not incompatible, and
:func:`rebayes.families._helpers.align_block_members` aligns them. Genuinely
non-broadcastable middles (``B=3`` vs ``B=5``) still raise.
"""

import torch

from rebayes.families import Bernoulli, Categorical, Relay
from rebayes.families._helpers import align_block_members
from rebayes.families.base import PF


class _BatchedInitial(PF):
    """A data-dependent PF: uniform categorical logits with a data-batch axis.

    Reads ``inputs["data"]`` (shape ``(B, ...)``) and returns logits shaped
    ``(B, dim * num_categories)`` so the family samples ``(N, B, dim)``.
    """

    def __init__(self, dim: int, num_categories: int):
        super().__init__()
        self.dim = dim
        self.num_categories = num_categories

    def forward(self, inputs: dict) -> torch.Tensor:
        data = inputs["data"]
        batch = data.shape[0]
        width = self.dim * self.num_categories
        return torch.zeros(batch, width)


def test_align_pads_missing_batch_axis():
    # (N, B, d) data-dependent member alongside (N, d) unconditional member.
    data_dependent = torch.zeros(4, 3, 2)
    unconditional = torch.zeros(4, 1)
    aligned = align_block_members([data_dependent, unconditional])
    assert [tuple(t.shape) for t in aligned] == [(4, 3, 2), (4, 3, 1)]


def test_align_broadcasts_rank_mismatch_from_nesting():
    # A nested strategy adds a middle axis to one member only; ranks differ but
    # the middles are right-aligned broadcast-compatible.
    nested = torch.zeros(4, 5, 3, 2)
    flat = torch.zeros(4, 2)
    aligned = align_block_members([nested, flat])
    assert [tuple(t.shape) for t in aligned] == [(4, 5, 3, 2), (4, 5, 3, 2)]


def test_align_preserves_distinct_last_dims():
    # The variable axis is meant to differ — only the leading shape is unified.
    a = torch.zeros(4, 3, 2)
    b = torch.zeros(4, 5)
    aligned = align_block_members([a, b])
    assert [tuple(t.shape) for t in aligned] == [(4, 3, 2), (4, 3, 5)]


def test_align_rejects_non_broadcastable_middle():
    a = torch.zeros(4, 3, 2)
    b = torch.zeros(4, 5, 1)
    names = ["node_a", "node_b"]
    try:
        align_block_members([a, b], names, "Parallel.sample")
    except ValueError as error:
        message = str(error)
        assert "node_a" in message and "node_b" in message
        assert "(4, 3)" in message and "(4, 5)" in message
    else:
        raise AssertionError("expected a ValueError for B=3 vs B=5")


def test_relay_mixes_data_dependent_and_plain_roots():
    # A block 0 that mixes a data-dependent root (batch B) with a plain root
    # (no batch) samples a joint of shape (N, B, D).
    grid = 4
    cats = 5
    batch = 3
    num_samples = 7

    model = Relay()
    model.add(
        "position",
        Categorical(dim=2, num_categories=cats, pf=_BatchedInitial(2, cats)),
    )
    model.add("coin", Bernoulli(dim=1, trainable=True))

    data = torch.zeros(batch, grid)
    samples = model.sample(num_samples, data=data)

    # dim 2 (position) + dim 1 (coin) = 3, batch B threaded through the middle.
    assert tuple(samples.shape) == (num_samples, batch, 3)


def test_relay_mixed_roots_as_dict_are_broadcast_consistent():
    grid = 4
    cats = 5
    batch = 3
    num_samples = 7

    model = Relay()
    model.add(
        "position",
        Categorical(dim=2, num_categories=cats, pf=_BatchedInitial(2, cats)),
    )
    model.add("coin", Bernoulli(dim=1, trainable=True))

    data = torch.zeros(batch, grid)
    samples = model.sample(num_samples, data=data, as_dict=True)

    assert tuple(samples["position"].shape) == (num_samples, batch, 2)
    # The plain root is broadcast to carry the same (N, B) leading shape.
    assert tuple(samples["coin"].shape) == (num_samples, batch, 1)
