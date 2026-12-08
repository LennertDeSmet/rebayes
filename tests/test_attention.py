import math

import pytest
import torch

from rebayes.neural.attention import MultiHeadAttention

BATCH, LENGTH, EMBED, HEADS = 2, 4, 6, 2


def _attention():
    torch.manual_seed(0)
    return MultiHeadAttention(EMBED, EMBED, EMBED, EMBED, HEADS)


def _reference(attention, x, mask):
    """Attend by hand with the module's weights; `mask` is additive or None."""
    query, key, value = torch.chunk(attention.packed_proj(x), 3, dim=-1)

    query, key, value = (_heads(part) for part in (query, key, value))

    scores = query @ key.transpose(-2, -1)
    scores = scores / math.sqrt(attention.E_head)
    if mask is not None:
        scores = scores + mask

    weights = torch.softmax(scores, dim=-1)

    out = weights @ value
    out = out.transpose(1, 2)
    out = out.flatten(-2)
    return attention.out_proj(out)


def _heads(projected):
    """Split `(batch, length, embed)` into `(batch, heads, length, head_embed)`."""
    projected = projected.unflatten(-1, [HEADS, -1])
    return projected.transpose(1, 2)


def _inputs():
    torch.manual_seed(1)
    return torch.randn(BATCH, LENGTH, EMBED)


def test_no_mask_matches_unmasked_attention():
    attention = _attention()
    x = _inputs()

    out = attention(x, x, x)

    expected = _reference(attention, x, None)
    torch.testing.assert_close(out, expected)


def test_boolean_mask_blocks_false_positions():
    attention = _attention()
    x = _inputs()

    keep = (
        torch.rand(
            BATCH, HEADS, LENGTH, LENGTH, generator=torch.Generator().manual_seed(2)
        )
        > 0.4
    )
    keep[..., 0] = True
    assert not keep.all()

    out = attention(x, x, x, attn_mask=keep)

    additive = torch.zeros(keep.shape).masked_fill(~keep, float("-inf"))
    expected = _reference(attention, x, additive)
    torch.testing.assert_close(out, expected)


def test_float_mask_is_added_to_scores():
    attention = _attention()
    x = _inputs()

    bias = torch.randn(
        BATCH, HEADS, LENGTH, LENGTH, generator=torch.Generator().manual_seed(3)
    )

    out = attention(x, x, x, attn_mask=bias)

    expected = _reference(attention, x, bias)
    torch.testing.assert_close(out, expected)


def test_query_key_mask_broadcasts_over_batch_and_heads():
    attention = _attention()
    x = _inputs()

    keep = torch.ones(LENGTH, LENGTH, dtype=torch.bool)
    keep[:, -1] = False

    out = attention(x, x, x, attn_mask=keep)

    additive = torch.zeros(keep.shape).masked_fill(~keep, float("-inf"))
    expected = _reference(attention, x, additive)
    torch.testing.assert_close(out, expected)


def test_mask_with_causal_raises():
    attention = _attention()
    x = _inputs()

    keep = torch.ones(LENGTH, LENGTH, dtype=torch.bool)

    with pytest.raises((ValueError, RuntimeError)):
        attention(x, x, x, attn_mask=keep, is_causal=True)
