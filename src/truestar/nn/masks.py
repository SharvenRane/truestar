"""Attention masks for packed sequences, built in the program from run time offsets (2026-11-25).

Several documents packed into one row of length T (no padding) must not attend to each other. The
boundaries are data (``cu_seqlens``, as FlashAttention's varlen API takes them), so the mask is
computed inside the compiled program from an int64 tensor, and one program serves every packing:

    ids = nn.document_ids(offsets, T)          # [T]: the document of every position
    mask = nn.document_mask(ids)               # [T, T] bool, causal within each document
    y = ops.attention(q, k, v, mask=mask)      # == attention run on every document separately
    pos = nn.document_positions(ids, offsets)  # [T]: position inside its document (for RoPE)

``offsets`` is ``[n + 1]`` int64 with ``offsets[0] = 0``, strictly increasing, ``offsets[n] = T``.
Segment ids ``[B, T]`` (one packing per row) give a ``[B, 1, T, T]`` mask that broadcasts over heads.
Each function is ``nn.inline``: eager through PyTorch, compiled from the same source.
"""

from __future__ import annotations

from ..frontend import ops
from .core import inline


@inline
def document_ids(offsets, length):
    """The document index of each of ``length`` positions: the number of starts ``offsets[1:]`` at
    or before the position (int64 ``[length]``).

    Args:
        offsets: int64 ``[n + 1]`` with ``offsets[0] = 0``, strictly increasing, ``offsets[n] = length``
            (the ``cu_seqlens`` of FlashAttention's varlen API).
        length: the packed length T, a plain int.
    Returns:
        An int64 tensor ``[length]`` whose entry t is the document that position t belongs to, counted
        from 0.
    Example:
        import torch
        import truestar
        from truestar import Tensor, nn

        @truestar.native
        def ids_of(offsets: Tensor["N", "i64"]) -> Tensor[8, "i64"]:
            return nn.document_ids(offsets, 8)

        offsets = torch.tensor([0, 3, 5, 8], dtype=torch.int64)
        ids = ids_of(offsets)
        assert ids.tolist() == [0, 0, 0, 1, 1, 2, 2, 2]
        assert ids_of(torch.tensor([0, 8], dtype=torch.int64)).tolist() == [0] * 8
    """
    t = ops.reshape(ops.arange(length), [length, 1])
    started = t >= offsets.unsqueeze(0)
    return ops.sum(ops.cast(started, "i64"), dim=-1) - 1


@inline
def document_mask(ids, causal=True):
    """Bool mask, True where query i may read key j: same document (``ids[i] == ids[j]``) and, with
    ``causal``, ``j <= i``. ``ids`` ``[T]`` gives ``[T, T]``; ``[B, T]`` gives ``[B, 1, T, T]``.

    Args:
        ids: int64 document index of every position, from :func:`document_ids` (``[T]``), or one packing per
            row (``[B, T]``).
        causal: also require ``j <= i`` (default True).
    Returns:
        A bool tensor ``[T, T]`` (``[B, 1, T, T]`` for a 2D ``ids``, broadcasting over heads), to pass as
        ``mask=`` to ``ops.attention``.
    Example:
        import torch
        import truestar
        from truestar import Tensor, nn

        @truestar.native
        def causal_mask(ids: Tensor[6, "i64"]) -> Tensor[6, 6, "bool"]:
            return nn.document_mask(ids)

        @truestar.native
        def full_mask(ids: Tensor[6, "i64"]) -> Tensor[6, 6, "bool"]:
            return nn.document_mask(ids, causal=False)

        ids = torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.int64)
        same = ids.unsqueeze(1) == ids.unsqueeze(0)
        assert torch.equal(full_mask(ids), same)
        m = causal_mask(ids)
        assert torch.equal(m, same & torch.tril(torch.ones(6, 6, dtype=torch.bool)))
        assert bool(m[1, 0]) and not bool(m[0, 1]) and not bool(m[3, 2]) and bool(m[4, 3])
    """
    T = ids.shape[-1]
    same = ids.unsqueeze(-1) == ids.unsqueeze(-2)
    if causal:
        i = ops.reshape(ops.arange(T), [T, 1])
        j = ops.reshape(ops.arange(T), [1, T])
        same = same & (j <= i)
    if ids.dim() == 2:
        same = same.unsqueeze(1)
    return same


@inline
def document_positions(ids, offsets):
    """Position of every token inside its own document: ``t - offsets[ids[t]]`` (int64 ``[T]``)."""
    T = ids.shape[-1]
    return ops.arange(T) - ops.index_select(offsets, 0, ids)
