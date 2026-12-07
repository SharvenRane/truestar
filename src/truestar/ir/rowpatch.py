"""A large float input of a float64 reference, kept as the caller's tensor plus the rows written into it.

The token step of truestar.serve reads two KV pools (hundreds of MB each in float32) and writes a few
rows of each per layer with ``index_copy``. A float64 reference used to widen each pool whole and copy
it at every ``index_copy``: about six float64 copies of a 680 MB pool at once on the host, more than a
16 GB laptop can commit (docs/VERIFY_COST.md, Out of commit on Windows). A ``RowPatch`` holds instead

* ``base``: the tensor the reference was given, in its own dtype, on its own device, never copied;
* the rows written since, in float64: ``rows`` (sorted unique row numbers) and ``vals`` ([k, r]),

where a row is ``r`` consecutive elements (the last dim of the base). Its value is, element for
element, what the dense reference holds: ``base`` widened to float64 exactly, with the written rows
replaced. Only ``reshape`` (keeping the last dim), ``index_copy`` along dim 0 and the read of
``paged_attention`` take it; any other use asks for ``dense()``.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence

import torch

# a float input this large (float64 bytes) whose readers all take a RowPatch is kept as one
MIN_BYTES = 64 << 20
# the ops that take a RowPatch (paged_attention through its pools, inputs 1 and 2)
OPS = {"reshape": (0,), "index_copy": (0,), "paged_attention": (1, 2)}


class RowPatch:
    """A float64 view of ``base`` with some rows replaced (module docstring).

    Args:
        base: the caller's tensor, never copied.
        shape: the logical shape.
        rows: the sorted row numbers written; None for none.
        vals: their float64 values, ``[k, r]``; None for none.
        device: where rows and values live; None uses the base's device.
    """
    dtype = torch.float64

    def __init__(self, base: torch.Tensor, shape: Sequence[int], rows: Optional[torch.Tensor] = None,
                 vals: Optional[torch.Tensor] = None, device=None):
        self.base = base
        self.shape = torch.Size(shape)
        self.r = int(base.shape[-1]) if base.dim() else 1
        dev = torch.device(device) if device is not None else base.device
        self.rows = rows if rows is not None else torch.zeros(0, dtype=torch.int64, device=dev)
        self.vals = vals if vals is not None else torch.zeros(0, self.r, dtype=torch.float64, device=dev)

    # -- what the interpreter reads of a value
    @property
    def device(self):
        """The base's device."""
        return self.base.device

    def dim(self) -> int:
        """The number of dims of the logical shape."""
        return len(self.shape)

    def numel(self) -> int:
        """The element count of the logical shape."""
        return math.prod(self.shape)

    def detach(self):
        """This patch (it holds no autograd state)."""
        return self

    @property
    def n_rows(self) -> int:
        """The number of rows of ``r`` elements in the base."""
        return self.base.numel() // max(self.r, 1)

    def keeps_rows(self, shape: Sequence[int]) -> bool:
        """True when ``shape`` keeps the last dim and the element count, so the rows stay whole.

        Args:
            shape: the new shape.
        """
        return len(shape) >= 1 and int(shape[-1]) == self.r and math.prod(shape) == self.base.numel()

    # -- the three ops
    def reshape(self, shape: Sequence[int]):
        """Reshape; one dim may be -1.

        Args:
            shape: the new shape.

        Returns:
            A ``RowPatch`` when the rows stay whole, else the dense float64 tensor reshaped.
        """
        shape = [int(s) for s in shape]
        if shape.count(-1) == 1:                  # one dim left to infer, as torch reshape
            known = math.prod(s for s in shape if s != -1)
            shape[shape.index(-1)] = self.base.numel() // known if known else 0
        shape = tuple(shape)
        if not self.keeps_rows(shape):
            return self.dense().reshape(shape)
        return RowPatch(self.base, shape, self.rows, self.vals, self.vals.device)

    def index_copy(self, idx: torch.Tensor, src: torch.Tensor):
        """out = self; out[idx[j]] = src[j] along dim 0 (indices already checked unique and in range)."""
        per = math.prod(self.shape[1:]) // self.r          # rows of ``r`` in one dim 0 entry
        dev = self.vals.device
        idx = idx.to(dev, torch.int64)
        new = (idx[:, None] * per + torch.arange(per, device=dev)[None, :]).reshape(-1)
        vals = src.to(dev, torch.float64).reshape(-1, self.r)
        keep = ~torch.isin(self.rows, new)
        rows = torch.cat([self.rows[keep], new])
        vals = torch.cat([self.vals[keep], vals])
        order = torch.argsort(rows)
        return RowPatch(self.base, self.shape, rows[order], vals[order], dev)

    def gather(self, rows: torch.Tensor) -> torch.Tensor:
        """Float64 values of the given rows (any shape of row numbers) -> [..., r]."""
        dev = self.vals.device
        flat = rows.to(dev, torch.int64).reshape(-1)
        out = self.base.reshape(-1, self.r)[flat.to(self.base.device)].to(dev, torch.float64)
        if self.rows.numel():
            at = torch.searchsorted(self.rows, flat).clamp(max=self.rows.numel() - 1)
            hit = self.rows[at] == flat
            out[hit] = self.vals[at[hit]]
        return out.reshape(*rows.shape, self.r)

    def flat_chunk(self, lo: int, n: int) -> torch.Tensor:
        """Elements lo .. lo + n of the value (row major), float64, on the base device."""
        r = self.r
        first, last = lo // r, (lo + n + r - 1) // r
        rows = torch.arange(first, last, device=self.vals.device)
        block = self.gather(rows).reshape(-1)
        return block[lo - first * r: lo - first * r + n]

    def dense(self) -> torch.Tensor:
        """The full float64 tensor: the base widened, the written rows replaced.

        Returns:
            The tensor, on the rows' device.
        """
        out = self.base.to(self.vals.device, torch.float64).reshape(-1, self.r).clone()
        if self.rows.numel():
            out[self.rows] = self.vals
        return out.reshape(self.shape)


def dense(t):
    """The dense tensor of a ``RowPatch``; anything else is returned as is.

    Args:
        t: a ``RowPatch`` or a tensor.
    """
    return t.dense() if isinstance(t, RowPatch) else t


def patchable(prog, keep_outputs: bool) -> set:
    """ids of the float values of ``prog`` that may be a RowPatch: every reader is an op of OPS at an
    input that takes one, and each of those ops' outputs (but paged_attention's) is patchable too;
    a program output only with ``keep_outputs``."""
    readers = {}
    for n in prog.nodes:
        for j, x in enumerate(n.inputs):
            if x is not None:
                readers.setdefault(id(x), []).append((n, j))
    outs = {id(v) for v in prog.outputs}
    memo = {}

    def ok(v) -> bool:
        if id(v) in memo:
            return memo[id(v)]
        memo[id(v)] = False
        if not v.type.dtype.is_floating_point or (id(v) in outs and not keep_outputs):
            return False
        for n, j in readers.get(id(v), []):
            if n.op not in OPS or j not in OPS[n.op]:
                return False
            if n.op != "paged_attention" and not ok(n.outputs[0]):
                return False
        memo[id(v)] = True
        return True

    return {id(v) for v in list(prog.inputs) + [o for n in prog.nodes for o in n.outputs] if ok(v)}


__all__ = ["RowPatch", "dense", "patchable", "MIN_BYTES", "OPS"]
