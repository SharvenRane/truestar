"""Reduction trees: the order of a reduction as a value of Lumen's type system.

A tree is a binary tree over the *logical* index of the reduced axis (never over threads). Leaves
are slot numbers 0 .. slots-1 (slots >= the reduced extent: slots past the extent are padding and
hold the operation's neutral element, exactly as a masked lane does on the GPU) and the special
leaf NEUTRAL (-1), the initial value of an accumulator (a looped reduction starts from 0.0 or
-inf). Internal nodes are one rounded binary operation each.

Kinds (PHASE_E_DESIGN 3.3, plus the two that describe what GPU code does today):

* seq                ((x0 + x1) + x2) + ...
* pairwise           balanced tree pairing adjacent indices
* butterfly          balanced tree pairing i with i + n/2 (the warp shuffle xor tree)
* blocked(b, i, o)   chunks of b consecutive indices reduced by i, partials by o
* gpu_row(v, lanes, warps, reps, fold)
                     the tree of a register tiled row reduction: thread (warp w, lane l) owns
                     columns rc*(v*lanes*warps) + w*(v*lanes) + l*v + e for rc < reps, e < v and
                     folds them in that order, by seq (fold "seq") or by pairwise (fold
                     "pairwise"); lanes then combine by butterfly; warps by butterfly. This is the
                     layout tree of Triton's tl.sum and of Lumen's PTX: Triton 3.7 folds a
                     thread's elements by seq, Triton 3.8 and 3.9 by pairwise (measured, docs/LUMEN.md 3).
* chain(block, inner) a looped reduction: seq over NEUTRAL then inner(block k) for k = 0, 1, ...

Two trees are the same order when they are equal up to swapping the children of a node (IEEE
addition, max and min are commutative bit for bit, apart from NaN payloads); `fingerprint` is a
Merkle hash with that property and is what the translation validator compares.

Non tree orders (declared, evaluated by their own rules): order_free (binned exact sum, any
physical order gives the same bits), any (unordered, nondeterministic), and mma_chain (mma.py).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from .errors import LumenError

NEUTRAL = -1
U32 = 2.0 ** -24          # unit roundoff of float32


def _pow2(n: int) -> bool:
    return n >= 1 and (n & (n - 1)) == 0


class _Builder:
    """Accumulates internal nodes. A handle is a leaf (>= 0 or NEUTRAL) or ('n', k)."""

    def __init__(self, slots: int):
        self.slots = slots
        self.nodes: List[Tuple[int, int]] = []

    def join(self, a: int, b: int) -> int:
        self.nodes.append((a, b))
        return self.slots + len(self.nodes) - 1   # node handles follow the leaves


# ------------------------------------------------------------------ tree kinds (build functions)


def _seq(B: _Builder, hs: Sequence[int]) -> int:
    if not hs:
        raise LumenError("TS1609", "empty reduction")
    acc = hs[0]
    for h in hs[1:]:
        acc = B.join(acc, h)
    return acc


def _pairwise(B: _Builder, hs: Sequence[int]) -> int:
    hs = list(hs)
    if not hs:
        raise LumenError("TS1609", "empty reduction")
    while len(hs) > 1:
        nxt = [B.join(hs[i], hs[i + 1]) for i in range(0, len(hs) - 1, 2)]
        if len(hs) % 2:
            nxt.append(hs[-1])
        hs = nxt
    return hs[0]


def _butterfly(B: _Builder, hs: Sequence[int]) -> int:
    hs = list(hs)
    if not _pow2(len(hs)):
        raise LumenError("TS1609", f"butterfly needs a power of two count, got {len(hs)}")
    while len(hs) > 1:
        h = len(hs) // 2
        hs = [B.join(hs[i], hs[i + h]) for i in range(h)]
    return hs[0]


@dataclass(frozen=True)
class Kind:
    """A tree kind: a name, parameters and a build function over a list of handles."""
    name: str
    params: Tuple = ()

    def build(self, B: _Builder, hs: Sequence[int]) -> int:
        """Build this kind's tree over the handles and return the root.

        Args:
            B: the builder that joins handles into nodes.
            hs: the leaf handles, in slot order.

        Returns:
            The root handle.

        Raises:
            LumenError: TS1609 when the handle count does not fit the kind (a butterfly needs a power of
                two, a gpu_row its exact count) or the kind is unknown.
        """
        n = self.name
        if n == "seq":
            return _seq(B, hs)
        if n == "pairwise":
            return _pairwise(B, hs)
        if n == "butterfly":
            return _butterfly(B, hs)
        if n == "blocked":
            b, inner, outer = self.params
            parts = [inner.build(B, hs[i:i + b]) for i in range(0, len(hs), b)]
            return outer.build(B, parts)
        if n == "gpu_row":
            v, lanes, warps, reps = self.params[:4]
            fold = _pairwise if self.params[4:] == ("pairwise",) else _seq
            if len(hs) != v * lanes * warps * reps:
                raise LumenError("TS1609", f"gpu_row{self.params} covers {v * lanes * warps * reps} "
                                           f"slots, got {len(hs)}")
            span = v * lanes * warps
            warp_parts = []
            for w in range(warps):
                lane_parts = []
                for ln in range(lanes):
                    cols = [rc * span + w * (v * lanes) + ln * v + e
                            for rc in range(reps) for e in range(v)]
                    lane_parts.append(fold(B, [hs[c] for c in cols]))
                warp_parts.append(_butterfly(B, lane_parts))
            return _butterfly(B, warp_parts)
        if n == "chain":
            block, inner = self.params
            parts = [NEUTRAL] + [inner.build(B, hs[i:i + block]) for i in range(0, len(hs), block)]
            return _seq(B, parts)
        raise LumenError("TS1609", f"unknown tree kind {n!r}")

    def __str__(self):
        if not self.params:
            return self.name
        return f"{self.name}({', '.join(str(p) for p in self.params)})"


def seq() -> Kind:
    """The sequential order: a left to right running sum."""
    return Kind("seq")


def pairwise() -> Kind:
    """The pairwise order: neighbours joined level by level."""
    return Kind("pairwise")


def butterfly() -> Kind:
    """The butterfly order: element i joined with element i + n/2 at each level (n a power of two)."""
    return Kind("butterfly")


def blocked(b: int, inner: Kind, outer: Kind) -> Kind:
    """Blocks of ``b`` summed by ``inner``, then the block sums by ``outer``.

    Args:
        b: the block size.
        inner: the order within a block.
        outer: the order over the block sums.

    Returns:
        The kind.

    Raises:
        LumenError: TS1609 when ``b`` is below 1.
    """
    if b < 1:
        raise LumenError("TS1609", "blocked needs b >= 1")
    return Kind("blocked", (int(b), inner, outer))


def gpu_row(v: int, lanes: int, warps: int, reps: int, fold: str = "seq") -> Kind:
    """The order of a GPU row reduction: a lane's ``v`` elements over ``reps`` repetitions folded
    in (rep, element) order by ``fold``, then a butterfly over the lanes and another over the warps.

    Args:
        v: elements per lane per repetition.
        lanes: lanes per warp.
        warps: warps.
        reps: repetitions along the row.
        fold: ``"seq"`` (a running sum, Triton 3.7's tl.sum) or ``"pairwise"`` (adjacent pairs
            level by level, Triton 3.8 and 3.9's tl.sum).

    Returns:
        The kind (a seq fold keeps the four parameter form).

    Raises:
        LumenError: TS1609 when a parameter is not a power of two or the fold is unknown.
    """
    for x in (v, lanes, warps, reps):
        if not _pow2(x):
            raise LumenError("TS1609", f"gpu_row parameters must be powers of two, got {(v, lanes, warps, reps)}")
    if fold not in ("seq", "pairwise"):
        raise LumenError("TS1609", f"gpu_row fold must be seq or pairwise, got {fold!r}")
    base = (int(v), int(lanes), int(warps), int(reps))
    return Kind("gpu_row", base if fold == "seq" else base + ("pairwise",))


def chain(block: int, inner: Kind) -> Kind:
    """Blocks summed by ``inner``, then added in sequence to a running sum that starts at zero.

    Args:
        block: the block size.
        inner: the order within a block.

    Returns:
        The kind.
    """
    return Kind("chain", (int(block), inner))


# ------------------------------------------------------------------ concrete trees


@dataclass
class Tree:
    """A kind instantiated over `slots` leaves (the first `extent` are data, the rest padding)."""
    kind: Kind
    slots: int
    extent: int
    nodes: List[Tuple[int, int]] = field(default_factory=list, repr=False)
    root: int = 0

    @staticmethod
    def of(kind: Kind, slots: int, extent: Optional[int] = None) -> "Tree":
        """The tree of a kind over ``slots`` leaves.

        Args:
            kind: the tree kind.
            slots: the leaf count.
            extent: the logical length the slots stand for; None means ``slots``.

        Returns:
            The ``Tree``.
        """
        B = _Builder(slots)
        root = kind.build(B, list(range(slots)))
        return Tree(kind, slots, slots if extent is None else extent, B.nodes, root)

    @staticmethod
    def from_nodes(slots: int, extent: int, nodes, root, kind: Optional[Kind] = None) -> "Tree":
        """A tree from nodes recorded elsewhere (an observed order).

        Args:
            slots: the leaf count.
            extent: the logical length.
            nodes: the internal nodes.
            root: the root handle.
            kind: the kind; None names it ``observed``.

        Returns:
            The ``Tree``.
        """
        return Tree(kind or Kind("observed"), slots, extent, list(nodes), root)

    # ---- structure
    def fingerprint(self) -> str:
        """Merkle hash invariant under swapping the two children of any node."""
        memo = {}

        def leaf(h):
            return hashlib.blake2b(f"L{h}".encode(), digest_size=16).digest()

        for k, (a, b) in enumerate(self.nodes):
            ha = memo[a] if a >= self.slots else leaf(a)
            hb = memo[b] if b >= self.slots else leaf(b)
            lo, hi = (ha, hb) if ha <= hb else (hb, ha)
            memo[self.slots + k] = hashlib.blake2b(b"N" + lo + hi, digest_size=16).digest()
        r = memo[self.root] if self.root >= self.slots else leaf(self.root)
        return r.hex()

    def leaf_depths(self) -> np.ndarray:
        """Number of rounded operations on each data leaf's path to the root."""
        depth = {self.root: 0}
        for k in range(len(self.nodes) - 1, -1, -1):
            h = self.slots + k
            d = depth.get(h)
            if d is None:
                continue
            a, b = self.nodes[k]
            depth[a] = d + 1
            depth[b] = d + 1
        return np.array([depth.get(i, 0) for i in range(self.extent)], dtype=np.int64)

    def depth(self) -> int:
        """The most rounded operations on any leaf's path to the root (0 for no leaves)."""
        d = self.leaf_depths()
        return int(d.max()) if d.size else 0

    # ---- evaluation
    def evaluate(self, x: np.ndarray, op: str, neutral: float, dtype=np.float32) -> np.ndarray:
        """Reduce the last axis of x (extent entries) along this tree, every node rounded in
        dtype (float32: IEEE round to nearest even, exactly as the GPU's add.f32)."""
        x = np.asarray(x, dtype=dtype)
        if x.shape[-1] != self.extent:
            raise LumenError("TS1609", f"tree over {self.extent} entries applied to {x.shape[-1]}")
        lead = x.shape[:-1]
        neu = np.full(lead, neutral, dtype=dtype)
        # max and min keep a NaN, as the tile PTX (max.NaN.f32) and Triton (_ts_max) do
        fn: Callable = {"add": np.add, "max": np.maximum, "min": np.minimum}[op]
        vals = {}

        def get(h):
            if h == NEUTRAL or (0 <= h < self.slots and h >= self.extent):
                return neu
            if h < self.slots:
                return x[..., h]
            return vals[h]

        with np.errstate(all="ignore"):
            for k, (a, b) in enumerate(self.nodes):
                vals[self.slots + k] = fn(get(a), get(b)).astype(dtype, copy=False)
        return get(self.root)

    def error_bound(self, x: np.ndarray) -> np.ndarray:
        """Rigorous forward bound |fl_T(x) - sum x| <= sum_i gamma_{d_i} |x_i| (float32 sums)."""
        d = self.leaf_depths().astype(np.float64)
        g = d * U32 / (1 - d * U32)
        return np.sum(np.abs(np.asarray(x, dtype=np.float64)) * g, axis=-1)


def same_order(a: Tree, b: Tree) -> bool:
    """True when two trees have the same leaf count and the same fingerprint (children swaps allowed).

    Args:
        a: the first tree.
        b: the second tree.
    """
    return a.slots == b.slots and a.fingerprint() == b.fingerprint()


# ------------------------------------------------------------------ non tree orders


@dataclass(frozen=True)
class OrderFree:
    """Binned exact sum rounded once (kernel/ordersum.py): any physical order, same bits."""
    name: str = "order_free"


@dataclass(frozen=True)
class AnyOrder:
    """Explicitly unordered: nondeterministic, cannot claim cross chip bits."""
    name: str = "any"


def slots_for(kind: Kind, extent: int) -> int:
    """Leaf slots a kind needs for a reduction of `extent` entries (padding included)."""
    n = kind.name
    if n == "gpu_row":
        v, lanes, warps, reps = kind.params[:4]
        return v * lanes * warps * reps
    if n == "chain":
        block, _ = kind.params
        return -(-extent // block) * block
    if n == "butterfly":
        return 1 << max(0, (extent - 1).bit_length())
    return extent


_CACHE: dict = {}


def instantiate(kind: Kind, extent: int) -> Tree:
    """The concrete tree of `kind` over a reduction of `extent` entries (cached)."""
    key = (kind, extent)
    t = _CACHE.get(key)
    if t is None:
        t = Tree.of(kind, slots_for(kind, extent), extent)
        if len(_CACHE) > 256:
            _CACHE.clear()
        _CACHE[key] = t
    return t
