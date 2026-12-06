"""Fixed size decode buckets for `truestar serve` (opt in, docs/SERVE.md, Decode buckets).

Without buckets the engine pads every step's rows up to the next power of two, so a server that runs
up to ``max_rows`` rows meets about log2(max_rows) + 1 row counts, each a new shape for the compiled
step (a first call check, and on CUDA one recorded graph). With buckets the owner declares the row
counts: ``DecodeBuckets((1, 8, 32))`` pads the live rows of every step up to the smallest declared size
that holds them, so the step program only ever sees those sizes and on CUDA each is recorded once as a
graph and replayed (compiler/graphs.py records one graph per input shape after the verified first
call at that shape).

What the bits rest on. The step program computes every row from that row's own inputs (its token,
position, slot and block table row) and from the KV pool slots its table names; no operation of the
step reduces across rows (serve/model.py, serve/paged.py). So a live row's logits are the same bits
whatever bucket it lands in, wherever in the bucket it sits and whatever the pad rows hold, provided
the pad rows can neither write nor be read by a live row:

* a pad row writes its K and V into the scratch slots past the pool's blocks (``pad_base`` onward),
  which no sequence's table names, so no live row reads them;
* a pad row's table names only scratch blocks, so a pad row reads no live slot either, and its
  content is a function of the pad policy alone (``pad="zeros"``: token 0 at position 0);
* after the step the engine selects the live rows by their bucket positions before any argmax, log
  softmax or top k, so nothing downstream reduces over a pad row.

``pad="random"`` and ``pad="nan"`` exist to prove that: they give the pad rows random tokens and
positions over random scratch blocks, and fill the scratch slots with random values or NaN before
every step; ``layout`` places the live rows at the front, at the back or spread at random positions
of the bucket. tests/test_serve_buckets.py checks that every live row's logits, tokens and logprobs
keep their bits across bucket sizes, pad contents and layouts, and equal the unbucketed engine's.

Codes: TS1439 (a bucket declaration the engine refuses).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence, Tuple, Union

import numpy as np

from ..codes import CodedError

PAD_KINDS = ("zeros", "random", "nan")
LAYOUTS = ("front", "back", "spread")


class BucketError(CodedError, ValueError):
    """A decode bucket declaration the engine refuses (TS1439).

    Args:
        message: what is refused and why.
    """

    code = "TS1439"


@dataclass(frozen=True)
class DecodeBuckets:
    """Declared row counts of the serving step, with the pad rows' content and the live rows' layout.

    Args:
        sizes: the declared row counts, positive ints (any order, stored sorted). The engine requires
            the largest to equal its ``max_rows``.
        pad: "zeros" (default: token 0 at position 0 over the first scratch block), "random" or "nan"
            (random pad tokens, positions and scratch blocks, scratch slots filled with random values or
            NaN before every step; for proofs, see the module docstring).
        layout: "front" (default: live rows first), "back" (live rows last) or "spread" (live rows at
            random bucket positions in a random order).
        seed: the seed of the pad and layout draws (default 0).
    Raises:
        TS1439: no size, a size that is not a positive int, a repeated size, or an unknown pad or layout.
    Example:
        from truestar.serve.buckets import DecodeBuckets

        b = DecodeBuckets((32, 1, 8))
        assert b.sizes == (1, 8, 32) and b.size_for(1) == 1 and b.size_for(5) == 8
        assert DecodeBuckets.parse("1,8,32") == b
    """

    sizes: Tuple[int, ...]
    pad: str = "zeros"
    layout: str = "front"
    seed: int = 0

    def __post_init__(self):
        raw = tuple(self.sizes)
        if not raw:
            raise BucketError("[TS1439] decode buckets: declare at least one size")
        for s in raw:
            if isinstance(s, bool) or not isinstance(s, (int, np.integer)) or int(s) < 1:
                raise BucketError(f"[TS1439] decode buckets: every size must be a positive int, got {s!r}")
        if len(set(int(s) for s in raw)) != len(raw):
            raise BucketError(f"[TS1439] decode buckets: a size is declared twice in {list(raw)}")
        if self.pad not in PAD_KINDS:
            raise BucketError(f"[TS1439] decode buckets: pad must be one of {', '.join(PAD_KINDS)}, not {self.pad!r}")
        if self.layout not in LAYOUTS:
            raise BucketError(f"[TS1439] decode buckets: layout must be one of {', '.join(LAYOUTS)}, "
                              f"not {self.layout!r}")
        object.__setattr__(self, "sizes", tuple(sorted(int(s) for s in raw)))

    @classmethod
    def parse(cls, text: str, **kw) -> "DecodeBuckets":
        """Sizes from a comma separated list such as ``"1,8,32"``.

        Args:
            text: the sizes separated by commas.
            kw: the other fields (``pad``, ``layout``, ``seed``).
        Returns:
            The DecodeBuckets.
        Raises:
            TS1439: a part is not an integer, or the sizes are refused (see the class).
        """
        parts = [p.strip() for p in str(text).split(",") if p.strip()]
        try:
            sizes = tuple(int(p) for p in parts)
        except ValueError:
            raise BucketError(f"[TS1439] decode buckets: {text!r} is not a comma separated list of ints") from None
        return cls(sizes, **kw)

    @property
    def largest(self) -> int:
        """The largest declared size: the engine's rows per step."""
        return self.sizes[-1]

    def size_for(self, n: int) -> int:
        """The smallest declared size that holds ``n`` live rows.

        Args:
            n: the live rows of a step, at least 1.
        Returns:
            The bucket size.
        Raises:
            TS1439: ``n`` is above the largest size (the engine's ``max_rows`` check prevents it).
        """
        for s in self.sizes:
            if s >= n:
                return s
        raise BucketError(f"[TS1439] decode buckets: {n} rows do not fit the largest bucket {self.largest}")

    def lay_out(self, rng: np.random.Generator, real: int, nb: int, ids, pos, slots, tables, pad_base: int,
                n_blocks: int, block: int, scratch_blocks: int, vocab: int):
        """Place the live rows in a bucket and fill the pad rows. Pad rows write the scratch slots
        ``pad_base + 0 .. nb - real - 1`` and read scratch blocks only.

        Args:
            rng: the generator of the random pad content and of the spread layout.
            real: the live rows, the first ``real`` entries of the arrays.
            nb: the bucket size.
            ids, pos, slots: int64 arrays of at least ``real`` entries (token, position, pool slot).
            tables: int64 block tables [at least ``real``, width].
            pad_base: the first scratch slot.
            n_blocks: the KV blocks of the pool; scratch block indices start there.
            block: the tokens per block.
            scratch_blocks: the scratch blocks past the pool's blocks.
            vocab: the vocabulary size (random pad tokens are below it).
        Returns:
            ``(ids, pos, slots, tables, at)`` of ``nb`` rows, ``at[i]`` the bucket position of live row ``i``.
        """
        npad = nb - real
        width = tables.shape[1]
        if self.layout == "front":
            at = np.arange(real, dtype=np.int64)
        elif self.layout == "back":
            at = np.arange(npad, nb, dtype=np.int64)
        else:
            at = rng.permutation(nb)[:real].astype(np.int64)
        free = np.ones(nb, dtype=bool)
        free[at] = False
        padpos = np.flatnonzero(free)
        o_ids = np.empty(nb, dtype=np.int64)
        o_pos = np.empty(nb, dtype=np.int64)
        o_slots = np.empty(nb, dtype=np.int64)
        o_tab = np.empty((nb, width), dtype=np.int64)
        o_ids[at], o_pos[at], o_slots[at], o_tab[at] = ids[:real], pos[:real], slots[:real], tables[:real]
        o_slots[padpos] = pad_base + np.arange(npad, dtype=np.int64)
        if self.pad == "zeros":
            o_ids[padpos] = 0
            o_pos[padpos] = 0
            o_tab[padpos] = n_blocks                     # the first scratch block
        else:
            o_ids[padpos] = rng.integers(0, vocab, npad)
            o_pos[padpos] = rng.integers(0, width * block, npad)
            o_tab[padpos] = n_blocks + rng.integers(0, scratch_blocks, (npad, width))
        return o_ids, o_pos, o_slots, o_tab, at

    def fill_scratch(self, rng: np.random.Generator, kp, vp, pad_base: int) -> None:
        """Before a step, ``pad="random"`` writes random values and ``pad="nan"`` NaN into every scratch
        slot of both pools; ``pad="zeros"`` leaves them as the pad rows last wrote them.

        Args:
            rng: the generator of the random values.
            kp, vp: the K and V pools [slots, layers, kv heads, head dim], written in place.
            pad_base: the first scratch slot.
        """
        if self.pad == "zeros":
            return
        import torch

        for p in (kp, vp):
            tail = p[pad_base:]
            if self.pad == "nan":
                tail.fill_(float("nan"))
            else:
                vals = rng.standard_normal(tuple(tail.shape)) * 1e3
                tail.copy_(torch.from_numpy(vals).to(dtype=tail.dtype, device=tail.device))


def as_buckets(spec: Union[None, str, Sequence[int], Iterable[int], DecodeBuckets]):
    """None, a DecodeBuckets, a comma separated string or a sequence of sizes, as a DecodeBuckets (or None)."""
    if spec is None or isinstance(spec, DecodeBuckets):
        return spec
    if isinstance(spec, str):
        return DecodeBuckets.parse(spec)
    return DecodeBuckets(tuple(spec))
