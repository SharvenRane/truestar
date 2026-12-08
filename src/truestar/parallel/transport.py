"""Transports for the integer all reduce: the collective library moves bytes, Truestar does the arithmetic.

A ``Transport`` is the one thing a communication library must provide for the exact gradient sum
(docs/DISTRIBUTED.md): moving bytes between ranks without changing them. Every reduction in
``exact_all_reduce`` is integer arithmetic done by Truestar's own code on the receiving rank, or, in
``mode="native"``, an int64 SUM or MAX done by the library, which is exact in any order by the same
argument (integer addition and max are associative and commutative). Both modes give the same bits;
``mode="bytes"`` additionally keeps the result independent of which reduction kernels a library or a
vendor ships, which is what a mixed vendor job needs (item 5b: NCCL and RCCL each only move bytes).

Identity paths. A transport is trusted only after its bit transparency check
(``check_bit_transparency``): every identity path (all gather, all to all, broadcast, point to point)
carries a pattern of every byte value, int64 extremes and float payloads that a float path could
canonicalise (negative zero, subnormals, quiet and signalling nan payloads, infinities), and every
rank compares what it received with what the sender built from the same seed, byte for byte.

Transports here:

* ``LoopbackTransport``: one rank (the single process reference); every collective is the identity.
* ``TorchDistTransport``: a torch.distributed process group (gloo on CPU here; the same calls on NCCL
  or RCCL move device buffers, which is owed a GPU test, OWED_GPU.md).
* ``truestar.parallel.dsim.SimTransport``: ranks as threads of one process with a seeded schedule.

Written from the definitions above; no code from another collective library is used.
"""

from __future__ import annotations

from typing import List, Optional, Sequence

import torch

from .fixedpoint import FixedPointError


class Transport:
    """Byte moving collectives over ranks ``0 .. world - 1``. Buffers are 1 dim uint8 CPU tensors (a
    device transport moves device tensors of the same layout)."""

    rank: int
    world: int
    name: str = "transport"

    def all_gather_bytes(self, buf: torch.Tensor) -> List[torch.Tensor]:
        """Every rank's ``buf`` (equal lengths), in rank order."""
        raise NotImplementedError

    def all_to_all_bytes(self, chunks: Sequence[torch.Tensor]) -> List[torch.Tensor]:
        """``chunks[j]`` goes to rank j; returns what every rank sent here, in rank order. Every rank
        passes ``world`` chunks of one length."""
        raise NotImplementedError

    def broadcast_bytes(self, buf: torch.Tensor, src: int) -> torch.Tensor:
        """The buffer of rank src on every rank."""
        raise NotImplementedError

    def send_bytes(self, buf: torch.Tensor, dst: int) -> None:
        """Send the buffer to rank dst."""
        raise NotImplementedError

    def recv_bytes(self, nbytes: int, src: int) -> torch.Tensor:
        """Receive nbytes from rank src."""
        raise NotImplementedError

    def all_reduce_int64(self, t: torch.Tensor, op: str) -> torch.Tensor:
        """The library's own int64 SUM or MAX (``mode="native"``). Default: built from the byte paths."""
        return reduce_by_bytes(self, t, op)


def as_bytes(t: torch.Tensor) -> torch.Tensor:
    """A flat uint8 view of a contiguous copy of t."""
    return t.detach().contiguous().reshape(-1).view(torch.uint8)


# the integer dtypes the reduce paths carry: int64 (the default grid) and int32 (the narrow grid of
# fixedpoint.shifts(..., bits=30), exact while every partial sum stays below 2**31)
INT_WIRE = (torch.int64, torch.int32)


def reduce_by_bytes(tr: Transport, t: torch.Tensor, op: str) -> torch.Tensor:
    """int64 SUM or MAX where the transport only moves bytes: reduce scatter by an all to all of byte
    chunks, an integer fold of this rank's chunk (in rank order, though any order gives the same
    integers), then an all gather of the folded chunks. Each rank sends and receives about
    2 (world - 1) / world times the tensor, the bytes of a ring all reduce."""
    if t.dtype not in INT_WIRE:
        raise FixedPointError("TS1944", f"the integer all reduce moves int64 or int32, got {t.dtype}")
    if op not in ("sum", "max"):
        raise FixedPointError("TS1944", f"op {op!r}: sum or max")
    flat = t.detach().reshape(-1).contiguous()
    w = tr.world
    if w == 1:
        return flat.clone().view(t.shape)
    n = flat.numel()
    c = -(-n // w) if n else 0
    pad = c * w - n
    if pad:
        flat = torch.cat([flat, flat.new_zeros(pad)])
    pieces = [as_bytes(flat[j * c:(j + 1) * c]) for j in range(w)]
    got = tr.all_to_all_bytes(pieces)
    # a delivery of the wrong length is a transport fault (TS1943); this rank still joins the all gather
    # so its peers are not left waiting in it, then refuses
    es, dt = flat.element_size(), flat.dtype
    short = [j for j, g in enumerate(got) if g.numel() != es * c] if len(got) == w else list(range(w))
    zero = torch.zeros(c, dtype=dt)
    rows = [as_bytes(g).cpu().view(dt) if j not in short else zero
            for j, g in enumerate(got)] if len(got) == w else [zero] * w
    mine = rows[0].clone()
    for r in rows[1:]:
        mine = mine + r if op == "sum" else torch.maximum(mine, r)
    full = tr.all_gather_bytes(as_bytes(mine))
    bad = [j for j, g in enumerate(full) if g.numel() != es * c] if len(full) == w else list(range(w))
    if short or bad:
        raise FixedPointError("TS1943", f"{tr.name}: a byte path delivered the wrong length to rank {tr.rank} "
                                        f"(all to all from ranks {short}, all gather from ranks {bad}; "
                                        f"{es * c} bytes expected)")
    out = torch.cat([as_bytes(g).cpu().view(dt) for g in full]) if c else flat.new_zeros(0)
    return out[:n].to(t.device).view(t.shape)


class LoopbackTransport(Transport):
    """World size one: the single process reference runs the same code with no peer."""

    name = "loopback"

    def __init__(self) -> None:
        self.rank, self.world = 0, 1

    def all_gather_bytes(self, buf):
        """Every rank's buffer, in rank order."""
        return [buf.clone()]

    def all_to_all_bytes(self, chunks):
        """chunks[j] to rank j; what every rank sent here, in rank order."""
        return [chunks[0].clone()]

    def broadcast_bytes(self, buf, src):
        """The buffer of rank src on every rank."""
        return buf.clone()

    def all_reduce_int64(self, t, op):
        """int64 SUM or MAX over the ranks."""
        return t.detach().clone()


class TorchDistTransport(Transport):
    """A torch.distributed process group. On gloo the buffers are CPU tensors; ``device`` moves them to
    a GPU for NCCL or RCCL (owed a GPU run, OWED_GPU.md)."""

    def __init__(self, group=None, device: str = "cpu") -> None:
        import torch.distributed as dist

        self.group = group
        self.rank = dist.get_rank(group)
        self.world = dist.get_world_size(group)
        self.device = torch.device(device)
        self.name = f"torch.distributed:{dist.get_backend(group)}"

    def _dev(self, buf):
        return buf.to(self.device).contiguous()

    def _global(self, r: int) -> int:
        """torch.distributed's send, recv and broadcast name peers by global rank, also in a subgroup."""
        import torch.distributed as dist

        return dist.get_global_rank(self.group, r) if self.group is not None else r

    def all_gather_bytes(self, buf):
        """Every rank's buffer, in rank order."""
        import torch.distributed as dist

        x = self._dev(buf)
        outs = [torch.empty_like(x) for _ in range(self.world)]
        dist.all_gather(outs, x, group=self.group)
        return [o.cpu() for o in outs]

    def all_to_all_bytes(self, chunks):
        """chunks[j] to rank j; what every rank sent here, in rank order."""
        import torch.distributed as dist

        if len(chunks) != self.world:
            raise FixedPointError("TS1944", f"all to all needs {self.world} chunks, got {len(chunks)}")
        n = chunks[0].numel()
        x = self._dev(torch.cat(list(chunks))) if n else torch.zeros(0, dtype=torch.uint8, device=self.device)
        out = torch.empty_like(x)
        if n:
            dist.all_to_all_single(out, x, group=self.group)
        out = out.cpu()
        return [out[j * n:(j + 1) * n] for j in range(self.world)]

    def broadcast_bytes(self, buf, src):
        """The buffer of rank src on every rank."""
        import torch.distributed as dist

        x = self._dev(buf).clone()
        dist.broadcast(x, src=self._global(src), group=self.group)
        return x.cpu()

    def send_bytes(self, buf, dst):
        """Send the buffer to rank dst."""
        import torch.distributed as dist

        dist.send(self._dev(buf), dst=self._global(dst), group=self.group)

    def recv_bytes(self, nbytes, src):
        """Receive nbytes from rank src."""
        import torch.distributed as dist

        x = torch.empty(nbytes, dtype=torch.uint8, device=self.device)
        dist.recv(x, src=self._global(src), group=self.group)
        return x.cpu()

    def all_reduce_int64(self, t, op):
        """int64 SUM or MAX over the ranks."""
        import torch.distributed as dist

        if t.dtype not in INT_WIRE:
            raise FixedPointError("TS1944", f"the integer all reduce moves int64 or int32, got {t.dtype}")
        x = self._dev(t.detach().reshape(-1)).clone()
        dist.all_reduce(x, op=dist.ReduceOp.SUM if op == "sum" else dist.ReduceOp.MAX, group=self.group)
        return x.to(t.device).view(t.shape)   # the caller's device: a device sum never visits the host


def exact_all_reduce(t: torch.Tensor, tr: Transport, op: str = "sum", mode: str = "bytes",
                     buckets: Optional[Sequence[int]] = None) -> torch.Tensor:
    """int64 SUM (or MAX) of ``t`` over the transport's ranks, cut into communication buckets of the
    given entry counts (default: one bucket). The result is the same integers whatever the buckets,
    their order, the mode, the world size or the arrival order of the ranks' messages."""
    if mode not in ("bytes", "native"):
        raise FixedPointError("TS1944", f"mode {mode!r}: bytes or native")
    flat = t.detach().reshape(-1)
    sizes = [flat.numel()] if buckets is None else list(buckets)
    if sum(sizes) != flat.numel() or any(s < 0 for s in sizes):
        raise FixedPointError("TS1944", f"buckets {sizes} do not cover {flat.numel()} entries")
    outs, off = [], 0
    for s in sizes:
        part = flat[off:off + s]
        got = reduce_by_bytes(tr, part, op) if mode == "bytes" else tr.all_reduce_int64(part, op)
        # transports hand back host tensors; the sum lives where the input lives, so buckets of a
        # device tensor (including empty ones, which never leave it) concatenate on one device
        outs.append(got.to(flat.device))
        off += s
    return (torch.cat(outs) if outs else flat.clone()).view(t.shape)


# The bit transparency check (TS1943) and a fault injecting wrapper for its tests.

_I64_MIN, _I64_MAX = -(1 << 63), (1 << 63) - 1
DEFAULT_CHECK_SIZES = (0, 1, 7, 8, 255, 4097, 65537)
PATHS = ("all_gather_bytes", "all_to_all_bytes", "broadcast_bytes", "send_recv_bytes",
         "all_reduce_int64:sum", "all_reduce_int64:max", "reduce_by_bytes:sum")
_VERDICT_FIELDS = 10   # fail, path, src, dst, length, offset, expected byte, got byte, got length, checks


def _bits(dtype: torch.dtype, words: Sequence[int]) -> torch.Tensor:
    """Bit patterns as bytes, written through an integer view of the same width (no float op touches
    them, so a nan payload stays as written)."""
    width = {torch.int64: 64, torch.int32: 32, torch.int16: 16}[dtype]
    signed = [w - (1 << width) if w >= 1 << (width - 1) else w for w in words]
    return torch.tensor(signed, dtype=dtype).view(torch.uint8)


def _special_bytes() -> torch.Tensor:
    """Every byte value, int64 extremes and the float bit patterns a float path could change: signed
    zeros, the smallest and largest subnormals, the smallest normal, the largest finite value,
    infinities, quiet nans with and without payloads and signalling nans, in float64, float32, float16
    and bfloat16. Each section starts on an 8 byte boundary so every view is aligned."""
    parts = [torch.arange(256, dtype=torch.int64).to(torch.uint8),
             _bits(torch.int64, [_I64_MIN & (2**64 - 1), _I64_MAX, 0, 2**64 - 1, 1, (_I64_MIN + 1) & (2**64 - 1)]),
             _bits(torch.int64, [0x0, 0x8000000000000000, 0x1, 0x8000000000000001, 0x000FFFFFFFFFFFFF,
                                 0x0010000000000000, 0x7FEFFFFFFFFFFFFF, 0x7FF0000000000000, 0xFFF0000000000000,
                                 0x7FF8000000000000, 0x7FF8000000000001, 0x7FFC0000DEADBEEF, 0xFFF8000000000000,
                                 0x7FF0000000000001, 0x7FF4000000000000, 0xFFF0000000000001]),
             _bits(torch.int32, [0x0, 0x80000000, 0x1, 0x80000001, 0x007FFFFF, 0x00800000, 0x7F7FFFFF, 0x7F800000,
                                 0xFF800000, 0x7FC00000, 0x7FC00001, 0x7FDEAD01, 0xFFC00000, 0x7F800001, 0x7FA00000,
                                 0xFF800001]),
             _bits(torch.int16, [0x0000, 0x8000, 0x0001, 0x8001, 0x03FF, 0x0400, 0x7BFF, 0x7C00, 0xFC00, 0x7E00,
                                 0x7E01, 0x7FFF, 0xFE00, 0x7C01, 0x7D00, 0xFC01]),
             _bits(torch.int16, [0x0000, 0x8000, 0x0001, 0x8001, 0x007F, 0x0080, 0x7F7F, 0x7F80, 0xFF80, 0x7FC0,
                                 0x7FC1, 0x7FFF, 0xFFC0, 0x7F81, 0x7FA0, 0xFF81])]
    return torch.cat(parts)


_SPECIAL = _special_bytes()


def _mix(*xs: int) -> int:
    """A deterministic 63 bit generator seed from small integers (the same in every process)."""
    import hashlib

    h = hashlib.blake2b(repr(tuple(int(x) for x in xs)).encode(), digest_size=8).digest()
    return int.from_bytes(h, "little") >> 1


def check_payload(seed: int, path: int, src: int, dst: int, n: int) -> torch.Tensor:
    """The bytes rank ``src`` sends to ``dst`` (``-1``: every rank) of length ``n`` on path number
    ``path`` (an index of ``PATHS``): the special patterns, then seeded random bytes. A payload shorter
    than the patterns takes an 8 byte aligned window of them that depends on (seed, path, src, dst), so
    short payloads of different ranks differ too."""
    k = _mix(seed, path, src, dst, n)
    m = _SPECIAL.numel()
    if n <= m:
        o = 8 * (k % (m // 8))
        return torch.cat([_SPECIAL[o:], _SPECIAL[:o]])[:n].clone()
    g = torch.Generator().manual_seed(k)
    tail = torch.randint(0, 256, (n - m,), generator=g, dtype=torch.uint8)
    return torch.cat([_SPECIAL, tail])


def _int_payload(seed: int, op: str, rank: int, world: int, n: int) -> List[int]:
    """int64 summands for the reduce paths as Python ints. MAX: the extremes (the same at a position on
    every rank, so the result keeps them) and seeded values over the whole range. SUM: values of at
    most ``(2**63 - 1) // world`` in magnitude, the bounds among them, so no partial sum in any order
    leaves int64."""
    g = torch.Generator().manual_seed(_mix(seed, 1000 + (op == "max"), rank, world, n))
    lim = _I64_MAX // world
    fixed = [_I64_MIN, _I64_MAX, 0, -1] if op == "max" else [lim, -lim, 0, -1]
    hi = torch.randint(-(1 << 31), 1 << 31, (n,), generator=g, dtype=torch.int64)
    lo = torch.randint(0, 1 << 32, (n,), generator=g, dtype=torch.int64)
    vals = ((hi << 32) | lo).tolist()
    if op == "sum":
        vals = [v % (2 * lim + 1) - lim for v in vals]
    return (fixed + vals[len(fixed):])[:n]


def _first_diff(want: torch.Tensor, got: torch.Tensor):
    """``None`` when equal byte for byte; else (offset, expected byte, got byte, got length), a byte
    of -1 where one side has ended."""
    got = as_bytes(got) if isinstance(got, torch.Tensor) else torch.zeros(0, dtype=torch.uint8)
    want = as_bytes(want)
    if got.device.type != "cpu":
        got = got.cpu()
    if want.numel() == got.numel() and torch.equal(want, got):
        return None
    k = min(want.numel(), got.numel())
    ne = (want[:k] != got[:k]).nonzero().reshape(-1)
    if ne.numel():
        i = int(ne[0])
        return i, int(want[i]), int(got[i]), got.numel()
    if want.numel() != got.numel():
        return (k, int(want[k]) if k < want.numel() else -1, int(got[k]) if k < got.numel() else -1,
                got.numel())
    return None


def _pairs(world: int, pairs: str):
    if pairs not in ("auto", "all", "ring"):
        raise FixedPointError("TS1944", f"pairs {pairs!r}: auto, all or ring")
    if pairs == "all" or (pairs == "auto" and world <= 4):
        return [(s, d) for s in range(world) for d in range(world) if s != d]
    ring = [(s, (s + 1) % world) for s in range(world)] + [((s + 1) % world, s) for s in range(world)]
    return list(dict.fromkeys(p for p in ring if p[0] != p[1]))


def check_bit_transparency(tr: Transport, seed: int = 0, sizes: Sequence[int] = DEFAULT_CHECK_SIZES,
                           pairs: str = "auto", int_sizes: Sequence[int] = (1, 7, 1025)) -> dict:
    """Run every identity path of ``tr`` on payloads built from (seed, rank, path) and compare what
    arrives with what the sender built, byte for byte (TS1943 on any difference).

    Paths: ``all_gather_bytes`` and ``all_to_all_bytes`` at every length in ``sizes``;
    ``broadcast_bytes`` from every source rank (the receivers pass a buffer of other bytes, so an
    unchanged input is not a pass); ``send_bytes`` and ``recv_bytes`` between every ordered pair of
    ranks (``pairs="all"``, the default up to 4 ranks) or both ways round the ring (``"ring"``, the
    default above 4), one pair at a time; ``all_reduce_int64`` SUM and MAX against the exact Python
    integer reference, and ``reduce_by_bytes`` SUM, at the entry counts ``int_sizes``. Every rank
    rebuilds every peer's payload from the seed, so no payload travels for the comparison.

    The verdict travels on two paths: an all gather of each rank's first failure (each field next to
    its bitwise complement, so a changed record shows as malformed), then a MAX all reduce of a failure
    flag. A failure seen by any rank on either path raises TS1943 on every rank, with the message of
    the earliest failing path (then the lowest rank) naming path, source, destination, length and
    first differing byte offset.
    Returns ``{"transport", "world", "paths", "checks", "bytes_moved", "sizes", "pairs"}``, the same
    dict on every rank (``bytes_moved``: payload bytes delivered to all ranks together)."""
    w, me = tr.world, tr.rank
    sizes = [int(n) for n in sizes]
    if any(n < 0 for n in sizes) or any(int(n) < 1 for n in int_sizes):
        raise FixedPointError("TS1944", f"check sizes {sizes} (bytes, 0 or more), int sizes {list(int_sizes)} "
                                        "(entries, 1 or more)")
    fail = None
    checks = 0
    moved = 0

    def note(path, src, dst, n, diff):
        nonlocal fail, checks
        checks += 1
        if diff is not None and fail is None:
            fail = (PATHS.index(path), src, dst, n) + tuple(diff)

    # all gather: rank s contributes payload(path, s, -1)
    p = PATHS.index("all_gather_bytes")
    for n in sizes:
        got = tr.all_gather_bytes(check_payload(seed, p, me, -1, n))
        moved += w * w * n
        for s in range(w):
            note("all_gather_bytes", s, me, n, _first_diff(check_payload(seed, p, s, -1, n),
                                                           got[s] if s < len(got) else None))
    # all to all: chunk j of rank s is payload(path, s, j)
    p = PATHS.index("all_to_all_bytes")
    for n in sizes:
        got = tr.all_to_all_bytes([check_payload(seed, p, me, j, n) for j in range(w)])
        moved += w * w * n
        for s in range(w):
            note("all_to_all_bytes", s, me, n, _first_diff(check_payload(seed, p, s, me, n),
                                                           got[s] if s < len(got) else None))
    # broadcast from every source
    p = PATHS.index("broadcast_bytes")
    for src in range(w):
        for n in sizes:
            want = check_payload(seed, p, src, -1, n)
            buf = want if me == src else torch.bitwise_not(check_payload(seed, p, me, -2, n))
            got = tr.broadcast_bytes(buf, src)
            moved += w * n
            note("broadcast_bytes", src, me, n, _first_diff(want, got))
    # point to point, one ordered pair at a time in the same order on every rank
    p = PATHS.index("send_recv_bytes")
    plist = _pairs(w, pairs) if w > 1 else []
    for s, d in plist:
        for n in sizes:
            if me == s:
                tr.send_bytes(check_payload(seed, p, s, d, n), d)
            elif me == d:
                note("send_recv_bytes", s, d, n, _first_diff(check_payload(seed, p, s, d, n), tr.recv_bytes(n, s)))
            moved += n
    # the integer reduce paths against the exact reference
    for path, op, fn in (("all_reduce_int64:sum", "sum", tr.all_reduce_int64),
                         ("all_reduce_int64:max", "max", tr.all_reduce_int64),
                         ("reduce_by_bytes:sum", "sum", lambda t, o: reduce_by_bytes(tr, t, o))):
        for n in int_sizes:
            rows = [_int_payload(seed, op, r, w, n) for r in range(w)]
            ref = [sum(c) if op == "sum" else max(c) for c in zip(*rows)]
            try:
                got = fn(torch.tensor(rows[me], dtype=torch.int64), op)
                diff = _first_diff(torch.tensor(ref, dtype=torch.int64), got)
            except FixedPointError as e:  # a wrong length delivery inside reduce_by_bytes
                if e.code != "TS1943":
                    raise
                diff = (0, -1, -1, -1)
            moved += w * 8 * n
            note(path, -1, me, 8 * n, diff)

    # the verdict, on two paths
    rec = list(fail) if fail is not None else [-1] * (_VERDICT_FIELDS - 2)
    rec = [1 if fail is not None else 0] + rec + [checks]
    t = torch.tensor(rec, dtype=torch.int64)
    recs = tr.all_gather_bytes(as_bytes(torch.cat([t, torch.bitwise_not(t)])))
    parsed, malformed = [], []
    for r in range(w):
        b = recs[r] if r < len(recs) else None
        ok = isinstance(b, torch.Tensor) and b.numel() == 16 * _VERDICT_FIELDS
        if ok:
            v = as_bytes(b).cpu().clone().view(torch.int64)
            ok = bool(torch.equal(v[:_VERDICT_FIELDS], torch.bitwise_not(v[_VERDICT_FIELDS:])))
        if ok:
            parsed.append(v[:_VERDICT_FIELDS].tolist())
        else:
            parsed.append(None)
            malformed.append(r)
    seen = 1 if (fail is not None or malformed or any(x is not None and x[0] for x in parsed)) else 0
    flags = tr.all_reduce_int64(torch.tensor([seen, 1 - seen], dtype=torch.int64), "max")
    fv = as_bytes(flags).cpu().clone()
    flag_ok = fv.numel() == 16 and fv.view(torch.int64).tolist() in ([0, 1], [1, 1])
    anyone = (not flag_ok) or fv.view(torch.int64).tolist() == [1, 1] or seen
    if anyone:
        failed = [x for x in parsed if x is not None and x[0]]
        first = min(failed, key=lambda x: x[1]) if failed else None   # the earliest path, then the lowest rank
        if first is None and fail is not None:
            first = [1] + list(fail) + [checks]
        if first is not None:
            _, pid, src, dst, n, off, eb, gb, gl, _ = first
            what = f"length {gl} bytes arrived" if gl != n else f"expected byte 0x{eb:02x}, got 0x{gb:02x}"
            msg = (f"{tr.name}: path {PATHS[pid]}, src {'every rank' if src < 0 else src}, dst {dst}, "
                   f"length {n}: first differing byte at offset {off} ({what}; seed {seed})")
        elif malformed:
            msg = (f"{tr.name}: path all_gather_bytes (the verdict records of ranks {malformed} arrived changed "
                   f"at rank {me}; seed {seed})")
        else:
            msg = (f"{tr.name}: path all_reduce_int64:max (the failure flag arrived changed at rank {me}; "
                   f"seed {seed})")
        raise FixedPointError("TS1943", f"transport not bit transparent, {msg}; it cannot carry the integer all "
                                        "reduce")
    return {"transport": tr.name, "world": w, "paths": list(PATHS) if w > 1 else
            [x for x in PATHS if x != "send_recv_bytes"], "checks": sum(x[-1] for x in parsed),
            "bytes_moved": moved, "sizes": sizes, "pairs": len(plist)}


FAULTS = ("flip_bit", "nan_canon_f32", "drop_neg_zero_f32", "truncate")
_FAULT_PATHS = ("all_gather_bytes", "all_to_all_bytes", "broadcast_bytes", "recv_bytes", "all_reduce_int64")


class FaultyTransport(Transport):
    """A transport for tests that changes what one path delivers, so the bit transparency check can be
    shown to catch each fault. ``path`` is one of ``all_gather_bytes``, ``all_to_all_bytes``,
    ``broadcast_bytes``, ``recv_bytes`` or ``all_reduce_int64``; ``fault`` is one of:

    * ``flip_bit``: flip bit ``bit`` of the byte at ``offset`` (taken modulo the length);
    * ``nan_canon_f32``: every float32 nan (in the aligned float32 view) becomes 0x7fc00000;
    * ``drop_neg_zero_f32``: every float32 negative zero becomes positive zero;
    * ``truncate``: drop the last byte (the last entry on ``all_reduce_int64``).

    ``on_rank`` limits the fault to what one rank receives (``None``: every rank); ``entry`` limits a
    list result (all gather, all to all) to the buffer from that rank (``None``: every buffer)."""

    def __init__(self, inner: Transport, path: str, fault: str, *, on_rank: Optional[int] = None,
                 entry: Optional[int] = None, offset: int = 300, bit: int = 0) -> None:
        if path not in _FAULT_PATHS:
            raise FixedPointError("TS1944", f"fault path {path!r}: one of {', '.join(_FAULT_PATHS)}")
        if fault not in FAULTS:
            raise FixedPointError("TS1944", f"fault {fault!r}: one of {', '.join(FAULTS)}")
        self.inner, self.path, self.fault = inner, path, fault
        self.on_rank, self.entry, self.offset, self.bit = on_rank, entry, int(offset), int(bit)
        self.rank, self.world = inner.rank, inner.world
        self.name = f"faulty({inner.name}, {path}, {fault})"

    def _hit(self, path: str) -> bool:
        return path == self.path and (self.on_rank is None or self.on_rank == self.rank)

    def _corrupt(self, buf: torch.Tensor) -> torch.Tensor:
        b = as_bytes(buf).cpu().clone()
        n = b.numel()
        if n == 0:
            return b
        if self.fault == "flip_bit":
            i = self.offset % n
            b[i] = b[i] ^ (1 << (self.bit % 8))
            return b
        if self.fault == "truncate":
            return b[:n - 1].clone()
        m = n - n % 4
        v = b[:m].view(torch.int32)
        if self.fault == "nan_canon_f32":
            nan = ((v & 0x7F800000) == 0x7F800000) & ((v & 0x007FFFFF) != 0)
            v[nan] = 0x7FC00000
        else:
            v[v == torch.iinfo(torch.int32).min] = 0
        return b

    def _list(self, path, outs):
        if not self._hit(path):
            return outs
        return [self._corrupt(o) if self.entry is None or self.entry == j else o for j, o in enumerate(outs)]

    def all_gather_bytes(self, buf):
        """Every rank's buffer, in rank order."""
        return self._list("all_gather_bytes", self.inner.all_gather_bytes(buf))

    def all_to_all_bytes(self, chunks):
        """chunks[j] to rank j; what every rank sent here, in rank order."""
        return self._list("all_to_all_bytes", self.inner.all_to_all_bytes(chunks))

    def broadcast_bytes(self, buf, src):
        """The buffer of rank src on every rank."""
        out = self.inner.broadcast_bytes(buf, src)
        return self._corrupt(out) if self._hit("broadcast_bytes") and self.entry in (None, src) else out

    def send_bytes(self, buf, dst):
        """Send the buffer to rank dst."""
        self.inner.send_bytes(buf, dst)

    def recv_bytes(self, nbytes, src):
        """Receive nbytes from rank src."""
        out = self.inner.recv_bytes(nbytes, src)
        return self._corrupt(out) if self._hit("recv_bytes") and self.entry in (None, src) else out

    def all_reduce_int64(self, t, op):
        """int64 SUM or MAX over the ranks."""
        out = self.inner.all_reduce_int64(t, op)
        if not self._hit("all_reduce_int64"):
            return out
        flat = out.reshape(-1)
        if self.fault == "truncate":
            return flat[:-1].clone()
        return self._corrupt(flat).view(torch.int64)
