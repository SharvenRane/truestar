"""Bytes only order free all reduce: the collective library moves bytes, Truestar's code does every
operation on them, so the result bits cannot depend on the transport or on its vendor.

Docs: docs/PARALLEL.md, section "Mixed vendor all reduce: the transport only moves bytes". Author:
Sharven Rane, 2026-12-06.

Why. gridsum.py asks the collective library for a MAX of uint8 anchors and a SUM of int64 integers.
Both are exact, so any correct library gives the same bits; but "correct" is then a claim about the
library's arithmetic on every rank. Ranks of two vendors (an NVIDIA GPU next to an AMD GPU, joined by a
host transport or a library that bridges NCCL and RCCL) run two libraries whose reductions nobody has
compared. Here the library does no arithmetic at all: every rank all gathers (or broadcasts) its
anchors and its int64 partials as raw uint8 bytes, and each rank takes the maximum of the anchors, adds
the integers and rounds back with its own torch code. The only thing left to trust is that bytes
arrive unchanged, and that is tested before any run (the transparency test below), not assumed.

What it computes. Exactly gridsum's result, bit for bit: per element the order free sum of every
contribution of every rank (gridsum.py, ordersum.order_free_sum). The int64 partials are added after
the transport, on each rank; integer addition is exact, so the rank order fold used here gives the
same integer as any SUM tree. The count of contributions is added in Python integers first and the
TS1088 headroom refusal of gridsum applies unchanged (before any int64 addition).

Collectives per call (each an all gather of uint8 rows, or one broadcast per rank):

1. anchors: n bytes of exponent anchors and one byte "this rank holds a NaN or infinity", padded to
   a multiple of 8 bytes;
2. integers: the n int64 partials and the int64 count as 8 (n + 1) bytes, then, only when some rank
   holds a NaN or infinity, 3 n flag bytes, padded to a multiple of 8;
3. agreement: 8 bytes per rank. Each rank checks that its own row came back unchanged in rounds 1 and
   2 (an echo, cheap; it cannot see a change in another rank's row) and every rank refuses with
   TS1084 when any rank's verdict is not the exact pass pattern, so all ranks stop together.

No message is longer than the longest message the transparency test sent through that path in this
process: a longer payload is sent in pieces of that size.

The transparency test (`verify_transport`). Sends known byte patterns through every identity path the
run uses and checks every byte: all 256 byte values, int64 extremes, float32, float64, float16 and
bfloat16 NaN payloads (signalling and quiet, both signs), infinities, signed zeros and subnormals as
bit patterns, odd lengths from 1 to more than 4 MiB, and slices that start at byte offsets 1 to 7 of
a larger buffer. Every pattern is computed from integer arithmetic on the device itself (exact on any
device), differs per rank, and each rank computes every other rank's patterns to check what it
receives. Paths: ``view`` (the uint8, int16, int32, int64 and float views and copies the run makes),
``d2h`` (device to host copy), ``h2d`` (host to device), ``all_gather`` and ``broadcast`` (the
transport). Every rank then all gathers a 32 byte verdict; the record passes only when every path on
every rank passed and every verdict arrived as the exact pass pattern.

The record is kept in this process only, per communicator object, group and device, and is checked
to come from this process id: a record is never read from a file and never reused by another process
(a forked child gets the parent's memory, so the process id is checked). A run without a passing
record is refused with TS1087; a failed record makes every run refuse with TS1084. Nothing falls back
to gridsum's library reductions or to a float sum.

Written from the definitions above; no code from any library is used.
"""

from __future__ import annotations

import dataclasses
import os
import uuid
import weakref
from typing import Dict, Generator, List, Optional, Sequence, Tuple

import torch

from ..kernel import ordersum as _os
from . import gridsum as _gs

CODE_TRANSPORT = "TS1084"
CODE_UNVERIFIED = "TS1087"
MOVERS = ("all_gather", "broadcast")
PATHS = ("view", "d2h", "h2d") + MOVERS
DEFAULT_LONGEST = (1 << 22) + 5          # the longest probe message: 4 MiB and 5 bytes
_PASS = bytes((0xA5 ^ (7 * i)) & 0xFF for i in range(32))
_AGREE_PASS = bytes([0x5A, 0xC3, 0x0F, 0xF0, 0x96, 0x69, 0x3C, 0xA5])
_PROCESS_TOKEN = uuid.uuid4().hex        # new in every process that imports this module


class BytesReduceError(ValueError):
    """Base of the bytes only all reduce refusals (TS1084, TS1087)."""

    code = CODE_TRANSPORT


class TransportNotTransparent(BytesReduceError):
    """TS1084: a byte did not arrive unchanged on an identity path (in the transparency test, or in a
    run's own echo check), or another rank reported so; every rank of the group refuses."""

    code = CODE_TRANSPORT


class TransportUnverified(BytesReduceError):
    """TS1087: a bytes only all reduce was asked for without a passing transparency record of this
    process for this communicator, group, device and path."""

    code = CODE_UNVERIFIED


# ----------------------------------------------------------------------------- identity paths
# Module level functions on purpose: the run and the test use the same ones (tests may replace them).


def to_host(t: torch.Tensor) -> torch.Tensor:
    """Device to host copy (``d2h``)."""
    return t.to("cpu")


def to_device(t: torch.Tensor, device) -> torch.Tensor:
    """Host to device copy (``h2d``)."""
    return t.to(device)


def pack(parts: Sequence[torch.Tensor]) -> torch.Tensor:
    """The raw bytes of `parts` (any dtypes, in order) as one flat uint8 tensor, zero padded to a
    multiple of 8 bytes so the next row of an all gather starts 8 byte aligned."""
    flat = [p.detach().contiguous().reshape(-1).view(torch.uint8) for p in parts]
    size = sum(f.numel() for f in flat)
    pad = -size % 8
    if pad:
        dev = flat[0].device if flat else "cpu"
        flat.append(torch.zeros(pad, dtype=torch.uint8, device=dev))
    return torch.cat(flat) if flat else torch.zeros(0, dtype=torch.uint8)


def unpack(rows: torch.Tensor, start: int, stop: int, dtype: torch.dtype) -> torch.Tensor:
    """Columns ``start:stop`` of uint8 rows (W, m) as `dtype` (W, (stop - start) / itemsize): a
    contiguous copy and a view, no conversion."""
    return rows[:, start:stop].contiguous().view(dtype)


# ----------------------------------------------------------------------------- the reduction


Request = Tuple[str, torch.Tensor, str]


def program(x: torch.Tensor, purpose: str = "bytes only all reduce") -> Generator[Request, torch.Tensor,
                                                                                  torch.Tensor]:
    """The rank's side of one bytes only order free all reduce of `x` ((n,) or (k, n) float32). Yields
    ``("gather", payload, what)`` with a flat uint8 payload and expects the (W, m) uint8 rows of every
    rank back, in group order; returns the (n,) float32 sum, gridsum's bits."""
    x = _gs._stack(x).detach().contiguous()
    k, n = x.shape
    dev = x.device
    if k:
        e = (x.view(torch.int32) >> 23) & 0xFF
        nonfinite = e == 0xFF
        emax = torch.where(nonfinite, 1, torch.clamp(e, min=1)).amax(dim=0).to(torch.uint8)
        special = bool(nonfinite.any())
    else:
        emax = torch.ones(n, dtype=torch.uint8, device=dev)
        special = False
    rows = yield ("gather", pack([emax, torch.tensor([int(special)], dtype=torch.uint8, device=dev)]),
                  f"{purpose}: anchors as bytes ({n} entries)")
    anchors = rows[:, :n + 1].amax(dim=0)              # Truestar's maximum, not the library's
    emax = anchors[:n].to(torch.int32)
    any_special = bool(anchors[n])
    local = _gs.encode(x, emax).sum(dim=0) if k else torch.zeros(n, dtype=torch.int64, device=dev)
    parts = [local, torch.tensor([k], dtype=torch.int64, device=dev)]
    if any_special:
        if k:
            flags = torch.stack([torch.isnan(x).any(0), (x == float("inf")).any(0),
                                 (x == float("-inf")).any(0)]).to(torch.uint8).reshape(-1)
        else:
            flags = torch.zeros(3 * n, dtype=torch.uint8, device=dev)
        parts.append(flags)
    rows = yield ("gather", pack(parts), f"{purpose}: int64 grid integers as bytes ({n} entries)")
    ints = unpack(rows, 0, 8 * (n + 1), torch.int64)   # (W, n + 1)
    count = sum(int(c) for c in to_host(ints[:, n]).tolist())   # Python integers: cannot wrap
    if not _gs.headroom_ok(count):
        raise _gs.OrderFreeReduceError(
            f"[{_gs.CODE}] {purpose}: {count} contributions in one order free sum; at most {_gs.SUMMAND_LIMIT} "
            f"(2**24 - 1) fit, since each grid integer is up to {_gs.GRID_TOP} and the int64 total must stay "
            "below 2**63. Nothing was added; sum fewer contributions at once, for example by adding micro "
            "batches before the sync")
    tot = ints[0, :n].clone()
    for j in range(1, ints.shape[0]):                  # rank order; exact, so any order gives this integer
        tot += ints[j, :n]
    if any_special:
        fl = rows[:, 8 * (n + 1):8 * (n + 1) + 3 * n].amax(dim=0).reshape(3, n).to(torch.int64)
        return _os.finish(tot, emax, fl[0], fl[1], fl[2])
    return _gs.round_back(tot, emax)


def _move(comm, payload: torch.Tensor, group: Tuple[int, ...], mover: str, longest: int, what: str) -> torch.Tensor:
    """Every rank's payload as uint8 rows (W, m) through `mover`, in pieces of at most `longest` bytes."""
    m = payload.numel()
    step = max(1, longest)
    pieces = []
    for a in range(0, max(m, 1), step):
        piece = payload[a:a + step]
        if mover == "all_gather":
            pieces.append(comm.all_gather(piece.unsqueeze(0), group, 0, what))
        else:
            me = comm.rank
            got = []
            for src in group:
                buf = piece if src == me else torch.empty_like(piece)
                got.append(comm.broadcast(buf, src, group, what))
            pieces.append(torch.stack(got))
    return pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=1)


def bytes_only_all_reduce(comm, x: torch.Tensor, group: Sequence[int], purpose: str = "bytes only all reduce",
                          mover: str = "all_gather") -> torch.Tensor:
    """Order free float32 sum over `group` of this rank's contributions `x` ((n,) or (k, n)) where
    `comm` only moves bytes (`mover`: "all_gather" or "broadcast"). Needs a passing `verify_transport`
    record of this process for `comm`, `group`, `x.device` and `mover` (else TS1087; TS1084 when the
    record failed). Returns gridsum.order_free_all_reduce's bits."""
    group = tuple(group)
    rec = require_record(comm, group, x.device, mover)
    me = group.index(comm.rank)
    gen = program(x, purpose)
    echo_ok = True
    try:
        req = next(gen)
        while True:
            _, payload, what = req
            rows = _move(comm, payload, group, mover, rec.longest, what)
            if tuple(rows.shape) != (len(group), payload.numel()) or rows.dtype != torch.uint8:
                echo_ok = False      # keep in step with the other ranks; this result is refused below
                rows = torch.zeros(len(group), payload.numel(), dtype=torch.uint8, device=payload.device)
            elif not torch.equal(rows[me], payload):
                echo_ok = False
            req = gen.send(rows)
    except StopIteration as stop:
        result = stop.value
    except _gs.OrderFreeReduceError:
        result = None
        if echo_ok:
            raise                    # the count is the same on every rank: every rank refuses here
    verdict = torch.tensor(list(_AGREE_PASS if echo_ok else bytes(8)), dtype=torch.uint8, device=x.device)
    got = _move(comm, verdict, group, mover, rec.longest, f"{purpose}: echo agreement")
    bad = [group[j] for j in range(len(group)) if bytes(to_host(got[j]).tolist()) != _AGREE_PASS]
    if bad:
        raise TransportNotTransparent(
            f"[{CODE_TRANSPORT}] {purpose}: ranks {bad} did not get their own bytes back unchanged through "
            f"{mover} (or their verdict did not arrive intact); every rank refuses this result. The transport "
            "changed bytes after its transparency test passed; rerun verify_transport and do not use this "
            "transport for a bytes only all reduce until it passes")
    return result


# ----------------------------------------------------------------------------- byte patterns


_INT64_EXTREMES = [-(1 << 63), (1 << 63) - 1, -1, 0, 1, -2, 2, 1 << 62, -(1 << 62), 0x0123456789ABCDEF,
                   -0x0123456789ABCDF0, 0x7F80000000000000, 0x00000000FFFFFFFF, -0x100000000,
                   0x5555555555555555, -0x5555555555555556]
_F32_BITS = [0x7F800001, 0x7FBFFFFF, 0x7FC00000, 0x7FC12345, 0x7FFFFFFF, -0x003FFFFF, -0x007FFFFF,
             -0x00000001, 0x7F800000, -0x00800000, -0x80000000, 0x00000000, 0x00000001, 0x007FFFFF,
             0x00800000, 0x7F7FFFFF]           # as int32: sNaN, qNaN with payloads, -NaN, +-inf, -0.0, subnormals
_F64_BITS = [0x7FF0000000000001, 0x7FF7FFFFFFFFFFFF, 0x7FF8000000000000, 0x7FF8DEADBEEF0001,
             -0x0007FFFFFFFFFFFF, -0x000FFFFFFFFFFFFF, 0x7FF0000000000000, -0x0010000000000000,
             -(1 << 63), 1, 0x000FFFFFFFFFFFFF, 0x7FEFFFFFFFFFFFFF]
_F16_BITS = [0x7C01, 0x7DFF, 0x7E00, 0x7E01, -0x01FF, -0x03FF, 0x7C00, -0x0400, -0x8000, 0x0001, 0x03FF,
             0x7F81, 0x7FC1, -0x007F, 0x7F80, 0x0000]   # as int16: float16 then bfloat16 patterns
_ODD = (1, 3, 7, 13, 255, 257, 4099, 65537)
_OFFSETS = (1, 2, 3, 4, 5, 6, 7)


def _bits(values: Sequence[int], dtype: torch.dtype, device) -> torch.Tensor:
    """`values` as `dtype` on `device`, each written by a fill kernel (no host buffer is copied)."""
    return torch.stack([torch.full((), int(v), dtype=dtype, device=device) for v in values])


def _hash_bytes(length: int, key: int, device) -> torch.Tensor:
    """`length` pseudo random bytes from exact int64 arithmetic (no product above 2**56), the same on
    every device: ``(i * A + B) xor ((i * A + B) >> 11)``, low byte."""
    a = 1 + (key * 2654435761) % 2147483629
    b = (key * 40503 + 977) % 2147483647
    i = torch.arange(length, dtype=torch.int64, device=device)
    h = i * a + b
    return ((h ^ (h >> 11)) & 0xFF).to(torch.uint8)


def cases(seed: int, rank: int, device, longest: int = DEFAULT_LONGEST) -> List[Tuple[str, torch.Tensor]]:
    """The byte patterns rank `rank` sends: (name, flat uint8 tensor on `device`). Every pattern is a
    function of (seed, rank) only and is computed on `device`; the slice cases start at an odd or
    otherwise misaligned byte offset of a larger buffer."""
    dev = torch.device(device)
    roll = (31 * rank + 7 * seed) % 256
    out = [("all 256 byte values", ((torch.arange(256, dtype=torch.int64, device=dev) + roll) % 256).to(torch.uint8))]
    for name, vals, dt in (("int64 extremes", _INT64_EXTREMES, torch.int64),
                           ("float32 NaN, infinity, zero and subnormal bit patterns", _F32_BITS, torch.int32),
                           ("float64 NaN, infinity, zero and subnormal bit patterns", _F64_BITS, torch.int64),
                           ("float16 and bfloat16 NaN and infinity bit patterns", _F16_BITS, torch.int16)):
        t = _bits(vals, dt, dev)
        out.append((name, torch.roll(t, rank % len(vals)).view(torch.uint8)))
    for j, length in enumerate(_ODD):
        out.append((f"odd length {length}", _hash_bytes(length, 1000 * seed + 17 * rank + j, dev)))
    for off in _OFFSETS:
        base = _hash_bytes(4096 + 8, 7000 + 1000 * seed + 17 * rank + off, dev)
        out.append((f"offset {off}, length {4093 - off}", base[off:off + 4093 - off]))
    if longest > 4099:
        out.append((f"longest, {longest} bytes", _hash_bytes(longest, 9000 + 1000 * seed + 17 * rank, dev)))
    return out


# ----------------------------------------------------------------------------- the record


@dataclasses.dataclass
class PathResult:
    """What one identity path did with the patterns: ``ok`` only when every byte of every case arrived
    unchanged. ``failure`` names the first case and byte that did not (None when ok); ``available`` is
    False when the communicator has no such collective (a broadcast)."""

    path: str
    ok: bool = True
    available: bool = True
    cases: int = 0
    bytes: int = 0
    failure: Optional[dict] = None

    def fail(self, case: str, detail: dict) -> None:
        """Mark the path failed at `case` (keeps the first failure)."""
        if self.ok:
            self.failure = {"case": case, **detail}
        self.ok = False


@dataclasses.dataclass
class TransparencyRecord:
    """The transparency test of one process for one communicator, group and device. ``ok`` is True only
    when every path on this rank passed and every rank's verdict arrived as the pass pattern."""

    group: Tuple[int, ...]
    device: str
    seed: int
    longest: int
    pid: int
    token: str
    paths: Dict[str, PathResult]
    peers: Dict[int, dict]
    ok: bool

    def passed(self, path: str) -> bool:
        """True when `path` passed here and every rank's verdict passed."""
        p = self.paths.get(path)
        return bool(self.ok and p is not None and p.ok and p.available)

    def to_dict(self) -> dict:
        """A JSON ready copy, for reports. It cannot be loaded back as a record: records live in memory."""
        d = dataclasses.asdict(self)
        d["group"] = list(self.group)
        d["peers"] = {str(k): v for k, v in self.peers.items()}
        return d

    def failures(self) -> List[str]:
        """One line per failed path and per rank whose verdict did not pass."""
        out = [f"{p.path}: {p.failure}" for p in self.paths.values() if not p.ok]
        out += [f"rank {r}: {v['verdict']}" for r, v in self.peers.items() if v["verdict"] != "pass"]
        return out


_RECORDS: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


def _device_name(device) -> str:
    """The device with its index: "cuda" (what a caller may pass to verify_transport) and the
    "cuda:0" of a tensor made there are one device, so they key one record."""
    d = torch.device(device)
    if d.index is None and d.type not in ("cpu", "meta"):
        mod = getattr(torch, d.type, None)
        cur = getattr(mod, "current_device", None) if mod is not None else None
        if cur is not None:
            try:
                d = torch.device(d.type, cur())
            except (RuntimeError, AssertionError):
                pass            # no such device here: keep the name as given
    return str(d)


def _key(group: Sequence[int], device) -> Tuple[Tuple[int, ...], str]:
    return tuple(group), _device_name(device)


def record_for(comm, group: Sequence[int], device) -> Optional[TransparencyRecord]:
    """This process's record for `comm`, `group` and `device`, or None."""
    try:
        return _RECORDS.get(comm, {}).get(_key(group, device))
    except TypeError:                # a communicator that cannot be weakly referenced holds no record
        return None


def require_record(comm, group: Sequence[int], device, mover: str) -> TransparencyRecord:
    """The passing record a bytes only run over `mover` needs, or the refusal: TS1087 without a record
    of this process (or for an unknown mover), TS1084 when the record failed on a path the run uses."""
    if mover not in MOVERS:
        raise TransportUnverified(f"[{CODE_UNVERIFIED}] mover {mover!r}: one of {', '.join(MOVERS)}")
    rec = record_for(comm, group, device)
    where = f"communicator {type(comm).__name__} of rank {getattr(comm, 'rank', '?')}, group {tuple(group)}, " \
            f"device {torch.device(device)}"
    if rec is None or rec.pid != os.getpid() or rec.token != _PROCESS_TOKEN:
        raise TransportUnverified(
            f"[{CODE_UNVERIFIED}] no transparency record of this process for the {where}: call "
            "bytesreduce.verify_transport(comm, group, device) on every rank first. Records are never reused "
            "from another process (a forked child runs its own test)")
    need = ("view", "d2h", "h2d", mover)
    bad = [p for p in need if not rec.passed(p)]
    if bad:
        if all(rec.paths.get(p) is not None and rec.paths[p].ok and not rec.paths[p].available for p in bad):
            raise TransportUnverified(f"[{CODE_UNVERIFIED}] the {where} has no {mover} collective, so it was "
                                      "not tested and cannot be used; pass mover='all_gather'")
        raise TransportNotTransparent(
            f"[{CODE_TRANSPORT}] the transparency test of the {where} failed, so no bytes only all reduce runs on "
            f"it: {'; '.join(rec.failures()) or ', '.join(bad)}. Nothing falls back to the library's reductions")
    return rec


# ----------------------------------------------------------------------------- the test


def _first_diff(got: torch.Tensor, want: torch.Tensor) -> Optional[dict]:
    """None when `got` has `want`'s dtype, length and bytes, else where they first differ."""
    got, want = got.reshape(-1), want.reshape(-1)
    if got.dtype != want.dtype or got.numel() != want.numel():
        return {"expected_bytes": int(want.numel() * want.element_size()), "got_bytes": int(got.numel() *
                got.element_size()), "dtypes": [str(want.dtype), str(got.dtype)]}
    if torch.equal(got.view(torch.uint8) if got.dtype != torch.uint8 else got,
                   want.view(torch.uint8) if want.dtype != torch.uint8 else want):
        return None
    g = to_host(got).contiguous().view(torch.uint8)
    w = to_host(want).contiguous().view(torch.uint8)
    i = int((g != w).nonzero()[0, 0])
    return {"offset": i, "expected": int(w[i]), "got": int(g[i])}


def _label(device) -> str:
    dev = torch.device(device)
    if dev.type == "cuda":
        kind = "rocm" if getattr(torch.version, "hip", None) else "cuda"
        return f"{kind} {torch.cuda.get_device_name(dev)}"
    return dev.type


def _probe_views(res: PathResult, mine: List[Tuple[str, torch.Tensor]]) -> None:
    """The views and copies the run makes: pack and unpack through int64, int32 and int16, float32,
    float64, float16 and bfloat16 views and their clones, on the run's device."""
    for name, t in mine:
        try:
            res.cases += 1
            res.bytes += t.numel()
            packed = pack([t])
            d = _first_diff(packed[:t.numel()], t)
            if d is None and packed.numel() % 8 == 0:
                rows = packed.reshape(1, -1)
                back = unpack(rows, 0, packed.numel(), torch.int64).reshape(-1).view(torch.uint8)
                d = _first_diff(back, packed)
            for dt, f in ((torch.int16, torch.float16), (torch.int16, torch.bfloat16), (torch.int32, torch.float32),
                          (torch.int64, torch.float64)):
                if d is not None:
                    break
                size = torch.tensor([], dtype=dt).element_size()
                if t.numel() % size or t.storage_offset() % size:
                    continue
                d = _first_diff(t.view(f).clone().view(torch.uint8), t)
            if d is not None:
                res.fail(name, d)
        except Exception as e:  # noqa: BLE001 (a view that cannot be made is a failed path)
            res.fail(name, {"error": f"{type(e).__name__}: {e}"})


def verify_transport(comm, group: Sequence[int], device="cpu", *, seed: int = 0, longest: int = DEFAULT_LONGEST,
                     movers: Sequence[str] = MOVERS) -> TransparencyRecord:
    """Run the bit transparency test on every identity path a bytes only all reduce over `comm` and
    `group` with tensors on `device` uses; every rank of `group` must call it with the same arguments.
    Stores the record for this process (and returns it); `record.ok` is False when any byte changed on
    any rank. The record covers messages up to `longest` bytes; runs cut longer payloads to that size."""
    group = tuple(group)
    dev = torch.device(device)
    if comm.rank not in group:
        raise TransportUnverified(f"[{CODE_UNVERIFIED}] rank {comm.rank} is not in the group {group}")
    for m in movers:
        if m not in MOVERS:
            raise TransportUnverified(f"[{CODE_UNVERIFIED}] mover {m!r}: one of {', '.join(MOVERS)}")
    longest = max(int(longest), 8)
    mine = cases(seed, comm.rank, dev, longest)
    host = cases(seed, comm.rank, "cpu", longest)
    paths = {p: PathResult(p) for p in PATHS}

    _probe_views(paths["view"], mine)
    for (name, t), (_, h) in zip(mine, host):
        for p, got, want in (("d2h", lambda: to_host(t), h), ("h2d", lambda: to_device(h, dev), t)):
            r = paths[p]
            r.cases += 1
            r.bytes += t.numel()
            try:
                d = _first_diff(got(), want)
            except Exception as e:  # noqa: BLE001
                d = {"error": f"{type(e).__name__}: {e}"}
            if d is not None:
                r.fail(name, d)

    expect = {j: cases(seed, j, dev, longest) for j in group}
    for p in MOVERS:
        r = paths[p]
        if p not in movers or (p == "broadcast" and not callable(getattr(comm, "broadcast", None))):
            r.available = False
            continue
        for ci, (name, t) in enumerate(mine):
            r.cases += 1
            r.bytes += t.numel() * len(group)
            try:
                if p == "all_gather":
                    rows = comm.all_gather(t.unsqueeze(0), group, 0, f"transparency test: {name}")
                    if rows.dim() != 2 or rows.shape[0] != len(group):
                        rows = rows.reshape(-1)
                        r.fail(name, {"expected_bytes": t.numel() * len(group), "got_bytes": int(rows.numel())})
                        continue
                    got = list(rows)
                else:
                    got = []
                    for src in group:
                        buf = t if src == comm.rank else torch.empty_like(t)
                        got.append(comm.broadcast(buf, src, group, f"transparency test: {name}"))
                for j, row in zip(group, got):
                    d = _first_diff(row, expect[j][ci][1])
                    if d is not None:
                        r.fail(name, {"from_rank": j, **d})
                        break
            except (TransportNotTransparent, TransportUnverified):
                raise
            except Exception as e:  # noqa: BLE001 (a collective that raised; the others keep going)
                if type(e).__name__ in ("CollectiveAborted", "CollectiveMismatch"):
                    raise
                r.fail(name, {"error": f"{type(e).__name__}: {e}"})

    local_ok = all(r.ok for r in paths.values())
    label = _label(dev).encode("utf-8", "replace")[:64].ljust(64, b" ")
    block = (_PASS if local_ok else bytes(32)) + label
    msg = torch.tensor(list(block), dtype=torch.uint8, device=dev)
    peers: Dict[int, dict] = {}
    try:
        got = to_host(comm.all_gather(msg.unsqueeze(0), group, 0, "transparency test: verdicts"))
        rows = got.reshape(len(group), -1) if got.numel() == len(group) * 96 else None
    except Exception as e:  # noqa: BLE001
        if type(e).__name__ in ("CollectiveAborted", "CollectiveMismatch"):
            raise
        rows = None
    for i, j in enumerate(group):
        if rows is None:
            peers[j] = {"verdict": "did not arrive intact", "label": "?"}
            continue
        b = bytes(rows[i].tolist())
        peers[j] = {"verdict": "pass" if b[:32] == _PASS else "failed, or did not arrive intact",
                    "label": b[32:].decode("utf-8", "replace").rstrip()}
    ok = local_ok and all(v["verdict"] == "pass" for v in peers.values())
    rec = TransparencyRecord(group=group, device=str(dev), seed=seed, longest=longest, pid=os.getpid(),
                             token=_PROCESS_TOKEN, paths=paths, peers=peers, ok=ok)
    try:
        _RECORDS.setdefault(comm, {})[_key(group, dev)] = rec
    except TypeError:
        raise TransportUnverified(f"[{CODE_UNVERIFIED}] {type(comm).__name__} cannot be weakly referenced, so no "
                                  "record can be kept for it") from None
    return rec


def forget(comm) -> None:
    """Drop this process's records for `comm` (the next run needs a new test)."""
    try:
        _RECORDS.pop(comm, None)
    except TypeError:
        pass


# ----------------------------------------------------------------------------- bytes on the wire


def wire_bytes(n: int, world: int, special: bool = False) -> dict:
    """Bytes for one buffer of n float32 entries over `world` ranks: the payload each rank hands to the
    collectives (``payload``), the bytes each rank sends in a ring algorithm (``ring_sent``: an all
    gather forwards W - 1 rows, an all reduce sends 2 (W - 1) / W of its input), and the bytes each rank
    receives into its gather buffer (``gathered``), against gridsum's int64 SUM path and a float32 all
    reduce. Ring counts are the textbook algorithm, a model; nothing here is measured."""
    r1 = (n + 1) + (-(n + 1) % 8)
    body = 8 * (n + 1) + (3 * n if special else 0)
    r2 = body + (-body % 8)
    payload = r1 + r2 + 8
    w = max(int(world), 1)
    sum_path = _gs.wire_bytes(n, special)["order_free"]
    ring_gather = (w - 1) * payload
    ring_sum = 2 * (w - 1) * sum_path / w
    ring_f32 = 2 * (w - 1) * 4 * n / w
    return {"entries": n, "world": w, "payload": payload, "gathered": w * payload,
            "ring_sent": ring_gather, "int64_sum_payload": sum_path, "int64_sum_ring_sent": ring_sum,
            "float32_ring_sent": ring_f32, "ratio_to_int64_sum": (ring_gather / ring_sum) if ring_sum else float("nan")}


__all__ = ["MOVERS", "PATHS", "DEFAULT_LONGEST", "BytesReduceError", "TransportNotTransparent", "TransportUnverified",
           "program", "bytes_only_all_reduce", "verify_transport", "require_record", "record_for", "forget",
           "cases", "pack", "unpack", "to_host", "to_device", "PathResult", "TransparencyRecord", "wire_bytes"]
