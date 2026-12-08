"""Bit transparency of the identity paths (ROADMAP 04-41, a prerequisite of the bytes only all reduce).

A path whose contract is "the same bits out as in" is fed seeded words of every float format that
include the values a careless path changes: NaNs of every payload class (quiet and signalling, both
signs, the smallest and the largest payload), signed zeros, the smallest and the largest subnormals,
infinities and the largest finite values, then pseudo random words over the whole bit range. Every
word is built from integer arithmetic (a 64 bit mixing function of the seed and the index), so every
machine makes the same words. What comes out is compared as integers and the flipped bits are
counted: zero is required.

Paths: copies (clone, copy_, a strided view made contiguous, numpy and DLPack round trips, the
native runtime's host tensors and copies, and on a CUDA machine host to device and back through
pageable and pinned memory, blocking and not); collectives (all gather and broadcast on thread
ranks, and on gloo ranks in separate processes); checkpoints (Truestar's safetensors writer and
reader, memory mapped and read, the async and the sharded writer, and a training step's save and
load with its parameters and optimizer slots set to the words).
"""

from __future__ import annotations

import datetime
import multiprocessing
import os

import numpy as np
import pytest
import torch

# (format, exponent bits, mantissa bits, integer container of the same width)
FORMATS = {
    torch.float64: (11, 52, torch.int64),
    torch.float32: (8, 23, torch.int32),
    torch.float16: (5, 10, torch.int16),
    torch.bfloat16: (8, 7, torch.int16),
}
N_RANDOM = 4093           # odd, so no length is a multiple of a vector width
M64 = (1 << 64) - 1


def _mix(x: int) -> int:
    """A 64 bit mixing function (the splitmix finaliser), on Python integers: the same on every machine."""
    x = (x + 0x9E3779B97F4A7C15) & M64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & M64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & M64
    return x ^ (x >> 31)


def special_words(e: int, m: int) -> list:
    """Unsigned words of a format with e exponent and m mantissa bits that a path most often changes."""
    sign = 1 << (e + m)
    exp_all = ((1 << e) - 1) << m
    quiet = 1 << (m - 1)
    top = (1 << m) - 1
    pos = [
        0,                               # +0
        1, 2, top - 1, top,              # subnormals: smallest, largest
        1 << m,                          # smallest normal
        exp_all - 1,                     # largest finite
        exp_all,                         # infinity
        exp_all | 1,                     # signalling NaN, smallest payload
        exp_all | (quiet - 1),           # signalling NaN, largest payload
        exp_all | (quiet >> 1) | 1,      # signalling NaN, a middle payload
        exp_all | quiet,                 # quiet NaN, no payload
        exp_all | quiet | 1,             # quiet NaN, smallest payload
        exp_all | top,                   # quiet NaN, largest payload
        exp_all | quiet | (top >> 2),    # quiet NaN, a middle payload
    ]
    return pos + [w | sign for w in pos]


def words(dtype: torch.dtype, seed: int) -> torch.Tensor:
    """The special words of ``dtype`` then N_RANDOM seeded words over the whole bit range, as ``dtype``."""
    e, m, box = FORMATS[dtype]
    width = 1 + e + m
    mask = (1 << width) - 1
    us = special_words(e, m) + [_mix(seed * 1000003 + i) & mask for i in range(N_RANDOM)]
    signed = [u - (1 << width) if u >> (width - 1) else u for u in us]
    return torch.tensor(signed, dtype=box).view(dtype)


def flipped_bits(got: torch.Tensor, want: torch.Tensor) -> int:
    """Bits that differ between two tensors of one float dtype and shape (compared as integers)."""
    assert got.dtype == want.dtype and tuple(got.shape) == tuple(want.shape), (got.dtype, got.shape, want.shape)
    box = FORMATS[want.dtype][2]
    a = got.detach().cpu().contiguous().view(box).numpy().view(np.uint64 if box == torch.int64 else
                                                               {torch.int32: np.uint32, torch.int16: np.uint16}[box])
    b = want.detach().cpu().contiguous().view(box).numpy().view(a.dtype)
    x = np.bitwise_xor(a, b).astype(np.uint64)
    return int(sum(bin(int(v)).count("1") for v in x[x != 0]))


DTYPES = list(FORMATS)
IDS = [str(d).replace("torch.", "") for d in DTYPES]


def test_the_words_hold_every_class_of_special_value():
    for dt in DTYPES:
        w = words(dt, 0).double()        # widening keeps the class of each value
        n = len(special_words(*FORMATS[dt][:2]))
        s = w[:n]
        assert int(torch.isnan(s).sum()) == 14 and int(torch.isinf(s).sum()) == 2
        assert int((s == 0).sum()) == 2
        assert int(torch.signbit(s[s == 0]).sum()) == 1
        tiny = torch.finfo(dt).tiny
        assert int(((s != 0) & (s.abs() < tiny)).sum()) == 8      # 4 subnormals, both signs
        r = words(dt, 1)[n:]
        assert len(r) == N_RANDOM and not torch.equal(r.view(FORMATS[dt][2]), words(dt, 2)[n:].view(FORMATS[dt][2]))


# ----------------------------------------------------------------------------- copies


def _copies(x: torch.Tensor):
    yield "clone", x.clone()
    out = torch.empty_like(x)
    out.copy_(x)
    yield "copy_", out
    t = x.reshape(-1, 1).expand(-1, 2).t()        # a strided view, then contiguous
    yield "strided contiguous", t.contiguous()[1]
    yield "to same dtype copy", x.to(x.dtype, copy=True)
    yield "dlpack", torch.from_dlpack(x.clone())
    if x.dtype != torch.bfloat16:
        yield "numpy", torch.from_numpy(x.numpy().copy())
    from truestar.runtime import dlpack as RD
    from truestar.runtime import transfer as RT
    rt = RD.from_dlpack(x.clone())                     # the native runtime's host tensor
    yield "runtime dlpack", torch.from_dlpack(rt)
    yield "runtime copy_to", torch.from_dlpack(RT.copy_to(rt, "cpu"))
    if torch.cuda.is_available():
        yield "cuda round trip", x.to("cuda").cpu()
        pin = x.pin_memory()
        d = torch.empty_like(x, device="cuda")
        d.copy_(pin, non_blocking=True)
        back = torch.empty_like(x).pin_memory()
        back.copy_(d, non_blocking=True)
        torch.cuda.synchronize()
        yield "cuda pinned async round trip", back
        yield "cuda device copy", d.clone().cpu()
        dev = RT.copy_to(rt, "cuda")
        yield "runtime cuda round trip", torch.from_dlpack(RT.copy_to(dev, "cpu"))


@pytest.mark.parametrize("dtype", DTYPES, ids=IDS)
def test_copies_keep_every_bit(dtype):
    x = words(dtype, 11)
    bad = {name: n for name, y in _copies(x) if (n := flipped_bits(y, x))}
    assert not bad, f"bits flipped per copy path: {bad}"


# ----------------------------------------------------------------------------- collectives


def _thread_ranks(world, body):
    import threading

    from truestar.parallel.comm import ThreadComm, _Hub
    hub = _Hub(60.0)
    out, errs = [None] * world, []

    def run(r):
        try:
            out[r] = body(ThreadComm(hub, r, world))
        except BaseException as e:  # noqa: BLE001
            errs.append(e)
            hub.abort()

    ts = [threading.Thread(target=run, args=(r,)) for r in range(world)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(90)
    if errs:
        raise errs[0]
    return out


def _collective_checks(comm, world):
    """{(dtype, path): flipped bits} on this rank: all gather and broadcast of every rank's words."""
    group = tuple(range(world))
    res = {}
    for dt in DTYPES:
        mine = words(dt, 100 + comm.rank).reshape(1, -1)
        got = comm.all_gather(mine, group, 0, "transparency")
        want = torch.cat([words(dt, 100 + r).reshape(1, -1) for r in group])
        res[(str(dt), "all_gather")] = flipped_bits(got, want)
        for src in group:
            buf = words(dt, 200 + src) if comm.rank == src else torch.zeros_like(words(dt, 0))
            got = comm.broadcast(buf, src, group, "transparency")
            res[(str(dt), f"broadcast from {src}")] = flipped_bits(got, words(dt, 200 + src))
    return res


def test_thread_rank_collectives_keep_every_bit():
    world = 3
    out = _thread_ranks(world, lambda c: _collective_checks(c, world))
    bad = {(r, k): v for r, res in enumerate(out) for k, v in res.items() if v}
    assert not bad, f"bits flipped: {bad}"


def _gloo_rank(rank, world, directory, q):
    import torch.distributed as dist

    from truestar.parallel.comm import GlooComm, file_init_method
    try:
        dist.init_process_group("gloo", init_method=file_init_method(os.path.join(directory, "init")),
                                rank=rank, world_size=world, timeout=datetime.timedelta(seconds=120))
        comm = GlooComm(rank, world, {tuple(range(world)): dist.group.WORLD})
        q.put((rank, _collective_checks(comm, world), None))
        dist.barrier()
        dist.destroy_process_group()
    except BaseException as e:  # noqa: BLE001
        q.put((rank, None, f"{type(e).__name__}: {e}"))


def test_gloo_rank_collectives_keep_every_bit(tmp_path):
    import torch.distributed as dist
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("torch.distributed without gloo")
    world = 2
    ctx = multiprocessing.get_context("spawn")
    q = ctx.Queue()
    ps = [ctx.Process(target=_gloo_rank, args=(r, world, str(tmp_path), q)) for r in range(world)]
    for p in ps:
        p.start()
    got = [q.get(timeout=300) for _ in range(world)]
    for p in ps:
        p.join(60)
    errs = [(r, e) for r, _, e in got if e]
    assert not errs, errs
    bad = {(r, k): v for r, res, _ in got for k, v in res.items() if v}
    assert not bad, f"bits flipped: {bad}"


# ----------------------------------------------------------------------------- checkpoints


def _named():
    return {f"w.{str(dt).replace('torch.', '')}": words(dt, 300 + i).reshape(-1)
            for i, dt in enumerate(DTYPES)}


def _flips(loaded, want):
    return {k: flipped_bits(loaded[k], v) for k, v in want.items() if flipped_bits(loaded[k], v)}


def test_safetensors_save_and_load_keep_every_bit(tmp_path):
    from truestar.interop import safetensors as S
    want = _named()
    path = S.save_file(want, str(tmp_path / "w.safetensors"), {"what": "transparency"})
    for mmap in (True, False):
        bad = _flips(S.load_file(path, mmap=mmap), want)
        assert not bad, (mmap, bad)
    h = S.save_file_async(want, str(tmp_path / "a.safetensors"), {"what": "transparency"})
    bad = _flips(S.load_file(h.result(), mmap=False), want)
    assert not bad, ("async", bad)
    assert (tmp_path / "a.safetensors").read_bytes() == (tmp_path / "w.safetensors").read_bytes()
    folder = tmp_path / "sharded"
    S.save_sharded(want, str(folder), max_shard_bytes=40000)
    loaded = {}
    for f in sorted(os.listdir(folder)):
        if f.endswith(".safetensors"):
            loaded.update(S.load_file(str(folder / f), mmap=False))
    assert set(loaded) == set(want) and len([f for f in os.listdir(folder) if f.endswith(".safetensors")]) > 1
    bad = _flips(loaded, want)
    assert not bad, ("sharded", bad)


import truestar  # noqa: E402
from truestar import Tensor, nn, optim  # noqa: E402

MLP = nn.Sequential(nn.Linear(6, 16, dtype="f64"), nn.Linear(16, 4, dtype="f64"))


@truestar.native(seed=5)
def mlp_loss(p: MLP.spec, x: Tensor["B", 6, "f64"], y: Tensor["B", "i64"]):
    return nn.cross_entropy(MLP(p, x), y)


def test_training_checkpoint_save_and_load_keep_every_bit(tmp_path):
    step = truestar.train_step(mlp_loss, optim.AdamW(lr=1e-2))
    ts = step.init(MLP.init(0))

    def leaves(t):
        return [x for k in sorted(t) for x in leaves(t[k])] if isinstance(t, dict) else [t]

    held = leaves(ts.params) + [x for s in sorted(ts.opt) for x in leaves(ts.opt[s])]
    want = []
    for i, t in enumerate(held):
        n = t.numel()
        w = words(torch.float64, 400 + i)
        w = w.repeat(n // w.numel() + 1)[:n] if n > w.numel() else w[:n]
        t.view(torch.int64).reshape(-1).copy_(w.view(torch.int64))
        want.append(w.clone())
    path = step.save(str(tmp_path / "s.st"), ts)
    back = step.load(path)
    got = leaves(back.params) + [x for s in sorted(back.opt) for x in leaves(back.opt[s])]
    bad = {i: flipped_bits(g.reshape(-1), w) for i, (g, w) in enumerate(zip(got, want))
           if flipped_bits(g.reshape(-1), w)}
    assert not bad, f"bits flipped per leaf: {bad}"
