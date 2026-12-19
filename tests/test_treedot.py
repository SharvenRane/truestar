"""Tensor parallel layers on the canonical tree with a tensor core leaf (truestar.parallel.treedot, roadmap
06-03): the same bits at every tp, split or not, every tile, a thread per rank and NCCL ranks; the tree's
order checked exactly; the float64 checks; the refusals."""

import os
import subprocess
import sys
import threading

import pytest
import torch

from truestar.parallel import treedot as TD

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
HERE = os.path.dirname(os.path.abspath(__file__))


def _ptree(vals):
    """The pairwise tree (pairs (2i, 2i + 1), odd last carried) in float32, as a list of tensors."""
    while len(vals) > 1:
        nxt = [vals[i] + vals[i + 1] for i in range(0, len(vals) - 1, 2)]
        if len(vals) % 2:
            nxt.append(vals[-1])
        vals = nxt
    return vals[0]


def _canonical(sums, canon, bias=None, out_dtype=torch.float32, trunc16=False):
    """The canonical tree over exact float32 group sums [G, ...]: blocks, exchange rounding, blocks' tree, bias.
    trunc16: model a float32 to bfloat16 cast that truncates (Triton's CPU interpreter does; GPUs round to nearest)."""
    pb = canon.per_block
    blocks = []
    for b in range(canon.blocks):
        r = _ptree([sums[b * pb + i] for i in range(pb)])
        if canon.rounds:
            if trunc16 and canon.exchange == torch.bfloat16:
                r = (r.contiguous().view(torch.int32) & ~0xFFFF).view(torch.float32)
            else:
                r = r.to(canon.exchange).float()
        blocks.append(r)
    y = _ptree(blocks)
    if bias is not None:
        y = y + bias.float()
    return y.to(out_dtype)


def _order_case(groups, gs, n=64, m=16, seed=0, dtype=torch.float32):
    """x of ones and a weight whose every group has one nonzero entry per column: each group sum is
    that entry exactly (one product, the rest zeros), so only the tree's own additions round. The
    entries span 2^-30 to 2^30 with both signs, so the order of the tree decides the bits."""
    g = torch.Generator().manual_seed(seed)
    k = groups * gs
    x = torch.ones(m, k, dtype=dtype)
    w = torch.zeros(n, k, dtype=dtype)
    vals = (torch.randn(groups, n, generator=g) * torch.exp2(torch.randint(-30, 31, (groups, n), generator=g).float()))
    vals = vals.to(dtype).float()
    pos = torch.randint(0, gs, (groups, n), generator=g)
    for gi in range(groups):
        w[torch.arange(n), gi * gs + pos[gi]] = vals[gi].to(dtype)
    sums = vals.unsqueeze(1).expand(groups, m, n)
    return x, w, sums


ORDER_CANONS = [TD.Canon(8, 8), TD.Canon(8, 4, torch.bfloat16), TD.Canon(8, 2, torch.bfloat16), TD.Canon(4, 4),
                TD.Canon(8, 1, torch.bfloat16), TD.Canon(8, 8, torch.bfloat16)]
CANONS = [TD.Canon(8, 8), TD.Canon(8, 4, torch.bfloat16), TD.Canon(8, 2, torch.bfloat16), TD.Canon(4, 4),
          TD.Canon(8, 8, torch.float16)]


def _check_order(dev, trunc16=False):
    bad = []
    for canon in ORDER_CANONS:
        for gs in (32, 64, 40):
            x, w, sums = _order_case(canon.groups, gs)
            x, w = x.to(dev), w.to(dev)
            want = _canonical(sums, canon, trunc16=trunc16)
            seq = sums[0]
            for i in range(1, canon.groups):
                seq = seq + sums[i]
            for tp in (1, 2, 4, 8):
                if canon.blocks % tp:
                    continue
                for split in (False, True):
                    y = TD.simulate_row(x, w, None, canon, tp, split=split, out_dtype=torch.float32).cpu()
                    if not torch.equal(y.view(torch.int32), want.view(torch.int32)):
                        bad.append((canon, gs, tp, split))
            for pieces in (2, 4, 8):
                if canon.groups % pieces == 0:
                    y = TD.gemm(x, w, canon, pieces=pieces, out_dtype=torch.float32).cpu()
                    if not torch.equal(y.view(torch.int32), want.view(torch.int32)):
                        bad.append((canon, gs, "pieces", pieces))
            # the order matters for these values: a left to right sum differs (so the check has teeth)
            if not canon.rounds and torch.equal(seq.view(torch.int32), want.view(torch.int32)):
                bad.append(("left to right equals the tree", canon, gs))
    return bad


_INTERP = """
import sys
sys.path.insert(0, %r)
import test_treedot as T
print("BAD", T._check_order("cpu", trunc16=True))
"""


def _interp_prelude():
    """Triton 3.6 interpreter loop bounds under NumPy 2.5 (tests/_triton_interp_compat.py)."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import _triton_interp_compat
    return _triton_interp_compat.PRELUDE


def test_tree_order_on_the_interpreter(tmp_path):
    """The generated kernels' tree on Triton's CPU interpreter, in a fresh process (TRITON_INTERPRET is
    read when a kernel is decorated): exactly the canonical tree, at every tp, split or not."""
    pytest.importorskip("triton")
    env = dict(os.environ, TRITON_INTERPRET="1", TRUESTAR_CACHE_DIR=str(tmp_path), CUDA_VISIBLE_DEVICES="")
    r = subprocess.run([sys.executable, "-c", _interp_prelude() + _INTERP % HERE], env=env, capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stderr[-3000:]
    assert "BAD []" in r.stdout, r.stdout[-2000:]


@cuda
def test_tree_order_on_the_gpu():
    assert _check_order("cuda") == []


def _rand(shape, dtype, seed, scale=1.0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(shape, generator=g) * scale).to(dtype).cuda()


SHAPES = [(1, 256, 128), (16, 1024, 512), (200, 2048, 768), (1030, 4096, 1024), (5, 512 + 8 * 40, 192)]


@cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("m,k,n", SHAPES)
def test_same_bits_every_tp_split_and_tile(dtype, m, k, n):
    x = _rand((m, k), dtype, 1)
    w = _rand((n, k), dtype, 2, k ** -0.5)
    b = _rand((n,), dtype, 3)
    for canon in CANONS:
        if canon.rounds and canon.exchange != dtype and dtype != torch.float32:
            continue
        digs = set()
        for tp in (1, 2, 4, 8):
            if canon.blocks % tp:
                continue
            for split in (False, True):
                for tile in (None, "small", "mid", "large", "deep", "mid_k64", "large_k64", "deep_k64", "wide_k64"):
                    y = TD.simulate_row(x, w, b, canon, tp, split=split, tile=tile)
                    digs.add(TD.digest(y))
        assert len(digs) == 1, (canon, digs)
        chk = TD.check_linear(x, w, b, y, canon)
        assert chk["pass"], chk


@cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_whole_layers_in_pieces_are_the_one_kernel(dtype):
    """gemm(pieces=P): the layer as P entries and the finish kernel, bitwise the one kernel, at every P and
    at the default (pieces from PIECES_MIN_M rows), with a bias and without."""
    for m, k, n in ((1030, 4096, 1024), (300, 2048, 768), (5, 512 + 8 * 40, 192)):
        x = _rand((m, k), dtype, 31)
        w = _rand((n, k), dtype, 32, k ** -0.5)
        b = _rand((n,), dtype, 33)
        for canon in CANONS + [TD.Canon(8, 8, torch.bfloat16)]:
            if canon.rounds and canon.exchange != dtype and dtype != torch.float32:
                continue
            for bias in (None, b):
                one = TD.digest(TD.gemm(x, w, canon, bias=bias, pieces=1))
                for pieces in (None, 2, 4, 8):
                    if pieces and canon.groups % pieces:
                        continue
                    assert TD.digest(TD.gemm(x, w, canon, bias=bias, pieces=pieces)) == one, (canon, m, pieces)


@cuda
def test_rows_do_not_depend_on_the_batch():
    x = _rand((300, 2048), torch.bfloat16, 4)
    w = _rand((512, 2048), torch.bfloat16, 5, 2048 ** -0.5)
    full = TD.simulate_row(x, w, None, TD.Canon(), 4)
    for rows in (slice(0, 1), slice(5, 21), slice(31, 33), slice(299, 300)):
        part = TD.simulate_row(x[rows], w, None, TD.Canon(), 2)
        assert torch.equal(part.view(torch.int16), full[rows].view(torch.int16))


@cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_gated_column_pieces_are_the_one_gpu_columns(dtype):
    m, d, f = 300, 1024, 512
    x = _rand((m, d), dtype, 6)
    g = _rand((f, d), dtype, 7, d ** -0.5)
    u = _rand((f, d), dtype, 8, d ** -0.5)
    one = TD.gemm(x, TD.interleave_gate_up(g, u).contiguous(), TD.Canon(1, 1), gated=True)
    for tp in (2, 4, 8):
        fl = f // tp
        pieces = [TD.gemm(x, TD.interleave_gate_up(g[r * fl:(r + 1) * fl], u[r * fl:(r + 1) * fl]).contiguous(),
                          TD.Canon(1, 1), gated=True, tile=t) for r, t in zip(range(tp), ["small", "mid", "large"] * 3)]
        assert TD.digest(torch.cat(pieces, 1)) == TD.digest(one)
    chk = TD.check_gated(x, g, u, one, TD.Canon(1, 1))
    assert chk["pass"], chk


class _ThreadMover(TD.Mover):
    """Ranks as threads on one GPU: the gathers and the all to all through shared slots and a barrier."""

    def __init__(self, hub, rank):
        self.hub, self.rank, self.tp = hub, rank, hub["tp"]

    def _swap(self, t):
        torch.cuda.synchronize()
        self.hub["slots"][self.rank] = t
        self.hub["bar"].wait()
        got = list(self.hub["slots"])
        self.hub["bar"].wait()
        return got

    def gather(self, t, out, async_op=False):
        got = self._swap(t.contiguous())
        out.copy_(torch.cat([g.reshape(-1) for g in got]).view(out.shape))
        return _Done() if async_op else out

    def exchange(self, send, recv, async_op=False):
        got = self._swap(send)
        recv.copy_(torch.stack([g[self.rank] for g in got]).view(recv.shape))
        return _Done() if async_op else recv


class _Done:
    """The work handle of a thread mover's call, already finished."""

    def wait(self):
        return True


@cuda
@pytest.mark.parametrize("chunks", [None, 2, 4])
def test_row_layer_in_chunks_is_the_one_gpu_layer(chunks):
    """row_forward in row pieces (the GEMM of one piece beside the exchange of the last), including the
    float32 root of 4 blocks (Canon(8, 8, bf16) at tp 2): the one GPU layer's bits."""
    m, k, n = 1024, 2048, 256
    x = _rand((m, k), torch.bfloat16, 41)
    w = _rand((n, k), torch.bfloat16, 42, k ** -0.5)
    b = _rand((n,), torch.bfloat16, 43)
    for canon in (TD.Canon(), TD.Canon(8, 4, torch.bfloat16), TD.Canon(8, 8, torch.bfloat16)):
        want = TD.digest(TD.gemm(x, w, canon, bias=b, pieces=1))
        for tp in (2, 4):
            hub = {"tp": tp, "slots": [None] * tp, "bar": threading.Barrier(tp)}
            outs = [None] * tp
            kl = k // tp

            def body(r):
                outs[r] = TD.row_forward(x[:, r * kl:(r + 1) * kl].contiguous(), w[:, r * kl:(r + 1) * kl].contiguous(),
                                         b, canon, _ThreadMover(hub, r), chunks=chunks)
            ts = [threading.Thread(target=body, args=(r,)) for r in range(tp)]
            [t.start() for t in ts]
            [t.join(120) for t in ts]
            assert all(TD.digest(o) == want for o in outs), (canon, tp, chunks)


@cuda
@pytest.mark.parametrize("m", [3, 16, 300])
@pytest.mark.parametrize("scatter", [False, True])
def test_row_forward_with_thread_ranks_is_the_one_gpu_layer(m, scatter):
    k, n = 4096, 512
    x = _rand((m, k), torch.bfloat16, 9)
    w = _rand((n, k), torch.bfloat16, 10, k ** -0.5)
    b = _rand((n,), torch.bfloat16, 11)
    for canon in (TD.Canon(), TD.Canon(8, 4, torch.bfloat16)):
        want = TD.digest(TD.simulate_row(x, w, b, canon, 1))
        for tp in (2, 4):
            hub = {"tp": tp, "slots": [None] * tp, "bar": threading.Barrier(tp)}
            outs = [None] * tp
            kl = k // tp

            def body(r):
                outs[r] = TD.row_forward(x[:, r * kl:(r + 1) * kl].contiguous(), w[:, r * kl:(r + 1) * kl].contiguous(),
                                         b, canon, _ThreadMover(hub, r), scatter=scatter)
            ts = [threading.Thread(target=body, args=(r,)) for r in range(tp)]
            [t.start() for t in ts]
            [t.join(120) for t in ts]
            assert all(TD.digest(o) == want for o in outs), (canon, tp)


_NCCL = """
import os, sys, json
import torch, torch.distributed as dist
sys.path.insert(0, %r)
from truestar.parallel import treedot as TD
from truestar.parallel.comm import file_init_method
rank, world, store, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4]
torch.cuda.set_device(rank)
dist.init_process_group("nccl", init_method=file_init_method(store), rank=rank, world_size=world,
                        device_id=torch.device("cuda", rank))
g = torch.Generator().manual_seed(0)
d, f = 1024, 2048
gate = (torch.randn(f, d, generator=g) / 32).bfloat16().cuda()
up = (torch.randn(f, d, generator=g) / 32).bfloat16().cuda()
down = (torch.randn(d, f, generator=g) / 45).bfloat16().cuda()
res = {}
for name, canon in (("f32", TD.Canon()), ("x16", TD.Canon(8, 4, torch.bfloat16))):
    mlp = TD.TreeMLP(gate, up, down, tp=world, rank=rank, mover=TD.NcclMover() if world > 1 else None, canon_down=canon)
    for m in (4, 16, 300, 1024):
        x = (torch.randn(m, d, generator=torch.Generator().manual_seed(m))).bfloat16().cuda()
        res[f"{name}/{m}"] = TD.digest(mlp(x))
        res[f"{name}/{m}/c1"] = TD.digest(mlp(x, chunks=1))
        res[f"{name}/{m}/c2"] = TD.digest(mlp(x, chunks=2))
        res[f"{name}/{m}/graph"] = TD.digest(TD.capture(mlp, x)(x))
lin = TD.TreeLinear(down, None, kind="row", tp=world, rank=rank, mover=TD.NcclMover() if world > 1 else None,
                    canon=TD.Canon(8, 4, torch.bfloat16))
fl = f // world
for m in (16, 300, 1024):
    h = (torch.randn(m, f, generator=torch.Generator().manual_seed(m + 7))).bfloat16().cuda()[:, rank * fl:(rank + 1) * fl]
    res[f"row/{m}"] = TD.digest(lin(h))
    res[f"row/{m}/graph"] = TD.digest(TD.capture(lin, h.contiguous())(h.contiguous()))
lin8 = TD.TreeLinear(down, None, kind="row", tp=world, rank=rank, mover=TD.NcclMover() if world > 1 else None,
                     canon=TD.Canon(8, 8, torch.bfloat16))
for m in (16, 1024):
    h = (torch.randn(m, f, generator=torch.Generator().manual_seed(m + 9))).bfloat16().cuda()[:, rank * fl:(rank + 1) * fl]
    res[f"row8/{m}"] = TD.digest(lin8(h.contiguous()))
torch.cuda.synchronize()
if rank == 0 or True:
    json.dump(res, open(out + f".{rank}", "w"))
dist.barrier()
dist.destroy_process_group()
"""


@pytest.mark.skipif(not (torch.cuda.is_available() and torch.cuda.device_count() >= 2), reason="needs 2 GPUs")
def test_nccl_ranks_give_the_one_gpu_bits(tmp_path):
    """One process per GPU with NCCL moving the bytes: every rank of tp 2 and 4 has the bits of tp 1."""
    import json
    src = os.path.join(HERE, "..", "src")
    script = tmp_path / "rank.py"
    script.write_text(_NCCL % src, encoding="utf-8")
    got = {}
    for world in [w for w in (1, 2, 4) if w <= torch.cuda.device_count()]:
        store, out = str(tmp_path / f"store{world}"), str(tmp_path / f"out{world}")
        procs = [subprocess.Popen([sys.executable, str(script), str(r), str(world), store, out]) for r in range(world)]
        assert [p.wait(600) for p in procs] == [0] * world
        for r in range(world):
            got[(world, r)] = json.load(open(f"{out}.{r}"))
    ref = got[(1, 0)]
    for key, res in got.items():
        assert res == ref, (key, res, ref)


@cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_tree_linear_pieces_are_the_one_gpu_layer(dtype):
    """TreeLinear: row ranks (threads) return the full one GPU output, column ranks its columns."""
    m, k, n = 40, 2048, 512
    x = _rand((m, k), dtype, 21)
    w = _rand((n, k), dtype, 22, k ** -0.5)
    b = _rand((n,), dtype, 23)
    canon = TD.Canon(8, 4, torch.bfloat16) if dtype == torch.bfloat16 else TD.Canon()
    one = TD.TreeLinear(w, b, kind="row", canon=canon)(x)
    assert TD.digest(one) == TD.digest(TD.simulate_row(x, w, b, canon, 1))
    assert TD.check_linear(x, w, b, one, canon)["pass"]
    for tp in (2, 4):
        hub = {"tp": tp, "slots": [None] * tp, "bar": threading.Barrier(tp)}
        outs = [None] * tp
        kl = k // tp

        def body(r):
            layer = TD.TreeLinear(w, b, kind="row", tp=tp, rank=r, mover=_ThreadMover(hub, r), canon=canon)
            outs[r] = layer(x[:, r * kl:(r + 1) * kl].reshape(4, m // 4, kl))
        ts = [threading.Thread(target=body, args=(r,)) for r in range(tp)]
        [t.start() for t in ts]
        [t.join(120) for t in ts]
        assert all(o.shape == (4, m // 4, n) and TD.digest(o.reshape(m, n)) == TD.digest(one) for o in outs), tp
        cols = [TD.TreeLinear(w, b, kind="column", tp=tp, rank=r, canon=canon)(x) for r in range(tp)]
        assert TD.digest(torch.cat(cols, 1)) == TD.digest(one), tp


@cuda
def test_captured_layers_replay_the_same_bits():
    """capture: a CUDA graph replay of a TreeMLP and of a row TreeLinear gives the eager call's bits, for
    a new input copied in, and chained calls (each eats the last output) match eager chains."""
    d, f = 1024, 2048
    gate = _rand((f, d), torch.bfloat16, 31, d ** -0.5)
    up = _rand((f, d), torch.bfloat16, 32, d ** -0.5)
    down = _rand((d, f), torch.bfloat16, 33, f ** -0.5)
    mlp = TD.TreeMLP(gate, up, down, canon_down=TD.Canon(8, 4, torch.bfloat16))
    for m in (16, 1024):
        x0, x1 = _rand((m, d), torch.bfloat16, 34 + m), _rand((m, d), torch.bfloat16, 35 + m)
        run = TD.capture(mlp, x0)
        for x in (x0, x1):
            assert TD.digest(run(x)) == TD.digest(mlp(x))
        ye, yg = x1, x1
        for _ in range(3):
            ye = mlp(ye)
            yg = run(yg)
        assert TD.digest(yg) == TD.digest(ye)
    lin = TD.TreeLinear(down, None, kind="row")
    h = _rand((16, f), torch.bfloat16, 36)
    assert TD.digest(TD.capture(lin, h)(h)) == TD.digest(lin(h))


def test_tree_linear_refusals():
    w = torch.zeros(48, 4096)
    with pytest.raises(TD.TreeDotError, match="TS1102"):
        TD.TreeLinear(w, kind="diagonal")
    with pytest.raises(TD.TreeDotError, match="TS1102"):
        TD.TreeLinear(w, kind="row", tp=2)                     # a row layer at tp 2 needs a mover
    with pytest.raises(TD.TreeDotError, match="TS1102"):
        TD.TreeLinear(w, kind="column", tp=5)                  # 48 columns do not split into 5
    with pytest.raises(TD.TreeDotError, match="TS1102"):
        TD.TreeLinear(torch.zeros(48, 100), kind="column")     # 100 features do not cut into 8 groups
    with pytest.raises(TD.TreeDotError, match="TS1102"):
        TD.capture(lambda t: t, torch.zeros(4))                # a CUDA graph needs a CUDA input


def test_refusals():
    with pytest.raises(TD.TreeDotError, match="TS1102"):
        TD.Canon(8, 4).validate(100, 1)            # 100 features do not cut into 8 groups
    with pytest.raises(TD.TreeDotError, match="TS1102"):
        TD.Canon(8, 4).validate(4096, 8)           # tp 8 does not divide 4 blocks
    with pytest.raises(TD.TreeDotError, match="TS1102"):
        TD.Canon(8, 3).validate(4096, 1)           # blocks not a power of two
    with pytest.raises(TD.TreeDotError, match="TS1102"):
        TD.Canon(8, 8).validate(4096, 3)
    with pytest.raises(TD.TreeDotError, match="TS1102"):
        TD.interleave_gate_up(torch.zeros(48, 8), torch.zeros(48, 8))
