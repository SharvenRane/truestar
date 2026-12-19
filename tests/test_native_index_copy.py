"""The in place index_copy of rows as one Truestar kernel with its index checks inside
(compiler/gather_native.py index_copy_rows): the KV cache write of a decode step."""

import types

import pytest
import torch

from truestar.compiler import gather_native as GN
from truestar.compiler import index_copy_strided as ICS

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _case(M, N, tail, dtype, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(N, *tail, generator=g).to(dtype).cuda()
    src = torch.randn(M, *tail, generator=g).to(dtype).cuda()
    i = torch.randperm(N, generator=g)[:M].cuda()
    return x, i, src


@gpu
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float64, torch.int64])
@pytest.mark.parametrize("M,N,tail", [(1, 7, (3,)), (5, 40, (2, 16)), (32, 5248, (2, 64)), (300, 301, (130,)),
                                      (64, 64, ())])
def test_native_index_copy_equals_torch_bitwise(dtype, M, N, tail):
    x, i, src = _case(M, N, tail, dtype)
    if dtype.is_floating_point and src.numel() > 2:
        src.view(-1)[1] = float("nan")       # entries are copied as bits
        src.view(-1)[2] = -0.0
    want = x.clone().index_copy_(0, i, src)
    flag = GN.index_copy_rows(x, 0, i, src)
    assert flag is not None and int(flag.item()) == 0
    assert torch.equal(x.view(torch.uint8), want.view(torch.uint8)) if dtype == torch.bfloat16 else \
        x.cpu().numpy().tobytes() == want.cpu().numpy().tobytes()
    # negative indices wrap, int32 indices are taken
    x2, i2, src2 = _case(M, N, tail, dtype, seed=1)
    neg = torch.where(torch.arange(M, device="cuda") % 2 == 0, i2 - N, i2).to(torch.int32)
    want2 = x2.clone().index_copy_(0, i2, src2)
    assert int(GN.index_copy_rows(x2, 0, neg, src2).item()) == 0
    assert torch.equal(x2.view(torch.uint8), want2.view(torch.uint8)) if dtype == torch.bfloat16 else \
        x2.cpu().numpy().tobytes() == want2.cpu().numpy().tobytes()


@gpu
def test_native_index_copy_flags_bad_and_repeated_indices():
    x, i, src = _case(8, 40, (2, 16), torch.float32)
    for bad in (40, -41, 10 ** 12):
        j = i.clone()
        j[3] = bad
        assert int(GN.index_copy_rows(x.clone(), 0, j, src).item()) != 0
    for a, b in ((0, 7), (3, 4)):
        j = i.clone()
        j[a] = j[b]
        assert int(GN.index_copy_rows(x.clone(), 0, j, src).item()) != 0
    j = i.clone()
    j[2] = j[5] - 40                 # the same row once as a negative index
    assert int(GN.index_copy_rows(x.clone(), 0, j, src).item()) != 0
    # 300 rows span two compare blocks: a repeat across the blocks is seen
    x, i, src = _case(300, 400, (4,), torch.float32)
    j = i.clone()
    j[299] = j[1]
    assert int(GN.index_copy_rows(x.clone(), 0, j, src).item()) != 0
    assert int(GN.index_copy_rows(x.clone(), 0, i, src).item()) == 0


@gpu
def test_cuda_native_index_copy_writes_nothing_when_an_index_is_bad():
    """Review M1: an out of range index was clamped and its row stored before the flag was read, so
    the last (or first) slot of the shared KV pool was overwritten by a refused request."""
    x = torch.zeros(4, 8, device="cuda")
    assert int(GN.index_copy_rows(x, 0, torch.tensor([4], device="cuda"), torch.ones(1, 8, device="cuda")).item()) != 0
    assert int(torch.count_nonzero(x)) == 0
    x, i, src = _case(300, 400, (4,), torch.float32)
    for at, bad in ((0, 400), (299, -401), (7, 10 ** 12), (5, int(i[200])), (5, int(i[200]) - 400)):
        j, y = i.clone(), x.clone()
        j[at] = bad
        assert int(GN.index_copy_rows(y, 0, j, src).item()) != 0
        assert torch.equal(y, x), (at, bad)           # the valid rows are not written either


@pytest.mark.parametrize("bad", [4, -5, 1])
def test_in_place_torch_index_copy_keeps_the_buffer_when_an_index_is_bad(bad, monkeypatch):
    """The torch form of the same step clamps the index too: the caller's buffer keeps its values."""
    from truestar import ir
    from truestar.compiler import compile_program
    monkeypatch.setattr("truestar.compiler.gather_native.NATIVE_INDEX_COPY", False)
    b = ir.Builder("ic")
    x = b.input("x", torch.float32, (4, 3))
    i = b.input("i", torch.int64, (2,))
    src = b.input("src", torch.float32, (2, 3))
    cp = compile_program(b.build([b.op("index_copy", x, i, src, dim=0)]), "cpu")
    pool, rows = torch.arange(12.0).reshape(4, 3), torch.full((2, 3), -1.0)
    (step,) = cp.plan.steps

    def in_place(index):
        """The step's in place form, as the plan runs it on a buffer the caller updates."""
        env, buf = cp.plan.template.copy(), pool.clone()
        for slot, t in zip(step.in_slots, (buf, torch.tensor(index), rows)):
            env[slot] = t
        rt = types.SimpleNamespace(pending=[], checked={}, node=None)
        step.run_into(env, rt, 0)
        assert env[step.outs[0]] is buf and len(rt.pending) == 1
        return buf, bool(rt.pending[0][0])

    buf, flagged = in_place([1, 2])
    assert not flagged and torch.equal(buf, pool.index_copy(0, torch.tensor([1, 2]), rows))
    buf, flagged = in_place([1, bad])
    assert flagged and torch.equal(buf, pool)


@gpu
def test_what_the_native_index_copy_does_not_take_goes_to_torch(monkeypatch):
    x, i, src = _case(8, 40, (2, 16), torch.float32)
    assert GN.index_copy_rows(x, 1, i[:2], src[:2]) is None                    # source shape off
    assert GN.index_copy_rows(x[:, :, ::2], 0, i, src[:, :, ::2]) is None      # not contiguous
    assert GN.index_copy_rows(x, 0, i, src.double()) is None                   # another dtype
    assert GN.index_copy_rows(x, 0, i.reshape(2, 4), src) is None
    monkeypatch.setattr(GN, "INDEX_COPY_MAX_ROWS", 4)
    assert GN.index_copy_rows(x, 0, i, src) is None
    monkeypatch.undo()
    monkeypatch.setattr("truestar.compiler.gather_native.NATIVE_INDEX_COPY", False)
    assert GN.index_copy_rows(x, 0, i, src) is None


@gpu
def test_the_serve_step_writes_its_kv_rows_with_the_native_kernel(monkeypatch):
    from truestar.serve.engine import StepRunner
    from truestar.serve.model import TinyLM, config
    calls = []
    real, real_s = GN.index_copy_rows, ICS.index_copy_rows

    def spy(x, d, i, src):
        flag = real(x, d, i, src)
        calls.append(flag is not None)
        return flag

    def spy_s(x, d, i, src, flag=None):     # the one launch path whose verdicts share an arena
        flag = real_s(x, d, i, src, flag=flag)
        calls.append(flag is not None)
        return flag
    monkeypatch.setattr(GN, "index_copy_rows", spy)
    monkeypatch.setattr(ICS, "index_copy_rows", spy_s)
    c = config("tiny")
    r = StepRunner(TinyLM(c), "cuda")
    kp, vp = r.pools(c.n_blocks * c.block)
    ids = torch.zeros(4, 1, dtype=torch.int64)
    slots = torch.arange(4).reshape(4, 1) * c.block
    table = torch.arange(4).reshape(4, 1).repeat(1, c.width)
    for _ in range(3):      # the checked first call, the graph recording, a replay
        r(ids, torch.zeros(4, 1, dtype=torch.int64), slots, table, kp, vp)
    # K and V of each layer, in every call that ran the steps (a replay runs none)
    assert calls and all(calls) and len(calls) % (2 * c.layers) == 0
    # a repeated slot is still refused, through the kernel's own flag
    from truestar import ir
    bad = slots.clone()
    bad[1] = bad[0]
    with pytest.raises(ir.IRError, match="index_copy: an index is out of range or repeated"):
        r(ids, torch.zeros(4, 1, dtype=torch.int64), bad, table, kp, vp)


@gpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32, torch.int64])
@pytest.mark.parametrize("shape,d,M", [((1, 4, 1024, 128), 2, 1), ((8, 4, 2048, 128), 2, 1),
                                       ((2, 3, 40, 16), 2, 5), ((3, 40, 8), 1, 7), ((4, 6, 9), 2, 3),
                                       ((5, 2, 33), 0, 2)])
def test_native_index_copy_on_any_dim_equals_torch_bitwise(dtype, shape, d, M):
    """The KV cache write of a decode block (dim 2 of [B, KV heads, positions, head dim]) takes the
    native kernel too: before, only dim 0 did and dim 2 ran about 25 small torch launches."""
    g = torch.Generator().manual_seed(7)
    x = torch.randn(*shape, generator=g).to(dtype).cuda()
    sshape = list(shape)
    sshape[d] = M
    src = torch.randn(*sshape, generator=g).to(dtype).cuda()
    i = torch.randperm(shape[d], generator=g)[:M].cuda()
    want = x.clone().index_copy_(d, i, src)
    flag = GN.index_copy_rows(x, d, i, src)
    assert flag is not None and int(flag.item()) == 0
    assert x.cpu().view(torch.uint8).numpy().tobytes() == want.cpu().view(torch.uint8).numpy().tobytes()
    # a bad or repeated index on another dim writes nothing
    y = want.clone()
    j = i.clone()
    j[0] = shape[d]
    assert int(GN.index_copy_rows(y, d, j, src).item()) != 0
    assert torch.equal(y, want)
    if M > 1:
        j = i.clone()
        j[1] = j[0] - shape[d]
        assert int(GN.index_copy_rows(y, d, j, src).item()) != 0
        assert torch.equal(y, want)


@gpu
def test_decode_block_kv_cache_write_uses_the_native_kernel(monkeypatch):
    """A decode block graphed with its caches updated in place writes them through index_copy_rows
    (dim 2), with the same output and cache bits as the torch path (gather_native.NATIVE_INDEX_COPY off)."""
    import torch.nn as nn
    import torch.nn.functional as F
    from truestar import ir
    from truestar.compiler import compile_program

    class Blk(nn.Module):
        def __init__(self):
            super().__init__()
            self.wk = nn.Linear(64, 2 * 16, bias=False)
            self.wv = nn.Linear(64, 2 * 16, bias=False)
            self.wq = nn.Linear(64, 4 * 16, bias=False)

        def forward(self, x, pos, kc, vc):
            B = x.shape[0]
            q = self.wq(x).view(B, 1, 4, 16).transpose(1, 2)
            k = self.wk(x).view(B, 1, 2, 16).transpose(1, 2)
            v = self.wv(x).view(B, 1, 2, 16).transpose(1, 2)
            kc = kc.index_copy(2, pos, k)
            vc = vc.index_copy(2, pos, v)
            return F.scaled_dot_product_attention(q, kc, vc, enable_gqa=True), kc, vc

    torch.manual_seed(0)
    m = Blk().eval()
    ex = [torch.randn(2, 1, 64), torch.tensor([37]), torch.randn(2, 2, 64, 16), torch.randn(2, 2, 64, 16)]
    prog = ir.import_module(m, tuple(ex), name="kvblk")
    calls = []
    real, real_s = GN.index_copy_rows, ICS.index_copy_rows

    def spy(x, d, i, src):
        flag = real(x, d, i, src)
        calls.append((d, flag is not None))
        return flag

    def spy_s(x, d, i, src, flag=None):
        flag = real_s(x, d, i, src, flag=flag)
        calls.append((d, flag is not None))
        return flag

    def run():
        xs = [t.cuda().to(torch.bfloat16) if t.is_floating_point() else t.cuda() for t in ex]
        cp = compile_program(prog, "cuda", "bfloat16")
        gp = cp.graphed(update={2: 1, 3: 2})
        o = gp(xs)[0].clone()
        o2 = gp(xs)[0].clone()
        return [t.cpu().view(torch.uint8) for t in (o, o2, xs[2], xs[3])]

    monkeypatch.setattr(GN, "index_copy_rows", spy)
    monkeypatch.setattr(ICS, "index_copy_rows", spy_s)
    got = run()
    assert calls and all(ok for _, ok in calls) and {d for d, _ in calls} == {2}
    monkeypatch.setattr("truestar.compiler.gather_native.NATIVE_INDEX_COPY", False)
    want = run()
    for a, b in zip(got, want):
        assert torch.equal(a, b)
