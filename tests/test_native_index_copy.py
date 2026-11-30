"""The in place index_copy of rows as one Truestar kernel with its index checks inside
(compiler/gather_native.py index_copy_rows): the KV cache write of a decode step."""

import types

import pytest
import torch

from truestar.compiler import gather_native as GN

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
    monkeypatch.setenv("TRUESTAR_NATIVE_INDEX_COPY", "0")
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
    assert GN.index_copy_rows(x, 1, i[:2], src[:, :2]) is None                 # another dim
    assert GN.index_copy_rows(x[:, :, ::2], 0, i, src[:, :, ::2]) is None      # not contiguous
    assert GN.index_copy_rows(x, 0, i, src.double()) is None                   # another dtype
    assert GN.index_copy_rows(x, 0, i.reshape(2, 4), src) is None
    monkeypatch.setattr(GN, "INDEX_COPY_MAX_ROWS", 4)
    assert GN.index_copy_rows(x, 0, i, src) is None
    monkeypatch.undo()
    monkeypatch.setenv("TRUESTAR_NATIVE_INDEX_COPY", "0")
    assert GN.index_copy_rows(x, 0, i, src) is None


@gpu
def test_the_serve_step_writes_its_kv_rows_with_the_native_kernel(monkeypatch):
    from truestar.serve.engine import StepRunner
    from truestar.serve.model import TinyLM, config
    calls = []
    real = GN.index_copy_rows

    def spy(x, d, i, src):
        flag = real(x, d, i, src)
        calls.append(flag is not None)
        return flag
    monkeypatch.setattr(GN, "index_copy_rows", spy)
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
