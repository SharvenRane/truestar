"""Every one byte index verdict of a graphed decode step in one flag arena (compiler/runtime._flag_slot):
the row reads (gather_native take rows: embedding rows, rotary rows, mask row) beside the KV cache
writes, so a replay copies all of them to the host in one copy, with no stack kernel and no memset
per read (L40S gptfast B8 step, 2026-12-16: a 20 input cat of 8.9 us and four 1 byte memsets with
2.5 us gaps each per step)."""

import os
import subprocess
import sys

import pytest
import torch
import torch.nn as nn
from torch.profiler import ProfilerActivity, profile

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
LAYERS, B, D, NMAX = 9, 2, 64, 256


class _Dec(nn.Module):
    """An embedding row read, two rows of position tables, and LAYERS layers each writing a key and
    a value cache row at the position: 3 + 2 * LAYERS index verdicts per call (21, past the old 16
    slot arena)."""

    def __init__(self):
        super().__init__()
        g = torch.Generator().manual_seed(3)
        self.emb = nn.Parameter(torch.randn(100, D, generator=g), requires_grad=False)
        self.register_buffer("ctab", torch.randn(NMAX, D, generator=g))
        self.register_buffer("stab", torch.randn(NMAX, D, generator=g))
        self.w = nn.Parameter(torch.randn(LAYERS, D, D, generator=g) / 8, requires_grad=False)

    def forward(self, tok, pos, *caches):
        x = self.emb[tok]                                   # [B, 1, D]
        cos = self.ctab.index_select(0, pos)
        sin = self.stab.index_select(0, pos)
        new = []
        for i in range(LAYERS):
            x = torch.tanh(x @ self.w[i]) * cos + sin
            k = x.view(B, 1, 2, D // 2).transpose(1, 2).contiguous()
            new.append(caches[2 * i].index_copy(2, pos, k))
            new.append(caches[2 * i + 1].index_copy(2, pos, k * 2))
        return (x,) + tuple(new)


def _setup():
    from truestar import ir
    from truestar.compiler import compile_program
    tok = torch.tensor([[5], [7]])
    caches = [torch.zeros(B, 2, NMAX, D // 2) for _ in range(2 * LAYERS)]
    ex = [tok, torch.tensor([3])] + caches
    prog = ir.import_module(_Dec().eval(), tuple(ex), name="arena_dec")
    cp = compile_program(prog, "cuda", "float32")
    xs = [t.cuda() for t in ex]
    return cp, xs, {2 + i: 1 + i for i in range(2 * LAYERS)}


def _in_fresh_process(call: str) -> None:
    """A fresh process: a torch.profiler kernel count after other GPU tests in one process can come
    back empty on torch 2.11 (tests/test_decode_step_launches.py)."""
    here = os.path.dirname(os.path.abspath(__file__))
    code = (f"import sys; sys.path.insert(0, {here!r}); import test_verdict_arena as T; T.{call}; "
            "print('FRESH OK')")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=900)
    if "FRESH OK" not in r.stdout:
        raise AssertionError(f"{call} in a fresh process:\n{r.stdout[-3000:]}\n{r.stderr[-6000:]}")


@gpu
def test_a_graphed_decode_step_copies_every_verdict_in_one_copy():
    _in_fresh_process("_every_verdict_in_one_copy()")


def _every_verdict_in_one_copy():
    cp, xs, upd = _setup()
    gp = cp.graphed(update=upd)
    for p in (3, 4, 5, 5, 5, 5, 5, 5, 5):       # past the calls that record output slots
        xs[1].fill_(p)
        gp(xs)
    torch.cuda.synchronize()
    n = 5
    with profile(activities=[ProfilerActivity.CUDA]) as pr:
        for _ in range(n):
            gp(xs)
        torch.cuda.synchronize()
    names = [e.name for e in pr.events() if e.device_type.name == "CUDA"]
    assert not [k for k in names if "CatArrayBatchedCopy" in k or "direct_copy" in k], names
    assert not [k for k in names if "Memset" in k], [k for k in names if "Memset" in k]
    assert sum("Memcpy DtoH" in k for k in names) == n, [k for k in names if "Memcpy" in k]
    xs[0].fill_(1000)                                # an embedding row out of range: refused
    from truestar import ir
    with pytest.raises(ir.IRError, match="out of range"):
        gp(xs)


@gpu
def test_arena_verdicts_give_the_bits_of_fresh_flags(monkeypatch):
    """The graphed step with every verdict in the arena returns the bits of the step with a flag of
    its own per read (FLAG_ARENA 0), call after call, caches included."""
    from truestar.compiler import runtime as RT
    got = []
    for arena in (64, 0):
        monkeypatch.setattr(RT, "FLAG_ARENA", arena)
        cp, xs, upd = _setup()
        f = cp.graphed(update=upd)
        outs = []
        for p in (3, 4, 5, 6, 7, 8):
            xs[1].fill_(p)
            o = f(xs)
            outs.append(o[0].cpu().clone())
        got.append(outs + [t.cpu().clone() for t in xs[2:]])
    for a, b in zip(*got):
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


@gpu
def test_take_rows_writes_a_whole_verdict_into_a_dirty_flag():
    """A one block row copy writes 0 or 1 into the flag it is given whatever the flag held; a read of
    several row blocks zeroes the given flag first."""
    from truestar.compiler import gather_native as GN
    x = torch.randn(300, 64, device="cuda")
    for ix, want in (([4], 0), ([299, -300], 0), ([300], 1)):
        i = torch.tensor(ix, device="cuda")
        flag = torch.full((1,), 7, dtype=torch.int8, device="cuda")
        out, f, _ = GN.gather("index_select", {"dim": 0}, [x, i], "triton", flag=flag)
        assert f is flag and int(f[0]) == want, (ix, int(f[0]))
    many = torch.arange(0, 300, device="cuda").repeat(40)     # 12000 rows: several row blocks
    assert not GN.take_rows_writes_flag(GN._take_rows("index_select", {"dim": 0}, x, [many], None))
    flag = torch.full((1,), 7, dtype=torch.int8, device="cuda")
    out, f, _ = GN.gather("index_select", {"dim": 0}, [x, many], "triton", flag=flag)
    assert int(f[0]) == 0 and torch.equal(out, x[many])
