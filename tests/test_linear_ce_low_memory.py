"""The small head workspace of a program compiled with a memory budget (compiler/fused_ce.py
_work_rows and _dw_fold, compiler/runtime.py _low_memory_steps): the logits of LOW_WORK_ROWS rows at a
time and the weight gradient's split chunks added as they come. Every bit stays the one the block
gives; the planned and the measured peak drop by the logits block and the split partials."""

from __future__ import annotations

import copy

import pytest
import torch
import torch.nn as nn

from truestar.compiler import fused_ce as CE

F32 = torch.float32
SM80 = torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 0)
gpu80 = pytest.mark.skipif(not SM80, reason="needs CUDA sm_80 or newer: Lumen's strict float32 GEMM takes the "
                                            "products there (below it Lumen refuses, TS1600)")
MiB = 2 ** 20


def _meta(*shape):
    return torch.empty(shape, dtype=F32, device="meta")


def _data(n, c, d, seed, bias=False):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, d, generator=g)
    w = torch.randn(c, d, generator=g) * 0.5
    b = torch.randn(c, generator=g) if bias else None
    t = torch.randint(0, c, (n,), generator=g)
    t[0] = -100
    t[n // 2] = -100
    return x, w, b, t


def _bits(t):
    return t.contiguous().view(torch.int32)


def _same(a, e):
    """Equal bit for bit (a float compares its bits, so -0.0 and +0.0 differ)."""
    if a.dtype != e.dtype or a.shape != e.shape:
        return False
    if a.dtype in (torch.float32, torch.int32):
        return torch.equal(_bits(a), _bits(e))
    return torch.equal(a, e)


def test_the_small_workspace_is_taken_only_where_every_bit_stays(monkeypatch):
    """_work_rows: the block without a request, off the strict float32 Lumen path, with a bias (its
    gradient sums the block's rows on Triton), for a request that is not a whole number of split
    chunks, or where the block is no larger than the request; else the request."""
    monkeypatch.setattr(CE, "WORK_ELEMENTS", 1024 * 1024)            # blocks of 1024 rows at 1024 classes
    x, w = _meta(2600, 64), _meta(1024, 64)
    assert CE._work_rows(x, w, None, True, True, None) == 1024
    assert CE._work_rows(x, w, None, True, True, 256) == 256
    assert CE._work_rows(x, w, None, True, False, 256) == 1024
    assert CE._work_rows(x, w, _meta(1024), True, True, 256) == 1024
    assert CE._work_rows(x, w, None, True, True, 384) == 1024
    assert CE._work_rows(x, w, _meta(1024), False, True, 384) == 384  # no gradient: the rows are their own
    assert CE._work_rows(_meta(200, 64), w, None, True, True, 256) == 200
    assert CE._work_rows(_meta(2602, 64), w, None, True, True, 256) == 1024   # a last block Lumen refuses (K % 4)


def test_the_plan_of_the_small_workspace_drops_the_logits_block_and_the_split_partials(monkeypatch):
    """linear_workspace_bytes with work_rows: one LOW_WORK_ROWS block of logits and no split partials; a
    later block of more than one chunk adds one [classes, features] buffer."""
    from truestar.lumen.gemm_f32 import SPLIT_KM
    c, d = 8192, 512
    block = CE.block_rows(c)
    one = dict(grads=True, cublas=True)
    full = CE.linear_workspace_bytes(_meta(2044, d), _meta(c, d), **one)
    low = CE.linear_workspace_bytes(_meta(2044, d), _meta(c, d), **one, work_rows=CE.LOW_WORK_ROWS)
    assert full[0] == 2044 * c * 4 and full[-1] == -(-2044 // SPLIT_KM) * c * d * 4
    assert low == [CE.LOW_WORK_ROWS * c * 4, 2044 * 4]
    two = CE.linear_workspace_bytes(_meta(block + 600, d), _meta(c, d), **one, work_rows=CE.LOW_WORK_ROWS)
    assert two == [CE.LOW_WORK_ROWS * c * 4, (block + 600) * 4, c * d * 4]
    tail = CE.linear_workspace_bytes(_meta(block + 200, d), _meta(c, d), **one, work_rows=CE.LOW_WORK_ROWS)
    assert tail == [CE.LOW_WORK_ROWS * c * 4, (block + 200) * 4]     # a one chunk block adds dw in its epilogue


@gpu80
@pytest.mark.parametrize("n", [1020, 2300, 2600, 4])
def test_gpu_the_small_workspace_gives_the_bits_of_the_block(n, monkeypatch):
    """loss, dx and dw with work_rows=LOW_WORK_ROWS are the block's bits: one block of 4 split chunks
    (1020 rows), a later block of one chunk (2300: 1024, 1024, 252 rows) and of 3 chunks (2600: 1024,
    1024, 552), and a batch smaller than the request (4 rows). The fold really runs: it launches one
    Lumen product per chunk, and the call's peak is lower by the logits block and the split partials."""
    from truestar.lumen import gemm_f32
    torch.backends.cuda.matmul.allow_tf32 = False
    monkeypatch.setattr(CE, "WORK_ELEMENTS", 1024 * 1024)
    c, d = 1024, 64
    x, w, b, t = _data(n, c, d, seed=n)
    args = (x.cuda(), w.cuda(), None, t.cuda(), "mean", -100)
    full = CE.linear_cross_entropy(*args, grads=True, cublas=True)
    CE.linear_cross_entropy(*args, grads=True, cublas=True, work_rows=CE.LOW_WORK_ROWS)   # tuned: no timing scratch below
    torch.cuda.synchronize()
    peaks = {}
    for k, wr in (("full", None), ("low", CE.LOW_WORK_ROWS)):
        torch.cuda.synchronize()
        b0 = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        l0 = gemm_f32.stats["launches"]
        got = CE.linear_cross_entropy(*args, grads=True, cublas=True, work_rows=wr)
        torch.cuda.synchronize()
        peaks[k] = (torch.cuda.max_memory_allocated() - b0, gemm_f32.stats["launches"] - l0)
        assert len(got) == len(full)
        for a, e in zip(got, full):
            assert _same(a, e), k
    rows = min(n, 1024)
    if n <= CE.LOW_WORK_ROWS:
        assert peaks["low"] == peaks["full"]
        return
    blocks = [min(n, lo + rows) - lo for lo in range(0, n, rows)]
    chunks = sum(-(-m // 256) for m in blocks)
    assert peaks["low"][1] == 3 * chunks                   # logits, dx and one weight gradient chunk per 256 rows
    saved = (rows - 256) * c * 4 + (-(-rows // 256)) * c * d * 4 - (c * d * 4 if any(m > 256 for m in blocks[1:]) else 0)
    assert peaks["full"][0] - peaks["low"][0] >= saved - 64 * 1024


@gpu80
def test_gpu_a_budget_step_takes_the_small_workspace_with_the_same_bits(monkeypatch):
    """A training step compiled with memory_budget="min" (the A2 rows' recompute side) marks its head
    step with work_rows; its outputs equal, bit for bit, those of the same step compiled without a
    budget, and its planned peak, which its measured peak does not pass, is below the plain step's
    plan."""
    from truestar import ir
    from truestar import train as T
    from truestar.compiler import compile_program
    from truestar.compiler.runtime import IndexStep
    torch.backends.cuda.matmul.allow_tf32 = False
    monkeypatch.setattr(CE, "WORK_ELEMENTS", 1024 * 512)              # blocks of 512 rows: 2 blocks of 2 chunks
    torch.manual_seed(0)

    class LM(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(1024, 64)
            self.mid = nn.Linear(64, 64)
            self.head = nn.Linear(64, 1024, bias=False)

        def forward(self, idx):
            return self.head(torch.tanh(self.mid(self.emb(idx))))

    m = LM().eval()
    tok = torch.randint(0, 1024, (4, 257), generator=torch.Generator().manual_seed(3))
    prog = ir.import_module(copy.deepcopy(m), (tok,), name="lm_low_ws")
    st = T.build_train_step(prog, T.CausalLM(), T.AdamW(1e-3, weight_decay=0.01), params=m, monitor=False)
    assert any(n.op == "linear_cross_entropy" for n in st.program.nodes)
    base = []
    for v in st.program.inputs:
        if v.name in st.initial:
            tt = st.initial[v.name].clone()
            base.append(tt.to("cuda", F32) if tt.is_floating_point() else tt.cuda())
        elif v.name == "lr":
            base.append(torch.tensor(1e-3, dtype=F32, device="cuda"))
        else:
            base.append(tok.cuda())
    plain = compile_program(st.program, "cuda", "float32", graphs="off", accept_ill_conditioned=True)
    low = compile_program(st.program, "cuda", "float32", graphs="off", accept_ill_conditioned=True,
                          memory_budget="min", recompute=True, memory_dims={})
    heads = [s for s in low.plan.steps if isinstance(s, IndexStep) and s.node.op == "linear_cross_entropy"]
    assert heads and all(s.attrs.get("work_rows") == CE.LOW_WORK_ROWS for s in heads)
    assert not any(s.attrs.get("work_rows") for s in plain.plan.steps if isinstance(s, IndexStep))
    want = plain([t.clone() for t in base], donate=True)
    got = low([t.clone() for t in base], donate=True)
    assert len(got) == len(want)
    for a, e in zip(got, want):
        assert _same(a, e)
    p_plain = plain.memory_plan([t for t in base], donate=True).peak_bytes
    p_low = low.memory_plan([t for t in base], donate=True).peak_bytes
    ins = [t.clone() for t in base]
    torch.cuda.synchronize()
    b0 = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    out = low(ins, donate=True)
    torch.cuda.synchronize()
    measured = torch.cuda.max_memory_allocated() - b0
    del out
    assert measured <= p_low + 64 * 1024, f"the call peaks {measured - p_low} bytes over its plan"
    assert p_low < p_plain, (p_low, p_plain)
