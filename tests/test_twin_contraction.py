"""Twin contractions (docs/KERNEL_IR.md, 2026-11-28): the gate and up projections of a SwiGLU
decode step, silu(x @ w1.T) * (x @ w3.T), as one kernel that loads the activation once and keeps
one accumulator per weight. Each accumulator is the chain its own kernel runs, so the fused kernel
gives the bits of the two kernel form, for every row count.
"""

import os
import tempfile

import pytest
import torch

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_twin_"))

from truestar import kernel as K  # noqa: E402
from truestar.kernel import Graph, ir  # noqa: E402
from truestar.kernel import triton_backend as tb  # noqa: E402

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def swiglu(N, Kd, dtype="float32", rows=None, t=1, residual=False):
    """silu(x @ w1.T) * (x @ w3.T) on x [M, t, K] (t = 1: a decode step)."""
    g = Graph()
    M = K.sym("M") if rows is None else rows
    x = g.input("x", (M, t, Kd), dtype)
    w1 = g.input("w1", (N, Kd), dtype)
    w3 = g.input("w3", (N, Kd), dtype)
    h1 = x @ g.transpose(w1, 0, 1)
    y = h1 * g.sigmoid(h1) * (x @ g.transpose(w3, 0, 1))
    if residual:
        y = y + g.input("r", (M, t, N), dtype)
    return g.fuse({"y": y})


def two_kernels(N, Kd, dtype="float32"):
    """The same math as two kernels: the up projection stored, then the gate with its epilogue."""
    g = Graph()
    x = g.input("x", (K.sym("M"), 1, Kd), dtype)
    w3 = g.input("w3", (N, Kd), dtype)
    (_, up), = g.fuse({"h3": x @ g.transpose(w3, 0, 1)})
    g = Graph()
    x = g.input("x", (K.sym("M"), 1, Kd), dtype)
    w1 = g.input("w1", (N, Kd), dtype)
    h3 = g.input("h3", (K.sym("M"), 1, N), dtype)
    h1 = x @ g.transpose(w1, 0, 1)
    (_, gate), = g.fuse({"y": h1 * g.sigmoid(h1) * h3})
    return up, gate


def test_a_decode_swiglu_is_one_twin_contraction():
    (_, kern), = swiglu(128, 64)
    p = tb.plan(ir.canonicalize(kern)[0])
    assert p.kind == "contraction" and len(p.twins) == 1 and p.fold and not p.batch
    assert tb._rights(p)[0] != tb._rights(p)[1]
    # a backend without the twin codegen (Metal) refuses it, and the fusion pass then splits
    with pytest.raises(tb.Unschedulable):
        tb.plan(ir.canonicalize(kern)[0], fused=False)
    assert len(swiglu(128, 64, t=1)) == 1
    g_metal = Graph()
    x = g_metal.input("x", (K.sym("M"), 1, 64), "float32")
    w1, w3 = (g_metal.input(n, (128, 64), "float32") for n in ("w1", "w3"))
    h1 = x @ g_metal.transpose(w1, 0, 1)
    assert len(g_metal.fuse({"y": h1 * g_metal.sigmoid(h1) * (x @ g_metal.transpose(w3, 0, 1))},
                            backend="metal")) == 2


def test_only_decode_rows_twin():
    # several tokens per row entry (a prefill imported as [B, T, K]) keeps one kernel per sum
    assert len(swiglu(128, 64, t=7)) == 2
    # different left factors, or different K, are never twins
    g = Graph()
    x = g.input("x", (K.sym("M"), 1, 64), "float32")
    z = g.input("z", (K.sym("M"), 1, 64), "float32")
    w1, w3 = (g.input(n, (128, 64), "float32") for n in ("w1", "w3"))
    assert len(g.fuse({"y": (x @ g.transpose(w1, 0, 1)) * (z @ g.transpose(w3, 0, 1))})) == 2
    g = Graph()
    x = g.input("x", (K.sym("M"), 1, 64), "float32")
    w1, w3 = (g.input(n, (128, 64), "float32") for n in ("w1", "w3"))
    h1, h3 = x @ g.transpose(w1, 0, 1), x @ g.transpose(w3, 0, 1)
    assert len(g.fuse({"y": h1 * h3 * (x @ g.transpose(w1, 0, 1) + 1.0)})) >= 1   # equal sums are one


def test_twin_configs_have_no_split_k_and_fit_two_weights():
    (_, kern), = swiglu(960, 2560)
    p = tb.generate(ir.canonicalize(kern)[0], {"deterministic": True})[1]
    assert p.kchunk == tb.DET_K_CHUNK and len(p.twins) == 1
    with tb.target_limits(58, 101376, 24 << 30):
        for M in (1, 8, 16, 32, 64, 512):
            c = tb.default_config(p, {"s0": M})
            assert c["SPLIT_K"] == 1 and tb.check_config(p, {"s0": M}, c) is None
            if M <= 64:
                assert (c["BK"], c["KTAIL"]) == (64, True)
            # two weight slabs and the activation per stage fit the shared memory budget
            assert (c["BM"] + 2 * c["BN"]) * c["BK"] * 4 * c["num_stages"] <= tb.smem_budget()
            assert "split K" in tb.check_config(p, {"s0": M}, dict(c, SPLIT_K=2))
    q = tb.generate(ir.canonicalize(kern)[0], {})[1]
    for M in (1, 32, 512):
        assert tb.default_config(q, {"s0": M})["SPLIT_K"] == 1
        assert all(c["SPLIT_K"] == 1 for c in tb.candidates(q, {"s0": M}))


@gpu
@pytest.mark.parametrize("dtype,N,Kd,tol", [("float32", 2560, 960, 2e-5), ("float32", 320, 2560, 2e-5),
                                            ("float32", 200, 1000, 2e-5), ("bfloat16", 2560, 960, 4e-2)])
@pytest.mark.parametrize("det", [True, False])
def test_twin_gives_the_bits_of_two_kernels_for_every_row_count(dtype, N, Kd, tol, det):
    dt = getattr(torch, dtype)
    gen = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn(64, 1, Kd, device="cuda", generator=gen).to(dt)
    w1 = (torch.randn(N, Kd, device="cuda", generator=gen) / Kd ** 0.5).to(dt)
    w3 = (torch.randn(N, Kd, device="cuda", generator=gen) / Kd ** 0.5).to(dt)
    (_, kern), = swiglu(N, Kd, dtype)
    f = K.compile(kern, "cuda", deterministic=det, tune=False)
    assert len(f.art.plan.twins) == 1
    up, gate = (K.compile(k, "cuda", deterministic=det, tune=False) for k in two_kernels(N, Kd, dtype))
    h1 = x.double() @ w1.double().T
    ref = h1 * torch.sigmoid(h1) * (x.double() @ w3.double().T)
    alone = f(x=x[:1].contiguous(), w1=w1, w3=w3)
    for M in (1, 2, 4, 5, 8, 16, 17, 32, 33, 64):
        xs = x[:M].contiguous()
        out = f(x=xs, w1=w1, w3=w3)
        assert torch.equal(out, f(x=xs, w1=w1, w3=w3))                     # run to run
        err = ((out.double() - ref[:M]).abs().max() / ref[:M].abs().max()).item()
        assert err < tol, (M, err)
        if det:
            assert torch.equal(out[0], alone[0]), M                        # batch invariant
            if dtype == "float32":
                # the two kernel bits. In 16 bit programs the two kernel form rounds the up
                # projection to 16 bits before the product; the twin multiplies its float32
                # accumulators (as every fused epilogue does), so it is closer to float64
                two = gate(x=xs, w1=w1, h3=up(x=xs, w3=w3))
                assert torch.equal(out, two), M


NORM = ["pow", "mean", "add", "rsqrt", "mul", "mul"]


class Block(torch.nn.Module):
    """One decode step of a pre norm block's projections on x [rows, 1, C]: the RMSNorm feeds a
    query projection and a SwiGLU, whose down projection adds the residual."""

    def __init__(self, C=96, F=200, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        mk = lambda *sh: torch.nn.Parameter(torch.randn(*sh, generator=g, dtype=torch.float64) / sh[-1] ** 0.5)  # noqa: E731
        self.g, self.q, self.w1, self.w3, self.w2 = mk(C) + 1.0, mk(C, C), mk(F, C), mk(F, C), mk(C, F)
        self.g = torch.nn.Parameter(self.g.detach())

    def forward(self, x):
        F = torch.nn.functional
        h = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * self.g
        return F.linear(h, self.q), x + F.linear(F.silu(F.linear(h, self.w1)) * F.linear(h, self.w3), self.w2)


def block_program(C=96, F=200):
    from torch.export import Dim
    from truestar import ir as tir
    m = Block(C, F)
    return m, tir.import_module(m, (torch.zeros(3, 1, C, dtype=torch.float64),),
                                dynamic_shapes=({0: Dim("N", min=1, max=4096)},), name="block")


def kernels(cp):
    return [e for e in cp.report.entries if e["kind"] == "kernel"]


@gpu
def test_the_norm_runs_in_the_prologue_of_its_projections(monkeypatch):
    from truestar.compiler import compile_program
    # by default only the twin is on (the prologue measured slower): the norm is its own kernel
    dflt = compile_program(block_program()[1], "cuda", "float32", deterministic=True)
    assert len(kernels(dflt)) == 4 and NORM in [e["ops"] for e in kernels(dflt)]
    assert ["linear", "silu", "linear", "mul"] in [e["ops"] for e in kernels(dflt)]
    monkeypatch.setenv("TRUESTAR_DECODE_FUSION", "all")
    m, prog = block_program()
    cp = compile_program(prog, "cuda", "float32", deterministic=True)
    ks = kernels(cp)
    # the query projection, the gate and up twin, the down projection: no norm kernel
    assert len(ks) == 3 and all(e["shape"] == "contraction" for e in ks)
    assert sorted(e["ops"] for e in ks) == sorted([NORM + ["linear"], NORM + ["linear", "silu", "linear", "mul"],
                                                   ["linear", "add"]])
    # switched off: the norm is a kernel of its own and the up projection is stored (as before)
    monkeypatch.setenv("TRUESTAR_DECODE_FUSION", "0")
    off = compile_program(block_program()[1], "cuda", "float32", deterministic=True)
    assert len(kernels(off)) == 5 and NORM in [e["ops"] for e in kernels(off)]
    gen = torch.Generator().manual_seed(1)
    x = torch.randn(64, 1, 96, generator=gen, dtype=torch.float64)
    x[5] *= 1e3
    x[6] *= 1e-3
    with torch.no_grad():
        ref = m(x)
    xc = x.float().cuda()
    alone = [cp([xc[i:i + 1].contiguous()]) for i in (0, 5, 31, 63)]
    for rows in (1, 2, 4, 5, 8, 16, 17, 32, 33, 64):
        out = cp([xc[:rows].contiguous()])
        again = cp([xc[:rows].contiguous()])
        base = off([xc[:rows].contiguous()])
        for o, a, b, r in zip(out, again, base, ref):
            assert torch.equal(o, a), rows                                        # run to run
            scale = r[:rows].abs().amax(dim=(1, 2), keepdim=True)
            assert ((o.double().cpu() - r[:rows]).abs() / scale).max().item() < 2e-5, rows    # float64
            assert ((o.double() - b.double()).abs().cpu() / scale).max().item() < 2e-5, rows  # the unfused step
        for j, i in enumerate((0, 5, 31, 63)):
            if i < rows:   # a row alone has the bits of the row inside every bucket
                assert all(torch.equal(o[i], a[0]) for o, a in zip(out, alone[j])), (rows, i)


def test_a_row_statistic_plan_is_only_for_a_decode_step(monkeypatch):
    from truestar import kernel as KK
    monkeypatch.setenv("TRUESTAR_DECODE_FUSION", "all")
    x = KK.buffer("x", (KK.sym("B"), 1, 64))
    w = KK.buffer("w", (128, 64))
    b, t, n, k, j = (KK.axis(nm, sz) for nm, sz in (("b", KK.sym("B")), ("t", 1), ("n", 128), ("k", 64), ("j", 64)))
    stat = ir.rsqrt(ir.reduce_sum(j, x[b, t, j] * x[b, t, j]) / 64.0 + 1e-6)
    kern = KK.kernel("nl", [KK.output("y", (b, t, n), ir.reduce_sum(k, (x[b, t, k] * stat) * w[n, k]))])
    p = tb.plan(ir.canonicalize(kern)[0])
    assert p.kind == "contraction" and len(p.pre) == 1 and p.fold
    with pytest.raises(tb.Unschedulable):
        tb.plan(ir.canonicalize(kern)[0], fused=False)
    src, _ = tb.generate(ir.canonicalize(kern)[0], {"deterministic": True})
    # the statistic: PRE_LANES lanes, folded in pairs by elementwise adds, never a tl.sum
    assert f"pre0 = tl.zeros((BM, {tb.PRE_LANES}), tl.float32)" in src and "tl.sum" not in src
    assert src.count("tl.split(") == tb.PRE_LANES.bit_length() - 1
    # several tokens per row entry: the norm stays a kernel of its own
    x2 = KK.buffer("x", (KK.sym("B"), 7, 64))
    t2 = KK.axis("t", 7)
    stat2 = ir.rsqrt(ir.reduce_sum(j, x2[b, t2, j] * x2[b, t2, j]) / 64.0 + 1e-6)
    kern2 = KK.kernel("nl", [KK.output("y", (b, t2, n), ir.reduce_sum(k, (x2[b, t2, k] * stat2) * w[n, k]))])
    with pytest.raises(tb.Unschedulable):
        tb.plan(ir.canonicalize(kern2)[0])


def test_fusion_switch_values(monkeypatch):
    assert tb.decode_fusion() == frozenset(("twin",))
    for v, want in (("1", {"twin", "norm"}), ("all", {"twin", "norm"}), ("0", set()), ("none", set()),
                    ("twin", {"twin"}), ("norm", {"norm"})):
        monkeypatch.setenv("TRUESTAR_DECODE_FUSION", v)
        assert tb.decode_fusion() == want
    monkeypatch.setenv("TRUESTAR_DECODE_FUSION", "fast")
    with pytest.raises(ValueError, match="TRUESTAR_DECODE_FUSION"):
        tb.decode_fusion()
    monkeypatch.setenv("TRUESTAR_DECODE_FUSION", "0")
    assert len(swiglu(128, 64)) == 2          # no twin: two contractions as before


@gpu
def test_the_serve_step_runs_gate_and_up_as_one_kernel_and_no_norm_kernel(monkeypatch):
    monkeypatch.setenv("TRUESTAR_DECODE_FUSION", "all")
    from truestar.compiler import compile_program
    from truestar.serve import model as M
    prog = M.import_token_step(M.TinyLM(M.config("tiny")))
    cp = compile_program(prog, "cuda", "float32", deterministic=True)
    ops = [e.get("ops") for e in kernels(cp)]
    assert ops.count(NORM + ["linear", "silu", "linear", "mul"]) == 2      # one per layer
    assert NORM not in ops and ops.count(NORM + ["linear"]) == 2 * 3 + 1   # q, k, v per layer and the head
