"""The monitor's row reductions folded into the weight gradient kernel (kernel/triton_backend.py
_plan_rowfold, compiler/lower.py _monitor_rows_in).

Kernel layer: a contraction kernel may also store row reductions over N (a sum or a max) of its
epilogue values. Each tile reduces its block over aligned chunks of RFOLD_CHUNK columns by a fixed
pairwise tree and stores the chunk values; kern_rowfold reduces a row's chunks in order. The values
never depend on the launch config and are checked against float64 like every output. Compiler: the
gradient norm's row sums of squares and the non finite check's row flags of a weight gradient join
the kernel that computes the gradient and applies its update, so the monitor stops reading every
weight gradient back.
"""

from __future__ import annotations

import copy
import os
import tempfile

import pytest
import torch
from torch import nn
from torch.export import Dim

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_kcache_"))

from truestar import ir  # noqa: E402
from truestar import kernel as K  # noqa: E402
from truestar import train as T  # noqa: E402
from truestar.compiler import lower  # noqa: E402
from truestar.kernel import ir as kir  # noqa: E402
from truestar.kernel import triton_backend as tb  # noqa: E402
from truestar.train.compiled import CompiledTrainStep  # noqa: E402


def _has_gpu():
    try:
        import triton  # noqa: F401
        return torch.cuda.is_available() and torch.cuda.device_count() > 0
    except Exception:
        return False


gpu = pytest.mark.skipif(not _has_gpu(), reason="needs CUDA and Triton")


def _bits(t: torch.Tensor) -> bytes:
    return t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


def _fold_kernel(m=48, n=64, k=96, dt="bfloat16"):
    """g = x^T dy (rounded to dt); p2 = p - 0.01 g; the row sums of g^2 and the row flags of g."""
    x, dy = K.Buffer("x", (k, m), dt), K.Buffer("dy", (k, n), dt)
    p = K.Buffer("p", (m, n), "float32")
    i, j, r, j2, j3 = K.axis("i", m), K.axis("j", n), K.axis("r", k), K.axis("j2", n), K.axis("j3", n)
    g = kir.rnd(kir.Reduce("sum", r, x[r, i] * dy[r, j]), dt)

    def g_at(c):
        return kir.rnd(kir.Reduce("sum", r, x[r, i] * dy[r, c]), dt)

    sq = kir.Reduce("sum", j2, g_at(j2) * g_at(j2))
    bad = kir.Reduce("max", j3, K.where(K.abs_(g_at(j3)) > 1e30, 1.0, 0.0)) > 0.5
    return K.kernel("wgrad_rows", [K.output("p2", (i, j), p[i, j] - g * 0.01),
                                   K.output("sq", (i,), sq, "float32"),
                                   K.output("bad", (i,), K.where(bad, 1.0, 0.0), "float32")])


def test_row_reductions_of_the_epilogue_plan_as_one_contraction(monkeypatch):
    """Fails before: a contraction kernel with outputs per row planned as a row reduction, which
    refuses a product (Unschedulable), so each row sum kept a kernel of its own."""
    ck, _, _ = kir.canonicalize(_fold_kernel())
    p = tb.plan(ck)
    assert p.kind == "contraction" and len(p.rfold) == 2
    src, _ = tb.generate(ck, {})
    assert "def kern_rowfold(" in src and src.count("tl.split(") >= 2 * 4
    monkeypatch.setenv("TRUESTAR_ROWFOLD", "0")
    try:
        q = tb.plan(ck)
    except tb.Unschedulable:
        q = None
    assert not getattr(q, "rfold", ())


def test_a_row_reduction_of_another_width_or_a_symbolic_n_is_not_folded():
    x, dy = K.Buffer("x", (32, 16), "bfloat16"), K.Buffer("dy", (32, 40), "bfloat16")
    i, j, r, j2 = K.axis("i", 16), K.axis("j", 40), K.axis("r", 32), K.axis("j2", 40)
    g = kir.Reduce("sum", r, x[r, i] * dy[r, j])
    sq = kir.Reduce("sum", j2, kir.Reduce("sum", r, x[r, i] * dy[r, j2]))
    k = K.kernel("odd", [K.output("g", (i, j), g), K.output("s", (i,), sq)])
    ck, _, _ = kir.canonicalize(k)
    try:
        p = tb.plan(ck)
    except tb.Unschedulable:
        return
    assert not getattr(p, "rfold", ())      # 40 columns: not a whole number of chunks


@gpu
@pytest.mark.parametrize("dt", ["bfloat16", "float16"])
def test_gpu_folded_rows_match_float64_and_never_follow_the_tile(dt):
    """The row outputs are checked against float64 (the first call of each kernel runs it) and have the same
    bits under every tile width the tuner may pick."""
    k = _fold_kernel(m=64, n=256, k=128, dt=dt)
    g0 = torch.Generator().manual_seed(0)
    tdt = getattr(torch, dt)
    ins = {"x": torch.randn(128, 64, generator=g0).to(tdt).cuda(), "dy": torch.randn(128, 256, generator=g0).to(tdt).cuda(),
           "p": torch.randn(64, 256, generator=g0).cuda()}
    outs = []
    for bn in (16, 32, 64, 128):
        ck = K.compile(k, "cuda", tune=False)       # the first call runs the float64 check
        ck.force_config = dict(BM=32, BN=bn, BK=32, GROUP=8, num_warps=4, num_stages=2, KTAIL=True, SPLIT_K=1)
        outs.append(ck(**ins))
    gref = (ins["x"].double().T @ ins["dy"].double()).to(tdt).double()
    sq = (gref * gref).sum(1)
    for o in outs:
        # each product is rounded to dt from its float32 sum, the reference from float64: one ulp of dt apart
        assert torch.allclose(o["sq"].double().cpu(), sq.cpu(), rtol=2 * torch.finfo(tdt).eps, atol=0)
        assert torch.equal(o["bad"].cpu(), torch.zeros(64))
        assert _bits(o["sq"]) == _bits(outs[0]["sq"])
        assert _bits(o["p2"]) == _bits(outs[0]["p2"])


def _mlp():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 16)).eval()


def _step(opt):
    model = _mlp()
    prog = ir.import_module(copy.deepcopy(model), (torch.randn(2, 32),), dynamic_shapes=({0: Dim("B", max=128)},))
    o = T.SGD(1e-2, momentum=0.9) if opt == "sgd" else T.AdamW(1e-2, weight_decay=0.01)
    return T.build_train_step(prog, T.CrossEntropy(), o, params=model, amp=T.AutocastPolicy.cuda(torch.bfloat16))


def _folded(cp):
    return [s for _, s in cp.plan.all_steps()
            if getattr(getattr(getattr(getattr(s, "ck", None), "art", None), "plan", None), "rfold", ())]


@gpu
@pytest.mark.parametrize("opt", ["sgd", "adamw"])
def test_gpu_monitor_rows_join_the_weight_gradient_kernel(opt, monkeypatch):
    """Fails before: no kernel of the step held folded row reductions and the monitor read each
    weight gradient back in kernels of its own. After: fewer kernels, every kernel checked against
    float64 on every call, the same params and slots bit for bit (the update never reads the
    monitor), the same flag, and a gradient norm within float32 rounding of the unfolded one;
    a CUDA graph replay gives the bits of the plain calls."""
    torch.backends.cuda.matmul.allow_tf32 = False
    monkeypatch.setattr(lower, "RFOLD_MIN_ELEMS", 0)      # the 64 x 64 weights of this step fold too
    monkeypatch.setenv("TRUESTAR_ROWFOLD", "0")
    off = CompiledTrainStep(_step(opt), "cuda", "float32")
    monkeypatch.delenv("TRUESTAR_ROWFOLD")
    on = CompiledTrainStep(_step(opt), "cuda", "float32", verify="all")
    graph = CompiledTrainStep(_step(opt), "cuda", "float32", graph=True, warmup=2)
    assert not _folded(off.cp)
    assert len(_folded(on.cp)) >= 1
    assert on.cp.num_kernels < off.cp.num_kernels
    runs = []
    for cs in (off, on, graph):
        heads = []
        for q in range(5):
            g0 = torch.Generator().manual_seed(q)
            x, y = torch.randn(16, 32, generator=g0).cuda(), torch.randint(0, 16, (16,), generator=g0).cuda()
            heads.append([t.detach().clone() for t in cs(x, y, lr=1e-2)])
        runs.append((heads, {n: _bits(t) for n, t in cs.carried_state().items()}))
    (ha, sa), (hb, sb), (hc, sc) = runs
    assert sa == sb == sc
    for a, b, c in zip(ha, hb, hc):
        assert _bits(a[0]) == _bits(b[0]) == _bits(c[0])            # the loss
        assert _bits(a[2]) == _bits(b[2]) == _bits(c[2])            # the non finite flag
        assert _bits(b[1]) == _bits(c[1])                           # the norm: plain and graph
        assert torch.allclose(a[1].double(), b[1].double(), rtol=1e-6, atol=0)


@gpu
def test_gpu_a_gradient_below_the_fold_size_keeps_its_own_row_kernels():
    """Fails before the size rule: the 64 x 64 weights of the small step folded (one program along
    K). After: below RFOLD_MIN_ELEMS nothing folds and the kernels are those of TRUESTAR_ROWFOLD=0."""
    on = CompiledTrainStep(_step("sgd"), "cuda", "float32")
    assert lower.RFOLD_MIN_ELEMS > 64 * 64 and not _folded(on.cp)


class _Check:
    """CompiledKernel's float64 check alone (no compile, no launch), on CPU tensors."""
    from truestar.kernel import compiler as _kc
    check = _kc.CompiledKernel.check
    _check_on = _kc.CompiledKernel._check_on
    tolerances = _kc.CompiledKernel.tolerances

    def __init__(self, k):
        self.kernel, self.backend, self.opts = k, "triton", {}
        self._chk_cfg = {"SPLIT_K": 1}


def _stored_case(m=48, n=64, k=128):
    """The fused kernel with the gradient also stored (another reader needs it): g, the update, the
    row sums of g^2; float32 outputs a correct kernel gives."""
    x, dy = K.Buffer("x", (k, m), "float32"), K.Buffer("dy", (k, n), "float32")
    p = K.Buffer("p", (m, n), "float32")
    i, j, r, j2 = K.axis("i", m), K.axis("j", n), K.axis("r", k), K.axis("j2", n)
    g = kir.Reduce("sum", r, x[r, i] * dy[r, j])
    g2 = kir.Reduce("sum", r, x[r, i] * dy[r, j2])
    kern = K.kernel("wgrad_rows_g", [K.output("g", (i, j), g), K.output("p2", (i, j), p[i, j] - g * 0.01),
                                     K.output("sq", (i,), kir.Reduce("sum", j2, g2 * g2))])
    kern.wgrad_update = True
    g0 = torch.Generator().manual_seed(0)
    ins = {"x": torch.randn(k, m, generator=g0), "dy": torch.randn(k, n, generator=g0), "p": torch.randn(m, n, generator=g0)}
    gv = ins["x"].t() @ ins["dy"]
    return kern, ins, {"g": gv, "p2": ins["p"] - gv * 0.01, "sq": (gv * gv).sum(1)}


def test_the_folded_rows_are_checked_on_the_stored_product():
    """Fails before: a row reduction of the product made split_product_epilogue give up (None), so
    the kernel was checked as one float64 formula. After: the rows join the epilogue half and read
    the stored product, as the separate row kernel loaded it."""
    from truestar.kernel import verify
    kern, _, _ = _stored_case()
    pk, ek, pname, bname = verify.split_product_epilogue(kern)
    assert [o.name for o in pk.outputs] == ["g"] and sorted(o.name for o in ek.outputs) == ["p2", "sq"]
    assert bname in {b.name for b in ek.inputs} and {"x", "dy"}.isdisjoint(b.name for b in ek.inputs)


@pytest.mark.parametrize("off", [0.01, 0.03])
def test_a_folded_row_sum_1_or_3_percent_off_is_refused(off):
    """The check passes the correct outputs and refuses a row sum 1% or 3% off at one row."""
    from truestar.kernel.verify import KernelMismatchError
    kern, ins, outs = _stored_case()
    _Check(kern).check(ins, outs)
    bad = outs["sq"].clone()
    bad[5] *= 1 + off
    with pytest.raises(KernelMismatchError, match=r"output sq"):
        _Check(kern).check(ins, dict(outs, sq=bad))
