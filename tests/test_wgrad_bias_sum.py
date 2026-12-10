"""A linear layer's bias gradient in the kernel of its weight gradient.

The bias gradient is the column sum of the output gradient G over the rows, and the weight gradient
G^T X walks the same G over the same rows as its K. A contraction kernel may store row sums of its
left factor (triton_backend._plan_rowsums): each is the left factor's product with a block of ones,
the same tensor core steps over K, in the same order, as the product's own chain, run by programs
of their own after the product's tiles. The lowering (lower._bias_sums_in) joins the bias sum to
its weight gradient's kernel, so the column sum no longer reads G again in launches of its own.

Kernel layer: the plan, the row sum's value against float64, its bits for every launch config the
tuner may pick, and the product's bits unchanged. Compiler: the gradient rule sums the [out, rows]
view the product reads; a CUDA AMP step stores each bias gradient from its weight gradient's kernel
and passes every float64 check.
"""

from __future__ import annotations

import copy
import os
import tempfile

import pytest
import torch
from torch import nn

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_wgradbias_"))

from truestar import kernel as K  # noqa: E402
from truestar.kernel import ir as kir  # noqa: E402
from truestar.kernel import triton_backend as tb  # noqa: E402
from truestar.kernel import verify  # noqa: E402

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def wgrad_bias(out_f, in_f, rows, dt="bfloat16", with_sum=True):
    """dw = g^T x over the rows (g as [out, rows], the view grad_rules._linear builds), and
    db = the sum of g's rows: a weight and a bias gradient of one linear layer."""
    g = kir.buffer("g", [out_f, rows], dt)
    x = kir.buffer("x", [rows, in_f], dt)
    o, i, r, s = kir.axis("o", out_f), kir.axis("i", in_f), kir.axis("r", rows), kir.axis("s", rows)
    outs = [kir.output("dw", [o, i], kir.reduce_sum(r, kir.Load(g, [o, r]) * kir.Load(x, [r, i])), "float32")]
    if with_sum:
        outs.append(kir.output("db", [o], kir.reduce_sum(s, kir.Load(g, [o, s])), dt))
    return kir.kernel("wgrad_bias", outs)


def test_a_contraction_plans_the_row_sum_of_its_left_factor():
    """Before: outputs over other axes than the product's sent the kernel to the row plan, which
    refused it (Unschedulable), so the bias sum kept kernels of its own."""
    ck = kir.canonicalize(wgrad_bias(96, 64, 512))[0]
    p = tb.plan(ck)
    assert p.kind == "contraction" and len(p.rsums) == 1
    src, _ = tb.generate(ck, {})
    assert "if pid >= num_m * num_n:" in src and f"(BK, {tb.RSUM_LANES}), 1.0" in src
    # every launch config the tuner may time runs one program along K
    env = {}
    assert tb.default_config(p, env)["SPLIT_K"] == 1
    assert all(tb.check_config(p, env, c) is None for c in tb.candidates(p, env))
    assert tb.check_config(p, env, dict(tb.default_config(p, env), SPLIT_K=2)) is not None


def test_only_a_plain_sum_of_the_left_factor_joins(monkeypatch):
    """A sum of the right factor, a sum of a function of the left factor, float32 operands and
    TRUESTAR_ROWSUMS=0 leave the kernel to the row plan."""
    out_f, in_f, rows = 96, 64, 512
    g = kir.buffer("g", [out_f, rows], "bfloat16")
    x = kir.buffer("x", [rows, in_f], "bfloat16")
    o, i, r, s = kir.axis("o", out_f), kir.axis("i", in_f), kir.axis("r", rows), kir.axis("s", rows)
    dw = kir.output("dw", [o, i], kir.reduce_sum(r, kir.Load(g, [o, r]) * kir.Load(x, [r, i])), "float32")
    sq = kir.output("db", [o], kir.reduce_sum(s, kir.Load(g, [o, s]) * kir.Load(g, [o, s])), "bfloat16")
    for k in (kir.kernel("sq", [dw, sq]), wgrad_bias(out_f, in_f, rows, "float32")):
        with pytest.raises(tb.Unschedulable):
            tb.plan(kir.canonicalize(k)[0])
    monkeypatch.setenv("TRUESTAR_ROWSUMS", "0")
    with pytest.raises(tb.Unschedulable):
        tb.plan(kir.canonicalize(wgrad_bias(out_f, in_f, rows))[0])


def test_the_check_keeps_the_row_sum_with_the_product():
    """A fused update kernel is checked in two halves (verify.split_product_epilogue). Before: a
    second reduction output made it None, so the update was checked against one float64 formula
    that recomputes the product (the AdamW false refusal of 2026-11)."""
    k = wgrad_bias(48, 40, 64, "float32")
    dw, db = k.outputs
    v = kir.buffer("v", [dw.axes[0].size, dw.axes[1].size], "float32")
    v2 = kir.Load(v, list(dw.axes)) * 0.9 + dw.expr * 0.1
    k2 = kir.kernel("upd", [dw, db, kir.output("v2", list(dw.axes), v2, "float32")])
    pk, ek, pname, _ = verify.split_product_epilogue(k2)
    assert pname == "dw" and [o.name for o in pk.outputs] == ["dw", "db"] and [o.name for o in ek.outputs] == ["v2"]
    assert verify.split_product_epilogue(k) is None     # nothing to split off


def _two(r):
    """(dw, db) of a launch: a kernel with several outputs returns them by name."""
    return (r["dw"], r["db"]) if isinstance(r, dict) else tuple(r)


def _one(r):
    return r["dw"] if isinstance(r, dict) else r


def _ins(out_f, in_f, rows, dt, seed=0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    d = getattr(torch, dt)
    g2 = torch.randn(rows, out_f, device="cuda", generator=gen).to(d)
    return {"g": g2.t(), "x": torch.randn(rows, in_f, device="cuda", generator=gen).to(d)}


@gpu
@pytest.mark.parametrize("dt", ["bfloat16", "float16"])
@pytest.mark.parametrize("out_f,in_f,rows,det", [(200, 96, 1000, False), (256, 128, 2048, True),
                                                 (192, 64, 4096, False)])
def test_gpu_row_sum_value_bits_and_the_products_bits(dt, out_f, in_f, rows, det):
    """The row sum is within one 16 bit rounding of the float64 sum plus float32 accumulation over
    K; its bits are the same for every launch config the tuner may pick (order free tiles, every
    K block of a full slab chain); the product's bits are those of
    the kernel without the row sum. Rows 1000: a masked tail slab; 2048 deterministic: K chunks;
    out 200: a partial row block."""
    ins = _ins(out_f, in_f, rows, dt)
    ck = K.compile(wgrad_bias(out_f, in_f, rows, dt), "cuda", tune=False, deterministic=det)
    alone = K.compile(wgrad_bias(out_f, in_f, rows, dt, with_sum=False), "cuda", tune=False, deterministic=det)
    assert ck.art.plan.rsums
    dw, db = _two(ck(**ins))
    assert torch.equal(dw, _one(alone(**ins)))
    g64 = ins["g"].double()
    exact = g64.sum(1)
    mag = g64.abs().sum(1)
    err = (db.double() - exact).abs()
    assert bool((err <= 2.0 ** -8 * exact.abs() + rows * 2.0 ** -24 * mag + 1e-30).all()), float((err / mag).max())
    p = ck.art.plan
    env = next(iter(ck._fast.values())).env
    cands = tb.order_candidates(p, env) + [c for c in tb.candidates(p, env) if tb.same_order(p, env, tb.default_config(p, env), c)]
    assert len(cands) >= 2
    for c in cands:
        dw2, db2 = _two(K.compile(wgrad_bias(out_f, in_f, rows, dt), "cuda", _config=c, deterministic=det)(**ins))
        assert torch.equal(db2, db) and torch.equal(dw2, dw), c


class Proj(nn.Module):
    def __init__(self):
        super().__init__()
        self.a, self.b = nn.Linear(64, 192), nn.Linear(192, 64)

    def forward(self, x):
        return self.b(torch.relu(self.a(x)))


def _step(opt, dt, monkeypatch, skip=False):
    from torch.export import Dim
    from truestar import ir, train as T
    from truestar.train.compiled import CompiledTrainStep
    if skip:
        monkeypatch.setenv("TRUESTAR_FUSE_SKIP", "wgradbias")
    else:
        monkeypatch.delenv("TRUESTAR_FUSE_SKIP", raising=False)
    torch.manual_seed(0)
    m = Proj()
    ex = torch.randn(4, 32, 64)
    prog = ir.import_module(copy.deepcopy(m).eval(), (ex,), dynamic_shapes=({0: Dim("B", max=64)},))
    o = T.SGD(1e-2, momentum=0.9) if opt == "sgd" else T.AdamW(1e-3, weight_decay=0.01)
    st = T.build_train_step(prog, T.MSE(), o, params=m, amp=T.AutocastPolicy.cuda(dt))
    return CompiledTrainStep(st, "cuda", verify="all")


def _fused_bias_kernels(cs):
    out = []
    for _, s in cs.cp.plan.all_steps():
        ck = getattr(s, "ck", None)
        p = getattr(getattr(ck, "art", None), "plan", None)
        if p is not None and getattr(p, "rsums", ()):
            out.append(s.name)
    return out


@gpu
@pytest.mark.parametrize("opt", ["sgd", "adamw"])
def test_gpu_amp_step_stores_each_bias_gradient_from_its_weight_gradient_kernel(opt, monkeypatch):
    """Before: no kernel of the step had row sums (each bias sum ran on its own). After: both
    linear layers' bias gradients come from their weight gradient kernels, every float64 check
    passes (verify=all), and the losses follow the step with the sums apart."""
    gen = torch.Generator().manual_seed(1)
    batches = [(torch.randn(8, 32, 64, generator=gen).cuda(), torch.randn(8, 32, 64, generator=gen).cuda())
               for _ in range(3)]
    cs = _step(opt, torch.bfloat16, monkeypatch)
    lf = [float(cs(x, y, lr=1e-2)[0]) for x, y in batches]
    assert len(_fused_bias_kernels(cs)) == 2, _fused_bias_kernels(cs)
    cs2 = _step(opt, torch.bfloat16, monkeypatch, skip=True)
    la = [float(cs2(x, y, lr=1e-2)[0]) for x, y in batches]
    assert not _fused_bias_kernels(cs2)
    assert lf[0] == la[0]
    for a, b in zip(lf, la):
        assert abs(a - b) <= 1e-2 * abs(b)
