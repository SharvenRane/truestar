"""Fewer and faster small kernels in a training step (docs/history/COMPILER_LOG.md "View fusion", docs/KERNEL_IR.md 6a).

* tile geometry: pointwise programs of 512 elements; a short row reduction written out term by term
  in a fixed order;
* the kernel IR's ``rnd``: a rounding to 16 bits inside a kernel, the same as a store and a load;
* view fusion: ``slice``, ``reshape``, ``permute`` and ``expand`` of an inlined elementwise value and
  the operands of ``cat`` are index maps inside their reader; a value stored only to round it is
  computed, and rounded, inside its reader;
* row outputs: a row statistic is stored by the row reduction kernel that reads the same rows (an
  RMSNorm's mean of squares, a gradient's row sums and row flags from the optimizer update).

Every fused plan is compared bit for bit with the plan that has the fusion off (GPU), and runs the
float64 checks of every compiled program.
"""

from __future__ import annotations

import copy
import os
import tempfile

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.export import Dim

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_kcache_"))

from truestar import ir  # noqa: E402
from truestar import kernel as K  # noqa: E402
from truestar import train as T  # noqa: E402
from truestar.compiler import compile_program  # noqa: E402
from truestar.compiler import lower as LW  # noqa: E402
from truestar.compiler import memory as M  # noqa: E402
from truestar.compiler import runtime as R  # noqa: E402
from truestar.compiler.coverage_rules import lower_composites  # noqa: E402
from truestar.kernel import compiler as kcompiler  # noqa: E402
from truestar.kernel import ir as kir  # noqa: E402
from truestar.kernel import reference  # noqa: E402
from truestar.kernel import triton_backend as tb  # noqa: E402
from truestar.kernel import verify as kverify  # noqa: E402
from truestar.train.compiled import CompiledTrainStep  # noqa: E402


def _has_gpu():
    try:
        import triton  # noqa: F401
        return torch.cuda.is_available() and torch.cuda.device_count() > 0
    except Exception:
        return False


CUDA = _has_gpu()
gpu = pytest.mark.skipif(not CUDA, reason="needs CUDA and Triton")
OFF = {"VIEW_FUSION": "0", "ROW_OUTPUTS": "0",
       "WGRAD_UPDATE": "0"}   # the update inside the weight gradient kernel (compiler/lower.py)
ROWS = {"TRUESTAR_ROW_FUSION": "1"}     # the parts that reorder a row reduction (Lowering.REORDERING), opt in
_KEYS = list(ROWS) + ["TRUESTAR_FUSE_SKIP"]
# module flags of compiler/lower.py ("1" by default; environment switches until 0.7): an ``env`` of
# _specs and _run may name them next to TRUESTAR_ switches
FLAGS = ("VIEW_FUSION", "ROW_OUTPUTS", "WGRAD_UPDATE", "MULTI_OUTPUT")


def _set(env):
    """Every key of _KEYS unset and every flag at its default, then ``env``; what to restore."""
    saved = ({k: os.environ.get(k) for k in _KEYS}, {k: getattr(LW, k) for k in FLAGS})
    for k in _KEYS:
        os.environ.pop(k, None)
    for k in FLAGS:
        setattr(LW, k, "1")
    for k, v in env.items():
        if k in FLAGS:
            setattr(LW, k, v)
        else:
            os.environ[k] = v
    return saved


def _restore(saved):
    env, flags = saved
    for k, v in env.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    for k, v in flags.items():
        setattr(LW, k, v)


def _bits(t: torch.Tensor) -> bytes:
    t = t.detach().cpu().contiguous()
    if t.dtype in (torch.bfloat16, torch.float16):
        t = t.view(torch.int16)         # NumPy has no bfloat16
    elif t.dtype == torch.bool:
        t = t.to(torch.uint8)
    return t.reshape(-1).numpy().tobytes()


def _axes(tag, shape):
    return tuple(K.axis(f"{tag}{i}", s) for i, s in enumerate(shape))


def _plan(k):
    return tb.plan(kir.canonicalize(k)[0])


# ----------------------------------------------------------------------------- tile geometry


def _pointwise(shape, dt="bfloat16"):
    ax = _axes("o", shape)
    a, b = K.buffer("a", shape, dt), K.buffer("b", shape, dt)
    return K.kernel("mul", [K.output("y", ax, kir.Load(a, ax) * kir.Load(b, ax), dt)])


def test_pointwise_programs_take_512_elements_two_per_thread():
    """4096 elements with 8 warps put 16 elements on every thread, about three times slower than
    two per thread on tensors that fit the cache (measured, triton_backend.POINTWISE_ELEMS)."""
    assert tb.POINTWISE_ELEMS == 512
    for shape, want in (((8, 256, 1408), dict(BR=1, BC=512, num_warps=8)),
                        ((8, 8, 256, 64), dict(BR=8, BC=64, num_warps=8)),
                        ((4096, 512), dict(BR=1, BC=512, num_warps=8)),
                        ((3, 100), dict(BR=4, BC=128, num_warps=8)), ((1, 100), dict(BR=1, BC=128, num_warps=4))):
        p = _plan(_pointwise(shape))
        cfg = tb.default_config(p, {})
        assert cfg == want, (shape, cfg)
        assert cfg["BR"] * cfg["BC"] <= 64 * cfg["num_warps"]          # at most two elements per thread
        assert tb.check_config(p, {}, cfg) is None
        cands = tb.candidates(p, {})
        assert cands[0] == cfg and all(tb.check_config(p, {}, c) is None for c in cands)
    # a symbolic row count still does not move BR
    B = K.sym("B")
    x = K.buffer("x", (B, 64))
    i, j = K.axis("i", B), K.axis("j", 64)
    p = _plan(K.kernel("p", [K.output("y", (i, j), K.tanh(x[i, j]))]))
    assert {tb.default_config(p, {"s0": b})["BR"] for b in (1, 7, 4096)} == {8}


def _sum_mid(shape, axis, dt, op="sum"):
    out_shape = shape[:axis] + shape[axis + 1:]
    ax = _axes("o", out_shape)
    r = K.axis("r", shape[axis])
    a = K.buffer("a", shape, dt)
    return K.kernel("s", [K.output("y", ax, kir.Reduce(op, r, kir.Load(a, ax[:axis] + (r,) + ax[axis:])), dt)])


def test_short_reduction_is_written_out_in_a_fixed_order():
    """A sum over at most 8 static terms with one value per row is unrolled: no block reduction (its
    order followed BR and the warps), a pointwise layout, and a launch config that cannot change
    the bits."""
    assert tb.UNROLL_MAX == kcompiler.UNROLL_KEY_MAX == 8
    k = _sum_mid((8, 2, 4, 256, 64), 2, "float32")
    ck = kir.canonicalize(k)[0]
    p = tb.plan(ck)
    assert tb.unrolled(p) and tb.config_kind(p, {}) == "tile_single"
    assert tb.default_config(p, {}) == dict(BR=512, num_warps=8)
    assert not tb.bits_follow_config(p, {})
    assert all(tb.check_config(p, {}, c) is None for c in tb.candidates(p, {}))
    src, _ = tb.generate(ck, {})
    single = src.split("def kern_loop")[0]
    assert "tl.sum(" not in single and single.count("tl.full((1, 1)") == 4
    # 9 terms, a symbolic length, a row output along the reduced size, an order free sum: not unrolled
    assert not tb.unrolled(_plan(_sum_mid((8, 9, 64), 1, "float32")))
    assert not tb.unrolled(_plan(_sum_mid((8, K.sym("N"), 64), 1, "float32")))
    ax = _axes("o", (16, 4))
    x = K.buffer("x", (16, 4))
    soft = K.kernel("soft", [K.output("y", ax, K.softmax_weight(x[ax[0], ax[1]], over=ax[1]))])
    assert not tb.unrolled(_plan(soft))
    osum = kir.Kernel("s", [kir.Output(o.name, o.axes, kir.to_order_free(o.expr), o.dtype) for o in k.outputs])
    assert not tb.unrolled(_plan(osum))
    # the cache key of such a kernel differs from the one of the block reduction generated before
    assert "unroll=v" in kcompiler._key_text(ck, "triton", {})
    assert "unroll=v" not in kcompiler._key_text(kir.canonicalize(_sum_mid((8, 64, 3), 1, "float32"))[0], "triton", {})


@gpu
@pytest.mark.parametrize("dt", ["float32", "bfloat16"])
@pytest.mark.parametrize("shape,axis", [((8, 2, 4, 256, 64), 2), ((5, 3, 7), 1), ((6, 8), 1), ((4, 1, 9), 1)])
def test_unrolled_sum_is_the_sequential_sum_for_every_config_cuda(dt, shape, axis):
    k = _sum_mid(shape, axis, dt)
    p = _plan(k)
    assert tb.unrolled(p)
    x = (torch.randn(shape, generator=torch.Generator().manual_seed(0)) * 3).to(getattr(torch, dt)).cuda()
    xs = x.float().movedim(axis, 0)
    acc = xs[0].clone()
    for t in range(1, xs.shape[0]):
        acc = acc + xs[t]                   # ((t0 + t1) + t2) + ..., one rounding to the output dtype
    want = acc.to(getattr(torch, dt))
    seen = 0
    for cfg in [None, dict(BR=1, num_warps=1), dict(BR=16, num_warps=4), dict(BR=256, num_warps=2),
                dict(BR=2048, num_warps=8)]:
        if cfg is not None and tb.check_config(p, {}, cfg) is not None:
            continue
        y = (K.compile(k, "cuda") if cfg is None else K.compile(k, "cuda", _config=cfg))(a=x)
        assert _bits(y) == _bits(want), cfg
        seen += 1
    assert seen >= 3


@gpu
def test_pointwise_bits_do_not_follow_the_launch_config_cuda():
    k = _pointwise((8, 64, 1408))
    g = torch.Generator().manual_seed(1)
    a, b = (torch.randn(8, 64, 1408, generator=g).bfloat16().cuda() for _ in range(2))
    new = K.compile(k, "cuda")(a=a, b=b)
    old = K.compile(k, "cuda", _config=dict(BR=2, BC=2048, num_warps=8))(a=a, b=b)     # the former default
    assert _bits(new) == _bits(old) == _bits((a.float() * b.float()).bfloat16())


# ----------------------------------------------------------------------------- rnd


def _edge_values():
    g = torch.Generator().manual_seed(2)
    x = torch.randn(4096, generator=g) * torch.exp(torch.randn(4096, generator=g) * 20)
    special = torch.tensor([0.0, -0.0, float("inf"), float("-inf"), 3.4e38, -3.4e38, 3.3895e38, 65519.99, 65520.0,
                            1e-45, 1e-40, 6e-8, 1.17549435e-38, 1.0, 1.0 + 2 ** -8, 1.0 + 3 * 2 ** -9, float("nan")])
    return torch.cat([x, special, -special])


@pytest.mark.parametrize("dt", ["bfloat16", "float16"])
def test_rnd_is_a_store_and_a_load(dt):
    """rnd_<dtype> rounds a float32 value to the 16 bit dtype as a store would (nearest even, overflow
    to infinity, subnormals) and widens it again. The float64 reference reads it as the identity;
    the rounded run and the CPU backend compute it."""
    x = _edge_values()
    want = x.to(getattr(torch, dt)).float()
    got = torch.from_numpy(reference.round_to_16(x.double().numpy(), dt)).float()
    assert _bits(got[~x.isnan()]) == _bits(want[~x.isnan()]) and got[x.isnan()].isnan().all()
    ax = _axes("o", (x.numel(),))
    buf = K.buffer("x", (x.numel(),), "float32")
    k = K.kernel("r", [K.output("y", ax, kir.rnd(kir.Load(buf, ax), dt) * 1.0, "float32")])
    assert kverify.rounded_dtypes(k) == [dt]
    assert kverify.tolerance(k) == kverify.BASE_TOL[dt]          # judged like a kernel with a 16 bit buffer
    ref = reference.run_reference(k, {"x": x.double().numpy()})["y"]
    assert np.array_equal(ref, x.double().numpy(), equal_nan=True)
    rr = reference.run_reference(k, {"x": x.double().numpy()}, reference.RoundedEvaluator)["y"]
    assert _bits(torch.from_numpy(rr).float()[~x.isnan()]) == _bits(want[~x.isnan()])
    finite = x[x.isfinite() & (x.abs() < (6.0e4 if dt == "float16" else 3.0e38))]    # no overflow: the check would refuse it
    kf = K.kernel("r", [K.output("y", _axes("o", (finite.numel(),)),
                                 kir.rnd(kir.Load(K.buffer("x", (finite.numel(),), "float32"),
                                                  _axes("o", (finite.numel(),))), dt), "float32")])
    y = K.compile(kf, "cpu")(x=finite)
    assert _bits(y) == _bits(finite.to(getattr(torch, dt)).float())
    with pytest.raises(kir.IRError):
        kir.rnd(kir.Load(buf, ax), "float32")


@pytest.mark.parametrize("dt", ["bfloat16", "float16"])
def test_rnd_then_cancellation_passes_the_kernel_check_and_a_wrong_value_does_not(dt):
    """A rotary backward fused with its cat: ``rnd(dy * cos) + c`` with a 16 bit output, where for
    some elements c nearly cancels the rounded product. The inner rounding is the one the stored
    product had in the unfused plan, so the kernel is correct; the float64 reference reads ``rnd``
    as the identity, and next to a small result the rounding of the product is far over the fixed
    bar. The derived bound decides: the inner rounding is in |rounded - ref|, and the store to the
    16 bit output is one ulp of that dtype (verify._within_derived). It failed with a float32 ulp
    there (the Llama step with 2 blocks on the CPU backend, 2026-11-28). The same check still
    refuses an output 16 ulps off at one element."""
    n = 512
    g = torch.Generator().manual_seed(7)
    x, w = torch.randn(n, generator=g), torch.randn(n, generator=g)
    p = x.double() * w.double()
    c = torch.randn(n, generator=g).double()
    c[::4] = -p[::4] * (1 - 2.0 ** -6)               # a quarter of the elements nearly cancel
    tdt = getattr(torch, dt)
    c = c.to(tdt)
    ax = _axes("o", (n,))
    bx, bw, bc = K.buffer("x", (n,), "float32"), K.buffer("w", (n,), "float32"), K.buffer("c", (n,), dt)
    k = K.kernel("rope_bwd", [K.output("y", ax, kir.rnd(kir.Load(bx, ax) * kir.Load(bw, ax), dt) + kir.Load(bc, ax), dt)])
    y = K.compile(k, "cpu")(x=x, w=w, c=c)          # checked against float64 on the first call
    want = ((x * w).to(tdt).float() + c.float()).to(tdt)
    assert _bits(y) == _bits(want)                  # the bits of a store, a load and the add
    ins = {"x": x.double().numpy(), "w": w.double().numpy(), "c": c.double().numpy()}
    ref = reference.run_reference(k, ins)
    rel = np.abs(y.double().numpy() - ref["y"]) / np.maximum(np.abs(ref["y"]), 1e-30)
    assert rel[::4].max() > kverify.BASE_TOL[dt]    # over the fixed bar: the derived bound let it pass
    bad = y.clone()
    i = int(np.argmax(np.abs(ref["y"])))
    bad[i] = (bad[i].double() * (1 + 2.0 ** -3)).to(tdt)     # 16 to 32 ulps off
    derived = kcompiler._derived_runs(k, ins, ref)
    with pytest.raises(kverify.KernelMismatchError):
        kverify.check_outputs(k, "cpu", {"y": bad.double().numpy()}, ref, kverify.output_tolerances(k, {}), None, False,
                              lambda: derived)


@gpu
@pytest.mark.parametrize("dt", ["bfloat16", "float16"])
def test_rnd_in_a_kernel_is_the_stored_value_cuda(dt):
    x = _edge_values()
    x = x[~x.isnan()].cuda()
    ax = _axes("o", (x.numel(),))
    buf = K.buffer("x", (x.numel(),), "float32")
    os.environ["TRUESTAR_VERIFY"] = "off"       # infinities and overflow on purpose
    try:
        y = K.compile(K.kernel("r", [K.output("y", ax, kir.rnd(kir.Load(buf, ax) * 3.0, dt) * 0.5, "float32")]),
                      "cuda")(x=x)
        stored = K.compile(K.kernel("a", [K.output("y", ax, kir.Load(buf, ax) * 3.0, dt)]), "cuda")(x=x)
        b2 = K.buffer("s", (x.numel(),), dt)
        z = K.compile(K.kernel("b", [K.output("y", ax, kir.Load(b2, ax) * 0.5, "float32")]), "cuda")(s=stored)
    finally:
        os.environ.pop("TRUESTAR_VERIFY", None)
    assert _bits(y) == _bits(z)


# ----------------------------------------------------------------------------- row outputs, kernel layer


def _rms(shape, two=True):
    ax = _axes("o", shape)
    r = K.axis("r", shape[-1])
    x = K.buffer("x", shape, "float32")
    w = K.buffer("w", (shape[-1],), "float32")
    mean = kir.Reduce("sum", r, kir.Load(x, ax[:-1] + (r,)) * kir.Load(x, ax[:-1] + (r,))) / float(shape[-1])
    y = kir.Load(x, ax) * K.rsqrt(mean + 1e-6) * kir.Load(w, (ax[-1],))
    outs = [K.output("y", ax, y, "bfloat16")]
    if two:
        outs.append(K.output("mean", ax[:-1] + (K.axis("u", 1),), mean, "float32"))
    return K.kernel("rms", outs)


def test_row_output_plan_and_what_it_refuses():
    k = _rms((8, 256, 512))
    ck = kir.canonicalize(k)[0]
    p = tb.plan(ck)
    assert p.kind == "tile" and p.lane is not None and p.row_outputs == frozenset({ck.outputs[1].name})
    assert tb.config_kind(p, {}) == "tile_single"
    assert tb.default_config(p, {}) == tb.default_config(_plan(_rms((8, 256, 512), two=False)), {})
    src, _ = tb.generate(ck, {})
    assert src.count("tl.store(") == 4          # two outputs in the single pass program and two in the looped one
    ax = _axes("o", (16, 32))
    x = K.buffer("x", (16, 32))
    full = kir.Load(x, ax) * 2.0
    r = K.axis("r", 32)
    rowsum = kir.Reduce("sum", r, kir.Load(x, (ax[0], r)))
    with pytest.raises(tb.Unschedulable, match="share the same axes"):       # no reduction at all
        tb.plan(K.kernel("a", [K.output("y", ax, full), K.output("z", ax[:1], kir.Load(K.buffer("v", (16,)), ax[:1]))]))
    with pytest.raises(tb.Unschedulable, match="share the same axes"):       # another axis set
        q = K.axis("q", 16)
        tb.plan(K.kernel("b", [K.output("y", ax, full), K.output("z", (q,), kir.Reduce("sum", r, kir.Load(x, (q, r))))]))
    col = K.axis("c", 16)
    with pytest.raises(tb.Unschedulable):                                    # a reduction along the rows
        tb.plan(K.kernel("c", [K.output("y", ax, full + kir.Reduce("sum", col, kir.Load(x, (col, ax[1])))),
                               K.output("z", ax[:1], rowsum)]))
    ok = tb.plan(K.kernel("d", [K.output("y", ax, full + rowsum), K.output("z", ax[:1], rowsum)]))
    assert ok.row_outputs
    from truestar.kernel import metal_backend as mb
    with pytest.raises(tb.Unschedulable):
        mb.plan(kir.canonicalize(K.kernel("d", [K.output("y", ax, full + rowsum), K.output("z", ax[:1], rowsum)]))[0])


def test_row_output_kernel_on_the_cpu_backend_matches_float64():
    k = _rms((3, 5, 16))
    g = torch.Generator().manual_seed(3)
    x, w = torch.randn(3, 5, 16, generator=g), torch.randn(16, generator=g)
    out = K.compile(k, "cpu")(x=x, w=w)
    mean = x.double().pow(2).mean(-1, keepdim=True)
    assert out["mean"].shape == (3, 5, 1)
    assert torch.allclose(out["mean"].double(), mean, rtol=1e-6)
    assert torch.allclose(out["y"].double(), x.double() * torch.rsqrt(mean + 1e-6) * w.double(), rtol=2e-2, atol=1e-3)


@gpu
def test_row_output_kernel_output_follows_its_own_statistic_cuda():
    """One row program that stores the statistic and the output against the two kernels it replaces
    (the statistic, then a pointwise kernel that loads it). The output has the bits the pointwise
    kernel gives from the program's own statistic. The statistic itself is the same sum in the
    order of the program's block layout, which need not be the order of the reduction kernel
    alone: on an RTX 5070 Ti it was not (2026-11-28), which is why the compiler forms such kernels
    only with TRUESTAR_ROW_FUSION=1 (Lowering._skip). Both are checked against float64."""
    shape = (8, 256, 512)
    g = torch.Generator().manual_seed(4)
    x, w = torch.randn(shape, generator=g).cuda(), torch.randn(shape[-1], generator=g).cuda()
    fused = K.compile(_rms(shape), "cuda")
    out = fused(x=x, w=w)
    ax = _axes("o", shape)
    r = K.axis("r", shape[-1])
    xb, wb = K.buffer("x", shape, "float32"), K.buffer("w", (shape[-1],), "float32")
    mean_e = kir.Reduce("sum", r, kir.Load(xb, ax[:-1] + (r,)) * kir.Load(xb, ax[:-1] + (r,))) / float(shape[-1])
    mean = K.compile(K.kernel("m", [K.output("mean", ax[:-1] + (K.axis("u", 1),), mean_e, "float32")]), "cuda")(x=x)
    mb_ = K.buffer("m", shape[:-1] + (1,), "float32")
    y_e = kir.Load(xb, ax) * K.rsqrt(kir.Load(mb_, ax[:-1] + (0,)) + 1e-6) * kir.Load(wb, (ax[-1],))
    ky = K.compile(K.kernel("y", [K.output("y", ax, y_e, "bfloat16")]), "cuda")
    assert _bits(out["y"]) == _bits(ky(x=x, w=w, m=out["mean"]))
    assert torch.allclose(out["mean"], mean, rtol=1e-6, atol=0)        # the same sum, maybe in another order
    # an input every load of which is at the lane outputs' own index may be written over; x is also
    # read along the row by the reduction, so nothing may take its buffer
    assert M.elementwise_inputs_multi(fused) == [[], []]
    ax2 = _axes("o", (64, 128))
    r2 = K.axis("r", 128)
    gb, pb = K.buffer("g", (64, 128), "float32"), K.buffer("p", (64, 128), "float32")
    upd = K.kernel("u", [K.output("p2", ax2, kir.Load(pb, ax2) - 0.1 * kir.Load(gb, ax2), "float32"),
                         K.output("ss", ax2[:1], kir.Reduce("sum", r2, kir.Load(gb, (ax2[0], r2)) * kir.Load(gb, (ax2[0], r2))),
                                  "float32")])
    cu = K.compile(upd, "cuda")
    names = [b.name for b in cu.kernel.inputs]
    assert M.elementwise_inputs_multi(cu) == [[names.index("p")], []]
    gt, pt = torch.randn(64, 128, generator=g).cuda(), torch.randn(64, 128, generator=g).cuda()
    plain = cu(**{"g": gt, "p": pt.clone()})
    args = [pt.clone() if n == "p" else gt for n in names]
    into = cu.call_into([args[names.index("p")], None], *args)
    assert into["p2"].data_ptr() == args[names.index("p")].data_ptr()
    assert _bits(into["p2"]) == _bits(plain["p2"]) and _bits(into["ss"]) == _bits(plain["ss"])


# ----------------------------------------------------------------------------- the lowering (no GPU needed)


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class Block(nn.Module):
    """A Llama style decoder block: RMSNorm, grouped query attention with rotary positions, SwiGLU."""

    def __init__(self, d, heads, kv, ff, seq):
        super().__init__()
        self.h, self.kv, self.hd = heads, kv, d // heads
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, kv * self.hd, bias=False)
        self.v = nn.Linear(d, kv * self.hd, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.gate = nn.Linear(d, ff, bias=False)
        self.up = nn.Linear(d, ff, bias=False)
        self.down = nn.Linear(ff, d, bias=False)
        inv = 1.0 / (10000 ** (torch.arange(0, self.hd, 2).float() / self.hd))
        ang = torch.arange(seq).float()[:, None] * inv[None, :]
        self.register_buffer("cos", torch.cat([ang.cos(), ang.cos()], -1), persistent=False)
        self.register_buffer("sin", torch.cat([ang.sin(), ang.sin()], -1), persistent=False)

    def rope(self, x):
        a, b = x[..., : self.hd // 2], x[..., self.hd // 2:]
        return x * self.cos + torch.cat([-b, a], -1) * self.sin

    def forward(self, x):
        B, S, D = x.shape
        h = self.n1(x)
        q = self.rope(self.q(h).view(B, S, self.h, self.hd).transpose(1, 2))
        k = self.rope(self.k(h).view(B, S, self.kv, self.hd).transpose(1, 2))
        v = self.v(h).view(B, S, self.kv, self.hd).transpose(1, 2)
        rep = self.h // self.kv
        k = k[:, :, None].expand(B, self.kv, rep, S, self.hd).reshape(B, self.h, S, self.hd)
        v = v[:, :, None].expand(B, self.kv, rep, S, self.hd).reshape(B, self.h, S, self.hd)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o(a.transpose(1, 2).reshape(B, S, D))
        h = self.n2(x)
        return x + self.down(F.silu(self.gate(h)) * self.up(h))


class Llama(nn.Module):
    def __init__(self, d=64, layers=2, vocab=128, seq=16, heads=8, kv=2, ff=176):
        super().__init__()
        self.blocks = nn.ModuleList([Block(d, heads, kv, ff, seq) for _ in range(layers)])
        self.norm = RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward(self, x):
        for b in self.blocks:
            x = b(x)
        return self.head(self.norm(x))


def _llama_step(dtype=torch.bfloat16, opt="adamw", layers=2, **kw):
    torch.manual_seed(0)
    model = Llama(layers=layers)
    prog = ir.import_module(copy.deepcopy(model).eval(), (torch.randn(2, 16, 64),),
                            dynamic_shapes=({0: Dim("B", max=64)},))
    o = T.SGD(1e-3, momentum=0.9) if opt == "sgd" else T.AdamW(1e-3, weight_decay=0.01)
    return T.build_train_step(prog, T.CausalLM(), o, params=model, amp=T.AutocastPolicy.cuda(dtype), **kw)


def _data(n=3, batch=2):
    g = torch.Generator().manual_seed(1)
    return [(torch.randn(batch, 16, 64, generator=g), torch.randint(0, 128, (batch, 16), generator=g)) for _ in range(n)]


def _specs(step, env=None, device="cuda", **opt_kw):
    """The fused kernels and the other steps of the step program, lowered for ``device`` without
    running anything (the GPU plan needs no GPU)."""
    saved = _set(env or {})
    try:
        p = lower_composites(step.program)
        opts = LW.Options(device=device, dtype=str(step.amp.dtype).replace("torch.", ""), allow_tf32=False,
                          deterministic=False, mixed=True, **opt_kw)
        table = LW.DimTable(["B"])
        plan = R.Plan(p, p.name, opts, table)
        L = plan.lowering = LW.Lowering(p, opts, table, p.name)
        B = R._Builder(plan, L)
        L.lower_nodes(B)
        return L.fuse(), [s for _, s in B.steps]
    finally:
        _restore(saved)


def _ops(spec):
    return [n.op for n in spec.nodes]


def _rms_forward(spec) -> bool:
    """An RMSNorm forward's kernel with its mean of squares as the one row output (rowcasts)."""
    o = _ops(spec)
    return "rsqrt" in o and "expm1" not in o and o[:2] == ["pow", "mean"] and len(spec.rows) == 1 \
        and tuple(spec.rows[0].shape)[-1] == 1


def test_fused_plan_of_a_llama_step():
    """What each fusion removes, on the plan of a two block Llama step in bfloat16 with AdamW."""
    # without weight copies (on by default for bfloat16 since 2026-12-08): the counts below are of the
    # update outputs, the param and its two moments; a copy is one more output of the same kernels,
    # and the plan with copies is held by the weight copy tests below
    step = _llama_step(weight_copies=False)
    old, old_steps = _specs(step, OFF)
    new, new_steps = _specs(step, ROWS)
    # by default the parts that compute a row reduction inside a kernel with other work are left
    # out (they change the reduction's bits on CUDA, Lowering._skip): the only row outputs are the
    # RMSNorm forwards' means of squares, in the kernel whose 16 bit output is stored 4 wide
    # (rowcasts, the layout of the mean's own kernel), every other fusion as with them
    exact, _ = _specs(step)
    assert all(_rms_forward(s) for s in exact if s.rows) and sum(1 for s in exact if s.rows) == 5
    # rowcasts off alone: the five forwards come apart. TEST CHANGE 2026-12-16: they used to join
    # through rowloads, but their 16 bit output is then stored 8 wide, which lays the block out for 8
    # element vectors where the mean's own kernel (float32 rows) sums 4 wide: other bits on an A10G
    # and an L40S (tests/test_update_bundles.py); rowloads now takes 16 bit loads only. The three
    # rowloads joins (row sums computed in the kernel that reads them, no row output) stay. With
    # both off no row output is left and those three come apart as well
    only_casts, _ = _specs(step, {"TRUESTAR_FUSE_SKIP": "rowcasts"})
    assert not any(s.rows for s in only_casts) and len(only_casts) == len(exact) + 5
    no_casts, _ = _specs(step, {"TRUESTAR_FUSE_SKIP": "rowcasts,rowloads"})
    assert not any(s.rows for s in no_casts) and len(no_casts) == len(exact) + 8
    assert len(new) < len(exact) <= len(old) - 40, (len(old), len(exact), len(new))
    # the row flags and row sums of each matrix gradient (train/optim.py monitor): one kernel per
    # pair, or one per weight shape once the pairs of one shape are bundled (Lowering._row_bundles);
    # a scalar flag next to a scalar sum is the monitor tail (Lowering._reduction_pairs)
    assert sum(1 for s in exact if s.roots and {"any", "sum"} <= set(_ops(s)) and "expm1" not in _ops(s)
               for r in s.roots if r.node is not None and r.node.op == "any" and r.shape) == 15
    assert len(new) <= len(old) - 50, (len(old), len(new))
    layouts = lambda steps: sum(1 for s in steps if s.kind == "layout")     # noqa: E731
    assert layouts(new_steps) <= layouts(old_steps) - 12

    def count(specs, pred):
        return sum(1 for s in specs if pred(_ops(s)))

    # a negated half of the rotary pair was stored for the cat that reads it: 4 per block forward
    # and 4 backward
    assert count(old, lambda o: o == ["neg"]) == 8 and count(new, lambda o: o == ["neg"]) == 0
    # SwiGLU: silu(gate) was stored for the product and for the backward
    assert count(old, lambda o: o == ["silu"]) == 2 and count(new, lambda o: o == ["silu"]) == 0
    # the forward products, in the up projection's epilogue (Lowering._epilogue_readers); the
    # backward ones are pairs (below), in the epilogue of the down projection's data gradient
    assert count(new, lambda o: o == ["silu", "mul"]) == 0 and count(new, lambda o: o == ["silu", "linear", "mul"]) == 2
    # the rotary backward: the product with sin stored for two slices, a negated slice stored for a
    # cat, the product with cos stored for its rounding; one kernel per tensor now
    assert count(new, lambda o: "slice" in o and "cat" in o and o.count("cast") >= 2) == 4
    assert count(old, lambda o: o in (["mul", "cast"], ["cast", "mul", "cast"])) == 8
    assert count(new, lambda o: o in (["mul", "cast"], ["cast", "mul", "cast"])) == 0
    # the keys' expand and reshape are index maps inside the kernel that casts them for attention,
    # and their gradient is cast up inside the sum over the repeats
    assert count(new, lambda o: o[-4:] == ["reshape", "expand", "reshape", "cast"]) == 2
    assert count(new, lambda o: o == ["cast", "reshape", "sum"]) == 2
    assert count(old, lambda o: o == ["cast"]) > count(new, lambda o: o == ["cast"])
    # RMSNorm forward: the mean of squares is a row output of the kernel that normalizes
    rows = [s for s in new if s.rows]
    norms = [s for s in rows if "rsqrt" in _ops(s) and "expm1" not in _ops(s)]
    assert len(norms) == 5 and all(len(s.rows) == 1 and tuple(s.rows[0].shape)[-1] == 1 for s in norms)
    assert count(old, lambda o: o == ["pow", "mean"]) == 5 and count(new, lambda o: o == ["pow", "mean"]) == 0
    assert all(s.pos is not None and s.pos >= s.root.pos for s in rows)
    assert not any(s.rows for s in old)
    # every matrix gradient's row flags and row sums of squares come from one row program (two
    # outputs per row, one pass over the gradient); the update stays a pointwise kernel, which
    # measured faster than an update that also reduces (triton_backend.POINTWISE_ELEMS)
    # (gradients of one shape share one such program: Lowering._row_bundles, flag then sum per gradient)
    rowpairs = [s for s in new if s.roots and len(s.roots) % 2 == 0 and {"any", "sum"} <= set(_ops(s))
                and "expm1" not in _ops(s) and all(r.shape for r in s.roots)]
    assert sum(len(s.roots) // 2 for s in rowpairs) == 15
    assert all([r.kind for r in s.roots] == ["b", "f"] * (len(s.roots) // 2) for s in rowpairs)
    assert all(tb.plan(kir.canonicalize(s.kernel)[0]).lane is None for s in rowpairs)
    # an AdamW update writes the param and its two moments (updates of params of one shape share a
    # kernel, Lowering._update_bundles: 3 per param); inside its weight gradient's kernel
    # (Lowering._wgrad_groups) that kernel also stores the gradient the monitoring reads
    assert all(not s.rows and (len(s.roots) % 3 == 0 or (len(s.roots) == 4 and getattr(s.kernel, "wgrad_update", False)
                                                     and s.roots[0].contract))
               for s in new if "expm1" in _ops(s))
    # lower.ROW_OUTPUTS "update": the row values as outputs of the update kernel instead
    upd, _ = _specs(step, {"ROW_OUTPUTS": "update", **ROWS})
    assert sum(1 for s in upd if "expm1" in _ops(s) and s.rows and len(s.rows) == 2) == 15
    # the step runs at its last member's position: every reader of a member comes later
    for s in rows:
        k = kir.canonicalize(s.kernel)[0]
        assert tb.plan(k).row_outputs
    # two stored values of one shape from one kernel: a SwiGLU backward's two products, and an
    # RMSNorm backward's float32 result with its 16 bit cast (the row sum it reads stays inside)
    pairs = [s for s in new if s.roots and len(s.roots) == 2 and not s.rows and "expm1" not in _ops(s)
             and "any" not in _ops(s)]
    assert sum(1 for s in pairs if "sigmoid" in _ops(s) and _ops(s).count("silu") == 1) == 2
    dx = [s for s in pairs if _ops(s)[-1] == "cast" and "expand" in _ops(s) and "sum" in _ops(s)]
    assert len(dx) == 3 and all({r.fdtype for r in s.roots} == {"float32", "bfloat16"} for s in dx)
    assert all(s.pos is not None and s.pos <= s.root.pos for s in pairs)
    assert not any(s.roots and len(s.roots) == 2 and "expm1" not in _ops(s) for s in old)
    # the flags and the norm: one kernel per matrix gradient for both row values, then one kernel
    # per distinct row count and the two that combine them, where every gradient had four kernels
    # (row flags, flag, row sums, sum)
    mon = {"any", "sum", "logical_or", "add", "sqrt", "mul", "le", "ge", "logical_and", "logical_not", "cast"}

    def monitoring(specs):
        return sum(1 for s in specs if set(_ops(s)) <= mon and {"any", "sum"} & set(_ops(s)))
    assert monitoring(new) <= 15 + 10 and monitoring(old) >= 45, (monitoring(new), monitoring(old))


def test_monitor_gives_the_flag_and_the_norm_in_its_documented_order():
    """``monitor`` is ``any_nonfinite`` and ``global_norm`` with the per gradient results combined by
    row count (train/optim.py): the same flag, the same sum of the same terms in another order."""
    from truestar.ir.core import Builder
    from truestar.train.edit import Editor
    from truestar.train.optim import any_nonfinite, global_norm, monitor
    b = Builder("n")
    shapes = [(24, 16), (8,), (6, 16), (24, 4), (8,), (6, 5)]
    gs = [b.input(f"g{i}", torch.float32, sh) for i, sh in enumerate(shapes)]
    loss = b.input("loss", torch.float32, ())
    e = Editor(b.build(gs + [loss]), "n")
    flag, norm = monitor(e, [loss], gs)
    flag0, norm0 = any_nonfinite(e, [loss] + gs), global_norm(e, gs)
    prog = e.build([flag, norm, flag0, norm0])
    rows = [n for n in prog.nodes if n.attrs.get("stored")]
    assert len(rows) == 8 and {n.op for n in rows} == {"any", "sum"}        # the four matrices, flags and sums
    g = torch.Generator().manual_seed(7)
    xs = [torch.randn(sh, generator=g, dtype=torch.float64) for sh in shapes]
    f, n, f0, n0 = ir.run(prog, *xs, torch.tensor(1.5, dtype=torch.float64))
    assert not bool(f) and not bool(f0)
    assert abs(float(n) - float(n0)) <= 1e-12 * float(n0)
    want = sum(float((x * x).sum()) for x in xs) ** 0.5
    assert abs(float(n) - want) <= 1e-12 * want
    for bad in (float("inf"), float("nan")):
        ys = [x.clone() for x in xs]
        ys[3][5, 2] = bad
        f, n, f0, n0 = ir.run(prog, *ys, torch.tensor(1.5, dtype=torch.float64))
        assert bool(f) and bool(f0)
    f, _, f0, _ = ir.run(prog, *xs, torch.tensor(float("nan"), dtype=torch.float64))
    assert bool(f) and bool(f0)


def test_fusion_switches():
    step = _llama_step(layers=1)
    full, _ = _specs(step, ROWS)
    exact, _ = _specs(step)
    off, _ = _specs(step, OFF)
    views_only, _ = _specs(step, {"ROW_OUTPUTS": "0"})
    assert len(off) > len(views_only) > len(exact) > len(full)
    assert not any(s.rows for s in views_only) and any(s.rows for s in full)
    assert any(s.rows for s in exact) and all(_rms_forward(s) for s in exact if s.rows)     # rowcasts only
    # compiled in checks sit on the 16 bit stores inline rounding would remove
    # (the fused optimizer update is not view fusion: with it off in both, checks leave the off plan)
    checked, _ = _specs(step, {"WGRAD_UPDATE": "0"}, checks=frozenset({"overflow"}))
    assert len(checked) == len(off)
    # Options.row_outputs=False is lower.ROW_OUTPUTS "0", whatever TRUESTAR_ROW_FUSION says: the two
    # are compared under the same row fusion, kernel by kernel. With row fusion on there are fewer
    # kernels than in ``views_only`` (row fusion off), since ``reduce_inline`` belongs to view fusion
    # and not to the row outputs: leaving that one part out gives ``views_only`` back.
    def shape(specs):
        return [_ops(s) for s in specs]
    for rows in ({}, ROWS):
        by_option, _ = _specs(step, rows, row_outputs=False)
        by_env, _ = _specs(step, {**rows, "ROW_OUTPUTS": "0"})
        assert shape(by_option) == shape(by_env) and not any(s.rows for s in by_option)
        assert (len(by_option) < len(views_only)) if rows else (shape(by_option) == shape(views_only))
    no_inline, _ = _specs(step, {**ROWS, "TRUESTAR_FUSE_SKIP": "reduce_inline"}, row_outputs=False)
    assert shape(no_inline) == shape(views_only)
    # the CPU backend keeps its plan unless asked
    cpu, _ = _specs(step, device="cpu")
    cpu_off, _ = _specs(step, OFF, device="cpu")
    assert len(cpu) == len(cpu_off)
    cpu_all, _ = _specs(step, {"VIEW_FUSION": "all"}, device="cpu")
    assert len(cpu_all) < len(cpu)


def test_monitoring_is_written_after_the_update_only_when_the_update_does_not_read_it():
    plain = _llama_step(layers=1, weight_copies=True).program
    names = [n.output.name for n in plain.nodes if n.outputs]
    # the optimizer's new values; a weight's 16 bit copy is cast after the monitoring, and is told
    # apart by the marker build_train_step sets on it (its source), not by its name
    copy = {n.output.name for n in plain.nodes if n.outputs and n.source == R.WEIGHT_COPY_SOURCE}
    assert all(n.op == "cast" for n in plain.nodes if n.outputs and n.output.name in copy)
    assert names.index("grad_norm") > max(i for i, n in enumerate(names) if n.endswith("_new") and n not in copy)
    clipped = _llama_step(layers=1, clip_grad_norm=1.0).program
    names = [n.output.name for n in clipped.nodes if n.outputs]
    assert names.index("grad_norm") < min(i for i, n in enumerate(names) if n.endswith("_new"))
    scaled = _llama_step(torch.float16, layers=1).program
    names = [n.output.name for n in scaled.nodes if n.outputs]
    assert names.index("grad_norm") < min(i for i, n in enumerate(names) if n.endswith("_new"))


# ----------------------------------------------------------------------------- index maps, run on the CPU


class _Views(nn.Module):
    """Layout ops of elementwise values, read by elementwise ops, sums and cats."""

    def forward(self, x, y):
        t = x * y + 1.0                                   # [B, 6, 8]
        a = t[:, 1:5, ::2]                                # slice with a start and a step
        b = (t * 2.0).permute(0, 2, 1)[:, :4, :4]         # permute, then slices
        c = (x - y).reshape(x.shape[0], 2, 3, 8).sum(2)   # split, read by a sum
        d = (x + y).reshape(x.shape[0], 6, 2, 4)[:, :, 1, :].tanh()   # split, slice
        e = (a.abs() + 0.5).reshape(x.shape[0], 16)       # merge of two static dims
        f = torch.cat([-a, a * 3.0], -1)                  # cat operands computed inline
        s = t.pow(2).mean(-1, keepdim=True)
        h = (t * torch.rsqrt(s + 1e-6).expand(-1, -1, 8))  # expand of a kept reduction
        return a * b, c, d, e.exp(), f, h


@pytest.mark.parametrize("fusion", ["all", "0"])
def test_index_maps_compute_what_the_layout_steps_did_cpu(fusion, monkeypatch):
    monkeypatch.setattr("truestar.compiler.lower.VIEW_FUSION", fusion)
    g = torch.Generator().manual_seed(5)
    x, y = torch.randn(3, 6, 8, generator=g), torch.randn(3, 6, 8, generator=g)
    m = _Views().eval()
    prog = ir.import_module(m, (x, y), dynamic_shapes=({0: Dim("B", max=16)}, {0: Dim("B", max=16)}))
    cp = compile_program(prog, "cpu", "float32")
    outs = cp([x, y])                       # every kernel and the program are checked against float64
    for o, w in zip(outs, m(x.double(), y.double())):
        assert o.shape == w.shape
        assert torch.allclose(o.double(), w, rtol=1e-5, atol=1e-6)
    kinds = [s.kind for _, s in cp.plan.all_steps()]
    if fusion == "all":
        assert kinds.count("layout") <= 2, kinds        # nearly every layout op is an index map
    else:
        assert kinds.count("layout") >= 8, kinds
    outs2 = cp([x[:2] * 2, y[:2]])
    for o, w in zip(outs2, m(x[:2].double() * 2, y[:2].double())):
        assert torch.allclose(o.double(), w, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("dtype,opt", [(torch.bfloat16, "adamw"), (torch.float16, "adamw"), (torch.bfloat16, "sgd")],
                         ids=["bf16-adamw", "fp16-adamw", "bf16-sgd"])
def test_fused_step_runs_and_verifies_on_the_cpu_backend(dtype, opt, monkeypatch):
    """The whole fused plan forced onto the CPU backend: index maps, cats read through their
    operands, inline roundings, and kernels with row outputs (each output its own loop nest there).
    Every kernel, every region and the step end to end are checked against float64 on the first
    call, and three steps give the unfused step's loss, norm and flag."""
    heads, kernels, outs = {}, {}, {}
    for tag, v in (("on", "all"), ("off", "0")):
        monkeypatch.setattr("truestar.compiler.lower.VIEW_FUSION", v)
        monkeypatch.setattr("truestar.compiler.lower.ROW_OUTPUTS", v)
        monkeypatch.setattr("truestar.compiler.lower.MULTI_OUTPUT", "all")
        monkeypatch.setenv("TRUESTAR_ROW_FUSION", "1" if tag == "on" else "0")
        cs = CompiledTrainStep(_llama_step(dtype, opt, layers=1), "cpu")
        heads[tag] = [[float(h) for h in cs(x, y, lr=1e-3)] for x, y in _data(3)]
        kernels[tag] = sum(1 for _, s in cs.cp.plan.all_steps() if s.kind == "kernel")
        outs[tag] = sorted(len(s.outs) for _, s in cs.cp.plan.all_steps() if type(s).__name__ == "MultiKernelStep")
    assert kernels["on"] <= kernels["off"] - 15, kernels
    slots = 3 if opt == "adamw" else 2
    assert set(outs["off"]) == {slots}
    # two outputs: the RMSNorm forwards (output and mean of squares), the SwiGLU backward's products,
    # a norm backward with its cast and, without a loss scaler, the row flags and row sums of each
    # of the 8 matrix gradients
    twos = len(outs["on"]) - len(outs["off"])       # the unfused plan's kernels with several outputs are the updates
    assert outs["on"].count(2) >= twos >= (12 if dtype == torch.bfloat16 else 4), outs
    for a, b in zip(heads["on"], heads["off"]):
        assert a[2] == b[2] == 0.0
        assert abs(a[0] - b[0]) <= 1e-5 * abs(b[0]) and abs(a[1] - b[1]) <= 1e-5 * abs(b[1]), (heads)


def _fp16_adamw_on_cpu(monkeypatch):
    for k in ("VIEW_FUSION", "ROW_OUTPUTS", "MULTI_OUTPUT"):
        monkeypatch.setattr(LW, k, "all")
    for k, v in (("TRUESTAR_ROW_FUSION", "1"), ("TRUESTAR_COMPILE_CACHE", "0")):
        monkeypatch.setenv(k, v)
    monkeypatch.setattr("truestar.ir.fused_ce.LINEAR", True)     # the default: the fused head
    cs = CompiledTrainStep(_llama_step(torch.float16, "adamw", layers=1), "cpu")
    assert any(n.op == "linear_cross_entropy" for n in cs.cp.program.nodes)
    return cs


def test_an_adamw_sign_flip_is_judged_from_the_moments_it_was_computed_from(monkeypatch):
    """The float16 AdamW step with the fused head (2026-11-28, TS1480 on integ-next): one element of
    blocks.0.v.weight's gradient is 2e-7 in float64 and cancels to noise. The compiled step's first
    moment there is -2.0e-7 (on the PC), every declared precision evaluation's is positive (1e-8 to 1.3e-6, their
    rounding errors share a bias), so the new weight is about 2 lr off float64 (0.0155 against a bar of
    0.0015). The moments pass their own bars, and from them the kept weight is 7e-8 off (bar 8e-5): the
    step is right and is accepted, by the cut verdict of the declared mixed precision."""
    cs = _fp16_adamw_on_cpu(monkeypatch)
    x, y = _data(1)[0]
    loss, norm, flag = cs(x, y, lr=1e-3)
    assert float(flag) == 0.0
    b = {d["output"]: d for d in cs.cp.mixed_bounds if d}["blocks.0.v.weight_kept"]
    cut = b["cut"]
    assert b["error"] > b["bar"]                                   # over the bar derived from the inputs
    assert {"blocks.0.v.weight_exp_avg", "blocks.0.v.weight_exp_avg_sq"} <= set(cut["cuts"])
    assert cut["error"] <= cut["bar"] and cut["rms"] <= cut["rms_bar"] and cut["bar"] <= b["bar"], (b, cut)
    assert cut["error"] < b["error"] / 100, (b, cut)          # from its moments the weight is exact to rounding


def test_the_cut_verdict_still_refuses_an_error_planted_on_the_kept_weight(monkeypatch):
    """The same step with blocks.0.v.weight_kept planted 1e-3 (of its largest element) off on every
    element after every region check passed: refused (TS1480). From its moments the update is exact
    to rounding, so the cut leaves no room for it."""
    cs = _fp16_adamw_on_cpu(monkeypatch)
    cp = cs.cp
    k = [v.name for v in cp.program.outputs].index("blocks.0.v.weight_kept")
    orig = cp.plan.run

    def planted(*a, **kw):
        outs = orig(*a, **kw)
        outs[k] = outs[k] + 1e-3 * outs[k].abs().max()
        return outs
    cp.plan.run = planted
    x, y = _data(1)[0]
    with pytest.raises(R.ProgramMismatchError, match=r"TS1480[\s\S]*blocks\.0\.v\.weight_kept"):
        cs(x, y, lr=1e-3)


# ----------------------------------------------------------------------------- the fused step, bit for bit (GPU)


def _run(step_fn, env, steps=3, graph=False, device="cuda"):
    saved = _set(env)
    try:
        cs = CompiledTrainStep(step_fn(), device, graph=graph)
        heads = []
        for x, y in _data(steps):
            heads.append([h.clone() for h in cs(x.to(device), y.to(device), lr=1e-3)])
        state = {n: t.clone() for n, t in cs.carried_state().items()}
        kernels = sum(1 for _, s in cs.cp.plan.all_steps() if s.kind == "kernel")
        return heads, state, kernels, cs
    finally:
        _restore(saved)


@gpu
@pytest.mark.parametrize("dtype,opt", [(torch.bfloat16, "adamw"), (torch.float16, "adamw"), (torch.bfloat16, "sgd")],
                         ids=["bf16-adamw", "fp16-adamw", "bf16-sgd"])
def test_fused_step_has_the_bits_of_the_unfused_step_cuda(dtype, opt):
    """Three steps of the Llama step with the default fusion against the same step with view fusion
    and row outputs off: the loss, the gradient norm, the flag and every carried value, bit for bit.
    Both runs pass the float64 checks of their kernels, their regions and the step end to end. With
    TRUESTAR_ROW_FUSION=1 (row reductions inside kernels that do other work) the step has fewer
    kernels and passes the same checks, in other bits (Lowering._skip); before those parts were
    opt in this test failed: the norm weights' gradients differed from the first step on."""
    make = lambda: _llama_step(dtype, opt)      # noqa: E731
    ha, sa, ka, cs = _run(make, {})
    hb, sb, kb, _ = _run(make, OFF)
    hc, _, kc, _ = _run(make, ROWS)
    assert kc < ka < kb
    assert all(bool(torch.isfinite(h[0])) and not bool(h[2]) for h in hc)
    for i, (x, y) in enumerate(zip(ha, hb)):
        for j, (u, v) in enumerate(zip(x, y)):
            assert _bits(u) == _bits(v), (i, j, u, v)
    for n in sa:
        assert _bits(sa[n]) == _bits(sb[n]), n
    assert all(math_ok for math_ok in (torch.isfinite(ha[-1][0]).item(), not bool(ha[-1][2])))
    # donated state keeps its buffers when the update kernel also stores row values
    multi = [s for _, s in cs.cp.plan.all_steps() if type(s).__name__ == "MultiKernelStep"]
    assert multi
    if dtype == torch.bfloat16:      # every matrix gradient's row flags and row sums from one kernel
        # (gradients of one shape share it: Lowering._row_bundles; the scalar flag and sum pairs of
        # the monitor tail have outputs of shape () and are not counted)
        assert sum(len(s.outs) // 2 for s in multi if len(s.outs) % 2 == 0 and {"any", "sum"} <= {n.op for n in s.nodes}
                   and all(len(z) > 0 for z in s.outs_sizes)) == 15


def _measure(fn):
    torch.cuda.synchronize()
    req0 = torch.cuda.memory_stats().get("requested_bytes.all.current", 0)
    torch.cuda.reset_peak_memory_stats()
    out = fn()
    torch.cuda.synchronize()
    return torch.cuda.memory_stats().get("requested_bytes.all.peak", 0) - req0, out


@gpu
def test_memory_plan_is_exact_with_row_outputs_cuda(monkeypatch):
    """The planner's bytes equal the allocator's for a float32 step with kernels that store two row
    values, kept and donated; every fused update still writes its param and moments in place."""
    from truestar.ir.core import eval_dim, symbol
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 10)).eval()
    prog = ir.import_module(copy.deepcopy(model), (torch.randn(2, 32),), dynamic_shapes=({0: Dim("B", max=128)},))
    step = T.build_train_step(prog, T.CrossEntropy(), T.AdamW(1e-2, weight_decay=0.01), params=model)
    for k in OFF:
        monkeypatch.setattr(LW, k, "1")
    cp = compile_program(step.program, "cuda", "float32", graphs="off")
    multi = [s for _, s in cp.plan.all_steps() if type(s).__name__ == "MultiKernelStep"]
    outs = sorted(len(s.outs) for s in multi)
    # 6 AdamW updates (param and two moments); with the fpstrict hook the weights' updates run in
    # their gradient's kernel, which also stores the gradient (compiler/lower.py _wgrad_groups): 3, or
    # 2 with the linear cross entropy on (its kernel computes the last weight's gradient itself)
    fused = sum(1 for s in multi if getattr(s.ck.kernel, "wgrad_update", False))
    from truestar import fpstrict
    from truestar.ir import fused_ce
    lce = fused_ce.LINEAR
    assert fused == ((2 if lce else 3) if fpstrict.installed() else 0)
    assert all(len(s.outs) == 4 for s in multi if getattr(s.ck.kernel, "wgrad_update", False))
    bundled = outs.count(6)     # the two [64] bias updates in one kernel (Lowering._update_bundles)
    assert outs.count(3) + 2 * bundled == 6 - fused and outs.count(2) >= 3 \
        and len(outs) == outs.count(2) + 6 - bundled   # the weights' row values
    assert sum(1 for s in multi if {"any", "sum"} <= {n.op for n in s.nodes} and len(s.outs) == 2
               and all(len(z) > 0 for z in s.outs_sizes)) == 3     # row pairs; the scalar monitor tail pair has shape ()
    g0 = torch.Generator().manual_seed(1)
    base = []
    for v in step.program.inputs:
        if v.name in step.initial:
            t = step.initial[v.name].clone()
        elif v.name == "lr":
            t = torch.tensor(1e-2, dtype=torch.float64)
        elif v.type.dtype.is_floating_point:
            t = torch.randn(tuple(eval_dim(d, {symbol("B"): 32}) for d in v.type.shape), generator=g0)
        else:
            t = torch.randint(0, 10, tuple(eval_dim(d, {symbol("B"): 32}) for d in v.type.shape), generator=g0)
        base.append(t.to("cuda", torch.float32) if t.dtype.is_floating_point else t.cuda())
    ref = cp([t.clone() for t in base])
    cp([t.clone() for t in base])
    kept = [t.clone() for t in base]
    req, out = _measure(lambda: cp(kept))
    assert req == cp.memory_plan({"B": 32}, rounding=False).peak_bytes
    calls = []
    real = R.KernelStep.run_into
    monkeypatch.setattr(R.KernelStep, "run_into", lambda self, env, rt, j: (calls.append(self.name),
                                                                         real(self, env, rt, j))[1])
    ins = [t.clone() for t in base]
    torch.cuda.synchronize()
    req, out = _measure(lambda: cp(ins, donate=True))
    don = cp.memory_plan({"B": 32}, donate=True, rounding=False)
    assert req == don.peak_bytes
    assert len(calls) == cp.memory_plan({"B": 32}, donate=True).inplace_steps
    assert sum(1 for c in calls if c.endswith("_new")) == 6 - bundled    # each fused update (or bundle), once
    assert [_bits(a) for a in out] == [_bits(b) for b in ref]
    # the same values as the step without row outputs
    monkeypatch.setattr("truestar.compiler.lower.ROW_OUTPUTS", "0")
    off = compile_program(step.program, "cuda", "float32", graphs="off")
    assert cp.num_kernels <= off.num_kernels - 3
    assert [_bits(a) for a in off([t.clone() for t in base])] == [_bits(b) for b in ref]


@gpu
def test_fused_step_with_weight_copies_replays_from_a_cuda_graph_cuda():
    # TS780 (fixed 12-01, train/compiled.py _same_buffer): the weight copies are written to new
    # tensors on every call; a copy whose new tensor got its old block back from the caching
    # allocator was taken for an in place write, and capture (its own pool) then moved it. Which
    # copies did followed the plan's allocation order: this test xfailed at e3c7f4e6 and passed at
    # 5b7b0138 with no fix. Strict now. In a fresh process: the allocation pattern before capture
    # follows what ran before in the process.
    import subprocess
    import sys
    here = os.path.dirname(os.path.abspath(__file__))
    code = (f"import sys; sys.path.insert(0, {here!r}); import test_view_fusion as V; "
            "V._copies_graph_replay(); print('FRESH OK')")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=900)
    if "FRESH OK" not in r.stdout:
        raise AssertionError(f"in a fresh process:\n{r.stdout[-3000:]}\n{r.stderr[-6000:]}")


def _copies_graph_replay():
    make = lambda: _llama_step(torch.bfloat16, "adamw", weight_copies=True)     # noqa: E731
    plain, _, _, _ = _run(make, ROWS, steps=3)
    rep, _, _, _ = _run(make, ROWS, steps=3, graph=True)
    for x, y in zip(plain, rep):
        for u, v in zip(x, y):
            assert _bits(u) == _bits(v)


@gpu
def test_fused_step_replays_from_a_cuda_graph_cuda():
    make = lambda: _llama_step(torch.bfloat16, "adamw")     # noqa: E731
    plain, _, _, _ = _run(make, ROWS, steps=3)              # every fusion, the row reductions too
    rep, _, _, cs = _run(make, ROWS, steps=3, graph=True)
    for x, y in zip(plain, rep):
        for u, v in zip(x, y):
            assert _bits(u) == _bits(v)
    # every carried value the update writes stays in place: nothing new is copied back
    _, _, _, cs_off = _run(make, OFF, steps=3, graph=True)
    assert sorted(cs.copied_back) == sorted(cs_off.copied_back)
