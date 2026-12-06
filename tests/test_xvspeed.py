"""Speed fixes of the same bits (cross vendor) mode that keep its bits (reports/xvspeed_0.3.md).

* A strict float32 same bits contraction launches with deterministic mode's output tile on its own
  K walk; the order key (the K walk) is the same bits mode's own, by construction.
* The kernel cache key names the round once fast functions and hashes their generated helpers, so a
  program compiled under another FAST_FUNCTIONS is never reused.
* The order free rewrite keeps the derived sizes of a kernel: a same bits training step over a
  dynamic batch binds the folded B x 64 sum (it failed with a ShapeError before).
* A tile kernel whose every sum is order free takes a BR that follows a static row count (the one
  row gradient norm ran 16 rows of which 15 were masked).
GPU tests compare bits against the code paths they replace on this GPU.
"""
import copy
import os
import tempfile

import pytest

torch = pytest.importorskip("torch")
os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_kcache_"))

from truestar import kernel as K  # noqa: E402
from truestar.kernel import Graph, ir  # noqa: E402
from truestar.kernel import compiler as kc  # noqa: E402
from truestar.kernel import reference as kref  # noqa: E402
from truestar.kernel import roundonce as R  # noqa: E402
from truestar.kernel import triton_backend as tb  # noqa: E402

GPU = torch.cuda.is_available()
HIP = bool(getattr(torch.version, "hip", None))
needs_gpu = pytest.mark.skipif(not GPU, reason="needs a CUDA or ROCm GPU")
SAME = dict(deterministic=True, math="round_once", order_free=True, portable_tensor_cores=True)


def _linear(N, Kd, rows, dtype="float32", act=None):
    g = Graph()
    x = g.input("x", tuple(rows) + (Kd,), dtype)
    w = g.input("w", (N, Kd), dtype)
    b = g.input("b", (N,), dtype)
    y = x @ g.transpose(w, 0, 1) + b
    (_, kern), = g.fuse({"y": act(g, y) if act else y})
    return kern


def _plan(kern, opts):
    return tb.generate(ir.canonicalize(kern)[0], opts)[1]


SHAPES = [((K.sym("M"),), 256, 64), ((2048,), 256, 64), ((K.sym("B"), 64), 64, 256), ((64,), 64, 2048),
          ((4096,), 1024, 1024), ((K.sym("M"),), 3000, 1500)]


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("sms", [26, 70, 132])
@pytest.mark.parametrize("rows,N,Kd", SHAPES)
def test_same_bits_tile_is_deterministic_modes_on_its_own_k_walk(monkeypatch, sms, rows, N, Kd, dtype):
    monkeypatch.setattr(tb, "device_limits", lambda: (sms, tb.REF_SMEM, tb.REF_MEMORY))
    kern = _linear(N, Kd, rows, dtype)
    p = _plan(kern, {"portable_tc": True, "deterministic": True})
    assert tb.portable_ieee(p)
    env = {s.name: 2048 for s in ir.canonicalize(kern)[0].symbols()}
    got = tb.default_config(p, env)
    own = tb.portable_pin(p, tb._contraction_default_walk(p, env))      # the same bits mode's walk
    q = copy.copy(p)
    q.portable = False
    det = tb._contraction_default_walk(q, env)                           # deterministic mode's tile
    assert tb.order_key(p, env, got) == tb.order_key(p, env, own)
    assert {k: got[k] for k in ("BK", "KTAIL", "SPLIT_K")} == {k: own[k] for k in ("BK", "KTAIL", "SPLIT_K")}
    assert got["SPLIT_K"] == 1
    for k in ("BM", "BN", "num_warps"):
        assert got[k] <= det[k] and got[k] > 0, (k, got, det)          # det's tile (or one fit to memory)
    assert tb.check_config(p, env, got) is None


def test_tf32_same_bits_tile_is_unchanged(monkeypatch):
    monkeypatch.setattr(tb, "device_limits", lambda: (26, tb.REF_SMEM, tb.REF_MEMORY))
    for dtype, extra in (("float32", {"allow_tf32": True}),):
        p = _plan(_linear(256, 64, (2048,), dtype), dict({"portable_tc": True, "deterministic": True}, **extra))
        assert not tb.portable_ieee(p)
        assert tb.default_config(p, {}) == tb.portable_pin(p, tb._contraction_default_walk(p, {}))


def _erf_kernel():
    N = K.sym("N")
    i = K.axis("i", N)
    x = K.buffer("x", (N,), "float32")
    return K.kernel("ro_erf", [K.output("y", (i,), ir.erf(x[i]), "float32")])


def test_cache_key_names_the_fast_functions(monkeypatch):
    """Before: the key carried FAST_VERSION alone, so an erf A/B in one process reused the kernels
    compiled with exp and log only (reports/xvendor_profile_0.3.md)."""
    k = _erf_kernel()
    opts = {"math": "round_once", "deterministic": True}
    keys = {}
    for fast in (R.FAST_FUNCTIONS, ("exp", "log"), ("exp", "log", "erf"), ()):
        monkeypatch.setattr(R, "FAST_FUNCTIONS", fast)
        keys[fast] = kc.kernel_key(k, "cuda", opts)
    assert len(set(keys.values())) == len(keys), keys
    monkeypatch.setattr(R, "FAST_FUNCTIONS", ("exp", "log", "erf", "tanh"))
    a = kc.kernel_key(k, "cuda", opts)
    monkeypatch.setattr(R, "FALLBACK_SINGLES", R.FALLBACK_SINGLES + 1)
    assert kc.kernel_key(k, "cuda", opts) != a                       # the fallback program differs
    monkeypatch.setattr(R, "FALLBACK_SINGLES", R.FALLBACK_SINGLES - 1)
    assert kc.kernel_key(k, "cuda", opts) == a
    orig = R._fast_triton
    monkeypatch.setattr(R, "_fast_triton", lambda n: orig(n).replace("ok = ok | one", "ok = ok | one  # patched"))
    assert kc.kernel_key(k, "cuda", opts) != a                       # a patched generator: its own key
    # a kernel without round once math has no fast part in its key at all
    monkeypatch.setattr(R, "_fast_triton", orig)
    assert kc.kernel_key(k, "cuda", {}) == kc.kernel_key(k, "cuda", {})
    assert "ro_fast" not in kc._key_text(ir.canonicalize(k)[0], "triton", {})


def test_fast_key_hashes_every_function_on_both_dialects():
    text = R.fast_key()
    assert text.startswith(f"v{R.FAST_VERSION};") and ",".join(sorted(R.FAST_FUNCTIONS)) in text
    assert f"fb{R.FALLBACK_SINGLES}" in text


def test_fallback_source_evaluates_single_values():
    for name in R.FAST_FUNCTIONS:
        src = R.triton_source([name])
        body = src[src.index(f"def _ro_{name}(x):"):]
        assert "while tl.max(tl.where(todo, 1, 0)) != 0:" in body
        assert f"_ro_{name}_f64(cur.to(tl.float32, bitcast=True))" in body
        assert f"if nbad <= {R.FALLBACK_SINGLES}:" in body
        assert f"tl.where(ok, yb, _ro_{name}_f64(x)" in body     # many: the whole block, as before


def _derived_sum_kernel():
    """A sum over a size no input dim carries: o = sum_i x[2 i], i < (H + 1) // 2."""
    x = ir.buffer("x", [ir.sym("H")])
    i = ir.axis("i", ir.sym("dOH"))
    load = ir.Load(x, (ir.strided([(i, 2)], 0),), pad=0.0)
    k = ir.kernel("k", [ir.output("o", [], ir.reduce_sum(i, load))])
    k.derive_size("dOH", ir.Derived("H", 1, 2, 0))
    return k


def test_order_free_rewrite_keeps_derived_sizes():
    """Before: _order_free_kernel rebuilt the kernel without its derived sizes, and a same bits
    training step over a dynamic batch failed: 'symbol d64xB is not the size of any input dim'."""
    k = _derived_sum_kernel()
    assert kref.bind_sizes(k, {"x": (17,)})["dOH"] == 9
    new, note = kc._order_free_kernel(k)
    assert note["applied"], note
    assert any(r.op == "osum" for r in new.reduces())
    assert new.derived == k.derived
    assert kref.bind_sizes(new, {"x": (17,)})["dOH"] == 9


def _osum_rows_kernel(rows):
    x = K.buffer("x", tuple(rows) + (64,), "float32")
    axes = [K.axis(f"r{n}", s) for n, s in enumerate(rows)]
    j = K.axis("j", 64)
    idx = tuple(axes) + (j,)
    return K.kernel("ss", [K.output("s", tuple(axes), K.reduce_sum(j, x[idx] * x[idx]), "float32")])


def test_order_free_row_sums_take_br_of_the_rows():
    for rows, want in (((1,), 1), ((3,), 4), ((40,), 16), ((K.sym("M"),), 16)):
        k, _ = kc._order_free_kernel(ir.canonicalize(_osum_rows_kernel(rows))[0])
        p = tb.plan(k)
        assert not tb.bits_follow_config(p, {"M": 5})
        assert tb.default_config(p, {"M": 5})["BR"] == want, rows
    # a plain sum keeps BR 16 at every row count (its tl.sum tree follows BR)
    p = tb.plan(ir.canonicalize(_osum_rows_kernel((1,)))[0])
    assert tb.default_config(p, {})["BR"] == 16


@needs_gpu
def test_order_free_one_row_sums_equal_at_every_br():
    k = _osum_rows_kernel((1,))
    x = (torch.randn(1, 64) * torch.exp2(torch.randint(-30, 30, (1, 64)).float())).cuda()
    outs = [K.compile(k, "cuda", order_free=True, _config=dict(BR=br, num_warps=4))(x=x) for br in (1, 2, 16)]
    assert all(torch.equal(outs[0].view(torch.int32), o.view(torch.int32)) for o in outs[1:])


@needs_gpu
@pytest.mark.parametrize("dtype", ["float32", "float16"])
@pytest.mark.parametrize("act", ["gelu", "tanh_gelu"])
def test_same_bits_tiles_give_one_set_of_bits(act, dtype):
    """Every output tile on the same bits K walk gives the same bits, also with a GELU epilogue whose
    erf or tanh pair leaves a few elements to the float64 fallback (the new per value path)."""
    if act == "gelu":
        fn = lambda g, y: g.pointwise(lambda v: v * 0.5 * (ir.erf(v * 0.7071067811865476) + 1.0), y)  # noqa: E731
    else:
        fn = lambda g, y: g.pointwise(  # noqa: E731
            lambda v: v * 0.5 * (ir.tanh((v + v * v * v * 0.044715) * 0.7978845608028654) + 1.0), y)
    kern = _linear(256, 64, (K.sym("M"),), dtype, act=fn)
    g = torch.Generator().manual_seed(3)
    x = torch.randn(2048, 64, generator=g)
    x[::97, 5] = 0.0
    w, b = torch.randn(256, 64, generator=g) * 0.2, torch.randn(256, generator=g)
    x, w, b = (t.to(getattr(torch, dtype)).cuda() for t in (x, w, b))
    outs = []
    env = {s.name: 2048 for s in ir.canonicalize(kern)[0].symbols()}
    for bm, bn, warps, stages in ((128, 64, 4, 2), (16, 64, 2, 3), (64, 64, 4, 2), (32, 32, 4, 2)) + (((16, 16, 1, 3),) if dtype == "float32" else ()):
        p = _plan(kern, {"portable_tc": True, "deterministic": True})
        own = tb.default_config(p, env)
        cfg = dict(own, BM=bm, BN=bn, num_warps=warps, num_stages=stages)
        outs.append(K.compile(kern, "cuda", _config=cfg, **SAME)(x=x, w=w, b=b))
    outs.append(K.compile(kern, "cuda", **SAME)(x=x, w=w, b=b))             # the default (det's tile)
    for o in outs[1:]:
        assert torch.equal(outs[0].view(torch.int32), o.view(torch.int32))


@needs_gpu
def test_same_bits_training_over_a_dynamic_batch():
    """Before: ShapeError 'kernel train_step_Encoder:%ms_sum: symbol d64xB is not the size of any input
    dim' on the first step. Now it runs, gives a finite loss, and two builds give the same bits. (Its
    bits are not the static batch import's: a static K of 2048 rows takes the deterministic K chunks,
    a symbolic one keeps one chain, triton_backend.det_k_chunk; true before this fix as well.)"""
    if HIP and not hasattr(torch, "export"):
        pytest.skip("torch.export")
    from truestar import train as T
    from truestar.dayone import models
    from truestar.fingerprint.models import portable_init, portable_normal
    from truestar.train.compiled import CompiledTrainStep
    (mi, (name, model, shape)), = [(i, m) for i, m in enumerate(models()) if m[0] == "transformer"]
    portable_init(model, 100 + mi)
    model = model.float().eval()
    x = portable_normal(0, 20 + mi, (8,) + tuple(shape[1:]))
    y = portable_normal(0, 30 + mi, (8, 64, 16))
    B = torch.export.Dim("B", min=1, max=256)
    outs = {}
    for arm in ("first", "second"):
        prog = ir_import(model, x, {0: B})
        step = T.build_train_step(prog, T.MSE(), T.SGD(1e-2, momentum=0.9), params=model)
        cs = CompiledTrainStep(step, "cuda", "float32", same_bits=True)
        xg, yg = x.cuda(), y.cuda()
        res = [cs(xg, yg, lr=1e-2) for _ in range(2)]
        torch.cuda.synchronize()
        outs[arm] = [torch.stack([r[0].float().reshape(()), r[1].float().reshape(())]).cpu() for r in res]
    assert all(bool(torch.isfinite(a).all()) for a in outs["first"])
    for a, b in zip(outs["first"], outs["second"]):
        assert torch.equal(a.view(torch.int32), b.view(torch.int32)), (a, b)


def ir_import(model, x, dyn):
    from truestar import ir as tir
    if dyn is None:
        return tir.import_module(model, (x,))
    return tir.import_module(model, (x,), dynamic_shapes=(dyn,))


def _stack_kernel(n, L, nan_check=False):
    bufs = [K.buffer(f"x{i}", (L,), "float32") for i in range(n)]
    tot = None
    for i, b in enumerate(bufs):
        j = K.axis(f"j{i}", L)
        s = K.reduce_sum(j, b[j] * b[j])
        tot = s if tot is None else tot + s
    r = K.axis("r", 1)            # one row, as the gradient norm's kernel has (its 0 dim output, kept)
    return K.kernel("stack", [K.output("o", (r,), tot, "float32")])


def test_one_row_order_free_sums_are_stacked():
    for n, L, want in ((20, 64, True), (2, 1000, True), (1, 64, False)):
        k, note = kc._order_free_kernel(ir.canonicalize(_stack_kernel(n, L))[0])
        p = tb.plan(k)
        assert tb.stacks_osums(p) == want, (n, L)
        src = tb.generate(k, {"deterministic": True})[0]
        assert ("srid" in src) == want
    # rows above one keep one sum after another
    k, _ = kc._order_free_kernel(ir.canonicalize(_osum_rows_kernel((3,)))[0])
    assert not tb.stacks_osums(tb.plan(k))
    # the cache key moves with the stacked program
    k = ir.canonicalize(_stack_kernel(3, 64))[0]
    k2, _ = kc._order_free_kernel(k)
    assert "osum_stack=v" in kc._key_text(ir.canonicalize(k2)[0], "triton", {})
    assert "osum_stack=v" not in kc._key_text(k, "triton", {})


@needs_gpu
@pytest.mark.parametrize("n,L", [(2, 64), (20, 64), (70, 64), (20, 1000), (9, 4096)])
def test_stacked_order_free_sums_equal_the_definition(n, L, monkeypatch):
    """Each stacked row gives the order free sum of its own terms (kernel/ordersum.py, the
    definition), added in the program's order; hard terms: subnormal, huge, signed zeros, NaN, inf.
    The float64 first call check is off here: a float32 square that overflows to inf is the point,
    and the float64 reference keeps it finite."""
    from truestar.kernel import ordersum as O
    monkeypatch.setenv("TRUESTAR_VERIFY", "0")
    g = torch.Generator().manual_seed(n * 7 + L)
    xs = []
    for i in range(n):
        x = torch.randn(L, generator=g) * torch.exp2(torch.randint(-60, 60, (L,), generator=g).float())
        if i % 5 == 1:
            x = x * 1e-22                                  # squares underflow to subnormals or zero
        if i % 7 == 3:
            x[0] = 3e19                                    # a square overflows: +inf
        if i == 4 and n > 10:
            x[2] = float("nan")
        xs.append(x)
    k = _stack_kernel(n, L)
    got = K.compile(k, "cuda", order_free=True)(**{f"x{i}": x.cuda() for i, x in enumerate(xs)}).cpu()
    want = None
    for x in xs:
        s = O.order_free_sum((x * x).reshape(1, L), 1).reshape(())
        want = s if want is None else want + s
    assert torch.equal(got.reshape(()).view(torch.int32), want.reshape(()).view(torch.int32)) or (
        torch.isnan(got).all() and torch.isnan(want).all()), (got, want)
    # and every BR gives those bits (the program has one row)
    for br in (1, 4):
        o = K.compile(k, "cuda", order_free=True, _config=dict(BR=br, num_warps=4))(
            **{f"x{i}": x.cuda() for i, x in enumerate(xs)}).cpu()
        assert torch.equal(o.view(torch.int32), got.view(torch.int32))
