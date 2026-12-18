"""Lumen E0 core on the CPU: types and decoders, reduction trees, exact fma, MMA semantics, the
tile IR lowering and contraction, and the spec emulator against direct evaluations."""
import math

import numpy as np
import pytest

from truestar import kernel as K
from truestar.kernel import triton_backend as tb
from truestar.lumen import mma, spec, tile, trees as T, types as TY
from truestar.lumen.errors import CODES, LumenError, Unsupported


# ------------------------------------------------------------------ types


def test_codes_in_range():
    assert all(1600 <= int(c[2:]) <= 1619 for c in CODES)


def test_fp8_decoders_and_families():
    codes = np.arange(256)
    ocp = TY.decode("e4m3", codes)
    fnuz = TY.decode("e4m3fnuz", codes)
    assert np.nanmax(ocp) == 448.0 and np.nanmax(fnuz) == 240.0
    assert np.isnan(ocp).sum() == 2            # S.1111.111
    assert np.isnan(fnuz).sum() == 1 and np.isnan(fnuz[0x80])
    assert TY.TYPES["e4m3"].maxval == 448.0 and TY.TYPES["e5m2"].maxval == 57344.0
    with pytest.raises(LumenError, match="TS1608"):
        TY.cast("e4m3", "e4m3fnuz", [1.0])     # family crossing needs a rounding mode
    with pytest.raises(LumenError, match="TS1608"):
        TY.cast("f32", "f16", [1.0])           # narrowing needs a rounding mode


def test_round_to_matches_numpy_half():
    x = np.random.default_rng(0).standard_normal(10000) * 1000
    np.testing.assert_array_equal(TY.round_to("f16", x, "rne"), x.astype(np.float16).astype(np.float64))
    np.testing.assert_array_equal(TY.round_to("f32", x, "rne"), x.astype(np.float32).astype(np.float64))
    r = TY.round_to("f16", np.array([1 + 2 ** -11, -(1 + 2 ** -11)]), "rz")
    assert r.tolist() == [1.0, -1.0]
    assert TY.round_to("e4m3", np.array([1e6]), "satfinite")[0] == 448.0


# ------------------------------------------------------------------ trees


def test_tree_kinds_and_fingerprints():
    seq = T.Tree.of(T.seq(), 8)
    pw = T.Tree.of(T.pairwise(), 8)
    bf = T.Tree.of(T.butterfly(), 8)
    assert seq.depth() == 7 and pw.depth() == 3 and bf.depth() == 3
    assert len({seq.fingerprint(), pw.fingerprint(), bf.fingerprint()}) == 3
    # swapping children does not change the order (IEEE add is commutative)
    swapped = T.Tree.from_nodes(8, 8, [(b, a) for a, b in pw.nodes], pw.root)
    assert swapped.fingerprint() == pw.fingerprint()
    # gpu_row with one lane, one warp and v = n is seq
    assert T.Tree.of(T.gpu_row(8, 1, 1, 1), 8).fingerprint() == seq.fingerprint()
    # gpu_row with v = 1, n lanes is the butterfly
    assert T.Tree.of(T.gpu_row(1, 8, 1, 1), 8).fingerprint() == bf.fingerprint()
    # a pairwise thread fold (Triton 3.8 and 3.9's tl.sum) with one lane and one warp is pairwise
    assert T.Tree.of(T.gpu_row(4, 1, 1, 2, "pairwise"), 8).fingerprint() == pw.fingerprint()
    assert T.gpu_row(4, 1, 1, 2, "seq") == T.gpu_row(4, 1, 1, 2)
    with pytest.raises(LumenError, match="TS1609"):
        T.gpu_row(4, 1, 1, 2, "butterfly")


def test_thread_fold_follows_the_triton_version():
    """Lumen's row tree folds a thread's elements the way the installed Triton's tl.sum does
    (measured on an L40S 2026-12-09: 3.8.0 and 3.9.0 pairwise, 3.7.1 a running sum)."""
    from truestar.lumen import ptx
    assert ptx.thread_fold("3.7.1") == "seq" and ptx.thread_fold("3.6.0") == "seq"
    assert ptx.thread_fold("3.8.0") == "pairwise" and ptx.thread_fold("3.9.0") == "pairwise"
    assert ptx.thread_fold("3.10.0+git1234") == "pairwise" and ptx.thread_fold("4.0.0") == "pairwise"
    S = ptx.TileSchedule("single", 4, 1024, 4, 4, "pairwise")
    assert S.tree() == T.gpu_row(4, 32, 4, 2, "pairwise")
    rng = np.random.default_rng(3)
    x = (rng.standard_normal((8, 1024)) * 3).astype(np.float32)
    got = T.instantiate(S.tree(), 1024).evaluate(x, "add", 0.0)
    # the model: a thread's 8 elements (rc, e) by adjacent pairs, then lanes and warps by halving
    a = x.reshape(8, 2, 4, 32, 4).transpose(0, 2, 3, 1, 4).reshape(8, 4, 32, 8)
    while a.shape[-1] > 1:
        a = (a[..., 0::2] + a[..., 1::2]).astype(np.float32)
    a = a[..., 0]
    for _ in range(2):
        while a.shape[-1] > 1:
            h = a.shape[-1] // 2
            a = (a[..., :h] + a[..., h:]).astype(np.float32)
        a = a[..., 0]
    np.testing.assert_array_equal(got, a)


def test_tree_evaluate_and_bound():
    rng = np.random.default_rng(1)
    x = (rng.standard_normal((16, 1000)) * np.exp2(rng.integers(-20, 20, (16, 1000)))).astype(np.float32)
    kind = T.gpu_row(1, 32, 4, 8)
    t = T.instantiate(kind, 1000)
    assert t.slots == 1024
    got = t.evaluate(x, "add", 0.0)
    exact = x.astype(np.float64).sum(1)
    assert np.all(np.abs(got - exact) <= t.error_bound(x))
    # seq evaluation equals a left fold in float32
    s = T.instantiate(T.seq(), 1000).evaluate(x, "add", 0.0)
    ref = x[:, 0].copy()
    for k in range(1, 1000):
        ref = (ref + x[:, k]).astype(np.float32)
    np.testing.assert_array_equal(s, ref)
    # chain of blocks starts from the neutral element
    c = T.instantiate(T.chain(256, T.gpu_row(4, 32, 2, 1)), 1000)
    assert c.slots == 1024 and c.evaluate(x, "max", -np.inf).tolist() == x.max(1).tolist()


# ------------------------------------------------------------------ exact fma


def test_fma32_is_correctly_rounded():
    rng = np.random.default_rng(2)
    a = (rng.standard_normal(200000) * np.exp2(rng.integers(-30, 30, 200000))).astype(np.float32)
    b = (rng.standard_normal(200000) * np.exp2(rng.integers(-30, 30, 200000))).astype(np.float32)
    c = (-(a.astype(np.float64) * b) * (1 + rng.standard_normal(200000) * 1e-7)).astype(np.float32)
    got = spec.fma32(a, b, c)
    from fractions import Fraction
    for i in range(0, 200000, 4001):    # spot check with exact rationals
        e = Fraction(float(a[i])) * Fraction(float(b[i])) + Fraction(float(c[i]))
        r = np.float32(float(e))         # float(Fraction) is correctly rounded to float64 ...
        # ... and from float64 to float32 can double round; compare with neighbours instead
        cand = [np.nextafter(r, -np.inf, dtype=np.float32), r, np.nextafter(r, np.inf, dtype=np.float32)]
        best = min(cand, key=lambda v: (abs(Fraction(float(v)) - e), int(np.float32(v).view(np.int32)) & 1))
        assert got[i] == best, (a[i], b[i], c[i], got[i], best)


# ------------------------------------------------------------------ MMA semantics


def test_mma_honors_table():
    m120 = mma.native_model("sm_120", "f16")
    m89 = mma.native_model("sm_89", "f16")
    assert (m120.width, m120.align) == (16, 25) and (m89.width, m89.align) == (8, 24)
    assert mma.honors(mma.Fdpa(16, 25), "sm_90", "f16")
    assert not mma.honors(mma.Fdpa(16, 25), "sm_89", "f16")
    assert set(mma.same_bits_archs("sm_120", "f16")) >= {"sm_90", "sm_100", "sm_120"}
    assert "sm_89" not in mma.same_bits_archs("sm_120", "f16")
    with pytest.raises(LumenError, match="TS1602"):
        mma.resolve(mma.Fdpa(16, 25), "sm_86", "f16")
    assert str(mma.resolve(mma.Native(), "sm_120", "f16")).startswith("native(sm_120")


def test_mma_chain_emulation_models():
    rng = np.random.default_rng(3)
    a = rng.standard_normal((8, 64)).astype(np.float16).astype(np.float64)
    b = rng.standard_normal((64, 8)).astype(np.float16).astype(np.float64)
    ieee = mma.emulate_chain(a, b, mma.IeeeFmaChain(), "sm_120", "f16")
    ex = mma.emulate_chain(a, b, mma.ExactRoundOnce(), "sm_120", "f16")
    nat = mma.emulate_chain(a, b, mma.Native(), "sm_120", "f16")
    decl = mma.emulate_chain(a, b, mma.Fdpa(16, 25), "sm_120", "f16")
    np.testing.assert_array_equal(nat, decl)      # sm_120 native is fdpa(16, 25)
    exact = a @ b
    for r in (ieee, ex, nat):
        assert np.max(np.abs(r - exact)) < 1e-3


# ------------------------------------------------------------------ tile IR


def _softmax():
    M, N = K.sym("M"), K.sym("N")
    x = K.buffer("x", (M, N))
    i, j = K.axis("i", M), K.axis("j", N)
    return K.kernel("softmax", [K.output("y", (i, j), K.softmax_weight(x[i, j], over=j))])


def _canon(k):
    from truestar.kernel import ir
    ck, im, om = ir.canonicalize(k)
    return ck, tb.plan(ck)


def test_lower_softmax_structure():
    ck, plan = _canon(_softmax())
    P = tile.lower_tile(ck, plan)
    ops = [n.op for n in P.nodes]
    assert len(P.reduces) == 2 and ops.count("reduce") == 2
    # float32 division is tl.math.div_rn in the Triton backend (OP-06): correctly rounded, declared
    assert "ex2_approx" in ops and "div_rn" in ops and "div_full" not in ops
    assert P.native_ops() == ["ex2_approx"]


def test_sqrt_and_sigmoid_follow_the_triton_backend():
    """sqrt is tl.math.sqrt_rn (declared); sigmoid is Triton's own 1 / (1 + exp(-x)), whose
    division is the native div.full."""
    M, N = K.sym("M"), K.sym("N")
    x = K.buffer("x", (M, N))
    i, j = K.axis("i", M), K.axis("j", N)
    k = K.kernel("k", [K.output("y", (i, j), K.sqrt(x[i, j]) + K.sigmoid(x[i, j]))])
    ck, plan = _canon(k)
    ops = [n.op for n in tile.lower_tile(ck, plan).nodes]
    assert "sqrt_rn" in ops and "sqrt_approx" not in ops and "div_full" in ops


def test_no_contraction_while_the_triton_launches_pin_fusion_off(monkeypatch):
    """Every Truestar Triton launch passes enable_fp_fusion=False, so Lumen's default program has
    no fma; the explicit contraction follows the pin if it is ever turned on."""
    M, N = K.sym("M"), K.sym("N")
    x = K.buffer("x", (M, N)); w = K.buffer("w", (N,)); b = K.buffer("b", (N,))
    i, j = K.axis("i", M), K.axis("j", N)
    v = x[i, j]
    ck, plan = _canon(K.kernel("k", [K.output("y", (i, j), v * w[j] + b[j])]))
    base = tile.lower_tile(ck, plan)
    for looped in (False, True):
        assert not any(n.op == "fma" for n in tile.for_mode(base, looped).nodes)
    monkeypatch.setattr(tb, "FP_FUSION", True)
    assert any(n.op == "fma" for n in tile.for_mode(base, looped=False).nodes)


def test_contraction_rules():
    M, N = K.sym("M"), K.sym("N")
    x = K.buffer("x", (M, N)); w = K.buffer("w", (N,)); b = K.buffer("b", (N,))
    i, j = K.axis("i", M), K.axis("j", N)
    v = x[i, j]
    k = K.kernel("k", [K.output("y", (i, j), v * 0.5 + w[j] * v - b[j] + K.sigmoid(v))])
    ck, plan = _canon(k)
    P = tile.for_mode(tile.lower_tile(ck, plan), looped=False, fusion=True)   # the explicit pass
    fmas = [n for n in P.nodes if n.op == "fma"]
    # (v*0.5 + w*v): first multiply fused; (... - b): no multiply; (... + sigmoid(v)): its native
    # division fused (rcp form); sigmoid's own 1 + exp is an add of no multiply
    assert len(fmas) == 2
    assert any(len(f.attr) > 2 and f.attr[2] for f in fmas)       # the rcp form of a division
    assert not any(n.op == "add" and n.ty == "f32" and P.nodes[n.args[1]].op == "div_full"
                   for n in P.nodes)


def test_unsupported_ops_raise():
    M, N = K.sym("M"), K.sym("N")
    x = K.buffer("x", (M, N))
    i, j = K.axis("i", M), K.axis("j", N)
    k = K.kernel("k", [K.output("y", (i, j), K.tanh(x[i, j]))])
    ck, plan = _canon(k)
    with pytest.raises(Unsupported, match="TS1601"):
        tile.lower_tile(ck, plan)


def test_spec_and_reference_rowsum():
    M, N = K.sym("M"), K.sym("N")
    x = K.buffer("x", (M, N))
    i, r = K.axis("i", M), K.axis("r", N)
    k = K.kernel("rs", [K.output("y", (i,), K.reduce_sum(r, x[i, r] * 2.0 + 1.0))])
    ck, plan = _canon(k)
    P = tile.for_mode(tile.lower_tile(ck, plan), looped=False)
    for rid in P.reduces:
        P.red[rid].tree = T.gpu_row(1, 32, 4, 8)
    rng = np.random.default_rng(4)
    xv = rng.standard_normal((5, 1000)).astype(np.float32)
    out, exact = spec.emulate(P, {"b0": xv}, {"s0": 5, "s1": 1000})
    assert exact     # adds and multiplies only: fully declared
    body = (xv + xv + np.float32(1.0)).astype(np.float32)   # x*2 is x+x, then + 1 (x+x has no mul)
    want = T.instantiate(T.gpu_row(1, 32, 4, 8), 1000).evaluate((body + np.float32(0)), "add", 0.0)
    np.testing.assert_array_equal(out["o0"], want)
    ref = spec.reference(P, {"b0": xv.astype(np.float64)}, {"s0": 5, "s1": 1000})
    np.testing.assert_allclose(ref["o0"], (2.0 * xv.astype(np.float64) + 1).sum(1), rtol=1e-12)


def test_routed_binds_positional_inputs_in_the_kernel_order():
    """A Routed kernel takes positional inputs as the Triton kernel does, in the declared input order
    (a kernel declaring y before x); binding them by sorted name gave Lumen swapped operands."""
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace
    from truestar.lumen.backend import Routed
    order = ["y", "x"]
    seen = {}

    class Tk:
        def _gather(self, args, kwargs):
            got = dict(zip(order, args))
            got.update(kwargs)
            return got

        def __call__(self, *args, **kwargs):
            return torch.zeros(2)

    class Lk:
        name = "stub"
        kernel = SimpleNamespace(inputs=[SimpleNamespace(name=n) for n in order],
                                 outputs=[SimpleNamespace(name="o")])

        def __call__(self, **got):
            seen.update({n: tuple(t.shape) for n, t in got.items()})
            return {"o": torch.zeros(2)}

    Routed(Tk(), Lk())(torch.zeros(2), torch.zeros(2, 3))
    assert seen == {"y": (2,), "x": (2, 3)}
