"""Conformance corpus of docs/SEMANTICS.md, section "Reductions and normalizations".

Ops: sum, mean, any, all, amax, amin, cumsum, softmax (with temperature), log_softmax, layer_norm,
rms_norm, group_norm, batch_norm, and the order free sum mode (policy_invariant) of the compiled CPU
executor. Reference rules run on the float64 reference interpreter; compiled rules batch many cases
into one program per shape so the file compiles few numba kernels.
"""

from __future__ import annotations

import contextlib
import functools
import inspect
import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import semharness as sh
import truestar
from truestar import Tensor, ops
from truestar.frontend.errors import FrontendError, FrontendShapeError, StaticValueError, UnsupportedConstructError
from truestar.kernel import ordersum

INF, NAN = math.inf, math.nan


# ----------------------------------------------------------------------------- local helpers

@contextlib.contextmanager
def refused(cls, code, match=None):
    """The block raises ``cls`` (matching ``match``) whose ``code`` or text names ``code``."""
    with pytest.raises(cls, match=match) as info:
        yield info
    e = info.value
    assert code in f"{getattr(e, 'code', '')} {e}", (code, e)



def seq64(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """The float64 sum of ``x`` along ``dim`` with one accumulator from +0.0, in index order."""
    x = x.double().movedim(dim, -1)
    acc = torch.zeros(x.shape[:-1], dtype=torch.float64)
    for k in range(x.shape[-1]):
        acc = acc + x[..., k]
    return acc


def ulps(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Distance in float32 ulps between two float tensors (both rounded to float32)."""
    def key(t):
        i = t.float().contiguous().view(torch.int32).long()
        return torch.where(i < 0, -(i & 0x7FFFFFFF), i)
    return (key(a) - key(b)).abs()


def same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    return sh.bits(a) == sh.bits(b)


def wide_rows(n: int, m: int, seed: int, spread: int) -> torch.Tensor:
    """float32 rows of Gaussian terms with exponents spread over 2**-spread to 2**spread."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, m, generator=g, dtype=torch.float64)
    e = torch.randint(-spread, spread + 1, (n, m), generator=g).double()
    return (x * torch.exp2(e)).float()


@functools.lru_cache(maxsize=None)
def _pi_executor():
    from truestar.compiler import CompiledExecutor
    return CompiledExecutor("cpu", "float32", policy_invariant=True)


def run_pi(fn, *inputs):
    """``fn`` compiled by the CPU executor with policy_invariant=True (order free row sums)."""
    params = list(inspect.signature(fn).parameters)
    fn.__annotations__ = {p: Tensor[tuple(x.shape) + (sh._DT_NAME[x.dtype],)] for p, x in zip(params, inputs)}
    return truestar.native(executor=_pi_executor())(fn)(*inputs)


def kernel_reduces(ex) -> list:
    """[(order_free note, [reduce ops])] of every kernel step of ``ex``'s last compiled program."""
    out = []
    for st in ex.last.plan.steps:
        ck = getattr(st, "ck", None)
        if ck is not None and hasattr(ck, "kernel"):
            out.append((getattr(ck, "order_free", None), [r.op for r in ck.kernel.reduces()]))
    return out


def steps_of(ex) -> list:
    """The step lines of ``ex``'s last compile report ("kernel ...", "fallback ...", "library ...")."""
    return [ln.strip() for ln in str(ex.last.report).splitlines()
            if ln.strip().startswith(("kernel ", "fallback ", "library ", "layout "))]


# ----------------------------------------------------------------------------- corpus

X_WIDE = wide_rows(64, 257, seed=1, spread=30)          # exponent spread 2**-30 .. 2**30 per row
Y3 = wide_rows(6, 63, seed=2, spread=20).reshape(6, 7, 9)
XN = sh.seeded(16, 33, seed=3, scale=4.0)
WN, BN = sh.seeded(33, seed=4), sh.seeded(33, seed=5)
X4 = sh.seeded(4, 6, 3, 5, seed=6)
C6 = sh.seeded(6, seed=7)
V6 = sh.seeded(6, seed=8).abs() + 0.5

_NAN_A, _NAN_B, _NAN_NEG = 0x7FC00001, 0x7FC12345, 0xFFC00ABC
SPECIAL_ROWS = sh.tensor_from_bits([
    _NAN_A, 0x3F800000, _NAN_B, 0x40000000,        # two NaNs: the first in index order wins in amax
    0x3F800000, _NAN_B, _NAN_A, 0x40000000,        # the same NaNs the other way round
    _NAN_NEG, 0x3F800000, 0x40000000, 0x7F800000,  # a negative NaN and +inf
    0x00000001, 0x00000002, 0x80000001, 0x007FFFFF,  # subnormals
    0x80000000, 0x00000000, 0x80000000, 0x80000000,  # -0, +0, -0, -0
    0x00000000, 0x80000000, 0x00000000, 0x00000000,  # +0, -0, +0, +0
    0x80000000, 0x80000000, 0x80000000, 0x80000000,  # all -0
    0x7F800000, 0x3F800000, 0xFF800000, 0x40000000,  # +inf and -inf
    0x7F800000, 0x3F800000, 0x7F800000, 0x40000000,  # +inf only
    0xFF800000, 0xFF800000, 0xFF800000, 0xFF800000,  # all -inf
    0x3F800000, 0xFF800000, 0x40000000, 0xFF800000,  # some -inf
]).reshape(11, 4)


def f_rows(x):
    return (ops.sum(x, dim=1), ops.mean(x, dim=1), ops.amax(x, dim=1), ops.amin(x, dim=1),
            ops.any(x, dim=1), ops.all(x, dim=1))


def f_specials(x):
    return (ops.sum(x, dim=1), ops.amax(x, dim=1), ops.amin(x, dim=1), ops.any(x, dim=1), ops.all(x, dim=1),
            ops.softmax(x, dim=1), ops.log_softmax(x, dim=1), ops.cumsum(x, dim=1))


def f_multi(y):
    return (ops.sum(y, dim=(1, 2)), ops.sum(y, dim=(0, 2)), ops.sum(y), ops.sum(y, dim=-1, keepdim=True),
            ops.amax(y, dim=(0, -1), keepdim=True), ops.mean(y, dim=[-3], keepdim=False),
            ops.any(y, dim=(1, 2), keepdim=True), ops.amin(y))


def f_norms(x, w, b, x4, c, v):
    return (ops.softmax(x, dim=-1), ops.softmax(x, dim=0, temperature=0.5), ops.log_softmax(x, dim=-1),
            ops.layer_norm(x, [33], w, b, 1e-5), ops.rms_norm(x, [33], w, 1e-6),
            ops.group_norm(x4, 3, c, v, 1e-5), ops.batch_norm(x4, c, v, c, v, False, 0.1, 1e-5))


def f_bn_train(x4, c, v):
    return ops.batch_norm(x4, c, v, c, v, True, 0.1, 1e-5)


def f_fallbacks(y):
    return ops.layer_norm(y, [7, 9]), ops.cumsum(y, dim=-1)


@functools.lru_cache(maxsize=None)
def cpu(name: str):
    """The compiled CPU (float32) outputs of the named corpus program, with its steps and reduces."""
    ex = sh.executor("cpu")
    fn, inputs = {
        "rows": (f_rows, (X_WIDE,)),
        "rows5": (f_rows, (X_WIDE[:5].contiguous(),)),
        "specials": (f_specials, (SPECIAL_ROWS,)),
        "multi": (f_multi, (Y3,)),
        "norms": (f_norms, (XN, WN, BN, X4, C6, V6)),
        "norms1": (f_norms, (XN[:1].contiguous(), WN, BN, X4[:1].contiguous(), C6, V6)),
        "bn_train": (f_bn_train, (X4, C6, V6)),
        "fallbacks": (f_fallbacks, (Y3,)),
    }[name]
    f = sh.native(fn, *inputs, executor="cpu")
    out = f(*inputs)
    again = f(*inputs)
    return {"out": out, "again": again, "steps": steps_of(ex), "reduces": kernel_reduces(ex)}


@functools.lru_cache(maxsize=None)
def ref(name: str):
    fn, inputs = {"rows": (f_rows, (X_WIDE,)), "specials": (f_specials, (SPECIAL_ROWS,)),
                  "multi": (f_multi, (Y3,)), "norms": (f_norms, (XN, WN, BN, X4, C6, V6)),
                  "bn_train": (f_bn_train, (X4, C6, V6)), "fallbacks": (f_fallbacks, (Y3,))}[name]
    return sh.run(fn, *inputs)


# ============================================================================= shared reduction rules


def red_dims(x, d, k):
    return ops.sum(x, dim=d, keepdim=k)


def _three_shapes(opf):
    def g(x):
        return opf(x, dim=(0, -1), keepdim=True), opf(x, dim=-2), opf(x)
    return g


def _dim2(opf):
    def g(x):
        return opf(x, dim=2)
    return g


@pytest.mark.semantics("SEM-REDUCE-1", "SEM-REDUCE-2")
def test_dims_and_keepdim_ref():
    x = sh.seeded(2, 3, 4, seed=11, dtype=torch.float64)
    cases = [(None, False, ()), (None, True, (1, 1, 1)), (1, False, (2, 4)), (-1, True, (2, 3, 1)),
             ((0, 2), False, (3,)), ((-3, -1), True, (1, 3, 1)), ((), False, ()), ((), True, (1, 1, 1))]
    for d, k, shape in cases:
        got = sh.run(red_dims, x, d, k)
        dims = list(range(3)) if d is None or d == () else ([d] if isinstance(d, int) else list(d))
        want = x.sum(dim=dims, keepdim=k)
        assert tuple(got.shape) == shape, (d, k, got.shape)
        assert torch.allclose(got, want, rtol=1e-15, atol=1e-15)
    for opf in (ops.mean, ops.any, ops.all, ops.amax, ops.amin):
        a, b, c = sh.run(_three_shapes(opf), x)
        assert tuple(a.shape) == (1, 3, 1) and tuple(b.shape) == (2, 4) and tuple(c.shape) == ()


@pytest.mark.semantics("SEM-REDUCE-1")
def test_dim_refusals():
    x = sh.seeded(2, 3)
    for d in (2, -3):
        with refused(FrontendShapeError, code="shape_mismatch"):
            sh.run(red_dims, x, d, False)
    for opf in (ops.amax, ops.cumsum, ops.softmax, ops.log_softmax):
        with refused(FrontendShapeError, code="shape_mismatch"):
            sh.run(_dim2(opf), x)

    def dyn(x, d):
        return ops.sum(x, dim=d)

    def dynk(x, k):
        return ops.sum(x, dim=1, keepdim=k)
    with refused(StaticValueError, code="not_static"):
        sh.run(dyn, x, torch.tensor(1))
    with refused(StaticValueError, code="not_static"):
        sh.run(dynk, x, torch.tensor(True))


@pytest.mark.semantics("SEM-REDUCE-3")
def test_repeated_dim_is_a_shape_error():
    def g(x):
        return ops.sum(x, dim=[1, -1])
    with pytest.raises(FrontendShapeError):
        sh.run(g, sh.seeded(2, 3))


@pytest.mark.semantics("SEM-REDUCE-4")
def test_cpu_multi_dim_order():
    got, steps = cpu("multi")["out"], cpu("multi")["steps"]
    s12, s02, sall, s_last, amx, mn, anyk, amn = got
    # neighbouring dims are one axis, last dim fastest, one float64 accumulator
    assert same_bits(s12, seq64(Y3.reshape(6, 63), 1).float())
    assert same_bits(sall, seq64(Y3.reshape(1, -1), 1).float()[0])
    # dims 0 and 2 are two runs: dim 2 first, its result rounded to float32, then dim 0
    inner = seq64(Y3, 2)
    assert same_bits(s02, seq64(inner.float(), 0).float())
    assert not same_bits(s02, seq64(inner, 0).float())     # the corpus shows the intermediate rounding
    assert sum(1 for s in steps if s.startswith("kernel ") and "sum" in s) >= 3
    sh.golden("reductions/multi_dims", s12, s02, sall, s_last, amx, mn, anyk.to(torch.uint8), amn)
    r = ref("multi")
    for a, b in zip(got, r):
        assert a.shape == b.shape
        if a.dtype == torch.bool:
            assert torch.equal(a, b)
        else:
            assert (a.double() - b).abs().max() <= 1e-6 * (Y3.abs().sum().item())


@pytest.mark.semantics("SEM-REDUCE-5")
def test_cpu_determinism_and_batch_independence():
    full, again, five = cpu("rows")["out"], cpu("rows")["again"], cpu("rows5")["out"]
    for a, b, c in zip(full, again, five):
        assert same_bits(a, b)
        assert same_bits(a[:5].contiguous(), c)
    n, n1 = cpu("norms")["out"], cpu("norms1")["out"]
    for k in (0, 2, 3, 4):                        # row ops over dim -1: row 0 alone has the same bits
        assert same_bits(n[k][:1].contiguous(), n1[k])
    assert same_bits(n[5][:1].contiguous(), n1[5])  # group_norm: sample 0 alone
    assert same_bits(n[6][:1].contiguous(), n1[6])  # eval batch_norm: per element


# ============================================================================= sum


def s_all(x):
    return ops.sum(x)


def s_row(x):
    return ops.sum(x, dim=1)


@pytest.mark.semantics("SEM-SUM-1")
def test_sum_dtype_float_and_int64():
    for dt in (torch.float32, torch.float64, torch.float16, torch.bfloat16):
        x = torch.ones(2, 3, dtype=dt)
        assert sh.native(s_row, x).program.outputs[0].type.dtype == dt
    got = sh.run(s_row, torch.tensor([[1, 2, 3], [-4, 5, 2 ** 40]], dtype=torch.int64))
    assert got.dtype == torch.int64 and got.tolist() == [6, 2 ** 40 + 1]


@pytest.mark.semantics("SEM-SUM-1")
def test_sum_small_int_and_bool_promote_to_int64():
    for x in (torch.tensor([[1, 2, 3]], dtype=torch.int32), torch.tensor([[True, False, True]]),
              torch.tensor([[200, 100, 1]], dtype=torch.uint8)):
        got = sh.run(s_row, x)
        assert got.dtype == torch.int64 and got.tolist() == x.sum(1).tolist()


@pytest.mark.semantics("SEM-SUM-1")
def test_cpu_int32_sum_accumulates_in_int64():
    x = torch.tensor([[1, 2, 3], [2 ** 30, 2 ** 30, 2 ** 30]], dtype=torch.int32)
    got = sh.run(s_row, x, executor="cpu")
    assert got.dtype == torch.int64 and got.tolist() == [6, 3 * 2 ** 30]


@pytest.mark.semantics("SEM-SUM-2")
def test_sum_reference_float64():
    x = X_WIDE.double()
    got = sh.run(s_row, X_WIDE)
    assert got.dtype == torch.float64
    assert torch.allclose(got, x.sum(1), rtol=0, atol=1e-12 * x.abs().sum().item())
    e = sh.run(s_row, torch.zeros(3, 0))
    assert e.tolist() == [0.0, 0.0, 0.0] and sh.as_bits(e) == [0, 0, 0]


@pytest.mark.semantics("SEM-SUM-3")
def test_cpu_sum_is_sequential_float64_rounded_once():
    s = cpu("rows")["out"][0]
    assert s.dtype == torch.float32
    assert same_bits(s, seq64(X_WIDE, 1).float())
    assert ["sum"] in [r for _, r in cpu("rows")["reduces"]] or any("sum" in r for _, r in cpu("rows")["reduces"])
    sh.golden("reductions/sum_wide_rows", s)


def f_spread(x):
    return ops.sum(x, dim=1)


@pytest.mark.semantics("SEM-SUM-4")
def test_sum_exponent_spread_loses_low_terms_in_order():
    rows = torch.tensor([[2.0 ** 60, 1.0, -(2.0 ** 60), 0.0],
                         [2.0 ** 60, -(2.0 ** 60), 1.0, 0.0],
                         [2.0 ** 30, 2.0 ** -20, -(2.0 ** 30), 0.0],
                         [2.0 ** 127, 2.0 ** 127, -(2.0 ** 127), -(2.0 ** 127)]], dtype=torch.float32)
    c = sh.run(f_spread, rows, executor="cpu")
    assert c.tolist() == [0.0, 1.0, 2.0 ** -20, 0.0]
    r = sh.run(f_spread, rows)
    assert r.tolist() == [0.0, 1.0, 2.0 ** -20, 0.0]
    sh.golden("reductions/sum_spread", c)


@pytest.mark.semantics("SEM-SUM-5")
def test_sum_special_values():
    c, r = cpu("specials")["out"][0], ref("specials")[0]
    bits = sh.as_bits(c)
    # NaN rows: the compiled CPU sum returns the default quiet NaN, the payload is not kept
    assert bits[0:3] == [0x7FC00000] * 3
    assert all(math.isnan(v) for v in r[0:3].tolist())
    assert bits[3] == 0x00800001                       # subnormals add exactly: 1 + 2 - 1 + 0x7fffff
    assert bits[4:7] == [0, 0, 0]                      # every zero total is +0, all -0 included
    assert sh.as_bits(r[4:7].float()) == [0, 0, 0]
    assert math.isnan(c[7].item()) and math.isnan(r[7].item())      # +inf and -inf
    assert c[8].item() == INF and r[8].item() == INF
    assert c[9].item() == -INF and c[10].item() == -INF
    sh.golden("reductions/sum_specials", c)


@pytest.mark.semantics("SEM-SUM-6")
def test_cpu_sum_overflow_returns_infinity():
    def f(x):
        return ops.sum(x, dim=1)
    o = torch.tensor([[3e38, 3e38], [3e38, -3e38], [-3e38, -3e38]])
    got = sh.run(f, o, executor="cpu")
    assert got.tolist() == [INF, 0.0, -INF]


@pytest.mark.semantics("SEM-SUM-6")
def test_check_passes_only_a_correctly_rounded_infinity():
    from truestar.kernel import verify
    ref = torch.tensor([6e38, -6e38, 1e38, -6e38, 3.0e38], dtype=torch.float64)
    for k, ok in ((0, True), (1, True), (2, False), (4, False)):
        out = torch.tensor([math.copysign(INF, ref[k].item())], dtype=torch.float32)
        for cmp in (verify.compare_torch, verify.compare_numpy):
            c = cmp("y", out if cmp is verify.compare_torch else out.numpy(), ref[k:k + 1], 1e-5)
            assert c.ok == ok and (ok or "infinities differ" in c.detail), (k, cmp.__name__)
    wrong_sign = verify.compare_torch("y", torch.tensor([INF]), ref[3:4], 1e-5)
    assert not wrong_sign.ok
    def f(x):
        return ops.sum(x, dim=1)
    assert sh.run(f, torch.tensor([[3e38, 3e38], [1.0, 2.0]]), executor="cpu").tolist() == [INF, 3.0]


@pytest.mark.semantics("SEM-SUM-7")
def test_half_precision_sum_rounds_through_float32():
    def f(x):
        return ops.sum(x)
    t = torch.tensor([1.0, 2.0 ** -11, 2.0 ** -24], dtype=torch.float16)
    got = sh.run(f, t, executor="cpu16")
    exact = sh.run(f, t).item()
    assert exact == 1.0 + 2.0 ** -11 + 2.0 ** -24
    assert float(np.float16(np.float64(exact))) == 1.0 + 2.0 ** -10     # correctly rounded once
    assert got.dtype == torch.float16 and got.item() == 1.0       # rnd16(rnd32(S)), a tie to even
    x = sh.seeded(16, 300, seed=9, dtype=torch.bfloat16)
    g = sh.run(s_row, x, executor="cpubf16")
    assert same_bits(g, seq64(x, 1).float().to(torch.bfloat16))
    sh.golden("reductions/sum_bf16_rows", g)


@pytest.mark.semantics("SEM-SUM-8")
def test_cpu_integer_reductions_exact():
    def f(x):
        return ops.sum(x, dim=1), ops.amax(x, dim=1), ops.amin(x, dim=1), ops.cumsum(x, dim=1), ops.any(x, dim=1)
    i = torch.tensor([[3, -7, 5, 2 ** 50], [0, 0, -1, 0]], dtype=torch.int64)
    s, mx, mn, cs, an = sh.run(f, i, executor="cpu")
    assert s.dtype == torch.int64 and s.tolist() == [2 ** 50 + 1, -1]
    assert mx.tolist() == [2 ** 50, 0] and mn.tolist() == [-7, -1]
    assert cs.tolist() == i.cumsum(1).tolist() and an.tolist() == [True, True]
    steps = steps_of(sh.executor("cpu"))
    assert sum(1 for s_ in steps if s_.startswith("library ")) >= 4


# ============================================================================= order free sums (policy_invariant)

OF_ROWS = wide_rows(32, 101, seed=12, spread=12)
OF_ROWS[0] = -0.0
OF_ROWS[1, 5] = INF
OF_ROWS[2, 5], OF_ROWS[2, 7] = INF, -INF
OF_ROWS[3, 9] = NAN
OF_ROWS[4] = sh.tensor_from_bits(list(range(1, 102)))
OF_PERM = torch.randperm(101, generator=torch.Generator().manual_seed(13))


def of_sum(x):
    return ops.sum(x, dim=1)


def of_rows(x):
    return ops.softmax(x, dim=1), ops.layer_norm(x, [50])


@pytest.mark.semantics("SEM-OSUM-1")
def test_order_free_sum_definition_and_order_freedom():
    a = run_pi(of_sum, OF_ROWS)
    notes = kernel_reduces(_pi_executor())
    assert notes and notes[0][0]["applied"] and notes[0][1] == ["osum"]
    assert same_bits(a, ordersum.order_free_sum(OF_ROWS, 1))
    assert same_bits(a, torch.from_numpy(ordersum.order_free_sum_numpy(OF_ROWS.numpy(), 1)))
    b = run_pi(of_sum, OF_ROWS[:, OF_PERM].contiguous())
    assert same_bits(a, b)
    exact = seq64(OF_ROWS[5:], 1)
    bound = torch.from_numpy(ordersum.error_bound(OF_ROWS[5:], 1).numpy()) + exact.float().double().abs() * 2.0 ** -24
    assert ((a[5:].double() - exact).abs() <= bound).all()
    sh.golden("reductions/osum_rows", a)


@pytest.mark.semantics("SEM-OSUM-1")
def test_order_free_mode_covers_row_reductions():
    y = sh.seeded(8, 50, seed=2)
    p = OF_PERM[OF_PERM < 50]
    s1, l1 = run_pi(of_rows, y)
    notes = kernel_reduces(_pi_executor())
    assert all(n["applied"] for n, _ in notes)
    assert sorted(op for _, ops_ in notes for op in ops_) == ["max", "osum", "osum", "osum"]
    s2, l2 = run_pi(of_rows, y[:, p].contiguous())
    assert same_bits(s1[:, p].contiguous(), s2) and same_bits(l1[:, p].contiguous(), l2)
    plain = cpu("rows")["reduces"]
    assert all(n is None for n, _ in plain) and all("osum" not in r for _, r in plain)


@pytest.mark.semantics("SEM-OSUM-2")
def test_order_free_sum_special_values():
    a = sh.as_bits(run_pi(of_sum, OF_ROWS))
    assert a[0] == 0                       # all -0 terms: +0
    assert a[1] == 0x7F800000              # +inf
    assert a[2] == 0x7FC00000 and a[3] == 0x7FC00000   # +inf with -inf, a NaN: the default NaN
    assert a[4] == sum(range(1, 102))      # subnormal terms add exactly


def of_spread(x):
    return ops.sum(x, dim=1)


@pytest.mark.semantics("SEM-OSUM-3")
def test_order_free_sum_cancellation_below_grid_warns_ts212_within_its_bound():
    from truestar.kernel import verify
    lost = torch.tensor([[2.0 ** 60, -(2.0 ** 60), 1.0, 0.0], [2.0 ** 30, 2.0 ** -20, -(2.0 ** 30), 0.0]])
    assert ordersum.order_free_sum(lost, 1).tolist() == [0.0, 0.0]     # exact sums 1 and 2**-20
    verify._OSUM_WARNED.clear()
    with pytest.warns(verify.OsumCancellationWarning, match=r"\[TS212\].*proven bound.*condition number"):
        got = run_pi(of_spread, lost)
    exact = np.array([1.0, 2.0 ** -20])
    bound = ordersum.error_bound(lost, 1).numpy() + np.spacing(np.abs(exact).astype(np.float32)) / 2
    assert np.all(np.abs(np.asarray(got, dtype=np.float64) - exact) <= bound)


# ============================================================================= mean


def m_row(x):
    return ops.mean(x, dim=1)


@pytest.mark.semantics("SEM-MEAN-1")
def test_mean_needs_float():
    for x in (torch.ones(2, 3, dtype=torch.int64), torch.ones(2, 3, dtype=torch.bool)):
        with refused(FrontendShapeError, match="mean needs a floating point input", code="shape_mismatch"):
            sh.run(m_row, x)
    assert sh.native(m_row, torch.ones(2, 3, dtype=torch.float16)).program.outputs[0].type.dtype == torch.float16


@pytest.mark.semantics("SEM-MEAN-2")
def test_mean_reference_and_empty():
    got = sh.run(m_row, X_WIDE)
    assert torch.allclose(got, X_WIDE.double().sum(1) / 257, rtol=0, atol=1e-14 * X_WIDE.abs().sum().item())
    e = sh.run(m_row, torch.zeros(3, 0))
    assert all(math.isnan(v) for v in e.tolist())
    ce = sh.run(m_row, torch.zeros(3, 0), executor="cpu")
    assert all(math.isnan(v) for v in ce.tolist())


@pytest.mark.semantics("SEM-MEAN-3")
def test_cpu_mean_two_roundings():
    m = cpu("rows")["out"][1]
    s = seq64(X_WIDE, 1)
    assert same_bits(m, (s.float().double() / 257).float())
    assert not same_bits(m, (s / 257).float())        # the corpus shows the second rounding
    sh.golden("reductions/mean_wide_rows", m)
    x = sh.seeded(16, 300, seed=9, dtype=torch.float16)
    h = sh.run(m_row, x, executor="cpu16")
    assert same_bits(h, (seq64(x, 1).float().double() / 300).float().to(torch.float16))


@pytest.mark.semantics("SEM-MEAN-4")
@pytest.mark.xfail(strict=True, reason="BUG-RED-5: the CPU mean rounds the sum to float32 before dividing, so a "
                                       "finite mean of large terms overflows and the first call check refuses it")
def test_cpu_mean_of_large_terms_is_finite():
    def f(x):
        return ops.mean(x, dim=1)
    got = sh.run(f, torch.tensor([[3e38, 3e38], [1.0, 2.0]]), executor="cpu")
    assert got.tolist() == [torch.tensor(3e38).item(), 1.5]


# ============================================================================= any, all


@pytest.mark.semantics("SEM-ANY-1")
def test_any_all_truth_and_empty():
    def f(x):
        return ops.any(x, dim=1), ops.all(x, dim=1), ops.any(x), ops.all(x, dim=[0, 1], keepdim=True)
    x = torch.tensor([[0.0, -0.0], [NAN, 0.0], [1.0, 2.0], [-INF, 0.0]])
    a, b, c, d = sh.run(f, x)
    assert a.tolist() == [False, True, True, True] and b.tolist() == [False, False, True, False]
    assert a.dtype == torch.bool and c.item() is True and d.shape == (1, 1) and d.item() is False
    i = torch.tensor([[0, 3], [0, 0]], dtype=torch.int64)
    a, b, _, _ = sh.run(f, i)
    assert a.tolist() == [True, False] and b.tolist() == [False, False]
    e = torch.zeros(2, 0)
    a, b, c, d = sh.run(f, e)
    assert a.tolist() == [False, False] and b.tolist() == [True, True] and c.item() is False and d.item() is True


@pytest.mark.semantics("SEM-ANY-1")
def test_cpu_any_all_exact():
    out, r = cpu("specials")["out"], ref("specials")
    assert torch.equal(out[3], r[3]) and torch.equal(out[4], r[4])
    assert out[3].tolist() == [True, True, True, True, False, False, False, True, True, True, True]
    assert out[4].tolist() == [True, True, True, True, False, False, False, True, True, True, True]
    rows, rr = cpu("rows")["out"], ref("rows")
    assert torch.equal(rows[4], rr[4]) and torch.equal(rows[5], rr[5])

    def g(x):
        return ops.any(x, dim=1), ops.all(x, dim=1)
    e = sh.run(g, torch.zeros(3, 0), executor="cpu")
    assert e[0].tolist() == [False] * 3 and e[1].tolist() == [True] * 3


# ============================================================================= amax, amin


@pytest.mark.semantics("SEM-AMAX-1")
def test_amax_dtypes_and_empty():
    def f(x):
        return ops.amax(x, dim=1), ops.amin(x, dim=1)
    i = torch.tensor([[3, -7, 5], [0, 0, -1]])
    a, b = sh.run(f, i)
    assert a.dtype == torch.int64 and a.tolist() == [5, 0] and b.tolist() == [-7, -1]
    bb = torch.tensor([[True, False], [False, False]])
    a, b = sh.run(f, bb)
    assert a.dtype == torch.bool and a.tolist() == [True, False] and b.tolist() == [False, False]
    with refused(FrontendShapeError, match="empty dim", code="shape_mismatch"):
        sh.run(f, torch.zeros(2, 0))

    def g(x):
        return ops.amax(x, dim=0)
    assert tuple(sh.run(g, torch.zeros(2, 0)).shape) == (0,)


@pytest.mark.semantics("SEM-AMAX-2", "SEM-AMAX-3")
def test_amax_nan_and_signed_zero():
    for out in (cpu("specials")["out"], ref("specials")):
        mx, mn = sh.as_bits(out[1].float()), sh.as_bits(out[2].float())
        assert mx[0:3] == [_NAN_A, _NAN_B, _NAN_NEG] and mn[0:3] == [_NAN_A, _NAN_B, _NAN_NEG]
        assert mx[3] == 0x007FFFFF and mn[3] == 0x80000001
        assert mx[4:7] == [0, 0, 0x80000000] and mn[4:7] == [0x80000000, 0x80000000, 0x80000000]
        assert mx[7] == 0x7F800000 and mn[7] == 0xFF800000
        assert mx[9] == 0xFF800000 and mn[9] == 0xFF800000
    sh.golden("reductions/amax_amin_specials", cpu("specials")["out"][1], cpu("specials")["out"][2])


@pytest.mark.semantics("SEM-AMAX-3")
def test_amax_signed_zero_any_order():
    def f(x):
        return ops.amax(x, dim=1), ops.amin(x, dim=1)
    z = torch.tensor([[0.0, -0.0], [-0.0, 0.0]])
    for ex in ("ref", "cpu"):
        a, b = sh.run(f, z, executor=ex)
        assert sh.as_bits(a.float()) == [0, 0] and sh.as_bits(b.float()) == [0x80000000, 0x80000000]


@pytest.mark.semantics("SEM-AMAX-4")
def test_cpu_amax_exact():
    rows, rr = cpu("rows")["out"], ref("rows")
    assert same_bits(rows[2], rr[2].float()) and same_bits(rows[3], rr[3].float())
    assert same_bits(rows[2], X_WIDE.amax(1)) and same_bits(rows[3], X_WIDE.amin(1))


# ============================================================================= cumsum


def cs(x):
    return ops.cumsum(x, dim=-1)


@pytest.mark.semantics("SEM-CUMSUM-1")
def test_cumsum_dtypes():
    for x in (torch.tensor([[1, 2, 3]], dtype=torch.int32), torch.tensor([[True, False, True]]),
              torch.tensor([[1, 2, 3]], dtype=torch.int64)):
        got = sh.run(cs, x)
        assert got.dtype == torch.int64 and got.tolist() == x.cumsum(-1).tolist()
    assert sh.native(cs, torch.ones(2, 3, dtype=torch.float16)).program.outputs[0].type.dtype == torch.float16


@pytest.mark.semantics("SEM-CUMSUM-2", "SEM-CUMSUM-4")
def test_cumsum_reference_and_specials():
    r = ref("specials")[7]
    assert torch.equal(r[9:11].isnan(), torch.zeros(2, 4, dtype=torch.bool))
    row = r[1].tolist()
    assert row[0] == 1.0 and all(math.isnan(v) for v in row[1:])
    assert sh.as_bits(r[6].float()) == [0, 0, 0, 0]          # a running sum of -0 terms is +0
    assert r[7].tolist()[:2] == [INF, INF] and math.isnan(r[7].tolist()[2])
    e = sh.run(cs, torch.zeros(2, 0))
    assert tuple(e.shape) == (2, 0)
    x = torch.tensor([[2.0 ** 60, 1.0, -(2.0 ** 60), 1.0]], dtype=torch.float64)
    assert sh.run(cs, x).tolist() == [[2.0 ** 60, 2.0 ** 60, 0.0, 1.0]]


@pytest.mark.semantics("SEM-CUMSUM-4")
def test_cumsum_nan_bits():
    # NaN meeting NaN keeps the added term's NaN, inf + -inf makes the negative quiet NaN, on both
    # executors and every platform (arm64 adds keep the running NaN and make 0x7FC00000)
    a, b = _NAN_A, _NAN_B
    want = {0: [a, a, b, b], 1: [0x3F800000, b, a, a], 2: [_NAN_NEG] * 4,
            7: [0x7F800000, 0x7F800000, 0xFFC00000, 0xFFC00000]}
    for c in (cpu("specials")["out"][7], ref("specials")[7].float()):
        for row, bits in want.items():
            assert [v & 0xFFFFFFFF for v in sh.as_bits(c[row])] == bits, row


@pytest.mark.semantics("SEM-CUMSUM-3")
def test_cpu_cumsum_is_float64_fallback_rounded_once():
    out, steps = cpu("fallbacks")["out"][1], cpu("fallbacks")["steps"]
    assert any(s.startswith("fallback ") and "cumsum" in s for s in steps)
    want = torch.cumsum(Y3.double(), dim=-1)
    run = torch.zeros_like(Y3[..., 0], dtype=torch.float64)
    parts = []
    for k in range(Y3.shape[-1]):
        run = run + Y3[..., k].double()
        parts.append(run)
    want = torch.stack(parts, -1).float()
    assert same_bits(out, want)
    c = cpu("specials")["out"][7]
    assert sh.as_bits(c[6]) == [0, 0, 0, 0]
    sh.golden("reductions/cumsum_fallback", out, c)


# ============================================================================= softmax, log_softmax


def sm(x, d):
    return ops.softmax(x, dim=d)


def smt(x, t):
    return ops.softmax(x, dim=-1, temperature=t)


@pytest.mark.semantics("SEM-SOFTMAX-1")
def test_softmax_inputs():
    x = sh.seeded(3, 5, seed=21, dtype=torch.float64)
    assert torch.allclose(sh.run(sm, x, 0), torch.softmax(x, 0), rtol=0, atol=1e-15)
    assert sh.run(sm, torch.tensor(3.0, dtype=torch.float64), 0).item() == 1.0
    for t in (2.0, torch.tensor(0.7, dtype=torch.float64)):
        assert torch.allclose(sh.run(smt, x, t), torch.softmax(x / float(t), -1), rtol=0, atol=1e-15)
    assert all(math.isnan(v) for v in sh.run(smt, x, 0.0).flatten().tolist())
    assert torch.allclose(sh.run(smt, x, -1.0), torch.softmax(-x, -1), rtol=0, atol=1e-15)


@pytest.mark.semantics("SEM-SOFTMAX-1", "SEM-LAYER_NORM-1", "SEM-RMS_NORM-1", "SEM-GROUP_NORM-1", "SEM-BATCH_NORM-1")
def test_softmax_and_norms_refuse_integer_input():
    i = torch.arange(12, dtype=torch.int64).reshape(2, 6)

    def a(x):
        return ops.softmax(x, dim=1)

    def b(x):
        return ops.layer_norm(x, [6])

    def c(x):
        return ops.rms_norm(x, [6])

    def d(x):
        return ops.group_norm(x, 2)

    def e(x, m, v):
        return ops.batch_norm(x, running_mean=m, running_var=v)
    for fn, args in ((a, (i,)), (b, (i,)), (c, (i,)), (d, (i,)), (e, (i, torch.zeros(6), torch.ones(6)))):
        with pytest.raises(FrontendShapeError, match="floating point"):
            sh.run(fn, *args)


@pytest.mark.semantics("SEM-SOFTMAX-2", "SEM-SOFTMAX-3", "SEM-LOG_SOFTMAX-2")
def test_cpu_softmax_rounding():
    out, r = cpu("norms")["out"], ref("norms")
    for k in (0, 1, 2):
        assert out[k].dtype == torch.float32
        assert ulps(out[k], r[k].float()).max() <= 1
    assert ["max", "sum"] in [rr for _, rr in cpu("norms")["reduces"]]
    x = XN.double()
    assert torch.allclose(r[0], torch.exp(x - x.amax(-1, keepdim=True)) /
                          torch.exp(x - x.amax(-1, keepdim=True)).sum(-1, keepdim=True), rtol=0, atol=1e-16)
    assert torch.allclose(r[2], torch.log_softmax(x, -1), rtol=0, atol=1e-14)
    sh.golden("reductions/softmax", out[0], out[1], out[2])


@pytest.mark.semantics("SEM-SOFTMAX-4", "SEM-LOG_SOFTMAX-3")
def test_softmax_special_rows():
    for name, (s, ls) in (("cpu", cpu("specials")["out"][5:7]), ("ref", ref("specials")[5:7])):
        s, ls = s.double(), ls.double()
        for row in (0, 1, 2, 7, 8, 9):         # NaN, +inf or only -inf in the row: the whole row is NaN
            assert s[row].isnan().all() and ls[row].isnan().all(), (name, row)
        assert s[10, 1].item() == 0.0 and s[10, 3].item() == 0.0
        assert ls[10, 1].item() == -INF and ls[10, 3].item() == -INF
        assert abs(s[10, 0].item() - 1 / (1 + math.e)) < 1e-7
        assert s[6].tolist() == [0.25] * 4      # -0 and +0 are equal scores
    sh.golden("reductions/softmax_specials", cpu("specials")["out"][5], cpu("specials")["out"][6])


@pytest.mark.semantics("SEM-LOG_SOFTMAX-1")
def test_log_softmax_inputs():
    def f(x):
        return ops.log_softmax(x, dim=-1)

    def g(x):
        return ops.log_softmax(x, dim=0)
    with refused(FrontendShapeError, match="floating point", code="shape_mismatch"):
        sh.run(f, torch.ones(2, 3, dtype=torch.int64))
    assert sh.run(g, torch.tensor(5.0, dtype=torch.float64)).item() == 0.0
    x = sh.seeded(3, 5, seed=22, dtype=torch.float64)
    assert torch.allclose(sh.run(g, x), torch.log_softmax(x, 0), rtol=0, atol=1e-14)


@pytest.mark.semantics("SEM-LOG_SOFTMAX-3")
def test_cpu_log_softmax_overflow_is_minus_infinity():
    def f(x):
        return ops.log_softmax(x, dim=1)
    got = sh.run(f, torch.tensor([[3.4e38, -3.4e38, 0.0, 1.0]]), executor="cpu")
    assert got[0, 1].item() == -INF and got[0, 0].item() == 0.0


# ============================================================================= layer_norm


def ln(x, ns):
    return ops.layer_norm(x, ns)


@pytest.mark.semantics("SEM-LAYER_NORM-1")
def test_layer_norm_inputs():
    x = sh.seeded(2, 3, 4, seed=31, dtype=torch.float64)
    assert torch.allclose(sh.run(ln, x, 4), F.layer_norm(x, [4]), atol=1e-14)
    assert torch.allclose(sh.run(ln, x, (3, 4)), F.layer_norm(x, [3, 4]), atol=1e-14)
    with refused(FrontendShapeError, match="normalized_shape", code="shape_mismatch"):
        sh.run(ln, x, (5,))

    def bad_w(x, w):
        return ops.layer_norm(x, [4], w)

    def eps_t(x, e):
        return ops.layer_norm(x, [4], eps=e)
    with pytest.raises(FrontendShapeError, match="weight must have shape"):
        sh.run(bad_w, x, torch.ones(3, dtype=torch.float64))
    with refused(StaticValueError, code="not_static"):
        sh.run(eps_t, x, torch.tensor(1e-5))


@pytest.mark.semantics("SEM-LAYER_NORM-2")
def test_layer_norm_reference_formula():
    x = sh.seeded(4, 6, 2, seed=7, dtype=torch.float64) * 3 + 1
    w, b = sh.seeded(6, 2, seed=9, dtype=torch.float64), sh.seeded(6, 2, seed=10, dtype=torch.float64)

    def f(x, w, b):
        return ops.layer_norm(x, (6, 2), w, b, 0.5)
    got = sh.run(f, x, w, b)
    mu = x.mean((1, 2), keepdim=True)
    var = ((x - mu) ** 2).mean((1, 2), keepdim=True)       # biased
    assert torch.allclose(got, (x - mu) / torch.sqrt(var + 0.5) * w + b, rtol=0, atol=1e-14)
    assert torch.allclose(got, F.layer_norm(x, (6, 2), w, b, 0.5), rtol=0, atol=1e-14)

    def g(x):
        return ops.layer_norm(x, [2])
    assert sh.run(g, torch.full((2, 2), 3.0, dtype=torch.float64)).tolist() == [[0.0, 0.0], [0.0, 0.0]]


@pytest.mark.semantics("SEM-LAYER_NORM-3")
def test_cpu_layer_norm():
    out, r = cpu("norms")["out"][3], ref("norms")[3]
    assert ulps(out, r.float()).max() <= 1
    assert ["sum", "sum"] in [rr for _, rr in cpu("norms")["reduces"]]
    sh.golden("reductions/layer_norm_last", out)
    fb, steps = cpu("fallbacks")["out"][0], cpu("fallbacks")["steps"]
    assert any(s.startswith("fallback ") and "layer_norm" in s for s in steps)
    assert same_bits(fb, ref("fallbacks")[0].float())
    sh.golden("reductions/layer_norm_two_dims", fb)


# ============================================================================= rms_norm


@pytest.mark.semantics("SEM-RMS_NORM-1", "SEM-RMS_NORM-2")
def test_rms_norm_reference():
    x = sh.seeded(4, 6, 2, seed=7, dtype=torch.float64)
    w = sh.seeded(2, seed=9, dtype=torch.float64)

    def f(x, w):
        return ops.rms_norm(x, 2, w, 0.5)

    def g(x):
        return ops.rms_norm(x, [6, 2])

    def bad(x):
        return ops.rms_norm(x, [3])
    got = sh.run(f, x, w)
    assert torch.allclose(got, x / torch.sqrt((x * x).mean(-1, keepdim=True) + 0.5) * w, rtol=0, atol=1e-15)
    assert torch.allclose(got, F.rms_norm(x, [2], w, 0.5), rtol=0, atol=1e-15)
    got = sh.run(g, x)
    assert torch.allclose(got, x / torch.sqrt((x * x).mean((1, 2), keepdim=True) + 1e-6), rtol=0, atol=1e-15)
    assert sh.run(g, torch.zeros(1, 6, 2, dtype=torch.float64)).abs().sum().item() == 0.0
    with pytest.raises(FrontendShapeError, match="normalized_shape"):
        sh.run(bad, x)


@pytest.mark.semantics("SEM-RMS_NORM-3", "SEM-GROUP_NORM-3")
def test_cpu_composite_norms():
    out, r = cpu("norms")["out"], ref("norms")
    steps = cpu("norms")["steps"]
    assert any("mul + mean + add + sqrt + div" in s for s in steps)          # rms_norm as primitive ops
    assert any("mean + sub + mul + mean + add + sqrt + div" in s for s in steps)   # group_norm
    for k in (4, 5):
        err = (out[k].double() - r[k]).abs()
        assert (err <= 2.0 ** -24 * 16 * (r[k].abs() + 1)).all()
    sh.golden("reductions/rms_group_norm", out[4], out[5])


# ============================================================================= group_norm


@pytest.mark.semantics("SEM-GROUP_NORM-1", "SEM-GROUP_NORM-2")
def test_group_norm_reference_and_refusals():
    x = sh.seeded(4, 6, 2, seed=7, dtype=torch.float64) * 3 + 1
    w = sh.seeded(6, seed=8, dtype=torch.float64)

    def f(x, w, b):
        return ops.group_norm(x, 3, w, b, 0.5)

    def g(x, n):
        return ops.group_norm(x, n)
    got = sh.run(f, x, w, w)
    xg = x.reshape(4, 3, -1)
    mu = xg.mean(-1, keepdim=True)
    var = ((xg - mu) ** 2).mean(-1, keepdim=True)
    want = ((xg - mu) / torch.sqrt(var + 0.5)).reshape(x.shape) * w.reshape(1, 6, 1) + w.reshape(1, 6, 1)
    assert torch.allclose(got, want, rtol=0, atol=1e-14)
    assert torch.allclose(got, F.group_norm(x, 3, w, w, 0.5), rtol=0, atol=1e-14)
    with refused(FrontendShapeError, match="not divisible", code="shape_mismatch"):
        sh.run(g, x, 4)
    for n in (0, 2.0):
        with refused(FrontendError, match="positive int", code="type_error"):
            sh.run(g, x, n)
    with pytest.raises(FrontendShapeError, match=r"\[N, C"):
        sh.run(g, torch.zeros(6), 2)

    def bw(x, w):
        return ops.group_norm(x, 3, w)
    with pytest.raises(FrontendShapeError, match="weight must be"):
        sh.run(bw, x, torch.ones(5, dtype=torch.float64))


# ============================================================================= batch_norm


def bn_eval(x, m, v, w, b):
    return ops.batch_norm(x, w, b, m, v, False, 0.3, 1e-3)


def bn_train(x, m, v, w, b):
    return ops.batch_norm(x, w, b, m, v, True, 0.3, 1e-3)


def bn_train0(x):
    return ops.batch_norm(x, None, None, None, None, True, 0.1, 1e-3)


BX = sh.seeded(4, 3, 5, seed=1, dtype=torch.float64)
BM, BV = sh.seeded(3, seed=2, dtype=torch.float64), sh.seeded(3, seed=3, dtype=torch.float64).abs() + 0.1
BW, BB = sh.seeded(3, seed=4, dtype=torch.float64), sh.seeded(3, seed=5, dtype=torch.float64)


@pytest.mark.semantics("SEM-BATCH_NORM-1")
def test_batch_norm_refusals():
    def ev0(x):
        return ops.batch_norm(x)

    def mom(x, m, v):
        return ops.batch_norm(x, None, None, m, v, True, None, 1e-5)

    def one(x, m):
        return ops.batch_norm(x, None, None, m, None, True, 0.1, 1e-5)
    with refused(FrontendShapeError, match="needs running_mean and running_var", code="shape_mismatch"):
        sh.run(ev0, BX)
    with refused(UnsupportedConstructError, match="momentum=None", code="unsupported_construct"):
        sh.run(mom, BX, BM, BV)
    with pytest.raises(UnsupportedConstructError, match="or neither"):
        sh.run(one, BX, BM)
    with pytest.raises(UnsupportedConstructError, match="1 value per channel"):
        sh.run(bn_train, torch.zeros(1, 3, dtype=torch.float64), BM, BV, BW, BB)
    with pytest.raises(FrontendShapeError, match=r"\[N, C"):
        sh.run(bn_eval, torch.zeros(3, dtype=torch.float64), BM, BV, BW, BB)
    with pytest.raises(FrontendShapeError, match="must be \\[C\\]"):
        sh.run(bn_eval, BX, torch.zeros(4, dtype=torch.float64), BV, BW, BB)


@pytest.mark.semantics("SEM-BATCH_NORM-2")
def test_batch_norm_eval_reference():
    got = sh.run(bn_eval, BX, BM, BV, BW, BB)
    v = (1, 3, 1)
    want = (BX - BM.reshape(v)) / torch.sqrt(BV.reshape(v) + 1e-3) * BW.reshape(v) + BB.reshape(v)
    assert isinstance(got, torch.Tensor) and torch.allclose(got, want, rtol=0, atol=1e-14)
    assert torch.allclose(got, F.batch_norm(BX, BM, BV, BW, BB, False, 0.3, 1e-3), rtol=0, atol=1e-14)


@pytest.mark.semantics("SEM-BATCH_NORM-3")
def test_batch_norm_train_reference():
    m0, v0 = BM.clone(), BV.clone()
    y, nm, nv = sh.run(bn_train, BX, BM, BV, BW, BB)
    assert torch.equal(BM, m0) and torch.equal(BV, v0)     # state in, state out
    mu = BX.mean((0, 2))
    var = ((BX - mu.reshape(1, 3, 1)) ** 2).mean((0, 2))   # biased, for y
    n = 4 * 5
    want = (BX - mu.reshape(1, 3, 1)) / torch.sqrt(var.reshape(1, 3, 1) + 1e-3) * BW.reshape(1, 3, 1) + BB.reshape(1, 3, 1)
    assert torch.allclose(y, want, rtol=0, atol=1e-14)
    assert torch.allclose(nm, 0.7 * BM + 0.3 * mu, rtol=0, atol=1e-15)
    assert torch.allclose(nv, 0.7 * BV + 0.3 * var * n / (n - 1), rtol=0, atol=1e-15)   # unbiased
    rm, rv = BM.clone(), BV.clone()
    assert torch.allclose(y, F.batch_norm(BX, rm, rv, BW, BB, True, 0.3, 1e-3), rtol=0, atol=1e-14)
    assert torch.allclose(nm, rm, atol=1e-15) and torch.allclose(nv, rv, atol=1e-15)
    y0 = sh.run(bn_train0, BX)
    assert isinstance(y0, torch.Tensor)
    assert torch.allclose(y0, F.batch_norm(BX, None, None, None, None, True, 0.1, 1e-3), rtol=0, atol=1e-14)


@pytest.mark.semantics("SEM-BATCH_NORM-4")
def test_cpu_batch_norm():
    out, r = cpu("norms")["out"][6], ref("norms")[6]
    assert any(s.startswith("kernel ") and "batch_norm" in s for s in cpu("norms")["steps"])
    xd, c, v = X4.double(), C6.double().reshape(1, 6, 1, 1), V6.double().reshape(1, 6, 1, 1)
    # x - mean of two float32 loads rounds to float32 first; the rest is float64, rounded once
    want = (((X4 - C6.reshape(1, 6, 1, 1)).double()) / torch.sqrt(v + 1e-5) * c + v).float()
    assert ulps(out, want).max() <= 1
    assert ((out.double() - r).abs() <= 2.0 ** -24 * 4 * (xd.abs() / torch.sqrt(v + 1e-5) * c.abs() + v)).all()
    tr, rt = cpu("bn_train")["out"], ref("bn_train")
    for a, b in zip(tr, rt):
        assert ((a.double() - b).abs() <= 2.0 ** -24 * 32 * (b.abs() + 1)).all()
    sh.golden("reductions/batch_norm", out, *tr)


@pytest.mark.semantics("SEM-BATCH_NORM-5")
def test_batch_norm_train_one_value_refused():
    with pytest.raises(UnsupportedConstructError, match="1 value per channel"):
        sh.run(bn_train0, torch.zeros(1, 3, dtype=torch.float64))
