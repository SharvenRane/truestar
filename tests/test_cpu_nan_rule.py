"""The CPU NaN rules (docs/SEMANTICS.md, SEM-ELEM-12; kernel/cpu_backend.NAN_RULE): in the plain
loop nests a NaN that + - *, a sum, sin or cos make from non NaN operands is the x86 default
NaN 0xFFC00000 (0xFFF8000000000000 in float64), an output with a division or sqrt stores every NaN as
0x7FC00000 (plain_store), and a NaN operand of the others comes
back quieted with its sign and payload. x86_64 hardware gives these bits with the plain source; on
arm64 the generated source routes the ops through helpers. The source checks run on every platform
(the rule switched by hand), the bit checks on both: x86_64 must give the bits the helpers give on arm64."""

import math
import os
import tempfile

import pytest
import torch

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_kcache_"))
np = pytest.importorskip("numpy")
pytest.importorskip("numba")

from truestar import kernel as K  # noqa: E402
from truestar.kernel import cpu_backend as cb  # noqa: E402
from truestar.kernel import ir  # noqa: E402

# The bit checks run on both ISAs (0.6 J4): x86_64 with the plain source, arm64 with the helpers. An
# arm64 only mark kept them off x86_64, where a stale expectation (div and sqrt) went unseen.

X86_NAN, CANON = 0xFFC00000, 0x7FC00000
N = 4099      # vector bodies and scalar tails on every thread


def _binary(op, dtype="float32"):
    n = K.sym("n")
    a, b = K.buffer("a", (n,), dtype), K.buffer("b", (n,), dtype)
    i = K.axis("i", n)
    return K.kernel(f"nan_{op}_{dtype}", [K.output("y", (i,), ir.Binary(op, a[i], b[i]), dtype)])


def _unary(op):
    n = K.sym("n")
    a = K.buffer("a", (n,))
    i = K.axis("i", n)
    return K.kernel(f"nan_u{op}", [K.output("y", (i,), ir.Unary(op, a[i]))])


def _rowsum():
    m, n = K.sym("m"), K.sym("n")
    a = K.buffer("a", (m, n))
    i, r = K.axis("i", m), K.axis("r", n)
    return K.kernel("nan_rowsum", [K.output("y", (i,), K.reduce_sum(r, a[i, r]))])


def _matmul():
    m, n, k = K.sym("m"), K.sym("n"), K.sym("k")
    a, w = K.buffer("a", (m, k)), K.buffer("w", (n, k))
    i, j, r = K.axis("i", m), K.axis("j", n), K.axis("r", k)
    return K.kernel("nan_mm", [K.output("y", (i, j), K.reduce_sum(r, a[i, r] * w[j, r]))])


def _f32(bits):
    return torch.from_numpy(np.array(bits, dtype=np.uint32).view(np.float32).copy())


def _bits(t):
    return t.numpy().view(np.uint32)


def _source(monkeypatch, k, rule):
    monkeypatch.setattr(cb, "NAN_RULE", rule)
    return cb.generate(k, {})


# ---------------------------------------------------------------------------- source, every platform

def test_rule_off_source_has_no_helpers_and_on_source_has_them(monkeypatch):
    for op, sym in (("add", "+"), ("sub", "-"), ("mul", "*")):
        off, on = _source(monkeypatch, _binary(op), False), _source(monkeypatch, _binary(op), True)
        assert "_nmade" not in off and f"(a[i1] {sym} b[i1])" in off
        assert f"_n{op}(a[i1], b[i1])" in on and "def _nmade(" in on
    assert "_ndiv(" not in _source(monkeypatch, _binary("div"), False)
    assert "_ndiv(a[i1], b[i1])" in _source(monkeypatch, _binary("div"), True)
    for op in ("sin", "cos"):
        assert f"_n{op}(" not in _source(monkeypatch, _unary(op), False)
        assert f"_n{op}(a[i1])" in _source(monkeypatch, _unary(op), True)
    # sqrt keeps _bsqrt (cpu_bits.sqrt), whose NaN is 0x7FC00000 on both ISAs (0.6 J4)
    on = _source(monkeypatch, _unary("sqrt"), True)
    assert "_nsqrt(" not in on and "_bsqrt(a[i1])" in on


def test_rule_changes_the_cache_key_only_when_on(monkeypatch):
    k = _binary("add")
    monkeypatch.setattr(cb, "NAN_RULE", False)
    off = K.kernel_key(k, "cpu")
    monkeypatch.setattr(cb, "NAN_RULE", True)
    assert K.kernel_key(k, "cpu") != off


def test_canonical_store_forms_take_no_helpers(monkeypatch):
    # a tiled contraction stores every NaN as 0x7FC00000: the helpers would only cost time there
    monkeypatch.setattr("truestar.kernel.cpu_backend.TILE", True)
    src = _source(monkeypatch, _matmul(), True)
    assert "_nmade" not in src and "_nmul" not in src and "_nadd" not in src
    # a plain loop sum takes the helpers only on its second pass, after it found a NaN
    monkeypatch.setattr("truestar.kernel.cpu_backend.TILE", False)
    src = _source(monkeypatch, _rowsum(), True)
    assert "+= a[" in src and "_nadd(acc" in src


# ---------------------------------------------------------------------------- bits, arm64

INF, NINF = 0x7F800000, 0xFF800000
ONE, ZERO, NZERO = 0x3F800000, 0x0, 0x80000000
PAY, NPAY, SNAN = 0x7FC00123, 0xFFC00456, 0x7F800001
# (a, b, add, sub, mul, div): the bits x86_64 gives
CASES = [
    (INF, NINF, X86_NAN, INF, NINF, X86_NAN),
    (INF, INF, INF, X86_NAN, INF, X86_NAN),
    (ZERO, INF, INF, NINF, X86_NAN, ZERO),
    (NINF, NZERO, NINF, NINF, X86_NAN, INF),
    (ZERO, ZERO, ZERO, ZERO, ZERO, CANON),       # 0 / 0 is _div's math.nan constant
    (PAY, ONE, PAY, PAY, PAY, PAY),              # a NaN operand comes back with its payload
    (ONE, NPAY, NPAY, NPAY, NPAY, NPAY),         # and its sign
    (SNAN, ONE, 0x7FC00001, 0x7FC00001, 0x7FC00001, 0x7FC00001),   # quieted
]


def _isnan(bits):
    return (bits & 0x7F800000) == 0x7F800000 and (bits & 0x007FFFFF) != 0


def _spread(rows):
    """rows repeated over N elements: every row in vector bodies and in scalar tails."""
    return [rows[p % len(rows)] for p in range(N)]


@pytest.mark.parametrize("k,op", enumerate(("add", "sub", "mul", "div")))
def test_arithmetic_nan_bits_at_every_position(monkeypatch, k, op):
    monkeypatch.setenv("TRUESTAR_VERIFY", "off")      # the bits are the check here
    rows = _spread(CASES)
    f = K.compile(_binary(op), "cpu")
    y = _bits(f(a=_f32([r[0] for r in rows]), b=_f32([r[1] for r in rows])))
    want = [r[2 + k] for r in rows]
    if op == "div":
        # an output with a division stores every NaN as 0x7FC00000 (SEM-ELEM-12, plain_store),
        # as x86_64 does: measured on a c7i (0.6 J4), inf / -inf and a NaN operand alike
        want = [CANON if _isnan(w) else w for w in want]
    assert y.tolist() == want


def test_unary_nan_bits_at_every_position(monkeypatch):
    monkeypatch.setenv("TRUESTAR_VERIFY", "off")
    xs = _spread([INF, NINF, 0xC0000000, PAY, NPAY, SNAN, ONE, NZERO])
    want = {"sin": [X86_NAN, X86_NAN, None, PAY, NPAY, 0x7FC00001, None, NZERO],
            "cos": [X86_NAN, X86_NAN, None, PAY, NPAY, 0x7FC00001, None, ONE],
            # an output with sqrt stores every NaN as 0x7FC00000 (SEM-ELEM-12, plain_store), as x86_64
            # does (measured on a c7i, 0.6 J4)
            "sqrt": [INF, CANON, CANON, CANON, CANON, CANON, ONE, NZERO]}
    for op, w in want.items():
        y = _bits(K.compile(_unary(op), "cpu")(a=_f32(xs)))
        for p in range(N):
            exp = w[p % 8]
            if exp is not None:
                assert y[p] == exp, (op, p, hex(y[p]))


def test_plain_sum_nan_bits(monkeypatch):
    monkeypatch.setenv("TRUESTAR_VERIFY", "off")
    monkeypatch.setattr("truestar.kernel.cpu_backend.TILE", False)      # the plain loop nest stores the sum's bits
    a = np.ones((6, 37), dtype=np.uint32) * ONE
    a[0, 3], a[0, 30] = INF, NINF                     # inf + -inf
    a[1, 5], a[1, 6], a[1, 7] = PAY, INF, NINF        # a NaN term first: its bits
    a[2, 9], a[2, 10] = NPAY, PAY                     # the first NaN term wins
    a[3, 0] = INF                                     # no NaN
    a[4, 36] = NINF
    a[5, 1], a[5, 2] = NINF, INF
    y = _bits(K.compile(_rowsum(), "cpu")(a=torch.from_numpy(a.view(np.float32).copy())))
    assert y.tolist() == [X86_NAN, PAY, NPAY, INF, NINF, X86_NAN]


def test_float64_made_nan_is_negative(monkeypatch):
    monkeypatch.setenv("TRUESTAR_VERIFY", "off")
    f = K.compile(_binary("sub", "float64"), "cpu")
    a = torch.tensor([math.inf, 1.0, math.inf], dtype=torch.float64)
    y = f(a=a, b=a.clone()).numpy().view(np.uint64)
    assert y.tolist()[0] == 0xFFF8000000000000 and y.tolist()[2] == 0xFFF8000000000000


def test_nan_rule_helpers_are_inlined_by_llvm_not_by_numba():
    # numba's own inlining (inline="always") of the per op helpers made a cold compile of the
    # elementwise and reduction corpus 2.8 times slower on the M1 (149 s against 54 s) and pushed
    # the 4 rank sharded step past its 240 s spawn timeout; LLVM inlines the plain njit helpers
    # with the same bits (57 s)
    from truestar.kernel import cpu_backend as cb
    assert 'inline="always"' not in cb._NAN_HEADER and 'inline="always"' not in cb._NAN_CHECK_HEADER
    assert cb._NAN_HEADER.count("@numba.njit\n") >= 9
