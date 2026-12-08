"""Conformance tests for the elementwise rules of docs/SEMANTICS.md, section "Elementwise operations".

Rules: SEM-ELEM-*, SEM-PYOP-*, SEM-UNARY-1 and one family per op (SEM-RELU-*, SEM-CAST-*, ...).
Reference rules run on the float64 interpreter (cheap). Compiled CPU rules batch many cases into a few
programs, each compiled once per module (numba caches them on disk), and record golden SHA256s.
"""

import math
import platform

import pytest
import torch

import semharness as sh
import truestar
from truestar import Tensor, ops
from truestar.compiler import CompiledExecutor
from truestar.compiler.runtime import ProgramMismatchError
from truestar.ir import reference as ops_ref
from truestar.frontend.errors import (FrontendError, FrontendShapeError, StaticValueError,
                                      UnsupportedConstructError)

INF, NAN = math.inf, math.nan
CANON = 0x7FC00000

# ----------------------------------------------------------------------------- inputs

# signed zeros, infinities, NaN, subnormals, max, +-1, then NaN payloads (quiet with payload,
# negative quiet, signaling), +-0.5, 2, -104 (exp underflows float32), 1e-30
_EXTRA = [0x7FC00123, 0xFFC00000, 0x7F800001, 0x3F000000, 0xBF000000, 0x40000000, 0xC2D00000, 0x0DA24260]
SPECIAL = torch.cat([sh.specials(), sh.tensor_from_bits(_EXTRA)])
N_SPECIAL = SPECIAL.numel()
IDX = {"+0": 0, "-0": 1, "+inf": 2, "-inf": 3, "nan": 4, "min_sub": 5, "max_sub": 6, "min_norm": 7,
       "max": 8, "one": 9, "-one": 10, "nanpay": 11, "-nan": 12, "snan": 13}


def _random(n, lo, hi, seed):
    g = torch.Generator().manual_seed(seed)
    return (torch.rand(n, generator=g, dtype=torch.float64) * (hi - lo) + lo).float()


# x: specials then random values in [-80, 80] (a quarter of them N(0, 2)); w: the same without the
# values exp overflows on in float32 (max) ; p: positive values over 70 binades plus +0 and +inf
_R = 2048
_RAND = _random(_R, -80.0, 80.0, 1)
_RAND[: _R // 4] = sh.seeded(_R // 4, seed=2, scale=2.0)
X = torch.cat([SPECIAL, _RAND])
W = torch.cat([SPECIAL[:8], SPECIAL[9:], _RAND])
P = torch.cat([torch.tensor([0.0, INF, NAN, -1.0, -INF]),
               torch.exp(_random(_R, -80.0, 80.0, 3).double()).float()])


def bits(t):
    return sh.as_bits(t)


def r32(t):
    """A float64 reference rounded once to float32 (round to nearest even)."""
    return t.to(torch.float32)


def ulp32(ref):
    """The spacing of float32 at |round(ref)| (at least the smallest subnormal)."""
    a = ref.to(torch.float32).abs()
    up = torch.nextafter(a, torch.full_like(a, INF))
    return (up - a).double().clamp_min(2.0 ** -149)


def same_bits_or_both_nan(a, b):
    ok = (a.view(torch.int32) == b.view(torch.int32)) | (torch.isnan(a) & torch.isnan(b))
    return bool(ok.all())


# ----------------------------------------------------------------------------- native functions

def f_unary(x, w, p):
    return (ops.relu(x), ops.sqrt(x), ops.tanh(x), ops.sigmoid(x), ops.gelu(x), ops.gelu(x, approximate="tanh"),
            ops.cos(x), ops.sin(x), ops.log(x), ops.frozen(x), -x, ops.clamp(x, -1.0, 1.0), ops.silu(x),
            ops.exp(w), ops.expm1(w), ops.rsqrt(p))


UNARY_NAMES = ["relu", "sqrt", "tanh", "sigmoid", "gelu", "gelu_tanh", "cos", "sin", "log", "frozen", "neg",
               "clamp", "silu", "exp", "expm1", "rsqrt"]


def f_binary(x, y):
    return (x + y, x - y, x * y, x / y, x == y, x != y, x < y, x <= y, x > y, x >= y, ops.where(x > y, x, y))


def f_scalars(x, n):
    return (x * 0.1, x + 0.1, x / 3.0, 0.1 * x, 1.0 - x, x * 3, x ** 3, x ** -1, x ** 0.5, n * 0.5, n / 3)


def f_casts(x):
    return (ops.cast(x, "i32"), ops.cast(x, "i64"), ops.cast(x, "bool"), ops.cast(x, "f16"), ops.cast(x, "bf16"),
            ops.cast(x, torch.int8), ops.cast(x, torch.uint8), ops.cast(x, "i16"))


def f_icasts(n, b):
    return ops.cast(n, "f32"), ops.cast(b, "f32"), ops.cast(b, "i64"), ops.cast(n, "bool"), n / n


def f_half(x, y):
    return x + y, x - y, x * y, x / y, ops.sqrt(ops.abs(x)), ops.cast(x, "f16"), ops.cast(x, "bf16")


def f_chain(x):
    return ops.tanh(x * 0.1 + 1.0) * x - ops.sigmoid(x) / 3.0


def f_chain_parts(x):
    a = x * 0.1
    b = a + 1.0
    c = ops.tanh(b)
    d = c * x
    e = ops.sigmoid(x)
    f = e / 3.0
    return d - f, a, b, c, d, e, f


@pytest.fixture(scope="module")
def unary_cpu():
    fn = sh.native(f_unary, X, W, P, executor="cpu")
    return fn, fn(X, W, P), sh.run(f_unary, X, W, P)


@pytest.fixture(scope="module")
def binary_cpu():
    z = [0.0, -0.0, 1.0, -1.0, INF, -INF, NAN, sh.f32_bits(0x7FC00123), sh.f32_bits(0x00800000), 3.0]
    xs = torch.tensor([a for a in z for _ in z], dtype=torch.float32)
    ys = torch.tensor([b for _ in z for b in z], dtype=torch.float32)
    xs[70:80] = sh.tensor_from_bits([0x7FC00123] * 10)    # torch.tensor keeps payloads only via bits
    ys[7::10] = sh.tensor_from_bits([0x7FC00123] * 10)
    rnd_x, rnd_y = sh.seeded(512, seed=5, scale=100.0), sh.seeded(512, seed=6, scale=3.0)
    xs, ys = torch.cat([xs, rnd_x]), torch.cat([ys, rnd_y])
    return xs, ys, sh.run(f_binary, xs, ys, executor="cpu"), sh.run(f_binary, xs, ys)


# ============================================================================= SEM-ELEM (common rules)

def _add(x, y):
    return x + y


def _sub(x, y):
    return x - y


def _div(x, y):
    return x / y


def _lt(x, y):
    return x < y


def _where3(c, x, y):
    return ops.where(c, x, y)


def _max2(x, y):
    return ops.maximum(x, y)


@pytest.mark.semantics("SEM-ELEM-1")
def test_broadcasting_and_empty_dims():
    a, b = torch.arange(3.0).reshape(3, 1), torch.arange(4.0)
    out = sh.run(_add, a, b)
    assert out.shape == (3, 4) and torch.equal(out, (a + b).double())
    c = torch.tensor([[True], [False]])
    assert sh.run(_where3, c, torch.ones(2, 1, 3), torch.zeros(3)).shape == (2, 2, 3)
    assert sh.run(_max2, torch.zeros(0, 3), torch.zeros(3)).shape == (0, 3)
    with pytest.raises(FrontendShapeError) as e:
        sh.run(_add, torch.zeros(3), torch.zeros(4))
    assert e.value.code == "shape_mismatch"


DTYPE_CASES = [  # (fn, a, b, result dtype)
    (_add, torch.float16, torch.float32, torch.float32),
    (_add, torch.int32, torch.int64, torch.int64),
    (_add, torch.bool, torch.bool, torch.bool),
    (_add, torch.int32, torch.float16, torch.float16),
    (_add, torch.bool, torch.int8, torch.int8),
    (_sub, torch.bfloat16, torch.float16, torch.float32),
    (_div, torch.int64, torch.int64, torch.float32),
    (_div, torch.bool, torch.int32, torch.float32),
    (_lt, torch.float32, torch.int64, torch.bool),
    (_max2, torch.int64, torch.float32, torch.float32),
]


@pytest.mark.semantics("SEM-ELEM-2")
def test_tensor_tensor_promotion():
    for fn, da, db, want in DTYPE_CASES:
        a, b = torch.ones(3, dtype=da), torch.ones(3, dtype=db)
        prog = sh.native(fn, a, b).program
        assert prog.outputs[0].type.dtype == want, (fn.__name__, da, db)
    # a 0 dim operand does not widen a dtype of its category
    a, b = torch.ones((), dtype=torch.float64), torch.ones(3, dtype=torch.float16)
    assert sh.native(_add, a, b).program.outputs[0].type.dtype == torch.float16
    a = torch.ones((), dtype=torch.float32)
    assert sh.native(_add, a, torch.ones(3, dtype=torch.int64)).program.outputs[0].type.dtype == torch.float32


def _plus2(x):
    return x + 2


def _plus15(x):
    return x + 1.5


def _plus_true(x):
    return x + True


def _rsub2(x):
    return 2 - x


def _folded(x):
    return x * (2 ** 3 + 0.5)


def _plus_str(x):
    return x + "a"


def _plus_none(x):
    return x + None


@pytest.mark.semantics("SEM-ELEM-3")
def test_python_scalar_typing():
    cases = [(_plus2, torch.int32, torch.int32), (_plus2, torch.bool, torch.int64), (_plus2, torch.float16, torch.float16),
             (_plus15, torch.int32, torch.float32), (_plus15, torch.bool, torch.float32),
             (_plus15, torch.float16, torch.float16), (_plus15, torch.bfloat16, torch.bfloat16),
             (_plus_true, torch.int8, torch.int8), (_rsub2, torch.int16, torch.int16)]
    for fn, d, want in cases:
        assert sh.native(fn, torch.ones(3, dtype=d)).program.outputs[0].type.dtype == want, (fn.__name__, d)
    i = torch.tensor([1, -2, 3], dtype=torch.int32)
    assert sh.run(_rsub2, i).tolist() == [1, 4, -1]
    # two Python numbers fold at compile time with Python semantics: one mul, no add
    prog = sh.native(_folded, torch.ones(3)).program
    assert [n.op for n in prog.nodes] == ["mul"]
    for fn in (_plus_str, _plus_none):
        with pytest.raises(FrontendError) as e:
            sh.run(fn, torch.ones(3))
        assert e.value.code == "type_error"


def _mul_tenth(x):
    return x * 0.1


def _i32_inc(x):
    return x + 1


@pytest.mark.semantics("SEM-ELEM-4")
def test_reference_float64_exact_constants_and_integer_wrap():
    x = torch.tensor([3.0, 0.7, 1e-3], dtype=torch.float32)
    out = sh.run(_mul_tenth, x)
    assert out.dtype == torch.float64
    assert torch.equal(out, x.double() * 0.1)              # the exact double 0.1, not float32(0.1)
    i = torch.tensor([2 ** 31 - 1, -5], dtype=torch.int32)
    got = sh.run(_i32_inc, i)
    assert got.dtype == torch.int32 and got.tolist() == [-2 ** 31, -4]


@pytest.mark.semantics("SEM-ELEM-5")
def test_cpu_basic_ops_correctly_rounded(binary_cpu):
    xs, ys, out, ref = binary_cpu
    for k in range(4):    # + - * /
        a, b = out[k], r32(ref[k])
        assert a.dtype == torch.float32
        fin = torch.isfinite(b)
        assert torch.equal(a[fin].view(torch.int32), b[fin].view(torch.int32)), k
    sh.golden("elementwise/binary_arith", *out[:4])


@pytest.fixture(scope="module")
def scalars_cpu():
    x = sh.tensor_from_bits([0x4044C028, 0x409CD474, 0x410F6E60, 0x3F800000, 0xC0000000, 0x0, 0x7FC00123,
                             0x7F800000, 0x3E99999A, 0x40490FDB])
    n = torch.tensor([0, 1, -3, 2 ** 24 + 1, 2 ** 40, -7, 5, 6, 7, 8], dtype=torch.int64)
    return x, n, sh.run(f_scalars, x, n, executor="cpu"), sh.run(f_scalars, x, n)


@pytest.mark.semantics("SEM-ELEM-5")
def test_cpu_python_constant_is_exact_double(scalars_cpu):
    x, n, out, ref = scalars_cpu
    for k in (0, 1, 2, 3, 4, 5, 7, 8):      # x*0.1, x+0.1, x/3.0, 0.1*x, 1.0-x, x*3, x**-1, x**0.5
        assert same_bits_or_both_nan(out[k][:6], r32(ref[k][:6])), k
    # x * 0.1 rounds once from the exact double product; eager torch rounds 0.1 to float32 first
    eager = x[:3] * 0.1
    assert bits(out[0][:3]) == bits(r32(x[:3].double() * 0.1))
    assert bits(out[0][:3]) != bits(eager)
    sh.golden("elementwise/scalars", *out)


@pytest.mark.semantics("SEM-ELEM-6")
def test_cpu_rounds_each_op_once_fused_or_not(scalars_cpu):
    x, n, out, ref = scalars_cpu
    # x ** 3 is (x * x) * x with a float32 rounding after each multiply, as eager float32
    assert bits(out[6][:6]) == bits((x * x * x)[:6])
    assert bits(out[6][:1]) != bits(r32(ref[6][:1]))      # 0x41e86eeb, the once rounded cube is ...ec
    xr = sh.seeded(4096, seed=11, scale=4.0)
    fused = sh.run(f_chain, xr, executor="cpu")
    parts = sh.run(f_chain_parts, xr, executor="cpu")
    assert bits(fused) == bits(parts[0])
    sh.golden("elementwise/chain", fused)


@pytest.mark.semantics("SEM-ELEM-7")
def test_cpu_integer_operands_become_float32(scalars_cpu):
    x, n, out, ref = scalars_cpu
    # n * 0.5 with n = 2^24 + 1: the int64 becomes float32 (2^24) first on the compiled path
    assert out[9][3].item() == 8388608.0 and ref[9][3].item() == 8388608.5
    assert out[10].dtype == torch.float32 and ref[10].dtype == torch.float64
    assert out[9][[0, 1, 2, 5]].tolist() == [0.0, 0.5, -1.5, -3.5]


@pytest.mark.semantics("SEM-ELEM-8")
@pytest.mark.parametrize("ex,dt", [("cpu16", torch.float16), ("cpubf16", torch.bfloat16)])
def test_16bit_executors_round_basic_ops_once(ex, dt):
    g = torch.Generator().manual_seed(21)
    x = (torch.randn(1024, generator=g, dtype=torch.float64) * 8).to(dt)
    y = (torch.randn(1024, generator=g, dtype=torch.float64) * 2).to(dt)
    y[y == 0] = 1
    out = sh.run(f_half, x, y, executor=ex)
    ref = sh.run(f_half, x, y)
    for k in range(5):
        assert out[k].dtype == dt, k
        assert torch.equal(out[k].float(), ref[k].to(dt).float()), k
    # a cast to the other 16 bit dtype rounds to nearest even from the executor's value
    other = 6 if dt == torch.float16 else 5
    assert torch.equal(out[other].float(), ref[other].float().to(dt).float())
    sh.golden(f"elementwise/half_{ex}", *out)


@pytest.mark.semantics("SEM-ELEM-9")
def test_cpu_transcendental_accuracy(unary_cpu):
    _, out, ref = unary_cpu
    lo = N_SPECIAL
    bound = {"tanh": 4, "sigmoid": 4, "cos": 4, "sin": 4, "log": 4, "silu": 4, "exp": 4, "expm1": 4,
             "rsqrt": 4, "gelu_tanh": 32}
    for name, ulps in bound.items():
        k = UNARY_NAMES.index(name)
        start = lo - 1 if name in ("exp", "expm1") else lo     # W has one special fewer
        if name == "rsqrt":
            start = 5
        a, r = out[k][start:].double(), ref[k][start:]
        fin = torch.isfinite(r)
        err = ((a[fin] - r[fin]).abs() / ulp32(r[fin])).max().item()
        assert err <= ulps, (name, err)
    for name in ("relu", "sqrt", "frozen", "neg", "clamp"):
        k = UNARY_NAMES.index(name)
        assert same_bits_or_both_nan(out[k][lo:], r32(ref[k][lo:])), name


@pytest.mark.semantics("SEM-ELEM-9")
def test_cpu_gelu_exact_accuracy(unary_cpu):
    _, out, ref = unary_cpu
    k = UNARY_NAMES.index("gelu")
    a, r = out[k][N_SPECIAL:].double(), ref[k][N_SPECIAL:]
    err = (a - r).abs() / ulp32(r)
    # within 32 ulps where |gelu| >= 2^-60; in the far negative tail 1 + erf cancels in both
    big = r.abs() >= 2.0 ** -60
    assert err[big].max().item() <= 32
    assert ((a - r).abs()[~big] <= 2.0 ** -60).all()


@pytest.mark.semantics("SEM-ELEM-10")
def test_cpu_bits_are_run_to_run_and_position_independent(unary_cpu):
    fn, out, _ = unary_cpu
    again = fn(X, W, P)
    assert all(sh.sha256(a) == sh.sha256(b) for a, b in zip(out, again))
    gx, gw, gp = (torch.Generator().manual_seed(s) for s in (7, 8, 9))
    px, pw, pp = (torch.randperm(t.numel(), generator=g) for t, g in ((X, gx), (W, gw), (P, gp)))
    perm = fn(X[px], W[pw], P[pp])
    for k, (a, b) in enumerate(zip(out, perm)):
        src = pw if k in (13, 14) else pp if k == 15 else px
        assert same_bits_or_both_nan(a[src], b), UNARY_NAMES[k]


@pytest.mark.semantics("SEM-ELEM-10")
def test_cpu_nan_bits_are_position_independent(unary_cpu):
    fn, out, _ = unary_cpu
    g = torch.Generator().manual_seed(7)
    px = torch.randperm(X.numel(), generator=g)
    perm = fn(X[px], W, P)
    for k in range(13):
        assert bits(out[k][px]) == bits(perm[k]), UNARY_NAMES[k]


@pytest.mark.semantics("SEM-ELEM-9")
def test_cpu_math_bits_are_the_same_everywhere():
    """kernel/cpu_math.py, the exp, expm1, log, tanh, erf, sin and cos the CPU kernels call (no C
    library function): its float64 results on seeded inputs over each function's range and edges,
    recorded once; CI compares them on Linux and Windows."""
    import numpy as np
    from truestar.kernel import cpu_math as CM
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # tests/: test_cpu_math
    from test_cpu_math import _inputs
    for name in sorted(CM.FUNCTIONS):
        xs = _inputs(name, 1000, 7)
        out = np.array([CM.FUNCTIONS[name](float(x)) for x in xs], dtype=np.float64)
        sh.golden(f"elementwise/cpu_math_{name}", torch.from_numpy(xs), torch.from_numpy(out))


_THREADS_SCRIPT = """
import sys
sys.path.insert(0, sys.argv[1])
import torch
import semharness as sh
import test_sem_elementwise as T
x = sh.tensor_from_bits([0x4044C028, 0x409CD474, 0x410F6E60, 0x3F800000, 0xC0000000, 0x0, 0x7FC00123,
                         0x7F800000, 0x3E99999A, 0x40490FDB])
n = torch.tensor([0, 1, -3, 2 ** 24 + 1, 2 ** 40, -7, 5, 6, 7, 8], dtype=torch.int64)
out = sh.run(T.f_scalars, x, n, executor="cpu")
u = sh.native(T.f_unary, T.X, T.W, T.P, executor="cpu")(T.X, T.W, T.P)
print(sh.sha256(*out), sh.sha256(*(o[T.N_SPECIAL:] for o in u)))
"""


@pytest.mark.semantics("SEM-ELEM-10")
def test_cpu_bits_do_not_depend_on_the_numba_thread_count():
    """BUG-GEN-1: numba splits a prange by its thread count, and LLVM's vector loop gave a NaN
    from sqrt or a division other bits than its scalar remainder, so the goldens changed with
    NUMBA_NUM_THREADS (1 on the CPU test box). Each run is a new process (numba reads the count
    at import)."""
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path

    here = str(Path(__file__).resolve().parent)
    seen = {}
    for threads in ("1", "2"):
        env = dict(os.environ, NUMBA_NUM_THREADS=threads, OMP_NUM_THREADS=threads)
        r = subprocess.run([sys.executable, "-c", _THREADS_SCRIPT, here], env=env, capture_output=True,
                           text=True, timeout=600)
        assert r.returncode == 0, r.stderr[-2000:]
        seen[threads] = r.stdout.split()[-2:]
    assert seen["1"] == seen["2"], seen
    want = json.loads(sh._golden_file("test_sem_elementwise").read_text())
    assert seen["1"] == [want["elementwise/scalars"], want["elementwise/unary_random"]]


def _exp1(x):
    return ops.exp(x)


@pytest.mark.semantics("SEM-ELEM-11")
def test_cpu_float32_overflow_is_inf():
    x = torch.tensor([89.0, -104.0, 1.0])
    out = sh.run(_exp1, x, executor="cpu")
    assert out[0].item() == INF and out[1].item() == 0.0


@pytest.mark.semantics("SEM-ELEM-11")
def test_reference_has_no_float32_overflow():
    out = sh.run(_exp1, torch.tensor([89.0]))
    assert math.isfinite(out.item()) and out.item() > 3.4028234663852886e38


@pytest.mark.semantics("SEM-ELEM-12")
def test_nan_in_nan_out_and_copy_ops_keep_bits(unary_cpu):
    _, out, ref = unary_cpu
    nan_in = [IDX["nan"], IDX["nanpay"], IDX["-nan"], IDX["snan"]]
    for k, name in enumerate(UNARY_NAMES):
        sel = [i - 1 if name in ("exp", "expm1") and i > 8 else i for i in nan_in]
        if name == "rsqrt":
            sel = [2]
        assert torch.isnan(out[k][sel]).all(), name
        assert torch.isnan(ref[k][sel]).all(), name
    sp = SPECIAL[nan_in]
    for name in ("frozen", "clamp"):           # copies and selections return the input bits
        assert bits(out[UNARY_NAMES.index(name)][nan_in]) == bits(sp), name
    assert bits(out[UNARY_NAMES.index("neg")][nan_in]) == [b ^ 0x80000000 for b in bits(sp)]
    sh.golden("elementwise/unary_specials", *(o[:N_SPECIAL] for o in out))
    sh.golden("elementwise/unary_random", *(o[N_SPECIAL:] for o in out))


@pytest.mark.semantics("SEM-ELEM-13")
def test_same_bits_is_refused_on_cpu():
    from truestar.compiler import compile_program
    prog = sh.native(_exp1, torch.ones(3)).program
    with sh.raises_code("TS1330"):
        compile_program(prog, "cpu", same_bits=True)
    with sh.raises_code("TS1330"):         # the executor's same_bits is that mode for every program
        CompiledExecutor("cpu", "float32", same_bits=True)


@pytest.mark.semantics("SEM-ELEM-14")
def test_kernel_layer_round_once_on_cpu(monkeypatch):
    from truestar import kernel as K
    from truestar.kernel import ir, roundonce as R
    monkeypatch.setenv("TRUESTAR_VERIFY", "0")
    N = K.sym("N")
    i = K.axis("i", N)
    xb = K.buffer("x", (N,), "float32")
    k = K.kernel("sem_ro", [K.output(f"y_{f}", (i,), getattr(ir, f)(xb[i]), "float32") for f in R.FUNCTIONS])
    fn = K.compile(k, "cpu", math="round_once", tune=False)
    g = torch.Generator().manual_seed(17)
    x = torch.randint(-(1 << 31), 1 << 31, (4096,), generator=g, dtype=torch.int64).to(torch.int32).view(torch.float32)
    x = torch.cat([x, SPECIAL])
    got = fn(x=x)
    got = [got[f"y_{f}"] for f in R.FUNCTIONS]
    for f, gv in zip(R.FUNCTIONS, got):
        want = R.apply(f, x, torch.float32)
        gz = torch.where(gv == 0, torch.zeros_like(gv), gv)
        wz = torch.where(want == 0, torch.zeros_like(want), want)
        assert bits(gz) == bits(wz), f
        assert all(b == CANON for b in bits(gv[torch.isnan(gv)])), f


# ============================================================================= Python operators

def _ops_basic(x, y):
    return x + y, x - y, x * y, x / y, -x, +x


def _neg(x):
    return -x


@pytest.mark.semantics("SEM-PYOP-1")
def test_operators_map_to_ir_ops():
    x, y = torch.tensor([1.5, -2.0]), torch.tensor([0.5, 4.0])
    prog = sh.native(_ops_basic, x, y).program
    assert [n.op for n in prog.nodes] == ["add", "sub", "mul", "div", "neg"]
    out = sh.run(_ops_basic, x, y)
    assert [t.tolist() for t in out] == [[2.0, 2.0], [1.0, -6.0], [0.75, -8.0], [3.0, -0.5], [-1.5, 2.0],
                                         [1.5, -2.0]]
    assert bits(sh.run(_neg, torch.tensor([0.0])).float()) == [0x80000000]
    with pytest.raises(NotImplementedError):
        sh.run(_neg, torch.tensor([True, False]))


def _cmps(x, y):
    return x == y, x != y, x < y, x <= y, x > y, x >= y


def _chain(x):
    return 0 < x < 2


def _cmp_mixed(n, f):
    return n == f, n < 2.5


@pytest.mark.semantics("SEM-PYOP-2")
def test_comparisons_ieee(binary_cpu):
    xs, ys, out, ref = binary_cpu
    want = [xs == ys, xs != ys, xs < ys, xs <= ys, xs > ys, xs >= ys]
    for k in range(6):
        assert out[4 + k].dtype == torch.bool and torch.equal(out[4 + k], want[k]), k
        assert torch.equal(ref[4 + k], want[k]), k
    zero = sh.run(_cmps, torch.tensor([0.0, NAN]), torch.tensor([-0.0, NAN]))
    assert [t.tolist() for t in zero] == [[True, False], [False, True], [False, False], [True, False],
                                          [False, False], [True, False]]
    assert sh.run(_chain, torch.tensor([-1.0, 1.0, 2.0])).tolist() == [False, True, False]
    big = torch.tensor([2 ** 53 + 1], dtype=torch.int64)
    eq, lt = sh.run(_cmp_mixed, big, torch.tensor([2.0 ** 53], dtype=torch.float64))
    assert eq.tolist() == [True] and lt.tolist() == [False]       # compared in float64
    sh.golden("elementwise/compare", *out[4:10])


def _p2(x):
    return x ** 2


def _p3(x):
    return x ** 3


def _pm2(x):
    return x ** -2


def _ph(x):
    return x ** 0.5


def _pmh(x):
    return x ** -0.5


def _p0(x):
    return x ** 0


def _p17(x):
    return x ** 17


def _p2f(x):
    return x ** 2.0


def _pt(x):
    return 2.0 ** x


@pytest.mark.semantics("SEM-PYOP-3")
def test_power_forms_and_refusals():
    x = torch.tensor([1.5, -2.0, 4.0])
    assert [n.op for n in sh.native(_p3, x).program.nodes] == ["mul", "mul"]
    assert [n.op for n in sh.native(_pm2, x).program.nodes] == ["mul", "div"]
    assert [n.op for n in sh.native(_ph, x).program.nodes] == ["sqrt"]
    assert [n.op for n in sh.native(_pmh, x).program.nodes] == ["rsqrt"]
    assert sh.run(_pm2, x).tolist() == [1 / 2.25, 0.25, 1 / 16]
    i = torch.tensor([1, -2, 3], dtype=torch.int32)
    assert sh.run(_p2, i).dtype == torch.int32 and sh.run(_p2, i).tolist() == [1, 4, 9]
    assert sh.run(_pm2, i).dtype == torch.float64 and sh.run(_pm2, i).tolist() == [1.0, 0.25, 1 / 9]
    for fn in (_p0, _p17, _p2f, _pt):
        with pytest.raises(UnsupportedConstructError) as e:
            sh.run(fn, x)
        assert e.value.code == "unsupported_construct"


def _band(a, b):
    return a & b, a | b


def _bool_ops(x, y):
    return (x > 0) and (y > 0), (x > 0) or (y > 0), not x, x if y > 0 else -x


def _iand(a, b):
    return a & b


def _xor(a, b):
    return a ^ b


def _fdiv(a, b):
    return a // b


def _mod(a, b):
    return a % b


def _shl(a, b):
    return a << b


def _band_py(a):
    return a | True


@pytest.mark.semantics("SEM-PYOP-4")
def test_logical_operators_and_refusals():
    a, b = torch.tensor([True, True, False, False]), torch.tensor([True, False, True, False])
    andv, orv = sh.run(_band, a, b)
    assert andv.tolist() == [True, False, False, False] and orv.tolist() == [True, True, True, False]
    x, y = torch.tensor([1.0, 0.0, -1.0, NAN]), torch.tensor([1.0, 1.0, -1.0, 1.0])
    r_and, r_or, r_not, r_if = sh.run(_bool_ops, x, y)
    assert r_and.tolist() == [True, False, False, False]
    assert r_or.tolist() == [True, True, False, True]
    assert r_not.tolist() == [False, True, False, False]       # not x is x == 0 (NaN is True)
    assert r_if.tolist()[:3] == [1.0, 0.0, 1.0]
    i = torch.tensor([3, 5], dtype=torch.int64)
    for fn in (_iand, _xor, _fdiv, _mod, _shl):
        with pytest.raises(UnsupportedConstructError):
            sh.run(fn, i, i)
    with pytest.raises(UnsupportedConstructError):
        sh.run(_band_py, a)


def _inv(x):
    return ~x


@pytest.mark.semantics("SEM-PYOP-5")
def test_invert_bool_is_logical_not():
    assert sh.run(_inv, torch.tensor([True, False])).tolist() == [False, True]


@pytest.mark.semantics("SEM-PYOP-5")
def test_invert_int_is_bitwise_not():
    out = sh.run(_inv, torch.tensor([1, -2, 0], dtype=torch.int32))
    assert out.dtype == torch.int32 and out.tolist() == [-2, 1, -1]
    for dt in (torch.int64, torch.int16, torch.int8, torch.uint8):
        x = torch.tensor([1, 0, 7, 100], dtype=dt)
        for ex in ("ref", "cpu"):
            got = sh.run(_inv, x, executor=ex)
            assert got.dtype == dt and got.tolist() == (~x).tolist(), (dt, ex)


@pytest.mark.semantics("SEM-PYOP-5")
def test_invert_float_is_refused():
    with pytest.raises(UnsupportedConstructError):
        sh.run(_inv, torch.tensor([1.0]))


@pytest.mark.semantics("SEM-PYOP-6")
def test_division_by_zero(binary_cpu):
    xs, ys, out, ref = binary_cpu
    for t in (out[3], ref[3]):
        t = t.double()
        for i in range(xs.numel()):
            a, b = xs[i].item(), ys[i].item()
            if b != 0:
                continue
            v = t[i].item()
            if a != a or a == 0:
                assert v != v, (a, b)
            else:
                assert v == math.copysign(INF, a) * math.copysign(1.0, b), (a, b, v)
    n = torch.tensor([1, 0, -3], dtype=torch.int64)
    z = torch.zeros(3, dtype=torch.int64)
    q = sh.run(_div, n, z)
    assert q.dtype == torch.float64 and q[0].item() == INF and q[1].item() != q[1].item() and q[2].item() == -INF


# ============================================================================= per op

def _relu(x):
    return ops.relu(x)


@pytest.mark.semantics("SEM-RELU-1")
def test_relu_dtypes():
    i = torch.tensor([3, -2, 0], dtype=torch.int64)
    assert sh.run(_relu, i).dtype == torch.int64 and sh.run(_relu, i).tolist() == [3, 0, 0]
    b = torch.tensor([True, False])
    assert sh.run(_relu, b).dtype == torch.bool
    assert sh.run(_relu, torch.zeros(2, 0, 3)).shape == (2, 0, 3)


@pytest.mark.semantics("SEM-RELU-2")
def test_relu_values(unary_cpu):
    _, out, ref = unary_cpu
    k = UNARY_NAMES.index("relu")
    s = SPECIAL
    for t in (out[k], ref[k].float()):
        assert bits(t[[IDX["+0"], IDX["-0"]]]) == [0, 0]          # relu(-0) is +0 (eager torch keeps -0)
        assert t[IDX["-inf"]].item() == 0.0 and t[IDX["+inf"]].item() == INF
        assert torch.isnan(t[[IDX["nan"], IDX["-nan"]]]).all()
        assert t[IDX["min_sub"]].item() == s[IDX["min_sub"]].item()
    assert bits(out[k][[IDX["nanpay"], IDX["-nan"]]]) == [0x7FC00123, 0xFFC00000]


@pytest.mark.semantics("SEM-GELU-1")
def test_gelu_formula_and_attribute():
    def gelu_t(x):
        return ops.gelu(x, approximate="tanh")

    def gelu_bad(x):
        return ops.gelu(x, approximate="sigmoid")

    x = sh.seeded(64, seed=4, dtype=torch.float64, scale=3.0)
    assert torch.allclose(sh.run(_gelu, x), 0.5 * x * (1 + torch.erf(x / math.sqrt(2))), rtol=0, atol=1e-15)
    t = 0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x ** 3)))
    assert torch.allclose(sh.run(gelu_t, x), t, rtol=0, atol=1e-15)
    with pytest.raises(UnsupportedConstructError):
        sh.run(gelu_bad, x)


def _gelu(x):
    return ops.gelu(x)


@pytest.mark.semantics("SEM-GELU-2")
def test_gelu_special_values(unary_cpu):
    _, out, ref = unary_cpu
    for name in ("gelu", "gelu_tanh"):
        k = UNARY_NAMES.index(name)
        for t in (out[k], ref[k].float()):
            assert t[IDX["+inf"]].item() == INF
            assert math.isnan(t[IDX["-inf"]].item())
            assert bits(t[[IDX["+0"], IDX["-0"]]]) == [0, 0x80000000]
            assert t[IDX["max"]].item() == s_max()


def s_max():
    return SPECIAL[IDX["max"]].item()


@pytest.mark.semantics("SEM-SIGMOID-1")
def test_sigmoid_values(unary_cpu):
    _, out, ref = unary_cpu
    k = UNARY_NAMES.index("sigmoid")
    for t in (out[k], ref[k].float()):
        assert t[IDX["-inf"]].item() == 0.0 and t[IDX["+inf"]].item() == 1.0
        assert t[IDX["+0"]].item() == 0.5 and t[IDX["-0"]].item() == 0.5
        assert t[IDX["max"]].item() == 1.0
    assert out[k][N_SPECIAL - 2].item() == 0.0            # sigmoid(-104) underflows float32
    assert ((out[k] >= 0) & (out[k] <= 1) | torch.isnan(out[k])).all()


@pytest.mark.semantics("SEM-TANH-1")
def test_tanh_values(unary_cpu):
    _, out, ref = unary_cpu
    k = UNARY_NAMES.index("tanh")
    for t in (out[k], ref[k].float()):
        assert t[IDX["+inf"]].item() == 1.0 and t[IDX["-inf"]].item() == -1.0
        assert bits(t[[IDX["+0"], IDX["-0"], IDX["min_sub"]]]) == [0, 0x80000000, 1]
    r = out[k][N_SPECIAL:]
    assert (r.abs() <= 1).all()
    fn = unary_cpu[0]
    assert bits(fn(-X, W, P)[k][N_SPECIAL:]) == bits(-r)      # odd, bitwise


@pytest.mark.semantics("SEM-SILU-1")
def test_silu_values(unary_cpu):
    _, out, ref = unary_cpu
    k = UNARY_NAMES.index("silu")
    for t in (out[k], ref[k].float()):
        assert t[IDX["+inf"]].item() == INF and math.isnan(t[IDX["-inf"]].item())
        assert bits(t[[IDX["+0"], IDX["-0"]]]) == [0, 0x80000000]
    x = X[N_SPECIAL:].double()
    assert torch.allclose(ref[k][N_SPECIAL:], x / (1 + torch.exp(-x)), rtol=1e-14, atol=0)


@pytest.mark.semantics("SEM-EXP-1")
def test_exp_values(unary_cpu):
    _, out, ref = unary_cpu
    k = UNARY_NAMES.index("exp")
    for t in (out[k], ref[k].float()):
        assert t[IDX["+inf"]].item() == INF and t[IDX["-inf"]].item() == 0.0
        assert t[IDX["+0"]].item() == 1.0 and t[IDX["-0"]].item() == 1.0
        assert t[IDX["min_sub"]].item() == 1.0
    assert out[k][N_SPECIAL - 3].item() == 0.0         # exp(-104) underflows to +0 in float32


@pytest.mark.semantics("SEM-SQRT-1")
def test_sqrt_values(unary_cpu):
    _, out, ref = unary_cpu
    k = UNARY_NAMES.index("sqrt")
    for t in (out[k], ref[k].float()):
        assert bits(t[[IDX["+0"], IDX["-0"]]]) == [0, 0x80000000]
        assert t[IDX["+inf"]].item() == INF
        assert torch.isnan(t[[IDX["-inf"], IDX["-one"]]]).all()
    assert same_bits_or_both_nan(out[k][N_SPECIAL:], r32(ref[k][N_SPECIAL:]))


def _rsqrt(x):
    return ops.rsqrt(x)


@pytest.mark.semantics("SEM-RSQRT-1")
def test_rsqrt_values(unary_cpu):
    _, out, ref = unary_cpu
    k = UNARY_NAMES.index("rsqrt")
    for t in (out[k], ref[k].float()):
        assert t[0].item() == INF and t[1].item() == 0.0
        assert torch.isnan(t[2:5]).all()
    assert sh.run(_rsqrt, torch.tensor([-0.0])).item() == -INF


@pytest.mark.semantics("SEM-RSQRT-1")
def test_rsqrt_negative_zero_cpu():
    assert sh.run(_rsqrt, torch.tensor([-0.0, 4.0]), executor="cpu")[0].item() == -INF


@pytest.mark.semantics("SEM-LOG-1")
def test_log_values(unary_cpu):
    _, out, ref = unary_cpu
    k = UNARY_NAMES.index("log")
    for t in (out[k], ref[k].float()):
        assert t[IDX["+0"]].item() == -INF and t[IDX["-0"]].item() == -INF
        assert t[IDX["+inf"]].item() == INF and bits(t[[IDX["one"]]]) == [0]
        assert torch.isnan(t[[IDX["-inf"], IDX["-one"]]]).all()
    assert out[k][IDX["min_sub"]].item() == pytest.approx(-103.27893, abs=1e-4)


@pytest.mark.semantics("SEM-TRIG-1")
def test_cos_sin_values(unary_cpu):
    _, out, ref = unary_cpu
    c, s = UNARY_NAMES.index("cos"), UNARY_NAMES.index("sin")
    for t in (out[c], ref[c].float()):
        assert t[IDX["+0"]].item() == 1.0 and t[IDX["-0"]].item() == 1.0
        assert torch.isnan(t[[IDX["+inf"], IDX["-inf"]]]).all()
    for t in (out[s], ref[s].float()):
        assert bits(t[[IDX["+0"], IDX["-0"], IDX["min_sub"]]]) == [0, 0x80000000, 1]
        assert torch.isnan(t[[IDX["+inf"], IDX["-inf"]]]).all()
    assert (out[c][N_SPECIAL:].abs() <= 1).all() and (out[s][N_SPECIAL:].abs() <= 1).all()


def _cos(x):
    return ops.cos(x)


def _sin(x):
    return ops.sin(x)


def _log(x):
    return ops.log(x)


def _exp(x):
    return ops.exp(x)


def _sqrt(x):
    return ops.sqrt(x)


def _tanh(x):
    return ops.tanh(x)


def _sigmoid(x):
    return ops.sigmoid(x)


def _silu(x):
    return ops.silu(x)


def _relu_str(x):
    return ops.relu("a")


@pytest.mark.semantics("SEM-UNARY-1")
def test_unary_dtypes_and_argument_refusal():
    i = torch.tensor([1, 4, 9], dtype=torch.int64)
    for fn in (_cos, _sin, _log):
        assert sh.native(fn, i).program.outputs[0].type.dtype == torch.float32
    assert sh.run(_log, i).tolist() == [0.0, math.log(4), math.log(9)]
    for d in (torch.float16, torch.bfloat16, torch.float64):
        for fn in (_exp, _tanh, _cos):
            assert sh.native(fn, torch.ones(2, dtype=d)).program.outputs[0].type.dtype == d
    with pytest.raises(FrontendError) as e:
        sh.run(_relu_str, torch.ones(2))
    assert e.value.code == "type_error"


@pytest.mark.semantics("SEM-UNARY-1")
def test_float_unary_of_integers_is_float32():
    i = torch.tensor([1, 4, 9], dtype=torch.int64)
    for fn in (_exp, _sqrt, _rsqrt, _tanh, _sigmoid, _silu, _gelu):
        out = sh.run(fn, i)
        assert sh.native(fn, i).program.outputs[0].type.dtype == torch.float32, fn.__name__
        assert out.dtype == torch.float64
        cpu = sh.run(fn, i, executor="cpu")
        assert cpu.dtype == torch.float32 and torch.allclose(cpu.double(), out, rtol=1e-6), fn.__name__


def _abs(x):
    return ops.abs(x)


def _abs_builtin(x):
    return abs(x), x.abs()


@pytest.mark.semantics("SEM-ABS-1")
def test_abs_values_and_spellings():
    x = torch.tensor([-3.0, 2.5, -INF, NAN, sh.f32_bits(0x80000001)])
    out = sh.run(_abs, x)
    assert out.tolist()[:3] == [3.0, 2.5, INF] and math.isnan(out[3].item())
    assert out[4].item() == sh.f32_bits(1)
    a, b = sh.run(_abs_builtin, x)
    assert bits(a.float()) == bits(out.float()) == bits(b.float())
    i = torch.tensor([-3, 0, 2 ** 31 - 1], dtype=torch.int32)
    assert sh.run(_abs, i).dtype == torch.int32 and sh.run(_abs, i).tolist() == [3, 0, 2 ** 31 - 1]


@pytest.mark.semantics("SEM-ABS-2")
def test_abs_clears_the_sign_bit():
    x = sh.tensor_from_bits([0x80000000, 0xFFC00000])
    assert bits(sh.run(_abs, x).float()) == [0x0, 0x7FC00000]
    assert bits(sh.run(_abs, x, executor="cpu"))[:1] == [0x0]


@pytest.mark.semantics("SEM-ABS-3")
def test_abs_of_bool_is_refused_at_trace():
    with pytest.raises(FrontendShapeError):
        sh.native(_abs, torch.tensor([True, False]))


def _clamp_t(x, lo):
    return ops.clamp(x, lo)


def _clamp_none(x):
    return ops.clamp(x)


def _clamp_swapped(x):
    return ops.clamp(x, 2.0, 1.0)


def _clamp_lo(x):
    return ops.clamp(x, min=0.0)


def _clamp_hi(x):
    return ops.clamp(x, max=-0.0)


def _clamp_zero(x):
    return ops.clamp(x, min=0.0), ops.clamp(x, max=-0.0)


def _clamp_half(x):
    return ops.clamp(x, 0.5)


@pytest.mark.semantics("SEM-CLAMP-1")
def test_clamp_bounds_are_static():
    x = torch.tensor([1.0, -1.0])
    with pytest.raises(StaticValueError) as e:
        sh.run(_clamp_t, x, x)
    assert e.value.code == "not_static"
    assert torch.equal(sh.run(_clamp_none, x), x.double())


@pytest.mark.semantics("SEM-CLAMP-2")
def test_clamp_values(unary_cpu):
    _, out, ref = unary_cpu
    k = UNARY_NAMES.index("clamp")
    for t in (out[k], ref[k].float()):
        assert t[IDX["+inf"]].item() == 1.0 and t[IDX["-inf"]].item() == -1.0
        assert torch.isnan(t[[IDX["nan"], IDX["nanpay"], IDX["-nan"], IDX["snan"]]]).all()
        assert bits(t[[IDX["+0"], IDX["-0"]]]) == [0, 0x80000000]
    x = torch.tensor([0.0, 1.5, 3.0, NAN])
    sw = sh.run(_clamp_swapped, x)
    assert sw.tolist()[:3] == [1.0, 1.0, 1.0] and math.isnan(sw[3].item())   # min > max gives max
    i = torch.tensor([-5, 1, 9], dtype=torch.int64)

    def clamp_int(x):
        return ops.clamp(x, 0, 2)
    assert sh.run(clamp_int, i).dtype == torch.int64 and sh.run(clamp_int, i).tolist() == [0, 1, 2]


@pytest.mark.semantics("SEM-CLAMP-3")
def test_clamp_signed_zero_compiled():
    z = torch.tensor([-0.0, 0.0, 2.0])
    lo, hi = sh.run(_clamp_zero, z, executor="cpu")
    assert bits(lo) == [0, 0, 0x40000000]
    assert bits(hi) == [0x80000000, 0x80000000, 0x80000000]


@pytest.mark.semantics("SEM-CLAMP-3")
def test_clamp_signed_zero_reference():
    z = torch.tensor([-0.0, 0.0])
    assert bits(sh.run(_clamp_lo, z).float()) == [0, 0]
    assert bits(sh.run(_clamp_hi, z).float()) == [0x80000000, 0x80000000]


@pytest.mark.semantics("SEM-CLAMP-4")
def test_clamp_integer_by_float_bound_promotes():
    out = sh.run(_clamp_half, torch.tensor([1, -2, 3], dtype=torch.int64))
    assert out.dtype.is_floating_point and out.tolist() == [1.0, 0.5, 3.0]
    cpu = sh.run(_clamp_half, torch.tensor([1, -2, 3], dtype=torch.int64), executor="cpu")
    assert cpu.dtype == torch.float32 and cpu.tolist() == [1.0, 0.5, 3.0]


def _mm(a, b):
    return ops.maximum(a, b), ops.minimum(a, b)


def _mm_scalar(a):
    return ops.maximum(a, 2.5), ops.minimum(2, a)


@pytest.mark.semantics("SEM-MAXIMUM-1")
def test_maximum_minimum_inputs(binary_cpu):
    a, b = torch.tensor([[1.0], [5.0]]), torch.tensor([2.0, 3.0, 7.0])
    mx, mn = sh.run(_mm, a, b)
    assert mx.shape == (2, 3) and torch.equal(mx, torch.maximum(a, b).double())
    assert torch.equal(mn, torch.minimum(a, b).double())
    i = torch.tensor([1, 3, 5], dtype=torch.int64)
    hi, lo = sh.run(_mm_scalar, i)
    assert hi.dtype == torch.float64 and hi.tolist() == [2.5, 3.0, 5.0]
    assert lo.dtype == torch.int64 and lo.tolist() == [1, 2, 2]
    xs, ys = binary_cpu[:2]
    fin = torch.isfinite(xs) & torch.isfinite(ys) & ((xs != 0) | (ys != 0))
    out = sh.run(_mm, xs[fin], ys[fin], executor="cpu")
    assert torch.equal(out[0], torch.maximum(xs[fin], ys[fin])) and torch.equal(out[1], torch.minimum(xs[fin], ys[fin]))
    sh.golden("elementwise/maxmin_finite", *out)


@pytest.mark.semantics("SEM-MAXIMUM-2")
def test_maximum_minimum_nan_and_signed_zero():
    a = torch.tensor([NAN, 1.0, 0.0, -0.0])
    b = torch.tensor([1.0, NAN, -0.0, 0.0])
    for mx, mn in (sh.run(_mm, a, b), sh.run(_mm, a, b, executor="cpu"), _mm(a, b)):
        assert torch.isnan(mx[:2]).all() and torch.isnan(mn[:2]).all()
        assert bits(mx[2:].float()) == [0, 0] and bits(mn[2:].float()) == [0x80000000, 0x80000000]


def _where_scalars(c):
    return ops.where(c, 1.0, 2)


def _where_numcond(x):
    return ops.where(x, x, 0.0)


def _where_mixed(c, n):
    return ops.where(c, n, 1.5)


def _ifexp(x):
    return x if x > 0 else 0.0


@pytest.mark.semantics("SEM-WHERE-1")
def test_where_inputs_and_dtype():
    c = torch.tensor([True, False, True])
    out = sh.run(_where_scalars, c)
    assert sh.native(_where_scalars, c).program.outputs[0].type.dtype == torch.float32
    assert out.tolist() == [1.0, 2.0, 1.0]
    x = torch.tensor([2.0, 0.0, -0.0, NAN])
    got = sh.run(_where_numcond, x)
    assert got[:3].tolist() == [2.0, 0.0, 0.0] and math.isnan(got[3].item())   # condition x != 0
    n = torch.tensor([1, 2, 3], dtype=torch.int64)
    assert sh.native(_where_mixed, c, n).program.outputs[0].type.dtype == torch.float32
    assert sh.run(_where_mixed, c, n).tolist() == [1.0, 1.5, 3.0]
    assert [nd.op for nd in sh.native(_ifexp, x).program.nodes] == ["gt", "where"]


@pytest.mark.semantics("SEM-WHERE-2")
def test_where_selects_bits_exactly(binary_cpu):
    xs, ys, out, ref = binary_cpu
    want = torch.where(xs > ys, xs, ys)
    assert bits(out[10]) == bits(want)
    assert bits(ref[10].float()) == bits(want)
    sh.golden("elementwise/where", out[10])


def _cast_bad(x):
    return ops.cast(x, "f8")


def _cast_methods(x):
    return x.float(), x.double(), x.long()


CAST_IN = torch.tensor([0.0, -0.0, 2.7, -2.7, 0.5, -0.5, 1.5, 127.9, 128.0, 255.5, 256.5, -129.0, 3e9, -3e9, 1e20,
                        INF, -INF, NAN, 65504.0, 65519.0, 65520.0, 1e-8, 6e-8, 2.98e-8, 1.00390625, 1.01171875,
                        3.0e38, 0.1, 3.3961e38, sh.f32_bits(1)])
IN_RANGE = slice(0, 12)


@pytest.fixture(scope="module")
def casts_cpu():
    return sh.run(f_casts, CAST_IN, executor="cpu"), sh.run(f_casts, CAST_IN)


@pytest.mark.semantics("SEM-CAST-1")
def test_cast_dtype_names():
    x = torch.tensor([1.5, -2.5])
    for name, dt in (("f32", torch.float32), ("bf16", torch.bfloat16), ("f16", torch.float16), ("i64", torch.int64),
                     ("i32", torch.int32), ("bool", torch.bool), (torch.int8, torch.int8), ("f64", torch.float64)):
        def f(x):
            return ops.cast(x, name)
        assert sh.native(f, x).program.outputs[0].type.dtype == dt, name
    a, b, c = sh.run(_cast_methods, torch.tensor([1, -2], dtype=torch.int64))
    assert [t.dtype for t in (a, b, c)] == [torch.float64, torch.float64, torch.int64]


@pytest.mark.semantics("SEM-CAST-1")
def test_cast_unknown_name_is_a_frontend_error():
    with pytest.raises(FrontendError):
        sh.run(_cast_bad, torch.ones(2))


@pytest.mark.semantics("SEM-CAST-2")
def test_cast_float_to_int_truncates(casts_cpu):
    out, ref = casts_cpu
    want = torch.trunc(CAST_IN[IN_RANGE].double())
    for k in (0, 1, 7):     # i32, i64, i16
        for t in (out[k], ref[k]):
            assert t[IN_RANGE].tolist() == want.tolist(), k
    assert out[5][:8].tolist() == [0, 0, 2, -2, 0, 0, 1, 127]
    assert out[6][:3].tolist() == [0, 0, 2]


def _range_min_conversion(v, bits, keep, signed=True):
    """SEM-CAST-3 by hand: truncate, the range minimum outside the signed ``bits`` range (NaN, ±inf
    included), then the low ``keep`` bits."""
    lo = -(1 << (bits - 1))
    t = lo if math.isnan(v) or math.isinf(v) else math.trunc(v)
    t = t if lo <= t < -lo else lo
    t &= (1 << keep) - 1
    return t - (1 << keep) if signed and t >> (keep - 1) else t


@pytest.mark.semantics("SEM-CAST-3")
def test_cast_out_of_range_is_the_range_minimum(casts_cpu):
    # the same values on every platform: arm64 torch saturates (3e9 to int32 is 2^31 - 1, NaN is 0)
    # and used to give the compiled side (float32 input) and the reference (float64 input) different
    # values; x86 torch gives these
    out, ref = casts_cpu
    for k, dt, bits, keep, signed in ((0, torch.int32, 32, 32, True), (1, torch.int64, 64, 64, True),
                                      (5, torch.int8, 32, 8, True), (6, torch.uint8, 64, 8, False),
                                      (7, torch.int16, 32, 16, True)):
        assert torch.equal(out[k], ref[k]), dt
        want = [_range_min_conversion(v, bits, keep, signed) for v in CAST_IN.tolist()]
        assert out[k].tolist() == want, dt
    # uint8 converts through int64 (as PyTorch routes it), int8 through int32
    big = torch.tensor([2.0 ** 32 + 1, -(2.0 ** 32) - 2, 1e20], dtype=torch.float64)
    assert ops_ref.float_to_int(big, torch.uint8).tolist() == [1, 254, 0]
    assert ops_ref.float_to_int(big, torch.int8).tolist() == [0, 0, 0]
    assert ops_ref.float_to_int(big.float(), torch.uint8).tolist() == [0, 0, 0]   # 2^32 + 1 rounds to 2^32
    assert out[0][[12, 14, 15, 17]].tolist() == [-2 ** 31] * 4
    assert out[1][[14, 15, 16, 17]].tolist() == [-2 ** 63] * 4
    sh.golden("elementwise/cast_int", *(out[k] for k in (0, 1, 5, 6, 7)))


@pytest.mark.semantics("SEM-CAST-4")
def test_cast_to_bool(casts_cpu):
    out, ref = casts_cpu
    want = (CAST_IN != 0)
    assert torch.equal(out[2], want) and torch.equal(ref[2], want)
    assert out[2][[0, 1, 17]].tolist() == [False, False, True]


@pytest.mark.semantics("SEM-CAST-5")
def test_cast_to_16bit_rounds_to_nearest_even(casts_cpu):
    out, ref = casts_cpu
    for k, dt in ((3, torch.float16), (4, torch.bfloat16)):
        want = CAST_IN.to(dt).float()
        assert out[k].dtype == torch.float32               # the float32 executor holds the 16 bit value
        assert same_bits_or_both_nan(out[k], want), dt
        assert same_bits_or_both_nan(ref[k].float(), want), dt
    h = out[3]
    assert h[19].item() == 65504.0 and h[20].item() == INF        # 65520 is the float16 overflow tie
    assert h[22].item() == 2.0 ** -24 and h[23].item() == 0.0      # below half the smallest subnormal: 0
    assert out[4][28].item() == 3.3895313892515355e38             # below the bfloat16 overflow midpoint
    sh.golden("elementwise/cast_16", out[3], out[4])


def _cast_f32(x):
    return ops.cast(x, "f32")


@pytest.mark.semantics("SEM-CAST-6")
def test_cast_to_float32_reference_is_exact():
    x = torch.tensor([0.1, 1 + 2 ** -40], dtype=torch.float64)
    assert torch.equal(sh.run(_cast_f32, x), x)
    n, b = torch.tensor([0, 1, -3, 2 ** 24 + 1, 2 ** 40, -7], dtype=torch.int64), torch.tensor([True, False] * 3)
    out = sh.run(f_icasts, n, b, executor="cpu")
    ref = sh.run(f_icasts, n, b)
    assert out[0][3].item() == 2.0 ** 24 and ref[0][3].item() == 2.0 ** 24 + 1      # float32 rounds on the CPU
    assert out[1].tolist() == [1.0, 0.0] * 3 and out[2].tolist() == [1, 0] * 3
    assert out[3].tolist() == [False, True, True, True, True, True]
    assert math.isnan(out[4][0].item()) and out[4][1:].tolist() == [1.0] * 5
    sh.golden("elementwise/cast_from_int", *out)


def _expm1(x):
    return ops.expm1(x)


@pytest.mark.semantics("SEM-EXPM1-1")
def test_expm1_is_a_series_composition():
    prog = sh.native(_expm1, torch.ones(3)).program
    ops_used = {n.op for n in prog.nodes}
    assert "expm1" not in ops_used and {"clamp", "exp", "where"} <= ops_used
    with pytest.raises(FrontendError) as e:
        sh.run(_expm1, torch.ones(3, dtype=torch.int64))
    assert e.value.code == "type_error"
    x = torch.tensor([1e-8, -1e-8, 0.3, -0.5, 0.5, 2.0, -3.0], dtype=torch.float64)
    assert torch.allclose(sh.run(_expm1, x), torch.expm1(x), rtol=1e-15, atol=0)


@pytest.mark.semantics("SEM-EXPM1-2")
def test_expm1_special_values(unary_cpu):
    _, out, ref = unary_cpu
    k = UNARY_NAMES.index("expm1")
    w = {"+0": 0, "-0": 1, "+inf": 2, "-inf": 3, "min_sub": 5}
    for t in (out[k], ref[k].float()):
        assert bits(t[[w["+0"], w["-0"], w["min_sub"]]]) == [0, 0x80000000, 1]
        assert t[w["+inf"]].item() == INF and t[w["-inf"]].item() == -1.0
    x = torch.tensor([1e-8, -3e-6, 0.25])
    y = sh.run(_expm1, x, executor="cpu")
    assert torch.allclose(y.double(), torch.expm1(x.double()), rtol=2 ** -22, atol=0)


def _frozen(x):
    return ops.frozen(x)


@pytest.mark.semantics("SEM-FROZEN-1")
def test_frozen_identity_and_zero_gradient():
    i = torch.tensor([3, -1], dtype=torch.int64)
    assert sh.run(_frozen, i).tolist() == [3, -1]
    x = sh.tensor_from_bits([0x7FC00123, 0x80000000, 0x00000001])
    assert bits(sh.run(_frozen, x).float()) == bits(x)

    @truestar.native
    def loss(w: Tensor[3, "f64"]) -> Tensor["f64"]:
        return ops.sum(ops.frozen(w) * w + ops.frozen(w * 3.0))

    w = torch.tensor([1.0, -2.0, 0.5], dtype=torch.float64)
    v, g = truestar.grad(loss, wrt="w")(w)
    assert v.item() == pytest.approx(5.25 - 1.5) and torch.equal(g, w)
