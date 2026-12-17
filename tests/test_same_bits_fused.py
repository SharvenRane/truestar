"""Same bits mode (deterministic=True, math="round_once", order_free=True; docs/ROUND_ONCE.md, "Fused
kernels in same bits mode"): a fused kernel computes one IEEE float32 operation at a time on every
backend, so its bits are the bits of the same operations run as separate kernels (each store rounds
to float32), on the CPU (numba) as on the GPU (Triton), and every NaN it stores is the canonical
quiet NaN.

Found by the referee (2026-12-09, local notes FINDING 2 and FINDING 4): sigmoid(x) - x / 3 in one
float32 kernel and a float32 layer norm gave 1 ulp other bits on the CPU than on an L4 and an A10G on
8 to 28 percent of the elements (the numba kernel kept x / 3, the mean and every value read from a
helper in float64 until the store), and silu's NaN bits differed (float32 GPU 0x7FFFFFFF, bfloat16 CPU
0xFFFF)."""

import os
import tempfile

import pytest
import torch

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_kcache_"))

from truestar import kernel as K  # noqa: E402
from truestar.fingerprint.models import portable_normal  # noqa: E402
from truestar.kernel import compiler, cpu_backend, ir  # noqa: E402
from truestar.kernel import triton_backend as tb  # noqa: E402
from truestar.kernel.graph import Graph  # noqa: E402
from truestar.kernel.ir import sym  # noqa: E402

pytest.importorskip("numba")

SAME = dict(deterministic=True, math="round_once", order_free=True)
GPU = torch.cuda.is_available()
CANON = {"float32": (torch.int32, 0x7FC00000), "float16": (torch.int16, 0x7E00), "bfloat16": (torch.int16, 0x7FC0)}
NAN_PAYLOADS = (0x7FC00000, 0xFFC00000, 0x7FA00001, 0xFF800123, 0x7FFFFFFF)


def _kernel(fn, shapes, dtype="float32"):
    """One fused kernel of fn over inputs named and shaped by ``shapes`` (name -> shape)."""
    g = Graph()
    ins = [g.input(n, s, dtype) for n, s in shapes.items()]
    parts = g.fuse({"out": fn(g, *ins)})
    assert len(parts) == 1, parts
    return parts[0][1]


def _run(k, device, **x):
    fn = K.compile(k, "cpu" if device == "cpu" else "cuda", tune=False, **SAME)
    reads = {b.name for b in k.inputs}     # a case may not read every input it was given
    y = fn(**{n: t.to(device) for n, t in x.items() if n in reads})
    return (y["out"] if isinstance(y, dict) else y).cpu()


def _bits(t):
    return t.contiguous().view(-1).view(torch.int32 if t.dtype == torch.float32 else torch.int16)


def _row(w):
    return (sym("M"), w)


def _col():
    return (sym("M"), 1)


def _x(w, rows=37, seed=1):
    return portable_normal(seed, 0, (rows, w)) * 3.0


def _special(x):
    """x with infinities, signed zeros, subnormals, huge values and NaNs of several payloads and
    both signs (each NaN in the last row, so the other rows stay finite for a row statistic)."""
    x = x.clone()
    flat = x.view(-1)
    for k, v in enumerate([float("inf"), -float("inf"), 0.0, -0.0, 1e-40, -1e-40, 3e38, -3e38, 88.0, -104.0]):
        flat[3 + 5 * k] = v
    xi = x.view(torch.int32).view(-1)
    for k, nb in enumerate(NAN_PAYLOADS):
        xi[xi.numel() - 1 - k] = nb - (1 << 32) if nb >= (1 << 31) else nb
    return x


# ------------------------------------------------------------------------- fused equals unfused (CPU)

def _sig_minus_div_fused(device, x):
    w = x.shape[1]
    return _run(_kernel(lambda g, a: g.sigmoid(a) - a / 3.0, {"x": _row(w)}), device, x=x)


def _sig_minus_div_unfused(device, x):
    w = x.shape[1]
    s = _run(_kernel(lambda g, a: g.sigmoid(a), {"x": _row(w)}), device, x=x)
    q = _run(_kernel(lambda g, a: a / 3.0, {"x": _row(w)}), device, x=x)
    return _run(_kernel(lambda g, a, b: a - b, {"a": _row(w), "b": _row(w)}), device, a=s, b=q)


def _ln_fused(device, x, w=None, b=None):
    n = x.shape[1]
    shapes = {"x": _row(n)}
    args = {"x": x}
    if w is not None:
        shapes["w"], args["w"] = (n,), w
    if b is not None:
        shapes["b"], args["b"] = (n,), b

    def fn(g, xx, *wb):
        ww = wb[0] if w is not None else None
        bb = wb[-1] if b is not None else None
        return g.layer_norm(xx, ww, bb, 1e-5)
    return _run(_kernel(fn, shapes), device, **args)


def _ln_unfused(device, x, w=None, b=None):
    """The layer norm's operations as separate kernels, each stored as float32: the mean (an order
    free sum over the row, divided by its length), d = x - mean, the variance of d the same way,
    r = rsqrt(variance + eps), d * r, then times w, plus b."""
    n = x.shape[1]
    m = _run(_kernel(lambda g, a: g.mean(a, 1, True), {"x": _row(n)}), device, x=x)
    d = _run(_kernel(lambda g, a, mm: a - mm, {"x": _row(n), "m": _col()}), device, x=x, m=m)
    v = _run(_kernel(lambda g, a: g.mean(a * a, 1, True), {"d": _row(n)}), device, d=d)
    r = _run(_kernel(lambda g, a: g.rsqrt(a + 1e-5), {"v": _col()}), device, v=v)
    y = _run(_kernel(lambda g, a, rr: a * rr, {"d": _row(n), "r": _col()}), device, d=d, r=r)
    if w is not None:
        y = _run(_kernel(lambda g, a, ww: a * ww, {"t": _row(n), "w": (n,)}), device, t=y, w=w)
    if b is not None:
        y = _run(_kernel(lambda g, a, bb: a + bb, {"t": _row(n), "b": (n,)}), device, t=y, b=b)
    return y


@pytest.mark.parametrize("width", [64, 1000])
def test_cpu_fused_sigmoid_minus_quotient_is_its_float32_operations(width):
    """sigmoid(x) - x / 3 in one CPU kernel has the bits of its three operations stored one by one
    (before: x / 3 stayed float64 until the store, 1 ulp off on 353 of 2368 elements at width 64)."""
    x = _special(_x(width))
    f, u = _sig_minus_div_fused("cpu", x), _sig_minus_div_unfused("cpu", x)
    assert torch.equal(_bits(f), _bits(u)), int((_bits(f) != _bits(u)).sum())


@pytest.mark.parametrize("width", [64, 1000, 4096])
@pytest.mark.parametrize("affine", [False, True])
def test_cpu_fused_layer_norm_is_its_float32_operations(width, affine):
    """A float32 layer norm in one CPU kernel has the bits of its operations as separate kernels
    (before: the mean and the variance stayed float64, 1 ulp off on 493 of 2368 elements)."""
    x = _x(width, seed=width)
    w = portable_normal(3, 0, (width,)) if affine else None
    b = portable_normal(4, 0, (width,)) if affine else None
    f, u = _ln_fused("cpu", x, w, b), _ln_unfused("cpu", x, w, b)
    assert torch.equal(_bits(f), _bits(u)), int((_bits(f) != _bits(u)).sum())


def test_cpu_constants_are_float32_in_same_bits_mode():
    """x * 0.1 + 0.3: each constant is the float32 the GPU kernel reads (0.1 is not a float32)."""
    x = _x(64)
    f = _run(_kernel(lambda g, a: a * 0.1 + 0.3, {"x": _row(64)}), "cpu", x=x)
    e = x * torch.tensor(0.1, dtype=torch.float32) + torch.tensor(0.3, dtype=torch.float32)
    assert torch.equal(_bits(f), _bits(e))


# --------------------------------------------------------------------------------- canonical NaN

@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
def test_cpu_nan_results_are_the_canonical_nan(dtype):
    """silu and an add of NaN inputs with payloads and either sign: every NaN the CPU kernel stores
    is the canonical quiet NaN (before: the bfloat16 store wrote 0xFFFF, and an add kept the input's
    payload)."""
    td = getattr(torch, dtype)
    it, canon = CANON[dtype]
    h = torch.tensor([[float("inf"), -float("inf"), float("nan"), 0.0, 1.0, -1.0, 1e30, -1e30]])
    x = _special(_x(64)).to(td)
    for fn, arg, shape in ((lambda g, a: a * g.sigmoid(a), h.to(td), _row(8)),
                           (lambda g, a: a + 1.0, x, _row(64)),
                           (lambda g, a: (a - 2.0) * 0.5, x, _row(64))):
        y = _run(_kernel(fn, {"x": shape}, dtype), "cpu", x=arg)
        nan = torch.isnan(y.float()).view(-1)
        assert int(nan.sum()) >= 2
        assert set(int(v) & (0xFFFFFFFF if dtype == "float32" else 0xFFFF) for v in y.view(it).view(-1)[nan]) == {canon}


# ---------------------------------------------------------------------- the default path is unchanged

def test_default_and_round_once_alone_keep_their_programs():
    """Only the same bits mode (round_once with deterministic) changes the CPU program and key; the
    default mode, round_once alone and deterministic alone generate what they did."""
    assert cpu_backend.same_bits_mode(dict(SAME)) and cpu_backend.same_bits_mode({"math": "round_once", "deterministic": True})
    for opts in ({}, {"math": "round_once"}, {"deterministic": True}):
        assert not cpu_backend.same_bits_mode(opts)
    k = _kernel(lambda g, a: g.sigmoid(a) - a / 3.0, {"x": _row(64)})
    ck, _, _ = ir.canonicalize(k)
    same = cpu_backend.generate(ck, {"math": "round_once", "deterministic": True})
    assert "np.float32(3.0)" in same and "np.float32(_bdiv(" in same
    for opts in ({}, {"math": "round_once"}, {"deterministic": True}):
        src = cpu_backend.generate(ck, opts)
        assert "np.float32(3.0)" not in src and "np.float32(_bdiv(" not in src and "(3.0)" in src
        assert "cpu_same_bits" not in compiler._key_text(ck, "numba", opts)
        assert tb.store_cast(opts, "v", "float32") == "(v).to(tl.float32)"
    assert "cpu_same_bits=v" in compiler._key_text(ck, "numba", {"math": "round_once", "deterministic": True})
    assert tb.store_cast({"math": "round_once", "deterministic": True}, "v", "float32") == "_ts_to_f32c(v)"
    assert tb.store_cast({"math": "round_once", "deterministic": True}, "v", "float16") == "_ts_to_f16(v)"


# ------------------------------------------------------------------------------- GPU against CPU

C3 = 3.0
GPU_CASES = {
    "sig_minus_div": lambda g, x, y: g.sigmoid(x) - x / C3,
    "tanh_of": lambda g, x, y: g.tanh(g.sigmoid(y) - x / C3),
    "layer_norm": lambda g, x, y: g.layer_norm(x, None, None, 1e-5),
    "silu": lambda g, x, y: x * g.sigmoid(x),
    "softmax_scaled": lambda g, x, y: g.softmax(x * 0.125, -1),
    "rms": lambda g, x, y: x * g.rsqrt(g.mean(x * x, 1, True) + 1e-6),
    "exp_log": lambda g, x, y: g.log(g.exp(x / 7.0) + y),
    "poly": lambda g, x, y: (x * 0.1 + 0.3) * x + 1.7,
    "max_min": lambda g, x, y: g.maximum(g.minimum(x * 1.5, y), y / -3.0),
    "div_t": lambda g, x, y: (x + 0.7) / (y * 1.3),
    "sum_sq": lambda g, x, y: g.sum((x - 0.1) * x, 1),
}


@pytest.mark.skipif(not GPU, reason="needs a GPU")
@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("width", [64, 1000])
@pytest.mark.parametrize("case", sorted(GPU_CASES))
def test_gpu_fused_kernels_give_the_cpu_bits(case, width, dtype):
    """Every fused case on inputs with infinities, signed zeros, subnormals and NaNs of several
    payloads: the same bits on the GPU as on the CPU, NaNs included (one canonical NaN)."""
    td = getattr(torch, dtype)
    x = _special(_x(width)).to(td)
    y = (portable_normal(2, 0, (37, width)).abs() + 0.5).to(td)
    k = _kernel(GPU_CASES[case], {"x": _row(width), "y": _row(width)}, dtype)
    c, g = _run(k, "cpu", x=x, y=y), _run(k, "cuda", x=x, y=y)
    assert torch.equal(_bits(c), _bits(g)), (case, int((_bits(c) != _bits(g)).sum()))
    nan = torch.isnan(c.float()).view(-1)
    it, canon = CANON[dtype]
    assert set(int(v) & (0xFFFFFFFF if dtype == "float32" else 0xFFFF) for v in _bits(g)[nan]) <= {canon}


@pytest.mark.skipif(not GPU, reason="needs a GPU")
def test_gpu_fused_equals_unfused():
    """On the GPU too, sigmoid(x) - x / 3 and a layer norm fused have the bits of their operations as
    separate kernels."""
    x = _special(_x(1000))
    assert torch.equal(_bits(_sig_minus_div_fused("cuda", x)), _bits(_sig_minus_div_unfused("cuda", x)))
    x = _x(1000, seed=5)
    assert torch.equal(_bits(_ln_fused("cuda", x)), _bits(_ln_unfused("cuda", x)))
