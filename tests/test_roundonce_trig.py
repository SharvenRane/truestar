"""Round once cos and sin (ROADMAP 05-27a, docs/ROUND_ONCE.md "cos and sin"): correctly rounded on the
domain |x| <= 2^24, the canonical NaN beyond, the same bits from the torch, numba and Triton forms.

What made them necessary: the rotary tables of a RoPE decoder take cos and sin, so a same_bits
(cross vendor) program of one did not compile (TS1092). The exhaustive float32 certification over
the domain is scripts/roundonce_measure.py trig (docs/data/roundonce_results.json, trig_cpu_sweep);
the tests here check the float16 and bfloat16 inputs exhaustively and float32 samples directly.
"""
import math
import os
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
mpmath = pytest.importorskip("mpmath")

sys.path.insert(0, os.path.dirname(__file__))
import roundonce_ref as ref  # noqa: E402

from truestar import kernel as K  # noqa: E402
from truestar.kernel import ir, roundonce as R  # noqa: E402

CUDA = torch.cuda.is_available()


def same(a, b):
    a, b = float(a), float(b)
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return a == b and math.copysign(1.0, a) == math.copysign(1.0, b)


def all16(fmt):
    return torch.arange(65536, dtype=torch.int32).to(torch.int16).view(getattr(torch, fmt))


def test_reduction_constants():
    """P1 and P2 have at most 29 significant bits (k P1, k P2 exact for |k| < 2^24) and P1 + P2 + P3
    is pi/2 to better than 2^-110."""
    for p in (R.PIO2_1, R.PIO2_2):
        m, _ = math.frexp(p)
        assert m * 2 ** 29 == int(m * 2 ** 29)
    with mpmath.workprec(300):
        err = abs(mpmath.mpf(R.PIO2_1) + mpmath.mpf(R.PIO2_2) + mpmath.mpf(R.PIO2_3) - mpmath.pi / 2)
        assert err < mpmath.mpf(2) ** -110
        assert R.TWO_OVER_PI == float(2 / mpmath.pi)
    # the largest k the domain asks for stays below 2^24
    assert math.floor(R.TRIG_MAX * R.TWO_OVER_PI + 0.5) < 2 ** 24
    assert R.FUNCTIONS[-2:] == ("cos", "sin") and R.FUNCTIONS[:4] == ("exp", "log", "tanh", "erf")


@pytest.mark.parametrize("fmt", ["float16", "bfloat16"])
@pytest.mark.parametrize("name", ["cos", "sin"])
def test_16bit_exhaustive_against_mpmath(fmt, name):
    x = all16(fmt)
    y = R.apply(name, x)
    bad = []
    for xv, yv in zip(x.tolist(), y.tolist()):
        if not same(yv, ref.reference(name, xv, fmt)):
            bad.append((xv, yv))
    assert not bad, (name, fmt, len(bad), bad[:5])


def _f32(seed, n):
    g = np.random.default_rng(seed)
    e = g.uniform(-40, 24, n)
    return (g.choice([-1.0, 1.0], n) * np.exp2(e)).astype(np.float32)


def _rope_angles(n, seed=1):
    g = np.random.default_rng(seed)
    inv = (10000.0 ** (-np.arange(0, 128, 2) / 128.0)).astype(np.float32)
    pos = g.integers(0, 1 << 17, n).astype(np.float32)
    return pos * inv[g.integers(0, inv.size, n)]


@pytest.mark.parametrize("name", ["cos", "sin"])
@pytest.mark.parametrize("kind", ["random", "rope"])
def test_float32_against_mpmath(name, kind):
    x = _f32(9, 1500) if kind == "random" else _rope_angles(1500)
    y = R.apply(name, torch.from_numpy(x.copy()))
    for xv, yv in zip(x.tolist(), y.tolist()):
        assert same(yv, ref.reference(name, xv, "float32")), (name, xv, yv)


@pytest.mark.parametrize("name", ["cos", "sin"])
def test_float32_near_multiples_of_half_pi(name):
    """Inputs next to k pi/2 (where the reduced argument cancels most) and next to pi/4 (where the
    quadrant switches), each with its float32 neighbours."""
    centres = [k * math.pi / 4 for k in list(range(1, 40)) + [1001, 65536, 1 << 20, 1 << 23]]
    bits = []
    for c in centres:
        b = int(np.array([c], dtype=np.float32).view(np.int32)[0])
        bits += [b + d for d in range(-3, 4)]
    x = np.array(bits, dtype=np.int32).view(np.float32)
    x = np.concatenate([x, -x])
    x = x[np.abs(x.astype(np.float64)) <= R.TRIG_MAX]
    y = R.apply(name, torch.from_numpy(x.copy()))
    for xv, yv in zip(x.tolist(), y.tolist()):
        assert same(yv, ref.reference(name, xv, "float32")), (name, xv, yv)


def test_domain_edge_specials_and_signed_zero():
    top = np.float32(R.TRIG_MAX)
    above = np.nextafter(top, np.float32(np.inf))
    x = torch.tensor([0.0, -0.0, float(top), -float(top), float(above), -float(above), math.inf, -math.inf,
                      math.nan], dtype=torch.float32)
    for name in ("cos", "sin"):
        y = R.apply(name, x)
        assert not torch.isnan(y[:4]).any(), name
        assert torch.isnan(y[4:]).all(), name
        assert (y[4:].view(torch.int32) == 0x7FC00000).all(), name        # the canonical NaN
        assert same(y[2], ref.reference(name, float(top), "float32")), name
    assert R.cos(x)[:2].tolist() == [1.0, 1.0]
    s = R.sin(x)[:2].tolist()
    assert s == [0.0, 0.0] and [math.copysign(1.0, v) for v in s] == [1.0, -1.0]


def test_numba_kernel_gives_the_torch_bits():
    """K.compile(..., math="round_once") on the 'cpu' backend (the numba source) gives R.apply's bits,
    on random float32 inputs of the domain, +-inf and NaN. (An angle beyond 2^24 gives NaN by
    definition; the compiled kernel's float64 check then refuses it, KernelMismatchError, rather than
    return the NaN: tested below.)"""
    N = K.sym("N")
    i = K.axis("i", N)
    xb = K.buffer("x", (N,), "float32")
    k = K.kernel("ro_trig", [K.output(f"y_{f}", (i,), getattr(ir, f)(xb[i]), "float32") for f in ("cos", "sin")])
    fn = K.compile(k, "cpu", math="round_once", tune=False)
    x = torch.from_numpy(np.concatenate([_f32(4, 3000), _rope_angles(1000, 2),
                                         np.array([2.0 ** 24, -2.0 ** 24, np.inf, np.nan], np.float32)]))
    got = fn(x=x)
    for f in ("cos", "sin"):
        want = R.apply(f, x, torch.float32)
        gv = got[f"y_{f}"]
        gz = torch.where(gv == 0, torch.zeros_like(gv), gv).view(torch.int32)
        wz = torch.where(want == 0, torch.zeros_like(want), want).view(torch.int32)
        assert torch.equal(gz, wz), f


def test_sources_are_generated_for_every_dialect():
    for src in (R.numba_source(["cos", "sin"]), R.triton_source(["cos", "sin"]),
                R.triton_source(["cos", "sin"], hip=True)):
        assert "_ro_cos" in src and "_ro_sin" in src
    # the fast pairs' cache key hashes FUNCTIONS[:4] only: unchanged by cos and sin
    assert "cos" not in R.triton_source(list(R.FUNCTIONS[:4]))


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
@pytest.mark.parametrize("name", ["cos", "sin"])
def test_gpu_torch_and_triton_give_the_cpu_bits(name):
    """value64 on the GPU (torch) and the Triton kernel (math="round_once") give the CPU's bits. The
    torch leg includes an angle beyond 2^24 (NaN on both); the kernel leg stays in the domain, since the
    compiled kernel's float64 check refuses such an angle (KernelMismatchError, as on the CPU)."""
    x = torch.from_numpy(np.concatenate([_f32(6, 1 << 16), _rope_angles(1 << 16, 3),
                                         np.array([3e7, np.inf, np.nan, 0.0, -0.0], np.float32)]))
    cpu = R.apply(name, x)
    gpu = R.apply(name, x.cuda()).cpu()
    assert torch.equal(cpu.view(torch.int32), gpu.view(torch.int32))
    keep = ~(x.abs() > 2.0 ** 24) | torch.isinf(x)
    x, cpu = x[keep], cpu[keep]
    N = K.sym("N")
    i = K.axis("i", N)
    k = K.kernel(f"ro_{name}", [K.output("y", (i,), getattr(ir, name)(K.buffer("x", (N,), "float32")[i]), "float32")])
    y = K.compile(k, "cuda", math="round_once", tune=False)(x=x.cuda()).cpu()
    yz = torch.where(y == 0, torch.zeros_like(y), y).view(torch.int32)
    cz = torch.where(cpu == 0, torch.zeros_like(cpu), cpu).view(torch.int32)
    assert torch.equal(yz, cz)


def test_sin_exception_is_the_correctly_rounded_answer():
    """The sweep's one hard input pair of sin (|x| = 9830.3984375): the plain float64 sequence lies
    within its error of a float32 midpoint there and rounds to the other side; EXCEPTIONS holds the
    mpmath answer."""
    for xin, yout in R.EXCEPTIONS["sin"]:
        x = torch.tensor([xin], dtype=torch.float32)
        assert float(x) == xin
        assert ref.reference("sin", xin, "float32") == yout
        assert same(R.sin(x)[0], yout)
        plain = R.round_to(R.value64("sin", x, patched=False), torch.float32)
        assert not same(plain[0], yout)


def test_compiled_kernel_refuses_an_angle_beyond_the_domain():
    """Beyond |x| = 2^24 round once cos and sin are NaN by definition; a compiled kernel's float64
    check sees the NaN where float64 has a value and refuses the result instead of returning it."""
    from truestar.kernel.verify import KernelMismatchError
    N = K.sym("N")
    i = K.axis("i", N)
    xb = K.buffer("x", (N,), "float32")
    k = K.kernel("ro_cos_far", [K.output("y", (i,), ir.cos(xb[i]), "float32")])
    fn = K.compile(k, "cpu", math="round_once", tune=False)
    with pytest.raises(KernelMismatchError):
        fn(x=torch.tensor([0.5, 3e7], dtype=torch.float32))
