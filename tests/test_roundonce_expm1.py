"""Round once expm1 (docs/ROUND_ONCE.md, "expm1"): the form that lets same_bits training programs compile.

AdamW's bias correction 1 - b^t is -expm1(t ln b) (train/optim.py). Before expm1 had a round once
form, every kernel holding it was refused with TS1092 under math="round_once", so a same_bits
(cross vendor) trainer with Adam or AdamW could not compile on any GPU and
scripts/attest_cross_machine.py could not record a cross vendor training run (DONE_V04GPU item 10).

The exhaustive float32 test (every 2^32 input on a GPU, the float64 value's distance to the nearest
float32 rounding midpoint, mpmath for every input closer than 16x the measured error) runs only with
TRUESTAR_RO_EXHAUSTIVE=1 or when named.
"""
import math
import os
import sys

import pytest

torch = pytest.importorskip("torch")
mpmath = pytest.importorskip("mpmath")

sys.path.insert(0, os.path.dirname(__file__))
import roundonce_ref as ref  # noqa: E402

from truestar import kernel as K  # noqa: E402
from truestar.kernel import ir, roundonce as R  # noqa: E402

CUDA = torch.cuda.is_available()
needs_cuda = pytest.mark.skipif(not CUDA, reason="needs CUDA")
EXHAUSTIVE = os.environ.get("TRUESTAR_RO_EXHAUSTIVE", "") not in ("", "0")

# inputs around the series cut (1/2), the exp cut where e^x - 1 rounds to -1, float32 overflow,
# the AdamW corrections (t ln b for b = 0.9, 0.999 and small t) and tiny values
HARD = [0.0, -0.0, 1e-45, -1e-45, 1e-38, 1e-8, -1e-8, 2.0 ** -24, 0.5, -0.5, 0.49999997, -0.49999997,
        0.34657359, 1.0, -1.0, 10.0, -17.32868, -38.0, -40.0, -103.0, 88.72283, 88.72284, 89.0,
        -0.10536052, -0.0010005003, -0.0020010006, -0.010050336, -1.0005003e-6]


def _bits(t):
    t = torch.where(t == 0, torch.zeros_like(t), t)     # a kernel may store -0 as +0
    return t.view(torch.int32).tolist()


def _same(a, b):
    if math.isnan(a) and math.isnan(b):
        return True
    return a == b and math.copysign(1, a) == math.copysign(1, b)


def _hard_inputs():
    xs = []
    for v in HARD:
        b = torch.tensor([v], dtype=torch.float32).view(torch.int32)
        xs += [b + d for d in (-2, -1, 0, 1, 2)]
    x = torch.cat(xs).view(torch.float32)
    return torch.cat([x, -x, torch.tensor([math.inf, -math.inf, math.nan])])


def _kernel():
    N = K.sym("N")
    i = K.axis("i", N)
    xb = K.buffer("x", (N,), "float32")
    return K.kernel("ro_expm1", [K.output("y", (i,), ir.Unary("expm1", xb[i]), "float32")])


def test_expm1_is_a_round_once_function():
    assert "expm1" in R.FUNCTIONS and R.FUNCTIONS[:4] == ("exp", "log", "tanh", "erf")   # fast_key hashes [:4]
    src = R.triton_source(["expm1"])
    assert "def _ro_expm1(x):" in src and "_pair" not in src      # the float64 sequence, no fast pair
    assert "def _ro_expm1(x):" in R.numba_source(["expm1"])
    # sources of the other functions do not change when expm1 exists
    assert R.triton_source(["exp", "tanh"]) == R.triton_source(["tanh", "exp"])
    assert "expm1" not in R.triton_source(["exp", "log", "tanh", "erf", "rsqrt", "sigmoid"])


def test_float32_hard_cases_against_mpmath():
    x = _hard_inputs()
    y = R.expm1(x)
    for xv, yv in zip(x.tolist(), y.tolist()):
        assert _same(yv, ref.reference("expm1", xv, "float32")), (xv, yv)
    assert R.expm1(torch.tensor([-math.inf, math.inf])).tolist() == [-1.0, math.inf]
    assert math.copysign(1.0, R.expm1(torch.tensor([-0.0])).item()) == -1.0


def test_cpu_kernel_compiles_round_once_and_gives_the_evaluator_bits(monkeypatch):
    """Fails before the round once form (TS1092 at K.compile); the numba kernel's bits equal the
    torch evaluator's on random float32 bit patterns and the hard cases."""
    pytest.importorskip("numba")
    monkeypatch.setenv("TRUESTAR_VERIFY", "0")
    fn = K.compile(_kernel(), "cpu", math="round_once", tune=False)
    g = torch.Generator().manual_seed(41)
    x = torch.randint(-(1 << 31), 1 << 31, (1 << 14,), generator=g, dtype=torch.int64).to(torch.int32).view(torch.float32)
    x = torch.cat([x, _hard_inputs()])
    assert _bits(fn(x=x)) == _bits(R.expm1(x))


def test_adam_bias_correction_kernel_compiles_round_once_on_cpu(monkeypatch):
    """The exact shape train/optim.py emits: neg(expm1(t * ln b)) of a 0 dim step count."""
    pytest.importorskip("numba")
    monkeypatch.setenv("TRUESTAR_VERIFY", "0")
    N = K.sym("N")
    i = K.axis("i", N)
    tb = K.buffer("t", (N,), "float32")
    # ln b as the float32 constant optim.py emits (e.const(..., float32)): t * c is then one float32 product
    c = torch.tensor(math.log(0.999), dtype=torch.float32)
    k = K.kernel("bias_correction", [K.output("y", (i,), -ir.Unary("expm1", tb[i] * c.item()), "float32")])
    fn = K.compile(k, "cpu", math="round_once", tune=False)
    t = torch.tensor([1.0, 2.0, 10.0, 1000.0, 1e6], dtype=torch.float32)
    want = -R.expm1(t * c)
    assert _bits(fn(t=t)) == _bits(want)
    for tv, wv in zip(t.tolist(), want.tolist()):
        exact = -math.expm1(tv * math.log(0.999))
        assert abs(wv - exact) <= 1e-6 * exact, tv    # no cancellation: 1 - 0.999^t keeps its digits


@needs_cuda
def test_cuda_kernel_bits_equal_the_cpu_evaluator(monkeypatch):
    monkeypatch.setenv("TRUESTAR_VERIFY", "0")
    fn = K.compile(_kernel(), "cuda", math="round_once", tune=False)
    g = torch.Generator().manual_seed(43)
    x = torch.randint(-(1 << 31), 1 << 31, (1 << 20,), generator=g, dtype=torch.int64).to(torch.int32).view(torch.float32)
    x = torch.cat([x, _hard_inputs()])
    got = fn(x=x.cuda()).cpu()
    assert _bits(got) == _bits(R.expm1(x))
    assert _bits(R.expm1(x.cuda()).cpu()) == _bits(R.expm1(x))


@needs_cuda
def test_same_bits_adamw_trainer_compiles_and_steps_on_cuda():
    """Fails before the round once form: the same_bits AdamW step stopped at TS1092 (expm1 in the
    kernel %adam_step_size), so no cross vendor training run could be recorded (DONE_V04GPU item 10)."""
    from torch.export import Dim

    from truestar import ir as tir
    from truestar import train as T
    from truestar.compiler.executor import CompiledExecutor
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(6, 16), torch.nn.Tanh(), torch.nn.Linear(16, 3))
    prog = tir.import_module(model, (torch.randn(2, 6),), dynamic_shapes=({0: Dim("B", min=1, max=64)},))
    ex = CompiledExecutor("cuda", "float32", deterministic=True, same_bits=True)
    tr = T.Trainer(T.build_train_step(prog, T.MSE(), T.AdamW(1e-2), model), lr=1e-2, executor=ex)
    g = torch.Generator().manual_seed(7)
    before = {k: v.detach().clone() for k, v in tr.params().items()}
    for _ in range(3):
        tr.train_step(torch.randn(8, 6, generator=g), torch.randn(8, 3, generator=g))
    after = tr.params()
    assert all(bool(torch.isfinite(v).all()) for v in after.values())
    assert any(not torch.equal(before[k].cpu(), after[k].detach().cpu()) for k in before)


@needs_cuda
@pytest.mark.skipif(not EXHAUSTIVE, reason="every float32 input; set TRUESTAR_RO_EXHAUSTIVE=1")
def test_all_float32_inputs_round_correctly():
    """Every float32 input whose float64 value lies within B of a float32 rounding midpoint is
    checked against mpmath; B = 16 x the measured relative error (docs/data/roundonce_results.json,
    float32_error_sample/expm1), at least 2^-50. Every other input rounds correctly because the
    float64 value is within the measured error of the true value."""
    import json
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    emax = json.load(open(os.path.join(root, "docs", "data", "roundonce_results.json"),
                          encoding="utf-8"))["float32_error_sample"]["expm1"]["max_rel_error"]
    B = max(16 * emax, 2.0 ** -50)
    flagged = []
    chunk = 1 << 24
    for start in range(0, 1 << 32, chunk):
        bits = torch.arange(start, start + chunk, dtype=torch.int64, device="cuda")
        x = (bits - (bits >= (1 << 31)).to(torch.int64) * (1 << 32)).to(torch.int32).view(torch.float32)
        y = R.value64("expm1", x)
        r = R.round_to(y, torch.float32)
        ok = torch.isfinite(y) & (y.abs() > 2.0 ** -1000) & ~torch.isnan(x)
        # the neighbours of the rounding; past the largest float32 the next value counts as 2^128
        rf = r.to(torch.float32)
        big = 2.0 ** 128
        lo = torch.nextafter(rf, torch.full_like(rf, -math.inf)).to(torch.float64)
        hi = torch.nextafter(rf, torch.full_like(rf, math.inf)).to(torch.float64)
        hi = torch.where(torch.isinf(hi) & (hi > 0), torch.full_like(hi, big), hi)
        lo = torch.where(torch.isinf(lo) & (lo < 0), torch.full_like(lo, -big), lo)
        rr = rf.to(torch.float64)
        inf = torch.isinf(rr)
        hi = torch.where(inf & (rr > 0), torch.full_like(hi, big), hi)
        lo = torch.where(inf & (rr < 0), torch.full_like(lo, -big), lo)
        rr = torch.where(inf, torch.sign(rr) * big, rr)
        d = torch.minimum((y - (rr + lo) * 0.5).abs(), (y - (rr + hi) * 0.5).abs()) / y.abs()
        f = ok & (d <= B)
        if bool(f.any()):
            flagged.append(x[f].cpu())
    fl = torch.cat(flagged) if flagged else torch.zeros(0)
    got = R.expm1(fl)
    bad = [(xv, yv) for xv, yv in zip(fl.tolist(), got.tolist()) if not _same(yv, ref.reference("expm1", xv, "float32"))]
    print(f"expm1 sweep: B {B:.3e}, flagged {len(fl)}, mismatches {len(bad)}: "
          + ", ".join(f"({float(a).hex()}, {ref.reference('expm1', a, 'float32').hex()})" for a, _ in bad[:20]))
    assert not bad
