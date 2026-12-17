"""Projection checks of GEMMs (kernel/projcheck.py, docs/VERIFY_COST.md, Projection checks).

The exact modular check of integer valued GEMMs against Python integers, its stated miss probability
measured with a small prime, seeded faults (one element, a row, a column, a sign flip, an off by one)
caught or deferred and never accepted, the float projection's screens on clean and corrupted GEMMs,
the first call prefilter wired into a compiled CPU kernel (off by default, shadow records, accept only
for exact integer GEMMs, every accept also passing the full float64 check), and the sampled later
call check (off by default; an inconsistent projection hands the call to the full check).
"""

import math
import os
import tempfile

import numpy as np
import pytest
import torch

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_kcache_"))

from truestar import kernel as K  # noqa: E402
from truestar.kernel import compiler, projcheck as P, verify  # noqa: E402


def _ints(rng, shape, lo=-127, hi=128):
    return rng.integers(lo, hi, size=shape).astype(np.float64)


# ----------------------------------------------------------------------------- exact arithmetic


@pytest.mark.parametrize("p", [P.P61, P.P31, 127])
def test_matvec_mod_equals_python_integers(p):
    rng = np.random.default_rng(3)
    for lo, hi in ((-127, 128), (-(2 ** 62), 2 ** 62), (0, 2 ** 40)):
        M = rng.integers(lo, hi, size=(5, 257), dtype=np.int64)
        x = rng.integers(0, p, size=(257, 3), dtype=np.uint64)
        got = P.matvec_mod(M, x, p)
        want = np.array([[sum(int(M[i, k]) * int(x[k, j]) for k in range(257)) % p for j in range(3)]
                         for i in range(5)], dtype=object)
        assert (got.astype(object) == want).all()


def test_modular_check_accepts_exact_products_with_stated_miss_bound():
    rng = np.random.default_rng(0)
    for (m, k, n) in ((1, 1, 1), (7, 300, 5), (64, 4096, 33)):
        A, B = _ints(rng, (m, k)), _ints(rng, (k, n))
        r = P.modular_check(A, B, A @ B, rng)
        assert r.equal and r.primes == (P.P61,) and r.rounds == (2,)
        assert r.miss_log2 <= -121.9
    # batched
    A, B = _ints(rng, (3, 8, 50)), _ints(rng, (3, 50, 9))
    assert P.modular_check(A, B, A @ B, rng).equal
    # integers whose error could reach 2**61: the second prime is added (2**-124 with 4 vectors)
    A = rng.integers(-2 ** 30, 2 ** 30, size=(4, 64)).astype(np.int64)
    B = rng.integers(-2 ** 30, 2 ** 30, size=(64, 4)).astype(np.int64)
    C = np.array([[sum(int(A[i, t]) * int(B[t, j]) for t in range(64)) for j in range(4)] for i in range(4)],
                 dtype=object)
    assert all(abs(int(v)) < 2 ** 63 for v in C.ravel())
    r = P.modular_check(A, B, C.astype(np.int64), rng)
    assert r.equal and r.primes == (P.P61, P.P31) and r.rounds == (2, 4) and r.miss_log2 <= -121.9
    assert P.rounds_for(P.P61) == 2 and P.rounds_for(P.P31) == 4


def _faults(C, rng):
    """Seeded faults on an integer product: one element off by one, a sign flip, a row, a column, a
    swap of two elements, a single element off by 2**61 - 1 (zero modulo the first prime)."""
    m, n = C.shape
    i, j = int(rng.integers(m)), int(rng.integers(n))
    out = {}
    f = C.copy(); f[i, j] += 1; out["off_by_one"] = f
    f = C.copy(); f[i, j] = -f[i, j] if f[i, j] != 0 else 1; out["sign_flip"] = f
    f = C.copy(); f[i, :] += rng.integers(1, 5, size=n); out["row"] = f
    f = C.copy(); f[:, j] *= 2; f[:, j] += (f[:, j] == C[:, j]); out["column"] = f
    if n > 1:
        f = C.copy(); f[i, 0], f[i, 1] = C[i, 1], C[i, 0]
        if not np.array_equal(f, C):
            out["swap"] = f
    return out


def test_modular_check_catches_every_seeded_fault():
    rng = np.random.default_rng(11)
    caught = 0
    for trial in range(40):
        m, k, n = (int(v) for v in rng.integers(1, 40, size=3))
        A, B = _ints(rng, (m, k)), _ints(rng, (k, n))
        C = (A @ B).astype(np.int64)
        for name, f in _faults(C, rng).items():
            r = P.modular_check(A, B, f, rng)
            assert not r.equal, (trial, name)
            caught += 1
    assert caught >= 160
    # a fault of exactly p in one element: zero modulo 2**61 - 1, so the second prime decides
    A = np.ones((2, 2), dtype=np.int64)
    B = np.ones((2, 2), dtype=np.int64)
    C = (A @ B)
    f = C.copy(); f[0, 0] += P.P61
    r = P.modular_check(A, B, f, rng)
    assert not r.equal and r.primes == (P.P61, P.P31)


def test_miss_probability_measured_with_a_small_prime():
    """The stated bound p**-t, measured with p = 2**5 - 1: an off by one element is missed exactly when
    its random coefficient is 0 (probability 1/31 per vector)."""
    rng = np.random.default_rng(5)
    A, B = _ints(rng, (6, 20), -3, 4), _ints(rng, (20, 7), -3, 4)
    C = (A @ B).astype(np.int64)
    f = C.copy(); f[2, 3] += 1
    trials = 6200
    for t, p_miss in ((1, 1 / 31), (2, 1 / 961)):
        miss = sum(P.modular_check(A, B, f, np.random.default_rng(s), primes=(31,), rounds=(t,)).equal
                   for s in range(trials))
        mean, sd = trials * p_miss, math.sqrt(trials * p_miss * (1 - p_miss))
        assert abs(miss - mean) <= 4.5 * sd + 1, (t, miss, mean)


def test_grid_exponent():
    assert P.grid_exponent(np.array([3.0, -5.0, 0.0])) == 0
    assert P.grid_exponent(np.array([0.75, 2.0])) == -2
    assert P.grid_exponent(np.array([2.0 ** 40, 2.0 ** 50])) == 40
    assert P.grid_exponent(np.array([0.1])) <= -55
    assert P.grid_exponent(np.array([0.0])) is None
    assert P.grid_exponent(np.array([1.0, np.nan])) is None


# ----------------------------------------------------------------------------- float projection


def _f32_gemm(A, B):
    return (torch.from_numpy(A).float() @ torch.from_numpy(B).float()).double().numpy()


def test_float_projection_consistent_on_clean_gemms():
    """A correct float32 GEMM never fails the worst case screen, and the statistical one (which only
    sends a later call to the full check) passes clean data."""
    rng = np.random.default_rng(2)
    for (m, k, n) in ((64, 4096, 147), (128, 768, 768), (1, 1, 1), (33, 1000, 3)):
        A = rng.standard_normal((m, k)).astype(np.float32).astype(np.float64)
        B = rng.standard_normal((k, n)).astype(np.float32).astype(np.float64)
        C = _f32_gemm(A, B)
        fr = P.float_projection(A[None], B[None], C[None], "float32", 8, rng)
        assert fr.consistent and fr.worst_ratio < 0.05 and fr.stat_ratio < 0.5, (m, k, n, fr)


def test_float_projection_screens_seeded_faults():
    """Faults a few times the bar: the statistical screen flags them (the later call goes to the full
    check); the worst case screen flags gross ones. Neither ever refuses: that is the full check's."""
    rng = np.random.default_rng(4)
    m, k, n = 64, 2048, 96
    A = rng.standard_normal((m, k)).astype(np.float32).astype(np.float64)
    B = rng.standard_normal((k, n)).astype(np.float32).astype(np.float64)
    C = _f32_gemm(A, B)
    ref = A @ B
    sq = (A * A) @ (B * B)
    bar = verify.sum_bound(ref, sq, k)               # the per element bar the full check uses
    flagged = {}
    for name in ("element", "row", "column", "sign", "exponent"):
        f = C.copy()
        i, j = int(rng.integers(m)), int(rng.integers(n))
        if name == "element":
            f[i, j] += 50 * bar[i, j]
        elif name == "row":
            f[i, :] += 20 * bar[i, :] * rng.choice((-1, 1), size=n)
        elif name == "column":
            f[:, j] += 20 * bar[:, j]
        elif name == "sign":
            j = int(np.argmax(np.abs(C[i])))
            f[i, j] = -f[i, j]
        else:
            j = int(np.argmax(np.abs(C[i])))
            f[i, j] *= 2.0 ** 20
        fr = P.float_projection(A[None], B[None], f[None], "float32", 8, rng)
        flagged[name] = fr
        assert not fr.consistent, name
    assert flagged["exponent"].worst_ratio > 1.0 and flagged["sign"].worst_ratio > 1.0


def test_no_float_accept_exists_null_space():
    """The reason the float path defers: an error row in the null space of the projections has every
    projection exactly 0 and an element far over any bar."""
    rng = np.random.default_rng(8)
    N, k = 96, 8
    R = P.block_signs(N, k, rng)
    e = np.zeros(N)
    blk = np.nonzero(R[:, 0])[0][:2]                # two columns of one projection, opposite contributions
    e[blk[0]], e[blk[1]] = 1e30 * R[blk[0], 0], -1e30 * R[blk[1], 0]
    assert np.all(e @ R == 0.0) and np.max(np.abs(e)) == 1e30


# ----------------------------------------------------------------------------- compiled kernels


def _gemm_kernel(tag, M=48, Kd=64, N=40, dtype="float32", transposed=False):
    x = K.buffer("x", (M, Kd), dtype)
    w = K.buffer("w", (N, Kd) if transposed else (Kd, N), dtype)
    i, j, r = K.axis("i", M), K.axis("j", N), K.axis("r", Kd)
    body = x[i, r] * (w[j, r] if transposed else w[r, j])
    return K.kernel(f"projgemm_{tag}", [K.output("y", (i, j), K.reduce_sum(r, body))])


@pytest.fixture
def fresh(monkeypatch):
    monkeypatch.setattr(compiler, "_verified", set())
    for v in ("TRUESTAR_VERIFY_PROJECT", "TRUESTAR_VERIFY_SAMPLE", "TRUESTAR_VERIFY"):
        monkeypatch.delenv(v, raising=False)
    P.reset_total()
    return monkeypatch


def test_gemm_form_recognizes_plain_contractions_only():
    assert P.gemm_form(_gemm_kernel("f1")) is not None
    f = P.gemm_form(_gemm_kernel("f2", transposed=True))
    assert f is not None and f.a == "x" and f.b == "w"
    x, w = K.buffer("x", (8, 16)), K.buffer("w", (16, 4))
    i, j, r = K.axis("i", 8), K.axis("j", 4), K.axis("r", 16)
    epi = K.kernel("epi", [K.output("y", (i, j), K.reduce_sum(r, x[i, r] * w[r, j]) + 1.0)])
    assert P.gemm_form(epi) is None
    rs = K.kernel("rs", [K.output("y", (i,), K.reduce_sum(r, x[i, r]))])
    assert P.gemm_form(rs) is None


def test_prefilter_off_by_default_and_shadow_records(fresh):
    ck = K.compile(_gemm_kernel("shadow"), "cpu")
    rng = np.random.default_rng(0)
    x = torch.from_numpy(_ints(rng, (48, 64))).float()
    w = torch.from_numpy(_ints(rng, (64, 40))).float()
    calls = []
    real = P.prefilter
    fresh.setattr(P, "prefilter", lambda *a, **k: calls.append(1) or real(*a, **k))
    ck(x, w)
    assert calls == [] and ck.projcheck.runs == 0          # default: no prefilter at all
    fresh.setattr(compiler, "_verified", set())
    ck2 = K.compile(_gemm_kernel("shadow2"), "cpu")
    fresh.setenv("TRUESTAR_VERIFY_PROJECT", "shadow")
    full = []
    real_full = ck2._check_full
    fresh.setattr(ck2, "_check_full", lambda *a, **k: full.append(1) or real_full(*a, **k))
    ck2(x, w)
    assert ck2.projcheck.runs == 1 and ck2.projcheck.accepts == 1 and full == [1]   # shadow: full check ran
    assert P.total()["accepts"] == 1


def _check_passes(ck, ins, outs):
    ck._check_full(ins, outs)     # raises KernelMismatchError when the full float64 check refuses


def test_accept_only_exact_integer_gemms_and_full_check_agrees(fresh):
    """Under accept, an integer valued GEMM is accepted by the modular check without the kernel's own
    float64 reference; the full check, run here as well, passes every one of them. Random float data,
    data whose sum is not exact in float32, and TF32 defer."""
    fresh.setenv("TRUESTAR_VERIFY_PROJECT", "accept")
    rng = np.random.default_rng(1)
    cases = [("int8", _ints(rng, (48, 64)), _ints(rng, (64, 40)), True),
             ("scaled", _ints(rng, (48, 64)) / 8, _ints(rng, (64, 40)) * 4, True),
             ("zeros", np.zeros((48, 64)), _ints(rng, (64, 40)), True),
             ("float", rng.standard_normal((48, 64)), rng.standard_normal((64, 40)), False),
             ("too_wide", _ints(rng, (48, 64), -4000, 4000), _ints(rng, (64, 40), -4000, 4000), False)]
    for tag, a, b, want in cases:
        fresh.setattr(compiler, "_verified", set())   # the same binary is checked once per process
        ck = K.compile(_gemm_kernel(f"acc_{tag}"), "cpu")
        x, w = torch.from_numpy(a).float(), torch.from_numpy(b).float()
        full = []
        real_full = ck._check_full
        fresh.setattr(ck, "_check_full", lambda *a_, _r=real_full, **k: full.append(1) or _r(*a_, **k))
        y = ck(x, w)
        assert ck.projcheck.accepts == int(want), tag
        assert full == ([] if want else [1]), tag
        _check_passes(ck, {"x": x, "w": w}, {"y": y})
        if not want:
            assert ck.projcheck.defers, tag
    assert P.total()["accepts"] == 3


def test_accept_never_on_a_seeded_fault(fresh):
    """A corrupted integer GEMM output is never accepted: the prefilter defers (off the grid, or the
    modular check proves C != A B) and the verdict is the full float64 check's, the same as with the
    prefilter off. The large faults are refused."""
    rng = np.random.default_rng(6)
    a, b = _ints(rng, (48, 64)), _ints(rng, (64, 40))
    x, w = torch.from_numpy(a).float(), torch.from_numpy(b).float()
    faults = {"off_by_one": (0, 0, 1.0), "half": (3, 5, 0.5), "sign": (7, 9, None), "big": (1, 2, 4096.0),
              "row": (4, None, 300.0)}
    verdicts = {}
    for mode in ("accept", "off"):
        fresh.setenv("TRUESTAR_VERIFY_PROJECT", mode)
        for tag, (i, j, d) in faults.items():
            fresh.setattr(compiler, "_verified", set())
            ck = K.compile(_gemm_kernel(f"fault_{tag}"), "cpu")
            real_run = ck._run_cpu

            def bad(got, L, *rest, _i=i, _j=j, _d=d, _r=real_run):
                outs = _r(got, L, *rest)
                y = outs["y"]
                if _j is None:
                    y[_i, :] += _d
                elif _d is None:
                    y[_i, _j] = -y[_i, _j] if y[_i, _j] != 0 else 1.0
                else:
                    y[_i, _j] += _d
                return outs
            fresh.setattr(ck, "_run_cpu", bad)
            try:
                ck(x, w)
                verdicts[mode, tag] = "pass"
            except verify.KernelMismatchError:
                verdicts[mode, tag] = "refused"
            if mode == "accept":
                assert ck.projcheck.accepts == 0 and sum(ck.projcheck.defers.values()) == 1, tag
    for tag in faults:
        assert verdicts["accept", tag] == verdicts["off", tag], tag
    assert verdicts["accept", "big"] == verdicts["accept", "row"] == verdicts["accept", "sign"] == "refused"


def test_later_call_sampling_off_by_default_and_escalates(fresh):
    rng = np.random.default_rng(9)
    a = rng.standard_normal((48, 64)).astype(np.float32)
    b = rng.standard_normal((64, 40)).astype(np.float32)
    x, w = torch.from_numpy(a), torch.from_numpy(b)
    ck = K.compile(_gemm_kernel("later"), "cpu")
    ck(x, w)                                     # first call: the full check
    for _ in range(5):
        ck(x, w)
    assert ck.projcheck.samples == 0             # default: later calls are not checked
    fresh.setenv("TRUESTAR_VERIFY_SAMPLE", "1")
    for _ in range(3):
        ck(x, w)
    assert ck.projcheck.samples == 3 and ck.projcheck.consistent == 3 and ck.projcheck.escalations == 0
    # a fault on a later call: the projection sends it to the full check, which refuses it
    real_run = ck._run_cpu

    def bad(got, L, *rest):
        outs = real_run(got, L, *rest)
        outs["y"][5, 7] += 1.0
        return outs
    fresh.setattr(ck, "_run_cpu", bad)
    with pytest.raises(verify.KernelMismatchError):
        ck(x, w)
    assert ck.projcheck.escalations == 1
    # rate 0.25 with a seed: a reproducible share of calls
    fresh.setattr(ck, "_run_cpu", real_run)
    fresh.setenv("TRUESTAR_VERIFY_SAMPLE", "0.25")
    picks = []
    for seed in (1, 1):
        ck.__dict__.pop("_sample_rng", None)
        fresh.setenv("TRUESTAR_VERIFY_SAMPLE_SEED", str(seed))
        before = ck.projcheck.samples
        for _ in range(40):
            ck(x, w)
        picks.append(ck.projcheck.samples - before)
    assert picks[0] == picks[1] and 2 <= picks[0] <= 20


def test_switch_values_are_checked(fresh):
    fresh.setenv("TRUESTAR_VERIFY_PROJECT", "sometimes")
    with pytest.raises(ValueError):
        P.first_call_mode()
    fresh.setenv("TRUESTAR_VERIFY_SAMPLE", "2")
    with pytest.raises(ValueError):
        P.sample_rate()


# ----------------------------------------------------------------------------- GPU (OWED_GPU.md)


def _has_triton():
    try:
        import triton  # noqa: F401
        return torch.cuda.is_available()
    except Exception:
        return False


needs_gpu = pytest.mark.skipif(not _has_triton(), reason="needs CUDA and Triton")


@needs_gpu
def test_gpu_prefilter_and_sampling_on_triton_launch_paths(fresh):
    """The Triton kernel: shadow and accept on the first call, then sampled later calls through
    __call__, run_args (the bound launch takes __call__ while sampling is on) and call_into."""
    rng = np.random.default_rng(3)
    a, b = _ints(rng, (64, 128)), _ints(rng, (128, 96))
    x, w = torch.from_numpy(a).float().cuda(), torch.from_numpy(b).float().cuda()
    fresh.setenv("TRUESTAR_VERIFY_PROJECT", "accept")
    ck = K.compile(_gemm_kernel("gpu_paths", 64, 128, 96), "cuda")
    y = ck(x, w)
    assert ck.projcheck.accepts == 1 and torch.equal(y.cpu().double(), torch.from_numpy(a @ b))
    fresh.setenv("TRUESTAR_VERIFY_SAMPLE", "1")
    ck(x, w)
    ck.run_args([x, w], None, compiler._call_env())
    out = torch.empty(64, 96, device="cuda")
    ck.call_into(out, x, w)
    assert ck.projcheck.samples == 3 and ck.projcheck.escalations == 0
    fresh.delenv("TRUESTAR_VERIFY_SAMPLE")
    ck.run_args([x, w], None, compiler._call_env())
    assert ck.projcheck.samples == 3


@needs_gpu
def test_gpu_graphed_refuses_sampling(fresh):
    from truestar import ir as tir
    from truestar.compiler import compile_program, runtime as R
    import torch.nn as nn

    class Lin(nn.Module):
        def __init__(self):
            super().__init__()
            self.l = nn.Linear(16, 8)

        def forward(self, x):
            return self.l(x)
    prog = tir.import_module(Lin().eval(), (torch.randn(4, 16),))
    cp = compile_program(prog, "cuda", "float32")
    g = cp.graphed()
    x = torch.randn(4, 16, device="cuda")
    g([x])
    fresh.setenv("TRUESTAR_VERIFY_SAMPLE", "0.5")
    from truestar.runtime.graphs import HostSyncError
    with pytest.raises(HostSyncError, match="TRUESTAR_VERIFY_SAMPLE"):
        g([x])


def test_sliced_digit_sum_check_on_the_host():
    """The int_mm engine's digit sums (kernel/f64emu.py) checked exactly: a correct sum passes, one
    entry off by one raises TS1085 after the int64 CPU product confirms it."""
    from truestar.kernel import f64emu
    g = torch.Generator().manual_seed(0)
    da = [torch.randint(-127, 128, (24, 300), generator=g, dtype=torch.int8) for _ in range(3)]
    db = [torch.randint(-127, 128, (300, 17), generator=g, dtype=torch.int8) for _ in range(3)]
    S = sum(a.to(torch.int64) @ b.to(torch.int64) for a, b in zip(da, db))
    r = f64emu.check_digit_sum(da, db, S)
    assert r.equal and r.miss_log2 <= -121.9
    S[5, 6] += 1
    with pytest.raises(f64emu.SlicedF64Mismatch, match="TS1085"):
        f64emu.check_digit_sum(da, db, S)


@needs_gpu
def test_gpu_sliced_int_mm_digit_sums_checked(fresh):
    from truestar.kernel import f64emu
    fresh.setenv("TRUESTAR_VERIFY_PROJECT", "shadow")
    a = torch.randn(96, 512, dtype=torch.float64, device="cuda")
    b = torch.randn(512, 80, dtype=torch.float64, device="cuda")
    C, info = f64emu.sliced_matmul(a, b, engine="int_mm", check_cpu=True)
    assert info.modular_checked == info.slices and info.modular_miss_log2 <= -121.9
    assert torch.allclose(C, a @ b, rtol=1e-12, atol=1e-12)


def test_program_reports_its_projection_checks(fresh):
    """A compiled program sums its GEMM kernels' prefilter and sample counters (CompiledProgram.
    projection_checks): zero with the switches off, the shadow decisions and costs with them on."""
    import torch.nn as nn
    from truestar import ir as tir
    from truestar.compiler import compile_program

    class Proj(nn.Module):
        def __init__(self):
            super().__init__()
            self.l = nn.Linear(64, 48, bias=False)

        def forward(self, x):
            return self.l(x)
    torch.manual_seed(0)
    m = Proj().eval()
    x = torch.randn(32, 64)
    prog = tir.import_module(m, (x,))
    cp = compile_program(prog, "cpu", "float32")
    cp([x])
    assert cp.projection_checks["runs"] == 0 and cp.projection_checks["samples"] == 0
    K.clear_memory_cache()           # as a new process: the first call is verified again
    fresh.setattr(compiler, "_verified", set())
    fresh.setenv("TRUESTAR_VERIFY_PROJECT", "shadow")
    fresh.setenv("TRUESTAR_RECHECK", "1")     # verified again, not answered by the check receipt
    cp2 = compile_program(prog, "cpu", "float32")
    cp2([x])
    rep = cp2.projection_checks
    assert rep["runs"] >= 1 and rep["defers"].get("float", 0) >= 1 and rep["accepts"] == 0
    assert rep["seconds"] > 0 and rep["full_check_seconds"] > 0
    fresh.setenv("TRUESTAR_VERIFY_SAMPLE", "1")
    cp2([x])
    assert cp2.projection_checks["samples"] >= 1 and cp2.projection_checks["escalations"] == 0


def test_a_linear_weight_in_column_panels_is_a_gemm_form():
    """The CPU float32 contract stores a linear's constant weight W [N, K] in column panels
    P [ceil(N / 32), K, 32] (compiler/lower._cpu_weight_panels): the kernel reads P[n // 32, k, n % 32].
    gemm_form names it a GEMM (it was None, so TRUESTAR_VERIFY_PROJECT never ran on those linears),
    matrices reads W back exactly (the zero columns past N dropped), a float projection of the true
    product is consistent and one with a corrupted element is not. An index that is not exactly the
    panel form stays None."""
    M, Kd, N = 32, 64, 48
    x = K.buffer("x", (M, Kd))
    pb = K.buffer("p", (2, Kd, 32))
    i, j, r = K.axis("i", M), K.axis("j", N), K.axis("r", Kd)

    def kern(tag, hi, lo):
        return K.kernel(f"projpnl_{tag}", [K.output("y", (i, j), K.reduce_sum(r, x[i, r] * pb[hi, r, lo]))])
    pnl = (K.strided([K.Term(j, 1, 1, 32)]), K.strided([K.Term(j, 1, 1, 1, 32)]))
    for f in (P.gemm_form(kern("ab", *pnl)),
              P.gemm_form(K.kernel("projpnl_ba", [K.output("y", (i, j), K.reduce_sum(
                  r, pb[pnl[0], r, pnl[1]] * x[i, r]))]))):
        assert f is not None and f.a == "x" and f.b == "p" and f.b_panel == 32 and f.b_axes == (j, r)
    assert P.gemm_form(kern("ij", pnl[0], K.strided([K.Term(i, 1, 1, 1, 32)]))) is None
    assert P.gemm_form(kern("m16", pnl[0], K.strided([K.Term(j, 1, 1, 1, 16)]))) is None
    f = P.gemm_form(kern("ab2", *pnl))
    g = torch.Generator().manual_seed(3)
    xv = torch.randn(M, Kd, generator=g)
    W = torch.randn(N, Kd, generator=g)
    Pv = torch.zeros(64, Kd)
    Pv[:N] = W
    Pv = Pv.reshape(2, 32, Kd).permute(0, 2, 1).contiguous()
    y = (xv.double() @ W.double().T).float()
    A, B, C = P.matrices(f, {"x": xv, "p": Pv}, {"y": y})
    assert np.array_equal(B[0], W.double().numpy().T) and np.array_equal(A[0], xv.double().numpy())
    assert P.float_projection(A, B, C, "float32", 8, np.random.default_rng(0)).consistent
    bad = C.copy()
    bad[0, 3, 40] += 1.0
    assert not P.float_projection(A, B, bad, "float32", 8, np.random.default_rng(0)).consistent
