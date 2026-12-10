"""The rounding bound of a float32 sum (kernel/verify.py sum_bound_chunks) on the GPU: the products the compiler
launches (Triton, and the library slot when it takes the signature) stay inside it at every K and input
dtype (float32 operands; 16 bit operands keep the fixed tolerance), and a plant of 1.5x the bound is refused. A correct output over the bound is the finding,
not a reason to raise the bound: the test prints the case in its message."""

import os
import tempfile

import numpy as np
import pytest
import torch

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_kcache_"))

from truestar import kernel as K  # noqa: E402
from truestar.kernel import compiler as kcompiler  # noqa: E402
from truestar.kernel import ir as kir  # noqa: E402
from truestar.kernel import reference, verify  # noqa: E402


def _has_triton():
    try:
        import triton  # noqa: F401
        return torch.cuda.is_available()
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _has_triton(), reason="needs CUDA and Triton")
ROWS = []
KS = [16, 64, 256, 1024, 4096, 16384]
IN_DTYPES = ["float32", "bfloat16", "float16"]
TDT = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}


class _Check:
    check = kcompiler.CompiledKernel.check
    _check_on = kcompiler.CompiledKernel._check_on
    tolerances = kcompiler.CompiledKernel.tolerances

    def __init__(self, k):
        self.kernel, self.backend, self.opts = k, "triton", {}


def _product(kk, dt, m=96, n=80):
    x, dy = K.Buffer("x", (kk, m), dt), K.Buffer("dy", (kk, n), dt)
    i, j, r = K.axis("i", m), K.axis("j", n), K.axis("r", kk)
    return K.kernel("wgrad", [K.output("g", (i, j), kir.Reduce("sum", r, x[r, i] * dy[r, j]), "float32")])


def _ratio(k, ins, got, kk, split=1):
    """max over elements of |got - float64 sum| / sum_bound, and the largest absolute error."""
    np_in = {n: v.double().cpu().numpy() for n, v in ins.items()}
    ref = reference.run_reference(k, np_in)["g"]
    err = np.abs(got.double().cpu().numpy() - ref)
    return float((err / _bound(k, np_in, kk, split)).max()), float(err.max())


def _bound(k, np_in, kk, split):
    """The bound the check applies: verify.sum_bound_chunks on the chunk sums of the launch's order."""
    ch = reference.run_reference(verify.chunked_sumsq_kernel(k, {"g": (kk, split)}), np_in)
    return verify.sum_bound_chunks(ch["g"], ch["g__sq"], split, verify.chunk_size(kk, split))


def _ins(kk, dt, sign):
    g = torch.Generator().manual_seed(kk)
    draw = torch.rand if sign == "one_sign" else torch.randn
    return {"x": draw(kk, 96, generator=g).to("cuda", TDT[dt]), "dy": draw(kk, 80, generator=g).to("cuda", TDT[dt])}


@pytest.mark.parametrize("sign", ["mixed", "one_sign"])
@pytest.mark.parametrize("kk", KS)
def test_float32_products_stay_inside_the_sum_bound_and_a_plant_over_it_is_refused(kk, sign):
    """float32 operands (FMA, round to nearest): the compiled product passes its first call check, stays inside
    the sum bound with zero mean and with one sign terms, and a plant of 1.5x the bound at one element is refused
    while 0.5x of it on top of the correct value passes (the bound, not the fixed tolerance, decides)."""
    k = _product(kk, "float32")
    ins = _ins(kk, "float32", sign)
    assert [o.name for o in verify.sum_bound_outputs(k)] == ["g"]
    kcompiler.clear_memory_cache()                     # every case gets its own first call check
    fn = K.compile(k, "cuda")
    got = fn(**ins)                                    # the first call runs the check, the new bound included
    cfgs = [c for _, c, _ in fn.launch_configs() if c]
    split = int(cfgs[0].get("SPLIT_K", 1)) if cfgs else 1
    ratio, worst = _ratio(k, ins, got, kk, split)
    ROWS.append((kk, "float32 " + sign, worst, ratio, split))
    assert ratio <= 1.0, f"a correct product is over its sum bound: K={kk} {sign} ratio {ratio:.3g} worst error {worst:.3g}"
    np_in = {n: v.double().cpu().numpy() for n, v in ins.items()}
    ref = reference.run_reference(k, np_in)["g"]
    b23 = float(_bound(k, np_in, kk, split)[2, 3])
    chk = _Check(k)
    chk._chk_cfg = {"SPLIT_K": split}
    exact = torch.tensor(ref, dtype=torch.float64)
    bad = exact.clone()
    bad[2, 3] += 1.5 * b23
    with pytest.raises(verify.KernelMismatchError, match="rounding bound of its"):
        chk.check(ins, {"g": _f32_exactish(bad)})
    near = exact.clone()
    near[2, 3] += 0.5 * b23
    chk.check(ins, {"g": _f32_exactish(near)})


def _f32_exactish(t64):
    """A float32 CUDA tensor of a float64 value (one rounding, far below any bound here)."""
    return t64.to(torch.float32).to("cuda")


@pytest.mark.parametrize("dt", ["bfloat16", "float16"])
@pytest.mark.parametrize("sign", ["mixed", "one_sign"])
@pytest.mark.parametrize("kk", KS)
def test_16bit_products_keep_the_fixed_tolerance(kk, sign, dt):
    """bfloat16 and float16 operands run on tensor cores that add the products into float32 by truncation, so a one
    sign sum drifts linearly in K, outside the sum bound's model (four correct one sign products were
    refused). They are not judged by the sum bound: the compiled product's first call passes for both signs."""
    k = _product(kk, dt)
    ins = _ins(kk, dt, sign)
    kcompiler.clear_memory_cache()                     # every case gets its own first call check
    fn = K.compile(k, "cuda")
    got = fn(**ins)                                    # refused before the fix for one sign at K >= 1024
    assert verify.sum_bound_outputs(k) == []
    cfgs = [c for _, c, _ in fn.launch_configs() if c]
    split = int(cfgs[0].get("SPLIT_K", 1)) if cfgs else 1
    ref = reference.run_reference(k, {n: v.double().cpu().numpy() for n, v in ins.items()})["g"]
    worst = float(np.abs(got.double().cpu().numpy() - ref).max())
    ROWS.append((kk, dt + " " + sign, worst, float("nan"), split))


def _fixed_bar(k, ref, tol):
    """Per element absolute error the fixed tolerance allows: tol * max(|ref|, its floor) (bias.normalized_errors)."""
    a = np.abs(ref)
    lo = max(min(verify._floor_of(k, "o") * float(np.sqrt(np.mean(ref * ref))), float(a.max())), 1e-6)
    return tol * np.maximum(a, lo)


def _cell(kk, m=48, n=40):
    """An LSTM projection fused with its cell (the m196 lstm_proj red): a sum of computed terms."""
    a, c, w = K.Buffer("a", (m, kk)), K.Buffer("c", (m, kk)), K.Buffer("w", (n, kk))
    i, j, r = K.axis("i", m), K.axis("j", n), K.axis("r", kk)
    body = kir.sigmoid(a[i, r]) * kir.tanh(c[i, r]) * w[j, r]
    return K.kernel("proj", [K.output("o", (i, j), kir.Reduce("sum", r, body), "float32")])


@pytest.mark.parametrize("kk", [12, 64, 256, 1024, 4096])
def test_a_sum_of_computed_terms_on_cuda_passes_its_derived_bound_and_a_plant_over_it_is_refused(kk):
    """The compiled kernel's first call passes; its error stays inside the derived bound (the additions' rounding plus
    each term's own error), which is tighter than the fixed bar at every element; 1.5x and 10x of the derived bound
    at one element are refused and 0.5x of it passes."""
    k = _cell(kk)
    g = torch.Generator().manual_seed(kk)
    ins = {"a": (2 * torch.randn(48, kk, generator=g)).cuda(), "c": (2 * torch.randn(48, kk, generator=g)).cuda(),
           "w": (torch.randn(40, kk, generator=g) / kk ** 0.5).cuda()}
    assert [o.name for o in verify.computed_sum_outputs(k)] == ["o"] and verify.sum_bound_outputs(k) == []
    kcompiler.clear_memory_cache()
    fn = K.compile(k, "cuda")
    got = fn(**ins)
    cfgs = [c for _, c, _ in fn.launch_configs() if c]
    split = int(cfgs[0].get("SPLIT_K", 1)) if cfgs else 1
    np_in = {n: v.double().cpu().numpy() for n, v in ins.items()}
    ref = reference.run_reference(k, np_in)["o"]
    lens = {"o": (kk, split)}
    ch = reference.run_reference(verify.chunked_sumsq_kernel(k, lens), np_in)
    bound = verify.derived_sum_bound("o", ref, ch, lens, computed=True)
    err = np.abs(got.double().cpu().numpy() - ref)
    chk = _Check(k)
    chk._chk_cfg = {"SPLIT_K": split}
    tighter = float((bound / _fixed_bar(k, ref, chk.tolerances({})["o"])).max())
    ROWS.append((kk, "float32 computed", float(err.max()), float((err / bound).max()), split))
    print(f"COMPUTED K={kk} SPLIT_K={split} error/derived {float((err / bound).max()):.3f} "
          f"derived/fixed max {tighter:.3f}")
    assert float((err / bound).max()) <= 1.0
    assert tighter < 1.0
    exact = torch.tensor(ref, dtype=torch.float64)
    for factor in (1.5, 10.0):
        bad = exact.clone()
        bad[2, 3] += factor * float(bound[2, 3])
        with pytest.raises(verify.KernelMismatchError, match="computed terms' own error"):
            chk.check(ins, {"o": _f32_exactish(bad)})
    near = exact.clone()
    near[2, 3] += 0.5 * float(bound[2, 3])
    chk.check(ins, {"o": _f32_exactish(near)})


TERM_BODIES = {
    "lstm_cell": lambda x, y, z: kir.sigmoid(x) * kir.tanh(y) * z,
    "cell_state": lambda x, y, z: kir.sigmoid(x) * z + kir.sigmoid(y) * kir.tanh(z),
    "exp_div": lambda x, y, z: kir.exp(x) / (y * y + 1.0),
    "log_sqrt": lambda x, y, z: kir.log(x * x + 0.5) * kir.sqrt(y * y + z * z),
    "masked_max": lambda x, y, z: K.where(z > 0.0, kir.maximum(x * y, 0.25 * z), -kir.erf(y)),
}


@pytest.mark.parametrize("name", sorted(TERM_BODIES))
def test_the_term_error_bound_covers_the_gpu_math(name):
    """Each term as the Triton kernel computes it (tl.sigmoid, tl.exp, tl.log, libdevice.tanh, FMA contraction) is
    within verify.term_error_expr's bound, over inputs from 1e-3 to 80 in size, and passes its own first call check
    (before the exp error model had the x log2 e rounding, that check refused tl.exp near x = 60, 61 u off)."""
    n = 1 << 16
    x, y, z = (K.Buffer(nm, (n,)) for nm in ("x", "y", "z"))
    i = K.axis("i", n)
    body = TERM_BODIES[name](x[i], y[i], z[i])
    k = K.kernel("terms", [K.output("o", (i,), body)])
    tk = K.kernel("bound", [K.output("t", (i,), verify.term_error_expr(body))])
    g = torch.Generator().manual_seed(11)
    scale = torch.logspace(-3, 1.78, n, dtype=torch.float64).float()
    ins = {nm: (torch.randn(n, generator=g) * scale[torch.randperm(n, generator=g)]).clamp(-80, 80)   # exp stays finite
           for nm in ("x", "y", "z")}
    kcompiler.clear_memory_cache()
    got = K.compile(k, "cuda")(**{b.name: ins[b.name].cuda() for b in k.inputs}).double().cpu().numpy()
    np_in = {nm: t.double().numpy() for nm, t in ins.items()}
    ref = reference.run_reference(k, np_in)["o"]
    t = reference.run_reference(tk, np_in)["t"]
    fin = np.isfinite(ref) & np.isfinite(got)
    ratio = np.abs(got - ref)[fin] / t[fin]
    print(f"TERMBOUND {name}: worst error / term bound {float(ratio.max()):.3f}")
    assert float(ratio.max()) <= 1.0


def test_a_triton_exp_over_minus_80_to_88_passes_its_first_call_check_and_10x_is_refused():
    """tl.exp is ex2(x log2 e): at |x| near 60 to 88 it is up to about |x| u off float64. The elementwise derived
    check now models that term (reference.ErrorModelEvaluator), so the correct kernel over [-80, 88] passes its first
    call (it was refused before). 10x the modelled error at x = 80, (4 + |x|) u relative, planted at that element, is
    still refused (the same grid as tests/test_kernel_derived_screen.py, so the same bound: 1.3x over it)."""
    import math
    n = 4096
    x = K.Buffer("x", (n,))
    i = K.axis("i", n)
    k = K.kernel("expk", [K.output("o", (i,), kir.exp(x[i]))])
    xs = torch.linspace(-80.0, 88.0, n)
    kcompiler.clear_memory_cache()
    got = K.compile(k, "cuda")(x=xs.cuda())                     # the first call runs the check
    ref = torch.exp(xs.double())
    rel = ((got.double().cpu() - ref) / ref).abs()
    print(f"EXP worst relative error {float(rel.max()) / 2.0 ** -24:.1f} u at x = {float(xs[int(rel.argmax())]):.1f}")
    at = int((xs - 80.0).abs().argmin())
    xv = float(xs[at])
    bad = got.double().cpu().clone()
    bad[at] = math.exp(xv) * (1 + 10 * (4 + abs(xv)) * 2.0 ** -24)
    with pytest.raises(verify.KernelMismatchError, match=r"outside the bound derived|worst case error of its float32 arithmetic"):
        _Check(k).check({"x": xs.cuda()}, {"o": bad.float().cuda()})

def test_the_lstm_projection_is_judged_by_the_derived_bound_of_its_computed_terms(monkeypatch):
    """The m196 red: the static LSTM with proj_size fuses its cell into the no bias projection on CUDA. Its first
    call checks now hold that sum to the derived bound of its computed terms, and it passes."""
    import torch.nn as nn
    from truestar.compiler.dynamic import compile_dynamic
    judged = []
    real = verify._outside_sum_bound

    def record(own, outs, refs, seen, sq, lengths, computed=False):
        bad = real(own, outs, refs, seen, sq, lengths, computed)
        if computed:
            judged.append(([o.name for o in own], [b.detail for b in bad]))
        return bad
    monkeypatch.setattr(verify, "_outside_sum_bound", record)
    kcompiler.clear_memory_cache()
    torch.manual_seed(0)
    m = nn.LSTM(8, 10, proj_size=4, bias=False, batch_first=True)

    class Seq(nn.Module):
        def __init__(self):
            super().__init__()
            self.m = m

        def forward(self, x):
            out, h = self.m(x)
            return out, h[0]
    g = torch.Generator().manual_seed(0)
    dp = compile_dynamic(Seq().eval(), (torch.randn(3, 5, 8, generator=g),), axes=[{1: "T"}], dims={"T": (2, 64)},
                         device="cuda")
    rows = dp.prove([(torch.randn(3, t, 8, generator=g),) for t in (2, 7, 33)])
    assert [r["differing"] for r in rows] == [0] * 3
    print(f"LSTMPROJ computed term sums judged: {len(judged)}")
    assert judged, "no sum of computed terms was judged by the derived bound"
    assert all(not bad for _, bad in judged), judged


R16_BAND = (44.3614, 44.60)          # x log2 e in [64.0, 64.35]: the product of x and log2 e rounds near its worst


@pytest.mark.parametrize("op", ["exp", "sigmoid_neg"])
def test_the_term_bound_covers_triton_exp_and_sigmoid_near_x_log2e_64(op, monkeypatch):
    """a review finding (the review's probe, a development branch 5267c6d7): exp over the band and sigmoid over its negative,
    65536 points, every element within verify.term_error_expr's bound. Before: 834 and 853 elements over it (worst
    1.047, 1.048: log2 e rounded to float32 and tl.sigmoid's approximate division were not in the model). The
    kernel's own first call check is off: this test judges every element itself."""
    monkeypatch.setenv("TRUESTAR_VERIFY", "0")
    n = 1 << 16
    xb = K.Buffer("x", (n,))
    i = K.axis("i", n)
    body = kir.exp(xb[i]) if op == "exp" else kir.sigmoid(xb[i])
    k = K.kernel("terms", [K.output("o", (i,), body)])
    tk = K.kernel("bound", [K.output("t", (i,), verify.term_error_expr(body))])
    x = torch.linspace(*R16_BAND, n, dtype=torch.float64).float() * (1.0 if op == "exp" else -1.0)
    kcompiler.clear_memory_cache()
    got = K.compile(k, "cuda")(x=x.cuda()).double().cpu().numpy()
    ref = reference.run_reference(k, {"x": x.double().numpy()})["o"]
    t = reference.run_reference(tk, {"x": x.double().numpy()})["t"]
    ratio = np.abs(got - ref) / t
    print(f"R16M1 {op}: worst error / term bound {float(ratio.max()):.3f}, {int((ratio > 1).sum())} of {n} over")
    assert int((ratio > 1).sum()) == 0


@pytest.mark.parametrize("band", ["exp_44", "exp_m44", "sigmoid_m44", "exp_m80_m20"])
def test_a_correct_exp_near_x_44_passes_its_first_call_without_a_lean(band):
    """a review finding (the review's probe, a development branch 91e9a3d0): before, TS960 refused exp over [44.36, 44.6] (mean
    relative error -5.45e-07, the 0.22 |x| u of log2 e rounded to float32). The two part constant (CODEGEN 22) removes
    the lean: the first call passes and the mean relative error is under 0.05 |x| u. The other bands are guards."""
    lo, hi = R16_BAND
    f, a, b = {"exp_44": (kir.exp, lo, hi), "exp_m44": (kir.exp, -hi, -lo), "sigmoid_m44": (kir.sigmoid, -hi, -lo),
               "exp_m80_m20": (kir.exp, -80.0, -20.0)}[band]
    n = 1 << 16
    xb = K.Buffer("x", (n,))
    i = K.axis("i", n)
    k = K.kernel("terms", [K.output("o", (i,), f(xb[i]))])
    g = torch.Generator().manual_seed(3)
    x = (a + (b - a) * torch.rand(n, generator=g, dtype=torch.float64)).float()
    kcompiler.clear_memory_cache()
    got = K.compile(k, "cuda")(x=x.cuda()).double().cpu()     # the first call runs the size and lean checks
    if band.startswith("exp"):
        ref = torch.exp(x.double())
        lean = float(((got - ref) / ref).mean()) / (2.0 ** -24 * float(x.abs().mean()))
        print(f"R16M2 {band}: mean relative error {lean:.3f} |x| u")
        if band == "exp_44":
            assert abs(lean) < 0.05


def test_zz_table_of_the_measured_errors():
    """Last: the worst error of each correct product and its fraction of the sum bound (run with -s)."""
    for kk, dt, worst, ratio, split in sorted(ROWS):
        print(f"SUMBOUND K={kk:6d} {dt:18s} SPLIT_K={split:3d} worst error {worst:.3g}  error/bound {ratio:.3f}")
