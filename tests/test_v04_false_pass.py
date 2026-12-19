"""0.4 false pass fixes from the ledger sweep (DONE_V04_DUETSWEEP.md section 3a). Each test is the
sweep's repro: it fails on the 0.4 base (c16aad5a) and passes with the fix."""

import math

import pytest
import torch
from torch import nn

from truestar.tolerance import clear_cache, close_report, derive


# H1 (DUET-487): the tolerance cache must see every change the reference can read.

def _x():
    return torch.randn(4, 8, generator=torch.Generator().manual_seed(0))


def test_h1_cache_sees_a_data_write_to_a_module_weight():
    clear_cache()
    torch.manual_seed(0)
    lin = nn.Linear(8, 8)
    x = _x()
    stale = lin(x).detach()
    assert close_report(lin, (x,), stale).ok
    lin.weight.data.add_(1.0)          # .data writes do not bump _version
    assert not close_report(lin, (x,), stale).ok


def test_h1_cache_sees_a_data_write_to_a_closure_tensor():
    clear_cache()
    x = _x()
    w = torch.randn(8, 8, generator=torch.Generator().manual_seed(1))

    def ref(t):
        return t @ w.to(t.dtype)
    stale = ref(x)
    assert close_report(ref, (x,), stale).ok
    w.data.mul_(2.0)
    assert not close_report(ref, (x,), stale).ok


def test_h1_cache_sees_a_data_write_to_an_input():
    clear_cache()
    x = _x()

    def ref(t):
        return t * 3.0
    stale = ref(x)
    assert close_report(ref, (x,), stale).ok
    x.data.mul_(2.0)
    assert not close_report(ref, (x,), stale).ok


def test_h1_cache_sees_a_module_float_attribute():
    clear_cache()
    x = _x()
    bn = nn.BatchNorm1d(8).eval()
    with torch.no_grad():
        bn.running_var.fill_(0.5)
    out = bn(x).detach()
    assert close_report(bn, (x,), out).ok
    bn.eps = 10.0
    assert not close_report(bn, (x,), out).ok


class _Scaled(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(8, 8)
        self.alpha = 2.0
        self.t = torch.ones(8)          # a tensor attribute, neither parameter nor buffer

    def forward(self, x):
        return self.lin(x) * self.alpha + self.t


def test_h1_cache_sees_a_python_attribute_of_a_submodule_owner():
    clear_cache()
    torch.manual_seed(0)
    m = _Scaled()
    x = _x()
    out = m(x).detach()
    assert close_report(m, (x,), out).ok
    m.alpha = 3.0
    assert not close_report(m, (x,), out).ok


def test_h1_cache_sees_an_unregistered_tensor_attribute():
    clear_cache()
    torch.manual_seed(0)
    m = _Scaled()
    x = _x()
    out = m(x).detach()
    assert close_report(m, (x,), out).ok
    m.t.add_(1.0)                       # in place
    assert not close_report(m, (x,), out).ok
    out2 = m(x).detach()
    assert close_report(m, (x,), out2).ok
    m.t = torch.full((8,), 5.0)         # reassigned
    assert not close_report(m, (x,), out2).ok


def test_h1_cache_key_sees_a_submodule_mode():
    clear_cache()
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(8, 8), nn.BatchNorm1d(8)).eval()
    x = torch.randn(16, 8, generator=torch.Generator().manual_seed(2))
    t1 = derive(m, (x,))
    assert derive(m, (x,)) is t1
    m[1].train()                        # the top module's flag is unchanged
    assert derive(m, (x,)) is not t1


def test_h1_module_with_unknown_attribute_state_is_not_cached():
    from truestar import tolerance as T

    class Holder:
        pass

    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.h = Holder()
            self.h.k = 2.0

        def forward(self, x):
            return x * self.h.k
    m = M()
    assert T._fn_sig(m) is T._UNCACHEABLE
    clear_cache()
    x = _x()
    out = m(x)
    assert close_report(m, (x,), out).ok
    m.h.k = 5.0
    assert not close_report(m, (x,), out).ok


def test_h1_stock_modules_stay_cached():
    """The attribute walk must not turn the cache off for torch's own layers."""
    from truestar import tolerance as T
    for m in (nn.Linear(8, 8), nn.BatchNorm1d(8), nn.Conv2d(2, 2, 3), nn.MultiheadAttention(8, 2),
              nn.TransformerEncoderLayer(8, 2), nn.Sequential(nn.Linear(8, 8), nn.GELU())):
        assert T._fn_sig(m) is not T._UNCACHEABLE, type(m).__name__
    clear_cache()
    lin = nn.Linear(8, 8)
    x = _x()
    assert derive(lin, (x,)) is derive(lin, (x,))


# K-04 (DUET-510): the magnitude rescue of the kernel check must not lift ops above a sum.

def _cancelling_sum_kernel(top):
    import numpy as np
    from truestar.kernel import ir
    n, m = ir.sym("N"), ir.sym("M")
    x = ir.buffer("x", (n, m), "float32")
    i, r = ir.axis("i", n), ir.axis("r", m)
    k = ir.kernel("k04", [ir.output("o", [i], top(ir.reduce_sum(r, ir.Load(x, (i, r)))))])
    a = np.random.default_rng(0).standard_normal((4, 50))
    a[:, :25] = np.abs(a[:, :25]) * 2
    a[:, 25:] = -a[:, :25]              # every row sums to 0, its terms' sizes sum to about 80
    return k, a


def _kernel_check(k, a, out):
    from truestar.kernel import reference, verify
    ref = reference.run_reference(k, {"x": a})
    tol = verify.tolerance(k, {"M": 50})

    def mag():
        return reference.run_reference(verify.magnitude_kernel(k, tol), {"x": a})
    try:
        verify.check_outputs(k, "numpy", {"o": out(ref["o"])}, ref, tol, mag)
        return True
    except verify.KernelMismatchError:
        return False


def test_k04_exp_of_a_cancelling_sum_three_times_wrong_is_refused():
    from truestar.kernel import ir
    k, a = _cancelling_sum_kernel(lambda s: ir.Unary("exp", s))
    assert not _kernel_check(k, a, lambda r: r * 3.0)
    assert not _kernel_check(k, a, lambda r: r + 0.01)
    assert _kernel_check(k, a, lambda r: r * (1 + 1e-5))     # rounding of the sum still passes


def test_k04_square_of_a_cancelling_sum_far_off_is_refused():
    k, a = _cancelling_sum_kernel(lambda s: s * s)
    assert not _kernel_check(k, a, lambda r: r + 0.01)
    assert _kernel_check(k, a, lambda r: r + 1e-9)


def test_k04_plain_cancelling_sum_keeps_its_rescue():
    k, a = _cancelling_sum_kernel(lambda s: s)
    assert _kernel_check(k, a, lambda r: r + 1e-5)
    assert not _kernel_check(k, a, lambda r: r + 0.01)


def test_k04_comparison_of_a_sum_is_not_rescued():
    from truestar.kernel import ir
    k, a = _cancelling_sum_kernel(lambda s: ir.Where(ir.Binary("gt", s, 0.0), s + 1.0, s))
    assert not _kernel_check(k, a, lambda r: r + 1.0)


def test_k04_infinite_magnitude_does_not_pass_everything():
    import numpy as np
    from truestar.kernel import verify
    mags = verify._finite_magnitudes({"o": np.array([np.inf, np.nan, 2.0])})
    assert mags["o"].tolist() == [0.0, 0.0, 2.0]


# K-04 follow up: the interval bound of the first K-04 fix let a split KV decode whose exp was 3%
# wrong pass (tests/test_splitkv.py::test_verification_catches_a_broken_merge on CUDA). These run the
# same kernel and the same broken exp through the float64 reference on the CPU.

def _decode_kernel(dtype):
    from truestar import kernel as K
    from truestar.kernel import Graph
    g = Graph()
    T, N = K.sym("T"), K.sym("N")
    q = g.input("q", (1, 4, T, 64), dtype)
    k = g.input("k", (1, 4, N, 64), dtype)
    v = g.input("v", (1, 4, N, 64), dtype)
    (_, kern), = g.fuse({"o": g.softmax((q @ k.T) * 0.125) @ v})
    return kern


def _with_exp_scaled(kern, f):
    """``kern`` with every exp(x) computed as exp(f x), as the CUDA test breaks tl.exp."""
    from truestar.kernel import ir, verify
    memo = {}

    def go(e):
        if id(e) not in memo:
            if isinstance(e, ir.Unary):
                r = ir.Unary(e.op, go(e.x) * f if e.op == "exp" else go(e.x))
            elif isinstance(e, ir.Binary):
                r = ir.Binary(e.op, go(e.a), go(e.b))
            elif isinstance(e, ir.Reduce):
                r = ir.Reduce(e.op, e.axis, go(e.body))
            elif isinstance(e, ir.Where):
                r = ir.Where(go(e.cond), go(e.a), go(e.b))
            else:
                r = e
            memo[id(e)] = r
        return memo[id(e)]
    outs = [ir.Output(o.name, o.axes, go(o.expr), o.dtype) for o in kern.outputs]
    return verify._sizes_of(ir.Kernel(f"{kern.name}.exp{f}", outs), kern)


def _decode_check(dtype, f, seed):
    import numpy as np
    from truestar.kernel import reference, verify
    kern = _decode_kernel(dtype)
    rng = np.random.default_rng(seed)
    npdt = np.float16 if dtype == "float16" else np.float32
    x = {n: rng.standard_normal((1, 4, t, 64)).astype(npdt) for n, t in (("q", 1), ("k", 1000), ("v", 1000))}
    ref = reference.run_reference(kern, x)
    out = ref["o"] if f == 1.0 else reference.run_reference(_with_exp_scaled(kern, f), x)["o"]
    out = out.astype(npdt).astype(np.float64)          # stored in the kernel's dtype
    tol = verify.tolerance(kern, {"T": 1, "N": 1000})
    mk = verify.magnitude_kernel(kern, tol)
    try:
        verify.check_outputs(kern, "numpy", {"o": out}, ref, tol, lambda: reference.run_reference(mk, x))
        return True
    except verify.KernelMismatchError:
        return False


@pytest.mark.parametrize("dtype", ["float16", "float32"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_k04_split_kv_decode_with_a_wrong_exp_is_refused_on_cpu(dtype, seed):
    assert _decode_check(dtype, 1.0, seed)            # the right output still passes
    assert not _decode_check(dtype, 0.97, seed)
    assert not _decode_check(dtype, 1.03, seed)
    if dtype == "float32":
        assert not _decode_check(dtype, 0.999, seed)   # 0.3 refused it, the first K-04 fix passed it


def test_k04_half_exp_of_a_cancelling_sum_three_percent_off_is_refused():
    """A float16 kernel sums in float32: its sums carry that deviation into exp, not its 5e-3
    tolerance (the first K-04 fix passed exp(sum) 3% off in float16)."""
    import numpy as np
    from truestar.kernel import ir, reference, verify
    n, m = ir.sym("N"), ir.sym("M")
    x = ir.buffer("x", (n, m), "float16")
    i, r = ir.axis("i", n), ir.axis("r", m)
    k = ir.kernel("k04h", [ir.output("o", [i], ir.Unary("exp", ir.reduce_sum(r, ir.Load(x, (i, r)))))])
    a = np.random.default_rng(0).standard_normal((4, 50))
    a[:, :25] = np.abs(a[:, :25]) * 2
    a[:, 25:] = -a[:, :25]
    a = a.astype(np.float16)
    ref = reference.run_reference(k, {"x": a})
    tol = verify.tolerance(k, {"M": 50})
    mk = verify.magnitude_kernel(k, tol)

    def ok(out):
        try:
            verify.check_outputs(k, "numpy", {"o": out}, ref, tol, lambda: reference.run_reference(mk, {"x": a}))
            return True
        except verify.KernelMismatchError:
            return False
    assert ok(ref["o"].astype(np.float16).astype(np.float64))
    assert not ok(ref["o"] * 1.03)
    assert not ok(ref["o"] * 1.01)


def test_k04_magnitude_never_above_the_terms_magnitude():
    """The interval bound only lowers the 0.3 magnitude (the expression with each sum's body made
    absolute), element by element."""
    import numpy as np
    from truestar.kernel import ir, reference, verify
    rng = np.random.default_rng(3)
    for dtype in ("float16", "float32"):
        kern = _decode_kernel(dtype)
        npdt = np.float16 if dtype == "float16" else np.float32
        x = {n: rng.standard_normal((1, 4, t, 64)).astype(npdt) for n, t in (("q", 1), ("k", 300), ("v", 300))}
        tol = verify.tolerance(kern, {"T": 1, "N": 300})
        got = reference.run_reference(verify.magnitude_kernel(kern, tol), x)["o"]
        old = [ir.Output(o.name, o.axes, verify._terms_magnitude_of(o.expr), o.dtype) for o in kern.outputs]
        ceiling = reference.run_reference(verify._sizes_of(ir.Kernel("old", old), kern), x)["o"]
        assert np.all(np.abs(got) <= np.abs(ceiling))


def test_k04_accumulation_ratio():
    from truestar.kernel import ir, verify
    n, m = ir.sym("N"), ir.sym("M")
    i, r = ir.axis("i", n), ir.axis("r", m)

    def kern(dt, rnd=None):
        x = ir.buffer("x", (n, m), dt)
        body = ir.Load(x, (i, r))
        if rnd:
            body = ir.Unary(rnd, body)
        return ir.kernel("k", [ir.output("o", [i], ir.Unary("exp", ir.reduce_sum(r, body)))])
    assert verify._accumulation_ratio(kern("float16")) == verify.BASE_TOL["float32"] / verify.BASE_TOL["float16"]
    assert verify._accumulation_ratio(kern("bfloat16")) == verify.BASE_TOL["float32"] / verify.BASE_TOL["bfloat16"]
    assert verify._accumulation_ratio(kern("float32")) == 1.0
    assert verify._accumulation_ratio(kern("float32"), tf32=True) == 1.0
    assert verify._accumulation_ratio(kern("float32", "rnd_float16")) == 1.0      # its terms are 16 bit


# M7 (DUET-504): complex outputs keep their imaginary part in the comparison.

def test_m7_complex_imaginary_part_is_compared():
    from truestar.compare import diff_tensors
    a = torch.tensor([1 + 5j, 2 - 3j], dtype=torch.complex64)
    b = torch.tensor([1 - 7j, 2 + 9j], dtype=torch.complex64)
    d = diff_tensors(a, b)
    assert d.rel_err > 1.0
    assert diff_tensors(b, b).rel_err == 0.0


def test_m7_complex_against_a_real_reference():
    from truestar.compare import diff_tensors
    a = torch.tensor([1 + 1j, 2 + 0j], dtype=torch.complex128)
    b = torch.tensor([1.0, 2.0], dtype=torch.float64)
    assert diff_tensors(a, b).rel_err > 0.1


def test_m7_complex_local_error_names_the_wrong_element():
    from truestar.compare import diff_tensors
    b = torch.full((64,), 10 + 10j, dtype=torch.complex128)
    a = b.clone()
    a[17] = 10 - 10j                      # one element's imaginary part flipped
    d = diff_tensors(a, b)
    assert d.local_err > 1.0


# TL-16 and K-08 (DUET-536, DUET-534): a bitwise verdict compares bits.

def test_tl16_prefixcheck_signed_zero_is_not_bitwise():
    from truestar.prefixcheck import compare
    a = torch.zeros(1, 2, 3)
    b = a.clone()
    b[0, 1, 0] = -0.0
    r = compare(a, b)
    assert not r.bitwise
    assert r.first_token == 1
    assert compare(a, a.clone()).bitwise


def test_tl16_prefixcheck_layer_with_signed_zero_is_named():
    from truestar.prefixcheck import compare
    a = torch.ones(1, 2, 3)
    la, lb = {"l0": torch.zeros(4)}, {"l0": torch.zeros(4)}
    lb["l0"][2] = -0.0
    r = compare(a, a.clone(), la, lb)
    assert r.first_layer == "l0"


def test_k08_kernelcheck_same_sees_signed_zero_and_inf():
    from truestar.kernelcheck import _same
    z = torch.zeros(3)
    nz = z.clone()
    nz[1] = -0.0
    assert not _same(z, nz)
    big = torch.full((2,), torch.finfo(torch.float32).max)
    inf = torch.full((2,), float("inf"))
    assert not _same(big, inf)
    nan = torch.tensor([float("nan"), 1.0])
    assert _same(nan, nan.clone())
    assert not _same(nan, torch.tensor([1.0, 1.0]))
    c = torch.tensor([0j, 1 + 0j])
    c2 = torch.complex(torch.tensor([0.0, 1.0]), torch.tensor([-0.0, 0.0]))
    assert not _same(c, c2)
    assert _same(torch.arange(4), torch.arange(4))


# M2 (DUET-499): truestar.check leaves the caller's inputs alone.

class _InPlace(nn.Module):
    def __init__(self, mutate):
        super().__init__()
        self.l = nn.Linear(4, 4)
        self.mutate = mutate

    def forward(self, x):
        if self.mutate:
            x.mul_(2)
        else:
            x = x * 2
        return self.l(x)


def test_m2_check_does_not_write_into_the_callers_input():
    import truestar
    torch.manual_seed(0)
    x = torch.randn(3, 4)
    x0 = x.clone()
    truestar.check(_InPlace(True), x, backends=["cpu"], drill_ops=False)
    assert torch.equal(x, x0)


def test_m2_in_place_model_is_not_blamed_on_the_second_backend():
    import truestar
    for mutate in (False, True):
        torch.manual_seed(0)
        r = truestar.check(_InPlace(mutate), torch.randn(3, 4), backends=["cpu", "sim:ane"],
                           drill_ops=False)
        assert [res.status for res in r.results] == ["ok", "ok"], (mutate, r.results)


# IR-6 (DUET-508): the float64 reference of attention gives zeros for a fully masked row, as torch.

class _SDPA(nn.Module):
    def forward(self, q, k, v, mask):
        return torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask)


def _masked_qkv(kind):
    g = torch.Generator().manual_seed(0)
    q, k, v = (torch.randn(1, 2, 5, 4, generator=g, dtype=torch.float64) for _ in range(3))
    if kind == "bool":
        mask = torch.ones(1, 1, 5, 5, dtype=torch.bool)
        mask[..., 0, :] = False
        mask[..., 3, :] = False
    else:
        mask = torch.zeros(1, 1, 5, 5, dtype=torch.float64)
        mask[..., 0, :] = -float("inf")
    return q, k, v, mask


def test_ir6_reference_attention_fully_masked_row_is_zero_like_torch():
    from truestar import ir
    for kind in ("bool", "float"):
        q, k, v, mask = _masked_qkv(kind)
        p = ir.import_module(_SDPA(), (q, k, v, mask))
        o = ir.run(p, q, k, v, mask)
        o = o[0] if isinstance(o, (list, tuple)) else o
        want = _SDPA()(q, k, v, mask)
        assert torch.isfinite(o).all(), kind
        assert torch.allclose(o, want, rtol=1e-12, atol=1e-14), kind
        assert torch.equal(o[..., 0, :], torch.zeros_like(o[..., 0, :])), kind


def test_ir6_blocked_reference_attention_fully_masked_row_is_zero(monkeypatch):
    from truestar.ir import reference as R
    q, k, v, mask = _masked_qkv("bool")
    monkeypatch.setattr(R, "DEVICE_CHUNK_ELEMENTS", 10)     # two query rows per block
    o = R._attention_rows({"masked_rows": "zero"}, [q, k, v, mask], (1, 2, 5, 4))
    want = _SDPA()(q, k, v, mask)
    assert torch.allclose(o, want, rtol=1e-12, atol=1e-14)


def test_ir6_native_attention_keeps_nan_for_a_fully_masked_row():
    # SEM-ATTENTION-5: Truestar's own attention node (no masked_rows attribute) stays NaN there
    from truestar.ir import reference as R
    q, k, v, mask = _masked_qkv("bool")
    o = R._attention({}, [q, k, v, mask], (1, 2, 5, 4))
    assert torch.isnan(o[..., 0, :]).all() and torch.isfinite(o[..., 1, :]).all()


def test_ir6_nan_score_still_gives_nan():
    from truestar.ir.reference import attention_probs
    s = torch.tensor([[float("nan"), 1.0], [-float("inf"), -float("inf")]], dtype=torch.float64)
    p = attention_probs(s)
    assert torch.isnan(p[0]).all() and torch.equal(p[1], torch.zeros(2, dtype=torch.float64))


class _SDPAGqa(nn.Module):
    def forward(self, q, k, v, mask):
        return torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)


def _compiled_masked_cases():
    """(name, module, float64 inputs, dead query rows) with whole rows masked, as left padding does."""
    g = torch.Generator().manual_seed(5)
    out = []
    for kind in ("bool", "float"):
        q, k, v = (torch.randn(2, 4, 70, 32, generator=g, dtype=torch.float64) for _ in range(3))
        keep = torch.rand(2, 1, 70, 70, generator=g) > 0.4
        keep[..., 1] = True
        keep[0, ..., :3, :] = False          # batch 0: the first three queries see no key
        keep[1, ..., 41, :] = False
        mask = keep if kind == "bool" else torch.where(keep, 0.0, -math.inf).double()
        out.append((kind, _SDPA(), (q, k, v, mask), keep[:, 0].logical_not().all(-1)))
    q = torch.randn(1, 4, 9, 16, generator=g, dtype=torch.float64)
    k, v = (torch.randn(1, 2, 9, 16, generator=g, dtype=torch.float64) for _ in range(2))
    keep = torch.ones(1, 1, 9, 9, dtype=torch.bool)
    keep[..., 4, :] = False
    out.append(("gqa", _SDPAGqa(), (q, k, v, keep), keep[:, 0].logical_not().all(-1)))
    return out


def _check_compiled_masked(device):
    from truestar import ir
    from truestar.compiler import compile_program
    for name, m, args, dead in _compiled_masked_cases():
        f32 = [a.float() if a.dtype == torch.float64 else a for a in args]
        p = ir.import_module(m, tuple(f32))
        cp = compile_program(p, device, "float32")
        o = cp([a.to(device) for a in f32])[0].cpu()      # the first call check runs here
        want = m(*args)
        assert torch.isfinite(o).all(), name
        rows = dead[:, None, :, None].expand_as(o)
        assert torch.equal(o[rows], torch.zeros_like(o[rows])), name
        assert (o.double() - want).abs().max() <= 1e-5, name
        again = cp([a.to(device) for a in f32])[0].cpu()
        assert torch.equal(o.view(torch.int32), again.view(torch.int32)), name


def test_ir6_compiled_cpu_fully_masked_row_is_zero_like_torch():
    _check_compiled_masked("cpu")


def test_ir6_compiled_cpu_dead_row_select_reads_the_softmax_scores():
    # Fails before 2026-12-16: on the CPU the dead row select computed and stored every score a second
    # time, a kernel of its own. The select now reads the scores the softmax reads: with the masked_rows
    # attribute the plan has at most one kernel more than without it (the select), the same bits again
    from truestar import ir
    from truestar.compiler import compile_program
    for name, m, args, dead in _compiled_masked_cases():
        f32 = tuple(a.float() if a.dtype == torch.float64 else a for a in args)
        counts = []
        for keep_attr in (True, False):
            p = ir.import_module(m, f32)
            if not keep_attr:
                for n in p.nodes:
                    if n.op == "attention":
                        n.attrs.pop("masked_rows", None)
            cp = compile_program(p, "cpu", "float32")
            cp(list(f32))
            counts.append(sum(1 for s in cp.plan.steps if s.kind == "kernel"))
        assert counts[0] <= counts[1] + 1, (name, counts)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_ir6_compiled_cuda_fully_masked_row_is_zero_like_torch():
    # the compiled kernel gave NaN on such a row and its first call check refused it (TS010)
    _check_compiled_masked("cuda")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_ir6_compiled_cuda_masked_sdpa_stays_one_attention_kernel(monkeypatch):
    from truestar import ir
    from truestar.compiler import compile_program, lower
    from truestar.kernel.triton_backend import AttentionPlan
    name, m, args, _ = _compiled_masked_cases()[0]
    f32 = tuple(a.float() if a.dtype == torch.float64 else a for a in args)
    # the boolean mask's range reduction kernels of the l5s3 design (compiler/lower.py
    # mask_live_ranges, PLAN_06 M7: first and last live key, live count, interior run) run before
    # the attention: four kernels, then the one attention kernel holding the dead row select;
    # without them (MASK_RANGES False) the attention is the only kernel, as before
    for ranges, count in ((True, 5), (False, 1)):
        monkeypatch.setattr(lower, "MASK_RANGES", ranges)
        cp = compile_program(ir.import_module(m, f32), "cuda", "float32")
        kernels = [s for s in cp.plan.steps if s.kind == "kernel"]
        assert len(kernels) == count and isinstance(kernels[-1].ck.art.plan, AttentionPlan)
        assert kernels[-1].ck.art.plan.dead is not None
    # a float (additive) mask has no live ranges: still the one attention kernel
    monkeypatch.setattr(lower, "MASK_RANGES", True)
    _, mf, argsf, _ = _compiled_masked_cases()[1]
    cp = compile_program(ir.import_module(mf, tuple(a.float() if a.dtype == torch.float64 else a for a in argsf)),
                         "cuda", "float32")
    kernels = [s for s in cp.plan.steps if s.kind == "kernel"]
    assert len(kernels) == 1 and isinstance(kernels[0].ck.art.plan, AttentionPlan)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_ir6_compiled_cuda_native_attention_keeps_nan():
    # SEM-ATTENTION-5: without the importer's masked_rows attribute the row stays NaN, compiled too
    from truestar import ir
    from truestar.compiler import compile_program
    name, m, args, dead = _compiled_masked_cases()[0]
    f32 = [a.float() if a.dtype == torch.float64 else a for a in args]
    p = ir.import_module(m, tuple(f32))
    for n in p.nodes:
        if n.op == "attention":
            n.attrs.pop("masked_rows", None)
    o = compile_program(p, "cuda", "float32")([a.cuda() for a in f32])[0].cpu()
    rows = dead[:, None, :, None].expand_as(o)
    assert torch.isnan(o[rows]).all() and torch.isfinite(o[~rows]).all()


# IR-4 (DUET-506): clamp by a tensor bound sends a tie's gradient to x, as torch.

class _ClampT(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind

    def forward(self, x, b):
        if self.kind == "min":
            return torch.clamp_min(x, b)
        if self.kind == "max":
            return torch.clamp_max(x, b)
        return torch.clamp(x, min=b, max=b + 1.0)


def _ir_value_and_grads(m, x, b):
    from truestar import ir
    from truestar.ir.autodiff import grad
    p = ir.import_module(m, (x, b))
    gp = grad(p, [p.inputs[0].name, p.inputs[1].name], seed="ones")
    out = ir.run(gp, x, b)
    return ir.run(p, x, b), out[-2], out[-1]


def test_ir4_clamp_tensor_tie_gradient_matches_torch():
    F64 = torch.float64
    cases = {"min": ([1.0, 2.0, 3.0], [1.0, 0.0, 5.0]),
             "max": ([1.0, 2.0, 3.0], [1.0, 5.0, 0.0]),
             "both": ([1.0, 2.0, 3.0, 7.0], [1.0, 1.0, 5.0, 6.0])}
    for kind, (xv, bv) in cases.items():
        x, b = torch.tensor(xv, dtype=F64), torch.tensor(bv, dtype=F64)
        y, dx, db = _ir_value_and_grads(_ClampT(kind), x, b)
        y = y[0] if isinstance(y, (list, tuple)) else y
        xr, br = x.clone().requires_grad_(), b.clone().requires_grad_()
        yr = _ClampT(kind)(xr, br)
        tx, tb = torch.autograd.grad(yr.sum(), (xr, br))
        assert torch.equal(y, yr.detach()), kind
        assert torch.equal(dx, tx) and torch.equal(db, tb), (kind, dx, db, tx, tb)


def test_ir4_clamp_tensor_keeps_nan_and_signed_zero_like_torch():
    from truestar import ir
    from truestar.ir import importer
    F64 = torch.float64
    x = torch.tensor([float("nan"), 1.0, -0.0, 0.0], dtype=F64)
    b = torch.tensor([0.0, float("nan"), 0.0, -0.0], dtype=F64)
    for kind in ("min", "max"):
        p = ir.import_module(_ClampT(kind), (x, b))
        y = ir.run(p, x, b)
        y = y[0] if isinstance(y, (list, tuple)) else y
        want = _ClampT(kind)(x, b)
        assert torch.equal(torch.isnan(y), torch.isnan(want)), kind
        fin = ~torch.isnan(want)
        if not importer.torch_clamp_tie_to_x("clamp_" + kind):
            # a torch that splits the tie keeps the base import (maximum / minimum), whose -0.0 vs
            # 0.0 tie gives maximum's zero, not x's: a known gap on that torch, as before this branch
            continue
        assert torch.equal(torch.signbit(y[fin]), torch.signbit(want[fin])), kind


def test_ir4_clamp_tensor_broadcasts():
    from truestar import ir
    F64 = torch.float64
    x = torch.randn(3, 4, dtype=F64, generator=torch.Generator().manual_seed(3))
    b = torch.zeros(4, dtype=F64)
    p = ir.import_module(_ClampT("min"), (x, b))
    y = ir.run(p, x, b)
    y = y[0] if isinstance(y, (list, tuple)) else y
    assert torch.equal(y, torch.clamp_min(x, b))


# TL-03 and TL-04 (DUET-518, DUET-519): training mode checks.

def test_tl03_fused_attention_dropout_is_refused_at_its_schema_position():
    import pytest
    from truestar import trainmode

    class A(nn.Module):
        def forward(self, q):
            return torch.ops.aten._scaled_dot_product_efficient_attention.default(q, q, q, None, False, 0.5)
    m = A().train()
    q = torch.randn(1, 1, 4, 8)
    with trainmode.TrainMode(seed=1) as tm:
        tm.attach(m)
        with pytest.raises(trainmode.TrainModeError):
            m(q)


def test_tl03_dropout_p_is_read_by_name():
    from truestar.trainmode import _dropout_p
    aten = torch.ops.aten
    q = torch.zeros(1)
    assert _dropout_p(aten._scaled_dot_product_efficient_attention.default, (q, q, q, None, False, 0.5), {}) == 0.5
    assert _dropout_p(aten._scaled_dot_product_flash_attention_for_cpu.default, (q, q, q, 0.25), {}) == 0.25
    assert _dropout_p(aten._scaled_dot_product_cudnn_attention.default, (q, q, q, None, False, 0.0), {}) == 0.0
    assert _dropout_p(aten._scaled_dot_product_efficient_attention.default, (q, q, q, None, False),
                      {"dropout_p": 0.3}) == 0.3


def test_tl04_gradient_through_in_place_dropout_sees_the_mask():
    from truestar import trainmode
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(8, 8), nn.Dropout(0.5, inplace=True), nn.Linear(8, 1)).train()
    x = torch.randn(4, 8)
    cap = {}
    m[1].register_forward_hook(lambda mod, a, o: cap.__setitem__("h", o.detach().clone()))
    with trainmode.TrainMode(seed=1) as tm:
        tm.attach(m)
        m(x).sum().backward()
        g = m[0].weight.grad.clone()
    mask = (cap["h"] != 0).float() * 2.0
    assert int((cap["h"] == 0).sum()) > 0
    m.zero_grad()
    m[2](m[0](x) * mask).sum().backward()
    assert torch.allclose(g, m[0].weight.grad, rtol=1e-6, atol=1e-7)


# TL-05 (DUET-520): NaN logits of the cached run are less accurate, and the report stays strict JSON.

def test_tl05_nan_cached_logits_raise_ts703_and_strict_json():
    import json
    from truestar.prefixcheck import compare
    ref = torch.ones(1, 3, 4, dtype=torch.float64)
    full = torch.ones(1, 3, 4)
    cached = full.clone()
    cached[0, 1, 2] = float("nan")
    r = compare(full, cached, reference=ref)
    assert "TS703" in r.codes
    doc = json.loads(json.dumps(r.to_dict(), allow_nan=False))
    assert doc["error_cached_vs_reference"] is None and "error_cached_vs_reference" in doc["nonfinite"]
    cached[0, 1, 2] = -float("inf")
    assert "TS703" in compare(full, cached, reference=ref).codes
    same = compare(full, full.clone(), reference=ref)
    assert same.codes == ["TS704"] and same.to_dict()["nonfinite"] == []


# R1 (DUET-529): the AI Hub cache key sees the forward, not only the name and the weights.

def _two_models_same_name_and_weights():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.l = nn.Linear(2, 2)

        def forward(self, x):
            return self.l(x)
    torch.manual_seed(0)
    a = M()

    class M(nn.Module):  # noqa: F811  (the same name on purpose)
        def __init__(self):
            super().__init__()
            self.l = nn.Linear(2, 2)

        def forward(self, x):
            return torch.relu(self.l(x)) * 3
    b = M()
    b.load_state_dict(a.state_dict())
    return a, b


def test_r1_fingerprint_sees_a_different_forward():
    from truestar.remote.qai_hub_quant import model_fingerprint
    a, b = _two_models_same_name_and_weights()
    sp = {"x": ((1, 2), "float32")}
    assert repr(a) == repr(b)
    assert model_fingerprint(a, sp) != model_fingerprint(b, sp)
    assert model_fingerprint(a, sp) == model_fingerprint(a, sp)


def test_r1_fingerprint_sees_the_traced_graph():
    from truestar.remote.qai_hub_quant import model_fingerprint
    a, b = _two_models_same_name_and_weights()
    sp = {"x": ((1, 2), "float32")}
    x = torch.randn(1, 2)
    ta, tb = torch.jit.trace(a, (x,)), torch.jit.trace(b, (x,))
    assert model_fingerprint(a, sp, graph=ta) != model_fingerprint(a, sp, graph=tb)
    assert model_fingerprint(a, sp, graph=ta) == model_fingerprint(a, sp, graph=torch.jit.trace(a, (x,)))


# TL-06 (DUET-521): a claimed fingerprint arm that crashed does not read as the claim holding.

def _fp_doc():
    st = {"torch_deterministic_algorithms": True, "cudnn_deterministic": True, "cudnn_benchmark": False,
          "matmul_allow_tf32": False, "cudnn_allow_tf32": False}
    row = {"batch": 7, "outputs": ["aa" * 32], "again": ["aa" * 32], "run_to_run_equal": True}
    return {"schema": "truestar.fingerprint/1", "fresh_cache": True,
            "env": {"gpu": "GPU A", "capability": "12.0", "driver": "1", "torch": "2.11", "git": {"commit": "c"}},
            "settings": {"tune_mode": "auto"},
            "data": {"mlp": {"weights_sha256": "w", "input_tensor_sha256": ["i"]}},
            "groups": [{"case": "mlp", "dtype": "float32", "arm": "truestar_det", "claim": "bitwise",
                        "settings": st, "truestar_deterministic": True, "rows": [row], "error": None,
                        "configs": []},
                       {"case": "mlp", "dtype": "float32", "arm": "eager", "claim": "none", "settings": st,
                        "rows": [dict(row)], "error": None}]}


def test_tl06_crashed_claimed_row_is_not_a_held_claim():
    from truestar.fingerprint.compare import compare
    a, b = _fp_doc(), _fp_doc()
    b["groups"][0]["rows"][0] = {"batch": 7, "error": "RuntimeError: CUDA error"}
    cmp = compare(a, b)
    assert not cmp.claim_ok
    assert "NOT SHOWN" in cmp.to_text()
    assert cmp.as_dict()["failed_claims"]


def test_tl06_crashed_claimed_arm_without_rows_is_not_a_held_claim():
    from truestar.fingerprint.compare import compare
    a, b = _fp_doc(), _fp_doc()
    b["groups"][0]["rows"] = []
    b["groups"][0]["error"] = "RuntimeError: out of memory"
    cmp = compare(a, b)
    assert not cmp.claim_ok


def test_tl06_crashed_unclaimed_arm_keeps_the_claim():
    from truestar.fingerprint.compare import compare
    a, b = _fp_doc(), _fp_doc()
    b["groups"][1]["rows"][0] = {"batch": 7, "error": "RuntimeError"}
    assert compare(a, b).claim_ok
    assert compare(_fp_doc(), _fp_doc()).claim_ok


# E1 (DUET-530): a deploy export does not delete a directory it did not write.

def test_e1_deploy_refuses_to_replace_a_foreign_directory(tmp_path):
    import os
    import pytest
    from truestar.export.deploy import DeployError, EVIDENCE_SUFFIX, _put
    out = tmp_path / "model.mlpackage"
    out.mkdir()
    (out / "notes.txt").write_text("mine")
    with pytest.raises(DeployError) as e:
        _put(str(out), {"Manifest.json": b"{}"})
    assert e.value.code == "TS1419"
    assert (out / "notes.txt").read_text() == "mine"
    assert [p for p in os.listdir(tmp_path) if p.startswith(".ts-")] == []    # no temp dir left


def test_e1_deploy_replaces_its_own_earlier_output_and_an_empty_directory(tmp_path):
    from truestar.export.deploy import EVIDENCE_SUFFIX, _put
    out = tmp_path / "model.mlpackage"
    out.mkdir()
    (out / "old.bin").write_bytes(b"old")
    (tmp_path / ("model.mlpackage" + EVIDENCE_SUFFIX)).write_text("{}")
    _put(str(out), {"Manifest.json": b"{}"})
    assert sorted(p.name for p in out.iterdir()) == ["Manifest.json"]
    empty = tmp_path / "other.mlpackage"
    empty.mkdir()
    _put(str(empty), {"Manifest.json": b"{}"})
    assert (empty / "Manifest.json").read_bytes() == b"{}"


# K-06 (DUET-512): a Metal launch whose buffer needs offsets past 32 bits is refused.

def _metal_softmax():
    from truestar import kernel as K
    from truestar.kernel import ir as kir
    M, N = K.sym("M"), K.sym("N")
    x = K.buffer("x", (M, N), "float32")
    i, j = K.axis("i", M), K.axis("j", N)
    k = K.kernel("softmax", [K.output("y", (i, j), K.softmax_weight(x[i, j] * 0.5, over=j), "float32")])
    return kir.canonicalize(k)[0]


def test_k06_metal_refuses_a_buffer_past_32_bit_offsets():
    import pytest
    from truestar.kernel import metal_backend as mb
    k = _metal_softmax()
    with pytest.raises(mb.MetalUnsupported) as e:
        mb.params(k, {"s0": 70000, "s1": 40000}, {"b0": (70000, 40000)}, {"o0": (70000, 40000)})
    assert e.value.code == "TS845"
    assert mb.params(k, {"s0": 700, "s1": 400}, {"b0": (700, 400)}, {"o0": (700, 400)})
    # 2^31 elements: the last offset is 2^31 - 1, still a 32 bit int
    mb.params(k, {"s0": 2 ** 16, "s1": 2 ** 15}, {"b0": (2 ** 16, 2 ** 15)}, {"o0": (2 ** 16, 2 ** 15)})


# K-07 (DUET-513): the sliced float64 matmul keeps its Triton kernels within 32 bit offsets.

def test_k07_sliced_matmul_offsets_past_int32_leave_the_triton_kernels():
    from truestar.kernel import f64emu as E
    assert E._fits_int32(2 ** 31) and not E._fits_int32(2 ** 31 + 1)
    assert E._triton_fits(7, 1024, 1024, 1024)
    # (s, M, K) digits of A: 8 x 16384 x 16400 is 2.15e9 elements; i * total and (p - 1) * s_ap wrap
    assert not E._triton_fits(8, 16384, 16400, 64)
    assert not E._triton_fits(8, 64, 16400, 16384)          # digits of B
    assert not E._triton_fits(1, 50000, 64, 50000)          # C itself, rm * N


def test_k07_digit_kernel_is_not_used_past_int32(monkeypatch):
    from truestar.kernel import f64emu as E
    calls = []
    monkeypatch.setattr(E, "_digits_cuda", lambda xs, s: calls.append(s))
    monkeypatch.setattr(E, "_triton_ok", lambda: True)

    class Big:      # a CUDA tensor stand in: only what _digits reads before choosing its path
        is_cuda = True

        def dim(self):
            return 2

        def contiguous(self):
            return self

        def numel(self):
            return 2 ** 28 + 1

    import pytest
    with pytest.raises(Exception):
        E._digits(Big(), 8)         # 8 x (2^28 + 1) > 2^31: the torch loop, which a stand in cannot run
    assert calls == []


# K1 (DUET-524): a KV cache holding NaN or inf is refused, not stored as finite codes.

def test_k1_kvquant_refuses_non_finite_cache():
    import pytest
    import torch
    if not torch.cuda.is_available():
        pytest.skip("kvquant needs CUDA")
    from truestar import kvquant
    for bad in (float("nan"), float("inf")):
        for fmt in ("int8", "fp8", "int4"):
            x = torch.randn(1, 1, 32, 16, device="cuda")
            x[0, 0, 3, 2] = bad
            with pytest.raises(kvquant.KVQuantError, match="TS701"):
                kvquant.quantize(x, fmt, group=32)
    q = kvquant.quantize(torch.randn(1, 1, 32, 16, device="cuda"), "int8", group=32)
    assert bool(torch.isfinite(q.scale).all())


# CMP-05 (DUET-516): verified autotune never times a nondeterministic config or one that writes
# into its inputs, and compares bits, not nan_to_num values.

def _cmp05_tuned_with(hook):
    import triton
    import truestar
    from truestar.autotune import _cfg_name
    from truestar.kernelcases_triton import autotune_mm_kernel
    cfgs = [triton.Config({"BM": 64, "BN": 64, "BK": bk}, num_warps=4) for bk in (16, 32, 64)]
    tuned = truestar.verified_autotune(cfgs, key=["M", "N", "K"], reference=lambda a, b: a @ b,
                                       inputs=["a_ptr", "b_ptr"], outputs=["c_ptr"],
                                       warmup=5, rep=10)(autotune_mm_kernel)
    real, calls = tuned._launch, {}

    def launch(grid, args, kwargs, cfg, named):
        real(grid, args, kwargs, cfg, named)
        name = _cfg_name(cfg)
        calls[name] = calls.get(name, 0) + 1
        hook(name, calls[name], named)
    tuned._launch = launch
    return tuned


def _cmp05_run(tuned):
    import triton
    import torch
    g = torch.Generator().manual_seed(1)
    a = torch.randn(128, 256, generator=g).half().cuda()
    b = torch.randn(256, 128, generator=g).half().cuda()
    a0 = a.clone()
    c = torch.empty(128, 128, device="cuda", dtype=torch.float16)
    grid = lambda meta: (triton.cdiv(128, meta["BM"]), triton.cdiv(128, meta["BN"]))  # noqa: E731
    tuned[grid](a, b, c, 128, 128, 256, a.stride(0), a.stride(1), b.stride(0), b.stride(1),
                c.stride(0), c.stride(1), KMASK=False)
    return next(iter(tuned.reports.values())), a, a0


def test_cmp05_nondeterministic_configs_are_not_timed_or_picked():
    import warnings
    import pytest
    import torch
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA and Triton")

    def hook(name, n, named):
        c = named["c_ptr"]
        if "BK=32" in name and n == 2:          # one ulp on the second run, inside the tolerance
            c[0, 0] = torch.nextafter(c[0, 0], c[0, 0] + 1)
        if "BK=64" in name and n == 2:          # NaN where the first run gave a finite value
            c[0, 0] = float("nan")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rep, _, _ = _cmp05_run(_cmp05_tuned_with(hook))
    by = {r.config: r for r in rep.results}
    for bk in ("BK=32", "BK=64"):
        r = next(v for k, v in by.items() if bk in k)
        assert r.nondeterministic and not r.accepted and r.code == "TS207" and r.ms is None
    assert "BK=16" in rep.best


def test_cmp05_a_config_writing_its_input_is_removed_and_the_input_put_back():
    import warnings
    import pytest
    import torch
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA and Triton")

    def hook(name, n, named):
        if "BK=16" in name:
            named["a_ptr"].add_(1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rep, a, a0 = _cmp05_run(_cmp05_tuned_with(hook))
    r = next(v for k, v in {x.config: x for x in rep.results}.items() if "BK=16" in k)
    assert not r.accepted and "writes into its input a_ptr" in r.reason
    assert all(x.accepted for x in rep.results if x is not r)    # later configs checked on the real a
    assert torch.equal(a, a0)


def test_ir4_follows_a_torch_that_splits_the_tie(monkeypatch):
    # torch releases differ: where the installed torch splits a clamp tie half and half, the import
    # follows it (the box with such a torch failed the matching test before this)
    from truestar.ir import importer
    monkeypatch.setattr(importer, "_TIE_TO_X", {"clamp_min": False, "clamp_max": False, "clamp": False})
    x, b = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64), torch.tensor([1.0, 0.0, 5.0], dtype=torch.float64)
    _, dx, db = _ir_value_and_grads(_ClampT("min"), x, b)
    assert dx.tolist() == [0.5, 1.0, 0.0] and db.tolist() == [0.5, 0.0, 1.0]
