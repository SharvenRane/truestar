"""A float32 kernel without a reduction is held to the bound derived for it once its error passes the
rounding of its own nodes (kernel/verify.py elementwise_screen): the fixed tolerance of 2e-5 is about
100x the rounding of such a kernel, so a bug of 10x the rounding used to pass. Correct float32 kernels
(one rounding per node, an fma, the two orders of a sum) still pass; a reduction keeps the fixed
tolerance (its error depends on an accumulation order the model does not know)."""

from __future__ import annotations

import pytest
import torch

from truestar import kernel as K
from truestar.kernel import compiler as kcompiler
from truestar.kernel import ir as kir
from truestar.kernel import verify
from truestar.kernel.verify import KernelMismatchError


class _Check:
    check = kcompiler.CompiledKernel.check
    _check_on = kcompiler.CompiledKernel._check_on
    tolerances = kcompiler.CompiledKernel.tolerances

    def __init__(self, k):
        self.kernel, self.backend, self.opts = k, "triton", {}


def _update_kernel(m=48, n=40):
    v, p, gs = (K.Buffer(nm, (m, n), "float32") for nm in ("v", "p", "gs"))
    i, j = K.axis("i", m), K.axis("j", n)
    v2 = v[i, j] * 0.9 + gs[i, j] * 0.1
    return K.kernel("update", [K.output("v2", (i, j), v2), K.output("p2", (i, j), p[i, j] - v2 * 0.01)])


def _case(seed=0, m=48, n=40):
    g = torch.Generator().manual_seed(seed)
    ins = {nm: torch.randn(m, n, generator=g) for nm in ("v", "p", "gs")}
    d = {k_: t.double() for k_, t in ins.items()}
    v2 = ins["v"] * 0.9 + ins["gs"] * 0.1                      # correct float32 evaluation, torch's
    p2 = ins["p"] - v2 * 0.01
    p_ref = d["p"] - (d["v"] * 0.9 + d["gs"] * 0.1) * 0.01
    rounding = float((p2.double() - p_ref).abs().max())
    return ins, {"v2": v2, "p2": p2}, rounding


AT = (3, 5)


def _plant(t, size, at=AT):
    bad = t.clone()
    bad[at] += size
    return bad


def test_a_correct_float32_update_passes():
    for seed in range(5):
        ins, outs, _ = _case(seed)
        _Check(_update_kernel()).check(ins, outs)


@pytest.mark.parametrize("factor", [10, 30, 100])
def test_an_update_error_of_10x_the_measured_rounding_is_refused(factor):
    k = _update_kernel()
    ins, outs, r = _case()
    with pytest.raises(KernelMismatchError, match=r"outside the bound derived|> tolerance|worst case error of its float32 arithmetic"):
        _Check(k).check(ins, dict(outs, p2=_plant(outs["p2"], factor * r)))


def test_an_error_of_the_measured_rounding_still_passes():
    """The bound is not the rounding itself: an element moved by half an ulp of its own size, away from its own
    rounding error (so its error stays within one rounding), passes. (Until 05-39 the plant was the tensor's
    largest rounding at an element of smaller size, which no correct kernel gives there: the worst case error of
    the update's arithmetic refuses it now, tests/test_v05_bar.py.)"""
    import math
    ins, outs, r = _case()
    d = {k_: t.double() for k_, t in ins.items()}
    ref = float((d["p"] - (d["v"] * 0.9 + d["gs"] * 0.1) * 0.01)[AT])
    own = float(outs["p2"][AT]) - ref
    half = 0.5 * math.ulp(abs(float(outs["p2"][AT]))) * 0.999
    _Check(_update_kernel()).check(ins, dict(outs, p2=_plant(outs["p2"], -math.copysign(half, own))))


def test_a_one_node_kernel_off_by_an_ulp_needs_no_derived_run(monkeypatch):
    m, n = 32, 32
    a, b = K.Buffer("a", (m, n), "float32"), K.Buffer("b", (m, n), "float32")
    i, j = K.axis("i", m), K.axis("j", n)
    k = K.kernel("add", [K.output("c", (i, j), a[i, j] + b[i, j])])
    g = torch.Generator().manual_seed(1)
    x, y = torch.randn(m, n, generator=g), torch.randn(m, n, generator=g)
    c = x + y
    c[3, 5] = torch.nextafter(c[3, 5], torch.tensor(1e9))      # one ulp off
    calls = []
    real = kcompiler._derived_runs
    monkeypatch.setattr(kcompiler, "_derived_runs", lambda *a_, **k_: calls.append(1) or real(*a_, **k_))
    # an IEEE add is correctly rounded: one ulp off the right answer is a wrong kernel, and the worst case error
    # of its arithmetic (half an ulp, 05-39) refuses it, still without a derived run
    with pytest.raises(KernelMismatchError, match=r"worst case error of its float32 arithmetic"):
        _Check(k).check({"a": x, "b": y}, {"c": c})
    assert calls == []
    _Check(k).check({"a": x, "b": y}, {"c": x + y})
    assert calls == []


def _grad_case(kk=256, seed=0, m=24, n=20):
    x, dy = K.Buffer("x", (kk, m), "float32"), K.Buffer("dy", (kk, n), "float32")
    i, j, r = K.axis("i", m), K.axis("j", n), K.axis("r", kk)
    k = K.kernel("grad", [K.output("g", (i, j), kir.Reduce("sum", r, x[r, i] * dy[r, j]))])
    g64 = torch.Generator().manual_seed(seed)
    xs, ds = torch.randn(kk, m, generator=g64), torch.randn(kk, n, generator=g64)
    g = xs.t() @ ds
    rounding = float((g.double() - xs.double().t() @ ds.double()).abs().max())
    return k, {"x": xs, "dy": ds}, g, rounding


@pytest.mark.parametrize("kk", [16, 256, 4096])
def test_a_correct_float32_sum_passes_its_rounding_bound(kk):
    for seed in range(3):
        k, ins, g, _ = _grad_case(kk, seed)
        c = _Check(k)
    c._chk_cfg = {"SPLIT_K": 1}
    c.check(ins, {"g": g})


@pytest.mark.parametrize("kk", [16, 256])
def test_a_sum_off_by_10x_the_measured_rounding_is_refused(kk):
    k, ins, g, r = _grad_case(kk)
    c = _Check(k)
    c._chk_cfg = {"SPLIT_K": 1}
    with pytest.raises(KernelMismatchError, match=r"rounding bound of its"):
        c.check(ins, {"g": _plant(g, 10 * r, (2, 3))})


def test_a_long_sum_off_by_twice_its_bound_is_refused():
    """Torch's CPU sum of 4096 terms is blocked and far more accurate than the serial order the bound allows
    for (10x its measured rounding is inside it); the GPU tests plant 10x the measured error of the real
    kernel. Here: an error of twice the bound at one element."""
    import numpy as np
    kk = 4096
    k, ins, g, _ = _grad_case(kk)
    ref = (ins["x"].double().t() @ ins["dy"].double()).numpy()
    sq = ((ins["x"].double().t() ** 2) @ (ins["dy"].double() ** 2)).numpy()
    b = verify.sum_bound(ref, sq, kk)
    c = _Check(k)
    c._chk_cfg = {"SPLIT_K": 1}
    with pytest.raises(KernelMismatchError, match=r"rounding bound of its"):
        c.check(ins, {"g": _plant(g, float(2 * b[2, 3]), (2, 3))})


def test_the_sum_bound_follows_cancellation_and_drift():
    """With the terms cancelling the bound is lambda u sqrt(K sq / 6) (c u sqrt K sqrt(sum (a b)^2)); with every
    term the same sign (a drift) it follows the size of the sum; both far below the worst case sum |a b| u K."""
    import numpy as np
    K_, u = 1024, 2.0 ** -24
    sq = np.array([float(K_)])                                    # terms of size 1
    cancel = verify.sum_bound(np.array([0.0]), sq, K_)[0]
    drift = verify.sum_bound(np.array([float(K_)]), sq, K_)[0]    # all terms +1, sum K
    lam = (cancel - 0) / (u / 3 ** 0.5 * (0.5 * K_ * K_) ** 0.5)
    assert 5.0 < lam < 6.0                                        # lambda for one element and alpha 1e-6
    assert drift > 20 * cancel and drift < u * K_ * K_ * 0.2     # follows the sum, well under u K sum|t|


def test_the_screen_grows_with_the_nodes_of_the_expression():
    k = _update_kernel()
    s = {o.name: verify.elementwise_screen(o) for o in k.outputs}
    assert 0 < s["v2"] < s["p2"] < 2e-5            # more roundings, more room, always far below the tolerance


def test_a_launch_without_a_known_config_keeps_the_fixed_tolerance():
    """A library launch, a CPU loop kernel, TF32, a convolution: no config, so the old check (10x the rounding of a
    float32 sum passes it) and nothing looser."""
    k, ins, g, r = _grad_case(256)
    _Check(k).check(ins, {"g": _plant(g, 10 * r, (2, 3))})


def test_split_chunks_make_the_bound_tighter_as_the_chunks_are_shorter():
    import numpy as np
    ref, sq = np.array([3.0]), np.array([4096.0])
    one = verify.sum_bound(ref, sq, 4096, 1)[0]
    sixteen = verify.sum_bound(ref, sq, 4096, 16)[0]
    assert 2.5 < one / sixteen < 5.0            # about sqrt(16) with the chain that adds the 16 partial sums


@pytest.mark.parametrize("dt", ["bfloat16", "float16"])
def test_16bit_operand_sums_are_not_judged_by_the_sum_bound(dt):
    """Tensor cores add 16 bit products into float32 by truncation, outside the sum bound's
    round to nearest model: such a sum keeps the fixed tolerance, a float32 one is judged by the bound."""
    from truestar import kernel as K
    from truestar.kernel import compiler as kc, ir as kir, verify as kv

    def prod(d):
        x, dy = K.Buffer("x", (64, 8), d), K.Buffer("dy", (64, 4), d)
        i, j, r = K.axis("i", 8), K.axis("j", 4), K.axis("r", 64)
        return K.kernel("wgrad", [K.output("g", (i, j), kir.Reduce("sum", r, x[r, i] * dy[r, j]), "float32")])

    assert kv.sum_bound_outputs(prod(dt)) == [] and kv.sumsq_kernel(prod(dt)) is None
    assert kc._sum_lengths(prod(dt), {}, {"SPLIT_K": 1}) == {}
    assert kc._sum_lengths(prod("float32"), {}, {"SPLIT_K": 2}) == {"g": (64, 2)}


def test_a_sum_that_grows_then_cancels_is_judged_on_its_true_running_sum():
    """terms in a structured order (all positive, then all negative: the running sum grows to
    about K/2 and cancels) round far more than a random order. The whole sum model (sum_bound) put a correct
    sequential float32 sum 4x to 5x over its bound; the chunk model (true running sum every 32 terms) holds it,
    and its chunk sums add up to the float64 sum."""
    import numpy as np
    import torch as T_
    from truestar.kernel import reference

    kk, m, n = 1024, 16, 12
    x, dy = K.Buffer("x", (kk, m), "float32"), K.Buffer("dy", (kk, n), "float32")
    i, j, r = K.axis("i", m), K.axis("j", n), K.axis("r", kk)
    k = K.kernel("wgrad", [K.output("g", (i, j), kir.Reduce("sum", r, x[r, i] * dy[r, j]), "float32")])
    g = T_.Generator().manual_seed(3)
    a = T_.rand(kk, m, generator=g) + 1
    a[kk // 2:] *= -1
    b = T_.rand(kk, n, generator=g) + 1
    s = T_.zeros(m, n)
    for t in range(kk):                                   # the sequential float32 sum (one chunk, SPLIT_K 1)
        s = s + a[t][:, None] * b[t][None, :]
    np_in = {"x": a.double().numpy(), "dy": b.double().numpy()}
    ref = reference.run_reference(k, np_in)["g"]
    ch = reference.run_reference(verify.chunked_sumsq_kernel(k, {"g": (kk, 1)}), np_in)
    assert np.allclose(ch["g"].sum(-1), ref, rtol=1e-12, atol=1e-9)
    err = np.abs(s.double().numpy() - ref)
    new = verify.sum_bound_chunks(ch["g"], ch["g__sq"], 1, verify.chunk_size(kk, 1))
    old = verify.sum_bound(ref, reference.run_reference(verify.sumsq_kernel(k), np_in)["g"], kk)
    assert float((err / old).max()) > 1.0                 # the whole sum model refused this correct sum
    assert float((err / new).max()) < 1.0


def test_a_sum_of_computed_terms_is_not_judged_by_the_sum_bound():
    """The sum bound models the roundings of the additions only. A sum whose terms are themselves computed (an
    LSTM projection fused with its cell: sigmoid(a) * tanh(c) * w) also carries each term's own roundings, and a
    correct one was 1.26x over the bound on the PC (shapes03b at m196); it keeps the fixed tolerance and the
    derived run. A product of loads, also under a selection, is still judged by the bound."""
    from truestar import kernel as K
    from truestar.kernel import ir as kir, verify as kv

    a, c, w = K.Buffer("a", (3, 12)), K.Buffer("c", (3, 12)), K.Buffer("w", (5, 12))
    i, j, r = K.axis("i", 3), K.axis("j", 5), K.axis("r", 12)

    def one(body):
        return K.kernel("k", [K.output("o", (i, j), kir.Reduce("sum", r, body), "float32")])

    cell = kir.sigmoid(a[i, r]) * kir.tanh(c[i, r]) * w[j, r]
    assert kv.sum_bound_outputs(one(cell)) == [] and kv.sumsq_kernel(one(cell)) is None
    assert kv.sum_bound_outputs(one(a[i, r] * w[j, r] + 1.0)) == []
    assert [o.name for o in kv.sum_bound_outputs(one(a[i, r] * w[j, r]))] == ["o"]
    masked = K.where(a[i, r] > 0.0, a[i, r] * w[j, r], 0.0)
    assert [o.name for o in kv.sum_bound_outputs(one(masked))] == ["o"]
    assert [o.name for o in kv.sum_bound_outputs(one(-a[i, r]))] == ["o"]


def _cell_kernel(kk, m=6, n=5):
    """An LSTM projection fused with its cell: o[i, j] = sum_r sigmoid(a[i, r]) * tanh(c[i, r]) * w[j, r]."""
    a, c, w = K.Buffer("a", (m, kk)), K.Buffer("c", (m, kk)), K.Buffer("w", (n, kk))
    i, j, r = K.axis("i", m), K.axis("j", n), K.axis("r", kk)
    body = kir.sigmoid(a[i, r]) * kir.tanh(c[i, r]) * w[j, r]
    return K.kernel("proj", [K.output("o", (i, j), kir.Reduce("sum", r, body), "float32")])


def _cell_case(kk, seed=0, m=6, n=5):
    g = torch.Generator().manual_seed(seed)
    ins = {"a": 2 * torch.randn(m, kk, generator=g), "c": 2 * torch.randn(m, kk, generator=g),
           "w": torch.randn(n, kk, generator=g) / kk ** 0.5}
    out = (torch.sigmoid(ins["a"]) * torch.tanh(ins["c"])) @ ins["w"].t()         # a correct float32 kernel
    return _cell_kernel(kk, m, n), ins, out


def _derived(k, ins, kk, split=1):
    """(float64 value, the derived bound of the computed term sum) of output o."""
    from truestar.kernel import reference
    np_in = {nm: t.double().numpy() for nm, t in ins.items()}
    ref = reference.run_reference(k, np_in)["o"]
    ch = reference.run_reference(verify.chunked_sumsq_kernel(k, {"o": (kk, split)}), np_in)
    return ref, verify.derived_sum_bound("o", ref, ch, {"o": (kk, split)}, computed=True)


@pytest.mark.parametrize("kk", [12, 64, 512])
def test_a_correct_sum_of_computed_terms_passes_its_derived_bound(kk):
    for seed in range(3):
        k, ins, out = _cell_case(kk, seed)
        c = _Check(k)
        c._chk_cfg = {"SPLIT_K": 1}
        c.check(ins, {"o": out})
        ref, b = _derived(k, ins, kk)
        assert float((abs(out.double().numpy() - ref) / b).max()) <= 1.0


@pytest.mark.parametrize("kk", [12, 64, 512])
def test_a_sum_of_computed_terms_off_by_half_its_fixed_bar_is_refused(kk):
    """Fails before (m203 judged such a sum by the fixed tolerance alone, which passed this plant): an error of half
    the fixed bar at one element is far over the derived bound of a correct float32 sum, and is refused."""
    k, ins, out = _cell_case(kk)
    c = _Check(k)
    c._chk_cfg = {"SPLIT_K": 1}
    tol, at = c.tolerances({})["o"], (2, 3)
    ref = (torch.sigmoid(ins["a"].double()) * torch.tanh(ins["c"].double())) @ ins["w"].double().t()
    probe = ref.clone()
    probe[at] += 1e-3
    den = 1e-3 / verify.compare("o", probe.numpy(), ref.numpy(), tol, verify._floor_of(k, "o")).error
    bad = ref.clone()
    bad[at] += 0.5 * tol * den
    assert verify.compare("o", bad.numpy(), ref.numpy(), tol, verify._floor_of(k, "o")).ok
    with pytest.raises(KernelMismatchError):
        c.check(ins, {"o": bad.to(torch.float32)})


@pytest.mark.parametrize("factor", [1.5, 10.0])
@pytest.mark.parametrize("kk", [12, 64, 512])
def test_a_sum_of_computed_terms_off_by_its_derived_bound_is_refused(kk, factor):
    """shapes03b-fix (m203) sent a sum of computed terms back to the fixed tolerance, which is many times the
    derived bound: an error of 1.5x the derived bound at one element passed it (fails before). Now the derived
    bound (the additions' rounding plus each term's own error) judges it too: 1.5x and 10x are refused, half of it
    on top of the correct value passes, and the derived bound is tighter than the fixed bar there."""
    k, ins, out = _cell_case(kk)
    ref, b = _derived(k, ins, kk)
    c = _Check(k)
    c._chk_cfg = {"SPLIT_K": 1}
    at = (2, 3)
    tol = c.tolerances({})["o"]
    exact = torch.tensor(ref, dtype=torch.float64)
    bad = exact.clone()
    bad[at] += factor * float(b[at])
    if factor == 1.5:     # the plant is inside the fixed tolerance: only the derived bound can refuse it
        assert verify.compare("o", bad.numpy(), ref, tol, verify._floor_of(k, "o")).ok
    with pytest.raises(KernelMismatchError, match="computed terms' own error"):
        c.check(ins, {"o": bad.to(torch.float32)})
    near = exact.clone()
    near[at] += 0.5 * float(b[at])
    c.check(ins, {"o": near.to(torch.float32)})


def _term_kernel(body_fn, shape=(4096,)):
    """o[i] = body and t[i] = its term error bound, elementwise, from buffers x, y, z."""
    x, y, z = (K.Buffer(nm, shape) for nm in ("x", "y", "z"))
    i = K.axis("i", shape[0])
    body = body_fn(x[i], y[i], z[i])
    te = verify.term_error_expr(body)
    assert te is not None
    return K.kernel("terms", [K.output("o", (i,), body), K.output("t", (i,), te)])


class _R32:
    """float32 transcendental ops rounded once from float64: torch's own float32 tanh and sigmoid on
    arm64 are not (torch 2.15 on a Graviton3: up to 3e5 and 2e6 units in the last place off on tiny
    and large arguments, 0.6 J4), so they would not be the one rounding per op this test assumes."""
    sigmoid = staticmethod(lambda v: torch.sigmoid(v.double()).float())
    tanh = staticmethod(lambda v: torch.tanh(v.double()).float())
    exp = staticmethod(lambda v: torch.exp(v.double()).float())
    log = staticmethod(lambda v: torch.log(v.double()).float())
    sqrt = staticmethod(lambda v: torch.sqrt(v.double()).float())
    erf = staticmethod(lambda v: torch.erf(v.double()).float())


TERM_BODIES = {
    "lstm_cell": (lambda x, y, z: kir.sigmoid(x) * kir.tanh(y) * z,
                  lambda x, y, z: _R32.sigmoid(x) * _R32.tanh(y) * z),
    "cell_state": (lambda x, y, z: kir.sigmoid(x) * z + kir.sigmoid(y) * kir.tanh(z),
                   lambda x, y, z: _R32.sigmoid(x) * z + _R32.sigmoid(y) * _R32.tanh(z)),
    "exp_div": (lambda x, y, z: kir.exp(x) / (y * y + 1.0),
                lambda x, y, z: _R32.exp(x) / (y * y + 1.0)),
    "log_sqrt": (lambda x, y, z: kir.log(x * x + 0.5) * kir.sqrt(y * y + z * z),
                 lambda x, y, z: _R32.log(x * x + 0.5) * _R32.sqrt(y * y + z * z)),
    "masked_max": (lambda x, y, z: K.where(z > 0.0, kir.maximum(x * y, 0.25 * z), -kir.erf(y)),
                   lambda x, y, z: torch.where(z > 0, torch.maximum(x * y, 0.25 * z), -_R32.erf(y))),
}


@pytest.mark.parametrize("name", sorted(TERM_BODIES))
def test_the_term_error_bound_covers_float32_evaluations(name):
    """Each term evaluated in float32 (one rounding per op, the op order of the IR) is within its bound,
    over inputs from small to large (exp and sigmoid of |x| up to 60, cancellation in sums of products)."""
    import numpy as np
    from truestar.kernel import reference
    ir_fn, t_fn = TERM_BODIES[name]
    k = _term_kernel(ir_fn)
    g = torch.Generator().manual_seed(7)
    scale = torch.logspace(-3, 1.78, 4096, dtype=torch.float64).float()
    ins = {nm: torch.randn(4096, generator=g) * scale[torch.randperm(4096, generator=g)] for nm in ("x", "y", "z")}
    got = t_fn(*(ins[nm] for nm in ("x", "y", "z"))).double().numpy()
    out = reference.run_reference(k, {nm: t.double().numpy() for nm, t in ins.items()})
    fin = np.isfinite(out["o"]) & np.isfinite(got)
    err = np.abs(got - out["o"])[fin]
    assert np.all(err <= out["t"][fin]), (name, float((err / out["t"][fin]).max()))
    assert np.all(out["t"][fin] < 1e-4 * np.abs(out["o"][fin]) + 1e-3)     # a bound, not a blanket


def test_terms_the_model_does_not_cover_keep_the_fixed_tolerance():
    from truestar.kernel import ir as kir2
    a, w = K.Buffer("a", (3, 12)), K.Buffer("w", (5, 12))
    i, j, r, s = K.axis("i", 3), K.axis("j", 5), K.axis("r", 12), K.axis("s", 12)

    def one(body):
        return K.kernel("k", [K.output("o", (i, j), kir2.Reduce("sum", r, body), "float32")])

    nested = kir2.Reduce("sum", s, a[i, s]) * w[j, r]      # (one multiply: the sum bound alone judges it, as before)
    flips = K.where(kir2.tanh(a[i, r]) > 0.5, w[j, r], 0.0)          # a rounding can flip the selection
    for body in (nested, flips):
        assert verify.term_error_expr(body) is None
        assert verify.computed_sum_outputs(one(body)) == []
    assert verify.bounded_sum_outputs(one(flips)) == []
    cell = kir2.sigmoid(a[i, r]) * w[j, r]
    assert [o.name for o in verify.computed_sum_outputs(one(cell))] == ["o"]
    assert verify.sum_bound_outputs(one(cell)) == []
    assert kcompiler._sum_lengths(one(cell), {}, {"SPLIT_K": 1}) == {"o": (12, 1)}


def _exp_case(n=4096, lo=-80.0, hi=88.0):
    """o = exp(x) for x across [lo, hi], and what a GPU computes: ex2 of the float32 product x log2 e."""
    x = K.Buffer("x", (n,))
    i = K.axis("i", n)
    k = K.kernel("expk", [K.output("o", (i,), kir.exp(x[i]))])
    xs = torch.linspace(lo, hi, n)
    gpu_like = torch.exp2(xs * 1.4426950408889634)          # x log2 e rounded to float32, then ex2
    return k, {"x": xs}, gpu_like


def test_the_error_model_of_exp_grows_with_its_argument():
    """Fails before: the error model gave exp 4 u at any x. ex2(x log2 e) rounds x log2 e first, which moves the
    result by |x| u relative (61 u at x = 60 on the GPU); the model's spread now grows with |x|."""
    import numpy as np
    k, ins, _ = _exp_case()
    np_in = {"x": ins["x"].double().numpy()}
    ref = np.exp(np_in["x"])
    _, sigma = kcompiler._derived_runs(k, np_in, {"o": ref})["o"]
    rel = sigma / ref
    big = np.abs(np_in["x"]) > 50
    assert float(rel[big].mean()) > 20 * 2.0 ** -24          # about (4 + |x|) u / sqrt 3: 37 u near |x| = 64
    assert float(rel[np.abs(np_in["x"]) < 1].mean()) < 4 * 2.0 ** -24


def test_a_correct_range_reduced_exp_passes_the_derived_check():
    """Fails before: exp computed as the GPU does (ex2 of the rounded x log2 e) over x in [-80, 88] was refused by
    the elementwise derived check (outside the 4 u model), though it is a correct float32 exp."""
    k, ins, out = _exp_case()
    _Check(k).check(ins, {"o": out})


def test_an_exp_off_by_10x_its_modelled_error_is_refused():
    """10x the error the model gives exp at x = 80, (4 + |x|) u relative = 840 u, planted on the correct range reduced
    exp over [-80, 88], is refused by the derived bound (637 u there with this grid and the 8 seeded runs) while the
    fixed tolerance passes it (the element sits under the floor, an eighth of the rms that exp(88) sets). The
    derived bound is lambda sigma with lambda 15.9 (8 runs, 4096 elements): about 9 times the modelled per op error,
    as for every op, so a 10x plant is near its edge by construction; at x = 80 it is 1.3x over."""
    import math
    k, ins, out = _exp_case()
    ref = torch.exp(ins["x"].double())
    at = int((ins["x"] - 80.0).abs().argmin())
    x = float(ins["x"][at])
    bad = out.double().clone()
    bad[at] = math.exp(x) * (1 + 10 * (4 + abs(x)) * 2.0 ** -24)
    assert verify.compare("o", bad.float().double().numpy(), ref.numpy(), _Check(k).tolerances({})["o"],
                          verify._floor_of(k, "o")).ok
    with pytest.raises(KernelMismatchError, match=r"outside the bound derived|worst case error of its float32 arithmetic"):
        _Check(k).check(ins, {"o": bad.float()})


def _f32(a):
    import numpy as np
    return np.asarray(a, dtype=np.float64).astype(np.float32).astype(np.float64)


def _gpu_exp_single_constant(x):
    """What tl.exp computes (up to ex2's own error): 2 ** fl32(x * fl32(log2 e)), rounded to float32."""
    import numpy as np
    return _f32(np.exp2(_f32(x * _f32(np.log2(np.e)))))


@pytest.mark.parametrize("op, lo, hi", [("exp", 44.3614, 44.60), ("sigmoid", -44.60, -44.3614)])
def test_the_term_bound_covers_exp_with_log2e_rounded_to_float32(op, lo, hi):
    """a review finding, fails before: exp as ex2(x L) with L = log2 e rounded to float32 (0.22 u low) and the product rounded
    near its worst (x log2 e just above 64), and sigmoid = 1 / (1 + that exp(-x)), are over the old term bound
    (8 u + |x| u); the bound now has |x| (u + the constant's relative error), and sigmoid its add and division."""
    import numpy as np
    from truestar.kernel import reference
    n = 1 << 14
    xb = K.Buffer("x", (n,))
    i = K.axis("i", n)
    body = kir.exp(xb[i]) if op == "exp" else kir.sigmoid(xb[i])
    tk = K.kernel("bound", [K.output("t", (i,), verify.term_error_expr(body))])
    x = _f32(np.linspace(lo, hi, n))
    if op == "exp":
        got, ref = _gpu_exp_single_constant(x), np.exp(x)
    else:
        got, ref = _f32(1.0 / _f32(1.0 + _gpu_exp_single_constant(-x))), 1.0 / (1.0 + np.exp(-x))
    t = reference.run_reference(tk, {"x": x})["t"]
    ratio = np.abs(got - ref) / t
    assert float(ratio.max()) <= 1.0, float(ratio.max())
    assert float(ratio.max()) > 0.5                     # and it is a bound of this error, not a blanket


def test_triton_exp_forms_x_log2e_from_a_two_part_constant():
    """a review finding, fails before: a float32 kernel's exp is _ts_exp (CODEGEN 22), whose argument to ex2 is x log2 e rounded
    to nearest: emulated here with exact float64 products, it equals fl32(x log2 e) and does not lean, where the single
    float32 constant leans 0.22 |x| u one way."""
    import numpy as np
    from truestar.kernel import compiler as kc, triton_backend as tb
    n = 4096
    xb = K.Buffer("x", (n,))
    i = K.axis("i", n)
    src, _ = tb.generate(K.kernel("e", [K.output("o", (i,), kir.exp(xb[i]))]), {})
    kern = src.replace(tb.HEADER, "")
    assert "_ts_exp(" in kern and "tl.exp(" not in kern
    assert int(kc.CODEGEN_VERSION) >= 22
    hi, lo = tb.LOG2E_HI, tb.LOG2E_LO
    assert _f32(hi) == hi and _f32(lo) == lo and abs(hi + lo - np.log2(np.e)) < 1e-15
    x = _f32(np.random.default_rng(0).uniform(44.3614, 44.6, 1 << 16))
    p = _f32(x * hi)
    r = x * hi - p                                       # exact in float64 (two 24 bit factors)
    q = _f32(p + _f32(x * lo + r))                       # the fma rounds once
    exact = x * np.log2(np.e)
    assert float(np.mean(q == _f32(exact))) > 0.999
    u = 2.0 ** -24
    lean_two = float(np.mean((q - exact) / exact)) / u
    lean_one = float(np.mean((p - exact) / exact)) / u
    assert abs(lean_two) < 0.01 and lean_one < -0.2       # in u of the argument, relative
