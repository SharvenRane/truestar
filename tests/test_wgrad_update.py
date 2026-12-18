"""The optimizer update inside the weight gradient kernel, 16 bit weight copies, and programmatic
dependent launch (docs/COMPILER.md, The update in the weight gradient epilogue; docs/TRAINING.md,
Weight copies; docs/RUNTIME.md, Programmatic dependent launch).

Kernel layer: a contraction kernel may have several outputs, each an epilogue of the same
accumulator, and computes every output's block before it stores any. Compiler: a param's update
(SGD momentum, AdamW) and the 16 bit copy of its new weight are stored by the kernel that computes
its weight gradient, at the gradient's position. Every value has the bits of the step with separate
kernels; each output is checked against float64; donated state keeps its buffers; CUDA graph replays
are bit for bit. PDL: every kernel waits for the previous grid first and launches with the
attribute, the bits unchanged.
"""

from __future__ import annotations

import copy
import os
import tempfile

import pytest
import torch
from torch import nn
from torch.export import Dim

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_kcache_"))

from truestar import ir  # noqa: E402
from truestar import kernel as K  # noqa: E402
from truestar import train as T  # noqa: E402
from truestar.compiler import runtime as R  # noqa: E402
from truestar.kernel import compiler as kcompiler  # noqa: E402
from truestar.kernel import ir as kir  # noqa: E402
from truestar.kernel import triton_backend as tb  # noqa: E402
from truestar.train.compiled import CompiledTrainStep  # noqa: E402


def _has_gpu():
    try:
        import triton  # noqa: F401
        return torch.cuda.is_available() and torch.cuda.device_count() > 0
    except Exception:
        return False


CUDA = _has_gpu()
gpu = pytest.mark.skipif(not CUDA, reason="needs CUDA and Triton")
SM90 = CUDA and torch.cuda.get_device_capability() >= (9, 0)


def _fused_weights() -> int:
    """Weights whose update joins its gradient kernel in the 3 layer steps here: all 3, or 2 with the
    linear cross entropy (ir.fused_ce.LINEAR, on by default), whose kernel computes the last
    layer's weight gradient itself, so that gradient is no stored matrix product."""
    from truestar.ir import fused_ce
    return 2 if fused_ce.LINEAR else 3


def _bits(t: torch.Tensor) -> bytes:
    return t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


# ----------------------------------------------------------------------------- the kernel layer


def _wgrad_update_kernel(m=48, n=40, k=64, dt="float32"):
    """g = x^T dy; v2 = 0.9 v + 0.1 g; p2 = p - 0.01 v2 (an SGD momentum step in the epilogue)."""
    x, dy = K.Buffer("x", (k, m), dt), K.Buffer("dy", (k, n), dt)
    v, p = K.Buffer("v", (m, n), "float32"), K.Buffer("p", (m, n), "float32")
    i, j, r = K.axis("i", m), K.axis("j", n), K.axis("r", k)
    g = kir.Reduce("sum", r, x[r, i] * dy[r, j])
    gu = kir.rnd(g, dt) if dt != "float32" else g
    v2 = v[i, j] * 0.9 + gu * 0.1
    return K.kernel("wgrad_update", [K.output("g", (i, j), g, dt), K.output("v2", (i, j), v2),
                                     K.output("p2", (i, j), p[i, j] - v2 * 0.01)])


def test_a_contraction_kernel_has_several_outputs_over_one_accumulator():
    """Before: 'contraction kernels have one output', so the update could not join its gradient."""
    ck, _, _ = kir.canonicalize(_wgrad_update_kernel())
    src, plan = tb.generate(ck, {})
    assert plan.kind == "contraction"
    assert src.count("tl.dot(") >= 1
    # the main kernel and the split K pass each store all three outputs, after every load
    for part in src.split("@triton.jit")[1:]:
        lines = [ln.strip() for ln in part.splitlines()]
        st = [q for q, ln in enumerate(lines) if ln.startswith("tl.store(p_o")]
        if not st:
            continue
        ld = [q for q, ln in enumerate(lines) if "tl.load(p_" in ln and "p_ws" not in ln]
        assert len(st) == 3, part
        epi = [q for q in ld if q > lines.index(next(ln for ln in lines if ln.startswith("if SPLIT_K == 1:")))] \
            if any(ln.startswith("if SPLIT_K == 1:") for ln in lines) else ld
        assert max(epi) < min(st), part


def test_the_fused_update_is_checked_as_the_separate_kernels_are():
    """A GPT step on the G14 refused its fused AdamW kernel (1.6e-4 against 5e-5) with bits equal to
    the separate kernels: one float64 formula recomputes the gradient, and AdamW's division by the
    root of the second moment amplifies the gradient's rounding. The check splits the kernel: the
    product alone, and the update reading the product the kernel stored. With a float64 stored
    product the two references are the whole one."""
    import numpy as np
    from truestar.kernel import reference, verify
    k = _wgrad_update_kernel()
    pk, ek, pname, bname = verify.split_product_epilogue(k)
    assert [o.name for o in pk.outputs] == ["g"] and [o.name for o in ek.outputs] == ["v2", "p2"]
    assert not any(kir.contains_reduce(o.expr) for o in ek.outputs)
    assert bname in {b.name for b in ek.inputs} and {"x", "dy"}.isdisjoint(b.name for b in ek.inputs)
    rng = np.random.default_rng(0)
    ins = {b.name: rng.standard_normal(b.shape) for b in k.inputs}
    whole = reference.run_reference(k, ins)
    g = reference.run_reference(pk, {b.name: ins[b.name] for b in pk.inputs})[pname]
    epi = reference.run_reference(ek, {b.name: (g if b.name == bname else ins[b.name]) for b in ek.inputs})
    for n in ("v2", "p2"):
        np.testing.assert_array_equal(epi[n], whole[n])
    # a kernel with one output, or one whose other output reduces on its own, is not split
    assert verify.split_product_epilogue(kir.Kernel("one", [k.outputs[0]])) is None


class _SplitCheck:
    """CompiledKernel's check alone (no compile, no launch): the float64 checks of a fused update
    kernel on CPU tensors, the NumPy reference."""
    check = kcompiler.CompiledKernel.check
    _check_on = kcompiler.CompiledKernel._check_on
    tolerances = kcompiler.CompiledKernel.tolerances

    def __init__(self, k):
        self.kernel, self.backend, self.opts = k, "triton", {}
        self._chk_cfg = {"SPLIT_K": 1}      # as the launch of a Triton contraction: its sum is judged by verify.sum_bound


def _split_case(m=48, n=40, k=256):
    """A fused SGD momentum kernel and the outputs a correct float32 kernel gives: the product summed
    in float32, the update computed in float32 from that stored product. Also the largest rounding of
    each output against float64 (the product against its float64 sum, the update against float64
    arithmetic on the stored product), the scale of the planted errors."""
    import numpy as np
    kern = _wgrad_update_kernel(m, n, k)
    kern.wgrad_update = True
    g64 = torch.Generator().manual_seed(0)
    ins = {"x": torch.randn(k, m, generator=g64), "dy": torch.randn(k, n, generator=g64),
           "v": torch.randn(m, n, generator=g64), "p": torch.randn(m, n, generator=g64)}
    g = ins["x"].t() @ ins["dy"]
    v2 = ins["v"] * 0.9 + g * 0.1
    p2 = ins["p"] - v2 * 0.01
    outs = {"g": g, "v2": v2, "p2": p2}
    d = {n_: t.double() for n_, t in ins.items()}
    g_ref = d["x"].t() @ d["dy"]
    v_ref = d["v"] * 0.9 + g.double() * 0.1
    p_ref = d["p"] - v_ref * 0.01
    rounding = {"g": float((g.double() - g_ref).abs().max()), "p2": float((p2.double() - p_ref).abs().max())}
    assert all(r > 0 for r in rounding.values()) and np.isfinite(list(rounding.values())).all()
    return kern, ins, outs, rounding


AT = (3, 5)


def _planted_at(t, size, at=AT):
    """t with ``size`` added at one element."""
    bad = t.clone()
    bad[at] += size
    return bad


def _tolerance_size(t, tol, factor=10.0, at=AT):
    """An absolute error of ``factor`` times the relative tolerance at that element: a bug, not noise."""
    return factor * tol * abs(float(t[at]))


def test_split_check_passes_a_correct_kernel():
    kern, ins, outs, _ = _split_case()
    _SplitCheck(kern).check(ins, outs)


def _product_bug_size(kern, ins, factor=10.0, at=AT):
    """``factor`` times the product's tolerance, on the scale its check measures a sum against: the
    magnitude of its terms at that element (sum of |x| |dy| over K)."""
    tol = _SplitCheck(verify_split(kern)[0]).tolerances({})["g"]
    mag = float((ins["x"][:, at[0]].abs() * ins["dy"][:, at[1]].abs()).sum())
    return factor * tol * mag


def test_split_check_refuses_a_product_error_of_bug_size():
    """(a) The product 10x its tolerance off at one element (on the scale of its sum's terms, which
    the product check measures against), the update computed from that stored product (as the
    kernel would): the product check refuses it, naming the product half."""
    from truestar.kernel.verify import KernelMismatchError
    kern, ins, outs, _ = _split_case()
    g = _planted_at(outs["g"], _product_bug_size(kern, ins))
    v2 = ins["v"] * 0.9 + g * 0.1
    with pytest.raises(KernelMismatchError, match=r":product.*output g"):
        _SplitCheck(kern).check(ins, {"g": g, "v2": v2, "p2": ins["p"] - v2 * 0.01})


def test_split_check_refuses_an_update_error_of_bug_size():
    """(b) The new param 10x its tolerance off at one element, the product correct: the update
    check refuses it, naming the update half."""
    from truestar.kernel.verify import KernelMismatchError
    kern, ins, outs, _ = _split_case()
    tol = _SplitCheck(verify_split(kern)[1]).tolerances({})["p2"]
    bad = dict(outs, p2=_planted_at(outs["p2"], _tolerance_size(outs["p2"], tol)))
    with pytest.raises(KernelMismatchError, match=r":epilogue.*output p2"):
        _SplitCheck(kern).check(ins, bad)


def verify_split(kern):
    from truestar.kernel import verify
    return verify.split_product_epilogue(kern)


def _separate_kernels(m=48, n=40, k=256):
    """The unfused pair written by hand: the gradient kernel, and the update kernel that loads it."""
    x, dy = K.Buffer("x", (k, m), "float32"), K.Buffer("dy", (k, n), "float32")
    v, p = K.Buffer("v", (m, n), "float32"), K.Buffer("p", (m, n), "float32")
    gs = K.Buffer("gs", (m, n), "float32")
    i, j, r = K.axis("i", m), K.axis("j", n), K.axis("r", k)
    grad = K.kernel("grad", [K.output("g", (i, j), kir.Reduce("sum", r, x[r, i] * dy[r, j]))])
    v2 = v[i, j] * 0.9 + gs[i, j] * 0.1
    upd = K.kernel("update", [K.output("v2", (i, j), v2), K.output("p2", (i, j), p[i, j] - v2 * 0.01)])
    return grad, upd


def test_split_check_decides_as_the_separate_kernels_do():
    """The split check is exactly as strict as the checks of the unfused gradient and update kernels:
    the same verdict for planted errors from 1x to 1000x the measured rounding, in the product and
    in the update: 1x passes, 10x and more is refused by both (the fixed tolerance was 100x the
    measured rounding and refused from 1000x)."""
    from truestar.kernel.verify import KernelMismatchError
    kern, ins, outs, r = _split_case()
    grad, upd = _separate_kernels()

    def verdict(fn):
        try:
            fn()
            return "pass"
        except KernelMismatchError:
            return "refused"
    seen = []
    for f in (1, 10, 100, 1000):
        g = _planted_at(outs["g"], f * r["g"])
        v2 = ins["v"] * 0.9 + g * 0.1
        p2 = ins["p"] - v2 * 0.01
        fused = verdict(lambda: _SplitCheck(kern).check(ins, {"g": g, "v2": v2, "p2": p2}))
        sep = verdict(lambda: (_SplitCheck(grad).check({"x": ins["x"], "dy": ins["dy"]}, {"g": g}),
                               _SplitCheck(upd).check({"v": ins["v"], "p": ins["p"], "gs": g}, {"v2": v2, "p2": p2})))
        pb = _planted_at(outs["p2"], f * r["p2"])
        fused_u = verdict(lambda: _SplitCheck(kern).check(ins, dict(outs, p2=pb)))
        sep_u = verdict(lambda: _SplitCheck(upd).check({"v": ins["v"], "p": ins["p"], "gs": outs["g"]},
                                                       {"v2": outs["v2"], "p2": pb}))
        assert (fused, fused_u) == (sep, sep_u), (f, fused, sep, fused_u, sep_u)
        seen.append((f, fused, fused_u))
    # 1x: the product passes; the update is refused exactly when the plant on top of the element's own
    # rounding is past the worst case error of its float32 arithmetic there (the largest rounding of the
    # tensor, planted at an element of smaller size, is more than a correct kernel gives at that element)
    from truestar.kernel import reference, verify
    ek = verify.elementwise_bound_kernel(verify.split_product_epilogue(kern)[1])
    pk, epi, pname, bname = verify.split_product_epilogue(kern)
    ein = {b.name: (outs["g"].double().numpy() if b.name == bname else ins[b.name].double().numpy()) for b in epi.inputs}
    eb = float(reference.run_reference(ek, ein)["p2__eb"][AT])
    ref = float(reference.run_reference(epi, ein)["p2"][AT])
    over = abs(float(_planted_at(outs["p2"], r["p2"])[AT]) - ref) > eb
    assert seen[0][1:] == ("pass", "refused" if over else "pass"), (seen, eb)
    assert all(x[1:] == ("refused", "refused") for x in seen[1:]), seen


def test_split_check_update_reads_the_stored_product_bits(monkeypatch):
    """(c) The update's reference reads the product the kernel stored, bit for bit, so nothing can
    pass between the two halves: an update computed from another product than the one stored (here
    the correct product, while the stored one is 10x its tolerance off) is refused by the update
    check on its own."""
    import numpy as np
    from truestar.kernel import reference
    from truestar.kernel.verify import KernelMismatchError
    kern, ins, outs, r = _split_case()
    seen = {}
    real = reference.run_reference

    def spy(k, inputs, *a, **kw):
        seen[k.name] = inputs
        return real(k, inputs, *a, **kw)
    monkeypatch.setattr(reference, "run_reference", spy)
    _SplitCheck(kern).check(ins, outs)
    epi = seen[kern.name + ":epilogue"]
    stored = epi["g__stored"]
    assert stored.dtype == np.float64 and np.array_equal(stored, outs["g"].double().numpy())
    assert stored.astype(np.float32).tobytes() == outs["g"].numpy().tobytes()
    # the kernel stored one product and updated with another: the update half refuses it
    g_stored = _planted_at(outs["g"], _product_bug_size(kern, ins))
    monkeypatch.setattr(reference, "run_reference", real)
    pk, ek, pname, bname = __import__("truestar.kernel.verify", fromlist=["x"]).split_product_epilogue(kern)
    part = _SplitCheck(ek)
    with pytest.raises(KernelMismatchError, match=r":epilogue"):
        part.check({"v": ins["v"], "p": ins["p"], bname: g_stored}, {"v2": outs["v2"], "p2": outs["p2"]})


def _cancelling_adamw_kernel(m=128, k=2048, lr=1e-4, stored=False):
    """g = x dy (not an output unless ``stored``); an AdamW first step in the epilogue: m2, v2 and the
    new param p2 = p (1 - lr wd) - lr m2_hat / (sqrt(v2_hat) + 1e-8). A step with monitor=False
    stores no gradient, so the kernel's outputs are the update's alone."""
    x, dy = K.Buffer("x", (m, k), "float32"), K.Buffer("dy", (k, m), "float32")
    mo, vo, p = (K.Buffer(s, (m, m), "float32") for s in ("mo", "vo", "p"))
    i, j, r = K.axis("i", m), K.axis("j", m), K.axis("r", k)
    g = kir.Reduce("sum", r, x[i, r] * dy[r, j])
    m2 = mo[i, j] * 0.9 + g * 0.1
    v2 = vo[i, j] * 0.999 + g * g * 0.001
    p2 = p[i, j] * (1.0 - lr * 0.01) - (m2 * 10.0) / (kir.sqrt(v2 * 1000.0) + 1e-8) * lr
    outs = [K.output("m2", (i, j), m2), K.output("v2", (i, j), v2), K.output("p2", (i, j), p2)]
    kern = K.kernel("adamw_cancel", ([K.output("g", (i, j), g)] if stored else []) + outs)
    kern.wgrad_update = True
    return kern


def _cancelling_inputs(m=128, k=2048, seed=0):
    """Inputs whose diagonal gradients cancel: dy[:, c] orthogonal to x[c, :] in float64, then
    rounded, so g[c, c] is about 2e-11 against terms summing to about 1e-3 in magnitude (condition
    near 1e7, as blocks.6.wv's [114, 166] in the A2 Llama step: 7.2e6). Its float32 sum can take
    the other sign, and AdamW's g / (|g| + eps) moves the new weight by a few percent of lr there."""
    g0 = torch.Generator().manual_seed(seed)
    x = torch.randn(m, k, generator=g0, dtype=torch.float64) * 0.02
    dy = torch.randn(k, m, generator=g0, dtype=torch.float64) * 0.001
    for c in range(m):
        dy[:, c] -= (x[c] @ dy[:, c]) / (x[c] @ x[c]) * x[c]
    return {"x": x.float(), "dy": dy.float(), "mo": torch.zeros(m, m), "vo": torch.zeros(m, m),
            "p": torch.randn(m, m, generator=g0) * 0.02}


def test_an_update_kernel_that_does_not_store_its_gradient_is_split_too():
    """Before: with no output equal to the product (monitor=False stores no gradient) there was no
    split, and the whole kernel was checked as one float64 formula: the A2 Llama step (S512 B4,
    AdamW, monitor off) was refused at blocks.6.wv (7.88e-5 against 5.5e-5) with bits equal to the
    separate kernels. Now the one product every output reads is the product half's output, and the
    epilogue references read it as a stored value: with the float64 product they are the whole."""
    import numpy as np
    from truestar.kernel import reference, verify
    k = _cancelling_adamw_kernel(m=16, k=64)
    pk, ek, pname, bname = verify.split_product_epilogue(k)
    assert pname == verify.UNSTORED_PRODUCT and pname not in {o.name for o in k.outputs}
    assert [o.name for o in pk.outputs] == [pname] and [o.name for o in ek.outputs] == ["m2", "v2", "p2"]
    assert not any(kir.contains_reduce(o.expr) for o in ek.outputs)
    assert {"x", "dy"}.isdisjoint(b.name for b in ek.inputs) and bname in {b.name for b in ek.inputs}
    rng = np.random.default_rng(0)
    ins = {b.name: rng.standard_normal(b.shape) for b in k.inputs}
    whole = reference.run_reference(k, ins)
    g = reference.run_reference(pk, {b.name: ins[b.name] for b in pk.inputs})[pname]
    epi = reference.run_reference(ek, {b.name: (g if b.name == bname else ins[b.name]) for b in ek.inputs})
    for n in ("m2", "v2", "p2"):
        np.testing.assert_array_equal(epi[n], whole[n])
    # two different products among the outputs: no split
    x, w = K.Buffer("x", (8, 16), "float32"), K.Buffer("w", (16, 4), "float32")
    i, j, r, s = K.axis("i", 8), K.axis("j", 4), K.axis("r", 16), K.axis("s", 16)
    two = K.kernel("two", [K.output("a", (i, j), kir.Reduce("sum", r, x[i, r] * w[r, j]) * 2.0),
                           K.output("b", (i, j), kir.Reduce("sum", s, x[i, s] * x[i, s] * w[s, j]) + 1.0)])
    assert verify.split_product_epilogue(two) is None


def test_outputs_with_two_products_are_refused():
    x, w = K.Buffer("x", (8, 16), "float32"), K.Buffer("w", (16, 4), "float32")
    i, j, r, s = K.axis("i", 8), K.axis("j", 4), K.axis("r", 16), K.axis("s", 16)
    a = kir.Reduce("sum", r, x[i, r] * w[r, j])
    b = kir.Reduce("sum", s, x[i, s] * x[i, s] * w[s, j])
    k = K.kernel("two", [K.output("a", (i, j), a), K.output("b", (i, j), b)])
    with pytest.raises(tb.Unschedulable):
        tb.plan(kir.canonicalize(k)[0])


@pytest.mark.parametrize("dt", ["float32", "bfloat16"])
def test_several_output_contraction_matches_float64_on_the_cpu(dt):
    k = _wgrad_update_kernel(dt=dt)
    ck = K.compile(k, "cpu", tune=False)
    g0 = torch.Generator().manual_seed(0)
    ins = {"x": torch.randn(64, 48, generator=g0), "dy": torch.randn(64, 40, generator=g0),
           "v": torch.randn(48, 40, generator=g0), "p": torch.randn(48, 40, generator=g0)}
    ins = {n: (t.to(getattr(torch, dt)) if n in ("x", "dy") else t) for n, t in ins.items()}
    out = ck(**ins)
    g = (ins["x"].double().T @ ins["dy"].double())
    gr = g.to(getattr(torch, dt)).double()
    v2 = ins["v"].double() * 0.9 + gr * 0.1
    tol = 2e-2 if dt == "bfloat16" else 2e-6
    assert torch.allclose(out["v2"].double(), v2, rtol=tol, atol=tol)
    assert torch.allclose(out["p2"].double(), ins["p"].double() - v2 * 0.01, rtol=tol, atol=tol)


# ----------------------------------------------------------------------------- the compiled step


def _mlp():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 10)).eval()


OPTS = {"sgd": lambda: T.SGD(1e-2, momentum=0.9), "adamw": lambda: T.AdamW(1e-2, weight_decay=0.01)}


def _step(opt, **kw):
    model = _mlp()
    prog = ir.import_module(copy.deepcopy(model), (torch.randn(2, 32),), dynamic_shapes=({0: Dim("B", max=128)},))
    return T.build_train_step(prog, T.CrossEntropy(), OPTS[opt](), params=model, **kw)


def _batch(n=16, seed=1, device="cpu"):
    g0 = torch.Generator().manual_seed(seed)
    return torch.randn(n, 32, generator=g0).to(device), torch.randint(0, 10, (n,), generator=g0).to(device)


def _wgrad_steps(cp):
    return [s for _, s in cp.plan.all_steps()
            if getattr(getattr(s, "ck", None), "kernel", None) is not None
            and getattr(s.ck.kernel, "wgrad_update", False)]


def _run(cs, steps, device, lr=1e-2):
    outs = []
    for q in range(steps):
        x, y = _batch(seed=q, device=device)
        outs.append([_bits(t) for t in cs(x, y, lr=lr)])
    return outs, {n: _bits(t) for n, t in cs.carried_state().items()}


@pytest.mark.parametrize("opt", ["sgd", "adamw"])
@pytest.mark.parametrize("amp", [None, "bfloat16"])
def test_the_cpu_backend_never_fuses_where_the_bits_would_change(opt, amp, monkeypatch):
    """The CPU loops mix float32 loads with float64 sums, so an update inside the product would see
    the gradient in float64 (measured: other first moments from the second AdamW step). Refused."""
    pol = T.AutocastPolicy.cuda(torch.bfloat16) if amp else None
    monkeypatch.setattr("truestar.compiler.lower.MULTI_OUTPUT", "all")
    monkeypatch.setattr("truestar.compiler.lower.WGRAD_UPDATE", "0")
    off = CompiledTrainStep(_step(opt, amp=pol), "cpu", "float32")
    monkeypatch.setattr("truestar.compiler.lower.WGRAD_UPDATE", "1")
    on = CompiledTrainStep(_step(opt, amp=pol), "cpu", "float32", verify="all")
    assert _wgrad_steps(on.cp) == []
    assert _run(off, 3, "cpu") == _run(on, 3, "cpu")


@pytest.mark.parametrize("opt", ["sgd", "adamw"])
def test_weight_copies_replace_the_forward_casts_with_the_same_bits(opt):
    """weight_copies=True: the forward reads the carried bfloat16 copy, the step writes the next one
    from the new weight. Same bits as the step that casts, every call checked."""
    amp = T.AutocastPolicy.cuda(torch.bfloat16)
    base_step, st = _step(opt, amp=amp, weight_copies=False), _step(opt, amp=amp, weight_copies=True)
    assert base_step.weight_copies == {} and sorted(st.weight_copies) == sorted(st.param_names)
    assert all(st.initial[c].dtype == torch.bfloat16 for c in st.weight_copies.values())
    trained = set(st.param_names)
    assert not any(n.op == "cast" and n.inputs[0].name in trained for n in st.program.nodes)
    a, sa = _run(CompiledTrainStep(base_step, "cpu"), 3, "cpu")
    on = CompiledTrainStep(st, "cpu", verify="all")
    b, sb = _run(on, 3, "cpu")
    assert a == b and all(sb[n] == v for n, v in sa.items())
    for n, c in st.weight_copies.items():
        assert _bits(on.state[c]) == _bits(on.state[n].to(torch.bfloat16)), n


@pytest.mark.parametrize("opt", ["sgd", "adamw"])
def test_each_copy_kernel_offers_the_old_copy_and_the_cpu_keeps_its_buffers_apart(opt):
    """Every kernel that stores a new 16 bit weight copy names the old copy it replaces
    (KernelStep.copy_slots, the lowering's offer to the planner). In place writes are a CUDA rule
    (memory.schedule), so on the CPU no copy takes the old buffer (Schedule.into stays empty) and
    the bits are those of the step that casts, every call checked. The CUDA side, where the copies
    do keep their buffers, is test_gpu_weight_copies_stay_put_so_the_graph_copies_none_back."""
    amp = T.AutocastPolicy.cuda(torch.bfloat16)
    st = _step(opt, amp=amp, weight_copies=True)
    on = CompiledTrainStep(st, "cpu", verify="all")
    names = dict(zip(on.cp.plan.in_slots, on.names))
    offered = {names[s] for stp in on.cp.plan.steps for s in getattr(stp, "copy_slots", {}).values()}
    assert offered == set(st.weight_copies.values())
    assert on.cp.plan.schedule.into == {}
    a, sa = _run(CompiledTrainStep(_step(opt, amp=amp, weight_copies=False), "cpu"), 3, "cpu")
    b, sb = _run(on, 3, "cpu")
    assert a == b and all(sb[n] == v for n, v in sa.items())


def _encoder_step(amp):
    torch.manual_seed(0)
    model = nn.TransformerEncoderLayer(64, 4, 128, dropout=0.0, batch_first=True).eval()
    prog = ir.import_module(copy.deepcopy(model), (torch.randn(2, 16, 64),),
                            dynamic_shapes=({0: Dim("B", max=64)},))
    return T.build_train_step(prog, T.MSE(), T.AdamW(1e-3, weight_decay=0.01), params=model, amp=amp)


def test_a_copy_of_a_weight_accepted_by_its_derived_bound_is_held_to_its_bits():
    """AdamW on an attention key bias: its gradient is zero in exact arithmetic, so from the second
    step the new bias is far from float64 in any correct execution and is accepted by the bound
    derived from the program, not by its fixed bar. Its 16 bit copy is then held to the rounding of
    that accepted weight, bit for bit (2026-12-08: before, the copy was judged against float64 alone
    and refused, so the encoder step with copies on failed its second checked call)."""
    amp = T.AutocastPolicy(torch.bfloat16)
    st = _encoder_step(amp)
    assert st.weight_copies
    cs = CompiledTrainStep(st, "cpu", verify="all")
    g = torch.Generator().manual_seed(1)
    for _ in range(3):
        cs(torch.randn(4, 16, 64, generator=g), torch.randn(4, 16, 64, generator=g), lr=1e-3)
    assert any(r.get("copy_of") == "self_attn.in_proj_bias_new" for r in cs.cp.derived_accepts)


@pytest.mark.parametrize("off", [0.01, 0.03])
def test_a_copy_1_or_3_percent_off_its_accepted_weight_is_refused(off):
    """The 1% and 3% wrong output sweep for the rule above: the key bias copy scaled by 1 + off
    after a correct first step is refused on the second, where its weight is accepted by the
    derived bound (and its fixed bar alone would let a 1% error through)."""
    from truestar.compiler import ProgramMismatchError
    amp = T.AutocastPolicy(torch.bfloat16)
    cs = CompiledTrainStep(_encoder_step(amp), "cpu", verify="all")
    names = [v.name for v in cs.cp.program.outputs]
    k = names.index("self_attn.in_proj_bias_lowp_new")
    plan = cs.cp.plan
    real = plan.run
    calls = []

    def run(args, rt, own=False):
        outs = real(args, rt, own=own)
        calls.append(1)
        if len(calls) == 2:
            outs[k] = (outs[k].float() * (1.0 + off)).to(outs[k].dtype)
        return outs

    plan.run = run
    g = torch.Generator().manual_seed(1)
    x, y = torch.randn(4, 16, 64, generator=g), torch.randn(4, 16, 64, generator=g)
    cs(x, y, lr=1e-3)
    x, y = torch.randn(4, 16, 64, generator=g), torch.randn(4, 16, 64, generator=g)
    with pytest.raises(ProgramMismatchError, match="rounding .to nearest even.") as e:
        cs(x, y, lr=1e-3)
    assert e.value.value == "self_attn.in_proj_bias_lowp_new"


def test_exact_copy_counts_every_wrong_bit():
    full = torch.tensor([1.0, 1.00390625, 1.01171875, -0.0, 0.0, 3.4e38, float("inf"), float("nan"), 1e-40])
    good = full.to(torch.bfloat16)          # both ties (1 + 2^-8, 1 + 3 * 2^-8) go to even
    assert R._exact_copy(good, full) == 0
    for k in range(len(full) - 2):
        bad = good.clone()
        bad.view(torch.int16)[k] ^= 1       # one unit in the last place
        assert R._exact_copy(bad, full) == 1, k
    signed = good.clone()
    signed[4] = -0.0                        # the sign of zero counts
    assert R._exact_copy(signed, full) == 1
    nan = good.clone()
    nan[0] = float("nan")
    assert R._exact_copy(nan, full) == 1
    assert R._exact_copy(good, full.double()) > 0
    assert R._exact_copy(torch.empty(0, dtype=torch.bfloat16), torch.empty(0)) == 0
    assert R._exact_copy(torch.tensor(1.5, dtype=torch.bfloat16), torch.tensor(1.5)) == 0


def test_a_copy_one_bfloat16_step_off_is_refused(monkeypatch):
    """A cast rule 2^-7 off for the copies only: under the 16 bit region bar, refused by the bits."""
    from truestar.compiler import ProgramMismatchError, lower
    real = lower.RULES["cast"]

    def bad_cast(L, node):
        lv = real(L, node)
        if node.source == R.WEIGHT_COPY_SOURCE:
            fn = lv.fn
            lv.fn = lambda idx, lo: fn(idx, lo) * (1.0 + 2.0 ** -7)
        return lv

    monkeypatch.setitem(lower.RULES, "cast", bad_cast)
    amp = T.AutocastPolicy.cuda(torch.bfloat16)
    cs = CompiledTrainStep(_step("sgd", amp=amp, weight_copies=True), "cpu")
    x, y = _batch()
    with pytest.raises(ProgramMismatchError, match="rounding .to nearest even.") as e:
        cs(x, y, lr=1e-2)
    assert e.value.value.endswith("_lowp_new")


@gpu
def test_gpu_update_that_reads_the_global_norm_keeps_its_own_kernel():
    """Clipping makes the update read the global norm, which needs every gradient first: no fusion."""
    cs = CompiledTrainStep(_step("adamw", clip_grad_norm=1.0), "cuda", "float32")
    assert _wgrad_steps(cs.cp) == []


def test_weight_copies_are_on_by_default_where_the_step_can_keep_them(monkeypatch):
    """Fails before: the default was off (TS780 seen 2026-11-29, fixed 12-01 by train/compiled.py
    _same_buffer; test_gpu_ts780_without_stray_references_the_copy_step_captures). After: the default
    (weight_copies=None) keeps copies with a mixed precision policy over float32 weights, never
    without a policy, never asked off, and TRUESTAR_WEIGHT_COPIES=0 turns the default off."""
    amp = T.AutocastPolicy.cuda(torch.bfloat16)
    on = _step("sgd", amp=amp)
    assert on.weight_copies and sorted(on.weight_copies) == sorted(on.param_names)
    assert not _step("sgd").weight_copies
    assert not _step("sgd", amp=amp, weight_copies=False).weight_copies
    assert T.step.weight_copies_auto(amp) and not T.step.weight_copies_auto(None)
    assert not T.step.weight_copies_auto(T.AutocastPolicy.cuda(torch.float16))
    assert not T.step.weight_copies_auto(amp, param_group=True) and not T.step.weight_copies_auto(amp, sr=True)
    assert not T.step.weight_copies_auto(amp, data_parallel=True)
    monkeypatch.setenv("TRUESTAR_WEIGHT_COPIES", "0")
    assert not _step("sgd", amp=amp).weight_copies and _step("sgd", amp=amp, weight_copies=True).weight_copies


def test_checkpoint_without_weight_copies_is_refused_with_a_clear_code(monkeypatch):
    from truestar.data.errors import DataError
    amp = T.AutocastPolicy.cuda(torch.bfloat16)
    monkeypatch.setattr("truestar.compiler.lower.MULTI_OUTPUT", "all")
    old = T.Trainer(_step("sgd", amp=amp, weight_copies=False))
    blob = old.checkpoint_bytes()
    new = T.Trainer(_step("sgd", amp=amp, weight_copies=True))
    with pytest.raises(DataError, match="without 16 bit weight copies") as e:
        new.load(blob)
    assert e.value.code == "TS1388"
    # the same layout loads
    new.load(new.checkpoint_bytes())


# ----------------------------------------------------------------------------- on the GPU


@gpu
@pytest.mark.parametrize("opt", ["sgd", "adamw"])
@pytest.mark.parametrize("amp", [None, "bfloat16"])
def test_gpu_update_in_the_gradient_kernel_same_bits_graph_and_buffers(opt, amp, monkeypatch):
    """CUDA: same bits as separate kernels (and without copies), plain and replayed from a CUDA
    graph; every carried value the unfused step writes in place still is; every call checked."""
    torch.backends.cuda.matmul.allow_tf32 = False
    pol = T.AutocastPolicy.cuda(torch.bfloat16) if amp else None
    # the monitor's row reductions folded into this kernel sum in another order (a bits change of
    # the gradient norm alone, tests/test_monitor_rowfold.py): the update is compared without them
    monkeypatch.setenv("TRUESTAR_ROWFOLD", "0")
    monkeypatch.setattr("truestar.compiler.lower.WGRAD_UPDATE", "0")
    off = CompiledTrainStep(_step(opt, amp=pol), "cuda", "float32")
    monkeypatch.setattr("truestar.compiler.lower.WGRAD_UPDATE", "1")
    on = CompiledTrainStep(_step(opt, amp=pol), "cuda", "float32", verify="all")
    graph = CompiledTrainStep(_step(opt, amp=pol), "cuda", "float32", graph=True, warmup=2)
    assert len(_wgrad_steps(on.cp)) == _fused_weights()
    assert on.cp.num_kernels < off.cp.num_kernels
    a, sa = _run(off, 5, "cuda")
    b, sb = _run(on, 5, "cuda")
    c, sc = _run(graph, 5, "cuda")
    assert a == b == c
    for n, v in sa.items():
        assert sb[n] == v == sc[n], n
    assert off._aliased - on._aliased == set()
    assert graph._g is not None and len(graph.copied_back) <= len(off.copied_back) + 2


@gpu
def test_gpu_weight_copy_is_stored_by_the_gradient_kernel():
    torch.backends.cuda.matmul.allow_tf32 = False
    amp = T.AutocastPolicy.cuda(torch.bfloat16)
    base = CompiledTrainStep(_step("sgd", amp=amp, weight_copies=False), "cuda")
    on = CompiledTrainStep(_step("sgd", amp=amp, weight_copies=True), "cuda", verify="all")
    assert [len(s.outs) for s in _wgrad_steps(on.cp)] == [len(s.outs) + 1 for s in _wgrad_steps(base.cp)]
    for q in range(4):
        x, y = _batch(seed=q, device="cuda")
        a, b = base(x, y, lr=1e-2), on(x, y, lr=1e-2)
        assert [_bits(t) for t in a] == [_bits(t) for t in b], q
        sa, sb = base.carried_state(), on.carried_state()
        assert [n for n in sa if _bits(sa[n]) != _bits(sb[n])] == [], q


@gpu
@pytest.mark.parametrize("opt", ["sgd", "adamw"])
def test_gpu_weight_copies_stay_put_so_the_graph_copies_none_back(opt):
    """CUDA: each new weight copy takes the old copy's buffer, so a captured step holds no copy back
    for any copy (each held value is a memcpy node, a barrier of the branched replay). Same bits as
    the step that casts, plain and replayed."""
    torch.backends.cuda.matmul.allow_tf32 = False
    amp = T.AutocastPolicy.cuda(torch.bfloat16)
    st = _step(opt, amp=amp, weight_copies=True)
    plain = CompiledTrainStep(st, "cuda", verify="all")
    graph = CompiledTrainStep(_step(opt, amp=amp, weight_copies=True), "cuda", graph=True, warmup=2)
    base = CompiledTrainStep(_step(opt, amp=amp, weight_copies=False), "cuda")
    a, sa = _run(base, 5, "cuda")
    b, sb = _run(plain, 5, "cuda")
    c, sc = _run(graph, 5, "cuda")
    assert a == b == c
    for n, v in sa.items():
        assert sb[n] == v == sc[n], n
    copies = set(st.weight_copies.values())
    assert copies <= plain._aliased
    assert graph._g is not None and not copies & set(graph.copied_back)


@gpu
@pytest.mark.skipif(not SM90, reason="programmatic dependent launch needs sm_90 or newer")
def test_pdl_kernels_wait_first_and_keep_the_bits(monkeypatch):
    """kernel.compiler.PDL on: every generated kernel's first statement is the grid dependency wait and it
    launches with launch_pdl; a training step plain and from a CUDA graph has the bits of plain
    launches. Before: no wait, no attribute."""
    torch.backends.cuda.matmul.allow_tf32 = False
    ck, _, _ = kir.canonicalize(_wgrad_update_kernel())
    src, _ = tb.generate(ck, {"pdl": True})
    for part in src.split("@triton.jit")[1:]:
        lines = [ln.strip() for ln in part.splitlines() if ln.strip()]
        if lines[0].startswith("def kern"):
            assert lines[1] == "ts_gdc_wait()", part
    assert "ts_gdc_wait" not in tb.generate(ck, {})[0]
    pol = T.AutocastPolicy.cuda(torch.bfloat16)
    monkeypatch.setattr("truestar.kernel.compiler.PDL", False)
    plain = CompiledTrainStep(_step("adamw", amp=pol), "cuda", graph=True, warmup=2)
    monkeypatch.setattr("truestar.kernel.compiler.PDL", True)
    assert kcompiler.pdl_enabled()
    checked = CompiledTrainStep(_step("adamw", amp=pol), "cuda", verify="all")   # no graph: checks read back
    pdl = CompiledTrainStep(_step("adamw", amp=pol), "cuda", graph=True, warmup=2)
    steps = [s for _, s in pdl.cp.plan.all_steps() if getattr(s, "ck", None) is not None
             and getattr(s.ck, "art", None) is not None and s.ck.art.backend == "triton"]
    assert steps and all(s.ck.opts.get("pdl") for s in steps)
    assert all(getattr(s.ck.art.module, "TS_PDL", False) for s in steps if s.ck.art.module is not None)
    a, sa = _run(plain, 6, "cuda")
    b, sb = _run(pdl, 6, "cuda")
    c, sc = _run(checked, 6, "cuda")
    assert a == b == c and sa == sb == sc and pdl._g is not None


def _pdl_probe_kernels():
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import gdc_launch_dependents, gdc_wait

    @triton.jit
    def slow_write(p_out, p_seed, SPIN, N: tl.constexpr):
        off = tl.program_id(0) * N + tl.arange(0, N)
        v = tl.load(p_seed + off)
        gdc_launch_dependents()             # dependents may start now, long before the store
        for _ in range(SPIN):
            v = tl.sin(v) + 1.5             # in [0.5, 2.5]: never the 0 the buffer starts with
        tl.store(p_out + off, v)

    @triton.jit
    def copy(p_out, p_in, N: tl.constexpr, WAIT: tl.constexpr):
        if WAIT:
            gdc_wait()
        off = tl.program_id(0) * N + tl.arange(0, N)
        tl.store(p_out + off, tl.load(p_in + off, volatile=True))

    return slow_write, copy


@gpu
@pytest.mark.skipif(not SM90, reason="programmatic dependent launch needs sm_90 or newer")
@pytest.mark.parametrize("graph", [False, True], ids=["stream", "graph"])
def test_gpu_pdl_grids_really_overlap_and_the_wait_hides_it(graph, record_property):
    """No clock: without the wait a dependent grid reads values its predecessor has not stored yet
    when the two grids overlap; with the wait it must read every new value, on streams and graphs.
    Overlap is required for graph launches, how the compiled step runs (measured 512 of 512 stale
    on an RTX 5070 Ti). On plain stream launches it is only recorded: on Windows (WDDM) they did not
    overlap at all (0 of 512 in 6 tries, 2026-11-28), so PDL helps a step replayed from a graph."""
    slow_write, copy_k = _pdl_probe_kernels()
    n, progs = 64, 8
    seed = torch.rand(n * progs, device="cuda")
    mid, got = torch.zeros_like(seed), torch.zeros_like(seed)

    def pair(wait):
        mid.zero_()
        got.fill_(-1.0)
        slow_write[(progs,)](mid, seed, 200000, N=n, num_warps=2, enable_fp_fusion=False)
        copy_k[(progs,)](got, mid, N=n, WAIT=wait, num_warps=2, launch_pdl=True, enable_fp_fusion=False)

    stale = {}
    for wait in (False, True):
        pair(wait)                          # compiles outside the capture
        torch.cuda.synchronize()
        if graph:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                pair(wait)
        worst = 0
        for _ in range(5):
            g.replay() if graph else pair(wait)
            torch.cuda.synchronize()
            assert not bool((got == -1.0).any()) and bool((mid != 0).all())
            worst = max(worst, int((got != mid).sum()))
        stale[wait] = worst
    assert stale[True] == 0, f"the wait did not hold: {stale[True]} stale values (bits would change)"
    record_property("pdl_stale_without_wait", f"{stale[False]} of {n * progs}")
    if graph:
        assert stale[False] > 0, "NO OVERLAP: a dependent grid without the wait read no stale value, so " \
                                 "programmatic dependent launch is not in effect for graph launches here"


# ------------------------------------------------------- the fpstrict hook the fused update needs


def _cuda_plan_wgrad_heads(step):
    """The fused update heads of ``step`` lowered for CUDA on the CPU (the plan needs no GPU)."""
    from truestar.compiler import lower as LW
    from truestar.compiler.coverage_rules import lower_composites
    p = lower_composites(step.program)
    opts = LW.Options(device="cuda", dtype=str(step.amp.dtype).replace("torch.", ""), allow_tf32=False,
                      deterministic=False, mixed=True)
    table = LW.DimTable(["B"])
    plan = R.Plan(p, p.name, opts, table)
    L = plan.lowering = LW.Lowering(p, opts, table, p.name)
    L.lower_nodes(R._Builder(plan, L))
    L.fuse()
    return L.wgrad_heads


def test_without_the_fpstrict_hook_the_fused_update_stays_off(monkeypatch):
    """ptxas contracts packed float32 code on sm_100 and newer, so the fused kernel could round once
    where the separate kernels round twice: without the fpstrict stage hook (truestar/fpstrict.py)
    there is no fused update. With it, the update joins its weight gradient (the last layer's too,
    once the linear cross entropy is off)."""
    from truestar import fpstrict
    amp = T.AutocastPolicy.cuda(torch.bfloat16)
    monkeypatch.setattr(fpstrict, "install", lambda: False)
    assert _cuda_plan_wgrad_heads(_step("sgd", amp=amp)) == set()
    monkeypatch.setattr(fpstrict, "install", lambda: True)
    assert len(_cuda_plan_wgrad_heads(_step("sgd", amp=amp))) == _fused_weights() == 2
    assert len(_cuda_plan_wgrad_heads(_step("sgd", amp=amp, weight_copies=True))) == 2
    monkeypatch.setattr("truestar.ir.fused_ce.LINEAR", False)
    assert len(_cuda_plan_wgrad_heads(_step("sgd", amp=amp))) == _fused_weights() == 3




def _copies_graph_step(**kw):
    return CompiledTrainStep(_step("sgd", amp=T.AutocastPolicy.cuda(torch.bfloat16), weight_copies=True), "cuda",
                             graph=True, warmup=2, **kw)


def _in_fresh_process(name: str) -> None:
    """Run ``name`` of this module in a new Python process. Whether the plain calls write a carried
    copy in place follows reference counts (memory.sole_owner), which the tests run before in the
    same process change: in one file run on the G14 no copy was written in place (StopIteration),
    and the llama graph test passed only after the file's other GPU tests. A fresh process gives one
    answer every time."""
    import subprocess
    import sys
    here = os.path.dirname(os.path.abspath(__file__))
    code = (f"import sys; sys.path.insert(0, {here!r}); import test_wgrad_update as W; W.{name}(); "
            "print('FRESH OK')")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=900)
    if "FRESH OK" not in r.stdout:
        raise AssertionError(f"{name} in a fresh process:\n{r.stdout[-3000:]}\n{r.stderr[-6000:]}")


@gpu
def test_gpu_ts780_a_stray_reference_to_a_carried_copy_makes_capture_fail():
    _in_fresh_process("_ts780_stray_reference")


def _ts780_stray_reference():
    """TS780 made deterministic: a carried value is written over its own buffer only when the
    runtime holds its sole reference (memory.sole_owner counts references). The plain calls before
    capture write it in place; a reference held only during capture makes the capture write a new
    buffer, and capture refuses with TS780. Since 12-01 a value counts as written in place only when
    its storage is the same one (train/compiled.py _same_buffer). Since 12-08 the weight copies are
    written over the old copies too (memory.Schedule.into), so they count as in place like the
    params (before, from 12-01, they were new tensors on every call).
    The chain recording is asked for by name (branched=False): with branched replay on by default
    (TRUESTAR_BRANCHED_REPLAY, the lmtrain merge) a failed branched recording restores the state
    and records the chain again, and that chain recording captured on the L40S (BranchedReplayFallback
    then no TS780), so the refusal this test pins is asked of the chain directly."""
    from truestar.train.compiled import GraphCaptureError
    import gc
    torch.backends.cuda.matmul.allow_tf32 = False
    cs = _copies_graph_step(branched=False)
    for q in range(2):                      # the warmup plain calls
        x, y = _batch(seed=q, device="cuda")
        cs(x, y, lr=1e-2)
    copies = set(cs.step_def.weight_copies.values())
    assert copies <= cs._aliased, sorted(copies - cs._aliased)        # copies take the old buffers
    name = next(c for c in sorted(cs._aliased) if c in cs.carried)    # one written in place
    gc.collect()
    stray = cs.state[name]                  # held across the capture call only
    x, y = _batch(seed=2, device="cuda")
    with pytest.raises(GraphCaptureError, match=r"TS780.*" + name.replace(".", r"\.")):
        cs(x, y, lr=1e-2)
    del stray


@gpu
def test_gpu_ts780_without_stray_references_the_copy_step_captures():
    # TS780 fixed 12-01 (train/compiled.py _same_buffer): a copy written to a new tensor that got its
    # old block back from the caching allocator is no longer taken for an in place write
    _in_fresh_process("_ts780_clean_capture")


def _ts780_clean_capture():
    """With every stray reference collected (gc.collect() right before the capture call), the step
    with copies must capture, five times in a row. Fails deterministically today: the fail before
    test of the TS780 fix."""
    import gc
    torch.backends.cuda.matmul.allow_tf32 = False
    for _ in range(5):
        cs = _copies_graph_step()
        for q in range(2):
            x, y = _batch(seed=q, device="cuda")
            cs(x, y, lr=1e-2)
        gc.collect()
        x, y = _batch(seed=2, device="cuda")
        cs(x, y, lr=1e-2)
        assert cs._g is not None



NVDISASM = os.environ.get("TRUESTAR_NVDISASM")


@gpu
@pytest.mark.skipif(not NVDISASM or not os.path.isfile(NVDISASM), reason="needs nvdisasm (TRUESTAR_NVDISASM)")
def test_gpu_packed_float32_update_has_no_fused_multiply_add():
    """The AdamW free SGD update with its bfloat16 copy, inside the weight gradient kernel, is the
    case Triton emits as packed mul.rn.f32x2 then sub.rn.f32x2 at its 16 x 32 tile. Its launched SASS
    must hold no FFMA (ptxas 12.8 made one of each pair, one rounding instead of two, until fpstrict
    scalarized the pairs), and the step must give the bits of the step without copies (test_gpu_weight_copy_is_stored_by_the_gradient_kernel)."""
    import subprocess
    from truestar import fpstrict
    if not fpstrict.installed():
        pytest.skip("no fpstrict stage hook in this Triton: the fused update is off")
    torch.backends.cuda.matmul.allow_tf32 = False
    cs = CompiledTrainStep(_step("sgd", amp=T.AutocastPolicy.cuda(torch.bfloat16), weight_copies=True), "cuda")
    x, y = _batch(seed=0, device="cuda")
    cs(x, y, lr=1e-2)
    fused = _wgrad_steps(cs.cp)
    assert fused
    seen = 0
    for st in fused:
        for L in st.ck._fast.values():
            for cache in getattr(L.fn, "device_caches", {}).values():
                for kb in cache[0].values():
                    path = os.path.join(tempfile.mkdtemp(prefix="truestar_sass_"), "k.cubin")
                    with open(path, "wb") as f:
                        f.write(kb.asm["cubin"])
                    sass = subprocess.run([NVDISASM, "-c", path], capture_output=True, text=True, check=True).stdout
                    ffma = [ln for ln in sass.splitlines() if " FFMA " in ln]
                    assert not ffma, f"{st.name}: {len(ffma)} FFMA, e.g. {ffma[0].strip()}"
                    seen += 1
    assert seen >= len(fused)


def test_pdl_is_off_without_the_switch(monkeypatch):
    monkeypatch.setattr("truestar.kernel.compiler.PDL", False)
    assert not kcompiler.pdl_enabled()
    monkeypatch.setattr("truestar.kernel.compiler.PDL", True)
    if not SM90:
        assert not kcompiler.pdl_enabled()      # no CUDA or an older GPU: plain launches


def test_the_fused_update_does_not_depend_on_how_triton_was_first_found(tmp_path):
    """A fresh process where importlib.util.find_spec("triton") runs before Triton is imported (torch's
    has_triton does): the package's deferred fpstrict install then misses, and the gate read
    installed() and left the fused update off (the lever bench of 2026-11-29: 0 fused updates). The
    gate installs the hook itself, so the update joins its gradient and the hook is in place."""
    import importlib.util
    import subprocess
    import sys
    if importlib.util.find_spec("triton") is None:
        pytest.skip("needs Triton")
    here = os.path.dirname(os.path.abspath(__file__))
    code = ("import importlib.util, sys\n"
            f"sys.path.insert(0, {here!r})\n"
            "import truestar\n"
            "importlib.util.find_spec('triton')\n"
            "import triton\n"
            "import torch\n"
            "import test_wgrad_update as W\n"
            "from truestar import fpstrict\n"
            "n = len(W._cuda_plan_wgrad_heads(W._step('sgd', amp=W.T.AutocastPolicy.cuda(torch.bfloat16))))\n"
            "print('RESULT', n, fpstrict.installed())\n")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=dict(os.environ), timeout=600)
    line = [ln for ln in r.stdout.splitlines() if ln.startswith("RESULT")]
    assert line, r.stdout[-2000:] + r.stderr[-2000:]
    assert line[-1] == "RESULT 2 True"


@gpu
def test_gpu_an_unstored_cancelling_gradient_is_checked_as_the_separate_kernels_are(monkeypatch):
    """The fused AdamW kernel of a monitor=False step stores no gradient. Before: checked as one
    float64 formula, refused (4 of 4 seeds on an L40S, 2.1e-4 to 3.2e-4 against 5.5e-5 at a
    cancelling diagonal element) while its bits are the stored gradient kernel's, which passed.
    Now: a witness launch of the same kernel that also stores the product gives the product the
    update read (its update outputs must equal the checked launch's, bit for bit), and the two
    halves are checked as the separate kernels are."""
    torch.backends.cuda.matmul.allow_tf32 = False
    monkeypatch.setenv("TRUESTAR_VERIFY", "all")
    ins = {n: t.cuda() for n, t in _cancelling_inputs().items()}
    P = ins["x"].double() @ ins["dy"].double()
    assert float(P.diagonal().abs().median()) < 1e-9      # the premise: cancelling gradients
    unstored = K.compile(_cancelling_adamw_kernel(), "cuda", tune=False)
    a = unstored(**ins)
    assert getattr(unstored, "witness_checks", 0) == 1, getattr(unstored, "witness_error", None)
    stored = K.compile(_cancelling_adamw_kernel(stored=True), "cuda", tune=False)
    b = stored(**ins)
    for n in ("m2", "v2", "p2"):
        assert _bits(a[n]) == _bits(b[n]), n


@gpu
def test_gpu_the_witness_check_still_refuses_a_wrong_update(monkeypatch):
    """The checked launch's new param 10x its tolerance off at one element: the witness's bits differ,
    so no witness product is taken and the whole formula check refuses it; the update 10x off in
    the other outputs too (as an update computed from a wrong product would be) is refused."""
    from truestar.kernel import verify
    from truestar.kernel.verify import KernelMismatchError
    torch.backends.cuda.matmul.allow_tf32 = False
    monkeypatch.setenv("TRUESTAR_VERIFY", "all")
    ins = {n: t.cuda() for n, t in _cancelling_inputs(seed=1).items()}
    ck = K.compile(_cancelling_adamw_kernel(), "cuda", tune=False)
    outs = ck(**ins)
    tol = ck.tolerances({})["p2"]
    at = (5, 7)
    bad = dict(outs)
    bad["p2"] = _planted_at(outs["p2"], 10 * tol * abs(float(outs["p2"][at])), at)
    with pytest.raises(KernelMismatchError):
        ck.check(ins, bad)
    assert "witness bits differ" in (getattr(ck, "witness_error", None) or "")
    assert verify.split_product_epilogue(ck.kernel)[2] == verify.UNSTORED_PRODUCT


def _static_step(opt, amp, n=64):
    model = _mlp()
    prog = ir.import_module(copy.deepcopy(model), (torch.randn(n, 32),))
    return T.build_train_step(prog, T.CrossEntropy(), OPTS[opt](), params=model, amp=amp)


def _run_static(cs, steps, n=64, lr=1e-2):
    outs = []
    for q in range(steps):
        x, y = _batch(n=n, seed=q, device="cuda")
        outs.append([_bits(t) for t in cs(x, y, lr=lr)])
    return outs, {k: _bits(t) for k, t in cs.carried_state().items()}


@gpu
@pytest.mark.parametrize("opt", ["sgd", "adamw"])
def test_gpu_a_long_k_half_gradient_runs_its_update_apart_with_the_fused_bits(opt, monkeypatch):
    """PLAN_06 M9 fix (a), compiler/lower.py _wgrad_long_k: from lower.WGRAD_FUSE_MAX_K summed terms a
    16 bit weight gradient keeps its own product kernel (its own tile) and its update runs after it.
    The bits are the fused kernel's: same outputs and carried state over 4 steps, every call checked.
    A float32 product (no autocast) keeps the update in its epilogue whatever K."""
    torch.backends.cuda.matmul.allow_tf32 = False
    monkeypatch.setenv("TRUESTAR_ROWFOLD", "0")
    amp = T.AutocastPolicy.cuda(torch.bfloat16)
    monkeypatch.setattr("truestar.compiler.lower.WGRAD_FUSE_MAX_K", 0)
    fused = CompiledTrainStep(_static_step(opt, amp), "cuda", "float32", verify="all")
    assert len(_wgrad_steps(fused.cp)) == _fused_weights()
    monkeypatch.setattr("truestar.compiler.lower.WGRAD_FUSE_MAX_K", 64)        # K = 64 tokens: at the limit
    apart = CompiledTrainStep(_static_step(opt, amp), "cuda", "float32", verify="all")
    assert _wgrad_steps(apart.cp) == []
    assert _run_static(fused, 4) == _run_static(apart, 4)
    monkeypatch.setattr("truestar.compiler.lower.WGRAD_FUSE_MAX_K", 65)        # one below the limit: fused again
    assert len(_wgrad_steps(CompiledTrainStep(_static_step(opt, amp), "cuda", "float32").cp)) == _fused_weights()
    monkeypatch.setattr("truestar.compiler.lower.WGRAD_FUSE_MAX_K", 16)
    f32 = CompiledTrainStep(_static_step(opt, None), "cuda", "float32")
    assert len(_wgrad_steps(f32.cp)) == _fused_weights()
