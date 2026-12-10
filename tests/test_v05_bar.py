"""05-39 kernel check bar: a planted error of 10x the measured rounding is refused in an update and in a
float32 elementwise kernel, with no correct kernel refused (docs/KERNEL_CHECK.md).

Before: a float32 elementwise output was judged by the fixed tolerance and, above ``elementwise_screen``
(4 u per node), by the derived run's lambda sigma bound. Both are far above what a correct kernel can be
off at an element of large size: an SGD momentum update planted 10x its largest rounding passed at 24 to
32 of 70 elements. Now such an output is also held to the worst case error of its own float32 arithmetic
(``verify.term_error_expr``: every rounding carried through, no independence assumed).
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from truestar import kernel as K
from truestar.kernel import compiler as kcompiler
from truestar.kernel import ir as kir
from truestar.kernel import verify
from truestar.kernel.verify import KernelMismatchError


class _Check:
    """CompiledKernel's check alone on CPU tensors (the NumPy reference), as a backend's launch would run it."""
    check = kcompiler.CompiledKernel.check
    _check_on = kcompiler.CompiledKernel._check_on
    tolerances = kcompiler.CompiledKernel.tolerances

    def __init__(self, k, backend="triton"):
        self.kernel, self.backend, self.opts = k, backend, {}
        self._chk_cfg = {"SPLIT_K": 1}


def _verdict(fn) -> str:
    try:
        fn()
        return "pass"
    except KernelMismatchError:
        return "refused"


M, N = 48, 40


def _buffers(*names):
    return [K.Buffer(n, (M, N), "float32") for n in names]


def _update():
    """p2 = p - 0.01 (0.9 v + 0.1 g): the update half of a fused SGD momentum kernel."""
    v, p, g = _buffers("v", "p", "g")
    i, j = K.axis("i", M), K.axis("j", N)
    v2 = v[i, j] * 0.9 + g[i, j] * 0.1
    return K.kernel("update", [K.output("v2", (i, j), v2), K.output("p2", (i, j), p[i, j] - v2 * 0.01)])


def _adam():
    """p2 = p - 1e-3 (m / (sqrt(s) + 1e-8) + 0.01 p): an AdamW style step (division, square root)."""
    m, s, p = _buffers("m", "s", "p")
    i, j = K.axis("i", M), K.axis("j", N)
    upd = m[i, j] / (kir.sqrt(s[i, j]) + 1e-8) + p[i, j] * 0.01
    return K.kernel("adam", [K.output("p2", (i, j), p[i, j] - upd * 1e-3)])


def _gelu_like():
    """x sigmoid(1.702 x) + exp(-x^2) y: transcendentals and a sum of two products."""
    x, y = _buffers("x", "y")
    i, j = K.axis("i", M), K.axis("j", N)
    xe = x[i, j]
    o = xe * kir.sigmoid(xe * 1.702) + kir.exp(-(xe * xe)) * y[i, j]
    return K.kernel("gelu_like", [K.output("o", (i, j), o)])


def _inputs(names, seed):
    g = torch.Generator().manual_seed(seed)
    ins = {n: torch.randn(M, N, generator=g) * 3 for n in names}
    if "s" in ins:
        ins["s"] = ins["s"].abs() + 0.1
    return ins


def _float32(kname, ins):
    """The outputs a correct float32 kernel gives (torch float32 arithmetic in the kernel's order)."""
    f32 = lambda c: torch.tensor(c, dtype=torch.float32)  # noqa: E731
    if kname == "update":
        v2 = ins["v"] * f32(0.9) + ins["g"] * f32(0.1)
        return {"v2": v2, "p2": ins["p"] - v2 * f32(0.01)}
    if kname == "adam":
        upd = ins["m"] / (torch.sqrt(ins["s"]) + f32(1e-8)) + ins["p"] * f32(0.01)
        return {"p2": ins["p"] - upd * f32(1e-3)}
    x, y = ins["x"], ins["y"]
    return {"o": x * torch.sigmoid(x * f32(1.702)) + torch.exp(-(x * x)) * y}


CASES = {"update": (_update, ("v", "p", "g")), "adam": (_adam, ("m", "s", "p")),
         "gelu_like": (_gelu_like, ("x", "y"))}


def _case(name, seed):
    build, names = CASES[name]
    k = build()
    ins = _inputs(names, seed)
    outs = _float32(name, ins)
    from truestar.kernel import reference
    refs = reference.run_reference(k, {n: t.double().numpy() for n, t in ins.items()})
    return k, ins, outs, refs


@pytest.mark.parametrize("name", sorted(CASES))
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_correct_elementwise_kernels_pass(name, seed):
    k, ins, outs, _ = _case(name, seed)
    assert verify.elementwise_bound_outputs(k), "the case must be held to the worst case bound"
    _Check(k).check(ins, outs)


def _elements(t, count=12, seed=0):
    """Elements to plant at: the largest |t| (where a relative bar is widest) and random others."""
    rng = np.random.default_rng(seed)
    top = torch.argsort(t.abs().reshape(-1), descending=True)[:count // 2]
    flat = [int(f) for f in top] + [int(f) for f in rng.integers(0, t.numel(), count - count // 2)]
    return [(f // t.shape[1], f % t.shape[1]) for f in flat]


@pytest.mark.parametrize("name", sorted(CASES))
@pytest.mark.parametrize("factor", [10])
def test_plant_of_ten_times_the_rounding_is_refused(name, factor):
    """A planted error of 10x the output's largest measured rounding, at the elements of largest size
    and at random ones, either sign: refused everywhere (before: the update passed 31 of 70 such 10x plants)."""
    k, ins, outs, refs = _case(name, 0)
    passed = []
    for o in k.outputs:
        rounding = float(np.abs(outs[o.name].double().numpy() - refs[o.name]).max())
        assert rounding > 0
        for at in _elements(outs[o.name]):
            for sgn in (1.0, -1.0):
                bad = outs[o.name].clone()
                bad[at] = float(bad[at]) + sgn * factor * rounding
                if _verdict(lambda: _Check(k).check(ins, dict(outs, **{o.name: bad}))) == "pass":
                    passed.append((o.name, at, sgn))
    assert not passed, passed


def test_correct_outputs_stay_inside_the_worst_case_bound_over_many_inputs():
    """No false refusal: the float32 outputs of 200 random inputs per case (sizes 1e-3 to 1e3) stay inside
    the worst case bound at every element."""
    worst = 0.0
    for seed in range(200):
        for name in sorted(CASES):
            build, names = CASES[name]
            k = build()
            g = torch.Generator().manual_seed(1000 + seed)
            ins = {n: torch.randn(M, N, generator=g) * float(10 ** torch.randint(-3, 4, (), generator=g))
                   for n in names}
            if "s" in ins:
                ins["s"] = ins["s"].abs() + 1e-3
            outs = _float32(name, ins)
            from truestar.kernel import reference
            np_in = {n: t.double().numpy() for n, t in ins.items()}
            refs = reference.run_reference(k, np_in)
            eb = reference.run_reference(verify.elementwise_bound_kernel(k), np_in)
            for o in verify.elementwise_bound_outputs(k):
                err = np.abs(outs[o.name].double().numpy() - refs[o.name])
                b = eb[o.name + "__eb"]
                fin = np.isfinite(refs[o.name]) & np.isfinite(b)
                worst = max(worst, float((err[fin] / np.maximum(b[fin], 1e-300)).max()))
    assert worst <= 1.0, worst


def test_other_backends_keep_their_checks():
    """The worst case bound models IEEE division and square root rounded to nearest (Triton's div_rn and
    sqrt_rn): the NumPy and Metal backends are not held to it."""
    k, ins, outs, refs = _case("update", 0)
    rounding = float(np.abs(outs["p2"].double().numpy() - refs["p2"]).max())
    at = _elements(outs["p2"])[0]
    bad = outs["p2"].clone()
    bad[at] = float(bad[at]) + 10 * rounding
    assert _verdict(lambda: _Check(k, "triton").check(ins, dict(outs, p2=bad))) == "refused"
    assert _verdict(lambda: _Check(k, "numba").check(ins, dict(outs, p2=bad))) == "pass"


def test_index_used_as_a_number_is_not_held():
    """An index used as a number is exact in the model but rounds in float32 above 2^24: left out."""
    x, = _buffers("x")
    i, j = K.axis("i", M), K.axis("j", N)
    k = K.kernel("pos", [K.output("o", (i, j), x[i, j] * kir.Index(j) + 1.5)])
    assert verify.elementwise_bound_outputs(k) == []
    k2 = K.kernel("mask", [K.output("o", (i, j), kir.Where(kir.Binary("lt", kir.Index(j), kir.Index(i)),
                                                           x[i, j] * 0.5, x[i, j]))])
    assert [o.name for o in verify.elementwise_bound_outputs(k2)] == ["o"]
