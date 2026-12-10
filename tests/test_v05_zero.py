"""0.5 row 05-39, sub row "zero": an overflowing reference element must not set the element floor.

DONE_05_37.md, "Separate finding, not fixed": when a float64 reference element is past the largest
value of the output's 16 bit dtype (exp of 27.6 is 9.7e11, float16 stops at 65504), the output there is
an infinity that is the reference correctly rounded and passes; but the floor of every other element's
denominator was a fraction of rms(ref) over the elements with that 9.7e11 in it, so every other
element's error was divided by about 1e10 and a planted 5% wrong output passed. Each planted test here
passes the wrong output on base 76189fc8 and refuses it with the fix; each correct output passes on
both."""

import numpy as np
import pytest
import torch

from truestar.kernel import compiler, ir, reference, verify

CUDA = torch.cuda.is_available()


def _exp16(dt="float16"):
    n = ir.sym("N")
    x = ir.buffer("x", (n,), dt)
    i = ir.axis("i", n)
    return ir.kernel("exp16", [ir.output("o", [i], ir.Unary("exp", ir.Load(x, (i,))), dt)])


def _r16(a, dt):
    t = torch.as_tensor(np.asarray(a, np.float64)).to(getattr(torch, dt))
    return t.double().numpy()


def _x(dt, n=1024, hot=(17,)):
    rng = np.random.default_rng(0)
    x = rng.uniform(-2.0, 2.0, n)
    for h in hot:
        x[h] = 27.6 if dt == "float16" else 95.0     # exp past the format's largest value
    return {"x": _r16(x, dt)}


def _correct(k, inputs, dt):
    ref = reference.run_reference(k, inputs)["o"]
    with np.errstate(over="ignore"):
        return ref, _r16(ref, dt)


def _verdict(k, inputs, out, n):
    ref = reference.run_reference(k, inputs)
    tol = verify.output_tolerances(k, {"N": n})
    try:
        verify.check_outputs(k, "test", {"o": out}, ref, tol, None, False,
                             lambda: compiler._derived_runs(k, inputs, ref))
        return "pass"
    except verify.KernelBiasError:
        return "lean"
    except verify.KernelMismatchError:
        return "refused"


@pytest.mark.parametrize("hot", [(17,), (0, 500, 1023)])
@pytest.mark.parametrize("wrong", [0.05, 0.01])
def test_a_wrong_float16_exp_next_to_an_overflow_is_refused(hot, wrong):
    k = _exp16("float16")
    inputs = _x("float16", hot=hot)
    ref, good = _correct(k, inputs, "float16")
    assert all(np.isinf(good[h]) for h in hot)
    assert _verdict(k, inputs, good, 1024) == "pass"
    bad = good.copy()
    keep = np.isfinite(bad)
    bad[keep] = _r16(bad[keep] * (1 + wrong), "float16")
    assert _verdict(k, inputs, bad, 1024) == "refused"


def test_a_bfloat16_exp_past_its_range_keeps_the_old_floor():
    """bfloat16 shares float32's range: exp(95) = 1.8e41 overflows it too, and a 5% wrong output beside
    it is refused the same way."""
    k = _exp16("bfloat16")
    inputs = _x("bfloat16")
    ref, good = _correct(k, inputs, "bfloat16")
    assert np.isinf(good[17])
    assert _verdict(k, inputs, good, 1024) == "pass"
    bad = good.copy()
    keep = np.isfinite(bad)
    bad[keep] = _r16(bad[keep] * 1.05, "bfloat16")
    assert _verdict(k, inputs, bad, 1024) == "refused"


def _pair(n=4096):
    rng = np.random.default_rng(1)
    ref = rng.uniform(0.5, 2.0, n)
    ref[3] = 9.7e11
    out = ref * 1.05
    out[3] = np.inf
    return out, ref


@pytest.mark.parametrize("path", ["numpy", "torch_cpu", "chunked"] + (["torch_cuda"] if CUDA else []))
def test_every_compare_path_leaves_an_overflowed_element_out_of_the_floor(path):
    """The four compare paths (NumPy, torch on the CPU, the chunked one, torch on a GPU) refuse a 5%
    wrong float16 output beside an element whose reference overflows float16, and pass the correct one."""
    out, ref = _pair()
    good = ref.copy()
    good[3] = np.inf

    def run(o):
        if path == "numpy":
            return verify.compare_numpy("o", o, ref, 1e-3, verify.FLOOR_ELEMENTWISE, stored="float16")
        if path == "chunked":
            return verify.compare_chunked("o", torch.as_tensor(o), torch.as_tensor(ref), 1e-3,
                                          verify.FLOOR_ELEMENTWISE, chunk=1000, stored="float16")
        dev = "cuda" if path == "torch_cuda" else "cpu"
        return verify.compare_torch("o", torch.as_tensor(o, device=dev), torch.as_tensor(ref, device=dev), 1e-3,
                                    verify.FLOOR_ELEMENTWISE, stored="float16")
    assert run(good).ok
    c = run(out)
    assert not c.ok and c.error > 0.04
