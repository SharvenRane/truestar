"""G19: a kernel whose whole float64 reference does not fit beside the program is checked with the
reference made a block at a time on its GPU (verify.check_streamed) instead of falling to the NumPy
reference (over 20 minutes for one check of the 124M GPT step). A pass there is a pass of the whole
check; a failure or a lean goes to the whole check, which decides as before."""

import os
import tempfile

import numpy as np
import pytest
import torch

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_kcache_"))

from truestar import kernel as K  # noqa: E402
from truestar.kernel import compiler, reference, verify  # noqa: E402


def _mm(n_cols=96):
    M = K.sym("M")
    x, w = K.buffer("x", (M, 48)), K.buffer("w", (48, n_cols))
    i, j, r = K.axis("i", M), K.axis("j", n_cols), K.axis("r", 48)
    return K.kernel("mm", [K.output("y", (i, j), K.reduce_sum(r, x[i, r] * w[r, j]) + 0.25)])


def _ins(rows=40, n_cols=96, seed=0, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(rows, 48, generator=g).to(dtype), "w": torch.randn(48, n_cols, generator=g).to(dtype)}


def _exact(k, ins):
    """The kernel's output computed as float32 of the float64 reference: within any tolerance."""
    ref = reference.run_reference(k, {n: v.double().numpy() for n, v in ins.items()})
    return {n: torch.from_numpy(v).float() for n, v in ref.items()}


@pytest.mark.parametrize("cap", [48 * 7, 48 * 96 * 5, 1 << 24])
@pytest.mark.parametrize("lazy", [False, True])
def test_reference_blocks_rebuild_the_reference_bitwise(cap, lazy):
    k = _mm()
    ins = _ins()
    env = reference.bind_sizes(k, {n: tuple(v.shape) for n, v in ins.items()})
    whole = reference.run_reference_torch(k, ins, "cpu")["y"]
    ev = reference.device_inputs(ins, "cpu", lazy=lazy)
    got = torch.full_like(whole, float("nan"))
    n = 0
    for sl, blk in reference.reference_blocks(k.outputs[0], ev, env, "cpu", cap, lazy=lazy):
        n += 1
        if sl is None:
            got = blk
        else:
            got[sl] = blk
    assert torch.equal(got, whole)
    assert n > 1 if cap == 48 * 7 else n >= 1
    np.testing.assert_array_equal(whole.numpy(), reference.run_reference(k, {a: v.double().numpy() for a, v in ins.items()})["y"])


@pytest.mark.parametrize("cap", [48 * 5, 1 << 24])
def test_streamed_verdicts_are_the_whole_checks(cap):
    k = _mm()
    ins = _ins()
    tol = verify.tolerance(k, {"M": 40})
    good = _exact(k, ins)
    assert verify.check_streamed(k, good, ins, "cpu", tol, cap)
    verify.check_outputs(k, "cpu", good, reference.run_reference_torch(k, ins, "cpu"), tol)   # passes
    bad = {"y": good["y"].clone()}
    bad["y"][17, 3] += 1e-2 * float(bad["y"].abs().max())
    assert not verify.check_streamed(k, bad, ins, "cpu", tol, cap)
    with pytest.raises(K.KernelMismatchError):
        verify.check_outputs(k, "cpu", bad, reference.run_reference_torch(k, ins, "cpu"), tol)
    nan = {"y": good["y"].clone()}
    nan["y"][2, 2] = float("nan")
    assert not verify.check_streamed(k, nan, ins, "cpu", tol, cap)


@pytest.mark.parametrize("cap", [48 * 5, 1 << 24])
def test_a_lean_inside_the_tolerance_is_not_passed_by_the_stream(cap):
    """Every element moved away from zero by a fraction of the tolerance: the size check
    passes, the lean test fires; the stream must not pass it (the whole check refuses it)."""
    k = _mm()
    ins = _ins(rows=200)
    tol = verify.tolerance(k, {"M": 200})
    ref = reference.run_reference_torch(k, ins, "cpu")["y"]
    leaned = {"y": (ref * (1 + 0.3 * tol)).float()}
    assert verify.compare_numpy("y", leaned["y"].double().numpy(), ref.numpy(), tol, verify.FLOOR_REDUCE).ok
    with pytest.raises(K.KernelBiasError):
        verify.check_outputs(k, "cpu", leaned, {"y": ref}, tol)
    assert not verify.check_streamed(k, leaned, ins, "cpu", tol, cap)


def _cuda_triton():
    try:
        import triton  # noqa: F401
        return torch.cuda.is_available()
    except Exception:
        return False


@pytest.mark.skipif(not _cuda_triton(), reason="needs CUDA and Triton")
def test_a_check_that_does_not_fit_whole_streams_on_the_gpu(monkeypatch):
    """Fails before G19's fix: a first call check whose whole float64 reference does not fit beside
    the program ran the NumPy reference on the CPU. Now it streams on the GPU: the NumPy reference
    never runs, and a wrong kernel is still refused."""
    def no_cpu(*a, **kw):
        raise AssertionError("the NumPy reference ran")
    monkeypatch.setattr(reference, "run_reference", no_cpu)
    monkeypatch.setenv("TRUESTAR_VERIFY_DEVICE", "gpu")
    rows, cols = 4096, 2048
    whole = 8 * (rows * 48 + 48 * cols + 5 * rows * cols)
    prev = verify.set_gpu_room(lambda nbytes, dev: nbytes < whole // 4)     # whole check too big, blocks fit
    try:
        k = _mm(cols)
        ins = {n: v.cuda() for n, v in _ins(rows, cols, seed=3).items()}
        fn = K.compile(k, "cuda")
        fn(**ins)
        assert getattr(fn, "streamed_checks", 0) == 1
        k2 = _mm(cols)
        k2 = K.kernel("mm_wrong", k2.outputs)
        fn2 = K.compile(k2, "cuda", _break={"add": lambda x_, y_: f"({x_}) + ({y_}) * 1.02"})
        with pytest.raises(AssertionError, match="NumPy reference ran"):
            fn2(**ins)      # the stream does not pass it, so the whole check runs (on the CPU here)
    finally:
        verify.set_gpu_room(prev)
