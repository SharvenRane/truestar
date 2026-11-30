"""Kernel verification on the CPU with the float64 reference in torch (docs/VERIFY_COST.md, Cold
compile and first call).

A big kernel of the CPU backend is checked by the same torch interpreter a CUDA kernel uses, run on
the CPU (threaded gathers and BLAS einsums), instead of the NumPy one: 25x faster on resnet18's
convolutions. These tests pin down that it is the same check: the same reference to float64
rounding, the same faults caught, small kernels and TRUESTAR_VERIFY_DEVICE=cpu still on NumPy, and
the Windows commit guard asked before the float64 blocks are allocated.
"""

import os
import tempfile

import numpy as np
import pytest
import torch

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_kcache_"))

from truestar import kernel as K  # noqa: E402
from truestar.kernel import compiler, reference, verify  # noqa: E402


def rnd(*shape, seed=0):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed))


def _big(scale=0.0625):
    """A contraction with an epilogue; each test passes its own scale, since a binary verified
    once in a process is not checked again (kernel/compiler.py _verified)."""
    M = K.sym("M")
    x, w = K.buffer("x", (M, 256)), K.buffer("w", (256, 128))
    i, j, r = K.axis("i", M), K.axis("j", 128), K.axis("r", 256)
    k = K.kernel("big_cpu", [K.output("y", (i, j), K.tanh(K.reduce_sum(r, x[i, r] * w[r, j]) * scale) + 0.5)])
    ins = {"x": rnd(64, 256, seed=1), "w": rnd(256, 128, seed=2)}
    assert reference.work_estimate(k, {"M": 64}) == 64 * 256 * 128 >= reference.CPU_TORCH_MIN_WORK
    return k, ins


def _conv(C=16, O=32, H=18, W=18, scale=1.0):
    """A 3x3 convolution with stride 2 and padding 1 (the shape of resnet18's downsampling layers)
    as one kernel, written as tests/test_conv_kernels.py writes it: the strided load the torch
    interpreter gathers on the CPU."""
    N = K.sym("N")
    OH, OW = (H + 2 - 3) // 2 + 1, (W + 2 - 3) // 2 + 1
    x, w = K.buffer("x", (N, C, H, W)), K.buffer("w", (O, C, 3, 3))
    n, o, i, j = K.axis("n", N), K.axis("o", O), K.axis("i", OH), K.axis("j", OW)
    c, u, v = K.axis("c", C), K.axis("u", 3), K.axis("v", 3)
    xl = K.Load(x, (n, c, K.strided([(i, 2), (u, 1)], -1), K.strided([(j, 2), (v, 1)], -1)), pad=0.0)
    e = K.reduce_sum(c, K.reduce_sum(u, K.reduce_sum(v, xl * w[o, c, u, v]))) * scale
    k = K.kernel("conv_cpu", [K.output("y", (n, o, i, j), K.relu(e))])
    ins = {"x": rnd(4, C, H, W, seed=3), "w": rnd(O, C, 3, 3, seed=4)}
    assert reference.work_estimate(k, {"N": 4}) >= reference.CPU_TORCH_MIN_WORK
    return k, ins


def test_cpu_torch_reference_equals_numpy_reference():
    for k, ins in (_big(), _conv()):
        t = reference.run_reference_torch(k, ins, torch.device("cpu"))
        n = reference.run_reference(k, {a: v.double().numpy() for a, v in ins.items()})
        for name in n:
            assert t[name].dtype == torch.float64 and t[name].device.type == "cpu"
            c = verify.compare_numpy(name, t[name].numpy(), n[name], 1e-12)
            assert c.ok, (k.name, name, c)


def test_big_cpu_kernels_are_checked_by_the_torch_reference(monkeypatch):
    """Fails on the code before: the NumPy reference checked every CPU kernel."""
    def no_numpy(*a, **kw):
        raise AssertionError("the NumPy reference ran")
    monkeypatch.delenv("TRUESTAR_VERIFY_DEVICE", raising=False)
    monkeypatch.setattr(reference, "run_reference", no_numpy)
    k, ins = _big()
    fn = K.compile(k, "cpu")
    fn(**ins)
    assert fn.verify_seconds > 0
    # a small kernel keeps the NumPy reference (cheaper than torch's per op cost)
    M = K.sym("M")
    x = K.buffer("x", (M,))
    i = K.axis("i", M)
    small = K.kernel("small_cpu", [K.output("y", (i,), K.exp(x[i]) * 0.5)])
    with pytest.raises(AssertionError, match="NumPy reference ran"):
        K.compile(small, "cpu")(x=rnd(100))
    # TRUESTAR_VERIFY_DEVICE=cpu keeps its documented meaning: always the NumPy interpreter
    monkeypatch.setenv("TRUESTAR_VERIFY_DEVICE", "cpu")
    k2 = K.kernel("big_cpu_np", [K.output("y", k.outputs[0].axes, k.outputs[0].expr * 1.5)])
    with pytest.raises(AssertionError, match="NumPy reference ran"):
        K.compile(k2, "cpu")(**ins)


def test_wrong_cpu_kernels_are_caught_by_the_torch_reference(monkeypatch):
    """A binary 1e-3 off (50x the float32 tolerance) on part of its output, and one with a NaN the
    reference does not have: both refused through the torch reference on the CPU."""
    monkeypatch.delenv("TRUESTAR_VERIFY_DEVICE", raising=False)
    used = []
    real_ref = reference.run_reference_torch

    def spy(k, inputs, device):
        used.append(torch.device(device).type)
        return real_ref(k, inputs, device)
    monkeypatch.setattr(reference, "run_reference_torch", spy)
    real = compiler.CompiledKernel._run_cpu

    def wrong(self, got, L, chk=None):
        outs = real(self, got, L) if chk is None else real(self, got, L, chk)
        for t in outs.values():
            t.view(-1)[t.numel() // 2:] *= 1.001
        return outs
    monkeypatch.setattr(compiler.CompiledKernel, "_run_cpu", wrong)
    k, ins = _big(0.03125)
    with pytest.raises(K.KernelMismatchError, match="big_cpu"):
        K.compile(k, "cpu")(**ins)
    ck, cins = _conv(scale=0.5)
    with pytest.raises(K.KernelMismatchError):
        K.compile(ck, "cpu")(**cins)

    def nan(self, got, L, chk=None):
        outs = real(self, got, L) if chk is None else real(self, got, L, chk)
        for t in outs.values():
            t.view(-1)[7] = float("nan")
        return outs
    monkeypatch.setattr(compiler.CompiledKernel, "_run_cpu", nan)
    k2 = K.kernel("big_cpu_nan", [K.output("y", k.outputs[0].axes, k.outputs[0].expr * 0.75)])
    with pytest.raises(K.KernelMismatchError, match="NaN"):
        K.compile(k2, "cpu")(**ins)
    assert used and set(used) == {"cpu"}


def test_the_host_torch_reference_asks_the_commit_guard(monkeypatch):
    """Windows out of commit memory: the float64 inputs and blocks of the host reference are asked
    for first (TS1650), as the NumPy path's copies are (tests/test_commit_guard.py)."""
    from truestar.tolerance import VerifyMemoryError
    asked = []
    monkeypatch.setattr(verify, "commit_available", lambda: (asked.append(1), 1 << 30)[1])
    monkeypatch.delenv("TRUESTAR_VERIFY_COMMIT_RESERVE_MB", raising=False)
    M = K.sym("M")
    x, w = K.buffer("x", (M, 1024)), K.buffer("w", (1024, 512))
    i, j, r = K.axis("i", M), K.axis("j", 512), K.axis("r", 1024)
    k = K.kernel("guarded", [K.output("y", (i, j), K.reduce_sum(r, x[i, r] * w[r, j]))])
    ins = {"x": rnd(1024, 1024, seed=5), "w": rnd(1024, 512, seed=6)}   # 12 MB of float64 inputs
    reference.run_reference_torch(k, ins, torch.device("cpu"))     # 1 GB left to commit: passes
    assert asked
    monkeypatch.setattr(verify, "commit_available", lambda: 780 << 20)
    with pytest.raises(VerifyMemoryError, match="TS1650"):
        reference.run_reference_torch(k, ins, torch.device("cpu"))


def test_the_chunked_host_reference_equals_the_whole(monkeypatch):
    k, ins = _conv()
    whole = reference.run_reference_torch(k, ins, torch.device("cpu"))["y"]
    monkeypatch.setattr(reference, "CHUNK_ELEMENTS", 3000)
    chunked = reference.run_reference_torch(k, ins, torch.device("cpu"))["y"]
    assert torch.equal(whole, chunked) or (whole - chunked).abs().max().item() < 1e-12
    n = reference.run_reference(k, {a: v.double().numpy() for a, v in ins.items()})["y"]
    assert np.abs(chunked.numpy() - n).max() < 1e-12


def test_a_convolution_chain_is_sized_by_its_einsum_operands(monkeypatch):
    """The nested sums of a convolution are one einsum (Evaluator._chain): the reference's biggest
    array is the gathered input (batch x in channels x pixels x taps), not the inner sum's iteration
    space with the out channels as well. Fails on the code before, which counted the latter and
    evaluated resnet18's references at batch 32 in 67 blocks each on average (1816 gathers for 27
    kernel checks)."""
    k, ins = _conv(C=16, O=64, H=34, W=34, scale=0.25)
    env = {"N": 4}
    n, c, oh, taps = 4, 16, 17 * 17, 9
    assert reference._peak_elements(k.outputs[0], env, 0) == n * c * oh * taps
    calls = []
    real = reference.TorchEvaluator.output

    def count(self, o):
        calls.append(1)
        return real(self, o)
    monkeypatch.setattr(reference.TorchEvaluator, "output", count)
    monkeypatch.setattr(reference, "CHUNK_ELEMENTS", n * c * oh * taps)   # the host chunk
    reference.run_reference_torch(k, ins, torch.device("cpu"))
    assert len(calls) == 1
