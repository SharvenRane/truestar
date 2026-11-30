"""The GPU cap of a region check follows the device's free memory (compiler.runtime.gpu_budget_bytes)
unless TRUESTAR_VERIFY_GPU_MB fixes it."""

import pytest
import torch

from truestar.compiler import runtime as R

GiB = 2 ** 30


def _fake_card(monkeypatch, free, total, reserved, allocated):
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device=None: (free, total))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device=None: reserved)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device=None: allocated)


def test_default_cap_is_free_memory_less_the_reserve(monkeypatch):
    monkeypatch.delenv("TRUESTAR_VERIFY_GPU_MB", raising=False)
    _fake_card(monkeypatch, free=10 * GiB, total=16 * GiB, reserved=3 * GiB, allocated=1 * GiB)
    # 10 GiB free + 2 GiB cached unused - max(1 GiB, 1.6 GiB)
    assert R.gpu_budget_bytes("cuda:0") == int(12 * GiB - 1.6 * GiB)
    assert R.gpu_budget_bytes("cuda:0") > R.GPU_BUDGET_MB * 2 ** 20      # a 16 GB card is no longer held to 2 GB


def test_small_card_keeps_the_fixed_reserve_and_never_goes_negative(monkeypatch):
    monkeypatch.delenv("TRUESTAR_VERIFY_GPU_MB", raising=False)
    _fake_card(monkeypatch, free=3 * GiB, total=8 * GiB, reserved=0, allocated=0)
    assert R.gpu_budget_bytes("cuda:0") == 3 * GiB - 1 * GiB
    _fake_card(monkeypatch, free=GiB // 2, total=8 * GiB, reserved=0, allocated=0)
    assert R.gpu_budget_bytes("cuda:0") == 0


def test_env_override_is_exact(monkeypatch):
    _fake_card(monkeypatch, free=10 * GiB, total=16 * GiB, reserved=0, allocated=0)
    monkeypatch.setenv("TRUESTAR_VERIFY_GPU_MB", "2048")
    assert R.gpu_budget_bytes("cuda:0") == 2048 * 2 ** 20
    monkeypatch.setenv("TRUESTAR_VERIFY_GPU_MB", "0.5")
    assert R.gpu_budget_bytes("cuda:0") == 2 ** 19


def test_unreadable_device_falls_back_to_the_old_cap(monkeypatch):
    monkeypatch.delenv("TRUESTAR_VERIFY_GPU_MB", raising=False)

    def boom(device=None):
        raise RuntimeError("no CUDA")
    monkeypatch.setattr(torch.cuda, "mem_get_info", boom)
    assert R.gpu_budget_bytes("cuda:0") == R.GPU_BUDGET_MB * 2 ** 20
    assert R.gpu_budget_bytes() == R.GPU_BUDGET_MB * 2 ** 20


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_cap_is_below_what_the_card_has():
    free, total = torch.cuda.mem_get_info(0)
    cap = R.gpu_budget_bytes(torch.device("cuda", 0))
    assert 0 <= cap <= free + torch.cuda.memory_reserved(0) - torch.cuda.memory_allocated(0)


def _fake_peak(monkeypatch, peak, now):
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device=None: peak)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device=None: now)


def test_other_calls_may_use_free_memory_less_the_reserve(monkeypatch):
    """A call that does not write the caller's state: a check fits when it fits in what the card has
    free less the reserve, even far above the program's peak (the 4096 token attention forward)."""
    monkeypatch.delenv("TRUESTAR_VERIFY_HEADROOM_MB", raising=False)
    monkeypatch.setattr(R._ANCHOR, "peak", None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device=None: (14 * GiB, 16 * GiB))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device=None: GiB // 2)
    _fake_peak(monkeypatch, peak=768 * 2 ** 20, now=GiB // 2)
    room = int(14 * GiB - 0.1 * 16 * GiB)                 # free (unused cache 0) less 10% of 16 GiB
    assert R.gpu_room(room, "cuda:0") and not R.gpu_room(room + 1, "cuda:0")
    assert R.gpu_room(3 * GiB, "cuda:0")                 # the strict rule allowed 0.27 + 0.5 GiB


def test_training_steps_and_the_override_keep_the_strict_rule(monkeypatch):
    monkeypatch.setattr(R._ANCHOR, "peak", None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device=None: (14 * GiB, 16 * GiB))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device=None: 0)
    _fake_peak(monkeypatch, peak=GiB, now=GiB)
    monkeypatch.delenv("TRUESTAR_VERIFY_HEADROOM_MB", raising=False)
    step = max(R.GPU_HEADROOM_STATE_MB * 2 ** 20, R.GPU_HEADROOM_FRACTION * GiB)
    assert R.gpu_room(int(step), "cuda:0", tight=True) and not R.gpu_room(int(step) + 1, "cuda:0", tight=True)
    monkeypatch.setenv("TRUESTAR_VERIFY_HEADROOM_MB", "512")
    assert R.gpu_room(512 * 2 ** 20, "cuda:0") and not R.gpu_room(512 * 2 ** 20 + 1, "cuda:0")


def test_kernel_check_runs_on_the_cpu_when_the_gpu_runs_out(monkeypatch):
    """kernel.compiler: a first call check whose float64 reference runs out of GPU memory is done on
    the CPU (same math) instead of failing the call."""
    from truestar.kernel import compiler as KC
    calls = []

    def fake(self, dev, inputs, outs, env):
        calls.append(dev)
        if dev is not None:
            raise torch.cuda.OutOfMemoryError("fake")
    monkeypatch.setattr(KC.CompiledKernel, "_check_on", fake)
    monkeypatch.setattr(KC, "_reference_device", lambda i, o: "cuda:0")
    monkeypatch.setattr(KC.verify, "verify_device", lambda: "gpu")
    monkeypatch.setattr(KC.verify, "fits_gpu", lambda n, d: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    k = KC.CompiledKernel.__new__(KC.CompiledKernel)
    KC.CompiledKernel.check(k, {}, {}, env={})
    assert calls == ["cuda:0", None]
