"""sm_90: Truestar's Triton kernels take mma.sync, never wgmma (truestar/hopper_mma.py).

Before (H100, 2026-12-05): a 64 row, 4 warp tile lowered tl.dot to wgmma on sm_90 and gave other bits
than the 16 and 32 row tiles (mma.sync) of the same kernel: tests/test_t4_refusals.py
test_t4_float32_d128_tile_keeps_the_bits_of_64_rows failed there, and the policy invariant attention
tile (64 rows, 4 warps) differed from every other NVIDIA GPU. The GPU tests below run on cc 9.0 only.
"""

import os

import pytest

from truestar import hopper_mma as H

triton = pytest.importorskip("triton")


class _T:
    def __init__(self, backend, arch):
        self.backend, self.arch = backend, arch


class _Fn:
    """Stands in for a JITFunction: the wrapper reads fn.fn.__module__ and fn.device_caches."""
    def __init__(self, module, target):
        def f():
            pass
        f.__module__ = module
        self.fn = f
        self.device_caches = {0: ({}, {}, target, None, None)}


def _seen():
    calls = []

    def orig(self, key, signature, device, *rest, **kw):
        calls.append(os.environ.get(H.ENV))
        return "kernel"
    return calls, orig


@pytest.fixture
def clean_env(monkeypatch):
    monkeypatch.delenv(H.ENV, raising=False)
    monkeypatch.delenv("TRUESTAR_HOPPER_WGMMA", raising=False)


@pytest.mark.parametrize("module,arch,want", [
    ("truestar.compiler.attention_bwd", 90, "1"),
    ("truestar_kernel_triton_0123abcd", 90, "1"),
    ("ts_ozaki2_x_1", 90, "1"),
    ("truestar.compiler.attention_bwd", 89, None),
    ("truestar.compiler.attention_bwd", 120, None),
    ("torch._inductor.generated", 90, None),
    ("user_kernels", 90, None),
])
def test_only_truestar_compiles_for_sm90_see_the_switch(module, arch, want, clean_env):
    calls, orig = _seen()
    w = H.wrap(orig)
    assert w(_Fn(module, _T("cuda", arch)), "k", {}, 0, {}, None, {}, False) == "kernel"
    assert calls == [want]
    assert os.environ.get(H.ENV) is None          # put back after the compile


def test_hip_target_is_left_alone(clean_env):
    calls, orig = _seen()
    H.wrap(orig)(_Fn("truestar.x", _T("hip", 90)), "k", {}, 0)
    assert calls == [None]


def test_opt_out_keeps_tritons_choice(clean_env, monkeypatch):
    monkeypatch.setenv("TRUESTAR_HOPPER_WGMMA", "1")
    calls, orig = _seen()
    H.wrap(orig)(_Fn("truestar.x", _T("cuda", 90)), "k", {}, 0)
    assert calls == [None]


def test_held_nests_and_restores_a_users_value(monkeypatch):
    monkeypatch.setenv(H.ENV, "0")
    with H.held():
        assert os.environ[H.ENV] == "1"
        with H.held():
            assert os.environ[H.ENV] == "1"
        assert os.environ[H.ENV] == "1"
    assert os.environ[H.ENV] == "0"
    monkeypatch.delenv(H.ENV)
    with H.held():
        pass
    assert H.ENV not in os.environ


def test_wrap_is_idempotent_and_installed_with_triton():
    calls, orig = _seen()
    w = H.wrap(orig)
    assert H.wrap(w) is w
    from triton.runtime.jit import JITFunction
    assert H.install()
    assert getattr(JITFunction._do_compile, "_truestar_hopper", False)


def test_env_vars_for_keys_sm90_with_the_switch(clean_env):
    from triton.backends.compiler import GPUTarget
    assert H.ENV in H.env_vars_for(GPUTarget("cuda", 90, 32))
    assert H.ENV not in H.env_vars_for(GPUTarget("cuda", 89, 32))
    assert H.ENV not in os.environ


def test_worker_environment_follows_the_request_key(clean_env):
    H.apply_env_vars({H.ENV: "true", "OTHER": "x"})
    assert os.environ[H.ENV] == "true"
    H.apply_env_vars({"OTHER": "x"})
    assert H.ENV not in os.environ


def _cc():
    try:
        import torch
        if torch.cuda.is_available() and torch.version.hip is None:
            return torch.cuda.get_device_capability()
    except Exception:  # noqa: BLE001
        pass
    return None


hopper = pytest.mark.skipif(_cc() != (9, 0), reason="needs an sm_90 GPU (H100, H200)")

if triton is not None:
    import triton.language as tl

    @triton.jit
    def _dot_ours(a, b, c, BM: tl.constexpr, K: tl.constexpr, N: tl.constexpr):
        pid = tl.program_id(0)
        rm = pid * BM + tl.arange(0, BM)
        rk = tl.arange(0, K)
        rn = tl.arange(0, N)
        x = tl.load(a + rm[:, None] * K + rk[None, :])
        y = tl.load(b + rk[:, None] * N + rn[None, :])
        tl.store(c + rm[:, None] * N + rn[None, :], tl.dot(x, y))

    @triton.jit
    def _dot_theirs(a, b, c, BM: tl.constexpr, K: tl.constexpr, N: tl.constexpr):
        pid = tl.program_id(0)
        rm = pid * BM + tl.arange(0, BM)
        rk = tl.arange(0, K)
        rn = tl.arange(0, N)
        x = tl.load(a + rm[:, None] * K + rk[None, :])
        y = tl.load(b + rk[:, None] * N + rn[None, :])
        tl.store(c + rm[:, None] * N + rn[None, :], tl.dot(x, y))


def _run(fn, a, b, bm):
    import torch
    M, K = a.shape
    N = b.shape[1]
    c = torch.empty(M, N, device="cuda", dtype=torch.float32)
    k = fn[(M // bm,)](a, b, c, BM=bm, K=K, N=N, num_warps=4, num_stages=1, enable_fp_fusion=False)
    torch.cuda.synchronize()
    return c, k.asm["ptx"]


@hopper
def test_sm90_truestar_dot_takes_mma_sync_and_keeps_the_bits_of_smaller_tiles(monkeypatch):
    import torch
    monkeypatch.setattr(H, "PREFIXES", H.PREFIXES + (__name__,))
    # the control kernel is defined in this file too: give it a module name outside PREFIXES, as a
    # user's kernel has (before 2026-12-09 it matched __name__ as well, so it took mma.sync too and
    # the control failed on the H100)
    monkeypatch.setattr(_dot_theirs.fn, "__module__", "user_kernels")
    assert H.ours(_dot_ours) and not H.ours(_dot_theirs)
    g = torch.Generator(device="cuda").manual_seed(3)
    # values over many binades so that the instruction's alignment window shows in the bits
    a = (torch.randn(256, 64, device="cuda", generator=g) * torch.exp2(torch.randint(-6, 7, (256, 64), device="cuda", generator=g))).half()
    b = (torch.randn(64, 64, device="cuda", generator=g) * torch.exp2(torch.randint(-6, 7, (64, 64), device="cuda", generator=g))).half()
    outs = {}
    for bm in (16, 32, 64, 128):
        outs[bm], ptx = _run(_dot_ours, a, b, bm)
        assert "wgmma" not in ptx and "mma.sync" in ptx, bm
    for bm in (32, 64, 128):
        assert torch.equal(outs[bm], outs[16]), bm
    # control: a kernel of another module keeps Triton's choice on this GPU (wgmma at 64 rows), so
    # the check above is not vacuous and no foreign kernel is touched
    ctrl, ptx = _run(_dot_theirs, a, b, 64)
    assert "wgmma" in ptx, "this Triton no longer picks wgmma at 64 rows x 4 warps on sm_90"
    assert torch.allclose(ctrl, outs[16], rtol=1e-3, atol=1e-3)
