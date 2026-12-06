"""The sm_75 (T4) forward attention launch must fit a T4's 64 KiB of shared memory, checked by compiling
for sm_75 without the GPU (kernel/nvaot.py, Triton's NVIDIA backend and ptxas).

Before (AWS T4, 2026-12-03): float32 head dim 128 asked for 98304 B at 64 x 32 with 4 warps (TS700 on the
first call). tests/test_t4_refusals.py forces the sm_75 rule on any GPU, but a GPU with more shared memory
than a T4 loads the launch anyway, so only a compile against the T4's limit shows the bytes.

Where it runs (R21-M6: never a silent skip): every NVIDIA GPU box (G14, PC; a CUDA torch without the compile
path FAILS here instead of skipping) and OVH venv-triton (tools/ovh_test.sh routes this file there)."""
import pytest
import torch

from truestar.kernel import nvaot

NV_OK, NV_WHY = nvaot.compile_available()
T4 = nvaot.NvTarget("sm_75", 75, "Tesla T4", 40, 64 * 1024, 15 * nvaot.GiB)


def _forward(D, dt):
    from truestar import kernel as K
    from truestar.kernel import ir as kir
    q, k, v = (kir.buffer(n, (K.sym("T"), D), dt) for n in ("q", "k", "v"))
    i, j, e, d = K.axis("i", K.sym("T")), K.axis("j", K.sym("T")), K.axis("e", D), K.axis("d", D)
    s = kir.reduce_sum(e, q[i, e] * k[j, e]) * (D ** -0.5)
    o = kir.reduce_sum(j, K.softmax_weight(s, over=j) * v[j, d])
    return kir.kernel(f"t4fit_{dt}_{D}", [kir.output("o", (i, d), o, "float32")])


NV_GPU = torch.cuda.is_available() and not getattr(torch.version, "hip", None)


def test_compile_path_present_on_an_nvidia_gpu_box():
    """A box with an NVIDIA GPU always has Triton's NVIDIA backend and ptxas: the fit test below must run."""
    if not NV_GPU:
        pytest.skip("no NVIDIA GPU: the fit test runs where the compile path is (OVH venv-triton)")
    assert NV_OK, NV_WHY


@pytest.mark.skipif(not NV_OK, reason=f"NVIDIA compile path: {NV_WHY}")
@pytest.mark.parametrize("D", [64, 128])
@pytest.mark.parametrize("dt", ["float32", "float16"])
def test_t4_forward_attention_default_fits_64k(D, dt, monkeypatch):
    monkeypatch.setitem(nvaot.TARGETS, "sm_75", T4)
    b = nvaot.build(_forward(D, dt), "sm_75", {n: (300, D) for n in "qkv"})   # TS888 when over 64 KiB
    assert b.config["BN"] <= 32 and b.config["num_stages"] == 1
    assert b.config["num_warps"] == 4
    assert all(f.shared <= T4.smem for f in b.functions), [(f.name, f.shared) for f in b.functions]
    if (dt, D) == ("float32", 128):
        # R21-M6: a margin, not an exact fit (32 x 32 with 2 warps took exactly 65536 B)
        assert (b.config["BM"], b.config["num_warps"]) == (16, 4)
        assert all(f.shared <= T4.smem - 8192 for f in b.functions), [(f.name, f.shared) for f in b.functions]
