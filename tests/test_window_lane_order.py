"""A window kernel (depthwise convolution, pooling) orders its lanes along the input's unit stride dim
when the input is channels last (triton_conv._lane_orders, 2026-12-10): neighbouring lanes then read
neighbouring channels instead of elements one pixel row apart (convnext_tiny's first depthwise 7x7
reads its layer norm's channels last output: 1.35 ms against 0.33 ms for the same kernel on an NCHW
input, L40S bf16 batch 32). Each output is computed the same way in either order, so a channels last
input gives the bits of the same values in NCHW."""

import math
import os
import re
import tempfile

import pytest
import torch

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_kcache_"))

from truestar import kernel as K  # noqa: E402


def _has_gpu():
    try:
        import triton  # noqa: F401
        return torch.cuda.is_available() and torch.cuda.device_count() > 0
    except Exception:  # noqa: BLE001
        return False


needs_gpu = pytest.mark.skipif(not _has_gpu(), reason="needs CUDA and Triton")


def _depthwise(C, H, k, dtype):
    N = K.sym("N")
    x = K.buffer("x", (N, C, H, H), dtype)
    w = K.buffer("w", (C, k, k), dtype)
    b = K.buffer("b", (C,), dtype)
    n, c, i, j, u, v = (K.axis(a, s) for a, s in (("n", N), ("c", C), ("i", H), ("j", H), ("u", k), ("v", k)))
    p = (k - 1) // 2
    ld = K.Load(x, (n, c, K.strided([(i, 1), (u, 1)], -p), K.strided([(j, 1), (v, 1)], -p)), pad=0.0)
    y = K.reduce_sum(u, K.reduce_sum(v, ld * w[c, u, v])) + b[c]
    return K.kernel("dw", [K.output("y", (n, c, i, j), y, dtype=dtype)])


def _pool(C, H):
    N = K.sym("N")
    x = K.buffer("x", (N, C, H, H))
    n, c, i, j, u, v = (K.axis(a, s) for a, s in (("n", N), ("c", C), ("i", H // 2), ("j", H // 2), ("u", 3), ("v", 3)))
    ld = K.Load(x, (n, c, K.strided([(i, 2), (u, 1)], -1), K.strided([(j, 2), (v, 1)], -1)), pad=-math.inf)
    return K.kernel("pool", [K.output("y", (n, c, i, j), K.reduce_max(u, K.reduce_max(v, ld)))])


@needs_gpu
def test_the_window_source_branches_on_the_channel_stride():
    """Fails before: the lanes always ran in row major order (no branch on a stride)."""
    ck = K.compile(_depthwise(24, 14, 7, "bfloat16"), "cuda")
    src = ck.art.source
    assert re.search(r"\n\s+if st_\w+_1 == 1:\n", src) and "else:" in src, src[:3000]


@needs_gpu
@pytest.mark.parametrize("C,H,k", [(96, 56, 7), (24, 14, 7), (40, 9, 3), (3, 20, 5)])
@pytest.mark.parametrize("dtype", ["bfloat16", "float32"])
def test_channels_last_input_keeps_the_bits(C, H, k, dtype):
    tdt = getattr(torch, dtype)
    gen = torch.Generator(device="cuda").manual_seed(C * 100 + H)
    x = torch.randn(3, C, H, H, device="cuda", generator=gen).to(tdt)
    w = (torch.randn(C, k, k, device="cuda", generator=gen) / k).to(tdt)
    b = torch.randn(C, device="cuda", generator=gen).to(tdt)
    ck = K.compile(_depthwise(C, H, k, dtype), "cuda")
    y0 = ck(x=x, w=w, b=b)
    y1 = ck(x=x.contiguous(memory_format=torch.channels_last), w=w, b=b)
    assert torch.equal(y0, y1)
    want = torch.nn.functional.conv2d(x.double(), w.double()[:, None], b.double(), padding=(k - 1) // 2, groups=C)
    assert (y0.double() - want).abs().max().item() <= 0.05 * want.abs().max().item()


@needs_gpu
def test_pooling_on_a_channels_last_input_keeps_the_bits():
    gen = torch.Generator(device="cuda").manual_seed(5)
    x = torch.randn(2, 64, 18, 18, device="cuda", generator=gen)
    ck = K.compile(_pool(64, 18), "cuda")
    y0 = ck(x=x)
    y1 = ck(x=x.contiguous(memory_format=torch.channels_last))
    assert torch.equal(y0, y1)
    assert torch.equal(y0, torch.nn.functional.max_pool2d(x, 3, 2, 1))
