"""The 1500 MHz batch 16 retune of the native convolution gradient tables ("t16" entries, the layers of
scripts/bench_conv_bwd.py that lost to cuDNN): each new entry is a speed choice only. The config tests
pin the chosen entries (they fail on the earlier tables); the GPU tests run every retuned layer at
batch 16 on the earlier entry and on the new one and require the same bits."""

import pytest
import torch

from truestar.compiler import conv_bwd as CB


def _has_gpu():
    try:
        import triton  # noqa: F401
    except Exception:  # noqa: BLE001
        return False
    return torch.cuda.is_available()


needs_gpu = pytest.mark.skipif(not _has_gpu(), reason="needs CUDA and Triton")

# input gradient, (tf32, layer key (C, O, KH, KW, stride, H, W)): (earlier config, new config)
DGRAD = {
    (True, (128, 128, 3, 3, 1, 28, 28)): ((64, 128, 32, 4, 3, False, False, True), (64, 64, 32, 4, 3, False, True, True)),
    (True, (256, 256, 3, 3, 1, 14, 14)): ((128, 64, 32, 4, 3, False, False, True), (64, 128, 64, 8, 3, False, True, True)),
    (True, (512, 512, 3, 3, 1, 7, 7)): ((64, 64, 64, 4, 3, False, True, True), (32, 128, 64, 4, 3, False, True, True)),
    (False, (512, 512, 3, 3, 1, 7, 7)): ((64, 64, 32, 4, 3, False, True, False), (32, 64, 64, 4, 3, False, False, True)),
}

# per tap weight gradient, layer key (C, O, KH, KW, stride, OH, OW): (earlier config, new config), float32
WGRAD_CL = {
    (128, 256, 1, 1, 2, 14, 14): ((64, 64, 16, 4, 3, False, False), (32, 128, 16, 4, 3, False, False)),
}

# gather weight gradient (the stem), float32: (earlier tiles, new tiles)
STEM = (3, 64, 7, 7, 2, 112, 112)
STEM_TILES = ((16, 64, 32, 4, 3), (16, 64, 64, 2, 3))


def test_input_grad_table_has_the_t16_entries():
    for (tf32, key), (_, new) in DGRAD.items():
        assert CB.fwd_dgrad_config(torch.float32, tf32, key, key[3], key[4]) == new, key


def test_weight_grad_tables_have_the_t16_entries():
    for key, (_, new) in WGRAD_CL.items():
        assert CB.wgrad_cl_config(torch.float32, False, key) == new, key
    assert tuple(CB.wgrad_tiles(torch.float32, False, STEM)) == STEM_TILES[1]


@needs_gpu
@pytest.mark.parametrize("tf32,key", sorted(DGRAD))
def test_input_grad_t16_entry_keeps_the_earlier_bits(tf32, key):
    C, O, KH, KW, s, H, W = key
    p = (KH - 1) // 2
    OH = (H + 2 * p - KH) // s + 1
    gen = torch.Generator(device="cuda").manual_seed(17)
    g = torch.randn(16, O, OH, OH, device="cuda", generator=gen)
    w = torch.randn(O, C, KH, KW, device="cuda", generator=gen) / (C * KH * KW) ** 0.5
    old = DGRAD[(tf32, key)][0]
    a = CB.conv_input_grad(g, w, (H, W), s, p, 1, tf32=tf32, tiles=old)
    b = CB.conv_input_grad(g, w, (H, W), s, p, 1, tf32=tf32)
    c = CB.conv_input_grad(g, w, (H, W), s, p, 1, tf32=tf32, impl="residue")
    assert torch.equal(a, b) and torch.equal(b, c)


@needs_gpu
@pytest.mark.parametrize("key", sorted(WGRAD_CL) + [STEM])
def test_weight_grad_t16_entry_keeps_the_earlier_bits(key):
    C, O, KH, KW, s, OH, OW = key
    p = (KH - 1) // 2
    H = (OH - 1) * s + KH - 2 * p + (1 if key == STEM else 0)
    gen = torch.Generator(device="cuda").manual_seed(19)
    x = torch.randn(16, C, H, H, device="cuda", generator=gen)
    g = torch.randn(16, O, OH, OW, device="cuda", generator=gen)
    new = CB.conv_weight_grad(x, g, (KH, KW), s, p, 1)
    if key == STEM:
        old = CB.conv_weight_grad(x, g, (KH, KW), s, p, 1, tiles=STEM_TILES[0] + (False,))
    else:
        img = CB.wgrad_image_blocks(torch.float32, False, key)
        old = CB.conv_weight_grad(x, g, (KH, KW), s, p, 1, cl_tiles=WGRAD_CL[key][0] + (img,))
    assert torch.equal(old, new)


def _has_triton():
    try:
        import triton  # noqa: F401
    except Exception:  # noqa: BLE001
        return False
    return True


@pytest.mark.skipif(not _has_triton(), reason="needs Triton")
@pytest.mark.parametrize("tf32,key,late", [
    (True, (512, 512, 3, 3, 1, 7, 7), 1),       # 9.4 MiB weight and 1.6 MiB cotangent copies
    (False, (512, 512, 3, 3, 1, 7, 7), 1),
    (True, (64, 64, 3, 3, 1, 56, 56), 1),       # a 12.8 MiB cotangent copy
    (True, (256, 256, 3, 3, 1, 14, 14), -1),    # 5.6 MiB of copies: the output stays first
    (False, (64, 64, 3, 3, 1, 56, 56), -1),     # the weight copy only
])
def test_input_grad_output_allocated_after_a_large_copy(tf32, key, late):
    """An input gradient whose leading layout copy fills LATE_COPY_BYTES or more of the workspace
    allocates its output after that copy is launched (the allocation's host time is hidden behind
    the copy); smaller copies keep the output first. The launches and so the bits are the same."""
    C, O, KH, KW, s, H, W = key
    p = (KH - 1) // 2
    OH = (H + 2 * p - KH) // s + 1
    g = torch.empty(16, O, OH, OH, device="meta")
    w = torch.empty(O, C, KH, KW, device="meta")
    plan = CB._dgrad_build(g, w, (H, W), (s, s), (p, p), tf32, None, None, None, "fwd")
    assert plan._layout()[2] == late


@needs_gpu
@pytest.mark.parametrize("op", ["dgrad", "wgrad"])
def test_a_repeat_call_finds_its_plan_without_building_the_key(op, monkeypatch):
    """A call with the arguments of an earlier one takes that call's plan from one lookup: no _sig key
    is built again, the bits are the same, and clearing _PLANS (as the tests that patch tables do) sends
    the next call down the full path again. A list argument (unhashable) takes the full path."""
    gen = torch.Generator(device="cuda").manual_seed(23)
    x = torch.randn(4, 64, 14, 14, device="cuda", generator=gen)
    g = torch.randn(4, 64, 14, 14, device="cuda", generator=gen)
    w = torch.randn(64, 64, 3, 3, device="cuda", generator=gen) / 24

    def call(pad=1):
        if op == "dgrad":
            return CB.conv_input_grad(g, w, (14, 14), 1, pad, 1)
        return CB.conv_weight_grad(x, g, (3, 3), 1, pad, 1)

    CB._PLANS.clear()
    a = call()
    calls = []
    real = CB._sig
    monkeypatch.setattr(CB, "_sig", lambda t: calls.append(1) or real(t))
    b = call()
    assert calls == [] and torch.equal(a, b)
    c = call(pad=[1, 1])
    assert calls == [1, 1] and torch.equal(a, c)
    CB._PLANS.clear()
    d = call()
    assert calls == [1, 1, 1, 1] and torch.equal(a, d)
    calls.clear()
    assert torch.equal(a, call()) and calls == []
