"""The batch 32 retune of the native convolution gradient tables (resnet18's AMP training step, and the
float32 step at batch 16): each new entry is a speed choice only. The config tests pin the chosen
entries (they fail on the earlier tables); the GPU tests run every retuned layer at its training shape
on the earlier entry and on the new one and require the same bits."""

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

# input gradient, layer key (C, O, KH, KW, stride, H, W): (earlier config, new config)
B16_DGRAD = {
    (64, 64, 3, 3, 1, 56, 56): ((64, 64, 64, 4, 4, False, True, True), (128, 64, 32, 4, 3, False, True, True)),
    (64, 128, 1, 1, 2, 56, 56): ((32, 64, 32, 4, 3, True, False, False), (128, 64, 64, 4, 2, True, False, False)),
    (128, 128, 3, 3, 1, 28, 28): ((64, 64, 64, 4, 4, False, True, True), (128, 64, 32, 4, 3, False, True, True)),
    (128, 256, 3, 3, 2, 28, 28): ((64, 64, 64, 4, 3, False, True, True), (64, 128, 32, 4, 3, False, True, True)),
    (128, 256, 1, 1, 2, 28, 28): ((32, 64, 32, 4, 3, True, False, False), (64, 128, 64, 4, 2, True, False, False)),
    (256, 512, 1, 1, 2, 14, 14): ((64, 128, 32, 4, 3, True, False, False), (64, 64, 64, 4, 2, True, False, False)),
}

F32_DGRAD = {
    (128, 256, 1, 1, 2, 28, 28): ((32, 64, 32, 4, 3, True, False, False), (32, 64, 32, 4, 4, True, False, False)),
    (256, 256, 3, 3, 1, 14, 14): ((64, 64, 32, 4, 3, False, True, True), (32, 64, 32, 4, 3, False, True, True)),
    (256, 512, 3, 3, 2, 14, 14): ((64, 64, 64, 4, 2, False, True, True), (32, 64, 16, 4, 4, False, True, True)),
    (256, 512, 1, 1, 2, 14, 14): ((64, 64, 16, 4, 3, True, False, False), (32, 64, 32, 4, 4, True, False, False)),
}

# weight gradient (per tap kernel), layer key (C, O, KH, KW, stride, OH, OW): (earlier config, new config)
B16_WGRAD = {
    (64, 128, 1, 1, 2, 28, 28): ((32, 64, 64, 4, 3, False, False), (32, 64, 32, 8, 3, True, True)),
    (128, 256, 3, 3, 2, 14, 14): ((64, 64, 64, 4, 3, True, True), (64, 64, 32, 4, 3, True, True)),
    (128, 256, 1, 1, 2, 14, 14): ((64, 128, 32, 8, 3, False, False), (64, 64, 32, 4, 3, False, False)),
    # the "xcl" entries (channels last input, resnet50): earlier = the shape rule's config
    (64, 256, 1, 1, 1, 56, 56): ((64, 64, 32, 4, 3, True, True), (64, 64, 64, 8, 3, False, True)),
    (64, 64, 1, 1, 1, 56, 56): ((64, 64, 32, 4, 3, True, True), (32, 64, 64, 8, 3, True, True)),
    (256, 64, 1, 1, 1, 56, 56): ((64, 64, 32, 4, 3, True, True), (64, 64, 64, 8, 3, True, True)),
    (256, 128, 1, 1, 1, 56, 56): ((64, 64, 32, 4, 3, True, True), (64, 64, 64, 4, 3, True, True)),
    (256, 256, 3, 3, 2, 14, 14): ((64, 64, 32, 4, 3, True, True), (128, 128, 64, 8, 3, True, True)),
    (256, 512, 1, 1, 2, 7, 7): ((64, 64, 64, 4, 3, False, False), (64, 64, 32, 8, 3, False, False)),
}

F32_WGRAD = {
    (256, 512, 1, 1, 2, 7, 7): ((64, 64, 32, 4, 3, False, False), (128, 64, 32, 4, 2, False, False)),
}


def test_bf16_input_grad_table_has_the_batch32_entries():
    for key, (_, new) in B16_DGRAD.items():
        assert CB.fwd_dgrad_config(torch.bfloat16, False, key, key[3], key[4]) == new, key


def test_f32_input_grad_table_has_the_batch16_entries():
    for key, (_, new) in F32_DGRAD.items():
        assert CB.fwd_dgrad_config(torch.float32, False, key, key[3], key[4]) == new, key


def test_bf16_weight_grad_table_has_the_batch32_entries():
    for key, (_, new) in B16_WGRAD.items():
        assert CB.wgrad_cl_config(torch.bfloat16, False, key) == new, key


def test_f32_weight_grad_table_has_the_batch16_entries():
    for key, (_, new) in F32_WGRAD.items():
        assert CB.wgrad_cl_config(torch.float32, False, key) == new, key


def _dgrad_operands(key, N, dtype, seed):
    C, O, KH, KW, s, H, W = key
    p = (KH - 1) // 2
    OH = (H + 2 * p - KH) // s + 1
    gen = torch.Generator(device="cuda").manual_seed(seed)
    g = torch.randn(N, O, OH, OH, device="cuda", generator=gen).to(dtype)
    w = (torch.randn(O, C, KH, KW, device="cuda", generator=gen) / (C * KH * KW) ** 0.5).to(dtype)
    return g, w, s, p


@needs_gpu
@pytest.mark.parametrize("key", sorted(B16_DGRAD))
def test_bf16_input_grad_batch32_entry_keeps_the_earlier_bits(key):
    g, w, s, p = _dgrad_operands(key, 32, torch.bfloat16, 11)
    old, new = B16_DGRAD[key]
    hw = key[5:]
    a = CB.conv_input_grad(g, w, hw, s, p, 1, tiles=old)
    b = CB.conv_input_grad(g, w, hw, s, p, 1)
    c = CB.conv_input_grad(g, w, hw, s, p, 1, impl="residue")
    assert torch.equal(a, b) and torch.equal(b, c)


@needs_gpu
@pytest.mark.parametrize("key", sorted(F32_DGRAD))
def test_f32_input_grad_batch16_entry_keeps_the_earlier_bits(key):
    g, w, s, p = _dgrad_operands(key, 16, torch.float32, 13)
    old = F32_DGRAD[key][0]
    hw = key[5:]
    a = CB.conv_input_grad(g, w, hw, s, p, 1, tiles=old)
    b = CB.conv_input_grad(g, w, hw, s, p, 1)
    c = CB.conv_input_grad(g, w, hw, s, p, 1, impl="residue")
    assert torch.equal(a, b) and torch.equal(b, c)


@needs_gpu
@pytest.mark.parametrize("dt,key", [(torch.bfloat16, k) for k in sorted(B16_WGRAD)] + [(torch.float32, k) for k in sorted(F32_WGRAD)])
def test_weight_grad_retuned_entry_keeps_the_earlier_bits(dt, key):
    table = B16_WGRAD if dt == torch.bfloat16 else F32_WGRAD
    N = 32 if dt == torch.bfloat16 else 16
    C, O, KH, KW, s, OH, OW = key
    p = (KH - 1) // 2
    H = (OH - 1) * s + KH - 2 * p
    gen = torch.Generator(device="cuda").manual_seed(12)
    x = torch.randn(N, C, H, H, device="cuda", generator=gen).to(dt)
    g = torch.randn(N, O, OH, OW, device="cuda", generator=gen).to(dt)
    img = CB.wgrad_image_blocks(dt, False, key)
    old = CB.conv_weight_grad(x, g, (KH, KW), s, p, 1, cl_tiles=table[key][0] + (img,))
    new = CB.conv_weight_grad(x, g, (KH, KW), s, p, 1)
    assert torch.equal(old, new)
