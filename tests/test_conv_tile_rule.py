"""The shape rules for the convolution gradient tiles (conv_bwd.dgrad_rule, wgrad_rule, 2026-12-10): a
layer that no per layer table names takes a tile chosen by its shape class (kernel size, stride,
channel and pixel bands) instead of the one class default tile. Speed only: every tile the rules give
keeps the bits of the residue kernels (input gradient) and of the class default (weight gradient), on
the layers of resnet50 and on shapes in no table. conv_bwd.TILE_RULE off keeps the class default."""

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

# (C, O, k, stride, H): resnet50's bottleneck layers and shapes no model in the tables has
SHAPES = [(256, 64, 1, 1, 56), (64, 256, 1, 1, 56), (256, 128, 1, 1, 56), (128, 128, 3, 2, 56), (256, 512, 1, 2, 56),
          (512, 128, 1, 1, 28), (1024, 256, 1, 1, 14), (512, 2048, 1, 1, 7), (1024, 2048, 1, 2, 14),
          (96, 192, 1, 1, 40), (160, 160, 3, 1, 20), (48, 96, 3, 2, 80), (384, 96, 1, 1, 24), (72, 40, 1, 1, 33)]


def _key(C, O, k, s, H):
    return (C, O, k, k, s, H, H)


def test_the_rules_fill_only_layers_no_table_names(monkeypatch):
    monkeypatch.setattr("truestar.compiler.conv_bwd.TILE_RULE", True)
    for C, O, k, s, H in SHAPES:
        t = CB.dgrad_rule("b16", _key(C, O, k, s, H))
        assert t is None or len(t) == 8
        p = (k - 1) // 2
        OH = (H + 2 * p - k) // s + 1
        w = CB.wgrad_rule("b16", (C, O, k, k, s, OH, OH))
        assert w is None or len(w) == 7
    # a table entry still wins over the rule
    for key, t in CB.FWD_DGRAD_TILES["b16"].items():
        assert CB.fwd_dgrad_config(torch.bfloat16, False, key, key[3], key[4]) == tuple(t)
    for key, t in CB.WGRAD_CL_LAYER["b16"].items():
        assert CB.wgrad_cl_config(torch.bfloat16, False, key) == tuple(t)


def test_the_switch_off_keeps_the_class_default(monkeypatch):
    key = _key(256, 64, 1, 1, 56)
    monkeypatch.setattr("truestar.compiler.conv_bwd.TILE_RULE", True)
    on = CB.fwd_dgrad_config(torch.bfloat16, False, key, 1, 1)
    monkeypatch.setattr("truestar.compiler.conv_bwd.TILE_RULE", False)
    off = CB.fwd_dgrad_config(torch.bfloat16, False, key, 1, 1)
    assert off == tuple(CB._TILES["b16"]) + (False, False, False)
    assert on == (CB.dgrad_rule("b16", key) or off)
    wkey = (192, 64, 1, 1, 1, 56, 56)  # not a table entry (256 x 64 is an "xcl" entry now)
    assert CB.wgrad_cl_config(torch.bfloat16, False, wkey) == tuple(CB.WGRAD_CL_TILES["b16"]) + tuple(CB.WGRAD_CL_LAYOUT["b16"])


@needs_gpu
@pytest.mark.parametrize("shape", SHAPES)
def test_rule_tiles_keep_the_bits(shape, monkeypatch):
    C, O, k, s, H = shape
    p = (k - 1) // 2
    OH = (H + 2 * p - k) // s + 1
    gen = torch.Generator(device="cuda").manual_seed(C + 7 * O + H)
    x = torch.randn(4, C, H, H, device="cuda", generator=gen).to(torch.bfloat16)
    g = torch.randn(4, O, OH, OH, device="cuda", generator=gen).to(torch.bfloat16)
    w = (torch.randn(O, C, k, k, device="cuda", generator=gen) / (C * k * k) ** 0.5).to(torch.bfloat16)
    ref = CB.conv_input_grad(g, w, (H, H), s, p, 1, impl="residue")
    monkeypatch.setattr("truestar.compiler.conv_bwd.TILE_RULE", False)
    wref = CB.conv_weight_grad(x, g, (k, k), s, p, 1)
    monkeypatch.setattr("truestar.compiler.conv_bwd.TILE_RULE", True)
    for gl in (g, g.contiguous(memory_format=torch.channels_last)):
        assert torch.equal(CB.conv_input_grad(gl, w, (H, H), s, p, 1), ref)
    assert torch.equal(CB.conv_weight_grad(x, g, (k, k), s, p, 1), wref)
