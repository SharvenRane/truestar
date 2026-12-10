"""Triton 3.9 compiles the ACROSS forward input gradient with register spills, so from Triton 3.9 the
input gradient table takes FWD_DGRAD_TILES_TRITON's entries for resnet18's across layers. The config
tests pin which table a release reads; the GPU tests run every replaced layer at its training shape on
the FWD_DGRAD_TILES entry, on the Triton 3.9 entry and on the residue kernels and require the same bits."""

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

T39 = CB.FWD_DGRAD_TILES_TRITON[(3, 9)]["b16"]


def _cfg(key):
    return CB.fwd_dgrad_config(torch.bfloat16, False, key, key[3], key[4])


def test_triton_39_and_later_read_the_triton_39_entries(monkeypatch):
    assert T39
    for rel in ((3, 9), (3, 10), (4, 0)):
        monkeypatch.setattr(CB, "_triton_release", lambda rel=rel: rel)
        for key, t in T39.items():
            assert _cfg(key) == t, (rel, key)


def test_earlier_triton_and_no_triton_read_the_base_table(monkeypatch):
    for rel in ((3, 6), (3, 8), None):
        monkeypatch.setattr(CB, "_triton_release", lambda rel=rel: rel)
        for key in T39:
            assert _cfg(key) == CB.FWD_DGRAD_TILES["b16"][key], (rel, key)


def test_triton_39_entries_drop_across_and_keep_the_table_rules():
    for key, t in T39.items():
        assert key in CB.FWD_DGRAD_TILES["b16"], "replaces an entry of the base table"
        assert len(t) == 8 and all(isinstance(v, bool) for v in t[5:])
        assert not t[6], "no ACROSS on Triton 3.9"
        assert not t[5] or key[4] == 2, "pair is for column stride 2 only"
        assert t[2] >= 16, "16 bit dots need BK >= 16 to keep the bits"


def test_the_triton_release_is_read_from_the_imported_triton():
    rel = CB._triton_release()
    if CB.triton is None:
        assert rel is None
    else:
        assert rel == tuple(int(v) for v in CB.triton.__version__.split(".")[:2])


@needs_gpu
@pytest.mark.parametrize("key", sorted(T39))
def test_triton_39_entry_keeps_the_bits(key):
    C, O, KH, KW, s, H, W = key
    p = (KH - 1) // 2
    OH = (H + 2 * p - KH) // s + 1
    gen = torch.Generator(device="cuda").manual_seed(17)
    g = torch.randn(32, O, OH, OH, device="cuda", generator=gen).to(torch.bfloat16)
    w = (torch.randn(O, C, KH, KW, device="cuda", generator=gen) / (C * KH * KW) ** 0.5).to(torch.bfloat16)
    base = CB.conv_input_grad(g, w, (H, W), s, p, 1, tiles=CB.FWD_DGRAD_TILES["b16"][key])
    t39 = CB.conv_input_grad(g, w, (H, W), s, p, 1, tiles=T39[key])
    res = CB.conv_input_grad(g, w, (H, W), s, p, 1, impl="residue")
    assert torch.equal(base, t39) and torch.equal(t39, res)
