"""Packed sequence masks built in the program from run time offsets (2026-11-25): attention over a
packed row equals attention run on every document separately (torch SDPA, float64), values and
gradients, for several packings through one compiled program."""

import pytest
import torch
import torch.nn.functional as F

import truestar
from truestar import Tensor, nn, ops

F64 = torch.float64
H, T, D = 2, 12, 8


@truestar.native
def packed(q: Tensor[2, 12, 8, "f64"], k: Tensor[2, 12, 8, "f64"], v: Tensor[2, 12, 8, "f64"],
           offsets: Tensor["N", "i64"]) -> Tensor[2, 12, 8, "f64"]:
    ids = nn.document_ids(offsets, 12)
    return ops.attention(q, k, v, mask=nn.document_mask(ids))


@truestar.native
def packed_loss(q: Tensor[2, 12, 8, "f64"], k: Tensor[2, 12, 8, "f64"], v: Tensor[2, 12, 8, "f64"],
                offsets: Tensor["N", "i64"]) -> Tensor["f64"]:
    ids = nn.document_ids(offsets, 12)
    y = ops.attention(q, k, v, mask=nn.document_mask(ids))
    return ops.sum(y * y)


@truestar.native
def positions(offsets: Tensor["N", "i64"]) -> Tensor[12, "i64"]:
    return nn.document_positions(nn.document_ids(offsets, 12), offsets)


@truestar.native
def seg_mask(ids: Tensor[3, 12, "i64"]) -> Tensor[3, 1, 12, 12, "bool"]:
    return nn.document_mask(ids, causal=False)


def _separate(q, k, v, offsets):
    outs = []
    for a, b in zip(offsets[:-1].tolist(), offsets[1:].tolist()):
        outs.append(F.scaled_dot_product_attention(q[:, a:b], k[:, a:b], v[:, a:b], is_causal=True))
    return torch.cat(outs, dim=1)


PACKINGS = [[0, 12], [0, 5, 12], [0, 1, 4, 9, 12], [0, 3, 6, 7, 8, 12]]


def _qkv(seed):
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(H, T, D, dtype=F64, generator=g) for _ in range(3)]


@pytest.mark.parametrize("pack", PACKINGS, ids=[str(len(p) - 1) for p in PACKINGS])
def test_packed_attention_equals_per_document_attention(pack):
    q, k, v = _qkv(len(pack))
    off = torch.tensor(pack, dtype=torch.int64)
    want = _separate(q, k, v, off)
    got = packed(q, k, v, off)
    assert float((got - want).abs().max()) < 1e-14
    assert float((packed.python(q, k, v, off) - want).abs().max()) < 1e-14   # eager, same source
    qt = q.clone().requires_grad_()
    kt, vt = k.clone().requires_grad_(), v.clone().requires_grad_()
    (_separate(qt, kt, vt, off) ** 2).sum().backward()
    _, (gq, gk, gv) = truestar.grad(packed_loss, wrt=["q", "k", "v"])(q, k, v, off)
    for a, b in ((gq, qt.grad), (gk, kt.grad), (gv, vt.grad)):
        assert torch.allclose(a, b, rtol=1e-12, atol=1e-13)


def test_positions_restart_in_every_document():
    off = torch.tensor([0, 3, 6, 7, 8, 12])
    want = torch.cat([torch.arange(b - a) for a, b in zip(off[:-1].tolist(), off[1:].tolist())])
    assert torch.equal(positions(off), want)


def test_segment_ids_mask_per_row():
    g = torch.Generator().manual_seed(0)
    ids = torch.sort(torch.randint(0, 4, (3, T), generator=g), dim=-1).values
    m = seg_mask(ids)
    want = (ids[:, :, None] == ids[:, None, :])[:, None]
    assert m.dtype == torch.bool and torch.equal(m, want)


HAVE_NUMBA = __import__("importlib").util.find_spec("numba") is not None


@pytest.mark.skipif(not HAVE_NUMBA, reason="needs numba (the compiled CPU executor computes in real float32)")
def test_compiled_float32_against_float64():
    from truestar.compiler import CompiledExecutor

    def p32(q: Tensor[2, 12, 8], k: Tensor[2, 12, 8], v: Tensor[2, 12, 8],
            offsets: Tensor["N", "i64"]) -> Tensor[2, 12, 8]:
        ids = nn.document_ids(offsets, 12)
        return ops.attention(q, k, v, mask=nn.document_mask(ids))

    f = truestar.native(p32, executor=CompiledExecutor("cpu", "float32", verify="off"))
    for pack in PACKINGS:
        q, k, v = _qkv(7)
        off = torch.tensor(pack)
        want = _separate(q, k, v, off)
        got = f(q.float(), k.float(), v.float(), off)
        assert got.dtype == torch.float32
        assert float((got.double() - want).abs().max()) < 2e-6, pack
