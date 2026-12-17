"""A split KV decode skips the key blocks its mask removes for every row of the program
(kernel/triton_backend.py DECODE_SKIP_MASKED).

A static cache decode attends over every slot of the cache with the slots past the position masked;
before 2026-12-10 the masked blocks were read and added as zeros (the S4 gptfast step at batch 32:
eight attention launches of 180 us, half of each over masked slots).

* Codegen (CPU): a split KV decode whose score is a select of -inf under index conditions (either
  side) gets the block test (``ts_live``); a decode masked by the score's own value, or
  without a mask does not.
* Bits (GPU): with the skip and without it the outputs are equal bit for bit, for a shared mask and a
  per row mask, live prefixes that end inside a block, on a block edge, and inside the first block;
  both match float64.
"""

import os
import tempfile

import pytest
import torch
import torch.nn.functional as F
from torch import nn

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_kcache_"))

from truestar.kernel import compiler as KC  # noqa: E402
from truestar import kernel as K_  # noqa: E402
from truestar.kernel import triton_backend as tb  # noqa: E402

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


class Decode(nn.Module):
    """One decode query per row over a static cache [B, KV, N, D] with a bool mask, GQA 4:1."""

    def forward(self, q, k, v, mask):
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)


def _compile(B, N, mask_rows, dtype="bfloat16"):
    from truestar import ir
    from truestar.compiler import compile_program
    ex = (torch.randn(B, 8, 1, 64, dtype=torch.float64), torch.randn(B, 2, N, 64, dtype=torch.float64),
          torch.randn(B, 2, N, 64, dtype=torch.float64), torch.ones(mask_rows, 1, 1, N, dtype=torch.bool))
    prog = ir.import_module(Decode().double(), ex, name="skipdec")
    return compile_program(prog, "cuda", dtype)


def _sources(cp):
    out = []
    for _, s in cp.plan.all_steps():
        ck = getattr(s, "ck", None)
        if s.kind == "kernel" and ck is not None and ck.plan_kind == "attention":
            out.append(ck.source)
    return out


MASKS = {
    "none": None,
    "index": lambda s, b, h, i, j: K_.where(j <= 1000, s, K_.NEG_INF),         # live where it holds
    "inverted": lambda s, b, h, i, j: K_.where(j > 1000, K_.NEG_INF, s),       # live where it fails
    # masked by the score's own value: zero scores say nothing about the real ones, never skipped
    "by_value": lambda s, b, h, i, j: K_.where(s > 0.5, s, K_.NEG_INF),
}
SKIPS = {"none": False, "index": True, "inverted": True, "by_value": False}


def _kern(mode):
    from truestar.kernel import Graph
    g = Graph()
    N = K_.sym("N")
    q = g.input("q", (2, 4, 1, 64), "bfloat16")
    k = g.input("k", (2, 4, N, 64), "bfloat16")
    v = g.input("v", (2, 4, N, 64), "bfloat16")
    s = (q @ k.T) * 0.125
    if MASKS[mode] is not None:      # e.g. keys past 1000 masked (a static cache decode at position 1000)
        s = g.pointwise(MASKS[mode], s, with_index=True)
    (_, kern), = g.fuse({"o": g.softmax(s) @ v})
    return kern


@pytest.mark.parametrize("mode", list(MASKS))
def test_split_decode_gets_the_block_test_only_with_a_mask(monkeypatch, mode):
    from truestar.kernel import ir
    src, p = tb.generate(ir.canonicalize(_kern(mode))[0], {"deterministic": True})
    assert p.kind == "attention" and tb._score_masks(p) == SKIPS[mode]
    assert ("ts_live" in src) == SKIPS[mode]
    monkeypatch.setattr(tb, "DECODE_SKIP_MASKED", False)
    src, _ = tb.generate(ir.canonicalize(_kern(mode))[0], {"deterministic": True})
    assert "ts_live" not in src


@gpu
@pytest.mark.parametrize("B,N,per_row", [(8, 2048, False), (8, 2048, True), (32, 2048, False), (3, 1000, True)])
def test_skip_gives_the_bits_of_the_full_walk(monkeypatch, B, N, per_row):
    g = torch.Generator().manual_seed(B * 31 + N)
    q = torch.randn(B, 8, 1, 64, generator=g)
    k = torch.randn(B, 2, N, 64, generator=g)
    v = torch.randn(B, 2, N, 64, generator=g)
    if per_row:
        # live prefixes ending inside a block, on a block edge, inside the first block
        ends = [1025, 64, 5, 2, N, 640, 1, 999][:B]
        mask = torch.zeros(B, 1, 1, N, dtype=torch.bool)
        for b, e in enumerate(ends):
            mask[b, ..., :e] = True
    else:
        mask = torch.zeros(1, 1, 1, N, dtype=torch.bool)
        mask[..., :1025] = True
    ins = [x.to("cuda", torch.bfloat16) for x in (q, k, v)] + [mask.cuda()]
    outs = {}
    for skip in (True, False):
        monkeypatch.setattr(tb, "DECODE_SKIP_MASKED", skip)
        KC.clear_memory_cache()        # the switch is not in the kernel key: build afresh
        cp = _compile(B, N, mask.shape[0])
        srcs = _sources(cp)
        assert srcs and all(("ts_live" in s) == skip for s in srcs if "KV_CHUNK" in s)
        outs[skip] = cp(ins)[0]
    a, b = outs[True], outs[False]
    assert torch.equal(a.view(torch.int16), b.view(torch.int16))
    ref = F.scaled_dot_product_attention(*(x.to(torch.bfloat16).double() for x in (q, k, v)),
                                         attn_mask=mask, enable_gqa=True)
    ref = torch.nan_to_num(ref, nan=0.0)
    err = (a.double().cpu() - ref).abs().max() / ref.abs().max()
    assert err < 1.6e-2, float(err)
