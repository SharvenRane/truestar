"""A grouped query decode attention whose key range comes from a loaded mask row (a decode step's
causal row at the position, shared by every head) folds its query heads into the rows of one
program per KV head (triton_backend._fold_query_heads), so each KV head's keys are read once, not
once per query head (L40S gptfast B8 step, 2026-12-16: 16 query heads over 4 KV heads, 33 to 37 us
per layer of attention). The folded launch gives the bits of the unfolded one."""

import os
import subprocess
import sys

import pytest
import torch

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
SHAPES = [(4, 8, 2, 64, 512, 300), (32, 16, 4, 128, 2048, 1100), (8, 16, 4, 128, 2048, 1024)]

_CHILD = r"""
import sys, torch
import torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, {here!r})
from truestar.kernel import triton_backend as TB
from truestar import ir
from truestar.compiler import compile_program
B, H, KV, HD, NMAX, POS = {shape}
seen = []
orig = TB._fold_query_heads
def spy(p, extra):
    if {unfold}:
        return
    orig(p, extra)
    seen.append(tuple(str(x) for x in getattr(p, "fold", ())))
TB._fold_query_heads = spy
class Att(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("causal", torch.ones(NMAX, NMAX, dtype=torch.bool).tril())
    def forward(self, q, pos, kc, vc):
        mask = self.causal.index_select(0, pos).view(1, 1, 1, NMAX)
        return F.scaled_dot_product_attention(q, kc, vc, attn_mask=mask, enable_gqa=True)
g = torch.Generator().manual_seed(9)
q = torch.randn(B, H, 1, HD, generator=g)
kc = torch.randn(B, KV, NMAX, HD, generator=g)
vc = torch.randn(B, KV, NMAX, HD, generator=g)
ex = (q, torch.tensor([POS]), kc, vc)
prog = ir.import_module(Att().eval(), ex, name="gqa_fold")
cp = compile_program(prog, "cuda", "bfloat16")
xs = [q.cuda().bfloat16(), torch.tensor([POS], device="cuda"), kc.cuda().bfloat16(), vc.cuda().bfloat16()]
outs = []
for p in (POS, 17, NMAX - 1):
    xs[1].fill_(p)
    outs.append(cp(xs)[0].float().cpu())
torch.save({{"outs": outs, "folded": any(seen)}}, {path!r})
print("CHILD OK")
"""


def _child(tmp_path, unfold: bool, shape):
    here = os.path.dirname(os.path.abspath(__file__))
    path = str(tmp_path / f"out_{int(unfold)}.pt")
    env = dict(os.environ, TRUESTAR_CACHE_DIR=str(tmp_path / f"cache_{int(unfold)}"))
    r = subprocess.run([sys.executable, "-c", _CHILD.format(here=here, unfold=unfold, path=path, shape=shape)],
                       capture_output=True, text=True, timeout=900, env=env)
    if "CHILD OK" not in r.stdout:
        raise AssertionError(f"child failed:\n{r.stdout[-3000:]}\n{r.stderr[-6000:]}")
    return torch.load(path)


@gpu
@pytest.mark.parametrize("shape", SHAPES)
def test_a_masked_gqa_decode_folds_its_query_heads_with_the_same_bits(tmp_path, shape):
    folded = _child(tmp_path, unfold=False, shape=shape)
    plain = _child(tmp_path, unfold=True, shape=shape)
    assert folded["folded"], "the query heads stayed on the grid"
    assert not plain["folded"]
    for a, b in zip(folded["outs"], plain["outs"]):
        assert torch.equal(a, b)
