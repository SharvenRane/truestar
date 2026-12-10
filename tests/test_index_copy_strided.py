"""A KV cache row write from a strided source in one launch (compiler/index_copy_strided.py).

What must hold: the cache is the torch index_copy_ result bit for bit; a bad or repeated index
writes nothing and sets the flag; sources this cannot address go back to the torch step (None);
and a graphed batch 2 decode block, whose v slice of the stacked q, k, v projection is strided,
writes its cache with this kernel and gives the bits of the program without the stacking.
"""

import pytest
import torch
from torch import nn

from truestar.compiler import index_copy_strided as ICS

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def test_plan_merges_the_outer_dims_and_refuses_a_strided_inner_run():
    x = torch.empty(2, 4, 16, 8)
    stacked = torch.empty(2, 1, 3 * 32)                     # q, k, v columns of a stacked projection
    v = stacked[..., 64:].view(2, 1, 4, 8).transpose(1, 2)  # [2, 4, 1, 8], batch stride 96
    i = torch.tensor([3])
    # plan() asks for CUDA; the merge itself is checked on the CPU tensors' strides
    assert ICS._groups(v.shape[:2], v.stride()[:2]) == [(2, 96), (4, 8)]
    assert ICS._groups((2, 4), (32, 8)) == [(8, 8)]
    assert ICS._groups((1, 4), (999, 8)) == [(4, 8)]
    assert ICS.plan(x, 2, i, v) is None                     # not CUDA: the torch step
    w = torch.empty(2, 4, 1, 16)[..., ::2]                 # inner run with stride 2
    assert ICS._groups(w.shape[3:], w.stride()[3:]) == [(8, 2)]


@gpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_strided_source_rows_are_the_torch_bits(dtype):
    x = torch.randn(3, 4, 64, 32, device="cuda").to(dtype)
    stacked = torch.randn(3, 1, 3 * 128, device="cuda").to(dtype)
    src = stacked[..., 256:].view(3, 1, 4, 32).transpose(1, 2)
    assert not src.is_contiguous()
    i = torch.tensor([17], device="cuda")
    ref = x.clone().index_copy_(2, i, src)
    flag = ICS.index_copy_rows(x, 2, i, src)
    assert flag is not None and int(flag.item()) == 0
    assert torch.equal(x.view(torch.uint8), ref.view(torch.uint8))


@gpu
def test_bad_and_repeated_indices_write_nothing():
    x = torch.randn(2, 4, 32, 16, device="cuda", dtype=torch.bfloat16)
    stacked = torch.randn(2, 2, 3 * 64, device="cuda", dtype=torch.bfloat16)
    src = stacked[..., 128:].view(2, 2, 4, 16).transpose(1, 2)    # [2, 4, 2, 16], rows of stride 192
    keep = x.clone()
    for bad in ([32, 1], [3, 3], [-33, 0]):
        flag = ICS.index_copy_rows(x, 2, torch.tensor(bad, device="cuda"), src)
        assert int(flag.item()) == 1
        assert torch.equal(x, keep)
    good = torch.tensor([30, -1], device="cuda")
    ref = x.clone().index_copy_(2, torch.tensor([30, 31], device="cuda"), src)
    assert int(ICS.index_copy_rows(x, 2, good, src).item()) == 0
    assert torch.equal(x.view(torch.uint8), ref.view(torch.uint8))


@gpu
def test_unaddressable_sources_go_to_torch():
    x = torch.randn(2, 4, 32, 16, device="cuda")
    i = torch.tensor([1], device="cuda")
    inner = torch.randn(2, 4, 1, 32, device="cuda")[..., ::2]
    assert ICS.index_copy_rows(x, 2, i, inner) is None
    three = torch.randn(4, 2, 8, 1, 16, device="cuda").permute(1, 0, 2, 3, 4)[:, :, ::2]   # 3 strided groups
    x3 = torch.randn(2, 4, 4, 32, 16, device="cuda")
    assert ICS.index_copy_rows(x3, 3, i, three) is None
    assert ICS.index_copy_rows(x, 2, i, torch.randn(2, 4, 1, 16, device="cuda", dtype=torch.float16)) is None


class _Dec(nn.Module):
    def __init__(self, d=256, h=4, kv=2, hd=64):
        super().__init__()
        self.h, self.kv, self.hd = h, kv, hd
        self.wq = nn.Linear(d, h * hd, bias=False)
        self.wk = nn.Linear(d, kv * hd, bias=False)
        self.wv = nn.Linear(d, kv * hd, bias=False)
        self.wo = nn.Linear(h * hd, d, bias=False)

    def forward(self, x, pos, kc, vc):
        B = x.shape[0]
        q = self.wq(x).view(B, 1, self.h, self.hd).transpose(1, 2)
        k = self.wk(x).view(B, 1, self.kv, self.hd).transpose(1, 2) * 0.5
        v = self.wv(x).view(B, 1, self.kv, self.hd).transpose(1, 2)
        kc = kc.index_copy(2, pos, k)
        vc = vc.index_copy(2, pos, v)
        o = torch.nn.functional.scaled_dot_product_attention(q, kc, vc, enable_gqa=True)
        return x + self.wo(o.transpose(1, 2).reshape(B, 1, -1)), kc, vc


@gpu
@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
def test_a_graphed_batch_2_decode_writes_its_strided_v_natively_with_the_same_bits(monkeypatch, dtype):
    from truestar import ir
    from truestar.compiler import compile_program
    from truestar.kernel import compiler as kc
    from truestar.ir import sibling_linear as SL
    torch.manual_seed(0)
    m = _Dec().eval()
    N = 96
    ex = (torch.randn(2, 1, 256), torch.tensor([N - 1]), torch.randn(2, 2, N, 64), torch.randn(2, 2, N, 64))
    prog = ir.import_module(m, ex, name="ics_dec")
    tdt = getattr(torch, dtype)
    res = {}
    for on in ("0", "1"):
        monkeypatch.setattr(SL, "ENABLED", on == "1")
        kc.clear_memory_cache()
        cp = compile_program(prog, "cuda", dtype)
        xs = [t.cuda().to(tdt) if t.is_floating_point() else t.cuda() for t in ex]
        gp = cp.graphed(update={2: 1, 3: 2})
        outs = []
        for p in (N - 3, N - 2, N - 1):
            xs[1].fill_(p)
            outs.append(gp(xs)[0].clone())
        res[on] = (outs, xs[2].clone(), xs[3].clone())
        lin = sum(n.op == "linear" for n in cp.program.nodes)
        assert lin == (2 if on == "1" else 4)              # q+k+v stacked, wo
        if on == "1":
            steps = [s for _, s in cp.plan.all_steps() if type(s).__name__ == "IndexStep"]
            assert steps and all(getattr(s, "native_copies", 0) > 0 for s in steps), \
                [s.entry().get("impl") for s in steps]
    for a, b in zip(res["0"][0] + [res["0"][1], res["0"][2]], res["1"][0] + [res["1"][1], res["1"][2]]):
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
