"""Diagnostic (rl03, 11-30): which host formula reproduces a compiled bfloat16 segment tree plus residual."""

import warnings

import pytest
import torch

import truestar
from truestar import Tensor, ops
from truestar.compiler import CompiledExecutor


@pytest.mark.parametrize("dev", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_which_rounding_the_bf16_tree_takes(dev):
    ex = CompiledExecutor(dev, "bfloat16", policy_invariant=True)
    K = 64
    k = K // 4

    @truestar.native(executor=ex, eager=False)
    def whole(x: Tensor["B", 64, "bf16"], w: Tensor[32, 64, "bf16"], r: Tensor["B", 32, "bf16"]):
        s0 = ops.linear(x[..., 0:16], w[:, 0:16])
        s1 = ops.linear(x[..., 16:32], w[:, 16:32])
        s2 = ops.linear(x[..., 32:48], w[:, 32:48])
        s3 = ops.linear(x[..., 48:64], w[:, 48:64])
        return r + ((s0 + s1) + (s2 + s3))

    @truestar.native(executor=ex, eager=False)
    def seg(x: Tensor["B", 16, "bf16"], w: Tensor[32, 16, "bf16"]):
        return ops.linear(x, w)

    @truestar.native(executor=ex, eager=False)
    def seg32(x: Tensor["B", 16, "bf16"], w: Tensor[32, 16, "bf16"]):
        return ops.cast(ops.linear(x, w), "f32")

    g = torch.Generator().manual_seed(0)
    x = torch.randn(40, K, generator=g).to(torch.bfloat16).to(dev)
    w = torch.randn(32, K, generator=g).to(torch.bfloat16).to(dev)
    r = torch.randn(40, 32, generator=g).to(torch.bfloat16).to(dev)
    y = whole(x, w, r).float().cpu()
    s = [seg(x[:, i * k:(i + 1) * k].contiguous(), w[:, i * k:(i + 1) * k].contiguous()) for i in range(4)]
    s32 = [seg32(x[:, i * k:(i + 1) * k].contiguous(), w[:, i * k:(i + 1) * k].contiguous()) for i in range(4)]
    bf = torch.bfloat16
    exact = [(x[:, i * k:(i + 1) * k].double() @ w[:, i * k:(i + 1) * k].double().T) for i in range(4)]
    cands = {
        "bf16 segments, bf16 adds": r + ((s[0] + s[1]) + (s[2] + s[3])),
        "bf16 segments, f32 adds, one rounding": (r.float() + ((s[0].float() + s[1].float()) + (s[2].float() + s[3].float()))).to(bf),
        "f32 segments, f32 adds, one rounding": (r.float() + ((s32[0].float() + s32[1].float()) + (s32[2].float() + s32[3].float()))).to(bf),
        "f32 segments, bf16 tree": r + (((s32[0] + s32[1]).to(bf).float() + (s32[2] + s32[3]).to(bf).float()).to(bf)),
    }
    res = {n: int((c.float().cpu() != y).sum()) for n, c in cands.items()}
    res["segments equal f32 cast"] = int((s[0].float() != s32[0].float()).sum())
    res["segment f32 vs exact max"] = float((s32[0].double() - exact[0]).abs().max())
    msg = f"ROW onpolicy diag bf16 tree {dev}: elements differing from the compiled program per formula {res}"
    print(msg)
    warnings.warn(msg, UserWarning)
