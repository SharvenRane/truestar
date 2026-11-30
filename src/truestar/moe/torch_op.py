"""``torch.ops.truestar.moe_experts``: the routed experts of an MoE layer as one PyTorch op.

``truestar.moe.lowered(model)`` makes each covered experts module call this op while torch.export
traces it, so the export records one node with static shapes ([T, H] out) in place of the eager
loop's data dependent ones; the importer turns that node into the IR op ``moe_experts``
(truestar.ir.moe_ops), whose compiled step runs only the routed experts (truestar.moe.routed).

Eager calls run ``routed_experts`` (Triton on CUDA, the torch grouped form elsewhere). The gradient
recomputes the forward and runs the routed backward (or autograd through the torch grouped form).
"""

from __future__ import annotations

from typing import List, Optional

import torch

from . import routed as R


@torch.library.custom_op("truestar::moe_experts", mutates_args=())
def moe_experts(x: torch.Tensor, idx: torch.Tensor, w: torch.Tensor, gate_up: torch.Tensor,
                down: torch.Tensor, act: str) -> torch.Tensor:
    """out [T, H] in x's dtype: sum over each token's k slots of w * down[e] (act(gate) * up)."""
    return R.routed_experts(x, idx, w, gate_up, down, act).clone()


@moe_experts.register_fake
def _(x, idx, w, gate_up, down, act):
    return torch.empty_like(x)


def experts_vjp(x, idx, w, gate_up, down, act: str, dout) -> List[Optional[torch.Tensor]]:
    """(dx, dw, d_gate_up, d_down) of the routed experts at dout, in the operands' dtypes."""
    if R.kernels_take(x, act):
        tf32 = R._tf32_allowed(x)
        _, _, saved = R.forward(x, idx, w, gate_up, down, act, save=True, tf32=tf32)
        dx, dw, dgu, ddn = R.backward(dout, x, idx, w, gate_up, down, act, saved, tf32)
    else:
        with torch.inference_mode(False), torch.enable_grad():
            leaves = [t.detach().clone().requires_grad_(True) for t in (x, w, gate_up, down)]
            o = R._torch_forward(leaves[0], idx, leaves[1], leaves[2], leaves[3], act)
            dx, dw, dgu, ddn = torch.autograd.grad(o, leaves, dout.to(o.dtype), allow_unused=True)
        dx, dw, dgu, ddn = (torch.zeros_like(t) if g is None else g
                            for g, t in zip((dx, dw, dgu, ddn), (x, w, gate_up, down)))
    return [dx.to(x.dtype), dw.to(w.dtype), dgu.to(gate_up.dtype), ddn.to(down.dtype)]


def _setup(ctx, inputs, output):
    x, idx, w, gate_up, down, act = inputs
    ctx.save_for_backward(x, idx, w, gate_up, down)
    ctx.act = act


def _backward(ctx, dout):
    x, idx, w, gate_up, down = ctx.saved_tensors
    dx, dw, dgu, ddn = experts_vjp(x, idx, w, gate_up, down, ctx.act, dout)
    need = ctx.needs_input_grad
    return (dx if need[0] else None, None, dw if need[2] else None, dgu if need[3] else None,
            ddn if need[4] else None, None)


moe_experts.register_autograd(_backward, setup_context=_setup)
