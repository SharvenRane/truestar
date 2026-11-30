"""``torch.ops.truestar.linear_attention``: the recurrence as one PyTorch op (pain row P60).

The importer's lowerings of Hugging Face Mamba 2 SSD and Gated DeltaNet layers
(``truestar.ir.hf_linattn``) call this op in place of the layer's own chunked PyTorch code, so
torch.export records the recurrence as one node. The importer turns that node into the IR op
``linear_attention`` (float64 reference: the sequential recurrence; compiled: the kernels of this
package), see ``truestar.ir.linattn_ops``.

Eager calls run ``linear_attention`` (Triton on CUDA, the chunked form elsewhere, checked against
the float64 recurrence on the first call per signature). The gradient is the autograd gradient of
the chunked form, as for ``linear_attention`` itself. Shapes as in reference.py: q, k [B, T, H, dk],
v [B, T, H, dv], g [B, T, H] or [B, T, H, dk] or None, beta [B, T, H] or None (the delta rule needs
it). ``scale`` multiplies every output.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch

from .chunked import chunked
from .op import linear_attention as _linear_attention
from .triton_kernels import DET_CHUNK


@torch.library.custom_op("truestar::linear_attention", mutates_args=())
def linear_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: Optional[torch.Tensor],
                     beta: Optional[torch.Tensor], rule: str, scale: float) -> torch.Tensor:
    """o [B, T, H, dv] of the add or delta rule recurrence, in v's dtype."""
    return _linear_attention(q, k, v, g, beta, rule=rule, scale=scale).clone()


@linear_attention.register_fake
def _(q, k, v, g, beta, rule, scale):
    return v.new_empty(v.shape)   # not empty_like: its stride rules put guards on a symbolic T


def _setup(ctx, inputs, output):
    q, k, v, g, beta, rule, scale = inputs
    ctx.save_for_backward(q, k, v, g, beta)
    ctx.rule, ctx.scale = rule, scale


def _backward(ctx, do):
    ins = list(ctx.saved_tensors)
    need = [x is not None and ctx.needs_input_grad[i] for i, x in enumerate(ins)]
    with torch.enable_grad():
        leaves = [None if x is None else x.detach().requires_grad_(n) for x, n in zip(ins, need)]
        o, _ = chunked(*leaves, rule=ctx.rule, chunk=DET_CHUNK, scale=ctx.scale)
        wanted = [x for x, n in zip(leaves, need) if n]
        got = iter(torch.autograd.grad(o, wanted, do.to(o.dtype), allow_unused=True) if wanted else [])
    res = []
    for x, n in zip(ins, need):
        gx = next(got) if n else None
        res.append(None if not n else (torch.zeros_like(x) if gx is None else gx.to(x.dtype)))
    return tuple(res) + (None, None)


linear_attention.register_autograd(_backward, setup_context=_setup)


# ----------------------------------------------------------------------------- with a recurrent state
# ``torch.ops.truestar.linear_attention_state``: the same recurrence started from a state and
# returning the state after the last step, for generation with a cache (the importer's cached
# lowerings in truestar.ir.hf_linattn; docs/LINEAR_ATTENTION.md section 13).


def state_dtype(dtype: torch.dtype) -> torch.dtype:
    """The dtype of the recurrent state for inputs of ``dtype``: float32 for 16 and 32 bit inputs,
    float64 for float64 inputs (the kernels and the chunked form carry it that way)."""
    return torch.float64 if dtype == torch.float64 else torch.float32


@torch.library.custom_op("truestar::linear_attention_state", mutates_args=())
def linear_attention_state(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: Optional[torch.Tensor],
                           beta: Optional[torch.Tensor], s0: Optional[torch.Tensor], rule: str,
                           scale: float) -> Tuple[torch.Tensor, torch.Tensor]:
    """(o [B, T, H, dv] in v's dtype, the state after step T [B, H, dk, dv]). ``s0`` is the state
    before step 1 (None: zeros); it enters before the first step's decay."""
    o, S = _linear_attention(q, k, v, g, beta, rule=rule, scale=scale, initial_state=s0, output_final_state=True)
    return o.clone(memory_format=torch.contiguous_format), S.clone(memory_format=torch.contiguous_format)


@linear_attention_state.register_fake
def _(q, k, v, g, beta, s0, rule, scale):
    B, _, H, dk = q.shape
    return v.new_empty(v.shape), v.new_empty((B, H, dk, v.shape[-1]), dtype=state_dtype(v.dtype))


def _setup_state(ctx, inputs, output):
    q, k, v, g, beta, s0, rule, scale = inputs
    ctx.save_for_backward(q, k, v, g, beta, s0)
    ctx.rule, ctx.scale = rule, scale


def _backward_state(ctx, do, dS):
    ins = list(ctx.saved_tensors)
    need = [x is not None and ctx.needs_input_grad[i] for i, x in enumerate(ins)]
    with torch.enable_grad():
        leaves = [None if x is None else x.detach().requires_grad_(n) for x, n in zip(ins, need)]
        o, S = chunked(*leaves[:5], rule=ctx.rule, chunk=DET_CHUNK, scale=ctx.scale, initial_state=leaves[5])
        outs, seeds = [], []
        if do is not None and o.requires_grad:
            outs.append(o)
            seeds.append(do.to(o.dtype))
        if dS is not None and S.requires_grad:     # the final state never reads q
            outs.append(S)
            seeds.append(dS.to(S.dtype))
        wanted = [x for x, n in zip(leaves, need) if n]
        got = iter(torch.autograd.grad(outs, wanted, seeds, allow_unused=True) if wanted and outs else [])
    res = []
    for x, n in zip(ins, need):
        gx = next(got, None) if n else None
        res.append(None if not n else (torch.zeros_like(x) if gx is None else gx.to(x.dtype)))
    return tuple(res) + (None, None)


linear_attention_state.register_autograd(_backward_state, setup_context=_setup_state)
