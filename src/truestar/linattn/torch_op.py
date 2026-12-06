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


# ----------------------------------------------------------------------------- the anchored decode
# ``torch.ops.truestar.linear_attention_anchored``: one layer's call of the anchored decode
# (anchored.anchored_call), whose outputs are bitwise the whole sequence call's on CUDA; the cached
# lowerings of truestar.ir.hf_linattn emit it when a model is imported in decode mode "trainer".


@torch.library.custom_op("truestar::linear_attention_anchored", mutates_args=())
def linear_attention_anchored(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: Optional[torch.Tensor],
                              beta: Optional[torch.Tensor], sb: torch.Tensor, tail: torch.Tensor, n: torch.Tensor,
                              rule: str, scale: float) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor,
                                                                torch.Tensor]:
    """(o [B, T, H, dv] in v's dtype, the boundary state, the tail, the tail length) after T new
    tokens from the boundary state ``sb``, the tail and its length ``n`` (anchored.anchored_call)."""
    from .anchored import anchored_call
    o, S, t, nn = anchored_call(q, k, v, g, beta, sb, tail, n, rule=rule, scale=scale)
    return tuple(x.clone(memory_format=torch.contiguous_format) for x in (o, S, t, nn))


@linear_attention_anchored.register_fake
def _(q, k, v, g, beta, sb, tail, n, rule, scale):
    return v.new_empty(v.shape), sb.new_empty(sb.shape), tail.new_empty(tail.shape), n.new_empty(n.shape)


# ----------------------------------------------------------------------------- the short causal convolution
# ``torch.ops.truestar.causal_conv_state``: the depthwise causal convolution of the linear attention
# and SSM layers with its carried state (conv_state.py), so torch.export records each layer's
# convolution, whatever its call (a prompt, a chunk from a state, one token), as one node.


@torch.library.custom_op("truestar::causal_conv_state", mutates_args=())
def causal_conv_state(x: torch.Tensor, s0: Optional[torch.Tensor], w: torch.Tensor, b: Optional[torch.Tensor],
                      width: int, activation: str) -> Tuple[torch.Tensor, torch.Tensor]:
    """(y [B, C, T] in x's dtype, the state for the next call [B, C, width]); ``s0`` None: zeros."""
    from .conv_state import causal_conv_state as _conv
    y, S = _conv(x, s0, w, b, width, activation)
    return y.clone(memory_format=torch.contiguous_format), S.clone(memory_format=torch.contiguous_format)


@causal_conv_state.register_fake
def _(x, s0, w, b, width, activation):
    B, C, T = x.shape
    return x.new_empty((B, C, T)), x.new_empty((B, C, width))


def _setup_conv(ctx, inputs, output):
    x, s0, w, b, width, activation = inputs
    ctx.save_for_backward(x, s0, w, b)
    ctx.width, ctx.activation = width, activation


def _backward_conv(ctx, dy, dS):
    from .conv_state import torch_form
    ins = list(ctx.saved_tensors)
    need = [x is not None and ctx.needs_input_grad[i] for i, x in enumerate(ins)]
    with torch.enable_grad():
        leaves = [None if x is None else x.detach().requires_grad_(n) for x, n in zip(ins, need)]
        y, S = torch_form(*leaves, ctx.width, ctx.activation)
        outs, seeds = [], []
        for r, d in ((y, dy), (S, dS)):
            if d is not None and r.requires_grad:
                outs.append(r)
                seeds.append(d.to(r.dtype))
        wanted = [x for x, n in zip(leaves, need) if n]
        got = iter(torch.autograd.grad(outs, wanted, seeds, allow_unused=True) if wanted and outs else [])
    res = []
    for x, n in zip(ins, need):
        gx = next(got, None) if n else None
        res.append(None if not n else (torch.zeros_like(x) if gx is None else gx.to(x.dtype)))
    return tuple(res) + (None, None)


causal_conv_state.register_autograd(_backward_conv, setup_context=_setup_conv)
