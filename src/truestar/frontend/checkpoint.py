"""Gradient checkpointing of straight line code: ``ops.checkpoint(fn, *args)`` (docs/AUTODIFF.md).

    @truestar.native
    def loss(p: net.spec, x: Tensor["B", 64]) -> Tensor[()]:
        h = x
        for i in range(8):
            h = ops.checkpoint(block, p["blocks"][i], h)    # block's activations are not kept
        return ops.mean(h * h)

Inside a native function the call becomes one ``custom_grad`` node. Its ``fwd`` region is ``fn``'s
body translated with every tensor it reads as a region input (arguments, captured tensors, the
random key); its ``bwd`` region is the reverse mode gradient of ``fwd`` (``truestar.ir.grad`` with
the output cotangent as an input). So differentiating the caller never stores a value computed
inside ``fn``: the backward recomputes ``fn``'s forward from its inputs, right where the gradient
reaches it, and only the inputs live from the forward into the backward. That is the trade
``torch.utils.checkpoint`` makes, here as a program transformation.

The recomputation is the same IR nodes with the same attributes, so random ops inside ``fn`` draw
the same bits again (keyed sites, docs/RANDOM.md), and the gradients equal the ones without
checkpointing: bitwise on the float64 reference executor (same ops, same order), within rounding on
compiled executors (the recomputed copy may fuse differently).

``fn`` is a native function, a ``truestar.nn`` layer or an ``nn.inline`` function; it returns one
floating point tensor. Called outside a native function, ``ops.checkpoint(fn, *args)`` is
``fn(*args)``.
"""

from __future__ import annotations

from typing import Any, Dict, List

from ..ir.core import Program, Value
from ..ir.regions import prune
from .errors import FrontendShapeError
from .translate import T, Translator, _region, is_tensor


def emit_checkpoint(tr: Translator, args: List[Any], kwargs: Dict[str, Any], e, scope):
    """Translate ``ops.checkpoint(fn, *args)``: a ``custom_grad`` node whose backward recomputes ``fn``.

    Args:
        tr: the translator.
        args: the call's arguments, the function first.
        kwargs: the keyword arguments.
        e: the call's syntax node, for errors.
        scope: the enclosing scope.

    Returns:
        The output value (inlined when nothing is captured).

    Raises:
        FrontendError: when no function is given, or it does not return one floating point tensor.
    """
    from .function import NativeFunction

    if not args:
        raise tr.err(e, "ops.checkpoint needs the function to run: ops.checkpoint(fn, *args)", code="type_error")
    fn, rest = args[0], list(args[1:])
    if isinstance(fn, NativeFunction):
        target, lead = fn, []
    else:
        hook = None if isinstance(fn, type) else getattr(fn, "__truestar_inline__", None)
        if hook is None:
            raise tr.err(e, f"ops.checkpoint runs a native function, an nn layer or an nn.inline function, got "
                            f"{fn!r}", code="type_error")
        target, lead = hook()
        lead = list(lead)
    region = _region(scope, f"checkpoint_{target.name}")

    def capture(v):   # every tensor leaf of the arguments becomes a region input
        if is_tensor(v):
            return region.adopt(v)
        if isinstance(v, dict):
            return {k: capture(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return type(v)(capture(x) for x in v)
        return v

    r = tr.apply_posts(fn, tr.inline(target, capture(lead + rest), capture(kwargs), e, region), e, region)
    if isinstance(r, (tuple, list)) or not is_tensor(r):
        raise tr.err(e, f"ops.checkpoint: {target.name} must return one tensor, it returns {r!r}",
                     FrontendShapeError, code="type_error",
                     suggestion="checkpoint each output separately, or concatenate them into one tensor")
    r = region.adopt(r)
    if not r.type.dtype.is_floating_point:
        raise tr.err(e, f"ops.checkpoint: {target.name} returns {r.type}; checkpointing needs a floating point "
                        "output (there is nothing to differentiate otherwise)", FrontendShapeError, code="type_error")
    fwd = region.b.build([r.v])
    operands = [scope.adopt(c) for c in region.cap_order]
    if not operands:   # a constant: nothing to recompute from, no gradient flows
        return tr.inline(target, lead + rest, kwargs, e, scope)
    bwd = backward_region(fwd)
    return tr.emit(scope, "custom_grad", operands, e, name=f"checkpoint:{target.name}", fwd=fwd, bwd=bwd)


def backward_region(fwd: Program) -> Program:
    """The ``bwd`` region of a checkpoint: inputs ``(*fwd.inputs, out, g)``, outputs the gradient of
    every floating point input, computed by recomputing ``fwd`` (reverse mode autodiff of it)."""
    from ..ir.autodiff import grad

    n = len(fwd.inputs)
    wrt = [v for v in fwd.inputs if v.type.dtype.is_floating_point]
    g = grad(fwd, wrt=wrt, of=[0], seed="input", name=f"{fwd.name}_bwd")
    out = Value("checkpoint_out", fwd.outputs[0].type, "input")
    taken = {v.name for v in g.inputs}
    while out.name in taken:
        out = Value(out.name + "_", out.type, "input")
    inputs = list(g.inputs[:n]) + [out] + list(g.inputs[n:])
    prog = Program(g.name, inputs, g.params, g.param_data, g.nodes, g.outputs[len(fwd.outputs):], dict(g.symbols))
    return prune(prog)
