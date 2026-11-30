"""The ``debug_print`` IR op: print a value from inside a compiled program (docs/FRONTEND.md).

    %h2 = debug_print(%h) label="h after block 3" : f32[B, 64]

The op is the identity on its operand with a side effect: when the step runs, the value it received
is handed to the debug sink (``truestar.frontend.debug``), which prints it or, inside
``truestar.debug.capture()``, records it. Its output is its input, so placing it in the dataflow
(``h = ops.debug_print(h, "h")``) keeps it in the program and orders it after the value it reads.

Compiled executors have no kernel for it: it lowers to a host step (the fallback, the reference
implementation on the CPU), which receives the device value exactly as computed, widened to float64
without rounding. The gradient passes straight through (the backward prints nothing). Registered
on import of ``truestar.ir``.
"""

from __future__ import annotations

from . import reference, shapes
from .grad_rules import grad_rule

OP = "debug_print"


@shapes.rule(OP)
def _shape(types, attrs):
    (t,) = types
    if not isinstance(attrs.get("label", ""), str):
        raise shapes.ShapeError(OP, "label must be a string")
    return t


@reference.impl(OP)
def _run(attrs, args, shape):
    from ..frontend import debug

    debug.emit(attrs.get("label", ""), args[0], attrs.get("summary", False))
    return args[0]


@grad_rule(OP)
def _grad(e, n, g):
    return [lambda: g]
