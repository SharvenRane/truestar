"""Bounds a verifier can use: the exported per op rounding model of a compiled CPU program, a NumPy
re-execution from it, interval certification with the exact model, slope tests of bounded tiers
(docs/VERIFIER_BOUNDS.md).

    from truestar.bounds import rounding_model, emulate
    doc, cp = rounding_model(model, x)          # JSON ready dict, schema truestar.rounding_model 1
    ys = emulate(doc, [x.numpy()])              # NumPy only: the compiled CPU bits
"""

from .emulate import EmulationError, emulate
from .rounding import SCHEMA, SCHEMA_VERSION, BoundsError, export_rounding_model, rounding_model

__all__ = ["SCHEMA", "SCHEMA_VERSION", "BoundsError", "EmulationError", "emulate", "export_rounding_model",
           "rounding_model"]
