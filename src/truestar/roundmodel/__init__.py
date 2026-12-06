"""Bounds a verifier can use: the exported rounding model, its independent evaluator and
interval enclosures under it (docs/ROUNDING_MODEL.md, plan 0.4 item 16).

    from truestar import roundmodel
    doc = roundmodel.export_compiled(cp)           # cp = compile_program(prog, "cpu", "float32")
    roundmodel.verify_export(doc, roundmodel.weights_doc(prog), roundmodel.inputs_doc(prog, xs), cp(xs))

``evaluate.py`` and ``enclose.py`` import the standard library only.
"""

from . import evaluate  # the module (stdlib only); evaluate.evaluate(model, tensors) runs a model
from .evaluate import SCHEMA, TENSORS_SCHEMA, VERSION, ModelError, load_tensors, validate
from .export import (RoundingModelError, RoundingModelMismatch, bit_differences, evaluate_torch, exact_blocks_sum,
                     export_compiled, export_module, export_program, generic_float32, inputs_doc,
                     order_free_row_sum, single_op_model,
                     tensors_doc, verify_export, weights_doc)

__all__ = ["SCHEMA", "TENSORS_SCHEMA", "VERSION", "ModelError", "RoundingModelError", "RoundingModelMismatch",
           "bit_differences", "evaluate", "evaluate_torch", "exact_blocks_sum", "export_compiled", "export_module", "export_program",
           "generic_float32", "inputs_doc", "order_free_row_sum", "single_op_model", "validate", "load_tensors", "tensors_doc", "verify_export", "weights_doc"]
