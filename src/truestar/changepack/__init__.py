"""Upgrade without revalidation pack (docs/CHANGE_PACK.md).

    from truestar import changepack as cp
    before = cp.manifest(model, batches, name="torch 2.11", key=key, outputs_path="before.safetensors")
    cp.save(before, "before.json")
    # ... upgrade the driver, torch, CUDA or Truestar ...
    after = cp.manifest(model, batches, name="torch 2.15", key=key, outputs_path="after.safetensors")
    rep = cp.compare(before, after, key=key, before_outputs="before.safetensors", after_outputs="after.safetensors")
    rep.verdict            # IDENTICAL, BOUNDED, REVALIDATE, MODEL_CHANGED or INPUTS_CHANGED
    open("change_report.md", "w").write(rep.markdown())

Command line: ``python -m truestar.changepack compare before.json after.json [--key FILE] [--md OUT]``.
"""

from .pack import (SCHEMA, VERDICTS, ChangeReport, OutputChange, SignatureError, compare, environment, load,
                   manifest, save, tensor_sha, verify, weights_sha)

__all__ = ["SCHEMA", "VERDICTS", "ChangeReport", "OutputChange", "SignatureError", "compare", "environment",
           "load", "manifest", "save", "tensor_sha", "verify", "weights_sha"]
