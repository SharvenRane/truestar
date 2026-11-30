"""Export is compile: the artifact that was verified is the artifact that ships.

* ``export(model, args, "model.tsx")``: torch.export import, float64 verification against PyTorch
  (example batch and a second batch size), then the artifact with its evidence. Refuses to write
  anything that was not verified.
* ``export(native_fn, (p, x), "model.tsx", weights=["p"])``: a native Truestar model, exported from
  its own IR with no torch.export, checked bit for bit against the native program and in float64
  against its own source run eagerly.
* ``load("model.tsx")``: a ``Runner`` that executes the artifact with no model class and no
  torch.export.

See docs/EXPORT.md. The file format is documented in ``truestar.ir.serialize``.
"""

from .exporter import (DEFAULT_MAX_BATCH, DEFAULT_TOLERANCE, ExportError, ExportResult, VerificationError,
                       export, inputs_sha256)
from .native import export_native


def load(path, **kw):
    """Load an artifact for running (see truestar.export.runner.Runner).

    The artifact holds the whole program and its weights, so no model class, model source or
    torch.export is needed. The file is parsed and its integrity checked before anything runs.

    Args:
        path: a ``.tsx`` file written by ``truestar.export.export``.
        executor: keyword, the executor name: "reference" (default, the float64 IR interpreter with
            outputs cast to the declared dtypes), "cpu", "cuda", "cpu:float16", "cuda:float16" (the
            compiled executor), or a name added with ``register_executor``.
        cast_outputs: keyword, True (default) casts outputs to the dtypes the artifact declares;
            False keeps the executor's precision (float64 with "reference").
        fold_weights: keyword, False (default). For an artifact exported from a native function, a
            compiled executor then compiles the function's own program (weights as inputs), so the
            outputs are bit identical to the native function compiled for that executor; True compiles
            the weights as params, which the compiler may specialize on (still verified, other bits).
        verify_device: keyword, False (default). True runs the probe stored in the artifact (format
            version 2) on this executor and device at load and raises DeviceVerificationError when a
            check fails or the file has no probe; the report is ``runner.device_report``. Off by default
            because it compiles at load. ``runner.verify_device()`` does it later.
        device_tolerance: keyword, relative error against the stored outputs for an executor that is
            neither "reference" nor compiled (required for such an executor with verify_device).
    Returns:
        A ``Runner``. ``runner(*tensors)`` returns the flat list of output tensors;
        ``runner(*args, **kwargs)`` with the structure used at export returns the model's own output
        structure. It also has ``signature()``, ``program``, ``artifact``, ``metadata`` and
        ``evidence`` (the verification record written by export).
    Raises:
        ArtifactError: when the file is damaged, of an unknown format version or inconsistent.
        ValueError: for an unknown executor name.
        TS022 (MissingDependencyError): when the "cpu" executor is asked for and numba is not installed.
        IRError: at a call, when the number, dtype or shape of the inputs does not match the artifact.
    Example:
        import os
        import tempfile

        import torch
        from truestar.export import export, load

        torch.manual_seed(0)
        model = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.ReLU(), torch.nn.Linear(16, 3)).eval()
        path = os.path.join(tempfile.mkdtemp(), "mlp.tsx")
        export(model, torch.randn(4, 8), path)        # verified in float64 before it is written

        runner = load(path)
        for batch in (1, 7):                          # the batch dim stays symbolic
            x = torch.randn(batch, 8)
            out = runner(x)[0]
            with torch.no_grad():
                want = model(x)
            assert out.dtype == torch.float32 and out.shape == (batch, 3)
            assert torch.allclose(out, want, rtol=1e-4, atol=1e-5)
        assert runner.evidence is not None
    """
    from .runner import load as _load
    return _load(path, **kw)


def __getattr__(name):
    if name in ("Runner", "register_executor", "EXECUTORS"):
        from . import runner
        return getattr(runner, name)
    from .._suggest import missing

    raise missing(__name__, name, __all__)


__all__ = ["export", "export_native", "load", "ExportError", "VerificationError", "ExportResult", "inputs_sha256",
           "DEFAULT_TOLERANCE", "DEFAULT_MAX_BATCH", "Runner", "register_executor"]
