"""Truestar runtime: host overhead measurement and CUDA graph capture for any executor.

    from truestar.runtime import capture
    step = capture(compiled_fn, (x, w))     # records the launches once
    y = step(x2, w2)                        # one graph launch, bitwise equal to compiled_fn(x2, w2)

See docs/RUNTIME.md. The torch free tensor runtime (phase D: tensor, cuda, alloc, cpu, dlpack,
triton_launch) lives in submodules of this package and is documented in docs/RUNTIME_NATIVE.md;
it is EXPERIMENTAL in 0.2 (nothing in the compiler or executor uses it yet, the API may change).

Every name is imported on first use, so `import truestar.runtime.tensor` (or any torch free
submodule) never loads torch; graphs, timing and workloads still import torch when touched.
"""

import importlib as _importlib

_GRAPHS = ("BucketError", "CaptureError", "CaptureMismatchError", "CapturedFunction", "Executor",
           "HostSyncError", "InputMutationError", "bitwise_equal", "capture")

__all__ = ["capture", "CapturedFunction", "Executor", "CaptureError", "HostSyncError",
           "InputMutationError", "BucketError", "CaptureMismatchError", "bitwise_equal", "timing"]


def __getattr__(name):
    if name in _GRAPHS:
        value = getattr(_importlib.import_module(".graphs", __name__), name)
        globals()[name] = value
        return value
    if name == "timing":
        return _importlib.import_module(".timing", __name__)
    raise AttributeError(f"module 'truestar.runtime' has no attribute {name!r}")


def __dir__():
    return sorted(list(globals()) + list(_GRAPHS) + ["timing"])
