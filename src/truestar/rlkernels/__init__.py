"""A small Llama style decoder in plain PyTorch (``truestar.rlkernels.llama``), kept as a reference
model for tests and studies.

``rl_mode`` (a TorchFunctionMode that routed a plain PyTorch model's ops to batch invariant Triton
kernels), ``KernelTrace``, ``RLModeError`` and the kernels behind them were removed in 0.3: Truestar
is a destination and does not run inside PyTorch. For bitwise equal trainer and sampler logprobs use
``truestar.onpolicy`` on ``CompiledExecutor(device, dtype, policy_invariant=True)`` (docs/ONPOLICY.md).
"""

__all__ = []

_REMOVED = ("rl_mode", "KernelTrace", "RLModeError", "RLKernelError", "KERNEL_OPS", "available")


def __getattr__(name):
    if name in _REMOVED:
        raise AttributeError(f"truestar.rlkernels.{name} was removed in 0.3: Truestar does not run inside "
                             "PyTorch. Use truestar.onpolicy.PolicyModel on CompiledExecutor(device, dtype, "
                             "policy_invariant=True) (docs/ONPOLICY.md)")
    raise AttributeError(f"module 'truestar.rlkernels' has no attribute {name!r}")
