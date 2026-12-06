"""Truestar compiler: the tensor IR lowered to verified kernels.

    from truestar.compiler import CompiledExecutor, compile_program

    cp = compile_program(program, "cuda", "float32")
    outs = cp([x])                 # first call is checked against the float64 reference interpreter
    print(cp.report)               # kernels, library kernels and every fallback with its reason

See docs/COMPILER.md.
"""

from .executor import CompiledExecutor, compile_program, export_executor, register_export_executors
from .lower import NotLowerable, Options, RULES
from .batch_split import BatchSplitError, BatchSplitMismatchError, split_batch
from .checks import SentinelError
from .report import CompileReport
from .runtime import STATS, CompiledProgram, FallbackNotAllowed, ProgramMismatchError

register_export_executors()

__all__ = ["SentinelError", "CompiledExecutor", "compile_program", "CompiledProgram", "CompileReport", "ProgramMismatchError",
           "FallbackNotAllowed", "NotLowerable", "Options", "RULES", "STATS", "export_executor",
           "register_export_executors", "split_batch", "BatchSplitError", "BatchSplitMismatchError"]


def __getattr__(name):
    if name == "remat":   # 0.2's name, for the error text only
        raise AttributeError("module 'truestar.compiler' has no attribute 'remat': it is "
                             "truestar.compiler.mincut_offload since 0.3 (CHANGELOG.md, Migrating from 0.2)")
    raise AttributeError(f"module 'truestar.compiler' has no attribute {name!r}")
