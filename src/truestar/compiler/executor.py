"""The compiled executor, behind the two execution seams.

    from truestar.compiler import CompiledExecutor

    @truestar.native(executor=CompiledExecutor("cuda", dtype="float16"))
    def layer(x: Tensor["B", 128], w: Tensor[128, 64]) -> Tensor["B", 64]: ...

    from truestar import export
    runner = export.load("model.tstar", executor="cuda")     # or "cpu", "cuda:float16", "cpu:float16"

Outputs come back on the executor's device in its float precision. There is no silent fallback to
another device: asking for "cuda" on a machine without CUDA raises, asking for "rocm" without a ROCm
build of torch and an AMD GPU raises RocmUnavailable (TS883), and asking for "cpu" without
numba raises truestar.deps.MissingDependencyError (TS022, install the `cpu-kernels` extra).
"metal" runs Metal kernels on the MPS device of a Mac (docs/METAL.md); outputs are MPS tensors, and
asking for it elsewhere raises TS840.

"rocm" is the AMD spelling of the GPU device: torch exposes a ROCm GPU as "cuda", so the program
runs on torch "cuda" tensors, compiled for the attached AMD GPU (docs/ROCM.md). On a ROCm build
"cuda" means the same GPU.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

from ..frontend.function import Executor
from ..ir.core import Program
from .lower import Options
from .runtime import CompiledProgram

DEVICES = ("cuda", "rocm", "cpu", "metal")
DTYPES = ("float32", "float16", "bfloat16")


def _options(device: str, dtype: str, allow_tf32: Optional[bool], hidden: Dict[str, Any],
             deterministic: Optional[bool] = None, memory_reuse: bool = True, sentinels=None,
             sentinel_read: str = "call", library=(), accept_ill_conditioned: bool = False,
             portable_tensor_cores: bool = False, mixed: bool = False, same_bits: bool = False,
             policy_invariant: bool = False) -> Options:
    device = str(device)
    if device not in DEVICES:
        alias = {"gpu": "cuda", "mps": "metal", "hip": "rocm", "amd": "rocm"}.get(device.split(":")[0].lower())
        hint = f" ('{alias}' is the compiled executor's name for it)" if alias else ""
        raise ValueError(f"[TS1823] unknown device {device!r}{hint}; the compiled executor runs on 'cuda', 'rocm', 'cpu' "
                         "or 'metal'")
    platform = ""
    if device == "rocm":
        from ..kernel import rocm
        rocm.require_hip("the compiled executor on 'rocm'")
        device, platform = "cuda", "rocm"     # torch spells an AMD GPU "cuda"
    elif device == "cuda" and getattr(torch.version, "hip", None):
        platform = "rocm"
    dtype = str(dtype).replace("torch.", "")
    dtype = {"f32": "float32", "f16": "float16", "bf16": "bfloat16", "half": "float16"}.get(dtype, dtype)
    if dtype not in DTYPES:
        raise ValueError(f"[TS1823] unsupported precision {dtype!r}; use one of {', '.join(DTYPES)} "
                         f"(float64 is the reference interpreter)")
    if device == "cuda" and not (torch.cuda.is_available() and torch.cuda.device_count() > 0):
        raise RuntimeError("[TS1824] the compiled executor was asked for device 'cuda' but CUDA is not available; "
                           "it never falls back to the CPU silently. Use device='cpu'.")
    if device == "metal":
        from ..kernel import metal_backend
        metal_backend.require("the compiled executor on 'metal'")
    if device == "cpu":
        from ..deps import require
        require("numba", "The compiled executor on 'cpu'",
                fallback="run through the float64 reference interpreter instead (the default "
                         "executor, 'reference'): correct and slow")
    if mixed and dtype == "float32":
        raise ValueError("[TS1823] mixed=True keeps float32 values in float32 islands of a 16 bit program; compile it "
                         "with dtype='bfloat16' or 'float16' (in float32 every value is already float32 or wider)")
    bad = set(hidden) - {"_break", "_sched"}     # _sched: code generation measurement hook (K.compile)
    if bad:
        raise TypeError(f"[TS1823] unknown options: {', '.join(sorted(bad))}")
    library = tuple(library or ())
    from .lower import LIBRARY_OPS
    unknown = [op for op in library if op not in LIBRARY_OPS]
    if unknown:
        raise ValueError(f"[TS1823] library= names ops without a torch library kernel: {', '.join(unknown)}; "
                         f"choose from {', '.join(LIBRARY_OPS)}")
    from ..kernel.checks import parse
    if sentinels is None:
        import os
        sentinels = os.environ.get("TRUESTAR_SENTINELS") or None
    if sentinel_read not in ("call", "deferred"):
        raise ValueError(f"[TS1823] sentinel_read must be 'call' or 'deferred', not {sentinel_read!r}")
    if same_bits:
        portable_tensor_cores = True   # the cross vendor mode (docs/CROSS_VENDOR.md) includes them
    if portable_tensor_cores:
        from ..kernel import tcexact
        if device != "cuda":
            raise tcexact.PortableTensorCoreError(
                "TS1330", f"portable tensor cores run on GPUs through Triton (NVIDIA sm_80 and newer, AMD), "
                          f"not on {device!r}")
        if library:
            raise tcexact.PortableTensorCoreError(
                "TS1333", f"library={list(library)} runs those ops through vendor kernels whose "
                          f"tensor core rounding differs by GPU; drop library= with portable tensor cores")
        tcexact.check_device()
        deterministic = True   # a row's bits must not depend on the batch size either
    if policy_invariant:
        deterministic = True   # truestar.onpolicy: no cuBLAS, no split K by size
    return Options(device, dtype, None if allow_tf32 is None else bool(allow_tf32),
                   None if deterministic is None else bool(deterministic), dict(hidden), bool(memory_reuse),
                   library=library, checks=parse(sentinels), sentinel_read=sentinel_read, platform=platform,
                   accept_ill_conditioned=bool(accept_ill_conditioned),
                   portable_tensor_cores=bool(portable_tensor_cores), mixed=bool(mixed),
                   same_bits=bool(same_bits), policy_invariant=bool(policy_invariant))


def compile_program(program: Program, device: str = "cuda", dtype: str = "float32", *,
                    verify: Optional[str] = None, allow_tf32: Optional[bool] = None, allow_fallback: bool = True,
                    deterministic: Optional[bool] = None, memory_budget: Any = None,
                    memory_dims: Optional[Dict[str, int]] = None, recompute: bool = False,
                    memory_reuse: bool = True, sentinels=None, sentinel_read: str = "call",
                    library: Sequence[str] = (), accept_ill_conditioned: bool = False, graphs: str = "auto",
                    portable_tensor_cores: bool = False, end_to_end: str = "auto", mixed: bool = False,
                    same_bits: bool = False, **hidden) -> CompiledProgram:
    """Compile an IR program. The result is called with a list of input tensors and returns a list of
    outputs; ``.report`` is the compile report.

    ``allow_tf32``: None (default) follows PyTorch's float32 matmul precision
    (``torch.backends.cuda.matmul.allow_tf32``, ``fp32_precision`` or
    ``torch.set_float32_matmul_precision``) at every call, as eager PyTorch does; True or False pins it.

    ``deterministic``: None (default) follows ``torch.are_deterministic_algorithms_enabled()`` at
    every call; True makes contraction results independent of the batch size (no split K). Runs are
    deterministic in both modes.

    Memory (docs/MEMORY.md): ``memory_budget`` (bytes or "6 GiB") refuses, before any launch, a program
    whose planned peak exceeds it (TS420), planned at ``memory_dims`` or the largest declared symbol
    values; ``recompute=True`` first recomputes values instead of storing them until the plan fits,
    verified bitwise (TS421); ``recompute="mincut"`` chooses them by a minimum cut, ``"offload"`` copies
    stored values to pinned host memory and back on a fixed schedule (TS1112), ``"mincut+offload"`` does
    both (compiler/mincut_offload.py). Each TF32 or deterministic variant is planned (and recomputed) on
    its own. ``memory_reuse=False`` holds every value to the end of the call (the executor before the
    planner, kept for measurement).

    ``library`` names ops (``conv2d``, ``max_pool2d``, ``avg_pool2d``, ``adaptive_avg_pool2d``) to run
    through torch (cuDNN) instead of Truestar kernels; they are declared in the report and checked
    like kernels.

    ``sentinels``: compiled in runtime checks (docs/COMPILER.md, Sentinels): None follows
    TRUESTAR_SENTINELS (default off), True is nan and div, "all" or a list of nan, inf, overflow,
    div. Every compiled variant carries them; their flag words are pinned host memory, outside the
    device memory plan. ``sentinel_read``: "call" or "deferred".

    ``accept_ill_conditioned`` (float32 only, default False): an output over its float64 bar is judged
    by the bound derived from the program (``end_to_end`` below): one within it is accepted with a
    TS784 warning (a correct float32 execution is as far off, so the program, not the kernels, loses
    the digits; ``derived_accepts``), one beyond it is refused, and the error names how far an
    independent float32 evaluation of the same program (the reference interpreter in float32) is from
    float64. With True, an output within 4x of that distance is accepted before the derivation runs,
    listed in ``conditioning`` and reported by a TS782 warning. Use it for ill conditioned steps such
    as AdamW's first update (docs/TRAINING.md). No output over the bar is ever accepted silently.

    ``end_to_end``: how the first call's end to end check judges each float output against float64.
    "bar": within a fixed bar (BASE_TOL times 4 sqrt(kernels)), or over it within the bound derived
    from the program itself (truestar.tolerance: error model runs propagated op by op,
    docs/TOLERANCE.md), named by a TS784 warning; the derivation runs only when an output is over the bar. "derived": every float
    output by its derived bound alone, also one within the bar: catches errors smaller than the bar
    (a wrong weight decay sign) at the cost of the derivation (about ten float64 runs of the program)
    on the first call. "noise" (float32 programs; others use "derived"): every float output within
    NOISE_FACTOR times the distance from float64 of an independent correct float32 evaluation of the
    same program (the reference interpreter in float32), both measured against the float64 reference
    taking this run's decisions at near ties (comparisons and argmax decided the other way than
    float64 on operands within float32 noise of each other, named in ``near_ties`` and a TS783
    warning); an output computed from other outputs (a new weight from its new moments) is judged
    from their compiled values (docs/history/TRAINING_LOG.md, Verified by default). "auto" (default): "noise"
    for a float32 call that writes the caller's state in place (``update=`` or ``donate=True``, as a
    training loop calls its step: an error there carries into every later step), "derived" for such
    a call in another dtype, "bar" otherwise. In every mode a float32 call records the cell each
    max pool gradient window chose and adjudicates it by the near tie rule of "noise": one that
    differs from float64 away from a near tie is refused, one on a near tie is named and replayed.

    ``mixed`` (bfloat16 or float16 only): every value keeps its declared dtype. Values declared in
    the working precision (the low precision casts and contractions of an autocast step) are computed
    in it with float32 accumulation; values declared float32 or float64 (master weights, gradients
    after their cast back, optimizer state, the loss, the loss scale) are float32 islands. Without it
    the program's dtype is the one holding the most elements and every value is computed in the
    working precision (docs/TRAINING.md, Mixed precision, compiled).

    ``graphs``: "auto" (default) replays a CUDA program from a CUDA graph from its second ordinary
    call at the same input shapes, the graph recorded after a verified call and checked bitwise
    against it, so the outputs keep their bits (docs/COMPILER.md, Automatic graphs); "off" (or
    TRUESTAR_GRAPHS=off) keeps every call an ordinary call.

    ``portable_tensor_cores`` (NVIDIA sm_80 and newer, AMD): float16, bfloat16 and TF32 dot products run
    as exact tensor core blocks with all rounding in a fixed order, so the result bits are the same
    on Ampere, Ada, Hopper and Blackwell (docs/PORTABLE_TC.md) and on AMD GPUs, where every block uses
    the integer engine. Implies deterministic. Refused with TS1330 to TS1332 where it cannot apply.

    ``same_bits``: the cross vendor mode (docs/CROSS_VENDOR.md): portable tensor cores, deterministic,
    and every kernel compiled with round once math and order free row sums, so a program's outputs
    have the same bits on NVIDIA and AMD GPUs. Ops outside Truestar kernels (fallbacks) keep the
    vendor's bits and are listed in the report as usual.

    Args:
        program: the IR program to compile.
        device: "cuda" (default), "rocm", "cpu" or "metal".
        dtype: "float32" (default), "float16" or "bfloat16".
        verify: None (default, follows TRUESTAR_VERIFY, which checks the first run), "all" or "off".
        allow_tf32: None (default) follows PyTorch's float32 matmul precision at every call; True or False pins it.
        allow_fallback: True (default); False refuses programs that need the fallback path.
        deterministic: None (default) follows ``torch.are_deterministic_algorithms_enabled()``; True or False pins it.
        memory_budget: a size in bytes or a string such as "6 GiB" that the planned peak must not exceed; None
            (default) sets no budget; "min" (with recompute=True and memory_dims) recomputes down to the lowest
            peak the greedy pass reaches and makes that the budget.
        memory_dims: symbol values the memory is planned at, a dict; None (default) uses the largest declared values.
        recompute: False (default), True, "mincut", "offload" or "mincut+offload", how values are recomputed or
            offloaded to fit the budget.
        memory_reuse: True (default) frees values after their last reader and reuses dead buffers.
        sentinels: None (default, follows TRUESTAR_SENTINELS), True (nan and div), "all" or a list of nan, inf,
            overflow and div.
        sentinel_read: "call" (default) or "deferred", when the sentinel flags are read.
        library: names of ops to run through torch kernels instead of Truestar kernels (default none).
        accept_ill_conditioned: float32 only, False by default; True accepts an output within 4x of an independent
            float32 evaluation's distance from float64 (TS782). Without it an output over the bar passes only within
            its derived bound, with a TS784 warning.
        graphs: "auto" (default) or "off", whether a CUDA program is replayed from CUDA graphs.
        portable_tensor_cores: True makes half and TF32 dot products exact tensor core blocks with the same bits on
            every supported GPU (default False).
        end_to_end: "auto" (default), "bar", "derived" or "noise", how the first call's end to end check judges each
            float output.
        mixed: bfloat16 or float16 only; True keeps every value's declared dtype (default False).
        same_bits: True compiles the cross vendor mode, the same bits on NVIDIA and AMD GPUs (default False).
        hidden: test hooks passed to the kernel compiler.

    Returns:
        A CompiledProgram, called with a list of input tensors; it returns a list of output tensors, and ``.report``
        is the CompileReport.

    Raises:
        TS420: the planned peak memory exceeds ``memory_budget``, before any launch.
        TS421: ``recompute`` produced a value that is not bitwise equal.
        TS1330: ``portable_tensor_cores`` cannot apply on this backend (TS1331 and TS1332 for an unproven device and
            an unsupported block).
        ProgramMismatchError: at a verified call, when an output is over its float64 bar and beyond the bound derived
            from the program (an output within that bound is returned with a TS784 warning).
    Example:
        import torch
        from truestar import compiler, ir

        model = torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.Tanh()).eval()
        x = torch.randn(2, 4, generator=torch.Generator().manual_seed(0))
        cp = compiler.compile_program(ir.import_module(model, (x,)), "cpu", "float32")
        (y,) = cp([x])
        assert y.dtype == torch.float32 and torch.allclose(y, model(x), atol=1e-5)
        assert cp.report.counts()["fallback"] == 0
        print(cp.report.counts()["kernel"], "kernel(s)")
    """
    _warm_cpu(device)
    from ..ir.split_import import ProgramChain
    if isinstance(program, ProgramChain):     # nonzero, masked_select: every part compiled (ir/split_import.py)
        from ..ir.split_import import compile_chain
        # every option reaches every part: a chain that dropped end_to_end, accept_ill_conditioned,
        # same_bits or memory_budget compiled its parts under other rules than the caller asked for
        kw = dict(verify=verify, allow_tf32=allow_tf32, allow_fallback=allow_fallback, deterministic=deterministic,
                  memory_budget=memory_budget, memory_dims=memory_dims, recompute=recompute,
                  memory_reuse=memory_reuse, sentinels=sentinels, sentinel_read=sentinel_read, library=library,
                  accept_ill_conditioned=accept_ill_conditioned, graphs=graphs,
                  portable_tensor_cores=portable_tensor_cores, end_to_end=end_to_end, mixed=mixed,
                  same_bits=same_bits, **hidden)
        return compile_chain(program, device, dtype, **kw)
    if graphs not in ("auto", "off"):
        raise ValueError(f"[TS1823] graphs must be 'auto' or 'off', not {graphs!r}")
    if end_to_end not in ("auto", "bar", "derived", "noise"):
        raise ValueError(f"[TS1823] end_to_end must be 'auto', 'bar', 'derived' or 'noise', not {end_to_end!r}")
    cp = CompiledProgram(program, _options(device, dtype, allow_tf32, hidden, deterministic, memory_reuse,
                                           sentinels, sentinel_read, library, accept_ill_conditioned,
                                           portable_tensor_cores, mixed, same_bits),
                         verify, allow_fallback, memory_budget, memory_dims, recompute)
    if graphs == "off":
        cp.auto_graphs = False
    cp.end_to_end = end_to_end
    return cp


def _warm_cpu(device) -> None:
    """On a machine that never built Truestar's shared CPU kernels: start their compiles in worker
    processes now, while the program is traced and lowered (kernel/cpu_shared.warm_start)."""
    if str(device).split(":")[0] != "cpu":
        return
    try:
        from ..kernel import cpu_shared
    except ImportError:         # no numba: the CPU backend refuses later, with its own message
        return
    cpu_shared.warm_start()


class CompiledExecutor(Executor):
    """Runs programs through Truestar kernels on ``device`` in ``dtype``.

    ``verify``: None follows TRUESTAR_VERIFY (default: check the first run), "all" checks every run,
    "off" is for debugging only. ``allow_fallback=False`` refuses programs that need the fallback path.
    ``allow_tf32``: None (default) follows PyTorch's float32 matmul precision at every call; True or
    False pins it; ``deterministic`` likewise follows ``torch.are_deterministic_algorithms_enabled()``
    (see compile_program).
    ``sentinels``: compiled in runtime checks, raising SentinelError with the op, the line and the first
    offending element (True: nan and div; "all"; or a list of nan, inf, overflow, div). Off by default.

    Pass it as ``executor=`` to ``@truestar.native`` or ``truestar.train_step``, or install it with
    ``set_default_executor``. Each program is compiled once in ``prepare`` and every compiled program
    is checked against the float64 reference interpreter (on its first run by default). Outputs come
    back on ``device`` in ``dtype``; there is never a silent fallback to another device.

    Args:
        device: "cuda" (default), "rocm", "cpu" (numba kernels) or "metal".
        dtype: "float32" (default), "float16" or "bfloat16" (also "f32", "f16", "bf16", "half");
            float64 is the reference interpreter, not this executor.
        verify: None (default, follows TRUESTAR_VERIFY: check the first run), "all" or "off".
        allow_tf32: None (default, follows PyTorch's float32 matmul precision at every call), True or False.
        allow_fallback: True (default); False refuses programs that need the fallback path.
        deterministic: None (default, follows ``torch.are_deterministic_algorithms_enabled()``), True
            makes contraction results independent of the batch size, False.
        memory_budget: bytes or a string such as "6 GiB"; a program whose planned peak exceeds it is
            refused before any launch. Default None, no budget.
        memory_dims: symbol values to plan the memory at; default None, the largest declared values.
        recompute: False (default); True, "mincut", "offload" or "mincut+offload" recompute or offload
            stored values until the plan fits ``memory_budget`` (docs/MEMORY.md).
        memory_reuse: True (default); False holds every value to the end of the call.
        sentinels: compiled in runtime checks as above; default None (follows TRUESTAR_SENTINELS, off).
        sentinel_read: "call" (default) or "deferred".
        library: op names (``conv2d``, ``max_pool2d``, ``avg_pool2d``, ``adaptive_avg_pool2d``) run
            through torch library kernels instead of Truestar kernels; default none.
        accept_ill_conditioned: False (default); True (float32 only) accepts an output within 4x of an
            independent float32 evaluation's distance from float64, with a TS782 warning. Without it an
            output over the float64 bar passes only within its derived bound, with a TS784 warning.
        policy_invariant: False (default); True is the policy invariant mode of truestar.onpolicy:
            deterministic contractions and one attention launch config per dtype with no split KV, so a
            row's bits do not depend on the batch, its padding, its query count or the cache capacity
            (docs/ONPOLICY.md).
        same_bits: False (default); True is the cross vendor mode of ``compile_program(same_bits=True)``
            (docs/CROSS_VENDOR.md) for every program this executor prepares.
    Returns:
        The executor. ``prepare(program)`` returns a ``CompiledProgram`` (called with a list of input
        tensors, it returns the list of outputs; ``.report`` is the compile report). ``name`` is
        ``"compiled:<device>:<dtype>"``, ``compile_count`` the number of programs prepared,
        ``programs`` the list of them and ``last`` the newest.
    Raises:
        ValueError: for an unknown device, an unsupported dtype (float64 included), an unknown
            ``library`` op or a bad ``sentinel_read``.
        RuntimeError: when "cuda" is asked for on a machine without CUDA.
        TS022 (MissingDependencyError): when "cpu" is asked for and numba is not installed.
        TS883 (RocmUnavailable): when "rocm" is asked for without a ROCm build of torch and an AMD GPU.
        TS840 (MetalUnavailable): when "metal" is asked for on a machine that cannot run it.
        TS420 (MemoryBudgetError): when a program's planned peak exceeds ``memory_budget``, before any launch.
        ProgramMismatchError: at a verified call, when a compiled output disagrees with the float64 reference.
        TypeError: for an unknown keyword option.
    Example:
        import torch
        import truestar
        from truestar import Tensor, ops
        from truestar.compiler import CompiledExecutor

        ex = CompiledExecutor("cpu", "float32")
        assert ex.name == "compiled:cpu:float32"

        @truestar.native(executor=ex)
        def layer(x: Tensor["B", 16], w: Tensor[16, 8], b: Tensor[8]) -> Tensor["B", 8]:
            return ops.relu(x @ w + b) * 2.0

        g = torch.Generator().manual_seed(0)
        w, b = torch.randn(16, 8, generator=g), torch.randn(8, generator=g)
        for batch in (1, 4, 9):
            x = torch.randn(batch, 16, generator=g)
            y = layer(x, w, b)
            assert y.dtype == torch.float32 and y.device.type == "cpu"
            assert torch.allclose(y, torch.relu(x @ w + b) * 2.0, rtol=1e-4, atol=1e-4)
        assert ex.compile_count == 1          # one compiled program for every batch size
    """

    name = "compiled"

    def __init__(self, device: str = "cuda", dtype: str = "float32", *, verify: Optional[str] = None,
                 allow_tf32: Optional[bool] = None, allow_fallback: bool = True,
                 deterministic: Optional[bool] = None, memory_budget: Any = None,
                 memory_dims: Optional[Dict[str, int]] = None, recompute: bool = False, memory_reuse: bool = True,
                 sentinels: Any = None, sentinel_read: str = "call", library: Sequence[str] = (),
                 accept_ill_conditioned: bool = False, policy_invariant: bool = False, same_bits: bool = False,
                 **hidden: Any) -> None:
        self.options = _options(device, dtype, allow_tf32, hidden, deterministic, memory_reuse, sentinels,
                                sentinel_read, library, accept_ill_conditioned, same_bits=same_bits,
                                policy_invariant=policy_invariant)
        self.memory = dict(memory_budget=memory_budget, memory_dims=memory_dims, recompute=recompute)
        self.device = self.options.platform or self.options.device
        self.dtype = self.options.dtype
        _warm_cpu(device)
        self.verify = verify
        self.allow_fallback = allow_fallback
        self.compile_count = 0
        self.programs: List[CompiledProgram] = []
        self.name = f"compiled:{self.device}:{self.dtype}"

    def prepare(self, program: Program) -> CompiledProgram:
        """Compile a program for this executor's device and dtype.

        Args:
            program: the IR ``Program`` to compile.
        Returns:
            A ``CompiledProgram``. Each call compiles anew, adds one to ``compile_count`` and appends the result to
            ``programs``.
        """
        cp = CompiledProgram(program, self.options, self.verify, self.allow_fallback, **self.memory)
        self.compile_count += 1
        self.programs.append(cp)
        return cp

    @property
    def last(self) -> CompiledProgram:
        """The most recently compiled program (``programs[-1]``); IndexError before the first ``prepare``."""
        return self.programs[-1]


# ----------------------------------------------------------------------------- export runner seam

class _CompiledOn(dict):
    """The compiled forms of one Program, by (device, dtype), kept on the program itself so they are
    freed with it. A module level cache keyed by id(program) held every program a process had run
    through the export runner, with its weights, for as long as the process lived (A12). A copy of
    the program, or a pickled one, starts without them."""

    def __copy__(self):
        return _CompiledOn()

    def __deepcopy__(self, memo):
        return _CompiledOn()

    def __reduce__(self):
        return (_CompiledOn, ())


_ON = "_ts_export_compiled"


def _compiled_on(program: Program) -> "_CompiledOn":
    memo = program.__dict__.get(_ON)
    if not isinstance(memo, _CompiledOn):
        memo = _CompiledOn()
        program.__dict__[_ON] = memo
    return memo


def export_executor(device: str, dtype: str = "float32") -> Callable[[Program, Sequence[torch.Tensor]], List]:
    """An executor function for ``truestar.export.runner.register_executor``: compiles each program
    once per device and precision and reuses it for every later call.

    Args:
        device: the device the programs are compiled for, such as "cuda" or "cpu".
        dtype: the float precision, "float32" by default.

    Returns:
        A function ``run(program, inputs)`` that returns the list of output tensors; it has a ``.compiled(program)``
        attribute that returns the CompiledProgram.
    """
    def run(program: Program, inputs: Sequence[torch.Tensor]) -> List[torch.Tensor]:
        memo = _compiled_on(program)
        hit = memo.get((device, dtype))
        if hit is None or hit[0] is not program:      # a shallow copy shares the holder, not the entry
            hit = (program, compile_program(program, device, dtype))
            memo[(device, dtype)] = hit
        return hit[1](list(inputs))

    run.compiled = lambda program: _compiled_on(program)[(device, dtype)][1]
    return run


def register_export_executors() -> List[str]:
    """Register "cuda", "cpu", "metal" and their ":float16" forms with the export runner. Idempotent."""
    from ..export import runner
    names = []
    for device in DEVICES:
        for dtype in ("float32", "float16"):
            name = device if dtype == "float32" else f"{device}:{dtype}"
            if name not in runner.EXECUTORS:
                runner.register_executor(name, export_executor(device, dtype))
            names.append(name)
    return names
