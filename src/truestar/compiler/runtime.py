"""Compiled programs: the steps a lowered program runs, and the checks built into them.

A compiled program is a flat list of steps over a slot array:

* kernel: one fused Truestar kernel (Triton on the GPU, numba on the CPU);
* layout: views and copies (reshape, permute, expand, select, slice, cat), no arithmetic;
* create: constant tensors (full, arange);
* library: convolution and pooling through torch, a declared library kernel;
* random: the keyed generator's own kernel (Triton on the GPU, numba on the CPU, docs/RANDOM.md),
  checked bit for bit against the reference interpreter on the first run;
* host: integer bookkeeping on the CPU (a dim as a scalar, a loop counter);
* fallback: the float64 reference implementation of an op that has no kernel lowering yet;
* cond, loop: control flow whose regions are compiled programs of the same kind.

Verification. On the first run of every program and of every region, each kernel group and each
library step is compared with the float64 reference implementation of the IR ops it covers, on
the inputs that step really received. The first run of the whole program is also compared end to
end with the reference interpreter. A mismatch raises ``ProgramMismatchError`` naming the region
and the op; the wrong result is never returned.

Where the float64 reference runs (since 2026-11-24): for a CUDA program, on the same GPU when the
check is big enough (``check_device``), else on the CPU as before. Same implementations, same
tolerances, same schedule; only float64 rounding differs (docs/COMPILER.md, Verification).
"""

from __future__ import annotations

import copy
import math
from ..ir.rowpatch import RowPatch, patchable as _patchable
from ..ir import rowpatch as _rowpatch
import os
import threading
import time
from dataclasses import replace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from .. import kernel as K
from .. import progress as _progress
from ..ir import reference as iref
from ..ir.core import IRError, Node, Program, TensorType, Value, symbol
from ..kernel import reference as kref
from ..kernel import verify as kverify
from ..kernel.verify import KernelMismatchError
from .lower import DimTable, KernelSpec, Lowering, NotLowerable, Options, kind_of

STATS = {"programs": 0, "kernels": 0, "regions": 0}
STALL_CHECK_FROM = 256     # while loops: first iteration at which a stalled loop is looked for
STALL_CHECK_EVERY = 256
# Convolution weight gradients and their updates on a second CUDA stream (Plan._side_ops): the same
# launches on the same operands; False keeps them in the plain order (a measurement hook).
WGRAD_STREAM = True


class NearTieWarning(UserWarning):
    """TS783: a verified call took decisions (comparisons, argmax, max pool winners, topk routes) the
    other way than float64 on operands within rounding noise of each other, and was judged against the float64 reference
    taking those decisions. Each decision is named with its numbers and listed in
    ``CompiledProgram.near_ties``."""


class IllConditionedWarning(UserWarning):
    """TS782: an output over the end to end float64 bar was accepted because the caller asked for it
    (accept_ill_conditioned=True) and an independent float32 evaluation of the program is as far off
    float64 (within 4x). Each accepted output is named with its numbers and listed in
    ``CompiledProgram.conditioning``."""

    code = "TS782"


class DerivedBoundAcceptWarning(UserWarning):
    """TS784: an output over its end to end float64 bar was accepted because it is within the bound
    derived from the program (docs/TOLERANCE.md): every correct execution in this precision is about
    as far from float64 on these inputs, so the compiled kernels are right, but the program itself
    loses its digits there (a cancelling formula, a huge offset). Each output is named with its
    numbers and listed in ``CompiledProgram.derived_accepts``; ``truestar.check`` names the op."""

    code = "TS784"


class VerifierFaultWarning(UserWarning):
    """TS1655: a derivation or independent evaluation inside the float64 checks crashed. The check
    falls back as it would without that evaluation (the fixed bar, or a refusal), but the crash is
    named with its place instead of passing for "no derivation" (until 2026-11-28 a device mismatch
    in every CUDA region derivation refused correct kernels this way)."""

    code = "TS1655"


# Conditions under which an evaluation inside the checks is legitimately not available: an op the
# reference interpreter or the error model does not cover, a reference that is not deterministic.
# Anything else raised there is a fault of the verifier itself.
def _not_available(exc: BaseException) -> bool:
    from ..tolerance import NondeterministicReferenceError
    return isinstance(exc, (IRError, NotImplementedError, NondeterministicReferenceError))


def _verifier_fault(where: str, exc: BaseException) -> str:
    """Name a crash inside the checks (TS1655) unless it is a not available condition. Returns the
    text for an error message ("" for a not available condition)."""
    if _not_available(exc):
        return ""
    import warnings
    text = (f"[TS1655] the float64 checks could not evaluate {where}: {type(exc).__name__}: "
            f"{str(exc)[:300]}. This is a bug in Truestar's verifier; the verdict falls back as if that "
            f"evaluation did not exist.")
    warnings.warn(VerifierFaultWarning(text), stacklevel=3)
    if os.environ.get("TRUESTAR_VERIFY_FAULTS", "").strip().lower() == "raise":
        raise exc
    return text


class ProgramMismatchError(AssertionError):
    """A compiled program disagrees with the float64 reference interpreter. Names the region and op.

    Args:
        message: the text of the error.
        program: the name of the program ("" by default).
        region: the region of the first difference ("" by default).
        op: the op that first differs ("" by default).
        value: the IR value that differs ("" by default).
        ops: the ops involved, a sequence (default empty).
        error: the measured error (nan by default).
        tolerance: the bound it was judged by (nan by default).
        stage: the stage of the check that failed ("" by default).
        near_ties: the near tie decisions found, a sequence of dicts (default empty).
        out: the value the device computed, to name the first divergent element (None by default).
        ref: its float64 reference (None by default).
        hint: the "fix:" line; derived from the stage and the divergence when empty ("" by default).
        mixed: a mixed precision verdict, for the hint (False by default).
        decisions: decisions went the other way than float64, for the hint (False by default).

    Besides the fields above it carries ``divergence`` (kernel/diverge.first_divergence: shape, dtype,
    the first divergent element with the device's and float64's numbers, the worst one, how many are
    over the bar; None when not known) and ``hint``. The message ends with both. ``code`` is TS2178
    (subclasses carry their own).
    """

    code = "TS2178"

    def __init__(self, message: str, *, program: str = "", region: str = "", op: str = "", value: str = "",
                 ops: Sequence[str] = (), error: float = math.nan, tolerance: float = math.nan, stage: str = "",
                 near_ties: Sequence[Dict[str, Any]] = (), out: Any = None, ref: Any = None, hint: str = "",
                 mixed: bool = False, decisions: bool = False):
        from ..kernel import diverge
        self.divergence = None
        if out is not None and ref is not None:
            try:
                self.divergence = diverge.first_divergence(out, ref, tolerance if tolerance == tolerance else 0.0)
            except Exception:  # noqa: BLE001 (the scan only adds detail; the mismatch is raised anyway)
                self.divergence = None
        self.hint = hint or diverge.fix_hint(stage, self.divergence, op, mixed=mixed, decisions=decisions)
        where = diverge.describe(value, self.divergence)
        tail = (f"\n  where: {where}" if where else "") + f"\n  {self.hint}"
        end = "\nThe result was not returned"
        if end in message:                   # before the closing sentence, which stays last
            head, _, rest = message.partition(end)
            message = head + tail + end + rest
        else:
            message = message + tail
        super().__init__(message)
        # end to end only: when non empty, the mismatch is fully explained by these comparisons, decided
        # the other way than float64 on values within rounding of a tie (CompiledProgram._branch_flips)
        self.near_ties = list(near_ties)
        self.ill_conditioned = bool(self.near_ties)
        self.program = program
        self.region = region
        self.op = op
        self.value = value
        self.ops = list(ops)
        self.error = error
        self.tolerance = tolerance
        self.stage = stage


class FallbackNotAllowed(IRError):
    """TS2163: the program needs the fallback path and the executor was created with allow_fallback=False.

    Args:
        message: the text of the error, which names each op that needs the fallback path, its node and why.
    Attributes:
        code: "TS2163".
        ops: the ATen or IR op of each step that would fall back, in program order.
    """

    code = "TS2163"

    def __init__(self, message: str, ops=()):
        super().__init__(message)
        self.ops = list(ops)


class RecomputeMismatchError(ProgramMismatchError):
    """TS421: a recomputed value is not bitwise equal to the value it replaces. Names the value,
    the ops and the source line. The result is not returned."""

    code = "TS421"


class RecomputeHashMismatchError(RecomputeMismatchError):
    """TS1950: under TRUESTAR_RECOMPUTE_HASH=1, a recomputed value on a later call does not hash to the
    bits of the value it replaces. The result is not returned."""

    code = "TS1950"


def recompute_hash_enabled() -> bool:
    """TRUESTAR_RECOMPUTE_HASH=1 (default 0): later calls of a program with recompute steps compare a
    hash of every recomputed value with the hash of the stored one (``Plan._run_hashed``)."""
    return os.environ.get("TRUESTAR_RECOMPUTE_HASH", "0").strip().lower() in ("1", "on", "true", "yes")


def value_hash(t: torch.Tensor) -> str:
    """sha256 of a tensor's dtype, shape and element bits (row major), on the host. Exact: two values
    hash alike only when their bits are equal (up to a sha256 collision)."""
    import hashlib
    h = hashlib.sha256(f"{t.dtype}{tuple(t.shape)}".encode())
    x = t.detach().reshape(-1).contiguous()
    if x.dtype.is_floating_point or x.is_complex():
        x = x.view(torch.uint8)
    h.update(x.cpu().numpy().tobytes())
    return h.hexdigest()


def bitwise_equal(a: torch.Tensor, b: torch.Tensor) -> Tuple[bool, int]:
    """(equal, number of differing entries), comparing bits (NaN payloads and signed zeros too)."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return False, -1
    if a.dtype.is_floating_point:
        view = {8: torch.int64, 4: torch.int32, 2: torch.int16, 1: torch.int8}[a.element_size()]
        a, b = a.contiguous().view(view), b.contiguous().view(view)
    ne = a != b
    n = int(ne.sum())
    return n == 0, n


# ----------------------------------------------------------------------------- runtime context


class Runtime:
    """Per call facts shared by every step: evaluated dims, symbol bindings, the verify mode."""

    __slots__ = ("dims", "values", "bindings", "mode", "opts", "stats", "cache", "pending", "checked", "chk",
                 "node", "timer", "update", "decisions", "round16", "quant_boundary", "on_output", "tight", "kenv",
                 "after_step", "sorts", "project", "tails", "flag_arena")

    def __init__(self, table: DimTable, values: Tuple[int, ...], mode: str, opts: Options):
        self.values = values
        self.dims = table.evaluate(values)
        self.bindings = {symbol(s): v for s, v in zip(table.symbols, values)}
        self.mode = mode
        self.opts = opts
        self.stats = {"checks": 0, "max_error": 0.0, "seconds": 0.0, "gpu_checks": 0}
        self.cache: Dict[Any, torch.Tensor] = {}   # constants that depend only on the symbol values
        self.pending: List[Tuple[torch.Tensor, str]] = []   # index checks read once, after the run
        self.checked: Dict[Any, torch.Tensor] = {}          # index tensors already checked in this run
        self.chk = None      # compiler.checks.ProgramChecks when compiled in checks are on
        self.node = None     # the IR node of the index step running (for bounds messages)
        self.timer = None    # compiler.profile timer when profiling
        # update=: env slot of each input the caller lets be written in place -> the program output
        # slots that must never take its buffer (every output but the one it is updated to hold)
        self.update = {}
        self.tight = False          # the call writes the caller's state: its checks get the small GPU headroom
        # during a verified run: id of every top level float comparison's value -> the decision this
        # run took (recorded by the region checks, from the values the step really received)
        self.decisions: Optional[Dict[int, Optional[torch.Tensor]]] = None
        # during a verified run: id of every 16 bit rounding whose pick goes into decisions (_round16)
        self.round16: Optional[set] = None
        # during a verified run: id of the output of every W8A8 quant_linear -> its float64 value from
        # the activations the device really fed it (recorded by its region check; the end to end
        # reference takes it, so the format's activation codes follow the device's float16 inputs at
        # that boundary and everything downstream is still checked in float64 at the usual bar)
        self.quant_boundary: Optional[Dict[int, Optional[torch.Tensor]]] = None
        # called as on_output(j, tensor) once output j of the program holds its final value, while
        # later steps are still being launched (a gradient bucket starts its sum there); None: off
        self.on_output = None
        # what kernel launches read from the environment (kernel/compiler._call_env), read once by a
        # program call for all its steps; None outside one (each launch then reads it)
        self.kenv = None
        # called as after_step(step) once each top level step of an unchecked run has been launched
        # (a CUDA graph recording copies its index verdicts to the host right after the last step
        # that checks an index, compiler/graphs.py); None: off
        self.after_step = None
        self.tails = False   # the plain step loop runs: a weight gradient may hand its last pass to its update
        # the id orders (compiler/scatter_owner.SortCache) of this run's CPU row scatters: every
        # scatter_add of the run that reads the same ids sorts them once; None until the first
        self.sorts = None
        # the opt in projection mode (TRUESTAR_VERIFY=first+project, compiler/project.py): False by default
        self.project = False
        # [int8 device tensor, next free byte] the index_copy verdicts of this call are written into
        # side by side (_flag_slot), so a CUDA graph recording copies them to the host in one copy
        self.flag_arena = None

    def raise_pending(self) -> None:
        """One host sync for every index check of the run (IndexStep): raise if any failed."""
        pending, self.pending = self.pending, []
        self.checked = {}
        self.sorts = None
        if not pending:
            return
        if all(f[0].device.type == "cpu" for f in pending):
            # host flags (a CPU program): read one by one, no stacked tensor; the host checks'
            # shared constants need no read at all. The first failing check is raised, as below
            no, yes = _HOST_FLAGS
            for f in pending:
                h = f[0]
                if h is no:
                    continue
                if h is yes or h.item():
                    from .checks import bounds_error
                    _, msg, op, node, index, size, unique = f
                    raise bounds_error(op, node, index, size, unique)
            return
        # one check is read where it is (a view): torch.stack of a single flag is a 1 byte device to
        # device memcpy, launched by every plain call and recorded in every CUDA graph replay of a
        # training step with one index check (a cross entropy target)
        flags = (pending[0][0].reshape(1) if len(pending) == 1
                 else torch.stack([f[0].reshape(()) for f in pending]))
        if flags.is_cuda and torch.cuda.is_current_stream_capturing():
            # inside a CUDA graph capture (CompiledTrainStep(graph=True)): no host read is allowed.
            # The flags are copied to pinned host memory inside the graph and read after each replay
            # (CAPTURED_PENDING, train/compiled.py), so a bad index in a replay still raises.
            # A bool flag is copied as it is: one copy node and no conversion kernel per step
            if flags.dtype != torch.bool:
                flags = flags.to(torch.int32)
            host = torch.zeros(len(pending), dtype=flags.dtype, pin_memory=True)
            host.copy_(flags, non_blocking=True)
            CAPTURED_PENDING.append((host, [p[1:] for p in pending]))
            return
        if bool(flags.any()):
            from .checks import bounds_error
            hit = next(f for f, h in zip(pending, flags.tolist()) if h)
            _, msg, op, node, index, size, unique = hit
            raise bounds_error(op, node, index, size, unique)


# (pinned host flags, pending entries) recorded by Runtime.raise_pending during a CUDA graph capture
CAPTURED_PENDING: List[Tuple[torch.Tensor, list]] = []


def _ref_form(t: torch.Tensor, kind: str, device: Optional[torch.device] = None) -> torch.Tensor:
    """The tensor a step read, in the form the reference implementation takes (float64, on the CPU
    unless ``device`` says where the reference runs)."""
    t = t.detach()
    if device is None:
        if kind == "f":
            return kverify.to_host_f64(t)
        if kind == "b":
            return (t != 0).cpu() if t.dtype != torch.bool else t.cpu()
        return t.cpu()
    if kind == "f":
        return t.to(device, torch.float64)
    if kind == "b":
        return (t != 0).to(device) if t.dtype != torch.bool else t.to(device)
    return t.to(device)


GPU_BUDGET_MB = 2048     # the cap when the device's free memory cannot be read
GPU_RESERVE_MB = 1024    # the adaptive cap leaves at least this much of the device free ...
GPU_RESERVE_FRACTION = 0.10   # ... or this fraction of its total memory, whichever is larger
DERIVE_RUNS = 5          # a derived tolerance holds about this many float64 runs at once (3.5 without its memo)


def gpu_budget_bytes(device=None) -> int:
    """The largest estimated float64 working set one check may run with on ``device``.

    TRUESTAR_VERIFY_GPU_MB set: that fixed number, as before 2026-11-29. Unset (default): what the
    device can give now, its free memory plus what torch's caching allocator holds unused, less a
    reserve of GPU_RESERVE_MB or GPU_RESERVE_FRACTION of its total, whichever is larger. A fixed
    2048 MB sent most large checks on a 16 GB card to the CPU (about 270 s per attention case);
    the cap now follows the card and what is left on it. ``gpu_room`` still bounds how far a check
    may raise the program's own peak. Without ``device`` or a readable CUDA device: GPU_BUDGET_MB."""
    env = os.environ.get("TRUESTAR_VERIFY_GPU_MB")
    if env is not None and env.strip():
        try:
            return int(float(env) * 2 ** 20)
        except ValueError:
            return GPU_BUDGET_MB * 2 ** 20
    got = free_less_reserve(device)
    return GPU_BUDGET_MB * 2 ** 20 if got is None else got


def free_less_reserve(device) -> Optional[int]:
    """Bytes a check may take on ``device`` now: its free memory plus what torch's caching allocator
    holds unused, less max(GPU_RESERVE_MB, GPU_RESERVE_FRACTION of its total), and never more than
    the process may still reserve under a per process cap (``process_cap_left``). None when the
    device's memory cannot be read."""
    if device is None:
        return None
    try:
        free, total = torch.cuda.mem_get_info(device)
        unused = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    except Exception:  # noqa: BLE001 (no CUDA memory statistics)
        return None
    reserve = max(GPU_RESERVE_MB * 2 ** 20, GPU_RESERVE_FRACTION * total)
    got = max(0, int(free + max(unused, 0) - reserve))
    cap = process_cap_left(device)
    return got if cap is None else min(got, cap)


def process_cap_left(device) -> Optional[int]:
    """Bytes torch's caching allocator may still reserve on ``device`` when this process is capped
    below the whole card (``torch.cuda.set_per_process_memory_fraction``), else None. The device's
    free memory says nothing about such a cap: a first call capped at 1.2x eager's steady peak saw
    14 GB free and kept its checks' copies and float64 blocks on the GPU, then ran out of memory in
    its own launches (2026-12-01, tests/test_memory_rows.py). Only memory not reserved yet counts:
    torch's unused cache is split in blocks a check cannot rely on."""
    try:
        frac = torch.cuda.get_per_process_memory_fraction(device)
    except Exception:  # noqa: BLE001 (an older torch, or no CUDA)
        return None
    if frac is None or frac >= 1.0:
        return None
    try:
        total = torch.cuda.get_device_properties(device).total_memory
        return max(0, int(frac * total) - int(torch.cuda.memory_reserved(device)))
    except Exception:  # noqa: BLE001
        return None


# torch.cuda.CUDAGraph objects made since this module was imported (_track_graphs): complete when CUDA
# was not initialized before that import, since no graph can be made without CUDA
_graphs: "weakref.WeakSet" = None
_graphs_complete = False


def _track_graphs() -> None:
    """Keep a weak reference to every torch.cuda.CUDAGraph made from now on (its __new__), so the
    check below needs no scan of every object. A scan of gc.get_objects() took 0.13 s of an encoder
    cold first result (L40S, 2026-12-06). Only when CUDA is not initialized yet: a graph made
    before cannot be seen here, so the scan stays the rule then."""
    global _graphs, _graphs_complete
    try:
        import weakref
        if torch.cuda.is_initialized():
            return
        cls = torch.cuda.CUDAGraph
        if getattr(cls, "_truestar_tracked", False):
            _graphs, _graphs_complete = cls._truestar_graphs, True
            return
        orig = cls.__new__
        seen = weakref.WeakSet()

        def __new__(c, *a, **k):
            o = orig(c, *a, **k)
            seen.add(o)
            return o
        cls.__new__ = staticmethod(__new__)
        cls._truestar_tracked, cls._truestar_graphs = True, seen
        _graphs, _graphs_complete = seen, True
    except Exception:  # noqa: BLE001 (another torch layout: the scan)
        _graphs_complete = False


_track_graphs()


def _receipt_binaries_match(rec: Dict[str, Any], col) -> bool:
    """True when the kernel binaries a replay launched (``col.binaries``, by sha256, truestar._binsink)
    are the ones the record's check receipt names; a record without a receipt names none to compare."""
    r = rec.get("receipt")
    if not isinstance(r, dict):
        return True
    return sorted(col.binaries) == r.get("binaries")


def _no_live_cuda_graph() -> bool:
    """True when no stream is capturing and no torch.cuda.CUDAGraph object is alive in the process:
    by the objects _track_graphs saw made, or else by the garbage collector's object list (once per
    verified call, never per replay). False whenever that cannot be told."""
    try:
        if torch.cuda.is_current_stream_capturing():
            return False
        if _graphs_complete:
            return len(_graphs) == 0
        cls = torch.cuda.CUDAGraph
        import gc
        return not any(isinstance(o, cls) for o in gc.get_objects())
    except Exception:  # noqa: BLE001
        return False


def release_check_workspaces() -> None:
    """Give back the cuBLAS workspaces the float64 checks of a verified call made (8.125 MiB per
    stream by default). Truestar's kernels never call cuBLAS, but its float64 references do
    (torch.einsum), and torch keeps a workspace for the life of the process: a causal attention whose
    PyTorch peak is its 16 MiB output held 8.125 MiB more after its first call than its own buffers
    (2026-12-01, tests/test_memory_rows.py). Code that calls cuBLAS later allocates one again, the
    same size; no result depends on where it sits.

    Only while no CUDA graph is alive in the process and no stream is capturing: a
    recorded graph replays its cuBLAS calls into the workspace it captured by address (a user's
    torch.cuda.graph, torch.compile's graph trees, a Truestar recording), and releasing that
    workspace would let later tensors take its memory and be overwritten by a replay. Then the
    workspace is kept, as torch keeps it."""
    if not _no_live_cuda_graph():
        return
    fn = getattr(torch._C, "_cuda_clearCublasWorkspaces", None)
    if fn is not None:
        try:
            fn()
        except Exception:  # noqa: BLE001 (no CUDA, or a torch without it)
            pass


FLIPS_HOST_FRACTION = 0.5    # share of the host's available memory the branch flip diagnosis may hold


def _flips_over_budget(prog: Program, cpu_in, keep=()) -> Optional[str]:
    """None when the branch flip diagnosis (``_branch_flips``: a float64 reference run that frees every
    value after its last reader except ``keep``, the decisions and their operands) fits in
    FLIPS_HOST_FRACTION of the host memory available now, else the reason it is skipped. No skip when
    the host cannot say what is available."""
    from ..tolerance import _host_available
    avail = _host_available()
    if avail is None:
        return None
    try:
        need = iref.kept_peak_bytes(prog, cpu_in, keep)
    except Exception as exc:  # noqa: BLE001
        # as the GPU working set estimate (TS1655): the fault is named, and the diagnosis runs as before
        _verifier_fault("the float64 size of the branch decision diagnosis", exc)
        return None
    budget = int(FLIPS_HOST_FRACTION * avail)
    if need <= budget:
        return None
    return (f"the branch decision diagnosis was skipped: its float64 reference run, keeping the "
            f"{len(keep)} decision values and operands, peaks at about {need / 2 ** 30:.1f} GiB, over its budget "
            f"of {budget / 2 ** 30:.1f} GiB ({FLIPS_HOST_FRACTION:g} of the {avail / 2 ** 30:.1f} GiB of host "
            f"memory available)")


def _note_cut_accept(program: str, output: str, error: float, bar: float, cut: Dict[str, Any],
                     skipped: Optional[str]) -> str:
    """One line on the truestar.verify logger (level WARNING, so it shows without any logging set up)
    when the end to end check accepts an output over its bar by the cut verdict: the output is right
    given the outputs it is computed from. Says whether the branch decision diagnosis ran or was
    skipped for memory. Returns the line."""
    import logging
    line = (f"program {program!r}: output %{output} relative error {error:.3g} over its end to end bar "
            f"{bar:.3g}, accepted by the cut verdict: right given %{', %'.join(cut['cuts'])} (error "
            f"{cut['error']:.3g} <= bar {cut['bar']:.3g}, rms {cut['rms']:.3g} <= {cut['rms_bar']:.3g}); "
            + (skipped if skipped else "the branch decision diagnosis did not explain it"))
    logging.getLogger("truestar.verify").warning(line)
    return line


GPU_HEADROOM_MB = 512    # what the checks of a first call may add to the program's own peak on its GPU
GPU_HEADROOM_STATE_MB = 64    # the same for a call that writes the caller's state (a training step)
GPU_HEADROOM_FRACTION = 0.15


class _RoomAnchor(threading.local):
    peak: Optional[int] = None


_ANCHOR = _RoomAnchor()


class room_anchor:
    """For the duration of a checked call: the peak ``gpu_room`` measures against is the program's
    own, never one the checks raised. Without it a check's headroom came on top of the peak the
    checks before it had reached (a small GPT step whose warm calls peak at 253 MiB reached 1771 MiB
    in its first call with an empty cache; docs/history/TRAINING_LOG.md, GPU memory of a step against PyTorch).
    The anchor starts at the process peak when the call begins and follows the program's live bytes
    seen at each check (a lower bound of its peak), so checks that do not fit run on the CPU."""

    def __init__(self, device):
        self.device = device

    def __enter__(self):
        self.prev = _ANCHOR.peak
        try:
            _ANCHOR.peak = int(torch.cuda.max_memory_allocated(self.device))
        except Exception:  # noqa: BLE001 (no CUDA statistics)
            _ANCHOR.peak = None
        return self

    def __exit__(self, *exc):
        _ANCHOR.peak = self.prev
        return False


def gpu_room(nbytes: int, device, tight: bool = False) -> bool:
    """True when a check that needs ``nbytes`` of GPU memory may run on ``device``.

    A call that writes the caller's state in place (``tight``: a training step, sized to fill its
    GPU, pays for its first call once in thousands of steps) keeps the strict rule: the check must
    fit under the peak this process has already reached on ``device`` plus a headroom of 64 MiB or
    15% of that peak, whichever is larger, so verification never raises the step's GPU peak by more
    than that. (A GPT 2 small step that fits in 4 to 6 GiB in PyTorch ran out of a 15 GiB GPU in
    the float64 checks of its first call before this rule, 2026-11-28.)

    Any other call (2026-11-29): the check may also use what the device has free now
    (``free_less_reserve``: free memory and torch's unused cache, less max(1 GiB, 10% of the card)).
    Its float64 values are released to torch's cache when the check ends, and a check that still
    runs out of GPU memory runs on the CPU, with the same float64 math. A 4096 token attention
    forward (peak 768 MiB) used to send its kernel check's float64 reference to the CPU (about two
    minutes) under the strict rule.

    TRUESTAR_VERIFY_HEADROOM_MB set: the strict rule for every call, with that headroom for steps and
    other calls alike (before 2026-11-29 the default was 512 MiB for other calls): the old behaviour
    for users who want it."""
    default = GPU_HEADROOM_STATE_MB if tight else GPU_HEADROOM_MB
    env = os.environ.get("TRUESTAR_VERIFY_HEADROOM_MB")
    strict = tight or (env is not None and env.strip() != "")
    try:
        head = float(env if strict and env else default) * 2 ** 20
    except ValueError:
        head = default * 2 ** 20
    cap = process_cap_left(device)
    if cap is not None:
        # a capped process: the check and the rest of the program's own peak must both fit in what
        # the cap still allows (headroom over the peak is room the cap may not have)
        try:
            now = torch.cuda.memory_allocated(device)
            peak = _ANCHOR.peak if _ANCHOR.peak is not None else now
        except Exception:  # noqa: BLE001
            return False
        if nbytes + max(peak - now, 0) > cap:
            return False
    if not strict:
        got = free_less_reserve(device)
        if got is not None and nbytes <= got:
            return True
    try:
        peak = torch.cuda.max_memory_allocated(device)
        now = torch.cuda.memory_allocated(device)
    except Exception:  # noqa: BLE001 (no CUDA statistics: the size budget alone decides)
        return True
    if _ANCHOR.peak is not None:      # inside a checked call: the program's peak, not the checks'
        _ANCHOR.peak = max(_ANCHOR.peak, int(now))
        peak = _ANCHOR.peak
    return nbytes <= max(peak - now, 0) + max(head, GPU_HEADROOM_FRACTION * peak)


def host_room(nbytes: int) -> bool:
    """True when ``nbytes`` of float64 values fit in half of the host memory that is free now (always
    True when it cannot be read). The derived tolerance of a whole training step holds several
    float64 runs of the program; moved off the GPU it must not exhaust the host. Free memory is
    tolerance._host_available: the smaller of the system's available memory and what the process's
    cgroup memory limit leaves (2026-12-01: psutil alone saw the box's free RAM, so a job capped at
    8 GB by tsrun --mem planned for room the cap does not give it)."""
    try:
        from .. import tolerance as TL
        avail = TL._host_available()
    except Exception:  # noqa: BLE001
        return True
    return True if avail is None else nbytes <= 0.5 * avail


def check_device(opts: Options, work: int, peak_elements: int, like: torch.Tensor,
                 tight: bool = False) -> Optional[torch.device]:
    """Where one region check's float64 reference runs: ``like``'s CUDA device, or None for the CPU.

    The rule of the kernel layer (TRUESTAR_VERIFY_DEVICE): ``cpu`` always the CPU; ``gpu`` the GPU for
    every check of a CUDA program; ``auto`` (default) the GPU when the check's work reaches
    ``kernel.reference.GPU_MIN_WORK`` elements, because below that the CPU takes a few milliseconds and
    the GPU's first float64 use in a process costs 0.1 to 0.2 s. In every mode a check whose estimated
    float64 working set exceeds ``gpu_budget_bytes`` (TRUESTAR_VERIFY_GPU_MB, by default the device's
    free memory less a reserve), or does not fit beside the program (``gpu_room``), stays on the CPU,
    so the check never competes with the program for GPU memory."""
    if opts.device != "cuda" or like.device.type != "cuda":
        return None
    mode = kverify.verify_device()
    if mode == "cpu" or (mode == "auto" and work < kref.GPU_MIN_WORK):
        return None
    if 8 * peak_elements > gpu_budget_bytes(like.device) or not gpu_room(8 * peak_elements, like.device, tight):
        return None
    return like.device


def device_oom(e: BaseException) -> bool:
    """A CUDA allocation failure, however torch reports it: torch.cuda.OutOfMemoryError from the
    caching allocator, or torch.AcceleratorError "out of memory" from a library call (cuBLAS inside
    a float64 backward on an 8 GB card, G14 11-29)."""
    if isinstance(e, torch.cuda.OutOfMemoryError):
        return True
    acc = getattr(torch, "AcceleratorError", None)
    return acc is not None and isinstance(e, acc) and "out of memory" in str(e).lower()


def const_dtype(opts, declared: torch.dtype) -> torch.dtype:
    """The dtype an inlined float constant saturates to: the working dtype, or with ``mixed=True``
    float32 for a constant declared 32 bits or wider (a float32 island reads it: a mean's element
    count of 131072 saturated to float16's 65504 doubled a float16 step's gradients)."""
    if getattr(opts, "mixed", False) and declared.is_floating_point and torch.finfo(declared).bits >= 32:
        return torch.float32
    return opts.torch_dtype


def saturate_scalar(value: float, dtype: torch.dtype) -> float:
    """A finite float64 number beyond the working dtype's range becomes that dtype's largest finite
    number of the same sign, not an infinity. Hugging Face masks are ``torch.finfo(float64).min``
    in a float64 import and are multiplied by 0 (Mistral's sliding window): an infinity would give
    NaN where the float32 model, which uses ``torch.finfo(float32).min``, gives 0. NaN and infinities
    are kept."""
    big = torch.finfo(dtype).max
    if math.isfinite(value) and abs(value) > big:
        return math.copysign(big, value)
    return value


def ref_attrs(node, dtype: Optional[torch.dtype]) -> dict:
    """The attributes the float64 reference evaluates ``node`` with inside a kernel group checked in
    the working ``dtype``. A float ``full`` lowered as a kernel rule holds its value saturated to the
    working dtype (coverage_rules._full_rule), as a fill step and an inlined parameter do; the
    reference reads that same number. A Hugging Face mask of ``torch.finfo(float64).min`` in a float64
    import was compared as 1.8e308 against the kernel's float32 3.4e38 and every model failed its
    first call (relative error 1). Every other node keeps its attributes."""
    a = node.attrs
    v = a.get("value") if node.op == "full" else None
    if dtype is None or v is None or isinstance(v, bool) or not isinstance(v, (int, float))             or not node.output.type.dtype.is_floating_point:
        return a
    sat = saturate_scalar(float(v), dtype)
    return a if sat == v else dict(a, value=sat)


def saturate(t: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """``saturate_scalar`` for every entry of a float tensor (only when one is out of range)."""
    if t.dtype.itemsize <= torch.empty((), dtype=dtype).itemsize or t.numel() == 0:
        return t
    big = torch.finfo(dtype).max
    if t.is_floating_point():
        lo, hi = torch.aminmax(t)      # one pass: every entry within the range (a NaN or infinity fails this)
        if bool((lo >= -big) & (hi <= big)):
            return t
    finite = torch.isfinite(t)
    if not bool((finite & (t.abs() > big)).any()):
        return t
    return torch.where(finite, t.clamp(-big, big), t)


def _to_working(t: torch.Tensor, opts: Options) -> torch.Tensor:
    """A reference result (or a user input) in the form compiled steps pass around."""
    if t.dtype.is_floating_point:
        return kverify.to_device(saturate(t, opts.torch_dtype), opts.torch_device, opts.torch_dtype)
    if t.dtype == torch.bool or t.dim() > 0:
        return t.to(opts.torch_device)
    return t.cpu()   # integer scalars stay on the host


# ----------------------------------------------------------------------------- steps


def step_error(step) -> Optional[Dict[str, Any]]:
    """The step's error against float64 from its first (checked) call: {"error", "tolerance", "value",
    "ratio"} of its output farthest from float64 relative to its bar (the region check, else the
    kernel's own first call check), or None (not checked)."""
    e = getattr(step, "checked_error", None) or getattr(getattr(step, "ck", None), "checked_error", None)
    return dict(e) if e else None


class Step:
    """One unit of a plan: reads slots of ``env`` and writes others. Subclasses set ``kind`` and ``run``."""
    kind = "step"
    check = None
    # Why every run of this step reads a device value on the host (None: it never does). Such a step
    # cannot be recorded in a CUDA graph: the read is not allowed while a stream captures, and a
    # recording that broke on it left the next call failing (cudaErrorStreamCaptureInvalidated,
    # matrix_exp's 1 norm require, 2026-12-01). host_reads() collects them for the graph paths.
    host_read: Optional[str] = None

    def host_read_reason(self, opts) -> Optional[str]:
        """``host_read`` for a program compiled with ``opts`` (a step may read the host on one device only)."""
        return self.host_read
    # the last region check of this step: {"error", "tolerance", "value", "ratio"} with the largest
    # error relative to its bar over the step's outputs (None until a verified call checks it; the
    # profile's error column, compiler/profile.py)
    checked_error = None

    def __init__(self, name: str, nodes: Sequence[Node] = ()):
        self.name = name
        self.nodes = list(nodes)

    def ops(self) -> List[str]:
        """The IR op names of the nodes this step covers, in order."""
        return [n.op for n in self.nodes]

    def run(self, env: List[Any], rt: Runtime) -> None:
        """Run the step. The base class raises NotImplementedError.

        Args:
            env: the slot list of the running plan.
            rt: the bound runtime of the call.
        """
        raise NotImplementedError

    def entry(self) -> Dict[str, Any]:
        """Compile report entry: kind, name, ops and the names of the values the step's nodes define."""
        return {"kind": self.kind, "name": self.name, "ops": self.ops(),
                "values": [o.name for n in self.nodes for o in n.outputs]}


class KernelStep(Step):
    """One compiled kernel writing one stored value into slot ``out`` (and, for a bool result, ``out != 0``
    into ``true_slot``).
    """
    kind = "kernel"
    outs = None      # MultiKernelStep: the slots of every output
    # per output position: a donated program input slot the kernel does not read that the output may
    # be written over (a training step's new weight copy over the old copy): offered by the lowering
    # (``_copy_slots``), allowed by the planner (memory.Schedule.into, set by Plan.set_schedule)
    copy_slots: Dict[int, int] = {}
    into: Dict[int, int] = {}

    def __init__(self, name, nodes, ck, in_slots, out, true_slot, final):
        super().__init__(name, nodes)
        self.ck = ck
        self.in_slots = in_slots
        self.out = out
        self.true_slot = true_slot
        self.final = final
        self.scalar = False
        self.scalar_ins: List[int] = []
        self.spec = None
        self.out_dtype = None   # float32 for a mixed precision island, else the working dtype
        self.armed = frozenset()     # compiled in check classes of this kernel
        self.disarmed = ""           # why a requested class is not armed here
        self.site = None
        self.chk_view = None         # this kernel's flag words in the program's flag buffer

    def run(self, env, rt):
        """Launch the kernel on the input slots (scalar inputs reshaped to one element) and store its output.

        A scalar output is reshaped to shape (); a bool output also writes ``out != 0`` to ``true_slot``.

        Args:
            env: the slot list of the running plan.
            rt: the bound runtime of the call.
        """
        if self.into:
            targets = self._into_targets(env)
            if targets is not None:
                return self._run_target(env, targets[0], rt)
        if self.scalar_ins:
            args = [env[s] for s in self.in_slots]
            for i in self.scalar_ins:
                args[i] = args[i].reshape(1)
        else:
            args = [env[s] for s in self.in_slots]
        fast = getattr(self.ck, "run_args", None)    # kernel layer kernels; other callables as before
        if fast is not None:
            out = fast(args, self.chk_view, rt.kenv)
        else:
            out = self.ck(*args) if self.chk_view is None else self.ck(*args, _chk=self.chk_view)
        if self.scalar:
            out = out.reshape(())
        env[self.out] = out
        if self.true_slot is not None:
            env[self.true_slot] = out != 0

    def _into_targets(self, env, js=None):
        """[the old copy's buffer] when the planner lets the output take a donated input the kernel does
        not read (``into``, memory.Schedule.into) and the runtime holds its only reference, else None."""
        return _into_targets(self, env, [self.out], [self.out_sizes], [self.out_dtype], js)

    def _run_target(self, env, t, rt=None):
        args = [env[s] for s in self.in_slots]
        for i in self.scalar_ins:
            args[i] = args[i].reshape(1)
        fast = getattr(self.ck, "run_targets_args", None)   # kernel layer kernels: the bound launch
        if fast is not None:
            env[self.out] = fast(t, args, self.chk_view, rt.kenv if rt is not None else None)
            return
        if self.chk_view is None:
            out = self.ck.call_into(t, *args)
        else:
            out = self.ck.call_into(t, *args, _chk=self.chk_view)
        env[self.out] = out

    def run_into(self, env, rt, j):
        """Write the result into the buffer of input ``j`` (the memory planner proved that safe). A
        step with several outputs takes a tuple: per output, an input position or -1 (a new buffer)."""
        if self.outs is not None:
            return self._run_into_each(env, rt, j)
        args = [env[s] for s in self.in_slots]
        for i in self.scalar_ins:
            args[i] = args[i].reshape(1)
        fast = getattr(self.ck, "run_into_args", None)   # kernel layer kernels: the bound in place launch
        if fast is not None:
            out = fast(j, args, self.chk_view, rt.kenv)
        elif self.chk_view is None:
            out = self.ck.call_into(args[j], *args)
        else:
            out = self.ck.call_into(args[j], *args, _chk=self.chk_view)
        env[self.out] = out
        if self.true_slot is not None:
            env[self.true_slot] = out != 0

    def entry(self):
        """The base entry plus the loop shape, the kernel key, the Metal config on the Metal backend and the
        armed check classes.
        """
        e = super().entry()
        e["shape"] = self.ck.plan_kind
        e["key"] = self.ck.key
        if self.ck.backend == "metal":     # the Metal loop shape and tiles (docs/METAL.md)
            e["metal"] = self.ck.art.plan.config()
        if self.armed or self.disarmed:
            e["checks"] = sorted(self.armed)
            if self.disarmed:
                e["checks_disarmed"] = self.disarmed
        return e


def _into_targets(step, env, slots, sizes, dtypes, js=None):
    """``KernelStep._into_targets`` for one output or several (``slots``, their kernel ``sizes`` and
    working ``dtypes``, None for the program dtype)."""
    if not step.into:
        return None
    sole_owner = _SOLE_OWNER[0] if _SOLE_OWNER else _sole_owner()
    ctl = _OWNER_CTL[0]          # memory._CONTROL: its tensor is passed as ctl[0] beside each judged tensor
    targets: List[Any] = [None] * len(slots)
    if js is not None and js.__class__ is tuple:
        args = step._args(env)
        for k, j in enumerate(js):
            if j >= 0:
                targets[k] = args[j]
        args = None
    hit = False
    for k, s in step.into.items():
        if targets[k] is not None or env[s] is None or not sole_owner(env[s], ctl[0]):
            continue
        t = env[s]
        if tuple(t.shape) != tuple(sizes[k]) or (dtypes[k] is not None and t.dtype != dtypes[k]):
            continue
        p = t.untyped_storage().data_ptr()
        if any(o is not None and o.untyped_storage().data_ptr() == p for o in targets):
            continue
        targets[k] = t
        hit = True
    return targets if hit else None


def _copy_slots(L, step, lvs) -> None:
    """Offer each output of ``step`` that is a training step's new 16 bit weight copy the slot of the
    old copy it replaces (Lowering._old_copy); memory.schedule decides (``into``)."""
    old_copy = getattr(L, "_old_copy", None)
    if old_copy is None:
        return
    got = {}
    for k, r in enumerate(lvs):
        if r.value is None:
            continue
        old = old_copy(r)
        if old is not None and L.lvs[old].slot is not None:
            got[k] = L.lvs[old].slot
    if got:
        step.copy_slots = got

class PermKernelStep(KernelStep):
    """A kernel that stores a 4D activation as [N, H, W, C] (compiler/conv_rules.act_channels_last,
    Lowering._kernel_for): the slot holds the [N, C, H, W] view of that buffer, so every reader
    indexes it as before and the forward convolutions and weight gradients read it channels last.
    Never written in place (memory.schedule)."""

    cl_name = ""

    def run(self, env, rt):
        """Run the kernel and put the [N, C, H, W] view of its [N, H, W, C] buffer in the slot.

        Args:
            env: the slot environment.
            rt: the call's runtime state.
        """
        KernelStep.run(self, env, rt)
        env[self.out] = env[self.out].permute(0, 3, 1, 2)

    def run_into(self, env, rt, j):
        """Never in place (memory.schedule): runs into a fresh buffer as run does.

        Args:
            env: the slot environment.
            rt: the call's runtime state.
            j: the input the planner offered (ignored).
        """
        self.run(env, rt)


class MultiKernelStep(KernelStep):
    """One fused kernel that writes several stored values (compiler/lower.py ``_output_groups``: an
    optimizer update writing the param and its moments). All outputs are float tensors of one
    shape, none a scalar. ``outs``: their slots in the order of the kernel's outputs; ``out`` is the
    last one, the group's head. Recompute and rematerialization may run such a step again: the rerun
    writes every output (recompute.recomputable).

    The other use: an attention kernel that also stores each query row's log sum exp for its
    backward (``Lowering.request_lse``). Then ``outs`` is [the attention output, the log sum exp],
    ``out`` the first (``head=0``), and the two have their own shapes (``outs_sizes``)."""

    def __init__(self, name, nodes, ck, in_slots, outs, final, head: int = -1):
        super().__init__(name, nodes, ck, in_slots, outs[head], None, final)
        self.outs = list(outs)
        self.out_names = [o.name for o in ck.kernel.outputs]
        self.out_dtypes: List[Any] = [None] * len(outs)    # per output: float32 island or None (working)
        self.outs_sizes: List[tuple] = []                  # per output: kernel sizes (the memory planner)
        # outputs of shape (): the kernel writes them over one unit axis, as a scalar KernelStep's
        # (the monitor's flag and sum of one length, Lowering._reduction_pairs)
        self.scalar_outs: frozenset = frozenset()

    def _into_targets(self, env, js=None):
        """The targets of this launch when the planner lets an output take an unread donated input's
        buffer (``into``): None when no such write applies, else a list with one tensor or None per
        output (``js``: the in place picks of the other outputs, input positions or -1). The input
        must be the env's only reference (memory.sole_owner: the call donated it and no step reads it
        any more), contiguous from its storage's start, of the output's dtype and size, and no
        other target may share its storage."""
        return _into_targets(self, env, self.outs, self.outs_sizes, self.out_dtypes, js)

    def _run_targets(self, env, targets, rt=None):
        args = self._args(env)
        targets = [t.reshape(1) if t is not None and t.dim() == 0 else t for t in targets]
        fast = getattr(self.ck, "run_targets_args", None)   # kernel layer kernels: the bound launch
        if fast is not None:
            res = fast(targets, args, self.chk_view, rt.kenv if rt is not None else None)
        elif self.chk_view is None:
            res = self.ck.call_into(targets, *args)
        else:
            res = self.ck.call_into(targets, *args, _chk=self.chk_view)
        for s, n in zip(self.outs, self.out_names):
            env[s] = res[n].reshape(()) if n in self.scalar_outs else res[n]

    def _args(self, env):
        args = [env[s] for s in self.in_slots]
        for i in self.scalar_ins:
            args[i] = args[i].reshape(1)
        return args

    def run(self, env, rt):
        """Launch the kernel and store each output in its slot (outputs in ``scalar_outs`` reshaped to ()).

        Args:
            env: the slot list of the running plan.
            rt: the bound runtime of the call.
        """
        if self.into:
            targets = self._into_targets(env)
            if targets is not None:
                return self._run_targets(env, targets, rt)
        args = self._args(env)
        fast = getattr(self.ck, "run_args", None)    # kernel layer kernels: the bound launch
        if fast is not None:
            res = fast(args, self.chk_view, rt.kenv)
        else:
            res = self.ck(*args) if self.chk_view is None else self.ck(*args, _chk=self.chk_view)
        for s, n in zip(self.outs, self.out_names):
            env[s] = res[n].reshape(()) if n in self.scalar_outs else res[n]

    def _run_into_each(self, env, rt, js):
        """``js``: per output, the position of the input whose buffer it is written over, or -1 for a
        new buffer (the memory planner proved each write safe, memory.elementwise_inputs_multi).
        Reached through ``KernelStep.run_into``, the one entry for every in place launch."""
        if self.into:
            targets = self._into_targets(env, tuple(js))
            if targets is not None:
                return self._run_targets(env, targets, rt)
        args = self._args(env)
        fast = getattr(self.ck, "run_into_args", None)   # kernel layer kernels: the bound in place launch
        if fast is not None:
            res = fast(tuple(js), args, self.chk_view, rt.kenv)
            for s, n in zip(self.outs, self.out_names):
                env[s] = res[n].reshape(()) if n in self.scalar_outs else res[n]
            return
        targets = [args[j] if j >= 0 else None for j in js]
        targets = [t.reshape(1) if t is not None and t.dim() == 0 else t for t in targets]
        if self.chk_view is None:
            res = self.ck.call_into(targets, *args)
        else:
            res = self.ck.call_into(targets, *args, _chk=self.chk_view)
        for s, n in zip(self.outs, self.out_names):
            env[s] = res[n].reshape(()) if n in self.scalar_outs else res[n]

    def entry(self):
        """The kernel step entry plus ``outputs``, the number of values the kernel writes."""
        e = super().entry()
        e["outputs"] = len(self.outs)
        return e


class PermMultiKernelStep(MultiKernelStep):
    """A group kernel among whose values is a channels last activation (PermKernelStep): every
    output is stored [N, H, W, C] and its slot holds the [N, C, H, W] view. Never written in place
    (memory.schedule)."""

    cl_names: List[str] = []

    def run(self, env, rt):
        """Run the group kernel and put the [N, C, H, W] view of each [N, H, W, C] output in its slot.

        Args:
            env: the slot environment.
            rt: the call's runtime state.
        """
        MultiKernelStep.run(self, env, rt)
        for s in self.outs:
            env[s] = env[s].permute(0, 3, 1, 2)

    def run_into(self, env, rt, j):
        """Never in place (memory.schedule): runs into fresh buffers as run does.

        Args:
            env: the slot environment.
            rt: the call's runtime state.
            j: the inputs the planner offered (ignored).
        """
        self.run(env, rt)


def momentum_pattern(kernel, gname: str):
    """(i_m, i_w, mu, eq, positions of flag, g, m, w, lr among the kernel's inputs) when ``kernel``
    is exactly the momentum update m_new = where(flag[0] (== or !=) 0, g, m * mu + g),
    w_new = w - m_new * lr[0] over the full shape of g (float32 outputs, float32 m and w), else None.
    conv_bwd._momentum_tail repeats these operations in this order, so the bits are the kernel's."""
    from ..kernel import ir as kir
    outs = kernel.outputs
    if len(outs) != 2:
        return None
    names = [b.name for b in kernel.inputs]
    bufs = {b.name: b for b in kernel.inputs}
    if gname not in bufs:
        return None

    def full(e, axes):
        return (isinstance(e, kir.Load) and e.pad is None and tuple(e.index) == tuple(axes)
                and tuple(e.buffer.shape) == tuple(a.size for a in axes))

    def scalar(e):
        return (isinstance(e, kir.Load) and tuple(e.buffer.shape) == (1,) and tuple(e.index) == (0,)
                and e.buffer.dtype == "float32")

    for im in (0, 1):
        om, ow = outs[im], outs[1 - im]
        if om.axes != ow.axes or om.dtype != "float32" or ow.dtype != "float32":
            continue
        ax = om.axes
        e = om.expr
        if not isinstance(e, kir.Where):
            continue
        c = e.cond
        if not (isinstance(c, kir.Binary) and c.op in ("eq", "ne") and scalar(c.a) and isinstance(c.b, kir.Const)
                and c.b.value == 0.0 and repr(c.b.value) == "0.0"):
            continue
        g = e.a
        if not (full(g, ax) and g.buffer.name == gname):
            continue
        y = e.b
        if not (isinstance(y, kir.Binary) and y.op == "add" and y.b == g and isinstance(y.a, kir.Binary)
                and y.a.op == "mul" and full(y.a.a, ax) and isinstance(y.a.b, kir.Const)
                and not isinstance(y.a.b.value, bool)):
            continue
        mb = y.a.a.buffer
        w = ow.expr
        if not (isinstance(w, kir.Binary) and w.op == "sub" and full(w.a, ax) and isinstance(w.b, kir.Binary)
                and w.b.op == "mul" and w.b.a == e and scalar(w.b.b)):
            continue
        wb = w.a.buffer
        if mb.dtype != "float32" or wb.dtype != "float32" or len({gname, mb.name, wb.name}) != 3:
            continue
        pos = tuple(names.index(n) for n in (c.a.buffer.name, gname, mb.name, wb.name, w.b.b.buffer.name))
        if len(set(pos)) != 5 or len(names) != 5:
            continue
        return im, 1 - im, float(y.a.b.value), c.op == "eq", pos
    return None


class ConvTailStep(MultiKernelStep):
    """A momentum update (MultiKernelStep) that reads the native weight gradient of the step right
    before it (compiler/lower.py _wgrad_groups places it there). In the plain step loop that
    gradient step leaves its launches to this one (ConvGradStep.pending), which runs them with the
    update in the last pass (conv_bwd.conv_weight_grad_tail): the update's reads of the gradient,
    the moment and the weight and its two writes ride on the gradient's own last pass, and one
    launch less. Every other run (checks, the profiler, a recompute) runs the two as before."""

    conv = None
    pattern = None

    def _tail(self, env, rt, js) -> bool:
        cs = self.conv
        pend = cs.pending
        if pend is None:
            return False
        cs.pending = None
        conv_bwd = _mod('.conv_bwd')
        a, b = pend
        im, iw, mu, eq, (fi, gi, mi, wi, li) = self.pattern
        slots = self.in_slots
        m, w = env[slots[mi]], env[slots[wi]]
        shape = (b.shape[1], a.shape[1]) + tuple(cs.size)
        ok = (m.is_contiguous() and w.is_contiguous() and tuple(m.shape) == shape and tuple(w.shape) == shape
              and m.dtype == torch.float32 and w.dtype == torch.float32)
        out = None
        if ok:
            tg = [None, None]
            for k in (0, 1):
                j = js[k] if js.__class__ is tuple else -1
                tg[k] = env[slots[j]] if j >= 0 else torch.empty(shape, dtype=torch.float32, device=m.device)
            kw = cs.kw
            out = conv_bwd.conv_weight_grad_tail(a, b, cs.size, kw["stride"], kw["padding"], kw["dilation"],
                                                 kw["tf32"], mu, eq, env[slots[fi]], m, w, env[slots[li]],
                                                 tg[im], tg[iw])
        if out is None:     # no last pass to carry it: the two apart
            env[cs.out] = conv_bwd.conv_weight_grad(a, b, cs.size, **cs.kw)
            return False
        env[cs.out] = out
        for s_, t in zip(self.outs, tg):
            env[s_] = t
        return True

    def run(self, env, rt):
        """The gradient's launches with the update in their last pass when the gradient step left
        them pending, else the update kernel on the stored gradient (MultiKernelStep.run)."""
        cs = self.conv
        if cs is not None and cs.pending is not None and self._tail(env, rt, -1):
            return
        super().run(env, rt)

    def _run_into_each(self, env, rt, js):
        cs = self.conv
        if cs is not None and cs.pending is not None and self._tail(env, rt, js):
            return
        super()._run_into_each(env, rt, js)


def _stash_before(slots, env, stash) -> None:
    """Check runs: copy each value a later recompute is compared against, before the step that
    reads it for the last time (that step may write over it in place)."""
    for s in slots:
        if env[s] is not None:
            stash[s] = env[s].clone()


def _stash_after(slots, env, stash) -> None:
    """The same for a value no step reads before its recompute: its stored life is the step that
    writes it (a second output of a kernel rerun whole for its first one, such as an attention's
    log sum exp), so it is copied right after that step."""
    for s in slots:
        if s not in stash and env[s] is not None:
            stash[s] = env[s].clone()


class RecomputeStep(Step):
    """A value computed again before a later reader instead of being kept alive (docs/MEMORY.md).
    It runs the same compiled step as the original: the same kernel binary, the same launch config
    and inputs that are themselves either kept or recomputed bit for bit, so the result is bitwise
    equal. Check runs verify that: the stored value is kept aside and compared bitwise."""

    kind = "recompute"

    def __init__(self, producer: "Step"):
        super().__init__(f"recompute {producer.name}", producer.nodes)
        self.producer = producer

    def run(self, env, rt):
        """Run the producer step again, writing the same slots.

        Args:
            env: the slot list of the running plan.
            rt: the bound runtime of the call.
        """
        self.producer.run(env, rt)


_COPY_STREAMS: Dict[Any, Any] = {}


def _copy_stream(device):
    st = _COPY_STREAMS.get(device)
    if st is None:
        st = _COPY_STREAMS[device] = torch.cuda.Stream(device=device)
    return st


class OffloadStep(Step):
    """Starts copying a stored value to pinned host memory on a side stream (docs/MEMORY.md, host
    offload). The device buffer stays until the FenceStep after it; the copy is exact."""

    kind = "offload"

    def __init__(self, slot: int, host: int, name: str):
        super().__init__(f"offload {name}")
        self.slot, self.host, self.done = slot, host, None

    def run(self, env, rt):
        """Wait for the main stream on the copy stream, then copy the slot's tensor into a new pinned host
        tensor without blocking, record ``done`` and put the host tensor in the host slot.

        Args:
            env: the slot list of the running plan.
            rt: the bound runtime of the call.
        """
        t = env[self.slot]
        cs = _copy_stream(t.device)
        cs.wait_stream(torch.cuda.current_stream(t.device))
        with torch.cuda.stream(cs):
            h = torch.empty_strided(t.shape, t.stride(), dtype=t.dtype, device="cpu", pin_memory=True)
            h.copy_(t, non_blocking=True)
            self.done = torch.cuda.Event()
            self.done.record(cs)
        env[self.host] = h


class FenceStep(Step):
    """The main stream waits for an offload copy; the schedule drops the device buffer after it."""

    kind = "fence"

    def __init__(self, offload: OffloadStep):
        super().__init__(f"fence {offload.name[8:]}")
        self.offload, self.slot = offload, offload.slot

    def run(self, env, rt):
        """Make the current stream of the value's device wait for the offload's ``done`` event.

        Args:
            env: the slot list of the running plan.
            rt: the bound runtime of the call.
        """
        torch.cuda.current_stream(env[self.slot].device).wait_event(self.offload.done)


class ReloadStep(Step):
    """Starts copying an offloaded value back into a new device buffer on the side stream."""

    kind = "reload"

    def __init__(self, offload: OffloadStep, device):
        super().__init__(f"reload {offload.name[8:]}")
        self.offload, self.slot, self.host, self.device, self.done = offload, offload.slot, offload.host, device, None

    def run(self, env, rt):
        """Allocate a device tensor on the main stream, copy the host value into it on the copy stream
        without blocking, record ``done`` and put the device tensor in the slot.

        Args:
            env: the slot list of the running plan.
            rt: the bound runtime of the call.
        """
        h = env[self.host]
        main = torch.cuda.current_stream(self.device)
        d = torch.empty_strided(h.shape, h.stride(), dtype=h.dtype, device=self.device)   # on the main stream
        cs = _copy_stream(d.device)
        cs.wait_stream(main)
        with torch.cuda.stream(cs):
            d.copy_(h, non_blocking=True)
            self.done = torch.cuda.Event()
            self.done.record(cs)
        env[self.slot] = d

    def sync(self, env) -> None:
        """Make the device's current stream wait for this reload's ``done`` event.

        Args:
            env: the slot list of the running plan (not read).
        """
        torch.cuda.current_stream(self.device).wait_event(self.done)


class WaitStep(Step):
    """The main stream waits for a reload, right before the first reader of the value."""

    kind = "wait"

    def __init__(self, reload: ReloadStep):
        super().__init__(f"wait {reload.name[7:]}")
        self.reload, self.slot = reload, reload.slot

    def run(self, env, rt):
        """Wait for the reload (``ReloadStep.sync``).

        Args:
            env: the slot list of the running plan.
            rt: the bound runtime of the call.
        """
        self.reload.sync(env)


class AdapterStep(Step):
    """Casts a bool or integer tensor to the float form kernels load; a bool tensor CUDA kernels read
    as bytes (dtype torch.uint8, Lowering.bool_bytes) is a uint8 view, no copy."""

    kind = "adapter"

    def __init__(self, name, src, dst, dtype, device):
        super().__init__(name)
        self.src, self.dst, self.dtype, self.device = src, dst, dtype, device

    def run(self, env, rt):
        """Write the source slot's tensor converted to the step's device and dtype into the destination slot.

        Args:
            env: the slot list of the running plan.
            rt: the bound runtime of the call.
        """
        x = env[self.src]
        if self.dtype is torch.uint8 and x.dtype is torch.bool:
            x = x.to(device=self.device)
            if x.data_ptr() % 4:     # kernels read the bytes as aligned 32 bit words (triton_backend load)
                x = x.clone()
            env[self.dst] = x.view(torch.uint8)
        else:
            env[self.dst] = x.to(device=self.device, dtype=self.dtype)


class MaskScanStep(Step):
    """The live ranges of a boolean attention mask (attention_bwd.mask_scan): eight int32 arrays from
    one read of the mask, the row ones read by the attention forward kernel, all eight by its
    backward (IndexStep.ranges_slots). compiler/lower.py _shared_mask_scan plans it."""

    kind = "adapter"

    def __init__(self, name, src, outs, causal, device):
        super().__init__(name)
        self.src, self.outs, self.causal, self.device = src, list(outs), bool(causal), device
        self.in_slots = [src]

    def run(self, env, rt):
        """Scan the mask in the source slot and write the eight arrays to the output slots.

        Args:
            env: the slot list of the running plan.
            rt: the bound runtime of the call.
        """
        from .attention_bwd import mask_scan
        for s, r in zip(self.outs, mask_scan(env[self.src].to(device=self.device), self.causal)):
            env[s] = r

    def dry(self, env):
        """The dry run's arrays: zeros of the outputs' shape (no launch)."""
        m = env[self.src]
        for s in self.outs:
            env[s] = torch.zeros(tuple(m.shape[:-1]), dtype=torch.int32, device=self.device)


class ImplStep(Step):
    """Runs the reference implementation of a layout op directly on the working tensors."""

    kind = "layout"

    def __init__(self, name, node, in_slots, out, shape_idx, static_shape):
        super().__init__(name, [node])
        self.fn = iref.IMPLS[node.op]
        self.attrs = node.attrs
        self.in_slots = in_slots
        self.out = out
        self.shape_idx = shape_idx
        self.static_shape = static_shape
        self._shape_memo = None   # (the dim table it was read from, the shape): one per bound runtime

    def run(self, env, rt):
        """Run the layout op's reference implementation on the input slots, with the static shape or the
        shape read from the dim table (kept per dim table).

        Args:
            env: the slot list of the running plan.
            rt: the bound runtime of the call.

        Raises:
            SentinelError: TS504 when a ``select_dynamic`` index is out of range.
            IRError: when the reference implementation of another op raises it.
        """
        shape = self.static_shape
        if shape is None:
            dims = rt.dims
            memo = self._shape_memo
            if memo is not None and memo[0] is dims:
                shape = memo[1]
            else:
                shape = tuple([dims[i] for i in self.shape_idx])
                self._shape_memo = (dims, shape)
        try:
            env[self.out] = self.fn(self.attrs, [env[s] for s in self.in_slots], shape)
        except IRError as e:
            if self.nodes[0].op != "select_dynamic":
                raise
            from .checks import bounds_error
            x, i = env[self.in_slots[0]], env[self.in_slots[1]]
            d = self.attrs["dim"] % x.dim()
            raise bounds_error("select_dynamic", self.nodes[0], i.reshape(1), x.shape[d], False) from e


class CreateStep(Step):
    """Creates a tensor on the device: ``arange``, or ``torch.full`` of the node's value over the step's shape."""
    kind = "create"

    def __init__(self, name, node, in_slots, out, shape_idx, dtype, device):
        super().__init__(name, [node])
        self.attrs = node.attrs
        self.op = node.op
        self.in_slots = in_slots
        self.out = out
        self.shape_idx = shape_idx
        self.dtype = dtype
        self.device = device

    def run(self, env, rt):
        """Write the created tensor to ``out``. A symbolic ``arange`` end is ``start + n * step`` with n read
        from the dim table; a float fill value is saturated to the dtype's range.

        Args:
            env: the slot list of the running plan.
            rt: the bound runtime of the call.
        """
        a = self.attrs
        if self.op == "arange":
            end = a["end"]
            if not isinstance(end, (int, float)):   # a symbolic end (arange(S)): its length from the dim table
                n = rt.dims[self.shape_idx[0]]
                end = a["start"] + n * a["step"]
            env[self.out] = torch.arange(a["start"], end, a["step"], dtype=self.dtype, device=self.device)
            return
        dims = rt.dims
        value = a["value"]
        if self.dtype.is_floating_point and isinstance(value, float):
            value = saturate_scalar(value, self.dtype)
        env[self.out] = torch.full(tuple(dims[i] for i in self.shape_idx), value, dtype=self.dtype,
                                   device=self.device)


class HostStep(Step):
    """Integer bookkeeping on the CPU through the reference implementation (exact)."""

    kind = "host"

    def __init__(self, name, node, in_slots, outs, shape_idx, opts):
        super().__init__(name, [node])
        self.node = node
        self.fn = iref.IMPLS[node.op]
        self.in_slots = in_slots
        self.outs = outs
        self.shape_idx = shape_idx
        self.opts = opts
        self.binding = node.op in iref.BINDING_OPS
        self.in_kinds = [None if x is None else kind_of(x.type.dtype) for x in node.inputs]

    def run(self, env, rt):
        """Run the reference implementation on the inputs in reference form and write each result, in the
        working form, to its output slot. ``debug_print`` prints here; binding ops get ``rt.bindings``.

        Args:
            env: the slot list of the running plan.
            rt: the bound runtime of the call.

        Raises:
            IRError: when the reference returns a number of values other than the node's outputs.
        """
        args = [None if s is None else _ref_form(env[s], k) for s, k in zip(self.in_slots, self.in_kinds)]
        dims = rt.dims
        shapes = [tuple(dims[i] for i in idx) for idx in self.shape_idx]
        shape = shapes[0] if len(shapes) == 1 else shapes
        if self.node.op == "debug_print":   # the run the caller gets prints; check reruns are muted
            from ..frontend import debug
            with debug.live():
                res = self.fn(self.node.attrs, args, shape)
        else:
            res = self.fn(self.node.attrs, args, shape, bindings=rt.bindings) if self.binding \
                else self.fn(self.node.attrs, args, shape)
        res = list(res) if isinstance(res, (list, tuple)) else [res]
        if len(res) != len(self.outs):
            raise IRError(f"internal error: reference {self.node.op}"
                          f" produced {len(res)} values, the node defines {len(self.outs)}")
        for s, r in zip(self.outs, res):
            env[s] = _to_working(r, self.opts)


class DimScalarStep(Step):
    """The run time value of a dim as a scalar tensor, read from the evaluated dim table."""

    kind = "host"

    def __init__(self, name, node, out, index, dtype, device):
        super().__init__(name, [node])
        self.out, self.index, self.dtype, self.device = out, index, dtype, device

    def run(self, env, rt):
        """Write the dim's value as a scalar tensor to ``out``, made once per runtime (``rt.cache``).

        Args:
            env: the slot list of the running plan.
            rt: the bound runtime of the call.
        """
        t = rt.cache.get(self)
        if t is None:
            t = rt.cache[self] = torch.tensor(rt.dims[self.index], dtype=self.dtype, device=self.device)
        env[self.out] = t


class FallbackStep(HostStep):
    """An op with no kernel lowering: its float64 reference implementation on the CPU. Listed in the
    compile report with the reason; correct and slow."""

    kind = "fallback"

    def __init__(self, name, node, in_slots, outs, shape_idx, opts, reason):
        super().__init__(name, node, in_slots, outs, shape_idx, opts)
        self.reason = reason

    def entry(self):
        """The host step entry plus the fallback reason, the node's source and the path taken."""
        e = super().entry()
        e["reason"] = self.reason
        e["source"] = self.node.source
        e["path"] = "float64 reference implementation on the CPU"
        return e


def _pair(v):
    if isinstance(v, int):
        return v, v
    v = list(v)
    return (v[0], v[0]) if len(v) == 1 else (v[0], v[1])


class LibraryStep(Step):
    """Convolution and pooling through torch: a declared library kernel, checked like any other."""

    kind = "library"

    def __init__(self, name, node, in_slots, out, opts, reason=""):
        super().__init__(name, [node])
        self.node = node
        self.reason = reason or "asked for with library="
        self.in_slots = in_slots
        self.out = out
        self.op = node.op
        a = node.attrs
        self.widen = opts.device == "cpu" and opts.dtype != "float32"   # torch has no half conv on CPU
        self.dtype = opts.torch_dtype
        self.no_tf32 = opts.device == "cuda" and opts.dtype == "float32" and not opts.allow_tf32
        if self.op == "conv2d":
            self.kw = dict(stride=_pair(a.get("stride", 1)), padding=_pair(a.get("padding", 0)),
                           dilation=_pair(a.get("dilation", 1)), groups=a.get("groups", 1))
            self.impl = "torch.nn.functional.conv2d" + (" (cuDNN)" if opts.device == "cuda" else "")
        elif self.op == "max_pool2d":
            k = _pair(a["kernel_size"])
            self.kw = dict(kernel_size=k, stride=_pair(a.get("stride") or a["kernel_size"]),
                           padding=_pair(a.get("padding", 0)), dilation=_pair(a.get("dilation", 1)),
                           ceil_mode=bool(a.get("ceil_mode", False)))
            self.impl = "torch.nn.functional.max_pool2d"
        elif self.op == "avg_pool2d":
            k = _pair(a["kernel_size"])
            self.kw = dict(kernel_size=k, stride=_pair(a.get("stride") or a["kernel_size"]),
                           padding=_pair(a.get("padding", 0)), ceil_mode=bool(a.get("ceil_mode", False)),
                           count_include_pad=bool(a.get("count_include_pad", True)),
                           divisor_override=a.get("divisor_override"))
            self.impl = "torch.nn.functional.avg_pool2d"
        else:
            self.kw = dict(output_size=tuple(_pair(a["output_size"])))
            self.impl = "torch.nn.functional.adaptive_avg_pool2d"

    def run(self, env, rt):
        """Run the convolution or pooling op through torch.nn.functional and store the result.

        Inputs are widened to float32 on the CPU for a non float32 program and the result cast back; a
        float32 CUDA conv2d without allow_tf32 runs with cuDNN TF32 off.

        Args:
            env: the slot list of the running plan.
            rt: the bound runtime of the call.
        """
        args = [None if s is None else env[s] for s in self.in_slots]
        if self.widen:
            args = [None if t is None else t.float() for t in args]
        if self.op == "conv2d":
            if self.no_tf32:
                from ..tf32flags import tf32_flags
                # process wide flag, read and set under the lock (outside it another thread's window
                # could show cuDNN TF32 on to this convolution)
                with tf32_flags(cudnn=False):
                    out = F.conv2d(args[0], args[1], args[2], **self.kw)
            else:
                out = F.conv2d(args[0], args[1], args[2], **self.kw)
        elif self.op == "max_pool2d":
            out = F.max_pool2d(args[0], **self.kw)
        elif self.op == "avg_pool2d":
            out = F.avg_pool2d(args[0], **self.kw)
        else:
            out = F.adaptive_avg_pool2d(args[0], **self.kw)
        env[self.out] = out.to(self.dtype) if self.widen else out

    def entry(self):
        """The base entry plus ``impl`` and ``reason``."""
        e = super().entry()
        e["impl"] = self.impl
        e["reason"] = self.reason
        return e


class ConvGradStep(Step):
    """``conv2d_weight_grad`` or ``conv2d_input_grad`` through Truestar's native implicit GEMM kernels
    (compiler/conv_bwd.py): fixed order sums, no atomics, bitwise equal on every call. Reported and
    checked against the float64 reference like a library step; its impl names the Truestar kernel."""

    kind = "library"

    def __init__(self, name, node, in_slots, out, opts, shape_idx=None):
        super().__init__(name, [node])
        self.node = node
        self.in_slots = in_slots
        self.out = out
        a = node.attrs
        self.kw = dict(stride=_pair(a.get("stride", 1)), padding=_pair(a.get("padding", 0)),
                       dilation=_pair(a.get("dilation", 1)),
                       tf32=bool(opts.allow_tf32) and opts.dtype == "float32")
        # the input gradient's spatial size is its output's, which may be symbolic (a vocoder's
        # transposed convolution over a length the caller picks): then it is read per call
        self.shape_idx = shape_idx
        self.size = None
        if node.op == "conv2d_weight_grad":
            self.size = tuple(int(d) for d in a["kernel_size"])
        elif all(isinstance(d, int) for d in node.output.type.shape[2:]):
            self.size = tuple(int(d) for d in node.output.type.shape[2:])
        elif shape_idx is None:
            raise IRError(f"internal error: {name}: a symbolic input gradient size needs the step's shape index")
        wg = _mod('.conv_winograd')
        # the operands' own dtypes decide too: a mixed precision program keeps declared 16 bit (or float64
        # island) values, and the Winograd kernel and its bound are float32 only
        declared = [getattr(x.type, "dtype", None) for x in node.inputs[:2]]
        self.winograd = (wg.asked() and wg.reason(node.op, tuple(node.inputs[1].type.shape), a, opts.dtype,
                                                  self.kw["tf32"]) is None
                         and (not getattr(opts, "mixed", False) or all(d == torch.float32 for d in declared)))
        self.ran_winograd = False
        self.impl = (f"truestar {node.op} (triton Winograd F(2x2,3x3), compiler/conv_winograd.py)" if self.winograd
                     else f"truestar {node.op} (triton implicit GEMM, compiler/conv_bwd.py)")
        self.reason = "Truestar's native convolution gradient kernel"

    tail = None       # the ConvTailStep right after this weight gradient (CompiledPlan.set_schedule)
    pending = None    # the operands of a gradient left to that step (run in its last pass)

    def run(self, env, rt):
        """Compute the weight or input gradient and store it. The input gradient takes the Winograd kernel
        when it is enabled and both operands are float32 (``ran_winograd``), else the implicit GEMM kernel.

        Args:
            env: the slot list of the running plan.
            rt: the bound runtime of the call.
        """
        conv_bwd = _mod('.conv_bwd')
        rt.node = self.node
        a, b = (env[s] for s in self.in_slots)
        if self.node.op == "conv2d_weight_grad":
            if self.tail is not None and rt.tails:
                # the plain step loop: the next step is the update reading this gradient, and it runs
                # the gradient's launches with the update in their last pass (ConvTailStep)
                self.pending = (a, b)
                return
            self.pending = None
            env[self.out] = conv_bwd.conv_weight_grad(a, b, self.size, **self.kw)
        else:
            size = self.size if self.size is not None else tuple(rt.dims[i] for i in self.shape_idx[2:])
            # read the operands as they arrive: anything but float32 on both sides takes the direct kernel
            # (and its check, WinogradCheck defers to GroupCheck for that call)
            self.ran_winograd = bool(self.winograd and a.dtype == torch.float32 and b.dtype == torch.float32)
            if self.ran_winograd:
                env[self.out] = _mod('.conv_winograd').input_grad(a, b, size, self.kw["padding"])
            else:
                env[self.out] = conv_bwd.conv_input_grad(a, b, size, **self.kw)

    def entry(self):
        """The base entry plus ``impl`` and ``reason``."""
        e = super().entry()
        e["impl"] = self.impl
        e["reason"] = self.reason
        return e


class RandomStep(Step):
    """A ``random`` op through the keyed generator's compiled kernel on the working device. The draw
    is made in the op's declared dtype (the bits the reference interpreter makes too), then cast to
    the working dtype if that differs."""

    kind = "random"

    def __init__(self, name, node, in_slots, out, shape_idx, opts):
        super().__init__(name, [node])
        from .. import rng

        self.node = node
        self.in_slots = in_slots
        self.out = out
        self.shape_idx = shape_idx
        self.attrs = node.attrs
        self.device = opts.torch_device
        declared = node.output.type.dtype
        self.working = opts.torch_dtype if declared.is_floating_point else declared
        have = rng.available_backends(str(self.device))
        self.backend = "triton" if "triton" in have else ("numba" if "numba" in have else "torch")

    def run(self, env, rt):
        """Draw the random tensor and store it in the working dtype.

        On CUDA with Triton and device keys, the key stays on the device (no host read); otherwise the
        key values are read on the host, and on MPS the draw is made on the CPU and copied.

        Args:
            env: the slot list of the running plan.
            rt: the bound runtime of the call.
        """
        rng = _mod('..rng')

        a = self.attrs
        shape = tuple(rt.dims[i] for i in self.shape_idx)
        declared = getattr(torch, str(a["dtype"]).replace("torch.", "")) if isinstance(a["dtype"], str) else a["dtype"]
        if (self.node.op == "random" and self.backend == "triton" and rng.device_key_ok(a["dist"], declared)
                and all(env[s].device.type == "cuda" for s in self.in_slots)):
            # the key stays on the device: no host read, so the step can be recorded in a CUDA graph.
            # The same 64 bit key as the host path (rng.stream_key_tensor), so the same bits.
            rng.check_params(a["dist"], declared, a.get("p"), a.get("low", 0), a.get("high"))
            kt = rng.stream_key_tensor(env[self.in_slots[0]], a["site"], [env[s] for s in self.in_slots[1:]])
            t = rng.generate_triton(a["dist"], shape, declared, kt, a.get("p"), a.get("low", 0), a.get("high"),
                                    self.device)
            env[self.out] = self._to_working(t, a["dist"])
            return
        first = env[self.in_slots[0]]
        vals = [first if first.dim() else int(first.item())] + [int(env[s].item()) for s in self.in_slots[1:]]
        # MPS has no float64: a draw there (a float64 one too) is made on the host, rounded to the
        # working dtype there and copied, the bits of the host draw
        mps = torch.device(self.device).type == "mps"
        dev = "cpu" if mps else self.device
        if mps and isinstance(vals[0], torch.Tensor):
            vals[0] = vals[0].cpu()
        if self.node.op == "random_batched":  # ``batched`` of random: row k has the batch index k as one more stream
            t = rng.generate_batch(a["dist"], shape, a["dtype"], vals[0], a["site"], vals[1:], p=a.get("p"),
                                   low=a.get("low", 0), high=a.get("high"), device=dev)
        else:
            t = rng.generate(a["dist"], shape, a["dtype"], vals[0], a["site"], vals[1:], p=a.get("p"),
                             low=a.get("low", 0), high=a.get("high"), device=dev, backend=self.backend)
        t = self._to_working(t, a["dist"])
        env[self.out] = t.to(self.device) if mps else t

    def _to_working(self, t, dist):
        """``t`` rounded to the working dtype (nearest even). A uniform draw that rounds up to 1.0
        becomes the largest working value below 1.0, so ``rand`` stays in [0, 1) (SEM-RAND-4)."""
        if t.dtype == self.working:
            return t
        w = t.to(self.working)
        if dist == "uniform" and w.dtype.is_floating_point:
            below = 1.0 - torch.finfo(self.working).eps / 2
            w = torch.where(w >= 1.0, torch.as_tensor(below, dtype=self.working, device=w.device), w)
        return w

    def entry(self):
        """The base entry plus ``impl`` (the generator backend) and ``site`` (the site name)."""
        e = super().entry()
        e["impl"] = "truestar.rng (torch, batched)" if self.node.op == "random_batched" else f"truestar.rng ({self.backend})"
        e["site"] = self.attrs.get("site_name")
        return e


_HOST_CHECK = 16       # CPU index tensors of at most this many entries are checked on the host
_HOST_FLAGS = (torch.tensor(False), torch.tensor(True))    # their check flags (never written)


def _checked(rt, op: str, index: torch.Tensor, size: int, unique: bool = False) -> torch.Tensor:
    """``index`` with negative entries wrapped and every entry clamped into [0, size), so the torch
    op never reads or writes out of bounds (a bad CUDA index would end the process with a device
    assert). Whether any entry was out of [-size, size), or repeated with ``unique``, is recorded on
    the device and read once after the whole run (``Runtime.raise_pending``): no host sync per op."""
    key = (id(index), size, unique)
    hit = rt.checked.get(key)
    if hit is not None and hit[0] is index:   # the same index tensor read again (every layer's gather)
        return hit[1]
    src = index
    index = index.long()
    if index.numel() == 0:
        return index
    if index.device.type == "cpu" and index.numel() <= _HOST_CHECK:
        # a few host entries (a decode step's positions): the same wrap, clamp and checks on Python
        # ints. The flag is one of two shared constant tensors (raise_pending only reads it) and
        # an index that needs no wrap or clamp is returned as it is (its readers only read it)
        vals = index.reshape(-1).tolist()
        hit = False
        for v in vals:
            if v < 0 or v >= size:
                hit = True
                break
        if hit:
            hit = any(v < -size or v >= size for v in vals)
            index = torch.tensor([min(max(v + size if v < 0 else v, 0), size - 1) for v in vals],
                                 dtype=torch.int64).reshape(index.shape)
            vals = index.reshape(-1).tolist()
        if unique and len(vals) > 1 and len(set(vals)) != len(vals):
            hit = True
        rt.pending.append((_HOST_FLAGS[hit], f"{op}: an index is {'out of range or repeated' if unique else 'out of range'} "
                                             f"for a dim of size {size}", op, rt.node, src, size, unique))
        rt.checked[key] = (src, index)
        return index
    bad = (index < -size).any() | (index >= size).any()
    index = torch.where(index < 0, index + size, index).clamp(0, size - 1)
    if unique and index.numel() > 1:
        s = torch.sort(index.reshape(-1)).values
        bad = bad | (s[1:] == s[:-1]).any()
    rt.pending.append((bad, f"{op}: an index is {'out of range or repeated' if unique else 'out of range'} "
                            f"for a dim of size {size}", op, rt.node, src, size, unique))
    rt.checked[key] = (src, index)
    return index


class _Deterministic:
    """torch.use_deterministic_algorithms(True) for one call (scatter_add_ on CUDA has a
    deterministic implementation under it), then the caller's setting again."""

    def __enter__(self):
        self.prev = torch.are_deterministic_algorithms_enabled()
        self.warn = torch.is_deterministic_algorithms_warn_only_enabled()
        torch.use_deterministic_algorithms(True)

    def __exit__(self, *exc):
        torch.use_deterministic_algorithms(self.prev, warn_only=self.warn)
        return False


_SORT_BITS = {torch.float32: (torch.int32, 0x7FFFFFFF, 0x7F800000), torch.float16: (torch.int16, 0x7FFF, 0x7C00),
              torch.bfloat16: (torch.int16, 0x7FFF, 0x7F80)}


def _stable_sort(x: torch.Tensor, d: int, descending: bool):
    """(values, indices) of a stable torch.sort. On MPS, which reads float32 subnormals as 0 when it
    compares floats (2^-149 tied with 0), a float tensor is sorted by an int64 key of its bits in the
    reference's order (ir/reference.py ``_less``, ``_equal``): the magnitude with the sign, +-0 both
    0, every NaN above +inf and equal to every other NaN. The values are gathered, payloads kept."""
    if x.device.type != "mps" or x.dtype not in _SORT_BITS:
        s = torch.sort(x, dim=d, descending=descending, stable=True)
        return s.values, s.indices
    it, mask, inf = _SORT_BITS[x.dtype]
    b = x.view(it).to(torch.int64)
    m = b & mask
    key = torch.where(m > inf, torch.full_like(m, mask + 1), torch.where(b < 0, -m, m))
    idx = torch.sort(key, dim=d, descending=descending, stable=True).indices
    return torch.gather(x, d, idx), idx


def _index_sort(rt, a, args):
    (x,) = args
    return list(_stable_sort(x, a.get("dim", -1), bool(a.get("descending", False))))


def _index_topk(rt, a, args):
    # a stable sort, then the first k: the reference's tie order (torch.topk does not promise one)
    (x,) = args
    d = a.get("dim", -1) % x.dim()
    v, i = _stable_sort(x, d, bool(a.get("largest", True)))
    k = a["k"]
    return [v.narrow(d, 0, k).contiguous(), i.narrow(d, 0, k).contiguous()]


def _nonnegative(rt, op: str, index: torch.Tensor, size: int) -> None:
    """Record on the device whether ``index`` has a negative entry (read once after the run with the
    other index checks): torch.gather and the cross entropy losses refuse one, where ``index`` and
    ``index_select`` count it from the end."""
    if index.numel():
        rt.pending.append(((index < 0).any(), f"{op}: an index is out of range for a dim of size {size}", op,
                           rt.node, index, size, False))


def _index_gather(rt, a, args):
    x, i = args
    d = a["dim"] % x.dim()
    _nonnegative(rt, "gather", i, x.shape[d])
    return [torch.gather(x, d, _checked(rt, "gather", i, x.shape[d]))]


CE_TARGET_OPS = ("fused_cross_entropy", "linear_cross_entropy")


def ce_target_check_bytes(n: int, device: str) -> int:
    """Peak bytes ``_ce_targets`` allocates and frees inside its step (compiler/memory.py plans them):
    two bool tensors of the target's length at once."""
    from .memory import block_bytes
    return 2 * block_bytes(n, device)


def _ce_targets(rt, op: str, target: torch.Tensor, classes: int, ignore_index: int, flag: torch.Tensor) -> None:
    """Every target is a class in [0, classes) or ``ignore_index``, else the run raises (TS504, after
    the run like every index check): torch refuses such a label, and the loss would otherwise count
    the row with a loss of 0 and no gradient.

    Nothing new outlives the step (the memory plan is exact): the verdict goes into ``flag``, one
    bool the step owns for its life, cleared at its first run of each call and ORed by every run, and the pending entry names no
    index tensor (holding the target would keep it alive past its last reader). Its temporaries,
    at most two bool tensors of the target's length, are freed inside the step."""
    # The verdict is sticky within one call: a step that runs several times in the call (a loop body)
    # ORs every run into the flag, which is cleared only at its first run of the call (rt.checked is
    # new for every call and every graph capture) and read once at the end.
    key = ("ce_targets", id(flag))
    first = key not in rt.checked
    if first:
        rt.checked[key] = flag
        rt.pending.append((flag, f"{op}: a target is out of range for {classes} classes", op, rt.node, None,
                           classes, False))
    if target.numel() and _mod('.fused_ce').check_targets_into(target, classes, ignore_index, flag, first):
        return       # the check and the flag in one launch (fused_ce._ce_check)
    if first:
        flag.zero_()
    if not target.numel():
        return
    if target.device.type == "cpu":
        # the same verdict from the host's copy of the targets: their range first (one pass), the
        # element test only when some target is outside [0, classes)
        t = target.numpy()
        if int(t.min()) < 0 or int(t.max()) >= classes:
            if bool((((t < 0) | (t >= classes)) & (t != ignore_index)).any()):
                flag.fill_(True)
        return
    bad = target < 0
    torch.logical_or(bad, target >= classes, out=bad)
    bad &= target != ignore_index
    torch.logical_or(flag, bad.any().reshape(flag.shape), out=flag)
    del bad


def _index_scatter_add(rt, a, args):
    x, i, src = args
    d = a["dim"] % x.dim()
    i = _checked(rt, "scatter_add", i, x.shape[d])
    with _Deterministic():
        return [x.clone().scatter_add_(d, i, src.to(x.dtype))]


def _index_select(rt, a, args):
    x, i = args
    d = a["dim"] % x.dim()
    return [torch.index_select(x, d, _checked(rt, "index_select", i.reshape(-1), x.shape[d]))]


def _index_copy(rt, a, args):
    # indices are checked unique, so every row is written once and the order of writes cannot matter
    x, i, src = args
    d = a["dim"] % x.dim()
    i = _checked(rt, "index_copy", i, x.shape[d], unique=True)
    # a loop's iteration count lives on the host (an imported scan or recurrent layer writes step k
    # at k): move it to the buffer's device, a copy of one integer
    return [x.index_copy(d, i.to(x.device), src.to(x.dtype))]


def _index_index(rt, a, args):
    x, idx = args[0], list(args[1:])
    return [x[tuple(slice(None) if i is None else _checked(rt, "index", i, x.shape[d]) for d, i in enumerate(idx))]]


def _index_kvq_attention(rt, a, args):
    """kvq_attention through truestar.kvquant's split KV kernel (float16 or bfloat16 math, float32
    accumulation, fixed order merge); its first run is region checked against the float64
    reference like every library step. Meta tensors (the memory planner) get a meta result."""
    q, kd, ks, vd, vs, tk, tv, tl = args[:8]
    pl = args[8] if len(args) > 8 else None
    kb, vb = (args[9], args[10]) if len(args) > 10 and args[9] is not None else (None, None)
    if q.device.type == "meta":
        return [torch.empty(q.shape, dtype=q.dtype, device="meta")]
    KQ = _mod('..kvquant')
    half = q.dtype if q.dtype in (torch.float16, torch.bfloat16) else torch.float16
    if a["fmt"] == "fp8":
        kd, vd = kd.view(torch.float8_e4m3fn), vd.view(torch.float8_e4m3fn)
    if kb is not None:                  # int4 / nvfp4: E4M3 block scales passed as their uint8 bits
        rot = bool(a.get("rot", False))
        kc = KQ.QuantKV(kd, ks.float(), a["fmt"], a["group"], False, kb.view(torch.float8_e4m3fn), rot)
        vc = KQ.QuantKV(vd, vs.float(), a["fmt"], a["vgroup"], False, vb.view(torch.float8_e4m3fn), rot)
    else:
        kc = KQ.QuantKV(kd, ks.float(), a["fmt"], a["group"], bool(a["channel"]))
        vc = KQ.QuantKV(vd, vs.float(), a["fmt"], a["vgroup"])
    det = getattr(getattr(rt, "opts", None), "deterministic", None)   # None follows torch
    out = KQ.decode_attention(q.to(half), kc, vc, scale=a.get("scale") or None, deterministic=det,
                              verify=False, tail=(tk.to(half), tv.to(half), tl.reshape(1).to(torch.int32)),
                              prefix_len=None if pl is None else pl.reshape(1).to(torch.int32))
    return [out.to(q.dtype)]


def _index_quant_linear(rt, a, args):
    """quant_linear (truestar.quant.native): the quantized kernel on CUDA for float16 and bfloat16
    activations, whose first call per shape is checked against the exact float64 product of the
    operands it read (verdict a, docs/QUANT.md), else the float64 reference rounded once. Meta
    tensors (the memory planner) get a meta result."""
    x, data, scale, zero, perm, bias = args
    n = data.shape[0]
    if x.device.type == "meta":
        return [torch.empty(tuple(x.shape[:-1]) + (n,), dtype=x.dtype, device="meta")]
    QN = _mod('..quant.native')
    # no kernel check on a run without checks (the compile cache canary feeds made up operands)
    return [QN.run(x, QN.weight_of(a["spec"], data, scale, zero, perm), bias, verify=rt.mode != "off")]


def _index_mla_attention(rt, a, args):
    """mla_attention through truestar.mla.latent: the fused Triton kernel on CUDA, the same math in
    torch ops on the CPU; region checked against the float64 reference on its first run."""
    q = args[0]
    if q.device.type == "meta":
        return [torch.empty(q.shape[:3] + (args[8].shape[1],), dtype=q.dtype, device="meta")]
    latent = _mod('..mla.latent')
    fn = latent.latent_attention if q.device.type == "cuda" else latent.composite
    return [fn(*args, float(a["scale"]))]


def _index_paged_attention(rt, a, args):
    """paged_attention through truestar.serve.paged: the Triton kernel on CUDA, numba on the CPU.
    Table entries and positions are index checked (flags read after the run, no host sync); the
    first run is region checked against the float64 reference like every library step."""
    q, kp, vp, table, pos = args
    if q.device.type == "meta":
        return [torch.empty(q.shape, dtype=q.dtype, device="meta")]
    paged_attention_kernel = _mod('..serve.paged').paged_attention_kernel
    block = int(a["block"])
    table = _checked(rt, "paged_attention", table, kp.shape[0] // block)
    pos = _checked(rt, "paged_attention", pos, table.shape[1] * block)
    return [paged_attention_kernel(q, kp, vp, table, pos, int(a["layer"]), block, float(a["scale"]))]


def _linattn_args(a, args):
    return [None if x is None else x for x in args[:5]], dict(rule=a["rule"], scale=float(a["scale"]))


def _index_linear_attention(rt, a, args):
    """linear_attention (P60) through truestar.linattn: the Triton kernels on CUDA, the chunked
    PyTorch form on the CPU, the chunk pinned when deterministic. Region checked against the float64
    recurrence on the first run like every library step."""
    (q, k, v, g, beta), kw = _linattn_args(a, args)
    if q.device.type == "meta":
        return [torch.empty(v.shape, dtype=v.dtype, device="meta")]
    linear_attention = _mod('..linattn.op').linear_attention
    det = getattr(getattr(rt, "opts", None), "deterministic", None)
    return [linear_attention(q, k, v, g, beta, deterministic=det, decode=_linattn_decode(rt), **kw)]


def _index_linear_attention_vjp(rt, a, args):
    """The cotangent of operand ``wrt``: autograd through the chunked form at chunk 16."""
    (q, k, v, g, beta), kw = _linattn_args(a, args)
    i = a["wrt"]
    x = args[i]
    if x.device.type == "meta":
        return [torch.empty(x.shape, dtype=x.dtype, device="meta")]
    chunked = _mod('..linattn.chunked').chunked
    DET_CHUNK = _mod('..linattn.triton_kernels').DET_CHUNK
    with torch.inference_mode(False), torch.enable_grad():
        leaves = [None if t is None else t.detach().clone().requires_grad_(j == i)
                  for j, t in enumerate((q, k, v, g, beta))]
        o, _ = chunked(*leaves, chunk=DET_CHUNK, **kw)
        (gx,) = torch.autograd.grad(o, [leaves[i]], args[5].to(o.dtype), allow_unused=True)
    return [torch.zeros_like(x) if gx is None else gx.to(x.dtype)]


def _index_linear_attention_jvp(rt, a, args):
    """The tangent of o: forward AD (torch.func.jvp) through the chunked form at chunk 16."""
    (q, k, v, g, beta), kw = _linattn_args(a, args)
    if q.device.type == "meta":
        return [torch.empty(v.shape, dtype=v.dtype, device="meta")]
    chunked = _mod('..linattn.chunked').chunked
    DET_CHUNK = _mod('..linattn.triton_kernels').DET_CHUNK
    ins = [q, k, v, g, beta]
    present = [j for j, x in enumerate(ins) if x is not None]

    def f(*xs):
        full = list(ins)
        for j, x in zip(present, xs):
            full[j] = x
        return chunked(*full, chunk=DET_CHUNK, **kw)[0]
    tans = tuple(torch.zeros_like(ins[j]) if args[5 + j] is None else args[5 + j].to(ins[j].dtype) for j in present)
    with torch.inference_mode(False):
        return [torch.func.jvp(f, tuple(ins[j] for j in present), tans)[1].to(v.dtype)]


def _moe_tf32(rt, x) -> bool:
    return bool(getattr(getattr(rt, "opts", None), "allow_tf32", False)) and x.dtype == torch.float32


def _moe_key(args, act: str) -> tuple:
    return ("moe_saved", act) + tuple(id(t) for t in args[:5])


def _index_moe_experts(rt, a, args, keep: bool = False):
    """moe_experts through truestar.moe.routed: only the routed experts (Triton on CUDA, the torch
    grouped form on the CPU). An expert index outside 0..E-1 is recorded on the device and raised
    after the run; region checked against the float64 definition on the first run.

    ``keep`` (set by the plan when a moe_experts_grad step reads the same operands): the forward
    also writes what the backward reads and leaves it in ``rt.checked`` for that step, which then
    does not run the forward again. The entry lives until the grad step takes it, at most until the
    end of the run (``Runtime.raise_pending`` clears ``checked``)."""
    x, idx, w, gu, dn = args
    if x.device.type == "meta":
        return [torch.empty(x.shape, dtype=x.dtype, device="meta")]
    R = _mod('..moe.routed')
    E = gu.shape[0]
    if not R.kernels_take(x, a["act"]):
        idx = _checked(rt, "moe_experts", idx, E)
        return [R.routed_experts(x, idx, w, gu, dn, a["act"]).to(x.dtype)]
    tf32 = _moe_tf32(rt, x)
    out, bad, saved = R.forward(x, idx, w, gu, dn, a["act"], save=keep, tf32=tf32)
    rt.pending.append((bad, f"moe_experts: an expert index is out of range for {E} experts", "moe_experts",
                       rt.node, idx, E, False))
    if keep:
        rt.checked[_moe_key(args, a["act"])] = (tuple(args[:5]), saved, tf32)
    return [out]


def _index_moe_experts_grad(rt, a, args):
    """moe_experts_grad: the routed backward, one call for all four cotangents, on the buffers the
    moe_experts step of the same operands saved in this run (see ``_index_moe_experts``). Without
    them (the step runs alone, as in a region check, or its operands are other tensors) the routed
    forward runs here first."""
    x, idx, w, gu, dn, do = args
    if x.device.type == "meta":
        return [torch.empty(t.shape, dtype=t.dtype, device="meta") for t in (x, w, gu, dn)]
    R = _mod('..moe.routed')
    experts_vjp = _mod('..moe.torch_op').experts_vjp
    if not R.kernels_take(x, a["act"]):
        idx = _checked(rt, "moe_experts_grad", idx, gu.shape[0])
        return experts_vjp(x, idx, w, gu, dn, a["act"], do)
    tf32 = _moe_tf32(rt, x)
    kept = rt.checked.pop(_moe_key(args, a["act"]), None)
    if kept is not None and kept[2] == tf32 and all(p is q for p, q in zip(kept[0], args[:5])):
        saved = kept[1]                      # the forward step already recorded its index flag
    else:
        _, bad, saved = R.forward(x, idx, w, gu, dn, a["act"], save=True, tf32=tf32)
        rt.pending.append((bad, f"moe_experts_grad: an expert index is out of range for {gu.shape[0]} experts",
                           "moe_experts_grad", rt.node, idx, gu.shape[0], False))
    dx, dw, dgu, ddn = R.backward(do, x, idx, w, gu, dn, a["act"], saved, tf32)
    return [dx.to(x.dtype), dw.to(w.dtype), dgu.to(gu.dtype), ddn.to(dn.dtype)]


def _state_dtype(v):
    return torch.float64 if v.dtype == torch.float64 else torch.float32


def _index_linear_attention_state(rt, a, args):
    """linear_attention_state: the recurrence from the state ``s0`` (absent: zeros), returning the
    output and the state after the last step. Same kernels as linear_attention (their
    ``initial_state`` and final state), same first run check, which covers both results."""
    (q, k, v, g, beta), kw = _linattn_args(a, args)
    s0 = args[5]
    if q.device.type == "meta":
        B, _, H, dk = q.shape
        return [torch.empty(v.shape, dtype=v.dtype, device="meta"),
                torch.empty((B, H, dk, v.shape[-1]), dtype=_state_dtype(v), device="meta")]
    linear_attention = _mod('..linattn.op').linear_attention
    det = getattr(getattr(rt, "opts", None), "deterministic", None)
    if s0 is not None:
        s0 = s0.to(_state_dtype(v))
    o, S = linear_attention(q, k, v, g, beta, deterministic=det, initial_state=s0, output_final_state=True,
                            decode=_linattn_decode(rt), **kw)
    return [o, S]


def _index_linear_attention_anchored(rt, a, args):
    """linear_attention_anchored: one layer's anchored decode call (truestar.linattn.anchored.anchored_call):
    the chunk kernels' anchored launch on CUDA, bitwise the whole sequence call's rows; the chunked
    form elsewhere. Returns the outputs and the new boundary state, tail and tail length."""
    (q, k, v, g, beta), kw = _linattn_args(a, args)
    sb, tail, n = args[5], args[6], args[7]
    if q.device.type == "meta":
        return [torch.empty(v.shape, dtype=v.dtype, device="meta"),
                torch.empty(sb.shape, dtype=_state_dtype(v), device="meta"),
                torch.empty(tail.shape, dtype=_state_dtype(v), device="meta"),
                torch.empty(n.shape, dtype=torch.int32, device="meta")]
    anchored_call = _mod('..linattn.anchored').anchored_call
    det = getattr(getattr(rt, "opts", None), "deterministic", None)
    sd = _state_dtype(v)
    o, S, t, nn = anchored_call(q, k, v, g, beta, sb.to(sd), tail.to(sd), n.to(torch.int32), deterministic=det, **kw)
    return [o, S, t, nn]


def _linattn_decode(rt):
    """The linear attention decode mode of a compiled call: "trainer" for a policy invariant
    executor (its short calls run the chunk kernels, as the whole sequence call does; docs/ONPOLICY.md),
    else the switch (None: ``decode_mode()``)."""
    return "trainer" if getattr(getattr(rt, "opts", None), "policy_invariant", False) else None


def _index_linear_attention_state_vjp(rt, a, args):
    """The cotangent of operand ``wrt`` (5: the state) for the cotangents of o and of the final
    state: autograd through the chunked form at chunk 16."""
    (q, k, v, g, beta), kw = _linattn_args(a, args)
    s0, do, dS = args[5], args[6], args[7]
    i = a["wrt"]
    x = args[i]
    if x.device.type == "meta":
        return [torch.empty(x.shape, dtype=x.dtype, device="meta")]
    chunked = _mod('..linattn.chunked').chunked
    DET_CHUNK = _mod('..linattn.triton_kernels').DET_CHUNK
    with torch.inference_mode(False), torch.enable_grad():
        leaves = [None if t is None else t.detach().clone().requires_grad_(j == i)
                  for j, t in enumerate((q, k, v, g, beta, None if s0 is None else s0.to(_state_dtype(v))))]
        o, S = chunked(*leaves[:5], chunk=DET_CHUNK, initial_state=leaves[5], **kw)
        # a result that does not depend on the operand (the final state never reads q) has no graph
        pairs = [(y, d.to(y.dtype)) for y, d in ((o, do), (S, dS)) if d is not None and y.requires_grad]
        gx = None
        if pairs:
            (gx,) = torch.autograd.grad([y for y, _ in pairs], [leaves[i]], [d for _, d in pairs], allow_unused=True)
    return [torch.zeros_like(x) if gx is None else gx.to(x.dtype)]


def _index_linear_attention_state_jvp(rt, a, args):
    """The tangents of o and of the final state: forward AD through the chunked form at chunk 16."""
    (q, k, v, g, beta), kw = _linattn_args(a, args)
    sd = _state_dtype(v)
    if q.device.type == "meta":
        B, _, H, dk = q.shape
        return [torch.empty(v.shape, dtype=v.dtype, device="meta"),
                torch.empty((B, H, dk, v.shape[-1]), dtype=sd, device="meta")]
    chunked = _mod('..linattn.chunked').chunked
    DET_CHUNK = _mod('..linattn.triton_kernels').DET_CHUNK
    ins = [q, k, v, g, beta, None if args[5] is None else args[5].to(sd)]
    present = [j for j, x in enumerate(ins) if x is not None]

    def f(*xs):
        full = list(ins)
        for j, x in zip(present, xs):
            full[j] = x
        return chunked(*full[:5], chunk=DET_CHUNK, initial_state=full[5], **kw)
    tans = tuple(torch.zeros_like(ins[j]) if args[6 + j] is None else args[6 + j].to(ins[j].dtype) for j in present)
    with torch.inference_mode(False):
        to, tS = torch.func.jvp(f, tuple(ins[j] for j in present), tans)[1]
    return [to.to(v.dtype), tS.to(sd)]


def _conv_args(a, args):
    """The four operands in their promoted dtype (a program may hand x in float64 by the importer's
    calling convention and the state in float32, as the plain chain's torch.cat accepted), the
    width and the activation."""
    ops = list(args[:4])
    dt = None
    for t in ops:
        if t is not None:
            dt = t.dtype if dt is None else torch.promote_types(dt, t.dtype)
    ops = [None if t is None else t.to(dt) for t in ops]
    return ops, int(a["width"]), a["activation"]


def _index_causal_conv_state(rt, a, args):
    """causal_conv_state: the short causal convolution with its state (truestar.linattn.conv_state):
    the Triton kernel on CUDA, the fixed order PyTorch form on the CPU. First run checked: y at the
    op's derived bound over the term magnitudes, the state exactly."""
    (x, s0, w, b), width, act = _conv_args(a, args)
    if x.device.type == "meta":
        B, C, T = x.shape
        return [torch.empty((B, C, T), dtype=x.dtype, device="meta"),
                torch.empty((B, C, width), dtype=x.dtype, device="meta")]
    y, S = _mod('..linattn.conv_state').causal_conv_state(x, s0, w, b, width, act)
    return [y, S]


def _index_causal_conv_state_vjp(rt, a, args):
    """The cotangent of operand ``wrt``: autograd through the fixed order PyTorch form."""
    (x, s0, w, b), width, act = _conv_args(a, args)
    dy, dS = args[4], args[5]
    i = a["wrt"]
    t = args[i]
    if t.device.type == "meta":
        return [torch.empty(t.shape, dtype=t.dtype, device="meta")]
    torch_form = _mod('..linattn.conv_state').torch_form
    with torch.inference_mode(False), torch.enable_grad():
        leaves = [None if u is None else u.detach().clone().requires_grad_(j == i) for j, u in enumerate((x, s0, w, b))]
        y, S = torch_form(*leaves, width, act)
        pairs = [(r, d.to(r.dtype)) for r, d in ((y, dy), (S, dS)) if d is not None and r.requires_grad]
        gx = None
        if pairs:
            (gx,) = torch.autograd.grad([r for r, _ in pairs], [leaves[i]], [d for _, d in pairs], allow_unused=True)
    return [torch.zeros_like(t) if gx is None else gx.to(t.dtype)]


def _index_causal_conv_state_jvp(rt, a, args):
    """The tangents of y and S: forward AD through the fixed order PyTorch form."""
    (x, s0, w, b), width, act = _conv_args(a, args)
    if x.device.type == "meta":
        B, C, T = x.shape
        return [torch.empty((B, C, T), dtype=x.dtype, device="meta"),
                torch.empty((B, C, width), dtype=x.dtype, device="meta")]
    torch_form = _mod('..linattn.conv_state').torch_form
    ins = [x, s0, w, b]
    present = [j for j, u in enumerate(ins) if u is not None]

    def f(*xs):
        full = list(ins)
        for j, u in zip(present, xs):
            full[j] = u
        return torch_form(*full, width, act)
    tans = tuple(torch.zeros_like(ins[j]) if args[4 + j] is None else args[4 + j].to(ins[j].dtype) for j in present)
    with torch.inference_mode(False):
        ty, tS = torch.func.jvp(f, tuple(ins[j] for j in present), tans)[1]
    return [ty.to(x.dtype), tS.to(x.dtype)]


def _index_attention_grad(rt, a, args, lse=None, ranges=None):
    """attention_grad (ir/attention_grad.py) through compiler/attention_bwd.py: Truestar's Triton
    kernels on CUDA (fixed order sums, no atomics), float32 torch blocks on the CPU. ``lse``: the
    forward kernel's log sum exp per query row, when it stored one (Lowering.request_lse)."""
    attention_grad = _mod('.attention_bwd').attention_grad
    o = getattr(rt, "opts", None)
    tf32 = bool(getattr(o, "allow_tf32", False))
    # the same bits modes keep IEEE float32 products in the backward, as the forward does
    portable = bool(getattr(o, "same_bits", False) or getattr(o, "portable_tensor_cores", False))
    order = a.get("out_order")      # the storage order its layout readers want (layout_chain.choose_source_orders)
    pz = bool(a.get("pos_zero", False))  # +0.0 for -0.0: read as a zero padded sum's view (layout_chain.merge_zero_cats)
    mk = {"mask": args[5]} if len(args) > 5 and args[5] is not None else {}    # a boolean mask (6th operand)
    if mk and ranges is not None:      # its ranges, scanned once for the forward (MaskScanStep)
        mk["ranges"] = ranges
    if lse is not None:
        return [attention_grad(*args[:5], float(a["scale"]), bool(a["is_causal"]), tf32=tf32, lse=lse,
                               portable=portable, out_order=order, pos_zero=pz, **mk)]
    return [attention_grad(*args[:5], float(a["scale"]), bool(a["is_causal"]), tf32=tf32, portable=portable,
                           out_order=order, pos_zero=pz, **mk)]


def _index_fused_cross_entropy(rt, a, args):
    """fused_cross_entropy (ir/fused_ce.py) through compiler/fused_ce.py: one Triton kernel per row
    on CUDA, F.cross_entropy on the CPU."""
    fused_cross_entropy = _mod('.fused_ce').fused_cross_entropy
    return [fused_cross_entropy(args[0], args[1], a["reduction"], int(a.get("ignore_index", -100)))]


def _index_linear_cross_entropy(rt, a, args):
    """linear_cross_entropy (ir/fused_ce.py) through compiler/fused_ce.py: the head's logits a block
    of rows at a time (Truestar's Triton kernels on CUDA, float32 torch blocks on the CPU)."""
    from .fused_ce import linear_cross_entropy
    opts = getattr(rt, "opts", None)
    tf32 = bool(getattr(opts, "allow_tf32", False))
    return linear_cross_entropy(args[0], args[1], args[2], args[3], a["reduction"], int(a.get("ignore_index", -100)),
                                grads=bool(a.get("grads", False)), tf32=tf32, out_dtype=a.get("out_dtype"),
                                logits_dtype=a.get("logits_dtype"), cublas=bool(getattr(opts, "cublas", False)),
                                grad_dtype=a.get("grad_dtype"), work_rows=a.get("work_rows"))


def _low_memory_steps(plan) -> None:
    """A program compiled with a memory budget: each linear cross entropy step holds the logits of
    fused_ce.LOW_WORK_ROWS rows at a time instead of a block of them (64 MiB of float32 logits), and
    its weight gradient adds each chunk of Lumen's split order as it comes instead of holding every
    chunk's partial at once (128 MiB for the Llama head of the A2 rows, 8192 classes). Where that would
    change a bit, fused_ce._work_rows keeps the block (docs/MEMORY.md, The lowest peak). The memory plan
    reads the same step attribute."""
    from .fused_ce import LOW_WORK_ROWS
    for st in plan.steps:
        if isinstance(st, IndexStep) and st.node.op == "linear_cross_entropy":
            st.attrs = dict(st.attrs, work_rows=LOW_WORK_ROWS)


INDEX_IMPLS = {"linear_cross_entropy": _index_linear_cross_entropy, "attention_grad": _index_attention_grad, "sort": _index_sort, "topk": _index_topk, "gather": _index_gather,
               "scatter_add": _index_scatter_add, "index_select": _index_select, "index_copy": _index_copy,
               "index": _index_index, "kvq_attention": _index_kvq_attention,
               "quant_linear": _index_quant_linear,
               "linear_attention": _index_linear_attention,
               "mla_attention": _index_mla_attention,
               "paged_attention": _index_paged_attention,
               "linear_attention_vjp": _index_linear_attention_vjp,
               "linear_attention_jvp": _index_linear_attention_jvp,
               "linear_attention_state": _index_linear_attention_state,
               "linear_attention_state_vjp": _index_linear_attention_state_vjp,
               "linear_attention_anchored": _index_linear_attention_anchored,
               "linear_attention_state_jvp": _index_linear_attention_state_jvp,
               "causal_conv_state": _index_causal_conv_state,
               "causal_conv_state_vjp": _index_causal_conv_state_vjp,
               "causal_conv_state_jvp": _index_causal_conv_state_jvp,
               "fused_cross_entropy": _index_fused_cross_entropy,
               "moe_experts": _index_moe_experts, "moe_experts_grad": _index_moe_experts_grad}


# One byte index_copy verdicts per call written side by side (Runtime.flag_arena): a CUDA graph
# recording then copies up to FLAG_ARENA of them to the host in one copy instead of one each. A decode
# block's two KV cache writes had two copies of about 1.2 us each plus a launch gap (L40S, 2026-12-09).
# 0 gives every verdict its own byte (one copy each).
FLAG_ARENA = 64


def _flag_slot(rt, device) -> torch.Tensor:
    """The next free one byte flag of rt's flag arena on ``device`` (a new arena when none, another
    device, or full)."""
    a = rt.flag_arena
    if a is None or a[0].device != device or a[1] >= a[0].numel():
        a = rt.flag_arena = [torch.empty(FLAG_ARENA, dtype=torch.int8, device=device), 0]
    a[1] += 1
    return a[0][a[1] - 1:a[1]]


class IndexStep(Step):
    """Sorting and data movement (sort, topk, gather, scatter_add, index_select, index_copy, index)
    through torch on the executor's device. Entries are copied, never computed, except the sums of
    repeated scatter_add indices (deterministic, in torch's order). Checked against the reference on
    the first run like a library kernel."""

    kind = "library"
    lse_slot = None      # attention_grad: the slot of the forward's log sum exp, when its kernel stores it
    ranges_slots = None  # attention_grad: the slots of its mask's ranges, when the forward scanned them

    def __init__(self, name, node, in_slots, outs, device: str = ""):
        super().__init__(name, [node])
        from . import gather_native as GN
        self.node = node
        self.fn = INDEX_IMPLS[node.op]
        self.attrs = node.attrs
        self.in_slots = in_slots
        self.outs = outs
        self.impl = f"torch ({node.op})"
        if node.op == "attention_grad":
            self.impl = "truestar attention_grad (" + ("triton" if device == "cuda" else "float32 torch blocks") + ")"
        if node.op == "paged_attention":
            self.impl = "truestar paged_attention (" + ("triton" if device == "cuda" else "numba") + ")"
        if node.op in ("linear_cross_entropy", "fused_cross_entropy"):
            self.impl = f"truestar {node.op} (" + ("triton" if device == "cuda" else "torch blocks") + ")"
        if node.op == "linear_cross_entropy" and device == "cuda" and str(node.inputs[0].type.dtype) in (
                "torch.float32", "float32"):
            self.impl += ", strict float32 products on Lumen's GEMM where it takes them"
        # Truestar's own kernel (compiler/gather_native.py) for the reads it takes; None keeps torch
        self.native = None if GN.static_reason(node, device) else GN.backend_for(device)
        if self.native:
            self.impl = f"truestar {node.op} ({self.native})"
        self.scatter_order = "position"
        self.forms = set()       # scatter_add on the CPU: the forms that ran (owner rows, column walker)
        if node.op == "scatter_add" and self.native == "numba":
            from .scatter_owner import scatter_order
            self.scatter_order = scatter_order()
        self.torch_runs = 0      # calls whose tensors the native kernel did not take (shown in the entry)
        self.moe_keep = False    # moe_experts: a moe_experts_grad step of the plan reads the same operands

    def run(self, env, rt):
        """Run the index op and store its outputs.

        Cross entropy targets are range checked first. A native kernel is used when it takes the tensors
        (its index check queued on ``rt.pending``); otherwise the torch implementation runs.

        Args:
            env: the slot list of the running plan.
            rt: the bound runtime of the call.
        """
        rt.node = self.node
        args = [None if s is None else env[s] for s in self.in_slots]
        if self.node.op in CE_TARGET_OPS:      # the targets' range, before the loss
            lin = self.node.op == "linear_cross_entropy"
            target = args[3] if lin else args[1]
            # one bool per thread and device, kept by the step (a thread rank's call never reads another's)
            flags = self.__dict__.setdefault("_ce_flags", {})
            key = (threading.get_ident(), target.device)
            flag = flags.get(key)
            if flag is None:
                flag = flags[key] = torch.zeros(1, dtype=torch.bool, device=target.device)
            _ce_targets(rt, self.node.op, target, args[1].shape[0] if lin else args[0].shape[1],
                        int(self.attrs.get("ignore_index", -100)), flag)
        if self.moe_keep:
            env[self.outs[0]] = _index_moe_experts(rt, self.attrs, args, keep=True)[0]
            return
        if self.native:
            GN = _mod('.gather_native')
            if self.node.op == "scatter_add":
                info = {}
                sorts = getattr(rt, "sorts", None)
                if self.native == "numba" and sorts is None:
                    from .scatter_owner import SortCache
                    sorts = SortCache()
                    try:
                        rt.sorts = sorts
                    except AttributeError:      # a stand in runtime without the slot: no reuse
                        pass
                got = GN.scatter_add(self.attrs, args, self.native, sorts=sorts, order=self.scatter_order,
                                     info=info)
                if "form" in info:
                    self.forms.add(info["form"])
            else:
                # the verdict goes into this call's flag arena beside the index_copy verdicts (a decode
                # step's embedding, rotary and mask rows): a CUDA graph recording copies them all to
                # the host in one copy, with no stack kernel and no memset per read
                arena = (_flag_slot(rt, args[0].device) if FLAG_ARENA and self.native == "triton"
                         and isinstance(args[0], torch.Tensor) and args[0].is_cuda else None)
                got = GN.gather(self.node.op, self.attrs, args, self.native, flag=arena)
            if got is not None:
                out, flag, src = got
                if self.node.op == "gather":
                    _nonnegative(rt, "gather", args[1], _index_size("gather", self.attrs, args))
                rt.pending.append((flag, f"{self.node.op}: an index is out of range", self.node.op, rt.node,
                                   src, _index_size(self.node.op, self.attrs, args), False))
                env[self.outs[0]] = out
                return
            self.torch_runs += 1
        kw = {} if self.ranges_slots is None else {"ranges": [env[s] for s in self.ranges_slots]}
        if self.lse_slot is not None:       # attention_grad reading the forward's log sum exp
            res = self.fn(rt, self.attrs, args, lse=env[self.lse_slot], **kw)
        else:
            res = self.fn(rt, self.attrs, args, **kw)
        for s, r in zip(self.outs, res):
            env[s] = r

    @property
    def out(self) -> int:
        """The slot of the first output."""
        return self.outs[0]

    def run_into(self, env, rt, j: int):
        """``index_copy`` written into the buffer of its input 0 (the memory planner proved it dead
        after this step, or the caller declared it updated in place): the KV cache of a decode step
        is then written at its new positions only, not copied whole. Same entries, same order of
        writes (indices are checked unique), so the result is bitwise the out of place one."""
        if self.node.op != "index_copy" or j != 0:
            raise RuntimeError(f"[TS1829] index step {self.node.op} has no in place form for input {j}")
        rt.node = self.node
        x, i, src = [env[s] for s in self.in_slots]
        d = self.attrs["dim"] % x.dim()
        GN, ICS = _mod('.gather_native'), _mod('.index_copy_strided')
        flag = None
        if FLAG_ARENA and ICS.plan(x, d, i, src) is not None:
            # the check and the copy in one launch, the verdict written into this call's flag arena
            # beside the other index_copy verdicts (one device to host copy for all of them when a
            # CUDA graph records the call, compiler/graphs.py _copy_verdicts)
            flag = ICS.index_copy_rows(x, d, i, src, flag=_flag_slot(rt, x.device))
        if flag is None:
            flag = GN.index_copy_rows(x, d, i, src)      # the index checks, then the copy if they hold
        if flag is None and not src.is_contiguous():
            # a strided source (the value slice of a stacked q, k, v projection): one launch too
            flag = ICS.index_copy_rows(x, d, i, src)
        if flag is not None:
            rt.pending.append((flag, f"index_copy: an index is out of range or repeated for a dim of size "
                                     f"{x.shape[d]}", "index_copy", rt.node, i, x.shape[d], True))
            self.native_copies = getattr(self, "native_copies", 0) + 1
            env[self.outs[0]] = x
            return
        idx = _checked(rt, "index_copy", i, x.shape[d], unique=True)
        src = src.to(x.dtype)
        # the check is read after the run and idx is clamped: on a bad index the rows get their own
        # values back, so the caller's buffer (a KV pool other sequences share) keeps every entry
        bad = next((p[0] for p in reversed(rt.pending) if p[4] is i and p[6]), None)
        if bad is not None:
            src = torch.where(bad, x.index_select(d, idx), src)
        x.index_copy_(d, idx, src)
        env[self.outs[0]] = x

    def entry(self):
        """The base entry plus ``impl``, naming the calls that fell back to torch and the scatter forms that ran."""
        e = super().entry()
        if getattr(self, "native_copies", 0):
            e["impl"] = "truestar index_copy (triton), in place"
            return e
        e["impl"] = self.impl if not (self.native and self.torch_runs) else             f"{self.impl}, torch ({self.node.op}) on {self.torch_runs} calls"
        if self.forms:
            e["impl"] += ": " + ", ".join(sorted(self.forms))
        return e


def _index_size(op, attrs, args) -> int:
    """The size of the input dim the first index tensor reads (for the out of range message)."""
    x = args[0]
    if op in ("index_select", "gather", "scatter_add"):
        return x.shape[attrs["dim"] % x.dim()]
    k = next(k for k, t in enumerate(args[1:]) if t is not None)
    return x.shape[k]


class IntStep(Step):
    """Integer tensor arithmetic run by the reference implementation on the device's own tensors
    (plain torch integer ops, exact on any device). Checked against the CPU reference on the first
    run, with zero tolerance."""

    kind = "library"

    def __init__(self, name, node, in_slots, out, shape_idx, device: str = ""):
        super().__init__(name, [node])
        from .coverage_rules import DEVICE_INT_IMPLS
        from . import gather_native as GN
        self.node = node
        self.fn = DEVICE_INT_IMPLS.get(node.op, iref.IMPLS[node.op])
        self.attrs = node.attrs
        self.in_slots = in_slots
        self.out = out
        self.shape_idx = shape_idx
        self.impl = f"torch integer {node.op}"
        if node.op == "require":     # ir/require.py: bool(ok.all()) on the host, then the message
            self.host_read = "require reads its condition on the host to raise TS505"
        self.native = None if GN.static_reason(node, device) else GN.backend_for(device)
        if self.native:
            self.impl = f"truestar {node.op} ({self.native})"
        self.scatter_order = "position"
        self.forms = set()       # scatter_add on the CPU: the forms that ran (owner rows, column walker)
        if node.op == "scatter_add" and self.native == "numba":
            from .scatter_owner import scatter_order
            self.scatter_order = scatter_order()
        self.torch_runs = 0

    def run(self, env, rt):
        """Run the integer op (a native arg extreme kernel when it takes the input) and store the result.
        A float to integer cast of an MPS tensor is converted on the CPU in float64 and copied back.

        Args:
            env: the slot list of the running plan.
            rt: the bound runtime of the call.
        """
        dims = rt.dims
        if self.native:
            GN = _mod('.gather_native')
            x = env[self.in_slots[0]]
            got = GN.arg_extreme(self.node.op, self.attrs, x, None, self.native)
            if got is not None:
                env[self.out] = got
                return
            self.torch_runs += 1
        if self.node.op == "cast" and self.in_slots[0] is not None:
            x = env[self.in_slots[0]]
            if x.device.type == "mps" and x.is_floating_point():
                # MPS saturates out of range float to integer conversions and flushes float32
                # subnormals in x != 0; the reference converts the float64 value on the host. The
                # float32 value widened (exact) and cast there by the same implementation is the
                # reference's conversion of it, then copied back.
                h = x.cpu().to(torch.float64)
                env[self.out] = self.fn(self.attrs, [h], tuple(dims[i] for i in self.shape_idx)).to(x.device)
                return
        env[self.out] = self.fn(self.attrs, [None if s is None else env[s] for s in self.in_slots],
                                tuple(dims[i] for i in self.shape_idx))

    def entry(self):
        """The base entry plus ``impl``."""
        e = super().entry()
        e["impl"] = self.impl
        return e


class CondStep(Step):
    """An if/else: reads the predicate on the host and runs the then or the else sub plan."""
    kind = "cond"

    host_read = "cond reads its predicate on the host to pick a branch"

    def __init__(self, name, node, pred, args, outs, then, other):
        super().__init__(name, [node])
        self.pred, self.args, self.outs, self.then, self.other = pred, args, outs, then, other

    def sub_plans(self):
        """The then plan and the else plan."""
        return [self.then, self.other]

    def run(self, env, rt):
        """Run the then plan when the predicate is true, else the other plan, and store its results.

        Args:
            env: the slot list of the running plan.
            rt: the bound runtime of the call.
        """
        plan = self.then if bool(env[self.pred].item()) else self.other
        res = plan.run([env[s] for s in self.args], rt)
        for s, r in zip(self.outs, res):
            env[s] = r

    def entry(self):
        """The base entry plus the report entries of both branches under ``regions``."""
        e = super().entry()
        e["regions"] = {"then_branch": self.then.report_entries(), "else_branch": self.other.report_entries()}
        return e


class LoopStep(Step):
    """A loop over a body plan: a fixed trip count from the dim table, or while a condition plan returns true."""
    kind = "loop"

    def __init__(self, name, node, carried, captures, outs, body, cond, trip, limit):
        super().__init__(name, [node])
        self.carried, self.captures, self.outs = carried, captures, outs
        self.body, self.cond, self.trip, self.limit = body, cond, trip, limit
        if cond is not None:
            self.host_read = "the loop reads its condition on the host every iteration"

    def sub_plans(self):
        """The body plan, then the condition plan when there is one."""
        return [self.body] + ([self.cond] if self.cond is not None else [])

    def run(self, env, rt):
        """Run the body with the iteration index, the carried values and the captures until the trip count
        is reached or the condition is false, then store the carried values in the output slots.

        Args:
            env: the slot list of the running plan.
            rt: the bound runtime of the call.

        Raises:
            IRError: TS2179 when the loop exceeds ``max_iterations``, or when the carried values repeat
                exactly (a fixed point or a two cycle) while the condition stays true.
        """
        carried = [env[s] for s in self.carried]
        caps = [env[s] for s in self.captures]
        body = self.body
        track = rt.chk is not None and rt.chk.locating
        if track:
            rt.chk.loops[self] = 0
        if self.cond is None:
            for k in range(max(0, rt.dims[self.trip])):
                if track:
                    rt.chk.loops[self] = k
                carried = body.run([torch.tensor(k, dtype=torch.int64)] + carried + caps, rt)
        else:
            k = 0
            older = old = None
            while bool(self.cond.run(carried + caps, rt)[0].item()):
                if self.limit is not None and k >= self.limit:
                    raise IRError(f"loop ran more than max_iterations={self.limit} times", code="TS2179")
                if k >= STALL_CHECK_FROM and k % STALL_CHECK_EVERY < 3:
                    # A condition that needs more precision than the working dtype never turns false:
                    # the carried values reach a fixed point or a two cycle. Say so instead of spinning.
                    if any(p is not None and all(torch.equal(a, b) for a, b in zip(carried, p))
                           for p in (old, older)):
                        raise IRError(
                            f"loop {self.name} cannot terminate in {rt.opts.dtype} on {rt.opts.device}: after "
                            f"{k} iterations the carried values repeat exactly while the condition stays "
                            f"true. The condition needs more precision than {rt.opts.dtype}; use float32, "
                            f"loosen the threshold or give the loop max_iterations.", code="TS2179")
                    older, old = old, carried
                if track:
                    rt.chk.loops[self] = k
                carried = body.run([torch.tensor(k, dtype=torch.int64)] + carried + caps, rt)
                k += 1
        if track:
            rt.chk.loops.pop(self, None)
        for s, r in zip(self.outs, carried):
            env[s] = r

    def entry(self):
        """The base entry plus the body's (and the condition's) report entries under ``regions``."""
        e = super().entry()
        e["regions"] = {"body": self.body.report_entries()}
        if self.cond is not None:
            e["regions"]["cond"] = self.cond.report_entries()
        return e


# ----------------------------------------------------------------------------- checks


_CONTRACTIONS = {"matmul": (0, -1), "linear": (0, -1), "attention": (1, -2)}   # input, dim summed over


class GroupCheck:
    """Compare the values a kernel group (or a library step) produced with the float64 reference
    implementation of the IR ops it covers, run on the inputs the group really received."""

    fault = ""         # a crash of this region's derived bound (TS1655), named in its refusal

    def __init__(self, nodes, ext, outs, shape_idx, tol, tols=None, dtype: Optional[torch.dtype] = None):
        self.nodes = nodes          # IR nodes in program order
        self.attrs = [ref_attrs(n, dtype) for n in nodes]   # what the reference evaluates each node with
        self.ext = ext              # [(value, kind, slot or None, exact constant or None)]
        self.outs = outs            # [(value, kind, slot)]
        self.shape_idx = shape_idx  # per node: per output: indices into the dim table
        self.tol = tol
        # a kernel with several outputs: {id(value): that output's own tolerance}; ``tol`` is the largest
        self.tols = tols or {}
        self.device = None          # where the last run's reference ran (None: the CPU)
        # values the GPU run may free after node i: read for the last time there, not compared
        keep = {id(v) for v, _, _ in outs}
        # a compared causal_conv_state family value is judged on its own node's inputs
        # (_conv_state_compare reads them after the whole reference ran): they stay too
        # and so does a compared quant_linear's (_quant_bound reads its x and packed leaves after the
        # reference ran; with drop=True on a GPU check device they were freed: TS1655 KeyError on every
        # q, k, v projection of a GPTQ Qwen2.5 decode on the L40S, 12-16)
        for n in nodes:
            if (n.op in _CONV_STATE_OPS or n.op == "quant_linear") and id(n.outputs[0]) in keep:
                keep.update(id(x) for x in n.inputs if x is not None)
        last: Dict[int, int] = {}
        for i, node in enumerate(nodes):
            for x in node.inputs:
                if x is not None:
                    last[id(x)] = i
            for o in node.outputs:
                last.setdefault(id(o), i)
        self.dead_after: List[List[int]] = [[] for _ in nodes]
        for vid, i in last.items():
            if vid not in keep:
                self.dead_after[i].append(vid)

    def size(self, env, rt) -> Tuple[int, int]:
        """(work, peak): elements of the largest step of the reference (an output, or a contraction's
        output times its summed length), and a working set estimate (the inputs plus four times the
        largest value)."""
        dims = rt.dims
        shapes: Dict[int, Tuple[int, ...]] = {}
        peak = 0
        for v, kind, slot, const in self.ext:
            t = const if const is not None else env[slot]
            shapes[id(v)] = tuple(t.shape)
            peak += t.numel()
        work = big = 1
        for node, idxs in zip(self.nodes, self.shape_idx):
            for o, idx in zip(node.outputs, idxs):
                sh = tuple(dims[i] for i in idx)
                shapes[id(o)] = sh
                n = math.prod(sh)
                big = max(big, n)
                inner = 1
                if node.op in _CONTRACTIONS:
                    i, d = _CONTRACTIONS[node.op]
                    s = shapes.get(id(node.inputs[i])) if node.inputs[i] is not None else None
                    inner = s[d] if s and len(s) >= -d else 1
                elif node.op == "conv2d":
                    s = shapes.get(id(node.inputs[1]))
                    inner = math.prod(s[1:]) if s else 1
                work = max(work, n * inner)
        return work, peak + 4 * big

    def reference(self, env, rt, device: Optional[torch.device] = None, drop: bool = False) -> Dict[int, torch.Tensor]:
        """Every value of the group in float64: on the CPU, or on ``device`` with the same
        implementations (``drop`` frees values no later node reads and no comparison needs)."""
        local: Dict[int, torch.Tensor] = {}
        if getattr(self, "_patch", None) is None:
            from types import SimpleNamespace
            self._patch = _patchable(SimpleNamespace(nodes=self.nodes, inputs=[e[0] for e in self.ext],
                                                     outputs=[o[0] for o in self.outs]), True)
        for v, kind, slot, const in self.ext:
            if const is not None:
                local[id(v)] = const if device is None else const.to(device)
            else:
                t = env[slot]
                big = kind == "f" and id(v) in self._patch and t.dim() and t.numel() * 8 >= _rowpatch.MIN_BYTES
                local[id(v)] = (RowPatch(t.detach(), t.shape, device=device or "cpu") if big
                                else _ref_form(t, kind, device))
        dims = rt.dims
        # a kernel with several outputs that stores a 16 bit value and reads it again (a weight
        # gradient product whose epilogue is the update, compiler/lower.py _wgrad_groups) reads the
        # rounded number it stored (rnd_inline): the later nodes take that stored value, as the
        # separate kernels' checks did, while the 16 bit value itself is compared with its float64
        # reference. Without this a float64 gradient that is not rounded moved an Adam L2 step's
        # sign where g is close to -wd p (relative error 0.144 on the new weight, bf16 AMP).
        fed: Dict[int, int] = {}       # value id -> the slot the kernel stored it in
        if len(self.outs) > 1:
            for v, kind, slot in self.outs:
                if kind == "f" and v.type.dtype in (torch.bfloat16, torch.float16) and slot is not None \
                        and any(x is v for n in self.nodes for x in n.inputs):
                    fed[id(v)] = slot
        for i, (node, idxs) in enumerate(zip(self.nodes, self.shape_idx)):
            args = iref._call_args(node, [None if x is None else (
                _ref_form(env[fed[id(x)]], "f", device) if id(x) in fed else local[id(x)]) for x in node.inputs])
            if node.op in iref._RESULT_TYPED and not node.outputs[0].type.dtype.is_floating_point:
                args = iref._in_result_dtype(node.op, args, node.outputs[0].type.dtype)
            shapes = [tuple(dims[i] for i in idx) for idx in idxs]
            shape = shapes[0] if len(shapes) == 1 else shapes
            if device is None:
                res = iref.IMPLS[node.op](self.attrs[i], args, shape)
            else:
                res = iref.call_on_device(node.op, self.attrs[i], args, shape, device)
            res = list(res) if isinstance(res, (list, tuple)) else [res]
            for o, r in zip(node.outputs, res):
                local[id(o)] = r
                if rt.decisions is not None and id(o) in rt.decisions and not _round16(node):
                    if node.op in _ROUTE_DECISION_OPS and id(node.inputs[0]) not in {id(v) for v, _, _, _ in self.ext}:
                        continue       # a float64 recomputation of the scores, not what the step read
                    if node.op in _WINDOW_DECISION_OPS:          # the winner of each window of this run's x
                        # The winner is the reference tie rule applied to the float32 x the kernel read:
                        # the pool gradient's x operand is always stored (Lowering.strided_operand), so
                        # here it is a value the group received (ext), converted to float64 exactly, and
                        # the kernel's own rule is the same one (first maximum of the same float32
                        # values in row major order). tests/test_pool_tie_verdict.py compares the
                        # kernel's routing with these winners bit for bit, and the region check
                        # refuses a kernel that routes otherwise. An x made inside this group would
                        # be a float64 recomputation, not what the kernel read: no winner is recorded.
                        if id(node.inputs[0]) not in {id(v) for v, _, _, _ in self.ext}:
                            continue
                        if device is None:
                            r = iref.max_pool2d_taps(self.attrs[i], args[0], tuple(args[1].shape[2:]))
                        else:
                            with torch.device(device):
                                r = iref.max_pool2d_taps(self.attrs[i], args[0], tuple(args[1].shape[2:]))
                    rt.decisions[id(o)] = r.detach().to("cpu")   # the decision this run took
            # after the decisions of this node (inside the loop above, an earlier version swallowed
            # them, 11-29): a W8A8 quant_linear whose x this group received from the device records
            # its float64 value for the end to end check (Runtime.quant_boundary)
            if (node.op == "quant_linear" and rt.quant_boundary is not None
                    and id(node.outputs[0]) in rt.quant_boundary
                    and id(node.inputs[0]) in {id(v) for v, _, _, _ in self.ext}):
                rt.quant_boundary[id(node.outputs[0])] = res[0].detach().to("cpu")
            del args
            if drop:
                for vid in self.dead_after[i]:
                    local.pop(vid, None)
        return local

    def _record_round16(self, env, rt) -> None:
        """The grid neighbour each 16 bit rounding of this step picked (_round16), into rt.decisions.
        A rounding the step stored is read from the stored value. One fused inside a kernel is never
        stored, so its pick is the one a float32 evaluation of this group takes on the values the
        step read (the reference implementations computing in float32): the kernel computes the same
        operand in float32 from the same inputs, so the two picks can differ only where both operands
        are within float32 noise of the midpoint. Each pick that differs from float64's is then
        judged by the noise verdict (_noise_flip), and a pick the kernel did not take leaves its whole
        16 bit step in the output, which the verdict refuses: never a looser verdict.

        A rounding the plan folds into its readers (no kernel of its own: each reader rounds the
        stored wider operand as it loads it) is a value this group reads: its pick is that stored
        operand rounded to nearest even in the 16 bit dtype, which is what the readers compute."""
        r16 = getattr(rt, "round16", None)
        if not r16:
            return
        for v, kind, slot, const in self.ext:
            if (id(v) in r16 and slot is not None and const is None and rt.decisions.get(id(v)) is None):
                t = env[slot].detach()
                if (not t.dtype.is_floating_point or t.dim() != len(v.type.shape)
                        or any(isinstance(d, int) and d != s for d, s in zip(v.type.shape, t.shape))):
                    continue
                rt.decisions[id(v)] = kverify.to_host_f64(t.to(v.type.dtype))
        mine = [n for n in self.nodes if id(n.outputs[0]) in r16 and rt.decisions.get(id(n.outputs[0])) is None]
        if not mine:
            return
        stored = {id(v): slot for v, kind, slot in self.outs if kind == "f" and slot is not None}
        for n in mine:
            if id(n.outputs[0]) in stored:
                rt.decisions[id(n.outputs[0])] = kverify.to_host_f64(env[stored[id(n.outputs[0])]].detach())
        fused = {id(n.outputs[0]) for n in mine if id(n.outputs[0]) not in stored}
        if not fused:
            return
        last = max(i for i, n in enumerate(self.nodes) if id(n.outputs[0]) in fused)
        local: Dict[int, torch.Tensor] = {}
        for v, kind, slot, const in self.ext:
            t = const if const is not None else env[slot]
            t = t.detach().to("cpu")
            local[id(v)] = t.to(torch.float32) if t.dtype.is_floating_point else t
        prev = iref.set_compute_dtype(torch.float32)
        try:
            dims = rt.dims
            for i, (node, idxs) in enumerate(zip(self.nodes[:last + 1], self.shape_idx)):
                args = iref._call_args(node, [None if x is None else local[id(x)] for x in node.inputs])
                if node.op in iref._RESULT_TYPED and not node.outputs[0].type.dtype.is_floating_point:
                    args = iref._in_result_dtype(node.op, args, node.outputs[0].type.dtype)
                shapes = [tuple(dims[j] for j in idx) for idx in idxs]
                res = iref.IMPLS[node.op](self.attrs[i], args, shapes[0] if len(shapes) == 1 else shapes)
                res = list(res) if isinstance(res, (list, tuple)) else [res]
                for o, r in zip(node.outputs, res):
                    local[id(o)] = r.to(torch.float32) if r.dtype == torch.float64 else r
                    if id(o) in fused:
                        rt.decisions[id(o)] = r.detach().to(torch.float64)        # the CPU reference
        except Exception as e:  # noqa: BLE001 (no float32 evaluation of the group: those picks stay unknown)
            _verifier_fault(f"the float32 16 bit picks of a group of {self.nodes[0].op}", e)
        finally:
            iref.set_compute_dtype(prev)

    def _within_term_magnitude(self, v, env, rt, slot) -> bool:
        """For a value made by a sum like op (``_TERM_MAGNITUDE_OPS``) that failed the plain measure:
        is its error within the tolerance relative to the magnitude of the terms it added? A sum
        whose terms cancel (a bias gradient behind batch norm, zero in exact math) keeps only
        rounding noise, which the plain measure divides by the tiny result (kernel/verify.py)."""
        node = next((n for n in self.nodes if any(o is v for o in n.outputs)), None)
        if node is None or node.op not in _TERM_MAGNITUDE_OPS or node.extra_outputs:
            return False
        full = self.reference(env, rt)
        args = [None if x is None else full[id(x)].abs() for x in node.inputs]
        ref = full[id(v)]
        mag = iref.IMPLS[node.op](node.attrs, args, tuple(int(d) for d in ref.shape))
        return _compare(v.name, env[slot], ref, self.tols.get(id(v), self.tol), mag).ok

    def _conv_state_value(self, v):
        """The causal_conv_state family node and the role of ``v`` in it ("y", "vjp" or "ty": a
        value with its own per element bound), else None."""
        for n in self.nodes:
            if n.op == "causal_conv_state" and n.outputs[0] is v:
                return n, "y"
            if n.op == "causal_conv_state_vjp" and n.outputs[0] is v:
                return n, "vjp"
            if n.op == "causal_conv_state_jvp" and n.outputs[0] is v:
                return n, "ty"
        return None

    def _conv_state_compare(self, found, v, env, slot, local):
        """``v`` against float64 at its derived bound per element over its term magnitude
        (truestar.linattn.conv_state: tolerance / magnitude for y, grad_tolerance / vjp_magnitude /
        jvp_magnitude for the derivative ops), with no floor at a fraction of rms and no fallback.
        The bar takes the dtype of the tensor the step produced and the reduction length of this
        call: a float32 island of a 16 bit program is held to the float32 bar (review 03 M2)."""
        node, role = found
        CS = _mod('..linattn.conv_state')
        vals = [None if q is None else local[id(q)] for q in node.inputs]
        vals = [t.dense() if isinstance(t, RowPatch) else t for t in vals]
        width, act = int(node.attrs["width"]), node.attrs["activation"]
        x, s0, w, b = vals[:4]
        K = int(w.shape[1])
        out = env[slot].detach()
        if role == "y":
            tol, mag = CS.tolerance(out.dtype, K), CS.magnitude(x, s0, w, b, width)
        elif role == "vjp":
            i = int(node.attrs["wrt"])
            tol = CS.grad_tolerance(out.dtype, CS.vjp_length(x, i, K))
            mag = CS.vjp_magnitude(x, s0, w, b, width, act, vals[4], vals[5], i)
        else:
            tol, mag = CS.grad_tolerance(out.dtype, 2 * K + 1), CS.jvp_magnitude(x, s0, w, b, width, act, *vals[4:8])
        ref = local[id(v)]
        ref = ref.dense() if isinstance(ref, RowPatch) else ref
        if ref.device.type != "cpu":
            return kverify.compare(v.name, out.to(ref.device), ref.detach(), tol, floor=0.0, mag=mag.to(ref.device))
        return kverify.compare(v.name, kverify.to_host_f64(out).numpy(), kverify.to_host_f64(ref).numpy(), tol,
                               floor=0.0, mag=kverify.to_host_f64(mag).numpy())

    def _quant_bound(self, v, env, slot, local) -> Optional[Tuple[float, str, float, float]]:
        """For ``v`` the output of a ``quant_linear`` of this group: (largest error over its bound, the
        element, that error, that bound) against the kernel bound of its format (quant/verify.py
        ``bound``, verdict a: the output rounding, the scale roundings and the float32 accumulation of
        exact code products), from the float64 product of the operands this step really read, the
        activations quantized by the format's rule from the device's own input. A separate bias add
        rounds once more (one more unit of the output dtype). None when ``v`` is not such an output.

        The fixed region tolerance of a 16 bit quant_linear is several units of its dtype, which the
        kernel never needs: a bfloat16 W8A8 kernel with its scales 1% off (2.6 units of bfloat16)
        passed it and the end to end check (whose reference takes this step's result at the W8A8
        boundary, Runtime.quant_boundary) with its own first call check off."""
        node = next((n for n in self.nodes if n.op == "quant_linear" and n.outputs and n.outputs[0] is v), None)
        if node is None:
            return None
        QV, QN = _mod('..quant.verify'), _mod('..quant.native')
        out = env[slot].detach()
        if out.dtype not in QV.U_OUT:
            return None
        vals = [None if q is None else local[id(q)] for q in node.inputs]
        x, data, scale, zero, perm, bias = [t.dense() if isinstance(t, RowPatch) else t for t in vals]
        qw = QN.weight_of(node.attrs["spec"], data, scale, zero, perm)
        x64 = x.to(torch.float64).reshape(-1, x.shape[-1])
        if qw.fmt.activations:
            x64 = QN.act_rule(x64, qw.fmt)
        w = qw.dequantize().to(x64.device, torch.float64)
        ref = x64 @ w.T
        tol, _ = QV.bound(qw.fmt, int(x64.shape[1]), ref, x64.abs() @ w.abs().T, out.dtype)
        if bias is not None:
            ref = ref + bias.to(ref.device, torch.float64)
            tol = tol + QV.U_OUT[out.dtype] * ref.abs()
        got = out.to(ref.device, torch.float64).reshape(ref.shape)
        err = (got - ref).abs()
        fin = torch.isfinite(ref) & torch.isfinite(got)     # non finite values are compare's (detail)
        r = torch.where(fin, err / tol, torch.zeros_like(err)).reshape(-1)
        if r.numel() == 0:
            return 0.0, "", 0.0, 0.0
        i = int(r.argmax())
        at = [int(k) for k in torch.unravel_index(torch.tensor(i), ref.shape)]
        return float(r[i]), str(at), float(err.reshape(-1)[i]), float(tol.reshape(-1)[i])

    def _within_derived(self, v, env, rt, slot, opts) -> bool:
        """For a float value over the fixed tolerance: is it within the bound derived for this region
        (truestar.tolerance, docs/TOLERANCE.md)? The region's IR ops run again in float64 from its
        inputs, rounded to the working dtype, and with every op given the error a correct kernel can
        make there, propagated to the value. A formula that cancels (1 - exp(x) for a tiny x, written
        by hand) is far from float64 in every correct float32 execution and passes; a wrong kernel is
        far from all of these runs and does not."""
        if opts.dtype == "float64" or opts.mixed or not _derivable(self.nodes):   # mixed=True: its own declared precision bars
            return False
        from .. import tolerance as TL
        # the region's constants (folded on the host) go where its values live: the derivation runs
        # the IR ops on its inputs' device
        # (an MPS device has no float64: its derivation runs on the CPU)
        mps = env[slot].device.type == "mps"
        dev = torch.device("cpu") if mps else env[slot].device
        ins = tuple(const.to(dev) if isinstance(const, torch.Tensor) else const if const is not None
                    else (env[sl].detach().cpu() if mps else env[sl])
                    for _, _, sl, const in self.ext)
        ext, nodes, shape_idx, dims, attrs = self.ext, self.nodes, self.shape_idx, rt.dims, self.attrs
        got = env[slot].detach().cpu() if mps else env[slot]
        if got.device.type == "cuda" and not gpu_room(DERIVE_RUNS * 8 * self.size(env, rt)[1], got.device,
                                                      rt.tight):
            # the derivation's float64 runs do not fit beside the program: the same runs on the CPU
            ins = tuple(t.detach().cpu() for t in ins)
            got = got.detach().cpu()

        def fn(*xs):
            local = {}
            for (vv, kind, _, _), x in zip(ext, xs):
                local[id(vv)] = x if kind == "f" else _ref_form(x, kind, None).to(x.device)
            # on a device the ops run as the region reference runs them (iref.call_on_device: its
            # factory calls, a convolution gradient's padded buffer, are made there, not on the CPU)
            on = next((t.device for t in xs if isinstance(t, torch.Tensor) and t.device.type != "cpu"), None)
            for node, idxs, na in zip(nodes, shape_idx, attrs):
                args = [None if q is None else local[id(q)] for q in node.inputs]
                shapes = [tuple(dims[i] for i in idx) for idx in idxs]
                shape = shapes[0] if len(shapes) == 1 else shapes
                res = (iref.call_on_device(node.op, na, args, shape, on) if on is not None
                       else iref.IMPLS[node.op](na, args, shape))
                res = list(res) if isinstance(res, (list, tuple)) else [res]
                for o, r in zip(node.outputs, res):
                    local[id(o)] = r
            return local[id(v)]
        try:
            rep = TL.close_report(fn, ins, got, dtype=opts.torch_dtype,
                                  tf32=bool(opts.allow_tf32) and opts.device == "cuda")
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            return False
        except TL.VerifyMemoryError:
            raise                   # [TS1650]: the host cannot hold the derivation, said plainly
        except Exception as e:  # noqa: BLE001 (no derivation: the fixed tolerance stays the verdict)
            self.fault = _verifier_fault(f"the derived bound of region value %{v.name}", e) or self.fault
            return False
        return bool(rep.ok)

    def run(self, plan: "Plan", step: Step, env, rt) -> None:
        """Compare every output of the step with the float64 reference run on the step's inputs.

        The reference runs on a check device when one is available (the CPU after an out of memory). A
        miss over the bar may still be accepted by the term magnitude or derived bound checks, or, with
        mixed=True, as a 16 bit overflow. Records the worst error in ``step.checked_error``.

        Args:
            plan: the plan the step belongs to.
            step: the step whose outputs are checked.
            env: the slot list of the running plan.
            rt: the bound runtime of the call.

        Raises:
            ProgramMismatchError: when an output does not match the reference.
        """
        t0 = time.perf_counter()
        dev = check_device(plan.opts, *self.size(env, rt), env[self.outs[0][2]], tight=rt.tight)
        local = None
        if dev is not None:
            try:
                local = self.reference(env, rt, dev, drop=True)
            except torch.cuda.OutOfMemoryError:     # the GPU is shared: this check goes to the CPU
                local = None
                torch.cuda.empty_cache()
                dev = None
        if local is None:
            local = self.reference(env, rt)
        else:
            rt.stats["gpu_checks"] += 1
        self.device = dev
        rt.stats["checks"] += 1
        if rt.decisions is not None:
            self._record_round16(env, rt)
        worst = None
        for v, kind, slot in self.outs:
            tol = self.tols.get(id(v), self.tol)
            conv_y = self._conv_state_value(v)
            if conv_y is not None:
                # causal_conv_state's y and its derivative ops: their own per element bound over the
                # term magnitudes is the verdict (no rms floor, no other measure accepts it)
                c = self._conv_state_compare(conv_y, v, env, slot, local)
            else:
                c = _compare(v.name, env[slot], local[id(v)], 0.0 if kind != "f" else tol)
            if c.ok and kind == "f":
                # a quantized linear's output is also held to its format's kernel bound, per element
                try:
                    qb = self._quant_bound(v, env, slot, local)
                except Exception as e:  # noqa: BLE001 (no bound: the fixed tolerance stays the verdict)
                    self.fault = _verifier_fault(f"the kernel bound of quant_linear value %{v.name}", e) or self.fault
                    qb = None
                if qb is not None and qb[0] > 1.0:
                    c.error, c.tol = qb[0], 1.0
                    c.detail = (f"element {qb[1]}: error {qb[2]:.3g} is {qb[0]:.3g}x the quantized kernel bound "
                                f"{qb[3]:.3g} of its format (quant/verify.py bound: output and scale roundings, "
                                f"float32 accumulation of exact code products)")
            if c.error == c.error and (worst is None or _ratio(c) > worst["ratio"]):
                worst = {"error": c.error, "tolerance": c.tol, "value": v.name, "ratio": _ratio(c)}
            if not c.ok and isinstance(local[id(v)], RowPatch):
                local[id(v)] = local[id(v)].dense()    # the failure is analysed on the dense value
            # a bar of 0 means bit equal (a copied state, a draw): no looser measure may accept it
            exact = kind != "f" or tol == 0.0 or conv_y is not None
            if not c.ok and not exact and not c.detail and self._within_term_magnitude(v, env, rt, slot):
                continue
            if not c.ok and not exact and not c.detail and self._within_derived(v, env, rt, slot, plan.opts):
                rt.stats["derived_accepts"] = rt.stats.get("derived_accepts", 0) + 1
                continue
            if (not c.ok and not exact and plan.opts.mixed and c.detail.startswith("infinities")
                    and env[slot].dtype in (torch.float16, torch.bfloat16)):
                # mixed=True: a value declared in 16 bits overflows where that dtype overflows (the
                # float16 loss scaler relies on it); compare with the reference sent through the
                # same range, every finite element still under the kernel tolerance
                c = _compare(v.name, env[slot], _overflow_like(local[id(v)], env[slot].dtype), tol)
                if c.ok:
                    continue
            if c.error == c.error and c.error != math.inf:
                rt.stats["max_error"] = max(rt.stats["max_error"], c.error)
            if not c.ok:
                if dev is not None:              # every value again, for naming the op
                    local = self.reference(env, rt, dev)
                raise plan.mismatch(step, self, v, c, local, rt, got=env[slot])
        step.checked_error = worst
        rt.stats["seconds"] += time.perf_counter() - t0


def _ratio(c) -> float:
    """A compared output's error over its bar (0 for an exact match, inf for a zero bar missed)."""
    if c.error == 0:
        return 0.0
    return c.error / c.tol if c.tol > 0 else math.inf


class WinogradCheck(GroupCheck):
    """The region check of the opt in Winograd input gradient (compiler/conv_winograd.py): every element
    within the bound derived from the Winograd order (conv_winograd.error_bound) of the float64 reference,
    nothing looser: the fixed tolerance, the term magnitude and the derived run rescues of GroupCheck are
    not used (each models a direct sum, not the transform)."""

    padding = (1, 1)
    in_slots = ()

    def run(self, plan: "Plan", step: Step, env, rt) -> None:
        """Check a Winograd input gradient against the bound derived from the Winograd order; a step that
        ran the direct kernel is checked by ``GroupCheck.run``.

        Args:
            plan: the plan the step belongs to.
            step: the convolution gradient step.
            env: the slot list of the running plan.
            rt: the bound runtime of the call.

        Raises:
            ProgramMismatchError: when a value is non finite or misshaped, the transform model gap exceeds
                1.0, or an element is over the bound.
        """
        if not getattr(step, "ran_winograd", True):     # the operands were not float32: the direct kernel ran
            return super().run(plan, step, env, rt)
        t0 = time.perf_counter()
        dev = check_device(plan.opts, *self.size(env, rt), env[self.outs[0][2]], tight=rt.tight)
        local = None
        if dev is not None:
            try:
                local = self.reference(env, rt, dev, drop=True)
            except torch.cuda.OutOfMemoryError:     # the GPU is shared: this check goes to the CPU
                local = None
                torch.cuda.empty_cache()
                dev = None
        if local is None:
            local = self.reference(env, rt)
        else:
            rt.stats["gpu_checks"] += 1
        self.device = dev
        rt.stats["checks"] += 1
        g, w = (env[s] for s in self.in_slots)
        for v, kind, slot in self.outs:
            got, ref = env[slot], local[id(v)]
            c = _compare(v.name, got, ref, math.inf)            # non finite values and shapes are named here
            if c.detail:
                raise plan.mismatch(step, self, v, c, local, rt)
            bound, gap = _mod('.conv_winograd').error_bound(g, w, ref, self.padding, ref.device, gap=True)
            err = (got.detach().to(ref.device, torch.float64) - ref).abs()
            if gap > 1.0:
                c.error, c.tol = gap, 1.0
                c.detail = (f"the Winograd transform model is {gap:.3g}x its derived float32 gap from the float64 "
                            f"direct sum (compiler/conv_winograd.py error_bound): not the transform of these operands")
                raise plan.mismatch(step, self, v, c, local, rt)
            ratio = err / bound
            worst = float(ratio.max()) if ratio.numel() else 0.0
            rt.stats["max_error"] = max(rt.stats["max_error"], float(c.error))
            if worst > 1.0:
                i = int(ratio.reshape(-1).argmax())
                at = list(int(x) for x in torch.unravel_index(torch.tensor(i), ratio.shape))
                c.error, c.tol = worst, 1.0
                c.detail = (f"element {at}: error {float(err.reshape(-1)[i]):.3g} is {worst:.3g}x the bound "
                            f"{float(bound.reshape(-1)[i]):.3g} derived from the Winograd order "
                            f"(compiler/conv_winograd.py error_bound)")
                raise plan.mismatch(step, self, v, c, local, rt)
        rt.stats["seconds"] += time.perf_counter() - t0


WEIGHT_COPY_SOURCE = "truestar.train 16 bit weight copies"   # Node.source of a step's copy casts (train/step.py)


def _exact_copy(copy: torch.Tensor, full: torch.Tensor) -> int:
    """Elements of the 16 bit ``copy`` that are not, bit for bit, the float32 ``full`` rounded to
    nearest even (torch's conversion, which no compiled kernel takes part in). A NaN must be a NaN
    at the same place; its payload is not compared."""
    if copy.shape != full.shape or full.dtype != torch.float32:
        return max(copy.numel(), 1)
    want = full.detach().to(copy.device).to(copy.dtype).contiguous()
    got = copy.detach().contiguous()
    same = got.view(torch.int16) == want.view(torch.int16) if got.dim() else \
        got.reshape(1).view(torch.int16) == want.reshape(1).view(torch.int16)
    same = same.reshape(-1) | (torch.isnan(got) & torch.isnan(want)).reshape(-1)
    return int((~same).sum().item())


def _compare(name, out: torch.Tensor, ref: torch.Tensor, tol: float, mag: Optional[torch.Tensor] = None):
    """kernel.verify.compare: on the reference's GPU when the reference is there (compare_torch),
    else in NumPy on the CPU. The same rules either way. ``mag``: each element's sum of term
    magnitudes (``_within_term_magnitude``)."""
    if isinstance(ref, RowPatch):            # a KV pool the reference never widened whole (ir/rowpatch.py)
        return kverify.compare_chunked(name, out, ref, tol)
    if ref.device.type != "cpu":
        m = None if mag is None else mag.to(ref.device)
        return kverify.compare(name, out.detach().to(ref.device), ref.detach(), tol, mag=m)
    if mag is None and out.numel() > 2 * kverify.CHUNK_ELEMENTS:
        return kverify.compare_chunked(name, out, ref, tol)     # a KV pool: not six float64 copies at once
    m = None if mag is None else kverify.to_host_f64(mag).numpy()
    return kverify.compare(name, kverify.to_host_f64(out).numpy(), kverify.to_host_f64(ref).numpy(), tol, mag=m,
                           stored=out.dtype)   # widened first: an infinity rounded from past the dtype's range passes


# The causal_conv_state family: GroupCheck._conv_state_compare judges their first output on the node inputs.
_CONV_STATE_OPS = ("causal_conv_state", "causal_conv_state_vjp", "causal_conv_state_jvp")

# Ops whose result is a sum of products of their operands: the same op on the operands' absolute
# values is the sum of the terms' magnitudes, which bounds the rounding error of any summation order.
_TERM_MAGNITUDE_OPS = ("sum", "mean", "matmul", "linear", "conv2d")


# mixed=True end to end bar: this many times the distance from float64 of an independent evaluation
# rounded to the declared dtypes (CompiledProgram._mixed_bars). Measured margins: docs/TRAINING.md.
MIXED_FACTOR = 4.0
# mixed=True: evaluations that round every 16 bit value to a random neighbour (emulate_precision
# rounding="random", seeds 1..MIXED_SAMPLES), beside the round to nearest and toward zero ones. An
# output near quantized in the declared precision (AdamW's first step is lr * g / (|g| + eps), about lr
# times the sign of g: an element whose g cancels to rounding noise lands on either side) is either
# almost exact or one sign flip off; directed rounding keeps the sign of a sum that cancels, so both
# directed evaluations can land on float64 and give a bar 10x tighter than the same output of the next
# layer. Independent random roundings flip such a sign as a correct evaluation order does.
MIXED_SAMPLES = 4


def _rms_error(out: torch.Tensor, ref: torch.Tensor) -> float:
    """The root mean square over the finite elements of the relative error kernel.verify.compare
    takes the largest of (the same element denominators). Nonfinite disagreements are compare's."""
    o = kverify.to_host_f64(out)     # per device: MPS copies to the CPU first
    r = kverify.to_host_f64(ref)
    if tuple(o.shape) != tuple(r.shape):
        return math.inf
    fin = torch.isfinite(r) & torch.isfinite(o)
    if not bool(fin.any()):
        return 0.0
    a = r[fin].abs()
    big = float(a.max())
    rms = math.sqrt(float((a * a).mean()))
    lo = max(min(kverify.FLOOR_DEFAULT * rms, big), kverify.SCALE_FLOOR)
    e = (o[fin] - r[fin]).abs() / a.clamp_min(lo)
    return math.sqrt(float((e * e).mean()))


def _declared_bounds(values, emu, others, refs, floor: float) -> List[Optional[Dict[str, Any]]]:
    """The mixed precision bars (CompiledProgram._mixed_bars) of ``values`` from their round to
    nearest evaluation ``emu``, the other evaluations ``others`` (toward zero first) and the float64
    references ``refs``: None for an output declared in fewer than 32 bits or not a float."""
    out: List[Optional[Dict[str, Any]]] = []
    for j, (v, e, r) in enumerate(zip(values, emu, refs)):
        dt = v.type.dtype
        if not dt.is_floating_point or torch.finfo(dt).bits < 32:
            out.append(None)
            continue
        r = r.detach().cpu()
        err = _compare(v.name, e, r, 0.0).error
        ulp = _compare(v.name, others[0][j], e, 0.0).error
        sampled = 0.0      # the toward zero and random evaluations, from float64 and from round to nearest
        rms = _rms_error(e, r)
        for q in others:
            for base in (r, e):
                sampled = max(sampled, _compare(v.name, q[j], base, 0.0).error)
                rms = max(rms, _rms_error(q[j], base))
        worst = max(err, ulp, sampled)
        if not math.isfinite(worst):
            worst = 0.1
        if not math.isfinite(rms):
            rms = worst
        # no cap: an output the declared precision itself leaves this far from float64 is ill
        # conditioned in it (a bias gradient behind batch norm cancels to rounding noise); any correct
        # evaluation is that far off, so the bar follows, and the output is listed (ill_conditioned)
        bar = max(floor, MIXED_FACTOR * worst)
        rms_bar = min(bar, max(floor, MIXED_FACTOR * rms))
        out.append({"output": v.name, "emulated_error": err, "ulp_sensitivity": ulp, "sampled_error": sampled,
                    "rms_error": rms, "bar": bar, "rms_bar": rms_bar, "ill_conditioned": bar > 0.1})
    return out


def _overflow_like(ref: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """``ref`` with every element that rounds to infinity in ``dtype`` replaced by that infinity
    (round to nearest: |x| >= max + ulp(max) / 2); the other elements keep their float64 value."""
    fi = torch.finfo(dtype)
    thr = fi.max + fi.max / (2.0 - fi.eps) * fi.eps / 2.0
    inf = torch.full_like(ref, math.inf)
    return torch.where(ref.abs() >= thr, torch.where(ref > 0, inf, -inf), ref)


def _why(c) -> str:
    return c.detail or f"relative error {c.error:.3g} > tolerance {c.tol:.3g}"


# Comparisons whose decision a compiled run records on its verified call (CompiledProgram._branch_flips).
_DECISION_OPS = ("gt", "ge", "lt", "le", "eq", "ne")
# Index decisions recorded the same way: which element of a float row is the largest or smallest.
_INDEX_DECISION_OPS = ("argmax", "argmin")
# Decisions taken inside an op, recorded as the cell each window chose (iref.max_pool2d_taps): which
# input cell of a max pool window gets the window's cotangent. Recorded on every verified float32 call
# (CompiledProgram._window_replay): the noise verdict and the older rules adjudicate them the same way.
_WINDOW_DECISION_OPS = ("max_pool2d_grad",)
# Which entries of a float row are the k largest (or smallest), in order: the index output of topk, the
# router of a mixture of experts. Two scores within rounding of each other at the k boundary send a
# token to another expert, and its output changes by a whole expert output. Recorded on every verified
# float32 call and every mixed=True call (CompiledProgram._route_replay). A sort (torch.sort, argsort,
# msort, kthvalue and median import onto it) is the same decision over every place of the row: two
# values within rounding of each other may come out in either order, so its order is adjudicated like
# a route (a near tie flip is accepted, named and replayed; a far one is refused).
_ROUTE_DECISION_OPS = ("topk", "sort")
# decisions read from input 0 alone
_ONE_INPUT_DECISION_OPS = _INDEX_DECISION_OPS + _WINDOW_DECISION_OPS + _ROUTE_DECISION_OPS
_SIXTEEN = (torch.bfloat16, torch.float16)


def _round16(n) -> bool:
    """A rounding to a 16 bit grid: a plain cast of a wider float value to bfloat16 or float16 (not an
    emulate_precision rounding). Which grid point it picks is a decision: a correct float32 operand
    can round to another point than float64's, and everything after it changes by 16 bit steps. A
    verified call records the pick of the run (GroupCheck._record_round16) and the noise verdict
    adjudicates each element that differs from float64's like any other decision (_noise_flip):
    within float32 noise of the edge of the picked value's interval it is a near tie, named and
    replayed; farther it is refused."""
    if n.op != "cast" or not n.outputs or n.attrs.get("dtype") not in _SIXTEEN:
        return False
    if any(n.attrs.get(k) for k in ("profile", "toward_zero")) or n.attrs.get("random_round") is not None:
        return False
    x = n.inputs[0] if n.inputs else None
    return (x is not None and x.type.dtype.is_floating_point and x.type.dtype not in _SIXTEEN
            and torch.finfo(x.type.dtype).bits > 16)


def _half_step(t: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
    """Half the spacing of 16 bit dtype ``dt`` at each |t| (float64): the most rounding to ``dt``
    moves a value there (SEM-ARGMAX-6). Below the smallest normal the subnormal spacing; 0 for a
    dtype with no 16 bit rounding."""
    prec = {torch.bfloat16: (8, -126), torch.float16: (11, -14)}.get(dt)
    a = t.abs().to(torch.float64)
    if prec is None:
        return torch.zeros_like(a)
    p, emin = prec
    _, e = torch.frexp(a)                        # a = m 2^e, m in [0.5, 1): the binade's exponent is e - 1
    e = torch.where(a > 0, e - 1, torch.full_like(e, emin)).clamp_min(emin)
    return torch.ldexp(torch.full_like(a, 0.5), e - (p - 1))


def _decision_value(n):
    """The value of node ``n`` that holds its decision."""
    return n.outputs[1] if n.op in _ROUTE_DECISION_OPS else n.outputs[0]


# The noise verdict (end_to_end="noise", the default of a float32 training step): every float output is
# held to NOISE_FACTOR times the distance from float64 of an independent correct float32 evaluation of
# the same step (the reference interpreter computing in float32, torch's own kernels), both taking this
# run's decisions at near ties. Measured margins behind each constant: docs/history/TRAINING_LOG.md, Verified by
# default. NOISE_FLOOR: the least bar, 32 float32 roundings (an exact output, a step counter). Outputs
# with fewer than NOISE_SMALL elements that are not judged from other outputs (the loss, the gradient
# norm) keep the fixed bar as a floor: one evaluation is one draw of their noise, too few to measure.
NOISE_FACTOR = 8.0
NOISE_FLOOR = 32 * 2.0 ** -24
NOISE_SMALL = 256
NOISE_CAP = 0.1
# Ops whose kernels compute below the working precision by design (kvq_attention reads a quantized KV
# cache with its own error bound, region checked by its own tolerance): the derived tolerance models
# float32 kernels only, so a program or region holding one keeps the fixed bar as its verdict.
_UNMODELED_OPS = frozenset({"kvq_attention", "quant_linear"})


def _derivable(nodes) -> bool:
    return not any(n.op in _UNMODELED_OPS for n in nodes)


def _round_every_float(prog: Program, wdt: torch.dtype) -> Program:
    """A copy of ``prog`` whose every float result is rounded to the 16 bit working dtype ``wdt`` and
    kept in its declared dtype (a cast to ``wdt``, then back): the reference interpreter computing as a
    16 bit compiled program does, which stores every value in the working dtype whatever it declares
    (a float32 router score included). The noise of the routes of a 16 bit program is measured on it."""
    from ..train.amp import _EXACT_OPS
    names = {v.name for v in prog.inputs + prog.params} | {o.name for n in prog.nodes for o in n.outputs}
    nodes: List[Node] = []
    k = 0
    for n in prog.nodes:
        dt = n.outputs[0].type.dtype if n.outputs else None
        if (len(n.outputs) != 1 or dt is None or not dt.is_floating_point or n.op in _EXACT_OPS
                or getattr(n, "extra_outputs", None)):
            nodes.append(n)
            continue
        base = n.outputs[0].name
        fresh = []
        for tag in ("__raw16", "__w16"):
            nm = base + tag
            while nm in names:
                k += 1
                nm = f"{base}{tag}{k}"
            names.add(nm)
            fresh.append(nm)
        raw = Value(fresh[0], n.outputs[0].type, "op")
        low = Value(fresh[1], TensorType(wdt, n.outputs[0].type.shape), "op")
        nodes.append(Node(n.op, n.inputs, dict(n.attrs), raw, n.source))
        nodes.append(Node("cast", (raw,), {"dtype": wdt}, low, n.source))
        nodes.append(Node("cast", (low,), {"dtype": dt}, n.outputs[0], n.source))
    out = Program(prog.name, list(prog.inputs), list(prog.params), dict(prog.param_data), nodes,
                  list(prog.outputs), dict(prog.symbols))
    out.verify()
    return out


def _describe_flips(flips: Sequence[Dict[str, Any]], most: int = 3) -> str:
    parts = []
    for f in flips[:most]:
        src = f" ({f['source']})" if f.get("source") else ""
        if f["rhs"].endswith(" grid"):         # a 16 bit rounding (_round16): the two neighbours picked
            parts.append(f"%{f['value']} = cast(%{f['lhs']}) to the {f['rhs']} on {f['count']} element(s), first at "
                         f"{f['at']} where this run picked {f['lhs_value']:.6g} and float64 {f['rhs_value']:.6g}, "
                         f"its operand {f['max_margin']:.2g} of the operands' rms from the edge of the picked value's interval{src}")
            continue
        parts.append(f"%{f['value']} = {f['op']}(%{f['lhs']}, %{f['rhs']}) on {f['count']} element(s), first at "
                     f"{f['at']} where float64 has {f['lhs_value']:.3g} against {f['rhs_value']:.3g}, "
                     f"{f['margin']:.2g} of the operands' rms apart{src}")
    if len(flips) > most:
        parts.append(f"and {len(flips) - most} more")
    return "; ".join(parts)


# ----------------------------------------------------------------------------- plans


_SOLE_OWNER: list = []
_OWNER_CTL: list = []      # memory._CONTROL (the list itself, so its tensor gains no second holder)


def _sole_owner():
    """memory.sole_owner, looked up once (two calls per in place step otherwise), and the list holding
    its control tensor."""
    if not _SOLE_OWNER:
        _OWNER_CTL.append(_mod('.memory')._CONTROL)
        _SOLE_OWNER.append(_mod('.memory').sole_owner)
    return _SOLE_OWNER[0]


_SIDE_STREAMS: Dict[Any, Any] = {}


def _side_stream(device):
    """The side stream of a device (Plan._run_side), made once."""
    st = _SIDE_STREAMS.get(device)
    if st is None:
        st = _SIDE_STREAMS[device] = torch.cuda.Stream(device=device)
    return st


def _inplace_input(step, ip: int, ipd: int, own: bool, update, env, dfirst: bool = False) -> int:
    """The input of step to write its result over, or -1. ip: an intermediate the planner
    proved dead (written over when the runtime holds its only reference); ipd: a program input,
    only when the caller donated the inputs (same guard) or declared this one updated in place
    (update=: the caller asked for the write, so a reference it keeps does not stop it).
    dfirst: the step writes a program output and the planner put the donated input first, so the
    output keeps the donated buffer's address from call to call (a CUDA graph replay of a training
    step needs its carried state to stay put); it falls back to ip when that input is shared.

    A kernel step with several outputs (MultiKernelStep) has one (ip, ipd, dfirst, donated root) per
    output in ``ip``; the result is then a tuple, one input position or -1 per output, or -1 when no
    output is written in place. Each output is decided by the rules above; two outputs never take
    the same storage."""
    sole_owner = _SOLE_OWNER[0] if _SOLE_OWNER else _sole_owner()
    ctl = _OWNER_CTL[0]          # memory._CONTROL: its tensor is passed as ctl[0] beside each judged tensor
    if ip.__class__ is tuple:
        js, n, seen = [], 0, None
        for a, b, d, root in ip:
            j = _inplace_one(step, a, b, own, update, env, d, root, step.outs[len(js)]) if (a >= 0 or b >= 0) else -1
            if j >= 0:
                p = env[step.in_slots[j]].untyped_storage().data_ptr()
                if n and p in seen:
                    j = -1
                else:
                    seen = {p} if seen is None else seen | {p}
                    n += 1
            js.append(j)
        return tuple(js) if n else -1
    if dfirst and own and ipd >= 0 and sole_owner(env[step.in_slots[ipd]], ctl[0]):
        return ipd
    if ip >= 0:
        return ip if sole_owner(env[step.in_slots[ip]], ctl[0]) else -1
    if ipd < 0:
        return -1
    s = step.in_slots[ipd]
    # the input itself, or a value whose buffer already is that input's (an earlier in place write of
    # an update= input: the planner proved it dead after this step, the caller asked for the write)
    if s in update or getattr(step, "donated_root", None) in update:
        tgt = update.get(s)
        if tgt is None:
            tgt = update[step.donated_root]
        if not _update_write_ok(step, step.out, tgt):
            return -1
        t = env[s]
        return ipd if t.is_contiguous() and t.storage_offset() == 0 else -1
    return ipd if own and sole_owner(env[s], ctl[0]) else -1


def update_targets(plan, upd) -> Dict[int, frozenset]:
    """``update={i: j}`` as the runtime reads it: the env slot of input ``i`` -> the program output
    slots that must never be written into input ``i``'s buffer. Output ``j`` is copied into input
    ``i`` at the end of the call when its step did not write it there; any other program output
    stored in that buffer would be overwritten by that copy (2026-12-07: ``(x * 2, y + 1)`` with
    update={0: 1} returned y + 1 as both outputs)."""
    outs = list(plan.out_slots)
    res: Dict[int, frozenset] = {}
    for i, j in upd.items():
        keep = outs[j]
        res[plan.in_slots[i]] = frozenset(o for o in outs if o != keep)
    return res


def _update_write_ok(step, out, forbidden) -> bool:
    """May ``step`` write its output slot ``out`` over an ``update=`` target? Not when the
    planner allows that write for a donated call only (memory.Schedule.donate_only: a product's
    epilogue over its residual), and not when ``out`` is a program output other than the one the
    target is updated to hold."""
    return getattr(step, "update_write", True) and out not in forbidden


def _inplace_one(step, ip: int, ipd: int, own: bool, update, env, dfirst: bool, root, out=None) -> int:
    """``_inplace_input``'s rules for one output of a step with several (``root``: that output's
    donated root, where the one output step reads ``step.donated_root``)."""
    sole_owner = _SOLE_OWNER[0] if _SOLE_OWNER else _sole_owner()
    ctl = _OWNER_CTL[0]          # memory._CONTROL: its tensor is passed as ctl[0] beside each judged tensor
    if dfirst and own and ipd >= 0 and sole_owner(env[step.in_slots[ipd]], ctl[0]):
        return ipd
    if ip >= 0:
        return ip if sole_owner(env[step.in_slots[ip]], ctl[0]) else -1
    if ipd < 0:
        return -1
    s = step.in_slots[ipd]
    if s in update or root in update:
        tgt = update.get(s)
        if tgt is None:
            tgt = update[root]
        if not _update_write_ok(step, out, tgt):
            return -1
        t = env[s]
        return ipd if t.is_contiguous() and t.storage_offset() == 0 else -1
    return ipd if own and sole_owner(env[s], ctl[0]) else -1


def _keep_inputs(step, env, j):
    """Copies of the inputs a check run is about to write over (``j`` from ``_inplace_input``), as
    [(slot, copy)]: the region check after the launch reads the inputs as they were. The copies stay
    on the GPU only when they fit beside the program by the strict rule of the checks (gpu_room);
    else they are kept on the host, the same values (2026-11-30: a training step's in place update
    inputs, cloned on the GPU, ran a first call capped near eager's peak out of memory)."""
    xs = [x for x in (j if j.__class__ is tuple else (j,)) if x >= 0]
    ts = [env[step.in_slots[x]] for x in xs]
    nbytes = sum(int(t.numel()) * t.element_size() for t in ts)
    host = bool(ts) and ts[0].device.type == "cuda" and not gpu_room(nbytes, ts[0].device, True)
    return [(step.in_slots[x], t.detach().to("cpu", copy=True) if host else t.clone()) for x, t in zip(xs, ts)]


def _cpu_tape():
    from . import cpu_tape
    return cpu_tape


def _project_mod():
    from . import project
    return project


def host_reads(plan, opts, path: str = "") -> List[str]:
    """Every step of ``plan`` (and of its cond branches and loop bodies) that reads a device value on the
    host on every run, as "step name: why". A CUDA graph cannot record such a step (graphs.py refuses
    the program before recording, TS800); an empty list says nothing in the plan is known to.
    Steps that read the host only in some runs or on some inputs (a random op whose key is on the host,
    a CPU reference step) are not listed: the recording catches them (graphs.py ends the capture and
    gives back the stream) and the call keeps the ordinary call's result."""
    out: List[str] = []
    for st in plan.steps:
        why = st.host_read_reason(opts)
        where = f"{path}{st.name}"
        if why:
            out.append(f"{where}: {why}")
        for sub in getattr(st, "sub_plans", lambda: [])():
            out += host_reads(sub, opts, where + "/")
    return out


def _host_read_refusal(name: str, reads: List[str]) -> str:
    """The TS800 text for a program whose steps read the host (host_reads)."""
    more = f" (and {len(reads) - 1} more)" if len(reads) > 1 else ""
    return (f"[TS800] graphed(): a step of {name!r} syncs with the host and cannot be recorded in a CUDA graph: "
            f"{reads[0]}{more}; it runs as ordinary calls")


class Plan:
    """A compiled program or region: steps over a slot array."""

    has_trig = False     # a step of this plan has a torch side check trigger (compiler/checks.py)
    # (output f, (outputs i, ...)): output f is False when outputs i, ... are finite scalars; a CPU
    # tape then runs the kernels only f reads when they are not (compiler/cpu_tape.py _flag_cone)
    finite_flag = None

    def __init__(self, prog: Program, path: str, opts: Options, table: DimTable):
        self.prog = prog
        self.path = path
        self.opts = opts
        self.table = table
        self.steps: List[Step] = []
        self.template: List[Any] = []
        self.in_slots: List[int] = []
        self.out_slots: List[int] = []
        self.alias_out: List[bool] = []
        self.islands: List[tuple] = []    # (name, dtype, shape) kept in float32 in a 16 bit program
        self.checked = False
        self.lowering: Optional[Lowering] = None
        self.schedule = None
        self._ops: List[Tuple[Step, Tuple[int, ...], int, int, bool]] = []
        self.prefetched = 0               # kernels whose binaries the dry run compiled ahead

    def set_schedule(self, sched) -> None:
        """Install the memory schedule (compiler.memory.schedule): what to drop after each step and
        which kernels write over a dead input."""
        self.schedule = sched
        # (step, frees, in place input, in place donated input, the donated one goes first); a step
        # with several outputs carries one (ip, ipd, donated first, donated root) per output instead
        multi = getattr(sched, "inplace_multi", {})
        self._ops = [(st, sched.frees[i] if sched.reuse else (), multi.get(i) or sched.inplace.get(i, -1),
                      sched.inplace_donated.get(i, -1), i in sched.donated_first) for i, st in enumerate(self.steps)]
        roots = getattr(sched, "donated_root", {})
        donate_only = getattr(sched, "donate_only", ())
        into = getattr(sched, "into", {})
        for i, st in enumerate(self.steps):
            st.donated_root = roots.get(i)
            st.update_write = i not in donate_only
            if getattr(st, "copy_slots", None):
                st.into = dict(into.get(i, {}))
        self._arm_tails(sched)

    def _arm_tails(self, sched) -> None:
        """Pair each ConvTailStep with the weight gradient step right before it (ConvGradStep.tail)
        when nothing else could see the gradient between the two: the gradient is not recomputed,
        and the update does not write over the gradient's buffer."""
        recomputed = {id(st.producer) for st in self.steps if isinstance(st, RecomputeStep)}
        for st in self.steps:
            if isinstance(st, ConvGradStep):
                st.tail = None
                st.pending = None
        for i, st in enumerate(self.steps):
            if not isinstance(st, ConvTailStep) or i == 0:
                continue
            gi = st.pattern[4][1]
            k = i - 1
            # kernels between the two that do not read the gradient (the scalar step flag the update
            # reads): they run before the update as before; the operands the gradient step leaves
            # pending stay referenced, so none of them is written over in place meanwhile
            while k > 0 and k >= i - 3 and type(self.steps[k]) in (KernelStep, MultiKernelStep) \
                    and st.in_slots[gi] not in self.steps[k].in_slots:
                k -= 1
            cs = self.steps[k]
            if not isinstance(cs, ConvGradStep) or cs.node.op != "conv2d_weight_grad" or cs.out != st.in_slots[gi] \
                    or cs.winograd or id(cs) in recomputed:
                continue
            ip = self._ops[i][2]
            if ip.__class__ is tuple and any(a == gi or b == gi for a, b, *_ in ip) or ip == gi:
                continue
            if self._ops[i][3] == gi:
                continue
            cs.tail, st.conv = st, cs

    def run(self, args: List[torch.Tensor], rt: Runtime, own: bool = False) -> List[torch.Tensor]:
        """Run the steps. ``own``: the caller handed the input tensors over (donation); ``args`` is
        emptied so the steps hold the only references the runtime has. ``rt.on_output`` belongs to
        this (the outermost) plan: the plans of loops and branches run without it."""
        hook, rt.on_output = rt.on_output, None
        try:
            outs = self._run(args, rt, own, hook)
        finally:
            rt.on_output = hook
        return outs

    def _run(self, args: List[torch.Tensor], rt: Runtime, own: bool, hook) -> List[torch.Tensor]:
        env = self.template.copy()
        for s, a in zip(self.in_slots, args):
            env[s] = a
        # the loop variable held the last input: one reference more than the slot's, so a donated
        # call never wrote over that input in place (memory.sole_owner), and a captured training
        # step copied that carried value back on every replay (a Llama head's second moment, 8 MB)
        a = None
        if own:
            args.clear()
        check = rt.mode == "all" or (rt.mode == "first" and not self.checked)
        rt.tails = False
        if check and not self.checked and not self.prefetched and K.prefetch_enabled() \
                and (self.opts.torch_device.type == "cuda" or self._cpu_prefetch()):
            self.prefetch(env, rt)
        sched = self.schedule
        cur = None
        if rt.timer is not None or (rt.chk is not None and (self.has_trig or rt.chk.locating)):
            outs = self._run_instrumented(env, rt, check, own)
            self._outputs_at_end(outs, hook)
            return outs
        if rt.project and not check:
            # the opt in projection mode's later call checks (compiler/project.py)
            outs = _project_mod().run_later(self, env, rt, own)
            self._outputs_at_end(outs, hook)
            return outs
        if not check and sched.recompute_slots and recompute_hash_enabled():
            outs = self._run_hashed(env, rt, own)
            self._outputs_at_end(outs, hook)
            return outs
        if hook is not None and not check:
            return self._run_hooked(env, rt, own, hook)
        tape_make = False
        if not check and not own and not rt.update and rt.chk is None and self._tapes is not False and \
                self.opts.torch_device.type == "cpu" and not (rt.kenv is not None and rt.kenv[2]):
            tp = self._tape_for(args)
            if tp.__class__ is not int:
                # a tape's kept buffers serve one call at a time: a call that finds the tape busy
                # (another thread replaying it) takes the ordinary loop, which has no shared state
                if tp.lock.acquire(False):
                    try:
                        return _cpu_tape().run(tp, self, env, rt)
                    finally:
                        tp.lock.release()
                tp = 0
            tape_make = tp == 1
        try:
            if check:
                stash: Dict[int, torch.Tensor] = {}
                for i, (cur, frees, ip, ipd, dfirst) in enumerate(self._ops):
                    _stash_before(sched.stash.get(i, ()), env, stash)   # a recompute check compares against these
                    j = _inplace_input(cur, ip, ipd, own, rt.update, env, dfirst)
                    done = False
                    if j.__class__ is tuple or j >= 0:
                        before = _keep_inputs(cur, env, j) if cur.check is not None else None
                        cur.run_into(env, rt, j)
                        if before is not None:              # the region check reads the input as it was
                            for s, t in before:
                                env[s] = t
                    elif rt.project and cur.check is not None:
                        # opt in: a large contraction is judged by the projection prefilter, which
                        # accepts or defers to these same checks (compiler/project.py)
                        done = _project_mod().first_call(self, cur, env, rt)
                        if not done:
                            cur.run(env, rt)
                    else:
                        cur.run(env, rt)
                    _stash_after(sched.stash.get(i, ()), env, stash)
                    if cur.check is not None and not done:
                        cur.check.run(self, cur, env, rt)
                    recompute = sched.recompute_slots.get(i)
                    if recompute:
                        self.recompute_check(cur, recompute, env, stash, rt)
                    for s in frees:
                        env[s] = None
                self.checked = True
            elif rt.after_step is None and self._side_ops() is not None:
                rt.tails = True
                self._run_side(env, rt, own)
                rt.tails = False
            else:
                after = rt.after_step
                rt.tails = after is None
                warm = self._warm
                if warm is None:
                    warm = self._warm = _mod(".weight_warm").warm_plan(self) or False
                side = None
                for k, (cur, frees, ip, ipd, dfirst) in enumerate(self._ops):
                    # no in place candidate (ip and ipd both -1): _inplace_input would return -1
                    if ip.__class__ is int and ip < 0 and ipd < 0:
                        cur.run(env, rt)
                    else:
                        j = _inplace_input(cur, ip, ipd, own, rt.update, env, dfirst)
                        if j.__class__ is tuple or j >= 0:
                            cur.run_into(env, rt, j)
                        else:
                            cur.run(env, rt)
                    for s in frees:
                        env[s] = None
                    if warm and k in warm:
                        # the next large product's weights read into L2 on a second stream
                        # (compiler/weight_warm.py): reads only, the same launches, the same bits
                        side = _mod(".weight_warm").launch(warm[k])
                    if after is not None:
                        after(cur)
                if side is not None:
                    _mod(".weight_warm").join(side)
                rt.tails = False
        except KernelMismatchError as e:
            raise self.kernel_mismatch(cur, e, env, rt) from e
        outs = [env[s] for s in self.out_slots]
        if tape_make:
            self._tape_make(args, rt, outs)
        self._outputs_at_end(outs, hook)
        return outs

    _warm: Any = None           # the weight read ahead plan (compiler/weight_warm.warm_plan); False: none
    _side: Any = None           # the side stream schedule (_side_ops); False: none

    def _side_ops(self):
        """The weight gradient side stream schedule of this plan, or None (WGRAD_STREAM False,
        not CUDA, or no weight gradient to move). A convolution's weight gradient and the optimizer
        update that reads it (ConvTailStep, or the MultiKernelStep update of AdamW) feed nothing
        else in the backward pass, so they run on a second stream, overlapping the input gradient
        chain that follows them (batch norm backward kernels of 64 to 512 rows leave most of the
        GPU idle). Every kernel is the same launch on the same operands: the bits do not change,
        only when each launch runs.

        Order rules: a side step starts after every main step before it in the plain order (an
        event recorded right before it), so it sees what it saw in the serial loop; the main stream
        waits for the side stream before the first main step that reads a value a side step wrote,
        and at the end. Every tensor a side step reads is recorded on the side stream, so the
        caching allocator reuses no freed buffer before the side launch that reads it is done; a
        main step after a side step never writes over a buffer that side step reads (its in place
        write is dropped here), and a side step writes in place only over a buffer no main step
        between it and the join reads. A weight copy written over the old copy's buffer
        (memory.Schedule.into) counts as an in place write for both rules: the main stream joins
        before a main step whose copy takes a buffer a side step read."""
        side = self._side
        if side is not None:
            return side or None
        self._side = False
        if not WGRAD_STREAM or self.opts.torch_device.type != "cuda" \
                or not self._ops:
            return None
        if any(getattr(st, "armed", None) for st in self.steps):
            return None         # compiled in checks write one flag buffer from every kernel
        from .memory import step_io
        n = len(self.steps)
        io = [step_io(st, with_check=False) for st in self.steps]
        flag = [False] * n
        wg_out = set()
        for i, st in enumerate(self.steps):
            if type(st) is ConvGradStep and st.node.op == "conv2d_weight_grad" and not st.winograd:
                flag[i] = True
                wg_out.add(st.out)
            elif type(st) in (MultiKernelStep, ConvTailStep) and any(r in wg_out for r in io[i][0]):
                flag[i] = True
        if not any(flag):
            return None
        side_w = set()
        for i in range(n):
            if flag[i]:
                side_w.update(io[i][1])
        # a main step that writes a weight copy over an old copy's buffer (Schedule.into) must not
        # overwrite a buffer an earlier side step reads: the main stream waits for the side stream
        # there, as before a reader of a side step's result
        side_seen: set = set()
        join = n
        for i in range(n):
            if flag[i]:
                side_seen.update(io[i][0])
                continue
            into_w = set((getattr(self.steps[i], "into", None) or {}).values())
            if any(r in side_w for r in io[i][0]) or (into_w and into_w & side_seen):
                join = i
                break
        # side steps after the join run on the main stream; a side step whose own in place target is
        # read by a main step before the join stays on the main stream too
        for i in range(join, n):
            flag[i] = False
        ops = list(self._ops)

        def targets(i, op):
            cur, frees, ip, ipd, dfirst = op
            js = []
            if ip.__class__ is tuple:
                for a_, b_, *_ in ip:
                    js += [j for j in (a_, b_) if j >= 0]
            else:
                js += [j for j in (ip, ipd) if j >= 0]
            # and the old copy buffer a new weight copy is written over (Schedule.into)
            return {cur.in_slots[j] for j in js} | set((getattr(cur, "into", None) or {}).values())

        for i in range(join):
            if flag[i] and any(any(t in io[k][0] for t in targets(i, ops[i])) for k in range(i + 1, join) if not flag[k]):
                flag[i] = False
        side_r = set()
        for i in range(join):
            if flag[i]:
                side_r.update(io[i][0])
            elif side_r and targets(i, ops[i]) & side_r:
                cur, frees, ip, ipd, dfirst = ops[i]
                ops[i] = (cur, frees, tuple((-1, -1, False, None) for _ in ip) if ip.__class__ is tuple else -1,
                          -1, False)
        if not any(flag):
            return None
        reads = [tuple(io[i][0]) if flag[i] else () for i in range(n)]
        self._side = (ops, flag, join, reads)
        return self._side

    def _run_side(self, env, rt, own) -> None:
        """The plain step loop with the weight gradients on a side stream (_side_ops)."""
        ops, flag, join, reads = self._side
        main = torch.cuda.current_stream()
        side = _side_stream(main.device)
        forked = False          # the side stream waits for main up to here already
        pending = False         # side work the main stream has not waited for
        upd = rt.update
        for i, (cur, frees, ip, ipd, dfirst) in enumerate(ops):
            if i == join and pending:
                main.wait_stream(side)
                pending = False
            if flag[i]:
                if not forked:
                    side.wait_stream(main)
                    forked = True
                with torch.cuda.stream(side):
                    if ip.__class__ is int and ip < 0 and ipd < 0:
                        cur.run(env, rt)
                    else:
                        j = _inplace_input(cur, ip, ipd, own, upd, env, dfirst)
                        if j.__class__ is tuple or j >= 0:
                            cur.run_into(env, rt, j)
                        else:
                            cur.run(env, rt)
                for s_ in reads[i]:
                    t = env[s_]
                    if t is not None and t.__class__ is torch.Tensor and t.is_cuda:
                        t.record_stream(side)
                pending = True
            else:
                forked = False
                if ip.__class__ is int and ip < 0 and ipd < 0:
                    cur.run(env, rt)
                else:
                    j = _inplace_input(cur, ip, ipd, own, upd, env, dfirst)
                    if j.__class__ is tuple or j >= 0:
                        cur.run_into(env, rt, j)
                    else:
                        cur.run(env, rt)
            for s_ in frees:
                env[s_] = None
        if pending:
            main.wait_stream(side)

    _tapes: Any = None          # CPU tapes per input signature (compiler/cpu_tape.py); False: none

    def _tape_for(self, args):
        """The CPU tape of this call's input signature, or an int: 0 run the ordinary loop, 1 run
        it and then make the tape (the second unchecked call of the signature)."""
        tapes = self._tapes
        if tapes is None:
            CT = _cpu_tape()
            why = CT.plan_reason(self) if CT.enabled() else "cpu_tape.ENABLED is False"
            self.tape_refusals = {}
            if why is not None:
                self.tape_refusals[()] = why
                self._tapes = False
                return 0
            tapes = self._tapes = {}
        try:
            key = tuple([(t.shape, t.stride(), t.dtype) for t in args])
        except AttributeError:
            return 0
        tp = tapes.get(key)
        if tp is None:
            if len(tapes) >= 2 * _cpu_tape().TAPES_MAX:
                return 0
            tapes[key] = 1
            return 0
        if tp.__class__ is int:
            return tp
        return tp

    def _tape_make(self, args, rt, outs) -> None:
        """Make the tape of this signature after its ordinary loop gave ``outs``: run the steps
        once more while recording them and keep the tape only if every output is bitwise equal."""
        CT = _cpu_tape()
        key = tuple([(t.shape, t.stride(), t.dtype) for t in args])
        self._tapes[key] = 0
        env = self.template.copy()
        for s, a in zip(self.in_slots, args):
            env[s] = a
        try:
            tape = CT.build(self, env, rt)
            got = CT.own_outputs(tape, [env[s] for s in self.out_slots])
        except Exception as e:     # noqa: BLE001 (the ordinary call's outputs stand)
            self.tape_refusals[key] = f"recording failed: {type(e).__name__}: {str(e)[:160]}"
            return
        if not CT.same_bits(outs, got):
            self.tape_refusals[key] = "the recorded call was not bitwise the ordinary call"
            return
        self._tapes[key] = tape

    @staticmethod
    def _outputs_at_end(outs, hook) -> None:
        if hook is not None:
            for j, t in enumerate(outs):
                hook(j, t)

    def _run_hooked(self, env, rt, own: bool, hook) -> List[torch.Tensor]:
        """The unchecked step loop, calling ``rt.on_output(j, value)`` right after the step that
        produces output j. Every value has its own slot, written once by the step that makes it, and an
        output is never dropped or written over (it is live until the end), so the first step after
        which an output slot holds a value is the one that finished it. The first hooked call finds
        those steps by watching the output slots; later calls use the list it made."""
        ready = getattr(self, "_ready_at", None)
        idx: Dict[int, List[int]] = {}
        for j, s in enumerate(self.out_slots):
            idx.setdefault(s, []).append(j)
        cur = None
        try:
            if ready is None:
                at: List[List[int]] = [[] for _ in self._ops]
                first = [j for s, js in idx.items() if env[s] is not None for j in js]
                left = [s for s in idx if env[s] is None]
                for j in first:
                    hook(j, env[self.out_slots[j]])
                for i, (cur, frees, ip, ipd, dfirst) in enumerate(self._ops):
                    j = _inplace_input(cur, ip, ipd, own, rt.update, env, dfirst)
                    if j >= 0:
                        cur.run_into(env, rt, j)
                    else:
                        cur.run(env, rt)
                    for s in frees:
                        env[s] = None
                    if left:
                        done = [s for s in left if env[s] is not None]
                        if done:
                            left = [s for s in left if env[s] is None]
                            for s in done:
                                for jj in idx[s]:
                                    at[i].append(jj)
                                    hook(jj, env[s])
                self._ready_first, self._ready_at = first, at
                for s in left:       # never written (cannot happen in a verified program): at the end
                    for jj in idx[s]:
                        hook(jj, env[s])
            else:
                for j in self._ready_first:
                    hook(j, env[self.out_slots[j]])
                outs_slots = self.out_slots
                for (cur, frees, ip, ipd, dfirst), done in zip(self._ops, ready):
                    j = _inplace_input(cur, ip, ipd, own, rt.update, env, dfirst)
                    if j >= 0:
                        cur.run_into(env, rt, j)
                    else:
                        cur.run(env, rt)
                    for s in frees:
                        env[s] = None
                    for jj in done:
                        hook(jj, env[outs_slots[jj]])
        except KernelMismatchError as e:
            raise self.kernel_mismatch(cur, e, env, rt) from e
        return [env[s] for s in self.out_slots]

    # steps a dry run executes as they are: torch ops on shapes, no launch, no random draw, no host
    # binding, no control flow (the values they see are zeros)
    _DRY = ("AdapterStep", "ImplStep", "CreateStep", "DimScalarStep")

    def _cpu_prefetch(self) -> bool:
        """A CPU program whose first call can hand its numba compiles to worker processes
        (kernel/cpu_procs.py): the dry run below starts them, as it starts the Triton compiles of
        a GPU program."""
        if self.opts.torch_device.type != "cpu":
            return False
        from ..kernel import cpu_procs
        return cpu_procs.enabled()

    def prefetch(self, env, rt) -> int:
        """Dry run before the first call: walk the steps in order, kernels hand back zero outputs of
        their shapes (CompiledKernel.prefetch) after starting the Triton compiles their first launch
        will need, so every kernel's binaries compile in one thread pool while the real call runs
        (it waits for each kernel's own compiles before its launch). Stops at the first step it
        cannot run without values (control flow, host or index ops, library calls, random draws,
        offloads). Nothing it computes reaches the call: ``env`` is copied."""
        env = list(env)
        n = 0
        self.prefetched = -1          # once per plan, also when the walk stops early or fails
        try:
            for cur, frees, *_ in self._ops:
                if isinstance(cur, KernelStep):
                    args = [env[s] for s in cur.in_slots]
                    for i in cur.scalar_ins:
                        args[i] = args[i].reshape(1)
                    out = cur.ck.prefetch(args)
                    if cur.outs is not None:        # several outputs: zeros by output name
                        if not isinstance(out, dict):
                            break
                        for s, name in zip(cur.outs, cur.out_names):
                            env[s] = out[name]
                        n += 1
                        for s in frees:
                            env[s] = None
                        continue
                    if out is None or not isinstance(out, torch.Tensor):
                        break
                    if cur.scalar:
                        out = out.reshape(())
                    env[cur.out] = out
                    if cur.true_slot is not None:
                        env[cur.true_slot] = out != 0
                    n += 1
                elif type(cur).__name__ in self._DRY:
                    cur.run(env, rt)
                elif type(cur).__name__ == "MaskScanStep":
                    cur.dry(env)
                elif not self._dry_index_copy(cur, env) or not self._dry_zeros(cur, env):
                    break
                for s in frees:
                    env[s] = None
        except Exception:  # noqa: BLE001 (a dry run never fails the call; the call raises its own)
            pass
        if self.opts.torch_device.type == "cpu":
            # the steps after the one that ended the walk: their numba compiles start too, on the
            # signature a call most likely passes (CompiledKernel.prefetch_guess)
            for cur, *_ in self._ops:
                guess = getattr(getattr(cur, "ck", None), "prefetch_guess", None)
                if isinstance(cur, KernelStep) and guess is not None:
                    try:
                        n += bool(guess())
                    except Exception:  # noqa: BLE001
                        pass
        self.prefetched = n or -1
        return n

    @staticmethod
    def _dry_index_copy(cur, env) -> bool:
        """A native index_copy step (gather_native.index_copy_rows): start its kernels' compile and
        launcher build now (gather_native.prefetch_index_copy), then step over it. Always True."""
        if type(cur).__name__ == "IndexStep" and getattr(cur.node, "op", None) == "index_copy":
            try:
                x, i, src = [env[s] for s in cur.in_slots]
                if isinstance(x, torch.Tensor):
                    d = cur.attrs["dim"] % x.dim()
                    ICS = _mod('.index_copy_strided')
                    if FLAG_ARENA and ICS.plan(x, d, i, src) is not None:
                        ICS.prefetch(x, d, i, src)       # the launch IndexStep.run_into makes
                    elif not _mod('.gather_native').prefetch_index_copy(x, d, i, src):
                        ICS.prefetch(x, d, i, src)
            except Exception:  # noqa: BLE001 (the step compiles its own kernels)
                pass
        return True

    # steps the dry run steps over: their outputs become zeros of the IR type. Control flow, memory
    # moves (offload, reload, fence, wait) and recompute still end the walk
    _DRY_ZEROS = ("HostStep", "FallbackStep", "LibraryStep", "ConvGradStep", "IndexStep", "IntStep",
                  "RandomStep")

    def _dry_zeros(self, cur, env) -> bool:
        """Step over a step of one node whose outputs all have static shapes: they take contiguous
        zeros of their IR dtype on the program's device, so the kernels after it (the backward
        pass of a training step after its loss gathers and max pool decisions) start their compiles
        too. Nothing runs: no draw, no host binding, no library call. A kernel whose inputs these
        zeros do not match (dtype, strides) compiles its own binary at its launch, as without the
        walk. False: the walk stops here."""
        if type(cur).__name__ not in self._DRY_ZEROS or len(cur.nodes) != 1:
            return False
        outs = getattr(cur, "outs", None)
        if outs is None:
            outs = [getattr(cur, "out", None)]
        node = cur.nodes[0]
        vals = [v for v in node.outputs if v is not None]
        if len(vals) != len(outs) or any(s is None for s in outs):
            return False
        kind = "cuda" if self.opts.torch_device.type == "cuda" else "cpu"
        dev = next((t.device for t in env if isinstance(t, torch.Tensor) and t.device.type == kind), None)
        if dev is None:
            return False
        made = []
        for v in vals:
            shape = v.type.shape
            if not all(isinstance(d, int) for d in shape):
                return False
            made.append(torch.zeros(shape, dtype=v.type.dtype, device=dev))
        for s, t in zip(outs, made):
            env[s] = t
        return True

    def _run_instrumented(self, env, rt, check: bool, own: bool) -> List[torch.Tensor]:
        """The step loop of ``run`` with compiled in checks (rt.chk) and or the profiler's timer
        (rt.timer): the same schedule (values dropped after their last reader, kernels writing over
        a dead input, recompute checks). The locate run of the sentinels keeps every value and runs
        nothing in place, so the inputs a step received are still there to name the op."""
        chk, timer = rt.chk, rt.timer
        locating = chk is not None and chk.locating
        sched = self.schedule
        stash: Dict[int, torch.Tensor] = {}
        cur = None
        try:
            for i, (cur, frees, ip, ipd, dfirst) in enumerate(self._ops):
                if check:
                    _stash_before(sched.stash.get(i, ()), env, stash)
                if timer is not None:
                    timer.start(self, cur)
                j = -1 if locating else _inplace_input(cur, ip, ipd, own, rt.update, env, dfirst)
                if j.__class__ is tuple or j >= 0:
                    before = _keep_inputs(cur, env, j) if (check and cur.check is not None) else None
                    cur.run_into(env, rt, j)
                    if before is not None:
                        for s, t in before:
                            env[s] = t
                else:
                    cur.run(env, rt)
                if timer is not None:
                    timer.stop(self, cur, env)
                if chk is not None:
                    if locating:
                        chk.inspect(self, cur, env, rt)
                    elif getattr(cur, "trig", None):
                        chk.after(cur, env)
                if check:
                    _stash_after(sched.stash.get(i, ()), env, stash)
                    if cur.check is not None:
                        cur.check.run(self, cur, env, rt)
                    recompute = sched.recompute_slots.get(i)
                    if recompute:
                        self.recompute_check(cur, recompute, env, stash, rt)
                if not locating:
                    for s in frees:
                        env[s] = None
            if check:
                self.checked = True
        except KernelMismatchError as e:
            raise self.kernel_mismatch(cur, e, env, rt) from e
        return [env[s] for s in self.out_slots]

    def _run_hashed(self, env, rt, own: bool) -> List[torch.Tensor]:
        """The unchecked step loop under TRUESTAR_RECOMPUTE_HASH=1 (opt in): where a check run copies a
        value aside for its recompute (``_stash_before`` / ``_stash_after``), this loop keeps a hash of
        its bits (``value_hash``), and right after the recompute it hashes the new value and compares.
        A difference raises RecomputeHashMismatchError (TS1950) and nothing is returned. No copy is
        kept, so the memory plan holds; the cost is one read of each recomputed value, twice."""
        sched = self.schedule
        hashes: Dict[int, Any] = {}
        cur = None
        try:
            for i, (cur, frees, ip, ipd, dfirst) in enumerate(self._ops):
                for s in sched.stash.get(i, ()):
                    if env[s] is not None:
                        hashes[s] = value_hash(env[s])
                j = _inplace_input(cur, ip, ipd, own, rt.update, env, dfirst)
                if j.__class__ is tuple or j >= 0:
                    cur.run_into(env, rt, j)
                else:
                    cur.run(env, rt)
                for s in sched.stash.get(i, ()):
                    if s not in hashes and env[s] is not None:
                        hashes[s] = value_hash(env[s])
                recompute = sched.recompute_slots.get(i)
                if recompute:
                    self.recompute_hash_check(cur, recompute, env, hashes)
                for s in frees:
                    env[s] = None
        except KernelMismatchError as e:
            raise self.kernel_mismatch(cur, e, env, rt) from e
        return [env[s] for s in self.out_slots]

    def recompute_hash_check(self, step, slots, env, hashes) -> None:
        """The hash of a recomputed value must equal the hash kept for the stored one (TS1950)."""
        if isinstance(step, ReloadStep):
            step.sync(env)
        self.recompute_hashes = getattr(self, "recompute_hashes", 0)
        for s in slots:
            want = hashes.pop(s, None)
            if want is None:
                continue
            self.recompute_hashes += 1
            got = value_hash(env[s])
            if got == want:
                continue
            what = step.name if isinstance(step, ReloadStep) else repr(step.producer.name)
            node = step.nodes[-1] if step.nodes else None
            ops = ", ".join(f"{nd.op} (%{nd.output.name}" + (f", {nd.source}" if nd.source else "") + ")"
                            for nd in step.nodes)
            msg = (f"[TS1950] compiled program {self.program_name!r} on {self.opts.device} ({self.opts.dtype}): the "
                   f"recomputed value of {what} does not hash to the stored value's bits (TRUESTAR_RECOMPUTE_HASH=1, a "
                   f"later call: stored {want[:16]}, recomputed {got[:16]}).\n  region {self.path}, recomputed {ops}\n"
                   f"Recomputing must give the same bits (same kernel, same launch config, same inputs); something "
                   f"changed an input, a buffer or the kernel between the two runs. The result was not returned.")
            raise RecomputeHashMismatchError(msg, program=self.program_name, region=self.path,
                                             op=node.op if node is not None else "offload",
                                             value=node.output.name if node is not None else what,
                                             ops=step.ops() if node is not None else [], error=1.0, tolerance=0.0,
                                             stage="recompute_hash")

    def recompute_check(self, step, slots, env, stash, rt) -> None:
        """A recomputed value must equal the stored one bit for bit (TS421)."""
        if isinstance(step, ReloadStep):
            step.sync(env)
        for s in slots:
            stored = stash.pop(s, None)
            if stored is None:
                continue
            ok, n = bitwise_equal(env[s], stored)
            if ok:
                continue
            if isinstance(step, ReloadStep):
                msg = (f"[TS1112] compiled program {self.program_name!r} on {self.opts.device}: the value reloaded "
                       f"from host memory ({step.name}) is not bitwise equal to the stored value ({n} of "
                       f"{stored.numel()} entries differ). The result was not returned. This is a bug in Truestar.")
                raise RecomputeMismatchError(msg, program=self.program_name, region=self.path, op="offload",
                                             value=step.name, ops=[], error=float(n), tolerance=0.0, stage="offload")
            node = step.nodes[-1]
            ops = ", ".join(f"{nd.op} (%{nd.output.name}" + (f", {nd.source}" if nd.source else "") + ")"
                            for nd in step.nodes)
            msg = (f"[TS421] compiled program {self.program_name!r} on {self.opts.device} ({self.opts.dtype}): the "
                   f"recomputed value of {step.producer.name!r} is not bitwise equal to the stored value "
                   f"({n} of {stored.numel()} entries differ).\n  region {self.path}, recomputed {ops}\n"
                   f"Recomputing must give the same bits (same kernel, same launch config, same inputs); "
                   f"something changed an input or the kernel between the two runs. The result was not "
                   f"returned. This is a bug in Truestar, not in your program.")
            raise RecomputeMismatchError(msg, program=self.program_name, region=self.path, op=node.op,
                                     value=node.output.name, ops=step.ops(), error=float(n), tolerance=0.0,
                                     stage="recompute")

    # ---- reporting
    def report_entries(self) -> List[Dict[str, Any]]:
        """The compile report entry of every step of this plan, in order."""
        return [s.entry() for s in self.steps]

    def all_steps(self):
        """Yield (plan, step) for every step, descending into the then, else, body and cond sub plans."""
        for s in self.steps:
            yield self, s
            for sub in (getattr(s, "then", None), getattr(s, "other", None), getattr(s, "body", None),
                        getattr(s, "cond", None)):
                if isinstance(sub, Plan):
                    yield from sub.all_steps()

    # ---- mismatch errors
    @property
    def program_name(self) -> str:
        """Name of the whole program this plan belongs to (a region's path starts with it)."""
        return self.path.split("/")[0]

    def _describe(self, step: Step) -> str:
        ops = ", ".join(f"{n.op} (%{n.output.name}" + (f", {n.source}" if n.source else "") + ")"
                        for n in step.nodes)
        return f"region {self.path}, {step.kind} {step.name!r} covering {ops}"

    def mismatch(self, step, check, value, c, local, rt, got=None) -> ProgramMismatchError:
        """Build the region mismatch error for ``value``, naming the op found by compiling each op alone.

        Args:
            step: the step whose output failed.
            check: the step's check (its nodes and fault note).
            value: the IR value that does not match.
            c: the comparison result (error, tolerance, detail).
            local: the reference values by value id.
            rt: the bound runtime of the call.
            got: the compiled output, attached to the error.

        Returns:
            The ProgramMismatchError (stage ``region``), not raised.
        """
        blamed, note = self._drill(step, check, local, rt)
        op = blamed.op if blamed is not None else step.nodes[-1].op
        msg = (f"compiled program {self.program_name!r} on {self.opts.device} ({self.opts.dtype}) does not match "
               f"the float64 reference interpreter.\n  {self._describe(step)}\n  value %{value.name}: {_why(c)}\n"
               f"  op: {op}. {note}\nThe result was not returned. This is a bug in the Truestar compiler, "
               f"not in your program. Set TRUESTAR_VERIFY=0 only to debug.")
        if getattr(check, "fault", ""):
            msg += "\n  " + check.fault
        return ProgramMismatchError(msg, program=self.program_name, region=self.path, op=op, value=value.name,
                                    ops=step.ops(), error=c.error, tolerance=c.tol, stage="region",
                                    out=got, ref=local.get(id(value)) if isinstance(local, dict) else None)

    def kernel_mismatch(self, step, err, env, rt) -> ProgramMismatchError:
        """Build the mismatch error for a failed kernel level check, naming the op when it can be isolated.

        Args:
            step: the step whose kernel failed, or None.
            err: the kernel check's failure.
            env: the slot list of the running plan.
            rt: the bound runtime of the call.

        Returns:
            The ProgramMismatchError (stage ``kernel``), not raised.
        """
        blamed, note = None, "The kernel level check failed before the region check ran."
        check = step.check if step is not None else None
        if check is not None:
            try:
                blamed, note = self._drill(step, check, check.reference(env, rt), rt)
            except Exception as e:  # noqa: BLE001 (the drill is best effort; the mismatch is still raised)
                note = f"The op could not be isolated ({type(e).__name__}: {e})."
        op = blamed.op if blamed is not None else (step.nodes[-1].op if step is not None and step.nodes else "")
        where = self._describe(step) if step is not None else f"region {self.path}"
        msg = (f"compiled program {self.program_name!r} on {self.opts.device} ({self.opts.dtype}): a kernel does not "
               f"match its float64 reference.\n  {where}\n  op: {op}. {note}\n  kernel check: {err}")
        return ProgramMismatchError(msg, program=self.program_name, region=self.path, op=op,
                                    value=step.nodes[-1].output.name if step is not None and step.nodes else "",
                                    ops=step.ops() if step is not None else [], stage="kernel")

    def _drill(self, step, check, local, rt) -> Tuple[Optional[Node], str]:
        """Compile each op of the group alone, feed it the reference inputs and name the first op that
        is wrong on its own."""
        if len(check.nodes) == 1:
            return check.nodes[0], "It is the only op in this region."
        opts = self.opts
        for node in check.nodes:
            try:
                ins = [x for x in dict.fromkeys(x for x in node.inputs if x is not None)]
                params = [x for x in ins if self.lowering.is_param(x) and self.prog.param_data[x.name].dim() == 0]
                ins = [x for x in ins if x not in params]
                mini = Program(f"{self.prog.name}.{node.output.name}", ins, params,
                               {p.name: self.prog.param_data[p.name] for p in params}, [node],
                               list(node.outputs), dict(self.prog.symbols))
                table = DimTable(self.table.symbols)
                plan = build_plan(mini, opts, table, f"{self.path}/isolated %{node.output.name}", count=False)
                sub = Runtime(table, rt.values, "off", opts)
                args = [_to_working(local[id(x)], opts) for x in ins]
                refs = [_ref_form(a, kind_of(x.type.dtype)) for a, x in zip(args, ins)]
                want = iref.IMPLS[node.op](ref_attrs(node, opts.torch_dtype), [None if x is None else (
                    self.prog.param_data[x.name] if x in params else refs[ins.index(x)]) for x in node.inputs],
                    tuple(local[id(node.output)].shape))
                got = plan.run(args, sub)[0]
            except KernelMismatchError:
                return node, "Compiled alone on the reference inputs, this op fails its kernel check."
            except Exception as e:  # noqa: BLE001
                return None, f"The ops could not be isolated ({type(e).__name__}: {e})."
            kind = kind_of(node.output.type.dtype)
            c = _compare(node.output.name, got, want, 0.0 if kind != "f" else check.tol)
            if not c.ok:
                return node, (f"Compiled alone on the reference inputs, this op is wrong by itself "
                              f"({_why(c)}).")
        return None, ("Every op of the region matches when compiled alone, so the fault is in how they were "
                      "fused.")


# ----------------------------------------------------------------------------- building plans


def _conv_tolerance(node: Node, opts: Options) -> float:
    base = kverify.BASE_TOL[opts.dtype]
    if opts.allow_tf32 and opts.dtype == "float32" and opts.device == "cuda":
        base = kverify.TF32_TOL
    length = 1
    if node.op == "conv2d":
        # a symbolic size (the batch, in the weight gradient's conv) counts as 1024, as in the
        # kernel tolerance (kernel/verify.py)
        w = node.inputs[1].type.shape
        for d in w[1:4]:
            length *= int(d) if isinstance(d, int) else 1024
    elif node.op == "conv2d_weight_grad":      # the sum over (n, i, j), as the kernel layer counts it
        for d in (node.inputs[1].type.shape[0],) + tuple(node.inputs[1].type.shape[2:]):
            length *= int(d) if isinstance(d, int) else 1024
    elif node.op == "conv2d_input_grad":       # the sum over (o, u, v)
        for d in node.inputs[1].type.shape[0:1] + node.inputs[1].type.shape[2:4]:
            length *= int(d) if isinstance(d, int) else 1024
    return base * max(1.0, math.log2(max(length, 1)) / 4.0)


def _reference_groups(prog: Program, inputs) -> Optional[List[List[int]]]:
    """Output groups for the end to end float64 reference of a CPU check (2026-11-30): None (one run,
    every output held) when twice the float64 outputs fit what the host or its cgroup limit leaves
    after the verify reserve; else runs of consecutive outputs of at most a sixth of that each, so
    the reference of one group, its derivation and the next group's run fit together.
    TRUESTAR_VERIFY_GROUP_MB sets the group size instead."""
    from .. import tolerance as TL
    from ..ir.core import eval_dim
    if len(prog.outputs) < 2:
        return None
    try:
        bind = iref.bind_symbols(prog, inputs, None)
        sizes = [8 * math.prod(eval_dim(d, bind) for d in v.type.shape) for v in prog.outputs]
    except Exception:  # noqa: BLE001
        return None
    forced = TL._env_mb(TL.GROUP_ENV, None)
    if forced:
        budget = forced
    else:
        avail = TL._host_available()
        if avail is None:
            return None
        free = avail - (TL._env_mb("TRUESTAR_VERIFY_RESERVE_MB", TL.RESERVE_MB) or 0)
        if 2 * sum(sizes) <= free:
            return None
        budget = max(max(sizes), free // 6)
    groups: List[List[int]] = []
    cur: List[int] = []
    tot = 0
    for k, n in enumerate(sizes):
        if cur and tot + n > budget:
            groups.append(cur)
            cur, tot = [], 0
        cur.append(k)
        tot += n
    groups.append(cur)
    return groups if len(groups) > 1 else None


class GroupedReference:
    """The end to end float64 outputs of a program, one output group at a time (_reference_groups):
    ``refs[i]`` runs the program for the group holding output i (the same nodes, the other outputs
    dropped as computed: the same values as the whole run) and drops the previous group. The end to
    end check reads the outputs in order, so each group runs once. ``run`` (part program -> its
    outputs) replaces the plain interpreter run: the noise verdict's float64 and float32 replays."""

    def __init__(self, prog, inputs, groups, keep_patches, overrides, run=None):
        self.prog, self.inputs, self.groups = prog, inputs, groups
        self.keep_patches, self.overrides = keep_patches, overrides
        self.run = run
        self.of = {k: g for g in range(len(groups)) for k in groups[g]}
        self.cur, self.vals = None, {}
        self.runs = 0

    def __len__(self):
        return len(self.prog.outputs)

    def _load(self, i):
        g = self.of[i]
        if g != self.cur:
            import dataclasses
            self.vals = {}
            self.cur = g
            ks = self.groups[g]
            part = dataclasses.replace(self.prog, outputs=[self.prog.outputs[k] for k in ks])
            if self.run is not None:
                out = self.run(part)
            else:
                out = iref.run(part, *self.inputs, keep_patches=self.keep_patches, overrides=self.overrides)
            self.vals = dict(zip(ks, out))
            self.runs += 1
        return self.vals

    def __getitem__(self, i):
        return self._load(i)[i]

    def __setitem__(self, i, v):
        self._load(i)[i] = v

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]


class _Builder:
    """Builds the steps that are not kernels while ``Lowering`` walks the nodes."""

    library_ops = ("conv2d", "max_pool2d", "avg_pool2d", "adaptive_avg_pool2d")

    def __init__(self, plan: Plan, L: Lowering):
        self.plan = plan
        self.L = L
        self.opts = plan.opts
        self.table = plan.table
        self.steps: List[Tuple[float, Step]] = []
        self.alias: set = set()

    def _name(self, node: Node) -> str:
        return f"%{node.output.name}"

    def _outs(self, node: Node, alias: bool = False) -> List[int]:
        slots = []
        for o in node.outputs:
            lv = self.L.leaf(o)
            slots.append(lv.slot)
            if alias:
                self.alias.add(lv.slot)
        return slots

    def _ins(self, node: Node, true_typed: bool = True) -> List[Optional[int]]:
        return [None if x is None else self.L.need(x, true_typed) for x in node.inputs]

    def _shapes(self, node: Node):
        return [self.table.shape(o.type.shape) for o in node.outputs]

    def layout(self, L, node):
        ins = self._ins(node)
        shape_idx = self._shapes(node)[0]
        static = tuple(int(d) for d in node.output.type.shape) \
            if all(isinstance(d, int) for d in node.output.type.shape) else None
        pos = L.tick()
        out = self._outs(node, alias=True)[0]
        self.steps.append((pos, ImplStep(self._name(node), node, ins, out, shape_idx, static)))

    def create(self, L, node):
        ins = self._ins(node)
        dtype = node.attrs.get("dtype") or node.output.type.dtype
        if dtype.is_floating_point:
            # mixed=True: the working precision, or its float32 island; otherwise the working precision
            dtype = getattr(torch, L.fdtype_of(dtype)) if self.opts.mixed else self.opts.torch_dtype
        device = "cpu" if (not dtype.is_floating_point and dtype != torch.bool
                           and node.output.type.rank == 0) else self.opts.torch_device
        shape_idx = self._shapes(node)[0]
        pos = L.tick()
        out = self._outs(node)[0]
        self.steps.append((pos, CreateStep(self._name(node), node, ins, out, shape_idx, dtype, device)))

    def host(self, L, node):
        if node.op == "dim_scalar":
            dtype = node.attrs["dtype"]
            is_float = dtype.is_floating_point
            index = self.table.add(node.attrs["expr"])
            pos = L.tick()
            # mixed=True: a float32 dim scalar (lower_expression_mean, a variance correction)
            # stays in its float32 island, as create() keeps a float32 fill; else the working dtype
            fdt = getattr(torch, L.fdtype_of(dtype)) if (is_float and self.opts.mixed) else self.opts.torch_dtype
            self.steps.append((pos, DimScalarStep(self._name(node), node, self._outs(node)[0], index,
                                                  fdt if is_float else dtype,
                                                  self.opts.torch_device if (is_float or node.attrs.get("device_scalar"))
                                                  else "cpu")))
            return
        ins = self._ins(node)
        pos = L.tick()
        self.steps.append((pos, HostStep(self._name(node), node, ins, self._outs(node), self._shapes(node),
                                         self.opts)))

    def fallback(self, L, node, reason):
        if node.op not in iref.IMPLS:
            raise IRError(f"{node.op} cannot be compiled ({reason}) and has no reference implementation", code="TS2179")
        ins = self._ins(node)
        pos = L.tick()
        self.steps.append((pos, FallbackStep(self._name(node), node, ins, self._outs(node), self._shapes(node),
                                             self.opts, reason)))

    def library(self, L, node, reason=""):
        ins = self._ins(node)
        pos = L.tick()
        out = self._outs(node)[0]
        step = LibraryStep(self._name(node), node, ins, out, self.opts, reason)
        ext = [(x, "f", s, None) for x, s in dict(zip([x for x in node.inputs if x is not None],
                                                       [s for s in ins if s is not None])).items()]
        step.check = GroupCheck([node], ext, [(node.output, "f", out)], [self._shapes(node)],
                                _conv_tolerance(node, self.opts))
        self.steps.append((pos, step))

    def conv_grad(self, L, node):
        gi = 1 if node.op == "conv2d_weight_grad" else 0
        g = node.inputs[gi]
        if g is not None and id(g) in L.vals and node.inputs[1 - gi] is not g:
            from .conv_rules import cot_channels_last
            cot_channels_last(L, L.vals[id(g)], tuple(g.type.shape))
        ins = self._ins(node)
        pos = L.tick()
        out = self._outs(node)[0]
        step = ConvGradStep(self._name(node), node, ins, out, self.opts, self._shapes(node)[0])
        ext = [(x, "f", s, None) for x, s in dict(zip(node.inputs, ins)).items()]
        kind = WinogradCheck if step.winograd else GroupCheck
        step.check = kind([node], ext, [(node.output, "f", out)], [self._shapes(node)],
                          _conv_tolerance(node, self.opts))
        if step.winograd:
            step.check.padding = step.kw["padding"]
            step.check.in_slots = ins
        self.steps.append((pos, step))

    def random(self, L, node):
        ins = self._ins(node)
        pos = L.tick()
        out = self._outs(node)[0]
        shapes = self._shapes(node)
        step = RandomStep(self._name(node), node, ins, out, shapes[0], self.opts)
        if node.output.type.dtype.is_floating_point and self.opts.mixed:
            step.working = getattr(torch, L.fdtype_of(node.output.type.dtype))   # a float32 island keeps float32 draws
        kind = kind_of(node.output.type.dtype)
        declared = node.output.type.dtype
        # bit exact against the reference unless the working dtype is narrower than the declared one
        tol = 0.0 if (kind != "f" or step.working == declared) else 2.0 ** -8
        ext = [(x, "i", sl, None) for x, sl in zip(node.inputs, ins)]
        step.check = GroupCheck([node], ext, [(node.output, kind, out)], [shapes], tol)
        self.steps.append((pos, step))

    def index(self, L, node):
        ins = self._ins(node)
        pos = L.tick()
        outs = self._outs(node)
        step = IndexStep(self._name(node), node, ins, outs, self.opts.device)
        if node.op == "moe_experts_grad":
            # the moe_experts step on the same operands keeps its buffers for this step's backward
            for _pos, prev in reversed(self.steps):
                if (isinstance(prev, IndexStep) and prev.node.op == "moe_experts"
                        and list(prev.in_slots[:5]) == list(ins[:5]) and prev.attrs.get("act") == node.attrs.get("act")):
                    prev.moe_keep = True
                    break
        ext = [(x, kind_of(x.type.dtype), s, None)
               for x, s in dict(zip([x for x in node.inputs if x is not None],
                                    [s for s in ins if s is not None])).items()]
        tol = kverify.BASE_TOL[self.opts.dtype]
        if node.op == "kvq_attention":     # half precision math: the float16 tolerance, grown with N
            tol = max(tol, kverify.BASE_TOL["float16"] * 2)
        if node.op.startswith("linear_attention"):   # the T step chain, as truestar.linattn grows it
            from ..linattn.op import tolerance as la_tol
            q = node.inputs[0].type.shape
            T, dk = (d if isinstance(d, int) else 4096 for d in (q[1], q[3]))
            dt = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}.get(
                self.opts.dtype, torch.float32)
            # the forward ops (with or without a state) at the op's own tolerance, the state result
            # included (it is carried in float32); the derivative ops at ten times that
            forward = node.op in ("linear_attention", "linear_attention_state", "linear_attention_anchored")
            if node.op == "linear_attention_anchored":
                T += 15     # the chain also runs through the up to 15 tail rows before the call's rows
            tol = max(tol, la_tol(dt, T, dk, 16) * (1 if forward else 10))
        tols = None
        if node.op == "linear_attention_anchored":   # the new tail is a copy of input rows: exact
            tols = {id(node.outputs[2]): 0.0}
        if node.op.startswith("causal_conv_state"):
            # the derived bounds of truestar.linattn.conv_state in the dtype this node computes in
            # (an island's own, review 03 M2); GroupCheck._conv_state_compare takes them again from
            # the produced tensor and its reduction length. A copied state (S, its tangent): exact
            from ..linattn import conv_state as CSm
            dt = getattr(torch, L.fdtype_of(node.inputs[0].type.dtype))
            K = int(node.inputs[2].type.shape[1])
            if node.op == "causal_conv_state":
                tol = CSm.tolerance(dt, K)
                tols = {id(node.outputs[0]): tol, id(node.outputs[1]): 0.0}
            elif node.op == "causal_conv_state_jvp":
                tol = CSm.grad_tolerance(dt, 2 * K + 1)
                tols = {id(node.outputs[0]): tol, id(node.outputs[1]): 0.0}
            else:
                tol = CSm.grad_tolerance(dt, 4096 * 64)     # the call's own length is used at check time
        if node.op in ("moe_experts", "moe_experts_grad"):   # the H, I and k chains (truestar.moe)
            from ..moe.experts import tolerance as moe_tol
            T = node.inputs[0].type.shape[0]
            T = T if isinstance(T, int) else 4096
            H, inter, k = (d if isinstance(d, int) else 4096 for d in (node.inputs[0].type.shape[1],
                                                                       node.inputs[4].type.shape[2],
                                                                       node.inputs[1].type.shape[1]))
            dt = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}.get(
                self.opts.dtype, torch.float32)
            tf = bool(self.opts.allow_tf32) and dt == torch.float32
            # the backward also sums each expert's rows (at most T * k) for the weight gradients
            tol = max(tol, moe_tol(dt, H, inter, k, tf) if node.op == "moe_experts"
                      else moe_tol(dt, H, inter, k * max(2, T), tf))
        if node.op == "attention_grad":   # sums over T rows and D columns: the kernel layer's growth
            from .attention_bwd import tolerance_length
            tol = tol * max(1.0, math.log2(tolerance_length(node.inputs[0].type.shape)) / 4.0)
            # the forward attention kernel of the same q, k, v may store the rows' log sum exp for
            # this step (None, or dropped in build_plan, when it does not)
            step.lse_slot = L.request_lse(node)
            step.ranges_slots = L.mask_scan_slots(node)
        if node.op == "linear_cross_entropy":   # sums over the rows, the classes and the width
            from .fused_ce import linear_tolerance_length
            tol = tol * max(1.0, math.log2(linear_tolerance_length(node.inputs[0].type.shape,
                                                                   node.inputs[1].type.shape)) / 4.0)
        step.check = GroupCheck([node], ext, [(o, kind_of(o.type.dtype), s) for o, s in zip(node.outputs, outs)],
                                [self._shapes(node)], tol, tols)
        self.steps.append((pos, step))

    def int_device(self, L, node):
        ins = self._ins(node)
        pos = L.tick()
        out = self._outs(node)[0]
        step = IntStep(self._name(node), node, ins, out, self._shapes(node)[0], self.opts.device)
        ext = [(x, kind_of(x.type.dtype), s, None)
               for x, s in dict(zip([x for x in node.inputs if x is not None],
                                    [s for s in ins if s is not None])).items()]
        step.check = GroupCheck([node], ext, [(node.output, "i", out)], [self._shapes(node)], 0.0)
        self.steps.append((pos, step))

    def control(self, L, node):
        a = node.attrs
        name = self._name(node)
        base = f"{self.plan.path}/{node.op} {name}"
        if node.op == "cond":
            then = build_plan(a["then_branch"], self.opts, self.table, base + "/then_branch")
            other = build_plan(a["else_branch"], self.opts, self.table, base + "/else_branch")
            pred = L.need(node.inputs[0], true_typed=False)
            args = [L.need(x) for x in node.inputs[1:]]
            pos = L.tick()
            self.steps.append((pos, CondStep(name, node, pred, args, self._outs(node, alias=True), then, other)))
            return
        n = a["n_carried"]
        body = build_plan(a["body"], self.opts, self.table, base + "/body")
        cond = None if a.get("cond") is None else build_plan(a["cond"], self.opts, self.table, base + "/cond")
        trip = None if cond is not None else self.table.add(a["trip_count"])
        ins = [L.need(x) for x in node.inputs]
        pos = L.tick()
        self.steps.append((pos, LoopStep(name, node, ins[:n], ins[n:], self._outs(node, alias=True), body, cond,
                                         trip, a.get("max_iterations"))))


def build_plan(prog: Program, opts: Options, table: DimTable, path: str, count: bool = True) -> Plan:
    """Lower ``prog`` (a program or a region) and compile its kernels. A channels last activation
    that a reduction or another step reads (cl_conflicts) is lowered again in the plain layout."""
    refused: set = set()
    _CL_REFUSED.append(refused)
    try:
        while True:
            plan = _build_plan(prog, opts, table, path, count)
            bad = cl_conflicts(plan) - refused
            if not bad:
                return plan
            refused |= bad
    finally:
        _CL_REFUSED.pop()


_CL_REFUSED: List[set] = []     # the refusals of the build_plan calls under way, innermost last


def _build_plan(prog: Program, opts: Options, table: DimTable, path: str, count: bool = True) -> Plan:
    from .coverage_rules import lower_composites
    prog = lower_composites(prog)   # group, RMS and vector norms as their verified primitive ops
    from .coverage_rules import mean_symbolic_divisors
    prog = mean_symbolic_divisors(prog, opts)   # a mean over a reduced away symbolic dim: dim_scalar divisor
    from .layout_chain import merge_grad_casts, merge_zero_cats
    prog = merge_grad_casts(prog)        # the head's 16 bit gradients stored by the op (ir/fused_ce.py grad_dtype)
    prog = merge_zero_cats(prog)         # zero padded sums of dq, dk and dv as a view of the stacked result
    from .layout_chain import compose_layout_chains
    prog = compose_layout_chains(prog)   # layout chains over a stored result as one strided view
    from .layout_chain import choose_source_orders
    prog = choose_source_orders(prog)    # a stored result in the dim order its layout readers view without copies
    plan = Plan(prog, path, opts, table)
    L = plan.lowering = Lowering(prog, opts, table, path)
    B = _Builder(plan, L)
    L.lower_nodes(B)
    specs = L.fuse()
    steps = list(B.steps)
    for _, st in steps:     # a log sum exp no attention kernel stores: the backward computes it itself
        if getattr(st, "lse_slot", None) is not None and st.lse_slot not in L.lse_made:
            st.lse_slot = None
    carried_tol: Dict[int, float] = {}
    for spec in specs:
        steps.append((spec.root.pos if spec.pos is None else spec.pos, _kernel_step(plan, L, spec, carried_tol, count)))
    for lv in L.adapters:
        dtype = torch.float32 if lv.kind == "i" else torch.uint8 if lv.kind == "b" and L.bool_bytes() \
            else opts.torch_dtype
        steps.append((lv.pos + 0.5, AdapterStep(f"%{lv.name}", lv.slot, lv.kslot, dtype, opts.torch_device)))
    for mask, causal, lvs in L.mask_scans.values():
        steps.append((lvs[0].pos, MaskScanStep(f"%{mask.name}.ranges", mask.slot, [x.slot for x in lvs], causal,
                                               opts.torch_device)))
    steps.sort(key=lambda t: t[0])
    plan.steps = [s for _, s in steps]
    plan.template = [None] * L.nslots
    from .lower import kn_weights, store_kn
    plan.kn_params = kn_weights(prog, opts)    # linear weights stored [K, N] (prepacked)
    for p in prog.params:
        lv = L.vals[id(p)]
        data = prog.param_data[p.name].detach()
        if lv.kind == "f" and lv.fdtype and lv.fdtype != opts.dtype:   # an island param
            plan.template[lv.slot] = kverify.to_device(data, opts.torch_device, getattr(torch, lv.fdtype))
        else:
            plan.template[lv.slot] = _to_working(data, opts)
            if p.name in plan.kn_params:
                plan.template[lv.slot] = store_kn(plan.template[lv.slot])
    plan.order_hazards = list(L.order_hazards)   # lower._reduce_runs; compile_dynamic(bitwise_static) refuses
    plan.islands = [(lv.name or (lv.value.name if lv.value is not None else f"v{lv.id}"), lv.fdtype,
                     tuple(lv.shape or ())) for lv in L.islands()]
    for lv, data in L.derived_params:
        plan.template[lv.slot] = kverify.to_device(saturate(data, opts.torch_dtype), opts.torch_device, opts.torch_dtype)
        if lv.fdtype == "float64" and opts.dtype != "float64":    # a wide derived constant (Lowering.derived)
            plan.template[lv.slot] = plan.template[lv.slot].to(torch.float64)
    plan.in_slots = [L.vals[id(v)].slot for v in prog.inputs]
    alias = B.alias | set(plan.in_slots) | {L.vals[id(p)].slot for p in prog.params}
    plan.out_slots = [L.vals[id(v)].slot for v in prog.outputs]
    plan.alias_out = [s in alias for s in plan.out_slots]
    from .memory import schedule
    plan.set_schedule(schedule(plan, opts.memory_reuse))
    if count:
        STATS["regions"] += 1
    return plan


def _cl_reader_ok(st, slot: int) -> bool:
    """True when step ``st`` reads ``slot`` (a channels last activation) without its bits or its
    working depending on the layout: an elementwise kernel (no reduction: a Triton block reduction's
    tree follows the layout Triton picks from the strides of its loads), a convolution kernel (its
    sums run in a fixed tap and channel order, lumen/conv.py), or a weight gradient reading it as x
    (compiler/conv_bwd.py reads both operands through their strides; its sums do not depend on them),
    or either native gradient reading it as the cotangent (conv_rules.cot_channels_last)."""
    if isinstance(st, ConvGradStep):
        # the native kernels read x and the cotangent through their strides (Winograd, float32 only,
        # never sees a channels last value: those are 16 bit)
        if st.in_slots[0] == st.in_slots[1] or st.winograd:
            return False
        return st.in_slots[1 if st.node.op == "conv2d_weight_grad" else 0] == slot or \
            (st.node.op == "conv2d_weight_grad" and st.in_slots[0] == slot)
    if isinstance(st, RecomputeStep):
        return True                 # it runs its producer again, which reads what it read
    if not isinstance(st, KernelStep):
        return False
    ck = st.ck
    if getattr(ck, "plan_kind", None) == "conv":
        return True
    k = getattr(ck, "kernel", None)
    if k is None:
        return False
    from ..kernel import ir as kir
    return not any(kir.contains_reduce(o.expr) for o in k.outputs)


def cl_conflicts(plan: Plan) -> set:
    """Names of the channels last activations (PermKernelStep) that a step other than one of
    _cl_reader_ok reads, or that are program outputs: build_plan lowers the program again with
    those in the plain layout, so no reduction ever loads an activation through other strides."""
    from .memory import step_io
    prod: Dict[int, Any] = {}
    for st in plan.steps:
        if type(st) is PermKernelStep:
            prod[st.out] = st
        elif type(st) is PermMultiKernelStep:
            for s in st.outs:
                prod[s] = st
    if not prod:
        return set()
    bad = {s for s in plan.out_slots if s in prod}
    for st in plan.steps:
        reads, _ = step_io(st, with_check=False)
        for s in reads:
            if s in prod and s not in bad and st is not prod[s] and not _cl_reader_ok(st, s):
                bad.add(s)
    names = set()
    for s in bad:
        st = prod[s]
        names |= set(st.cl_names) if type(st) is PermMultiKernelStep else {st.cl_name}
    return names


def _kernel_step(plan: Plan, L: Lowering, spec: KernelSpec, carried_tol: Dict[int, float], count: bool) -> Step:
    opts = plan.opts
    armed = opts.checks if count else frozenset()
    # cuBLAS may run a float32 contraction kernel when measured faster (kernel/library.py); never in
    # deterministic mode, where a row's bits must not depend on the batch size
    ck = K.compile(spec.kernel, opts.device, allow_tf32=opts.allow_tf32, checks=armed,
                   deterministic=bool(opts.deterministic),
                   library=opts.cublas and not opts.deterministic,
                   portable_tensor_cores=opts.portable_tensor_cores, **opts.kernel_mode(), **opts.hidden)
    if count:
        STATS["kernels"] += 1
    root = spec.root
    order = root.node.attrs.get("out_order") if root.node is not None and root.node.op in ("attention", "cast") \
        and root.value is not None and spec.roots is None else None
    if order is not None:
        # the attention output stored in the dim order its readers view without copies
        # (layout_chain.choose_source_orders); the log sum exp, when stored, stays contiguous
        ck.out_orders = [list(order)] + [None] * (len(spec.kernel.outputs) - 1)
    in_slots = [L.kernel_slot(a) for a in spec.inputs]
    tols = None
    if spec.roots is not None:      # several stored values from one kernel: float tensors of one shape
        rows = list(spec.rows or ())    # then values with one entry per row (Lowering._row_groups)
        every = list(spec.roots) + rows
        outs = [L.kernel_slot(r) for r in every]
        out = outs[len(spec.roots) - 1]
        tail = getattr(spec.kernel, "conv_tail", None)
        pat = momentum_pattern(spec.kernel, tail) if tail and not armed and not spec.rows else None
        cls = ConvTailStep if pat is not None else MultiKernelStep
        h = spec.roots[-1]
        if cls is MultiKernelStep and not rows and len(h.shape) == 4 and \
                [x.name for x in spec.kernel.outputs[0].axes] == [f"o{h.id}_{k}" for k in (0, 2, 3, 1)]:
            cls = PermMultiKernelStep           # Lowering._kernel_for_group stores [N, H, W, C]
        step = cls(spec.kernel.name, spec.nodes, ck, in_slots, outs, True, head=len(spec.roots) - 1)
        if cls is PermMultiKernelStep:
            step.cl_names = [r.value.name for r in spec.roots if r.cl_store and r.value is not None]
        if pat is not None:
            step.pattern = pat
        step.out_dtypes = [(getattr(torch, r.fdtype) if r.fdtype else None) if r.kind == "f" else None for r in every]
        step.out_dtype = step.out_dtypes[len(spec.roots) - 1]
        # each output against its own bound: the tolerance of the kernel that computes it alone, plus
        # what the inputs that kernel reads carry
        own = kverify.output_tolerances(spec.kernel, None, allow_tf32=opts.allow_tf32)
        subs = kverify.output_kernels(spec.kernel)
        carried = {f"b{a.id}": carried_tol.get(a.id, 0.0) for a in spec.inputs}
        each = {r.id: own[f"o{r.id}"] + sum(carried.get(b.name, 0.0) for b in subs[f"o{r.id}"].inputs) for r in every}
        for h in every:
            if h.value is None:         # a step inside a longer reduction: its reader's check carries the bound
                carried_tol[h.id] = each[h.id]
        tols = {id(r.value): each[r.id] for r in every if r.value is not None}
        # two first stages of reductions paired (Lowering._reduction_pairs) store no IR value: the
        # head's own bound is carried to its reader like the other's
        tol = max(tols.values()) if root.value is not None else each[root.id]
        step.outs_sizes = [tuple(r.shape) for r in every]
        if type(step) is MultiKernelStep and not armed:
            _copy_slots(L, step, every)
        step.scalar_outs = frozenset(f"o{r.id}" for r in every if len(r.shape) == 0)
    elif spec.pad_feed is not None:
        # a kernel that also stores its output as the padded input of a 3 x 3 conv (float64; float32
        # under the float32 contract: Lowering._pad_feeds). The output is the step's value and its region check is what it
        # was; the padded copy is not an IR value (the conv that reads it is region checked).
        out = L.kernel_slot(root)
        side = spec.pad_feed
        step = MultiKernelStep(spec.kernel.name, spec.nodes, ck, in_slots, [out, side.kslot], True, head=0)
        step.out_dtype = getattr(torch, root.fdtype) if root.fdtype else None
        step.out_dtypes = [step.out_dtype, getattr(torch, side.fdtype)]
        step.outs_sizes = [tuple(root.shape), tuple(side.shape)]
        tol = kverify.tolerance(spec.pad_main, None, allow_tf32=opts.allow_tf32)
        tol += sum(carried_tol.get(a.id, 0.0) for a in spec.inputs if a is not side)
    elif spec.lse_slot is not None:
        # an attention kernel that also stores its rows' log sum exp (float32, [.., T]) for its
        # backward. The attention output is the step's value and its region check is what it was;
        # the log sum exp is not an IR value: the kernel layer checks it against the float64
        # reference of its own expression (its own bound), and the backward that reads it is
        # region checked against the float64 gradient as before.
        out = L.kernel_slot(root)
        step = MultiKernelStep(spec.kernel.name, spec.nodes, ck, in_slots, [out, spec.lse_slot], True, head=0)
        step.out_dtype = getattr(torch, root.fdtype) if root.fdtype else None
        step.out_dtypes = [step.out_dtype, torch.float32]
        step.outs_sizes = [tuple(root.shape), tuple(root.shape[:-1])]
        tol = kverify.output_tolerances(spec.kernel, None, allow_tf32=opts.allow_tf32)[f"o{root.id}"]
        tol += sum(carried_tol.get(a.id, 0.0) for a in spec.inputs)
    else:
        out = L.kernel_slot(root)
        true_slot = root.slot if (root.kind != "f" and root.need_true) else None
        step = KernelStep(spec.kernel.name, spec.nodes, ck, in_slots, out, true_slot, root.value is not None)
        if getattr(root, "cl_store", False) and root.shape is not None and len(root.shape) == 4 \
                and [x.name for x in spec.kernel.outputs[0].axes] == [f"o{root.id}_{k}" for k in (0, 2, 3, 1)]:
            step.__class__ = PermKernelStep     # its kernel stores [N, H, W, C] (Lowering._kernel_for)
            step.cl_name = root.value.name if root.value is not None else ""
        step.out_dtype = getattr(torch, root.fdtype) if root.kind == "f" and root.fdtype else None
        step.scalar = len(root.shape) == 0
        if not armed and not step.scalar and true_slot is None:
            _copy_slots(L, step, [root])
        tol = kverify.tolerance(spec.kernel, None, allow_tf32=opts.allow_tf32)
        tol += sum(carried_tol.get(a.id, 0.0) for a in spec.inputs)
    step.out_sizes = tuple(root.shape)      # kernel sizes, for the memory planner
    step.scalar_ins = [i for i, a in enumerate(spec.inputs) if len(a.shape) == 0]
    step.spec = spec
    step.armed = frozenset(armed)
    if root.value is None:
        carried_tol[root.id] = tol
        return step
    region = spec.check_nodes if spec.check_nodes is not None else spec.nodes
    produced = {id(o) for n in region for o in n.outputs}
    ext, seen = [], set()
    for n in region:
        for x in n.inputs:
            if x is None or id(x) in produced or id(x) in seen:
                continue
            seen.add(id(x))
            lv = L.vals[id(x)]
            kind = kind_of(x.type.dtype)
            if lv.const is not None and L.is_param(x):
                data = plan.prog.param_data[x.name]
                # the kernel inlines the constant saturated to the working dtype (lower_nodes), as every
                # other param is in the plan template; the reference reads the same number (a mask
                # value of torch.finfo(float64).min, T5's decoder, was compared with 1.8e308)
                ext.append((x, kind, None, saturate(data.double(), const_dtype(plan.opts, x.type.dtype))
                            if kind == "f" else data))
            else:
                ext.append((x, kind, lv.slot if lv.slot is not None else lv.kslot, None))
    shape_idx = [[plan.table.shape(o.type.shape) for o in n.outputs] for n in region]
    if spec.roots is not None:
        every = list(spec.roots) + list(spec.rows or ())
        step.check = GroupCheck(region, ext, [(r.value, r.kind, s) for r, s in zip(every, step.outs)
                                              if r.value is not None], shape_idx, tol, tols,
                                dtype=plan.opts.torch_dtype)
        return step
    step.check = GroupCheck(spec.nodes, ext, [(root.value, root.kind, out)], shape_idx, tol,
                            dtype=plan.opts.torch_dtype)
    return step


# ----------------------------------------------------------------------------- whole programs


_MODS: Dict[str, Any] = {}


def _w8a8(node) -> bool:
    """A quant_linear whose format quantizes its activations at run time (fp8, int8_dyn)."""
    try:
        from ..quant import formats as QF
        return QF.parse(str(node.attrs.get("spec", ""))).activations
    except Exception:  # noqa: BLE001 (an unknown spec is refused by the shape rule)
        return False


def _mod(name: str):
    """A module relative to this package, imported once: the step paths used import statements
    that ran on every call of every step (a relative import statement costs about 0.2 us, the lookup 0.05 us)."""
    m = _MODS.get(name)
    if m is None:
        import importlib
        m = _MODS[name] = importlib.import_module(name, __package__)
    return m


_GRAPHS_MOD: List[Any] = []


def _graphs_module():
    """compiler.graphs, imported once (it imports this module, so not at the top)."""
    if not _GRAPHS_MOD:
        from . import graphs
        _GRAPHS_MOD.append(graphs)
    return _GRAPHS_MOD[0]


def verify_mode(override: Optional[str] = None) -> str:
    """The verification mode: ``off``, ``all`` or ``first``.

    Args:
        override: a mode to parse instead of TRUESTAR_VERIFY ("0", "off", "false", "no" give off;
            "all", "always", "2" give all; anything else first). None reads the environment.
    """
    if override is not None:
        v = str(override).lower()
        return "off" if v in ("0", "off", "false", "no") else ("all" if v in ("all", "always", "2") else "first")
    return kverify.verify_mode()


# A program call read TRUESTAR_VERIFY (twice), TRUESTAR_LUMEN, TRUESTAR_VERIFY_SAMPLE and TRUESTAR_CHECKSUMS
# through os.environ.get, which encodes the name and decodes the value on every read, plus an import
# statement per call in kernel.compiler._call_env: about 15 us of a 0.7 ms CPU decode step on the S7
# host (2026-12-16). On POSIX CPython os.environ keeps its bytes mapping in _data, the mapping get()
# reads, so the raw values of the four names looked up there (the names encoded once) are a key that
# changes with every change made through os.environ; what the call derives from them is memoized by
# that key. Off POSIX the values are read with os.environ.get, the same key.
_ENV_DATA = os.environ._data if (os.name == "posix" and isinstance(getattr(os.environ, "_data", None), dict)) else None
_ENV_NAMES = ("TRUESTAR_VERIFY", "TRUESTAR_LUMEN", "TRUESTAR_VERIFY_SAMPLE", "TRUESTAR_CHECKSUMS")
_ENV_KEYS = tuple(os.environ.encodekey(n) for n in _ENV_NAMES) if _ENV_DATA is not None else _ENV_NAMES
_ENV_MEMO: Dict[tuple, tuple] = {}


def _call_env_state() -> tuple:
    """(the projection mode requested, the verify mode, kernel.compiler._call_env(mode)) for the
    environment as it is now; the same values as reading each variable on this call."""
    d = _ENV_DATA if _ENV_DATA is not None else os.environ
    sig = tuple([d.get(k) for k in _ENV_KEYS])
    hit = _ENV_MEMO.get(sig)
    if hit is None:
        v = os.environ.get("TRUESTAR_VERIFY")
        mode = verify_mode()
        # computed before it is stored: an invalid value raises on every call, as before
        hit = (v is not None and "project" in v and _project_mod().requested(None), mode, K.compiler._call_env(mode))
        if len(_ENV_MEMO) >= 64:
            _ENV_MEMO.clear()
        _ENV_MEMO[sig] = hit
    return hit


def torch_allows_tf32() -> bool:
    """True when PyTorch would run a float32 matmul on CUDA with TF32 right now.

    Reads ``torch.backends.cuda.matmul.fp32_precision`` (torch 2.9 and later), which every way of
    setting the precision updates: ``allow_tf32``, ``fp32_precision`` (matmul or the generic
    ``torch.backends.fp32_precision``) and ``torch.set_float32_matmul_precision`` ("high" and
    "medium" both mean TF32 on CUDA). ``allow_tf32`` itself raises once the two APIs were mixed, so
    it is only the fallback for older torch."""
    from ..tf32flags import TF32_LOCK
    with TF32_LOCK:   # never inside another thread's window of Truestar flipped flags
        getter = getattr(torch._C, "_get_fp32_precision_getter", None)
        if getter is not None:
            try:
                return getter("cuda", "matmul") == "tf32"
            except RuntimeError:
                pass
        try:
            return bool(torch.backends.cuda.matmul.allow_tf32)
        except RuntimeError:
            return False


# per precision variant state of a CompiledProgram that follows PyTorch's TF32 setting
_VARIANT_FIELDS = ("opts", "plan", "_bound", "_clone", "verified", "report", "max_error",
                   "max_region_error", "compile_seconds", "kernel_cache", "recompute_report",
                   "memory_plan_at_compile", "checks")   # checks: the sentinels of the variant


class CompiledProgram:
    """A program compiled for one device and one float precision. Call it with the input tensors.

    With ``opts.allow_tf32`` None the program follows PyTorch's float32 matmul precision
    (torch_allows_tf32) at every call, like eager PyTorch: a call made under the other setting runs,
    and on its first use compiles and verifies, the variant built for it. Each variant is checked
    against float64 with its own tolerance. ``follows_tf32`` says which mode is on.

    With ``opts.deterministic`` None the program follows ``torch.are_deterministic_algorithms_enabled()``
    the same way: deterministic variants never split K, so a contraction's result does not depend on
    the batch size (``follows_deterministic``).

    Args:
        prog: the IR program to compile.
        opts: the compiler Options (device, dtype, TF32, determinism and the rest).
        verify: None (default, follows TRUESTAR_VERIFY), "all", "off" or "project" (the first call
            checks with the opt in projection prefilter and later calls checked, docs/GEMM_VERIFY.md).
        allow_fallback: True (default); False refuses programs that need the fallback path.
        memory_budget: a size in bytes or a string such as "6 GiB", None (default) for no budget, or
            "min" with recompute=True and memory_dims: the lowest peak the greedy pass reaches there.
        memory_dims: symbol values the memory is planned at, a dict, or None (default).
        recompute: False (default), True, "mincut", "offload" or "mincut+offload".
    Example:
        import torch
        from truestar import compiler, ir

        b = ir.Builder("affine")
        x = b.input("x", torch.float32, ("B", 4))
        w = b.param("w", torch.ones(3, 4))
        cp = compiler.compile_program(b.build([b.op("relu", b.op("linear", x, w, None))]), "cpu", "float32")
        assert isinstance(cp, compiler.CompiledProgram)
        for batch in (1, 5):
            (y,) = cp([torch.ones(batch, 4)])
            assert torch.equal(y, torch.full((batch, 3), 4.0))
        print(y.shape)
    """

    def __init__(self, prog: Program, opts: Options, verify: Optional[str] = None,
                 allow_fallback: bool = True, memory_budget=None, memory_dims: Optional[Dict[str, int]] = None,
                 recompute=False):
        from . import memory as M
        # memory_budget="min" (with recompute=True): the budget is the lowest peak the greedy pass
        # reaches, fixed at compile time at memory_dims (docs/MEMORY.md, The lowest peak)
        self.memory_budget_min = isinstance(memory_budget, str) and memory_budget.strip().lower() == "min"
        if self.memory_budget_min:
            if recompute not in (True, "greedy"):
                raise ValueError("[TS1823] memory_budget='min' needs recompute=True (the greedy pass): it is the "
                                 "lowest peak that pass reaches")
            if memory_dims is None:
                raise ValueError("[TS1826] memory_budget='min' needs memory_dims: the lowest peak is planned at "
                                 "the symbol values given there")
            memory_budget = 0
        self.memory_budget = None if memory_budget is None else M.parse_bytes(memory_budget)
        self.memory_dims = None if memory_dims is None else {str(k): int(v) for k, v in memory_dims.items()}
        # recompute: False, True or "greedy" (recompute.py), "mincut", "offload", "mincut+offload" (mincut_offload.py)
        if recompute is True:
            recompute = "greedy"
        if recompute not in (False, None, "greedy", "mincut", "offload", "mincut+offload"):
            raise ValueError(f"[TS1823] recompute={recompute!r}: True (greedy), 'greedy', 'mincut', 'offload' or "
                             "'mincut+offload'")
        self.recompute = recompute or False
        if recompute and self.memory_budget is None:
            raise ValueError("[TS1823] recompute=True needs a memory_budget: recomputation recomputes values only "
                             "until the planned peak fits the budget")
        # attention_lse and row_outputs stay as they are: a program with recompute= is the same
        # program as without it, so its outputs are bitwise equal to that program's (docs/MEMORY.md).
        # Turning the log sum exp output off here made the backward compute it itself, with other
        # bits (26 of 39 gradients of a small LM step, 2026-11-29); the recompute passes rerun a
        # kernel with several outputs whole instead.
        from ..ir.custom_grad import inline_custom_grad
        prog = inline_custom_grad(prog)  # a user gradient only matters to autodiff; run the primal
        if (opts.device == "cuda" and opts.dtype in ("bfloat16", "float16") and not opts.platform
                and not opts.portable_tensor_cores and not opts.same_bits and not opts.policy_invariant):
            # sibling linears of a decode step as one product and views, the same bits (ir/sibling_linear.py)
            from ..ir.sibling_linear import fuse_sibling_linears
            prog = fuse_sibling_linears(prog)
        self.program = prog
        self.verify = verify
        self.allow_fallback = allow_fallback
        self.table = DimTable(list(prog.symbols))
        self._kinds = [kind_of(v.type.dtype) for v in prog.inputs]
        from .lower import input_storage_dtypes
        self._in_dtypes = [d if k == "f" else None for d, k in zip(input_storage_dtypes(prog, opts), self._kinds)]
        self._end_to_end_seconds = 0.0
        self.calls = 0
        self.derived_unavailable = False  # the derivation could not run: the fixed bar was the verdict
        self.derived_accepts: List[Dict[str, Any]] = []   # outputs over the fixed bar, within the derived bound
        # "noise" / "derived" / "bar" / "auto": how the end to end check judges (compile_program)
        self.end_to_end = "auto"
        self._writes_state = False  # this call passes update= or donate=True (end_to_end="auto" is strict)
        self.noise_bounds: List[Dict[str, Any]] = []   # the noise verdict: each float output's numbers
        self.near_ties: List[Dict[str, Any]] = []      # decisions adjudicated as near ties (TS783)
        # automatic CUDA graph replay (docs/COMPILER.md, Automatic graphs): from the second ordinary
        # call at a signature, the call is replayed from a graph recorded after a verified call and
        # checked bitwise against it; compile_program(graphs="off") or TRUESTAR_GRAPHS=off opts out
        self.auto_graphs = os.environ.get("TRUESTAR_GRAPHS", "auto").strip().lower() not in ("off", "0", "no", "false")
        self._autos: Dict[tuple, Any] = {}     # update spec -> GraphedProgram
        self._auto_seen: Dict[tuple, int] = {}
        self._auto_off: Dict[tuple, str] = {}
        self._in_auto = False
        self.follows_tf32 = opts.allow_tf32 is None
        self.follows_deterministic = opts.deterministic is None
        self._tf32_matters = opts.device == "cuda" and opts.dtype == "float32"
        # a pinned precision must give the same bits whatever PyTorch says, so only a program that
        # follows PyTorch's setting may use cuBLAS (which always runs in PyTorch's current precision)
        opts = replace(opts, cublas=self.follows_tf32, **self._wanted(opts))
        self._variants: Dict[Tuple[bool, bool], Dict[str, Any]] = {}
        self.compile_cache: Dict[str, Any] = {"verify": "not run"}   # what the first call took from truestar.compile_cache
        # a program image of this program may answer the first call (compiler/image.py): the plan is
        # then built only if something needs it (another signature, a refused receipt, .plan read)
        self._image = None
        self._image_rec = None
        if not self._defer_build(opts):
            self._build(opts)

    _LAZY = frozenset(("plan", "report", "_clone"))

    def __getattr__(self, name):
        # only reached for attributes not set: the plan of a deferred build (_defer_build)
        if name in CompiledProgram._LAZY and self.__dict__.get("_deferred"):
            self._finish_build()
            return self.__dict__[name]
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def _defer_build(self, opts: Options) -> bool:
        """True (the plan build waits) when this program, its options and the stack have a program image
        directory (compiler/image.py); the first call then tries the image before building."""
        if opts.device != "cuda" or self.memory_budget is not None or self.recompute or opts.checks:
            return False
        from . import image as IM
        if not IM.enabled():
            return False
        try:
            pk = IM.program_key(self, opts)
        except Exception:  # noqa: BLE001 (a program the serializer refuses has no image)
            return False
        if pk is None or not (IM.images_dir() / pk).is_dir():
            return False
        self.opts = opts
        self._image_pkey = pk
        self._deferred = True
        self._bound = {}
        self.verified = False
        self.max_error = 0.0
        self.mixed_bounds = []
        self.max_region_error = 0.0
        self.end_to_end_device = None
        self.conditioning = []
        self.compile_seconds = 0.0
        self.kernel_cache = {"memory_hits": 0, "disk_hits": 0, "misses": 0}
        self.checks = None
        self.recompute_report = []
        self.memory_plan_at_compile = None
        STATS["programs"] += 1
        return True

    def _finish_build(self) -> None:
        """Build the plan of a deferred compile, keeping what the calls so far established."""
        keep = {f: self.__dict__[f] for f in ("verified", "max_error", "max_region_error", "end_to_end_device",
                                              "conditioning", "mixed_bounds")}
        self._deferred = False
        self._image = None
        STATS["programs"] -= 1        # _build counts it
        self._build(self.opts)
        self.__dict__.update(keep)
        if self.verified:
            self.plan.checked = True
            if self._image_rec is not None:
                self._restore_step_errors(self._image_rec.get("step_errors"))

    def _build(self, opts: Options) -> None:
        t0 = time.perf_counter()
        before = (K.stats.memory_hits, K.stats.disk_hits, K.stats.misses)
        prog = self.program
        self.opts = opts
        self.plan = build_plan(prog, opts, self.table, prog.name)
        if self.memory_budget is not None:    # a memory budget: the small head workspace, the same bits
            _low_memory_steps(self.plan)
        self._bound: Dict[Tuple, Runtime] = {}
        self._clone = any(self.plan.alias_out)
        self.verified = False
        self.max_error = 0.0            # end to end, against the float64 reference, on the first inputs
        self.mixed_bounds: List[Any] = []   # mixed=True: per output declared precision bars (_mixed_bars)
        self.max_region_error = 0.0     # largest error of one region against its own reference
        self.end_to_end_device = None   # where the last end to end reference ran ("record": none ran,
                                        # the call was accepted from a compile cache record)
        # outputs accepted end to end with accept_ill_conditioned=True (TS782, docs/COMPILER.md
        # Verification): an independent float32 evaluation is as far from float64
        self.conditioning: List[Dict[str, Any]] = []
        self.compile_seconds = time.perf_counter() - t0
        after = (K.stats.memory_hits, K.stats.disk_hits, K.stats.misses)
        self.kernel_cache = {"memory_hits": after[0] - before[0], "disk_hits": after[1] - before[1],
                             "misses": after[2] - before[2]}
        STATS["programs"] += 1
        self.checks = None
        if opts.checks:
            from .checks import ProgramChecks, arm_inf
            if "inf" in opts.checks:
                arm_inf(self.plan, opts.checks, opts)
            self.checks = ProgramChecks(self, opts.checks)
        from .report import CompileReport
        self.report = CompileReport.from_program(self)
        if not self.allow_fallback and self.report.fallbacks:
            ops = [f["ops"][0] for f in self.report.fallbacks]
            raise FallbackNotAllowed(
                f"[TS2163] {prog.name} needs the float64 fallback path for {len(ops)} step(s) and "
                f"allow_fallback=False refuses it (ops: {', '.join(dict.fromkeys(ops))}): "
                + "; ".join(f"{f['ops'][0]} {f['name']} ({f['reason']})" for f in self.report.fallbacks), ops)
        # memory, per variant: the budget is checked now when the symbol values to plan for are known
        # (memory_dims, else the largest declared value of every symbol), else at the first call with a
        # new shape; either way before anything of this variant is launched
        from . import memory as M
        self.recompute_report: List[Dict[str, Any]] = []
        self.memory_plan_at_compile = None
        if self.memory_budget is not None:
            dims = self.memory_dims
            if dims is None:
                try:
                    dims = M.max_dims(self)
                except ValueError:
                    dims = None       # an unbounded symbol: checked at the first call of each new shape
            if dims is not None:
                if self.recompute == "greedy":
                    from .recompute import apply_recompute
                    self.recompute_report = apply_recompute(self, self.memory_budget, dims,
                                                            floor=self.memory_budget_min)
                    if self.memory_budget_min:     # run to the floor, then that total is the budget
                        self.memory_budget = M.plan_memory(self, dims).total_bytes
                elif self.recompute:
                    from .mincut_offload import apply_recompute_plan
                    self.recompute_report = apply_recompute_plan(self, self.memory_budget, dims, self.recompute)
                if self.recompute:
                    self.report = CompileReport.from_program(self)
                self.memory_plan_at_compile = M.check_budget(self, self.memory_budget, dims)
            elif self.recompute:
                raise ValueError(f"[TS1826] recompute=True needs the symbol values to plan for: pass memory_dims= "
                                 f"(symbols {', '.join(self.table.symbols)} have no upper bound)")

    def memory_plan(self, dims_or_inputs=None, donate: bool = False, rounding: bool = True):
        """The planned device memory of one call (compiler.memory.MemoryPlan), before any launch.
        ``dims_or_inputs``: symbol values ({"B": 64}) or the input tensors; None plans at the largest
        declared value of every symbol.

        Args:
            dims_or_inputs: symbol values such as {"B": 64}, or the input tensors; None (default) plans at the largest
                declared value of every symbol.
            donate: True plans a call that donates its inputs (default False).
            rounding: True (default) rounds each allocation the way the allocator does.

        Returns:
            The MemoryPlan of one call.
        """
        from .memory import plan_memory
        return plan_memory(self, dims_or_inputs, donate, rounding)

    def _wanted(self, opts: Options) -> Dict[str, bool]:
        """The settings PyTorch asks for right now, for the options that follow it."""
        out = {}
        if self.follows_tf32:
            out["allow_tf32"] = self._tf32_matters and torch_allows_tf32()
        if self.follows_deterministic:
            out["deterministic"] = torch.are_deterministic_algorithms_enabled()
        return out

    def _switch(self, want: Dict[str, bool]) -> None:
        """Make the variant for these settings current, compiling it on first use."""
        key = lambda o: (bool(o.allow_tf32), bool(o.deterministic))  # noqa: E731
        if self.checks is not None and self.checks.pending:
            self._poll_checks(True)       # deferred sentinel reads of this variant, before leaving it
        self._variants[key(self.opts)] = {f: getattr(self, f) for f in _VARIANT_FIELDS}
        opts = replace(self.opts, **want)
        saved = self._variants.get(key(opts))
        if saved is None:
            self._build(opts)
        else:
            for f, v in saved.items():
                setattr(self, f, v)

    # ---- calls
    def _bind(self, inputs, key) -> Runtime:
        bindings = iref.bind_symbols(self.program, inputs)
        values = tuple(int(bindings[symbol(s)]) for s in self.table.symbols)
        if self.memory_budget is not None:       # before the first launch at this shape
            from .memory import check_budget
            check_budget(self, self.memory_budget, dict(zip(self.table.symbols, values)))
        rt = Runtime(self.table, values, "off", self.opts)
        self._bound[key] = rt
        return rt

    binds_symbols = True   # the front end may skip its own per call shape check (see bind)

    AUTO_GRAPHS_MAX = 8      # graphs kept per program; further signatures run as ordinary calls

    def _auto_call(self, inputs, update=None) -> Optional[List[torch.Tensor]]:
        """Outputs replayed from this signature's CUDA graph, or None for an ordinary call: the first
        call at a signature, a signature whose recording was refused (a step that syncs with the host,
        such as a random op reading its key, a replay that was not bitwise equal: TS800, TS801), a
        program that checks every call (TRUESTAR_VERIFY=all, TRUESTAR_CHECKSUMS on), one compiled with ``memory_budget`` or
        ``recompute`` or with ``sentinel_read="deferred"``, an input that is not a CUDA tensor, or
        more than AUTO_GRAPHS_MAX signatures. ``auto_graph_refusals`` says why a signature was not.

        With ``update`` (a training step updating its parameters and optimizer state in place) the
        updated inputs are bound by address, as ``graphed(update=)`` binds them: a training loop passes
        the same state tensors every step. The recording is checked bitwise against the ordinary call,
        the updated inputs included (TS801); a later call with other tensors for them gets TS802 from
        the graph before anything is written, and that signature runs as ordinary calls from then on."""
        G = _graphs_module()            # (imported once, not on every call)
        if G._call_verify_mode(self.verify) == "all":
            return None
        if G._getenv("TRUESTAR_CHECKSUMS") not in G._NO_CHECKSUMS:
            return None                  # every call's outputs are checked (kernel/checksums.py)
        # a graph keeps its own memory pool for the call's working set: a program compiled under a
        # memory budget or with recompute stays on its planned memory; a deferred sentinel read is
        # the ordinary call's own schedule
        if self.memory_budget is not None or self.recompute or self.opts.sentinel_read == "deferred":
            return None
        # (shape, dtype, device index): this runs on every call, so no torch.device objects; one
        # pass over the inputs checks them and builds it
        sig = []
        for t in inputs:
            if not isinstance(t, torch.Tensor) or not t.is_cuda:
                return None
            sig.append((t.shape, t.dtype, t.get_device()))
        want = self._wanted(self.opts) if (self.follows_tf32 or self.follows_deterministic) else {}
        spec = tuple(sorted((int(i), int(j)) for i, j in dict(update).items())) if update else ()
        key = (tuple(sorted(want.items())), tuple(sig), spec)
        if key in self._auto_off:
            return None
        seen = self._auto_seen.get(key, 0)
        self._auto_seen[key] = seen + 1
        if seen == 0:
            return None                  # the first call is the ordinary verified call
        if seen == 1:
            reads = self.host_reads()
            if reads:                    # never start a recording that a host read would break
                self._auto_off[key] = _host_read_refusal(self.program.name, reads)
                return None
        if seen == 1 and self.AUTO_GRAPHS_POOL_MB is not None:
            big = self._auto_too_big(inputs)
            if big:
                self._auto_off[key] = big
                return None
        gp = self._autos.get(spec)
        if gp is None:
            gp = self._autos[spec] = G.GraphedProgram(self, update=dict(spec) or None)
        # a signature already recorded, with the precision variant it was recorded in current: its
        # recording replays directly (GraphedProgram.__call__ would make these same checks again)
        e = None
        if not want or all(getattr(self.opts, k) == v for k, v in want.items()):
            e = gp._entries.get((bool(self.opts.allow_tf32), bool(self.opts.deterministic), key[1]))
        if e is None:
            held = sum(len(g._entries) for g in self._autos.values())
            if held >= self.AUTO_GRAPHS_MAX and not any(k[2] == key[1] for k in gp._entries):
                self._auto_off[key] = f"more than {self.AUTO_GRAPHS_MAX} signatures"
                return None
        self._in_auto = True
        try:
            if e is not None:
                return gp._replay(e, list(inputs))
            return gp(list(inputs))
        except (G.CaptureError, G.CaptureMismatchError, G.HostSyncError, G.BucketError) as e:
            self._auto_off[key] = str(e).splitlines()[0][:200]
            outs = getattr(e, "ordinary_outputs", None)
            return outs
        except Exception as e:
            # another failure while recording: the ordinary call before it succeeded and its writes
            # were put back, so give its outputs and keep this signature on ordinary calls
            outs = getattr(e, "ordinary_outputs", None)
            if outs is None:
                raise
            self._auto_off[key] = f"recording failed: {type(e).__name__}: {str(e).splitlines()[0][:160] if str(e) else ''}"
            return outs
        finally:
            self._in_auto = False

    def host_reads(self) -> List[str]:
        """The steps of this program that read a device value on the host on every run (``host_reads``
        of its plan), computed once. A program with any runs as ordinary calls instead of an automatic
        CUDA graph, and ``graphed()`` refuses it (TS800)."""
        got = self.__dict__.get("_host_reads")
        if got is None:
            got = self._host_reads = host_reads(self.plan, self.opts)
        return got

    AUTO_GRAPHS_POOL_MB = 1024   # a call whose planned working set is larger stays on ordinary calls

    def _auto_too_big(self, inputs) -> Optional[str]:
        """Why this signature is not recorded, or None. A recording keeps the call's whole working set
        in the graph's own memory pool, beside what the ordinary calls use, and a step that updates its
        state in place also copies that state while it records and for every output slot. A call that
        large is made of long kernels, so a replay saves a few microseconds per launch and nothing
        else: 124M GPT training step (2 blocks, batch 2 x 1024, RTX 5070 Ti) 103 ms graphed against
        99 ms plain, steady peak 7966 MB against 2682 MB; on the 8 GB RTX 5060 the graphed step spilled
        into host memory (4.8 s a step at 4 blocks, torch 0.73 s)."""
        try:
            peak = self.memory_plan(list(inputs)).peak_bytes
        except Exception:  # noqa: BLE001 - no plan, no reason to refuse: record as before
            return None
        if peak > self.AUTO_GRAPHS_POOL_MB * 2**20:
            return (f"working set {peak / 2**20:.0f} MB > {self.AUTO_GRAPHS_POOL_MB} MB: a graph would hold "
                    "a second one for a call of long kernels")
        return None

    @property
    def auto_graph_refusals(self) -> Dict[tuple, str]:
        """The call signatures that stay on ordinary calls instead of an automatic graph, each with the reason."""
        return dict(self._auto_off)

    @property
    def auto_graph_replays(self) -> int:
        """The number of calls served by replaying an automatic graph, summed over all graphs."""
        return sum(g.replays for g in self._autos.values())

    @property
    def _auto(self):
        """The automatic graphs of calls without ``update`` (None before the first one)."""
        return self._autos.get(())

    def bind(self, inputs: Sequence[torch.Tensor]) -> None:
        """Check input shapes against the declared types. Raises ShapeError; costs a dict lookup
        once a shape has been seen.

        Args:
            inputs: the input tensors whose shapes are checked against the declared types.

        Returns:
            None.

        Raises:
            ShapeError: a shape disagrees with the declared type.
        """
        key = tuple([t.shape for t in inputs])
        if key not in self._bound:
            self._bind(inputs, key)

    accepts_on_output = True

    def __call__(self, inputs: Sequence[torch.Tensor], donate: bool = False,
                 update: Optional[Dict[int, int]] = None, on_output=None) -> List[torch.Tensor]:
        """``on_output(j, tensor)``: called once per output, as soon as the launch loop has issued the
        step that finishes output j (a data parallel step starts a gradient bucket's sum there, while
        the rest of the backward pass is still being launched). A call with it is never replayed from
        an automatic CUDA graph (a replay has no launch loop to call it from); outputs a path does not
        report early (the verified first call, the profiler) are reported when the call returns."""
        _progress.tick()        # a parallel job's first step meeting reads it (truestar.progress)
        if on_output is None:
            if not self._has_debug_print:
                return self._call(inputs, donate, update)
            from ..frontend import debug
            with debug.muted():   # only the steps that produce the caller's values print (HostStep.run)
                return self._call(inputs, donate, update)
        seen = [False] * len(self.program.outputs)

        def once(j, t):
            if not seen[j]:
                seen[j] = True
                on_output(j, t)
        self._hook = once
        try:
            if not self._has_debug_print:
                outs = self._call(inputs, donate, update)
            else:
                from ..frontend import debug
                with debug.muted():
                    outs = self._call(inputs, donate, update)
        finally:
            self._hook = None
        for j, t in enumerate(outs):
            if not seen[j]:
                on_output(j, t)
        return outs

    @property
    def _has_debug_print(self) -> bool:
        h = self.__dict__.get("_debug_print_cached")
        if h is None:
            def walk(p):
                return any(n.op == "debug_print" or any(isinstance(a, Program) and walk(a) for a in n.attrs.values())
                           for n in p.nodes)
            h = self.__dict__["_debug_print_cached"] = walk(self.program)
        return h

    def _call(self, inputs: Sequence[torch.Tensor], donate: bool = False,
              update: Optional[Dict[int, int]] = None) -> List[torch.Tensor]:
        """Run the program. ``donate=True`` hands the input tensors over: they are taken out of the
        ``inputs`` list, and a kernel may write its result into a dead input's buffer. An input the
        caller still references elsewhere is detected (reference counts) and never written over.

        ``update={i: j}``: input ``i`` is updated in place to hold output ``j`` (a KV cache written
        at new positions), and output ``j`` comes back as that same tensor. When the step producing
        output ``j`` can write into input ``i`` (``index_copy`` of it, or an elementwise kernel, and
        nothing reads input ``i`` afterwards) it does, else output ``j`` is copied into it at the end;
        ``last_update_inplace`` says which. Input ``i`` must be a contiguous tensor on the executor's
        device in its precision. The first call's checks compare against the input as it was."""
        if self.__dict__.get("_deferred") or self.__dict__.get("_image") is not None:
            outs = self._image_call(inputs, donate, update)
            if outs is not None:
                return outs
        hook = getattr(self, "_hook", None)
        # a CPU program without its own verify setting reads the environment once (_call_env_state)
        envs = _call_env_state() if self.verify is None and self.opts.device == "cpu" else None
        if envs is not None:
            project = envs[0]
        else:
            project = _project_mod().requested(self.verify) if self._project_env() else False
        if (self.auto_graphs and not self._in_auto and not donate and hook is None
                and self.opts.device == "cuda" and not project):
            outs = self._auto_call(inputs, update)
            if outs is not None:
                return outs
        upd = self._update_spec(inputs, update, donate)
        self._writes_state = bool(upd) or bool(donate)
        if self.follows_tf32 or self.follows_deterministic:
            want = self._wanted(self.opts)
            if any(getattr(self.opts, k) != v for k, v in want.items()):
                self._switch(want)
        key = tuple([t.shape for t in inputs])
        rt = self._bound.get(key)
        if rt is None:
            rt = self._bind(inputs, key)
        opts = self.opts
        dev, dt = opts.torch_device, opts.torch_dtype
        if dev.type != "mps":
            # kverify.to_device without its call and its torch.device per input (it differs only
            # when MPS is on either side of the copy)
            # An input already on the device in its dtype is taken as it is: Tensor.to returns the
            # same tensor then, and the test costs a third of the call (a training step passes its
            # parameters and optimizer state, about 20 tensors)
            args = [t if (t.__class__ is torch.Tensor and t.dtype is idt and t.device == dev) else
                    (t.to(dev, idt) if t.device.type != "mps" and idt is not None else kverify.to_device(t, dev, idt))
                    if k == "f"
                    # an integer input already on the device: Tensor.to(dev) would return it (2 to 3 us)
                    else (t if (t.__class__ is torch.Tensor and t.device == dev) else t.to(dev))
                    for t, k, idt in zip(inputs, self._kinds, self._in_dtypes)]
        else:
            args = [kverify.to_device(t, dev, idt) if k == "f" else t.to(dev)
                    for t, k, idt in zip(inputs, self._kinds, self._in_dtypes)]
        mode = verify_mode(self.verify) if envs is None else envs[1]
        rt.mode = mode
        rt.project = project and mode == "first"
        rt.tight = self._writes_state
        self.calls += 1
        rt.pending, rt.checked = [], {}
        verifying = not (mode == "off" or (mode == "first" and self.verified))
        # a verified call may run the plan more than once (a cache candidate, a locate run): its
        # outputs are reported when it returns, never from inside one of those runs
        rt.on_output = None if verifying else hook
        rt.update = update_targets(self.plan, upd)
        targets = {i: inputs[i] for i in upd}
        if upd and verifying:      # the end to end check reads the inputs as they were before the writes
            # Kept on the GPU only when they fit beside the program by the rule of the checks
            # (gpu_room, strict for a state writing call); else on the host, the same values. A
            # training step's parameters and optimizer state were cloned whole on the GPU: three
            # times the parameters above an AdamW step whose eager peak is one gradient set
            # (2026-11-30, tests/test_memory_rows.py).
            nbytes = sum(int(inputs[i].numel()) * inputs[i].element_size() for i in upd
                         if isinstance(inputs[i], torch.Tensor))
            on_gpu = any(isinstance(inputs[i], torch.Tensor) and inputs[i].device.type == "cuda" for i in upd)
            host = on_gpu and not gpu_room(nbytes, opts.torch_device, rt.tight)
            if host:
                kverify.commit_guard(nbytes)
            inputs = [(t.detach().to("cpu", copy=True) if host else t.detach().clone()) if i in upd else t
                      for i, t in enumerate(inputs)]
        if donate:
            if not isinstance(inputs, list):
                raise TypeError("[TS1827] donate=True needs the inputs as a list: the executor takes the tensors out of it")
            refs = [t.detach().clone() for t in inputs] if verifying else None   # for the end to end check
            inputs.clear()
            inputs = refs
        chk = self.checks
        if chk is not None:
            if chk.pending:
                self._poll_checks(False)
            rt.chk = chk
            chk.begin(rt, args)
            if donate:          # a locate run needs the inputs again: keep this call's own references
                args = list(args)
        room = kverify.set_gpu_room((lambda nbytes, device, _t=rt.tight: gpu_room(nbytes, device, _t))
                                    if verifying and self.opts.device == "cuda" else None)
        anchor = room_anchor(dev) if verifying and self.opts.device == "cuda" else None
        if anchor is not None:
            anchor.__enter__()
        # the kernel layer's verify mode is the environment's (the program's only without an
        # override); set here, so the finally below always clears it
        rt.kenv = K.compiler._call_env(mode if self.verify is None else None) if envs is None else envs[2]
        try:
            if not verifying:
                if chk is not None and self.opts.sentinel_read == "deferred":
                    outs = self.plan.run(list(args), rt, own=donate)
                    chk.defer(args, self.calls)
                else:
                    outs = self.plan.run(list(args) if chk is not None else args, rt, own=donate)
                    self._read_checks(args, rt)
                rt.raise_pending()
            else:
                outs = self._first_call(inputs, args, rt, donate, upd, mode)
                if K.compiler.folded_later():
                    # folded tile checks a launch had no GPU room for: now, under the same
                    # room rule, against the peak the whole call reached (kernel.compiler.settle_folded)
                    K.compiler.settle_folded()
        finally:
            kverify.set_gpu_room(room)
            if anchor is not None:
                anchor.__exit__(None, None, None)
                release_check_workspaces()
            rt.chk = None
            rt.kenv = None
            rt.on_output = None
            rt.update = {}
            rt.project = False          # set per call: a graph recording or replay never projects
        if self._clone:
            outs = [o if (a and j in upd.values()) else (o.clone() if a else o)
                    for j, (o, a) in enumerate(zip(outs, self.plan.alias_out))]
        if upd:
            inplace = True
            for i, j in upd.items():
                t, o = targets[i], outs[j]
                if tuple(o.shape) != tuple(t.shape):
                    raise ValueError(f"[TS1827] update: output {j} has shape {tuple(o.shape)}, input {i} {tuple(t.shape)}")
                if o.data_ptr() != t.data_ptr():
                    t.copy_(o)
                    inplace = False
                outs[j] = t
            self.last_update_inplace = inplace
        return outs

    def graphed(self, static: Sequence[int] = (), update: Optional[Dict[int, int]] = None, outputs: str = "ring",
                adopt: bool = True):
        """This program replayed from CUDA graphs, one per input signature, each recorded after the
        ordinary verified first call at that signature (compiler.graphs.GraphedProgram).

        Args:
            static: the indices of inputs that keep their addresses between calls (default none).
            update: a dict that maps an input index to the output index that is written into it in place, or None
                (default).
            outputs: how the outputs are held, "ring" by default.
            adopt: True (default) lets the graphed program adopt tensors the caller passes.

        Returns:
            A GraphedProgram that replays this program from CUDA graphs, one per input signature.
        """
        from .graphs import GraphedProgram
        return GraphedProgram(self, static, update, outputs, adopt)

    def _update_spec(self, inputs, update, donate) -> Dict[int, int]:
        if not update:
            return {}
        if donate:
            raise ValueError("[TS1827] update= and donate=True cannot be combined: update names the inputs written in place")
        upd = {int(i): int(j) for i, j in dict(update).items()}
        outs = self.program.outputs
        if len(set(upd.values())) != len(upd):
            raise ValueError(f"[TS1827] update={update}: two inputs cannot hold the same output")
        for i, j in upd.items():
            if not 0 <= i < len(inputs) or not 0 <= j < len(outs):
                raise ValueError(f"[TS1827] update={update}: the program has {len(inputs)} inputs and {len(outs)} outputs")
            t = inputs[i]
            want = tuple(int(d) for d in t.shape) if isinstance(t, torch.Tensor) else None
            dev = self.opts.torch_device
            if (not isinstance(t, torch.Tensor) or t.device.type != dev.type
                    or (dev.index is not None and t.device.index != dev.index)
                    or (self._kinds[i] == "f" and t.dtype != self._in_dtypes[i]) or not t.is_contiguous()):
                raise TypeError(f"[TS1827] update={update}: input {i} must be a contiguous tensor on {self.opts.torch_device} "
                                f"in {self.opts.dtype}, got {getattr(t, 'dtype', type(t))} on {getattr(t, 'device', '-')}")
            if outs[j].type.dtype != self.program.inputs[i].type.dtype or want is None:
                raise TypeError(f"[TS1827] update={update}: output {j} and input {i} have different dtypes")
        return upd

    def _end_to_end_device(self, outs, rt) -> Optional[torch.device]:
        """The end to end reference runs on the GPU when a region check of this call did (the
        program is big enough to gain), or for every CUDA program with TRUESTAR_VERIFY_DEVICE=gpu."""
        if self.opts.device != "cuda":
            return None
        like = next((o for o in outs if isinstance(o, torch.Tensor) and o.device.type == "cuda"), None)
        if like is None:
            return None
        mode = kverify.verify_device()
        if mode == "gpu" or (mode == "auto" and rt.stats["gpu_checks"] > 0):
            return like.device
        return None

    def _read_checks(self, args, rt) -> None:
        """Compiled in checks: one host read of every flag; on a hit, the locate run raises
        SentinelError naming the op, its line and the first offending element."""
        chk = rt.chk
        if chk is None or not chk.fired():
            return
        self._locate(args, rt, "")

    def _poll_checks(self, block: bool) -> None:
        """sentinel_read="deferred": read the flags of earlier calls that have finished on the GPU (all of
        them with block) and raise for the first that fired."""
        chk = self.checks
        hit = chk.poll(block)
        if hit is None:
            return
        args, call = hit
        chk.pending.clear()
        key = tuple([t.shape for t in args])
        rt = self._bound.get(key) or self._bind(args, key)
        rt.chk = chk
        try:
            self._locate(args, rt, f" (deferred read: the flags of call {call} were read at call {self.calls})")
        finally:
            rt.chk = None

    def read_sentinels(self) -> None:
        """With sentinel_read="deferred": wait for every pending call and raise SentinelError if one fired."""
        if self.checks is not None:
            self._poll_checks(True)

    def _locate(self, args, rt, note: str) -> None:
        chk = rt.chk
        chk.note = note
        rt.pending, rt.checked = [], {}
        saved, saved_kenv = rt.mode, rt.kenv
        rt.mode = "off"
        rt.kenv = None          # the locate run's launches read the environment set here
        env_verify = os.environ.get("TRUESTAR_VERIFY")
        os.environ["TRUESTAR_VERIFY"] = "0"   # the kernel layer's own check: off for the locate run
        try:
            chk.locate(self.plan, args, rt)
        finally:
            rt.mode, rt.kenv = saved, saved_kenv
            if env_verify is None:
                os.environ.pop("TRUESTAR_VERIFY", None)
            else:
                os.environ["TRUESTAR_VERIFY"] = env_verify
        if not chk.kernel_fired:
            return      # a conservative trigger of a torch step (a sum that overflowed): nothing is bad
        from .checks import SentinelError
        raise SentinelError(f"truestar check: a compiled in check fired in {self.program.name!r} but did not fire "
                         f"again when the call was repeated step by step (a nondeterministic value?). The results "
                         f"of this call were not returned.", check="nan", program=self.program.name)

    def _first_call(self, inputs, args, rt, own: bool, upd: Dict[int, int], mode: str) -> List[torch.Tensor]:
        """A verified call, through the persistent compile cache (truestar.compile_cache).

        The check runs on the first ever call per exact key (owner decision 2026-12-10): a record
        of another process whose check receipt holds (compile_cache.receipt_refusal: sealed, the
        same program, GPU model, driver and stack) stands for the check when this call, run
        without the checks, launches the receipt's kernel binaries (by sha256) and returns the
        recorded output bits (or the canary's for a signature keyed record): TS1356,
        ``compile_cache["verify"] == "reused"`` with the receipt's key and date. A receipt whose
        seal fails is refused (TS1357) and the call is checked and recorded again; any other
        difference is TS1354 and the record is rewritten after a full check. With
        TRUESTAR_RECHECK=1 a record of another process never stands for this call: the call is
        verified against float64, then compared with the record: equal is TS1355
        (``"rechecked"``), different is TS1354 and the record is rewritten. A record this process
        has verified itself (another compile of the same program in this process) is accepted as
        before, on the same binaries and output bits (TS1350)."""
        from .. import compile_cache as CC
        key, keyed = None, "inputs"
        # a call verified under the projection mode is never recorded: a record stands for the default checks
        if mode == "first" and not own and rt.chk is None and not self.memory_budget and not rt.project:
            try:
                if CC.keying() == "signature" and CC.canary_ok(self.program, args, self._kinds):
                    keyed = "signature"
                key = CC.verify_key(self, inputs, upd, mode, keyed)
            except Exception:   # noqa: BLE001 (a program the serializer refuses is not cached)
                key = None
        self.compile_cache = {"verify": "off" if key is None else "miss", "key": key, "keyed": keyed}
        recheck = None
        if key is not None:
            got = CC.load_sealed(key)
            rec, sealed = (None, False) if got is None else got
            if rec is not None and rec.get("keyed", "inputs") == keyed:
                replay = CC.checked_here(key)
                if not replay:
                    why = CC.receipt_refusal(rec, sealed, CC.environment(self.opts.device),
                                             CC.program_hash(self.program))
                    if why is None:
                        replay = True          # the receipt stands, if the run reproduces it
                    elif CC.recheck_forced():
                        recheck = rec          # verified below, then compared (TS1355)
                    else:
                        if rec.get("receipt") is not None:
                            CC.receipt_warn(why, key)
                        rec = None             # checked below as if there were no record, then rewritten
                if replay:
                    outs = self._replay_verified(rec, inputs, args, rt)
                    if outs is not None:
                        if not CC.checked_here(key):
                            CC.mark_checked(key)
                            r = rec["receipt"]
                            CC.stats.hits -= 1     # (_accept_record counted it as a hit)
                            CC.stats.reused += 1
                            self.compile_cache.update(verify="reused", code="TS1356",
                                                      receipt={"key": key, "date": r.get("date"),
                                                               "binaries": len(r.get("binaries") or ())})
                            # a process that reused a receipt writes the image a later one maps
                            self._record_image(key, args, upd, rt, keyed, rec.get("kernels"), r.get("binaries") or ())
                        return outs
                    if keyed == "inputs":  # rerun from the inputs as they were before the replay wrote any
                        opts = self.opts
                        replayed, args = args, []
                        for i, (t, k, idt, was) in enumerate(zip(inputs, self._kinds, self._in_dtypes, replayed)):
                            if i in upd and was is not t and isinstance(was, torch.Tensor) and was.shape == t.shape:
                                # the replay wrote its update into this very tensor: the saved values go back
                                # into it, so the rerun holds no second device copy of the state (a capped
                                # process has no room for one) and the saved copy stays the check's "before"
                                was.copy_(t)
                                args.append(was)
                                continue
                            a = kverify.to_device(t, opts.torch_device, idt) if k == "f" else t.to(opts.torch_device)
                            # an updated input's argument must not be the saved copy itself: the rerun writes the
                            # update into its argument, and the end to end check reads the saved copy afterwards
                            args.append(a.clone() if i in upd and a is t else a)
            if recheck is None:
                CC.stats.misses += 1
            ints = CC.pack_ints(args, self._kinds) if keyed == "signature" else None
        with K.collect_checks() as col:
            outs = self._verified_run(inputs, args, rt, own=own)
        if key is not None:
            if recheck is not None:
                if self._record_agrees(recheck, outs, args, rt, sorted(col.seen)):
                    CC.mark_checked(key)
                    CC.stats.rechecks += 1
                    self.compile_cache.update(verify="rechecked", code="TS1355")
                    return outs
                CC.stats.mismatched += 1
                self.compile_cache.update(verify="mismatch", code="TS1354")
            body = {"program": self.program.name, "keyed": keyed, "kernels": sorted(col.seen),
                    "max_error": self.max_error, "max_region_error": self.max_region_error,
                    "conditioning": self.conditioning,
                    "near_ties": self.near_ties, "step_errors": self._step_errors(),
                    # the noise verdict of this check, reported again when a later call reuses it
                    "noise_bounds": self.noise_bounds}
            if keyed == "signature":
                try:
                    canary = self._canary(args, rt, ints, sorted(col.seen))
                except torch.cuda.OutOfMemoryError:
                    # no room for the canary's inputs (a copy of every argument): this call is
                    # verified and returned; only its record is not written (2026-11-30)
                    torch.cuda.empty_cache()
                    canary = None
                if canary is None:          # the canary launched other binaries: key on the values
                    return outs
                body.update(canary=canary, ints=ints)
                bins = self._canary_col.binaries      # what a later replay compares: its own canary run's
            else:
                body["outputs"] = CC.tensor_digest(outs)
                bins = col.binaries
            # the check receipt (owner decision 2026-12-10): a later process reuses this check when
            # its run launches these same binaries and reproduces these bits
            body["receipt"] = CC.make_receipt(CC.environment(self.opts.device), CC.program_hash(self.program), bins)
            try:
                CC.store(key, body)
                CC.mark_checked(key)
                self.compile_cache["verify"] = "stored"
            except OSError as e:     # a read only or full disk: the call itself succeeded
                import warnings
                warnings.warn(f"[TS1353] truestar compile cache: could not write the program record ({e})",
                              CC.CompileCacheWarning, stacklevel=4)
                return outs
            self._record_image(key, args, upd, rt, keyed, body["kernels"], bins)
        return outs

    def _record_image(self, key, args, upd, rt, keyed, kernels, bins) -> None:
        """Write this call's program image (compiler/image.py) unless one exists; the reason it was
        not written, if any, goes into ``compile_cache["image"]``. Never fails the call."""
        from . import image as IM
        if (not IM.enabled() or self.opts.device != "cuda" or self.memory_budget is not None or rt.chk is not None
                or rt.project):
            return
        try:
            pk = IM.program_key(self, self.opts)
            if pk is None:
                return
            if IM.path_for(pk, key).exists():
                self.compile_cache["image"] = "exists"
                return
            if IM.record_at_exit():
                # off the caller's clock: the recording (one more run of the plan and two checked
                # replays) waits for the process to end, on copies of this call's inputs
                IM.defer_record(self, [a.detach().clone() if isinstance(a, torch.Tensor) else a for a in args],
                                dict(upd), rt, key, list(kernels or ()), list(bins), keyed)
                self.compile_cache["image"] = "at exit"
                return
            why = IM.record(self, args, upd, rt, key, kernels, bins, keyed)
        except Exception as e:  # noqa: BLE001
            why = f"{type(e).__name__}: {e}"
            if isinstance(e, torch.cuda.OutOfMemoryError):
                torch.cuda.empty_cache()
        self.compile_cache["image"] = "stored" if why is None else f"not stored: {why}"

    def _image_off(self):
        """Leave the image path: build the plan if the build was deferred; the call goes on as usual."""
        self._image = None
        if self.__dict__.get("_deferred"):
            self._finish_build()
        return None

    def _image_call(self, inputs, donate, update) -> Optional[List[torch.Tensor]]:
        """The call answered by this program's image (compiler/image.py), or None for the ordinary path.

        A first call: the program record's check receipt must stand (as for a plan replay of it), the
        image must hold exactly the receipt's binaries (by sha256 of its bytes) and the record's kernels,
        and its replay must give the recorded bits (the canary's for a signature keyed record, then the
        call itself runs). The image answers the first call only; the next one builds the plan."""
        from .. import compile_cache as CC
        from . import image as IM
        if donate or getattr(self, "_hook", None) is not None or self.opts.device != "cuda" or self.checks is not None:
            return self._image_off()
        mode = verify_mode(self.verify)
        if mode != "first" or (self._project_env() and _project_mod().requested(self.verify)):
            return self._image_off()
        if self.follows_tf32 or self.follows_deterministic:
            want = self._wanted(self.opts)
            if any(getattr(self.opts, k) != v for k, v in want.items()):
                return self._image_off()
        dev = self.opts.torch_device
        args = [t if (t.__class__ is torch.Tensor and t.dtype is idt and t.device == dev) else
                (t.to(dev, idt) if idt is not None else kverify.to_device(t, dev, idt)) if k == "f"
                else t.to(dev) for t, k, idt in zip(inputs, self._kinds, self._in_dtypes)]
        upd = self._update_spec(inputs, update, donate)
        img = self._image
        if img is not None:
            # a second call builds the plan: from here on the calls run as they always did, the
            # automatic CUDA graph from the next one (an image replay is one launch per kernel)
            return self._image_off()
        else:
            keyed = "inputs"
            try:
                if CC.keying() == "signature" and CC.canary_ok(self.program, args, self._kinds):
                    keyed = "signature"
                key = CC.verify_key(self, inputs, upd, mode, keyed)
            except Exception:  # noqa: BLE001
                key = None
            if key is None:
                return self._image_off()
            img = IM.Image.load(IM.path_for(self._image_pkey, key))
            if img is None or img.h.get("key") != key or img.h.get("keyed") != keyed or not img.fits(args) \
                    or img.h["update"] != sorted([i, j] for i, j in upd.items()):
                return self._image_off()
            got = CC.load_sealed(key)
            if got is None:
                return self._image_off()
            rec, sealed = got
            if rec.get("keyed", "inputs") != keyed:
                return self._image_off()
            here = CC.checked_here(key)
            if not here and CC.receipt_refusal(rec, sealed, CC.environment(self.opts.device),
                                               CC.program_hash(self.program)) is not None:
                return self._image_off()       # the ordinary path warns (TS1357) or checks again
            r = rec.get("receipt") or {}
            cov = img.h.get("covered")
            if img.h.get("kernels") != rec.get("kernels") or not isinstance(cov, list) \
                    or sorted(cov) != sorted(r.get("binaries") or ()) or not set(cov) <= set(img.binaries) \
                    or not img.digests_hold():
                return self._image_off()
            try:       # the caller's state as it was, put back if the image's answer is refused
                saved = {i: args[i].clone() for i in upd}
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                return self._image_off()
            try:
                if keyed == "signature":
                    cargs = CC.canary_inputs(args, self._kinds, rec.get("ints") or {})
                    if not img.fits(cargs) or CC.fingerprint(img.run(cargs, dev)) != rec.get("canary"):
                        CC.stats.mismatched += 1
                        return self._image_off()
                    outs = img.run(args, dev)
                else:
                    outs = img.run(args, dev)
                    if CC.tensor_digest(outs) != rec.get("outputs"):
                        CC.stats.mismatched += 1
                        for i, t in saved.items():
                            args[i].copy_(t)
                        return self._image_off()
            except (RuntimeError, ValueError, KeyError) as e:
                if isinstance(e, torch.cuda.OutOfMemoryError):
                    torch.cuda.empty_cache()
                for i, t in saved.items():
                    args[i].copy_(t)
                return self._image_off()
            self._accept_image(rec, key, keyed, here)
            self._image = img
        if any(img.h["alias_out"]):
            outs = [o if (a and j in upd.values()) else (o.clone() if a else o)
                    for j, (o, a) in enumerate(zip(outs, img.h["alias_out"]))]
        if upd:
            inplace = True
            for i, j in upd.items():
                t, o = inputs[i], outs[j]
                if tuple(o.shape) != tuple(t.shape):
                    raise ValueError(f"[TS1827] update: output {j} has shape {tuple(o.shape)}, input {i} {tuple(t.shape)}")
                if o.data_ptr() != t.data_ptr():
                    t.copy_(o)
                    inplace = False
                outs[j] = t
            self.last_update_inplace = inplace
        self.calls += 1
        return outs

    def _accept_image(self, rec, key, keyed, here) -> None:
        """_accept_record for a call the image answered (no plan to mark)."""
        from .. import compile_cache as CC
        self._image_rec = rec
        self.verified = True
        self.max_error = max(self.max_error, float(rec.get("max_error", 0.0)))
        self.max_region_error = max(self.max_region_error, float(rec.get("max_region_error", 0.0)))
        self.end_to_end_device = "record"
        cond = list(rec.get("conditioning") or [])
        if cond:
            self.conditioning.extend(cond)
            import warnings
            warnings.warn(IllConditionedWarning(
                f"[TS782] compiled program {self.program.name!r}: {len(cond)} output(s) over the float64 bar "
                f"accepted as ill conditioned (accept_ill_conditioned=True, from the compile cache record): "
                + "; ".join(f"%{a['output']} error {a['error']:.3g}, bar {a['tolerance']:.3g}" for a in cond)),
                stacklevel=5)
        self.near_ties = list(rec.get("near_ties") or [])
        self.noise_bounds = [dict(r) for r in rec.get("noise_bounds") or ()]
        self._warn_near_ties(self.near_ties, stacklevel=6)
        self.compile_cache = {"verify": "hit", "key": key, "keyed": keyed, "code": "TS1350", "image": "used"}
        if here:
            CC.stats.hits += 1
        else:
            CC.mark_checked(key)
            CC.stats.reused += 1
            r = rec["receipt"]
            self.compile_cache.update(verify="reused", code="TS1356",
                                      receipt={"key": key, "date": r.get("date"), "binaries": len(r.get("binaries") or ())})

    def _record_agrees(self, rec, outs, args, rt, kernels) -> bool:
        """After a verified call: does a record of another process say what this call did? The same
        kernel binaries and output bits (a value keyed record), or the canary run on the record's
        integers launching the recorded binaries and giving the recorded fingerprint (a signature
        keyed one). A record whose integers do not fit the call does not agree."""
        from .. import compile_cache as CC
        if kernels != rec.get("kernels"):
            return False
        if rec.get("keyed") != "signature":
            return CC.tensor_digest(outs) == rec.get("outputs")
        try:
            fp = self._canary(args, rt, rec.get("ints") or {}, kernels)
        except (KeyError, ValueError, RuntimeError, TypeError):    # a record whose ints do not fit
            return False
        return fp is not None and fp == rec.get("canary")

    def _canary(self, args, rt, ints, kernels) -> Optional[str]:
        """The fingerprint of the canary run's outputs (compile_cache.canary_inputs), when it
        launched exactly ``kernels``; else None. Runs without checks, on fresh tensors (nothing
        the caller holds is read or written)."""
        from .. import compile_cache as CC
        from ..frontend import debug
        cargs = CC.canary_inputs(args, self._kinds, ints)
        saved = rt.mode
        rt.mode = "off"
        try:
            # made up inputs: a debug print here would show values the caller never computed
            with K.collect_checks(defer=True) as col, debug.silent():
                outs = self.plan.run(cargs, rt)
            rt.raise_pending()
        finally:
            rt.mode = saved
        if sorted(col.seen) != kernels:
            return None
        self._canary_col = col
        return CC.fingerprint(outs)

    def _replay_verified(self, rec, inputs, args, rt) -> Optional[List[torch.Tensor]]:
        """Run without checks; accept the record only for the same kernel binaries and output bits
        (a signature keyed record: of the canary run, then the call itself runs unchecked)."""
        from .. import compile_cache as CC
        if rec.get("keyed") == "signature":
            try:
                fp = self._canary(args, rt, rec.get("ints") or {}, rec.get("kernels"))
            except (KeyError, ValueError, RuntimeError, TypeError):    # a record whose ints do not fit
                fp = None
            if fp is None or fp != rec.get("canary") or not _receipt_binaries_match(rec, self._canary_col):
                CC.stats.mismatched += 1
                self.compile_cache.update(verify="mismatch", code="TS1354")
                return None
            col = self._canary_col
            col.accept()
            rt.mode = "off"
            try:
                outs = self.plan.run(list(args), rt)
                rt.raise_pending()
            finally:
                rt.mode = "first"
            return self._accept_record(rec, outs)
        from ..frontend import debug
        rt.mode = "off"
        try:
            # a refused replay is rerun with checks, which prints: its own prints wait for acceptance
            with K.collect_checks(defer=True) as col, debug.held() as prints:
                outs = self.plan.run(list(args), rt)
            rt.raise_pending()
        finally:
            rt.mode = "first"
        if sorted(col.seen) != rec.get("kernels") or CC.tensor_digest(outs) != rec.get("outputs") \
                or not _receipt_binaries_match(rec, col):
            CC.stats.mismatched += 1
            self.compile_cache.update(verify="mismatch", code="TS1354")
            return None
        col.accept()
        debug.release(prints)
        return self._accept_record(rec, outs)

    def _accept_record(self, rec, outs) -> List[torch.Tensor]:
        from .. import compile_cache as CC
        self.plan.checked = True
        self.verified = True
        self.max_error = max(self.max_error, float(rec.get("max_error", 0.0)))
        self.max_region_error = max(self.max_region_error, float(rec.get("max_region_error", 0.0)))
        # no float64 reference ran in this call: the device of a check is decided per call (the room
        # rule of _end_to_end_device), never taken from a record made when memory was free
        self.end_to_end_device = "record"
        cond = list(rec.get("conditioning") or [])
        if cond:
            self.conditioning.extend(cond)
            import warnings
            warnings.warn(IllConditionedWarning(
                f"[TS782] compiled program {self.program.name!r}: {len(cond)} output(s) over the float64 bar "
                f"accepted as ill conditioned (accept_ill_conditioned=True, from the compile cache record): "
                + "; ".join(f"%{a['output']} error {a['error']:.3g}, bar {a['tolerance']:.3g}" for a in cond)),
                stacklevel=4)
        # the same output bits took the same decisions: the near ties of the recorded call are this call's
        self.near_ties = list(rec.get("near_ties") or [])
        self.noise_bounds = [dict(r) for r in rec.get("noise_bounds") or ()]   # the check's noise verdict
        self._warn_near_ties(self.near_ties, stacklevel=5)
        self._restore_step_errors(rec.get("step_errors"))
        CC.stats.hits += 1
        self.compile_cache.update(verify="hit", code="TS1350")
        return outs

    def _step_errors(self) -> List[Optional[Dict[str, Any]]]:
        """Each step's first call error against float64 (``step_error``), in ``plan.all_steps`` order:
        stored in the compile cache record so a later first call answered by that record (TS1350,
        which checks no kernel) still shows the measured error in truestar profile."""
        return [step_error(st) for _, st in self.plan.all_steps()]

    def _restore_step_errors(self, errs) -> None:
        """Put a record's per step errors back on the steps that have none (a record written for
        another plan layout, or before the record carried them, restores nothing)."""
        steps = [st for _, st in self.plan.all_steps()]
        if not isinstance(errs, list) or len(errs) != len(steps):
            return
        for st, e in zip(steps, errs):
            if isinstance(e, dict) and step_error(st) is None:
                try:
                    st.checked_error = dict(e)
                except AttributeError:      # a step type without the field: its row stays "-"
                    pass

    def _verified_run(self, inputs, args, rt, own: bool = False) -> List[torch.Tensor]:
        ops = (_DECISION_OPS + _INDEX_DECISION_OPS + (_WINDOW_DECISION_OPS if self._window_replay() else ())
               + (_ROUTE_DECISION_OPS if self._route_replay() else ()))
        rt.decisions = {id(_decision_value(n)): None for n in self.program.nodes
                        if (n.op in ops and n.outputs
                            and any(x is not None and x.type.dtype.is_floating_point for x in n.inputs))
                        or (self._window_replay() and _round16(n))} or None
        rt.round16 = ({id(n.outputs[0]) for n in self.program.nodes if _round16(n)}
                      if rt.decisions and self._window_replay() else None)
        rt.quant_boundary = {id(n.outputs[0]): None for n in self.program.nodes
                             if n.op == "quant_linear" and n.outputs and _w8a8(n)} or None
        try:
            return self._verified_run_body(inputs, args, rt, own)
        finally:
            rt.decisions = None
            rt.round16 = None
            rt.quant_boundary = None

    def _verified_run_body(self, inputs, args, rt, own: bool) -> List[torch.Tensor]:
        rt.stats["checks"], rt.stats["max_error"], rt.stats["gpu_checks"] = 0, 0.0, 0
        try:
            outs = self.plan.run(list(args) if rt.chk is not None else args, rt, own=own)
        except ProgramMismatchError:
            # a NaN or an overflow of the working precision also differs from the float64
            # reference: when a check fired, name it (the locate run) instead of a compiler bug
            if rt.chk is not None:
                self._read_checks(args, rt)
            raise
        except IRError:
            # a float64 check refused an index the program's own index check already flagged (gather
            # out of range, index_copy repeated): the refusal is the program's TS504, as on every later call
            from .checks import SentinelError
            try:
                rt.raise_pending()
            except SentinelError as fired:
                raise fired from None
            raise
        self._read_checks(args, rt)
        rt.raise_pending()
        t0 = time.perf_counter()
        dev = self._end_to_end_device(outs, rt)
        # where the float64 run of the whole program goes, for every verdict below (the noise verdict
        # too: it was handed the program's GPU before this rule, and its float64 references and
        # comparisons took 934 MiB above a small GPT step's base where 662 was the bar, 2026-11-28)
        self._ref_bytes = None
        if self.opts.device == "cuda":
            try:
                self._ref_bytes = iref.device_peak_bytes(self._reference_program(), inputs)
            except Exception as exc:  # noqa: BLE001
                # No estimate is not "it fits" (G19, 2026-11-29): a raising estimate let the whole
                # float64 run onto the GPU, where the Windows driver spills a run too big for the card
                # into host memory instead of failing. The CPU runs it, and the fault is named (TS1655).
                _verifier_fault("the float64 working set estimate of the whole program", exc)
                self._ref_bytes = None
                dev = None
            if dev is not None and not gpu_room(self._ref_bytes, dev, self._writes_state):
                dev = None          # the float64 run of the whole program does not fit beside it: the CPU
        if self._noise_mode() and self._noise_verdict(inputs, outs, rt, dev):
            # judged by the noise verdict (it raises on a refusal)
            self.max_region_error = max(self.max_region_error, rt.stats["max_error"])
            self.verified = True
            if dev is not None or rt.stats["gpu_checks"]:
                torch.cuda.empty_cache()
            self._end_to_end_seconds += time.perf_counter() - t0
            return outs
        # The older rules ("derived", "bar", "auto" on a call that writes no state, mixed=True). Max pool
        # winners and topk routes are adjudicated before any of them judges, by the rule of the noise
        # verdict: a winner that differs from float64 on cells farther apart than rounding noise is
        # refused; one on a near tie
        # is named (near_ties, TS783) and every reference below takes this run's winners. Without
        # this the derived bound, which models a tie as either outcome, accepted any flipped winner
        # its error model could reach (an output 0.77 off float64, cells 4 float32 steps apart).
        refs = None
        qb = {vid: t for vid, t in (rt.quant_boundary or {}).items() if t is not None} or None
        wins = {vid: t for vid, t in (rt.decisions or {}).items() if t is not None and vid in self._window_values()}
        if self._sixteen():
            # argmax and argmin of a 16 bit program: the index each kernel returned (its region check
            # holds it to the first index of the values it read, bit for bit) is adjudicated by the
            # proven band (SEM-ARGMAX-6) and replayed; a float32 program keeps the noise verdict
            wins.update({vid: t for vid, t in (rt.decisions or {}).items()
                         if t is not None and vid in self._index_values()})
        replayed = None                     # this run's winners, where one differs from float64 on a near tie
        self.near_ties = []
        if wins:
            refs, _, ties = self._replay_decisions(inputs, wins, dev, lazy=True, extra=qb)
            self._refuse_far_flips(ties, rt)
            if ties:
                replayed = wins
                self.near_ties = ties
                self._warn_near_ties(ties, stacklevel=4)
        elif dev is not None:
            try:
                refs = iref.run(self._reference_program(), *[t.detach() for t in inputs], device=dev,
                                keep_patches=not self.opts.mixed, overrides=qb)
            except Exception as e:  # noqa: BLE001 (the GPU is shared: the CPU runs this check)
                if not device_oom(e):
                    raise
                refs, dev = None, None
                torch.cuda.empty_cache()
        if refs is None:
            groups = None if self.opts.mixed else _reference_groups(self._reference_program(), inputs)
            if groups is not None:
                # the float64 outputs do not fit the host beside the derivation: one output group at
                # a time, each from a run that keeps only its outputs (GroupedReference)
                refs = GroupedReference(self._reference_program(), [t.detach().cpu() for t in inputs],
                                        groups, not self.opts.mixed, qb)
            else:
                # a KV pool output may come back as a RowPatch (ir/rowpatch.py): compared by chunks
                refs = iref.run(self._reference_program(), *[t.detach().cpu() for t in inputs],
                                keep_patches=not self.opts.mixed, overrides=qb)
        self.end_to_end_device = "cpu" if dev is None else str(dev)
        tol = self.end_to_end_tolerance()
        worst = 0.0
        f32ref = None
        derived = None                      # the derived verdict, computed at the first output over the bar
        # strict (every float output by its derived bound): end_to_end="derived", or the default "auto" on
        # a call that writes the caller's state in place (update= or donate=True: a training step), whose
        # error would carry into every later step
        strict = self.end_to_end == "derived" or (self.end_to_end == "auto" and self._writes_state)
        accepted: List[Dict[str, Any]] = []
        n_derived = len(self.derived_accepts)   # this call's derived accepts start here (TS784 below)
        mixed_bars = self._mixed_bars(inputs, refs, wins or None) if self.opts.mixed else None
        mixed_flips = None
        # a training step's 16 bit copy of a new float32 weight (build_train_step weight_copies): when
        # that weight passed its own float64 bar, the copy must be its rounding to nearest even, bit
        # for bit. A copy over its own bar whose weight has not passed (yet) is judged after every
        # other output (late_copies): the weight was then accepted by one of the rules below (a near
        # tie, the derived bound of an ill conditioned update: AdamW on an attention key bias, whose
        # gradient is zero in exact arithmetic, 2026-12-08), or the loop raised for it. The copy must
        # then be the rounding of that accepted weight, bit for bit, and is listed with the accepts
        # (TS784), never silent.
        copy_of = {id(n.output): n.inputs[0] for n in self.program.nodes
                   if n.op == "cast" and n.source == WEIGHT_COPY_SOURCE and not n.attrs.get("directed")}
        out_at = {id(v): k for k, v in enumerate(self.program.outputs)}
        late_copies: List[Tuple[Any, torch.Tensor, Any]] = []
        passed: Dict[int, torch.Tensor] = {}
        for i, (v, o, r) in enumerate(zip(self.program.outputs, outs, refs)):
            kind = kind_of(v.type.dtype)
            otol = tol if mixed_bars is None or mixed_bars[i] is None else mixed_bars[i]
            full = passed.get(id(copy_of[id(v)])) if id(v) in copy_of else None
            if full is not None:
                bad = _exact_copy(o, full)
                if bad:
                    raise ProgramMismatchError(
                        f"compiled program {self.program.name!r} on {self.opts.device}: output %{v.name} is not the "
                        f"{str(v.type.dtype).replace('torch.', '')} rounding (to nearest even) of "
                        f"%{copy_of[id(v)].name}, which passed its float64 check: {bad} of {o.numel()} elements "
                        f"differ in their bits.\nThe result was not returned.", program=self.program.name,
                        region=self.program.name, op="cast", value=v.name, stage="end_to_end")
                continue
            c = _compare(v.name, o, r, 0.0 if kind != "f" else otol)
            if id(v) in copy_of and id(copy_of[id(v)]) in out_at:
                late_copies.append((v, o, c))
                continue
            if isinstance(r, RowPatch) and (not c.ok or strict):
                r = refs[i] = r.dense()           # the rules below read the dense value
            if c.ok and kind == "f" and o.dtype == torch.float32:
                passed[id(v)] = o
            if mixed_bars is not None and mixed_bars[i] is not None:
                self.mixed_bounds[i]["error"] = c.error
                rms_err = _rms_error(o, r)
                self.mixed_bounds[i]["rms"] = rms_err
                if c.ok and rms_err > self.mixed_bounds[i]["rms_bar"]:
                    # every element within the largest element bar, but too many of them off: a small
                    # error on every element, which the declared precision does not make
                    c.detail = (f"root mean square relative error {rms_err:.3g} over the elements > its bar "
                                f"{self.mixed_bounds[i]['rms_bar']:.3g} ({MIXED_FACTOR:g}x the largest root mean "
                                f"square of the declared precision evaluations; largest element {c.error:.3g}, "
                                f"bar {c.tol:.3g})")
                if (not c.ok and not math.isfinite(c.error) and o.dim() == 0
                        and not bool(torch.isfinite(o).all()) and not bool(torch.isfinite(r).all())):
                    # a scalar the declared precision overflows in both runs (the gradient norm of a
                    # float16 step the loss scaler skips): inf in one, NaN in the other is the same verdict
                    self.mixed_bounds[i]["overflow"] = True
                    continue
            if mixed_bars is not None and mixed_bars[i] is not None and not c.ok and math.isfinite(c.error):
                # A 16 bit value within rounding of a tie (a relu input near 0 whose float32 sum
                # rounds to the other sign) takes the other branch than float64, and everything
                # downstream changes. Accepted only when the float64 reference taking this run's
                # decisions matches EVERY output within its declared precision bar and every flipped
                # decision is on a near tie (TS1481, listed in near_ties).
                if mixed_flips is None:
                    flips, replay = self._branch_flips(inputs, outs, tol, rt.decisions, bars=mixed_bars,
                                                       replayed=wins or None)
                    ok = bool(flips) and replay is not None and math.isfinite(replay) and all(
                        f["max_margin"] <= tol for f in flips)
                    mixed_flips = (flips, ok)
                if mixed_flips[1]:
                    self.mixed_bounds[i]["near_tie"] = True
                    continue
                cut = self._mixed_cut_verdict(i, inputs, outs, refs, wins or None)
                if cut is not None:
                    # right given the outputs it is computed from (each within its own bars)
                    self.mixed_bounds[i]["cut"] = cut
                    _note_cut_accept(self.program.name, v.name, c.error, c.tol, cut,
                                     getattr(self, "_flips_skipped", None))
                    continue
                cause = ""
                if mixed_flips[0]:
                    cause = (f"\n  {sum(f['count'] for f in mixed_flips[0])} branch decision(s) differ from float64 "
                             f"({_describe_flips(mixed_flips[0])}), but the float64 reference taking them does not "
                             f"match every output within its bar, or a decision is not on a near tie.")
                if getattr(self, "_flips_skipped", None):
                    cause += f"\n  {self._flips_skipped}."
                raise ProgramMismatchError(
                    f"[TS1480] compiled mixed precision program {self.program.name!r} on {self.opts.device} "
                    f"({self.opts.dtype} with float32 islands) does not match the float64 reference "
                    f"interpreter end to end.\n  output %{v.name} (declared {str(v.type.dtype).replace('torch.', '')}): "
                    f"{_why(c)}. The bar is derived for the declared mixed precision: {MIXED_FACTOR:g}x the distance from "
                    f"float64 of an independent float32 evaluation that rounds every value to its declared dtype "
                    f"(the reference interpreter on emulate_precision(program)), and at least "
                    f"{self._mixed_floor():.3g}; that evaluation is {self.mixed_bounds[i]['emulated_error']:.3g} off "
                    f"on this output.\n  op: {self._producer(v)}. A value computed or stored in a narrower dtype "
                    f"than declared (a wrong cast, master weights or optimizer state rounded to 16 bits) or a "
                    f"missing or doubled loss scale lands here.{cause}\nThe result was not returned.",
                    program=self.program.name, region=self.program.name, op=self._producer(v), value=v.name,
                    error=c.error, tolerance=c.tol, stage="end_to_end", out=o, ref=r, mixed=True)
            if strict and kind == "f":
                # strict: the derived bound decides for every float output, also one within the fixed
                # bar (a wrong weight decay sign is 2e-5 off, well within it, and 33 times its bound)
                if derived is None:
                    derived = self._derived_verdict(inputs, outs, replayed) or {}
                d = derived.get(i)
                if d is not None and not d.ok and self._cut_verdict(i, inputs, outs, derived, v, c.error, replayed):
                    worst = max(worst, c.error)
                    continue
                if d is not None:
                    if d.ok:
                        if not c.ok:
                            # over the fixed bar, within the derived bound: listed (and named by TS784
                            # below) like the "bar" rule's accepts, never silent
                            self.derived_accepts.append({"output": v.name, "error": c.error, "fixed_bar": c.tol,
                                                         "worst_ratio": d.worst_ratio, "rms_ratio": d.rms_ratio})
                        worst = max(worst, c.error)
                        continue
                    c.detail = (f"relative error {c.error:.3g}, beyond the bound derived from the program "
                                f"(docs/TOLERANCE.md): " + (d.detail or f"{d.bad} of {d.total} elements, worst "
                                                            f"{d.worst_ratio:.3g}x its bound"))
            e_err = math.nan
            if not c.ok and kind == "f" and math.isfinite(c.error):
                # Ill conditioned outputs (AdamW's first step divides by |g|; a relu mask of a value
                # within rounding of 0) are far from float64 in any correct execution in this
                # precision. Measure how far one is: the same IR program evaluated by the reference
                # interpreter in float32 (torch's float32 kernels, independent of the compiled
                # kernels, which never vouch for themselves). The default stays strict and only
                # reports the number; accept_ill_conditioned=True accepts within 4x of it.
                if f32ref is None:
                    f32ref = self._float32_reference(inputs, dev, replayed) or []
                if f32ref:
                    e_err = _compare(v.name, f32ref[i], r, tol).error
                if (self.opts.accept_ill_conditioned and math.isfinite(e_err) and e_err > 0
                        and c.error <= 4.0 * e_err):
                    accepted.append({"output": v.name, "error": c.error, "tolerance": c.tol,
                                     "float32_reference_error": e_err})
                    worst = max(worst, c.error)
                    continue
                # The fixed bar (BASE_TOL times 4 sqrt(kernels)) knows nothing about the program. Over
                # it, the output is judged by the bound derived from the program itself: how far a
                # correct execution in this precision can be on these inputs, op by op.
                if derived is None and not strict:
                    derived = self._derived_verdict(inputs, outs, replayed) or {}
                d = None if strict else derived.get(i)
                if d is not None and not d.ok and self._cut_verdict(i, inputs, outs, derived, v, c.error, replayed):
                    worst = max(worst, c.error)
                    continue
                if d is not None and d.ok:
                    self.derived_accepts.append({"output": v.name, "error": c.error, "fixed_bar": c.tol,
                                                 "worst_ratio": d.worst_ratio, "rms_ratio": d.rms_ratio})
                    worst = max(worst, c.error)
                    continue
                if d is not None:
                    c.detail = (_why(c) + "; and beyond the bound derived from the program (docs/TOLERANCE.md): "
                                + (d.detail or f"{d.bad} of {d.total} elements, worst {d.worst_ratio:.3g}x its bound"))
            if not c.ok:
                if math.isfinite(e_err):
                    cond = (f"\n  the reference interpreter in float32 (an independent float32 evaluation of "
                            f"the same program) is itself {e_err:.3g} off float64 on this output"
                            + (", so the output is ill conditioned in float32; "
                               "accept_ill_conditioned=True accepts outputs within 4x of that distance "
                               "(TS782, docs/COMPILER.md)" if e_err > c.tol else ", within the bar")
                            + ".")
                else:
                    cond = ""
                flips, replay = self._branch_flips(inputs, outs, tol, rt.decisions, replayed=replayed)
                # explained: the float64 reference with this run's decisions matches, and every element
                # decided the other way is a near tie: its operands are within the end to end bar of
                # each other, relative to their rms (a deviation the bar itself accepts for that value)
                explained = (bool(flips) and replay is not None and replay <= tol
                             and all(f["max_margin"] <= tol for f in flips))
                regions = (f"Every region matched its own reference on these inputs (largest region error "
                           f"{rt.stats['max_error']:.3g} over {rt.stats['checks']} checks)")
                if explained:
                    cause = (f"\n  ill conditioned in {self.opts.dtype} at a near tie: this run took "
                             f"{sum(f['count'] for f in flips)} branch decision(s) the other way than float64, "
                             f"each on operands within {tol:.3g} of their rms of each other (a near tie): "
                             f"{_describe_flips(flips)}.\n  The float64 "
                             f"reference taking this run's decisions matches every output (largest relative error "
                             f"{replay:.3g} <= tolerance {tol:.3g}), so the difference is the tie and not the "
                             f"compiled kernels: a correct {self.opts.dtype} evaluation can fall on either side of "
                             f"it. {regions}.")
                else:
                    cause = ""
                    if flips and replay is not None and replay > tol:
                        cause = (f"\n  {sum(f['count'] for f in flips)} branch decision(s) differ from float64 "
                                 f"({_describe_flips(flips)}), but the float64 reference taking them still differs "
                                 f"from this output (relative error {replay:.3g}), so they do not explain it.")
                    elif flips:
                        far = max(f["max_margin"] for f in flips)
                        cause = (f"\n  {sum(f['count'] for f in flips)} branch decision(s) differ from float64 "
                                 f"({_describe_flips(flips)}) and explain this output, but not all on a near tie: "
                                 f"operands up to {far:.3g} of their rms apart (bar {tol:.3g}), more than rounding "
                                 f"moves a value that passed its check.")
                    if getattr(self, "_flips_skipped", None):
                        cause += f"\n  {self._flips_skipped}."
                    cause += (f"\n  op: {self._producer(v)}. {regions}, so either the error grows across regions "
                              f"in this precision (try float32, or a branch decided on a near tie) or values are "
                              f"wired wrongly between regions.")
                raise ProgramMismatchError(
                    f"compiled program {self.program.name!r} on {self.opts.device} ({self.opts.dtype}) does not "
                    f"match the float64 reference interpreter end to end.\n  region {self.program.name} (whole "
                    f"program), output %{v.name}: {_why(c)}{cond}{cause}\nThe result was not returned.",
                    program=self.program.name, region=self.program.name, op=self._producer(v), value=v.name,
                    error=c.error, tolerance=c.tol, stage="end_to_end", near_ties=flips if explained else (),
                    out=o, ref=r, decisions=bool(flips) and not explained)
            worst = max(worst, c.error)
        for v, o, c in late_copies:
            m = copy_of[id(v)]
            bad = _exact_copy(o, outs[out_at[id(m)]])
            if bad:
                raise ProgramMismatchError(
                    f"compiled program {self.program.name!r} on {self.opts.device}: output %{v.name} is "
                    f"{_why(c)}, and it is not the {str(v.type.dtype).replace('torch.', '')} rounding (to nearest "
                    f"even) of %{m.name}, which was accepted end to end: {bad} of {o.numel()} elements differ in "
                    f"their bits.\nThe result was not returned.", program=self.program.name,
                    region=self.program.name, op="cast", value=v.name, stage="end_to_end")
            self.derived_accepts.append({"output": v.name, "error": c.error, "fixed_bar": c.tol, "copy_of": m.name})
            worst = max(worst, c.error)
        self._note_derived_accepts(self.derived_accepts[n_derived:], tol)
        if accepted:
            self.conditioning.extend(accepted)
            import warnings
            warnings.warn(IllConditionedWarning(
                f"[TS782] compiled program {self.program.name!r}: {len(accepted)} output(s) over the float64 bar "
                f"accepted as ill conditioned (accept_ill_conditioned=True): "
                + "; ".join(f"%{a['output']} error {a['error']:.3g}, bar {a['tolerance']:.3g}, float32 reference "
                            f"{a['float32_reference_error']:.3g}" for a in accepted)), stacklevel=3)
        self.max_error = max(self.max_error, worst)
        self.max_region_error = max(self.max_region_error, rt.stats["max_error"])
        self.verified = True
        del refs, f32ref, derived
        if dev is not None or rt.stats["gpu_checks"] or (self._ref_bytes or 0) > GPU_HEADROOM_MB * 2 ** 20:
            # The checks' float64 values sit in reference cycles (closures of the derivation, caught
            # exceptions), which only a collection frees: without it a GPT step kept 1 GiB of float64
            # logits on the GPU for the rest of the run. Then give the memory back to other jobs.
            import gc
            gc.collect()
            torch.cuda.empty_cache()
        self._end_to_end_seconds += time.perf_counter() - t0
        return outs

    def _note_derived_accepts(self, rows, tol) -> None:
        """Name every output this call accepted over its fixed end to end bar by the derived bound.
        Such an output matches a correct execution in this precision, so the compiled kernels are
        verified, but it can be far from float64: a layer norm written as mean(x * x) - mean(x) ** 2
        on inputs near 3000 came back 211x off float64, as eager float32 does, with no word to the
        caller (2026-12-03). A call that writes the caller's state (a training step: AdamW's first
        update is ill conditioned by design) logs it; any other call warns (TS784,
        DerivedBoundAcceptWarning)."""
        def bar(r):
            return r.get("fixed_bar", tol)

        def why(r):
            if "copy_of" in r:
                return f"the exact rounding of %{r['copy_of']}, accepted end to end"
            if "worst_ratio" in r:
                return f"{r['worst_ratio']:.3g} of its derived bound"
            return (f"within its noise bar {r['noise_bar']:.3g} ({NOISE_FACTOR:g}x the distance "
                    f"{r['float32_error']:.3g} of an independent float32 evaluation)")

        over = [r for r in rows if r.get("error", 0.0) > bar(r)]
        if not over:
            return
        text = "; ".join(
            f"%{r['output']} error {r['error']:.3g} ({r['error'] / max(bar(r), 1e-300):.3g}x the "
            f"fixed bar {bar(r):.3g}), {why(r)}"
            + (f" given %{', %'.join(r['via_outputs'])}" if r.get("via_outputs") else "")
            for r in over)
        msg = (f"[TS784] compiled program {self.program.name!r} on {self.opts.device} ({self.opts.dtype}): "
               f"{len(over)} output(s) over the float64 end to end bar accepted because each is within the bound "
               f"derived from the program or, under end_to_end=\"noise\", its noise bar (docs/TOLERANCE.md): {text}. A correct {self.opts.dtype} execution is "
               f"about as far from float64 on these inputs: the kernels are right and the program loses its digits "
               f"in {self.opts.dtype}; truestar.check names the op. Rewrite the formula or run that part in a wider "
               f"dtype. The outputs are listed in CompiledProgram.derived_accepts.")
        if self._writes_state:
            import logging
            logging.getLogger("truestar.verify").info(msg)
            return
        import warnings
        warnings.warn(DerivedBoundAcceptWarning(msg), stacklevel=4)

    def _project_env(self) -> bool:
        """Whether the projection mode can be on at all (cheap: no environment read per call when
        neither the program nor TRUESTAR_VERIFY mentions it)."""
        if self.verify is not None:
            return True
        v = os.environ.get("TRUESTAR_VERIFY")
        return v is not None and "project" in v

    @property
    def projection(self) -> Dict[str, Any]:
        """The opt in projection mode's counters (docs/GEMM_VERIFY.md): contractions the first call
        prefilter ``accepted`` and ``deferred`` (with the first 16 reasons), ``later_checks`` and
        ``unjudged`` later call checks, recompute ``digests`` compared, and ``seconds`` spent."""
        return _project_mod().summary([rt.stats for rt in self._bound.values()])

    @property
    def verify_seconds(self) -> float:
        """Time spent in program level checks so far: region checks plus end to end checks."""
        return self._end_to_end_seconds + sum(rt.stats["seconds"] for rt in self._bound.values())

    @property
    def region_verify_seconds(self) -> float:
        """Time spent in region checks so far (each kernel group and library step against the float64
        reference of the IR ops it covers)."""
        return sum(rt.stats["seconds"] for rt in self._bound.values())

    @property
    def end_to_end_verify_seconds(self) -> float:
        """Time spent comparing whole program outputs with the reference interpreter so far."""
        return self._end_to_end_seconds

    @property
    def projection_checks(self) -> Dict[str, Any]:
        """The opt in projection checks of this program's GEMM kernels (kernel/projcheck.py,
        docs/VERIFY_COST.md): first call prefilter runs, accepts, defers by reason and their seconds, the
        seconds of the full float64 checks that ran after a defer, later call samples, consistent ones,
        escalations to the full check and their seconds. All zero with the switches off."""
        from ..kernel import projcheck
        st, seen = projcheck.Stats(), set()
        for _, s in self.plan.all_steps():
            ck = getattr(s, "ck", None)
            if s.kind == "kernel" and ck is not None and id(ck) not in seen:
                seen.add(id(ck))
                own = getattr(ck, "projcheck", None)
                if own is not None:
                    st.add(own)
        return st.as_dict()

    @property
    def kernel_verify_seconds(self) -> float:
        """Time the kernel layer spent checking each kernel against its own float64 reference."""
        if self.__dict__.get("_deferred"):
            return 0.0      # no plan was built: no kernel ran a check
        return sum(s.ck.verify_seconds for _, s in self.plan.all_steps() if s.kind == "kernel")

    def _cut_verdict(self, i: int, inputs, outs, derived, v, error: float, replayed=None) -> bool:
        """Output i failed its bound derived from the program inputs. Is it right given the other
        outputs it is computed from? An AdamW step's new weight is p - lr m / (sqrt(v) + eps) of its
        new moments m and v, both outputs: where the gradient is within its own error of 0, a correct
        execution may flip the sign of the update (a bimodal outcome the error model runs, normal
        draws around float64, sample too rarely to bound), and m and v say which way it went.

        The cuts are the float outputs output i depends on that passed their own derived bounds. The
        part of the program between the program inputs and the cuts and output i is run again in
        float64 with the compiled values of the cuts in place of their float64 ones, and output i is
        judged by the bound derived for that part (the same rules). Sound by composition: the cuts are
        right (their bounds), and output i is what the program computes from them (this bound). A
        wrong optimizer formula is still refused (it is in the part judged here), and a wrong
        gradient is refused at the cut. No cut, a control flow op or a failure to derive: False."""
        if (self.opts.dtype == "float64" or self.opts.mixed      # mixed=True: its own declared precision bars
                or not _derivable(self.program.nodes)):
            return False
        prog = self.program
        ok_out = {id(prog.outputs[j]): j for j, d in derived.items()
                  if j != i and d is not None and d.ok and prog.outputs[j].type.dtype.is_floating_point}
        producer = {}
        for node in prog.nodes:
            for o in node.outputs:
                producer[id(o)] = node
        need, cuts, stack, seen = [], [], [prog.outputs[i]], set()
        # the target itself is never a cut: walk from its producer
        while stack:
            val = stack.pop()
            if id(val) in seen:
                continue
            seen.add(id(val))
            if val is not prog.outputs[i] and id(val) in ok_out:
                cuts.append(ok_out[id(val)])
                continue
            node = producer.get(id(val))
            if node is None:
                continue                     # a program input or param
            if node.extra_outputs or any(isinstance(a, Program) for a in node.attrs.values()):
                return False
            need.append(node)
            stack.extend(x for x in node.inputs if x is not None)
        if not cuts:
            return False
        order = {id(n): k for k, n in enumerate(prog.nodes)}
        nodes = sorted({id(n): n for n in need}.values(), key=lambda n: order[id(n)])
        cut_idx = sorted(set(cuts))
        cut_vals = [prog.outputs[j] for j in cut_idx]
        sub = Program(f"{prog.name}_cut_{v.name}", list(prog.inputs) + cut_vals, list(prog.params),
                      prog.param_data, nodes, [prog.outputs[i]], dict(prog.symbols))
        from .. import tolerance as TL
        dev = outs[i].device if outs[i].device.type == "cuda" else None

        def fn(*xs):
            return iref.run(sub, *xs, device=dev, overrides=replayed)[0]
        try:
            ins = tuple(t.detach() for t in inputs) + tuple(outs[j].detach() for j in cut_idx)
            rep = TL.close_report(fn, ins, outs[i], dtype=self.opts.torch_dtype, explain=False,
                                  tf32=bool(self.opts.allow_tf32) and self.opts.device == "cuda")
        except TL.VerifyMemoryError:
            raise                   # [TS1650]
        except Exception as e:  # noqa: BLE001 (no verdict from the cut: the output stays refused)
            _verifier_fault(f"the cut verdict of output %{v.name}", e)
            return False
        o = rep.outputs[0]
        if o.ok:
            self.derived_accepts.append({"output": v.name, "error": error, "via_outputs": [c.name for c in cut_vals],
                                         "worst_ratio": o.worst_ratio, "rms_ratio": o.rms_ratio})
        return bool(o.ok)

    def _derived_verdict(self, inputs, outs, replayed=None) -> Optional[Dict[int, Any]]:
        """The derived tolerance (truestar.tolerance, docs/TOLERANCE.md) of the whole program on these
        inputs: the reference interpreter in float64, the same with every op result rounded to the
        working dtype, and error model runs in which every op result gets the error a correct kernel
        can make, propagated through the rest of the program. {output index: OutputReport} for the
        float outputs, or None where it cannot run (a float64 program, an op the reference
        interpreter cannot run in float64 on this device). It never accepts what the derivation does
        not: an output passes only within its per element bound and its RMS limit. ``replayed``: max
        pool winners of this run adjudicated as near ties; every run of the derivation takes them."""
        if (self.opts.dtype == "float64" or self.opts.mixed      # mixed=True: its own declared precision bars
                or not _derivable(self.program.nodes)):
            return None
        from .. import tolerance as TL
        fl = [k for k, v in enumerate(self.program.outputs) if v.type.dtype.is_floating_point]
        if not fl:
            return None
        prog = self.program

        def fn(*xs):
            # the float64 runs on the device the derivation works on (the outputs' CUDA device: a
            # resnet18 step took 20 minutes of CPU here), the CPU when the device runs out of memory
            dev = next((x.device for x in xs if isinstance(x, torch.Tensor) and x.device.type == "cuda"), None)
            r = iref.run(prog, *xs, device=dev, overrides=replayed)
            r = r if isinstance(r, (list, tuple)) else [r]
            return tuple(r[k] for k in fl)

        def subset(keep):
            # tolerance._output_groups: the same nodes with only these outputs, so the interpreter
            # drops every other output as soon as it is computed (each op still runs and draws its
            # noise in the same order); a large step is derived one output group at a time
            import dataclasses
            part = dataclasses.replace(prog, outputs=[prog.outputs[fl[j]] for j in keep])

            def f(*xs):
                dev = next((x.device for x in xs if isinstance(x, torch.Tensor) and x.device.type == "cuda"), None)
                r = iref.run(part, *xs, device=dev, overrides=replayed)
                return tuple(r if isinstance(r, (list, tuple)) else [r])
            f.lazy_inputs = True
            return f
        fn.subset = subset
        fn.lazy_inputs = True      # iref.run widens each input at its first reader and never writes one

        def attempt(where, memo=True):
            ins = tuple(t.detach() if where is None else t.detach().to(where) for t in inputs)
            got = tuple(outs[k] if where is None else outs[k].to(where) for k in fl)
            return TL.close_report(fn, ins, got, dtype=self.opts.torch_dtype, explain=False, memo=memo,
                                   tf32=bool(self.opts.allow_tf32) and self.opts.device == "cuda")
        try:
            rep = None
            est = getattr(self, "_ref_bytes", None)
            cpu = torch.device("cpu")
            for where, memo in ((None, True), (None, False), (cpu, True), (cpu, False)):
                need = None if est is None else int((DERIVE_RUNS if memo else 3.5) * est)
                if where is None and self.opts.device == "cuda" and (need is None or not gpu_room(
                        need, self.opts.torch_device, self._writes_state)):
                    continue        # these float64 runs do not fit beside the program on its GPU (or no estimate)
                if where is None and self.opts.device == "metal":
                    continue        # MPS has no float64: the derivation runs on host copies
                if where is cpu and memo and need is not None and not host_room(need):
                    continue        # nor in the host's free memory with the memo: without it
                try:
                    rep = attempt(where, memo)
                    break
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
            if rep is None:
                raise RuntimeError("no device could hold the derivation")
        except TL.VerifyMemoryError:
            # [TS1650] the derivation does not fit this machine: say so instead of a fault, and
            # never fall back silently to the weaker fixed bar
            raise
        except Exception as e:  # noqa: BLE001 (no derivation: the fixed bar stays the verdict, as before)
            self.derived_unavailable = True
            _verifier_fault(f"the derived bound of program {self.program.name!r}", e)
            return None
        self._derived_report = rep
        return {k: o for k, o in zip(fl, rep.outputs)}

    def _reference_program(self) -> Program:
        """The program the end to end float64 check runs: the program itself, or with ``mixed=True``
        the program with a range check after every value declared in 16 bits (emulate_precision
        range_only): exact arithmetic that overflows where the declared dtype overflows, so a float16
        loss scaler skips the steps the declared precision skips."""
        if not self.opts.mixed:
            return self._saturated_program()
        if getattr(self, "_range_ref", None) is None:
            from ..train.amp import LOW_DTYPES, emulate_precision
            self._range_ref = emulate_precision(self._saturated_program(), LOW_DTYPES, range_only=True)
        return self._range_ref

    def _saturated_program(self) -> Program:
        """The program with every finite float constant beyond the working dtype's range saturated as
        the compiled program holds it (``saturate_scalar``: a ``full`` value, a constant param), so
        the end to end references read the number the program computes with (SEM-FULL-6), not one
        no working dtype can hold. The program itself when nothing is out of range."""
        cached = getattr(self, "_sat_ref", None)
        if cached is not None:
            return cached
        prog, opts = self.program, self.opts
        if opts.torch_dtype == torch.float64:
            self._sat_ref = prog
            return prog
        data, nodes, changed = dict(prog.param_data), list(prog.nodes), False
        for p in prog.params:
            t = data.get(p.name)
            if isinstance(t, torch.Tensor) and t.is_floating_point() and p.type.dtype.is_floating_point:
                sat = saturate(t, const_dtype(opts, p.type.dtype))
                if sat is not t:
                    data[p.name], changed = sat, True
        for i, n in enumerate(nodes):
            if n.op == "full" and n.outputs:
                a = ref_attrs(n, const_dtype(opts, n.outputs[0].type.dtype))
                if a is not n.attrs:
                    n2 = copy.copy(n)
                    n2.attrs = a
                    nodes[i], changed = n2, True
        self._sat_ref = replace(prog, param_data=data, nodes=nodes) if changed else prog
        return self._sat_ref

    def _mixed_floor(self) -> float:
        """The float32 end to end bar of this program (its kernel count), the least a float32 island
        output is held to."""
        return 4.0 * kverify.BASE_TOL["float32"]

    def _mixed_bars(self, inputs, refs, decided=None) -> List[Optional[float]]:
        """End to end bars derived for the declared mixed precision (``mixed=True``). For every float
        output declared 32 bits or wider, evaluations of the declared precision independent of the
        compiled kernels: the reference interpreter on ``emulate_precision(program)`` with float32
        arithmetic (torch's float32 CPU kernels, every value rounded to its declared dtype: the 16 bit
        casts, contractions and activations of the policy, float32 everywhere else), rounding every
        16 bit value to nearest, toward zero, and to a random neighbour under MIXED_SAMPLES seeds (each
        at most one unit in the last place from round to nearest). ``e`` is the largest distance of
        any of them from the float64 reference (what the declared precision costs) or from the round
        to nearest one (how far one ulp of every 16 bit value moves the output: an output fed by few
        16 bit values, such as a bias gradient, can land one ulp away in any correct run). The bar is
        ``max(MIXED_FACTOR e, 4 x the float32 kernel bar)`` (over 0.1 the output is listed as ill
        conditioned in the declared precision). The same rule over the root mean square of the
        element errors gives each output a second bar (``rms_bar``, checked in the verdict): an
        output whose correct evaluations differ from float64 only in a few elements (a sign that
        cancels to noise) gets a largest element bar that covers those, and its other elements are
        still held to the rounding they really show, so a small error on every element is refused.
        Outputs declared in the working precision keep the working precision bar (None here). A
        master weight rounded to 16 bits, a dropped float32 island or a missing unscale moves an
        output far beyond it.
        ``decided``: the topk routes of this run, which ``refs`` took; every evaluation takes them too,
        so a route of their own never widens a bar.
        ``self.mixed_bounds`` records each output's numbers."""
        from ..train.amp import emulate_precision
        floor = self._mixed_floor()
        saved = iref.compute_dtype()
        iref.set_compute_dtype(torch.float32)
        cpu_in = [t.detach().cpu() for t in inputs]
        try:
            if getattr(self, "_emu_prog", None) is None:
                self._emu_prog = emulate_precision(self.program)
                self._emu_rtz = emulate_precision(self.program, rounding="toward_zero")
            if getattr(self, "_emu_rand", None) is None:
                self._emu_rand = [emulate_precision(self.program, rounding="random", seed=s)
                                  for s in range(1, MIXED_SAMPLES + 1)]
            emu = iref.run(self._emu_prog, *cpu_in, overrides=decided)
            others = [iref.run(self._emu_rtz, *cpu_in, overrides=decided)]
            for prog in self._emu_rand:
                others.append(iref.run(prog, *cpu_in, overrides=decided))
        except Exception as exc:  # noqa: BLE001 (no emulation: refuse rather than fall back to the loose bar)
            iref.set_compute_dtype(saved)
            raise ProgramMismatchError(
                f"[TS1480] compiled mixed precision program {self.program.name!r}: the declared precision "
                f"evaluation that derives the end to end bars failed ({type(exc).__name__}: {exc}); the "
                f"result is not returned.", program=self.program.name, stage="end_to_end") from exc
        iref.set_compute_dtype(saved)
        self.mixed_bounds = _declared_bounds(self.program.outputs, emu, others,
                                             [_rowpatch.dense(t) for t in refs], floor)
        return [None if b is None else b["bar"] for b in self.mixed_bounds]

    def _mixed_cut_verdict(self, i: int, inputs, outs, refs, decided=None) -> Optional[Dict[str, Any]]:
        """Output i is over its declared precision bar. Is it right given the other outputs it is
        computed from? AdamW's new weight is about lr times the sign of its new first moment: where the
        gradient cancels to rounding noise, a correct evaluation lands on either side, and every
        declared precision evaluation can land on the same side (their rounding errors share a bias).
        The moments are outputs with bars of their own, and they say which way this run went.

        The cuts are the outputs output i depends on that pass their own bars (both the largest element
        and the root mean square; integer and boolean outputs equal to float64), and for a kept output
        ``where(flag, old, new)`` of a scalar flag output that is false in this run, its ``new`` (the
        value the update read: the loss scaler did not skip). The part of the program from the program
        inputs and the cuts to output i is evaluated again with the compiled values of the cuts: float64
        (the reference) and the declared precision evaluations of _mixed_bars, which derive that part's
        bars. Output i is accepted only within both. Sound by composition: the cuts are right (their
        bars), and output i is what the program computes from them (this part's bars, from rounding
        alone: a wrong optimizer formula or an error planted on output i is still refused, a wrong
        gradient is refused at the cut). Returns the numbers, or None (no cut, an op with several
        outputs or a sub program on the path, or the part over its bars)."""
        from ..train.amp import LOW_DTYPES, emulate_precision
        prog = self.program
        ok: Dict[int, int] = {}
        for j, (v, o, r) in enumerate(zip(prog.outputs, outs, refs)):
            if j == i:
                continue
            if v.type.dtype.is_floating_point:
                b = self.mixed_bounds[j] if j < len(self.mixed_bounds) else None
                if b is None:
                    continue
                if _compare(v.name, o, r, b["bar"]).ok and _rms_error(o, r) <= b["rms_bar"]:
                    ok[id(v)] = j
            elif tuple(o.shape) == tuple(r.shape) and torch.equal(o.detach().cpu(), r.detach().cpu().to(o.dtype)):
                ok[id(v)] = j
        producer = {}
        for node in prog.nodes:
            for o in node.outputs:
                producer[id(o)] = node
        kept: Dict[int, int] = {}      # id of a kept output's new value -> that output's index
        for vid, j in ok.items():
            node = producer.get(vid)
            if node is None or node.op != "where" or not prog.outputs[j].type.dtype.is_floating_point:
                continue
            flag, _, new = node.inputs
            fj = ok.get(id(flag)) if flag is not None else None
            if (fj is not None and new is not None and outs[fj].numel() == 1
                    and not bool(outs[fj].detach().reshape(()).item())
                    and tuple(new.type.shape) == tuple(prog.outputs[j].type.shape)):
                kept[id(new)] = j
        need, cuts, stack, seen = [], [], [prog.outputs[i]], set()
        while stack:
            val = stack.pop()
            if id(val) in seen:
                continue
            seen.add(id(val))
            if val is not prog.outputs[i] and (id(val) in ok or id(val) in kept):
                cuts.append((val, ok.get(id(val), kept.get(id(val)))))
                continue
            node = producer.get(id(val))
            if node is None:
                continue                     # a program input or param
            if node.extra_outputs or any(isinstance(a, Program) for a in node.attrs.values()):
                return None
            need.append(node)
            stack.extend(x for x in node.inputs if x is not None)
        if not any(v.type.dtype.is_floating_point for v, _ in cuts):
            return None
        order = {id(n): k for k, n in enumerate(prog.nodes)}
        nodes = sorted({id(n): n for n in need}.values(), key=lambda n: order[id(n)])
        cut_vals = [v for v, _ in cuts]
        sub = Program(f"{prog.name}_cut_{prog.outputs[i].name}", list(prog.inputs) + cut_vals, list(prog.params),
                      prog.param_data, nodes, [prog.outputs[i]], dict(prog.symbols))
        ins = [t.detach().cpu() for t in inputs] + [outs[j].detach().cpu() for _, j in cuts]
        saved = iref.compute_dtype()
        try:
            ref = iref.run(emulate_precision(sub, LOW_DTYPES, range_only=True), *ins, overrides=decided)
            iref.set_compute_dtype(torch.float32)
            emu = iref.run(emulate_precision(sub), *ins, overrides=decided)
            others = [iref.run(emulate_precision(sub, rounding="toward_zero"), *ins, overrides=decided)]
            for sd in range(1, MIXED_SAMPLES + 1):
                others.append(iref.run(emulate_precision(sub, rounding="random", seed=sd), *ins, overrides=decided))
        except Exception:  # noqa: BLE001 (no evaluation of the part: the output stays refused)
            return None
        finally:
            iref.set_compute_dtype(saved)
        b = _declared_bounds(sub.outputs, emu, others, ref, self._mixed_floor())[0]
        if b is None:
            return None
        o = outs[i]
        err = _compare(prog.outputs[i].name, o, ref[0], b["bar"]).error
        rms = _rms_error(o, ref[0])
        if not (math.isfinite(err) and err <= b["bar"] and rms <= b["rms_bar"]):
            return None
        return {"cuts": [v.name for v, _ in cuts], "error": err, "bar": b["bar"], "rms": rms,
                "rms_bar": b["rms_bar"]}

    def _float32_reference(self, inputs, dev, replayed=None) -> Optional[List[torch.Tensor]]:
        """The reference interpreter computing in float32 instead of float64: the same IR ops, run
        by torch's own float32 kernels (accumulation in float32 included), on the program's own
        device (the CPU when that runs out of memory). It is an independent correct execution in this
        precision, so its distance from float64 says how ill conditioned each output is. The program's
        device, not the device the float64 end to end check happened to run on (``auto`` puts small
        checks on the CPU), so the number in the error and in the 4x acceptance does not depend on
        where that check ran (test_region_gpu_verify compares both reports). Only for float32
        programs (None otherwise, and the check stays as strict as before). ``dev`` is unused."""
        if self.opts.dtype != "float32":
            return None
        saved = iref.compute_dtype()
        iref.set_compute_dtype(torch.float32)
        try:
            est = getattr(self, "_ref_bytes", None)
            if self.opts.device == "cuda" and (est is not None and gpu_room(est // 2, self.opts.torch_device,
                                                                       self._writes_state)):
                try:
                    return iref.run(self._saturated_program(), *[t.detach() for t in inputs],
                                    device=self.opts.torch_device,
                                    overrides=replayed)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
            return iref.run(self._saturated_program(), *[t.detach().cpu() for t in inputs], overrides=replayed)
        except Exception as e:  # noqa: BLE001 (an op without a float32 path: no allowance, the check stays strict)
            _verifier_fault(f"the float32 reference of program {self.program.name!r}", e)
            return None
        finally:
            iref.set_compute_dtype(saved)

    # ------------------------------------------------------------------ the noise verdict

    def _noise_mode(self) -> bool:
        """Is this call's end to end check the noise verdict? float32 only (not mixed=True, which
        has its own declared precision bars, nor a program with an op the reference cannot model)."""
        if self.opts.dtype != "float32" or self.opts.mixed or not _derivable(self.program.nodes):
            return False
        return self.end_to_end == "noise" or (self.end_to_end == "auto" and self._writes_state)

    def _grouped_ref_run(self, prog: Program, ins, dev, dtype=None, overrides=None, capture=None,
                         groups=None):
        """_ref_run, one output group at a time when the run is on the CPU and its float64 outputs do
        not fit the host beside the checks (_reference_groups; ``groups`` given: those): a
        GroupedReference whose groups run the same nodes as the whole run (the other outputs dropped
        as computed), so every value and every captured decision is the one of the whole run. The
        first group runs at once and carries ``capture``. Else the plain _ref_run."""
        if groups is None and dev is None and not self.opts.mixed:
            groups = _reference_groups(prog, ins)
        if dev is not None or groups is None:
            return self._ref_run(prog, ins, dev, dtype=dtype, overrides=overrides, capture=capture)
        first = [capture]

        def run(part):
            cap, first[0] = first[0], None
            return self._ref_run(part, ins, None, dtype=dtype, overrides=overrides, capture=cap)
        refs = GroupedReference(prog, ins, groups, None, None, run=run)
        refs._load(0)          # the first group carries the capture
        return refs

    def _ref_run(self, prog: Program, ins, dev, dtype=None, overrides=None, capture=None) -> List[torch.Tensor]:
        """The reference interpreter on ``dev`` (the CPU when None or out of memory), computing in
        float64 or, with ``dtype=torch.float32``, in float32 by torch's own kernels: an independent
        float32 evaluation (never the compiled kernels). A float32 run on CUDA uses TF32 exactly when
        this program does, whatever PyTorch's global setting."""
        import contextlib
        from ..tf32flags import tf32_flags
        saved = iref.compute_dtype()
        flags = contextlib.ExitStack()
        if dtype is not None:
            iref.set_compute_dtype(dtype)
            if dev is not None and torch.device(dev).type == "cuda":
                want = bool(self.opts.allow_tf32)
                # process wide flags: held under the TF32 lock for the whole run, restored after
                flags.enter_context(tf32_flags(matmul=want, cudnn=want))
        try:
            if dev is not None:
                try:
                    return iref.run(prog, *[t.detach() for t in ins], device=dev, overrides=overrides,
                                    capture=capture, keep_patches=dtype is None and not self.opts.mixed)
                except Exception as e:  # noqa: BLE001 (the GPU is shared: the CPU runs this one)
                    if not device_oom(e):
                        raise
                    torch.cuda.empty_cache()
                    if capture is not None:
                        for k in capture:
                            capture[k] = None
            return iref.run(prog, *[t.detach().cpu() for t in ins], overrides=overrides, capture=capture,
                            keep_patches=dtype is None and not self.opts.mixed)
        finally:
            iref.set_compute_dtype(saved)
            flags.close()

    def _noise_levels(self):
        """Which outputs are judged from other outputs. Walking up from an output, every other float or
        integer output met is a cut (an AdamW step's new weight is p - lr m / (sqrt(v) + eps) of its
        new moments m and v, both outputs); the walk stops there. An output with cuts is judged on
        the part of the program between the program inputs and its cuts, run from the compiled values
        of the cuts (which are judged first, at a lower level), so a near zero gradient whose sign
        decides a whole update (AdamW's first step divides by |g|) is judged by the outputs that say
        which way it went. Returns ({output index: level}, [(level, judged, cuts, sub program)],
        {output index: its cuts})."""
        if getattr(self, "_noise_plan", None) is not None:
            return self._noise_plan
        prog = self.program
        out_at: Dict[int, int] = {}
        for j, v in enumerate(prog.outputs):
            out_at.setdefault(id(v), j)
        leaves = {id(v) for v in prog.inputs} | {id(p) for p in prog.params}
        producer = {id(o): n for n in prog.nodes for o in n.outputs}

        def opaque(n) -> bool:
            return bool(n.extra_outputs) or any(isinstance(a, Program) for a in n.attrs.values())
        cuts_of: Dict[int, set] = {}
        need_of: Dict[int, list] = {}
        for i, v in enumerate(prog.outputs):
            node = producer.get(id(v))
            if out_at[id(v)] != i or node is None or opaque(node):
                continue
            need, cuts, stack, seen, ok = [node], set(), list(node.inputs), set(), True
            while stack:
                x = stack.pop()
                if x is None or id(x) in seen or id(x) in leaves:
                    continue
                seen.add(id(x))
                j = out_at.get(id(x))
                if j is not None and j != i:
                    cuts.add(j)
                    continue
                m = producer.get(id(x))
                if m is None:
                    continue
                if opaque(m):
                    ok = False
                    break
                need.append(m)
                stack.extend(m.inputs)
            if ok and cuts:
                cuts_of[i], need_of[i] = cuts, need
        level: Dict[int, int] = {}

        def lv(i: int) -> int:
            if i not in level:
                level[i] = 0 if i not in cuts_of else 1 + max(lv(c) for c in cuts_of[i])
            return level[i]
        for i in range(len(prog.outputs)):
            lv(i)
        order = {id(n): k for k, n in enumerate(prog.nodes)}
        groups = []
        for L in range(1, max(level.values(), default=0) + 1):
            judged = sorted(i for i in cuts_of if level[i] == L)
            if not judged:
                continue
            cuts = sorted(set().union(*(cuts_of[i] for i in judged)))
            nodes = sorted({id(n): n for i in judged for n in need_of[i]}.values(), key=lambda n: order[id(n)])
            sub = Program(f"{prog.name}_noise_{L}", list(prog.inputs) + [prog.outputs[c] for c in cuts],
                          list(prog.params), prog.param_data, nodes, [prog.outputs[i] for i in judged],
                          dict(prog.symbols))
            groups.append((L, judged, cuts, sub))
        self._noise_plan = (level, groups, cuts_of)
        return self._noise_plan

    def _noise_flip(self, n: Node, taken, cap64, cap32, known,
                    factor: float = NOISE_FACTOR) -> Optional[Dict[str, Any]]:
        """The elements where decision node ``n`` went the other way in this run than in float64 (given
        the same earlier decisions), and whether each is a near tie: its float64 operands are within
        NOISE_FACTOR times the noise a correct float32 evaluation shows on them (the largest deviation
        of the operands' difference anywhere in the float32 evaluation, relative to their rms)."""
        o = _decision_value(n)
        nat = cap64.get(id(o))
        got = taken[id(o)]
        if nat is None or tuple(nat.shape) != tuple(got.shape):
            return None
        where = nat.device
        got = got.to(where)
        diff = got != nat.to(got.dtype)
        count = int(diff.sum())
        if not count:
            return None

        def val(x, cap):
            t = cap.get(id(x)) if id(x) in cap else known.get(id(x))
            return None if t is None else t.detach().to(where, torch.float64)

        def rms(t):
            f = t[torch.isfinite(t)]
            return float(f.pow(2).mean().sqrt()) if f.numel() else 0.0
        at = tuple(int(i) for i in diff.nonzero()[0])
        if n.op in _DECISION_OPS:
            vals = [(val(x, cap64), val(x, cap32)) for x in n.inputs[:2]]
            if any(a is None or b is None for a, b in vals):
                return None
            (a64, a32), (b64, b32) = [(torch.broadcast_to(a, nat.shape), torch.broadcast_to(b, nat.shape))
                                      for a, b in vals]
            d64, d32 = a64 - b64, a32 - b32
            scale = max(rms(a64), rms(b64))
            lhs, rhs = float(a64[at]), float(b64[at])
            names = (n.inputs[0].name, n.inputs[1].name)
        elif n.op in _WINDOW_DECISION_OPS:    # max pool: the value of the cell each window chose
            x64, x32 = val(n.inputs[0], cap64), val(n.inputs[0], cap32)
            if x64 is None or x32 is None:
                return None

            def cell(x, idx):                 # no cell (-1: a NaN maximum, or only padding) is never a tie
                idx = idx.to(torch.int64).flatten(2)
                v = x.flatten(2).gather(2, idx.clamp_min(0))
                return torch.where(idx >= 0, v, torch.full_like(v, math.nan)).reshape(got.shape)
            lhs_t, rhs_t = cell(x64, got), cell(x64, nat)
            d64 = lhs_t - rhs_t
            d32 = cell(x32, got) - cell(x32, nat)
            scale = rms(x64)
            lhs, rhs = float(lhs_t[at]), float(rhs_t[at])
            names = (n.inputs[0].name, "window")
        elif n.op in _ROUTE_DECISION_OPS:     # topk, sort: the score of the entry at each place
            x64, x32 = val(n.inputs[0], cap64), val(n.inputs[0], cap32)
            if x64 is None or x32 is None or x64.dim() == 0:
                return None
            d = n.attrs.get("dim", -1) % x64.dim()
            gi, ni = got.to(torch.int64), nat.to(torch.int64)
            if n.op == "sort":
                # a sort's indices are a permutation of the row: a duplicate or missing index (a lost
                # or doubled element) is no order decision at all, so it is refused whatever the values
                full = x64.shape[d]
                perm = (gi.shape[d] == full and bool(((gi >= 0) & (gi < full)).all())
                        and torch.equal(gi.sort(dim=d).values,
                                        torch.arange(full, device=gi.device).reshape(
                                            [full if k == d else 1 for k in range(gi.dim())]).expand_as(gi)))
                bad_idx = None if perm else "the indices are not a permutation of the row"
            else:
                # topk's k places are not a permutation: each index must lie in the row and name a
                # different entry (a doubled entry is a lost route, never an order decision)
                full = x64.shape[d]
                inside = bool(((gi >= 0) & (gi < full)).all())
                srt = gi.sort(dim=d).values
                distinct = gi.shape[d] < 2 or bool((srt.narrow(d, 1, gi.shape[d] - 1)
                                                    != srt.narrow(d, 0, gi.shape[d] - 1)).all())
                bad_idx = (None if inside and distinct else
                           "the indices are not distinct places of the row" if inside else
                           "an index lies outside the row")
            if bad_idx:
                at = tuple(int(i) for i in diff.nonzero()[0])
                return {"value": o.name, "op": n.op, "lhs": n.inputs[0].name, "rhs": f"dim {d}",
                        "count": count, "at": list(at), "lhs_value": math.nan, "rhs_value": math.nan,
                        "margin": math.inf, "max_margin": math.inf, "noise": 0.0, "near": False,
                        "source": n.source, "detail": bad_idx}
            gi, ni = gi.clamp(0, x64.shape[d] - 1), ni.clamp(0, x64.shape[d] - 1)
            lhs_t, rhs_t = x64.gather(d, gi), x64.gather(d, ni)
            # place j of a correct run holds a score within twice the scores' error of float64's j-th
            # (order statistics move by at most the largest error); equal scores (-inf of a mask, two
            # NaN) tie
            same = (lhs_t == rhs_t) | (lhs_t.isnan() & rhs_t.isnan())
            d64 = torch.where(same, torch.zeros_like(lhs_t), lhs_t - rhs_t)
            d32 = x32.gather(d, gi) - x32.gather(d, ni)
            scale = rms(x64)
            lhs, rhs = float(lhs_t[at]), float(rhs_t[at])
            names = (n.inputs[0].name, f"dim {d}")
        elif _round16(n):                     # a 16 bit rounding: the operand against the picked interval
            x64, x32 = val(n.inputs[0], cap64), val(n.inputs[0], cap32)
            if x64 is None or x32 is None or tuple(x64.shape) != tuple(got.shape):
                return None
            g64, n64 = got.to(torch.float64), nat.to(torch.float64)
            diff = diff & ~(g64.isnan() & n64.isnan())          # two NaN are the same pick
            count = int(diff.sum())
            if not count:
                return None
            at = tuple(int(i) for i in diff.nonzero()[0])
            # the edge of the interval that rounds to this run's pick, on the float64 operand's side:
            # a correct float32 operand past that edge picks it. Its distance from the float64
            # operand is the margin, judged against the float32 evaluation's noise as a comparison
            # is (relative to the operand's rms: a tiny element whose float32 error spans several of
            # its own grid steps is still within noise). For a neighbour of float64's pick the edge
            # is their midpoint; a pick farther away has its edge farther away. Elsewhere the edge
            # is the float64 operand itself, so d32 - d64 is the float32 evaluation's deviation on
            # every element (the noise).
            dt = n.attrs["dtype"]
            g16 = got.to(dt)
            toward = torch.where(x64 > g64, math.inf, -math.inf).to(dt)
            nb = torch.nextafter(g16, toward).to(torch.float64)
            edge = torch.where(diff, (g64 + nb) * 0.5, x64)
            d64, d32 = x64 - edge, x32 - edge
            off = ~torch.isfinite(edge) | (g16.to(torch.float64) != g64)     # no pick of this grid at all
            d64 = torch.where(diff & off, torch.full_like(d64, math.inf), d64)
            scale = rms(x64)
            lhs, rhs = float(g64[at]), float(n64[at])
            names = (n.inputs[0].name, f"{str(n.attrs['dtype']).replace('torch.', '')} grid")
        else:                                 # argmax / argmin: the value at each index
            if self._sixteen():
                # a 16 bit program: judged by the proven band from float64 alone (SEM-ARGMAX-6), no
                # measured noise (a measured term would let a bad kernel widen its own tolerance)
                return self._index_flip(n, o, got, nat, diff, count, val(n.inputs[0], cap64))
            x64, x32 = val(n.inputs[0], cap64), val(n.inputs[0], cap32)
            if x64 is None or x32 is None:
                return None
            dim = n.attrs.get("dim")

            def take(x, idx):
                idx = idx.to(torch.int64)
                if dim is None:
                    return x.reshape(-1)[idx.reshape(-1)].reshape(idx.shape)
                d = dim % x.dim()
                ix = idx if n.attrs.get("keepdim", False) else idx.unsqueeze(d)
                g = x.gather(d, ix)
                return g if n.attrs.get("keepdim", False) else g.squeeze(d)
            lhs_t, rhs_t = take(x64, got), take(x64, nat)
            d64 = lhs_t - rhs_t
            d32 = take(x32, got) - take(x32, nat)
            scale = rms(x64)
            lhs, rhs = float(lhs_t[at]), float(rhs_t[at])
            names = (n.inputs[0].name, f"dim {dim}")
        fin = torch.isfinite(d64) & torch.isfinite(d32)
        gaps = d64[diff].abs()
        gap = float(gaps.max()) if bool(torch.isfinite(gaps).all()) else math.inf
        rel = (lambda q: q / scale if scale > 0 else (0.0 if q == 0 else math.inf))
        local = None
        if n.op in _ONE_INPUT_DECISION_OPS:
            local = self._local_noise(n, x64, x32, d64, d32, lhs_t, rhs_t, scale,
                                      (d, gi, ni) if n.op in _ROUTE_DECISION_OPS else None)   # positional: patched in tests
        if local is None:
            noise = float((d32 - d64)[fin].abs().max()) if bool(fin.any()) else math.inf
            if n.op in _ONE_INPUT_DECISION_OPS:   # each of the two values carries its own noise
                noise = max(noise, 2.0 * float((x32 - x64)[torch.isfinite(x32 - x64)].abs().max()))
            margin, noise_rel = rel(gap), rel(noise)
            near = math.isfinite(margin) and margin <= factor * max(noise_rel, 2.0 ** -24)
        else:
            # every flipped window (or slice) is judged by its OWN noise: the largest deviation of the
            # float32 evaluation in the cells it decides among, and 2^-24 of its own two values
            # (at most of the rms). A
            # tensor wide maximum would let one large or ill conditioned region widen the band of
            # every other window (review M5)
            noise_e, floor_e = local
            band = factor * torch.maximum(noise_e, floor_e)
            g, b = d64.abs()[diff], band[diff]
            ok = torch.isfinite(g) & (g <= b)
            near = bool(ok.all())
            worst = torch.where(torch.isfinite(g), g / b.clamp_min(1e-300), torch.full_like(g, math.inf))
            at_worst = int(worst.argmax())
            margin, noise_rel = rel(gap), rel(float(noise_e[diff][at_worst]))
            at = tuple(int(i) for i in diff.nonzero()[at_worst])
            lhs, rhs = float(lhs_t[at]), float(rhs_t[at])
        return {"value": o.name, "op": n.op, "lhs": names[0], "rhs": names[1], "count": count, "at": list(at),
                "lhs_value": lhs, "rhs_value": rhs, "margin": rel(abs(lhs - rhs)), "max_margin": margin,
                "noise": noise_rel, "near": near, "source": n.source}

    def _index_values(self) -> set:
        """id of every argmax and argmin output of a float operand: a 16 bit program adjudicates
        their indices up front by the proven band (SEM-ARGMAX-6) and replays them."""
        if getattr(self, "_index_ids", None) is None:
            self._index_ids = {id(n.outputs[0]) for n in self.program.nodes
                               if n.op in _INDEX_DECISION_OPS and n.outputs and n.inputs
                               and n.inputs[0] is not None and n.inputs[0].type.dtype.is_floating_point}
        return self._index_ids

    def _producer_tolerance(self, v: Value) -> Optional[float]:
        """The tolerance the region check of the step that produced ``v`` holds it to (the error bound
        of that kernel, kernel/verify.py: |out - ref| <= tol * max(|ref|, floor)), or None when no
        region check outputs ``v`` (a value made and consumed inside one region)."""
        for _, st in self.plan.all_steps():
            chk = getattr(st, "check", None)
            for entry in getattr(chk, "outs", None) or ():
                if entry[0] is v and entry[1] == "f":
                    return float(chk.tols.get(id(v), chk.tol))
        return None

    def _index_flip(self, n: Node, o: Value, got, nat, diff, count: int, x64) -> Dict[str, Any]:
        """SEM-ARGMAX-6: the argmax (argmin) indices of a 16 bit program that differ from float64's.
        Each is a correct answer when its float64 value lies within the proven band of the float64
        extreme: half a working dtype step at the extreme plus the error bound of the kernel that
        produced the values (its region check tolerance times max(|extreme|, floor), the floor
        FLOOR_DEFAULT times the rms, at most the largest magnitude, as kernel/verify.py states it).
        Values equal after 16 bit rounding resolve to the first index (SEM-ARGMAX-2), so a correct
        kernel may return an index float64 does not. Refused with ``near`` False: an index outside
        the band, outside the searched slice, a NaN chosen against a number (or the reverse), or
        values no region check bounds."""
        dim = n.attrs.get("dim")
        keep = n.attrs.get("keepdim", False)
        sign = 1.0 if n.op == "argmax" else -1.0

        def refusal(detail, at=None):
            at = at if at is not None else tuple(int(i) for i in diff.nonzero()[0])
            return {"value": o.name, "op": n.op, "lhs": n.inputs[0].name, "rhs": f"dim {dim}", "count": count,
                    "at": list(at), "lhs_value": math.nan, "rhs_value": math.nan, "margin": math.inf,
                    "max_margin": math.inf, "noise": 0.0, "near": False, "source": n.source,
                    "detail": detail, "tie_rule": True}
        if x64 is None:
            return refusal("the float64 values it decided on are not available")
        gi, ni = got.to(torch.int64).to(x64.device), nat.to(torch.int64).to(x64.device)
        size = x64.numel() if dim is None else (x64.shape[dim % x64.dim()] if x64.dim() else 1)
        if not bool(((gi >= 0) & (gi < size)).all()):
            return refusal("an index lies outside the searched slice")
        tol = self._producer_tolerance(n.inputs[0])
        if tol is None:
            return refusal(f"%{n.inputs[0].name} is made inside the region that decides on it, so no region "
                           f"check bounds the values the kernel compared")

        def take(x, idx):
            if dim is None or x.dim() == 0:
                return x.reshape(-1)[idx.reshape(-1)].reshape(idx.shape)
            d = dim % x.dim()
            ix = idx if keep else idx.unsqueeze(d)
            g = x.gather(d, ix)
            return g if keep else g.squeeze(d)
        lhs_t, rhs_t = take(x64, gi), take(x64, ni)          # the chosen value, the float64 extreme
        same = (lhs_t == rhs_t) | (lhs_t.isnan() & rhs_t.isnan())
        short = torch.where(same, torch.zeros_like(lhs_t), sign * (rhs_t - lhs_t))
        fin = x64[torch.isfinite(x64)]
        rms = float(fin.pow(2).mean().sqrt()) if fin.numel() else 0.0
        top = float(fin.abs().max()) if fin.numel() else 0.0
        floor = max(min(kverify.FLOOR_DEFAULT * rms, top), kverify.SCALE_FLOOR)
        band = _half_step(rhs_t, self.opts.torch_dtype) + tol * torch.clamp(rhs_t.abs(), min=floor)
        g, b = short[diff], band[diff]
        ok = torch.isfinite(g) & torch.isfinite(b) & (g <= b)
        # a NaN against a number (short is NaN) is never a tie: the worst, refused
        ratio = torch.where(torch.isfinite(g) & torch.isfinite(b), g / b.clamp_min(1e-300),
                            torch.full_like(g, math.inf))
        w = int(ratio.argmax())
        at = tuple(int(i) for i in diff.nonzero()[w])
        rel = (lambda q: q / rms if rms > 0 else (0.0 if q == 0 else math.inf))
        gw, bw = float(g[w]), float(b[w])
        return {"value": o.name, "op": n.op, "lhs": n.inputs[0].name, "rhs": f"dim {dim}", "count": count,
                "at": list(at), "lhs_value": float(lhs_t[at]), "rhs_value": float(rhs_t[at]),
                "margin": rel(abs(float(lhs_t[at]) - float(rhs_t[at]))), "max_margin": rel(gw),
                "noise": rel(bw), "near": bool(ok.all()), "source": n.source, "tie_rule": True,
                "short": gw, "band": bw, "tolerance": tol}

    def _local_noise(self, n: Node, x64, x32, d64, d32, lhs_t, rhs_t, scale: float, pair_idx=None):
        """(noise, floor) per decided element of an argmax, argmin or max pool gradient, or None when
        the decision's cells cannot be laid out (then the tensor wide maximum is used). ``noise`` is
        the largest |x32 - x64| over the cells the element decides among (its window, its slice, or
        the whole tensor for an argmax without dim), doubled for the two values, and never below the
        measured difference of the pair; ``floor`` is 2^-24 of the larger of the two values or of the
        tensor's rms, whichever is smaller. Both are at most their tensor wide forms, so this band is
        never wider than the tensor wide one. A sort or topk (``pair_idx`` = (dim, the run's indices,
        float64's)) compares two values at each place, so its noise is their OWN two errors, never the row's largest:
        one large, imprecise value in the row must not widen the band of two small ones (review 11-30)."""
        dx = (x32 - x64).abs()
        dx = torch.where(torch.isfinite(dx), dx, torch.zeros_like(dx))
        try:
            if n.op in _WINDOW_DECISION_OPS:
                from ..ir.reference import _pair
                a = n.attrs
                k = _pair(a["kernel_size"])
                w = torch.nn.functional.max_pool2d(
                    dx, k, _pair(a.get("stride") or a["kernel_size"]), _pair(a.get("padding", 0)),
                    _pair(a.get("dilation", 1)), ceil_mode=bool(a.get("ceil_mode", False)))
            elif pair_idx is not None:             # sort, topk: the two compared values' own errors
                pd, pg, pn = pair_idx
                w = 0.5 * (dx.gather(pd, pg) + dx.gather(pd, pn))
            elif n.op in _ROUTE_DECISION_OPS:
                w = dx.amax(n.attrs.get("dim", -1) % x64.dim(), keepdim=True).expand(d64.shape)
            elif n.attrs.get("dim") is None:
                w = dx.amax().expand(d64.shape)
            else:
                d = n.attrs["dim"] % x64.dim()
                w = dx.amax(d, keepdim=bool(n.attrs.get("keepdim", False)))
        except Exception:  # noqa: BLE001 (no window layout: the tensor wide maximum)
            return None
        if tuple(w.shape) != tuple(d64.shape):
            return None
        pair = (d32 - d64).abs()
        pair = torch.where(torch.isfinite(pair), pair, torch.zeros_like(pair))
        floor = 2.0 ** -24 * torch.maximum(lhs_t.abs(), rhs_t.abs()).clamp_max(scale)
        floor = torch.where(torch.isfinite(floor), floor, torch.zeros_like(floor))
        return torch.maximum(pair, 2.0 * w), floor

    def _noise_bar(self, e: float, numel: int, level: int, tol: float) -> float:
        """NOISE_FACTOR times the float32 evaluation's distance ``e``, at least NOISE_FLOOR, at least
        the fixed bar for a small output not judged from other outputs (and the fixed bar when the
        evaluation gave no number), at most NOISE_CAP."""
        b = NOISE_FACTOR * e if math.isfinite(e) else tol
        b = max(b, NOISE_FLOOR)
        if level == 0 and numel < NOISE_SMALL:
            b = max(b, tol)
        return min(b, NOISE_CAP)

    def _f32_device(self):
        """Where an independent float32 evaluation of the whole program runs: the program's GPU
        when it fits beside the program (``gpu_room``, half the float64 estimate ``_ref_bytes``), else
        the CPU, with the same float32 math. Before, it always took the GPU and fell back only on an
        out of memory error, outside the headroom every other first call check keeps: a small GPT
        step's checked first call reached 934 MiB above its base on an RTX 5060 laptop GPU, over its
        1.2x bar of 662 (eager 552; tests/test_train_memory.py, 2026-11-28)."""
        if self.opts.device != "cuda":
            return None
        est = getattr(self, "_ref_bytes", None)
        if est is None or not gpu_room(est // 2, self.opts.torch_device, self._writes_state):
            return None         # no estimate (it raised, TS1655) is not "it fits": the CPU
        return self.opts.torch_device

    def _noise_misses(self, inputs, outs, over, misses):
        """The float outputs over their noise bar, judged by the bound derived from the program
        (``_derived_verdict``, docs/TOLERANCE.md: error model runs in which every op result gets the
        error a correct kernel can make, a per element bound and an RMS limit). The noise bar is
        NOISE_FACTOR times the distance of ONE independent float32 evaluation, one draw of each sum's
        rounding: a sum whose terms cancel (a layer norm bias gradient over 1024 tokens, squared into
        AdamW's second moment) can land near float64 by chance and leave a correct kernel's output 9x
        as far (G14, 2026-11-29: 3.36e-06 against a bar of 2.91e-06). Such an output passes only within
        its derived bound; the derivation never accepts what it does not model. Returns the first
        refusal as (index, check, row), or None when the derivation accepts every miss."""
        derived = self._derived_verdict(inputs, outs, over) or {}
        for i, c, row in misses:
            d = derived.get(i)
            if d is not None and d.ok:
                # never silent: the output is named with how far over its noise bar it is
                x = c.error / c.tol if c.tol > 0 else math.inf
                note = (f"%{row['output']}: accepted by derived bound ({x:.3g}x of noise bar; error {c.error:.3g}, "
                        f"noise bar {c.tol:.3g}, {d.worst_ratio:.3g} of its derived bound)")
                row["derived"] = {"worst_ratio": d.worst_ratio, "rms_ratio": d.rms_ratio}
                row["accepted"] = note
                self.derived_accepts.append({"output": row["output"], "error": c.error, "noise_bar": c.tol,
                                             "of_noise_bar": x, "worst_ratio": d.worst_ratio,
                                             "rms_ratio": d.rms_ratio, "verdict": note})
                import logging
                logging.getLogger("truestar.verify").info("program %r: %s", self.program.name, note)
                continue
            row["derived_detail"] = ("could not be computed" if d is None else
                                     d.detail or f"{d.bad} of {d.total} elements, worst {d.worst_ratio:.3g}x its bound")
            return i, c, row
        return None

    def _noise_verdict(self, inputs, outs, rt, dev) -> bool:
        """The end to end check of a float32 training step (end_to_end="noise"; docs/TRAINING.md,
        What is checked, and when). False when it cannot run (no float32 evaluation of an op): the older
        rules then judge the call. Raises ProgramMismatchError on a refusal."""
        prog = self.program
        taken = {vid: t for vid, t in (rt.decisions or {}).items() if t is not None}
        over = taken or None
        f32dev = self._f32_device()
        try:
            refs, e32, flips = self._replay_decisions(inputs, taken, dev)
        except Exception as e:  # noqa: BLE001 (no float32 path for an op: the older rules decide)
            _verifier_fault(f"the decision replay of program {self.program.name!r}", e)
            return False
        self.end_to_end_device = "cpu" if dev is None else str(dev)
        tol = self.end_to_end_tolerance()
        level, groups, cuts_of = self._noise_levels()
        rows: List[Dict[str, Any]] = []
        worst = 0.0
        fail = None
        misses: List[Any] = []      # (index, check, row): float outputs over the noise bar alone

        def judge(i, o, r, e, lvl, via):
            nonlocal worst, fail
            v = prog.outputs[i]
            if kind_of(v.type.dtype) != "f":
                c = _compare(v.name, o, r, 0.0)
                e_err, bar = 0.0, 0.0
            else:
                e_err = _compare(v.name, e, r, 0.0).error if e is not None else math.nan
                bar = self._noise_bar(e_err, o.numel(), lvl, tol)
                c = _compare(v.name, o, r, bar)
            row = {"output": v.name, "error": c.error, "bar": bar, "float32_error": e_err, "level": lvl,
                   "via": [prog.outputs[j].name for j in via]}
            rows.append(row)
            if c.ok:
                worst = max(worst, c.error if math.isfinite(c.error) else 0.0)
            elif kind_of(v.type.dtype) == "f" and not c.detail and math.isfinite(c.error):
                misses.append((i, c, row))
            elif fail is None:
                fail = (i, c, row)

        for i, (o, r, e) in enumerate(zip(outs, refs, e32)):
            if level.get(i, 0) == 0:
                judge(i, o, r, e, 0, ())
        del refs, e32
        for L, judged, cuts, sub in groups:
            if fail is not None:
                break
            feed = list(inputs) + [outs[c] for c in cuts]
            try:
                # one output group at a time on the CPU when they do not fit (_grouped_ref_run)
                r_sub = self._grouped_ref_run(sub, feed, dev, overrides=over)
                sub_groups = getattr(r_sub, "groups", None)
                e_sub = (self._grouped_ref_run(sub, feed, None, dtype=torch.float32, overrides=over,
                                               groups=sub_groups)
                         if sub_groups is not None and f32dev is None else
                         self._ref_run(sub, feed, f32dev, dtype=torch.float32, overrides=over))
            except Exception as e:  # noqa: BLE001 (refuse rather than skip: no verdict for these outputs)
                _verifier_fault(f"a part of program {self.program.name!r} for the noise verdict", e)
                r_sub = e_sub = None
            for k, i in enumerate(judged):
                if r_sub is None:
                    c = _compare(prog.outputs[i].name, outs[i], outs[i], 0.0)
                    c.detail = "the part of the program it is judged on could not be evaluated"
                    fail = fail or (i, c, {"output": prog.outputs[i].name, "level": L, "via": []})
                    continue
                judge(i, outs[i], r_sub[k], e_sub[k], L, sorted(cuts_of[i]))
        if misses and fail is None:
            fail = self._noise_misses(inputs, outs, over, misses)
            worst = max([worst] + [c.error for _, c, row in misses if row.get("derived")])
        self.noise_bounds = rows
        regions = (f"Every region matched its own reference on these inputs (largest region error "
                   f"{rt.stats['max_error']:.3g} over {rt.stats['checks']} checks)")
        self._refuse_far_flips(flips, rt)
        if fail is not None:
            i, c, row = fail
            v = prog.outputs[i]
            how = (f"judged from the compiled outputs {', '.join('%' + n for n in row['via'])} it is computed "
                   f"from" if row.get("via") else "judged on the whole program")
            if kind_of(v.type.dtype) != "f" or "float32_error" not in row:
                why = _why(c)
            else:
                why = (f"relative error {c.error:.3g} > bar {c.tol:.3g}, {NOISE_FACTOR:g}x the distance "
                       f"{row['float32_error']:.3g} from float64 of an independent float32 evaluation of the "
                       f"same program (the reference interpreter in float32, taking this run's decisions), at "
                       f"least {NOISE_FLOOR:.3g}" + (f" and the fixed bar {tol:.3g} for an output this small"
                                                    if row["level"] == 0 and outs[i].numel() < NOISE_SMALL else ""))
                if row.get("derived_detail"):
                    why += f"; the bound derived from the program (docs/TOLERANCE.md): {row['derived_detail']}"
                if c.tol >= NOISE_CAP:
                    why += (f"; capped at {NOISE_CAP:g}: float32 cannot compute this output to that accuracy "
                            f"on these inputs (ill conditioned)")
            ties = (f"\n  {sum(f['count'] for f in flips)} decision(s) were taken the other way than float64 on "
                    f"near ties and replayed ({_describe_flips(flips)})." if flips else "")
            raise ProgramMismatchError(
                f"compiled program {prog.name!r} on {self.opts.device} ({self.opts.dtype}) does not match the "
                f"float64 reference interpreter end to end.\n  region {prog.name} (whole program), output "
                f"%{v.name} ({how}): {why}.{ties}\n  op: {self._producer(v)}. {regions}, so values are wired "
                f"wrongly between regions or a value is computed or stored in a narrower dtype than declared."
                f"\nThe result was not returned.",
                program=prog.name, region=prog.name, op=self._producer(v), value=v.name,
                error=c.error, tolerance=c.tol, stage="end_to_end")
        self.near_ties = flips
        self.max_error = max(self.max_error, worst)
        self._warn_near_ties(flips, stacklevel=5)
        if not self._writes_state:
            # end_to_end="noise" asked for on a call that writes no state: an output over the fixed bar
            # is named like under the other rules (a training step logs its accepts, _noise_misses)
            self._note_derived_accepts(
                [dict({"output": r["output"], "error": r["error"], "fixed_bar": tol, "noise_bar": r["bar"],
                       "float32_error": r["float32_error"]}, **(r.get("derived") or {}))
                 for r in rows if "float32_error" in r and math.isfinite(r["error"])], tol)
        return True

    # ------------------------------------------------------------------ decisions, shared by every verdict

    def _window_replay(self) -> bool:
        """Does a verified call record max pool winners? Every float32 call (not mixed=True): the noise
        of a decision is measured by an independent float32 evaluation, which says nothing about
        another working precision, so other dtypes keep their rules unchanged."""
        return self.opts.dtype == "float32" and not self.opts.mixed

    def _route_replay(self) -> bool:
        """Does a verified call record topk routes? Where an independent evaluation of this precision
        measures the scores' noise: float32 (torch's own float32 kernels), mixed=True (the declared
        precision, emulate_precision) and a 16 bit program (12-01): the reference rounding every
        value to its declared 16 bit dtype (emulate_precision) is the independent evaluation. Before,
        a float16 routed MoE whose router chose another expert on a near tie than float64 failed end
        to end (0.151 against 0.0635, every region passing alone): the float64 reference ran the other
        expert. A value declared wider than the 16 bit working precision is not rounded there, so its
        noise is underestimated: a flip on it is judged far and refused, never wrongly accepted."""
        return self.opts.dtype in ("float32", "float16", "bfloat16") or bool(self.opts.mixed)

    def _sixteen(self) -> bool:
        """A 16 bit program without mixed=True: its decisions' noise is measured by emulate_precision."""
        return self.opts.dtype in ("float16", "bfloat16") and not self.opts.mixed

    def _noise_factor(self) -> float:
        """A decision is a near tie within this many times the measured noise of its operands:
        NOISE_FACTOR for float32, the mixed bars' MIXED_FACTOR for the declared mixed precision."""
        return MIXED_FACTOR if (self.opts.mixed or self._sixteen()) else NOISE_FACTOR

    def _noise_name(self) -> str:
        if self._sixteen():
            return f"{self.opts.dtype} (emulated)"
        return f"{self.opts.dtype} mixed precision" if self.opts.mixed else "float32"

    def _window_values(self) -> set:
        """id of every value whose recorded decision every verdict adjudicates up front and replays:
        max pool window winners and topk routes."""
        if getattr(self, "_window_ids", None) is None:
            self._window_ids = {id(_decision_value(n)) for n in self.program.nodes
                                if n.op in _WINDOW_DECISION_OPS + _ROUTE_DECISION_OPS and n.outputs}
        return self._window_ids

    def _scores_program(self, want) -> Program:
        """mixed=True: the part of the program that computes the float values ``want`` (ids: what the
        decisions read), every value rounded to its declared dtype (emulate_precision)."""
        from ..train.amp import emulate_precision
        prog = self.program
        producer = {id(o): n for n in prog.nodes for o in n.outputs}
        outs = [o for n in prog.nodes for o in n.outputs if id(o) in want and o.type.dtype.is_floating_point]
        need, stack = set(), list(outs)
        while stack:
            n = producer.get(id(stack.pop()))
            if n is None or id(n) in need:
                continue
            need.add(id(n))
            stack.extend(x for x in n.inputs if x is not None)
        sub = Program(f"{prog.name}_scores", list(prog.inputs), list(prog.params), prog.param_data,
                      [n for n in prog.nodes if id(n) in need], outs, dict(prog.symbols))
        if self._sixteen():
            return _round_every_float(sub, torch.float16 if self.opts.dtype == "float16" else torch.bfloat16)
        return emulate_precision(sub)

    def _replay_decisions(self, inputs, taken, dev, lazy: bool = False, extra=None):
        """(refs, e32, flips) for the decisions ``taken`` ({id(value): what this run decided}): the
        float64 reference taking them, an independent float32 evaluation taking them too (so its
        distance from that reference is rounding, not a tie), and every decision that differs from
        float64's own with its near tie numbers (_noise_flip).

        ``lazy`` (the older rules, which need no float32 outputs): the float32 evaluation runs only
        when a decision differs, and e32 is None. If it cannot run there (an op without a float32
        path), the noise is taken as zero: only a gap within NOISE_FACTOR * 2^-24 of the rms is a
        near tie. Not lazy: its failure is raised (the noise verdict then leaves the call to the
        older rules)."""
        prog = self.program
        known = {id(v): t.detach() for v, t in zip(prog.inputs, inputs)}
        for p in prog.params:
            known[id(p)] = prog.param_data[p.name]
        dec_nodes = [n for n in prog.nodes if n.outputs and id(_decision_value(n)) in taken]
        want = set()
        for n in dec_nodes:
            want.add(id(_decision_value(n)))
            for x in n.inputs[:1 if n.op in _ONE_INPUT_DECISION_OPS or _round16(n) else 2]:
                if x is not None and id(x) not in known:
                    want.add(id(x))
        cap64: Dict[int, Any] = dict.fromkeys(want)
        cap32: Dict[int, Any] = dict.fromkeys(want)
        over = taken or None
        if extra:            # W8A8 quant_linear boundaries: taken as given, never judged as decisions
            over = {**(over or {}), **extra}
        f32dev = self._f32_device()
        # on the CPU, one output group at a time when the float64 outputs do not fit beside the checks
        # (2026-11-30: the 94M Llama AdamW step's whole program replay held every output at once)
        refs = self._grouped_ref_run(self._reference_program(), inputs, dev, overrides=over,
                                     capture=cap64 if want else None)
        groups = getattr(refs, "groups", None)

        def differs(n):
            nat, got = cap64.get(id(_decision_value(n))), taken[id(_decision_value(n))]
            return (nat is not None and tuple(nat.shape) == tuple(got.shape)
                    and bool((got.to(nat.device) != nat.to(got.dtype)).any()))
        e32 = None
        if not lazy:
            if groups is not None and f32dev is None:
                e32 = self._grouped_ref_run(prog, inputs, None, dtype=torch.float32, overrides=over,
                                            capture=cap32 if want else None, groups=groups)
            else:
                e32 = self._ref_run(prog, inputs, f32dev, dtype=torch.float32, overrides=over,
                                    capture=cap32 if want else None)
        elif any(differs(n) for n in dec_nodes):
            if self._sixteen() and all(n.op in _INDEX_DECISION_OPS for n in dec_nodes if differs(n)):
                pass        # only argmax / argmin differ: the proven band needs float64 alone (_index_flip)
            else:
                try:
                    # mixed=True: the declared precision is the independent evaluation, not float32 everywhere
                    self._ref_run(self._scores_program(want) if (self.opts.mixed or self._sixteen()) else prog,
                                  inputs, f32dev,
                                  dtype=torch.float32, overrides=over, capture=cap32)
                except Exception as e:  # noqa: BLE001 (no float32 evaluation: no measured noise, the floor alone)
                    _verifier_fault(f"the float32 scores of program {self.program.name!r}", e)
                    cap32 = cap64
        else:
            return refs, None, []
        flips = [f for f in (self._noise_flip(n, taken, cap64, cap32, known, self._noise_factor())
                             for n in dec_nodes) if f]
        return refs, e32, flips

    def _refuse_far_flips(self, flips, rt) -> None:
        """Raise for decisions taken the other way than float64 away from a near tie."""
        bad = [f for f in flips if not f["near"]]
        if not bad:
            return
        prog = self.program
        far = max(f["max_margin"] for f in bad)
        regions = (f"Every region matched its own reference on these inputs (largest region error "
                   f"{rt.stats['max_error']:.3g} over {rt.stats['checks']} checks)")
        idx = [f for f in bad if f.get("tie_rule")]
        if idx:
            f = idx[0]
            why = (f["detail"] if f.get("detail") else
                   f"at {f['at']} the chosen index's float64 value {f['lhs_value']:.6g} is {f['short']:.3g} short of "
                   f"the float64 extreme {f['rhs_value']:.6g}, beyond the proven band {f['band']:.3g} (half a "
                   f"{self.opts.dtype} step at the extreme plus the error bound of the kernel that produced the "
                   f"values, {f['tolerance']:.3g} x max(|extreme|, floor))")
            raise ProgramMismatchError(
                f"compiled program {prog.name!r} on {self.opts.device} ({self.opts.dtype}) does not match the "
                f"float64 reference interpreter end to end.\n  %{f['value']} = {f['op']}(%{f['lhs']}) returned "
                f"{sum(g['count'] for g in idx)} index(es) float64 does not choose: {why}. Tie rule "
                f"(docs/SEMANTICS.md, SEM-ARGMAX-6): an index whose float64 value lies within that band of the "
                f"float64 extreme is a correct answer, and among values equal after {self.opts.dtype} rounding the "
                f"first index wins, as torch does; this one is neither. {regions}, so a value reaching the "
                f"decision is wrong.\nThe result was not returned.",
                program=prog.name, region=prog.name, op=f["op"], value=f["value"],
                error=f.get("short", math.inf), tolerance=f.get("band", 0.0), stage="end_to_end", decisions=True)
        raise ProgramMismatchError(
            f"compiled program {prog.name!r} on {self.opts.device} ({self.opts.dtype}) does not match the "
            f"float64 reference interpreter end to end.\n  {sum(f['count'] for f in bad)} decision(s) went "
            f"the other way than float64 on operands farther apart than {self._noise_name()} noise "
            f"({_describe_flips(bad)}; up to {far:.3g} of their rms apart, while an independent "
            f"{self._noise_name()} evaluation moves them by at most {max(f['noise'] for f in bad):.3g}): "
            f"not a near tie. {regions}, so a value reaching the "
            f"decision is wrong.\nThe result was not returned.",
            program=prog.name, region=prog.name, op=bad[0]["op"], value=bad[0]["value"],
            error=far, tolerance=self._noise_factor() * bad[0]["noise"], stage="end_to_end", decisions=True)

    def _warn_near_ties(self, flips, stacklevel: int) -> None:
        if not flips:
            return
        import warnings
        warnings.warn(NearTieWarning(
            f"[TS783] compiled program {self.program.name!r}: {sum(f['count'] for f in flips)} decision(s) went "
            f"the other way than float64 on near ties (operands within {self._noise_name()} noise of each "
            f"other) and were replayed in the float64 reference: {_describe_flips(flips)}"
            + ("; argmax/argmin indices within the proven band of the float64 extreme, ties after 16 bit "
               "rounding to the first index (SEM-ARGMAX-6)" if any(f.get("tie_rule") for f in flips) else "")),
            stacklevel=stacklevel)

    def _producer(self, v: Value) -> str:
        for n in self.program.nodes:
            if any(o is v for o in n.outputs):
                return n.op
        return "input"

    def _branch_flips(self, inputs, outs, tol: float, decisions, bars=None,
                      replayed=None) -> Tuple[List[Dict[str, Any]], Optional[float]]:
        """After an end to end mismatch: the comparisons whose decision in this run (recorded by the
        region checks) differs from float64's, and the largest relative error of the outputs against the
        float64 reference that takes this run's decisions (None when there is no such decision).

        A comparison of float values within rounding of a tie (a relu mask of an input at
        1e-8 of its rms) can go either way in a correct float32 run, and everything downstream of it
        changes. If the float64 reference with the same decisions matches the output, the decisions
        explain the whole difference. Only runs after a failed end to end check (CPU, two reference runs).
        Max pool winners are not judged here (the caller adjudicated them, _replay_decisions);
        ``replayed`` holds those both reference runs take."""
        self._flips_skipped = None
        windows = self._window_values()
        # 16 bit roundings are judged by the noise verdict alone (_noise_flip): never replayed unjudged here
        windows = windows | {id(n.outputs[0]) for n in self.program.nodes if _round16(n)}
        taken = {vid: t for vid, t in (decisions or {}).items() if t is not None and vid not in windows}
        if not taken:
            return [], None
        cpu_in = [t.detach().cpu() for t in inputs]
        # the run keeps only what the comparison below reads (each recorded decision and its two
        # operands) and frees every other value after its last reader. Keeping every value instead
        # held 159.7 GiB of float64 on the S1 GPT-124M training step (15.2 GiB freed), which killed
        # the process on a 124 GB host (2026-12-09, PRETIME_S1_GPT_VIT.md).
        keep = set()
        for n in self.program.nodes:
            if n.outputs and id(n.outputs[0]) in taken and n.op in _DECISION_OPS:
                keep.add(n.outputs[0].name)
                keep.update(x.name for x in n.inputs[:2] if x is not None)
        skip = _flips_over_budget(self._reference_program(), cpu_in, keep)
        if skip is not None:
            # even that run would not fit on this host: the diagnosis is skipped instead of the
            # process being killed for memory. No decision is then accepted as a near tie: the caller
            # judges the output by the cut verdict (mixed precision) or raises the end to end mismatch.
            self._flips_skipped = skip
            return [], None
        first, named = iref.run(self._reference_program(), *cpu_in, keep=keep, overrides=replayed)
        known: Dict[int, torch.Tensor] = {id(v): t for v, t in zip(self.program.inputs, cpu_in)}
        for p in self.program.params:
            known[id(p)] = self.program.param_data[p.name]
        flips: List[Dict[str, Any]] = []
        ref = got = diff = ops = a = b = None
        for n in self.program.nodes:
            if not n.outputs or id(n.outputs[0]) not in taken or n.op not in _DECISION_OPS:
                continue
            o = n.outputs[0]
            ref, got = named[o.name], taken[id(o)].to(torch.bool)
            if tuple(got.shape) != tuple(ref.shape):
                continue
            diff = got != ref.to(torch.bool)
            count = int(diff.sum())
            if not count:
                continue
            at = tuple(int(i) for i in diff.nonzero()[0])
            ops = [named[x.name] if x.name in named else known.get(id(x)) for x in n.inputs[:2]]
            if any(t is None for t in ops):
                continue
            a, b = (torch.broadcast_to(t.to(torch.float64), ref.shape) for t in ops)
            lhs, rhs = float(a[at]), float(b[at])
            scale = max(float(t.to(torch.float64).pow(2).mean().sqrt()) for t in ops)
            gap = float((a - b)[diff].abs().max())
            flips.append({"value": o.name, "op": n.op, "lhs": n.inputs[0].name, "rhs": n.inputs[1].name,
                          "count": count, "at": list(at), "lhs_value": lhs, "rhs_value": rhs,
                          "margin": abs(lhs - rhs) / scale if scale > 0 else math.inf,
                          "max_margin": gap / scale if scale > 0 else math.inf, "source": n.source})
        # every tensor of the first run (its outputs, its named values and the last comparison's
        # operands) is released before the replay starts: the replay peaks at the freed run's peak only
        del first, named, known, ref, got, diff, ops, a, b
        if not flips:
            return [], None
        replay = iref.run(self._reference_program(), *cpu_in, overrides={**taken, **(replayed or {})})
        worst, seen = 0.0, []
        for v, o, r in zip(self.program.outputs, outs, replay):
            t = tol if bars is None or bars[len(seen)] is None else bars[len(seen)]
            seen.append(v)
            c = _compare(v.name, o, r, 0.0 if kind_of(v.type.dtype) != "f" else t)
            if bars is not None and not c.ok:
                return flips, math.inf
            worst = max(worst, c.error if c.error == c.error else math.inf)
        return flips, worst

    def end_to_end_tolerance(self) -> float:
        """The relative error bar for comparing the whole program's outputs with the float64 reference.

        Returns:
            A float: the dtype's base tolerance (the TF32 one for float32 on CUDA with TF32 on) times 4 times the
            square root of the number of kernel and library steps (at least 1), capped at 0.1.
        """
        checked = sum(1 for _, s in self.plan.all_steps() if s.kind in ("kernel", "library"))
        base = kverify.BASE_TOL[self.opts.dtype]
        if self.opts.allow_tf32 and self.opts.dtype == "float32" and self.opts.device == "cuda":
            base = kverify.TF32_TOL
        return min(0.1, base * 4.0 * max(1.0, math.sqrt(checked)))

    @property
    def num_kernels(self) -> int:
        """The number of Truestar kernel steps in the plan, nested regions included."""
        return sum(1 for _, s in self.plan.all_steps() if s.kind == "kernel")
