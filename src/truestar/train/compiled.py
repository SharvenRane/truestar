"""A training step program compiled for a device, with its params and state carried on the device.

``CompiledTrainStep`` owns the carried values (params, optimizer state) as device tensors and calls the
compiled step program once per step, donating them, so the update writes the new values over the old
buffers (docs/MEMORY.md, Donation). With ``graph=True`` the step is replayed from one CUDA graph after
its checked first call: the host cost of issuing every kernel disappears (docs/history/TRAINING_LOG.md, Compiled).

    cs = CompiledTrainStep(step, "cuda", "float32", graph=True)
    for x, y in loader:
        loss, grad_norm, nonfinite = cs(x, y, lr=3e-4)
    params = cs.params()

Correctness rules:

* The first call is the compiled program's checked call (every kernel and region against float64).
  The graph is captured only after ``warmup`` checked or plain calls, and its first replay is
  compared bit for bit with a plain call on the same inputs and state (both from a copy of the
  state), so a replay that computes anything else raises before it is used.
* A replay must read and write the same addresses on every step. Carried values the step writes
  over their own buffer (donation) stay where they are; the others (the 0 dim step count, a state
  value updated inside a reduction kernel) are copied back into their buffer inside the graph and
  listed in ``copied_back``. If a value that was written in place before capture moves during
  capture, capture raises ``GraphCaptureError`` (TS780) naming it and restores the state from the
  copy: never a silent fallback.
* A new batch is copied into the graph's static input buffers; a batch of another shape or dtype
  than the captured one raises (TS781) instead of replaying with stale shapes.
* A batch tensor the caller passes as the same memory on the last plain call and on the capture
  call (a loop that fills one batch buffer in place, or the same batch each step) is read where
  it is: the graph is recorded on the caller's tensor instead of a copy of it (``bound_batch``
  names them), and a replay passed that same memory copies nothing (a 32 x 256 x 512 float32
  encoder batch and its target were two 16 MB copies, 69 us of a 1.88 ms step on an L40S). The
  graph holds a reference to those tensors, so their memory cannot be handed to another tensor.
  A replay passed other memory for a bound input records the step again with copying buffers
  (``recaptures``), checked like the first recording, and that call is its checked replay; the
  caller's tensors are never written.

Several steps per call (``repeat=N``): each call runs N steps of the same program, one after the
other, and with ``graph=True`` the N steps are recorded in one CUDA graph, so a call costs one
replay and no Python per step. Every step launches exactly the kernels a single step launches, on
the carried values the previous step left, so N steps of a ``repeat=N`` call equal N calls of a
``repeat=1`` step bit for bit (the capture check compares its first replay with N plain steps).
A batch tensor with the step's own rank is read by every step; one with an extra leading dim of N
gives step k its slice ``[k]``. ``lr`` is a float for every step or a sequence of N values. A call
returns the last step's (loss, grad_norm, nonfinite).

    cs = CompiledTrainStep(step, "cuda", graph=True, repeat=100)
    loss, grad_norm, nonfinite = cs(x, y, lr=1e-3)       # 100 steps on the same batch
"""

from __future__ import annotations

import weakref
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from ..ir.core import IRError
from .step import TrainStep

N_HEAD = 3   # loss, grad_norm, nonfinite
BRANCH_CHECKS = 3   # replays of a branched graph compared bit for bit with the plain call at capture


def _buffers(state: Dict[str, torch.Tensor]) -> Dict[str, tuple]:
    """{name: (address, weak reference to the storage)} of each carried tensor, before a call. The
    weak reference holds nothing: the reference counts memory.sole_owner reads stay as they are."""
    return {n: (t.data_ptr(), weakref.ref(t.untyped_storage())) for n, t in state.items()}


def _same_buffer(t: torch.Tensor, before: tuple) -> bool:
    """True when ``t`` is the buffer it was before the call: the same storage, still alive, at the
    same address. An address alone is not enough (TS780, 2026-12-01): a carried value the step
    writes to a new tensor (a weight copy) can get the block its old tensor just freed from the
    caching allocator, so the plain call looked like an in place write, and the capture, which
    allocates from the graph's own pool, then moved it. Which copies landed on their old block
    followed the order of the step's allocations, so any change to the plan could make the capture
    fail or pass."""
    ptr, ref = before
    return t.data_ptr() == ptr and ref() is t.untyped_storage()


class GraphCaptureError(IRError):
    """TS780: the step cannot be replayed from one CUDA graph (a carried value is not updated in
    place, or the replay did not reproduce a plain call bit for bit)."""

    code = "TS780"


class BranchedReplayFallback(UserWarning):
    """The branched recording of a captured step failed its check (TS780) when branched replay was
    on by default: the step was recorded again as one chain (CompiledTrainStep._capture)."""


class GraphInputError(IRError):
    """TS781: a batch given to a captured step differs in shape, dtype or device from the captured one."""

    code = "TS781"


class CompiledTrainStep:
    """``step`` (from ``build_train_step``) compiled by ``truestar.compiler``. See the module docstring."""

    def __init__(self, step: TrainStep, device: str = "cuda", dtype: str = "float32", graph: bool = False,
                 warmup: int = 2, branched: Optional[bool] = None, repeat: int = 1, **compile_kw):
        from ..compiler import compile_program
        if isinstance(repeat, bool) or not isinstance(repeat, int) or repeat < 1:
            raise ValueError(f"[TS1811] repeat is the number of steps per call, an int of at least 1; got {repeat!r}")
        self.repeat = repeat
        self.step_def = step
        self.device = device
        if step.amp is not None:
            # a mixed precision step: compile in the policy's dtype with float32 islands for the master
            # weights, optimizer state and loss (compile_program mixed=True); "float32" asks for that
            if dtype in ("float32", torch.float32):
                dtype = str(step.amp.dtype).replace("torch.", "")
            compile_kw.setdefault("mixed", True)
        self.cp = compile_program(step.program, device, dtype, **compile_kw)
        self.names = [v.name for v in step.program.inputs]
        self.carried = list(step.carried)
        wdtype = getattr(torch, str(dtype).replace("torch.", ""))
        # a mixed step stores each carried value in its own dtype (float32 islands); a float32 step keeps
        # every float value in the working dtype, as before
        stored = dict(zip(self.names, self.cp._in_dtypes)) if step.amp is not None else {}
        self.state: Dict[str, torch.Tensor] = {}
        for n in self.carried:
            t = step.initial[n].detach()
            dt = (stored.get(n) or wdtype) if t.dtype.is_floating_point else t.dtype
            self.state[n] = t.to(device, dt).clone()
        self.graph = graph
        self.warmup = warmup
        # graph=True: rebuild the captured chain as a dependency graph (compiler/branched.py);
        # None reads TRUESTAR_BRANCHED_REPLAY
        self.branched = branched
        self.branch_summary: Optional[dict] = None
        self.calls = 0
        self._g: Optional[torch.cuda.CUDAGraph] = None
        self._static: Dict[str, torch.Tensor] = {}
        self._head: List[torch.Tensor] = []
        self._dtype = stored.get("lr") or wdtype
        self._aliased: set = set()
        self.copied_back: List[str] = []   # carried values a replay copies back (not written in place)
        self._pending: list = []           # index checks recorded in the graph (read after a replay)
        self._last_batch: Optional[Dict[str, tuple]] = None   # the last plain call's batch (_buffers)
        self.bound_batch: List[str] = []   # batch inputs the graph reads where the caller keeps them
        self.recaptures = 0                # recordings made again because a bound input moved
        self._rank = {v.name: v.type.rank for v in step.program.inputs}
        self._stacked: set = set()         # repeat > 1: batch inputs whose leading dim gives each step its slice

    # -- plain calls

    def _inputs(self, batch: Dict[str, torch.Tensor], lr: torch.Tensor, state: Dict[str, torch.Tensor]):
        ins = []
        for n in self.names:
            if n in batch:
                ins.append(batch[n])
            elif n == "lr":
                ins.append(lr)
            else:
                ins.append(state.pop(n))
        return ins

    def _plain(self, batch, lr, state) -> List[torch.Tensor]:
        outs = self.cp(self._inputs(batch, lr, state), donate=True)
        for n, t in zip(self.carried, outs[N_HEAD:]):
            state[n] = t
        return outs[:N_HEAD]

    def _run(self, batch, lr, state, between=None) -> List[torch.Tensor]:
        """``repeat`` plain steps on ``state``: step k reads the slice ``[k]`` of each stacked batch
        input and of ``lr``. Returns the last step's head. ``between`` is called before each step."""
        if self.repeat == 1:
            if between is not None:
                between()
            return self._plain(batch, lr, state)
        head: List[torch.Tensor] = []
        for k in range(self.repeat):
            if between is not None:
                between()
            head = self._plain({n: (t[k] if n in self._stacked else t) for n, t in batch.items()}, lr[k], state)
        return head

    def _batch(self, args) -> Dict[str, torch.Tensor]:
        names = self.step_def.batch_inputs
        if len(args) != len(names):
            raise TypeError(f"[TS1811] the step takes {len(names)} batch tensors ({', '.join(names)}), got {len(args)}")
        b = {n: a.to(self.device) for n, a in zip(names, args)}
        if self.repeat > 1:
            self._stacked = set()
            for n, t in b.items():
                r = self._rank.get(n)
                if r is not None and t.dim() == r + 1 and t.shape[0] == self.repeat:
                    self._stacked.add(n)
                elif r is not None and t.dim() != r:
                    raise TypeError(f"[TS1811] batch input {n!r} has shape {tuple(t.shape)}: with repeat={self.repeat} "
                                    f"it takes the step's rank {r} (read by every step) or rank {r + 1} with a "
                                    f"leading dim of {self.repeat} (step k reads [k])")
        return b

    def _lr(self, lr) -> torch.Tensor:
        if self.repeat == 1:
            return torch.as_tensor(lr, dtype=self._dtype).to(self.device)
        # one value per step: step k reads [k] (a float is every step's value)
        t = torch.as_tensor(lr, dtype=self._dtype)
        if t.dim() == 0:
            t = torch.full((self.repeat,), float(lr), dtype=self._dtype)
        if tuple(t.shape) != (self.repeat,):
            raise TypeError(f"[TS1811] lr is a float or {self.repeat} values (one per step), got shape {tuple(t.shape)}")
        return t.to(self.device)

    def _set_lr(self, buf: torch.Tensor, lr) -> None:
        """Write ``lr`` (a float, or one value per step with ``repeat``) into the graph's lr buffer."""
        if self.repeat == 1 or torch.as_tensor(lr).dim() == 0:
            buf.fill_(float(lr))
        else:
            buf.copy_(self._lr(lr))

    def __call__(self, *batch: torch.Tensor, lr: float) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """One step (``repeat`` steps). Returns (loss, grad_norm, nonfinite) of the last step as device
        tensors (no host sync)."""
        b = self._batch(batch)
        self.calls += 1
        if getattr(self.step_def, "sr_seed", None) is not None:
            # weights="bfloat16_sr": the stochastic rounding key of step k (0 based) is
            # call_key(sr_seed, k), a fixed schedule, so every run and backend rounds the same way
            from .. import rng
            first = (self.calls - 1) * self.repeat
            keys = [rng.as_i64(rng.call_key(self.step_def.sr_seed, first + k)) for k in range(self.repeat)]
            b["sr.key"] = torch.tensor(keys[0] if self.repeat == 1 else keys, dtype=torch.int64, device=self.device)
            if self.repeat > 1:
                self._stacked.add("sr.key")
        if self._g is not None:
            return self._replay(b, lr)
        if self.graph and self.calls > self.warmup:
            self._capture(b, lr)
            return self._replay(b, lr)
        before = _buffers(self.state)
        self._last_batch = _buffers(b)
        head = self._run(b, self._lr(lr), self.state)
        # which carried values the step writes over their own buffer (donation, docs/MEMORY.md)
        self._aliased = {n for n, t in self.state.items() if _same_buffer(t, before[n])}
        return tuple(head)

    def params(self) -> Dict[str, torch.Tensor]:
        """The current params by their model names (views of the carried buffers, of the flat group
        buffer with ``param_group=True``; copy them to keep them)."""
        src = self._static if self._g is not None else self.state
        own = {n: src[n] for n in self.step_def.param_names}
        if self.step_def.layout is None:
            return own
        return {n: t for n, t in self.step_def.unflatten(own).items() if n in self.step_def.layout}

    def carried_state(self) -> Dict[str, torch.Tensor]:
        """The carried values by name, from the captured graph's static buffers when there is one."""
        src = self._static if self._g is not None else self.state
        return {n: src[n] for n in self.carried}

    # -- the graph

    def _capture(self, batch, lr) -> None:
        """Record the step in one CUDA graph. Branched replay (compiler/branched.py) is on unless
        ``branched=False`` or TRUESTAR_BRANCHED_REPLAY=0. When it was not asked for by name (the
        default: ``branched=None`` and the variable unset) and the branched recording fails its
        checks (TS780: the dependency graph cannot be read back, or a replay differs from the plain
        call), the state is restored, a BranchedReplayFallback warning names the reason and the step
        is recorded again as the plain chain, which is then checked as always. Asked for by name,
        the failure raises as before."""
        import os
        import warnings
        from ..compiler import branched as _br
        want = self.branched if self.branched is not None else _br.enabled()
        if not want:
            return self._capture_once(batch, lr, False)
        named = self.branched is not None or "TRUESTAR_BRANCHED_REPLAY" in os.environ
        try:
            return self._capture_once(batch, lr, True, restore=not named)
        except (GraphCaptureError, _br.BranchError) as e:
            if named:
                raise
            warnings.warn(f"[TS780] branched replay of the captured training step failed its check ({e}); "
                          f"the state was restored and the step is recorded again as one chain "
                          f"(TRUESTAR_BRANCHED_REPLAY=0 skips the branched recording)",
                          BranchedReplayFallback, stacklevel=3)
            self.branch_summary = {"fallback": str(e)[:300]}
            return self._capture_once(batch, lr, False)

    def _capture_once(self, batch, lr, branched: bool, restore: bool = False) -> None:
        """One recording of the step (branched or a chain). ``restore``: on a failure after the
        state copy, put the state back so the caller can record again."""
        reads = self.cp.host_reads()
        if reads:        # a host read would break the capture (compiler.runtime.host_reads): say so first
            from ..compiler.runtime import _host_read_refusal
            from ..runtime.graphs import HostSyncError
            raise HostSyncError(_host_read_refusal(self.cp.program.name, reads), code="TS800")
        # a batch tensor passed as the same memory on the last plain call is read where it is
        # (module docstring); every other one is copied into a buffer of the graph's own
        last = self._last_batch or {}
        bound = [n for n, t in batch.items() if n in last and _same_buffer(t, last[n])]
        static_b = {n: (t if n in bound else t.clone()) for n, t in batch.items()}
        static_lr = self._lr(lr)
        before = _buffers(self.state)
        # a plain call on a copy of the state, for the bitwise comparison with the first replay. Its
        # results wait on the host, and the copy that restores the state is made only afterwards, so
        # the capture holds one extra copy of the state on the GPU at a time, not two (a 124M param
        # model carries 1.5 GiB of params and moments).
        ref_state = {n: t.clone() for n, t in self.state.items()}
        ref_head = self._run(static_b, static_lr, ref_state)
        torch.cuda.synchronize()
        ref_state = {n: t.cpu() for n, t in ref_state.items()}
        ref_head = [t.cpu() for t in ref_head]
        torch.cuda.empty_cache()       # the plain calls' cached blocks: the graph allocates from its own pool
        backup = {n: t.clone() for n, t in self.state.items()}
        if not restore:
            return self._record(batch, static_b, static_lr, bound, before, ref_state, ref_head, backup, branched)
        keep = {n: t.cpu() for n, t in backup.items()}     # host copy: no third copy on the GPU
        try:
            return self._record(batch, static_b, static_lr, bound, before, ref_state, ref_head, backup, branched)
        except Exception:
            self._g = None
            self._pending = []
            self.state = {n: t.to(self.device) for n, t in keep.items()}
            raise

    def _record(self, batch, static_b, static_lr, bound, before, ref_state, ref_head, backup, branched) -> None:
        from ..compiler import branched as _br
        g = torch.cuda.CUDAGraph(keep_graph=True) if branched else torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        # values the step does not write in place are held here and copied back inside the graph
        held = {n: self.state[n] for n in self.carried if n not in self._aliased}
        state = self.state
        self.state = {}
        from ..compiler import runtime as _rt
        _rt.CAPTURED_PENDING.clear()
        rec = None
        if branched:
            from ..compiler import profile as _prof
            rec = _br.Recorder()
            # the binding is keyed by the input shapes only: pass shapes, never the state tensors
            # themselves, since an extra reference to a carried value makes the plan refuse to
            # write it in place (memory.sole_owner counts references exactly) and capture moves it
            # (one step's shapes: a stacked batch input's slice, one lr value)
            one = self.repeat > 1
            ins = [_Shape(static_b[n].shape[1:] if one and n in self._stacked else static_b[n].shape
                          if n in static_b else static_lr.shape[one:] if n == "lr" else state[n].shape)
                   for n in self.names]
            _prof._set_timer(self.cp, ins, rec)
        try:
            with torch.cuda.stream(stream):
                from ..runtime.recording import collector_paused
                from ..runtime.graphs import capturing
                with collector_paused(), capturing(g, stream=stream):
                    if rec is not None:
                        with _br.recording(rec):
                            # each step's values are its own: the recorder's slot history starts
                            # over at every step (Recorder.new_call)
                            head = self._run(static_b, static_lr, state, between=rec.new_call)
                    else:
                        head = self._run(static_b, static_lr, state)
                    for n, t in held.items():
                        t.copy_(state[n])
                        state[n] = t
        finally:
            if rec is not None:
                _prof._set_timer(self.cp, ins, None)
        torch.cuda.current_stream().wait_stream(stream)
        if rec is not None:
            self.branch_summary = _br.plan_edges(g.raw_cuda_graph(), rec)
            g.instantiate()
        # index range checks (an embedding's token ids) recorded in the graph: read after each replay
        self._pending = list(_rt.CAPTURED_PENDING)
        _rt.CAPTURED_PENDING.clear()
        moved = [n for n in self.carried if not _same_buffer(state[n], before[n])]
        if moved:
            del g, head
            self.state = backup
            raise GraphCaptureError(
                f"[TS780] the training step cannot be replayed from a CUDA graph: {len(moved)} carried "
                f"value(s) moved to another buffer during capture although the plain call before wrote them "
                f"in place ({', '.join(moved[:5])}{', ...' if len(moved) > 5 else ''}), so a replay would read "
                f"last step's values from freed memory. The state was restored; run with graph=False.")
        self.copied_back = sorted(held)
        self.bound_batch = bound
        # the state tensors are now the graph's own buffers; the first replay runs the step for real
        self._g, self._static, self._head = g, {**state, **static_b, "lr": static_lr}, list(head)
        # a branched replay runs independent kernels concurrently, so an ordering it missed would
        # show as a difference that may come and go: it is compared on BRANCH_CHECKS replays, each
        # from the same state, not on one
        bad: List[str] = []
        for _ in range(BRANCH_CHECKS if rec is not None else 1):
            for n, t in backup.items():
                state[n].copy_(t)
            self._g.replay()
            torch.cuda.synchronize()
            # The bit comparison comes first: the plain call above ran the same inputs through every
            # index and target check, so a replay that differs from it is wrong (TS780) whatever its
            # check flags say, and a flag set by a wrong replay (a kernel racing a buffer it should
            # have waited for) is noise, not a bad index. A replay that matches the plain call and
            # still sets a flag raises it (TS504).
            bad = [n for n in self.carried if not _same_bits(state[n].cpu(), ref_state[n])]
            bad += [k for k, a, r in zip(("loss", "grad_norm", "nonfinite"), self._head, ref_head)
                    if not _same_bits(a.cpu(), r)]
            if bad:
                break
            self._check_pending()
        del backup
        del ref_state
        if bad:
            self._g = None
            raise GraphCaptureError(f"[TS780] the first replay of the captured training step differs bit for bit "
                                    f"from a plain call on the same inputs and state in {', '.join(bad[:5])}; the "
                                    f"replay is not used.")
        self._replayed_once = True

    def _replay(self, batch, lr) -> Tuple[torch.Tensor, ...]:
        if getattr(self, "_replayed_once", False):
            self._replayed_once = False      # the capture's verified replay was this step
            return tuple(self._head)
        for n, t in batch.items():
            s = self._static[n]
            if t.shape != s.shape or t.dtype != s.dtype or t.device != s.device:
                raise GraphInputError(f"[TS781] batch input {n!r} is {tuple(t.shape)} {t.dtype} on {t.device}; the "
                                      f"captured step takes {tuple(s.shape)} {s.dtype} on {s.device}. Build "
                                      f"another CompiledTrainStep for that shape, or use graph=False.")
            if n in self.bound_batch:
                if t.data_ptr() == s.data_ptr() and t.stride() == s.stride():
                    continue             # the memory the graph reads (held by it, so not reused)
                self._recapture(batch, lr)
                return self._replay(batch, lr)
            s.copy_(t)
        self._set_lr(self._static["lr"], lr)
        if self._pending:
            for host, _ in self._pending:
                host.zero_()
        self._g.replay()
        if self._pending:
            torch.cuda.current_stream().synchronize()   # one host sync per step, only with index checks
            self._check_pending()
        return tuple(self._head)

    def _recapture(self, batch, lr) -> None:
        """A bound batch input came as other memory: record the step again with every batch input
        copied into the graph's own buffers (module docstring). The carried state is the graph's."""
        self.state = {n: self._static[n] for n in self.carried}
        self._g, self._static, self._head, self._pending = None, {}, [], []
        self.bound_batch, self._last_batch = [], None
        torch.cuda.synchronize()
        self.recaptures += 1
        self._capture(batch, lr)

    def _check_pending(self) -> None:
        """Raise the index range error a replay recorded (the plain call raises the same one)."""
        for host, entries in getattr(self, "_pending", ()):
            if bool(host.any()):
                from ..compiler.checks import bounds_error
                _, op, node, index, size, unique = next(e for e, h in zip(entries, host.tolist()) if h)
                raise bounds_error(op, node, index, size, unique)


class _Shape:
    __slots__ = ("shape",)

    def __init__(self, shape):
        self.shape = shape


def _same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.dtype.is_floating_point:
        w = {2: torch.int16, 4: torch.int32, 8: torch.int64}[a.element_size()]
        return torch.equal(a.contiguous().view(w), b.contiguous().view(w))
    return torch.equal(a, b)
