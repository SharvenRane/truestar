"""CUDA graph replay of a compiled program, one graph per input signature (docs/COMPILER.md, Automatic
graphs).

A compiled call issues one launch per step from Python: 14 to 20 us of host time each. A decode
step of a Llama style block is 39 steps whose GPU work is a few microseconds each, so the host is
the bottleneck there by a factor of several. ``cp.graphed()`` records the steps of one call into a
``torch.cuda.CUDAGraph`` per input signature and replays it: one launch per call.

What is kept from the ordinary call, and how:

* The first call at a new signature is the ordinary call: compile, Triton compile, every float64
  check (kernel, region, end to end). Only then is the graph recorded, from steps that were
  verified at exactly this signature.
* The recording is replayed once at once and compared bitwise with that first call (outputs and
  every input updated in place); any difference refuses the graph (``CaptureMismatchError``).
* Index checks (``index_copy``, ``index_select``, gathers) are recorded in the graph: their flags
  are copied to pinned host memory inside the graph, and every replay waits for the GPU and reads
  them before returning. A bad index raises the same error as the ordinary call and the results are
  not returned. That wait is the only host sync per call.
* A step that syncs with the host refuses the recording (``HostSyncError``), never runs eagerly in
  its place. ``TRUESTAR_VERIFY=all`` (a check every call) is refused.
* Compiled in sentinels (docs/COMPILER.md, Sentinels) stay armed: each graph owns a pinned flag buffer
  that its kernels write, the torch step triggers are folded into it inside the graph, and every
  replay reads it after the GPU finishes; a fired flag runs the ordinary locate run on this call's
  inputs, which raises ``SentinelError`` naming the op (an input updated in place has then been
  written once more at the same positions).
* A PyTorch precision setting the program follows (TF32, deterministic algorithms) selects its
  variant before the signature is looked up, so a changed setting gets its own verified graph.

Inputs listed in ``static=`` and every input of ``update=`` are bound by address: the graph reads
the caller's tensor, every call must pass that same tensor, and an input of ``update=`` is written
in place (a KV cache). Other inputs are copied into the graph's buffers (_copy_all: a launch per
input of 64 KiB or more, one for all the smaller ones).

Adopted inputs (``adopt=True``, the default): inputs that the caller passes as the same memory
(address, shape, strides, dtype) on three calls in a row, such as a KV cache read by a decode
attention, are read where they are: a second graph of the same signature is recorded with those
inputs bound by address, checked bitwise against the copying graph on the same
inputs (TS801 refuses it), and replayed while the caller keeps passing that memory. A call with
other memory replays the copying graph, so a changed tensor is never missed; the bound graph only
saves the copy (a decode attention at batch 8 and 8192 keys copied 128 MiB per call, more time
than the attention itself). At most ADOPT_MAX recordings per signature. The bound graph holds a
reference to the adopted tensors, as the copying graph holds buffers of their size.

Outputs (``outputs="ring"``, the default): a replay used to clone every output after the graph
(``outputs="copy"``), a second submission outside the graph that cost 5 to 10 us per call (decode
attention at batch 1 and 1024 keys: 11.3 us without it, 22.3 us with it). Now each recording gets
up to RING_MAX output slots: a slot is the same recording made again with one more step inside the
graph, a copy of every output into that slot's own buffers (allocated outside every graph pool, so
no other replay writes them), and it is checked bitwise against the first recording before use. A
call returns views of a free slot's buffers. A slot is free only when nothing outside the graph
refers to its memory: no tensor or view of it (counted by the storage's reference count, which
also counts DLPack capsules, tensors saved for autograd and NumPy arrays), no handle of its
storage object, and its address unchanged. A caller that keeps the outputs of every call (more
than RING_MAX at once) gets a cloned copy, as ``"copy"`` gives, so a tensor the caller holds never
changes. ``"static"`` returns the recording's own buffers, which any later replay may overwrite.

Slots with a pool of their own: the copy into a slot's buffers moves every output once more per
call, and for a program whose outputs are most of its memory (the weight gradients of a training
step: a Mixtral expert layer's float32 backward at 512 tokens returns 340 MiB, a 1.1 ms copy per
call on an L40S) that is real time. When the first recording's working set (the size of its memory
pool, measured when the pool was new to it) is at most its outputs plus OWN_POOL_SLACK of them, and
the outputs are at least OWN_POOL_MIN bytes (below that the copy takes microseconds and a pool per
slot would cost a segment each), a slot is recorded in a CUDA graph memory pool of its own instead,
with no copy: it returns the graph's own output memory. No other recording uses that pool, so only
this slot's own replays write it, and a slot is replayed only while it is free (as above). An
output that is not memory of that pool (an input buffer or a constant returned as it is) is still
copied, into memory of that pool. Outputs that are views of one storage of the pool (the dq, dk and
dv of a stacked attention gradient) are returned as those views, as the call without a graph returns
them: a reference to any one counts on the shared storage, so the slot is busy (until 2026-12-16
they were copied, 0.14 ms of a 1.8 ms attention step on an L40S). The slot is
checked bitwise against the first recording as before. A program whose whole working set is at most
OWN_POOL_SMALL bytes takes slots of their own too, whatever its outputs (a decode step returns a few
KiB, and the copy into a slot's buffers was a launch of 1.7 to 3.5 us per call on an L40S; each such
slot holds at most OWN_POOL_SMALL more memory). A program with a larger working set keeps the
copying slots (a slot of its own holds a whole working set).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import os
import sys
import weakref

import torch

from ..runtime.graphs import (BucketError, CaptureError, CaptureMismatchError, HostSyncError, bitwise_equal,
                              capturing, no_host_sync)


class _Entry:
    __slots__ = ("graph", "static_in", "outs", "host", "pending", "done", "key", "flags", "views", "chk",
                 "bound", "ptrs", "adoptions", "bind", "stab", "tick", "full", "ring", "ring_off", "hand",
                 "cin", "sin", "fnp", "hnp", "wrefs", "l2win", "ws", "own_pool", "early")


_VM = []


def _verify_mode():
    """runtime.verify_mode, imported once (an import statement per replay cost microseconds)."""
    if not _VM:
        from .runtime import verify_mode
        _VM.append(verify_mode)
    return _VM[0]


_VCALL: Dict = {}

# os.environ.get encodes the name and decodes the value on every read (about 0.7 us, twice per
# replay). On POSIX CPython os.environ keeps its bytes mapping in _data, the same mapping get()
# reads, so a lookup there with the name encoded once sees every change made through os.environ.
_ENV_DATA = os.environ._data if (os.name == "posix" and isinstance(getattr(os.environ, "_data", None), dict)) else None
_ENV_KEYS: Dict[str, bytes] = {}


def _getenv(name: str):
    """os.environ.get(name) as bytes (None when unset); str off POSIX."""
    if _ENV_DATA is None:
        return os.environ.get(name)
    k = _ENV_KEYS.get(name)
    if k is None:
        k = _ENV_KEYS[name] = os.environ.encodekey(name)
    return _ENV_DATA.get(k)


_NO_SAMPLE = (None, "", "0", "0.0", b"", b"0", b"0.0")
_NO_CHECKSUMS = (None, "", "0", "off", "OFF", "no", "false", b"", b"0", b"off", b"OFF", b"no", b"false")

VERDICT_COPY_MAX = 4        # up to this many one byte index verdicts are copied to the host one by one
# False syncs a replay on the end of the whole graph instead of its index verdicts (a measurement hook,
# not an environment switch since 2026-12-09: tests and benchmarks set it).
EARLY_VERDICT = True


def _byte_flags(flags) -> bool:
    return all(f.dtype in (torch.int8, torch.uint8, torch.bool) and f.numel() == 1 for f in flags)


def _verdict_host(flags) -> torch.Tensor:
    """The pinned host words a recording copies its index verdicts into: one byte each when every
    verdict is a one byte flag, else int32."""
    dt = torch.int8 if _byte_flags(flags) else torch.int32
    return torch.zeros(max(1, len(flags)), dtype=dt, pin_memory=True)


def _side_by_side(flags) -> bool:
    """True when the one byte flags are consecutive bytes of one device storage, in order."""
    if len(flags) < 2:
        return False
    st = flags[0].untyped_storage().data_ptr()
    p0 = flags[0].data_ptr()
    return all(f.is_contiguous() and f.untyped_storage().data_ptr() == st and f.data_ptr() == p0 + k
               for k, f in enumerate(flags))


def _copy_verdicts(flags, host) -> None:
    """Copy the index verdicts into ``host`` (inside the recording). Up to VERDICT_COPY_MAX one byte
    flags go one device to host copy each, with no kernel: the stack and int32 cast before one copy
    were two launches of about 1.8 us each on the L40S (2026-12-06, S4 decode block). Otherwise one
    stack, cast to the host dtype, and one copy. The host words read nonzero exactly where a flag is
    nonzero, either way."""
    n = len(flags)
    if host.dtype == torch.int8 and _byte_flags(flags) and _side_by_side(flags):
        # the index_copy verdicts of one call sit side by side in its flag arena (runtime._flag_slot):
        # one copy for all of them
        f0 = flags[0].reshape(1).view(torch.int8)
        host[:n].copy_(f0.as_strided((n,), (1,)), non_blocking=True)
        return
    if host.dtype == torch.int8 and n <= VERDICT_COPY_MAX and _byte_flags(flags):
        for k, f in enumerate(flags):
            host[k:k + 1].copy_(f.reshape(1).view(torch.int8), non_blocking=True)
        return
    st = torch.stack([f.reshape(()) for f in flags])
    if host.dtype == torch.int8 and not _byte_flags(flags):
        st = st.ne(0)                  # a wider flag is never narrowed (256 would read 0)
    host[:n].copy_(st.to(host.dtype), non_blocking=True)


def _call_verify_mode(override) -> str:
    """runtime.verify_mode(override) for a replay: the parsed mode kept per (override, the
    TRUESTAR_VERIFY text), so a replay reads the variable but does not parse it again. Changing
    the variable between calls takes effect on the next call, as before."""
    raw = _getenv("TRUESTAR_VERIFY")
    k = (override, raw)
    m = _VCALL.get(k)
    if m is None:
        m = _VCALL[k] = _verify_mode()(override)
        if len(_VCALL) > 64:
            _VCALL.clear()
            _VCALL[k] = m
    return m


COPY_OWN_BYTES = 64 << 10   # a tensor of at least this many bytes gets a copy launch of its own (_copy_all)


def _copy_all(dsts, srcs) -> None:
    """dst.copy_(src) for every pair: tensors of at least COPY_OWN_BYTES with a copy launch of their
    own, the rest in one foreach launch (one plain copy when a single one is left). torch's foreach
    copy gives a 2 MiB tensor 8 blocks (a block per 65536 elements): 10.4 us on an L40S at 1500 MHz
    in a CUDA graph, where its own copy takes 2.9 us (a 64 x 1000 float32 output: 9.9 against 2.0).
    A copy moves the values only: the same bits either way."""
    rest_d, rest_s = [], []
    for d, s in zip(dsts, srcs):
        if s.numel() * s.element_size() >= COPY_OWN_BYTES:
            d.copy_(s)
        else:
            rest_d.append(d)
            rest_s.append(s)
    if len(rest_d) == 1:
        rest_d[0].copy_(rest_s[0])
    elif rest_d:
        torch._foreach_copy_(rest_d, rest_s)


ADOPT_MIN_BYTES = 0         # every input may be adopted: with all of them bound, no copy launch
ADOPT_MAX = 3               # bound recordings per signature (a caller whose memory keeps moving)
RING_MAX = 3                # output slots per recording (outputs="ring"): 2 serve a loop that holds
                            # the last result while it makes the next one
OWN_POOL_MIN = 16 << 20     # slots in a pool of their own (module docstring, Outputs): outputs of at
OWN_POOL_SLACK = 1.0        # least this many bytes, a working set at most the outputs plus this share
                            # of them (each such slot then holds at most twice a copying slot's memory)
OWN_POOL_SMALL = 64 << 20   # or a whole working set of at most this many bytes, whatever its outputs
                            # (a decode step: a slot of its own costs at most this much more memory and
                            # saves the copy launch, 1.7 to 3.5 us of a 230 to 290 us L40S block call)

_USE = torch._C._storage_Use_Count


def _counts(h) -> tuple:
    """(storage use count, references to the storage object, address) of one slot buffer h =
    [buffer, storage handle, storage object, baseline]. Measured the same way at the baseline
    and at every check, so the frames add the same references both times."""
    return _USE(h[1]), sys.getrefcount(h[2]), h[0].data_ptr()


def _free(s) -> bool:
    """A ring slot nobody outside the graph refers to (module docstring, Outputs)."""
    for h in s.hand:
        if _counts(h) != h[3]:
            return False
    return True


class GraphedProgram:
    """``cp.graphed(static=(), update=None, outputs="ring")``: see the module docstring.

    ``outputs="ring"`` (default) returns tensors no later call writes while the caller refers to
    them, without a copy per call; ``"copy"`` clones every output after each replay; ``"static"``
    returns the graph's own output buffers, which the next replay overwrites. Outputs named in
    ``update`` are always the updated input tensors themselves.

    A ``"static"`` replay on the same memory as the last one, with every input bound by address
    and nothing to read after the graph (no index check, no sentinel), takes a short path: the
    verify and option checks, one comparison of the inputs' addresses, shapes, strides, dtypes
    and devices, the replay (``_fast_entry``)."""

    def __init__(self, cp, static: Sequence[int] = (), update: Optional[Dict[int, int]] = None,
                 outputs: str = "ring", adopt: bool = True):
        if cp.opts.device != "cuda":
            raise ValueError("[TS1824] graphed(): CUDA graphs need a program compiled for 'cuda'")
        if outputs not in ("ring", "copy", "static"):
            raise ValueError(f"[TS1823] outputs must be 'ring', 'copy' or 'static', not {outputs!r}")
        self.cp = cp
        self.update = {int(i): int(j) for i, j in dict(update or {}).items()}
        self.static = set(int(i) for i in static) | set(self.update)
        self.outputs = outputs
        self.adopt = bool(adopt)
        self._entries: Dict[tuple, _Entry] = {}
        self._pool = None
        self._bound_pool = None
        self.adopted = 0                       # bound recordings made (module docstring)
        self.adopt_refusals: List[str] = []
        self.captures = 0
        self.replays = 0
        self.ring_slots = 0                    # output slots recorded (module docstring, Outputs)
        self.own_pool_slots = 0                # of them, slots in a pool of their own (no output copy)
        self.slot_copied = 0                   # outputs such slots still copy (an input or constant)
        self.ring_copies = 0                   # replays that cloned because every slot was held
        self.ring_refusals: List[str] = []
        self._l2 = None                        # TRUESTAR_L2_PERSIST window (compiler/l2persist.py)
        self._l2_cap = None
        self._l2_scope: List = []              # windows of open l2_persist blocks (l2persist.l2_persist)
        self._l2_scope_caps: Dict = {}
        self._l2_warned: set = set()            # graph keys warned about (TS803)
        # The replay fast path (_fast_entry): (input signature, option key, signature entry, its bound
        # recording, outputs) of the last replay that needed nothing but the graph: every input bound
        # by address, no copy, no index check or sentinel to read, static outputs, no L2 window.
        self._fast = None

    # ---- calls
    def __call__(self, inputs: Sequence[torch.Tensor]) -> List[torch.Tensor]:
        cp = self.cp
        if _call_verify_mode(cp.verify) == "all":
            raise HostSyncError("[TS800] graphed(): TRUESTAR_VERIFY=all checks every call against float64 on the "
                                "host; a CUDA graph replays without checks. Use verify='first' or 'off'.", code="TS800")
        if _getenv("TRUESTAR_VERIFY_SAMPLE") not in _NO_SAMPLE:
            raise HostSyncError("[TS800] graphed(): TRUESTAR_VERIFY_SAMPLE samples later calls for a projection "
                                "check on the host; a CUDA graph replays without checks. Unset it to replay.", code="TS800")
        if _getenv("TRUESTAR_CHECKSUMS") not in _NO_CHECKSUMS:
            raise HostSyncError("[TS800] graphed(): TRUESTAR_CHECKSUMS checks every later call's GEMM, softmax and "
                                "layer norm outputs; a CUDA graph replays without checks. Unset it to replay.",
                                code="TS800")
        if cp.follows_tf32 or cp.follows_deterministic:
            want = cp._wanted(cp.opts)
            o = cp.opts
            for k, v in want.items():
                if getattr(o, k) != v:
                    cp._switch(want)
                    break
        inputs = list(inputs)
        fast = self._fast
        if fast is not None:
            try:
                sig = tuple([(t.data_ptr(), t.shape, t.stride(), t.dtype, t.get_device()) for t in inputs])
            except AttributeError:          # not a tensor: the checks below raise the error
                sig = None
            if (sig == fast[0] and fast[1] == (bool(cp.opts.allow_tf32), bool(cp.opts.deterministic))
                    and fast[2].bound is fast[3] and not self._l2_scope and self._l2 is None):
                fast[2].tick += 1
                fast[3].graph.replay()
                self.replays += 1
                return list(fast[4])
        for i, t in enumerate(inputs):     # the refusal names the input's own position
            if not isinstance(t, torch.Tensor) or not t.is_cuda:
                raise CaptureError(f"graphed(): input {i} must be a CUDA tensor, got "
                                   f"{getattr(t, 'device', type(t).__name__)}", code="TS800")
        # (shape, dtype, device index): every replay builds it, so no torch.device objects
        key = (bool(cp.opts.allow_tf32), bool(cp.opts.deterministic),
               tuple([(t.shape, t.dtype, t.get_device()) for t in inputs]))
        e = self._entries.get(key)
        if e is None:
            return self._first(key, inputs)
        return self._replay(e, inputs)

    def _first(self, key, inputs):
        """The ordinary verified call at this signature, then the recording."""
        cp = self.cp
        for i in sorted(self.static):
            # a bound input is read as it is: the ordinary call converts a float input to the dtype it
            # is stored in, a graph cannot, so the caller's tensor must already be in it
            want = cp._in_dtypes[i]
            if want is not None and inputs[i].dtype != want:
                raise CaptureError(f"[TS802] graphed(): input {i} is bound by address and must already be "
                                   f"{str(want).replace('torch.', '')} (the dtype the program stores it in), "
                                   f"got {str(inputs[i].dtype).replace('torch.', '')}", code="TS802")
        if cp.__dict__.get("_deferred") or cp.__dict__.get("_image") is not None:
            cp._image_off()     # a graph records the plan: no program image answers its first call
        before = self._keep_updated(inputs, None)
        outs = cp(list(inputs), update=self.update or None)
        after = self._keep_updated(inputs, outs)
        try:
            e = self._capture(key, inputs, outs, before, after)
        except BaseException as exc:
            # whatever stopped the recording (a refusal, an out of memory, a driver error, Ctrl+C):
            # the recording ran the step again from the "before" state, so put back what the
            # verified call wrote, and hand its outputs to the caller
            for i, v in after.items():
                inputs[i].copy_(v)
            try:
                exc.ordinary_outputs = outs
            except AttributeError:
                pass
            raise
        self._entries[key] = e
        return outs

    def _keep_updated(self, inputs, outs):
        """GPU copies of the inputs this program updates in place (the recording restores and compares
        them). A recording whose copies do not fit on the GPU is not made: CaptureError, and the
        signature runs as ordinary calls (an AdamW step capped near eager's peak, whose first call fits,
        ran out of memory here on its second call, 2026-12-01, tests/test_memory_rows.py). ``outs``:
        the verified call already ran and wrote the inputs; its outputs go to the caller."""
        try:
            return {i: inputs[i].detach().clone() for i in self.update}
        except Exception as exc:  # noqa: BLE001
            from .runtime import device_oom
            if not device_oom(exc):
                raise
            err = CaptureError(f"graphed(): the copies of the inputs {self.cp.program.name!r} updates in place "
                               f"do not fit on the GPU; the recording is not made")
            if outs is not None:
                err.ordinary_outputs = outs
            raise err from exc

    def _arm(self, rt, e_flags):
        """Point the program's sentinels at this graph's own pinned flag buffer."""
        chk = self.cp.checks
        if chk is None:
            return
        flags, views = e_flags
        chk.slot = [flags, views, None]
        chk.flags = flags
        for (_, step), v in zip(chk.sites, views):
            step.chk_view = v
        chk.trig, chk.watch_nan, chk.watch_fin = [], [], []
        rt.chk = chk

    def _l2_stream(self, static_in):
        """The capture stream: None (torch's own) unless TRUESTAR_L2_PERSIST=1 gives a window over
        the program's constants, then a stream carrying that access policy window."""
        from . import l2persist
        if self._l2_scope:                   # an l2_persist block: its window, its limit (no per call changes)
            w = self._l2_scope[-1]
            cap = self._l2_scope_caps.get(id(w))
            if cap is None:
                cap = torch.cuda.Stream(device=w.device)
                if not w.set_on(cap):
                    return None
                self._l2_scope_caps = {id(w): cap}
            return cap
        if not l2persist.enabled():
            return None
        if self._l2_cap is None:
            dev = torch.cuda.current_device()
            w = l2persist.plan([t for t in self.cp.plan.template if isinstance(t, torch.Tensor)], dev)
            cap = torch.cuda.Stream(device=dev)
            if w is None or not w.set_on(cap):
                return None
            self._l2, self._l2_cap = w, cap
        return self._l2_cap

    def _flag_buffer(self):
        from ..kernel import checks as kchecks
        chk = self.cp.checks
        if chk is None:
            return None
        n = len(chk.sites) * kchecks.WORDS + 1
        f = torch.zeros(n, dtype=torch.int32, pin_memory=True)
        return f, [f[i * kchecks.WORDS:(i + 1) * kchecks.WORDS] for i in range(len(chk.sites))]

    def _run(self, rt, static_in, flags=None):
        cp = self.cp
        if flags is not None:
            self._arm(rt, flags)
        rt.pending, rt.checked = [], {}
        from .runtime import update_targets
        rt.update = update_targets(cp.plan, self.update)
        # a fresh flag arena for this run: its one byte index verdicts then sit side by side from
        # the arena's start (runtime._flag_slot), not split where an earlier call's run left off
        rt.flag_arena = None
        try:
            outs = cp.plan.run(list(static_in), rt, own=False)
            # an update the plan could not alias in place ends, in the ordinary call, with a copy into
            # the caller's tensor (CompiledProgram.__call__); the same copy here is recorded in the
            # graph, so a replay writes the bound input as the verified call did
            for i, j in self.update.items():
                if outs[j].data_ptr() != static_in[i].data_ptr():
                    static_in[i].copy_(outs[j])
                    outs[j] = static_in[i]
            if rt.chk is not None:
                rt.chk._fold_triggers()       # torch step triggers into the flag buffer, in the graph
        finally:
            rt.update = {}
            rt.chk = None
            rt.flag_arena = None      # the run's arena (maybe graph memory) is never handed to a later call
        pending, rt.pending, rt.checked = rt.pending, [], {}
        return outs, pending

    def _early_verdict(self, rt, pending, host, flags) -> dict:
        """Arm the recording run (rt.after_step) to copy the index verdicts into ``host`` and record an
        external event in the graph right after the top level step that adds the last of the
        ``pending`` checks the warm run found. A replay then syncs on that event, not on the end of the
        graph: the call still raises before it returns when an index is bad (the verdict is complete
        at that point: every check is a top level step that has run), but its host side turnaround
        overlaps the steps after the checks (a decode block's projections and MLP, 2026-12-06: the
        GPU sat idle about 37 us per call of a 425 us batch 8 step on an A10G). Not with compiled in
        sentinels (``flags``: they need the whole run) or with ``graphs.EARLY_VERDICT = False``.
        Returns a dict that holds the event under "event" once the recording placed it."""
        out: dict = {}
        if not pending or flags is not None or not EARLY_VERDICT:
            return out
        n = len(pending)
        top = {id(op[0]) for op in self.cp.plan._ops}

        def after(step):
            if "event" in out or id(step) not in top or len(rt.pending) != n:
                return
            _copy_verdicts([f[0] for f in rt.pending], host)
            ev = torch.cuda.Event(external=True)
            ev.record()
            out["event"] = ev

        rt.after_step = after
        return out

    def _capture(self, key, inputs, outs1, before, after, bind=frozenset(), share=None) -> _Entry:
        """One recording at this signature, checked bitwise against outs1 and `after`. share: a
        recording whose input buffers this one reads too, recorded as an output slot of it: one
        more step in the graph copies every output (except the updated inputs) into buffers of its
        own, allocated here outside the pool, or the slot is recorded in a pool of its own and copies
        only outputs that are not that pool's memory (module docstring, Outputs)."""
        cp = self.cp
        reads = cp.host_reads()
        if reads:            # refused before recording: a host read would break the capture (runtime.host_reads)
            from .runtime import _host_read_refusal
            raise HostSyncError(_host_read_refusal(cp.program.name, reads), code="TS800")
        dev, dt = cp.opts.torch_device, cp.opts.torch_dtype
        if share is not None:
            static_in = list(share.static_in)
        else:
            static_in = []
            for i, (t, k) in enumerate(zip(inputs, cp._kinds)):
                if i in self.static or i in bind:
                    static_in.append(t)
                else:
                    idt = cp._in_dtypes[i] or dt
                    static_in.append((t.to(dev, idt) if k == "f" else t.to(dev)).detach().clone())
        upd_outs = set(self.update.values())
        own_pool = share is not None and self._own_pool_fits(share, outs1, upd_outs)
        slot = ({j: torch.empty_like(o) for j, o in enumerate(outs1) if j not in upd_outs}
                if share is not None and not own_pool else None)
        bkey = tuple([t.shape for t in inputs])
        rt = cp._bound.get(bkey) or cp._bind(inputs, bkey)   # a program image answered the first call unbound
        mode = rt.mode
        rt.mode = "off"

        def restore():
            for i, v in before.items():
                inputs[i].copy_(v)

        flags = self._flag_buffer()
        try:
            restore()
            side = torch.cuda.Stream(device=static_in[0].device if static_in else None)
            side.wait_stream(torch.cuda.current_stream())
            # allocator and Triton warm on the capture stream; a host read here (one the plan does not
            # list, such as a random op keyed on the host) refuses the recording before it starts
            with torch.cuda.stream(side), no_host_sync(f"a step of {cp.program.name!r}"):
                _, pending = self._run(rt, static_in, flags)
            torch.cuda.current_stream().wait_stream(side)
            torch.cuda.synchronize()
            host = _verdict_host([f[0] for f in pending])
            restore()
            fresh = False
            if own_pool:   # a slot in a pool of its own (module docstring, Outputs): no other recording
                pool, fresh = torch.cuda.graph_pool_handle(), True
            elif bind:     # its own pool: the copying graph's buffers stay untouched by its replays
                if self._bound_pool is None:
                    self._bound_pool, fresh = torch.cuda.graph_pool_handle(), True
                pool = self._bound_pool
            else:
                if self._pool is None:
                    self._pool, fresh = torch.cuda.graph_pool_handle(), True
                pool = self._pool
            g = torch.cuda.CUDAGraph()
            l2cap = self._l2_stream(static_in)      # None, or a stream carrying the L2 window
            try:
                from ..runtime.recording import collector_paused
                early = self._early_verdict(rt, pending, host, flags)
                with collector_paused(), capturing(g, pool=pool, stream=l2cap):
                    try:
                        outs_g, pending = self._run(rt, static_in, flags)
                    finally:
                        rt.after_step = None
                    if own_pool:
                        # outputs that are this pool's own memory are returned as they are, also views
                        # of one storage (the dq, dk and dv of a stacked attention gradient): the call
                        # without a graph returns them as the same views, and a reference to any of
                        # them counts on the shared storage, so every hand of the slot sees it (_free).
                        # Any other output (an input buffer, a constant) is copied, into this pool
                        mine = _pool_ranges(pool)
                        for j in sorted(j for j in range(len(outs_g)) if j not in upd_outs):
                            o = outs_g[j]
                            sp = o.untyped_storage().data_ptr()
                            if not any(a <= sp < b for a, b in mine):
                                c = torch.empty_like(o)
                                c.copy_(o)
                                outs_g[j] = c
                                self.slot_copied += 1
                    elif slot:
                        js = sorted(slot)
                        _copy_all([slot[j] for j in js], [outs_g[j] for j in js])
                        for j in js:
                            outs_g[j] = slot[j]
                    if pending and early.get("event") is None:
                        _copy_verdicts([f[0] for f in pending], host)
            except RuntimeError as err:
                if "captur" in str(err).lower() or "sync" in str(err).lower():
                    raise HostSyncError(f"[TS800] graphed(): a step of {cp.program.name!r} syncs with the host and "
                                        f"cannot be recorded in a CUDA graph: {err}", code="TS800") from err
                raise
            restore()
            if flags is not None:
                flags[0].zero_()
            if self._l2 is not None and not _l2_scoped():
                with self._l2.around():
                    g.replay()
            else:
                g.replay()
            torch.cuda.synchronize()
            if flags is not None and bool(flags[0].any()):
                raise CaptureMismatchError(f"[TS801] graphed(): a sentinel fired in the recorded graph of "
                                           f"{cp.program.name!r} but not in the verified call; refused", code="TS801")
        finally:
            rt.mode = mode
        # the recording must give exactly the first call's results
        for j, (a, b) in enumerate(zip(outs_g, outs1)):
            if j in self.update.values():
                continue
            if not bitwise_equal(a, b):
                raise CaptureMismatchError(f"[TS801] graphed(): the CUDA graph of {cp.program.name!r} gave other bits than "
                                           f"the verified call for output {j}; refused", code="TS801")
        for i, v in after.items():
            if not bitwise_equal(inputs[i], v):
                raise CaptureMismatchError(f"[TS801] graphed(): the CUDA graph of {cp.program.name!r} updated input {i} "
                                           f"differently from the verified call; refused", code="TS801")
        e = _Entry()
        e.graph, e.static_in, e.outs, e.key = g, static_in, outs_g, key
        e.l2win = l2cap is not None          # recorded with an L2 access policy window
        e.host, e.pending = host, [p[1:] for p in pending]
        e.flags, e.chk = flags, self.cp.checks
        # the index verdicts copied to the host inside the graph right after the last step that checks
        # an index: a replay waits for that point of the graph only, and the steps after it run on while
        # the call returns (stream ordered, like any launch); else an event after the whole replay
        e.early = early.get("event")
        e.done = e.early if e.early is not None else (
            torch.cuda.Event() if (pending or flags is not None) else None)
        e.bound, e.ptrs, e.adoptions, e.bind = None, None, 0, frozenset(bind)
        e.stab, e.tick, e.full = None, 0, False
        e.wrefs = None
        # per replay: which inputs are copied in and which are checked as bound, and NumPy views of
        # the pinned flag words (a torch op on them cost a few us per replay; same host memory)
        e.sin = [i for i in range(len(static_in)) if i in self.static]
        e.cin = [i for i in range(len(static_in)) if i not in self.static and i not in e.bind]
        e.fnp = flags[0].numpy() if flags is not None else None
        e.hnp = host.numpy()
        e.ring = [] if (self.outputs == "ring" and share is None) else None
        e.ring_off, e.hand = False, None
        # the size of this recording's pool when the pool was new to it: its working set
        e.ws = sum(b - a for a, b in _pool_ranges(pool)) if fresh and share is None else None
        e.own_pool = own_pool
        if share is None:
            self.captures += 1
        else:
            self.ring_slots += 1
            self.own_pool_slots += bool(own_pool)
            hand = []
            for j in sorted(slot) if slot is not None else [j for j in range(len(outs_g)) if j not in upd_outs]:
                o = outs_g[j]
                st = o.untyped_storage()
                hand.append([o, st._cdata, st, None])
                del st, o
            del outs_g, slot
            for h in hand:
                h[3] = _counts(h)
            e.hand = hand
        return e

    @staticmethod
    def _own_pool_fits(share: _Entry, outs1, upd_outs) -> bool:
        """A slot of `share` is recorded in a pool of its own (module docstring, Outputs): the working
        set of `share` (known when its pool was new to it) is at most its outputs plus the slack."""
        ws = share.ws
        if ws is None:
            return False
        sts = {o.untyped_storage().data_ptr(): o.untyped_storage().nbytes()
               for j, o in enumerate(outs1) if j not in upd_outs}     # views of one storage count once
        out = sum(sts.values())
        if out >= OWN_POOL_MIN and ws - out <= OWN_POOL_SLACK * out:
            return True
        return out > 0 and ws <= OWN_POOL_SMALL     # a small working set: a pool per slot costs little

    # ---- adopted inputs (module docstring)
    def _adoptable(self, e: _Entry, inputs) -> tuple:
        """(index, address, strides) of every input this call could have read in place: not bound
        already, at least ADOPT_MIN_BYTES, laid out exactly as the graph's own buffer for it."""
        out = []
        for i, (t, s) in enumerate(zip(inputs, e.static_in)):
            if i in self.static or t.nbytes < ADOPT_MIN_BYTES:
                continue
            st = t.stride()
            if t.dtype != s.dtype or st != s.stride() or t.device != s.device:
                continue          # (the signature key already fixed the shape)
            out.append((i, t.data_ptr(), st))
        return tuple(out)

    def _pick(self, e: _Entry, inputs):
        """The recording to replay: the bound one while the caller passes the memory it reads,
        else e, the copying graph. A bound recording is made (at most ADOPT_MAX per signature)
        when the same inputs came as the same memory on three calls in a row and bind more bytes
        than the current one, so a single call with other memory does not cost a recording.
        Returns (recording, None), or (recording, outputs) when making it ran this call already."""
        if not self.adopt:
            return e, None
        b = e.bound
        if b is not None:
            e.tick += 1
            if self._matches(b, inputs) and (b.full or e.tick % 64):
                e.ptrs = b.ptrs
                return b, None         # the common case: no scan of the inputs
        cand = self._adoptable(e, inputs)
        last, e.ptrs = e.ptrs, cand
        # the same address is the same memory only while the last call's tensor is still alive (the
        # caller keeps it, or a bound recording does): a tensor made fresh for every call and freed
        # after it often gets the freed block's address again, and binding that churned recordings
        held = set(b.ptrs) if b is not None else ()
        refs = e.wrefs or {}
        stable = tuple(c for c in cand if last is not None and c in last
                       and (c in held or (c[0] in refs and refs[c[0]]() is not None)))
        e.wrefs = {i: weakref.ref(inputs[i]) for i, _, _ in cand}
        prev, e.stab = e.stab, stable
        hit = b is not None and all(c in cand for c in b.ptrs)
        have = sum(inputs[i].nbytes for i, _, _ in b.ptrs) if hit else -1
        if stable and stable == prev and e.adoptions < ADOPT_MAX and                 sum(inputs[i].nbytes for i, _, _ in stable) > have:
            e.adoptions += 1
            try:
                nb, outs = self._adopt(e, inputs, stable)
            except (CaptureMismatchError, HostSyncError, CaptureError) as exc:
                self.adopt_refusals.append(str(exc).splitlines()[0][:200])
                e.adoptions = ADOPT_MAX
                return e, getattr(exc, "ordinary_outputs", None)
            nb.full = len(stable) == len(cand)
            e.bound = nb
            return nb, outs
        return (b if hit else e), None

    @staticmethod
    def _matches(b: _Entry, inputs) -> bool:
        for i, ptr, st in b.ptrs:
            t = inputs[i]
            if t.data_ptr() != ptr or t.stride() != st:
                return False
        return True

    def _adopt(self, e: _Entry, inputs, stable):
        """e's signature recorded again with the `stable` inputs bound by address, checked bitwise
        against e (the copying graph) replayed on these same inputs. The check's replay leaves
        the update inputs as one call writes them; the new graph's checked replay writes them the
        same way from the same state, so the caller sees one call: that call's outputs come back
        with the recording and are not replayed again (a second replay applied an update such as
        a training step twice). A refused recording carries the call's outputs as
        ``ordinary_outputs``, with the updated inputs put back to one call's state."""
        bind = frozenset(c[0] for c in stable)
        before, outs1, after = self._replay_kept(e, inputs)
        try:
            nb = self._capture(e.key, inputs, outs1, before, after, bind=bind)
        except BaseException as exc:
            for i, v in after.items():       # the recording rolled the updates back: one call's state
                inputs[i].copy_(v)
            try:
                exc.ordinary_outputs = self._fresh(outs1, inputs)
            except AttributeError:
                pass
            raise
        nb.ptrs = stable
        self.adopted += 1
        return nb, self._fresh(outs1, inputs)

    def _replay_kept(self, e: _Entry, inputs):
        """(before, outputs, after) of one replay of e kept for a new recording: GPU copies of the
        updated inputs before and after it and of its outputs. When those copies do not fit on the
        GPU the replay's writes are undone (no call happened) and CaptureError is raised: the
        caller replays e as before (2026-12-01: an encoder AdamW step capped near eager's peak ran
        out of memory cloning an output slot's outputs on an 8 GB card, tests/test_memory_rows.py)."""
        before = self._keep_updated(inputs, None)
        try:
            self._launch(e, inputs)
            outs1 = [o.clone() for o in e.outs]
            after = {i: inputs[i].detach().clone() for i in self.update}
        except Exception as exc:  # noqa: BLE001
            from .runtime import device_oom
            if not device_oom(exc):
                raise
            for i, v in before.items():
                inputs[i].copy_(v)
            raise CaptureError(f"graphed(): the copies a new recording of {self.cp.program.name!r} keeps do "
                               f"not fit on the GPU; it is not made", code="TS800") from exc
        return before, outs1, after

    def _fresh(self, outs, inputs) -> List[torch.Tensor]:
        """Outputs already cloned, with the updated inputs themselves in their places."""
        outs = list(outs)
        for i, j in self.update.items():
            outs[j] = inputs[i]
        return outs

    def _replay(self, e: _Entry, inputs):
        b, outs = self._pick(e, inputs)
        if outs is not None:
            self._fast = None
            return outs
        self._fast = self._fast_entry(e, b, inputs)
        return self._replay_one(b, inputs)

    def _fast_entry(self, e: _Entry, b: _Entry, inputs):
        """The fast path record for replaying b again on inputs with this exact signature, or None
        when a replay of b needs more than the graph: an input copied in or bound with static=, an
        index check or sentinel to read after it, output slots or copies, updated inputs to hand
        back, an L2 window. Then __call__ skips the signature dict, the bound recording's address
        scan and the launch bookkeeping, which replaying b on these inputs makes no use of (each is
        a no op for them); any other input, option or recording takes the full path again."""
        if (b is not e.bound or not b.full or b.cin or b.sin or b.fnp is not None or b.done is not None
                or b.ring is not None or self.outputs != "static" or self.update
                or self._l2 is not None or self._l2_scope):
            return None
        cp = self.cp
        sig = tuple([(t.data_ptr(), t.shape, t.stride(), t.dtype, t.get_device()) for t in inputs])
        return (sig, (bool(cp.opts.allow_tf32), bool(cp.opts.deterministic)), e, b, tuple(b.outs))

    def _replay_one(self, e: _Entry, inputs):
        ring = e.ring
        if ring is not None:
            for s in ring:
                if _free(s):
                    self._launch(s, inputs)
                    return self._slot_outputs(s, inputs)
            if len(ring) < RING_MAX and not e.ring_off:
                outs = self._ring_add(e, inputs)
                if outs is not None:
                    return outs
            self.ring_copies += 1
        self._launch(e, inputs)
        outs = []
        inv = {j: i for i, j in self.update.items()}
        for j, o in enumerate(e.outs):
            if j in inv:
                outs.append(inputs[inv[j]])
            else:
                outs.append(o if self.outputs == "static" else o.clone())
        return outs

    def _slot_outputs(self, s: _Entry, inputs) -> List[torch.Tensor]:
        """Views of a slot's buffers (each a new tensor, so any reference the caller keeps to it
        counts on the buffer's storage), the updated inputs themselves in their places."""
        outs = [h[0].detach() for h in s.hand]
        for i, j in sorted(self.update.items(), key=lambda kv: kv[1]):
            outs.insert(j, inputs[i])
        return outs

    def _ring_add(self, e: _Entry, inputs):
        """This call made by e, then e recorded again as an output slot (module docstring, Outputs),
        checked bitwise against it; its checked replay writes the updated inputs from the same
        state, so the caller sees one call. A slot that cannot be recorded (a mismatch, out of
        memory) leaves e on cloned outputs from then on. None when even this call's copies do not
        fit (nothing written): the caller replays e as a slotless recording."""
        try:
            before, outs1, after = self._replay_kept(e, inputs)
        except CaptureError as exc:
            e.ring_off = True
            self.ring_refusals.append(str(exc).splitlines()[0][:200])
            return None
        try:
            s = self._capture(e.key, inputs, outs1, before, after, bind=e.bind, share=e)
        except BaseException as exc:
            for i, v in after.items():
                inputs[i].copy_(v)
            if not isinstance(exc, Exception):
                raise
            e.ring_off = True
            self.ring_refusals.append(f"{type(exc).__name__}: {str(exc).splitlines()[0][:200] if str(exc) else ''}")
            return self._fresh(outs1, inputs)
        e.ring.append(s)
        return self._slot_outputs(s, inputs)

    def _launch(self, e: _Entry, inputs) -> None:
        """Copy the inputs into e's buffers, replay e, read its index checks and sentinels."""
        static_in = e.static_in
        for i in e.sin:
            t, s = inputs[i], static_in[i]
            if t.data_ptr() != s.data_ptr() or t.shape != s.shape:
                raise BucketError(f"[TS802] graphed(): input {i} is bound by address; pass the tensor the graph was "
                                  f"recorded with", code="TS802")
        # adopted inputs (e.bind) are the graph's own input memory (checked by _pick): not copied
        cin = e.cin
        if cin:
            _copy_all([static_in[i] for i in cin], [inputs[i] for i in cin])
        fnp = e.fnp
        if fnp is not None:
            fnp.fill(0)                    # pinned host memory: a memset, the last replay is done
        if self._l2_scope and not e.l2win and e.key not in self._l2_warned:
            # an l2_persist block is open for this program, but this graph was recorded before it:
            # the set aside is there, the graph's kernels carry no window (say so, once per graph)
            self._l2_warned.add(e.key)
            import warnings
            warnings.warn(f"[TS803] l2_persist: a graph of {self.cp.program.name!r} recorded before the block is "
                          f"replayed inside it without the persisting L2 window; open the block before the "
                          f"program's first call to record its graphs with the window", stacklevel=3)
        if self._l2 is not None and not _l2_scoped():   # TRUESTAR_L2_PERSIST: the set aside only around this replay
            with self._l2.around():
                e.graph.replay()
        else:
            e.graph.replay()
        self.replays += 1
        if e.done is not None:
            if e.early is None:
                e.done.record()
            e.done.synchronize()
            if fnp is not None and fnp.any():
                self._located(e, inputs)
            n = len(e.pending)
            if n and e.hnp[:n].any():
                from .checks import bounds_error
                hit = next(p for p, h in zip(e.pending, e.host[:n].tolist()) if h)
                _, op, node, index, size, unique = hit
                raise bounds_error(op, node, index, size, unique)

    def _located(self, e, inputs):
        """A sentinel fired in a replay: the ordinary locate run on these inputs names the op."""
        cp = self.cp
        bkey = tuple([t.shape for t in inputs])
        rt = cp._bound.get(bkey) or cp._bind(inputs, bkey)   # a program image answered the first call unbound
        rt.chk = e.chk
        e.chk.flags = e.flags[0]
        try:
            cp._locate([t for t in inputs], rt, " (in a CUDA graph replay)")
        finally:
            rt.chk = None
        from .checks import SentinelError
        raise SentinelError(f"truestar check: a compiled in check fired in a CUDA graph replay of "
                            f"{cp.program.name!r}. The results of this call were not returned.",
                            check="nan", program=cp.program.name)

    @property
    def num_graphs(self) -> int:
        """The number of CUDA graphs recorded."""
        return len(self._entries)


def _pool_ranges(pool) -> List[tuple]:
    """(start, end) of every segment of the CUDA graph memory pool `pool` (the allocator's snapshot)."""
    pid = tuple(pool)
    return [(s["address"], s["address"] + s["total_size"]) for s in torch.cuda.memory_snapshot()
            if tuple(s.get("segment_pool_id", ())) == pid]


def _l2_scoped() -> bool:
    """An l2_persist block holds the persisting limit: replays leave it alone."""
    from . import l2persist
    return l2persist.scoped()
