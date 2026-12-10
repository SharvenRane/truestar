"""Exact data parallel training: the same parameter bits at every world size (docs/DISTRIBUTED.md).

The unit of float work. A float gradient summed over ranks has bits that depend on how the rows were
grouped, so the float computation here never depends on the world size W. The global batch of B rows
is cut into ``units`` equal units (B % units == 0 and units % W == 0, else TS1945); rank r owns units
``[r * units / W, (r + 1) * units / W)``. For every owned unit the trainer zeroes the gradients, seeds
the random number generator from (seed, step, unit index), runs the forward, ``loss_fn(model,
unit_batch)`` and the backward, and keeps a float copy of every parameter's gradient (a parameter with
no gradient contributes zeros). A unit's forward and backward therefore see the same rows, weights and
random stream whatever W is, so each unit's gradient has the same bits at every W.

The sum. The unit gradients (and the unit losses, as one more float64 tensor) go through the integer
all reduce of fixedpoint.py and transport.py: a per scale block exponent MAX over this rank's units, a
MAX all reduce of the exponent vector, the shifts for ``units`` summands (never W), an exact int64 sum
of this rank's encoded units, an int64 SUM all reduce in buckets of ``bucket_entries`` entries, and the
decode divided by ``units`` (the mean over units) into ``p.grad``. Integer sums are exact in every
order, so the decoded gradient depends on the unit gradients alone: on neither W, the buckets, the
transport mode nor the arrival order of messages. Then ``optimizer.step()`` runs on identical inputs on
every rank, and every rank keeps an identical replica; every ``check_every`` steps the ranks compare a
sha256 of their parameter and buffer bytes and stop with TS1947 if any differs.

Random numbers. Before unit u of step k the CPU generator is seeded with
``derive_seed(seed, k, u)``: the low 63 bits of sha256 of the text ``"truestar.exact_dp:{seed}:{k}:{u}"``.
Dropout and every other draw from the global generator in the forward or the backward are thereby a
function of (seed, step, unit). The global generator state the caller had before ``step`` is restored
afterwards.

Memory. Each rank keeps one float copy of the gradients for every unit it owns (units / W copies)
until the exponents are agreed; the integer sum then needs one int64 vector of the parameter count.

Limits. A module whose buffers change in the forward (BatchNorm running statistics in training mode)
updates them from this rank's units alone, so the replicas differ and the replica check raises TS1947.
CPU float kernels can depend on the intra op thread count, so the trainer records
``torch.get_num_threads()`` in its checkpoint and refuses (TS1946) to resume under another count; the
single process reference and the ranks must run with the same count. Sparse gradients are refused
(TS1944).

Written from the definitions above; no code from another data parallel library is used.
"""

from __future__ import annotations

import contextlib
import datetime
import hashlib
import os
import pickle
import random
import sys
import tempfile
import threading
import time
import traceback
from dataclasses import dataclass
from typing import Any, Callable, List, Optional

import torch

from . import fixedpoint as fp
from .fixedpoint import FixedPointError
from .transport import LoopbackTransport, TorchDistTransport, Transport, exact_all_reduce

FORMAT = "truestar.exact_dp/1"


_UNIT_STREAMS: dict = {}   # (device, W > 1) -> the side CUDA stream units run on beside the current one


def _streams_agree(dev: torch.device, side: Any, tries: int = 3) -> bool:
    """True when backward passes run on ``side`` beside the current stream give the weight gradient bits
    of the same passes in turn. Its own tensors and generator: the global random state and the user's
    model are not touched. On A10G with cuBLAS started before CUBLAS_WORKSPACE_CONFIG, 10 of 15 such
    gradients differed over 5 tries; with the variable set first, none over 5 tries in 4 processes."""
    import torch.nn.functional as F

    g = torch.Generator(device=dev).manual_seed(0)
    dims = ((512, 1536), (2048, 512), (512, 2048))
    ws = [torch.randn(o, i, device=dev, generator=g).div_(i ** 0.5).requires_grad_() for i, o in dims]
    xs = [torch.randn(2048, i, device=dev, generator=g) for i, _ in dims]

    def run(order):
        cur = torch.cuda.current_stream(dev)
        side.wait_stream(cur)
        out = []
        for u, st in enumerate(order):
            with torch.cuda.stream(st):
                for w in ws:
                    w.grad = None
                loss = sum(F.linear(x, w).mul(u + 1).square().mean() for w, x in zip(ws, xs))
                loss.backward()
                del loss
                out.append([w.grad.clone() for w in ws])
        cur.wait_stream(side)
        torch.cuda.synchronize(dev)
        return out

    cur = torch.cuda.current_stream(dev)
    ref = run([cur, cur])
    for _ in range(tries):
        got = run([side, cur])
        if any(not torch.equal(a, b) for ra, ga in zip(ref, got) for a, b in zip(ra, ga)):
            return False
    return True


def derive_seed(seed: int, step: int, unit: int) -> int:
    """The 63 bit generator seed of unit ``unit`` at step ``step``: independent of the world size."""
    h = hashlib.sha256(f"truestar.exact_dp:{int(seed)}:{int(step)}:{int(unit)}".encode()).digest()
    return int.from_bytes(h[:8], "little") & ((1 << 63) - 1)


def _tensor_bytes(t: torch.Tensor) -> bytes:
    t = t.detach().to("cpu").contiguous().reshape(-1)
    return t.view(torch.uint8).numpy().tobytes() if t.numel() else b""


def _bytes_of(tensors: List[torch.Tensor]) -> List[memoryview]:
    """The bytes of every tensor, as ``_tensor_bytes`` gives them, with one copy to the host per device
    (the per tensor copies, each a synchronisation, cost more than the hash on a GPU)."""
    out: List[Any] = [None] * len(tensors)
    by_dev: dict = {}
    for i, t in enumerate(tensors):
        by_dev.setdefault(t.device, []).append(i)
    for dev, idx in by_dev.items():
        flat = [tensors[i].detach().contiguous().reshape(-1).view(torch.uint8) for i in idx]
        whole = torch.cat(flat) if len(flat) > 1 else flat[0]
        if dev.type == "cuda":
            # through page locked memory: a copy to pageable memory runs at a ninth of the speed
            host = torch.empty(whole.numel(), dtype=torch.uint8, pin_memory=True)
            host.copy_(whole)
        else:
            host = whole.to("cpu")
        mv, off = memoryview(host.numpy()), 0
        for i, f in zip(idx, flat):
            out[i] = mv[off:off + f.numel()]
            off += f.numel()
    return out


_COPY_STREAMS: dict = {}   # (device, purpose) -> the stream the digests copy to the host on
_HASH_CHUNK = 1 << 24      # bytes per copy of a streamed digest


# torch.utils.deterministic.fill_uninitialized_memory is one setting for the whole process. Steps that run
# at the same time in several threads share one save and restore: the first to start saves the caller's
# value and turns the fill off, the last to finish puts the saved value back, so overlapping steps never
# leave the setting off (a per step save and restore would: A saves on, B saves off, A restores on, B
# restores off). While a step runs, torch work in other threads of the process also runs without the fill.
_FILL_LOCK = threading.Lock()
_FILL_STATE = {"depth": 0, "saved": None}


@contextlib.contextmanager
def _fill_scope(fill: bool):
    import torch.utils.deterministic as det

    with _FILL_LOCK:
        if _FILL_STATE["depth"] == 0:
            _FILL_STATE["saved"] = det.fill_uninitialized_memory
        _FILL_STATE["depth"] += 1
        det.fill_uninitialized_memory = bool(fill) and bool(_FILL_STATE["saved"])
    try:
        yield
    finally:
        with _FILL_LOCK:
            _FILL_STATE["depth"] -= 1
            if _FILL_STATE["depth"] == 0:
                det.fill_uninitialized_memory = _FILL_STATE["saved"]
                _FILL_STATE["saved"] = None


def _hash_streamed(h: Any, tensors: List[torch.Tensor], prefixes: Optional[List[bytes]] = None,
                   ready: Any = None, purpose: str = "params") -> None:
    """``h.update`` with each prefix and then the bytes of each tensor, in order: the bytes of
    ``_bytes_of``, so the same digest. Tensors all on one CUDA device copy to page locked memory in chunks
    of ``_HASH_CHUNK`` on a stream of their own, and each chunk hashes as soon as its copy is done, so the
    copy runs during the hash (169 MB of parameters on A10G: 130 ms copy then hash, about 110 ms
    streamed). ``ready``, an event the copies wait for (default: recorded on the current stream now).
    Other placements go through ``_bytes_of``."""
    devs = {t.device for t in tensors}
    if len(devs) != 1 or next(iter(devs)).type != "cuda":
        for i, b in enumerate(_bytes_of(tensors)):
            if prefixes is not None:
                h.update(prefixes[i])
            h.update(b)
        return
    dev = next(iter(devs))
    st = _COPY_STREAMS.get((dev, purpose))
    if st is None:
        st = _COPY_STREAMS[(dev, purpose)] = torch.cuda.Stream(dev)
    if ready is None:
        ready = torch.cuda.Event()
        ready.record(torch.cuda.current_stream(dev))
    st.wait_event(ready)
    done = []                                   # (end offset, event) per chunk, in order
    with torch.cuda.stream(st):                 # a layout copy, if any, also after ``ready``
        flat = [t.detach().contiguous().reshape(-1).view(torch.uint8) for t in tensors]
        total = sum(f.numel() for f in flat)
        host = torch.empty(max(total, 1), dtype=torch.uint8, pin_memory=True)
        off = 0
        for f in flat:
            n, a = f.numel(), 0
            while a < n:
                c = min(_HASH_CHUNK, n - a)
                host[off + a:off + a + c].copy_(f[a:a + c], non_blocking=True)
                ev = torch.cuda.Event()
                ev.record(st)
                done.append((off + a + c, ev))
                a += c
            off += n
    mv = memoryview(host.numpy())
    k, synced_to, off = 0, 0, 0
    for i, f in enumerate(flat):
        if prefixes is not None:
            h.update(prefixes[i])
        end = off + f.numel()
        pos = off
        while pos < end:
            while synced_to <= pos:             # the chunks cover the bytes in order
                done[k][1].synchronize()
                synced_to = done[k][0]
                k += 1
            upto = min(end, synced_to)
            h.update(mv[pos:upto])
            pos = upto
        off = end
    st.synchronize()                            # every copy done before host and flat are let go


def state_sha256(model: torch.nn.Module) -> str:
    """sha256 over the names, dtypes, shapes and bytes of every parameter and buffer of ``model``."""
    h = hashlib.sha256()
    items = list(model.state_dict().items())
    _hash_streamed(h, [t for _, t in items], [f"{name}|{t.dtype}|{tuple(t.shape)}|".encode() for name, t in items])
    return h.hexdigest()


def _batch_rows(batch: Any, out: List[int]) -> None:
    if isinstance(batch, torch.Tensor):
        if batch.dim() == 0:
            raise FixedPointError("TS1945", "a 0 dim tensor in the global batch has no batch dim to cut into units")
        out.append(int(batch.shape[0]))
    elif isinstance(batch, (tuple, list)):
        for v in batch:
            _batch_rows(v, out)
    elif isinstance(batch, dict):
        for v in batch.values():
            _batch_rows(v, out)


def _slice(batch: Any, lo: int, hi: int) -> Any:
    if isinstance(batch, torch.Tensor):
        return batch[lo:hi]
    if isinstance(batch, tuple):
        return tuple(_slice(v, lo, hi) for v in batch)
    if isinstance(batch, list):
        return [_slice(v, lo, hi) for v in batch]
    if isinstance(batch, dict):
        return {k: _slice(v, lo, hi) for k, v in batch.items()}
    return batch


@dataclass(frozen=True)
class StepResult:
    """One step: the mean loss over units (float64 through the integer path), the step index (0 for the
    step taken from a fresh trainer), and sha256 digests of the parameters and buffers after the update
    and of the decoded mean gradients (with the mean loss). The digests are taken on the steps that
    check the replicas (every ``check_every`` steps, every step by default) and are None on the others."""

    loss: float
    step: int
    params_sha256: Optional[str]
    grads_sha256: Optional[str]
    # with replica_check="fingerprint": the device fingerprints (fingerprint.py) in place of the digests
    params_fp: Optional[str] = None
    grads_fp: Optional[str] = None


class ExactDataParallel:
    """Data parallel training whose parameter bits do not depend on the world size (module docstring).

    ``loss_fn(model, unit_batch)`` returns a scalar tensor, usually the mean loss over the unit's rows;
    the step's gradient is then the mean over units of the unit gradients, which is the mean over the
    global batch. Every rank builds the same model and optimizer and passes the whole global batch to
    ``step``; the trainer slices the units this rank owns."""

    def __init__(self, model: torch.nn.Module, optimizer: torch.optim.Optimizer,
                 loss_fn: Callable[[torch.nn.Module, Any], torch.Tensor], *, units: int,
                 transport: Optional[Transport] = None, block: int = fp.DEFAULT_BLOCK, mode: str = "bytes",
                 bucket_entries: Optional[int] = None, seed: int = 0, check_every: int = 1,
                 overlap: bool = False, nccl_max_ctas: Optional[int] = None,
                 replica_check: str = "sha256", grid: str = "int64") -> None:
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.transport = transport if transport is not None else LoopbackTransport()
        self.rank, self.world = int(self.transport.rank), int(self.transport.world)
        if not isinstance(units, int) or isinstance(units, bool) or units < 1:
            raise FixedPointError("TS1944", f"units={units!r}: a positive int")
        if units % self.world:
            raise FixedPointError("TS1945", f"{units} units do not split evenly over {self.world} ranks; use a "
                                            f"multiple of {self.world} units")
        fp.summand_bits(units)  # TS1941 for too many units, before any work
        if grid == "int32":
            fp.shifts(torch.zeros(1, dtype=torch.int64), units, fp.GRID_BITS["int32"])  # TS1941 on the int32 grid
        if mode not in ("bytes", "native"):
            raise FixedPointError("TS1944", f"mode {mode!r}: bytes or native")
        if bucket_entries is not None and (not isinstance(bucket_entries, int) or bucket_entries < 1):
            raise FixedPointError("TS1944", f"bucket_entries={bucket_entries!r}: None or a positive int")
        if not isinstance(check_every, int) or check_every < 0:
            raise FixedPointError("TS1944", f"check_every={check_every!r}: an int, 0 for never")
        if overlap and mode != "native":
            raise FixedPointError("TS1944", "overlap=True runs on the library's native int64 collectives; use "
                                            "mode='native'")
        if overlap and self.world > 1 and not isinstance(self.transport, TorchDistTransport):
            raise FixedPointError("TS1944", f"overlap=True needs a torch.distributed transport, got "
                                            f"{type(self.transport).__name__}")
        if nccl_max_ctas is not None and (not isinstance(nccl_max_ctas, int) or isinstance(nccl_max_ctas, bool)
                                          or nccl_max_ctas < 1 or not overlap):
            raise FixedPointError("TS1944", f"nccl_max_ctas={nccl_max_ctas!r}: None, or a positive int with "
                                            "overlap=True (it caps the CTAs of the overlapped sum's two "
                                            "communicators)")
        if replica_check not in ("sha256", "fingerprint"):
            raise FixedPointError("TS1944", f"replica_check={replica_check!r}: 'sha256' (the parameters and "
                                            "gradients copied to the host and hashed there) or 'fingerprint' "
                                            "(an integer fingerprint computed on their device, fingerprint.py)")
        self.replica_check = replica_check
        if grid not in fp.GRID_BITS:
            raise FixedPointError("TS1944", f"grid={grid!r}: 'int64' (62 bits, the default) or 'int32' (30 bits: "
                                            "half the bytes of the integer sum on the wire, a coarser grid, "
                                            "docs/DISTRIBUTED.md)")
        self.grid = grid
        self._bits = fp.GRID_BITS[grid]
        self._wire = fp.GRID_DTYPE[grid]
        self.nccl_max_ctas = nccl_max_ctas
        self.units = units
        self.mode = mode
        self.overlap = bool(overlap)
        self.bucket_entries = bucket_entries
        self.seed = int(seed)
        self.check_every = check_every
        self.named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        self.params = [p for _, p in self.named]
        self.plan = fp.ScalePlan.of(self.params, block)   # TS1944 for a bad block
        # the plan the sum uses: every parameter, then the unit loss as one float64 entry
        self._sum_plan = fp.ScalePlan(self.plan.sizes + (1,), self.plan.block)
        self.block = self.plan.block
        self.step_count = 0
        self.batch_size: Optional[int] = None
        self._resumed_batch = False
        # test hook: called with the trainer after the optimizer update, before the replica check
        self.debug_after_update: Optional[Callable[["ExactDataParallel"], None]] = None
        lo = self.rank * (units // self.world)
        self.owned = range(lo, lo + units // self.world)
        self._ov = None
        if self.overlap and self.world > 1:
            import torch.distributed as dist

            ranks = dist.get_process_group_ranks(self.transport.group) if self.transport.group is not None \
                else list(range(dist.get_world_size()))
            # two communicators: the small exponent MAX of a bucket never queues behind a large SUM.
            # nccl_max_ctas caps the thread blocks NCCL runs them with (NCCL's max_ctas): on 4 A10G behind a
            # host bridge (no P2P) one CTA took the W = 4 step from 108.6 to 91.2 ms (fewer SMs taken
            # from the backward, the link the limit either way); torch DDP on a 1 CTA group went from 98.2
            # to 77.0 ms. Not a default: with NVLink one CTA would cap the bandwidth. The collectives move
            # bytes, MAX or add int64, so the bits do not depend on it
            opts = None
            if nccl_max_ctas is not None and dist.get_backend() == "nccl":
                from torch.distributed import ProcessGroupNCCL

                opts = ProcessGroupNCCL.Options()
                opts.config.max_ctas = int(nccl_max_ctas)
            self._ov_groups = (dist.new_group(ranks, pg_options=opts), dist.new_group(ranks, pg_options=opts))

    # identity of the run --------------------------------------------------------------------------

    def fingerprint(self) -> list:
        """Parameter names, shapes and dtypes, the layout a checkpoint must match."""
        return [[n, list(p.shape), str(p.dtype)] for n, p in self.named]

    def optimizer_layout(self) -> dict:
        """The optimizer class and its parameter names per group."""
        names = {id(p): n for n, p in self.model.named_parameters()}
        groups = [[names.get(id(p), "<not in model>") for p in g["params"]] for g in self.optimizer.param_groups]
        return {"class": type(self.optimizer).__name__, "groups": groups}

    # the step ---------------------------------------------------------------------------------------

    def _buckets(self, n: int) -> Optional[List[int]]:
        if self.bucket_entries is None:
            return None
        b = self.bucket_entries
        return [b] * (n // b) + ([n % b] if n % b else [])

    def _grid(self) -> fp.PaddedGrid:
        """The padded grid layout of the gradient plan, on the device the grid arithmetic runs on."""
        dev = self.params[0].device if self.params else torch.device("cpu")
        g = getattr(self, "_padded", None)
        if g is None or g.device != fp.work_device(dev):
            g = self._padded = fp.PaddedGrid(self._sum_plan, dev)
        return g

    def _slab(self, grid: fp.PaddedGrid, rows: int) -> torch.Tensor:
        """``rows`` unit buffers of the padded layout as the rows of one tensor, kept across steps: the
        padding entries are zeroed once here and never written, so a unit fills only its tensors' runs,
        and the encode reads every row in one pass (``PaddedGrid.encode_rows_of``)."""
        dt = grid.buffer_dtype([p.dtype for p in self.params])
        got = getattr(self, "_slab_buf", None)
        if got is None or got.shape[0] < rows or got.dtype != dt or got.device != grid.device \
                or got.shape[1] != grid.numel:
            self._slab_buf = None                      # the old slab freed before the new one
            got = self._slab_buf = torch.zeros(rows, grid.numel, dtype=dt, device=grid.device)
        return got

    def _unit_streams(self, n: int, least: int = 2) -> Optional[List[Any]]:
        """``n`` CUDA streams for the units of a step to run side by side, or None to run them one after
        the other. A unit's gradients are the same bits on any stream and beside any other kernel only
        when every kernel is deterministic, so the streams are used under
        ``torch.use_deterministic_algorithms(True)`` alone (without it the units run in turn, as they did).
        The dropout seed of each unit is set before its kernels are issued, so it does not depend on the
        schedule. cuBLAS also needs ``CUBLAS_WORKSPACE_CONFIG`` (``:4096:8`` or ``:16:8``) set before the
        process's first CUDA matmul (a cuBLAS handle created before it does not see it; with the
        variable set after a first matmul, units side by side gave other gradient bits run to run on
        A10G, and units in turn other bits than a fresh process, see docs/DISTRIBUTED.md); without the
        variable the units run in turn. The first use of a side stream checks it (``_streams_agree``):
        weight gradients computed on the side stream beside the current one must equal those computed
        in turn, else the units of this process run in turn and a warning says why. Units of 8 rows on
        A10G: 4 units 163.7 ms in turn, 138.5 ms side by side, the same bits."""
        if n < least or not self.params or not self.params[0].is_cuda or not torch.are_deterministic_algorithms_enabled() \
                or os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8"):
            return None
        # the units alternate between one side stream and the current stream. One side stream per device
        # for every trainer of the process: the caching allocator keeps a pool per stream, and a stream
        # per unit and per trainer kept as many pools (the 12 trainers of the scaling bench on one A10G
        # ran short of memory and slowed every model of the process, torch DDP and FSDP included); two
        # streams keep most of the gain (4 units: 143.3 ms, 138.7 with four streams)
        # with W > 1 the side stream has the highest priority: the earlier units finish first and their
        # exchange starts during the last unit's pass (W = 2, 4 units: 145.7 to 140.3 ms per step); at
        # W = 1 nothing waits on the earlier units and the priority cost 2 ms (159.5 against 161.8)
        dev = self.params[0].device
        high = self.world > 1
        side = _UNIT_STREAMS.get((dev, high))
        if side is None:
            side = torch.cuda.Stream(dev, priority=-1 if high else 0)
            if not _streams_agree(dev, side):
                import warnings
                warnings.warn("ExactDataParallel: weight gradients on two CUDA streams side by side differ from "
                              "the same gradients in turn, so this process's units run in turn. cuBLAS most "
                              "likely started before CUBLAS_WORKSPACE_CONFIG was set; set it before the "
                              "process's first CUDA matmul (docs/DISTRIBUTED.md), or the bits of this process "
                              "need not equal those of a fresh one", RuntimeWarning, stacklevel=3)
                side = False
            _UNIT_STREAMS[(dev, high)] = side
        if side is False:
            return None
        cur = torch.cuda.current_stream(dev)
        self._streams = [side if k % 2 == 0 else cur for k in range(n)]
        return self._streams

    def _unit_grads(self, unit_batch: Any, unit: int, out: Optional[torch.Tensor] = None) -> torch.Tensor:
        """The unit's gradients and its loss, packed into one buffer of the padded grid layout
        (``fp.PaddedGrid``) where the grid arithmetic runs: the parameters' device, or the CPU for a
        device without float64. The buffer is float32 when no gradient and not the loss is float64
        (``PaddedGrid.buffer_dtype``: every grid step widens to float64 first, so the integers are those
        of a float64 buffer), else float64. A parameter with no gradient contributes zeros. ``out``, a
        buffer of the layout whose padding holds zeros (a row of ``_slab``), is filled and returned
        when its dtype is the one needed."""
        for p in self.params:
            p.grad = None
        torch.manual_seed(derive_seed(self.seed, self.step_count, unit))
        loss = self.loss_fn(self.model, unit_batch)
        if not isinstance(loss, torch.Tensor) or loss.numel() != 1:
            raise FixedPointError("TS1944", "loss_fn must return a tensor of one element")
        loss.reshape(()).backward()
        grid = self._grid()
        dt = grid.buffer_dtype([p.dtype for p in self.params] + [loss.dtype])
        reuse = out is not None and out.dtype == dt and out.device == grid.device
        buf = out if reuse else grid.new(dt)
        for p, st in zip(self.params, grid.starts):
            g = p.grad
            if g is None:
                if reuse and p.numel():
                    buf[st:st + p.numel()].zero_()
                continue
            if g.is_sparse:
                raise FixedPointError("TS1944", "a sparse gradient: the integer all reduce sums dense gradients")
            if g.dtype not in (torch.float32, torch.float16, torch.bfloat16, torch.float64):
                raise FixedPointError("TS1944", f"dtype {g.dtype}: the integer all reduce sums float64, float32, "
                                                "float16 or bfloat16 values")
            if g.numel():
                buf[st:st + g.numel()].copy_(g.detach().reshape(-1))     # widening is exact
        st = grid.starts[-1]
        buf[st:st + 1].copy_(loss.detach().to(grid.device).reshape(1))  # the copy before the widening (MPS)
        return buf

    # torch.utils.deterministic.fill_uninitialized_memory during a step. With deterministic algorithms on,
    # torch fills every new tensor (NaN, or the integer max) before its kernel writes it, unless this flag
    # is off; every kernel of the step writes all of its output, so the fill never reaches a value. It
    # cost 7.1 of a 150 ms W = 4 step on 4 T4 (about 260 fills per step, most in the unit's backward). The
    # caller's setting is restored after the step (_fill_scope: one save for steps that overlap in threads).
    # True keeps the caller's setting inside the step too
    FILL_UNINITIALIZED = False

    def step(self, global_batch: Any) -> StepResult:
        """One optimizer step on ``global_batch`` (a tensor, or a tuple, list or dict of tensors with the
        batch on dim 0; every rank passes the same global batch). A refusal (TS1940, TS1945) leaves the
        parameters, the optimizer state and the step counter as they were, on every rank together."""
        with _fill_scope(self.FILL_UNINITIALIZED):
            return self._step(global_batch)

    def _step(self, global_batch: Any) -> StepResult:
        rows: List[int] = []
        _batch_rows(global_batch, rows)
        if not rows:
            raise FixedPointError("TS1945", "the global batch holds no tensor")
        b = rows[0]
        if any(r != b for r in rows):
            raise FixedPointError("TS1945", f"the global batch's tensors disagree on dim 0: {sorted(set(rows))}")
        if b == 0 or b % self.units:
            raise FixedPointError("TS1945", f"a global batch of {b} rows does not cut into {self.units} equal units")
        if self.batch_size is not None and b != self.batch_size:
            if self._resumed_batch:
                raise FixedPointError("TS1946", f"the checkpoint was trained on a global batch of {self.batch_size} "
                                                f"rows, this step passes {b}")
            raise FixedPointError("TS1945", f"this run's global batch has {self.batch_size} rows, this step passes {b}")
        per = b // self.units
        sp = self._sum_plan

        # at W = 1 there is no collective to overlap: the flat path, the same bits (its units side by side)
        if self.overlap and self.world > 1:
            if self.params and self.params[0].is_cuda \
                    and not torch.are_deterministic_algorithms_enabled():
                raise FixedPointError("TS1948", "overlap=True on CUDA ranks needs torch.use_deterministic_algorithms("
                                                "True): with default kernels the backward's bits can depend on the "
                                                "collectives running beside it")
            with torch.random.fork_rng(devices=[]):
                dec = self._reduce_overlapped(global_batch, per)
            return self._finish(dec, b)

        with torch.random.fork_rng(devices=[]):
            kept, exps = [], None
            grid = self._grid()
            slab = self._slab(grid, len(self.owned))
            streams = self._unit_streams(len(self.owned))
            cur = torch.cuda.current_stream(grid.device) if streams else None
            es = []
            if streams:
                streams[0].wait_stream(cur)           # once: the side stream starts after this step's inputs
            for k, u in enumerate(self.owned):
                with torch.cuda.stream(streams[k]) if streams else contextlib.nullcontext():
                    g = self._unit_grads(_slice(global_batch, u * per, (u + 1) * per), u, slab[k])
                    es.append(grid.exponents(g))
                kept.append(g)
            if streams:
                cur.wait_stream(streams[0])
                for t in es + kept:
                    t.record_stream(cur)
            for e in es:
                exps = e if exps is None else torch.maximum(exps, e)
        for p in self.params:
            p.grad = None
        exps = exact_all_reduce(exps, self.transport, op="max", mode=self.mode)
        try:
            fp.check_finite(exps, sp, what="gradient or loss")
        except FixedPointError as exc:
            raise FixedPointError("TS1940", f"step {self.step_count}: {str(exc).split('] ', 1)[1]}") from None
        s = fp.shifts(exps, self.units, self._bits)
        if all(g.data_ptr() == slab[k].data_ptr() and g.dtype == slab.dtype for k, g in enumerate(kept)):
            total = grid.encode_rows_of(slab[:len(kept)], s)      # every unit in one pass
        else:
            total = None
            for g in kept:
                total = grid.encode(g, s, total)
        del kept
        # the int32 grid's values and this rank's partial sum fit int32 (the headroom lemma with 30 bits),
        # so the cast is exact and only the wire narrows; the decode reads int64
        total = exact_all_reduce(total.to(self._wire), self.transport, op="sum", mode=self.mode,
                                 buckets=self._buckets(grid.numel)).to(torch.int64)
        dtypes = [p.dtype for p in self.params] + [torch.float64]
        shapes = [p.shape for p in self.params] + [torch.Size([1])]
        dec = grid.decode(total, s, divisor=self.units, dtypes=dtypes, shapes=shapes)
        return self._finish(dec, b)

    def _finish(self, dec: List[torch.Tensor], b: int) -> StepResult:
        """The decoded mean gradients (and the mean loss, last) into ``p.grad``, the digests, the update."""
        for p, g in zip(self.params, dec[:-1]):
            p.grad = g.to(p.device)
        # the digests cost a copy of the parameters and the gradients to the host and a CPU sha256 of
        # each; they are taken on the steps that check the replicas (every step at the default 1)
        checks = bool(self.check_every) and (self.step_count + 1) % self.check_every == 0
        if checks and self.replica_check == "fingerprint":
            return self._finish_fingerprint(dec, b)
        gh, hasher = None, None
        if checks:
            # the gradient digest hashes on a thread (hashlib lets go of the GIL for large buffers) while
            # the update runs and the parameter digest hashes here: the same digests, at the same time
            import threading

            gh = hashlib.sha256()
            ready = None
            if dec and dec[0].is_cuda:
                ready = torch.cuda.Event()
                ready.record(torch.cuda.current_stream(dec[0].device))
            hasher = threading.Thread(target=_hash_streamed, args=(gh, list(dec), None, ready, "grads"), daemon=True)
            hasher.start()
        loss = float(dec[-1].item())
        params_digest = None
        try:
            self.optimizer.step()
            done = self.step_count
            self.step_count += 1
            self.batch_size = b
            if self.debug_after_update is not None:
                self.debug_after_update(self)
            if checks:
                params_digest = state_sha256(self.model)
        finally:
            if hasher is not None:
                hasher.join()
        grads_digest = gh.hexdigest() if gh is not None else None
        digest = self.check_replicas(params_digest) if checks else None
        return StepResult(loss, done, digest, grads_digest)

    def _finish_fingerprint(self, dec: List[torch.Tensor], b: int) -> StepResult:
        """``_finish`` on a checking step with ``replica_check="fingerprint"``: the fingerprints of the
        decoded gradients (with the mean loss) and of the updated parameters and buffers are computed on
        their device (one pass of integer arithmetic each, no copy to the host), and the replicas compare
        the parameter fingerprint. The update and its bits are those of the sha256 check."""
        from .fingerprint import state_fingerprint, tensors_fingerprint

        grads_fp = tensors_fingerprint(list(dec))
        loss = float(dec[-1].item())
        self.optimizer.step()
        done = self.step_count
        self.step_count += 1
        self.batch_size = b
        if self.debug_after_update is not None:
            self.debug_after_update(self)
        params_fp = self.check_replicas(state_fingerprint(self.model), what="fingerprint")
        return StepResult(loss, done, None, None, params_fp, grads_fp)

    # the overlapped sum (overlap=True) -----------------------------------------------------------

    OVERLAP_BUCKET = 1 << 22   # int64 entries per bucket of the overlapped sum when bucket_entries is None
    # with one unit per rank (the exchange) smaller buckets start earlier in the backward: 4 A10G, 33.7M
    # GPT, 108.5 against 110.7 ms per step; with two units per rank at W = 2 they were slower (148.6
    # against 145.0 ms), so there OVERLAP_BUCKET stays
    OVERLAP_BUCKET_ONE_UNIT = 1 << 21
    EXCHANGE_MAX_BYTES = 8     # the overlapped sum exchanges unit gradients while units per rank x dtype bytes <= this

    def _overlap_plan(self, grid: fp.PaddedGrid) -> dict:
        """Buckets of whole tensors in reverse parameter order (the order a backward produces them), each
        a contiguous run of scale blocks, of about ``bucket_entries`` entries."""
        if self._ov is not None and self._ov["grid"] is grid:
            return self._ov
        cap = self.bucket_entries or (self.OVERLAP_BUCKET_ONE_UNIT if len(self.owned) == 1 else self.OVERLAP_BUCKET)
        counts = grid.plan.counts
        buckets, cur, size = [], [], 0
        for i in reversed(range(len(self.params))):
            cur.append(i)
            size += counts[i] * grid.block
            if size >= cap:
                buckets.append(cur)
                cur, size = [], 0
        if cur:
            buckets.append(cur)
        spans = []
        for bk in buckets:
            lo, hi = min(bk), max(bk)
            spans.append((grid.starts[lo] // grid.block, grid.starts[hi] // grid.block + counts[hi]))
        of = {}
        for j, bk in enumerate(buckets):
            for i in bk:
                of[i] = j
        dtypes = {p.dtype for p in self.params}
        # a single float32, bfloat16 or float16 dtype rounds on the shard's owner and travels as float32
        # (exact for all three); float64 or mixed dtypes travel as the float64 decode
        wire = torch.float32 if len(dtypes) == 1 and dtypes <= {torch.float32, torch.bfloat16, torch.float16} \
            else torch.float64
        self._ov = {"grid": grid, "buckets": buckets, "spans": spans, "of": of, "wire": wire,
                    "dtype": next(iter(dtypes)) if len(dtypes) == 1 else None}
        return self._ov

    def _reduce_overlapped(self, global_batch: Any, per: int) -> List[torch.Tensor]:
        """The same decoded mean gradients as the flat path, with the sum started during the backward of
        this rank's last unit: as soon as a bucket's gradients exist, its block exponents (the MAX over
        the earlier units here and over the ranks) and then its encoded int64 sum go out, the sum as a
        reduce scatter; each rank decodes its shard of blocks and the decoded values are all gathered (on
        a GPU the decode and the gather of a bucket run on a side stream during the backward too).
        A decoded entry is a function of its integer sum and its block's shift alone, which every rank
        holds the same, so the bits equal the flat path's (tests/test_exact_dp.py).

        The collectives run on the GPU while the backward does, so the unit gradients must come from
        kernels whose bits do not depend on the SM schedule: run with
        ``torch.use_deterministic_algorithms(True)``. With torch's default dispatch a 34M parameter GPT
        on A10G gave other gradient bits whenever NCCL shared the SMs with its backward
        (tests/test_exact_dp_gpu.py::test_overlapped_sum_with_large_buckets_equals_the_flat_sum)."""
        import torch.distributed as dist

        grid = self._grid()
        ov = self._overlap_plan(grid)
        W, B, units = self.world, grid.block, self.units
        gmax, gsum = self._ov_groups if W > 1 else (None, None)
        owned = list(self.owned)
        kept, prev, kept_es = [], None, []
        slab = self._slab(grid, len(owned) - 1) if len(owned) > 1 else None
        # the earlier units side by side, on a side stream and this one in turn (``_unit_streams``); the last unit runs on
        # this stream, which waits for the side stream at its first bucket (``join``)
        streams = self._unit_streams(len(owned) - 1, least=1)
        cur = torch.cuda.current_stream(grid.device) if streams else None
        if streams:
            streams[0].wait_stream(cur)
        for k, u in enumerate(owned[:-1]):
            with torch.cuda.stream(streams[k]) if streams else contextlib.nullcontext():
                g = self._unit_grads(_slice(global_batch, u * per, (u + 1) * per), u, slab[k])
                kept_es.append(grid.exponents(g))
            kept.append(g)
        joined = {"done": streams is None}

        def join():
            """This stream waits for the earlier units; then their exponents' MAX (``prev``)."""
            nonlocal prev
            if not joined["done"]:
                cur.wait_stream(streams[0])
                for t in kept_es + kept:
                    t.record_stream(cur)
                joined["done"] = True
            if prev is None and kept_es:
                for e in kept_es:
                    prev = e if prev is None else torch.maximum(prev, e)

        if streams is None:
            join()
        # the loss has a float64 block of its own below, so the parameters' dtypes pick the buffer
        buf = grid.new(grid.buffer_dtype([p.dtype for p in self.params]))
        in_slab = bool(kept) and all(g.data_ptr() == slab[k].data_ptr() and g.dtype == buf.dtype
                                     for k, g in enumerate(kept))
        left = [len(bk) for bk in ov["buckets"]]
        state = {"next": 0}
        launched = []
        wire, dt = ov["wire"], ov["dtype"]
        gathered = {}
        # on a GPU each bucket's decode and all gather follow its reduce scatter on a side stream, so they
        # run during the rest of the backward; on the CPU they wait until after it
        side = torch.cuda.Stream(grid.device) if grid.device.type == "cuda" and W > 1 else None

        def mine_of(s, j):
            """This rank's shard of bucket ``j``'s block shifts (zeros past the bucket's last block)."""
            blo, bhi = ov["spans"][j]
            nb = bhi - blo
            nbs = -(-nb // W)
            sp = torch.cat([s, s.new_zeros(nbs * W - nb)]) if nbs * W != nb else s
            return sp[self.rank * nbs:(self.rank + 1) * nbs] if W > 1 else sp

        def finish(j, mine, shard, work):
            if work is not None:
                work.wait()                     # the current stream waits for the reduce scatter
            shard = shard.to(torch.int64)       # the decode reads int64 (a no op on the int64 grid)
            blo, bhi = ov["spans"][j]
            nbs = -(-(bhi - blo) // W)
            if wire == torch.float32 and dt == torch.float32:
                x = grid.decode_of(shard, mine, units, torch.float32)   # one rounding, as below
            else:
                x = grid.decode_of(shard, mine, units)
                x = x.to(dt).to(wire) if wire == torch.float32 else x
            if W > 1:
                out = x.new_empty(nbs * W * B)
                gw = dist.all_gather_into_tensor(out, x, group=gsum, async_op=True)
            else:
                out, gw = x, None
            gathered[j] = (out, gw, x)          # x referenced until the wait, as q

        # one unit per rank and one float32, bfloat16 or float16 dtype: the ranks exchange the unit
        # gradients themselves (an all to all of each rank's shard of blocks, in the parameters' dtype),
        # and every rank encodes and sums the W values of its shard in int64. The integers are the
        # flat path's (the same values, the same shifts, an exact sum in any order), and a rank sends
        # (W - 1) / W of the dtype's bytes per entry where the int64 reduce scatter sends 8 (W - 1) / W
        # with k units per rank at W = 2 the ranks exchange the k unit gradients the same way, the earlier
        # units' all to alls started right after their backward so they run during the later units'
        # passes, while k bytes of the dtype per entry stay within the int64 sum's 8 (EXCHANGE_MAX_BYTES).
        # At W = 2 an all to all is one pairwise exchange; at W = 4 on 4 A10G without P2P NCCL's all to
        # all of the same bytes was slower than its reduce scatter ring (2 units per rank: 158 against
        # 151 ms per step), so there the int64 sum stays
        k = len(kept) + 1
        # the int32 grid reduce scatters int32 sums instead (4 bytes per entry whatever the units per rank)
        exchange = W > 1 and self.grid == "int64" and wire == torch.float32 and dt is not None \
            and (k == 1 or W == 2) and k * torch.empty((), dtype=dt).element_size() <= self.EXCHANGE_MAX_BYTES
        early = {}                                # bucket -> the received shards of the earlier units
        owned_exps = {}                           # bucket -> this rank's shard of its block exponents

        def send_of(src, j):
            blo, bhi = ov["spans"][j]
            nb = bhi - blo
            nbs = -(-nb // W)
            send = src[blo * B:bhi * B].to(dt)    # exact: the buffer holds the widened values of dtype dt
            if nbs * W != nb:
                send = torch.cat([send, send.new_zeros((nbs * W - nb) * B)])
            return send

        if exchange:
            for k, g in enumerate(kept):
                # on the unit's own stream: the all to all waits for that unit alone
                with torch.cuda.stream(streams[k]) if streams else contextlib.nullcontext():
                    for j in range(len(ov["buckets"])):
                        send = send_of(g, j)
                        recv = torch.empty_like(send)
                        work = dist.all_to_all_single(recv, send, group=gsum, async_op=True)
                        early.setdefault(j, []).append((recv, work, send))

        def launch_exchange(j):
            blo, bhi = ov["spans"][j]
            lo, hi = blo * B, bhi * B
            send = send_of(buf, j)
            recv = torch.empty_like(send)
            work = dist.all_to_all_single(recv, send, group=gsum, async_op=True)
            # no exponent collective here: the shard's owner takes its blocks' exponents from the rows it
            # receives (the max over every unit of a block is the MAX reduce's value), so the backward's
            # stream never waits on the link during the backward
            launched.append((j, None, None, recv, work, send))
            if side is not None:
                side.wait_stream(torch.cuda.current_stream(grid.device))
                with torch.cuda.stream(side):
                    finish_exchange(j, None, recv, work)

        def finish_exchange(j, _s, recv, work):
            work.wait()
            blo, bhi = ov["spans"][j]
            nb = bhi - blo
            nbs = -(-nb // W)
            n = nbs * B
            runs = [recv]
            for r, w, _send in early.get(j, ()):
                w.wait()
                runs.append(r)
            got = runs[0] if len(runs) == 1 else torch.cat(runs)
            wide = got if got.dtype in (torch.float32, torch.float64) else got.to(torch.float32)   # exact
            k = len(runs) * W
            rows = wide[:k * n]
            e = grid.exponents_of(rows).view(k, nbs).amax(0)    # frexp is monotone in |x|: the max of maxima
            owned_exps[j] = e
            mine = fp.shifts(e, units, self._bits)
            shard = grid.encode_rows_of(rows.view(k, n), mine)    # every unit of the shard in one pass
            finish(j, mine, shard, None)

        def launch(j):
            if exchange:
                return launch_exchange(j)
            join()
            blo, bhi = ov["spans"][j]
            lo, hi = blo * B, bhi * B
            e = grid.exponents_of(buf[lo:hi])
            if prev is not None:
                e = torch.maximum(e, prev[blo:bhi])
            if W > 1:
                dist.all_reduce(e, op=dist.ReduceOp.MAX, group=gmax)
            s = fp.shifts(e, units, self._bits)
            if in_slab:
                q = grid.encode_rows_of(slab[:len(kept), lo:hi], s, first=buf[lo:hi])   # one pass
            else:
                q = grid.encode_of(buf[lo:hi], s)
                for g in kept:
                    grid.encode_of(g[lo:hi], s, q)
            nb = bhi - blo
            nbs = -(-nb // W)
            if nbs * W != nb:
                q = torch.cat([q, q.new_zeros((nbs * W - nb) * B)])
            q = q.to(self._wire)                # exact: the int32 grid's partial sums fit int32
            if W > 1:
                shard = q.new_empty(nbs * B)
                work = dist.reduce_scatter_tensor(shard, q, group=gsum, async_op=True)
            else:
                shard, work = q, None
            # q stays referenced until the wait (the collective reads it on the library's stream)
            launched.append((j, e, s, shard, work, q))
            if side is not None:
                side.wait_stream(torch.cuda.current_stream(grid.device))   # s and the shard's allocation
                with torch.cuda.stream(side):
                    finish(j, mine_of(s, j), shard, work)

        def ready(i):
            left[ov["of"][i]] -= 1
            while state["next"] < len(left) and left[state["next"]] == 0:
                launch(state["next"])
                state["next"] += 1

        def hook(p, i):
            g = p.grad
            if g is not None and g.numel():
                if g.is_sparse:
                    raise FixedPointError("TS1944", "a sparse gradient: the integer all reduce sums dense gradients")
                st = grid.starts[i]
                buf[st:st + g.numel()].copy_(g.detach().reshape(-1))
            ready(i)

        u = owned[-1]
        for p in self.params:
            p.grad = None
        handles = [p.register_post_accumulate_grad_hook(lambda p, i=i: hook(p, i)) for i, p in enumerate(self.params)]
        try:
            torch.manual_seed(derive_seed(self.seed, self.step_count, u))
            loss = self.loss_fn(self.model, _slice(global_batch, u * per, (u + 1) * per))
            if not isinstance(loss, torch.Tensor) or loss.numel() != 1:
                raise FixedPointError("TS1944", "loss_fn must return a tensor of one element")
            loss.reshape(()).backward()
        finally:
            for h in handles:
                h.remove()
        fired = set()
        for j in range(len(left)):            # buckets whose parameters got no gradient this unit
            if j >= state["next"]:
                fired.add(j)
        for j in sorted(fired):
            launch(j)
        for p in self.params:
            p.grad = None
        # the loss entry: its own block, through the flat path
        join()
        st = grid.starts[-1]
        lbuf = torch.zeros(B, dtype=torch.float64, device=grid.device)
        lbuf[:1].copy_(loss.detach().to(grid.device).reshape(1))
        lb = st // B
        le = grid.exponents_of(lbuf)
        for g in kept:
            le = torch.maximum(le, grid.exponents_of(g[st:st + B]))
        le = exact_all_reduce(le, self.transport, op="max", mode="native")
        ls = fp.shifts(le, units, self._bits)
        lq = grid.encode_of(lbuf, ls)
        for g in kept:
            grid.encode_of(g[st:st + B], ls, lq)
        lq = exact_all_reduce(lq, self.transport, op="sum", mode="native")
        # decode the shards not decoded yet (CPU), then wait for every gather on this stream
        exps = torch.empty(grid.nblocks, dtype=torch.int64, device=grid.device)
        exps[lb:lb + 1] = le
        for j, e, s, shard, work, _q in launched:
            blo, bhi = ov["spans"][j]
            if e is not None:
                exps[blo:bhi] = e
            if j not in gathered:
                if exchange:
                    finish_exchange(j, s, shard, work)
                else:
                    finish(j, mine_of(s, j), shard, work)
        if side is not None:
            torch.cuda.current_stream(grid.device).wait_stream(side)
            for out, _, x in gathered.values():
                out.record_stream(torch.cuda.current_stream(grid.device))
                x.record_stream(torch.cuda.current_stream(grid.device))
            for e in owned_exps.values():
                e.record_stream(torch.cuda.current_stream(grid.device))
        if exchange:
            # every rank's shards of exponents into one vector, ZERO elsewhere, then one MAX: every rank
            # holds every block's exponent and refuses a non finite step together
            mask = torch.full_like(exps, fp.ZERO)
            mask[lb:lb + 1] = le
            for j, e in owned_exps.items():
                blo, bhi = ov["spans"][j]
                nbs = e.numel()
                a = blo + self.rank * nbs
                b_ = min(a + nbs, bhi)
                if b_ > a:
                    mask[a:b_] = e[:b_ - a]
            dist.all_reduce(mask, op=dist.ReduceOp.MAX, group=gmax)
            exps = mask
        try:
            fp.check_finite(exps, self._sum_plan, what="gradient or loss")
        except FixedPointError as exc:
            for _, gw, _x in gathered.values():
                if gw is not None:
                    gw.wait()
            raise FixedPointError("TS1940", f"step {self.step_count}: {str(exc).split('] ', 1)[1]}") from None
        dec: List[Any] = [None] * len(self.params)
        for j in sorted(gathered):
            out, gw, _x = gathered[j]
            if gw is not None:
                gw.wait()
            lo = ov["spans"][j][0] * B
            for i in ov["buckets"][j]:
                p = self.params[i]
                o = grid.starts[i] - lo
                dec[i] = out[o:o + p.numel()].to(p.dtype).reshape(p.shape)
        lossv = grid.decode_of(lq, ls, units)[:1].reshape(1)
        return dec + [lossv]

    def check_replicas(self, digest: Optional[str] = None, what: str = "sha256") -> str:
        """Every rank compares its digest of the parameters and buffers (sha256 by default, or the
        fingerprint of fingerprint.py) with rank 0's (a collective); TS1947 on every rank names the lowest
        rank that differs."""
        digest = digest or state_sha256(self.model)
        mine = torch.frombuffer(bytearray(bytes.fromhex(digest)), dtype=torch.uint8)
        got = self.transport.all_gather_bytes(mine)
        ref = bytes(got[0].tolist())
        for r, g in enumerate(got):
            if bytes(g.tolist()) != ref:
                raise FixedPointError("TS1947", f"after step {self.step_count - 1} rank {r}'s parameters and buffers "
                                                f"({what} {bytes(g.tolist()).hex()[:16]}) differ from rank 0's "
                                                f"({ref.hex()[:16]}); the run stops instead of training diverged "
                                                "replicas")
        return digest

    # checkpoints ------------------------------------------------------------------------------------

    def state_dict(self) -> dict:
        """Everything a resume at any world size needs (docs/DISTRIBUTED.md, G5)."""
        return {
            "format": FORMAT,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "step": self.step_count,
            "units": self.units,
            "batch_size": self.batch_size,
            "block": self.block,
            "plan_sizes": list(self.plan.sizes),
            "grid": self.grid,
            "seed": self.seed,
            "fingerprint": self.fingerprint(),
            "optimizer_layout": self.optimizer_layout(),
            "num_threads": torch.get_num_threads(),
            "params_sha256": state_sha256(self.model),
        }

    def load_state_dict(self, sd: dict) -> None:
        """Restore a checkpoint taken at any world size; every rank calls it (it ends with a replica
        check). TS1946 lists every field that does not match this trainer."""
        if not isinstance(sd, dict) or sd.get("format") != FORMAT:
            what = sd.get("format") if isinstance(sd, dict) else type(sd).__name__
            raise FixedPointError("TS1946", f"not an exact data parallel checkpoint (format {what!r})")
        bad = []
        if sd.get("grid", "int64") != self.grid:       # checkpoints before the int32 grid were int64
            raise FixedPointError("TS1946", f"the checkpoint does not match this run: grid: checkpoint "
                                            f"{sd.get('grid', 'int64')!r}, this run {self.grid!r}")
        for key, mine in (("units", self.units), ("block", self.block), ("plan_sizes", list(self.plan.sizes)),
                          ("seed", self.seed), ("fingerprint", self.fingerprint()),
                          ("optimizer_layout", self.optimizer_layout()), ("num_threads", torch.get_num_threads())):
            theirs = sd.get(key)
            if isinstance(theirs, tuple):
                theirs = list(theirs)
            if theirs != mine:
                bad.append(f"{key}: checkpoint {theirs!r}, this run {mine!r}")
        if bad:
            raise FixedPointError("TS1946", "the checkpoint does not match this run: " + "; ".join(bad))
        self.model.load_state_dict(sd["model"])
        self.optimizer.load_state_dict(sd["optimizer"])
        got = state_sha256(self.model)
        if got != sd["params_sha256"]:
            raise FixedPointError("TS1946", f"the loaded parameters hash to {got[:16]}, the checkpoint recorded "
                                            f"{sd['params_sha256'][:16]}")
        self.step_count = int(sd["step"])
        self.batch_size = sd["batch_size"]
        self._resumed_batch = self.batch_size is not None
        self.check_replicas(got)

    def _barrier(self, ok: bool) -> bool:
        flags = self.transport.all_gather_bytes(torch.tensor([1 if ok else 0], dtype=torch.uint8))
        return all(int(f[0]) == 1 for f in flags)

    def save(self, path: str) -> None:
        """Rank 0 writes the checkpoint (atomically, through a temporary file); every rank returns after
        the write, or raises TS1946 together if it failed."""
        err = None
        if self.rank == 0:
            try:
                tmp = f"{path}.tmp{os.getpid()}"
                torch.save(self.state_dict(), tmp)
                os.replace(tmp, path)
            except Exception as exc:  # noqa: BLE001, reported on every rank below
                err = exc
        if not self._barrier(err is None):
            raise FixedPointError("TS1946", f"rank 0 could not write the checkpoint {path}"
                                            + (f": {err}" if err is not None else ""))

    @classmethod
    def load(cls, path: str, model: torch.nn.Module, optimizer: torch.optim.Optimizer,
             loss_fn: Callable[[torch.nn.Module, Any], torch.Tensor], *, transport: Optional[Transport] = None,
             units: Optional[int] = None, block: Optional[int] = None, mode: str = "bytes",
             bucket_entries: Optional[int] = None, check_every: int = 1,
             overlap: bool = False, nccl_max_ctas: Optional[int] = None,
             replica_check: str = "sha256", grid: Optional[str] = None) -> "ExactDataParallel":
        """A trainer resumed from ``path`` at this transport's world size. ``units`` and ``block`` default
        to the checkpoint's; passing different ones raises TS1946, and so does ``grid`` (default the
        checkpoint's). The seed is the checkpoint's."""
        sd = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(sd, dict) or sd.get("format") != FORMAT:
            raise FixedPointError("TS1946", f"{path} is not an exact data parallel checkpoint")
        u = sd["units"] if units is None else units
        b = sd["block"] if block is None else block
        if u != sd["units"] or b != sd["block"]:
            raise FixedPointError("TS1946", f"the checkpoint has units={sd['units']} and block={sd['block']}, this "
                                            f"run asks for units={u} and block={b}")
        tr = transport if transport is not None else LoopbackTransport()
        if u % tr.world:
            raise FixedPointError("TS1945", f"the checkpoint's {u} units do not split evenly over {tr.world} ranks")
        dp = cls(model, optimizer, loss_fn, units=u, transport=tr, block=b, mode=mode,
                 bucket_entries=bucket_entries, seed=sd["seed"], check_every=check_every, overlap=overlap,
                 nccl_max_ctas=nccl_max_ctas, replica_check=replica_check,
                 grid=sd.get("grid", "int64") if grid is None else grid)
        dp.load_state_dict(sd)
        return dp


# arrival perturbation -------------------------------------------------------------------------------

class JitterTransport(Transport):
    """Wraps a transport and sleeps a seeded random 0 to ``max_ms`` milliseconds before every collective,
    drawn per rank, so the ranks reach each collective in a perturbed order."""

    def __init__(self, inner: Transport, seed: int, max_ms: float = 20.0) -> None:
        self.inner = inner
        self.rank, self.world = inner.rank, inner.world
        self.name = f"jitter({inner.name})"
        self.max_ms = float(max_ms)
        self._rng = random.Random(f"truestar.jitter:{int(seed)}:{inner.rank}")

    def _sleep(self) -> None:
        time.sleep(self._rng.uniform(0.0, self.max_ms) / 1000.0)

    def all_gather_bytes(self, buf):
        """Every rank's buffer, in rank order."""
        self._sleep()
        return self.inner.all_gather_bytes(buf)

    def all_to_all_bytes(self, chunks):
        """chunks[j] to rank j; what every rank sent here, in rank order."""
        self._sleep()
        return self.inner.all_to_all_bytes(chunks)

    def broadcast_bytes(self, buf, src):
        """The buffer of rank src on every rank."""
        self._sleep()
        return self.inner.broadcast_bytes(buf, src)

    def send_bytes(self, buf, dst):
        """Send the buffer to rank dst."""
        self._sleep()
        return self.inner.send_bytes(buf, dst)

    def recv_bytes(self, nbytes, src):
        """Receive nbytes from rank src."""
        self._sleep()
        return self.inner.recv_bytes(nbytes, src)

    def all_reduce_int64(self, t, op):
        """int64 SUM or MAX over the ranks."""
        self._sleep()
        return self.inner.all_reduce_int64(t, op)


# local gloo worlds ----------------------------------------------------------------------------------

class RankError(Exception):
    """What ``run_world`` returns for a rank that raised, was stopped, or wrote no result. ``code`` is the
    TS code of a FixedPointError (else None); ``kind`` is "error", "aborted" or "timeout"."""

    def __init__(self, rank: int, kind: str, message: str, code: Optional[str] = None, exc_type: str = "",
                 trace: str = "") -> None:
        super().__init__(f"rank {rank}: {message}")
        self.rank, self.kind, self.message, self.code, self.exc_type, self.trace = (rank, kind, message, code,
                                                                                     exc_type, trace)

    def __reduce__(self):
        return (RankError, (self.rank, self.kind, self.message, self.code, self.exc_type, self.trace))


def _write(path: str, obj: Any) -> None:
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(obj, f)
    os.replace(tmp, path)


def _world_child(rank: int, world: int, directory: str, timeout: float, fn: Callable, args: tuple) -> None:
    """Entry point of one spawned rank of ``run_world``."""
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    out = os.path.join(directory, f"rank{rank}.pkl")
    ok = False
    try:
        import torch.distributed as dist

        from .comm import file_init_method
        from .transport import TorchDistTransport

        dist.init_process_group("gloo", init_method=file_init_method(os.path.join(directory, "store")), rank=rank,
                                world_size=world, timeout=datetime.timedelta(seconds=timeout))
        result = fn(TorchDistTransport(), *args)
        try:
            _write(out, ("ok", result))
        except Exception as exc:  # noqa: BLE001, an unpicklable result
            _write(out, ("err", RankError(rank, "error", f"the result does not pickle: {exc}", None,
                                          type(exc).__name__)))
        ok = True
        dist.barrier()          # no rank leaves while a peer may still read from it
        dist.destroy_process_group()
    except BaseException as exc:  # noqa: BLE001, returned to the parent
        if not os.path.exists(out):
            _write(out, ("err", RankError(rank, "error", str(exc), getattr(exc, "code", None), type(exc).__name__,
                                          traceback.format_exc())))
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0 if ok else 3)


def run_world(fn: Callable, world: int, *args: Any, timeout: float = 120.0, grace: float = 5.0) -> List[Any]:
    """Run ``fn(transport, *args)`` on ``world`` spawned gloo ranks (a file store, one intra op thread
    each) and return every rank's result in rank order, a ``RankError`` for a rank that failed. ``fn``
    and ``args`` must pickle (``fn`` a module level function). Once a rank fails, or once every rank has
    written a result, the others get ``grace`` seconds before they are killed; the whole world is
    killed at ``timeout`` seconds, so the call returns in bounded time."""
    import torch.multiprocessing as mp

    if world < 1:
        raise FixedPointError("TS1944", f"world={world}: a positive int")
    ctx = mp.get_context("spawn")
    with tempfile.TemporaryDirectory(prefix="truestar_world_") as d:
        procs = [ctx.Process(target=_world_child, args=(r, world, d, timeout, fn, tuple(args)), daemon=True)
                 for r in range(world)]
        t0 = time.time()
        timed_out = False
        try:
            for p in procs:
                p.start()
            settled_at = None
            while any(p.is_alive() for p in procs):
                now = time.time()
                if now - t0 > timeout:
                    timed_out = True
                    break
                if settled_at is None:
                    failed = any(p.exitcode not in (None, 0) for p in procs)
                    written = all(os.path.exists(os.path.join(d, f"rank{r}.pkl")) for r in range(world))
                    if failed or written:
                        settled_at = now
                elif now - settled_at > grace:
                    break
                time.sleep(0.02)
        finally:
            for p in procs:
                if p.is_alive():
                    p.kill()
            for p in procs:
                p.join(timeout=10)
        results: List[Any] = []
        for r in range(world):
            f = os.path.join(d, f"rank{r}.pkl")
            if os.path.exists(f):
                with open(f, "rb") as fh:
                    status, val = pickle.load(fh)
                results.append(val)
            elif timed_out:
                results.append(RankError(r, "timeout", f"no result within {timeout} s; the world was killed"))
            else:
                results.append(RankError(r, "aborted", f"exited with code {procs[r].exitcode} and wrote no result "
                                                      "(another rank failed, so its collective never completed)"))
        return results
