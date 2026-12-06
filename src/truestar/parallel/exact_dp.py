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

import datetime
import hashlib
import os
import pickle
import random
import sys
import tempfile
import time
import traceback
from dataclasses import dataclass
from typing import Any, Callable, List, Optional

import torch

from . import fixedpoint as fp
from .fixedpoint import FixedPointError
from .transport import LoopbackTransport, Transport, exact_all_reduce

FORMAT = "truestar.exact_dp/1"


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
        host = (torch.cat(flat) if len(flat) > 1 else flat[0]).to("cpu")
        mv, off = memoryview(host.numpy()), 0
        for i, f in zip(idx, flat):
            out[i] = mv[off:off + f.numel()]
            off += f.numel()
    return out


def state_sha256(model: torch.nn.Module) -> str:
    """sha256 over the names, dtypes, shapes and bytes of every parameter and buffer of ``model``."""
    h = hashlib.sha256()
    items = list(model.state_dict().items())
    for (name, t), b in zip(items, _bytes_of([t for _, t in items])):
        h.update(f"{name}|{t.dtype}|{tuple(t.shape)}|".encode())
        h.update(b)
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


class ExactDataParallel:
    """Data parallel training whose parameter bits do not depend on the world size (module docstring).

    ``loss_fn(model, unit_batch)`` returns a scalar tensor, usually the mean loss over the unit's rows;
    the step's gradient is then the mean over units of the unit gradients, which is the mean over the
    global batch. Every rank builds the same model and optimizer and passes the whole global batch to
    ``step``; the trainer slices the units this rank owns."""

    def __init__(self, model: torch.nn.Module, optimizer: torch.optim.Optimizer,
                 loss_fn: Callable[[torch.nn.Module, Any], torch.Tensor], *, units: int,
                 transport: Optional[Transport] = None, block: int = fp.DEFAULT_BLOCK, mode: str = "bytes",
                 bucket_entries: Optional[int] = None, seed: int = 0, check_every: int = 1) -> None:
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
        if mode not in ("bytes", "native"):
            raise FixedPointError("TS1944", f"mode {mode!r}: bytes or native")
        if bucket_entries is not None and (not isinstance(bucket_entries, int) or bucket_entries < 1):
            raise FixedPointError("TS1944", f"bucket_entries={bucket_entries!r}: None or a positive int")
        if not isinstance(check_every, int) or check_every < 0:
            raise FixedPointError("TS1944", f"check_every={check_every!r}: an int, 0 for never")
        self.units = units
        self.mode = mode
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

    def _unit_grads(self, unit_batch: Any, unit: int) -> torch.Tensor:
        """The unit's gradients and its loss, packed into one float64 buffer of the padded grid layout
        (``fp.PaddedGrid``) where the grid arithmetic runs: the parameters' device, or the CPU for a
        device without float64. A parameter with no gradient contributes zeros."""
        for p in self.params:
            p.grad = None
        torch.manual_seed(derive_seed(self.seed, self.step_count, unit))
        loss = self.loss_fn(self.model, unit_batch)
        if not isinstance(loss, torch.Tensor) or loss.numel() != 1:
            raise FixedPointError("TS1944", "loss_fn must return a tensor of one element")
        loss.reshape(()).backward()
        grid = self._grid()
        buf = grid.new()
        for p, st in zip(self.params, grid.starts):
            g = p.grad
            if g is None:
                continue
            if g.is_sparse:
                raise FixedPointError("TS1944", "a sparse gradient: the integer all reduce sums dense gradients")
            if g.dtype not in (torch.float32, torch.float16, torch.bfloat16, torch.float64):
                raise FixedPointError("TS1944", f"dtype {g.dtype}: the integer all reduce sums float64, float32, "
                                                "float16 or bfloat16 values")
            if g.numel():
                buf[st:st + g.numel()].copy_(g.detach().reshape(-1))     # widening to float64 is exact
        st = grid.starts[-1]
        buf[st:st + 1].copy_(loss.detach().to(grid.device).reshape(1))  # the copy before the widening (MPS)
        return buf

    def step(self, global_batch: Any) -> StepResult:
        """One optimizer step on ``global_batch`` (a tensor, or a tuple, list or dict of tensors with the
        batch on dim 0; every rank passes the same global batch). A refusal (TS1940, TS1945) leaves the
        parameters, the optimizer state and the step counter as they were, on every rank together."""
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

        with torch.random.fork_rng(devices=[]):
            kept, exps = [], None
            grid = self._grid()
            for u in self.owned:
                g = self._unit_grads(_slice(global_batch, u * per, (u + 1) * per), u)
                e = grid.exponents(g)
                exps = e if exps is None else torch.maximum(exps, e)
                kept.append(g)
        for p in self.params:
            p.grad = None
        exps = exact_all_reduce(exps, self.transport, op="max", mode=self.mode)
        try:
            fp.check_finite(exps, sp, what="gradient or loss")
        except FixedPointError as exc:
            raise FixedPointError("TS1940", f"step {self.step_count}: {str(exc).split('] ', 1)[1]}") from None
        s = fp.shifts(exps, self.units)
        total = None
        for g in kept:
            q = grid.encode(g, s)
            total = q if total is None else total.add_(q)
        del kept
        total = exact_all_reduce(total, self.transport, op="sum", mode=self.mode, buckets=self._buckets(grid.numel))
        dtypes = [p.dtype for p in self.params] + [torch.float64]
        shapes = [p.shape for p in self.params] + [torch.Size([1])]
        dec = grid.decode(total, s, divisor=self.units, dtypes=dtypes, shapes=shapes)
        for p, g in zip(self.params, dec[:-1]):
            p.grad = g.to(p.device)
        # the digests cost a copy of the parameters and the gradients to the host and a CPU sha256 of
        # each; they are taken on the steps that check the replicas (every step at the default 1)
        checks = bool(self.check_every) and (self.step_count + 1) % self.check_every == 0
        grads_digest = None
        if checks:
            gh = hashlib.sha256()
            for chunk in _bytes_of(dec):
                gh.update(chunk)
            grads_digest = gh.hexdigest()
        loss = float(dec[-1].item())
        self.optimizer.step()
        done = self.step_count
        self.step_count += 1
        self.batch_size = b
        if self.debug_after_update is not None:
            self.debug_after_update(self)
        digest = None
        if checks:
            digest = self.check_replicas(state_sha256(self.model))
        return StepResult(loss, done, digest, grads_digest)

    def check_replicas(self, digest: Optional[str] = None) -> str:
        """Every rank compares its sha256 of the parameters and buffers with rank 0's (a collective); TS1947
        on every rank names the lowest rank that differs."""
        digest = digest or state_sha256(self.model)
        mine = torch.frombuffer(bytearray(bytes.fromhex(digest)), dtype=torch.uint8)
        got = self.transport.all_gather_bytes(mine)
        ref = bytes(got[0].tolist())
        for r, g in enumerate(got):
            if bytes(g.tolist()) != ref:
                raise FixedPointError("TS1947", f"after step {self.step_count - 1} rank {r}'s parameters and buffers "
                                                f"(sha256 {bytes(g.tolist()).hex()[:16]}) differ from rank 0's "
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
             bucket_entries: Optional[int] = None, check_every: int = 1) -> "ExactDataParallel":
        """A trainer resumed from ``path`` at this transport's world size. ``units`` and ``block`` default
        to the checkpoint's; passing different ones raises TS1946. The seed is the checkpoint's."""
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
                 bucket_entries=bucket_entries, seed=sd["seed"], check_every=check_every)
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
