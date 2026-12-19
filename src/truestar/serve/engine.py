"""Continuous batching engine of `truestar serve`: KV blocks, prefix cache, scheduler, keyed sampler.

The engine runs one step program (serve/model.py) in which every token is a row. Each step it takes
one row for every running decode and fills the rest of its token budget with prefill rows (whole
prompts, or chunks of them with chunked prefill), pads the row count up to a power of two with rows
that write to scratch slots (opt in: to the smallest of a few declared sizes, serve/buckets.py), and
calls the program once. A row's arithmetic does not depend on the
other rows, so a request gets the same bits whatever it is batched with, whether its prefix came from
the cache, and however its prompt was chunked. `check_invariance` (serve/check.py) verifies exactly
that, bit for bit.

Sampling is keyed: the uniform draw for a request's i-th generated token is
``uniform01(seed, i, 0)`` (the IR's ``multinomial`` scheme, docs/LLM.md), so it depends on the
request's seed and the token index only, never on the batch slot, the step count or the chip.
"""

from __future__ import annotations

import hashlib
import itertools
import logging
import math
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from ..ir.reference import uniform01
from ..kernel import verify as KV
from . import logprob_kernel as LK
from .model import ServeConfig, TinyLM, import_token_step
from ..codes import CodedError

log = logging.getLogger("truestar.serve")


class ServeError(CodedError, ValueError):
    """A request the engine refuses; ``code`` is a TS14xx code.

    Args:
        code: the TS code of the refusal (TS14xx).
        message: what the engine refuses and why.
    """

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


# ----------------------------------------------------------------------------- sampling


def logprobs_f64(logits: np.ndarray) -> np.ndarray:
    """log softmax in float64, the same bits for the same logits on any host and any device (see
    ``logprobs_device``). One row: ``logprobs_rows`` of a one row batch."""
    return logprobs_rows(np.asarray(logits)[None, :])[0]


def logprobs_device(logits: torch.Tensor) -> torch.Tensor:
    """float64 log softmax of every row of [R, V], on the device the logits are on, with bits that
    do not depend on the device, the host or the other rows (2026-11-28).

    The definition, every step one IEEE float64 operation or an exact one, in this order:

    * ``d = x - max(x)`` per row (the float32 logits widened exactly);
    * ``z = exp(d)`` by Truestar's round once algorithm (kernel/roundonce.py exp64: range reduction
      and a degree 13 polynomial from + - * and floor, no fused multiply add, no library exp), so a
      CUDA device, an AMD device and a CPU run the same operations and get the same bits;
    * ``t`` = the sum of z over the vocabulary padded with zeros to a power of two, added in a
      balanced tree: neighbours first (z0 + z1, z2 + z3, ...), then those sums in pairs, and so on.
      Each level is one elementwise add, so the order is the same on every device and for every
      row, alone or in a batch;
    * ``logprob = d - log(t)`` with the round once log (log64).

    Before, the host took numpy's exp and a sequential sum: 2.7 ms of a 3.8 ms step at batch 32,
    and numpy's exp is not a device's exp, so the work could not move to the GPU without changing
    bits between a CUDA server and a CPU one. Now both run this function."""
    from ..kernel import roundonce as RO
    x = logits.detach().to(torch.float64)
    if x.dim() != 2:
        raise ValueError("[TS1816] logprobs_device takes [rows, vocab] logits")
    r, v = x.shape
    ops = RO._TorchOps(torch, x.device.type == "cpu")
    d = x - x.max(dim=1, keepdim=True).values
    z = RO.evaluate(ops, "exp", d, patched=False)
    p = 1 << max(0, (v - 1).bit_length())
    if p != v:
        zp = torch.zeros(r, p, dtype=torch.float64, device=x.device)
        zp[:, :v] = z
        z = zp
    while z.shape[1] > 1:
        z = z[:, 0::2] + z[:, 1::2]
    return d - RO.evaluate(ops, "log", z, patched=False)


class _NumpyOps:
    """The primitives of kernel/roundonce.py over NumPy float64 arrays: each one IEEE operation or an
    exact one, as the torch evaluator's, so the round once algorithms give the same bits here."""

    def where(self, c, a, b):
        return np.where(c, a, b)

    def eq(self, a, b):
        return np.equal(a, b)

    def ne(self, a, b):
        return np.not_equal(a, b)

    def div(self, a, b):
        return np.divide(a, b)

    def sqrt(self, a):
        return np.sqrt(a)

    def floor(self, a):
        return np.floor(a)

    def abs(self, a):
        return np.abs(a)

    def signbit(self, a):
        return np.signbit(a)

    def pow2(self, k):
        return ((k.astype(np.int64) + 1023) << 52).view(np.float64)

    def frexp1(self, x):
        b = np.ascontiguousarray(x).view(np.int64)
        e = ((b >> 52) & 0x7FF) - 1023
        m = ((b & 0xFFFFFFFFFFFFF) | 0x3FF0000000000000).view(np.float64)
        return m, e.astype(np.float64)


def exp_host(x) -> np.ndarray:
    """exp of a float64 NumPy array by the round once algorithm (kernel/roundonce.py): IEEE
    operations in a fixed order, so the same bits on every host. np.exp is not: NumPy runs an AVX512F
    kernel on some CPUs and the C library elsewhere, and neither is correctly rounded. -inf gives 0."""
    from ..kernel import roundonce as RO
    x = np.ascontiguousarray(np.asarray(x, dtype=np.float64))
    with np.errstate(all="ignore"):
        return np.asarray(RO.evaluate(_NumpyOps(), "exp", x, patched=False), dtype=np.float64)


# Entries up to which the host form runs through NumPy; above, through torch on the CPU. The same
# bits either way. Measured 2026-11-28: one row of 8192 logits 0.16 ms in NumPy against 0.45 ms in
# torch, 8 rows 0.97 against 1.5 ms, but 16 rows 9.0 against 3.0 ms (NumPy's temporaries of that
# size are fresh pages every call, and torch runs the elementwise steps on several cores).
HOST_NUMPY_MAX = 100_000


def logprobs_rows(logits: np.ndarray) -> np.ndarray:
    """``logprobs_device`` of every row of a host array [R, V]: the same operations in the same
    order, so the same bits as on a GPU. A row's bits do not depend on the other rows. Small inputs
    run through NumPy (``logprobs_numpy``), large ones through torch on the CPU."""
    x = np.ascontiguousarray(np.asarray(logits, dtype=np.float64))
    if x.ndim != 2:
        raise ValueError("[TS1816] logprobs_rows takes [rows, vocab] logits")
    if x.size > HOST_NUMPY_MAX:
        return logprobs_device(torch.from_numpy(x)).numpy()
    return logprobs_numpy(x)


def logprobs_numpy(x: np.ndarray) -> np.ndarray:
    """The definition of ``logprobs_device`` through NumPy float64 arrays (tested bit equal to the
    torch form on a CPU and on CUDA)."""
    from ..kernel import roundonce as RO
    x = np.ascontiguousarray(np.asarray(x, dtype=np.float64))
    r, v = x.shape
    ops = _NumpyOps()
    with np.errstate(all="ignore"):
        d = x - x.max(axis=1, keepdims=True)
        z = RO.evaluate(ops, "exp", d, patched=False)
        p = 1 << max(0, (v - 1).bit_length())
        if p != v:
            zp = np.zeros((r, p), dtype=np.float64)
            zp[:, :v] = z
            z = zp
        while z.shape[1] > 1:
            z = z[:, 0::2] + z[:, 1::2]
        return d - RO.evaluate(ops, "log", np.ascontiguousarray(z), patched=False)


def sample(logits: np.ndarray, temperature: float, top_p: float, seed: int, index: int) -> int:
    """Greedy (temperature 0: the first index of the largest logit) or keyed inverse CDF sampling.

    Args:
        logits: the logits of one position, a 1-D NumPy array over the vocabulary.
        temperature: the sampling temperature; 0 or below picks the first index of the largest logit.
        top_p: the nucleus mass kept, in (0, 1]; 1.0 keeps every token.
        seed: the sampling seed.
        index: the position of the token in the output, which keys the draw together with ``seed``.

    Returns:
        The chosen token id as an int.

    Raises:
        TS1437: the logits are not finite, so they cannot be sampled (ServeError).
    Example:
        import numpy as np
        from truestar.serve import sample

        logits = np.array([0.1, 2.0, 2.0, -1.0])
        assert sample(logits, temperature=0.0, top_p=1.0, seed=0, index=0) == 1    # greedy: the first largest
        draws = [sample(logits, 1.0, 1.0, seed=7, index=i) for i in range(5)]
        assert draws == [sample(logits, 1.0, 1.0, seed=7, index=i) for i in range(5)]   # keyed: the same draws
        print(draws)
    """
    if temperature <= 0.0:
        return int(np.argmax(logits))
    x = logits.astype(np.float64)
    # shift before the divide: (x - max) <= 0, so a tiny temperature gives -inf or 0, never inf - inf
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        w = exp_host((x - x.max()) / temperature)   # round once: the token does not depend on the host
    if not np.isfinite(w).all() or not (w > 0).any():
        raise ServeError("TS1437", "the logits are not finite, so they cannot be sampled")
    if top_p < 1.0:
        order = np.argsort(-w, kind="stable")
        cum = np.cumsum(w[order])
        keep = cum - w[order] < top_p * cum[-1]        # tokens before the one that crosses p, and it
        mask = np.zeros_like(w, dtype=bool)
        mask[order[keep]] = True
        w = np.where(mask, w, 0.0)
    cum = np.cumsum(w)
    u = uniform01(seed, index, 0) * cum[-1]
    k = int(np.searchsorted(cum, u, side="right"))
    last = int(np.flatnonzero(w > 0)[-1])
    return min(k, last)


# ----------------------------------------------------------------------------- byte tokenizer


def encode(text: str) -> List[int]:
    """UTF-8 bytes are tokens 0..255 (no tokenizer download; ids above 255 are the model's own).

    Args:
        text: the string to turn into tokens.

    Returns:
        A list of ints, the UTF-8 bytes of ``text``.
    Example:
        from truestar.serve import encode, text_of

        tokens = encode("hé")
        assert tokens == [104, 195, 169]                    # UTF-8 bytes
        assert text_of(tokens).decode("utf-8") == "hé"
        print(tokens)
    """
    return list(text.encode("utf-8"))


def text_of(tokens: Sequence[int]) -> bytes:
    """The bytes of tokens below 256; other ids are written as <|id|>.

    Args:
        tokens: a sequence of token ids.

    Returns:
        The bytes of the tokens below 256, with every other id written as ``<|id|>``.
    Example:
        from truestar.serve import text_of

        assert text_of([104, 105]) == b"hi"
        assert text_of([104, 300]) == b"h<|300|>"            # ids above 255 are written by number
        print(text_of([104, 105, 300]))
    """
    out = bytearray()
    for t in tokens:
        out += bytes([t]) if t < 256 else f"<|{t}|>".encode()
    return bytes(out)


# ----------------------------------------------------------------------------- requests


@dataclass
class Request:
    """One generation request: ``prompt`` token ids, ``max_tokens``, sampling (``temperature``, ``top_p``,
    ``seed``), stop token ids or byte strings, and which logprobs to record.

    Args:
        prompt: the prompt as a list of token ids.
        max_tokens: the most tokens to generate (default 16).
        temperature: the sampling temperature; 0.0 (default) is greedy.
        top_p: the nucleus mass kept when sampling, in (0, 1] (default 1.0).
        seed: the sampling seed (default 0).
        stop_ids: token ids that end the sequence (default none).
        stop_bytes: byte strings that end the sequence, matched on the bytes of the generated tokens (default none).
        top_logprobs: how many of the most likely alternatives to record per generated token (default 0).
        rid: the request id; "" (default) lets the engine assign one.
        logprobs: True (default) records the chosen tokens' log probabilities; False lets greedy rows skip reading
            logits.
    """

    prompt: List[int]
    max_tokens: int = 16
    temperature: float = 0.0
    top_p: float = 1.0
    seed: int = 0
    stop_ids: Tuple[int, ...] = ()
    stop_bytes: Tuple[bytes, ...] = ()   # stop strings, on the byte text of the generated tokens
    top_logprobs: int = 0
    rid: str = ""
    logprobs: bool = True                # record the chosen tokens' logprobs (False: greedy rows read no logits)


@dataclass
class Seq:
    """The state of one request inside the engine.

    ``tokens`` holds the prompt then the generated tokens, ``computed`` the positions whose K and V are
    in the pool, ``cached`` the positions taken from the prefix cache, ``hashes`` the chained hash of
    every full block registered, and ``done`` is set when the request finishes (``finish`` holds why).
    """
    req: Request
    blocks: List[int] = field(default_factory=list)
    tokens: List[int] = field(default_factory=list)     # prompt then generated
    computed: int = 0                                   # positions whose K and V are in the pool
    cached: int = 0                                     # positions taken from the prefix cache
    out: List[int] = field(default_factory=list)
    logprobs: List[float] = field(default_factory=list)
    top: List[List[Tuple[int, float]]] = field(default_factory=list)
    finish: Optional[str] = None
    done: threading.Event = field(default_factory=threading.Event)
    listeners: List[Callable] = field(default_factory=list)
    hashes: List[bytes] = field(default_factory=list)   # chained hash of every full block registered
    error: Optional[str] = None                         # why the sequence failed (finish == "error")
    table: Optional[np.ndarray] = None                  # block table row [width], set at admission
    # the serving conditions a receipt reports (serve/receipt.py); recorded per step, never read by the step
    rows_lo: int = 0                                    # fewest live rows of a step this request ran in
    rows_hi: int = 0                                    # most live rows of a step this request ran in
    padded: set = field(default_factory=set)            # padded row counts (buckets) of its steps
    widths: set = field(default_factory=set)            # block table widths of its steps
    prefill_steps: int = 0                              # steps that computed prompt positions
    steps_in: int = 0                                   # steps it had a row in
    t_submit: float = 0.0                               # time.monotonic() at submit and at the end
    t_end: float = 0.0
    owner: Optional["Engine"] = field(default=None, repr=False)

    @property
    def prefilling(self) -> bool:
        """True while some prompt positions still have no K and V in the pool."""
        return self.computed < len(self.req.prompt)

    def receipt(self) -> Dict:
        """The serve receipt of this finished request (``Engine.receipt``, serve/receipt.py).

        Returns:
            The receipt dict.

        Raises:
            TS2766: the request has not finished, failed, or was never submitted to an engine.
        """
        if self.owner is None:
            from .receipt import ReceiptError

            raise ReceiptError("TS2766", "this sequence was not submitted to an engine")
        return self.owner.receipt(self)


# ----------------------------------------------------------------------------- KV blocks and the prefix cache


class Blocks:
    """Block allocator with a prefix cache: a full block is keyed by the chained hash of all tokens up
    to its end. A block held by no sequence stays readable until it is reallocated (least recently
    released first)."""

    def __init__(self, n_blocks: int, prefix_cache: bool):
        self.free = deque(range(n_blocks))
        self.ref = [0] * n_blocks
        self.by_hash: Dict[bytes, int] = {}
        self.hash_of: Dict[int, bytes] = {}
        self.idle: "OrderedDict[int, None]" = OrderedDict()   # cached blocks with no holder
        self.prefix_cache = prefix_cache
        self.hits = 0

    def available(self) -> int:
        """The number of blocks that ``take`` can still hand out (free plus idle cached blocks).

        Returns:
            The count.
        """
        return len(self.free) + len(self.idle)

    def take(self) -> int:
        """Allocate a block with a reference count of 1.

        A never used block is preferred; else the least recently released cached block is evicted from
        the prefix cache and reused.

        Returns:
            The block index.

        Raises:
            ServeError: TS1403 when every block is held.
        """
        if self.free:
            b = self.free.popleft()
        elif self.idle:
            b, _ = self.idle.popitem(last=False)
            h = self.hash_of.pop(b)
            del self.by_hash[h]
        else:
            raise ServeError("TS1403", "the KV block pool is full")
        self.ref[b] = 1
        return b

    def hold(self, b: int) -> None:
        """Add a holder to block ``b``, taking it off the idle list when it had none.

        Args:
            b: the block index.
        """
        if self.ref[b] == 0:
            self.idle.pop(b, None)
        self.ref[b] += 1

    def release(self, b: int) -> None:
        """Drop a holder of block ``b``.

        With no holder left, a block registered in the prefix cache stays readable on the idle list; any
        other block returns to the free list.

        Args:
            b: the block index.
        """
        self.ref[b] -= 1
        if self.ref[b] == 0:
            if b in self.hash_of:
                self.idle[b] = None
            else:
                self.free.append(b)

    def lookup(self, h: bytes) -> Optional[int]:
        """The cached block whose chained hash is ``h``.

        Args:
            h: the chained hash of all tokens up to the end of the block.

        Returns:
            The block index, or None when there is no such block or the prefix cache is off.
        """
        return self.by_hash.get(h) if self.prefix_cache else None

    def register(self, h: bytes, b: int) -> None:
        """Record block ``b`` in the prefix cache under hash ``h``.

        Nothing happens when the prefix cache is off or either the hash or the block is registered already.

        Args:
            h: the chained hash of all tokens up to the end of the block.
            b: the block index.
        """
        if self.prefix_cache and h not in self.by_hash and b not in self.hash_of:
            self.by_hash[h] = b
            self.hash_of[b] = h


def chain(prev: bytes, toks: Sequence[int]) -> bytes:
    """The chained hash of a block: 16 byte BLAKE2b of the previous hash and the block's tokens as int64.

    Args:
        prev: the hash of the block before (empty bytes for the first block).
        toks: the token ids of this block.

    Returns:
        The 16 byte digest.
    """
    return hashlib.blake2b(prev + np.asarray(toks, dtype=np.int64).tobytes(), digest_size=16).digest()


# ----------------------------------------------------------------------------- the step runner


class StepRunner:
    """Calls the token step on one executor: ``cpu`` or ``cuda`` (Truestar compiled, float32,
    deterministic), ``reference`` (the float64 IR interpreter), ``eager`` or ``eager-cuda`` (the same
    module in eager PyTorch float32; a baseline, no promise).

    An :class:`Engine` calls it once per step with token rows ``(ids, pos, slots, table, kp, vp)``
    and gets ``(logits, new kp, new vp)``; ``pools(n_slots)`` makes the zeroed K and V pools. A
    compiled runner owns its pools, so engines that share one runner run one at a time. An unknown
    ``executor`` raises ValueError.

    Args:
        model: the :class:`TinyLM` whose token step is run.
        executor: default "cpu"; "cpu" or "cuda" (compiled, float32), "reference" (float64 IR
            interpreter), "eager" or "eager-cuda" (eager PyTorch float32).
        deterministic: default True; compile with deterministic kernels (compiled executors only).
        fused: default True; attention through the fused paged attention; False gathers the whole table
            width per row.
        inplace: default True; update the pools in place (and on CUDA replay a CUDA graph per row
            count); False returns new pools from every call.
    Returns:
        A callable runner with ``device``, ``dtype`` (float64 for "reference", float32 otherwise) and
        ``pools``.
    Example:
        import torch
        from truestar.serve import Engine, StepRunner, TinyLM, config

        model = TinyLM(config("tiny"))
        runner = StepRunner(model, "reference")
        assert runner.dtype == torch.float64
        kp, vp = runner.pools(16)
        c = model.c
        assert kp.shape == (16, c.layers, c.kv_heads, c.head_dim) and not kp.any()

        a = Engine(model, runner=runner).generate("Hi", max_tokens=3)
        b = Engine(model, runner=runner).generate("Hi", max_tokens=3)
        assert a.out == b.out and a.logprobs == b.logprobs
    """

    def __init__(self, model: TinyLM, executor: str = "cpu", deterministic: bool = True, fused: bool = True,
                 inplace: bool = True):
        """fused: attention through the fused paged attention (serve/paged.py); False gathers the
        whole table width per row (the first design). inplace: the pools are updated in place
        (update=) and, on CUDA, every row count is replayed from its own CUDA graph; False is the
        first design's call (new pools returned, the program's automatic graphs)."""
        self.c = model.c
        self.deterministic = deterministic
        self.executor = executor
        self.fused = fused
        self.fallbacks = 0
        self.call = None
        self._pools: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        if executor in ("cpu", "cuda"):
            from ..compiler import compile_program

            self.prog = import_token_step(model, fused=fused)
            explicit = executor == "cuda" and inplace
            self.compiled = compile_program(self.prog, executor, "float32", deterministic=deterministic,
                                            graphs="off" if explicit else "auto")
            self.fallbacks = len(self.compiled.report.fallbacks)
            self.device, self.dtype = executor, torch.float32
            # the pools (inputs 4 and 5) are updated in place: only the new rows are written. On CUDA
            # every row count is replayed from its own CUDA graph, recorded after the verified first
            # call at that row count and checked bitwise against it (compiler/graphs.py)
            if explicit:
                self.call = self.compiled.graphed(update={4: 1, 5: 2})
            elif inplace:
                self.call = lambda a: self.compiled(a, update={4: 1, 5: 2})
            else:
                self.call = None
                self._plain = lambda a: self.compiled(a)
        elif executor == "reference":
            self.prog = import_token_step(model, fused=fused)
            self.device, self.dtype = "cpu", torch.float64
        elif executor in ("eager", "eager-cuda"):
            self.device = "cuda" if executor == "eager-cuda" else "cpu"
            self.dtype = torch.float32
            import copy

            self.module = copy.deepcopy(model).float().to(self.device)
        else:
            raise ValueError(f"[TS1812] unknown executor {executor!r}")

    def pools(self, n_slots: int):
        """Zeroed K and V pools [n_slots, L, HKV, HD] (slot major). A compiled runner owns one pair per size and
        hands it to every engine it serves (a CUDA graph reads the pools by address); engines sharing a
        runner therefore run one at a time.

        Args:
            n_slots: the number of cache slots P of each pool.

        Returns:
            A pair (K pool, V pool) of zeroed tensors of shape [n_slots, layers, kv_heads, head_dim] in the runner's
            dtype and device.
        """
        c = self.c
        if self.call is not None and n_slots in self._pools:
            kp, vp = self._pools[n_slots]
            kp.zero_()
            vp.zero_()
            return kp, vp
        kp = torch.zeros(n_slots, c.layers, c.kv_heads, c.head_dim, dtype=self.dtype, device=self.device)
        vp = torch.zeros_like(kp)
        if self.call is not None:
            self._pools[n_slots] = (kp, vp)
        return kp, vp

    def __call__(self, ids, pos, slots, table, kp, vp):
        args = [t.to(self.device, non_blocking=True) for t in (ids, pos, slots, table)]
        if self.call is not None:
            return self.call(args + [kp, vp])
        if self.executor in ("cpu", "cuda"):
            return self._plain(args + [kp, vp])
        if self.executor == "reference":
            from .. import ir

            return ir.run(self.prog, *args, kp, vp)
        with torch.no_grad():
            return self.module.token_step(*args, kp, vp)


# ----------------------------------------------------------------------------- the engine


# With Triton on CUDA the one kernel of logprob_kernel.py serves every step that reports logprobs;
# what follows is the form without it (an AMD GPU through torch, logprob_kernel.ENABLED False).
# Rows times vocabulary from which greedy logprob rows are taken on the GPU. Both forms give the
# same bits, so this is only a speed choice. Measured 2026-11-28 on an RTX 5070 Ti (bench preset,
# vocabulary 8192): the device form costs about 1.6 ms per step whatever the rows (some sixty small
# float64 launches issued from Python), the host form 1.8 ms per 262144 entries; at batch 1 and 8
# the device form took the step from 1.2 and 1.6 ms to 2.6 ms, at batch 32 from 4.4 to 2.4 ms.
DEVICE_LOGPROB_MIN = 200_000


def _light(r: Request) -> bool:
    """A greedy request that records its tokens' logprobs and nothing else from the row."""
    return r.temperature <= 0.0 and r.logprobs and r.top_logprobs == 0


def _wants_logits(r: Request) -> bool:
    return r.temperature > 0.0 or r.logprobs or r.top_logprobs > 0


def bucket(n: int) -> int:
    """The smallest power of two that is at least ``n`` (1 for ``n`` up to 1).

    Args:
        n: the row count.

    Returns:
        The padded row count.
    """
    return 1 << max(0, (n - 1).bit_length())


class Engine:
    """``max_batch`` running sequences at most; ``chunk`` prefill tokens per step (None: whole prompts,
    no chunked prefill); ``max_rows`` rows per step (decodes plus prefill).

    The continuous batching engine: ``submit`` queues a ``Request`` and returns its ``Seq``, ``step``
    runs one batched call of the token step, ``run_until_idle`` steps until nothing is left, and
    ``generate`` does all three for one prompt. A request gets the same tokens and logprob bits
    whatever it is batched with, whether its prefix came from the cache, and however its prompt was
    chunked. ``start`` and ``stop`` run the steps on a background thread (the HTTP server's loop).

    Args:
        model: the :class:`TinyLM` to serve (its ``c`` sizes the KV pool and bounds requests).
        executor: default "cpu"; used only when ``runner`` is None to build ``StepRunner(model, executor)``:
            "cpu", "cuda", "reference", "eager" or "eager-cuda".
        runner: default None; a :class:`StepRunner` to use (and share) instead of building one.
        max_batch: default 32; the most sequences running at once.
        chunk: default None, whole prompts; an int splits prefill into chunks of that many tokens.
        prefix_cache: default True; reuse the KV blocks of full prompt blocks seen before.
        max_rows: default 512; token rows per step, decodes plus prefill.
        tokenizer: default None, the byte tokenizer; else an object with ``encode(str) -> ids`` and
            ``decode(ids) -> bytes``.
        buckets: default None, rows padded to a power of two; a :class:`~truestar.serve.buckets.DecodeBuckets`,
            a sequence of sizes or a string such as "1,8,32" pads every step's rows to the smallest declared
            size instead (serve/buckets.py); the largest size must equal ``max_rows``.
    Returns:
        An idle engine with an empty queue and a zeroed KV pool from its runner.
    Raises:
        TS1404: ``validate`` (called by ``submit`` and ``generate``) refuses an empty prompt, a token
            outside the vocabulary, ``max_tokens`` below 1, a temperature that is negative or not
            finite, or ``top_p`` outside (0, 1].
        TS1403: ``validate`` refuses a prompt plus ``max_tokens`` beyond ``c.max_len`` or beyond the
            KV blocks of the pool, or (with ``chunk`` None) a prompt longer than ``max_rows``.
        TS1439: ``buckets`` is refused, or its largest size is not ``max_rows``.
    Example:
        from truestar.serve import Engine, Request, ServeError, StepRunner, TinyLM, config, encode

        model = TinyLM(config("tiny"))
        engine = Engine(model, runner=StepRunner(model, "reference"))
        seq = engine.generate("Hi", max_tokens=4)
        assert len(seq.out) == 4 and len(seq.logprobs) == 4 and seq.finish is not None
        assert isinstance(engine.text(seq), str)

        batch = [engine.submit(Request(encode(p), max_tokens=4)) for p in ("Hi", "Hello")]
        engine.run_until_idle()
        assert batch[0].out == seq.out

        try:
            engine.submit(Request([], max_tokens=4))
        except ServeError as e:
            assert e.code == "TS1404"
        else:
            raise AssertionError("an empty prompt was accepted")
    """

    def __init__(self, model: TinyLM, executor: str = "cpu", *, runner: Optional[StepRunner] = None,
                 max_batch: int = 32, chunk: Optional[int] = None, prefix_cache: bool = True,
                 max_rows: int = 512, tokenizer=None, buckets=None):
        """``tokenizer``: encode(str) -> ids and decode(ids) -> UTF-8 bytes (serve/pretrained.py);
        None: the byte tokenizer. ``buckets``: fixed step row counts (serve/buckets.py), None: powers of two."""
        from .buckets import BucketError, as_buckets
        from .pretrained import ByteTokenizer

        self.c: ServeConfig = model.c
        self.model = model
        self.tok = tokenizer if tokenizer is not None else ByteTokenizer()
        self.runner = runner or StepRunner(model, executor)
        self.max_batch, self.chunk, self.max_rows = max_batch, chunk, max_rows
        self.blocks = Blocks(self.c.n_blocks, prefix_cache)
        self.pad_base = self.c.n_blocks * self.c.block        # scratch slots for padding rows
        self.kp, self.vp = self.runner.pools(self.pad_base + -(-max_rows // self.c.block) * self.c.block)
        self.waiting: deque = deque()
        self.running: List[Seq] = []
        self.steps = 0
        self.rows_run = 0
        self.lock = threading.Condition()
        self._ids = itertools.count()
        self._thread: Optional[threading.Thread] = None
        self._stop = False
        self._batch_width = False
        self.buckets = as_buckets(buckets)
        if self.buckets is not None:
            if self.buckets.largest != max_rows:
                raise BucketError(f"[TS1439] decode buckets {list(self.buckets.sizes)}: the largest size must equal "
                                  f"max_rows {max_rows}, so every step fits a bucket and no bucket is unused")
            self._scratch_blocks = -(-max_rows // self.c.block)
            self._pad_rng = np.random.Generator(np.random.PCG64(self.buckets.seed))

    # -- requests
    def validate(self, r: Request) -> None:
        """Refuse a request the engine cannot serve.

        Args:
            r: the ``Request`` to check.
        Raises:
            TS1404: the prompt is empty or has a token outside the vocabulary, ``max_tokens`` is below 1,
                the temperature is negative or not finite, or ``top_p`` is outside (0, 1].
            TS1403: the prompt plus ``max_tokens`` is longer than ``max_len`` or needs more KV blocks than the
                pool has, or the prompt is longer than ``max_rows`` while ``chunk`` is None.
        """
        c = self.c
        if not r.prompt:
            raise ServeError("TS1404", "the prompt is empty")
        if any((not isinstance(t, int)) or t < 0 or t >= c.vocab for t in r.prompt):
            raise ServeError("TS1404", f"a prompt token is outside the vocabulary 0..{c.vocab - 1}")
        if r.max_tokens < 1:
            raise ServeError("TS1404", "max_tokens must be at least 1")
        if len(r.prompt) + r.max_tokens > c.max_len:
            raise ServeError("TS1403", f"prompt ({len(r.prompt)}) plus max_tokens ({r.max_tokens}) exceeds the "
                                       f"model length {c.max_len}")
        if -(-(len(r.prompt) + r.max_tokens) // c.block) > c.n_blocks:
            raise ServeError("TS1403", "the request needs more KV blocks than the pool has")
        if self.chunk is None and len(r.prompt) > self.max_rows:
            raise ServeError("TS1403", f"a prompt of {len(r.prompt)} tokens exceeds max_rows {self.max_rows} "
                                       "without chunked prefill")
        if not math.isfinite(r.temperature) or r.temperature < 0:
            raise ServeError("TS1404", "temperature must be a finite number >= 0")
        if not (0.0 < r.top_p <= 1.0):
            raise ServeError("TS1404", "top_p must be in (0, 1]")

    def submit(self, r: Request) -> Seq:
        """Queue a request for generation.

        Args:
            r: the ``Request``; an empty ``rid`` is replaced by a new id of the form ``cmpl-N``.
        Returns:
            The ``Seq`` that fills with tokens as ``step`` runs.
        Raises:
            TS1404: the request is malformed (see ``validate``).
            TS1403: the request does not fit the model length, the KV pool or ``max_rows`` (see ``validate``).
        """
        return self.submit_with(r, None)

    def submit_with(self, r: Request, listener: Optional[Callable]) -> Seq:
        """Submit; ``listener(seq, token)`` is called after every generated token and with None at the end.

        Args:
            r: the Request to queue; an empty ``rid`` is replaced by an id of the form ``cmpl-N``.
            listener: a callable ``listener(seq, token)`` called after every generated token and with None at the end,
                or None for no listener.

        Returns:
            The Seq that fills with tokens as the engine steps.

        Raises:
            TS1404: the request is malformed.
            TS1403: the request does not fit the model length, the KV pool or ``max_rows``.
        """
        self.validate(r)
        if not r.rid:
            r.rid = f"cmpl-{next(self._ids)}"
        s = Seq(req=r, tokens=list(r.prompt), owner=self, t_submit=time.monotonic())
        if listener is not None:
            s.listeners.append(listener)
        with self.lock:
            self.waiting.append(s)
            self.lock.notify_all()
        return s

    # -- scheduling
    def _admit(self) -> None:
        c = self.c
        while self.waiting and len(self.running) < self.max_batch:
            s = self.waiting[0]
            r = s.req
            need = -(-(len(r.prompt) + r.max_tokens) // c.block)
            # prefix cache: full blocks of the prompt, leaving at least one prompt token to compute
            hits, h = [], b""
            for i in range((len(r.prompt) - 1) // c.block):
                h = chain(h, r.prompt[i * c.block:(i + 1) * c.block])
                b = self.blocks.lookup(h)
                if b is None:
                    break
                hits.append((b, h))
            fresh = need - len(hits)
            idle_hits = sum(1 for b, _ in hits if self.blocks.ref[b] == 0)
            if self.blocks.available() - idle_hits < fresh:
                return                                   # wait for blocks; first come first served
            self.waiting.popleft()
            for b, hh in hits:
                self.blocks.hold(b)
                s.blocks.append(b)
                s.hashes.append(hh)
            s.cached = s.computed = len(hits) * c.block
            self.blocks.hits += len(hits)
            for _ in range(fresh):
                s.blocks.append(self.blocks.take())
            s.table = np.full(c.width, s.blocks[0], dtype=np.int64)
            s.table[:len(s.blocks)] = s.blocks
            self.running.append(s)

    def _plan(self) -> List[Tuple[Seq, int, int]]:
        """(sequence, first position, count) of this step's rows: every decode, then prefills."""
        work, rows = [], 0
        for s in self.running:
            if not s.prefilling:
                work.append((s, len(s.tokens) - 1, 1))
                rows += 1
        budget = self.max_rows - rows
        if self.chunk is not None:
            budget = min(budget, self.chunk)
        for s in self.running:
            if s.prefilling and budget > 0:
                left = len(s.req.prompt) - s.computed
                if self.chunk is None and left > budget:
                    continue                             # whole prompts only; wait for room
                n = min(left, budget)
                work.append((s, s.computed, n))
                budget -= n
                rows += n
        return work

    def step(self) -> int:
        """Run one step; returns the number of real rows (0: nothing to do)."""
        with self.lock:
            self._admit()
            work = self._plan()
        if not work:
            return 0
        c = self.c
        # every table row is c.width blocks wide, so a row attends over the same slots in any batch;
        # _batch_width (tests only) narrows it to the widest sequence of the step, as engines that size
        # attention to the batch do
        width = max(len(s.blocks) for s, _, _ in work) if self._batch_width else c.width
        counts = np.fromiter((n for _, _, n in work), dtype=np.int64, count=len(work))
        real = int(counts.sum())
        nb = bucket(real)
        ends = np.cumsum(counts) - 1
        # every row of the step as numpy columns: position, token, slot and table row of its sequence
        first = np.repeat(np.fromiter((p0 for _, p0, _ in work), dtype=np.int64, count=len(work)), counts)
        pos = np.zeros(nb, dtype=np.int64)
        pos[:real] = first + (np.arange(real) - np.repeat(ends - counts + 1, counts))
        ids = np.zeros(nb, dtype=np.int64)
        # a sequence's table row is fixed at admission (its blocks are reserved then), padded with its
        # first block; every row of the step reads it, and its slot follows from its position
        tab = np.stack([s.table[:width] for s, _, _ in work])
        at = 0
        for s, p0, n in work:
            if n == 1:
                ids[at] = s.tokens[p0]
            else:
                ids[at:at + n] = s.tokens[p0:p0 + n]
            at += n
        tables = np.zeros((nb, width), dtype=np.int64)
        tables[:real] = np.repeat(tab, counts, axis=0)
        slots = self.pad_base + np.arange(nb, dtype=np.int64) - real   # padding rows: scratch slots
        pr = pos[:real]
        slots[:real] = tables[np.arange(real), pr // c.block] * c.block + pr % c.block
        at_end = ends
        if self.buckets is not None:
            # fixed size bucket: live rows placed by the layout, pad rows only touch scratch (serve/buckets.py)
            nb = self.buckets.size_for(real)
            ids, pos, slots, tables, at = self.buckets.lay_out(
                self._pad_rng, real, nb, ids, pos, slots, tables, self.pad_base, c.n_blocks, c.block,
                self._scratch_blocks, c.vocab)
            at_end = at[ends]
            self.buckets.fill_scratch(self._pad_rng, self.kp, self.vp, self.pad_base)
        col = lambda v: torch.from_numpy(v).reshape(-1, 1)  # noqa: E731
        logits, self.kp, self.vp = self.runner(col(ids), col(pos), col(slots), torch.from_numpy(tables),
                                               self.kp, self.vp)
        done = [k for k, (s, p0, n) in enumerate(work) if p0 + n >= len(s.tokens)]
        # greedy tokens are the first index of the largest logit, taken on the device (an exact
        # comparison, so the same index whatever the batch); only rows that sample or report
        # logprobs copy their logits to the host
        greedy = lg = lps = None
        need: Dict[int, int] = {}
        light: Dict[int, int] = {}
        light_lp = st = None
        if done:
            sel = logits.index_select(0, torch.from_numpy(at_end[done]).to(logits.device))
            # a step that reports logprobs on CUDA: one kernel gives every row its greedy token, the
            # normalizer of its float64 log softmax and its top logprobs (the bits of the host form),
            # one read back; only rows that sample still copy their logits to the host
            reqs = [work[k][0].req for k in done]
            if getattr(self, "device_logprobs", True) and any(q.logprobs or q.top_logprobs for q in reqs):
                st = LK.row_stats(sel, max(q.top_logprobs for q in reqs))
        if st is not None:
            greedy = st[:, 0]
            need = {i: j for j, i in enumerate(i for i, q in enumerate(reqs) if q.temperature > 0.0)}
            if need:
                pick = torch.tensor(list(need), dtype=torch.int64, device=sel.device)
                lg = KV.to_host_f64(sel if len(need) == len(done) else sel.index_select(0, pick)).numpy()
        elif done:
            gdev = torch.argmax(sel, dim=1)
            # a greedy row that reports only its token's logprob never leaves the device: the float64
            # log softmax (logprobs_device, the same bits as the host form) runs there and one value
            # per row is read back. Rows that sample or report top logprobs take the host path.
            lrows = [i for i, k in enumerate(done) if _light(work[k][0].req)]
            if lrows and getattr(self, "device_logprobs", True) and sel.is_cuda \
                    and len(lrows) * sel.shape[1] >= DEVICE_LOGPROB_MIN:
                light = {i: j for j, i in enumerate(lrows)}
                pick = torch.tensor(lrows, dtype=torch.int64, device=sel.device)
                rows_l = sel if len(lrows) == len(done) else sel.index_select(0, pick)
                tok_l = gdev if len(lrows) == len(done) else gdev.index_select(0, pick)
                light_lp = logprobs_device(rows_l).gather(1, tok_l.reshape(-1, 1)).reshape(-1).cpu().numpy()
            greedy = gdev.cpu().numpy()
            need = {i: j for j, i in enumerate(i for i, k in enumerate(done)
                                               if _wants_logits(work[k][0].req) and i not in light)}
            if need:
                pick = torch.tensor(list(need), dtype=torch.int64, device=sel.device)
                lg = KV.to_host_f64(sel if len(need) == len(done) else sel.index_select(0, pick)).numpy()
                # a step whose rows only sample (none reports logprobs) takes no log softmax at all
                if any(reqs[i].logprobs or reqs[i].top_logprobs for i in need):
                    lps = logprobs_rows(lg)
        self.steps += 1
        self.rows_run += real
        finished = []
        which = {k: i for i, k in enumerate(done)}
        for k, (s, p0, n) in enumerate(work):
            # what a receipt reports of this step (serve/receipt.py); the step's rows are already computed
            s.steps_in += 1
            s.rows_lo = real if s.rows_lo == 0 else min(s.rows_lo, real)
            s.rows_hi = max(s.rows_hi, real)
            s.padded.add(nb)
            s.widths.add(width)
            if p0 < len(s.req.prompt):
                s.prefill_steps += 1
            s.computed = p0 + n
            self._register_blocks(s)
            if k not in which:
                continue                                 # a prefill chunk that does not end the prompt
            i = which[k]
            j = need.get(i)
            try:
                self._emit(s, None if j is None else lg[j], None if j is None or lps is None else lps[j], greedy[i],
                           float(light_lp[light[i]]) if i in light else None, None if st is None else st[i])
            except Exception as exc:                     # this sequence fails; the others go on
                self._mark_failed(s, exc)
            if s.finish:
                finished.append(s)
        self._retire(finished)
        return real

    def _emit(self, s: Seq, row, lp, greedy_tok, light_lp: Optional[float] = None, stats=None) -> None:
        """One new token of s: the greedy one or a sample of its logits row (row, lp: the host float64
        logits and log softmax, None for a greedy row that reports no logits); its logprob, when the
        request asks for one, from the logprob kernel's row (stats: greedy token, max, normalizer L,
        then the top ids and values), from the device (light_lp) or from lp."""
        r = s.req
        tok = int(greedy_tok) if r.temperature <= 0.0 else sample(row, r.temperature, r.top_p, r.seed, len(s.out))
        s.out.append(tok)
        s.tokens.append(tok)
        if stats is not None:
            if r.logprobs or r.top_logprobs:
                # the definition's (x - max) - L; for the greedy token x is max
                xt = stats[1] if r.temperature <= 0.0 else row[tok]
                with np.errstate(invalid="ignore"):
                    s.logprobs.append(float((xt - stats[1]) - stats[2]))
                if r.top_logprobs:
                    kk = (stats.shape[0] - 3) // 2
                    n_top = min(r.top_logprobs, kk)
                    s.top.append([(int(a), float(b)) for a, b in zip(stats[3:3 + n_top], stats[3 + kk:3 + kk + n_top])])
        elif light_lp is not None:
            s.logprobs.append(light_lp)
        elif r.logprobs or r.top_logprobs:
            s.logprobs.append(float(lp[tok]))
            if r.top_logprobs:
                order = np.argsort(-lp, kind="stable")[:r.top_logprobs]
                s.top.append([(int(k), float(lp[k])) for k in order])
        if tok in r.stop_ids or (r.stop_bytes and any(self.tok.decode(s.out).endswith(b) for b in r.stop_bytes)):
            s.finish = "stop"
        elif len(s.out) >= r.max_tokens:
            s.finish = "length"
        for f in s.listeners:
            f(s, tok)

    @staticmethod
    def _mark_failed(s: Seq, exc: BaseException) -> None:
        log.error("serve: request %s failed: %s", s.req.rid, exc, exc_info=exc)
        s.finish = "error"
        s.error = f"{type(exc).__name__}: {exc}"

    def _retire(self, finished: List[Seq]) -> None:
        """Release the blocks of finished sequences (under the lock), then wake their waiters and
        tell every listener the stream ended (token None). A failing listener is logged, never raised."""
        with self.lock:
            for s in finished:
                if s in self.running:
                    self.running.remove(s)
                try:
                    self.waiting.remove(s)
                except ValueError:
                    pass
                for b in s.blocks:
                    self.blocks.release(b)
                s.blocks = []
                s.t_end = time.monotonic()
        for s in finished:
            s.done.set()
            for f in s.listeners:
                try:
                    f(s, None)
                except Exception as exc:
                    log.error("serve: a listener of request %s failed at the end: %s", s.req.rid, exc, exc_info=exc)

    def _register_blocks(self, s: Seq) -> None:
        c = self.c
        while (len(s.hashes) + 1) * c.block <= s.computed:
            i = len(s.hashes)
            h = chain(s.hashes[-1] if s.hashes else b"", s.tokens[i * c.block:(i + 1) * c.block])
            s.hashes.append(h)
            self.blocks.register(h, s.blocks[i])

    def run_until_idle(self) -> None:
        """Run steps until no request is running or waiting (the in process loop; ``start`` is the
        background one the HTTP server uses)."""
        while self.step() or self.waiting:
            pass

    def generate(self, prompt, max_tokens: int = 16, **request) -> Seq:
        """One request, run to the end in this thread: ``prompt`` is text (encoded by the engine's
        tokenizer) or a list of token ids; other keywords are ``Request`` fields (``temperature``,
        ``seed``, ``top_p``, ``stop_ids`` ...). Returns the finished ``Seq``: ``seq.out`` the generated
        ids, ``seq.logprobs``, ``seq.finish``; ``engine.text(seq)`` is the generated text. Requests
        already waiting run in the same steps. Not for use while ``start()``'s background loop runs.

        Args:
            prompt: the prompt as text (encoded by the engine's tokenizer) or a list of token ids.
            max_tokens: the most tokens to generate (default 16).
            request: further ``Request`` fields as keywords, such as ``temperature``, ``seed``, ``top_p`` and
                ``stop_ids``.

        Returns:
            The finished Seq: ``seq.out`` holds the generated ids, ``seq.logprobs`` their log probabilities and
            ``seq.finish`` the reason it stopped.

        Raises:
            TS1404: the request is malformed.
            TS1403: the request does not fit the model length, the KV pool or ``max_rows``.
        """
        ids = self.tok.encode(prompt) if isinstance(prompt, str) else [int(t) for t in prompt]
        seq = self.submit(Request(ids, max_tokens=max_tokens, **request))
        self.run_until_idle()
        return seq

    def text(self, seq: Seq) -> str:
        """The generated tokens of ``seq`` decoded by the engine's tokenizer, as text (invalid UTF-8
        bytes, a token cut inside a character, are replaced).

        Args:
            seq: a Seq returned by ``generate`` or ``submit``.

        Returns:
            The decoded text of ``seq.out`` as a str.
        """
        return self.tok.decode(seq.out).decode("utf-8", "replace")

    def receipt(self, seq: Seq) -> Dict:
        """The serve receipt of a finished request: the conditions it was served under (batch rows, decode
        bucket, table width, prefix cache, chunked prefill, TP size, executor, GPU model, vendor, dtype,
        deterministic mode, kernel set) and, for each, whether the output bits are kept when it changes, as
        docs/BITS_SCOPE.md says with the test or result file it cites (serve/receipt.py, docs/SERVE.md).

        The receipt reads the output already produced; the tokens and logprobs are the same with or
        without it. Compare two with ``truestar.serve.receipt.diff`` or ``truestar serve --receipt-diff``.

        Args:
            seq: a finished Seq returned by ``generate`` or ``submit``.

        Returns:
            The receipt dict: ``schema``, ``digest`` (sha256 of conditions, identity and output),
            ``conditions``, ``identity``, ``output``, ``scope`` and ``timing`` (the last two outside the digest).

        Raises:
            TS2766: the request has not finished, or failed.

        Example:
            from truestar.serve import Engine, StepRunner, TinyLM, config

            model = TinyLM(config("tiny"))
            engine = Engine(model, runner=StepRunner(model, "reference"))
            r = engine.receipt(engine.generate("Hi", max_tokens=2))
            assert r["schema"] == "truestar.serve_receipt/1" and len(r["digest"]) == 64
            # the float64 reference is not a compiled program: no scope column, nothing claimed
            assert r["scope"]["column"] is None
            assert r["scope"]["conditions"]["prefix_cache"]["verdict"] == "NOT_MEASURED"
        """
        from .receipt import build

        return build(self, seq)

    # -- background loop for the HTTP server
    def _fail_running(self, exc: BaseException) -> None:
        """A step failed outside any one sequence: mark every running and waiting sequence as
        failed, release their blocks and end their streams, so no request hangs."""
        with self.lock:
            victims = list(self.running) + list(self.waiting)
        for s in victims:
            s.finish = "error"
            s.error = f"{type(exc).__name__}: {exc}"
        self._retire(victims)

    def start(self) -> None:
        """Run ``step`` on a background daemon thread until ``stop``; a failing step fails the queued requests."""
        def loop():
            while not self._stop:
                with self.lock:
                    while not self._stop and not self.waiting and not self.running:
                        self.lock.wait(0.5)
                if self._stop:
                    return
                try:
                    self.step()
                except Exception as exc:
                    log.error("serve: a step failed, failing %d running and %d waiting requests",
                              len(self.running), len(self.waiting), exc_info=exc)
                    self._fail_running(exc)

        self._thread = threading.Thread(target=loop, name="truestar-serve-engine", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop the background thread started by ``start`` and wait up to 5 seconds for it to end."""
        self._stop = True
        with self.lock:
            self.lock.notify_all()
        if self._thread:
            self._thread.join(5)

    def warmup(self) -> None:
        """Run every row bucket once (each new row count is a new shape for the compiled program's first
        call checks, and on CUDA a recorded graph), then drop what the warm up cached. With ``buckets``
        the declared sizes; without, every power of two up to ``max_rows``."""
        if self.buckets is not None:
            sizes = list(self.buckets.sizes)
        else:
            sizes, n = [], 1
            while n <= self.max_rows:
                sizes.append(n)
                n *= 2
        for n in sizes:
            ids = torch.zeros(n, 1, dtype=torch.int64)
            slots = (self.pad_base + torch.arange(n)).reshape(n, 1)
            table = torch.zeros(n, self.c.width, dtype=torch.int64)
            _, self.kp, self.vp = self.runner(ids, torch.zeros(n, 1, dtype=torch.int64), slots, table,
                                              self.kp, self.vp)
