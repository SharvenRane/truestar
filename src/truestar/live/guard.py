"""Live exact redundancy: run a computation twice and compare the bits before using the result.

Docs: docs/LIVE.md. Author: Sharven Rane, 2026-12-06. Plan 0.4 item 11.

A Truestar program gives the same bits on every run, thread count and (in its same bits modes)
device. So a second execution of a call is an exact check of the first: any differing bit is a
fault (a flipped bit in memory or a register, a broken unit, a race, a wrong kernel), never
rounding noise, and no threshold has to be chosen. :class:`LiveGuard` wraps a callable, picks the
calls to re-execute by a seeded rule (every call, a rate, one call in N, under a cost budget), runs
the twin, compares every leaf of the two outputs bit for bit and, on a difference, either refuses
(the result is not returned) or raises an alarm (the result is returned and the difference is
reported). After ``strikes`` differences the lane is fenced: every later call is refused until
:meth:`LiveGuard.reset`.

The guard reads the outputs only; it never writes them, so it cannot change the bits it checks
(tests/test_live.py, the observer test).
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import threading
import time
import warnings
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional

from ..codes import CodedError
from .bits import BitDifference, LiveTreeError, compare, leaves


class LiveMismatchError(CodedError, RuntimeError):
    """TS2300: the twin execution of a checked call gave other bits; the result is not returned.

    Args:
        msg: the message, naming the call and the first difference.
        call: index of the call whose twin differed (0 based).
        difference: the :class:`BitDifference` found.

    Attributes:
        call: index of the call whose twin differed (0 based).
        difference: the :class:`BitDifference` found.
    """

    code = "TS2300"

    def __init__(self, msg, call=None, difference=None):
        super().__init__(msg)
        self.call = call
        self.difference = difference


class LiveLaneFencedError(CodedError, RuntimeError):
    """TS2301: the guard saw ``strikes`` differences and refuses every call until reset().

    Args:
        The arguments are those of RuntimeError: the message, naming the lane and the differences seen.
    """

    code = "TS2301"


class LiveInputsMutatedError(CodedError, RuntimeError):
    """TS2302: the primary call changed its own inputs, so the twin would see other inputs. Pass
    ``LivePolicy(clone_inputs=True)`` so the twin gets a copy taken before the call.

    Args:
        The arguments are those of RuntimeError: the message, naming the input that changed.
    """

    code = "TS2302"


class LivePolicyError(CodedError, ValueError):
    """TS2306: a live policy setting is out of range.

    Args:
        The arguments are those of ValueError: the message, naming each setting out of range.
    """

    code = "TS2306"


class LiveAlarm(CodedError, RuntimeWarning):
    """TS2304: warning issued under ``on_mismatch="alarm"`` when a twin differed; the primary result
    was returned.

    Args:
        The arguments are those of RuntimeWarning: the message, naming the call and the difference.
    """

    code = "TS2304"


@dataclasses.dataclass(frozen=True)
class LivePolicy:
    """Which calls a :class:`LiveGuard` re-executes, and what a difference does.

    Args:
        rate: fraction of calls after the first ``first`` that are re-executed, 0 to 1 (default 1:
            every call). The pick of call i is sha256(seed, i) below rate, so the same seed picks
            the same calls in every run.
        first: the first ``first`` calls are always re-executed (default 1).
        every: when above 0, re-execute call i when i % every == 0 instead of using ``rate``.
        seed: key of the pick (default 0).
        budget: when set, the largest :attr:`LiveStats.cost` over the guard's life; a picked call is
            skipped (and counted) while the cost so far is above it. Picks then depend on timing, so
            a budget trades the reproducible pick for a cost cap.
        on_mismatch: "refuse" (default: raise TS2300, nothing returned) or "alarm" (warn TS2304,
            call ``on_alarm``, return the primary result).
        strikes: differences after which the lane is fenced, every later call refused with TS2301
            (default 3; 0 never fences).
        timing: "inline" (default: the twin runs before the result is returned) or "behind" (the
            twin runs on a background thread; a difference is reported at the next call or at
            :meth:`LiveGuard.drain`, so a refusal reaches the next call, not the faulty one).
        clone_inputs: give the twin a deep copy of the inputs taken before the primary call
            (default False: the inputs are digested before and after the primary call instead,
            tensors on their own device, and a change is TS2302). timing="behind" always copies,
            since the caller may reuse its input buffers before the twin runs.
    """

    rate: float = 1.0
    first: int = 1
    every: int = 0
    seed: int = 0
    budget: Optional[float] = None
    on_mismatch: str = "refuse"
    strikes: int = 3
    timing: str = "inline"
    clone_inputs: bool = False

    def __post_init__(self):
        bad = []
        if not (0.0 <= self.rate <= 1.0):
            bad.append(f"rate {self.rate} not in [0, 1]")
        if self.first < 0 or self.every < 0 or self.strikes < 0:
            bad.append("first, every and strikes must be 0 or more")
        if self.budget is not None and not self.budget >= 0:
            bad.append(f"budget {self.budget} must be 0 or more")
        if self.on_mismatch not in ("refuse", "alarm"):
            bad.append(f"on_mismatch {self.on_mismatch!r} is not refuse or alarm")
        if self.timing not in ("inline", "behind"):
            bad.append(f"timing {self.timing!r} is not inline or behind")
        if bad:
            raise LivePolicyError("[TS2306] " + "; ".join(bad))

    def picks(self, i: int) -> bool:
        """Whether call i is re-executed by the seeded rule (before any budget).

        Args:
            i: call index, 0 based.
        Returns:
            True when the rule picks the call.
        """
        if i < self.first:
            return True
        if self.every:
            return i % self.every == 0
        if self.rate >= 1.0:
            return True
        if self.rate <= 0.0:
            return False
        h = hashlib.sha256(f"truestar.live:{self.seed}:{i}".encode()).digest()
        return int.from_bytes(h[:8], "little") < self.rate * 2.0 ** 64


@dataclasses.dataclass
class Detection:
    """One difference seen by a guard.

    Args:
        call: the call whose twin differed.
        seen_at: the call during which the difference was reported (equal to ``call`` inline; later
            for timing="behind").
        latency_s: seconds from the start of the faulty call to the report.
        difference: the :class:`BitDifference`.
    """

    call: int
    seen_at: int
    latency_s: float
    difference: BitDifference


@dataclasses.dataclass
class LiveStats:
    """Counters of a guard.

    Args:
        calls: calls made.
        checked: calls re-executed and compared.
        skipped_budget: picked calls skipped by the budget.
        mismatches: differences seen.
        fenced: whether the lane is fenced.
        primary_s: seconds in the primary calls as the host saw them. A call that is not checked is
            not synchronized (the guard never stalls it), so its share is only its host part; the
            cost does not use this field.
        checked_primary_s: seconds of the checked primary calls, each timed from a device with no
            earlier work queued to its finished outputs.
        twin_s: seconds the checks add: the input digests or copies, the twin, its synchronization
            and the comparison.
        detections: every :class:`Detection`.
    """

    calls: int = 0
    checked: int = 0
    skipped_budget: int = 0
    mismatches: int = 0
    fenced: bool = False
    primary_s: float = 0.0
    checked_primary_s: float = 0.0
    twin_s: float = 0.0
    detections: List[Detection] = dataclasses.field(default_factory=list)

    @property
    def cost(self) -> float:
        """Check seconds over the primary seconds of all calls: 1.0 means the checks doubled the time.

        The primary seconds of all calls are estimated as ``calls`` times the mean time of a checked
        primary call, both sides timed the same way (synchronized). The measured time of a call that
        is not checked is its host part only and is not used: with it the ratio grew as the rate fell
        (seen in 2026-12-07 GPU dev runs, files not published). So the cost is the cost of one
        check over one call, times the share of calls checked.
        """
        if self.checked == 0 or self.checked_primary_s <= 0 or self.calls == 0:
            return 0.0
        return self.twin_s / self.checked_primary_s * (self.checked / self.calls)

    def as_dict(self) -> Dict[str, Any]:
        """A JSON ready dict of the counters and detections."""
        d = dataclasses.asdict(self)
        d["cost"] = self.cost
        d["detections"] = [{"call": x.call, "seen_at": x.seen_at, "latency_s": x.latency_s,
                            "difference": x.difference.text()} for x in self.detections]
        return d


def _clone_tree(tree):
    def one(x):
        if hasattr(x, "untyped_storage") and type(x).__module__.startswith("torch"):
            return x.detach().clone()
        return x

    if isinstance(tree, dict):
        return type(tree)((k, _clone_tree(v)) for k, v in tree.items())
    if isinstance(tree, tuple) and hasattr(tree, "_fields"):
        return type(tree)(*[_clone_tree(v) for v in tree])
    if isinstance(tree, (list, tuple)):
        return type(tree)(_clone_tree(v) for v in tree)
    if hasattr(tree, "untyped_storage"):
        return one(tree)
    try:
        import numpy as np

        if isinstance(tree, np.ndarray):
            return tree.copy()
    except ImportError:  # pragma: no cover
        pass
    return copy.deepcopy(tree)


def _input_digest(tree):
    """Digest of an input tree without moving device tensors to the host: device_digest per tensor
    (any change confined to one 16 bit halfword is seen), sha256 of the bytes of everything else."""
    from .bits import _is_torch, device_digest, host_bytes

    out = []
    for p, x in leaves(tree):
        if _is_torch(x):
            out.append((p, str(x.dtype), tuple(x.shape), tuple(device_digest(x).tolist())))
        else:
            dt, shape, raw = host_bytes(x)
            out.append((p, dt, shape, hashlib.sha256(raw).hexdigest()))
    return out


def _sync(tree, device=None):
    """Wait for the device of the first CUDA tensor of tree (else ``device``, when given).

    Returns:
        the device waited for, or None.
    """
    try:
        import torch
    except ImportError:  # pragma: no cover
        return None
    try:
        for _, x in leaves(tree):
            if hasattr(x, "is_cuda") and x.is_cuda:
                torch.cuda.synchronize(x.device)
                return x.device
    except LiveTreeError:
        pass
    if device is not None:
        torch.cuda.synchronize(device)
    return device


class LiveGuard:
    """Run a callable and, on the calls its policy picks, a twin of it; compare the outputs bit for bit.

    Args:
        fn: the primary callable.
        twin: the callable that re-executes it (default ``fn`` itself: a second run on the same
            lane, which sees transient faults and nondeterminism). A twin on another lane (another
            device, executor, thread count or process) also sees a lane that is wrong every time.
            It must compute the same bits by construction (a Truestar program in a mode that
            promises them); a twin that only agrees to a tolerance is not a live check.
        policy: a :class:`LivePolicy` (default: every call, refuse on a difference).
        on_alarm: called with (call index, :class:`BitDifference`) on every difference.
        name: label used in messages (default the callable's name).
    Returns:
        a callable with the signature of ``fn``.
    Raises:
        TS2300: a twin differed under on_mismatch="refuse"; nothing is returned.
        TS2301: the lane is fenced after ``strikes`` differences.
        TS2302: the primary call changed its inputs and clone_inputs is off.
    Example:
        import torch
        from truestar.live import LiveGuard, LivePolicy

        f = LiveGuard(lambda x: torch.tanh(x) * 2, policy=LivePolicy(rate=0.5, seed=1))
        for i in range(4):
            y = f(torch.full((3,), float(i)))
        print(f.stats.calls, f.stats.checked, f.stats.mismatches)
    """

    def __init__(self, fn: Callable, twin: Optional[Callable] = None, policy: Optional[LivePolicy] = None,
                 on_alarm: Optional[Callable[[int, BitDifference], None]] = None, name: Optional[str] = None):
        self.fn = fn
        self.twin = twin if twin is not None else fn
        self.policy = policy if policy is not None else LivePolicy()
        self.on_alarm = on_alarm
        self.name = name or getattr(fn, "__name__", type(fn).__name__)
        self.stats = LiveStats()
        self._lock = threading.Lock()
        self._pool: Optional[ThreadPoolExecutor] = None
        self._pending: List[tuple] = []
        self._unreported: List[Detection] = []
        self._device = None     # device of the last checked output, waited for before a checked call

    # ------------------------------------------------------------------ the call

    def __call__(self, *args, **kwargs):
        st, pol = self.stats, self.policy
        i = st.calls
        st.calls += 1
        self._collect(i, block=False)
        if st.fenced:
            raise LiveLaneFencedError(f"[TS2301] live lane {self.name!r} is fenced after {st.mismatches} "
                                      f"difference(s); call reset() after the fault is cleared")
        if self._unreported and pol.on_mismatch == "refuse":
            d = self._unreported.pop(0)
            raise LiveMismatchError(f"[TS2300] live check of {self.name!r}: the twin of call {d.call} gave "
                                    f"other bits ({d.difference.text()}); reported at call {i}, which is "
                                    f"refused", d.call, d.difference)
        pick = pol.picks(i)
        if pick and pol.budget is not None and st.checked > 0 and st.cost > pol.budget:
            st.skipped_budget += 1
            pick = False
        if not pick:
            t0 = time.perf_counter()
            out = self.fn(*args, **kwargs)
            st.primary_s += time.perf_counter() - t0
            return out
        # The work earlier unchecked calls queued is theirs: wait for it outside every timer, so the
        # checked primary below is timed alone, the same way at every rate.
        _sync([list(args), kwargs], self._device)
        g0 = time.perf_counter()
        if pol.clone_inputs or pol.timing == "behind":
            # behind: the caller may reuse its input buffers before the twin runs, so it gets a copy
            targs, tkw = _clone_tree(list(args)), _clone_tree(dict(kwargs))
            before = None
            _sync([targs, tkw], self._device)      # the copies are the check's time, not the call's
        else:
            targs, tkw = args, kwargs
            before = _input_digest([list(args), kwargs])   # reads 24 bytes per tensor: waits for them
        t0 = time.perf_counter()
        st.twin_s += t0 - g0
        out = self.fn(*args, **kwargs)
        self._device = _sync(out, self._device)
        t1 = time.perf_counter()
        st.primary_s += t1 - t0
        st.checked_primary_s += t1 - t0
        if before is not None:
            changed = _input_digest([list(args), kwargs]) != before
            st.twin_s += time.perf_counter() - t1
            if changed:
                raise LiveInputsMutatedError(f"[TS2302] live check of {self.name!r}: call {i} changed its own "
                                             "inputs, so a twin would run on other inputs; pass "
                                             "LivePolicy(clone_inputs=True)")
        st.checked += 1
        if pol.timing == "behind":
            g1 = time.perf_counter()
            keep = _clone_tree(out)
            if self._pool is None:
                self._pool = ThreadPoolExecutor(1, thread_name_prefix="truestar-live")
            fut = self._pool.submit(self._twin_compare, keep, targs, tkw)
            self._pending.append((i, t0, fut))
            st.twin_s += time.perf_counter() - g1
            return out
        t2 = time.perf_counter()
        d = self._twin_compare(out, targs, tkw)[0]
        st.twin_s += time.perf_counter() - t2
        if d is not None:
            self._record(i, i, t0, d)
            if pol.on_mismatch == "refuse":
                self._unreported.clear()
                raise LiveMismatchError(f"[TS2300] live check of {self.name!r}: the twin of call {i} gave other "
                                        f"bits ({d.text()}); the result is not returned", i, d)
        return out

    def _twin_compare(self, out, targs, tkw):
        t0 = time.perf_counter()
        other = self.twin(*targs, **tkw)
        _sync(other)
        d = compare(out, other)
        return d, time.perf_counter() - t0

    def _record(self, call, seen_at, t0, d):
        st = self.stats
        det = Detection(call, seen_at, time.perf_counter() - t0, d)
        st.mismatches += 1
        st.detections.append(det)
        if self.policy.strikes and st.mismatches >= self.policy.strikes:
            st.fenced = True
        if self.on_alarm is not None:
            self.on_alarm(call, d)
        if self.policy.on_mismatch == "alarm":
            warnings.warn(LiveAlarm(f"[TS2304] live check of {self.name!r}: the twin of call {call} gave other "
                                    f"bits ({d.text()}); the result was returned"), stacklevel=3)
        return det

    def _collect(self, now, block):
        keep = []
        for call, t0, fut in self._pending:
            if not block and not fut.done():
                keep.append((call, t0, fut))
                continue
            d, dt = fut.result()
            self.stats.twin_s += dt
            if d is not None:
                det = self._record(call, now, t0, d)
                if self.policy.on_mismatch == "refuse":
                    self._unreported.append(det)
        self._pending = keep

    # ------------------------------------------------------------------ control

    def drain(self):
        """Wait for every twin still running (timing="behind") and report what they found.

        Raises:
            TS2300: under on_mismatch="refuse", when a finished twin differed and no call reported it.
        """
        self._collect(self.stats.calls, block=True)
        if self._unreported and self.policy.on_mismatch == "refuse":
            d = self._unreported.pop(0)
            self._unreported.clear()
            raise LiveMismatchError(f"[TS2300] live check of {self.name!r}: the twin of call {d.call} gave other "
                                    f"bits ({d.difference.text()})", d.call, d.difference)

    def reset(self):
        """Lift a fence and forget unreported differences; the counters stay."""
        self.stats.fenced = False
        self.stats.mismatches = 0
        self._unreported.clear()

    def close(self):
        """Drain, then stop the background thread (timing="behind")."""
        try:
            self.drain()
        finally:
            if self._pool is not None:
                self._pool.shutdown(wait=True)
                self._pool = None

    def report(self) -> Dict[str, Any]:
        """The counters, the cost ratio and every detection, as a JSON ready dict."""
        d = self.stats.as_dict()
        d["name"] = self.name
        d["policy"] = dataclasses.asdict(self.policy)
        return d


def live(fn: Optional[Callable] = None, **kw):
    """Wrap a callable in a :class:`LiveGuard`; usable as ``live(fn, ...)`` or as a decorator ``@live(...)``.

    Args:
        fn: the callable (omit to get a decorator).
        **kw: ``twin``, ``on_alarm``, ``name`` go to the guard; every other keyword goes to
            :class:`LivePolicy`.
    Returns:
        a :class:`LiveGuard`, or a decorator that makes one.
    Example:
        import numpy as np
        from truestar.live import live

        @live(rate=1.0)
        def scale(x):
            return x * np.float32(3)

        print(scale(np.float32([1, 2])), scale.stats.checked)
    """
    gkeys = {"twin", "on_alarm", "name"}
    gk = {k: v for k, v in kw.items() if k in gkeys}
    pol = LivePolicy(**{k: v for k, v in kw.items() if k not in gkeys})

    def make(f):
        return LiveGuard(f, policy=pol, **gk)

    return make(fn) if fn is not None else make
