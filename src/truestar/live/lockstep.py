"""Lockstep lanes in several processes: exchange a per step digest and vote on exact equality.

Docs: docs/LIVE.md. Author: Sharven Rane, 2026-12-06. Plan 0.4 item 11.

Each process (a lane: one device, possibly of another vendor) runs the same Truestar program on the
same inputs. At every check point it digests its outputs on its own device
(:func:`~truestar.live.device_digest`, 24 bytes per leaf leave the device) and all lanes exchange
the digests through a torch.distributed process group. Because a Truestar program in a same bits
mode gives equal bits on every lane, the vote is exact: no threshold. With three or more lanes and a
strict majority agreeing, the odd lanes are named; with two lanes, or no strict majority, every lane
refuses.
"""

from __future__ import annotations

import dataclasses
import hashlib
import time
from typing import Dict, List, Optional

from ..codes import CodedError
from .bits import device_digest, host_bytes, leaves


class LockstepMismatchError(CodedError, RuntimeError):
    """TS2305: the lanes of a lockstep check gave different digests at a step.

    Args:
        msg: the message, naming the step and the lanes that differ.
        verdict: the :class:`LockstepVerdict`.

    Attributes:
        verdict: the :class:`LockstepVerdict`.
    """

    code = "TS2305"

    def __init__(self, msg, verdict=None):
        super().__init__(msg)
        self.verdict = verdict


@dataclasses.dataclass(frozen=True)
class LockstepVerdict:
    """The outcome of one lockstep exchange.

    Args:
        step: the step label passed to check().
        agree: True when every lane gave the same digest.
        groups: lists of ranks with equal digests, largest group first (ties: lowest rank first).
        majority: the ranks of a strict majority group, or () when there is none.
        odd: the ranks outside the strict majority, or every rank when there is no majority.
        differing_leaves: leaf paths whose digest differs between the first two groups.
    """

    step: int
    agree: bool
    groups: tuple
    majority: tuple
    odd: tuple
    differing_leaves: tuple


@dataclasses.dataclass
class LockstepStats:
    """What a :class:`Lockstep` measured on this rank.

    Args:
        checks: exchanges made (check() calls that were not skipped by ``every``).
        skipped: check() calls skipped by ``every``.
        digest_seconds: time spent digesting this rank's outputs (on its device, then a 24 byte copy
            per leaf to the host).
        exchange_seconds: time spent in the all gather of the digests and the vote.
        mismatches: exchanges whose lanes did not all agree.
        detections: one dict per mismatch: ``step``, ``odd`` (the ranks outside the majority, or
            every rank), ``leaves`` (the differing leaf paths) and ``seconds`` (from the start of
            that check() to its verdict).
    """

    checks: int = 0
    skipped: int = 0
    digest_seconds: float = 0.0
    exchange_seconds: float = 0.0
    mismatches: int = 0
    detections: List[Dict] = dataclasses.field(default_factory=list)

    def as_dict(self) -> Dict:
        """The counters as a JSON ready dict, with the mean seconds per check."""
        n = max(1, self.checks)
        return {"checks": self.checks, "skipped": self.skipped, "digest_seconds": self.digest_seconds,
                "exchange_seconds": self.exchange_seconds,
                "seconds_per_check": (self.digest_seconds + self.exchange_seconds) / n,
                "mismatches": self.mismatches, "detections": [dict(d) for d in self.detections]}


def _leaf_digest(x):
    import torch

    if hasattr(x, "untyped_storage"):
        return device_digest(x).cpu()
    dt, shape, raw = host_bytes(x)
    h = hashlib.sha256(f"{dt}|{shape}|".encode() + raw).digest()
    return torch.tensor([int.from_bytes(h[i:i + 7], "little") for i in (0, 7)] + [len(raw)], dtype=torch.int64)


def _vote(step, digests: List, paths: List[str]) -> LockstepVerdict:
    import torch

    keys = [tuple(d.tolist()) for d in digests]
    groups = {}
    for r, k in enumerate(keys):
        groups.setdefault(k, []).append(r)
    order = sorted(groups.values(), key=lambda g: (-len(g), g[0]))
    n = len(keys)
    maj = tuple(order[0]) if len(order[0]) * 2 > n else ()
    odd = tuple(r for r in range(n) if r not in maj) if maj else tuple(range(n))
    diff = ()
    if len(order) > 1:
        a = digests[order[0][0]].reshape(len(paths), -1)
        b = digests[order[1][0]].reshape(len(paths), -1)
        diff = tuple(p for p, x, y in zip(paths, a, b) if not torch.equal(x, y))
    return LockstepVerdict(step, len(order) == 1, tuple(tuple(g) for g in order), maj, odd, diff)


class Lockstep:
    """Compare a tree across the ranks of a process group at each check point, by exact digest vote.

    Args:
        group: a torch.distributed process group (default the world group). Every rank must call
            :meth:`check` the same number of times with trees of the same structure.
        on_mismatch: "refuse" (default: every rank raises TS2305 on any difference) or "vote" (with
            a strict majority, only the odd ranks raise and must stop calling check(); the majority
            continues in a new process group of its own ranks; without a majority every rank raises).
        every: exchange at check() calls whose ``step`` is a multiple of ``every`` (default 1: every
            call). Every rank must pass the same steps. A fault is then found at the first exchanged
            step at or after it: a latency of at most ``every - 1`` steps, for 1 / every of the cost.
    Raises:
        TS2305: from check(), as on_mismatch says.
    Example:
        from truestar.live import Lockstep

        print(Lockstep.__doc__.splitlines()[0])
    """

    def __init__(self, group=None, on_mismatch: str = "refuse", every: int = 1):
        from .guard import LivePolicyError

        if on_mismatch not in ("refuse", "vote"):
            raise LivePolicyError(f"[TS2306] on_mismatch {on_mismatch!r} is not refuse or vote")
        if not isinstance(every, int) or isinstance(every, bool) or every < 1:
            raise LivePolicyError(f"[TS2306] every {every!r} is not an integer of 1 or more")
        self.group = group
        self.on_mismatch = on_mismatch
        self.every = every
        self.verdicts: List[LockstepVerdict] = []
        self.stats = LockstepStats()

    def report(self) -> Dict:
        """``stats`` as a JSON ready dict (``LockstepStats.as_dict``), with the settings."""
        return dict(self.stats.as_dict(), on_mismatch=self.on_mismatch, every=self.every)

    def check(self, step: int, tree) -> LockstepVerdict:
        """Digest ``tree`` on this rank, exchange the digests and vote.

        Args:
            step: a label for the check point (a step number).
            tree: the outputs to compare (see :func:`~truestar.live.leaves`).
        Returns:
            the :class:`LockstepVerdict` (equal on every rank), or None when ``every`` skips this step.
        Raises:
            TS2305: a difference, as on_mismatch says.
        """
        import torch
        import torch.distributed as dist

        if step % self.every:
            self.stats.skipped += 1
            return None
        t0 = time.perf_counter()
        lv = list(leaves(tree))
        paths = [p for p, _ in lv]
        mine = torch.cat([_leaf_digest(x).reshape(-1) for _, x in lv]) if lv else torch.zeros(0, dtype=torch.int64)
        tag = int.from_bytes(hashlib.sha256("|".join(paths).encode()).digest()[:7], "little")
        mine = torch.cat([mine, torch.tensor([tag], dtype=torch.int64)])
        backend = dist.get_backend(self.group)
        dev = torch.device("cuda", torch.cuda.current_device()) if backend == "nccl" else torch.device("cpu")
        mine = mine.to(dev)
        t1 = time.perf_counter()
        world = dist.get_world_size(self.group)
        bufs = [torch.empty_like(mine) for _ in range(world)]
        dist.all_gather(bufs, mine, group=self.group)
        digests = [b.cpu()[:-1] for b in bufs]
        tags = {int(b.cpu()[-1]) for b in bufs}
        if len(tags) > 1:
            v = LockstepVerdict(step, False, tuple((r,) for r in range(world)), (), tuple(range(world)), ("<structure>",))
        else:
            v = _vote(step, digests, paths)
        self.verdicts.append(v)
        t2 = time.perf_counter()
        st = self.stats
        st.checks += 1
        st.digest_seconds += t1 - t0
        st.exchange_seconds += t2 - t1
        if v.agree:
            return v
        st.mismatches += 1
        st.detections.append({"step": step, "odd": list(v.odd), "leaves": list(v.differing_leaves),
                              "seconds": t2 - t0})
        me = dist.get_rank(self.group)
        if self.on_mismatch == "vote" and v.majority:
            # every rank joins the creation of the majority's group (a collective); the majority goes
            # on in it, so its later checks do not wait for the lanes that left
            glob = [r if self.group is None else dist.get_global_rank(self.group, r) for r in v.majority]
            sub = dist.new_group(ranks=glob)
            if me in v.majority:
                self.group = sub
                return v
        raise LockstepMismatchError(
            f"[TS2305] lockstep step {step}: lanes {list(v.groups)} gave different digests "
            f"(leaves {list(v.differing_leaves)}); "
            + (f"rank(s) {list(v.odd)} disagree with the majority {list(v.majority)}" if v.majority
               else "no strict majority, every lane refuses"), v)
