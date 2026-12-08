"""Sampled training challenges: which recorded steps to replay, and the chance a bad step escapes.

A training journal (truestar.trainreplay) commits to every step: batch hash, learning rate, loss,
gradient norm and state hash. :func:`journal_head` chains those entries into one sha256, the
record's own hash. The challenge draws k of the N recorded steps from that hash (:func:`select`),
so the steps are fixed only once the whole record is, and the prover cannot know them while
recording. Replaying a Truestar step is exact (same bits or a mismatch), so a selected bad step is
caught with certainty and the only way to miss is to select no bad step:

* with replacement (k independent draws), a fraction s of the steps bad:
  P(miss) = (1 - s)^k (:func:`miss_with_replacement`);
* without replacement (k distinct steps), b bad steps among N:
  P(miss) = C(N - b, k) / C(N, k) (:func:`miss_without_replacement`), never above the first form
  for s = b / N.

:func:`steps_needed` gives the smallest k for a target miss probability. This module needs neither
torch nor a journal on disk; ``truestar.trainreplay.challenge`` replays the selected steps.

Grinding: a prover who can rerecord cheaply could retry until the draw avoids a bad step. The
bound holds per committed record; a verifier who wants it to hold against retries passes a
``nonce`` chosen after the commitment (or from a public beacon), mixed into every draw.
"""

from __future__ import annotations

import hashlib
import json
import math
from fractions import Fraction
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

CHALLENGE_SCHEMA = "truestar.trainchallenge/1"
_JOURNAL_DOMAIN = b"truestar.trainjournal/1\x00"
_SELECT_DOMAIN = b"truestar.trainchallenge/1 select\x00"


class ChallengeError(ValueError):
    """A challenge cannot be posed as asked (TS2127) or the journal changed after its commitment (TS2129).

    Args:
        code: the TS code, TS2127 or TS2129.
        message: what was refused and why.
    """

    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code


def journal_head(entries: Iterable[Dict[str, Any]]) -> str:
    """Chained sha256 of journal entries in step order: c0 = sha256("truestar.trainjournal/1\\0"),
    c(i+1) = sha256(c(i) || canonical JSON of entry i), with sorted keys and no spaces.

    Args:
        entries: the journal's per step entries (dicts with a ``step`` key), in any order.

    Returns:
        The head, 64 hex digits.

    Example:
        from truestar.attest import journal_head
        assert len(journal_head([{"step": 0, "state": "ab"}])) == 64
    """
    rows = sorted(entries, key=lambda e: e["step"])
    c = hashlib.sha256(_JOURNAL_DOMAIN).digest()
    for e in rows:
        c = hashlib.sha256(c + json.dumps(e, sort_keys=True, separators=(",", ":")).encode()).digest()
    return c.hex()


def _uniform(head: bytes, nonce: bytes, i: int, m: int) -> int:
    """A uniform integer in [0, m) from the hash stream, by rejection (no modulo bias)."""
    limit = (1 << 256) // m * m
    j = 0
    while True:
        x = int.from_bytes(hashlib.sha256(_SELECT_DOMAIN + head + nonce + i.to_bytes(8, "big")
                                          + j.to_bytes(4, "big")).digest(), "big")
        if x < limit:
            return x % m
        j += 1


def _head_bytes(head: str) -> bytes:
    try:
        b = bytes.fromhex(head)
    except (TypeError, ValueError):
        b = b""
    if len(b) != 32:
        raise ChallengeError("TS2127", "a journal head is 64 hex digits")
    return b


def select(head: str, steps: Sequence[int], k: int, replacement: bool = False, nonce: bytes = b"") -> List[int]:
    """The k challenged steps, drawn from the journal head (and a verifier's nonce).

    Without replacement: the first k places of a Fisher and Yates shuffle of the sorted steps
    driven by the hash stream (k distinct steps). With replacement: k independent uniform draws.

    Args:
        head: the journal head (:func:`journal_head`).
        steps: the recorded step numbers.
        k: how many to draw.
        replacement: draw with replacement.
        nonce: bytes mixed into every draw (empty: the selection is a function of the record alone).

    Returns:
        The selected steps in draw order.
    """
    hb = _head_bytes(head)
    pool = sorted(set(int(s) for s in steps))
    n = len(pool)
    if k < 0 or n == 0 or (not replacement and k > n):
        raise ChallengeError("TS2127", f"cannot draw {k} of {n} steps" + ("" if replacement else " without replacement"))
    if replacement:
        return [pool[_uniform(hb, nonce, i, n)] for i in range(k)]
    for i in range(k):
        j = i + _uniform(hb, nonce, i, n - i)
        pool[i], pool[j] = pool[j], pool[i]
    return pool[:k]


def miss_with_replacement(fraction: float, k: int) -> float:
    """P(no bad step among k independent draws) = (1 - s)^k for a fraction s of bad steps.

    Args:
        fraction: s, the fraction of bad steps, in [0, 1].
        k: draws.

    Returns:
        The miss probability.

    Example:
        from truestar.attest import miss_with_replacement
        assert miss_with_replacement(0.5, 3) == 0.125
    """
    if not 0.0 <= fraction <= 1.0 or k < 0:
        raise ChallengeError("TS2127", "the bad fraction must be in [0, 1] and k at least 0")
    return (1.0 - fraction) ** k


def miss_exact(n: int, bad: int, k: int) -> Fraction:
    """P(no bad step among k distinct steps of n, b of them bad) = C(n - b, k) / C(n, k), exactly.

    Args:
        n: recorded steps.
        bad: bad steps among them.
        k: distinct steps drawn.

    Returns:
        The miss probability as a fraction.
    """
    if not (0 <= bad <= n and 0 <= k <= n):
        raise ChallengeError("TS2127", f"need 0 <= bad <= n and 0 <= k <= n (n {n}, bad {bad}, k {k})")
    return Fraction(math.comb(n - bad, k), math.comb(n, k))


def miss_without_replacement(n: int, bad: int, k: int) -> float:
    """:func:`miss_exact` as a float.

    Args:
        n: recorded steps.
        bad: bad steps among them.
        k: distinct steps drawn.

    Returns:
        The miss probability.

    Example:
        from truestar.attest import miss_without_replacement
        assert miss_without_replacement(4, 1, 2) == 0.5
    """
    return float(miss_exact(n, bad, k))


def bad_steps(fraction: float, n: int) -> int:
    """The bad step count a fraction stands for: the smallest b >= 1 with b / n >= fraction.

    Args:
        fraction: s in (0, 1].
        n: recorded steps.

    Returns:
        b.
    """
    if not 0.0 < fraction <= 1.0 or n < 1:
        raise ChallengeError("TS2127", "the bad fraction must be in (0, 1] and n at least 1")
    return max(1, min(n, math.ceil(round(fraction * n, 9))))


def steps_needed(target: float, n: Optional[int] = None, bad: Optional[int] = None,
                 fraction: Optional[float] = None, replacement: bool = False) -> int:
    """Smallest k whose miss probability is at most ``target``.

    Args:
        target: the miss probability to reach, in (0, 1).
        n: recorded steps (needed without replacement).
        bad: bad steps assumed (or give ``fraction``).
        fraction: fraction of bad steps assumed (with n, b = :func:`bad_steps`).
        replacement: with replacement: k = ceil(log(target) / log(1 - s)).

    Returns:
        k.

    Example:
        from truestar.attest import steps_needed
        assert steps_needed(0.05, fraction=0.1, replacement=True) == 29
    """
    if not 0.0 < target < 1.0:
        raise ChallengeError("TS2127", "the target miss probability must be in (0, 1)")
    if replacement:
        s = fraction if fraction is not None else (bad / n if bad is not None and n else None)
        if s is None or not 0.0 < s <= 1.0:
            raise ChallengeError("TS2127", "with replacement give a bad fraction in (0, 1] (or bad and n)")
        if s == 1.0:
            return 1
        k = max(1, math.ceil(math.log(target) / math.log1p(-s)))
        while k > 1 and (1.0 - s) ** (k - 1) <= target:     # float log rounding: step down to the smallest k
            k -= 1
        while (1.0 - s) ** k > target:
            k += 1
        return k
    if n is None or n < 1:
        raise ChallengeError("TS2127", "without replacement give n, the recorded step count")
    b = bad if bad is not None else (bad_steps(fraction, n) if fraction is not None else None)
    if b is None or not 1 <= b <= n:
        raise ChallengeError("TS2127", "give bad (1 to n) or a bad fraction in (0, 1]")
    t = Fraction(target)
    for k in range(n + 1):
        if miss_exact(n, b, k) <= t:
            return k
    return n  # unreachable: C(n - b, n) = 0 for b >= 1


def ranges(steps: Iterable[int]) -> List[Tuple[int, int]]:
    """Sorted steps as half open [start, end) runs.

    Args:
        steps: step numbers.

    Returns:
        The runs.

    Example:
        from truestar.attest.challenge import ranges
        assert ranges([0, 1, 2, 5]) == [(0, 3), (5, 6)]
    """
    out: List[Tuple[int, int]] = []
    for s in sorted(set(steps)):
        if out and out[-1][1] == s:
            out[-1] = (out[-1][0], s + 1)
        else:
            out.append((s, s + 1))
    return out


def report_doc(head: str, steps: Sequence[int], k: int, replacement: bool, nonce: bytes, selected: Sequence[int],
               results: Sequence[Dict[str, Any]], fraction: float, branch: str = "main") -> Dict[str, Any]:
    """The challenge report document (schema ``truestar.trainchallenge/1``), the predicate an
    attestation of a challenge carries.

    Args:
        head: the journal head the selection came from.
        steps: the recorded steps.
        k: draws.
        replacement: drawn with replacement.
        nonce: the verifier's nonce (empty for none).
        selected: the draw.
        results: per replayed step ``{"step", "ok", "detail"}``.
        fraction: the bad fraction the stated miss probability assumes.
        branch: the journal's branch.

    Returns:
        The document.
    """
    n = len(set(steps))
    b = bad_steps(fraction, n)
    kk = min(len(set(selected)), n)
    return {"schema": CHALLENGE_SCHEMA, "branch": branch, "journal_head": head, "nonce": nonce.hex(),
            "recorded": [list(r) for r in ranges(steps)], "recorded_steps": n, "k": k, "replacement": replacement,
            "selected": list(selected), "results": list(results),
            "passed": all(r["ok"] for r in results), "failed_steps": [r["step"] for r in results if not r["ok"]],
            "bad_fraction": fraction, "bad_steps_assumed": b,
            "miss_probability": (miss_with_replacement(b / n, k) if replacement
                                 else miss_without_replacement(n, b, kk)),
            "miss_probability_with_replacement": miss_with_replacement(b / n, k)}


def check_report(doc: Dict[str, Any]) -> Optional[str]:
    """Why a challenge report is not what its own head and parameters give, or None.

    Recomputes the selection from the journal head, nonce, recorded steps and k, the stated miss
    probabilities, and the verdict from the per step results: a prover cannot pick easy steps or
    state a smaller miss probability than the draw has.

    A report made by the trust weighted sampler (``sampling.mode`` ``trust``,
    :mod:`truestar.attest.trust`) is recomputed from its ledger and beacon instead.

    Args:
        doc: a challenge report document.

    Returns:
        A reason string, or None when the report is consistent.
    """
    smp = doc.get("sampling") if isinstance(doc, dict) else None
    if smp is not None:
        if not isinstance(smp, dict) or smp.get("mode") != "trust":
            return f"the challenge's sampling mode {smp.get('mode') if isinstance(smp, dict) else smp!r} is not known"
        from .trust import check_trust_report
        return check_trust_report(doc)
    try:
        steps = [s for a, b in doc["recorded"] for s in range(int(a), int(b))]
        sel = select(doc["journal_head"], steps, int(doc["k"]), bool(doc["replacement"]),
                     bytes.fromhex(doc.get("nonce") or ""))
        want = report_doc(doc["journal_head"], steps, int(doc["k"]), bool(doc["replacement"]),
                          bytes.fromhex(doc.get("nonce") or ""), sel, doc["results"], float(doc["bad_fraction"]),
                          doc.get("branch", "main"))
    except (KeyError, TypeError, ValueError) as e:
        return f"the challenge report is malformed: {e}"
    if list(doc["selected"]) != sel:
        return "the challenge's selected steps are not the ones its journal head draws"
    if sorted(r["step"] for r in doc["results"]) != sorted(set(sel)):
        return "the challenge's results are not one per selected step"
    for f in ("passed", "failed_steps", "bad_steps_assumed", "miss_probability", "miss_probability_with_replacement",
              "recorded_steps"):
        if doc.get(f) != want[f]:
            return f"the challenge's {f} is {doc.get(f)!r}, its own parameters give {want[f]!r}"
    return None
