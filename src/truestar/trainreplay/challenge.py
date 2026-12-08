"""Sampled training challenges on a recorded run (docs/ATTEST.md).

    from truestar.trainreplay import TrainReplay
    from truestar.trainreplay.challenge import challenge, head
    committed = head(tm)                            # the prover publishes this (or an attestation of it)
    rep = challenge(tm, target_miss=0.01, bad_fraction=0.2, committed_head=committed)
    rep.passed, rep.selected, rep.miss_probability

The steps come from the journal's chained hash (truestar.attest.challenge), each is replayed from
the snapshot before it and must give its recorded loss, gradient norm and state bits. With
``snapshot_every=1`` every selected step is checked on its own and the stated miss probability is
exact for b bad steps; with sparser snapshots the rewind to a selected step replays and checks the
steps before it too, so more steps are checked and the stated probability is an upper bound.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from ..attest.challenge import ChallengeError, journal_head, report_doc, select, steps_needed
from .machine import ReplayMismatch, TrainReplay


def head(tm: TrainReplay) -> str:
    """The chained sha256 of a branch's journal (its ``log.jsonl`` entries in step order).

    Args:
        tm: the recorder.

    Returns:
        64 hex digits.
    """
    return journal_head(tm.log.values())


@dataclass
class ChallengeReport:
    """Result of :func:`challenge`: ``doc`` is the report document (``to_dict``), the predicate of
    a ``trainchallenge`` attestation.

    Args:
        doc: the report document, as :func:`challenge` writes it.
    """

    doc: Dict[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        """True when every selected step replayed to its recorded bits."""
        return bool(self.doc["passed"])

    @property
    def selected(self) -> List[int]:
        """The selected steps in draw order."""
        return list(self.doc["selected"])

    @property
    def failed_steps(self) -> List[int]:
        """Selected steps that did not replay."""
        return list(self.doc["failed_steps"])

    @property
    def miss_probability(self) -> float:
        """The chance this draw selects none of ``bad_steps_assumed`` bad steps."""
        return float(self.doc["miss_probability"])

    def to_dict(self) -> Dict[str, Any]:
        """The report document."""
        return dict(self.doc)

    def text(self) -> str:
        """Readable summary."""
        d = self.doc
        lines = [f"challenge: {len(set(d['selected']))} of {d['recorded_steps']} steps replayed "
                 f"(journal {d['journal_head'][:16]}...): " + ("PASSED" if d["passed"] else
                                                              f"FAILED at steps {d['failed_steps']}"),
                 f"  miss probability {d['miss_probability']:.3g} if {d['bad_steps_assumed']} steps "
                 f"({d['bad_fraction']:.3g} of the run) were wrong"]
        lines += [f"  step {r['step']}: {r['detail']}" for r in d["results"] if not r["ok"]]
        return "\n".join(lines)


def challenge(tm: TrainReplay, k: Optional[int] = None, target_miss: Optional[float] = None,
              bad_fraction: float = 0.05, replacement: bool = False, nonce: bytes = b"",
              committed_head: Optional[str] = None, executor: Any = None, trust: Any = None,
              step_keys: Any = None, beacon: Optional[str] = None) -> ChallengeReport:
    """Replay k steps of a recorded run, chosen from its journal's own hash.

    Args:
        tm: the recorder of the run (its trainer runs the replays).
        k: steps to draw; default the smallest k for ``target_miss`` (:func:`steps_needed`).
        target_miss: the miss probability to reach when ``k`` is not given.
        bad_fraction: the fraction of wrong steps the stated miss probability assumes.
        replacement: draw with replacement (P(miss) = (1 - s)^k) instead of k distinct steps.
        nonce: verifier bytes mixed into the draw, chosen after the commitment (against retries).
        committed_head: the head the prover published; a journal whose head differs is refused
            (TS2129) before anything is replayed.
        executor: replay on this executor (another device); default the trainer's own.
        trust: opt in: a :class:`truestar.attest.trust.TrustLedger`; every step is then replayed at its
            key's rate (``k``, ``target_miss`` and ``replacement`` are not used) and the report states
            the worst case miss probability over those rates.
        step_keys: with ``trust``: ``{step: trust key}``, a function of the step, or one key for every
            step (:func:`truestar.attest.trust.trust_key`).
        beacon: with ``trust``: a public beacon value ``drand:ROUND:HEX`` or ``nist:PULSE:HEX`` mixed
            into the draw and recorded.

    Returns:
        The :class:`ChallengeReport`. The trainer is left as it was.
    """
    steps = sorted(tm.log)
    if not steps:
        raise ChallengeError("TS2127", f"branch {tm.name!r} has no recorded step to challenge")
    h = head(tm)
    if committed_head is not None and committed_head.lower() != h:
        raise ChallengeError("TS2129", f"the journal's head is {h[:16]}..., the committed head is "
                                       f"{committed_head[:16]}...: the record changed after it was committed")
    keys = None
    if trust is not None:
        from ..attest.trust import select_trust
        if step_keys is None:
            raise ChallengeError("TS2127", "a trust weighted challenge needs step_keys")
        keys = ({s: step_keys for s in steps} if isinstance(step_keys, str) else
                {s: step_keys(s) for s in steps} if callable(step_keys) else {s: step_keys[s] for s in steps})
        sel, _ = select_trust(h, keys, trust, nonce, beacon)
    else:
        if beacon is not None:
            raise ChallengeError("TS2127", "a beacon is taken with trust weighted sampling; pass its value as nonce "
                                           "for a uniform draw")
        if k is None:
            if target_miss is None:
                raise ChallengeError("TS2127", "give k or target_miss")
            k = steps_needed(target_miss, n=len(steps), fraction=bad_fraction, replacement=replacement)
        sel = select(h, steps, int(k), replacement, nonce)
    results = []
    for s in sorted(set(sel)):
        def go(s=s):
            tm._use_executor(executor)
            try:
                tm.rewind(s)
            except ReplayMismatch as e:
                return False, f"the rewind to step {s} stopped at step {e.step}: {e}"
            why = tm._check(s, tm._replay_step(s))
            return (why is None), (why or "replayed to its recorded bits")
        ok, detail = tm._with_saved(go)
        results.append({"step": s, "ok": ok, "detail": detail, **({} if ok else {"code": "TS2126"})})
    if keys is not None:
        from ..attest.trust import trust_report_doc
        return ChallengeReport(trust_report_doc(h, keys, trust, nonce, beacon, sel, results, bad_fraction, tm.name))
    return ChallengeReport(report_doc(h, steps, int(k), replacement, nonce, sel, results, bad_fraction, tm.name))
