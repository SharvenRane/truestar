"""The recorder: content addressed batches, delta compressed snapshots, a per step log of
exact bits, and the operations rewind, replay, audit, branch and diff (see the package docstring)."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import warnings
import zlib
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch

from ..train import checkpoint as ckpt


AT_REST = "[at rest]"  # tag of an at rest finding in a replay mismatch


def _copy_trainer(tr):
    """A copy of a Trainer for a branch: its log stream (sys.stdout, a file) is shared, not copied
    (deepcopy of a TextIOWrapper fails)."""
    return copy.deepcopy(tr, memo={id(tr.stream): tr.stream})


class ReplayMismatch(RuntimeError):
    """A replayed step did not reproduce its recorded bits (raised by :meth:`TrainReplay.rewind`).

    Args:
        message: the error text.
        step: the step that did not reproduce (-1 for a corrupted file or blob on disk), kept as ``.step``.
    Attributes:
        code: TS2260.
    """

    code = "TS2260"

    def __init__(self, message: str, step: int):
        super().__init__(message)
        self.step = step


def _bytes_of(t: torch.Tensor) -> bytes:
    t = t.detach().contiguous().cpu()
    return t.reshape(-1).view(torch.uint8).numpy().tobytes() if t.numel() else b""


def _planes(raw: bytes, itemsize: int) -> bytes:
    """Byte planes: byte j of every element together (sign and exponent bytes, which change little
    from step to step, end up in long compressible runs)."""
    if itemsize <= 1 or not raw:
        return raw
    return np.frombuffer(raw, np.uint8).reshape(-1, itemsize).T.tobytes()


def _unplanes(data: bytes, itemsize: int) -> bytes:
    if itemsize <= 1 or not data:
        return data
    return np.frombuffer(data, np.uint8).reshape(itemsize, -1).T.tobytes()


def state_sha(trainer) -> str:
    """sha256 over the trainer's carried tensors (params and optimizer state), names, dtypes, shapes
    and bytes, plus the step count.

    Args:
        trainer: a ``truestar.train.Trainer``.

    Returns:
        The hex digest.
    """
    h = hashlib.sha256(str(trainer.step_count).encode())
    for n in trainer.step_def.carried:
        t = trainer.state[n]
        h.update(f"{n}{t.dtype}{tuple(t.shape)}".encode())
        h.update(_bytes_of(t))
    return h.hexdigest()


class _Blobs:
    def __init__(self, root: str):
        self.root = os.path.join(root, "blobs")
        os.makedirs(self.root, exist_ok=True)
        self.written = 0  # compressed bytes written by this process

    def _path(self, sha: str) -> str:
        return os.path.join(self.root, sha[:2], sha + ".z")

    def put(self, data: bytes) -> str:
        sha = hashlib.sha256(data).hexdigest()
        p = self._path(sha)
        if not os.path.exists(p):
            os.makedirs(os.path.dirname(p), exist_ok=True)
            z = zlib.compress(data, 6)
            tmp = p + ".tmp"
            with open(tmp, "wb") as f:
                f.write(z)
            os.replace(tmp, p)
            self.written += len(z)
        return sha

    def get(self, sha: str) -> bytes:
        with open(self._path(sha), "rb") as f:
            data = zlib.decompress(f.read())
        if hashlib.sha256(data).hexdigest() != sha:
            raise ReplayMismatch(f"trainreplay: stored blob {sha[:12]} is corrupted on disk", -1)
        return data


@dataclass
class ReplayReport:
    """``checked``: steps replayed; ``mismatches``: (step, what differed) per segment between two
    snapshots (a recorded fault is localized to its segment); ``ok``: no mismatch.

    Args:
        checked: the number of steps replayed.
        mismatches: (step, what differed) per mismatching segment.
        recorded: the number of recorded steps in the replayed range, or None.
    """

    checked: int
    mismatches: List[Tuple[int, str]] = field(default_factory=list)
    recorded: Optional[int] = None

    @property
    def ok(self) -> bool:
        """True when every replayed step reproduced its recorded bits."""
        return not self.mismatches

    def text(self) -> str:
        """One line per mismatch."""
        of = f" of {self.recorded} recorded" if self.recorded is not None else ""
        if self.ok and (self.recorded is None or self.checked == self.recorded):
            return f"replay: {self.checked}{of} steps, every one reproduced its recorded bits"
        if self.ok:
            return f"replay: {self.checked}{of} steps replayed (the others have no snapshot before them), all reproduced"
        return "\n".join([f"replay: {self.checked} steps, {len(self.mismatches)} mismatch(es)"]
                         + [f"  step {s}: {w}" for s, w in self.mismatches])


@dataclass
class AuditReport:
    """Silent data corruption audit: for each mismatching step, ``verdict`` is ``recorded`` (two
    replays agree with each other and not with the log: the recorded run computed this step wrong,
    or the code or environment changed), ``replay`` (the two replays disagree: the machine replaying
    is faulty now), ``transient`` (a second look reproduces the log) or ``at_rest`` (the state changed
    between a step and the next snapshot).

    Args:
        replay: the ReplayReport of the full replay.
        findings: one dict per mismatch, with keys ``step``, ``verdict`` and ``detail``.
    """

    replay: ReplayReport
    findings: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """True when nothing was found."""
        return not self.findings

    def text(self) -> str:
        """Readable summary."""
        if self.ok:
            return self.replay.text()
        return "\n".join([self.replay.text()] + [f"  step {f['step']}: {f['verdict']}: {f['detail']}"
                                                  for f in self.findings])


@dataclass
class Divergence:
    """First difference between two branches. ``step``: first step whose resulting state differs
    (None: none in the common steps); ``inputs``: program inputs that differ at that step;
    ``first_op``: the first program node whose result bits differ (op, value, source);
    ``tensors``: carried tensors that differ after the step, with their largest absolute change.

    Args:
        step: the first divergent step, or None.
        common_steps: the number of steps both branches recorded.
        inputs: names of the program inputs that differ at that step.
        first_op: dict with ``op``, ``value`` and ``source`` of the first differing node, or None.
        tensors: (name, largest absolute difference) per carried tensor that differs after the step
            (nan for a non float tensor).
    """

    step: Optional[int]
    common_steps: int
    inputs: List[str] = field(default_factory=list)
    first_op: Optional[Dict[str, Any]] = None
    tensors: List[Tuple[str, float]] = field(default_factory=list)

    def text(self) -> str:
        """Readable summary."""
        if self.step is None:
            return f"diff: the {self.common_steps} common steps are bit identical"
        s = [f"diff: first divergent step {self.step} (of {self.common_steps} common)"]
        if self.inputs:
            s.append("  inputs that differ: " + ", ".join(self.inputs))
        if self.first_op:
            o = self.first_op
            s.append(f"  first divergent op: %{o['value']} = {o['op']}" + (f"  at {o['source']}" if o.get("source") else ""))
        if self.tensors:
            s.append("  state after the step differs in: " + ", ".join(f"{n} (max |d| {d:.3g})" for n, d in self.tensors[:8]))
        return "\n".join(s)


class TrainReplay:
    """Record a Truestar training run so any step can be rewound to, replayed exactly or branched.

    Args:
        trainer: a ``truestar.train.Trainer``.
        root: directory for this run (blobs shared by every branch).
        branch: this branch's name (default "main").
        snapshot_every: steps between snapshots; a rewind replays at most this many steps.
        full_every: every this many snapshots one is stored whole; the others as a byte XOR
            against the previous snapshot. Both are split into byte planes and compressed: the
            sign and exponent planes barely change, the low mantissa planes do not compress.
    """

    def __init__(self, trainer, root: str, branch: str = "main", snapshot_every: int = 10, full_every: int = 8,
                 _parent: Optional[Tuple[str, int]] = None):
        self.trainer = trainer
        self.root = root
        self.name = branch
        self.dir = os.path.join(root, "branches", branch)
        os.makedirs(self.dir, exist_ok=True)
        self.blobs = _Blobs(root)
        self.snapshot_every = int(snapshot_every)
        self.full_every = int(full_every)
        self.log: Dict[int, Dict[str, Any]] = {}
        self.snaps: Dict[int, Dict[str, Any]] = {}
        self.prefix: Dict[int, Dict[str, Any]] = {}
        self._rewound_to: Optional[int] = None
        meta_path = os.path.join(self.dir, "meta.json")
        if os.path.exists(meta_path):
            with open(meta_path) as f:
                meta = json.load(f)
            self.parent = tuple(meta["parent"]) if meta.get("parent") else None
            self.snapshot_every = int(meta.get("snapshot_every", self.snapshot_every))
            self._load_lines()
        else:
            self.parent = _parent
            with open(meta_path, "w") as f:
                json.dump({"branch": branch, "parent": list(_parent) if _parent else None,
                           "snapshot_every": snapshot_every}, f)
        self.full_bytes = 0
        self.delta_bytes = 0

    # ------------------------------------------------------------------ storage
    def _load_lines(self) -> None:
        self.torn: List[str] = []
        for fn, dst in (("log.jsonl", self.log), ("snaps.jsonl", self.snaps), ("prefix.jsonl", self.prefix)):
            p = os.path.join(self.dir, fn)
            if not os.path.exists(p):
                continue
            with open(p) as f:
                lines = [ln for ln in f.read().split("\n") if ln.strip()]
            for n, line in enumerate(lines):
                try:
                    d = json.loads(line)
                except json.JSONDecodeError:
                    if n == len(lines) - 1:
                        # a crash in the middle of an append leaves a torn final line: drop it (the
                        # step it described is not recorded) and rewrite the file without it
                        warnings.warn(f"trainreplay: {fn} of branch {self.name!r} ends in a torn line (a crash "
                                      "while recording?); it was dropped", RuntimeWarning, stacklevel=3)
                        self.torn.append(fn)
                        tmp = p + ".tmp"
                        with open(tmp, "w") as f:
                            f.write("".join(x + "\n" for x in lines[:-1]))
                        os.replace(tmp, p)
                        break
                    raise ReplayMismatch(f"trainreplay: {fn} of branch {self.name!r} is corrupt at line {n + 1} "
                                         "(not the last line, so not a torn append)", -1) from None
                dst[d["step"]] = d

    def _append(self, fn: str, d: Dict[str, Any]) -> None:
        with open(os.path.join(self.dir, fn), "a") as f:
            f.write(json.dumps(d, sort_keys=True) + "\n")

    def _snapshot(self) -> None:
        k = self.trainer.step_count
        tensors, meta = ckpt.loads(self.trainer.checkpoint_bytes())
        prev = max((s for s in self.snaps if s < k), default=None)
        chain = 0 if prev is None else self.snaps[prev]["chain"] + 1
        full = prev is None or chain >= self.full_every
        rec: Dict[str, Any] = {"step": k, "meta": self.blobs.put(json.dumps(meta, sort_keys=True).encode()),
                               "base": None if full else prev, "chain": 0 if full else chain,
                               "tensors": {}, "state": state_sha(self.trainer)}
        base = None if full else self._tensors_at(prev)
        before = self.blobs.written
        for n, t in tensors.items():
            raw = _bytes_of(t)
            isz = t.element_size()
            if base is not None and n in base and base[n].dtype == t.dtype and base[n].shape == t.shape:
                x = np.bitwise_xor(np.frombuffer(raw, np.uint8), np.frombuffer(_bytes_of(base[n]), np.uint8))
                rec["tensors"][n] = {"xor": self.blobs.put(_planes(x.tobytes(), isz)), "dtype": str(t.dtype),
                                     "shape": list(t.shape)}
            else:
                rec["tensors"][n] = {"raw": self.blobs.put(_planes(raw, isz)), "dtype": str(t.dtype),
                                     "shape": list(t.shape)}
        written = self.blobs.written - before
        if full:
            self.full_bytes += written
        else:
            self.delta_bytes += written
        rec["stored_bytes"] = written
        self.snaps[k] = rec
        self._append("snaps.jsonl", rec)

    def _tensors_at(self, k: int) -> Dict[str, torch.Tensor]:
        rec = self.snaps[k]
        base = self._tensors_at(rec["base"]) if rec["base"] is not None else None
        out = {}
        for n, d in rec["tensors"].items():
            dt = getattr(torch, d["dtype"].replace("torch.", ""))
            isz = torch.empty(0, dtype=dt).element_size()
            if "raw" in d:
                raw = _unplanes(self.blobs.get(d["raw"]), isz)
            else:
                x = np.frombuffer(_unplanes(self.blobs.get(d["xor"]), isz), np.uint8)
                raw = np.bitwise_xor(x, np.frombuffer(_bytes_of(base[n]), np.uint8)).tobytes()
            t = torch.frombuffer(bytearray(raw), dtype=torch.uint8) if raw else torch.empty(0, dtype=torch.uint8)
            out[n] = t.view(dt).reshape(d["shape"]).clone()
        return out

    def _at_rest(self, k: int) -> Optional[str]:
        """Why snapshot ``k`` is not the state the log recorded after step k - 1, or None. The
        state can change at rest between a step and the next snapshot (memory corruption, a stray
        write); replaying only from snapshots would never see it."""
        prev = self.log.get(k - 1)
        if k > 0 and prev is not None and self.snaps[k]["state"] != prev["state"]:
            return (f"{AT_REST} the state changed at rest after step {k - 1}: snapshot {k} differs from the "
                    f"state recorded after step {k - 1}")
        return None

    def _restore_unchecked(self, k: int) -> None:
        tensors = self._tensors_at(k)
        meta = json.loads(self.blobs.get(self.snaps[k]["meta"]))
        self.trainer.load(ckpt.dumps(tensors, meta))
        if state_sha(self.trainer) != self.snaps[k]["state"]:
            raise ReplayMismatch(f"trainreplay: snapshot at step {k} does not restore its recorded state", k)

    def _restore(self, k: int) -> None:
        tensors = self._tensors_at(k)
        meta = json.loads(self.blobs.get(self.snaps[k]["meta"]))
        self.trainer.load(ckpt.dumps(tensors, meta))
        if state_sha(self.trainer) != self.snaps[k]["state"]:
            raise ReplayMismatch(f"trainreplay: snapshot at step {k} does not restore its recorded state", k)
        why = self._at_rest(k)
        if why:
            raise ReplayMismatch(f"trainreplay: {why}", k - 1)

    def _batch(self, k: int) -> Tuple[torch.Tensor, ...]:
        e = self._entry(k)
        tensors, meta = ckpt.loads(self.blobs.get(e["batch"]))
        return tuple(tensors[f"b{i}"] for i in range(meta["n"]))

    def _entry(self, k: int) -> Dict[str, Any]:
        if k in self.log:
            return self.log[k]
        if k in self.prefix:
            # a branch's steps before its cut are a copy taken when it was cut: rewinding and
            # re-recording the parent later never rewrites the branch's history
            return self.prefix[k]
        raise KeyError(f"trainreplay: branch {self.name!r} has no step {k}")

    # ------------------------------------------------------------------ recording
    def step(self, *batch: torch.Tensor):
        """Run one training step through the trainer and record it. Returns its StepResult.

        Raises ValueError when this branch already holds steps from the trainer's step on and the
        trainer was not rewound there.

        Args:
            *batch: the step's batch tensors, passed to ``trainer.train_step``; stored on the CPU.
        """
        k = self.trainer.step_count
        if any(s >= k for s in self.log) or any(s > k for s in self.snaps):
            if self._rewound_to != k:
                last = max(self.log) + 1 if self.log else 0
                raise ValueError(f"[TS023] trainreplay: branch {self.name!r} already holds steps from {k} on and the "
                                 f"trainer was not rewound to {k} here; call resume() to continue after step {last - 1}, "
                                 f"rewind({k}) to replace the steps from {k} on, or branch() to keep both")
            # recording right after rewind(k) starts a new timeline on this branch: drop the old
            # one past k (branches cut from it keep their own copy)
            self._truncate(k)
        self._rewound_to = None
        if (k % self.snapshot_every == 0 or not self.snaps) and k not in self.snaps:
            self._snapshot()
        data = ckpt.dumps({f"b{i}": t.detach().contiguous().cpu() for i, t in enumerate(batch)}, {"n": len(batch)})
        bsha = self.blobs.put(data)
        r = self.trainer.train_step(*batch)
        e = {"step": k, "batch": bsha, "lr": float(r.lr).hex(), "loss": float(r.loss).hex(),
             "grad_norm": float(r.grad_norm).hex(), "state": state_sha(self.trainer)}
        self.log[k] = e
        self._append("log.jsonl", e)
        return r

    def _truncate(self, k: int) -> None:
        self.log = {s: e for s, e in self.log.items() if s < k}
        self.snaps = {s: e for s, e in self.snaps.items() if s <= k}
        for fn, src in (("log.jsonl", self.log), ("snaps.jsonl", self.snaps)):
            tmp = os.path.join(self.dir, fn + ".tmp")
            with open(tmp, "w") as f:
                for s_ in sorted(src):
                    f.write(json.dumps(src[s_], sort_keys=True) + "\n")
            os.replace(tmp, os.path.join(self.dir, fn))

    def batches(self, start: int, end: int) -> Iterator[Tuple[torch.Tensor, ...]]:
        """The recorded batches of steps ``start`` to ``end - 1``.

        Args:
            start: the first step.
            end: one past the last step. A step not recorded raises KeyError.
        """
        for k in range(start, end):
            yield self._batch(k)

    @property
    def steps(self) -> List[int]:
        """Steps recorded on this branch."""
        return sorted(self.log)

    # ------------------------------------------------------------------ rewind and replay
    def _check(self, k: int, r) -> Optional[str]:
        e = self.log[k]
        if float(r.loss).hex() != e["loss"]:
            return f"loss {float(r.loss)!r} != recorded {float.fromhex(e['loss'])!r}"
        if float(r.grad_norm).hex() != e["grad_norm"]:
            return f"grad norm {float(r.grad_norm)!r} != recorded {float.fromhex(e['grad_norm'])!r}"
        if state_sha(self.trainer) != e["state"]:
            return "parameters or optimizer state differ from the recorded bits"
        return None

    def _replay_step(self, k: int):
        return self.trainer.train_step(*self._batch(k))

    def rewind(self, step: int, check_at_rest: bool = True) -> None:
        """Put the trainer exactly at the start of ``step``: restore the nearest snapshot at or
        before it and replay the recorded steps up to it, checking every replayed step's bits.
        Raises :class:`ReplayMismatch` naming the first step that does not reproduce. Recording
        right after a rewind replaces this branch's steps from ``step`` on.

        Args:
            step: the step to stand at the start of. KeyError when no snapshot is at or before it.
            check_at_rest: also raise when the restored snapshot differs from the state the log
                recorded after the step before it.
        """
        base = max((s for s in self.snaps if s <= step), default=None)
        if base is None:
            raise KeyError(f"trainreplay: no snapshot at or before step {step} on branch {self.name!r}")
        (self._restore if check_at_rest else self._restore_unchecked)(base)
        for k in range(base, step):
            why = self._check(k, self._replay_step(k))
            if why:
                raise ReplayMismatch(f"trainreplay: step {k} did not replay exactly: {why}", k)
        self.trainer.history = [h for h in self.trainer.history if h.get("step", -1) < step]
        self._rewound_to = step

    def resume(self) -> None:
        """Put the trainer after the last recorded step (replayed and checked), so recording
        continues the run: the way to append after reopening a recording."""
        self.rewind(max(self.log) + 1 if self.log else 0)
        self._rewound_to = None

    def _with_saved(self, fn):
        saved = self.trainer.checkpoint_bytes()
        run = self.trainer._run
        rewound = self._rewound_to
        try:
            return fn()
        finally:
            self.trainer._run = run
            self.trainer.load(saved)
            self._rewound_to = rewound

    def _use_executor(self, executor) -> None:
        if executor is not None:
            from ..train.trainer import _prepare
            self.trainer._run = _prepare(executor, self.trainer.step_def.program)

    def replay(self, start: int = 0, end: Optional[int] = None, executor: Any = None) -> ReplayReport:
        """Rerun the recorded steps ``start`` to ``end - 1`` (default all) from the snapshots and
        compare loss, gradient norm and state bits with the log. Each segment between snapshots is
        replayed from its own snapshot, so a fault is localized to its segment and later segments
        are still checked. ``executor``: replay on another executor (another device). The trainer
        is left as it was.

        Args:
            start: the first step to check.
            end: one past the last step to check; None means every recorded step.
            executor: the executor to replay on; None keeps the trainer's own.
        """
        end = max(self.log) + 1 if end is None else end

        def go():
            self._use_executor(executor)
            rep = ReplayReport(0, recorded=len([k for k in self.log if start <= k < end]))
            snaps = sorted(s for s in self.snaps if s < end)
            for i, s in enumerate(snaps):
                stop = min(end, snaps[i + 1] if i + 1 < len(snaps) else end)
                if stop <= start:
                    continue
                why = self._at_rest(s)
                if why and s - 1 >= start:
                    rep.mismatches.append((s - 1, why))
                self._restore_unchecked(s)
                for k in range(s, stop):
                    if k not in self.log:
                        break
                    why = self._check(k, self._replay_step(k))
                    if k >= start:
                        rep.checked += 1
                    if why:
                        if k >= start:
                            rep.mismatches.append((k, why))
                        break
            return rep
        return self._with_saved(go)

    def audit(self, executor: Any = None) -> AuditReport:
        """Silent data corruption audit: :meth:`replay` everything, then replay each mismatching
        step twice more from its exact recorded input state to classify it (see AuditReport).

        Args:
            executor: the executor to replay on; None keeps the trainer's own.
        """
        rep = self.replay(executor=executor)
        findings = []

        def classify(k, why):
            def go():
                self._use_executor(executor)
                self.rewind(k, check_at_rest=False)
                saved = self.trainer.checkpoint_bytes()
                a = self._replay_step(k)
                sa = state_sha(self.trainer)
                wa = self._check(k, a)
                self.trainer.load(saved)
                b = self._replay_step(k)
                sb = state_sha(self.trainer)
                if wa is None:
                    return "transient", f"first replay: {why}; a second replay reproduced the log"
                if sa == sb and float(a.loss).hex() == float(b.loss).hex():
                    return "recorded", (f"two replays agree with each other and not with the log ({wa}): "
                                        "the recorded run computed this step wrong, or the code or environment "
                                        "changed, or this host repeats a fault: replay on another host to tell")
                return "replay", "two replays of the same inputs disagree: the replaying machine is faulty now"
            return self._with_saved(go)
        for k, why in rep.mismatches:
            if why.startswith(AT_REST):
                findings.append({"step": k, "verdict": "at_rest", "detail": why})
                continue
            try:
                verdict, detail = classify(k, why)
            except ReplayMismatch as e:
                verdict, detail = "replay", f"could not reach the step's input state: {e}"
            findings.append({"step": k, "verdict": verdict, "detail": detail})
        return AuditReport(rep, findings)

    # ------------------------------------------------------------------ branches
    def branch(self, name: str, at_step: int, trainer=None) -> "TrainReplay":
        """A new branch that starts from this branch's exact state at the start of ``at_step``.
        ``trainer``: the trainer the branch runs (another learning rate schedule, another executor);
        default a deep copy of this one. It must run the same step program.

        Args:
            name: the new branch's name; an existing name raises ValueError.
            at_step: the step the branch starts at.
            trainer: the trainer the branch runs, or None for a deep copy of this one.
        """
        tr = trainer if trainer is not None else _copy_trainer(self.trainer)

        def go():
            self.rewind(at_step)
            return self.trainer.checkpoint_bytes()
        data = self._with_saved(go)
        tr.load(data)
        if os.path.exists(os.path.join(self.root, "branches", name, "meta.json")):
            raise ValueError(f"[TS023] trainreplay: branch {name!r} exists: branches are immutable, pick a new name")
        b = TrainReplay(tr, self.root, name, self.snapshot_every, self.full_every, _parent=(self.name, at_step))
        for k in range(at_step):
            e = self._entry(k)
            b.prefix[k] = e
            b._append("prefix.jsonl", e)
        b._snapshot()
        return b

    def inputs_at(self, k: int) -> Optional[List[torch.Tensor]]:
        """The exact program inputs of step ``k`` on this branch (batch, learning rate, carried state),
        or None for a step before the branch's cut (the branch holds no state there).

        Args:
            k: the step.
        """
        def go():
            self.rewind(k)
            batch = self._batch(k)
            return [t.clone() for t in self.trainer._inputs(batch, self.trainer.lr_at(k))]
        if self.parent is not None and k < self.parent[1]:
            return None
        return self._with_saved(go)


def diff(a: TrainReplay, b: TrainReplay) -> Divergence:
    """First divergence between two branches of one run: the first common step whose recorded state
    differs, the program inputs that differ there, the first program node whose result bits differ
    (from the reference interpreter on both sides' exact inputs), and the tensors that differ after.

    Args:
        a: one branch.
        b: the other branch, of the same run and step program.
    """
    common = sorted(k for k in set(_all_steps(a)) & set(_all_steps(b)))
    for k in common:
        if a._entry(k)["state"] != b._entry(k)["state"]:
            break
    else:
        return Divergence(None, len(common))
    prog = a.trainer.step_def.program
    ia, ib = a.inputs_at(k), b.inputs_at(k)
    if ia is None or ib is None:
        # the divergence is in a branch's copied prefix: the parent was rewound and re-recorded
        # after the cut. The step is exact; there is no state on the branch to drill into.
        return Divergence(k, len(common), ["(before a branch cut: the parent was re-recorded after it)"])
    names = [v.name for v in prog.inputs]
    differ = [n for n, x, y in zip(names, ia, ib) if x.dtype != y.dtype or x.shape != y.shape or not torch.equal(x, y)]
    first_op = None
    from ..ir import reference
    _, va = reference.run(prog, *ia, return_all=True)
    _, vb = reference.run(prog, *ib, return_all=True)
    for n in prog.nodes:
        x, y = va.get(n.output.name), vb.get(n.output.name)
        if isinstance(x, torch.Tensor) and isinstance(y, torch.Tensor) and \
                (x.shape != y.shape or _bytes_of(x) != _bytes_of(y)):
            first_op = {"op": n.op, "value": n.output.name, "source": n.source}
            break
    tensors = []

    def after(tm):
        def go():
            tm.rewind(k + 1)
            return {n: tm.trainer.state[n].clone() for n in tm.trainer.step_def.carried}
        return tm._with_saved(go)
    sa, sb = after(a), after(b)
    for n in sa:
        if not torch.equal(sa[n], sb[n]):
            d = float((sa[n].double() - sb[n].double()).abs().max()) if sa[n].is_floating_point() else float("nan")
            tensors.append((n, d))
    tensors.sort(key=lambda t: -t[1] if t[1] == t[1] else 0)
    return Divergence(k, len(common), differ, first_op, tensors)


def _all_steps(tm: TrainReplay) -> List[int]:
    return sorted(set(tm.log) | set(tm.prefix))
