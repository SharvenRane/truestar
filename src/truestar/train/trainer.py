"""Run a training step program: learning rate schedule, logging, NaN and Inf attribution, checkpoints.

The trainer holds the carried values (params and state) as tensors in their declared dtypes, and per
step makes exactly one executor call with the batch, the learning rate and the carried values. The
executor is anything with ``prepare(program) -> callable(inputs) -> outputs`` (the seam of
``truestar.frontend.Executor``) or a plain ``fn(program, inputs) -> outputs``; the default is the
float64 reference interpreter.

**Non finite values.** The step program reports whether the loss or any gradient holds a NaN or an
Inf. Without loss scaling that is an error: the trainer does not apply the step, reruns the same
inputs through the reference interpreter keeping every intermediate value, and raises
:class:`NonFiniteError` naming the first op whose result is not finite, with its source (the ATen
op and the user's line for imported nodes). With loss scaling an overflow is expected and the
program itself skips the step, so the trainer only records it.

**Keys.** With ``seed=`` the trainer fills the step's random key input (dropout and other keyed
draws, docs/RANDOM.md) with ``rng.call_key(seed, step)``, so a step's randomness depends on the seed
and the step number only.

**Checkpoints** (``truestar.train.checkpoint``) reuse the ``.tstar`` file format: the carried tensors
(params and optimizer state) plus the step count, history, seed and, when given, the data loader
position. Same state, same bytes. Resuming restores all of it, so the continuation is bit identical
to an uninterrupted run.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Union

import torch

from .. import rng
from ..data.errors import DataError
from ..ir.core import IRError, Program, TensorType
from ..ir import serialize
from . import checkpoint as ckpt
from .checkpoint import CHECKPOINT_KEY, CHECKPOINT_VERSION

CANARY_PREFIX = "canary.batch."     # checkpoint tensors holding the canary batch (save(..., canary=))
from .step import N_HEAD, TrainStep


# ----------------------------------------------------------------------------- schedules


@dataclass(frozen=True)
class WarmupCosine:
    """Linear warmup, then cosine decay. The learning rate of step ``k`` (0 based) is
    ``base * (s + (1 - s) * k / W)`` for ``k < W``, then
    ``min_lr + (base - min_lr) * (1 + cos(pi * (k - W) / (T - W))) / 2`` up to ``T``, then ``min_lr``.
    Equal to torch's ``SequentialLR([LinearLR(s, 1, W), CosineAnnealingLR(T - W, min_lr)], [W])``.

    Args:
        base_lr: the peak learning rate, a float.
        warmup_steps: W, the number of warmup steps, an int with 0 <= W < total_steps.
        total_steps: T, the step where decay ends, an int.
        min_lr: the final learning rate, a float, default 0.0.
        warmup_start_factor: s, the fraction of base_lr at step 0, a float, default 0.0.
    Raises:
        ValueError: warmup_steps is negative or not below total_steps.
    """

    base_lr: float
    warmup_steps: int
    total_steps: int
    min_lr: float = 0.0
    warmup_start_factor: float = 0.0

    def __post_init__(self):
        if not 0 <= self.warmup_steps < self.total_steps:
            raise ValueError(f"[TS1807] need 0 <= warmup_steps < total_steps, got {self.warmup_steps}, {self.total_steps}")

    def __call__(self, k: int) -> float:
        w, t, s = self.warmup_steps, self.total_steps, self.warmup_start_factor
        if k < w:
            return self.base_lr * (s + (1.0 - s) * k / w)
        if k >= t:
            return self.min_lr
        return self.min_lr + (self.base_lr - self.min_lr) * (1.0 + math.cos(math.pi * (k - w) / (t - w))) / 2.0

    def config(self) -> dict:
        """The schedule as a dict.

        Returns:
            dict {"schedule": "WarmupCosine", base_lr, warmup_steps, total_steps, min_lr, warmup_start_factor}.
        """
        return {"schedule": "WarmupCosine", **vars(self)}


@dataclass(frozen=True)
class Constant:
    """A schedule returning the fixed learning rate ``lr`` at every step.

    Args:
        lr: the learning rate, a float.
    """

    lr: float

    def __call__(self, k: int) -> float:
        return self.lr

    def config(self) -> dict:
        """The schedule as a dict.

        Returns:
            dict {"schedule": "Constant", "lr": lr}.
        """
        return {"schedule": "Constant", "lr": self.lr}


# ----------------------------------------------------------------------------- non finite attribution


class NonFiniteError(IRError):
    """A NaN or Inf in the loss or the gradients, with the first op that produced it.

    Args:
        message: the text of the error, a str.
        report: where the first non finite value appeared (see first_nonfinite), a dict, default empty; kept as the report attribute.
    Attributes:
        code: TS763.
    """

    code = "TS763"

    def __init__(self, message: str, report: Optional[Dict[str, Any]] = None):
        super().__init__(message)
        self.report = report or {}


def _count(t: torch.Tensor) -> Dict[str, int]:
    return {"nan": int(torch.isnan(t).sum()), "inf": int(torch.isinf(t).sum()), "numel": int(t.numel())}


def first_nonfinite(program: Program, inputs: Sequence[torch.Tensor]) -> Dict[str, Any]:
    """Run ``program`` on the reference interpreter keeping every value, and return where the first
    NaN or Inf appears: a program input, or the first node (in program order, so its operands are all
    finite) whose result is not finite.

    Args:
        program: the Program to run.
        inputs: tensors for program.inputs, in order.
    Returns:
        a dict with "kind" ("input", "param", "node" or "none"), a "message", and for a hit the value name, type and counts; a node hit adds "op" and "source".
    """
    from ..ir import reference

    for v, t in zip(program.inputs, inputs):
        if t.dtype.is_floating_point and not torch.isfinite(t).all():
            return {"kind": "input", "value": v.name, "type": str(v.type), **_count(t),
                    "message": f"program input %{v.name}: {v.type} already holds non finite values"}
    for p in program.params:
        t = program.param_data[p.name]
        if t.dtype.is_floating_point and not torch.isfinite(t).all():
            return {"kind": "param", "value": p.name, "type": str(p.type), **_count(t),
                    "message": f"param @{p.name}: {p.type} holds non finite values"}
    _, values = reference.run(program, *inputs, return_all=True)
    for n in program.nodes:
        t = values.get(n.output.name)
        if t is None or not t.dtype.is_floating_point or torch.isfinite(t).all():
            continue
        args = ", ".join("_" if x is None else x.ref for x in n.inputs)
        c = _count(t)
        return {"kind": "node", "op": n.op, "value": n.output.name, "type": str(n.output.type),
                "source": n.source, **c,
                "message": f"%{n.output.name} = {n.op}({args}) : {n.output.type} is the first non finite value "
                           f"({c['nan']} NaN, {c['inf']} Inf of {c['numel']}); its operands are finite"
                           + (f"\n  at: {n.source}" if n.source else "")}
    return {"kind": "none", "message": "the reference interpreter found no non finite value (the executor "
                                       "disagrees with the reference: check the executor)"}


# ----------------------------------------------------------------------------- executor seam


def _prepare(executor, program: Program) -> Callable[[Sequence[torch.Tensor]], List[torch.Tensor]]:
    if executor is None:
        from ..frontend.function import ReferenceExecutor

        executor = ReferenceExecutor()
    if hasattr(executor, "prepare"):
        return executor.prepare(program)
    if callable(executor):
        return lambda inputs: executor(program, inputs)
    raise TypeError(f"[TS1812] executor must have prepare(program) or be a callable fn(program, inputs), got {executor!r}")


# ----------------------------------------------------------------------------- trainer


@dataclass
class StepResult:
    """One Trainer step: its number, the ``lr`` used, ``loss``, gradient norm, whether it was ``skipped``
    (non finite under a loss scaler) and the loss ``scale``.

    Args:
        step: the step number, an int.
        lr: the learning rate used, a float.
        loss: the loss, a float.
        grad_norm: the gradient norm, a float.
        skipped: the step was skipped because of a non finite value under a loss scaler, a bool.
        scale: the loss scale, a float, default None (no scaler).
    """

    step: int
    lr: float
    loss: float
    grad_norm: float
    skipped: bool
    scale: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        """The result as a dict.

        Returns:
            dict with step, lr, loss, grad_norm, skipped and scale.
        """
        return dict(vars(self))


class Trainer:
    """Runs a :class:`TrainStep`. ``lr`` is a float or a schedule ``k -> lr``; default: the
    optimizer's own ``lr``.

    Args:
        step: the TrainStep to run.
        lr: a float or a schedule k -> lr, default None (the optimizer's own lr).
        executor: the executor that runs the program, default None (the reference interpreter).
        log_every: print a line every this many steps, an int, default 0 (never).
        stream: where the lines go, default None (sys.stdout).
        seed: seed of the per step random keys, an int, default None.
    """

    def __init__(self, step: TrainStep, lr: Union[float, Callable[[int], float], None] = None,
                 executor: Any = None, log_every: int = 0, stream=None, seed: Optional[int] = None):
        self.step_def = step
        self.seed = None if seed is None else int(seed)
        self.key_input = getattr(step, "key_input", None)
        if self.key_input is not None and self.key_input not in step.batch_inputs:
            self.key_input = None
        if lr is None:
            lr = step.optimizer.lr
        self.schedule = Constant(float(lr)) if isinstance(lr, (int, float)) else lr
        self.executor = executor
        self._run = _prepare(executor, step.program)
        self.log_every = log_every
        self.stream = stream if stream is not None else sys.stdout
        prog = step.program
        self._carried_types: Dict[str, TensorType] = {v.name: v.type for v in prog.inputs}
        self.state: Dict[str, torch.Tensor] = {n: self._as_declared(n, t) for n, t in step.initial.items()}
        self.step_count = 0
        self.history: List[Dict[str, Any]] = []

    # -- helpers
    def _as_declared(self, name: str, t: torch.Tensor) -> torch.Tensor:
        return t.detach().to(self._carried_types[name].dtype).clone()

    def params(self) -> Dict[str, torch.Tensor]:
        """The current trainable parameters.

        Returns:
            dict name to tensor: the live tensors of the trainer's state (not copies).
        """
        return {n: self.state[n] for n in self.step_def.param_names}

    def lr_at(self, k: int) -> float:
        """The learning rate of a step.

        Args:
            k: step number, 0 based.
        Returns:
            float: the schedule's value at ``k``.
        """
        return float(self.schedule(k))

    def key_at(self, k: int) -> int:
        """The random key of step ``k`` (signed int64 form), with ``seed=`` set.

        Args:
            k: the step number, an int.
        Returns:
            the key as an int in the signed int64 range.
        """
        return rng.as_i64(rng.call_key(self.seed, k))

    def _inputs(self, batch: Sequence[torch.Tensor], lr: float) -> List[torch.Tensor]:
        s = self.step_def
        if self.seed is not None and self.key_input is not None and len(batch) == len(s.batch_inputs) - 1:
            at = s.batch_inputs.index(self.key_input)
            batch = list(batch[:at]) + [torch.tensor(self.key_at(self.step_count), dtype=torch.int64)] + list(batch[at:])
        if len(batch) != len(s.batch_inputs):
            raise IRError(f"the training step takes {len(s.batch_inputs)} batch tensors ({s.batch_inputs}), "
                          f"got {len(batch)}", code="TS023")
        return list(batch) + [torch.tensor(lr, dtype=torch.float64)] + [self.state[n] for n in s.carried]

    # -- one step
    def train_step(self, *batch: torch.Tensor) -> StepResult:
        """Run one training step and carry the new parameters and state forward.

        Args:
            batch: the batch tensors, in the order of the step's ``batch_inputs``; the random key input may be
                left out when the trainer has a ``seed``.
        Returns:
            StepResult with the step number, the learning rate used, the loss, the gradient norm, whether the
            step was skipped (non finite under a loss scaler) and the loss scale.
        Raises:
            NonFiniteError: the loss or gradients are not finite and there is no loss scaler; nothing is applied
                and the error names the first non finite value.
            IRError: the number of batch tensors does not match the step.
        """
        s = self.step_def
        lr = self.lr_at(self.step_count)
        inputs = self._inputs(batch, lr)
        outs = self._run(inputs)
        loss, norm, flag = outs[0], outs[1], bool(outs[2].item())
        if flag and s.scaler is None:
            self._raise_nonfinite(inputs, float(loss.item()), float(norm.item()))
        for n, t in zip(s.carried, outs[N_HEAD:]):
            self.state[n] = self._as_declared(n, t)
        scale = float(self.state["amp.scale"].item()) if s.scaler is not None else None
        r = StepResult(self.step_count, lr, float(loss.item()), float(norm.item()), flag, scale)
        self.history.append(r.to_dict())
        self.step_count += 1
        if self.log_every and self.step_count % self.log_every == 0:
            extra = f" scale {scale:g}" if scale is not None else ""
            extra += " SKIPPED (overflow)" if flag else ""
            print(f"step {r.step} lr {lr:.4g} loss {r.loss:.6g} grad_norm {r.grad_norm:.4g}{extra}",
                  file=self.stream)
        return r

    def fit(self, batches: Iterable[Sequence[torch.Tensor]], steps: Optional[int] = None) -> List[StepResult]:
        """Train on an iterable of batches.

        Args:
            batches: an iterable of tuples of batch tensors.
            steps: stop after this many batches (default all).
        Returns:
            list of StepResult, one per step run.
        """
        out = []
        for i, b in enumerate(batches):
            if steps is not None and i >= steps:
                break
            out.append(self.train_step(*b))
        return out

    def _raise_nonfinite(self, inputs, loss: float, norm: float) -> None:
        prog = self.step_def.program
        if hasattr(self.executor, "transform"):
            prog = self.executor.transform(prog)
        rep = first_nonfinite(prog, inputs)
        what = "the loss is" if not math.isfinite(loss) else "the gradients are"
        msg = (f"training step {self.step_count}: {what} not finite (loss {loss}, grad norm {norm}); "
               f"the step was not applied.\nFirst non finite value: {rep['message']}")
        rep["step"] = self.step_count
        raise NonFiniteError(msg, rep)

    # -- checkpoints
    def checkpoint_bytes(self, loader: Any = None, canary: Optional[Sequence[torch.Tensor]] = None) -> bytes:
        """The checkpoint of this trainer, with ``loader``'s position when given.

        Args:
            loader: a loader whose position is saved, default None.
            canary: a batch (opt in, default None). The step is run once on it from the saved state
                without applying it, and a sha256 of every output's bits (the loss, the gradient norm and
                each new param and state tensor, so one hash per layer) is saved with the batch, the
                learning rate and where it ran (``canary_hashes``). ``load(..., check_canary=True)``
                reruns that step and compares. Without it the bytes are those of before.
        Returns:
            the checkpoint as bytes.
        """
        s = self.step_def
        sched = self.schedule.config() if hasattr(self.schedule, "config") else {"schedule": repr(self.schedule)}
        state = {"step": self.step_count, "step_program_hash": serialize.program_hash(s.program),
                 "step_semantic_hash": serialize.semantic_hash(s.program),
                 "params": s.param_names, "state": s.state_names, "config": _jsonable(s.config()),
                 "schedule": _jsonable(sched), "history": self.history,
                 "rng": {"seed": self.seed, "key_input": self.key_input},
                 "loader": loader.state_dict() if loader is not None else None}
        tensors = {n: self.state[n] for n in s.carried}
        if canary is not None:
            lr = self.lr_at(self.step_count)
            inputs = self._inputs(canary, lr)
            batch = inputs[:len(s.batch_inputs)]
            state["canary"] = {"lr": lr, "batch": len(batch), "where": self._canary_where(),
                               "hashes": self.canary_hashes(inputs)}
            for i, t in enumerate(batch):
                tensors[f"{CANARY_PREFIX}{i}"] = t
        return ckpt.dumps(tensors, state)

    def save(self, path: str, loader: Any = None, canary: Optional[Sequence[torch.Tensor]] = None) -> str:
        """Write the checkpoint atomically (temporary file, flush, rename).

        Args:
            path: the file to write, a str.
            loader: a loader whose position is saved, default None.
            canary: a batch whose step output hashes are saved with it (``checkpoint_bytes``), default None.
        Returns:
            path.
        """
        return serialize.write_bytes(self.checkpoint_bytes(loader, canary), path)

    def _canary_where(self) -> Dict[str, Any]:
        """What the canary's bits depend on besides the state: the executor, the device of the carried
        values, torch and Truestar versions. A canary is compared only where all of them match."""
        from .. import __version__ as ts_version
        ex = self.executor
        dev = sorted({str(t.device) for t in self.state.values()})
        return {"executor": "reference" if ex is None else type(ex).__module__ + "." + type(ex).__name__,
                "device": dev, "torch": torch.__version__, "truestar": ts_version}

    def canary_hashes(self, inputs: Sequence[torch.Tensor]) -> Dict[str, str]:
        """{output name: sha256 of its bits} of one step run on ``inputs`` (not applied).

        Args:
            inputs: the step's batch tensors, in the order ``train_step`` takes them.
        """
        from ..compiler.runtime import value_hash
        outs = self._run(list(inputs))
        names = ["loss", "grad_norm", "nonfinite"] + list(self.step_def.carried)
        return {n: value_hash(t) for n, t in zip(names, outs)}

    def _check_canary(self, tensors: Dict[str, torch.Tensor], meta: Dict[str, Any]) -> None:
        c = meta.get("canary")
        if not c:
            raise DataError("TS1952", "check_canary=True but the checkpoint has no canary: save it with "
                                      "trainer.save(path, canary=batch)")
        here = self._canary_where()
        if c.get("where") != here:
            raise DataError("TS1952", f"the checkpoint's canary was recorded on {c.get('where')}, this trainer runs "
                                      f"on {here}: bits are only claimed for the same executor, device and "
                                      f"versions, so the hashes cannot be compared")
        batch = [tensors[f"{CANARY_PREFIX}{i}"].to(next(iter(self.state.values())).device)
                 if self.state else tensors[f"{CANARY_PREFIX}{i}"] for i in range(int(c["batch"]))]
        s = self.step_def
        inputs = batch + [torch.tensor(float(c["lr"]), dtype=torch.float64)] + \
            [tensors[n].to(self.state[n].device) if n in self.state else tensors[n] for n in s.carried]
        got = self.canary_hashes(inputs)
        bad = [n for n, h in c["hashes"].items() if got.get(n) != h]
        if bad:
            raise DataError("TS1951", f"the canary step rerun at load gives other bits for {len(bad)} of "
                                      f"{len(c['hashes'])} outputs ({', '.join(bad[:8])}"
                                      f"{', ...' if len(bad) > 8 else ''}) than when the checkpoint was saved, "
                                      f"on the same executor, device and versions; nothing was loaded")

    def load(self, path_or_bytes: Union[str, bytes], loader: Any = None, check_canary: bool = False) -> None:
        """Restore params, optimizer state, step count, history and seed from a checkpoint written by
        ``save``; with ``loader``, also its position, so the next batch is the one the uninterrupted run
        would have taken.

        Args:
            path_or_bytes: a checkpoint path or its bytes.
            loader: a loader whose position is restored, default None.
            check_canary: rerun the canary step saved with the checkpoint (``save(..., canary=batch)``) on the
                loaded state and compare its output hashes before anything is restored, default False.
        Raises:
            DataError: code TS1388 when the checkpoint was written by a different step program, other param or state names, or other shapes or dtypes; code TS1389 when its seed differs from the trainer's, or a loader is passed and the checkpoint has no loader position; with check_canary, code TS1951 when the canary step gives other bits and TS1952 when the checkpoint has no canary or it was recorded elsewhere.
        """
        tensors, meta = ckpt.loads(path_or_bytes)
        s = self.step_def
        # The checkpoint binds to what the step computes (ir.serialize.semantic_hash): the same step
        # imported under another torch release differs only in the traced line numbers of its nodes
        # and loads. A checkpoint written before the semantic hash existed has only the full hash.
        if "step_semantic_hash" in meta:
            key, want = "step_semantic_hash", serialize.semantic_hash(s.program)
        else:
            key, want = "step_program_hash", serialize.program_hash(s.program)
        copies = set((getattr(s, "weight_copies", None) or {}).values())
        if copies and meta[key] != want and meta.get("params") == s.param_names \
                and list(meta.get("state") or []) == [n for n in s.state_names if n not in copies]:
            # a checkpoint of the same step before it carried the 16 bit weight copies
            # (build_train_step weight_copies): its state lacks them and its program differs
            raise DataError("TS1388", "the checkpoint was written by a step without 16 bit weight copies "
                            f"({len(copies)} values such as {sorted(copies)[0]} are missing): build the step "
                            "with weight_copies=False to resume it, then save again to move to the new layout")
        if meta[key] != want:
            raise DataError("TS1388", "the checkpoint was written by a different training step program (model, "
                            f"loss, optimizer settings or policy differ, or another Truestar version built the step): "
                            f"checkpoint {meta[key][:16]}, this step {want[:16]} ({key}). To resume, load it "
                            "with the version that wrote it, or start new optimizer state from its weights: "
                            "truestar.train.checkpoint.load(path) returns the tensors, set the params from them "
                            "and keep the step count")
        if meta["params"] != s.param_names or meta["state"] != s.state_names:
            raise DataError("TS1388", "checkpoint params or state names differ from this training step")
        for n in s.carried:
            t = tensors.get(n)
            if (t is None or t.dtype != self._carried_types[n].dtype
                    or tuple(t.shape) != tuple(self._carried_types[n].shape)):
                got = "missing" if t is None else f"{t.dtype} {tuple(t.shape)}"
                raise DataError("TS1388", f"checkpoint {n} is {got}, the step declares {self._carried_types[n]}")
        saved_seed = (meta.get("rng") or {}).get("seed")
        if self.key_input is not None and self.seed is not None and saved_seed != self.seed:
            raise DataError("TS1389", f"the checkpoint holds seed {saved_seed}, this trainer {self.seed}: the "
                                        "resumed steps would draw other random numbers")
        loader_state = meta.get("loader")
        if loader is not None and loader_state is None:
            raise DataError("TS1389", "a loader was passed but the checkpoint has no loader position (save it "
                                        "with trainer.save(path, loader=loader))")
        if check_canary:
            self._check_canary(tensors, meta)
        if loader is not None:
            loader.load_state_dict(loader_state)
        for n in s.carried:
            self.state[n] = tensors[n].clone()
        if self.seed is None and saved_seed is not None:
            self.seed = int(saved_seed)
        self.step_count = int(meta["step"])
        self.history = list(meta["history"])


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set, frozenset)):
        items = sorted(x) if isinstance(x, (set, frozenset)) else x
        return [_jsonable(v) for v in items]
    if isinstance(x, torch.dtype):
        return str(x).replace("torch.", "")
    if x is None or isinstance(x, (bool, int, float, str)):
        return x
    return repr(x)
