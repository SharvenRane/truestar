"""Experiment tracking for ``truestar.fit``: callbacks, rank 0 logging, and sinks for Weights & Biases,
MLflow and a plain JSON lines file.

    from truestar import track
    state, history = truestar.fit(step, state, batches, callbacks=[
        track.JsonlSink("run.jsonl"),
        track.MLflowSink(experiment="truestar", tracking_uri="sqlite:///mlflow.db"),
        track.WandbSink(project="truestar", mode="offline"),
    ])

A callback is any object with some of these methods (all optional, each gets the ``FitRun``):

* ``begin(run)`` before the first step;
* ``after_step(run, result)`` after every step (``result`` is the ``StepResult``);
* ``after_save(run, path)`` after ``fit`` wrote a checkpoint;
* ``end(run)`` after the last step (also when a step raised; ``run.error`` holds the exception).

By default a callback runs on rank 0 only (``TRUESTAR_RANK``, ``RANK`` or an initialized
``torch.distributed``), so N processes do not write N copies of every metric; a callback with
``every_rank = True`` runs on every rank and sees ``run.rank``.

Every sink also records what only Truestar knows: whether the step program's first call passed its
float64 check (``truestar/verified``) and its largest error against the float64 reference
(``truestar/max_error``), and the run's environment (Truestar, torch and Python versions, the
executor, the rank and world) as parameters or config.

The W&B and MLflow packages are imported only when a sink is built; a sink whose package is missing
raises TS022 naming it (``pip install wandb`` or ``pip install mlflow``). Truestar stays the
training loop: these sinks only send numbers out.
"""

from __future__ import annotations

import json
import os
import platform
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


def rank_and_world() -> "tuple[int, int]":
    """This process's rank and the world size, from ``TRUESTAR_RANK``/``TRUESTAR_WORLD``, then
    ``RANK``/``WORLD_SIZE``, then an initialized ``torch.distributed``; (0, 1) when none is set.

    Returns:
        (rank, world), two ints.
    Example:
        from truestar import track

        r, w = track.rank_and_world()
        assert 0 <= r < w
    """
    for rk, wk in (("TRUESTAR_RANK", "TRUESTAR_WORLD"), ("RANK", "WORLD_SIZE")):
        if os.environ.get(rk, "").strip().isdigit():
            r = int(os.environ[rk])
            w = os.environ.get(wk, "").strip()
            return r, int(w) if w.isdigit() and int(w) > r else r + 1
    try:
        import torch.distributed as dist
        if dist.is_available() and dist.is_initialized():
            return dist.get_rank(), dist.get_world_size()
    except Exception:  # noqa: BLE001 - no torch.distributed: one process
        pass
    return 0, 1


@dataclass
class FitRun:
    """What a callback sees: the step, the current state, the results so far and where it runs.

    Args:
        step: the ``Step`` being trained.
        state: the current ``TrainState`` (updated after every step).
        history: the ``StepResult`` of every step so far, a list.
        rank: this process's rank, an int.
        world: the number of processes, an int.
        config: the run's environment and settings as a flat dict of str, int, float or bool.
        started: ``time.time()`` at ``begin``, a float.
        error: the exception a step raised, or None.
    """

    step: Any
    state: Any
    history: List[Any] = field(default_factory=list)
    rank: int = 0
    world: int = 1
    config: Dict[str, Any] = field(default_factory=dict)
    started: float = 0.0
    error: Optional[BaseException] = None

    def verification(self) -> Dict[str, Any]:
        """The float64 first call check of the step's compiled programs so far.

        Returns:
            {"truestar/verified": bool, "truestar/max_error": float} when a compiled program ran its
            check, else an empty dict (the reference executor is float64 itself).
        """
        ex = getattr(self.step, "executor", None)
        progs = [cp for cp in getattr(ex, "programs", []) or [] if getattr(cp, "max_error", None) is not None]
        if not progs:
            return {}
        return {"truestar/verified": all(bool(getattr(cp, "verified", False)) for cp in progs),
                "truestar/max_error": float(max(cp.max_error for cp in progs))}


def environment(step: Any = None) -> Dict[str, Any]:
    """The run's environment as flat parameters: Truestar, torch, Python, platform, executor, device.

    Args:
        step: the ``Step``, default None (no executor entry).
    Returns:
        a dict of str to str or int.
    """
    import torch

    from . import __version__
    env: Dict[str, Any] = {"truestar/version": __version__, "truestar/torch": torch.__version__,
                           "truestar/python": platform.python_version(), "truestar/platform": platform.platform()}
    ex = getattr(step, "executor", None)
    if ex is not None:
        env["truestar/executor"] = str(getattr(ex, "name", type(ex).__name__))
    dev = str(getattr(ex, "device", "") or "")
    if dev.startswith("cuda"):   # only a CUDA executor names its GPU (no CUDA context for a CPU run)
        try:
            env["truestar/device"] = torch.cuda.get_device_name(torch.device(dev))
        except (AssertionError, RuntimeError):
            env["truestar/device"] = dev
    r, w = rank_and_world()
    env["truestar/rank"], env["truestar/world"] = r, w
    return env


def step_metrics(result: Any) -> Dict[str, float]:
    """The numbers of one ``StepResult``: loss, gradient norm, learning rate, skipped, seconds.

    Args:
        result: a ``StepResult``.
    Returns:
        a dict name -> float (``skipped`` as 0.0 or 1.0).
    """
    return {"loss": float(result.loss), "grad_norm": float(result.grad_norm), "lr": float(result.lr),
            "skipped": 1.0 if result.skipped else 0.0, "step_seconds": float(result.seconds)}


class Callback:
    """A base class with empty hooks; subclasses override what they need. ``every_rank = False``:
    runs on rank 0 only.

    Args:
        The class takes no arguments; a subclass defines its own ``__init__``.

    Example:
        import torch
        import truestar
        from truestar import Tensor, nn, optim, track

        NET = nn.Linear(3, 1, dtype="f64")

        @truestar.native
        def loss(p: NET.spec, x: Tensor["B", 3, "f64"]):
            return (NET(p, x) ** 2).mean()

        class Count(track.Callback):
            def __init__(self):
                self.n = 0

            def after_step(self, run, result):
                self.n += 1

        c = Count()
        step = truestar.train_step(loss, optim.SGD(lr=0.1))
        truestar.fit(step, step.init(NET.init(seed=0)), [torch.ones(4, 3, dtype=torch.float64)] * 3,
                     callbacks=[c])
        assert c.n == 3
    """

    every_rank = False

    def begin(self, run: FitRun) -> None:
        """Called before the first step.

        Args:
            run: the FitRun.
        """

    def after_step(self, run: FitRun, result: Any) -> None:
        """Called after every step.

        Args:
            run: the FitRun.
            result: the step's StepResult.
        """

    def after_save(self, run: FitRun, path: str) -> None:
        """Called after a checkpoint was written.

        Args:
            run: the FitRun.
            path: the checkpoint file, a str.
        """

    def end(self, run: FitRun) -> None:
        """Called after the last step, also when a step raised (``run.error``).

        Args:
            run: the FitRun.
        """


class Callbacks:
    """Runs a list of callbacks in order, each only on the ranks it asks for (used by ``fit``).

    Args:
        callbacks: the callbacks, a list (objects with any of the four hook methods).
        run: the FitRun they all see.
    """

    def __init__(self, callbacks, run: FitRun):
        self.run = run
        self.items = [c for c in (callbacks or []) if run.rank == 0 or getattr(c, "every_rank", False)]

    def call(self, hook: str, *args) -> None:
        """Call ``hook`` on every callback that has it.

        Args:
            hook: "begin", "after_step", "after_save" or "end".
            args: the arguments after the FitRun.
        """
        first = None
        for c in self.items:
            fn = getattr(c, hook, None)
            if fn is None:
                continue
            if hook != "end":
                fn(self.run, *args)
                continue
            try:   # every callback's end runs (an open MLflow run is closed) even when an earlier one raises
                fn(self.run, *args)
            except Exception as e:  # noqa: BLE001 - re-raised after the others
                first = first or e
        if first is not None:
            raise first


def _import_or_ts022(module: str, pip: str):
    import importlib
    try:
        return importlib.import_module(module)
    except ImportError:
        from .deps import MissingDependencyError
        raise MissingDependencyError(module, purpose=f"the {module} tracking sink (truestar.track)",
                                     package=pip) from None


class JsonlSink(Callback):
    """One JSON line per step (and a first line with the environment, a last one with the verdict) in a
    file; needs no package.

    Args:
        path: the file to append to, a str.
        every: write every this many steps, an int, default 1.

    Example:
        import json
        import os
        import tempfile

        import torch
        import truestar
        from truestar import Tensor, nn, optim, track

        NET = nn.Linear(3, 1, dtype="f64")

        @truestar.native
        def loss(p: NET.spec, x: Tensor["B", 3, "f64"]):
            return (NET(p, x) ** 2).mean()

        path = os.path.join(tempfile.mkdtemp(), "run.jsonl")
        step = truestar.train_step(loss, optim.SGD(lr=0.1))
        truestar.fit(step, step.init(NET.init(seed=0)), [torch.ones(4, 3, dtype=torch.float64)] * 2,
                     callbacks=[track.JsonlSink(path)])
        lines = [json.loads(x) for x in open(path, encoding="utf-8")]
        assert lines[0]["event"] == "begin" and [x["step"] for x in lines[1:3]] == [0, 1]
        assert lines[-1]["event"] == "end"
    """

    def __init__(self, path: str, every: int = 1):
        self.path = os.fspath(path)
        self.every = max(1, int(every))

    def _write(self, rec: Dict[str, Any]) -> None:
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, default=str) + "\n")

    def begin(self, run: FitRun) -> None:
        """Start of the run: a begin line with the environment.

        Args:
            run: the FitRun.
        """
        self._write({"event": "begin", "time": time.time(), **run.config})

    def after_step(self, run: FitRun, result: Any) -> None:
        """After a step: a step line every `every` steps.

        Args:
            run: the FitRun.
            result: the StepResult.
        """
        if result.step % self.every == 0:
            self._write({"event": "step", "step": result.step, **step_metrics(result), **run.verification()})

    def after_save(self, run: FitRun, path: str) -> None:
        """After a checkpoint: a checkpoint line.

        Args:
            run: the FitRun.
            path: the checkpoint file, a str.
        """
        self._write({"event": "checkpoint", "step": run.state.step, "path": path})

    def end(self, run: FitRun) -> None:
        """End of the run: an end line with the error and the verdict.

        Args:
            run: the FitRun.
        """
        self._write({"event": "end", "steps": len(run.history), "error": repr(run.error) if run.error else None,
                     **run.verification()})


class MLflowSink(Callback):
    """Log to MLflow: the environment as parameters, the step numbers as metrics, checkpoints as
    artifacts (``log_checkpoints``), the float64 verdict as metrics and a tag.

    Args:
        experiment: the experiment name, a str, default None (MLflow's default experiment).
        tracking_uri: where MLflow writes, a str, default None (MLflow's own default, ``MLFLOW_TRACKING_URI``).
        run_name: the run's name, a str, default None.
        log_checkpoints: log every checkpoint file ``fit`` writes as an artifact, a bool, default False.
        every: log metrics every this many steps, an int, default 1.
    Raises:
        MissingDependencyError: TS022 when mlflow is not installed.
    """

    def __init__(self, experiment: Optional[str] = None, tracking_uri: Optional[str] = None,
                 run_name: Optional[str] = None, log_checkpoints: bool = False, every: int = 1):
        self.mlflow = _import_or_ts022("mlflow", "mlflow")
        self.experiment, self.tracking_uri, self.run_name = experiment, tracking_uri, run_name
        self.log_checkpoints, self.every = log_checkpoints, max(1, int(every))
        self.run_id: Optional[str] = None

    def begin(self, run: FitRun) -> None:
        """Start of the run: start an MLflow run and log the environment as parameters.

        Args:
            run: the FitRun.
        """
        m = self.mlflow
        if self.tracking_uri:
            m.set_tracking_uri(self.tracking_uri)
        if self.experiment:
            m.set_experiment(self.experiment)
        active = m.start_run(run_name=self.run_name)
        self.run_id = active.info.run_id
        m.log_params({k.replace("/", "."): v for k, v in run.config.items()})

    def after_step(self, run: FitRun, result: Any) -> None:
        """After a step: log the step metrics every `every` steps.

        Args:
            run: the FitRun.
            result: the StepResult.
        """
        if result.step % self.every == 0:
            mets = {**step_metrics(result), **run.verification()}
            self.mlflow.log_metrics({k.replace("/", "."): float(v) for k, v in mets.items()}, step=result.step)

    def after_save(self, run: FitRun, path: str) -> None:
        """After a checkpoint: log the checkpoint as an artifact when asked.

        Args:
            run: the FitRun.
            path: the checkpoint file, a str.
        """
        if self.log_checkpoints:
            self.mlflow.log_artifact(path)

    def end(self, run: FitRun) -> None:
        """End of the run: tag the verdict and end the MLflow run.

        Args:
            run: the FitRun.
        """
        v = run.verification()
        if v:
            self.mlflow.set_tag("truestar.verified", str(v["truestar/verified"]))
        self.mlflow.end_run(status="FAILED" if run.error else "FINISHED")


class WandbSink(Callback):
    """Log to Weights & Biases: the environment as config, the step numbers as metrics, checkpoints as
    artifacts (``log_checkpoints``), the float64 verdict in the run summary.

    Args:
        project: the project name, a str, default None.
        mode: "online", "offline" or "disabled", a str, default None (W&B's own default).
        log_checkpoints: log every checkpoint file ``fit`` writes as an artifact, a bool, default False.
        every: log metrics every this many steps, an int, default 1.
        init: more keyword arguments for ``wandb.init`` (name, dir, tags, ...).
    Raises:
        MissingDependencyError: TS022 when wandb is not installed.
    """

    def __init__(self, project: Optional[str] = None, mode: Optional[str] = None, log_checkpoints: bool = False,
                 every: int = 1, **init: Any):
        self.wandb = _import_or_ts022("wandb", "wandb")
        self.project, self.mode, self.init = project, mode, init
        self.log_checkpoints, self.every = log_checkpoints, max(1, int(every))
        self.handle = None

    def begin(self, run: FitRun) -> None:
        """Start of the run: wandb.init with the environment as config.

        Args:
            run: the FitRun.
        """
        kw = dict(self.init)
        if self.project:
            kw["project"] = self.project
        if self.mode:
            kw["mode"] = self.mode
        self.handle = self.wandb.init(config=dict(run.config), **kw)

    def after_step(self, run: FitRun, result: Any) -> None:
        """After a step: log the step metrics every `every` steps.

        Args:
            run: the FitRun.
            result: the StepResult.
        """
        if result.step % self.every == 0:
            self.handle.log({**step_metrics(result), **run.verification()}, step=result.step)

    def after_save(self, run: FitRun, path: str) -> None:
        """After a checkpoint: log the checkpoint as a model artifact when asked.

        Args:
            run: the FitRun.
            path: the checkpoint file, a str.
        """
        if self.log_checkpoints:
            art = self.wandb.Artifact(f"checkpoint-{run.state.step}", type="model")
            art.add_file(path)
            self.handle.log_artifact(art)

    def end(self, run: FitRun) -> None:
        """End of the run: write the verdict to the summary and finish the run.

        Args:
            run: the FitRun.
        """
        for k, v in run.verification().items():
            self.handle.summary[k] = v
        self.handle.finish(exit_code=1 if run.error else 0)


__all__ = ["Callback", "Callbacks", "FitRun", "JsonlSink", "MLflowSink", "WandbSink", "environment",
           "rank_and_world", "step_metrics"]
