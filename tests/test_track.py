"""Experiment tracking (docs/TRACKING.md): fit callbacks, rank 0 logging, JSON lines, MLflow and W&B sinks.

The MLflow and W&B sinks are tested twice: against small stand in modules that record every call (always
run), and against the real packages when they are installed (skipped otherwise)."""

import importlib.util
import json
import os
import sys
import types

import pytest
import torch

import truestar
from truestar import Tensor, nn, optim

NET = nn.Linear(3, 1, dtype="f64")


@truestar.native
def loss(p: NET.spec, x: Tensor["B", 3, "f64"]):
    return (NET(p, x) ** 2).mean()


def _run(callbacks, steps=3, **kw):
    step = truestar.train_step(loss, optim.SGD(lr=0.1), **kw)
    return truestar.fit(step, step.init(NET.init(seed=0)), [torch.ones(4, 3, dtype=torch.float64)] * steps,
                        callbacks=callbacks)


class Rec:
    every_rank = False

    def __init__(self):
        self.calls = []

    def begin(self, run):
        self.calls.append(("begin", run.rank, run.world))

    def after_step(self, run, result):
        self.calls.append(("step", result.step))

    def after_save(self, run, path):
        self.calls.append(("save", os.path.basename(path)))

    def end(self, run):
        self.calls.append(("end", type(run.error).__name__ if run.error else None))


class EveryRank(Rec):
    every_rank = True


def test_hooks_run_in_order_and_see_every_step(tmp_path, monkeypatch):
    monkeypatch.delenv("TRUESTAR_RANK", raising=False)
    monkeypatch.delenv("RANK", raising=False)
    r = Rec()
    step = truestar.train_step(loss, optim.SGD(lr=0.1))
    truestar.fit(step, step.init(NET.init(seed=0)), [torch.ones(4, 3, dtype=torch.float64)] * 4,
                 checkpoint=str(tmp_path / "c.safetensors"), checkpoint_every=2, callbacks=[r])
    # StepResult.step counts from 0 (as fit's log_every prints it); saves follow state.step 2 and 4, then the last
    assert r.calls == [("begin", 0, 1), ("step", 0), ("step", 1), ("save", "c.safetensors"), ("step", 2),
                       ("step", 3), ("save", "c.safetensors"), ("save", "c.safetensors"), ("end", None)]


def test_l2_every_end_runs_when_one_raises(monkeypatch):
    monkeypatch.delenv("TRUESTAR_RANK", raising=False)

    class Bad(Rec):
        def end(self, run):
            raise RuntimeError("end failed")

    later = Rec()
    with pytest.raises(RuntimeError, match="end failed"):
        _run([Bad(), later], steps=1)
    assert later.calls[-1] == ("end", None)


def test_rank_zero_only_unless_every_rank(monkeypatch):
    monkeypatch.setenv("TRUESTAR_RANK", "1")
    monkeypatch.setenv("TRUESTAR_WORLD", "2")
    a, b = Rec(), EveryRank()
    _run([a, b], steps=2)
    assert a.calls == []
    assert b.calls[0] == ("begin", 1, 2) and b.calls[-1] == ("end", None)


def test_end_runs_when_a_step_raises(monkeypatch):
    monkeypatch.delenv("TRUESTAR_RANK", raising=False)
    r = Rec()
    step = truestar.train_step(loss, optim.SGD(lr=0.1))
    with pytest.raises(Exception):
        truestar.fit(step, step.init(NET.init(seed=0)), [torch.ones(4, 3, dtype=torch.float64), "not a batch"],
                     callbacks=[r])
    assert r.calls[:2] == [("begin", 0, 1), ("step", 0)] and r.calls[-1][0] == "end" and r.calls[-1][1]


def test_jsonl_sink_records_environment_metrics_and_verdict(tmp_path, monkeypatch):
    from truestar import track
    monkeypatch.delenv("TRUESTAR_RANK", raising=False)
    path = str(tmp_path / "run.jsonl")
    _run([track.JsonlSink(path)], steps=3)
    lines = [json.loads(x) for x in open(path, encoding="utf-8")]
    assert lines[0]["event"] == "begin" and lines[0]["truestar/version"] == truestar.__version__
    steps = [x for x in lines if x["event"] == "step"]
    assert [x["step"] for x in steps] == [0, 1, 2] and all("loss" in x and "grad_norm" in x for x in steps)
    assert lines[-1] == {**lines[-1], "event": "end", "steps": 3, "error": None}


@pytest.mark.skipif(importlib.util.find_spec("numba") is None, reason="the CPU compiled executor needs numba")
def test_the_float64_verdict_of_a_compiled_step_is_logged(tmp_path, monkeypatch):
    from truestar import track
    from truestar.compiler import CompiledExecutor
    monkeypatch.delenv("TRUESTAR_RANK", raising=False)
    path = str(tmp_path / "run.jsonl")
    _run([track.JsonlSink(path)], steps=2, executor=CompiledExecutor("cpu", "float32"))
    steps = [json.loads(x) for x in open(path, encoding="utf-8") if '"step"' in x]
    assert steps[0]["truestar/verified"] is True and 0 <= steps[0]["truestar/max_error"] < 1e-3


# --------------------------------------------------------------------------- stand in packages


def _fake_mlflow(calls):
    m = types.ModuleType("mlflow")

    class Info:
        run_id = "r1"

    class Active:
        info = Info()

    m.set_tracking_uri = lambda u: calls.append(("uri", u))
    m.set_experiment = lambda e: calls.append(("experiment", e))
    m.start_run = lambda run_name=None: calls.append(("start", run_name)) or Active()
    m.log_params = lambda p: calls.append(("params", dict(p)))
    m.log_metrics = lambda d, step=None: calls.append(("metrics", step, dict(d)))
    m.log_artifact = lambda p: calls.append(("artifact", os.path.basename(p)))
    m.set_tag = lambda k, v: calls.append(("tag", k, v))
    m.end_run = lambda status=None: calls.append(("end", status))
    return m


def _fake_wandb(calls):
    w = types.ModuleType("wandb")

    class Run:
        summary = {}

        def log(self, d, step=None):
            calls.append(("log", step, dict(d)))

        def log_artifact(self, a):
            calls.append(("artifact", a.files))

        def finish(self, exit_code=0):
            calls.append(("finish", exit_code))

    class Artifact:
        def __init__(self, name, type):
            self.name, self.files = name, []

        def add_file(self, p):
            self.files.append(os.path.basename(p))

    run = Run()
    w.init = lambda config=None, **kw: calls.append(("init", dict(config), kw)) or run
    w.Artifact = Artifact
    w.run_obj = run
    return w


def test_mlflow_sink_with_a_stand_in(tmp_path, monkeypatch):
    from truestar import track
    monkeypatch.delenv("TRUESTAR_RANK", raising=False)
    calls = []
    monkeypatch.setitem(sys.modules, "mlflow", _fake_mlflow(calls))
    step = truestar.train_step(loss, optim.SGD(lr=0.1))
    truestar.fit(step, step.init(NET.init(seed=0)), [torch.ones(4, 3, dtype=torch.float64)] * 2,
                 checkpoint=str(tmp_path / "c.safetensors"),
                 callbacks=[track.MLflowSink(experiment="e", tracking_uri="file:x", log_checkpoints=True)])
    kinds = [c[0] for c in calls]
    assert kinds == ["uri", "experiment", "start", "params", "metrics", "metrics", "artifact", "end"]
    assert calls[3][1]["truestar.version"] == truestar.__version__
    assert calls[4][1] == 0 and set(calls[4][2]) >= {"loss", "grad_norm", "lr"}
    assert calls[-1] == ("end", "FINISHED")


def test_wandb_sink_with_a_stand_in(tmp_path, monkeypatch):
    from truestar import track
    monkeypatch.delenv("TRUESTAR_RANK", raising=False)
    calls = []
    fake = _fake_wandb(calls)
    monkeypatch.setitem(sys.modules, "wandb", fake)
    step = truestar.train_step(loss, optim.SGD(lr=0.1))
    truestar.fit(step, step.init(NET.init(seed=0)), [torch.ones(4, 3, dtype=torch.float64)] * 2,
                 checkpoint=str(tmp_path / "c.safetensors"),
                 callbacks=[track.WandbSink(project="p", mode="offline", log_checkpoints=True)])
    assert calls[0][0] == "init" and calls[0][2] == {"project": "p", "mode": "offline"}
    assert calls[0][1]["truestar/version"] == truestar.__version__
    assert [c[1] for c in calls if c[0] == "log"] == [0, 1]
    assert ("artifact", ["c.safetensors"]) in calls and calls[-1] == ("finish", 0)


def test_a_missing_package_is_ts022(monkeypatch):
    from truestar import track
    from truestar.deps import MissingDependencyError
    monkeypatch.setitem(sys.modules, "mlflow", None)
    monkeypatch.setitem(sys.modules, "wandb", None)
    for cls in (track.MLflowSink, track.WandbSink):
        with pytest.raises(MissingDependencyError) as ei:
            cls()
        assert "TS022" in str(ei.value)


# --------------------------------------------------------------------------- the real packages


@pytest.mark.skipif(importlib.util.find_spec("mlflow") is None, reason="mlflow is not installed")
def test_real_mlflow_sqlite_store(tmp_path, monkeypatch):
    import mlflow

    from truestar import track
    monkeypatch.delenv("TRUESTAR_RANK", raising=False)
    # mlflow 3.18 refuses the file store (maintenance mode); a SQLite store, as its message advises
    uri = "sqlite:///" + str(tmp_path / "mlflow.db").replace("\\", "/")
    sink = track.MLflowSink(experiment="truestar-test", tracking_uri=uri)
    _run([sink], steps=3)
    client = mlflow.tracking.MlflowClient(tracking_uri=uri)
    hist = client.get_metric_history(sink.run_id, "loss")
    assert [h.step for h in hist] == [0, 1, 2]
    r = client.get_run(sink.run_id)
    assert r.info.status == "FINISHED" and r.data.params["truestar.version"] == truestar.__version__


@pytest.mark.skipif(importlib.util.find_spec("wandb") is None, reason="wandb is not installed")
def test_real_wandb_offline(tmp_path, monkeypatch):
    from truestar import track
    monkeypatch.delenv("TRUESTAR_RANK", raising=False)
    monkeypatch.setenv("WANDB_SILENT", "true")
    sink = track.WandbSink(project="truestar-test", mode="offline", dir=str(tmp_path))
    _run([sink], steps=3)
    assert sink.handle is not None
    runs = [d for d in os.listdir(tmp_path / "wandb") if d.startswith("offline-run")]
    assert len(runs) == 1
