"""Exact replay of agent runs and zero spread evals (truestar.agentlog, `truestar agentlog`,
`truestar evalcert spread`; docs/REPLAY.md). CPU only, the tiny serve model and small MLPs.

Fail before: truestar.agentlog, evalcert.spread and the agentlog command do not exist.
"""

import base64
import json
import os
import subprocess
import sys

import pytest
import torch

from truestar import agentlog as AL
from truestar import evalcert as E
from truestar.serve import TinyLM, config

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")


def _model(**over):
    return AL.EngineModel(TinyLM(config("tiny", **over)), "reference")


def _agent(s, tool_runs=None):
    """A small agent: a sampled model call, a tool whose output is not UTF-8, a second model call whose
    prompt holds that output, a text tool. ``tool_runs`` counts the tool executions."""
    def calc():
        if tool_runs is not None:
            tool_runs.append("calc")
        return b"5\x00\xff"

    def note():
        if tool_runs is not None:
            tool_runs.append("note")
        return "ok"

    r1 = s.model("Q: 2+3?", max_tokens=5, temperature=0.9, seed=11)
    out = s.tool("calc", {"expr": "2+3"}, calc)
    r2 = s.model(r1["tokens"] + list(out), max_tokens=4, temperature=0.7, top_p=0.9, seed=12)
    n = s.tool("note", {"n": 1}, note)
    return r1["tokens"], r2["tokens"], r2["logprobs"], n


def _record(path, model=None):
    with AL.AgentLog.create(str(path), model or _model(), meta={"task": "t1"}) as log:
        return _agent(log)


def _lines(path):
    return [json.loads(ln) for ln in open(path, encoding="utf-8").read().splitlines() if ln.strip()]


def _write(path, lines):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for e in lines:
            f.write(AL._canon(e).decode() + "\n")


def _rechain(lines, start):
    """Recompute sha256 and chain from line ``start`` (step start - 1) on: a forgery that keeps the log
    consistent."""
    head = AL._sha(AL._canon(lines[0])) if start == 1 else lines[start - 1]["chain"]
    for e in lines[start:]:
        e["sha256"] = AL._sha(base64.b64decode(e["output_b64"]))
        e["chain"] = AL._chain(head, e)
        head = e["chain"]


# ----------------------------------------------------------------------------- record and replay


def test_record_then_replay_gives_identical_bytes_and_never_runs_a_tool(tmp_path):
    log = tmp_path / "run.tslog"
    recorded = _record(log)
    lines = _lines(log)
    assert lines[0]["format"] == "truestar-agent-log" and lines[0]["meta"] == {"task": "t1"}
    assert lines[0]["model"]["executor"] == "reference" and len(lines[0]["contract"]["kernelset_id"]) == 64
    assert [e["kind"] for e in lines[1:]] == ["model", "tool", "model", "tool"]
    assert base64.b64decode(lines[2]["output_b64"]) == b"5\x00\xff" and lines[2]["text"] is False
    assert lines[1]["request"]["seed"] == 11 and lines[1]["request"]["temperature"] == 0.9

    # log level: every model call rerun on a fresh engine, tool outputs from the log
    rep = AL.check(str(log), _model())
    assert rep["status"] == "reproduced" and rep["code"] == "TS2746", rep
    assert (rep["steps"], rep["model_steps"], rep["tool_steps"], rep["divergent_steps"]) == (4, 2, 2, 0)
    assert rep["first_divergent"] is None and rep["contract_differs"] == []

    # program level: the agent itself reruns; the tools are not executed again
    runs = []
    out = AL.replay_agent(str(log), lambda s: _agent(s, runs), _model())
    assert out["status"] == "reproduced" and out["replayed_steps"] == 4, out
    assert out["result"] == recorded and runs == []
    # integrity and contract only, without a model
    assert AL.check(str(log))["status"] == "intact"


def test_a_tampered_tool_byte_is_named_at_its_step(tmp_path):
    log = tmp_path / "run.tslog"
    _record(log)
    lines = _lines(log)
    bad = bytearray(base64.b64decode(lines[2]["output_b64"]))
    bad[1] ^= 0x01                                          # step 1, the calc tool's output
    lines[2]["output_b64"] = base64.b64encode(bytes(bad)).decode()
    _write(log, lines)
    rep = AL.check(str(log), _model())
    assert rep["status"] == "tampered" and rep["code"] == "TS2743" and rep["first_divergent"]["step"] == 1, rep
    # the sha256 made consistent again: the chain still names step 1
    lines[2]["sha256"] = AL._sha(bytes(bad))
    _write(log, lines)
    with pytest.raises(AL.AgentLogError) as ei:
        AL.read(str(log))
    assert ei.value.code == "TS2743" and ei.value.step == 1 and "chain" in str(ei.value)
    # a removed step breaks the chain at the step that follows it
    _record(log)
    lines = _lines(log)
    del lines[2]
    for i, e in enumerate(lines[1:]):
        e["step"] = i
    _write(log, lines)
    with pytest.raises(AL.AgentLogError) as ei:
        AL.read(str(log))
    assert ei.value.code == "TS2743" and ei.value.step == 1


def test_a_forged_model_reply_is_named_at_its_step_by_replay(tmp_path):
    log = tmp_path / "run.tslog"
    _record(log)
    lines = _lines(log)
    raw = bytearray(base64.b64decode(lines[3]["output_b64"]))   # step 2, the second model call
    n = int.from_bytes(raw[5:9], "little")
    raw[5 + 4 + 8 * n + 7] ^= 0x01                               # the last byte of the first logprob
    lines[3]["output_b64"] = base64.b64encode(bytes(raw)).decode()
    _rechain(lines, 3)                                           # a consistent forgery: integrity passes
    _write(log, lines)
    AL.read(str(log))
    rep = AL.check(str(log), _model())
    fd = rep["first_divergent"]
    assert rep["status"] == "divergent" and rep["code"] == "TS2744" and rep["divergent_steps"] == 1, rep
    assert (fd["step"], fd["token_index"], fd["what"]) == (2, 0, "logprob bits"), fd
    assert fd["byte"] == 5 + 4 + 8 * n + 7
    out = AL.replay_agent(str(log), _agent, _model())
    assert out["status"] == "divergent" and out["first_divergent"]["step"] == 2
    assert out["first_divergent"]["code"] == "TS2744"


def test_an_agent_that_asks_for_another_call_is_named_at_that_step(tmp_path):
    log = tmp_path / "run.tslog"
    _record(log)

    def other_args(s):
        r1 = s.model("Q: 2+3?", max_tokens=5, temperature=0.9, seed=11)
        s.tool("calc", {"expr": "2+4"}, lambda: b"6")
        return r1

    out = AL.replay_agent(str(log), other_args, _model())
    assert out["first_divergent"]["step"] == 1 and out["first_divergent"]["code"] == "TS2745", out

    def other_seed(s):
        return s.model("Q: 2+3?", max_tokens=5, temperature=0.9, seed=12)

    out = AL.replay_agent(str(log), other_seed, _model())
    assert out["first_divergent"]["step"] == 0 and "seed" in out["first_divergent"]["message"]

    def stops_early(s):
        return s.model("Q: 2+3?", max_tokens=5, temperature=0.9, seed=11)

    out = AL.replay_agent(str(log), stops_early, _model())
    assert out["first_divergent"]["step"] == 1 and out["first_divergent"]["code"] == "TS2745"
    assert "stopped after 1 of 4" in out["first_divergent"]["message"]


def test_another_kernel_set_or_model_is_refused_by_name(tmp_path, monkeypatch):
    log = tmp_path / "run.tslog"
    _record(log)
    real = AL.contract()
    monkeypatch.setattr(AL, "contract", lambda: dict(real, kernelset_id="0" * 64))
    with pytest.raises(AL.AgentLogError) as ei:
        AL.check(str(log), _model())
    assert ei.value.code == "TS2741" and "kernel set ID" in str(ei.value)
    with pytest.raises(AL.AgentLogError) as ei:
        AL.replay_agent(str(log), _agent, _model())
    assert ei.value.code == "TS2741"
    rep = AL.check(str(log), _model(), compare_anyway=True)     # compared anyway: the bits still agree here
    assert rep["status"] == "reproduced" and [d["field"] for d in rep["contract_differs"]] == ["kernelset_id"]
    monkeypatch.setattr(AL, "contract", lambda: dict(real, truestar_version="0.0.0"))
    with pytest.raises(AL.AgentLogError) as ei:
        AL.check(str(log))
    assert ei.value.code == "TS2741" and "Truestar version" in str(ei.value)
    monkeypatch.setattr(AL, "contract", lambda: real)
    with pytest.raises(AL.AgentLogError) as ei:                 # other weights (seed 1)
        AL.check(str(log), _model(seed=1))
    assert ei.value.code == "TS2742" and "weights_sha256" in str(ei.value)
    rep = AL.check(str(log), _model(seed=1), compare_anyway=True)
    assert rep["model_differs"] and rep["status"] == "divergent" and rep["first_divergent"]["step"] == 0


def test_a_compiled_program_replays_and_a_flipped_output_element_is_named(tmp_path):
    pytest.importorskip("numba")
    import truestar
    from truestar import Tensor, ops
    from truestar.compiler import CompiledExecutor

    def build():
        ex = CompiledExecutor("cpu", "float32")

        @truestar.native(executor=ex)
        def mlp(x: Tensor["B", 6], w1: Tensor[6, 16], w2: Tensor[16, 3]) -> Tensor["B", 3]:
            return ops.tanh(x @ w1) @ w2
        return AL.ProgramModel(mlp, {"name": "mlp", "mode": "cpu float32"})

    g = torch.Generator().manual_seed(3)
    w1, w2 = torch.randn(6, 16, generator=g), torch.randn(16, 3, generator=g)
    log = tmp_path / "prog.tslog"
    with AL.AgentLog.create(str(log), build()) as rec:
        y = rec.model(torch.randn(4, 6, generator=g), w1, w2)
        rec.tool("lookup", {"k": "a"}, lambda: "x")
        rec.model(torch.randn(9, 6, generator=g), w1, w2)
    assert tuple(y.shape) == (4, 3)
    rep = AL.check(str(log), build())
    assert rep["status"] == "reproduced" and rep["model_steps"] == 2, rep
    lines = _lines(log)
    raw = bytearray(base64.b64decode(lines[3]["output_b64"]))
    head = raw.index(b"\n") + 1
    raw[head + 4 * 5] ^= 0x01                                    # element 5 of step 2's output
    lines[3]["output_b64"] = base64.b64encode(bytes(raw)).decode()
    _rechain(lines, 3)
    _write(log, lines)
    fd = AL.check(str(log), build())["first_divergent"]
    assert (fd["step"], fd["output"], fd["element"], fd["code"]) == (2, 0, 5, "TS2744"), fd


# ----------------------------------------------------------------------------- zero spread evals


HARNESS = """
import torch
from torch import nn
def get_model():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(12, 32), nn.GELU(), nn.Linear(32, 5)).eval()
def get_dataset():
    torch.manual_seed(1)
    x = torch.randn(40, 12)
    return x, torch.randint(0, 5, (40,))
"""

NOISY = """
import torch
from torch import nn
class Noisy(nn.Module):
    def forward(self, x):
        g = torch.Generator()
        g.seed()                      # seeded by the operating system: torch.manual_seed does not reach it
        noise = torch.rand(x.shape[0], 5, generator=g)
        return x[:, :5] + noise * (x[:, 5:6] > 0)
def get_model():
    return Noisy().eval()
def get_dataset():
    x = torch.zeros(20, 6)
    x[:, :5] = torch.arange(100.0).reshape(20, 5)
    x[13:, 5] = 1.0                   # samples 13 to 19 get noise, 0 to 12 are exact
    return x, torch.zeros(20, dtype=torch.long)
"""


def test_zero_spread_across_runs_and_batch_sizes_on_cpu(tmp_path):
    pytest.importorskip("numba")
    h = tmp_path / "eval.py"
    h.write_text(HARNESS)
    rep = E.spread(str(h), "cpu", runs=3, batch_sizes=(1, 7))
    assert rep["spread_zero"] and rep["code"] == "TS2750" and rep["first_moved"] is None, rep["moved"]
    assert len(rep["passes"]) == 6 and len({p["outputs_sha256"] for p in rep["passes"]}) == 1
    assert set(rep["metric_spread"]) == {"accuracy", "nll"} and all(v == 0.0 for v in rep["metric_spread"].values())
    assert rep["identity"]["mode"] == "cpu_deterministic" and rep["seed"] == 0


def test_a_nondeterministic_eval_has_nonzero_spread_and_names_the_first_moving_sample(tmp_path):
    h = tmp_path / "noisy.py"
    h.write_text(NOISY)
    rep = E.spread(str(h), "cpu", runs=2, batch_sizes=(1, 7), engine="eager")
    assert not rep["spread_zero"] and rep["code"] == "TS2751", rep
    assert rep["first_moved"]["first_sample"] == 13 and len(rep["moved"]) == 3
    assert all(m["first_sample"] == 13 and m["samples_moved"] == 7 for m in rep["moved"])
    assert rep["metric_spread"]["nll"] > 0.0


def test_a_certificate_carries_the_spread_and_the_agent_log_digest(tmp_path):
    pytest.importorskip("numba")
    h = tmp_path / "eval.py"
    h.write_text(HARNESS)
    log = tmp_path / "run.tslog"
    _record(log)
    doc = E.evaluate(str(h), "cpu", (1, 7), runs=2)
    assert doc["evidence"]["invariant"] and doc["evidence"]["spread"]["spread_zero"]
    before = doc["certificate_id"]
    E.attach_agent_log(doc, str(log))
    assert doc["replay"]["steps"] == 4 and doc["certificate_id"] != before
    assert E.certificate_id(doc) == doc["certificate_id"]
    assert E.check(doc, str(h), "cpu")["reproduced"]
    doc["replay"]["steps"] = 5                                   # an edited digest is reported
    assert any("edited" in r for r in E.check(doc, str(h), "cpu")["reasons"])


# ----------------------------------------------------------------------------- command line


MODEL_FILE = """
from truestar import agentlog
from truestar.serve import TinyLM, config
def get_replay_model():
    return agentlog.EngineModel(TinyLM(config("tiny")), "reference")
"""

RECORD = """
import sys
sys.path.insert(0, sys.argv[2])
from model import get_replay_model
from truestar import agentlog
with agentlog.AgentLog.create(sys.argv[1], get_replay_model()) as log:
    r = log.model("hello", max_tokens=4, temperature=0.8, seed=5)
    log.tool("echo", {"x": 1}, lambda: bytes(r["tokens"][:2]))
    log.model(r["tokens"], max_tokens=3, seed=6)
"""


def _cli(*args, cwd=None):
    e = dict(os.environ, PYTHONPATH=SRC, CUDA_VISIBLE_DEVICES="-1")
    return subprocess.run([sys.executable] + list(args), capture_output=True, text=True, cwd=cwd, env=e,
                          timeout=900)


def test_cli_agentlog_check_and_evalcert_spread(tmp_path):
    (tmp_path / "model.py").write_text(MODEL_FILE)
    (tmp_path / "rec.py").write_text(RECORD)
    log = tmp_path / "run.tslog"
    p = _cli(str(tmp_path / "rec.py"), str(log), str(tmp_path))
    assert p.returncode == 0, p.stderr[-2000:]
    p = _cli("-m", "truestar", "agentlog", "check", str(log), "--model", str(tmp_path / "model.py"),
             "--format", "agent")
    assert p.returncode == 0, p.stderr[-2000:]
    doc = json.loads(p.stdout)
    assert doc["command"] == "agentlog check" and doc["status"] == "reproduced" and doc["model_steps"] == 2
    p = _cli("-m", "truestar", "agentlog", "check", str(log))
    assert p.returncode == 0 and "INTACT" in p.stdout, p.stdout + p.stderr[-2000:]
    lines = _lines(log)
    lines[2]["output_b64"] = base64.b64encode(b"zz").decode()   # step 1, the tool output
    _write(log, lines)
    p = _cli("-m", "truestar", "agentlog", "check", str(log), "--format", "agent")
    doc = json.loads(p.stdout)
    assert p.returncode == 1 and doc["status"] == "tampered" and doc["first_divergent"]["step"] == 1
    p = _cli("-m", "truestar", "agentlog", "check", str(tmp_path / "model.py"), "--format", "agent")
    assert p.returncode == 2 and json.loads(p.stdout)["error"]["code"] == "TS2740"
    (tmp_path / "noisy.py").write_text(NOISY)
    p = _cli("-m", "truestar", "evalcert", "spread", str(tmp_path / "noisy.py"), "--device", "cpu",
             "--engine", "eager", "--runs", "2", "--batch-sizes", "1,5")
    assert p.returncode == 1 and "NONZERO SPREAD (TS2751): sample 13 moved first" in p.stdout, p.stdout + p.stderr
