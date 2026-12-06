"""`truestar profile --device cpu` (docs/PROFILE.md): every step of a CPU program timed with the host
clock, mapped to IR ops and source lines, slowest first, with the same report as on CUDA."""

import json

import torch

from truestar import ir
from truestar.compiler import compile_program
from truestar.compiler import profile as P

MODEL = '''
import torch, torch.nn as nn

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Linear(64, 256)
        self.b = nn.Linear(256, 8)

    def forward(self, x):
        h = torch.relu(self.a(x))      # LINE_A
        return torch.softmax(self.b(h), -1)   # LINE_B

def get_model():
    torch.manual_seed(0)
    return Net()

def get_inputs():
    return (torch.randn(32, 64),)
'''


def _program():
    torch.manual_seed(0)
    m = torch.nn.Sequential(torch.nn.Linear(64, 256), torch.nn.ReLU(), torch.nn.Linear(256, 8)).eval()
    x = torch.randn(32, 64)
    return ir.import_module(m, (x,), name="cpu_mlp"), x


def test_cpu_profile_times_every_step_slowest_first():
    prog, x = _program()
    cp = compile_program(prog, "cpu", "float32")
    p = P.profile_program(cp, [x], iters=5, warmup=1)
    acc, steps = p["accounting"], p["steps"]
    assert p["device"] == "cpu" and steps
    assert acc["steps_timed"] == acc["steps_run"] == acc["steps_expected"] and not acc["unaccounted"]
    assert acc["steps_run"] == 5 * sum(r["calls"] for r in steps)      # every step of every timed call
    assert [r["gpu_ms"] for r in steps] == sorted((r["gpu_ms"] for r in steps), reverse=True)
    assert abs(sum(r["share"] for r in steps) - 1.0) < 1e-9
    assert any("linear" in r["ops"] or "matmul" in r["ops"] for r in steps)
    assert p["totals"]["step_gpu_ms"] <= p["totals"]["instrumented_span_ms"] * 1.0001
    text = P.to_text(p)
    assert "on the CPU" in text and steps[0]["step"] not in ("",)
    # the profile left the program as it was: the next call is uninstrumented and gives the same bits
    out1 = cp([x])
    out2 = cp([x])
    assert all(torch.equal(a, b) for a, b in zip(out1, out2))


def test_cpu_profile_cli_agent_json(tmp_path, capsys):
    from truestar.cli import main
    f = tmp_path / "net.py"
    f.write_text(MODEL)
    code = main(["profile", str(f), "--device", "cpu", "--iters", "3", "--warmup", "1", "--format", "agent"])
    doc = json.loads(capsys.readouterr().out)
    assert code == 0 and doc["command"] == "profile" and doc["status"] == "ok" and doc["device"] == "cpu"
    assert doc["steps"] and doc["next_actions"] and "CPU time" in doc["next_actions"][0]["description"]
    lines = {d["line"] for d in doc["lines"] if d["file"] and d["file"].endswith("net.py")}
    want = {i + 1 for i, ln in enumerate(MODEL.splitlines()) if "LINE_A" in ln or "LINE_B" in ln}
    assert want <= lines
    code = main(["profile", str(f), "--device", "cpu", "--iters", "2", "--warmup", "0"])
    out = capsys.readouterr().out
    assert code == 0 and "on the CPU" in out


def test_profile_attributes_error_against_float64_per_step(monkeypatch):
    """Every checked kernel step carries its first call error against float64 and its share of the
    bar; the text ranks steps by that share next to the time table. (An error over the bar is refused
    instead: tests/test_mismatch_message.py.) A first call answered from this process's compile cache
    record checks no kernel, so the test starts as a new process does, with the cache off."""
    from truestar.kernel import compiler as K
    monkeypatch.setenv("TRUESTAR_COMPILE_CACHE", "0")
    K.clear_memory_cache()
    prog, x = _program()
    cp = compile_program(prog, "cpu", "float32")
    p = P.profile_program(cp, [x], iters=3, warmup=1)
    checked = [r for r in p["steps"] if r.get("error")]
    assert checked, [r["step"] for r in p["steps"]]
    for r in checked:
        e = r["error"]
        assert 0.0 <= e["error"] <= e["tolerance"] and 0.0 <= e["ratio"] <= 1.0 and e["value"] in r["values"]
    text = P.to_text(p)
    assert "error against float64" in text and "of bar" in text
    ranked = P.error_ranking(p)
    assert [r["error"]["ratio"] for r in ranked] == sorted((r["error"]["ratio"] for r in ranked), reverse=True)


def test_a_first_call_answered_by_the_compile_cache_record_keeps_the_step_errors(monkeypatch, tmp_path):
    """The second compile of a program in one process has its first call answered by the record the
    first one wrote (TS1350), which checks no kernel: its profile rows used to show no error. The
    record now stores each step's measured error and the hit restores it."""
    from truestar.kernel import compiler as K
    monkeypatch.setenv("TRUESTAR_COMPILE_CACHE", "1")
    monkeypatch.setenv("TRUESTAR_CACHE_DIR", str(tmp_path))
    K.clear_memory_cache()
    prog, x = _program()
    first = compile_program(prog, "cpu", "float32")
    p1 = P.profile_program(first, [x], iters=2, warmup=1)
    want = {r["step"]: r["error"] for r in p1["steps"] if r.get("error")}
    assert want, [r["step"] for r in p1["steps"]]
    again = compile_program(prog, "cpu", "float32")
    p2 = P.profile_program(again, [x], iters=2, warmup=1)
    assert again.compile_cache.get("verify") == "hit", again.compile_cache
    got = {r["step"]: r["error"] for r in p2["steps"] if r.get("error")}
    assert got == want
