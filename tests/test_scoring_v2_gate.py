"""scripts/scoring_v2_gate.py scores the v2 gate files: every set, ts included, from the rows of the gate passes
(Truestar, PyTorch and JAX sides of one row in one stamped file), with no official v1 file needed."""
from __future__ import annotations

import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "scripts", "scoring_v2_gate.py")


def row(group, set_, name, fw, side, ms, **kw):
    r = {"group": group, "set": set_, "row": name, "framework": fw, "side": side, "ms": ms, "unit": "ms",
         "class": "default"}
    r.update(kw)
    return r


def write(d, name, rows):
    with open(os.path.join(d, name), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def run(d, *extra):
    out = os.path.join(d, "out.json")
    p = subprocess.run([sys.executable, "-I", SCRIPT, "--results", d, "--json", out, *extra],
                       capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    return json.load(open(out)), p.stdout


def test_ts_rows_come_from_the_gate_file(tmp_path):
    d = str(tmp_path)
    write(d, "v2_S6.jsonl", [
        row("S6", "ts", "decode B8", "truestar", "graph", 1.0), row("S6", "ts", "decode B8", "torch", "eager", 2.0),
        row("S6", "ts", "decode B8", "torch", "compile", 3.0), row("S6", "ts", "decode B8", "jax", "jit", 1.1),
        row("S6", "ts", "mlp B1", "truestar", "graph", 5.0), row("S6", "ts", "mlp B1", "torch", "eager", 1.0),
        row("S6", "ts", "mlp B1", "jax", "jit", 1.0)])
    S, text = run(d)
    ts = S["summary"]["S6"]["fw"]["truestar"]["per"]["ts"]
    assert (ts["W"], ts["T"], ts["L"]) == (0, 1, 1)      # 1.1/1.0 -> 1.10 TIE; 5.0 vs 1.0 -> LOSS
    assert S["summary"]["S6"]["sets"]["ts"]["rows"] == 2


def test_best_side_and_failed_framework_is_loss(tmp_path):
    d = str(tmp_path)
    write(d, "a.jsonl", [
        row("S5", "pt", "r", "truestar", "a", 1.0), row("S5", "pt", "r", "torch", "slow", 9.0),
        row("S5", "pt", "r", "torch", "fast", 2.0), row("S5", "pt", "r", "jax", "jit", None, error="oom")])
    S, _ = run(d)
    t = S["summary"]["S5"]["fw"]
    assert t["truestar"]["per"]["pt"]["W"] == 1
    assert t["jax"]["per"]["pt"]["L"] == 1


def test_conv_layers_are_one_row_and_unquotable_total_says_so(tmp_path):
    d = str(tmp_path)
    rows = []
    for i in range(3):
        for fw, v in (("truestar", 1.0), ("torch", 2.0), ("jax", 2.0)):
            rows.append(row("S2", "ts", f"conv fp32 wgrad l{i}", fw, "s", v))
    write(d, "c.jsonl", rows)
    S, text = run(d)
    assert S["summary"]["S2"]["sets"]["ts"]["rows"] == 1
    assert "not quotable" in text.lower()      # sets without rows are pending
